//! Stage 1 load-time Luau prototype patch engine (`data/patches.luau`).
//!
//! Executes mod patch scripts inside a sandboxed Luau VM with read/write access to
//! Factorio-style `data.units`, `data.weapons`, `data.abilities`, and `data.game_modes`
//! tables before flat Rust baking into [`rw_types::BakedRegistry`].

use core::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};

use mlua::{Function, Lua, Table, Value};
use rw_types::registry::ProjectileFlightProto;
use rw_types::{CargoMovement, CargoPolicyProto};

use crate::error::ModError;
use crate::loader::PatchAttribution;
use crate::sandbox::{
    InterruptGuard, LuauRuntimeConfig, build_protected_globals, create_isolated_env,
    create_sandboxed_lua, make_sorted_pairs_fn, prepare_sandboxed_source,
    sorted_table_entries_bounded, translate_lua_error,
};
use crate::schema::{
    AbilityDraft, AntiNukeSpecDraft, ColorDraft, GameModeDraft, LaserDefenseDraft, NukeSpecDraft,
    PrototypeDrafts, TurretDraft, UnitDraft, UnitVisualDraft, WeaponDraft, WeaponVisualDraft,
};

/// Hard host Rust-heap byte cap during Stage 1 `data/patches.luau` readback (`8 MiB`),
/// sealing interned-Luau-string OOM amplification.
pub const MAX_PATCH_HOST_BYTES: usize = 8 * 1024 * 1024;

/// Maximum UTF-8 byte length of any single string field deserialized from `data/patches.luau` (`16 KiB`).
pub const MAX_PATCH_STRING_BYTES: usize = 16 * 1024;

/// Maximum entries per prototype map (`units`, `weapons`, `abilities`, `game_modes`) during Stage 1 readback.
pub const MAX_PATCH_PROTOTYPES_PER_KIND: usize = 4_096;

/// Maximum elements per prototype collection (`weapons`, `abilities`, `can_target_domains`, `turrets`, `extra_rules`).
pub const MAX_PATCH_COLLECTION_ITEMS: usize = 256;

/// Structural Rust-heap accounting footprint per deserialized entry or string.
const PATCH_ITEM_OVERHEAD_BYTES: usize = 64;

/// RAII helper ensuring the instruction kill-switch is always disarmed on function exit.
struct ArmedGuard<'a>(&'a InterruptGuard);

impl Drop for ArmedGuard<'_> {
    fn drop(&mut self) {
        self.0.disarm();
    }
}

/// Context threaded through Luau table deserialization so any metamethod kill-switch,
/// memory-limit error, or host-heap budget breach surfaces deterministically.
struct LuaReadCtx<'a> {
    mod_id: &'a str,
    lua: &'a Lua,
    guard: &'a InterruptGuard,
    config: LuauRuntimeConfig,
    host_bytes_used: Cell<usize>,
    unread: RefCell<BTreeMap<usize, (String, BTreeSet<String>)>>,
}

impl LuaReadCtx<'_> {
    // Track only structured records. Extension maps are consumed separately
    // and may use arbitrary keys. The field readers define the accepted keys,
    // including aliases, without a second hand-maintained list.
    fn field(&self, table: &Table, field: &str, ctx: &str) -> Result<Value, ModError> {
        let mut unread = self.unread.borrow_mut();
        let entry = unread.entry(table.to_pointer() as usize);
        let (_, keys) = match entry {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                let mut keys = BTreeSet::new();
                for pair in table.pairs::<Value, Value>() {
                    let (key, _) = pair.map_err(|e| self.map_lua_err(ctx.to_owned(), &e))?;
                    let key = expect_string(self, &key, ctx)?;
                    if key != "code_name" && key != "source_mod" {
                        keys.insert(key);
                    }
                }
                entry.insert((ctx.to_owned(), keys))
            }
        };
        keys.remove(field);
        drop(unread);
        table
            .get(field)
            .map_err(|e| self.map_lua_err(format!("{ctx}.{field}"), &e))
    }

    fn validate_fields(&self) -> Result<(), ModError> {
        if let Some((ctx, key)) = self
            .unread
            .borrow()
            .values()
            .filter_map(|(ctx, keys)| keys.first().map(|key| (ctx, key)))
            .min()
        {
            return Err(ModError::InvalidValue {
                context: format!("{ctx}.{key}"),
                message: "unknown patch field".into(),
            });
        }
        Ok(())
    }

    fn map_lua_err(&self, context: String, err: &mlua::Error) -> ModError {
        let translated =
            translate_lua_error(self.mod_id, self.lua, Some(self.guard), self.config, err);
        if matches!(
            translated,
            ModError::InstructionLimitExceeded { .. } | ModError::MemoryLimitExceeded { .. }
        ) {
            return translated;
        }
        ModError::InvalidValue {
            context,
            message: err.to_string(),
        }
    }

    fn charge_host_bytes(&self, bytes: usize) -> Result<(), ModError> {
        let next = self.host_bytes_used.get().saturating_add(bytes);
        if next > MAX_PATCH_HOST_BYTES {
            return Err(ModError::MemoryLimitExceeded {
                mod_id: self.mod_id.to_owned(),
                limit_bytes: MAX_PATCH_HOST_BYTES,
            });
        }
        self.host_bytes_used.set(next);
        Ok(())
    }

    fn read_lua_string(&self, s: &mlua::LuaString, ctx: &str) -> Result<String, ModError> {
        let len = s.as_bytes().len();
        if len > MAX_PATCH_STRING_BYTES {
            return Err(ModError::InvalidValue {
                context: ctx.to_owned(),
                message: format!(
                    "string length ({len} bytes) exceeds Stage 1 patch limit ({MAX_PATCH_STRING_BYTES} bytes)"
                ),
            });
        }
        self.charge_host_bytes(len.saturating_add(PATCH_ITEM_OVERHEAD_BYTES))?;
        s.to_str()
            .map(|text| text.to_owned())
            .map_err(|e| ModError::InvalidValue {
                context: ctx.to_owned(),
                message: e.to_string(),
            })
    }
}

/// Executes a mod's `data/patches.luau` script against `drafts` inside a fresh sandboxed Luau VM.
///
/// # Errors
/// Returns [`ModError`] if the script fails syntax/runtime execution, exceeds instruction or
/// memory limits, or leaves malformed prototype entries in `data`.
pub fn apply_luau_patch(
    mod_id: &str,
    script_src: &str,
    drafts: &mut PrototypeDrafts,
    config: LuauRuntimeConfig,
) -> Result<(), ModError> {
    apply_luau_patch_with_attribution(mod_id, script_src, drafts, config, None)
}

/// Executes a mod's `data/patches.luau` script and optionally records per-draft `last_patched_by`
/// / deletion attribution for Pass-3 error isolation.
pub(crate) fn apply_luau_patch_with_attribution(
    mod_id: &str,
    script_src: &str,
    drafts: &mut PrototypeDrafts,
    config: LuauRuntimeConfig,
    attribution: Option<&mut PatchAttribution>,
) -> Result<(), ModError> {
    let (lua, guard, base_globals, ()) = create_sandboxed_lua(config, |_| Ok(()))?;

    // Expose frozen `rw.sorted_pairs` during Stage 1 patching for deterministic cross-mod iteration.
    let rw_tbl = lua
        .create_table()
        .map_err(|err| translate_lua_error(mod_id, &lua, Some(&guard), config, &err))?;
    let sorted_pairs = make_sorted_pairs_fn(&lua)
        .map_err(|err| translate_lua_error(mod_id, &lua, Some(&guard), config, &err))?;
    // Snapshot original drafts so alias resolution (`hp` vs `max_hp`, `cost` vs `cost_credits`)
    // knows cleanly which field a patch script mutated.
    let original = drafts.clone();

    let data_tbl = serialize_drafts_to_lua(&lua, drafts)
        .map_err(|err| translate_lua_error(mod_id, &lua, Some(&guard), config, &err))?;

    let (readback, sorted_pairs, table, rawget, rawset, setmetatable): (
        Function,
        Function,
        Table,
        Function,
        Function,
        Function,
    ) = lua
        .load(include_str!("patch_timing.luau"))
        .call((data_tbl.clone(), sorted_pairs))
        .map_err(|err| translate_lua_error(mod_id, &lua, Some(&guard), config, &err))?;
    rw_tbl
        .set("sorted_pairs", sorted_pairs)
        .map_err(|err| translate_lua_error(mod_id, &lua, Some(&guard), config, &err))?;
    rw_tbl.set_readonly(true);

    let protected_globals = build_protected_globals(
        &lua,
        &base_globals,
        &[
            ("rw", Value::Table(rw_tbl)),
            ("data", Value::Table(data_tbl.clone())),
            ("table", Value::Table(table)),
            ("rawget", Value::Function(rawget)),
            ("rawset", Value::Function(rawset)),
            ("setmetatable", Value::Function(setmetatable)),
        ],
    )
    .map_err(|err| translate_lua_error(mod_id, &lua, Some(&guard), config, &err))?;
    let (patch_env, _patch_locals) = create_isolated_env(&lua, &protected_globals)
        .map_err(|err| translate_lua_error(mod_id, &lua, Some(&guard), config, &err))?;

    let prepared_src = prepare_sandboxed_source(mod_id, script_src)?;

    // Keep the instruction kill-switch ARMED across BOTH script execution AND readback
    // deserialization so malicious `__index`/`__pairs`/`__len` metamethods cannot bypass it.
    guard.arm(config.instruction_limit);
    let _armed = ArmedGuard(&guard);

    if let Err(err) = lua
        .load(&prepared_src)
        .set_name(format!("@{mod_id}/data/patches.luau"))
        .set_environment(patch_env)
        .exec()
    {
        return Err(translate_lua_error(
            mod_id,
            &lua,
            Some(&guard),
            config,
            &err,
        ));
    }
    if guard.is_tripped() {
        return Err(ModError::InstructionLimitExceeded {
            mod_id: mod_id.to_owned(),
            limit: config.instruction_limit,
        });
    }

    readback
        .call::<()>(())
        .map_err(|err| translate_lua_error(mod_id, &lua, Some(&guard), config, &err))?;
    let read_ctx = LuaReadCtx {
        mod_id,
        lua: &lua,
        guard: &guard,
        config,
        host_bytes_used: Cell::new(0),
        unread: RefCell::default(),
    };
    let patched = deserialize_drafts_from_lua(&read_ctx, &data_tbl, &original)?;
    if guard.is_tripped() {
        return Err(ModError::InstructionLimitExceeded {
            mod_id: mod_id.to_owned(),
            limit: config.instruction_limit,
        });
    }
    read_ctx.validate_fields()?;
    if let Some(attr) = attribution {
        record_patch_attribution(mod_id, &original, &patched, attr);
    }
    *drafts = patched;
    Ok(())
}

fn record_map_attribution<T: PartialEq>(
    mod_id: &str,
    original: &BTreeMap<String, T>,
    patched: &BTreeMap<String, T>,
    last_patched_by: &mut BTreeMap<String, String>,
    mut deleted_by: Option<&mut BTreeMap<String, String>>,
) {
    for (key, new_val) in patched {
        let changed = match original.get(key) {
            Some(old_val) => old_val != new_val,
            None => true,
        };
        if changed {
            last_patched_by.insert(key.clone(), mod_id.to_owned());
            if let Some(ref mut deleted) = deleted_by {
                deleted.remove(key);
            }
        }
    }
    for key in original.keys() {
        if !patched.contains_key(key) {
            last_patched_by.remove(key);
            if let Some(ref mut deleted) = deleted_by {
                deleted.insert(key.clone(), mod_id.to_owned());
            }
        }
    }
}

fn record_unit_field_attribution(
    mod_id: &str,
    original: &BTreeMap<String, UnitDraft>,
    patched: &BTreeMap<String, UnitDraft>,
    attr: &mut PatchAttribution,
) {
    // Track per-asset and per-field owning mod so relative sprite/turret_sprite overrides and
    // explicit `visual.scale` edits authored in `data/patches.luau` attribute to the patching mod.
    for (key, new_unit) in patched {
        let old_unit = original.get(key);
        let new_sprite = new_unit
            .visual
            .sprite
            .as_deref()
            .or(new_unit.sprite.as_deref());
        let old_sprite = old_unit.and_then(|u| u.visual.sprite.as_deref().or(u.sprite.as_deref()));
        if new_sprite != old_sprite {
            if new_sprite.is_some() {
                attr.unit_sprite_owner
                    .insert(key.clone(), mod_id.to_owned());
            } else {
                attr.unit_sprite_owner.remove(key);
            }
        }
        let old_scale = old_unit.and_then(|u| u.visual.scale);
        let new_scale = new_unit.visual.scale;
        if new_scale != old_scale {
            if new_scale.is_some() {
                attr.unit_visual_scale_owner
                    .insert(key.clone(), mod_id.to_owned());
            } else {
                attr.unit_visual_scale_owner.remove(key);
            }
        }
        let mut live_turrets = BTreeSet::new();
        for turret in &new_unit.turrets {
            live_turrets.insert(turret.name.as_str());
            let old_ts = old_unit.and_then(|u| {
                u.turrets
                    .iter()
                    .find(|t| t.name == turret.name)
                    .and_then(|t| t.turret_sprite.as_deref())
            });
            if turret.turret_sprite.as_deref() != old_ts {
                let owner_key = (key.clone(), turret.name.clone());
                if turret.turret_sprite.is_some() {
                    attr.turret_sprite_owner
                        .insert(owner_key, mod_id.to_owned());
                } else {
                    attr.turret_sprite_owner.remove(&owner_key);
                }
            }
        }
        attr.turret_sprite_owner
            .retain(|(u, t), _| u != key || live_turrets.contains(t.as_str()));
    }
    for key in original.keys() {
        if !patched.contains_key(key) {
            attr.unit_sprite_owner.remove(key);
            attr.turret_sprite_owner.retain(|(u, _), _| u != key);
            attr.unit_visual_scale_owner.remove(key);
        }
    }
}

fn record_patch_attribution(
    mod_id: &str,
    original: &PrototypeDrafts,
    patched: &PrototypeDrafts,
    attr: &mut PatchAttribution,
) {
    record_map_attribution(
        mod_id,
        &original.units,
        &patched.units,
        &mut attr.unit_patcher,
        Some(&mut attr.deleted_units),
    );
    record_map_attribution(
        mod_id,
        &original.weapons,
        &patched.weapons,
        &mut attr.weapon_patcher,
        Some(&mut attr.deleted_weapons),
    );
    record_map_attribution(
        mod_id,
        &original.abilities,
        &patched.abilities,
        &mut attr.ability_patcher,
        Some(&mut attr.deleted_abilities),
    );
    record_map_attribution(
        mod_id,
        &original.game_modes,
        &patched.game_modes,
        &mut attr.game_mode_patcher,
        None,
    );
    record_unit_field_attribution(mod_id, &original.units, &patched.units, attr);

    for (key, new_weapon) in &patched.weapons {
        let old_sfx = original
            .weapons
            .get(key)
            .and_then(|w| w.visual.sfx.as_deref().or(w.sfx.as_deref()));
        let new_sfx = new_weapon
            .visual
            .sfx
            .as_deref()
            .or(new_weapon.sfx.as_deref());
        if new_sfx != old_sfx {
            if new_sfx.is_some() {
                attr.weapon_sfx_owner.insert(key.clone(), mod_id.to_owned());
            } else {
                attr.weapon_sfx_owner.remove(key);
            }
        }
    }
    for key in original.weapons.keys() {
        if !patched.weapons.contains_key(key) {
            attr.weapon_sfx_owner.remove(key);
        }
    }
}

fn serialize_drafts_to_lua(lua: &Lua, drafts: &PrototypeDrafts) -> mlua::Result<Table> {
    let data = lua.create_table()?;

    let units_tbl = lua.create_table()?;
    for (key, unit) in &drafts.units {
        units_tbl.set(key.as_str(), unit_to_lua(lua, unit)?)?;
    }
    data.set("units", units_tbl)?;

    let weapons_tbl = lua.create_table()?;
    for (key, weapon) in &drafts.weapons {
        weapons_tbl.set(key.as_str(), weapon_to_lua(lua, weapon)?)?;
    }
    data.set("weapons", weapons_tbl)?;

    let abilities_tbl = lua.create_table()?;
    for (key, ability) in &drafts.abilities {
        abilities_tbl.set(key.as_str(), ability_to_lua(lua, ability)?)?;
    }
    data.set("abilities", abilities_tbl)?;

    let modes_tbl = lua.create_table()?;
    for (key, mode) in &drafts.game_modes {
        modes_tbl.set(key.as_str(), game_mode_to_lua(lua, mode)?)?;
    }
    data.set("game_modes", modes_tbl)?;

    Ok(data)
}

fn color_to_lua(lua: &Lua, color: &ColorDraft) -> mlua::Result<Value> {
    match color {
        ColorDraft::Hex(s) => Ok(Value::String(lua.create_string(s)?)),
        ColorDraft::Packed(raw) => Ok(Value::Number(f64::from(*raw))),
        ColorDraft::Rgb([r, g, b]) => {
            let tbl = lua.create_table_with_capacity(3, 0)?;
            tbl.raw_set(1, *r)?;
            tbl.raw_set(2, *g)?;
            tbl.raw_set(3, *b)?;
            Ok(Value::Table(tbl))
        }
        ColorDraft::Rgba([r, g, b, a]) => {
            let tbl = lua.create_table_with_capacity(4, 0)?;
            tbl.raw_set(1, *r)?;
            tbl.raw_set(2, *g)?;
            tbl.raw_set(3, *b)?;
            tbl.raw_set(4, *a)?;
            Ok(Value::Table(tbl))
        }
    }
}

fn string_vec_to_lua(lua: &Lua, items: &[String]) -> mlua::Result<Table> {
    let tbl = lua.create_table_with_capacity(items.len(), 0)?;
    for (idx, item) in items.iter().enumerate() {
        tbl.raw_set(idx + 1, item.as_str())?;
    }
    Ok(tbl)
}

#[expect(
    clippy::too_many_lines,
    reason = "serializes all declarative UnitDraft fields to Luau table"
)]
fn unit_to_lua(lua: &Lua, unit: &UnitDraft) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    tbl.set("code_name", unit.code_name.as_str())?;
    tbl.set("source_mod", unit.source_mod.as_str())?;
    if let Some(name) = &unit.display_name {
        tbl.set("display_name", name.as_str())?;
    }
    tbl.set("move_domain", unit.move_domain.as_str())?;
    // Expose both canonical and beginner-friendly alias keys.
    tbl.set("max_hp", unit.max_hp)?;
    tbl.set("hp", unit.max_hp)?;
    tbl.set("max_shield", unit.max_shield)?;
    tbl.set("shield", unit.max_shield)?;
    tbl.set("cost_credits", unit.cost_credits)?;
    tbl.set("cost", unit.cost_credits)?;
    if let Some(t) = unit.build_time_ticks {
        tbl.set("build_time_ticks", t)?;
    }
    if let Some(s) = unit.build_time_seconds {
        tbl.set("build_time_seconds", s)?;
    }
    tbl.set("move_speed", unit.move_speed)?;
    tbl.set("speed", unit.move_speed)?;
    if let Some(r) = unit.turn_rate_per_tick {
        tbl.set("turn_rate_per_tick", r)?;
    }
    if let Some(r) = unit.turn_rate_deg_per_sec {
        tbl.set("turn_rate_deg_per_sec", r)?;
    }
    tbl.set("radius", unit.radius)?;
    tbl.set("sight_range", unit.sight_range)?;
    tbl.set("weapons", string_vec_to_lua(lua, &unit.weapons)?)?;
    tbl.set("abilities", string_vec_to_lua(lua, &unit.abilities)?)?;

    let turrets_tbl = lua.create_table_with_capacity(unit.turrets.len(), 0)?;
    for (idx, turret) in unit.turrets.iter().enumerate() {
        let tt = lua.create_table()?;
        tt.set("name", turret.name.as_str())?;
        if let Some(parent) = &turret.parent {
            tt.set("parent", parent.as_str())?;
        }
        tt.set("offset_x", turret.offset_x)?;
        tt.set("offset_y", turret.offset_y)?;
        tt.set("weapon", turret.weapon.as_str())?;
        tt.set("arc_degrees", turret.arc_degrees)?;
        tt.set("idle_angle_deg", turret.idle_angle_deg)?;
        tt.set("turn_rate_deg_per_sec", turret.turn_rate_deg_per_sec)?;
        if let Some(w) = turret.warmup_seconds {
            tt.set("warmup_seconds", w)?;
        }
        if let Some(w) = turret.warmup_ticks {
            tt.set("warmup_ticks", w)?;
        }
        tt.set("recoil_distance", turret.recoil_distance)?;
        if let Some(sp) = &turret.turret_sprite {
            tt.set("turret_sprite", sp.as_str())?;
        }
        tt.set("firing_arc_deg", turret.firing_arc_deg)?;
        tt.set("link_reload_with", turret.link_reload_with)?;
        tt.set("link_delay_master", turret.link_delay_master)?;
        tt.set("warmup_calldown_pct", turret.warmup_calldown_pct)?;
        tt.set("warmup_no_reset", turret.warmup_no_reset)?;
        tt.set("offset_fwd_tiles", turret.offset_fwd_tiles)?;
        tt.set("offset_lat_tiles", turret.offset_lat_tiles)?;
        tt.set(
            "applies_deployed_range_bonus",
            turret.applies_deployed_range_bonus,
        )?;
        tt.set("limiting_range_px", turret.limiting_range_px)?;
        tt.set("limiting_min_range_px", turret.limiting_min_range_px)?;
        tt.set(
            "can_attack_not_touching_water",
            turret.can_attack_not_touching_water,
        )?;
        tt.set("can_shoot", turret.can_shoot)?;
        tt.set("slave", turret.slave)?;
        tt.set("turn_accel_deg", turret.turn_accel_deg)?;
        tt.set("turn_decel_deg", turret.turn_decel_deg)?;
        tt.set("recoil_offset_px", turret.recoil_offset_px)?;
        tt.set("recoil_out_ticks", turret.recoil_out_ticks)?;
        tt.set("recoil_return_ticks", turret.recoil_return_ticks)?;
        tt.set("barrel_x_px", turret.barrel_x_px)?;
        tt.set("barrel_y_px", turret.barrel_y_px)?;
        tt.set("barrel_odd_dx_px", turret.barrel_odd_dx_px)?;
        tt.set("barrel_height_px", turret.barrel_height_px)?;
        tt.set("y_axis_scaling", turret.y_axis_scaling)?;
        tt.set(
            "warmup_shoot_delay_transfer",
            turret.warmup_shoot_delay_transfer,
        )?;
        tt.set("warmup_calldown_rate", turret.warmup_calldown_rate)?;
        tt.set("reload_ticks", turret.reload_ticks)?;
        tt.set("reload_seconds", turret.reload_seconds)?;
        tt.set("reload_delay_ticks_f32", turret.reload_delay_ticks_f32)?;
        tt.set("deployed_delay_ticks_f32", turret.deployed_delay_ticks_f32)?;
        tt.set("aim_offset_spread", turret.aim_offset_spread)?;
        tt.set("is_main_nano_turret", turret.is_main_nano_turret)?;
        tt.set("submerged_weapon", turret.submerged_weapon.as_deref())?;
        turrets_tbl.raw_set(idx + 1, tt)?;
    }
    tbl.set("turrets", turrets_tbl)?;

    let vis = lua.create_table()?;
    if let Some(s) = &unit.visual.silhouette {
        vis.set("silhouette", s.as_str())?;
    }
    if let Some(c) = &unit.visual.primary_gunmetal {
        vis.set("primary_gunmetal", color_to_lua(lua, c)?)?;
    }
    if let Some(c) = &unit.visual.secondary_plate {
        vis.set("secondary_plate", color_to_lua(lua, c)?)?;
    }
    if let Some(c) = &unit.visual.neon_accent {
        vis.set("neon_accent", color_to_lua(lua, c)?)?;
    }
    if let Some(e) = unit.visual.emissive_intensity {
        vis.set("emissive_intensity", e)?;
    }
    if let Some(t) = &unit.visual.trail_style {
        vis.set("trail_style", t.as_str())?;
    }
    if let Some(i) = &unit.visual.strategic_icon {
        vis.set("strategic_icon", i.as_str())?;
    }
    if let Some(sc) = unit.visual.scale {
        vis.set("scale", sc)?;
    }
    if let Some(sp) = &unit.visual.sprite {
        vis.set("sprite", sp.as_str())?;
    }
    tbl.set("visual", vis)?;
    unit_traits_to_lua(lua, &tbl, unit)?;
    Ok(tbl)
}

#[allow(clippy::too_many_lines)]
fn unit_traits_to_lua(lua: &Lua, tbl: &Table, unit: &UnitDraft) -> mlua::Result<()> {
    tbl.set("behavior", unit.behavior.as_deref())?;
    tbl.set(
        "extraction_milli_hp_per_tick",
        unit.extraction_milli_hp_per_tick,
    )?;
    tbl.set("upgrade_rate", unit.upgrade_rate)?;
    if let Some(s) = &unit.sprite {
        tbl.set("sprite", s.as_str())?;
    }
    if let Some(s) = &unit.role {
        tbl.set("role", s.as_str())?;
    }
    if let Some(v) = unit.is_structure {
        tbl.set("is_structure", v)?;
    }
    if let Some(size) = unit.footprint_tiles {
        tbl.set("footprint_tiles", lua.create_sequence_from(size)?)?;
    }
    if let Some(anchor) = unit.footprint_anchor {
        tbl.set("footprint_anchor", lua.create_sequence_from(anchor)?)?;
    }
    if let Some(origin) = unit.origin_half_tiles {
        tbl.set("origin_half_tiles", lua.create_sequence_from(origin)?)?;
    }
    if let Some(padding) = unit.construction_padding {
        tbl.set("construction_padding", lua.create_sequence_from(padding)?)?;
    }
    if let Some(v) = unit.requires_resource_node {
        tbl.set("requires_resource_node", v)?;
    }
    if let Some(v) = unit.income_per_sec {
        tbl.set("income_per_sec", v)?;
    }
    tbl.set("declared_price", unit.declared_price)?;
    if let Some(v) = unit.cumulative_cost {
        tbl.set("cumulative_cost", v)?;
    }
    if let Some(list) = &unit.can_build {
        tbl.set("can_build", string_vec_to_lua(lua, list)?)?;
    }
    if let Some(list) = &unit.can_produce {
        tbl.set("can_produce", string_vec_to_lua(lua, list)?)?;
    }
    if !unit.upgrade_to.is_empty() {
        tbl.set("upgrade_to", string_vec_to_lua(lua, &unit.upgrade_to)?)?;
    }
    if let Some(s) = &unit.revert_to {
        tbl.set("revert_to", s.as_str())?;
    }
    if let Some(v) = unit.revert_refund_pct {
        tbl.set("revert_refund_pct", v)?;
    }
    if let Some(v) = unit.build_power {
        tbl.set("build_power", v)?;
    }
    if let Some(v) = unit.build_power_pct {
        tbl.set("build_power_pct", v)?;
    }
    if let Some(v) = unit.build_range {
        tbl.set("build_range", v)?;
    }
    if let Some(v) = unit.can_reclaim {
        tbl.set("can_reclaim", v)?;
    }
    if let Some(v) = unit.can_build_nuke {
        tbl.set("can_build_nuke", v)?;
    }
    if let Some(v) = unit.repair_per_sec {
        tbl.set("repair_per_sec", v)?;
    }
    if let Some(v) = unit.self_repair_per_sec {
        tbl.set("self_repair_per_sec", v)?;
    }
    if let Some(v) = unit.shield_regen_per_sec {
        tbl.set("shield_regen_per_sec", v)?;
    }
    if let Some(v) = unit.shield_regen_delay_ticks {
        tbl.set("shield_regen_delay_ticks", v)?;
    }
    if let Some(v) = unit.shield_regen_delay_seconds {
        tbl.set("shield_regen_delay_seconds", v)?;
    }
    if let Some(v) = unit.max_energy {
        tbl.set("max_energy", v)?;
    }
    if let Some(v) = unit.energy_regen {
        tbl.set("energy_regen", v)?;
    }
    if let Some(v) = unit.needs_full_recharge {
        tbl.set("needs_full_recharge", v)?;
    }
    if let Some(v) = unit.production_speed_mult {
        tbl.set("production_speed_mult", v)?;
    }
    if let Some(v) = unit.embark_on_produce {
        tbl.set("embark_on_produce", v)?;
    }
    if let Some(v) = unit.over_cliff {
        tbl.set("over_cliff", v)?;
    }
    if let Some(v) = unit.can_submerge {
        tbl.set("can_submerge", v)?;
    }
    if let Some(v) = unit.starts_submerged {
        tbl.set("starts_submerged", v)?;
    }
    if let Some(v) = unit.submerged_only {
        tbl.set("submerged_only", v)?;
    }
    if let Some(v) = unit.water_speed {
        tbl.set("water_speed", v)?;
    }
    if let Some(v) = unit.submerged_speed {
        tbl.set("submerged_speed", v)?;
    }
    if let Some(v) = unit.submerged_range {
        tbl.set("submerged_range", v)?;
    }
    if let Some(v) = unit.transport_capacity {
        tbl.set("transport_capacity", v)?;
    }
    if let Some(v) = unit.transport_slot_cost {
        tbl.set("transport_slot_cost", v)?;
    }
    if !unit.transport_allowed_domains.is_empty() {
        tbl.set(
            "transport_allowed_domains",
            string_vec_to_lua(lua, &unit.transport_allowed_domains)?,
        )?;
    }
    if let Some(v) = unit.kill_passengers_on_death {
        tbl.set("kill_passengers_on_death", v)?;
    }
    if let Some(v) = unit.passenger_heal_per_sec {
        tbl.set("passenger_heal_per_sec", v)?;
    }
    if let Some(v) = unit.stealth {
        tbl.set("stealth", v)?;
        tbl.set("is_stealth", v)?;
    }
    if let Some(v) = unit.detects_stealth_range {
        tbl.set("detects_stealth_range", v)?;
    }
    if let Some(v) = unit.radar_range {
        tbl.set("radar_range", v)?;
    }
    if let Some(v) = unit.can_deploy {
        tbl.set("can_deploy", v)?;
    }
    if let Some(v) = unit.deploy_ticks {
        tbl.set("deploy_ticks", v)?;
    }
    if let Some(v) = unit.deploy_seconds {
        tbl.set("deploy_seconds", v)?;
    }
    if let Some(v) = unit.undeploy_ticks {
        tbl.set("undeploy_ticks", v)?;
    }
    if let Some(v) = unit.undeploy_seconds {
        tbl.set("undeploy_seconds", v)?;
    }
    if let Some(v) = unit.deployed_max_shield {
        tbl.set("deployed_max_shield", v)?;
    }
    if let Some(v) = unit.deployed_range_bonus {
        tbl.set("deployed_range_bonus", v)?;
    }
    if let Some(v) = unit.deployed_reload_mult_pct {
        tbl.set("deployed_reload_mult_pct", v)?;
    }
    if let Some(v) = unit.nuke_on_death {
        tbl.set("nuke_on_death", v)?;
    }
    if let Some(v) = unit.auto_repair_aura {
        tbl.set("auto_repair_aura", v)?;
    }
    if let Some(v) = unit.max_module_slots {
        tbl.set("max_module_slots", v)?;
    }
    if let Some(v) = unit.tech_tier {
        tbl.set("tech_tier", v)?;
    }
    if let Some(v) = unit.sell_refund_pct {
        tbl.set("sell_refund_pct", v)?;
    }
    if let Some(v) = unit.is_fixed_wing {
        tbl.set("is_fixed_wing", v)?;
    }
    if let Some(v) = unit.has_rotor {
        tbl.set("has_rotor", v)?;
    }
    if let Some(v) = unit.is_bomber_overflight {
        tbl.set("is_bomber_overflight", v)?;
    }
    if let Some(v) = unit.speed_scale {
        tbl.set("speed_scale", v)?;
    }
    if let Some(v) = unit.starter_unit_only {
        tbl.set("starter_unit_only", v)?;
    }
    if let Some(ld) = &unit.laser_defense {
        let t = lua.create_table()?;
        t.set("radius", ld.radius)?;
        t.set("max_energy", ld.max_energy)?;
        t.set("energy_per_shot", ld.energy_per_shot)?;
        t.set("recharge_per_sec", ld.recharge_per_sec)?;
        t.set("needs_full_recharge", ld.needs_full_recharge)?;
        if let Some(v) = ld.max_energy_micros {
            t.set("max_energy_micros", v)?;
        }
        if let Some(v) = ld.energy_per_shot_micros {
            t.set("energy_per_shot_micros", v)?;
        }
        if let Some(v) = ld.recharge_per_tick_micros {
            t.set("recharge_per_tick_micros", v)?;
        }
        if let Some(v) = ld.offset_x_px {
            t.set("offset_x_px", v)?;
        }
        if let Some(v) = ld.offset_y_px {
            t.set("offset_y_px", v)?;
        }
        if let Some(v) = ld.barrel_px {
            t.set("barrel_px", v)?;
        }
        tbl.set("laser_defense", t)?;
    }
    if let Some(ns) = &unit.nuke_spec {
        let t = lua.create_table()?;
        t.set("build_cost", ns.build_cost)?;
        if let Some(bt) = ns.build_ticks {
            t.set("build_ticks", bt)?;
        }
        if let Some(bs) = ns.build_seconds {
            t.set("build_seconds", bs)?;
        }
        t.set("max_stored", ns.max_stored)?;
        t.set("core_damage", ns.core_damage)?;
        t.set("splash_damage", ns.splash_damage)?;
        t.set("splash_radius", ns.splash_radius)?;
        t.set("launch_speed", ns.launch_speed)?;
        t.set("acceleration", ns.acceleration)?;
        t.set("max_speed", ns.max_speed)?;
        t.set("move_height", ns.move_height)?;
        t.set("apex", ns.apex)?;
        if let Some(mr) = ns.min_range {
            t.set("min_range", mr)?;
        }
        tbl.set("nuke_spec", t)?;
    }
    if let Some(an) = &unit.anti_nuke_spec {
        let t = lua.create_table()?;
        t.set("build_cost", an.build_cost)?;
        if let Some(bt) = an.build_ticks {
            t.set("build_ticks", bt)?;
        }
        if let Some(bs) = an.build_seconds {
            t.set("build_seconds", bs)?;
        }
        t.set("max_stored", an.max_stored)?;
        t.set("intercept_radius", an.intercept_radius)?;
        t.set("interceptor_speed", an.interceptor_speed)?;
        t.set("launch_speed", an.launch_speed)?;
        t.set("acceleration", an.acceleration)?;
        t.set("move_height", an.move_height)?;
        t.set("apex", an.apex)?;
        t.set("min_height", an.min_height)?;
        if let Some(tr) = an.target_intercept_radius {
            t.set("target_intercept_radius", tr)?;
        }
        tbl.set("anti_nuke_spec", t)?;
    }
    tbl.set("armour", unit.armour)?;
    if let Some(v) = unit.armour_min_damage_to_keep {
        tbl.set("armour_min_damage_to_keep", v)?;
    }
    if let Some(v) = unit.can_build_structures {
        tbl.set("can_build_structures", v)?;
    }
    if let Some(v) = unit.death_explosion_damage {
        tbl.set("death_explosion_damage", v)?;
    }
    if let Some(v) = unit.death_explosion_radius {
        tbl.set("death_explosion_radius", v)?;
    }
    if let Some(v) = unit.death_explosion_friendly_fire {
        tbl.set("death_explosion_friendly_fire", v)?;
    }
    if let Some(v) = unit.nuke_on_death_damage {
        tbl.set("nuke_on_death_damage", v)?;
    }
    if let Some(v) = unit.nuke_on_death_radius {
        tbl.set("nuke_on_death_radius", v)?;
    }
    if let Some(v) = unit.nuke_on_death_disable_when_no_nuke {
        tbl.set("nuke_on_death_disable_when_no_nuke", v)?;
    }
    if let Some(v) = unit.energy_regen_when_recharging_per_sec {
        tbl.set("energy_regen_when_recharging_per_sec", v)?;
    }
    if let Some(v) = unit.energy_decay_kills_unit {
        tbl.set("energy_decay_kills_unit", v)?;
    }
    if let Some(v) = unit.deployed_shield_regen_per_sec {
        tbl.set("deployed_shield_regen_per_sec", v)?;
    }
    if let Some(v) = unit.laser_defense_only_when_deployed {
        tbl.set("laser_defense_only_when_deployed", v)?;
    }
    if let Some(v) = unit.can_attack_land_while_flying {
        tbl.set("can_attack_land_while_flying", v)?;
    }
    if let Some(v) = unit.sandbox_only {
        tbl.set("sandbox_only", v)?;
    }
    if let Some(v) = unit.max_damage_per_hit {
        tbl.set("max_damage_per_hit", v)?;
    }
    if let Some(v) = unit.land_on_ground {
        tbl.set("land_on_ground", v)?;
    }
    tbl.set("show_in_editor", unit.show_in_editor)?;
    tbl.set("tech_level", unit.tech_level)?;
    tbl.set("reclaim_price", unit.reclaim_price)?;
    tbl.set("extractor_branch", unit.extractor_branch.as_deref())?;
    tbl.set("direct_build_time_seconds", unit.direct_build_time_seconds)?;
    tbl.set("revert_refund", unit.revert_refund)?;
    tbl.set("is_builder_for_victory", unit.is_builder_for_victory)?;
    tbl.set("can_force_nano_build", unit.can_force_nano_build)?;
    tbl.set("produces_deployed", unit.produces_deployed)?;
    tbl.set("move_acceleration", unit.move_acceleration)?;
    tbl.set("move_deceleration", unit.move_deceleration)?;
    tbl.set("target_height", unit.target_height)?;
    tbl.set("steering_model", unit.steering_model.as_deref())?;
    tbl.set("contact_mass", unit.contact_mass)?;
    tbl.set("extra_exit_ticks", unit.extra_exit_ticks)?;
    tbl.set("vertical_flight", unit.vertical_flight)?;
    tbl.set("display_height", unit.display_height)?;
    tbl.set("move_sliding_mode", unit.move_sliding_mode)?;
    tbl.set("dive_model", unit.dive_model.as_deref())?;
    tbl.set(
        "requires_liftoff_before_move",
        unit.requires_liftoff_before_move,
    )?;
    tbl.set("starts_landed_over_land", unit.starts_landed_over_land)?;
    let mounts = lua.create_table()?;
    for (k, v) in &unit.module_weapons {
        mounts.set(k.as_str(), v.as_str())?;
    }
    tbl.set("module_weapons", mounts)?;
    tbl.set("production_time_ticks", unit.production_time_ticks)?;
    tbl.set("revert_ticks", unit.revert_ticks)?;
    if let Some(ref names) = unit.force_nano_build_units {
        tbl.set("force_nano_build_units", string_vec_to_lua(lua, names)?)?;
    }
    if let Some(ref names) = unit.produces_deployed_units {
        tbl.set("produces_deployed_units", string_vec_to_lua(lua, names)?)?;
    }
    tbl.set("reclaim_power_pct", unit.reclaim_power_pct)?;
    tbl.set("nano_warmup_ticks", unit.nano_warmup_ticks)?;
    tbl.set(
        "nano_requires_body_alignment",
        unit.nano_requires_body_alignment,
    )?;
    tbl.set("deployed_build_power", unit.deployed_build_power)?;
    tbl.set("deployed_build_range", unit.deployed_build_range)?;
    tbl.set("deployed_repair_per_sec", unit.deployed_repair_per_sec)?;
    tbl.set("deployed_radius", unit.deployed_radius)?;
    tbl.set("deploy_uses_factory_speed", unit.deploy_uses_factory_speed)?;
    tbl.set(
        "sight_range_while_not_built",
        unit.sight_range_while_not_built,
    )?;
    tbl.set(
        "laser_defense_cooldown_ticks",
        unit.laser_defense_cooldown_ticks,
    )?;
    tbl.set(
        "laser_defense_recharge_ticks",
        unit.laser_defense_recharge_ticks,
    )?;
    tbl.set("transport_requires_water", unit.transport_requires_water)?;
    tbl.set(
        "transport_forbids_water_unload",
        unit.transport_forbids_water_unload,
    )?;
    tbl.set(
        "embark_on_produce_when_submerged",
        unit.embark_on_produce_when_submerged,
    )?;
    tbl.set("auto_dives_on_spawn", unit.auto_dives_on_spawn)?;
    tbl.set(
        "water_turn_rate_deg_per_sec",
        unit.water_turn_rate_deg_per_sec,
    )?;
    tbl.set(
        "submerged_turn_rate_deg_per_sec",
        unit.submerged_turn_rate_deg_per_sec,
    )?;
    tbl.set("lateral_drag_q8", unit.lateral_drag_q8)?;
    tbl.set("min_airspeed_ratio_q8", unit.min_airspeed_ratio_q8)?;
    tbl.set("max_attack_range_px", unit.max_attack_range_px)?;
    tbl.set("is_melee", unit.is_melee)?;
    tbl.set("builtin_building_contact", unit.builtin_building_contact)?;
    tbl.set("turret_multi_targeting", unit.turret_multi_targeting)?;
    tbl.set("is_fixed_firing", unit.is_fixed_firing)?;
    tbl.set("advance_rng_on_discharge", unit.advance_rng_on_discharge)?;
    tbl.set("advance_rng_on_projectile", unit.advance_rng_on_projectile)?;
    tbl.set(
        "can_attack_not_touching_water",
        unit.can_attack_not_touching_water,
    )?;
    tbl.set(
        "death_explosion_expand_ticks",
        unit.death_explosion_expand_ticks,
    )?;
    tbl.set("ui_target_radius_px", unit.ui_target_radius_px)?;
    tbl.set("ai_upgrade_priority", unit.ai_upgrade_priority)?;
    tbl.set("melee_engage_range_px", unit.melee_engage_range_px)?;
    if !unit.cargo_tags.is_empty() {
        tbl.set("cargo_tags", string_vec_to_lua(lua, &unit.cargo_tags)?)?;
    }
    if let Some(ref policy) = unit.cargo_policy {
        tbl.set("cargo_policy", cargo_policy_to_lua(lua, policy)?)?;
    }
    if let Some(ref policy) = unit.submerged_cargo_policy {
        tbl.set("submerged_cargo_policy", cargo_policy_to_lua(lua, policy)?)?;
    }
    Ok(())
}

fn cargo_movement_to_str(m: CargoMovement) -> &'static str {
    match m {
        CargoMovement::Land => "land",
        CargoMovement::Hover => "hover",
        CargoMovement::Amphibious => "amphibious",
        CargoMovement::Water => "water",
        CargoMovement::Air => "air",
        CargoMovement::OverCliff => "over_cliff",
        CargoMovement::OverCliffWater => "over_cliff_water",
    }
}

fn cargo_policy_to_lua(lua: &Lua, policy: &CargoPolicyProto) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    if !policy.required_tags.is_empty() {
        tbl.set(
            "required_tags",
            string_vec_to_lua(lua, &policy.required_tags)?,
        )?;
    }
    if !policy.movements.is_empty() {
        let movs = lua.create_table_with_capacity(policy.movements.len(), 0)?;
        for (idx, &m) in policy.movements.iter().enumerate() {
            movs.raw_set(idx + 1, cargo_movement_to_str(m))?;
        }
        tbl.set("movements", movs)?;
    }
    tbl.set("block_air_water", policy.block_air_water)?;
    tbl.set("block_carriers", policy.block_carriers)?;
    tbl.set("capacity", policy.capacity)?;
    tbl.set("slot_cost", policy.slot_cost)?;
    Ok(tbl)
}

#[expect(
    clippy::too_many_lines,
    reason = "serializes all declarative WeaponDraft fields to a Luau patch table"
)]
fn weapon_to_lua(lua: &Lua, weapon: &WeaponDraft) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    tbl.set("weapon_class", weapon.weapon_class.as_deref())?;
    tbl.set("battery", weapon.battery.as_deref())?;
    tbl.set("barrel_px", weapon.barrel_px)?;
    tbl.set("pivot_px", weapon.pivot_px)?;
    tbl.set("rear_pivot_px", weapon.rear_pivot_px)?;
    tbl.set("lateral_px", weapon.lateral_px)?;
    tbl.set("mirrored_mounts", weapon.mirrored_mounts)?;
    tbl.set("aim_accel_tenths", weapon.aim_accel_tenths)?;
    tbl.set("code_name", weapon.code_name.as_str())?;
    tbl.set("source_mod", weapon.source_mod.as_str())?;
    tbl.set("kind", weapon.kind.as_str())?;
    tbl.set("damage", weapon.damage)?;
    tbl.set("splash_radius", weapon.splash_radius)?;
    tbl.set("range", weapon.range)?;
    if let Some(r) = weapon.reload_ticks {
        tbl.set("reload_ticks", r)?;
    }
    if let Some(r) = weapon.reload_seconds {
        tbl.set("reload_seconds", r)?;
    }
    tbl.set("projectile_speed", weapon.projectile_speed)?;
    tbl.set(
        "can_target_domains",
        string_vec_to_lua(lua, &weapon.can_target_domains)?,
    )?;

    let vis = lua.create_table()?;
    if let Some(s) = &weapon.visual.style {
        vis.set("style", s.as_str())?;
    }
    if let Some(c) = &weapon.visual.neon_glow {
        vis.set("neon_glow", color_to_lua(lua, c)?)?;
    }
    if let Some(c) = &weapon.visual.core_color {
        vis.set("core_color", color_to_lua(lua, c)?)?;
    }
    if let Some(c) = &weapon.visual.muzzle_flash {
        vis.set("muzzle_flash", color_to_lua(lua, c)?)?;
    }
    if let Some(c) = &weapon.visual.impact_ring {
        vis.set("impact_ring", color_to_lua(lua, c)?)?;
    }
    if let Some(w) = weapon.visual.trail_width {
        vis.set("trail_width", w)?;
    }
    if let Some(e) = weapon.visual.emissive_intensity {
        vis.set("emissive_intensity", e)?;
    }
    if let Some(sfx) = &weapon.visual.sfx {
        vis.set("sfx", sfx.as_str())?;
    }
    tbl.set("visual", vis)?;
    weapon_traits_to_lua(&tbl, weapon)?;
    tbl.set("area_radius_from_edge", weapon.area_radius_from_edge)?;
    tbl.set("secondary_splash_radius", weapon.secondary_splash_radius)?;
    tbl.set("emitters", emitters_to_lua(lua, weapon)?)?;
    tbl.set("target_ground_spread_px", weapon.target_ground_spread_px)?;
    tbl.set("speed_spread", weapon.speed_spread)?;
    tbl.set("tracks_live_target", weapon.tracks_live_target)?;
    tbl.set("auto_retarget_on_dead", weapon.auto_retarget_on_dead)?;
    tbl.set(
        "mount_turn_rate_deg_per_sec",
        weapon.mount_turn_rate_deg_per_sec,
    )?;
    tbl.set("salvo_stagger_ticks", weapon.salvo_stagger_ticks.as_deref())?;
    tbl.set("energy_per_salvo_shot", weapon.energy_per_salvo_shot)?;
    tbl.set("continuous_ramping_beam", weapon.continuous_ramping_beam)?;
    tbl.set("range_in_pixels", weapon.range_in_pixels)?;
    tbl.set(
        "requires_shooter_submerged",
        weapon.requires_shooter_submerged,
    )?;
    tbl.set(
        "requires_shooter_surfaced",
        weapon.requires_shooter_surfaced,
    )?;
    tbl.set("warmup_ticks", weapon.warmup_ticks)?;
    tbl.set(
        "split_target_ground_spread_px",
        weapon.split_target_ground_spread_px,
    )?;
    if let Some(flight) = weapon.flight {
        let ft = lua.create_table()?;
        ft.set("initial_speed", flight.initial_speed)?;
        ft.set("muzzle_offset_tiles", flight.muzzle_offset_tiles)?;
        ft.set("vertical_speed_px", flight.vertical_speed_px)?;
        ft.set("gravity_px", flight.gravity_px)?;
        ft.set("max_speed", flight.max_speed)?;
        ft.set("acceleration", flight.acceleration)?;
        ft.set("turn_rate_deg_per_tick", flight.turn_rate_deg_per_tick)?;
        ft.set("ballistic_apex_tiles", flight.ballistic_apex_tiles)?;
        ft.set(
            "ballistic_descent_radius_tiles",
            flight.ballistic_descent_radius_tiles,
        )?;
        ft.set("launch_delay_ticks", flight.launch_delay_ticks)?;
        ft.set("life_ticks", flight.life_ticks)?;
        ft.set("delay_move_height_tiles", flight.delay_move_height_tiles)?;
        ft.set("fixed_arc_rate_px", flight.fixed_arc_rate_px)?;
        ft.set("true_gravity_px", flight.true_gravity_px)?;
        ft.set("turn_when_near_deg", flight.turn_when_near_deg)?;
        ft.set("wobble_amplitude_px", flight.wobble_amplitude_px)?;
        ft.set("wobble_period_ticks", flight.wobble_period_ticks)?;
        ft.set("target_ground", flight.target_ground)?;
        tbl.set("flight", ft)?;
    }
    tbl.set(
        "area_hit_underwater_always",
        weapon.area_hit_underwater_always,
    )?;
    tbl.set(
        "area_domain",
        weapon.area_domain.map(|d| match d {
            rw_types::AreaDamageDomain::MatchHeight => "match_height",
            rw_types::AreaDamageDomain::Surface => "surface",
            rw_types::AreaDamageDomain::Both => "both",
        }),
    )?;
    tbl.set("reload_delay_ticks_f32", weapon.reload_delay_ticks_f32)?;
    tbl.set(
        "origin",
        weapon.origin.map(|o| match o {
            rw_types::WeaponOrigin::Turret => "turret",
            rw_types::WeaponOrigin::HullForward => "hull_forward",
            rw_types::WeaponOrigin::Center => "center",
        }),
    )?;
    tbl.set("copy_aim_offset", weapon.copy_aim_offset)?;
    tbl.set(
        "spawn_on_expiry_weapon",
        weapon.spawn_on_expiry_weapon.as_deref(),
    )?;
    tbl.set("instant_reuse_last", weapon.instant_reuse_last)?;
    tbl.set(
        "instant_reuse_last_change_aim",
        weapon.instant_reuse_last_change_aim,
    )?;
    tbl.set("move_with_parent", weapon.move_with_parent)?;
    tbl.set("sweep_offset_px", weapon.sweep_offset_px)?;
    tbl.set(
        "sweep_offset_from_target_radius",
        weapon.sweep_offset_from_target_radius,
    )?;
    tbl.set("sweep_speed", weapon.sweep_speed)?;
    Ok(tbl)
}

fn emitters_to_lua(lua: &Lua, weapon: &WeaponDraft) -> mlua::Result<Table> {
    let emitters = lua.create_table_with_capacity(weapon.emitters.len(), 0)?;
    for (idx, emitter) in weapon.emitters.iter().enumerate() {
        let offset = lua.create_table()?;
        offset.set("forward_px", emitter.forward_px)?;
        offset.set("lateral_px", emitter.lateral_px)?;
        emitters.raw_set(idx + 1, offset)?;
    }
    Ok(emitters)
}

fn weapon_traits_to_lua(tbl: &Table, weapon: &WeaponDraft) -> mlua::Result<()> {
    if let Some(sfx) = &weapon.sfx {
        tbl.set("sfx", sfx.as_str())?;
    }
    if let Some(v) = weapon.salvo_count {
        tbl.set("salvo_count", v)?;
    }
    if let Some(v) = weapon.min_range {
        tbl.set("min_range", v)?;
    }
    if let Some(v) = weapon.shield_pierce_pct {
        tbl.set("shield_pierce_pct", v)?;
    }
    if let Some(v) = weapon.building_damage_mult_pct {
        tbl.set("building_damage_mult_pct", v)?;
    }
    if let Some(v) = weapon.shield_damage_mult_pct {
        tbl.set("shield_damage_mult_pct", v)?;
    }
    if let Some(v) = weapon.deflectable {
        tbl.set("deflectable", v)?;
    }
    if let Some(v) = weapon.deflection_cost {
        tbl.set("deflection_cost", v)?;
    }
    if let Some(v) = weapon.hits_submerged {
        tbl.set("hits_submerged", v)?;
    }
    if let Some(v) = weapon.hits_submerged_only_when_submerged {
        tbl.set("hits_submerged_only_when_submerged", v)?;
    }
    if let Some(v) = weapon.requires_shooter_in_water {
        tbl.set("requires_shooter_in_water", v)?;
    }
    if let Some(v) = weapon.splash_hits_all_domains {
        tbl.set("splash_hits_all_domains", v)?;
    }
    if let Some(v) = weapon.homing_turn_rate {
        tbl.set("homing_turn_rate", v)?;
    }
    if let Some(v) = weapon.ramped_reload_ticks {
        tbl.set("ramped_reload_ticks", v)?;
    }
    if let Some(v) = weapon.ramped_reload_seconds {
        tbl.set("ramped_reload_seconds", v)?;
    }
    if let Some(v) = weapon.energy_per_shot {
        tbl.set("energy_per_shot", v)?;
    }
    if let Some(v) = weapon.is_lightning {
        tbl.set("is_lightning", v)?;
    }
    if let Some(v) = weapon.flame_cone {
        tbl.set("flame_cone", v)?;
    }
    tbl.set("armour_ignore_amount", weapon.armour_ignore_amount)?;
    if let Some(v) = weapon.area_damage_no_falloff {
        tbl.set("area_damage_no_falloff", v)?;
    }
    if let Some(v) = weapon.shield_defection_mult_pct {
        tbl.set("shield_defection_mult_pct", v)?;
    }
    if let Some(v) = weapon.splash_damage {
        tbl.set("splash_damage", v)?;
    }
    if let Some(v) = weapon.submerged_target_only {
        tbl.set("submerged_target_only", v)?;
    }
    if let Some(v) = weapon.friendly_fire {
        tbl.set("friendly_fire", v)?;
    }
    Ok(())
}

fn ability_to_lua(lua: &Lua, ability: &AbilityDraft) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    tbl.set("code_name", ability.code_name.as_str())?;
    tbl.set("source_mod", ability.source_mod.as_str())?;
    if let Some(c) = ability.cooldown_ticks {
        tbl.set("cooldown_ticks", c)?;
    }
    if let Some(c) = ability.cooldown_seconds {
        tbl.set("cooldown_seconds", c)?;
    }
    tbl.set("energy_cost", ability.energy_cost)?;
    tbl.set("range", ability.range)?;
    tbl.set("range_in_pixels", ability.range_in_pixels)?;
    tbl.set("effect_amount", ability.effect_amount)?;
    tbl.set("effect_radius", ability.effect_radius)?;
    tbl.set("shield_damage_mult_pct", ability.shield_damage_mult_pct)?;
    tbl.set("effect", ability.effect.as_deref())?;
    tbl.set("transform_target", ability.transform_target.as_deref())?;
    tbl.set("build_speed_rate", ability.build_speed_rate)?;
    tbl.set("boost_speed_mult", ability.boost_speed_mult)?;
    tbl.set(
        "boost_turn_rate_deg_per_tick",
        ability.boost_turn_rate_deg_per_tick,
    )?;
    tbl.set(
        "boost_energy_drain_per_tick",
        ability.boost_energy_drain_per_tick,
    )?;
    tbl.set("blink_install_ticks", ability.blink_install_ticks)?;
    tbl.set("blink_cast_ticks", ability.blink_cast_ticks)?;
    tbl.set("blink_range_tiles", ability.blink_range_tiles)?;
    tbl.set("spawn_unit", ability.spawn_unit.as_deref())?;
    tbl.set("spawn_count", ability.spawn_count)?;
    tbl.set("cast_ticks", ability.cast_ticks)?;
    Ok(tbl)
}

fn game_mode_to_lua(lua: &Lua, mode: &GameModeDraft) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    tbl.set("code_name", mode.code_name.as_str())?;
    tbl.set("source_mod", mode.source_mod.as_str())?;
    if let Some(name) = &mode.display_name {
        tbl.set("display_name", name.as_str())?;
    }
    tbl.set("description", mode.description.as_str())?;
    tbl.set("starting_credits", mode.starting_credits)?;
    tbl.set("income_multiplier_pct", mode.income_multiplier_pct)?;
    tbl.set("fog_of_war", mode.fog_of_war)?;
    if let Some(ref fm) = mode.fog_mode {
        tbl.set("fog_mode", fm.as_str())?;
    }
    tbl.set("nukes_enabled", mode.nukes_enabled)?;
    tbl.set("max_players", mode.max_players)?;
    tbl.set("tech_level_cap", mode.tech_level_cap)?;
    tbl.set("win_condition", mode.win_condition.as_str())?;
    let extra = lua.create_table()?;
    for (k, v) in &mode.extra_rules {
        extra.set(k.as_str(), v.as_str())?;
    }
    tbl.set("extra_rules", extra)?;
    tbl.set("is_sandbox", mode.is_sandbox)?;
    tbl.set("allow_nukes", mode.allow_nukes)?;
    tbl.set("experimental_wars", mode.experimental_wars)?;
    tbl.set("allow_no_hq_start", mode.allow_no_hq_start)?;
    Ok(tbl)
}

fn validate_new_patch_key(
    mod_id: &str,
    key: &str,
    kind: &'static str,
    table_ctx: &str,
) -> Result<(), ModError> {
    let trimmed = key.trim();
    if trimmed.is_empty() || trimmed != key {
        return Err(ModError::InvalidValue {
            context: format!("{table_ctx}['{key}']"),
            message: format!(
                "{kind} code_name must not be empty or have surrounding whitespace; expected '{mod_id}:<name>'"
            ),
        });
    }
    let Some((owner, local)) = key.split_once(':') else {
        return Err(ModError::InvalidValue {
            context: format!("{table_ctx}['{key}']"),
            message: format!("malformed {kind} code_name '{key}'; expected '{mod_id}:<name>'"),
        });
    };
    if owner.is_empty()
        || local.is_empty()
        || local.contains(':')
        || local.chars().any(char::is_whitespace)
    {
        return Err(ModError::InvalidValue {
            context: format!("{table_ctx}['{key}']"),
            message: format!("malformed {kind} code_name '{key}'; expected '{mod_id}:<name>'"),
        });
    }
    if owner != mod_id {
        return Err(ModError::InvalidValue {
            context: format!("{table_ctx}['{key}']"),
            message: format!(
                "mod '{mod_id}' cannot declare new {kind} '{key}' in foreign namespace '{owner}'"
            ),
        });
    }
    Ok(())
}

fn deserialize_drafts_from_lua(
    rctx: &LuaReadCtx<'_>,
    data: &Table,
    original: &PrototypeDrafts,
) -> Result<PrototypeDrafts, ModError> {
    let mut out = PrototypeDrafts::default();

    if let Some(units_tbl) = get_opt_table(rctx, data, "units", "data.units")? {
        for (_, key_val, entry_val) in
            sorted_table_entries_bounded(&units_tbl, MAX_PATCH_PROTOTYPES_PER_KIND)
                .map_err(|e| rctx.map_lua_err(String::from("data.units"), &e))?
        {
            rctx.charge_host_bytes(PATCH_ITEM_OVERHEAD_BYTES)?;
            let key = expect_string(rctx, &key_val, "data.units key")?;
            let orig = original.units.get(&key);
            if orig.is_none() {
                validate_new_patch_key(rctx.mod_id, &key, "unit", "data.units")?;
            }
            let entry = expect_table(&entry_val, &format!("data.units['{key}']"))?;
            let unit = unit_from_lua(rctx, &key, &entry, orig)?;
            out.units.insert(key, unit);
        }
    }

    if let Some(weapons_tbl) = get_opt_table(rctx, data, "weapons", "data.weapons")? {
        for (_, key_val, entry_val) in
            sorted_table_entries_bounded(&weapons_tbl, MAX_PATCH_PROTOTYPES_PER_KIND)
                .map_err(|e| rctx.map_lua_err(String::from("data.weapons"), &e))?
        {
            rctx.charge_host_bytes(PATCH_ITEM_OVERHEAD_BYTES)?;
            let key = expect_string(rctx, &key_val, "data.weapons key")?;
            let orig = original.weapons.get(&key);
            if orig.is_none() {
                validate_new_patch_key(rctx.mod_id, &key, "weapon", "data.weapons")?;
            }
            let entry = expect_table(&entry_val, &format!("data.weapons['{key}']"))?;
            let weapon = weapon_from_lua(rctx, &key, &entry, orig)?;
            out.weapons.insert(key, weapon);
        }
    }

    if let Some(abilities_tbl) = get_opt_table(rctx, data, "abilities", "data.abilities")? {
        for (_, key_val, entry_val) in
            sorted_table_entries_bounded(&abilities_tbl, MAX_PATCH_PROTOTYPES_PER_KIND)
                .map_err(|e| rctx.map_lua_err(String::from("data.abilities"), &e))?
        {
            rctx.charge_host_bytes(PATCH_ITEM_OVERHEAD_BYTES)?;
            let key = expect_string(rctx, &key_val, "data.abilities key")?;
            let orig = original.abilities.get(&key);
            if orig.is_none() {
                validate_new_patch_key(rctx.mod_id, &key, "ability", "data.abilities")?;
            }
            let entry = expect_table(&entry_val, &format!("data.abilities['{key}']"))?;
            let ability = ability_from_lua(rctx, &key, &entry, orig)?;
            out.abilities.insert(key, ability);
        }
    }

    if let Some(modes_tbl) = get_opt_table(rctx, data, "game_modes", "data.game_modes")? {
        for (_, key_val, entry_val) in
            sorted_table_entries_bounded(&modes_tbl, MAX_PATCH_PROTOTYPES_PER_KIND)
                .map_err(|e| rctx.map_lua_err(String::from("data.game_modes"), &e))?
        {
            rctx.charge_host_bytes(PATCH_ITEM_OVERHEAD_BYTES)?;
            let key = expect_string(rctx, &key_val, "data.game_modes key")?;
            let orig = original.game_modes.get(&key);
            if orig.is_none() {
                validate_new_patch_key(rctx.mod_id, &key, "game_mode", "data.game_modes")?;
            }
            let entry = expect_table(&entry_val, &format!("data.game_modes['{key}']"))?;
            let mode = game_mode_from_lua(rctx, &key, &entry, orig)?;
            out.game_modes.insert(key, mode);
        }
    }

    Ok(out)
}

fn resolve_aliased_i32(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    primary: &str,
    alias: &str,
    orig_val: Option<i32>,
    default_val: Option<i32>,
    ctx: &str,
) -> Result<i32, ModError> {
    let p = get_opt_i32(rctx, tbl, primary, ctx)?;
    let a = get_opt_i32(rctx, tbl, alias, ctx)?;
    if let Some(orig) = orig_val {
        if let Some(av) = a
            && av != orig
        {
            return Ok(av);
        }
        if let Some(pv) = p
            && pv != orig
        {
            return Ok(pv);
        }
        return Ok(p.or(a).unwrap_or(orig));
    }
    if let Some(val) = a.or(p).or(default_val) {
        return Ok(val);
    }
    Err(ModError::InvalidValue {
        context: format!("{ctx}.{primary}"),
        message: format!("missing required integer field '{primary}' (or alias '{alias}')"),
    })
}

fn resolve_aliased_f64(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    primary: &str,
    alias: &str,
    orig_val: Option<f64>,
    default_val: f64,
    ctx: &str,
) -> Result<f64, ModError> {
    let p = get_opt_f64(rctx, tbl, primary, ctx)?;
    let a = get_opt_f64(rctx, tbl, alias, ctx)?;
    if let Some(orig) = orig_val {
        if let Some(av) = a
            && av.to_bits() != orig.to_bits()
        {
            return Ok(av);
        }
        if let Some(pv) = p
            && pv.to_bits() != orig.to_bits()
        {
            return Ok(pv);
        }
        return Ok(p.or(a).unwrap_or(orig));
    }
    Ok(a.or(p).unwrap_or(default_val))
}

fn resolve_opt_alias<T: Copy + PartialEq>(
    primary: Option<T>,
    alias: Option<T>,
    orig: Option<T>,
) -> Option<T> {
    match (primary, alias) {
        (Some(p), Some(a)) => {
            if orig == Some(p) {
                Some(a)
            } else {
                Some(p)
            }
        }
        (Some(p), None) => Some(p),
        (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

#[allow(clippy::too_many_lines)]
fn unit_from_lua(
    rctx: &LuaReadCtx<'_>,
    key: &str,
    tbl: &Table,
    orig: Option<&UnitDraft>,
) -> Result<UnitDraft, ModError> {
    let patching_mod = rctx.mod_id;
    let ctx = format!("data.units['{key}']");
    // Always preserve/restore the real owning `source_mod` (never trust Lua mutations of
    // `source_mod`, preventing isolation bypasses and asset-root hijacking).
    let source_mod = orig.map_or_else(|| patching_mod.to_owned(), |o| o.source_mod.clone());
    let display_name = get_opt_string(rctx, tbl, "display_name", &ctx)?;
    let move_domain =
        get_opt_string(rctx, tbl, "move_domain", &ctx)?.unwrap_or_else(|| String::from("land"));
    let max_hp = resolve_aliased_i32(
        rctx,
        tbl,
        "max_hp",
        "hp",
        orig.map(|o| o.max_hp),
        None,
        &ctx,
    )?;
    let max_shield = resolve_aliased_i32(
        rctx,
        tbl,
        "max_shield",
        "shield",
        orig.map(|o| o.max_shield),
        Some(0),
        &ctx,
    )?;
    let cost_credits = resolve_aliased_i32(
        rctx,
        tbl,
        "cost_credits",
        "cost",
        orig.map(|o| o.cost_credits),
        Some(0),
        &ctx,
    )?;
    let (build_time_ticks, build_time_seconds) = (
        get_opt_u32(rctx, tbl, "build_time_ticks", &ctx)?,
        get_opt_f64(rctx, tbl, "build_time_seconds", &ctx)?,
    );
    let move_speed = resolve_aliased_f64(
        rctx,
        tbl,
        "move_speed",
        "speed",
        orig.map(|o| o.move_speed),
        3.0,
        &ctx,
    )?;
    let (turn_rate_per_tick, turn_rate_deg_per_sec) = (
        get_opt_u16(rctx, tbl, "turn_rate_per_tick", &ctx)?,
        get_opt_f64(rctx, tbl, "turn_rate_deg_per_sec", &ctx)?,
    );
    let radius = get_opt_f64(rctx, tbl, "radius", &ctx)?.unwrap_or(0.75);
    let sight_range = get_opt_f64(rctx, tbl, "sight_range", &ctx)?.unwrap_or(14.0);
    let weapons = get_opt_string_vec(rctx, tbl, "weapons", &ctx)?;
    let abilities = get_opt_string_vec(rctx, tbl, "abilities", &ctx)?;

    let turrets = turrets_from_lua(rctx, tbl, &ctx)?;
    let visual = unit_visual_from_lua(rctx, tbl, &ctx)?;
    let (laser_defense, nuke_spec, anti_nuke_spec) = unit_specs_from_lua(rctx, tbl, orig, &ctx)?;
    let (shield_regen_delay_ticks, shield_regen_delay_seconds) = (
        get_opt_u32(rctx, tbl, "shield_regen_delay_ticks", &ctx)?,
        get_opt_f64(rctx, tbl, "shield_regen_delay_seconds", &ctx)?,
    );
    let (deploy_ticks, deploy_seconds) = (
        get_opt_u32(rctx, tbl, "deploy_ticks", &ctx)?,
        get_opt_f64(rctx, tbl, "deploy_seconds", &ctx)?,
    );
    let (undeploy_ticks, undeploy_seconds) = (
        get_opt_u32(rctx, tbl, "undeploy_ticks", &ctx)?,
        get_opt_f64(rctx, tbl, "undeploy_seconds", &ctx)?,
    );

    // Both spellings are exposed to patches. Honor clearing either original key with nil.
    let stealth = get_opt_bool(rctx, tbl, "stealth", &ctx)?;
    let is_stealth = get_opt_bool(rctx, tbl, "is_stealth", &ctx)?;
    let stealth = if stealth == orig.and_then(|o| o.stealth) {
        is_stealth
    } else {
        stealth
    };

    let mut module_weapons = BTreeMap::new();
    if let Some(mounts) = get_opt_table(rctx, tbl, "module_weapons", &ctx)? {
        for (_, k, v) in sorted_table_entries_bounded(&mounts, MAX_PATCH_COLLECTION_ITEMS)
            .map_err(|e| rctx.map_lua_err(format!("{ctx}.module_weapons"), &e))?
        {
            let slot = expect_string(rctx, &k, &format!("{ctx}.module_weapons key"))?;
            let reference = expect_string(rctx, &v, &format!("{ctx}.module_weapons.{slot}"))?;
            module_weapons.insert(slot, reference);
        }
    }
    Ok(UnitDraft {
        module_weapons,
        behavior: get_opt_string(rctx, tbl, "behavior", &ctx)?,
        extraction_milli_hp_per_tick: get_opt_u32(rctx, tbl, "extraction_milli_hp_per_tick", &ctx)?,
        upgrade_rate: get_opt_f32(rctx, tbl, "upgrade_rate", &ctx)?,
        code_name: key.to_owned(),
        source_mod,
        display_name,
        move_domain,
        max_hp,
        max_shield,
        cost_credits,
        build_time_ticks,
        build_time_seconds,
        move_speed,
        turn_rate_per_tick,
        turn_rate_deg_per_sec,
        radius,
        sight_range,
        weapons,
        abilities,
        turrets,
        visual,
        sprite: get_opt_string(rctx, tbl, "sprite", &ctx)?,
        role: get_opt_string(rctx, tbl, "role", &ctx)?,
        is_structure: get_opt_bool(rctx, tbl, "is_structure", &ctx)?,
        requires_resource_node: get_opt_bool(rctx, tbl, "requires_resource_node", &ctx)?,
        footprint_tiles: read_tile_values(rctx, tbl, &ctx, "footprint_tiles")?,
        footprint_anchor: read_tile_values(rctx, tbl, &ctx, "footprint_anchor")?,
        origin_half_tiles: read_tile_values(rctx, tbl, &ctx, "origin_half_tiles")?,
        construction_padding: read_tile_values(rctx, tbl, &ctx, "construction_padding")?,
        income_per_sec: get_opt_i32(rctx, tbl, "income_per_sec", &ctx)?,
        declared_price: get_opt_i32(rctx, tbl, "declared_price", &ctx)?,
        cumulative_cost: get_opt_i32(rctx, tbl, "cumulative_cost", &ctx)?,
        can_build: get_opt_string_vec_opt(rctx, tbl, "can_build", &ctx)?,
        can_produce: get_opt_string_vec_opt(rctx, tbl, "can_produce", &ctx)?,
        upgrade_to: get_opt_string_vec(rctx, tbl, "upgrade_to", &ctx)?,
        revert_to: get_opt_string(rctx, tbl, "revert_to", &ctx)?,
        revert_refund_pct: get_opt_u16(rctx, tbl, "revert_refund_pct", &ctx)?,
        build_power: get_opt_u16(rctx, tbl, "build_power", &ctx)?,
        build_power_pct: get_opt_u16(rctx, tbl, "build_power_pct", &ctx)?,
        build_range: get_opt_f64(rctx, tbl, "build_range", &ctx)?,
        can_reclaim: get_opt_bool(rctx, tbl, "can_reclaim", &ctx)?,
        can_build_nuke: get_opt_bool(rctx, tbl, "can_build_nuke", &ctx)?,
        repair_per_sec: get_opt_f64(rctx, tbl, "repair_per_sec", &ctx)?,
        self_repair_per_sec: get_opt_f64(rctx, tbl, "self_repair_per_sec", &ctx)?,
        shield_regen_per_sec: get_opt_f64(rctx, tbl, "shield_regen_per_sec", &ctx)?,
        shield_regen_delay_ticks,
        shield_regen_delay_seconds,
        max_energy: get_opt_f64(rctx, tbl, "max_energy", &ctx)?,
        energy_regen: resolve_opt_alias(
            get_opt_f64(rctx, tbl, "energy_regen", &ctx)?,
            get_opt_f64(rctx, tbl, "energy_regen_per_sec", &ctx)?,
            orig.and_then(|o| o.energy_regen),
        ),
        needs_full_recharge: resolve_opt_alias(
            get_opt_bool(rctx, tbl, "needs_full_recharge", &ctx)?,
            get_opt_bool(rctx, tbl, "energy_needs_full_recharge", &ctx)?,
            orig.and_then(|o| o.needs_full_recharge),
        ),
        production_speed_mult: get_opt_f64(rctx, tbl, "production_speed_mult", &ctx)?,
        embark_on_produce: get_opt_bool(rctx, tbl, "embark_on_produce", &ctx)?,
        over_cliff: get_opt_bool(rctx, tbl, "over_cliff", &ctx)?,
        can_submerge: get_opt_bool(rctx, tbl, "can_submerge", &ctx)?,
        starts_submerged: get_opt_bool(rctx, tbl, "starts_submerged", &ctx)?,
        submerged_only: get_opt_bool(rctx, tbl, "submerged_only", &ctx)?,
        water_speed: get_opt_f64(rctx, tbl, "water_speed", &ctx)?,
        submerged_speed: get_opt_f64(rctx, tbl, "submerged_speed", &ctx)?,
        submerged_range: get_opt_f64(rctx, tbl, "submerged_range", &ctx)?,
        transport_capacity: get_opt_u8(rctx, tbl, "transport_capacity", &ctx)?,
        transport_slot_cost: get_opt_u8(rctx, tbl, "transport_slot_cost", &ctx)?,
        transport_allowed_domains: get_opt_string_vec(
            rctx,
            tbl,
            "transport_allowed_domains",
            &ctx,
        )?,
        kill_passengers_on_death: get_opt_bool(rctx, tbl, "kill_passengers_on_death", &ctx)?,
        passenger_heal_per_sec: get_opt_f64(rctx, tbl, "passenger_heal_per_sec", &ctx)?,
        stealth,
        detects_stealth_range: get_opt_f64(rctx, tbl, "detects_stealth_range", &ctx)?,
        radar_range: get_opt_f64(rctx, tbl, "radar_range", &ctx)?,
        can_deploy: get_opt_bool(rctx, tbl, "can_deploy", &ctx)?,
        deploy_ticks,
        deploy_seconds,
        undeploy_ticks,
        undeploy_seconds,
        deployed_max_shield: get_opt_i32(rctx, tbl, "deployed_max_shield", &ctx)?,
        deployed_range_bonus: get_opt_f64(rctx, tbl, "deployed_range_bonus", &ctx)?,
        deployed_reload_mult_pct: get_opt_u16(rctx, tbl, "deployed_reload_mult_pct", &ctx)?,
        nuke_on_death: get_opt_bool(rctx, tbl, "nuke_on_death", &ctx)?,
        auto_repair_aura: get_opt_bool(rctx, tbl, "auto_repair_aura", &ctx)?,
        max_module_slots: get_opt_u8(rctx, tbl, "max_module_slots", &ctx)?,
        tech_tier: get_opt_u8(rctx, tbl, "tech_tier", &ctx)?,
        sell_refund_pct: get_opt_u16(rctx, tbl, "sell_refund_pct", &ctx)?,
        is_fixed_wing: get_opt_bool(rctx, tbl, "is_fixed_wing", &ctx)?,
        has_rotor: get_opt_bool(rctx, tbl, "has_rotor", &ctx)?,
        is_bomber_overflight: get_opt_bool(rctx, tbl, "is_bomber_overflight", &ctx)?,
        speed_scale: get_opt_f64(rctx, tbl, "speed_scale", &ctx)?,
        starter_unit_only: get_opt_bool(rctx, tbl, "starter_unit_only", &ctx)?,
        laser_defense,
        nuke_spec,
        anti_nuke_spec,
        armour: get_opt_i32(rctx, tbl, "armour", &ctx)?.unwrap_or(0),
        armour_min_damage_to_keep: get_opt_i32(rctx, tbl, "armour_min_damage_to_keep", &ctx)?,
        can_build_structures: get_opt_bool(rctx, tbl, "can_build_structures", &ctx)?,
        death_explosion_damage: get_opt_i32(rctx, tbl, "death_explosion_damage", &ctx)?,
        death_explosion_radius: resolve_opt_alias(
            get_opt_f64(rctx, tbl, "death_explosion_radius", &ctx)?,
            get_opt_f64(rctx, tbl, "death_explosion_radius_tiles", &ctx)?,
            orig.and_then(|o| o.death_explosion_radius),
        ),
        death_explosion_friendly_fire: get_opt_bool(
            rctx,
            tbl,
            "death_explosion_friendly_fire",
            &ctx,
        )?,
        nuke_on_death_damage: get_opt_i32(rctx, tbl, "nuke_on_death_damage", &ctx)?,
        nuke_on_death_radius: resolve_opt_alias(
            get_opt_f64(rctx, tbl, "nuke_on_death_radius", &ctx)?,
            get_opt_f64(rctx, tbl, "nuke_on_death_radius_tiles", &ctx)?,
            orig.and_then(|o| o.nuke_on_death_radius),
        ),
        nuke_on_death_disable_when_no_nuke: get_opt_bool(
            rctx,
            tbl,
            "nuke_on_death_disable_when_no_nuke",
            &ctx,
        )?,
        energy_regen_when_recharging_per_sec: resolve_opt_alias(
            get_opt_f64(rctx, tbl, "energy_regen_when_recharging_per_sec", &ctx)?,
            get_opt_f64(rctx, tbl, "energy_regen_when_recharging", &ctx)?,
            orig.and_then(|o| o.energy_regen_when_recharging_per_sec),
        ),
        energy_decay_kills_unit: get_opt_bool(rctx, tbl, "energy_decay_kills_unit", &ctx)?,
        deployed_shield_regen_per_sec: get_opt_f64(
            rctx,
            tbl,
            "deployed_shield_regen_per_sec",
            &ctx,
        )?,
        laser_defense_only_when_deployed: resolve_opt_alias(
            get_opt_bool(rctx, tbl, "laser_defense_only_when_deployed", &ctx)?,
            get_opt_bool(rctx, tbl, "requires_landed", &ctx)?,
            orig.and_then(|o| o.laser_defense_only_when_deployed),
        ),
        can_attack_land_while_flying: get_opt_bool(
            rctx,
            tbl,
            "can_attack_land_while_flying",
            &ctx,
        )?,
        sandbox_only: get_opt_bool(rctx, tbl, "sandbox_only", &ctx)?,
        max_damage_per_hit: get_opt_i32(rctx, tbl, "max_damage_per_hit", &ctx)?,
        land_on_ground: get_opt_bool(rctx, tbl, "land_on_ground", &ctx)?,
        show_in_editor: get_opt_bool(rctx, tbl, "show_in_editor", &ctx)?,
        tech_level: get_opt_u8(rctx, tbl, "tech_level", &ctx)?,
        reclaim_price: get_opt_i32(rctx, tbl, "reclaim_price", &ctx)?,
        extractor_branch: get_opt_string(rctx, tbl, "extractor_branch", &ctx)?,
        direct_build_time_seconds: get_opt_f32(rctx, tbl, "direct_build_time_seconds", &ctx)?,
        revert_refund: get_opt_i32(rctx, tbl, "revert_refund", &ctx)?,
        is_builder_for_victory: get_opt_bool(rctx, tbl, "is_builder_for_victory", &ctx)?,
        can_force_nano_build: get_opt_bool(rctx, tbl, "can_force_nano_build", &ctx)?,
        produces_deployed: get_opt_bool(rctx, tbl, "produces_deployed", &ctx)?,
        move_acceleration: get_opt_f32(rctx, tbl, "move_acceleration", &ctx)?,
        move_deceleration: get_opt_f32(rctx, tbl, "move_deceleration", &ctx)?,
        target_height: get_opt_f32(rctx, tbl, "target_height", &ctx)?,
        steering_model: get_opt_string(rctx, tbl, "steering_model", &ctx)?,
        contact_mass: get_opt_f32(rctx, tbl, "contact_mass", &ctx)?,
        extra_exit_ticks: get_opt_u8(rctx, tbl, "extra_exit_ticks", &ctx)?,
        vertical_flight: get_opt_bool(rctx, tbl, "vertical_flight", &ctx)?,
        display_height: get_opt_f32(rctx, tbl, "display_height", &ctx)?,
        move_sliding_mode: get_opt_bool(rctx, tbl, "move_sliding_mode", &ctx)?,
        dive_model: get_opt_string(rctx, tbl, "dive_model", &ctx)?,
        requires_liftoff_before_move: get_opt_bool(
            rctx,
            tbl,
            "requires_liftoff_before_move",
            &ctx,
        )?,
        starts_landed_over_land: get_opt_bool(rctx, tbl, "starts_landed_over_land", &ctx)?,
        production_time_ticks: get_opt_u32(rctx, tbl, "production_time_ticks", &ctx)?,
        revert_ticks: get_opt_u32(rctx, tbl, "revert_ticks", &ctx)?,
        force_nano_build_units: get_opt_string_vec_opt(rctx, tbl, "force_nano_build_units", &ctx)?,
        produces_deployed_units: get_opt_string_vec_opt(
            rctx,
            tbl,
            "produces_deployed_units",
            &ctx,
        )?,
        reclaim_power_pct: get_opt_u32(rctx, tbl, "reclaim_power_pct", &ctx)?,
        nano_warmup_ticks: get_opt_u16(rctx, tbl, "nano_warmup_ticks", &ctx)?,
        nano_requires_body_alignment: get_opt_bool(
            rctx,
            tbl,
            "nano_requires_body_alignment",
            &ctx,
        )?,
        deployed_build_power: get_opt_u32(rctx, tbl, "deployed_build_power", &ctx)?,
        deployed_build_range: get_opt_f64(rctx, tbl, "deployed_build_range", &ctx)?,
        deployed_repair_per_sec: get_opt_f64(rctx, tbl, "deployed_repair_per_sec", &ctx)?,
        deployed_radius: get_opt_f64(rctx, tbl, "deployed_radius", &ctx)?,
        deploy_uses_factory_speed: get_opt_bool(rctx, tbl, "deploy_uses_factory_speed", &ctx)?,
        sight_range_while_not_built: get_opt_f64(rctx, tbl, "sight_range_while_not_built", &ctx)?,
        laser_defense_cooldown_ticks: get_opt_u32(rctx, tbl, "laser_defense_cooldown_ticks", &ctx)?,
        laser_defense_recharge_ticks: get_opt_u32(rctx, tbl, "laser_defense_recharge_ticks", &ctx)?,
        transport_requires_water: get_opt_bool(rctx, tbl, "transport_requires_water", &ctx)?,
        transport_forbids_water_unload: get_opt_bool(
            rctx,
            tbl,
            "transport_forbids_water_unload",
            &ctx,
        )?,
        embark_on_produce_when_submerged: get_opt_bool(
            rctx,
            tbl,
            "embark_on_produce_when_submerged",
            &ctx,
        )?,
        auto_dives_on_spawn: get_opt_bool(rctx, tbl, "auto_dives_on_spawn", &ctx)?,
        water_turn_rate_deg_per_sec: get_opt_f64(rctx, tbl, "water_turn_rate_deg_per_sec", &ctx)?,
        submerged_turn_rate_deg_per_sec: get_opt_f64(
            rctx,
            tbl,
            "submerged_turn_rate_deg_per_sec",
            &ctx,
        )?,
        lateral_drag_q8: get_opt_u8(rctx, tbl, "lateral_drag_q8", &ctx)?,
        min_airspeed_ratio_q8: get_opt_u8(rctx, tbl, "min_airspeed_ratio_q8", &ctx)?,
        max_attack_range_px: get_opt_f32(rctx, tbl, "max_attack_range_px", &ctx)?,
        is_melee: get_opt_bool(rctx, tbl, "is_melee", &ctx)?,
        builtin_building_contact: get_opt_bool(rctx, tbl, "builtin_building_contact", &ctx)?,
        turret_multi_targeting: get_opt_bool(rctx, tbl, "turret_multi_targeting", &ctx)?,
        is_fixed_firing: get_opt_bool(rctx, tbl, "is_fixed_firing", &ctx)?,
        advance_rng_on_discharge: get_opt_bool(rctx, tbl, "advance_rng_on_discharge", &ctx)?,
        advance_rng_on_projectile: get_opt_bool(rctx, tbl, "advance_rng_on_projectile", &ctx)?,
        can_attack_not_touching_water: get_opt_bool(
            rctx,
            tbl,
            "can_attack_not_touching_water",
            &ctx,
        )?,
        death_explosion_expand_ticks: get_opt_u16(rctx, tbl, "death_explosion_expand_ticks", &ctx)?,
        ui_target_radius_px: resolve_opt_alias(
            get_opt_f32(rctx, tbl, "ui_target_radius_px", &ctx)?,
            get_opt_f32(rctx, tbl, "ui_target_radius", &ctx)?,
            orig.and_then(|o| o.ui_target_radius_px),
        ),
        ai_upgrade_priority: get_opt_f32(rctx, tbl, "ai_upgrade_priority", &ctx)?,
        melee_engage_range_px: get_opt_f32(rctx, tbl, "melee_engage_range_px", &ctx)?,
        cargo_tags: get_opt_string_vec(rctx, tbl, "cargo_tags", &ctx)?,
        cargo_policy: cargo_policy_from_lua(rctx, tbl, "cargo_policy", &ctx)?,
        submerged_cargo_policy: cargo_policy_from_lua(rctx, tbl, "submerged_cargo_policy", &ctx)?,
    })
}

fn parse_cargo_movement(s: &str, ctx: &str) -> Result<CargoMovement, ModError> {
    match s {
        "land" => Ok(CargoMovement::Land),
        "hover" => Ok(CargoMovement::Hover),
        "amphibious" => Ok(CargoMovement::Amphibious),
        "water" => Ok(CargoMovement::Water),
        "air" => Ok(CargoMovement::Air),
        "over_cliff" => Ok(CargoMovement::OverCliff),
        "over_cliff_water" => Ok(CargoMovement::OverCliffWater),
        other => Err(ModError::InvalidValue {
            context: ctx.to_owned(),
            message: format!("unknown cargo movement '{other}'"),
        }),
    }
}

fn cargo_policy_from_lua(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<CargoPolicyProto>, ModError> {
    let Some(t) = get_opt_table(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    let sub_ctx = format!("{ctx}.{field}");
    let required_tags = get_opt_string_vec(rctx, &t, "required_tags", &sub_ctx)?;
    let raw_movements = get_opt_string_vec(rctx, &t, "movements", &sub_ctx)?;
    let mut movements = Vec::with_capacity(raw_movements.len());
    for raw in raw_movements {
        movements.push(parse_cargo_movement(&raw, &format!("{sub_ctx}.movements"))?);
    }
    Ok(Some(CargoPolicyProto {
        required_tags,
        movements,
        block_air_water: get_opt_bool(rctx, &t, "block_air_water", &sub_ctx)?,
        block_carriers: get_opt_bool(rctx, &t, "block_carriers", &sub_ctx)?,
        capacity: get_opt_u16(rctx, &t, "capacity", &sub_ctx)?,
        slot_cost: get_opt_u16(rctx, &t, "slot_cost", &sub_ctx)?,
    }))
}

type UnitSpecialSpecsDraft = (
    Option<LaserDefenseDraft>,
    Option<NukeSpecDraft>,
    Option<AntiNukeSpecDraft>,
);

fn unit_specs_from_lua(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    orig: Option<&UnitDraft>,
    ctx: &str,
) -> Result<UnitSpecialSpecsDraft, ModError> {
    let laser_defense = if let Some(t) = get_opt_table(rctx, tbl, "laser_defense", ctx)? {
        let ld_ctx = format!("{ctx}.laser_defense");
        Some(LaserDefenseDraft {
            radius: get_opt_f64(rctx, &t, "radius", &ld_ctx)?.unwrap_or(0.0),
            max_energy: get_opt_u32(rctx, &t, "max_energy", &ld_ctx)?.unwrap_or(0),
            energy_per_shot: get_opt_u32(rctx, &t, "energy_per_shot", &ld_ctx)?.unwrap_or(1),
            recharge_per_sec: get_opt_f64(rctx, &t, "recharge_per_sec", &ld_ctx)?.unwrap_or(0.0),
            needs_full_recharge: get_opt_bool(rctx, &t, "needs_full_recharge", &ld_ctx)?
                .unwrap_or(false),
            max_energy_micros: get_opt_i64(rctx, &t, "max_energy_micros", &ld_ctx)?,
            energy_per_shot_micros: get_opt_i64(rctx, &t, "energy_per_shot_micros", &ld_ctx)?,
            recharge_per_tick_micros: get_opt_i64(rctx, &t, "recharge_per_tick_micros", &ld_ctx)?,
            offset_x_px: get_opt_f32(rctx, &t, "offset_x_px", &ld_ctx)?,
            offset_y_px: get_opt_f32(rctx, &t, "offset_y_px", &ld_ctx)?,
            barrel_px: get_opt_f32(rctx, &t, "barrel_px", &ld_ctx)?,
        })
    } else {
        None
    };
    let nuke_spec = nuke_spec_from_lua(rctx, tbl, orig, ctx)?;
    let anti_nuke_spec = anti_nuke_spec_from_lua(rctx, tbl, orig, ctx)?;
    Ok((laser_defense, nuke_spec, anti_nuke_spec))
}

fn nuke_spec_from_lua(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    orig: Option<&UnitDraft>,
    ctx: &str,
) -> Result<Option<NukeSpecDraft>, ModError> {
    let Some(t) = get_opt_table(rctx, tbl, "nuke_spec", ctx)? else {
        return Ok(None);
    };
    let ns_ctx = format!("{ctx}.nuke_spec");
    let orig_ns = orig.and_then(|o| o.nuke_spec.as_ref());
    let defaults = NukeSpecDraft::stock_defaults();
    let raw_build_ticks = get_opt_u32(rctx, &t, "build_ticks", &ns_ctx)?;
    let raw_build_seconds = get_opt_f64(rctx, &t, "build_seconds", &ns_ctx)?;
    // Preserve seconds-vs-ticks override precedence when either is explicitly supplied;
    // only inherit original/stock defaults when BOTH are omitted.
    let (build_ticks, build_seconds) = if raw_build_ticks.is_some() || raw_build_seconds.is_some() {
        (raw_build_ticks, raw_build_seconds)
    } else if let Some(ns) = orig_ns {
        (ns.build_ticks, ns.build_seconds)
    } else {
        (defaults.build_ticks, defaults.build_seconds)
    };
    let launch_speed = get_opt_f64(rctx, &t, "launch_speed", &ns_ctx)?
        .unwrap_or_else(|| orig_ns.map_or(defaults.launch_speed, |ns| ns.launch_speed));
    let explicit_max_speed = get_opt_f64(rctx, &t, "max_speed", &ns_ctx)?;
    let max_speed = explicit_max_speed.or_else(|| {
        if let Some(ns) = orig_ns {
            ns.max_speed.filter(|&ms| ms >= launch_speed)
        } else {
            defaults.max_speed.filter(|&ms| ms >= launch_speed)
        }
    });
    let acceleration = get_opt_f64(rctx, &t, "acceleration", &ns_ctx)?.or_else(|| {
        if let Some(ns) = orig_ns {
            ns.acceleration
        } else {
            max_speed.and(defaults.acceleration)
        }
    });
    let move_height = get_opt_f64(rctx, &t, "move_height", &ns_ctx)?
        .or(orig_ns.map_or(defaults.move_height, |ns| ns.move_height));
    let apex =
        get_opt_f64(rctx, &t, "apex", &ns_ctx)?.or(orig_ns.map_or(defaults.apex, |ns| ns.apex));
    Ok(Some(NukeSpecDraft {
        build_cost: get_opt_i32(rctx, &t, "build_cost", &ns_ctx)?
            .unwrap_or_else(|| orig_ns.map_or(defaults.build_cost, |ns| ns.build_cost)),
        build_ticks,
        build_seconds,
        max_stored: get_opt_u8(rctx, &t, "max_stored", &ns_ctx)?
            .unwrap_or_else(|| orig_ns.map_or(defaults.max_stored, |ns| ns.max_stored)),
        core_damage: get_opt_i32(rctx, &t, "core_damage", &ns_ctx)?
            .unwrap_or_else(|| orig_ns.map_or(defaults.core_damage, |ns| ns.core_damage)),
        splash_damage: get_opt_i32(rctx, &t, "splash_damage", &ns_ctx)?
            .unwrap_or_else(|| orig_ns.map_or(defaults.splash_damage, |ns| ns.splash_damage)),
        splash_radius: get_opt_f64(rctx, &t, "splash_radius", &ns_ctx)?
            .unwrap_or_else(|| orig_ns.map_or(defaults.splash_radius, |ns| ns.splash_radius)),
        launch_speed,
        acceleration,
        max_speed,
        move_height,
        apex,
        min_range: resolve_opt_alias(
            get_opt_f64(rctx, &t, "min_range", &ns_ctx)?,
            get_opt_f64(rctx, &t, "min_range_tiles", &ns_ctx)?,
            orig_ns.and_then(|ns| ns.min_range),
        )
        .or(orig_ns.map_or(defaults.min_range, |ns| ns.min_range)),
    }))
}

fn anti_nuke_spec_from_lua(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    orig: Option<&UnitDraft>,
    ctx: &str,
) -> Result<Option<AntiNukeSpecDraft>, ModError> {
    let Some(t) = get_opt_table(rctx, tbl, "anti_nuke_spec", ctx)? else {
        return Ok(None);
    };
    let an_ctx = format!("{ctx}.anti_nuke_spec");
    let orig_an = orig.and_then(|o| o.anti_nuke_spec.as_ref());
    let defaults = AntiNukeSpecDraft::stock_defaults();
    let raw_build_ticks = get_opt_u32(rctx, &t, "build_ticks", &an_ctx)?;
    let raw_build_seconds = get_opt_f64(rctx, &t, "build_seconds", &an_ctx)?;
    let (build_ticks, build_seconds) = if raw_build_ticks.is_some() || raw_build_seconds.is_some() {
        (raw_build_ticks, raw_build_seconds)
    } else if let Some(an) = orig_an {
        (an.build_ticks, an.build_seconds)
    } else {
        (defaults.build_ticks, defaults.build_seconds)
    };
    let interceptor_speed = get_opt_f64(rctx, &t, "interceptor_speed", &an_ctx)?
        .unwrap_or_else(|| orig_an.map_or(defaults.interceptor_speed, |an| an.interceptor_speed));
    let launch_speed = get_opt_f64(rctx, &t, "launch_speed", &an_ctx)?.or_else(|| {
        if let Some(an) = orig_an {
            an.launch_speed.filter(|&ls| ls <= interceptor_speed)
        } else {
            defaults.launch_speed.filter(|&ls| ls <= interceptor_speed)
        }
    });
    let acceleration = get_opt_f64(rctx, &t, "acceleration", &an_ctx)?.or_else(|| {
        if let Some(an) = orig_an {
            an.acceleration
        } else {
            launch_speed.and(defaults.acceleration)
        }
    });
    let move_height = get_opt_f64(rctx, &t, "move_height", &an_ctx)?
        .or(orig_an.map_or(defaults.move_height, |an| an.move_height));
    let apex =
        get_opt_f64(rctx, &t, "apex", &an_ctx)?.or(orig_an.map_or(defaults.apex, |an| an.apex));
    let min_height = get_opt_f64(rctx, &t, "min_height", &an_ctx)?
        .or(orig_an.map_or(defaults.min_height, |an| an.min_height));
    Ok(Some(AntiNukeSpecDraft {
        build_cost: get_opt_i32(rctx, &t, "build_cost", &an_ctx)?
            .unwrap_or_else(|| orig_an.map_or(defaults.build_cost, |an| an.build_cost)),
        build_ticks,
        build_seconds,
        max_stored: get_opt_u8(rctx, &t, "max_stored", &an_ctx)?
            .unwrap_or_else(|| orig_an.map_or(defaults.max_stored, |an| an.max_stored)),
        intercept_radius: get_opt_f64(rctx, &t, "intercept_radius", &an_ctx)?
            .unwrap_or_else(|| orig_an.map_or(defaults.intercept_radius, |an| an.intercept_radius)),
        interceptor_speed,
        launch_speed,
        acceleration,
        move_height,
        apex,
        min_height,
        target_intercept_radius: resolve_opt_alias(
            get_opt_f64(rctx, &t, "target_intercept_radius", &an_ctx)?,
            get_opt_f64(rctx, &t, "target_radius_tiles", &an_ctx)?,
            orig_an.and_then(|an| an.target_intercept_radius),
        )
        .or(orig_an.map_or(defaults.target_intercept_radius, |an| {
            an.target_intercept_radius
        })),
    }))
}

fn turrets_from_lua(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    ctx: &str,
) -> Result<Vec<TurretDraft>, ModError> {
    let Some(turrets_tbl) = get_opt_table(rctx, tbl, "turrets", ctx)? else {
        return Ok(Vec::new());
    };
    let len = dense_len(rctx, &turrets_tbl, &format!("{ctx}.turrets"))?;
    let mut turrets = Vec::with_capacity(len);
    for idx in 0..len {
        rctx.charge_host_bytes(PATCH_ITEM_OVERHEAD_BYTES)?;
        let t_ctx = format!("{ctx}.turrets[{idx}]");
        let val = turrets_tbl
            .raw_get::<Value>(idx + 1)
            .map_err(|e| rctx.map_lua_err(t_ctx.clone(), &e))?;
        let tt = expect_table(&val, &t_ctx)?;
        let t_name =
            get_opt_string(rctx, &tt, "name", &t_ctx)?.ok_or_else(|| ModError::InvalidValue {
                context: format!("{t_ctx}.name"),
                message: String::from("turret missing 'name'"),
            })?;
        let can_shoot = get_opt_bool(rctx, &tt, "can_shoot", &t_ctx)?;
        let t_weapon = match get_opt_string(rctx, &tt, "weapon", &t_ctx)? {
            Some(w) => w,
            None if can_shoot == Some(false) => String::new(),
            None => {
                return Err(ModError::InvalidValue {
                    context: format!("{ctx}.turrets['{t_name}'].weapon"),
                    message: String::from("turret missing 'weapon'"),
                });
            }
        };
        let (warmup_ticks, warmup_seconds) = (
            get_opt_u16(rctx, &tt, "warmup_ticks", &t_ctx)?,
            get_opt_f64(rctx, &tt, "warmup_seconds", &t_ctx)?,
        );
        turrets.push(TurretDraft {
            name: t_name,
            parent: get_opt_string(rctx, &tt, "parent", &t_ctx)?,
            offset_x: get_opt_f64(rctx, &tt, "offset_x", &t_ctx)?.unwrap_or(0.0),
            offset_y: get_opt_f64(rctx, &tt, "offset_y", &t_ctx)?.unwrap_or(0.0),
            weapon: t_weapon,
            arc_degrees: get_opt_f64(rctx, &tt, "arc_degrees", &t_ctx)?.unwrap_or(360.0),
            idle_angle_deg: get_opt_i16(rctx, &tt, "idle_angle_deg", &t_ctx)?.unwrap_or(0),
            turn_rate_deg_per_sec: get_opt_f64(rctx, &tt, "turn_rate_deg_per_sec", &t_ctx)?
                .unwrap_or(180.0),
            warmup_seconds,
            warmup_ticks,
            recoil_distance: get_opt_f64(rctx, &tt, "recoil_distance", &t_ctx)?
                .unwrap_or_else(crate::schema::default_recoil_distance),
            turret_sprite: get_opt_string(rctx, &tt, "turret_sprite", &t_ctx)?,
            firing_arc_deg: get_opt_f32(rctx, &tt, "firing_arc_deg", &t_ctx)?,
            link_reload_with: get_opt_usize(rctx, &tt, "link_reload_with", &t_ctx)?,
            link_delay_master: get_opt_usize(rctx, &tt, "link_delay_master", &t_ctx)?,
            warmup_calldown_pct: get_opt_u16(rctx, &tt, "warmup_calldown_pct", &t_ctx)?,
            warmup_no_reset: get_opt_bool(rctx, &tt, "warmup_no_reset", &t_ctx)?,
            offset_fwd_tiles: get_opt_f32(rctx, &tt, "offset_fwd_tiles", &t_ctx)?,
            offset_lat_tiles: get_opt_f32(rctx, &tt, "offset_lat_tiles", &t_ctx)?,
            applies_deployed_range_bonus: get_opt_bool(
                rctx,
                &tt,
                "applies_deployed_range_bonus",
                &t_ctx,
            )?,
            limiting_range_px: get_opt_f32(rctx, &tt, "limiting_range_px", &t_ctx)?,
            limiting_min_range_px: get_opt_f32(rctx, &tt, "limiting_min_range_px", &t_ctx)?,
            can_attack_not_touching_water: get_opt_bool(
                rctx,
                &tt,
                "can_attack_not_touching_water",
                &t_ctx,
            )?,
            can_shoot,
            slave: get_opt_bool(rctx, &tt, "slave", &t_ctx)?,
            turn_accel_deg: get_opt_f32(rctx, &tt, "turn_accel_deg", &t_ctx)?,
            turn_decel_deg: get_opt_f32(rctx, &tt, "turn_decel_deg", &t_ctx)?,
            recoil_offset_px: get_opt_f32(rctx, &tt, "recoil_offset_px", &t_ctx)?,
            recoil_out_ticks: get_opt_f32(rctx, &tt, "recoil_out_ticks", &t_ctx)?,
            recoil_return_ticks: get_opt_f32(rctx, &tt, "recoil_return_ticks", &t_ctx)?,
            barrel_x_px: get_opt_f32(rctx, &tt, "barrel_x_px", &t_ctx)?,
            barrel_y_px: get_opt_f32(rctx, &tt, "barrel_y_px", &t_ctx)?,
            barrel_odd_dx_px: get_opt_f32(rctx, &tt, "barrel_odd_dx_px", &t_ctx)?,
            barrel_height_px: get_opt_f32(rctx, &tt, "barrel_height_px", &t_ctx)?,
            y_axis_scaling: get_opt_f32(rctx, &tt, "y_axis_scaling", &t_ctx)?,
            warmup_shoot_delay_transfer: get_opt_f32(
                rctx,
                &tt,
                "warmup_shoot_delay_transfer",
                &t_ctx,
            )?,
            warmup_calldown_rate: get_opt_f32(rctx, &tt, "warmup_calldown_rate", &t_ctx)?,
            reload_ticks: get_opt_u32(rctx, &tt, "reload_ticks", &t_ctx)?,
            reload_seconds: get_opt_f64(rctx, &tt, "reload_seconds", &t_ctx)?,
            reload_delay_ticks_f32: get_opt_f32(rctx, &tt, "reload_delay_ticks_f32", &t_ctx)?,
            deployed_delay_ticks_f32: get_opt_f32(rctx, &tt, "deployed_delay_ticks_f32", &t_ctx)?,
            aim_offset_spread: get_opt_f32(rctx, &tt, "aim_offset_spread", &t_ctx)?,
            is_main_nano_turret: get_opt_bool(rctx, &tt, "is_main_nano_turret", &t_ctx)?,
            submerged_weapon: get_opt_string(rctx, &tt, "submerged_weapon", &t_ctx)?,
        });
    }
    Ok(turrets)
}

fn unit_visual_from_lua(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    ctx: &str,
) -> Result<UnitVisualDraft, ModError> {
    let Some(vis) = get_opt_table(rctx, tbl, "visual", ctx)? else {
        return Ok(UnitVisualDraft::default());
    };
    let vis_ctx = format!("{ctx}.visual");
    Ok(UnitVisualDraft {
        silhouette: get_opt_string(rctx, &vis, "silhouette", &vis_ctx)?,
        primary_gunmetal: get_opt_color(rctx, &vis, "primary_gunmetal", &vis_ctx)?,
        secondary_plate: get_opt_color(rctx, &vis, "secondary_plate", &vis_ctx)?,
        neon_accent: get_opt_color(rctx, &vis, "neon_accent", &vis_ctx)?,
        emissive_intensity: get_opt_f64(rctx, &vis, "emissive_intensity", &vis_ctx)?,
        trail_style: get_opt_string(rctx, &vis, "trail_style", &vis_ctx)?,
        strategic_icon: get_opt_string(rctx, &vis, "strategic_icon", &vis_ctx)?,
        scale: get_opt_f64(rctx, &vis, "scale", &vis_ctx)?,
        sprite: get_opt_string(rctx, &vis, "sprite", &vis_ctx)?,
    })
}

fn weapon_visual_from_lua(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    ctx: &str,
) -> Result<WeaponVisualDraft, ModError> {
    let Some(vis) = get_opt_table(rctx, tbl, "visual", ctx)? else {
        return Ok(WeaponVisualDraft::default());
    };
    let vis_ctx = format!("{ctx}.visual");
    Ok(WeaponVisualDraft {
        style: get_opt_string(rctx, &vis, "style", &vis_ctx)?,
        neon_glow: get_opt_color(rctx, &vis, "neon_glow", &vis_ctx)?,
        core_color: get_opt_color(rctx, &vis, "core_color", &vis_ctx)?,
        muzzle_flash: get_opt_color(rctx, &vis, "muzzle_flash", &vis_ctx)?,
        impact_ring: get_opt_color(rctx, &vis, "impact_ring", &vis_ctx)?,
        trail_width: get_opt_f64(rctx, &vis, "trail_width", &vis_ctx)?,
        emissive_intensity: get_opt_f64(rctx, &vis, "emissive_intensity", &vis_ctx)?,
        sfx: get_opt_string(rctx, &vis, "sfx", &vis_ctx)?,
    })
}

fn required_weapon_damage(rctx: &LuaReadCtx<'_>, tbl: &Table, ctx: &str) -> Result<i32, ModError> {
    get_opt_i32(rctx, tbl, "damage", ctx)?.ok_or_else(|| ModError::InvalidValue {
        context: format!("{ctx}.damage"),
        message: String::from("missing required integer field 'damage'"),
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "deserializes all declarative WeaponDraft fields from Luau table"
)]
fn weapon_from_lua(
    rctx: &LuaReadCtx<'_>,
    key: &str,
    tbl: &Table,
    orig: Option<&WeaponDraft>,
) -> Result<WeaponDraft, ModError> {
    let patching_mod = rctx.mod_id;
    let ctx = format!("data.weapons['{key}']");
    // Always preserve/restore the real owning `source_mod`.
    let source_mod = orig.map_or_else(|| patching_mod.to_owned(), |o| o.source_mod.clone());
    let kind =
        get_opt_string(rctx, tbl, "kind", &ctx)?.unwrap_or_else(|| String::from("ballistic"));
    let damage = required_weapon_damage(rctx, tbl, &ctx)?;
    let reload_ticks = get_opt_u32(rctx, tbl, "reload_ticks", &ctx)?;
    let reload_seconds = get_opt_f64(rctx, tbl, "reload_seconds", &ctx)?;
    let ramped_reload_ticks = get_opt_u32(rctx, tbl, "ramped_reload_ticks", &ctx)?;
    let ramped_reload_seconds = get_opt_f64(rctx, tbl, "ramped_reload_seconds", &ctx)?;
    let projectile_speed = get_opt_f64(rctx, tbl, "projectile_speed", &ctx)?.unwrap_or(24.0);

    Ok(WeaponDraft {
        weapon_class: get_opt_string(rctx, tbl, "weapon_class", &ctx)?,
        battery: get_opt_string(rctx, tbl, "battery", &ctx)?,
        barrel_px: get_opt_u16(rctx, tbl, "barrel_px", &ctx)?,
        pivot_px: get_opt_i16(rctx, tbl, "pivot_px", &ctx)?,
        rear_pivot_px: get_opt_i16(rctx, tbl, "rear_pivot_px", &ctx)?,
        lateral_px: get_opt_u16(rctx, tbl, "lateral_px", &ctx)?,
        mirrored_mounts: get_opt_u8(rctx, tbl, "mirrored_mounts", &ctx)?,
        aim_accel_tenths: get_opt_u16(rctx, tbl, "aim_accel_tenths", &ctx)?,
        code_name: key.to_owned(),
        source_mod,
        kind,
        damage,
        splash_radius: get_opt_f64(rctx, tbl, "splash_radius", &ctx)?.unwrap_or(0.0),
        range: resolve_aliased_f64(
            rctx,
            tbl,
            "range",
            "max_range",
            orig.map(|o| o.range),
            12.0,
            &ctx,
        )?,
        reload_ticks,
        reload_seconds,
        projectile_speed,
        can_target_domains: get_opt_string_vec_opt(rctx, tbl, "can_target_domains", &ctx)?
            .unwrap_or_else(|| vec!["land".into(), "hover".into(), "amphibious".into()]),
        visual: weapon_visual_from_lua(rctx, tbl, &ctx)?,
        sfx: get_opt_string(rctx, tbl, "sfx", &ctx)?,
        salvo_count: resolve_opt_alias(
            get_opt_u8(rctx, tbl, "salvo_count", &ctx)?,
            get_opt_u8(rctx, tbl, "burst_count", &ctx)?,
            orig.and_then(|o| o.salvo_count),
        ),
        min_range: get_opt_f64(rctx, tbl, "min_range", &ctx)?,
        shield_pierce_pct: get_opt_u16(rctx, tbl, "shield_pierce_pct", &ctx)?,
        building_damage_mult_pct: get_opt_u16(rctx, tbl, "building_damage_mult_pct", &ctx)?,
        shield_damage_mult_pct: get_opt_u16(rctx, tbl, "shield_damage_mult_pct", &ctx)?,
        deflectable: get_opt_bool(rctx, tbl, "deflectable", &ctx)?,
        deflection_cost: resolve_opt_alias(
            get_opt_u16(rctx, tbl, "deflection_cost", &ctx)?,
            get_opt_u16(rctx, tbl, "deflection_power", &ctx)?,
            orig.and_then(|o| o.deflection_cost),
        ),
        hits_submerged: get_opt_bool(rctx, tbl, "hits_submerged", &ctx)?,
        hits_submerged_only_when_submerged: get_opt_bool(
            rctx,
            tbl,
            "hits_submerged_only_when_submerged",
            &ctx,
        )?,
        requires_shooter_in_water: get_opt_bool(rctx, tbl, "requires_shooter_in_water", &ctx)?,
        splash_hits_all_domains: get_opt_bool(rctx, tbl, "splash_hits_all_domains", &ctx)?,
        homing_turn_rate: get_opt_u16(rctx, tbl, "homing_turn_rate", &ctx)?,
        ramped_reload_ticks,
        ramped_reload_seconds,
        energy_per_shot: get_opt_f64(rctx, tbl, "energy_per_shot", &ctx)?,
        is_lightning: get_opt_bool(rctx, tbl, "is_lightning", &ctx)?,
        flame_cone: resolve_opt_alias(
            get_opt_bool(rctx, tbl, "flame_cone", &ctx)?,
            get_opt_bool(rctx, tbl, "is_flame", &ctx)?,
            orig.and_then(|o| o.flame_cone),
        ),
        armour_ignore_amount: get_opt_i32(rctx, tbl, "armour_ignore_amount", &ctx)?.unwrap_or(0),
        area_damage_no_falloff: get_opt_bool(rctx, tbl, "area_damage_no_falloff", &ctx)?,
        area_radius_from_edge: get_opt_bool(rctx, tbl, "area_radius_from_edge", &ctx)?
            .unwrap_or_default(),
        secondary_splash_radius: get_opt_f64(rctx, tbl, "secondary_splash_radius", &ctx)?,
        emitters: emitters_from_lua(rctx, tbl, &ctx)?,
        shield_defection_mult_pct: resolve_opt_alias(
            get_opt_u16(rctx, tbl, "shield_defection_mult_pct", &ctx)?,
            get_opt_u16(rctx, tbl, "shield_deflection_mult_pct", &ctx)?,
            orig.and_then(|o| o.shield_defection_mult_pct),
        ),
        splash_damage: get_opt_i32(rctx, tbl, "splash_damage", &ctx)?,
        submerged_target_only: get_opt_bool(rctx, tbl, "submerged_target_only", &ctx)?,
        friendly_fire: get_opt_bool(rctx, tbl, "friendly_fire", &ctx)?,
        target_ground_spread_px: get_opt_f32(rctx, tbl, "target_ground_spread_px", &ctx)?,
        speed_spread: get_opt_f32(rctx, tbl, "speed_spread", &ctx)?,
        tracks_live_target: get_opt_bool(rctx, tbl, "tracks_live_target", &ctx)?,
        auto_retarget_on_dead: get_opt_bool(rctx, tbl, "auto_retarget_on_dead", &ctx)?,
        mount_turn_rate_deg_per_sec: get_opt_f32(rctx, tbl, "mount_turn_rate_deg_per_sec", &ctx)?,
        salvo_stagger_ticks: get_opt_u16_vec(rctx, tbl, "salvo_stagger_ticks", &ctx)?,
        energy_per_salvo_shot: get_opt_f32(rctx, tbl, "energy_per_salvo_shot", &ctx)?,
        continuous_ramping_beam: get_opt_bool(rctx, tbl, "continuous_ramping_beam", &ctx)?,
        range_in_pixels: get_opt_bool(rctx, tbl, "range_in_pixels", &ctx)?,
        requires_shooter_submerged: get_opt_bool(rctx, tbl, "requires_shooter_submerged", &ctx)?,
        requires_shooter_surfaced: get_opt_bool(rctx, tbl, "requires_shooter_surfaced", &ctx)?,
        warmup_ticks: get_opt_u16(rctx, tbl, "warmup_ticks", &ctx)?,
        split_target_ground_spread_px: get_opt_f32(
            rctx,
            tbl,
            "split_target_ground_spread_px",
            &ctx,
        )?,
        flight: flight_from_lua(rctx, tbl, &ctx)?,
        area_hit_underwater_always: get_opt_bool(rctx, tbl, "area_hit_underwater_always", &ctx)?,
        area_domain: get_opt_string(rctx, tbl, "area_domain", &ctx)?
            .map(|s| match s.as_str() {
                "match_height" => Ok(rw_types::AreaDamageDomain::MatchHeight),
                "surface" => Ok(rw_types::AreaDamageDomain::Surface),
                "both" => Ok(rw_types::AreaDamageDomain::Both),
                other => Err(ModError::InvalidValue {
                    context: format!("{ctx}.area_domain"),
                    message: format!("unknown area_domain '{other}'"),
                }),
            })
            .transpose()?,
        reload_delay_ticks_f32: get_opt_f32(rctx, tbl, "reload_delay_ticks_f32", &ctx)?,
        origin: get_opt_string(rctx, tbl, "origin", &ctx)?
            .map(|s| match s.as_str() {
                "turret" => Ok(rw_types::WeaponOrigin::Turret),
                "hull_forward" => Ok(rw_types::WeaponOrigin::HullForward),
                "center" => Ok(rw_types::WeaponOrigin::Center),
                other => Err(ModError::InvalidValue {
                    context: format!("{ctx}.origin"),
                    message: format!("unknown origin '{other}'"),
                }),
            })
            .transpose()?,
        copy_aim_offset: get_opt_bool(rctx, tbl, "copy_aim_offset", &ctx)?,
        spawn_on_expiry_weapon: get_opt_string(rctx, tbl, "spawn_on_expiry_weapon", &ctx)?,
        instant_reuse_last: get_opt_bool(rctx, tbl, "instant_reuse_last", &ctx)?,
        instant_reuse_last_change_aim: get_opt_bool(
            rctx,
            tbl,
            "instant_reuse_last_change_aim",
            &ctx,
        )?,
        move_with_parent: get_opt_bool(rctx, tbl, "move_with_parent", &ctx)?,
        sweep_offset_px: get_opt_f32(rctx, tbl, "sweep_offset_px", &ctx)?,
        sweep_offset_from_target_radius: get_opt_f32(
            rctx,
            tbl,
            "sweep_offset_from_target_radius",
            &ctx,
        )?,
        sweep_speed: get_opt_f32(rctx, tbl, "sweep_speed", &ctx)?,
    })
}

fn flight_from_lua(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    ctx: &str,
) -> Result<Option<ProjectileFlightProto>, ModError> {
    let Some(ft) = get_opt_table(rctx, tbl, "flight", ctx)? else {
        return Ok(None);
    };
    let ctx = format!("{ctx}.flight");
    Ok(Some(ProjectileFlightProto {
        initial_speed: get_opt_f32(rctx, &ft, "initial_speed", &ctx)?,
        muzzle_offset_tiles: get_opt_f32(rctx, &ft, "muzzle_offset_tiles", &ctx)?,
        vertical_speed_px: get_opt_f32(rctx, &ft, "vertical_speed_px", &ctx)?,
        gravity_px: get_opt_f32(rctx, &ft, "gravity_px", &ctx)?,
        max_speed: get_opt_f32(rctx, &ft, "max_speed", &ctx)?,
        acceleration: get_opt_f32(rctx, &ft, "acceleration", &ctx)?,
        turn_rate_deg_per_tick: get_opt_f32(rctx, &ft, "turn_rate_deg_per_tick", &ctx)?,
        ballistic_apex_tiles: get_opt_f32(rctx, &ft, "ballistic_apex_tiles", &ctx)?,
        ballistic_descent_radius_tiles: get_opt_f32(
            rctx,
            &ft,
            "ballistic_descent_radius_tiles",
            &ctx,
        )?,
        launch_delay_ticks: exact_integer(rctx, &ft, "launch_delay_ticks", &ctx)?,
        life_ticks: exact_integer(rctx, &ft, "life_ticks", &ctx)?,
        delay_move_height_tiles: get_opt_f32(rctx, &ft, "delay_move_height_tiles", &ctx)?,
        fixed_arc_rate_px: get_opt_f32(rctx, &ft, "fixed_arc_rate_px", &ctx)?,
        true_gravity_px: get_opt_f32(rctx, &ft, "true_gravity_px", &ctx)?,
        turn_when_near_deg: get_opt_f32(rctx, &ft, "turn_when_near_deg", &ctx)?,
        wobble_amplitude_px: get_opt_f32(rctx, &ft, "wobble_amplitude_px", &ctx)?,
        wobble_period_ticks: get_opt_f32(rctx, &ft, "wobble_period_ticks", &ctx)?,
        target_ground: get_opt_bool(rctx, &ft, "target_ground", &ctx)?,
    }))
}

fn ability_from_lua(
    rctx: &LuaReadCtx<'_>,
    key: &str,
    tbl: &Table,
    orig: Option<&AbilityDraft>,
) -> Result<AbilityDraft, ModError> {
    let patching_mod = rctx.mod_id;
    let ctx = format!("data.abilities['{key}']");
    let source_mod = orig.map_or_else(|| patching_mod.to_owned(), |o| o.source_mod.clone());
    let (cooldown_ticks, cooldown_seconds) = (
        get_opt_u32(rctx, tbl, "cooldown_ticks", &ctx)?,
        get_opt_f64(rctx, tbl, "cooldown_seconds", &ctx)?,
    );
    Ok(AbilityDraft {
        code_name: key.to_owned(),
        source_mod,
        cooldown_ticks,
        cooldown_seconds,
        energy_cost: get_opt_i32(rctx, tbl, "energy_cost", &ctx)?.unwrap_or(0),
        range: get_opt_f64(rctx, tbl, "range", &ctx)?.unwrap_or(0.0),
        effect: get_opt_string(rctx, tbl, "effect", &ctx)?,
        range_in_pixels: get_opt_bool(rctx, tbl, "range_in_pixels", &ctx)?.unwrap_or_default(),
        effect_amount: get_opt_i32(rctx, tbl, "effect_amount", &ctx)?,
        effect_radius: get_opt_f64(rctx, tbl, "effect_radius", &ctx)?,
        shield_damage_mult_pct: get_opt_u16(rctx, tbl, "shield_damage_mult_pct", &ctx)?,
        transform_target: get_opt_string(rctx, tbl, "transform_target", &ctx)?,
        build_speed_rate: get_opt_f32(rctx, tbl, "build_speed_rate", &ctx)?,
        boost_speed_mult: get_opt_f32(rctx, tbl, "boost_speed_mult", &ctx)?,
        boost_turn_rate_deg_per_tick: get_opt_f32(rctx, tbl, "boost_turn_rate_deg_per_tick", &ctx)?,
        boost_energy_drain_per_tick: get_opt_f32(rctx, tbl, "boost_energy_drain_per_tick", &ctx)?,
        blink_install_ticks: get_opt_u32(rctx, tbl, "blink_install_ticks", &ctx)?,
        blink_cast_ticks: get_opt_u32(rctx, tbl, "blink_cast_ticks", &ctx)?,
        blink_range_tiles: get_opt_f32(rctx, tbl, "blink_range_tiles", &ctx)?,
        spawn_unit: get_opt_string(rctx, tbl, "spawn_unit", &ctx)?,
        spawn_count: get_opt_u16(rctx, tbl, "spawn_count", &ctx)?,
        cast_ticks: get_opt_u32(rctx, tbl, "cast_ticks", &ctx)?,
    })
}

fn game_mode_from_lua(
    rctx: &LuaReadCtx<'_>,
    key: &str,
    tbl: &Table,
    orig: Option<&GameModeDraft>,
) -> Result<GameModeDraft, ModError> {
    let patching_mod = rctx.mod_id;
    let ctx = format!("data.game_modes['{key}']");
    let source_mod = orig.map_or_else(|| patching_mod.to_owned(), |o| o.source_mod.clone());
    let mut extra_rules = BTreeMap::new();
    if let Some(extra) = get_opt_table(rctx, tbl, "extra_rules", &ctx)? {
        for (_, ek, ev) in sorted_table_entries_bounded(&extra, MAX_PATCH_COLLECTION_ITEMS)
            .map_err(|e| rctx.map_lua_err(format!("{ctx}.extra_rules"), &e))?
        {
            let k = expect_string(rctx, &ek, &format!("{ctx}.extra_rules key"))?;
            let val_ctx = format!("{ctx}.extra_rules['{k}']");
            let v = match ev {
                Value::String(s) => rctx.read_lua_string(&s, &val_ctx)?,
                Value::Boolean(b) => {
                    rctx.charge_host_bytes(PATCH_ITEM_OVERHEAD_BYTES)?;
                    b.to_string()
                }
                Value::Integer(i) => {
                    rctx.charge_host_bytes(PATCH_ITEM_OVERHEAD_BYTES)?;
                    i.to_string()
                }
                Value::Number(n) => {
                    if !n.is_finite() {
                        return Err(ModError::InvalidValue {
                            context: val_ctx,
                            message: format!("expected finite number, got {n}"),
                        });
                    }
                    rctx.charge_host_bytes(PATCH_ITEM_OVERHEAD_BYTES)?;
                    n.to_string()
                }
                other => {
                    return Err(ModError::InvalidValue {
                        context: val_ctx,
                        message: format!("unsupported value type: {}", other.type_name()),
                    });
                }
            };
            extra_rules.insert(k, v);
        }
    }

    Ok(GameModeDraft {
        code_name: key.to_owned(),
        source_mod,
        display_name: get_opt_string(rctx, tbl, "display_name", &ctx)?,
        description: get_opt_string(rctx, tbl, "description", &ctx)?.unwrap_or_default(),
        starting_credits: get_opt_i32(rctx, tbl, "starting_credits", &ctx)?.unwrap_or(4_000),
        income_multiplier_pct: get_opt_u16(rctx, tbl, "income_multiplier_pct", &ctx)?
            .unwrap_or(100),
        fog_of_war: get_opt_bool(rctx, tbl, "fog_of_war", &ctx)?.unwrap_or(true),
        fog_mode: get_opt_string(rctx, tbl, "fog_mode", &ctx)?,
        nukes_enabled: get_opt_bool(rctx, tbl, "nukes_enabled", &ctx)?.unwrap_or(true),
        max_players: get_opt_u8(rctx, tbl, "max_players", &ctx)?.unwrap_or(10),
        tech_level_cap: get_opt_u8(rctx, tbl, "tech_level_cap", &ctx)?.unwrap_or(4),
        win_condition: get_opt_string(rctx, tbl, "win_condition", &ctx)?
            .unwrap_or_else(|| String::from("annihilation")),
        extra_rules,
        is_sandbox: get_opt_bool(rctx, tbl, "is_sandbox", &ctx)?,
        allow_nukes: get_opt_bool(rctx, tbl, "allow_nukes", &ctx)?,
        experimental_wars: get_opt_bool(rctx, tbl, "experimental_wars", &ctx)?,
        allow_no_hq_start: get_opt_bool(rctx, tbl, "allow_no_hq_start", &ctx)?.unwrap_or_default(),
    })
}

fn expect_string(rctx: &LuaReadCtx<'_>, value: &Value, ctx: &str) -> Result<String, ModError> {
    match value {
        Value::String(s) => rctx.read_lua_string(s, ctx),
        other => Err(ModError::InvalidValue {
            context: ctx.to_owned(),
            message: format!("expected string, got {}", other.type_name()),
        }),
    }
}

fn expect_table(value: &Value, ctx: &str) -> Result<Table, ModError> {
    match value {
        Value::Table(t) => Ok(t.clone()),
        other => Err(ModError::InvalidValue {
            context: ctx.to_owned(),
            message: format!("expected table, got {}", other.type_name()),
        }),
    }
}

// The sequence iterator and the length operator both permit holes. Inspect
// every raw key first, without allocating according to an untrusted index.
fn dense_len(rctx: &LuaReadCtx<'_>, list: &Table, ctx: &str) -> Result<usize, ModError> {
    let mut occupied = [false; MAX_PATCH_COLLECTION_ITEMS];
    let mut count = 0;
    for pair in list.pairs::<Value, Value>() {
        let (key, _) = pair.map_err(|e| rctx.map_lua_err(ctx.to_owned(), &e))?;
        let index = match key {
            Value::Integer(i) => usize::try_from(i).ok(),
            _ => None,
        };
        let Some(i) = index.filter(|i| (1..=MAX_PATCH_COLLECTION_ITEMS).contains(i)) else {
            let value = match &key {
                Value::Integer(n) => n.to_string(),
                Value::Number(n) => n.to_string(),
                Value::String(s) => rctx.read_lua_string(s, ctx)?,
                _ => key.type_name().to_owned(),
            };
            return Err(ModError::InvalidValue {
                context: format!("{ctx}[{value}]"),
                message: format!(
                    "expected a positive integer index up to {MAX_PATCH_COLLECTION_ITEMS}"
                ),
            });
        };
        occupied[i - 1] = true;
        count += 1;
    }
    if let Some(missing) = occupied[..count].iter().position(|present| !*present) {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}[{}]", missing + 1),
            message: "missing entry in dense list".into(),
        });
    }
    Ok(count)
}

fn read_tile_values<const N: usize>(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    ctx: &str,
    field: &str,
) -> Result<Option<[u8; N]>, ModError> {
    let Some(values) = get_opt_table(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    let invalid = || ModError::InvalidValue {
        context: format!("{ctx}.{field}"),
        message: format!("expected {N} integer grid values from 0 to 32"),
    };
    if dense_len(rctx, &values, &format!("{ctx}.{field}"))? != N {
        return Err(invalid());
    }
    let mut size = [0; N];
    for (i, span) in size.iter_mut().enumerate() {
        let value: Value = values.raw_get(i + 1).map_err(|_| invalid())?;
        let n = match value {
            Value::Integer(n) => u8::try_from(n).ok(),
            Value::Number(n) => (0..=32u8).find(|&v| f64::from(v).to_bits() == n.to_bits()),
            _ => None,
        };
        *span = n.filter(|n| (0..=32).contains(n)).ok_or_else(invalid)?;
    }
    Ok(Some(size))
}

fn get_opt_table(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<Table>, ModError> {
    let val = rctx.field(tbl, field, ctx)?;
    match val {
        Value::Nil => Ok(None),
        Value::Table(t) => Ok(Some(t)),
        other => Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("expected table or nil, got {}", other.type_name()),
        }),
    }
}

fn get_opt_string(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<String>, ModError> {
    let val = rctx.field(tbl, field, ctx)?;
    match val {
        Value::Nil => Ok(None),
        Value::String(s) => rctx
            .read_lua_string(&s, &format!("{ctx}.{field}"))
            .map(Some),
        other => Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("expected string or nil, got {}", other.type_name()),
        }),
    }
}

fn get_opt_bool(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<bool>, ModError> {
    let val = rctx.field(tbl, field, ctx)?;
    match val {
        Value::Nil => Ok(None),
        Value::Boolean(b) => Ok(Some(b)),
        other => Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("expected boolean or nil, got {}", other.type_name()),
        }),
    }
}

fn get_opt_f64(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<f64>, ModError> {
    let val = rctx.field(tbl, field, ctx)?;
    match val {
        Value::Nil => Ok(None),
        Value::Number(n) => {
            if !n.is_finite() {
                return Err(ModError::InvalidValue {
                    context: format!("{ctx}.{field}"),
                    message: format!("expected finite number, got {n}"),
                });
            }
            Ok(Some(n))
        }
        Value::Integer(i) =>
        {
            #[expect(
                clippy::cast_precision_loss,
                reason = "Lua integer to f64 conversion for draft patching"
            )]
            Ok(Some(i as f64))
        }
        other => Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("expected number or nil, got {}", other.type_name()),
        }),
    }
}

fn get_opt_f32(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<f32>, ModError> {
    let Some(n) = get_opt_f64(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    if n.abs() > f64::from(f32::MAX) {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("value {n} out of f32 range"),
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "finite and in the range of f32"
    )]
    Ok(Some(n as f32))
}

fn get_opt_usize(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<usize>, ModError> {
    get_opt_u32(rctx, tbl, field, ctx)?
        .map(usize::try_from)
        .transpose()
        .map_err(|_| ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: String::from("turret index out of range"),
        })
}

/// Tick counts and emitter coordinates must round-trip exactly through the patch table.
fn exact_integer<T: TryFrom<i64>>(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<T>, ModError> {
    let Some(value) = get_opt_f64(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "only integral, exactly representable numbers are converted"
    )]
    if value.fract() == 0.0
        && value.abs() <= MAX_SAFE_LUA_INT
        && let Ok(n) = T::try_from(value as i64)
    {
        return Ok(Some(n));
    }
    Err(ModError::InvalidValue {
        context: format!("{ctx}.{field}"),
        message: format!("expected an in-range integer, got {value}"),
    })
}

fn emitters_from_lua(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    ctx: &str,
) -> Result<Vec<rw_types::registry::EmitterOffset>, ModError> {
    let Some(list) = get_opt_table(rctx, tbl, "emitters", ctx)? else {
        return Ok(Vec::new());
    };
    let len = dense_len(rctx, &list, &format!("{ctx}.emitters"))?;
    if len > usize::from(u8::MAX) {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.emitters[{}]", u8::MAX),
            message: "too many emitters".into(),
        });
    }
    let mut emitters = Vec::with_capacity(len);
    for index in 0..len {
        let context = format!("{ctx}.emitters[{index}]");
        rctx.charge_host_bytes(PATCH_ITEM_OVERHEAD_BYTES)?;
        let value = list
            .raw_get::<Value>(index + 1)
            .map_err(|e| rctx.map_lua_err(context.clone(), &e))?;
        let table = expect_table(&value, &context)?;
        let coord = |field| {
            exact_integer(rctx, &table, field, &context)?.ok_or_else(|| ModError::InvalidValue {
                context: format!("{context}.{field}"),
                message: "missing emitter coordinate".into(),
            })
        };
        emitters.push(rw_types::registry::EmitterOffset {
            forward_px: coord("forward_px")?,
            lateral_px: coord("lateral_px")?,
        });
    }
    Ok(emitters)
}

fn get_opt_u16_vec(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<Vec<u16>>, ModError> {
    let Some(arr) = get_opt_table(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    let field_ctx = format!("{ctx}.{field}");
    let len = dense_len(rctx, &arr, &field_ctx)?;
    rctx.charge_host_bytes(PATCH_ITEM_OVERHEAD_BYTES + len * size_of::<u16>())?;
    let mut out = Vec::with_capacity(len);
    for i in 1..=len {
        let value = arr
            .raw_get::<Value>(i)
            .map_err(|err| rctx.map_lua_err(field_ctx.clone(), &err))?;
        let invalid = || ModError::InvalidValue {
            context: format!("{field_ctx}[{i}]"),
            message: String::from("expected an integer in 0..=65535"),
        };
        let ticks = match value {
            Value::Integer(n) => u16::try_from(n).map_err(|_| invalid())?,
            Value::Number(n) if n.fract() == 0.0 && (0.0..=f64::from(u16::MAX)).contains(&n) => {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "integer in u16 range"
                )]
                {
                    n as u16
                }
            }
            _ => return Err(invalid()),
        };
        out.push(ticks);
    }
    Ok(Some(out))
}

fn get_opt_i32(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<i32>, ModError> {
    let Some(n) = get_opt_f64(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    if !n.is_finite() {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("expected finite integer, got {n}"),
        });
    }
    let rounded = n.round();
    if rounded < f64::from(i32::MIN) || rounded > f64::from(i32::MAX) {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("integer {n} out of i32 range"),
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rounded is explicitly range-checked within i32"
    )]
    Ok(Some(rounded as i32))
}

/// Maximum exact integer magnitude representable in IEEE-754 `f64` (`2^53`).
const MAX_SAFE_LUA_INT: f64 = 9_007_199_254_740_992.0;

fn get_opt_i64(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<i64>, ModError> {
    let Some(n) = get_opt_f64(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    if !n.is_finite() {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("expected finite integer, got {n}"),
        });
    }
    let rounded = n.round();
    if !(-MAX_SAFE_LUA_INT..=MAX_SAFE_LUA_INT).contains(&rounded) {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("integer {n} out of exact Luau integer range"),
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rounded is explicitly range-checked within [-2^53, 2^53] which fits losslessly in i64"
    )]
    Ok(Some(rounded as i64))
}

fn get_opt_u32(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<u32>, ModError> {
    let Some(n) = get_opt_f64(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    if !n.is_finite() || n < 0.0 || n.round() > f64::from(u32::MAX) {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("expected non-negative u32, got {n}"),
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "n is explicitly range-checked within [0, u32::MAX]"
    )]
    Ok(Some(n.round() as u32))
}

fn get_opt_i16(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<i16>, ModError> {
    let Some(v) = get_opt_i32(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    i16::try_from(v)
        .map(Some)
        .map_err(|_| ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("value {v} out of i16 range"),
        })
}

fn get_opt_u16(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<u16>, ModError> {
    let Some(v) = get_opt_u32(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    u16::try_from(v)
        .map(Some)
        .map_err(|_| ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("value {v} out of u16 range"),
        })
}

fn get_opt_u8(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<u8>, ModError> {
    let Some(v) = get_opt_u32(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    u8::try_from(v)
        .map(Some)
        .map_err(|_| ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("value {v} out of u8 range"),
        })
}

fn get_opt_string_vec_opt(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<Vec<String>>, ModError> {
    let Some(arr) = get_opt_table(rctx, tbl, field, ctx)? else {
        return Ok(None);
    };
    let field_ctx = format!("{ctx}.{field}");
    let len = dense_len(rctx, &arr, &field_ctx)?;
    let mut out = Vec::with_capacity(len);
    for i in 1..=len {
        let val = arr
            .raw_get::<Value>(i)
            .map_err(|e| rctx.map_lua_err(field_ctx.clone(), &e))?;
        let text = expect_string(rctx, &val, &field_ctx)?;
        out.push(text);
    }
    Ok(Some(out))
}

fn get_opt_string_vec(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Vec<String>, ModError> {
    Ok(get_opt_string_vec_opt(rctx, tbl, field, ctx)?.unwrap_or_default())
}

fn get_opt_color(
    rctx: &LuaReadCtx<'_>,
    tbl: &Table,
    field: &str,
    ctx: &str,
) -> Result<Option<ColorDraft>, ModError> {
    let field_ctx = format!("{ctx}.{field}");
    let val = rctx.field(tbl, field, ctx)?;
    match val {
        Value::Nil => Ok(None),
        Value::String(s) => rctx
            .read_lua_string(&s, &field_ctx)
            .map(|h| Some(ColorDraft::Hex(h))),
        Value::Integer(i) => u32::try_from(i)
            .map(|u| Some(ColorDraft::Packed(u)))
            .map_err(|_| ModError::InvalidValue {
                context: field_ctx,
                message: format!("packed color {i} out of u32 range"),
            }),
        Value::Number(n) => {
            if !n.is_finite() || n < 0.0 || n > f64::from(u32::MAX) {
                return Err(ModError::InvalidValue {
                    context: field_ctx,
                    message: format!("packed color {n} out of u32 range"),
                });
            }
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "n is explicitly range-checked within [0, u32::MAX]"
            )]
            Ok(Some(ColorDraft::Packed(n.round() as u32)))
        }
        Value::Table(arr) => {
            let len = dense_len(rctx, &arr, &field_ctx)?;
            if len > 4 {
                return Err(ModError::InvalidValue {
                    context: field_ctx,
                    message: String::from(
                        "expected [r,g,b] or [r,g,b,a] color array with at most 4 entries",
                    ),
                });
            }
            let mut channels = Vec::with_capacity(len);
            for i in 1..=len {
                let ch = arr
                    .raw_get::<u8>(i)
                    .map_err(|e| rctx.map_lua_err(field_ctx.clone(), &e))?;
                channels.push(ch);
            }
            match channels.as_slice() {
                [r, g, b] => Ok(Some(ColorDraft::Rgb([*r, *g, *b]))),
                [r, g, b, a] => Ok(Some(ColorDraft::Rgba([*r, *g, *b, *a]))),
                _ => Err(ModError::InvalidValue {
                    context: field_ctx,
                    message: format!(
                        "expected [r,g,b] or [r,g,b,a] color array, got {} entries",
                        channels.len()
                    ),
                }),
            }
        }
        other => Err(ModError::InvalidValue {
            context: field_ctx,
            message: format!("unsupported color value {}", other.type_name()),
        }),
    }
}
