//! Targeted regression tests for all 16 core modding-crate & example-mod fixes:
//! MOD-001, MOD-002, MOD-003, MOD-004, MOD-005, MOD-008, MOD-009, MOD-010,
//! MOD-011, MOD-012, MOD-020, MOD-021, MOD-022, MOD-023, MOD-024, MOD-025.

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rw_modding::{
    LuauRuntime, LuauRuntimeConfig, ModError, ModLoadOptions, ModLoader, PrototypeDrafts,
    SimModBridge, TurretDraft, UnitDraft, UnitFilter, WeaponDraft, apply_luau_patch,
    bake_unit_with_units, generate_luau_typedefs,
};
use rw_types::{Fixed, TeamId, Tick, UnitBehavior, UnitId, UnitTypeId, Vec2Fx, WeaponId};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rw_mod_audit_core_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, rel: &str, bytes: impl AsRef<[u8]>) {
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(&full, bytes).expect("write temp file");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("mkdir dst");
    for entry in fs::read_dir(src).expect("read_dir src") {
        let entry = entry.expect("dir entry");
        let ty = entry.file_type().expect("file_type");
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path);
        } else if ty.is_file() {
            fs::copy(entry.path(), dst_path).expect("copy file");
        }
    }
}

fn minimal_valid_png() -> Vec<u8> {
    vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
        0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0B, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x60,
        0x00, 0x02, 0x00, 0x00, 0x05, 0x00, 0x01, 0x7A, 0x5E, 0xAB, 0x3F, 0x00, 0x00, 0x00, 0x00,
        0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ]
}

fn minimal_valid_wav() -> Vec<u8> {
    let sample_rate: u32 = 22_050;
    let channels: u16 = 1;
    let bits: u16 = 16;
    let stride = channels * (bits / 8);
    let byte_rate = sample_rate * u32::from(stride);
    let data = [0_u8; 4];
    let riff_size = 36_u32 + u32::try_from(data.len()).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&stride.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&u32::try_from(data.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&data);
    out
}

fn write_base_core(dir: &TempDir) {
    dir.write(
        "core/mod.toml",
        "id = \"core\"\nname = \"Core\"\nversion = \"1.0.0\"\n",
    );
    dir.write(
        "core/data/weapons/base.toml",
        "[[weapons]]\ncode_name = \"cannon\"\ndamage = 20\nrange = 8.0\nreload_seconds = 1.0\n",
    );
    dir.write(
        "core/data/units/base.toml",
        r#"
[[units]]
code_name = "tank"
max_hp = 200
cost_credits = 100
move_speed = 2.0
radius = 0.8
sight_range = 10.0
weapons = ["cannon"]
"#,
    );
}

struct StubBridge {
    tick: Tick,
}

impl SimModBridge for StubBridge {
    fn current_tick(&self) -> Tick {
        self.tick
    }
    fn units_in_radius(
        &self,
        _center: Vec2Fx,
        _radius: Fixed,
        _filter: Option<UnitFilter>,
    ) -> Vec<UnitId> {
        Vec::new()
    }
    fn unit_hp(&self, _unit: UnitId) -> Option<i32> {
        None
    }
    fn team_credits(&self, _team: TeamId) -> i32 {
        0
    }
}

fn minimal_unit_draft(code_name: &str) -> UnitDraft {
    let mut draft: UnitDraft = toml::from_str(&format!(
        "code_name = \"{code_name}\"\nmax_hp = 100\nradius = 0.8\nsight_range = 8.0\n"
    ))
    .expect("parse minimal UnitDraft");
    draft.source_mod = String::from("test_mod");
    draft
}

fn minimal_weapon_draft(code_name: &str) -> WeaponDraft {
    let mut draft: WeaponDraft =
        toml::from_str(&format!("code_name = \"{code_name}\"\ndamage = 10\n"))
            .expect("parse minimal WeaponDraft");
    draft.source_mod = String::from("test_mod");
    draft
}

fn minimal_turret_draft(name: &str, weapon: &str) -> TurretDraft {
    toml::from_str(&format!("name = \"{name}\"\nweapon = \"{weapon}\"\n"))
        .expect("parse minimal TurretDraft")
}

// ============================================================================
// MOD-001: local function self-reassignment rollback & mod_state_hash capture
// ============================================================================

#[test]
fn mod001_local_function_self_reassignment_rolls_back_and_hashes() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt.load_mod_script(
        "self_fn",
        r#"
        local function hook(ctx, ev)
            if ev == nil then
                return "ORIGINAL_HOOK"
            end
            if ev.tick == 1 then
                hook = function() return "MUTATED_BY_FAILED_HOOK" end
                error("intentional failure on tick 1")
            end
            if ev.tick == 2 and hook() == "MUTATED_BY_FAILED_HOOK" then
                error("CONFIRMED_ROLLBACK_BYPASS_SELF_FN")
            end
        end
        rw.on_tick(1, hook)
        "#,
    )
    .unwrap();

    let h0 = rt.try_mod_state_hash().unwrap();
    let r1 = rt.dispatch_tick(&StubBridge { tick: Tick(1) }, Tick(1));
    assert_eq!(r1.errors.len(), 1, "tick 1 must report intentional error");
    assert_eq!(
        rt.try_mod_state_hash().unwrap(),
        h0,
        "failed tick 1 must roll back self-reassigned local function and preserve state hash"
    );

    let r2 = rt.dispatch_tick(&StubBridge { tick: Tick(2) }, Tick(2));
    assert!(
        r2.errors.is_empty(),
        "tick 2 must observe rolled-back hook, got errors: {:?}",
        r2.errors
    );

    // Non-failing self-reassignment must change `mod_state_hash()`.
    let mut rt2 = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt2.load_mod_script(
        "self_hash",
        r#"
        local function hook(ctx, ev)
            if ev.tick == 1 then
                hook = function() return "CHANGED" end
            end
        end
        rw.on_tick(1, hook)
        "#,
    )
    .unwrap();
    let before = rt2.try_mod_state_hash().unwrap();
    let r = rt2.dispatch_tick(&StubBridge { tick: Tick(1) }, Tick(1));
    assert!(r.errors.is_empty());
    let after = rt2.try_mod_state_hash().unwrap();
    assert_ne!(
        before, after,
        "mutating a local function binding must perturb mod_state_hash"
    );
}

// ============================================================================
// MOD-002: nested `>` inside generic type annotations (`Array<typeof(1 > 0)>`)
// ============================================================================

#[test]
fn mod002_after_group_handles_nested_gt_in_generic_return_and_param_types() {
    // 1. Return type annotation with `typeof(1 > 0)`.
    let mut rt1 = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt1.load_mod_script(
        "typeof_ret",
        r"
        type Array<T> = { T }
        local count = 0
        local function f(): Array<typeof(1 > 0)>
            return { count > 0 }
        end
        rw.state.ok = f()[1] == false
        ",
    )
    .expect("valid Luau return type Array<typeof(1 > 0)> must compile");
    assert_eq!(
        rt1.eval_string("typeof_ret", "return tostring(rw.state.ok)")
            .unwrap(),
        "true"
    );

    // 2. Parameter list with `Array<typeof(1 > 0)>` followed by captured `secret` parameter.
    let mut rt2 = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt2.load_mod_script(
        "typeof_param",
        r#"
        type Array<T> = { T }
        local function install(a: Array<typeof(1 > 0)>, secret: number)
            rw.on_tick(1, function(ctx, ev)
                if ev.tick == 1 then
                    secret = 999
                    error("fail")
                end
                if ev.tick == 2 and secret == 999 then
                    error("CONFIRMED_ROLLBACK_BYPASS_TYPEOF_PARAM")
                end
                if ev.tick == 3 then
                    secret = 42
                end
            end)
        end
        install({ true }, 0)
        "#,
    )
    .unwrap();

    let h0 = rt2.try_mod_state_hash().unwrap();
    let r1 = rt2.dispatch_tick(&StubBridge { tick: Tick(1) }, Tick(1));
    assert_eq!(r1.errors.len(), 1);
    assert_eq!(rt2.try_mod_state_hash().unwrap(), h0);

    let r2 = rt2.dispatch_tick(&StubBridge { tick: Tick(2) }, Tick(2));
    assert!(
        r2.errors.is_empty(),
        "secret param after Array<typeof(1 > 0)> must roll back, got {:?}",
        r2.errors
    );

    let r3 = rt2.dispatch_tick(&StubBridge { tick: Tick(3) }, Tick(3));
    assert!(r3.errors.is_empty());
    assert_ne!(
        rt2.try_mod_state_hash().unwrap(),
        h0,
        "mutating secret param must perturb mod_state_hash"
    );
}

// ============================================================================
// MOD-008: Luau `type function` / `export type function` in sandbox
// ============================================================================

#[test]
fn mod008_type_function_and_export_type_function_compile_without_runtime_guards() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt.load_mod_script(
        "type_fn_mod",
        r"
        local t = 42
        type function Id(t)
            return t
        end
        export type function IdExport(x)
            for i, v in { 1, 2 } do
                local _ = i + v
            end
            return x
        end
        local v: Id<number> = t
        local w: IdExport<number> = v
        rw.state.val = w
        ",
    )
    .expect("type function and export type function must compile cleanly");
    assert_eq!(
        rt.eval_string("type_fn_mod", "return tostring(rw.state.val)")
            .unwrap(),
        "42"
    );

    // Runtime generalized `for` AFTER a `type function` must STILL be blocked by __rw_guard_iter.
    let mut rt_bad = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    let err = rt_bad
        .load_mod_script(
            "type_fn_guard",
            r"
            type function Keep(t)
                return t
            end
            local tbl = { a = 1, b = 2 }
            for k, v in tbl do
                rw.state[k] = v
            end
            ",
        )
        .expect_err("runtime generalized for after type function must still be blocked");
    assert!(
        err.to_string().contains("generalized") || err.to_string().contains("sorted_pairs"),
        "unexpected error: {err}"
    );
}

// ============================================================================
// MOD-003: Stage-1 patch new prototype key namespace & empty validation
// ============================================================================

#[test]
fn mod003_patcher_rejects_foreign_empty_and_malformed_new_prototype_keys() {
    let mut base = PrototypeDrafts::default();
    base.units
        .insert("core:tank".into(), minimal_unit_draft("core:tank"));
    base.units.get_mut("core:tank").unwrap().source_mod = "core".into();

    let bad_scripts = [
        r#"data.units["core:injected"] = { max_hp = 100 }"#,
        r#"data.units[""] = { max_hp = 100 }"#,
        r#"data.units["unqualified"] = { max_hp = 100 }"#,
        r#"data.units["hijack:a:b"] = { max_hp = 100 }"#,
        r#"data.units["hijack:"] = { max_hp = 100 }"#,
        r#"data.weapons["core:injected_gun"] = { damage = 5 }"#,
        r#"data.abilities["other:injected_ab"] = { cooldown_ticks = 10 }"#,
        r#"data.game_modes["core:injected_mode"] = { starting_credits = 500 }"#,
    ];
    for script in bad_scripts {
        let mut drafts = base.clone();
        let err = apply_luau_patch("hijack", script, &mut drafts, LuauRuntimeConfig::default())
            .expect_err(&format!("must reject invalid new key in: {script}"));
        assert!(
            matches!(err, ModError::InvalidValue { .. }),
            "expected InvalidValue for {script}, got {err:?}"
        );
    }

    // Valid own-namespace insertion succeeds.
    let mut drafts = base;
    apply_luau_patch(
        "hijack",
        r#"data.units["hijack:valid_unit"] = { max_hp = 150 }"#,
        &mut drafts,
        LuauRuntimeConfig::default(),
    )
    .expect("own namespace key must succeed");
    assert!(drafts.units.contains_key("hijack:valid_unit"));
}

// ============================================================================
// MOD-004: `__index` metatable proxy cannot bypass MAX_PATCH_COLLECTION_ITEMS
// ============================================================================

#[test]
fn mod004_metatable_index_proxy_cannot_bypass_dense_len_or_collection_cap() {
    let mut drafts = PrototypeDrafts::default();
    let mut u = minimal_unit_draft("seq_bypass:u1");
    u.source_mod = "seq_bypass".into();
    drafts.units.insert("seq_bypass:u1".into(), u);
    let mut w = minimal_weapon_draft("seq_bypass:w1");
    w.source_mod = "seq_bypass".into();
    drafts.weapons.insert("seq_bypass:w1".into(), w);

    // 1. Weapons string vec proxy with 400 elements: raw dense_len == 0, so 0 items read (not 400!).
    let mut d1 = drafts.clone();
    apply_luau_patch(
        "seq_bypass",
        r#"
        local backing = {}
        for i = 1, 400 do backing[i] = "seq_bypass:w1" end
        data.units["seq_bypass:u1"].weapons = setmetatable({}, { __index = backing })
        "#,
        &mut d1,
        LuauRuntimeConfig::default(),
    )
    .unwrap();
    assert!(
        d1.units["seq_bypass:u1"].weapons.is_empty(),
        "__index proxy must not inject hidden weapons past dense_len"
    );

    // 2. Turrets proxy with 300 entries: raw dense_len == 0 -> 0 turrets read.
    let mut d2 = drafts.clone();
    apply_luau_patch(
        "seq_bypass",
        r#"
        local backing = {}
        for i = 1, 300 do backing[i] = { name = "t" .. tostring(i), weapon = "seq_bypass:w1" } end
        data.units["seq_bypass:u1"].turrets = setmetatable({}, { __index = backing })
        "#,
        &mut d2,
        LuauRuntimeConfig::default(),
    )
    .unwrap();
    assert!(
        d2.units["seq_bypass:u1"].turrets.is_empty(),
        "__index proxy must not inject hidden turrets past dense_len"
    );

    // 3. Emitters proxy with 300 entries: raw dense_len == 0 -> 0 emitters read.
    let mut d3 = drafts.clone();
    apply_luau_patch(
        "seq_bypass",
        r#"
        local backing = {}
        for i = 1, 300 do backing[i] = { forward_px = 1, lateral_px = 0 } end
        data.weapons["seq_bypass:w1"].emitters = setmetatable({}, { __index = backing })
        "#,
        &mut d3,
        LuauRuntimeConfig::default(),
    )
    .unwrap();
    assert!(
        d3.weapons["seq_bypass:w1"].emitters.is_empty(),
        "__index proxy must not inject hidden emitters past dense_len"
    );

    // 4. Color proxy with [255, 0, 128] behind __index: raw dense_len == 0 -> rejected as 0-entry color array!
    let mut d4 = drafts;
    let err = apply_luau_patch(
        "seq_bypass",
        r#"
        local backing = { 255, 0, 128 }
        data.units["seq_bypass:u1"].visual.primary_gunmetal = setmetatable({}, { __index = backing })
        "#,
        &mut d4,
        LuauRuntimeConfig::default(),
    )
    .expect_err("empty proxy color table must not pull channels from __index");
    assert!(matches!(err, ModError::InvalidValue { .. }));
}

// ============================================================================
// MOD-005: `record_patch_attribution` sprite/sfx precedence matches schema.rs
// ============================================================================

#[test]
fn mod005_patch_attribution_prefers_visual_sprite_and_sfx_matching_schema() {
    let dir = TempDir::new("mod005");
    write_base_core(&dir);
    dir.write(
        "mod_a/mod.toml",
        "id = \"mod_a\"\nname = \"Mod A\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^1.0.0\"\n",
    );
    dir.write("mod_a/assets/a_unit.png", minimal_valid_png());
    dir.write("mod_a/assets/a_sfx.wav", minimal_valid_wav());
    dir.write(
        "mod_a/data/weapons/w.toml",
        "[[weapons]]\ncode_name = \"rail\"\ndamage = 25\nsfx = \"assets/a_sfx.wav\"\n",
    );
    dir.write(
        "mod_a/data/units/u.toml",
        "[[units]]\ncode_name = \"mech\"\nmax_hp = 180\nsprite = \"assets/a_unit.png\"\nweapons = [\"rail\"]\n",
    );

    dir.write(
        "mod_b/mod.toml",
        "id = \"mod_b\"\nname = \"Mod B\"\nversion = \"1.0.0\"\n[dependencies]\nmod_a = \"^1.0.0\"\n",
    );
    dir.write("mod_b/assets/b_unit.png", minimal_valid_png());
    dir.write("mod_b/assets/b_sfx.wav", minimal_valid_wav());
    dir.write(
        "mod_b/data/patches.luau",
        r#"
        data.units["mod_a:mech"].visual.sprite = "assets/b_unit.png"
        data.weapons["mod_a:rail"].visual.sfx = "assets/b_sfx.wav"
        "#,
    );

    let pack = ModLoader::new()
        .load_directory(dir.path())
        .expect("visual.sprite and visual.sfx overrides from mod_b must resolve in mod_b dir");
    let mech_id = pack.unit_ids_by_name["mod_a:mech"];
    let rail_id = pack.weapon_ids_by_name["mod_a:rail"];
    assert!(
        pack.unit_sprites[&mech_id].ends_with("mod_b/assets/b_unit.png"),
        "expected mod_b sprite path, got {:?}",
        pack.unit_sprites[&mech_id]
    );
    assert!(
        pack.weapon_sfx[&rail_id].ends_with("mod_b/assets/b_sfx.wav"),
        "expected mod_b sfx path, got {:?}",
        pack.weapon_sfx[&rail_id]
    );
}

// ============================================================================
// MOD-009 & MOD-022: `patch_timing.luau` deployed_delay sibling & weapons guard
// ============================================================================

#[test]
fn mod009_editing_deployed_delay_preserves_undeployed_reload_and_weapon_edit_clears_both() {
    let dir = TempDir::new("mod009");
    write_base_core(&dir);
    dir.write(
        "core/data/units/mobile_t.toml",
        r#"
[[units]]
code_name = "mobile_t"
max_hp = 200
[[units.turrets]]
name = "main"
weapon = "cannon"
reload_delay_ticks_f32 = 70.0
deployed_delay_ticks_f32 = 35.0
"#,
    );
    dir.write(
        "patch_mod/mod.toml",
        "id = \"patch_mod\"\nname = \"Patch\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^1.0.0\"\n",
    );
    dir.write(
        "patch_mod/data/patches.luau",
        r#"data.units["core:mobile_t"].turrets[1].deployed_delay_ticks_f32 = 40.0"#,
    );

    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let unit = pack.registry.unit_by_code_name("core:mobile_t").unwrap();
    let turret = &unit.traits.turrets[0];
    assert_eq!(
        turret.reload_delay_ticks_f32,
        Some(70.0),
        "editing deployed_delay_ticks_f32 must NOT wipe inherited reload_delay_ticks_f32"
    );
    assert_eq!(turret.deployed_delay_ticks_f32, Some(40.0));

    // Editing the underlying weapon reload still invalidates both inherited mount delays.
    dir.write(
        "patch_mod/data/patches.luau",
        r#"data.weapons["core:cannon"].reload_seconds = 2.0"#,
    );
    let pack2 = ModLoader::new().load_directory(dir.path()).unwrap();
    let unit2 = pack2.registry.unit_by_code_name("core:mobile_t").unwrap();
    let turret2 = &unit2.traits.turrets[0];
    assert_eq!(turret2.reload_delay_ticks_f32, None);
    assert_eq!(turret2.deployed_delay_ticks_f32, None);
}

#[test]
fn mod022_patch_timing_guards_non_table_data_weapons_and_weapon_entry() {
    let mut drafts = PrototypeDrafts::default();
    let mut u = minimal_unit_draft("core:mobile_t");
    u.source_mod = "core".into();
    let mut turret = minimal_turret_draft("main", "cannon");
    turret.reload_delay_ticks_f32 = Some(70.0);
    u.turrets.push(turret);
    drafts.units.insert("core:mobile_t".into(), u);
    let mut w = minimal_weapon_draft("core:cannon");
    w.source_mod = "core".into();
    drafts.weapons.insert("core:cannon".into(), w);

    for script in [
        "data.weapons = nil",
        "data.weapons = 42",
        r#"data.weapons["core:cannon"] = 123"#,
    ] {
        let mut d = drafts.clone();
        let res = apply_luau_patch("bad_mod", script, &mut d, LuauRuntimeConfig::default());
        if script == "data.weapons = nil" {
            // `data.weapons = nil` is read as empty weapons map without throwing a raw Lua index error.
            assert!(
                res.is_ok(),
                "data.weapons = nil must not throw raw Lua index error, got {res:?}"
            );
        } else {
            let err = res.expect_err(&format!("expected clean InvalidValue for {script}"));
            assert!(
                matches!(err, ModError::InvalidValue { .. }),
                "expected ModError::InvalidValue (not ScriptError) for {script}, got {err:?}"
            );
        }
    }
}

// ============================================================================
// MOD-010: `turrets_from_lua` preserves `reload_ticks`/`reload_seconds` verbatim
// ============================================================================

#[test]
fn mod010_turrets_from_lua_preserves_reload_fields_and_does_not_corrupt_blame() {
    let dir = TempDir::new("mod010");
    write_base_core(&dir);
    dir.write(
        "mod_a/mod.toml",
        "id = \"mod_a\"\nname = \"Mod A\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^1.0.0\"\n",
    );
    dir.write(
        "mod_a/data/units/broken.toml",
        r#"
[[units]]
code_name = "broken_turret_unit"
max_hp = 100
can_produce = ["nonexistent_unit"]
[[units.turrets]]
name = "main"
weapon = "cannon"
reload_seconds = 1.5
"#,
    );
    dir.write(
        "mod_b/mod.toml",
        "id = \"mod_b\"\nname = \"Mod B\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^1.0.0\"\n",
    );
    dir.write(
        "mod_b/data/units/good.toml",
        "[[units]]\ncode_name = \"innocent_unit\"\nmax_hp = 120\n",
    );
    dir.write("mod_b/data/patches.luau", "-- noop\n");

    let pack = ModLoader::new()
        .load_directory_with_options(
            dir.path(),
            &ModLoadOptions {
                isolate_errors: true,
                ..ModLoadOptions::default()
            },
        )
        .expect("isolated load must skip faulty mod_a and keep innocent mod_b");
    assert!(
        pack.unit_ids_by_name.contains_key("mod_b:innocent_unit"),
        "innocent mod_b must NOT be blamed or isolated; diagnostics={:?}",
        pack.mod_diagnostics
    );
    assert!(
        !pack
            .unit_ids_by_name
            .contains_key("mod_a:broken_turret_unit")
    );
    assert!(
        pack.mod_diagnostics
            .iter()
            .any(|d| d.mod_id == "mod_a" && d.skipped)
    );

    // Also verify reload_seconds/reload_ticks stay visible verbatim to subsequent patches.
    let mut drafts = PrototypeDrafts::default();
    let mut u = minimal_unit_draft("core:t");
    u.source_mod = "core".into();
    let mut turret = minimal_turret_draft("m", "cannon");
    turret.reload_seconds = Some(1.5);
    u.turrets.push(turret);
    drafts.units.insert("core:t".into(), u);
    apply_luau_patch("m1", "-- noop", &mut drafts, LuauRuntimeConfig::default()).unwrap();
    assert_eq!(drafts.units["core:t"].turrets[0].reload_seconds, Some(1.5));
    assert_eq!(drafts.units["core:t"].turrets[0].reload_ticks, None);
    assert_eq!(
        drafts.units["core:t"].turrets[0].reload_delay_ticks_f32,
        None
    );
    apply_luau_patch(
        "m2",
        r#"assert(data.units["core:t"].turrets[1].reload_seconds == 1.5)"#,
        &mut drafts,
        LuauRuntimeConfig::default(),
    )
    .expect("subsequent patch must observe reload_seconds verbatim");
}

// ============================================================================
// MOD-011: `turn_rate_deg_per_sec` rejects values overflowing finite f32/tick
// ============================================================================

#[test]
fn mod011_turn_rate_deg_per_sec_rejects_f32_infinity_overflow() {
    let dir = TempDir::new("mod011");
    write_base_core(&dir);
    dir.write(
        "bad_turn/mod.toml",
        "id = \"bad_turn\"\nname = \"Bad Turn\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^1.0.0\"\n",
    );
    dir.write(
        "bad_turn/data/units/u.toml",
        "[[units]]\ncode_name = \"spin\"\nmax_hp = 100\nturn_rate_deg_per_sec = 1e40\n",
    );
    let err = ModLoader::new()
        .load_directory(dir.path())
        .expect_err("turn_rate_deg_per_sec = 1e40 must be rejected");
    assert!(
        matches!(err, ModError::InvalidValue { .. }),
        "expected InvalidValue, got {err:?}"
    );

    // Same via Stage-1 patch.
    let dir2 = TempDir::new("mod011_patch");
    write_base_core(&dir2);
    dir2.write(
        "bad_patch/mod.toml",
        "id = \"bad_patch\"\nname = \"Bad Patch\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^1.0.0\"\n",
    );
    dir2.write(
        "bad_patch/data/patches.luau",
        r#"data.units["core:tank"].turn_rate_deg_per_sec = 1e41"#,
    );
    let err2 = ModLoader::new()
        .load_directory(dir2.path())
        .expect_err("patched turn_rate_deg_per_sec = 1e40 must be rejected");
    assert!(matches!(err2, ModError::InvalidValue { .. }));
}

// ============================================================================
// MOD-012: Pass-3 error-isolation gaps (module weapon, force_nano/produces_deployed, RegistryError)
// ============================================================================

#[test]
fn mod012_pass3_isolation_blames_community_mod_for_deleted_refs_and_registry_errors() {
    // 1. Deleting a module weapon, force_nano_build_units target, or produces_deployed_units target.
    let dir = TempDir::new("mod012_broken_refs");
    write_base_core(&dir);
    dir.write(
        "core/data/weapons/mod_aa.toml",
        "[[weapons]]\ncode_name = \"mod_aa\"\ndamage = 15\n",
    );
    dir.write(
        "core/data/units/extra.toml",
        r#"
[[units]]
code_name = "helper"
max_hp = 50

[[units]]
code_name = "spider"
max_hp = 500
module_weapons = { aa_turret = "mod_aa" }
force_nano_build_units = ["helper"]
produces_deployed_units = ["helper"]
"#,
    );

    for (mod_id, patch) in [
        ("del_mod_aa", r#"data.weapons["core:mod_aa"] = nil"#),
        ("del_helper", r#"data.units["core:helper"] = nil"#),
    ] {
        let sub = TempDir::new(mod_id);
        copy_dir_recursive(dir.path(), sub.path());
        sub.write(
            &format!("{mod_id}/mod.toml"),
            format!(
                "id = \"{mod_id}\"\nname = \"{mod_id}\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^1.0.0\"\n"
            ),
        );
        sub.write(&format!("{mod_id}/data/patches.luau"), patch);
        let pack = ModLoader::new()
            .load_directory_with_options(
                sub.path(),
                &ModLoadOptions {
                    isolate_errors: true,
                    ..ModLoadOptions::default()
                },
            )
            .expect("core must load cleanly when faulty deleter mod is isolated");
        assert!(
            pack.mod_diagnostics
                .iter()
                .any(|d| d.mod_id == mod_id && d.skipped),
            "expected {mod_id} to be isolated, diagnostics={:?}",
            pack.mod_diagnostics
        );
    }

    // 2. Community unit declaring modular weapon install ability without module_weapons triggers
    // `RegistryError::UnknownModuleWeapon` and is isolated instead of aborting `core`.
    let dir2 = TempDir::new("mod012_registry_err");
    write_base_core(&dir2);
    dir2.write(
        "core/data/abilities/mod_install.toml",
        "[[abilities]]\ncode_name = \"modular_install_small_gun\"\neffect = \"modular_install_small_gun\"\ncooldown_ticks = 60\n",
    );
    dir2.write(
        "bad_modular/mod.toml",
        "id = \"bad_modular\"\nname = \"Bad Modular\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^1.0.0\"\n",
    );
    dir2.write(
        "bad_modular/data/units/broken_spider.toml",
        r#"
[[units]]
code_name = "broken_spider"
max_hp = 500
max_module_slots = 2
abilities = ["modular_install_small_gun"]
"#,
    );
    let pack2 = ModLoader::new()
        .load_directory_with_options(
            dir2.path(),
            &ModLoadOptions {
                isolate_errors: true,
                ..ModLoadOptions::default()
            },
        )
        .expect("core must load cleanly when community unit triggers RegistryError::UnknownModuleWeapon");
    assert!(
        pack2
            .mod_diagnostics
            .iter()
            .any(|d| d.mod_id == "bad_modular" && d.skipped),
        "expected bad_modular to be isolated, diagnostics={:?}",
        pack2.mod_diagnostics
    );
    assert!(
        !pack2
            .unit_ids_by_name
            .contains_key("bad_modular:broken_spider")
    );
}

// ============================================================================
// MOD-020: `bake_behavior` accepts detonator armed via `[[units.turrets]]`
// ============================================================================

#[test]
fn mod020_detonator_armed_via_turrets_bakes_cleanly() {
    let mut weapon_ids = BTreeMap::new();
    weapon_ids.insert(String::from("test_mod:blast"), WeaponId(0));
    let unit_ids = BTreeMap::new();
    let ability_ids = BTreeMap::new();

    let mut draft = minimal_unit_draft("test_mod:bomber_bot");
    draft.behavior = Some(String::from("detonator"));
    draft.turrets.push(minimal_turret_draft("payload", "blast"));

    let (proto, _) =
        bake_unit_with_units(UnitTypeId(0), &draft, &unit_ids, &weapon_ids, &ability_ids)
            .expect("detonator armed via turret must bake cleanly");
    assert_eq!(proto.traits.behavior, Some(UnitBehavior::Detonator));
    assert_eq!(proto.weapons, vec![WeaponId(0)]);

    // Unarmed detonator (no top-level and no turret weapons) is still rejected.
    let mut unarmed = minimal_unit_draft("test_mod:empty_detonator");
    unarmed.behavior = Some(String::from("detonator"));
    let err = bake_unit_with_units(
        UnitTypeId(1),
        &unarmed,
        &unit_ids,
        &weapon_ids,
        &ability_ids,
    )
    .expect_err("unarmed detonator must be rejected");
    assert!(matches!(err, ModError::InvalidValue { .. }));
}

// ============================================================================
// MOD-021: Bounds validation on documented draft fields
// ============================================================================

#[test]
fn mod021_bounds_validation_rejects_out_of_range_unit_weapon_and_visual_fields() {
    type UnitMutator = fn(&mut UnitDraft);
    let unit_ids = BTreeMap::new();
    let weapon_ids = BTreeMap::new();
    let ability_ids = BTreeMap::new();

    let bad_unit_cases: [(&str, UnitMutator); 11] = [
        ("revert_refund_pct > 100", |d| {
            d.revert_refund_pct = Some(101);
        }),
        ("sell_refund_pct > 100", |d| {
            d.sell_refund_pct = Some(101);
        }),
        ("tech_tier == 0", |d| {
            d.tech_tier = Some(0);
        }),
        ("tech_tier == 5", |d| {
            d.tech_tier = Some(5);
        }),
        ("reclaim_price < 0", |d| {
            d.reclaim_price = Some(-1);
        }),
        ("revert_refund < 0", |d| {
            d.revert_refund = Some(-1);
        }),
        ("visual.scale == 0.0", |d| {
            d.visual.scale = Some(0.0);
        }),
        ("visual.scale < 0.0", |d| {
            d.visual.scale = Some(-0.5);
        }),
        ("visual.scale NaN", |d| {
            d.visual.scale = Some(f64::NAN);
        }),
        ("visual.scale inf", |d| {
            d.visual.scale = Some(f64::INFINITY);
        }),
        ("visual.scale underflow to 0", |d| {
            d.visual.scale = Some(1e-9);
        }),
    ];

    for (label, mutate) in bad_unit_cases {
        let mut draft = minimal_unit_draft("test_mod:u");
        mutate(&mut draft);
        let err = bake_unit_with_units(UnitTypeId(0), &draft, &unit_ids, &weapon_ids, &ability_ids)
            .expect_err(&format!("must reject {label}"));
        assert!(
            matches!(err, ModError::InvalidValue { .. }),
            "expected InvalidValue for {label}, got {err:?}"
        );
    }

    // Valid edge values pass.
    let mut good = minimal_unit_draft("test_mod:good");
    good.revert_refund_pct = Some(100);
    good.sell_refund_pct = Some(0);
    good.tech_tier = Some(4);
    good.reclaim_price = Some(0);
    good.revert_refund = Some(0);
    good.visual.scale = Some(0.5);
    bake_unit_with_units(UnitTypeId(0), &good, &unit_ids, &weapon_ids, &ability_ids)
        .expect("in-range unit values must pass");

    // Weapon `shield_pierce_pct > 100` rejected; 100 accepted.
    let mut bad_weapon = minimal_weapon_draft("test_mod:w");
    bad_weapon.shield_pierce_pct = Some(101);
    let err = rw_modding::schema::bake_weapon(WeaponId(0), &bad_weapon)
        .expect_err("shield_pierce_pct = 101 must be rejected");
    assert!(matches!(err, ModError::InvalidValue { .. }));

    let mut good_weapon = minimal_weapon_draft("test_mod:w_ok");
    good_weapon.shield_pierce_pct = Some(100);
    rw_modding::schema::bake_weapon(WeaponId(0), &good_weapon)
        .expect("shield_pierce_pct = 100 must pass");
}

// ============================================================================
// MOD-023: Typedefs include all 12 UnitDraft aliases & optional TurretDraft.weapon
// ============================================================================

#[test]
fn mod023_typedefs_include_unit_aliases_and_optional_turret_weapon_and_match_core_disk() {
    let generated = generate_luau_typedefs();
    for expected in [
        "weapon: string?,",
        "hp: number?,",
        "shield: number?,",
        "cost: number?,",
        "speed: number?,",
        "energy_regen_per_sec: number?,",
        "energy_needs_full_recharge: boolean?,",
        "is_stealth: boolean?,",
        "death_explosion_radius_tiles: number?,",
        "nuke_on_death_radius_tiles: number?,",
        "energy_regen_when_recharging: number?,",
        "requires_landed: boolean?,",
        "ui_target_radius: number?,",
    ] {
        assert!(
            generated.contains(expected),
            "generated rusty_warfare.d.luau missing '{expected}'"
        );
    }

    let on_disk = fs::read_to_string(repo_root().join("mods/core/rusty_warfare.d.luau"))
        .expect("read mods/core/rusty_warfare.d.luau");
    assert_eq!(
        on_disk, generated,
        "mods/core/rusty_warfare.d.luau must match generate_luau_typedefs() byte-for-byte"
    );
}

// ============================================================================
// MOD-024: Pass-3 PNG sprite payload validation & isolation
// ============================================================================

#[test]
fn mod024_png_sprite_validation_rejects_corrupt_payloads_and_isolates_faulty_mod() {
    // 1. Corrupt PNG bytes (wrong signature, bad CRC, zero width, trailing bytes).
    let mut bad_crc = minimal_valid_png();
    let last_idx = bad_crc.len() - 1;
    bad_crc[last_idx] ^= 0xFF;

    let mut trailing = minimal_valid_png();
    trailing.extend_from_slice(b"junk");

    let mut truncated = minimal_valid_png();
    truncated.truncate(20);

    let cases: [(&str, &[u8]); 4] = [
        ("not_png", b"NOT A PNG FILE"),
        ("bad_crc", &bad_crc),
        ("trailing", &trailing),
        ("truncated", &truncated),
    ];

    for (label, payload) in cases {
        // Test unit sprite rejection + isolation.
        let dir = TempDir::new(&format!("mod024_unit_{label}"));
        write_base_core(&dir);
        dir.write(
            "bad_png/mod.toml",
            "id = \"bad_png\"\nname = \"Bad PNG\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^1.0.0\"\n",
        );
        dir.write("bad_png/assets/bad.png", payload);
        dir.write(
            "bad_png/data/units/u.toml",
            "[[units]]\ncode_name = \"u\"\nmax_hp = 100\nsprite = \"assets/bad.png\"\n",
        );

        let err = ModLoader::new()
            .load_directory(dir.path())
            .expect_err(&format!("must reject corrupt unit PNG ({label})"));
        assert!(
            matches!(err, ModError::InvalidValue { .. }),
            "expected InvalidValue for {label}, got {err:?}"
        );

        let isolated = ModLoader::new()
            .load_directory_with_options(
                dir.path(),
                &ModLoadOptions {
                    isolate_errors: true,
                    ..ModLoadOptions::default()
                },
            )
            .expect("core must still load when community mod has corrupt unit PNG");
        assert!(
            isolated
                .mod_diagnostics
                .iter()
                .any(|d| d.mod_id == "bad_png" && d.skipped)
        );

        // Test turret sprite rejection.
        let dir_t = TempDir::new(&format!("mod024_turret_{label}"));
        write_base_core(&dir_t);
        dir_t.write(
            "bad_tpng/mod.toml",
            "id = \"bad_tpng\"\nname = \"Bad Turret PNG\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^1.0.0\"\n",
        );
        dir_t.write("bad_tpng/assets/bad.png", payload);
        dir_t.write(
            "bad_tpng/data/units/u.toml",
            r#"
[[units]]
code_name = "u"
max_hp = 100
[[units.turrets]]
name = "main"
weapon = "cannon"
turret_sprite = "assets/bad.png"
"#,
        );
        let err_t = ModLoader::new()
            .load_directory(dir_t.path())
            .expect_err(&format!("must reject corrupt turret PNG ({label})"));
        assert!(matches!(err_t, ModError::InvalidValue { .. }));
    }
}

// ============================================================================
// MOD-025: `neon_vanguard:rail_striker` is buildable from `core:land_factory_t2`
// ============================================================================

#[test]
fn mod025_neon_vanguard_adds_rail_striker_to_land_factory_t2_can_produce() {
    let stage = TempDir::new("mod025_neon");
    let root = repo_root();
    copy_dir_recursive(&root.join("mods/core"), &stage.path().join("core"));
    copy_dir_recursive(
        &root.join("examples/mods/neon_vanguard"),
        &stage.path().join("neon_vanguard"),
    );

    let pack = ModLoader::new()
        .load_directory(stage.path())
        .expect("core + neon_vanguard must load cleanly with all bounds and PNG checks");
    let factory = pack
        .registry
        .unit_by_code_name("core:land_factory_t2")
        .expect("core:land_factory_t2");
    let striker_id = pack.unit_ids_by_name["neon_vanguard:rail_striker"];
    let tank_id = pack.unit_ids_by_name["core:tank"];

    assert!(
        factory.traits.can_produce.contains(&striker_id),
        "core:land_factory_t2.can_produce must include neon_vanguard:rail_striker"
    );
    assert!(
        factory.traits.can_produce.contains(&tank_id),
        "core:land_factory_t2.can_produce must preserve existing core entries"
    );
    let striker_count = factory
        .traits
        .can_produce
        .iter()
        .filter(|&&id| id == striker_id)
        .count();
    assert_eq!(
        striker_count, 1,
        "rail_striker must not be duplicated in can_produce"
    );
}
