//! Wave 17 Stage 17B regression & complete coverage suite for `rw-modding`.
//!
//! Covers:
//! - P0 #29: Luau sandbox bypass via `;` + `if`-expr inside `for` type annotations & unclosed frames.
//! - P1 #30: Canonical `normalize_game_mode_id` & `seed_game_mode_state`.
//! - P1 #31: Per-mod globals (`mod_envs`) deterministically hashed in `mod_state_hash()`.
//! - P1 #32: Event-table `MemoryError` `gc_collect()` recovery, tick profiler timing, and
//!   transactional `rw.state` + RNG + globals rollback on isolated multi-script failure.
//! - P1 #33: `HotReloadManager` `ModLoadOptions`, `force_reload`, and `.png`/`.wav`/`.tmx` tracking.
//! - P2 #37: `WeaponTraitsProto::friendly_fire` full round-trip, `game_mode_from_lua` `NaN`/`Inf`
//!   rejection, explicit empty `can_target_domains = {}` preservation, negative `ctx:add_shield`.
//! - Complete coverage of all 53+ previously untested `patcher.rs` draft fields, all 7 previously
//!   untested `ModError` variants, `load_directory_with_options_preserving_ids`, `ColorDraft`
//!   variants, single-table TOML files, `schema.rs` validation branches, multi-mod hook ordering
//!   & error isolation, and the full `semver.rs` edge matrix.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rw_modding::schema::{
    arc_degrees_to_half_angle, bake_ability, bake_game_mode, bake_unit_with_units, bake_weapon,
    deg_per_sec_to_turn_rate, parse_color_draft, parse_hex_color, parse_move_domain,
    parse_projectile_kind, parse_silhouette, parse_strategic_icon, parse_trail_style,
    parse_weapon_visual_style,
};
use rw_modding::{
    AbilityDraft, AbilityEvent, AntiNukeSpecDraft, BuildCompleteEvent, CaptureEvent, ColorDraft,
    DEFAULT_GAME_MODE_ID, DamageEvent, FireEvent, GameModeDraft, HotReloadManager,
    HotReloadOutcome, LaserDefenseDraft, LoadedRuntimeScript, LuauRuntime, LuauRuntimeConfig,
    MatchStartEvent, ModError, ModLoadOptions, ModLoader, ModMutation, NukeSpecDraft,
    PrototypeDrafts, SemVer, SimModBridge, SpawnEvent, TurretDraft, UnitDraft, UnitFilter,
    UnitVisualDraft, VersionReq, WeaponDraft, WeaponVisualDraft, apply_luau_patch, f64_to_fixed,
    generate_luau_typedefs, normalize_game_mode_id, parse_manifest_toml, seconds_to_ticks,
    seed_game_mode_state, write_luau_typedefs,
};
use rw_types::{
    AbilityId, BakedRegistry, ChassisSilhouette, Fixed, FogMode, MoveDomain, ProjectileKind,
    RegistryError, Rgba8, StrategicIcon, TeamId, Tick, TrailStyle, UnitId, UnitTypeId, Vec2Fx,
    WeaponId, WeaponVisualStyle,
};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

fn fx(v: f64) -> Fixed {
    f64_to_fixed(v, "expected").unwrap()
}

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rw_w17_modding_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp test dir");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn write(&self, rel: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let full = self.root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(&full, contents).expect("write temp file");
        full
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

struct TestBridge {
    tick: Tick,
}

impl TestBridge {
    const fn new(tick: u64) -> Self {
        Self { tick: Tick(tick) }
    }
}

impl SimModBridge for TestBridge {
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
        Some(100)
    }

    fn team_credits(&self, _team: TeamId) -> i32 {
        4_000
    }
}

fn write_minimal_core(dir: &TempDirGuard) {
    dir.write(
        "core/mod.toml",
        r#"
id = "core"
name = "Core Test Pack"
version = "1.0.0"
"#,
    );
    dir.write(
        "core/data/weapons/base.toml",
        r#"
[[weapons]]
code_name = "base_gun"
kind = "ballistic"
damage = 25
range = 10.0
reload_ticks = 30
projectile_speed = 20.0
"#,
    );
    dir.write(
        "core/data/abilities/base.toml",
        r#"
[[abilities]]
code_name = "base_ability"
cooldown_ticks = 120
energy_cost = 10
range = 5.0
"#,
    );
    dir.write(
        "core/data/units/base.toml",
        r#"
[[units]]
code_name = "base_tank"
display_name = "Base Tank"
move_domain = "land"
max_hp = 200
cost_credits = 300
build_time_ticks = 120
move_speed = 2.0
weapons = ["base_gun"]
abilities = ["base_ability"]

[[units]]
code_name = "base_tank_t2"
display_name = "Base Tank T2"
move_domain = "land"
max_hp = 400
cost_credits = 600
build_time_ticks = 240
move_speed = 2.0
weapons = ["base_gun"]
"#,
    );
    dir.write(
        "core/data/game_modes/base.toml",
        r#"
[[game_modes]]
code_name = "standard_skirmish"
display_name = "Standard"
starting_credits = 4000
"#,
    );
}

#[test]
fn w17_p0_29_sandbox_blocks_semicolon_if_expr_in_for_type_annotation_and_unclosed_frames() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed: 1729,
        ..LuauRuntimeConfig::default()
    })
    .unwrap();

    // 1. Exact live repro from audit #482 #29 MUST be blocked by `__rw_guard_iter`.
    let repro = "local count = 0\nfor k: typeof({ 1; if true then 2 else 3 }), v in { alpha = 1, beta = 2, gamma = 3 } do count += v end";
    let err = rt.load_mod_script("repro_exact", repro).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("generalized table iteration") || msg.contains("forbidden"),
        "expected generalized table iteration rejection, got: {msg}"
    );

    // 2. Variants with multiple semicolons, elseif, nested tables, and backtick interpolation.
    for (name, bypass) in [
        (
            "repro_elseif",
            "for k: typeof({ a = 1; if false then 2 elseif true then 3 else 4; b = 5 }), v in { x = 1, y = 2 } do end",
        ),
        (
            "repro_nested_table_semi",
            "for k: typeof({ 1; { 2; if true then 3 else 4 } }), v in { x = 1, y = 2 } do end",
        ),
        (
            "repro_backtick_semi",
            "for k: typeof(`{ { 1; if true then 2 else 3 } }`), v in { x = 1, y = 2 } do end",
        ),
        (
            "repro_unclosed_if_in_brace",
            "for k: typeof({ if true then 1 }), v in { x = 1 } do end",
        ),
        ("repro_unclosed_for_in_paren", "local x = (for k in t do)"),
        ("repro_stray_in", "local x = 1 in 2"),
        ("repro_for_missing_in", "for k do end"),
        ("repro_unclosed_if_eof", "if true then local x = 1"),
        ("repro_unclosed_for_eof", "for k"),
        ("repro_mismatched_delim", "local x = ( { 1 ) }"),
    ] {
        assert!(
            rt.load_mod_script(name, bypass).is_err(),
            "bypass/malformed source '{name}' MUST be rejected fail-closed"
        );
    }

    // 3. Stage 1 `apply_luau_patch` uses the exact same `prepare_sandboxed_source` guard!
    let mut drafts = PrototypeDrafts::default();
    let patch_err = apply_luau_patch(
        "evil_patch",
        repro,
        &mut drafts,
        LuauRuntimeConfig::default(),
    )
    .unwrap_err();
    assert!(
        patch_err
            .to_string()
            .contains("generalized table iteration"),
        "Stage 1 patcher must also block semicolon if-expr bypass, got: {patch_err}"
    );

    // 4. Valid Luau with `;` + `if`-expr inside `for` type annotation using `rw.sorted_pairs` / `ipairs`,
    //    AND `;` statement separator inside anonymous function in `{ ... }` MUST still work cleanly!
    rt.load_mod_script(
        "valid_semi_constructs",
        r"
local total = 0
for k: typeof({ 1; if true then 2 else 3 }), v in rw.sorted_pairs({ alpha = 10, beta = 20, gamma = 30 }) do
    total += v
end
for i: typeof({ a = 1; if false then 2 else 3 }), v in ipairs({ 1, 2, 3 }) do
    total += v
end
local holder = {
    fn = function()
        local x = 4; if x == 4 then return 5 end
        return 0
    end;
    val = if true then 7 else 8;
}
local top = 1; if top == 1 then total += holder.fn() + holder.val end
rw.state.valid_total = total
",
    )
    .expect("valid Luau semicolon table + statement constructs must pass");
    // 60 + 6 + 5 + 7 = 78
    assert!(
        rt.eval_bool("chk", "return rw.state.valid_total == 78")
            .unwrap()
    );
}

#[test]
fn w17_p1_30_normalize_game_mode_id_and_seed_game_mode_state_canonical() {
    assert_eq!(DEFAULT_GAME_MODE_ID, "standard_skirmish");
    assert_eq!(
        normalize_game_mode_id("standard_skirmish"),
        "standard_skirmish"
    );
    assert_eq!(
        normalize_game_mode_id("core:standard_skirmish"),
        "standard_skirmish"
    );
    assert_eq!(
        normalize_game_mode_id("core:hq_assassination"),
        "hq_assassination"
    );
    assert_eq!(
        normalize_game_mode_id("  CORE:HQ_Assassination  "),
        "hq_assassination"
    );
    assert_eq!(
        normalize_game_mode_id("my_mod:Custom-Mode_2"),
        "custom-mode_2"
    );
    assert_eq!(normalize_game_mode_id("income_wars"), "income_wars");
    assert_eq!(normalize_game_mode_id("sudden_death"), "sudden_death");
    assert_eq!(
        normalize_game_mode_id("no_nukes_tactical"),
        "no_nukes_tactical"
    );
    assert_eq!(normalize_game_mode_id("sandbox"), "sandbox");
    assert_eq!(normalize_game_mode_id(""), "standard_skirmish");
    assert_eq!(normalize_game_mode_id("   "), "standard_skirmish");
    assert_eq!(normalize_game_mode_id("core:"), "standard_skirmish");
    assert_eq!(normalize_game_mode_id("!!!:::"), "standard_skirmish");

    let cfg = LuauRuntimeConfig {
        seed: 1730,
        ..LuauRuntimeConfig::default()
    };
    let mut rt_a = LuauRuntime::new(cfg).unwrap();
    let mut rt_b = LuauRuntime::new(cfg).unwrap();

    // Seed standard_skirmish explicitly (including prefixed form) — both produce identical state & hash!
    assert_eq!(
        seed_game_mode_state(&mut rt_a, "core:standard_skirmish").unwrap(),
        "standard_skirmish"
    );
    assert_eq!(
        seed_game_mode_state(&mut rt_b, "standard_skirmish").unwrap(),
        "standard_skirmish"
    );
    assert_eq!(
        rt_a.game_mode_active().as_deref(),
        Some("standard_skirmish")
    );
    assert_eq!(
        rt_b.game_mode_active().as_deref(),
        Some("standard_skirmish")
    );
    assert_eq!(rt_a.mod_state_hash(), rt_b.mod_state_hash());
    assert!(
        rt_a.eval_bool("chk", "return rw.state.mode_active == 'standard_skirmish'")
            .unwrap()
    );

    // Seed non-default mode with & without `core:` prefix -> identical `rw.state.mode_active` and hash.
    assert_eq!(
        seed_game_mode_state(&mut rt_a, "core:hq_assassination").unwrap(),
        "hq_assassination"
    );
    assert_eq!(
        rt_b.seed_game_mode_state("HQ_Assassination").unwrap(),
        "hq_assassination"
    );
    assert_eq!(rt_a.game_mode_active().as_deref(), Some("hq_assassination"));
    assert_eq!(rt_a.mod_state_hash(), rt_b.mod_state_hash());
}

#[test]
fn w17_p1_31_mod_state_hash_includes_mod_envs_globals_cycle_safe_and_sorted() {
    let cfg = LuauRuntimeConfig {
        seed: 1731,
        ..LuauRuntimeConfig::default()
    };
    let mut rt_a = LuauRuntime::new(cfg).unwrap();
    let mut rt_b = LuauRuntime::new(cfg).unwrap();

    // 1. Mutable per-mod global OUTSIDE `rw.state` must affect `mod_state_hash()`.
    let base_hash = rt_a.mod_state_hash();
    rt_a.load_mod_script(
        "mod_globals",
        r"
counter = 10
nested = { b = 2, a = 1 }
rw.on_tick(1, function()
    counter = counter + 1
end)
",
    )
    .unwrap();
    rt_b.load_mod_script(
        "mod_globals",
        r"
nested = { a = 1, b = 2 }
counter = 10
rw.on_tick(1, function()
    counter = counter + 1
end)
",
    )
    .unwrap();

    let after_load_a = rt_a.mod_state_hash();
    let after_load_b = rt_b.mod_state_hash();
    assert_ne!(
        base_hash, after_load_a,
        "defining per-mod global outside rw.state MUST change mod_state_hash()"
    );
    assert_eq!(
        after_load_a, after_load_b,
        "identical mod globals in different key insertion orders MUST hash identically"
    );

    let bridge = TestBridge::new(1);
    rt_a.dispatch_tick(&bridge, Tick(1));
    assert_ne!(
        after_load_a,
        rt_a.mod_state_hash(),
        "mutating a per-mod global during hook dispatch MUST change mod_state_hash()"
    );
    rt_b.dispatch_tick(&bridge, Tick(1));
    assert_eq!(rt_a.mod_state_hash(), rt_b.mod_state_hash());

    // 2. Cyclic mod global + C function global reference + `__index` trap safety.
    rt_a.load_mod_script(
        "mod_cycle",
        r#"
stdlib_alias = math.floor
cyc = { tag = "loop" }
cyc.self = cyc
trap = { safe = 7 }
setmetatable(trap, { __index = function() while true do end end })
"#,
    )
    .unwrap();
    rt_b.load_mod_script(
        "mod_cycle",
        r#"
cyc = { tag = "loop" }
cyc.self = cyc
trap = { safe = 7 }
setmetatable(trap, { __index = function() while true do end end })
"#,
    )
    .unwrap();
    // Wave 18 [Mod P1-10]: C-function globals in `mod_locals` are hashed deterministically by
    // canonical dot-path name, so defining `stdlib_alias = math.floor` vs `nil` MUST diverge!
    assert_ne!(rt_a.mod_state_hash(), rt_b.mod_state_hash());

    let mut rt_c = LuauRuntime::new(cfg).unwrap();
    rt_c.load_mod_script(
        "mod_globals",
        r"
nested = { a = 1, b = 2 }
counter = 10
rw.on_tick(1, function()
    counter = counter + 1
end)
",
    )
    .unwrap();
    rt_c.dispatch_tick(&bridge, Tick(1));
    rt_c.load_mod_script(
        "mod_cycle",
        r#"
stdlib_alias = math.floor
cyc = { tag = "loop" }
cyc.self = cyc
trap = { safe = 7 }
setmetatable(trap, { __index = function() while true do end end })
"#,
    )
    .unwrap();
    assert_eq!(
        rt_a.mod_state_hash(),
        rt_c.mod_state_hash(),
        "identical C-function global + cyclic table + __index trap must hash deterministically across VMs"
    );

    // 3. Multi-mod load-order invariance of sorted `mod_envs` hashing.
    let mut rt_ord_1 = LuauRuntime::new(cfg).unwrap();
    let mut rt_ord_2 = LuauRuntime::new(cfg).unwrap();
    rt_ord_1.load_mod_script("alpha", "x = 1").unwrap();
    rt_ord_1.load_mod_script("beta", "y = 2").unwrap();
    rt_ord_2.load_mod_script("beta", "y = 2").unwrap();
    rt_ord_2.load_mod_script("alpha", "x = 1").unwrap();
    assert_eq!(rt_ord_1.mod_state_hash(), rt_ord_2.mod_state_hash());
}

#[test]
fn w17_p1_32_gc_collect_event_recovery_profiler_timing_and_isolated_rollback() {
    // 1. Transient MemoryError `gc_collect()` recovery on event-table allocation.
    let tight_cfg = LuauRuntimeConfig {
        max_memory_bytes: 512 * 1024,
        instruction_limit: 50_000,
        seed: 1732,
    };
    let mut rt_gc = LuauRuntime::new(tight_cfg).unwrap();
    rt_gc
        .load_mod_script(
            "gc_test",
            r"
rw.state.ticks = 0
rw.on_tick(1, function(ctx, ev)
    rw.state.ticks += 1
    ctx:give_credits(0, 10)
end)
",
        )
        .unwrap();
    // Trigger a memory-limit failure with unpinned garbage, then verify `dispatch_tick` recovers cleanly.
    let _ = rt_gc.load_mod_script(
        "gc_trash",
        r#"
local junk = {}
for i = 1, 2000 do
    junk[i] = string.rep("X", 512)
end
"#,
    );
    let bridge1 = TestBridge::new(1);
    let rep = rt_gc.dispatch_tick(&bridge1, Tick(1));
    assert!(
        rep.errors.is_empty(),
        "transient GC pressure must recover cleanly: {:?}",
        rep.errors
    );
    assert_eq!(rep.mutations.len(), 1);

    // Permanent memory exhaustion (pinned buffers allocated inside an already-compiled hook
    // filling the cap down to the last 32 bytes so even `gc_collect()` cannot free room)
    // surfaces a structured `HookError` in `report.errors` instead of a silent empty report.
    let mut rt_oom = LuauRuntime::new(LuauRuntimeConfig {
        max_memory_bytes: 1024 * 1024,
        instruction_limit: 500_000,
        seed: 1732,
    })
    .unwrap();
    rt_oom
        .load_mod_script(
            "pin_oom",
            r"
rw.state.pin = {}
rw.state.phase = 1
rw.on_tick(1, function()
    local p = rw.state.phase
    rw.state.phase = p + 1
    local head = rw.state.pin
    if p == 1 then
        for i = 1, 2000 do
            head = { n = head, b = buffer.create(4096) }
            rw.state.pin = head
        end
    elseif p == 2 then
        for i = 1, 2000 do
            head = { n = head, b = buffer.create(128) }
            rw.state.pin = head
        end
    else
        for i = 1, 4000 do
            head = { n = head, a = i, b = i }
            rw.state.pin = head
        end
    end
end)
rw.on_spawn(function() end)
",
        )
        .unwrap();
    for _ in 0..4 {
        let _ = rt_oom.dispatch_tick(&bridge1, Tick(1));
    }
    let oom_rep = rt_oom.dispatch_spawn(
        &bridge1,
        SpawnEvent {
            unit: UnitId::new(1, 1),
            unit_type: UnitTypeId(0),
            team: TeamId(0),
            position: Vec2Fx::from_ints(5, 5),
        },
    );
    assert!(
        !oom_rep.errors.is_empty(),
        "permanent OOM during event allocation MUST surface HookError in report.errors instead of returning silent empty DispatchReport"
    );
    assert!(
        oom_rep
            .errors
            .iter()
            .all(|h| matches!(h.error, ModError::MemoryLimitExceeded { .. })),
        "expected MemoryLimitExceeded in report.errors, got: {:?}",
        oom_rep.errors
    );

    // 2. Tick profiler: `begin_tick_profile` + `dispatch_tick` MUST NOT wipe earlier hooks in same tick!
    let mut rt_prof = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt_prof
        .load_mod_script(
            "prof_mod",
            r"
local function burn()
    local s = 0
    for i = 1, 800 do s += i end
    return s
end
rw.on_spawn(function() rw.state.a = burn() end)
rw.on_damage(function() rw.state.b = burn() end)
rw.on_tick(1, function() rw.state.c = 1 end)
",
        )
        .unwrap();
    let b1 = TestBridge::new(10);
    rt_prof.begin_tick_profile();
    rt_prof.dispatch_spawn(
        &b1,
        SpawnEvent {
            unit: UnitId::new(1, 1),
            unit_type: UnitTypeId(0),
            team: TeamId(0),
            position: Vec2Fx::from_ints(1, 1),
        },
    );
    rt_prof.dispatch_damage(
        &b1,
        DamageEvent {
            target: UnitId::new(1, 1),
            attacker: None,
            amount: 10,
            weapon: None,
        },
    );
    let before_tick_us = rt_prof.profiler_stats()["prof_mod"].last_tick_us;
    let tick_rep = rt_prof.dispatch_tick(&b1, Tick(10));
    assert!(tick_rep.errors.is_empty());
    let after_tick_stats = rt_prof.profiler_stats()["prof_mod"];
    assert_eq!(after_tick_stats.hook_calls, 3);
    assert!(
        after_tick_stats.last_tick_us >= before_tick_us,
        "dispatch_tick wiped earlier same-tick hook timings: before={before_tick_us}us, after={}us",
        after_tick_stats.last_tick_us
    );
    assert_eq!(after_tick_stats.last_tick_us, after_tick_stats.total_us);

    // Explicit `begin_tick_profile()` resets `last_tick_us` to 0 cleanly.
    rt_prof.begin_tick_profile();
    assert_eq!(rt_prof.profiler_stats()["prof_mod"].last_tick_us, 0);

    // 3. Isolated multi-script failure rollback restores `rw.state` (nested, cycle, buffer, vector,
    //    frozen table), deterministic `ChaCha8Rng`, hooks, and mod globals bit-for-bit!
    let dir = TempDirGuard::new("isolated_rollback");
    write_minimal_core(&dir);
    let base_pack = ModLoader::new().load_directory(dir.path()).unwrap();

    let core_script = LoadedRuntimeScript {
        mod_id: String::from("core"),
        relative_path: String::from("scripts/core.luau"),
        source: String::from(
            r"
rw.state.core_ok = true
rw.state.nested = { keep = 42 }
rw.state.vec = vector.create(1, 2, 3)
local buf = buffer.create(4)
buffer.writeu8(buf, 0, 0xAB)
rw.state.buf = buf
rw.state.frozen = table.freeze({ immutable = 9 })
local cyc = { id = 1 }
cyc.self = cyc
rw.state.cyc = cyc
rw.state.r0 = rw.rng_next_u32()
",
        ),
        content_hash: [1; 32],
    };
    let bad_s1 = LoadedRuntimeScript {
        mod_id: String::from("bad_mod"),
        relative_path: String::from("scripts/s1.luau"),
        source: String::from(
            r#"
bad_global = 999
rw.state.core_ok = false
rw.state.nested.keep = -1
rw.state.leaked = "should_be_rolled_back"
buffer.writeu8(rw.state.buf, 0, 0x00)
local _a = rw.rng_next_u32()
local _b = rw.rng_next_u32()
local _c = rw.rng_next_u32()
rw.on_tick(1, function(ctx) ctx:give_credits(0, 777) end)
"#,
        ),
        content_hash: [2; 32],
    };
    let bad_s2 = LoadedRuntimeScript {
        mod_id: String::from("bad_mod"),
        relative_path: String::from("scripts/s2.luau"),
        source: String::from("error('script #2 intentional crash')"),
        content_hash: [3; 32],
    };
    let good_after = LoadedRuntimeScript {
        mod_id: String::from("good_mod"),
        relative_path: String::from("scripts/good.luau"),
        source: String::from(
            r"
rw.state.good_ok = true
rw.state.r_after = rw.rng_next_u32()
rw.on_tick(1, function(ctx) ctx:give_credits(0, 50) end)
",
        ),
        content_hash: [4; 32],
    };

    let mut pack_with_bad = base_pack.clone();
    pack_with_bad.runtime_scripts = vec![core_script.clone(), bad_s1, bad_s2, good_after.clone()];

    let mut pack_control = base_pack;
    pack_control.runtime_scripts = vec![core_script, good_after];

    let rb_cfg = LuauRuntimeConfig {
        seed: 0xDEAD_BEEF,
        ..LuauRuntimeConfig::default()
    };
    let mut rt_isolated = LuauRuntime::new(rb_cfg).unwrap();
    let diags = rt_isolated.load_mod_pack_isolated(&pack_with_bad).unwrap();
    assert_eq!(diags.len(), 1);
    assert_eq!(diags[0].mod_id, "bad_mod");
    assert!(diags[0].skipped);

    let mut rt_ctrl = LuauRuntime::new(rb_cfg).unwrap();
    let ctrl_diags = rt_ctrl.load_mod_pack_isolated(&pack_control).unwrap();
    assert_eq!(ctrl_diags.len(), 0);

    assert!(
        rt_isolated
            .eval_bool(
                "chk",
                "return rw.state.core_ok == true and rw.state.nested.keep == 42 and rw.state.leaked == nil and buffer.readu8(rw.state.buf, 0) == 0xAB and rw.state.good_ok == true and rw.state.frozen.immutable == 9 and rw.state.cyc.self == rw.state.cyc"
            )
            .unwrap()
    );
    assert_eq!(
        rt_isolated.mod_state_hash(),
        rt_ctrl.mod_state_hash(),
        "isolated multi-script rollback MUST leave bit-identical mod_state_hash (rw.state + RNG + mod_envs)"
    );
    assert_eq!(rt_isolated.rng_next_u32(), rt_ctrl.rng_next_u32());

    let tick_b = TestBridge::new(1);
    let rep_iso = rt_isolated.dispatch_tick(&tick_b, Tick(1));
    let rep_ctl = rt_ctrl.dispatch_tick(&tick_b, Tick(1));
    assert_eq!(rep_iso.mutations, rep_ctl.mutations);
    assert_eq!(
        rep_iso.mutations,
        vec![ModMutation::GiveCredits {
            team: TeamId(0),
            amount: 50
        }]
    );
}

#[test]
fn w17_p1_33_hot_reload_load_options_force_reload_and_asset_fingerprints() {
    let dir = TempDirGuard::new("hot_reload_assets");
    write_minimal_core(&dir);
    dir.write(
        "extra_mod/mod.toml",
        r#"
id = "extra_mod"
name = "Extra Mod"
version = "1.0.0"
[dependencies]
core = "^1.0.0"
"#,
    );
    dir.write(
        "extra_mod/data/units/extra.toml",
        r#"
[[units]]
code_name = "extra_scout"
max_hp = 120
"#,
    );
    dir.write("extra_mod/assets/hull.png", b"\x89PNG\r\n\x1a\nfake-v1");
    dir.write("extra_mod/assets/shot.wav", b"RIFF\x00\x00\x00\x00WAVE-v1");
    dir.write("extra_mod/maps/arena.tmx", "<map version=\"1.10\"/>");

    dir.write(
        "disabled_mod/mod.toml",
        r#"
id = "disabled_mod"
name = "Disabled Mod"
version = "1.0.0"
[dependencies]
core = "^1.0.0"
"#,
    );
    dir.write(
        "disabled_mod/data/units/disabled.toml",
        r#"
[[units]]
code_name = "disabled_unit"
max_hp = 99
"#,
    );

    let mut enabled = BTreeSet::new();
    enabled.insert(String::from("extra_mod"));
    let opts = ModLoadOptions {
        enabled_mods: Some(enabled),
        load_order: vec![String::from("core"), String::from("extra_mod")],
        isolate_errors: true,
    };

    let mut mgr =
        HotReloadManager::new_with_options(dir.path(), LuauRuntimeConfig::default(), opts.clone())
            .unwrap();
    assert_eq!(mgr.load_options(), &opts);
    assert!(
        mgr.mod_pack()
            .unit_ids_by_name
            .contains_key("extra_mod:extra_scout")
    );
    assert!(
        !mgr.mod_pack()
            .unit_ids_by_name
            .contains_key("disabled_mod:disabled_unit"),
        "disabled mod must be excluded by HotReloadManager ModLoadOptions"
    );
    // Tracked files include `.png`, `.wav`, and `.tmx`!
    let count = mgr.tracked_file_count();
    assert!(
        count >= 11,
        "expected >= 11 tracked files including png/wav/tmx, got {count}"
    );
    assert!(matches!(mgr.poll_changes(), HotReloadOutcome::Unchanged));

    // 1. Editing `.png`, `.wav`, and `.tmx` each triggers `HotReloadOutcome::Reloaded`!
    for (rel, payload) in [
        (
            "extra_mod/assets/hull.png",
            b"\x89PNG\r\n\x1a\nfake-v2".as_slice(),
        ),
        (
            "extra_mod/assets/shot.wav",
            b"RIFF\x00\x00\x00\x00WAVE-v2".as_slice(),
        ),
        (
            "extra_mod/maps/arena.tmx",
            b"<map version=\"1.10\" width=\"40\"/>".as_slice(),
        ),
    ] {
        dir.write(rel, payload);
        match mgr.poll_changes() {
            HotReloadOutcome::Reloaded { changed_files, .. } => {
                assert!(
                    changed_files.iter().any(|p| p.ends_with(rel)),
                    "expected '{rel}' in changed_files, got {changed_files:?}"
                );
            }
            other => panic!("expected Reloaded on editing '{rel}', got {other:?}"),
        }
    }

    // 2. `force_reload()` works cleanly even when no files changed, preserving IDs!
    let orig_extra_id = mgr.mod_pack().unit_ids_by_name["extra_mod:extra_scout"];
    match mgr.force_reload() {
        HotReloadOutcome::Reloaded {
            changed_files,
            mod_count,
            ..
        } => {
            assert_eq!(changed_files.len(), 0);
            assert_eq!(mod_count, 2);
        }
        other => panic!("expected Reloaded on force_reload, got {other:?}"),
    }
    assert_eq!(
        mgr.mod_pack().unit_ids_by_name["extra_mod:extra_scout"],
        orig_extra_id
    );

    // 3. `set_load_options` enables `disabled_mod` on next `force_reload`!
    let mut opts2 = mgr.load_options().clone();
    opts2.enabled_mods = None;
    mgr.set_load_options(opts2);
    assert!(matches!(
        mgr.force_reload(),
        HotReloadOutcome::Reloaded { mod_count: 3, .. }
    ));
    assert!(
        mgr.mod_pack()
            .unit_ids_by_name
            .contains_key("disabled_mod:disabled_unit")
    );
}

#[test]
fn w17_p2_37_friendly_fire_roundtrip_nan_inf_empty_domains_and_negative_shield() {
    // 1. `friendly_fire` TOML -> `patches.luau` -> `BakedRegistry` round-trip + empty `can_target_domains = {}`.
    let dir = TempDirGuard::new("p2_37");
    write_minimal_core(&dir);
    dir.write(
        "core/data/weapons/ff.toml",
        r#"
[[weapons]]
code_name = "ff_mortar"
kind = "ballistic"
damage = 90
splash_radius = 3.0
friendly_fire = true
can_target_domains = ["land", "hover"]

[[weapons]]
code_name = "no_target_weapon"
kind = "ballistic"
damage = 10
can_target_domains = []
"#,
    );
    dir.write(
        "ff_mod/mod.toml",
        r#"
id = "ff_mod"
name = "FF Patch Mod"
version = "1.0.0"
[dependencies]
core = "^1.0.0"
"#,
    );
    dir.write(
        "ff_mod/data/patches.luau",
        r#"
assert(data.weapons["core:ff_mortar"].friendly_fire == true, "expected friendly_fire=true in Lua")
data.weapons["core:base_gun"].friendly_fire = true
data.weapons["core:base_gun"].can_target_domains = {}
data.weapons["ff_mod:default_domains_gun"] = {
    damage = 40,
    friendly_fire = false,
}
"#,
    );

    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let ff_mortar = pack.registry.weapon_by_code_name("ff_mortar").unwrap();
    assert_eq!(ff_mortar.traits.friendly_fire, Some(true));
    assert_eq!(
        ff_mortar.can_target_domains,
        vec![MoveDomain::Land, MoveDomain::Hover]
    );

    let base_gun = pack.registry.weapon_by_code_name("base_gun").unwrap();
    assert_eq!(base_gun.traits.friendly_fire, Some(true));
    assert!(
        base_gun.can_target_domains.is_empty(),
        "explicit empty can_target_domains = {{}} in patches.luau MUST be preserved!"
    );

    let no_target = pack
        .registry
        .weapon_by_code_name("no_target_weapon")
        .unwrap();
    assert_eq!(no_target.can_target_domains.len(), 0);

    let default_dom = pack
        .registry
        .weapon_by_code_name("ff_mod:default_domains_gun")
        .unwrap();
    assert_eq!(default_dom.traits.friendly_fire, Some(false));
    assert_eq!(
        default_dom.can_target_domains,
        vec![MoveDomain::Land, MoveDomain::Hover, MoveDomain::Amphibious]
    );

    // 2. `game_mode_from_lua`: reject `NaN`, `+Inf`, `-Inf` in `extra_rules` numeric values!
    let mut base_drafts = PrototypeDrafts::default();
    base_drafts.game_modes.insert(
        String::from("core:m"),
        GameModeDraft {
            code_name: String::from("core:m"),
            source_mod: String::from("core"),
            display_name: Some(String::from("Mode")),
            description: String::new(),
            starting_credits: 4_000,
            income_multiplier_pct: 100,
            fog_of_war: true,
            fog_mode: None,
            nukes_enabled: true,
            max_players: 4,
            tech_level_cap: 3,
            win_condition: String::from("annihilation"),
            extra_rules: BTreeMap::new(),
            is_sandbox: None,
            allow_nukes: None,
            experimental_wars: None,
            allow_no_hq_start: false,
        },
    );
    for bad_expr in ["0/0", "1/0", "-1/0"] {
        let mut d = base_drafts.clone();
        let err = apply_luau_patch(
            "bad_gm",
            &format!("data.game_modes['core:m'].extra_rules.bad = {bad_expr}"),
            &mut d,
            LuauRuntimeConfig::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, ModError::InvalidValue { .. }),
            "expected InvalidValue for game_mode extra_rules = {bad_expr}, got {err:?}"
        );
    }
    let mut ok_d = base_drafts;
    apply_luau_patch(
        "ok_gm",
        "data.game_modes['core:m'].extra_rules.num = 2.5; data.game_modes['core:m'].extra_rules.flag = true",
        &mut ok_d,
        LuauRuntimeConfig::default(),
    )
    .unwrap();
    assert_eq!(ok_d.game_modes["core:m"].extra_rules["num"], "2.5");
    assert_eq!(ok_d.game_modes["core:m"].extra_rules["flag"], "true");

    // 3. `ctx:add_shield` rejects negative shield amounts cleanly!
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt.load_mod_script(
        "neg_shield",
        r"
rw.on_spawn(function(ctx, ev)
    ctx:add_shield(ev.unit, -25)
end)
",
    )
    .unwrap();
    rt.load_mod_script(
        "pos_shield",
        r"
rw.on_spawn(function(ctx, ev)
    ctx:add_shield(ev.unit, 0)
    ctx:add_shield(ev.unit, 40)
end)
",
    )
    .unwrap();
    let rep = rt.dispatch_spawn(
        &TestBridge::new(1),
        SpawnEvent {
            unit: UnitId::new(7, 1),
            unit_type: UnitTypeId(0),
            team: TeamId(0),
            position: Vec2Fx::from_ints(2, 2),
        },
    );
    assert_eq!(rep.errors.len(), 1);
    assert_eq!(rep.errors[0].mod_id, "neg_shield");
    assert!(
        rep.errors[0]
            .error
            .to_string()
            .contains("amount must be >= 0")
    );
    assert_eq!(
        rep.mutations,
        vec![
            ModMutation::AddShield {
                unit: UnitId::new(7, 1),
                amount: 0,
            },
            ModMutation::AddShield {
                unit: UnitId::new(7, 1),
                amount: 40,
            },
        ]
    );
}

#[test]
fn w17_cov_all_53_previously_untested_patcher_draft_fields_roundtrip() {
    let dir = TempDirGuard::new("patcher_53_fields");
    write_minimal_core(&dir);
    dir.write(
        "patch_all/mod.toml",
        r#"
id = "patch_all"
name = "All Draft Fields Patch"
version = "1.0.0"
[dependencies]
core = "^1.0.0"
"#,
    );
    dir.write("patch_all/assets/unit.png", b"\x89PNG\r\n\x1a\nunit");
    dir.write("patch_all/assets/turret.png", b"\x89PNG\r\n\x1a\nturret");
    dir.write("patch_all/assets/fire.wav", b"RIFF\x00\x00\x00\x00WAVE");
    dir.write(
        "patch_all/data/patches.luau",
        r##"
local u = data.units["core:base_tank"]
u.role = "builder"
u.is_structure = false
u.requires_resource_node = true
u.income_per_sec = 14
u.cumulative_cost = 950
u.can_build = { "core:base_tank_t2" }
u.can_produce = { "core:base_tank" }
u.upgrade_to = { "core:base_tank_t2" }
u.revert_to = "core:base_tank_t2"
u.revert_refund_pct = 65
u.build_power = 8
u.build_range = 11.5
u.can_reclaim = true
u.can_build_nuke = true
u.repair_per_sec = 18.5
u.self_repair_per_sec = 4.25
u.shield_regen_per_sec = 12.5
u.max_energy = 24.0
u.energy_regen_per_sec = 1.75
u.energy_needs_full_recharge = true
u.production_speed_mult = 2.5
u.embark_on_produce = true
u.over_cliff = true
u.can_submerge = true
u.starts_submerged = true
u.submerged_only = false
u.water_speed = 1.25
u.submerged_speed = 0.75
u.submerged_range = 8.5
u.transport_capacity = 6
u.transport_slot_cost = 2
u.transport_allowed_domains = { "land", "hover" }
u.kill_passengers_on_death = true
u.passenger_heal_per_sec = 3.5
u.is_stealth = true
u.detects_stealth_range = 16.0
u.radar_range = 32.0
u.can_deploy = true
u.deployed_max_shield = 1200
u.deployed_range_bonus = 4.5
u.deployed_reload_mult_pct = 75
u.nuke_on_death = true
u.nuke_on_death_damage = 3200
u.nuke_on_death_radius_tiles = 9.5
u.death_explosion_damage = 450
u.death_explosion_radius_tiles = 4.25
u.death_explosion_friendly_fire = true
u.auto_repair_aura = true
u.max_module_slots = 6
u.tech_tier = 3
u.sell_refund_pct = 75
u.is_fixed_wing = false
u.has_rotor = true
u.is_bomber_overflight = false
u.speed_scale = 1.5
u.starter_unit_only = true
u.energy_regen_when_recharging = 2.25
u.requires_landed = true
u.laser_defense = {
    radius = 14.0,
    max_energy = 100,
    energy_per_shot = 25,
    recharge_per_sec = 5.0,
    needs_full_recharge = true,
    max_energy_micros = 1000000,
    energy_per_shot_micros = 110000,
    recharge_per_tick_micros = 400,
}
u.nuke_spec = {
    build_cost = 9000,
    build_ticks = 2400,
    max_stored = 3,
    core_damage = 5000,
    splash_damage = 4000,
    splash_radius = 11.0,
    launch_speed = 9.0,
    min_range_tiles = 20.0,
}
u.anti_nuke_spec = {
    build_cost = 5000,
    build_ticks = 1500,
    max_stored = 6,
    intercept_radius = 60.0,
    interceptor_speed = 25.0,
    target_radius_tiles = 30.0,
}
u.turrets = {
    {
        name = "main_turret",
        offset_x = 0.5,
        offset_y = -0.25,
        weapon = "core:base_gun",
        arc_degrees = 90.0,
        idle_angle_deg = 15,
        turn_rate_deg_per_sec = 180.0,
        warmup_ticks = 12,
        recoil_distance = 0.25,
    },
    {
        name = "child_turret",
        parent = "main_turret",
        offset_x = 0.25,
        offset_y = 0.25,
        weapon = "core:base_gun",
        arc_degrees = 360.0,
    },
}
u.visual.silhouette = "walker_mech"
u.visual.primary_gunmetal = { 10, 20, 30 }
u.visual.secondary_plate = { 40, 50, 60, 200 }
u.visual.neon_accent = 0x112233FF
u.visual.emissive_intensity = 2.0
u.visual.trail_style = "plasma_exhaust"
u.visual.strategic_icon = "experimental"
u.visual.scale = 1.25

local w = data.weapons["core:base_gun"]
w.burst_count = 3
w.min_range = 2.5
w.shield_pierce_pct = 35
w.building_damage_mult_pct = 80
w.shield_damage_mult_pct = 150
w.deflectable = true
w.deflection_power = 4
w.hits_submerged = true
w.hits_submerged_only_when_submerged = false
w.requires_shooter_in_water = true
w.splash_hits_all_domains = true
w.homing_turn_rate = 320
w.energy_per_shot = 1.5
w.is_lightning = true
w.is_flame = true
w.shield_deflection_mult_pct = 20
w.friendly_fire = true
w.visual.style = "plasma_bolt"
w.visual.neon_glow = { 255, 0, 128 }
w.visual.core_color = { 255, 255, 255, 240 }
w.visual.muzzle_flash = 0xFFAA00FF
w.visual.impact_ring = "#00FF88CC"
w.visual.trail_width = 0.5
w.visual.emissive_intensity = 1.75
"##,
    );

    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let tank = pack.registry.unit_by_code_name("base_tank").unwrap();
    let tank_t2 = pack.registry.unit_by_code_name("base_tank_t2").unwrap();
    let t = &tank.traits;

    assert_eq!(t.role.as_deref(), Some("builder"));
    assert_eq!(t.is_structure, Some(false));
    assert_eq!(t.requires_resource_node, Some(true));
    assert_eq!(t.income_per_sec, Some(14));
    assert_eq!(t.cumulative_cost, Some(950));
    assert_eq!(t.can_build, vec![tank_t2.id]);
    assert_eq!(t.can_produce, vec![tank.id]);
    assert_eq!(t.upgrade_to, vec![tank_t2.id]);
    assert_eq!(t.revert_to, Some(tank_t2.id));
    assert_eq!(t.revert_refund_pct, Some(65));
    assert_eq!(t.build_power, Some(8));
    assert_eq!(t.build_range, Some(fx(11.5)));
    assert_eq!(t.can_reclaim, Some(true));
    assert_eq!(t.can_build_nuke, Some(true));
    assert_eq!(t.repair_per_sec, Some(fx(18.5)));
    assert_eq!(t.self_repair_per_sec, Some(fx(4.25)));
    assert_eq!(t.shield_regen_per_sec, Some(fx(12.5)));
    assert_eq!(t.max_energy, Some(Fixed::from_int(24)));
    assert_eq!(t.energy_regen_per_sec, Some(fx(1.75)));
    assert_eq!(t.energy_needs_full_recharge, Some(true));
    assert_eq!(t.production_speed_mult_pct, Some(250));
    assert_eq!(t.embark_on_produce, Some(true));
    assert_eq!(t.over_cliff, Some(true));
    assert_eq!(t.can_submerge, Some(true));
    assert_eq!(t.starts_submerged, Some(true));
    assert_eq!(t.submerged_only, Some(false));
    assert_eq!(t.water_move_speed, Some(fx(1.25)));
    assert_eq!(t.submerged_move_speed, Some(fx(0.75)));
    assert_eq!(t.submerged_range_override, Some(fx(8.5)));
    assert_eq!(t.transport_capacity, Some(6));
    assert_eq!(t.transport_slot_cost, Some(2));
    assert_eq!(
        t.transport_allowed_domains,
        vec![MoveDomain::Land, MoveDomain::Hover]
    );
    assert_eq!(t.kill_passengers_on_death, Some(true));
    assert_eq!(t.passenger_heal_per_sec, Some(fx(3.5)));
    assert_eq!(t.is_stealth, Some(true));
    assert_eq!(t.detects_stealth_range, Some(Fixed::from_int(16)));
    assert_eq!(t.radar_range, Some(Fixed::from_int(32)));
    assert_eq!(t.can_deploy, Some(true));
    assert_eq!(t.deployed_max_shield, Some(1200));
    assert_eq!(t.deployed_range_bonus, Some(fx(4.5)));
    assert_eq!(t.deployed_reload_mult_pct, Some(75));
    assert_eq!(t.nuke_on_death, Some(true));
    assert_eq!(t.nuke_on_death_damage, Some(3200));
    assert_eq!(t.nuke_on_death_radius, Some(fx(9.5)));
    assert_eq!(t.death_explosion_damage, Some(450));
    assert_eq!(t.death_explosion_radius, Some(fx(4.25)));
    assert_eq!(t.death_explosion_friendly_fire, Some(true));
    assert_eq!(t.auto_repair_aura, Some(true));
    assert_eq!(t.max_module_slots, Some(6));
    assert_eq!(t.tech_tier, Some(3));
    assert_eq!(t.sell_refund_pct, Some(75));
    assert_eq!(t.is_fixed_wing, Some(false));
    assert_eq!(t.has_rotor, Some(true));
    assert_eq!(t.is_bomber_overflight, Some(false));
    assert_eq!(t.speed_scale_pct, Some(150));
    assert_eq!(t.starter_unit_only, Some(true));
    assert_eq!(t.energy_regen_when_recharging_per_sec, Some(fx(2.25)));
    assert_eq!(t.laser_defense_only_when_deployed, Some(true));

    let ld = t.laser_defense.as_ref().unwrap();
    assert_eq!(ld.max_energy_micros, Some(1_000_000));
    assert_eq!(ld.energy_per_shot_micros, Some(110_000));
    assert_eq!(ld.recharge_per_tick_micros, Some(400));
    let ns = t.nuke_spec.as_ref().unwrap();
    assert_eq!(ns.min_range, Some(Fixed::from_int(20)));
    let an = t.anti_nuke_spec.as_ref().unwrap();
    assert_eq!(an.target_intercept_radius, Some(Fixed::from_int(30)));

    assert_eq!(t.turrets.len(), 2);
    assert_eq!(t.turrets[0].arc_degrees, Some(90));
    assert_eq!(t.turrets[0].idle_angle_deg, 15);
    assert_eq!(
        pack.unit_turrets[&tank.id][1].parent.as_deref(),
        Some("main_turret")
    );
    assert_eq!(pack.unit_turrets[&tank.id][0].warmup_ticks, Some(12));

    assert_eq!(tank.visual.silhouette, ChassisSilhouette::WalkerMech);
    assert_eq!(tank.visual.primary_gunmetal, Rgba8::from_rgb(10, 20, 30));
    assert_eq!(
        tank.visual.secondary_plate,
        Rgba8::from_rgba(40, 50, 60, 200)
    );
    assert_eq!(tank.visual.neon_accent, Rgba8(0x1122_33FF));
    assert_eq!(tank.visual.trail_style, TrailStyle::PlasmaExhaust);
    assert_eq!(tank.visual.strategic_icon, StrategicIcon::Experimental);
    assert_eq!(tank.visual.scale, fx(1.25));

    let gun = pack.registry.weapon_by_code_name("base_gun").unwrap();
    let wt = &gun.traits;
    assert_eq!(wt.salvo_count, Some(3));
    assert_eq!(wt.min_range, Some(fx(2.5)));
    assert_eq!(wt.shield_pierce_pct, Some(35));
    assert_eq!(wt.building_damage_mult_pct, Some(80));
    assert_eq!(wt.shield_damage_mult_pct, Some(150));
    assert_eq!(wt.deflectable, Some(true));
    assert_eq!(wt.deflection_cost, Some(4));
    assert_eq!(wt.hits_submerged, Some(true));
    assert_eq!(wt.hits_submerged_only_when_submerged, Some(false));
    assert_eq!(wt.requires_shooter_in_water, Some(true));
    assert_eq!(wt.splash_hits_all_domains, Some(true));
    assert_eq!(wt.homing_turn_rate, Some(320));
    assert_eq!(wt.energy_per_shot, Some(fx(1.5)));
    assert_eq!(wt.is_lightning, Some(true));
    assert_eq!(wt.is_flame, Some(true));
    assert_eq!(wt.shield_defection_mult_pct, Some(20));
    assert_eq!(wt.friendly_fire, Some(true));
    assert_eq!(gun.visual.style, WeaponVisualStyle::PlasmaBolt);
    assert_eq!(gun.visual.neon_glow, Rgba8::from_rgb(255, 0, 128));
    assert_eq!(gun.visual.core_color, Rgba8::from_rgba(255, 255, 255, 240));
    assert_eq!(gun.visual.muzzle_flash, Rgba8(0xFFAA_00FF));
    assert_eq!(gun.visual.impact_ring, Rgba8::from_rgba(0, 255, 136, 0xCC));
}

#[test]
fn w17_cov_all_7_untested_mod_error_variants_and_preserving_ids() {
    // 1. ModError::InvalidToml
    let err_toml = parse_manifest_toml("id = [broken").unwrap_err();
    assert!(matches!(err_toml, ModError::InvalidToml(_)));

    // 2. ModError::Io (non-existent mods directory & unwritable path for write_luau_typedefs)
    let missing_dir = std::env::temp_dir().join("rw_w17_definitely_does_not_exist_99999");
    let err_io = ModLoader::new().load_directory(&missing_dir).unwrap_err();
    assert!(matches!(err_io, ModError::Io { .. }));
    let dir_tmp = TempDirGuard::new("io_typedef_err");
    // Attempting to write a file directly onto an existing directory path triggers ModError::Io.
    let err_write = write_luau_typedefs(dir_tmp.path()).unwrap_err();
    assert!(matches!(err_write, ModError::Io { .. }));

    // 3. ModError::DuplicateModId
    let dup_dir = TempDirGuard::new("dup_id");
    dup_dir.write(
        "dir_a/mod.toml",
        "id = \"dup_mod\"\nname = \"A\"\nversion = \"1.0.0\"\n",
    );
    dup_dir.write(
        "dir_b/mod.toml",
        "id = \"dup_mod\"\nname = \"B\"\nversion = \"1.0.0\"\n",
    );
    let err_dup = ModLoader::new().load_directory(dup_dir.path()).unwrap_err();
    assert!(matches!(err_dup, ModError::DuplicateModId { ref id } if id == "dup_mod"));

    // 4. ModError::InvalidVersion
    let bad_ver_dir = TempDirGuard::new("bad_ver");
    bad_ver_dir.write(
        "bad/mod.toml",
        "id = \"bad\"\nname = \"Bad\"\nversion = \"1.2.3.4\"\n",
    );
    let err_ver = ModLoader::new()
        .load_directory(bad_ver_dir.path())
        .unwrap_err();
    assert!(matches!(err_ver, ModError::InvalidVersion { ref mod_id, .. } if mod_id == "bad"));

    // 5. ModError::InvalidVersionReq
    let bad_req_dir = TempDirGuard::new("bad_req");
    write_minimal_core(&bad_req_dir);
    bad_req_dir.write(
        "dep/mod.toml",
        "id = \"dep\"\nname = \"Dep\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \">>>bad\"\n",
    );
    let err_req = ModLoader::new()
        .load_directory(bad_req_dir.path())
        .unwrap_err();
    assert!(matches!(
        err_req,
        ModError::InvalidVersionReq { ref mod_id, ref dependency, .. }
        if mod_id == "dep" && dependency == "core"
    ));

    // 6. ModError::PrototypeOverflow + direct `load_directory_with_options_preserving_ids`!
    let ovf_dir = TempDirGuard::new("overflow_preserving");
    write_minimal_core(&ovf_dir);
    let pinned_units = (0..=u16::MAX)
        .map(|raw| (format!("retired:{raw}"), UnitTypeId(raw)))
        .collect();
    let err_unit_ovf = ModLoader::new()
        .load_directory_with_options_preserving_ids(
            ovf_dir.path(),
            &ModLoadOptions::default(),
            &pinned_units,
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .unwrap_err();
    assert!(matches!(
        err_unit_ovf,
        ModError::PrototypeOverflow { kind: "unit", .. }
    ));

    let pinned_weapons = (0..=u16::MAX)
        .map(|raw| (format!("retired:{raw}"), WeaponId(raw)))
        .collect();
    let err_weap_ovf = ModLoader::new()
        .load_directory_with_options_preserving_ids(
            ovf_dir.path(),
            &ModLoadOptions::default(),
            &BTreeMap::new(),
            &pinned_weapons,
            &BTreeMap::new(),
        )
        .unwrap_err();
    assert!(matches!(
        err_weap_ovf,
        ModError::PrototypeOverflow { kind: "weapon", .. }
    ));

    let pinned_abilities = (0..=u16::MAX)
        .map(|raw| (format!("retired:{raw}"), AbilityId(raw)))
        .collect();
    let err_ab_ovf = ModLoader::new()
        .load_directory_with_options_preserving_ids(
            ovf_dir.path(),
            &ModLoadOptions::default(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &pinned_abilities,
        )
        .unwrap_err();
    assert!(matches!(
        err_ab_ovf,
        ModError::PrototypeOverflow {
            kind: "ability",
            ..
        }
    ));

    // Happy-path `load_directory_with_options_preserving_ids` keeps custom pinned IDs intact!
    let mut happy_units = BTreeMap::new();
    happy_units.insert(String::from("core:base_tank"), UnitTypeId(42));
    let mut happy_weapons = BTreeMap::new();
    happy_weapons.insert(String::from("core:base_gun"), WeaponId(17));
    let mut happy_abilities = BTreeMap::new();
    happy_abilities.insert(String::from("core:base_ability"), AbilityId(9));
    let pack = ModLoader::new()
        .load_directory_with_options_preserving_ids(
            ovf_dir.path(),
            &ModLoadOptions::default(),
            &happy_units,
            &happy_weapons,
            &happy_abilities,
        )
        .unwrap();
    assert_eq!(pack.unit_ids_by_name["core:base_tank"], UnitTypeId(42));
    assert_eq!(pack.unit_ids_by_name["core:base_tank_t2"], UnitTypeId(43));
    assert_eq!(pack.weapon_ids_by_name["core:base_gun"], WeaponId(17));
    assert_eq!(pack.ability_ids_by_name["core:base_ability"], AbilityId(9));

    // 7. ModError::Registry
    let reg_err = BakedRegistry::bake(
        Vec::new(),
        vec![
            pack.registry.units[0].clone(),
            pack.registry.units[0].clone(),
        ],
        pack.registry.weapons.clone(),
        pack.registry.abilities.clone(),
    )
    .unwrap_err();
    let mod_reg_err = ModError::from(reg_err);
    assert!(matches!(
        mod_reg_err,
        ModError::Registry(RegistryError::DuplicateUnitId(_))
    ));
}

#[test]
fn w17_cov_color_draft_variants_single_table_toml_and_schema_validation_branches() {
    // 1. All 4 `ColorDraft` variants directly + via single-table TOML files (`UnitFileToml::Single`,
    //    `WeaponFileToml::Single`, `AbilityFileToml::Single`, `GameModeFileToml::Single`).
    assert_eq!(
        parse_color_draft(&ColorDraft::Hex(String::from("#112233")), "c").unwrap(),
        Rgba8::from_rgb(0x11, 0x22, 0x33)
    );
    assert_eq!(
        parse_color_draft(&ColorDraft::Hex(String::from("44556677")), "c").unwrap(),
        Rgba8::from_rgba(0x44, 0x55, 0x66, 0x77)
    );
    assert_eq!(
        parse_color_draft(&ColorDraft::Rgb([1, 2, 3]), "c").unwrap(),
        Rgba8::from_rgb(1, 2, 3)
    );
    assert_eq!(
        parse_color_draft(&ColorDraft::Rgba([4, 5, 6, 7]), "c").unwrap(),
        Rgba8::from_rgba(4, 5, 6, 7)
    );
    assert_eq!(
        parse_color_draft(&ColorDraft::Packed(0xAABB_CCDD), "c").unwrap(),
        Rgba8(0xAABB_CCDD)
    );

    let single_dir = TempDirGuard::new("single_table_toml");
    single_dir.write(
        "solo/mod.toml",
        "id = \"solo\"\nname = \"Solo Tables\"\nversion = \"1.0.0\"\n",
    );
    single_dir.write(
        "solo/data/weapons/laser.toml",
        r##"
code_name = "solo_laser"
kind = "beam"
damage = 55
range = 14.0
reload_seconds = 1.5
projectile_speed = 0.0
friendly_fire = true
[visual]
style = "laser_beam"
neon_glow = [10, 200, 255]
core_color = [255, 255, 255, 220]
muzzle_flash = 0xFF8800FF
impact_ring = "#00FFAA"
"##,
    );
    single_dir.write(
        "solo/data/abilities/dash.toml",
        r#"
code_name = "solo_dash"
cooldown_seconds = 5.0
energy_cost = 15
range = 8.0
"#,
    );
    single_dir.write(
        "solo/data/units/striker.toml",
        r#"
code_name = "solo_striker"
display_name = "Solo Striker"
move_domain = "hover"
max_hp = 300
cost_credits = 500
build_time_seconds = 5.0
move_speed = 2.5
weapons = ["solo_laser"]
abilities = ["solo_dash"]
[visual]
silhouette = "hover_skirt"
primary_gunmetal = [30, 40, 50]
secondary_plate = [60, 70, 80, 250]
neon_accent = 0x00F0FFFF
trail_style = "hover_pulse"
strategic_icon = "tank"
"#,
    );
    single_dir.write(
        "solo/data/game_modes/blitz.toml",
        r#"
code_name = "solo_blitz"
display_name = "Solo Blitz"
starting_credits = 8000
fog_mode = "regular"
max_players = 6
tech_level_cap = 3
"#,
    );

    let pack = ModLoader::new().load_directory(single_dir.path()).unwrap();
    assert_eq!(pack.registry.units.len(), 1);
    assert_eq!(pack.registry.weapons.len(), 1);
    assert_eq!(pack.registry.abilities.len(), 1);
    assert_eq!(pack.game_modes.len(), 1);
    let striker = &pack.registry.units[0];
    assert_eq!(striker.visual.primary_gunmetal, Rgba8::from_rgb(30, 40, 50));
    assert_eq!(
        striker.visual.secondary_plate,
        Rgba8::from_rgba(60, 70, 80, 250)
    );
    assert_eq!(striker.visual.neon_accent, Rgba8(0x00F0_FFFF));
    let laser = &pack.registry.weapons[0];
    assert_eq!(laser.traits.friendly_fire, Some(true));
    assert_eq!(laser.visual.neon_glow, Rgba8::from_rgb(10, 200, 255));
    assert_eq!(
        laser.visual.core_color,
        Rgba8::from_rgba(255, 255, 255, 220)
    );
    assert_eq!(laser.visual.muzzle_flash, Rgba8(0xFF88_00FF));
    assert_eq!(pack.game_modes[0].fog_mode, Some(FogMode::Regular));

    // 2. Numeric & enum `schema.rs` parsers + `InvalidValue` validation branches.
    assert!(f64_to_fixed(f64::NAN, "t").is_err());
    assert!(f64_to_fixed(f64::INFINITY, "t").is_err());
    assert!(f64_to_fixed(40_000.0, "t").is_err());
    assert!(f64_to_fixed(-40_000.0, "t").is_err());
    assert_eq!(f64_to_fixed(1.5, "t").unwrap(), fx(1.5));

    assert!(seconds_to_ticks(f64::NAN, "t").is_err());
    assert!(seconds_to_ticks(-0.1, "t").is_err());
    assert!(seconds_to_ticks(1e15, "t").is_err());
    assert_eq!(seconds_to_ticks(2.5, "t").unwrap(), 150);

    assert!(deg_per_sec_to_turn_rate(f64::NAN, "t").is_err());
    assert!(deg_per_sec_to_turn_rate(-1.0, "t").is_err());
    assert_eq!(deg_per_sec_to_turn_rate(1e9, "t").unwrap(), u16::MAX);

    assert!(arc_degrees_to_half_angle(f64::NAN, "t").is_err());
    assert!(arc_degrees_to_half_angle(-1.0, "t").is_err());
    assert!(arc_degrees_to_half_angle(361.0, "t").is_err());
    assert_eq!(arc_degrees_to_half_angle(360.0, "t").unwrap(), 32_768);
    assert_eq!(arc_degrees_to_half_angle(0.0, "t").unwrap(), 0);

    assert!(parse_hex_color("#12345", "c").is_err());
    assert!(parse_hex_color("#ZZZZZZ", "c").is_err());
    assert!(parse_hex_color("#123456789", "c").is_err());

    assert_eq!(parse_move_domain("ground", "d").unwrap(), MoveDomain::Land);
    assert_eq!(parse_move_domain("sea", "d").unwrap(), MoveDomain::Naval);
    assert_eq!(
        parse_move_domain("hovercraft", "d").unwrap(),
        MoveDomain::Hover
    );
    assert_eq!(
        parse_move_domain("amphib", "d").unwrap(),
        MoveDomain::Amphibious
    );
    assert_eq!(parse_move_domain("vtol", "d").unwrap(), MoveDomain::Air);
    assert!(parse_move_domain("space", "d").is_err());

    assert_eq!(
        parse_projectile_kind("shell", "k").unwrap(),
        ProjectileKind::Ballistic
    );
    assert_eq!(
        parse_projectile_kind("missile", "k").unwrap(),
        ProjectileKind::Homing
    );
    assert_eq!(
        parse_projectile_kind("laser", "k").unwrap(),
        ProjectileKind::Beam
    );
    assert_eq!(
        parse_projectile_kind("hitscan", "k").unwrap(),
        ProjectileKind::InstantHit
    );
    assert_eq!(
        parse_projectile_kind("nuclear", "k").unwrap(),
        ProjectileKind::Nuke
    );
    assert_eq!(
        parse_projectile_kind("interceptor", "k").unwrap(),
        ProjectileKind::AntiNuke
    );
    assert!(parse_projectile_kind("plasma_banana", "k").is_err());

    for valid_sil in [
        "tank", "wheeled", "hover", "spider", "gunship", "jet", "ship", "sub", "bastion",
        "factory", "silo", "titan",
    ] {
        assert!(parse_silhouette(valid_sil, "s").is_ok());
    }
    assert!(parse_silhouette("unknown_hull", "s").is_err());

    for valid_trail in [
        "none",
        "wake",
        "plasma",
        "hover",
        "contrail",
        "contrail_amber",
        "spark",
    ] {
        assert!(parse_trail_style(valid_trail, "t").is_ok());
    }
    assert!(parse_trail_style("unknown_trail", "t").is_err());

    for valid_icon in [
        "scout",
        "armor",
        "artillery",
        "aa",
        "fighter",
        "bomber",
        "naval",
        "sub",
        "engineer",
        "factory",
        "extractor",
        "turret",
        "nuke",
        "titan",
    ] {
        assert!(parse_strategic_icon(valid_icon, "i").is_ok());
    }
    assert!(parse_strategic_icon("unknown_icon", "i").is_err());

    for valid_wstyle in [
        "tracer",
        "railgun",
        "plasma",
        "beam",
        "ion",
        "missile",
        "artillery",
        "nuke",
        "flak",
    ] {
        assert!(parse_weapon_visual_style(valid_wstyle, "w").is_ok());
    }
    assert!(parse_weapon_visual_style("unknown_style", "w").is_err());

    // 3. `bake_weapon`, `bake_ability`, `bake_unit_with_units`, `bake_game_mode` validation branches.
    let base_weapon = WeaponDraft {
        weapon_class: None,
        battery: None,
        barrel_px: None,
        pivot_px: None,
        rear_pivot_px: None,
        lateral_px: None,
        mirrored_mounts: None,
        aim_accel_tenths: None,
        code_name: String::from("test:w"),
        source_mod: String::from("test"),
        kind: String::from("ballistic"),
        damage: 10,
        splash_radius: 0.0,
        range: 10.0,
        reload_ticks: Some(30),
        reload_seconds: None,
        projectile_speed: 10.0,
        can_target_domains: vec![String::from("land")],
        visual: WeaponVisualDraft::default(),
        sfx: None,
        salvo_count: None,
        min_range: None,
        shield_pierce_pct: None,
        building_damage_mult_pct: None,
        shield_damage_mult_pct: None,
        deflectable: None,
        deflection_cost: None,
        hits_submerged: None,
        hits_submerged_only_when_submerged: None,
        requires_shooter_in_water: None,
        splash_hits_all_domains: None,
        homing_turn_rate: None,
        ramped_reload_ticks: None,
        ramped_reload_seconds: None,
        energy_per_shot: None,
        is_lightning: None,
        flame_cone: None,
        armour_ignore_amount: 0,
        area_damage_no_falloff: None,
        area_radius_from_edge: false,
        secondary_splash_radius: None,
        emitters: vec![],
        shield_defection_mult_pct: None,
        splash_damage: None,
        submerged_target_only: None,
        friendly_fire: None,
        target_ground_spread_px: None,
        speed_spread: None,
        tracks_live_target: None,
        auto_retarget_on_dead: None,
        mount_turn_rate_deg_per_sec: None,
        salvo_stagger_ticks: None,
        energy_per_salvo_shot: None,
        continuous_ramping_beam: None,
        range_in_pixels: None,
        requires_shooter_submerged: None,
        requires_shooter_surfaced: None,
        warmup_ticks: None,
        split_target_ground_spread_px: None,
        flight: None,
        area_hit_underwater_always: None,
        area_domain: None,
        reload_delay_ticks_f32: None,
        origin: None,
        copy_aim_offset: None,
        spawn_on_expiry_weapon: None,
        instant_reuse_last: None,
        instant_reuse_last_change_aim: None,
        move_with_parent: None,
        sweep_offset_px: None,
        sweep_offset_from_target_radius: None,
        sweep_speed: None,
    };
    let weapon_mutations: &[fn(&mut WeaponDraft)] = &[
        |w| w.damage = -1,
        |w| w.splash_radius = -1.0,
        |w| w.range = -1.0,
        |w| w.projectile_speed = -1.0,
        |w| w.armour_ignore_amount = -1,
        |w| w.splash_damage = Some(-5),
        |w| w.min_range = Some(-2.0),
        |w| w.energy_per_shot = Some(-0.5),
        |w| w.kind = String::from("invalid_kind"),
    ];
    for mutate in weapon_mutations {
        let mut w = base_weapon.clone();
        mutate(&mut w);
        assert!(matches!(
            bake_weapon(WeaponId(0), &w),
            Err(ModError::InvalidValue { .. })
        ));
    }

    let base_ability = AbilityDraft {
        range_in_pixels: false,
        effect_amount: None,
        effect_radius: None,
        shield_damage_mult_pct: None,
        code_name: String::from("test:ab"),
        source_mod: String::from("test"),
        cooldown_ticks: None,
        cooldown_seconds: Some(2.0),
        energy_cost: 0,
        range: 5.0,
        effect: None,
        transform_target: None,
        build_speed_rate: None,
        boost_speed_mult: None,
        boost_turn_rate_deg_per_tick: None,
        boost_energy_drain_per_tick: None,
        blink_install_ticks: None,
        blink_cast_ticks: None,
        blink_range_tiles: None,
        spawn_unit: None,
        spawn_count: None,
        cast_ticks: None,
    };
    let mut bad_ab1 = base_ability.clone();
    bad_ab1.energy_cost = -1;
    assert!(matches!(
        bake_ability(AbilityId(0), &bad_ab1),
        Err(ModError::InvalidValue { .. })
    ));
    let mut bad_ab2 = base_ability.clone();
    bad_ab2.range = -1.0;
    assert!(matches!(
        bake_ability(AbilityId(0), &bad_ab2),
        Err(ModError::InvalidValue { .. })
    ));
    let mut bad_ab3 = base_ability;
    bad_ab3.cooldown_seconds = Some(-1.0);
    assert!(matches!(
        bake_ability(AbilityId(0), &bad_ab3),
        Err(ModError::InvalidValue { .. })
    ));

    let mut base_unit: UnitDraft = toml::from_str(
        r#"
code_name = "test:u"
source_mod = "test"
max_hp = 100
"#,
    )
    .unwrap();
    base_unit.visual = UnitVisualDraft::default();
    let unit_mutations: &[fn(&mut UnitDraft)] = &[
        |u| u.max_hp = 0,
        |u| u.max_shield = -1,
        |u| u.cost_credits = -1,
        |u| u.move_speed = -0.5,
        |u| u.radius = 0.0,
        |u| u.sight_range = -1.0,
        |u| u.production_speed_mult = Some(0.0),
        |u| u.speed_scale = Some(-1.0),
        |u| u.max_damage_per_hit = Some(0),
        |u| u.cumulative_cost = Some(-10),
        |u| u.deployed_max_shield = Some(-1),
        |u| u.armour = -2,
        |u| u.armour_min_damage_to_keep = Some(-1),
        |u| u.death_explosion_damage = Some(-5),
        |u| u.nuke_on_death_damage = Some(-5),
        |u| {
            u.laser_defense = Some(LaserDefenseDraft {
                radius: -1.0,
                ..LaserDefenseDraft::default()
            });
        },
        |u| {
            u.nuke_spec = Some(NukeSpecDraft {
                build_cost: -1,
                ..NukeSpecDraft::default()
            });
        },
        |u| {
            u.anti_nuke_spec = Some(AntiNukeSpecDraft {
                build_cost: -1,
                ..AntiNukeSpecDraft::default()
            });
        },
        |u| {
            u.turrets = vec![TurretDraft {
                name: String::from("bad_idle"),
                parent: None,
                offset_x: 0.0,
                offset_y: 0.0,
                weapon: String::from("test:w"),
                arc_degrees: 90.0,
                idle_angle_deg: 400,
                turn_rate_deg_per_sec: 180.0,
                warmup_seconds: None,
                warmup_ticks: None,
                recoil_distance: 0.0,
                turret_sprite: None,
                firing_arc_deg: None,
                link_reload_with: None,
                link_delay_master: None,
                warmup_calldown_pct: None,
                warmup_no_reset: None,
                offset_fwd_tiles: None,
                offset_lat_tiles: None,
                applies_deployed_range_bonus: None,
                limiting_range_px: None,
                limiting_min_range_px: None,
                can_attack_not_touching_water: None,
                can_shoot: None,
                slave: None,
                turn_accel_deg: None,
                turn_decel_deg: None,
                recoil_offset_px: None,
                recoil_out_ticks: None,
                recoil_return_ticks: None,
                barrel_x_px: None,
                barrel_y_px: None,
                barrel_odd_dx_px: None,
                barrel_height_px: None,
                y_axis_scaling: None,
                warmup_shoot_delay_transfer: None,
                warmup_calldown_rate: None,
                reload_ticks: None,
                reload_seconds: None,
                reload_delay_ticks_f32: None,
                deployed_delay_ticks_f32: None,
                aim_offset_spread: None,
                is_main_nano_turret: None,
                submerged_weapon: None,
            }];
        },
    ];
    let mut weap_ids = BTreeMap::new();
    weap_ids.insert(String::from("test:w"), WeaponId(0));
    let empty_units = BTreeMap::new();
    let empty_abs = BTreeMap::new();
    for mutate in unit_mutations {
        let mut u = base_unit.clone();
        mutate(&mut u);
        assert!(matches!(
            bake_unit_with_units(UnitTypeId(0), &u, &empty_units, &weap_ids, &empty_abs),
            Err(ModError::InvalidValue { .. })
        ));
    }

    // Broken reference branches (`weapons`, `abilities`, `turret.weapon`, `can_build`, `revert_to`).
    let mut br_u = base_unit.clone();
    br_u.revert_to = Some(String::from("missing_unit"));
    assert!(matches!(
        bake_unit_with_units(UnitTypeId(0), &br_u, &empty_units, &weap_ids, &empty_abs),
        Err(ModError::BrokenReference {
            kind: "revert_to",
            ..
        })
    ));

    // `bake_game_mode` validation branches.
    let base_gm = GameModeDraft {
        code_name: String::from("test:gm"),
        source_mod: String::from("test"),
        display_name: None,
        description: String::new(),
        starting_credits: 4_000,
        income_multiplier_pct: 100,
        fog_of_war: true,
        fog_mode: None,
        nukes_enabled: true,
        max_players: 4,
        tech_level_cap: 3,
        win_condition: String::from("annihilation"),
        extra_rules: BTreeMap::new(),
        is_sandbox: None,
        allow_nukes: None,
        experimental_wars: None,
        allow_no_hq_start: false,
    };
    let gm_mutations: &[fn(&mut GameModeDraft)] = &[
        |g| g.starting_credits = -1,
        |g| g.max_players = 1,
        |g| g.max_players = 11,
        |g| g.tech_level_cap = 0,
        |g| g.tech_level_cap = 5,
        |g| g.fog_mode = Some(String::from("invalid_fog")),
    ];
    for mutate in gm_mutations {
        let mut g = base_gm.clone();
        mutate(&mut g);
        assert!(matches!(
            bake_game_mode(&g),
            Err(ModError::InvalidValue { .. })
        ));
    }

    // Also sanity-check `generate_luau_typedefs()` contains `friendly_fire`.
    assert!(generate_luau_typedefs().contains("friendly_fire: boolean?,"));
}

#[test]
fn w17_cov_multi_mod_hook_ordering_isolation_and_state_hash_all_hooks() {
    let run_scenario = |seed: u64| {
        let mut rt = LuauRuntime::new(LuauRuntimeConfig {
            seed,
            ..LuauRuntimeConfig::default()
        })
        .unwrap();

        rt.load_mod_script(
            "mod_1",
            r#"
rw.state.order = ""
local function rec(tag, ctx, amt)
    rw.state.order = rw.state.order .. "1:" .. tag .. ";"
    ctx:give_credits(0, amt)
end
rw.on_match_start(function(ctx, ev) rec("ms", ctx, ev.team_count) end)
rw.on_build_complete(function(ctx, ev) rec("bc", ctx, 10 + ev.team) end)
rw.on_fire(function(ctx, ev) rec("fr", ctx, 20 + ev.weapon) end)
rw.on_ability(function(ctx, ev) rec("ab", ctx, 30 + ev.ability) end)
rw.on_capture(function(ctx, ev) rec("cp", ctx, 40 + ev.new_team) end)
"#,
        )
        .unwrap();

        rt.load_mod_script(
            "mod_2_faulty",
            r#"
local function fail_hook(tag, ctx)
    ctx:give_credits(0, 99999)
    error("mod_2 crash in " .. tag)
end
rw.on_match_start(function(ctx) fail_hook("ms", ctx) end)
rw.on_build_complete(function(ctx) fail_hook("bc", ctx) end)
rw.on_fire(function(ctx) fail_hook("fr", ctx) end)
rw.on_ability(function(ctx) fail_hook("ab", ctx) end)
rw.on_capture(function(ctx) fail_hook("cp", ctx) end)
"#,
        )
        .unwrap();

        rt.load_mod_script(
            "mod_3",
            r#"
local function rec(tag, ctx, amt)
    rw.state.order = rw.state.order .. "3:" .. tag .. ";"
    ctx:give_credits(1, amt)
end
rw.on_match_start(function(ctx, ev) rec("ms", ctx, ev.map_width) end)
rw.on_build_complete(function(ctx, ev) rec("bc", ctx, 100 + ev.unit_type) end)
rw.on_fire(function(ctx, ev) rec("fr", ctx, 200 + ev.weapon) end)
rw.on_ability(function(ctx, ev) rec("ab", ctx, 300 + ev.ability) end)
rw.on_capture(function(ctx, ev) rec("cp", ctx, 400 + ev.previous_team) end)
"#,
        )
        .unwrap();

        let bridge = TestBridge::new(5);
        let r_ms = rt.dispatch_match_start(
            &bridge,
            MatchStartEvent {
                tick: Tick(0),
                map_width: 64,
                map_height: 64,
                team_count: 2,
            },
        );
        let r_bc = rt.dispatch_build_complete(
            &bridge,
            BuildCompleteEvent {
                unit: UnitId::new(10, 1),
                unit_type: UnitTypeId(3),
                team: TeamId(0),
                builder: Some(UnitId::new(1, 1)),
                position: Vec2Fx::from_ints(8, 8),
            },
        );
        let r_fr = rt.dispatch_fire(
            &bridge,
            FireEvent {
                kind: rw_types::ProjectileKind::Ballistic,
                unit: UnitId::new(10, 1),
                weapon: WeaponId(2),
                target_unit: Some(UnitId::new(20, 1)),
                target_point: Vec2Fx::from_ints(12, 12),
            },
        );
        let r_ab = rt.dispatch_ability(
            &bridge,
            AbilityEvent {
                parameters: rw_types::AbilityParameters::default(),
                caster: UnitId::new(10, 1),
                team: TeamId(0),
                ability: AbilityId(4),
                target_point: Some(Vec2Fx::from_ints(15, 15)),
                target_unit: Some(UnitId::new(20, 1)),
            },
        );
        let r_cp = rt.dispatch_capture(
            &bridge,
            CaptureEvent {
                unit: UnitId::new(10, 1),
                previous_team: TeamId(1),
                new_team: TeamId(0),
                position: Vec2Fx::from_ints(8, 8),
            },
        );

        let all_reports = [r_ms, r_bc, r_fr, r_ab, r_cp];
        let mut mutations = Vec::new();
        for rep in all_reports {
            assert_eq!(rep.errors.len(), 1, "mod_2_faulty error must be isolated");
            assert_eq!(rep.errors[0].mod_id, "mod_2_faulty");
            assert_eq!(rep.mutations.len(), 2, "mod_1 and mod_3 must both commit");
            assert!(
                !rep.mutations
                    .iter()
                    .any(|m| matches!(m, ModMutation::GiveCredits { amount: 99_999, .. })),
                "failing mod_2 partial mutation MUST be rolled back"
            );
            mutations.extend(rep.mutations);
        }
        let order = rt.eval_string("chk", "return rw.state.order").unwrap();
        assert_eq!(order, "1:ms;3:ms;1:bc;3:bc;1:fr;3:fr;1:ab;3:ab;1:cp;3:cp;");
        (mutations, rt.mod_state_hash())
    };

    let (muts_a, hash_a) = run_scenario(9001);
    let (muts_b, hash_b) = run_scenario(9001);
    let (_muts_c, hash_c) = run_scenario(9002);
    assert_eq!(muts_a, muts_b);
    assert_eq!(hash_a, hash_b);
    assert_ne!(hash_a, hash_c);
}

#[test]
fn w17_cov_semver_complete_edge_matrix() {
    // 1. Valid parsing: leading `v`, whitespace, pre-release precedence, Display, Ord.
    let v = SemVer::parse("  v1.2.3-alpha.1+001  ").unwrap();
    assert_eq!(
        v.core,
        SemVer {
            major: 1,
            minor: 2,
            patch: 3
        }
    );
    assert_eq!(v.to_string(), "1.2.3-alpha.1");
    assert_eq!(
        SemVer::parse("0.0.1+build.42").unwrap(),
        SemVer {
            major: 0,
            minor: 0,
            patch: 1
        }
    );
    assert!(SemVer::parse("0.2.3").unwrap() < SemVer::parse("0.2.4").unwrap());
    assert!(SemVer::parse("0.9.9").unwrap() < SemVer::parse("1.0.0").unwrap());

    // 2. Invalid SemVer strings.
    for bad in [
        "", "   ", "1", "1.2", "1.2.3.4", "1.2.x", "v", "vv1.2.3", "-1.0.0", "1.-2.3", "1.2.-3",
    ] {
        assert!(
            SemVer::parse(bad).is_none(),
            "expected SemVer::parse({bad:?}) == None"
        );
    }

    // 3. Caret `^0.x.y`, `^0.0.z`, and `^M.m.p` semantics.
    let req_0x = VersionReq::parse("^0.2.3").unwrap();
    assert!(req_0x.matches(SemVer::parse("0.2.3").unwrap()));
    assert!(req_0x.matches(SemVer::parse("0.2.9").unwrap()));
    assert!(!req_0x.matches(SemVer::parse("0.2.2").unwrap()));
    assert!(!req_0x.matches(SemVer::parse("0.3.0").unwrap()));
    assert!(!req_0x.matches(SemVer::parse("1.0.0").unwrap()));

    let req_00z = VersionReq::parse("^0.0.3").unwrap();
    assert!(req_00z.matches(SemVer::parse("0.0.3").unwrap()));
    assert!(!req_00z.matches(SemVer::parse("0.0.4").unwrap()));
    assert!(!req_00z.matches(SemVer::parse("0.0.2").unwrap()));
    assert!(!req_00z.matches(SemVer::parse("0.1.0").unwrap()));

    // 4. All comparator operators (`=`, bare exact, `<=`, `<`, `>=`, `>`, `~`, `*`).
    let v123 = SemVer::parse("1.2.3").unwrap();
    assert!(VersionReq::parse("=1.2.3").unwrap().matches(v123));
    assert!(!VersionReq::parse("=1.2.4").unwrap().matches(v123));
    assert!(VersionReq::parse("1.2.3").unwrap().matches(v123));
    assert!(VersionReq::parse("<=1.2.3").unwrap().matches(v123));
    assert!(!VersionReq::parse("<=1.2.2").unwrap().matches(v123));
    assert!(VersionReq::parse(">1.2.2").unwrap().matches(v123));
    assert!(!VersionReq::parse(">1.2.3").unwrap().matches(v123));
    assert!(VersionReq::parse("<1.2.4").unwrap().matches(v123));
    assert!(!VersionReq::parse("<1.2.3").unwrap().matches(v123));
    assert!(
        VersionReq::parse(">=v1.2.3-rc1, <=1.2.3+meta")
            .unwrap()
            .matches(v123)
    );
    assert!(VersionReq::parse("~1.2.0").unwrap().matches(v123));
    assert!(!VersionReq::parse("~1.2.4").unwrap().matches(v123));
    assert!(VersionReq::parse("*").unwrap().matches(v123));

    // 5. Invalid VersionReq strings (empty, trailing comma, 4-part, bad op).
    for bad_req in [
        "",
        "   ",
        ">=1.0.0,",
        ",>=1.0.0",
        ">=1.0.0,,<2.0.0",
        ">=1.0.0.0",
        ">>1.0.0",
        "~notver",
    ] {
        assert!(
            VersionReq::parse(bad_req).is_none(),
            "expected VersionReq::parse({bad_req:?}) == None"
        );
    }
}
