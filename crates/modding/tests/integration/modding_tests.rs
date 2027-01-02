//! Comprehensive functional and adversarial test suite for `rw-modding`:
//! - Stage 1 TOML loading, deterministic BLAKE3 hashing, dependency resolution (topo sort,
//!   missing dep, version mismatch, cycle detection), load-time `data/patches.luau` patching,
//!   and flat `BakedRegistry` compilation.
//! - Stage 2 sandboxed deterministic Luau runtime: adversarial sandbox escape checks,
//!   `<50 ms` infinite-loop kill-switch, memory-bomb cap & recovery, all 10 event hooks +
//!   `SimModBridge` + batched `ModMutation`s, per-mod profiler stats, and lockstep determinism.
//! - Stage 3 live `HotReloadManager` (valid edit, invalid TOML rollback, invalid Luau rollback,
//!   and recovery) + strict `rusty_warfare.d.luau` typedef generation.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rw_modding::{
    AbilityEvent, CaptureEvent, DamageEvent, DeathEvent, FireEvent, HotReloadManager,
    HotReloadOutcome, LuauRuntime, LuauRuntimeConfig, ModError, ModLoader, ModMutation,
    NotificationSeverity, STRIPPED_GLOBALS, SimModBridge, SpawnEvent, UnitFilter,
    compute_mod_dir_hash, generate_luau_typedefs, write_luau_typedefs,
};
use rw_types::{
    AbilityId, Fixed, MoveDomain, ProjectileKind, Rgba8, TeamId, Tick, UnitId, UnitTypeId, Vec2Fx,
    WeaponId,
};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

struct TempModDir {
    path: PathBuf,
}

impl TempModDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rw_modding_test_{prefix}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        assert!(
            fs::create_dir_all(&path).is_ok(),
            "failed to create temp mod dir {}",
            path.display()
        );
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, rel: &str, content: &str) -> PathBuf {
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            assert!(
                fs::create_dir_all(parent).is_ok(),
                "failed to create parent dir {}",
                parent.display()
            );
        }
        assert!(
            fs::write(&full, content).is_ok(),
            "failed to write {}",
            full.display()
        );
        full
    }
}

impl Drop for TempModDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct MockSimBridge {
    tick: Tick,
    units: BTreeMap<UnitId, MockUnit>,
    credits: BTreeMap<TeamId, i32>,
    unit_types_by_name: BTreeMap<String, UnitTypeId>,
}

struct MockUnit {
    hp: i32,
    max_hp: i32,
    shield: i32,
    team: TeamId,
    domain: MoveDomain,
    unit_type: UnitTypeId,
    pos: Vec2Fx,
}

impl MockSimBridge {
    fn sample() -> Self {
        let mut units = BTreeMap::new();
        units.insert(
            UnitId::new(1, 0),
            MockUnit {
                hp: 400,
                max_hp: 650,
                shield: 50,
                team: TeamId(0),
                domain: MoveDomain::Land,
                unit_type: UnitTypeId(0),
                pos: Vec2Fx::from_ints(10, 10),
            },
        );
        units.insert(
            UnitId::new(2, 0),
            MockUnit {
                hp: 180,
                max_hp: 250,
                shield: 0,
                team: TeamId(1),
                domain: MoveDomain::Air,
                unit_type: UnitTypeId(1),
                pos: Vec2Fx::from_ints(12, 11),
            },
        );
        units.insert(
            UnitId::new(3, 1),
            MockUnit {
                hp: 500,
                max_hp: 500,
                shield: 100,
                team: TeamId(1),
                domain: MoveDomain::Land,
                unit_type: UnitTypeId(0),
                pos: Vec2Fx::from_ints(50, 50),
            },
        );

        let mut credits = BTreeMap::new();
        credits.insert(TeamId(0), 4_000);
        credits.insert(TeamId(1), 3_500);

        let mut unit_types_by_name = BTreeMap::new();
        unit_types_by_name.insert(String::from("core:heavy_tank"), UnitTypeId(0));
        unit_types_by_name.insert(String::from("core:wraith_vtol"), UnitTypeId(1));

        Self {
            tick: Tick(60),
            units,
            credits,
            unit_types_by_name,
        }
    }
}

impl SimModBridge for MockSimBridge {
    fn map_size(&self) -> (u32, u32) {
        (64, 64)
    }
    fn current_tick(&self) -> Tick {
        self.tick
    }

    fn units_in_radius(
        &self,
        center: Vec2Fx,
        radius: Fixed,
        filter: Option<UnitFilter>,
    ) -> Vec<UnitId> {
        let mut out = Vec::new();
        for (&id, u) in &self.units {
            if u.pos.distance(center) > radius {
                continue;
            }
            if let Some(ref f) = filter {
                if f.team.is_some_and(|t| u.team != t) {
                    continue;
                }
                if f.exclude_team.is_some_and(|t| u.team == t) {
                    continue;
                }
                if f.domain.is_some_and(|d| u.domain != d) {
                    continue;
                }
                if f.unit_type.is_some_and(|ut| u.unit_type != ut) {
                    continue;
                }
                if f.min_hp.is_some_and(|min| u.hp < min) {
                    continue;
                }
                if f.max_hp.is_some_and(|max| u.hp > max) {
                    continue;
                }
            }
            out.push(id);
        }
        out
    }

    fn unit_hp(&self, unit: UnitId) -> Option<i32> {
        self.units.get(&unit).map(|u| u.hp)
    }

    fn unit_max_hp(&self, unit: UnitId) -> Option<i32> {
        self.units.get(&unit).map(|u| u.max_hp)
    }

    fn unit_shield(&self, unit: UnitId) -> Option<i32> {
        self.units.get(&unit).map(|u| u.shield)
    }

    fn unit_team(&self, unit: UnitId) -> Option<TeamId> {
        self.units.get(&unit).map(|u| u.team)
    }

    fn unit_position(&self, unit: UnitId) -> Option<Vec2Fx> {
        self.units.get(&unit).map(|u| u.pos)
    }

    fn unit_type(&self, unit: UnitId) -> Option<UnitTypeId> {
        self.units.get(&unit).map(|u| u.unit_type)
    }

    fn team_credits(&self, team: TeamId) -> i32 {
        self.credits.get(&team).copied().unwrap_or(0)
    }

    fn resolve_unit_type(&self, code_name: &str) -> Option<UnitTypeId> {
        self.unit_types_by_name.get(code_name).copied()
    }
}

fn write_core_mod(dir: &TempModDir) {
    dir.write(
        "core/mod.toml",
        r#"
id = "core"
name = "Rusty Warfare Core"
version = "0.1.0"
entry_luau = "scripts/init.luau"
"#,
    );
    dir.write(
        "core/data/weapons/railgun.toml",
        r##"
code_name = "railgun_120mm"
kind = "ballistic"
damage = 55
splash_radius = 1.5
range = 14.5
reload_seconds = 1.5
projectile_speed = 36.0
can_target_domains = ["land", "hover", "amphibious"]

[visual]
style = "railgun_slug"
neon_glow = "#00E5FF"
core_color = "#FFFFFF"
trail_width = 0.25
emissive_intensity = 2.0
"##,
    );
    dir.write(
        "core/data/abilities/emp.toml",
        r#"
code_name = "emp_pulse"
cooldown_seconds = 10.0
energy_cost = 100
range = 8.0
"#,
    );
    dir.write(
        "core/data/units/heavy_tank.toml",
        r##"
code_name = "heavy_tank"
display_name = "Vanguard Heavy Tank"
move_domain = "land"
hp = 500
shield = 80
cost = 600
build_time_seconds = 6.0
speed = 3.5
turn_rate_deg_per_sec = 180.0
radius = 0.75
sight_range = 16.0
weapons = ["railgun_120mm"]
abilities = ["emp_pulse"]

[[turrets]]
name = "main_turret"
offset_x = 0.0
offset_y = 0.25
weapon = "railgun_120mm"
arc_degrees = 360.0
turn_rate_deg_per_sec = 120.0
warmup_seconds = 0.1
recoil_distance = 0.25

[visual]
silhouette = "tracked_hull"
primary_gunmetal = "#1E2430"
secondary_plate = [47, 56, 74]
neon_accent = "#00E5FF"
trail_style = "slag_spark"
strategic_icon = "tank"
scale = 1.0
"##,
    );
    dir.write(
        "core/data/game_modes/skirmish.toml",
        r#"
code_name = "cyber_skirmish"
display_name = "Cyberpunk Skirmish"
description = "Standard 60 Hz deterministic skirmish"
starting_credits = 4000
income_multiplier_pct = 100
fog_of_war = true
nukes_enabled = true
max_players = 10
tech_level_cap = 4
win_condition = "annihilation"
"#,
    );
    dir.write(
        "core/scripts/init.luau",
        r"
rw.state.spawns = 0
rw.on_spawn(function(ctx, ev)
    rw.state.spawns = rw.state.spawns + 1
    ctx:add_shield(ev.unit, 25)
end)
",
    );
}

fn write_rebalance_mod(dir: &TempModDir) {
    dir.write(
        "neon_rebalance/mod.toml",
        r#"
id = "neon_rebalance"
name = "Neon Rebalance Pack"
version = "0.2.0"

[dependencies]
core = "^0.1.0"
"#,
    );
    dir.write(
        "neon_rebalance/data/patches.luau",
        r#"
-- Factorio-style direct stat patch
data.units["core:heavy_tank"].hp = 650

-- Add a new derived variant in Luau before baking!
data.units["neon_rebalance:overclocked_tank"] = {
    code_name = "neon_rebalance:overclocked_tank",
    display_name = "Overclocked Vanguard",
    move_domain = "land",
    hp = 720,
    shield = 160,
    cost = 850,
    build_time_seconds = 8.0,
    speed = 4.25,
    radius = 0.75,
    sight_range = 18.0,
    weapons = { "core:railgun_120mm" },
    abilities = { "core:emp_pulse" },
}

-- Cross-mod rebalance pass using deterministic sorted_pairs
for name, weapon in rw.sorted_pairs(data.weapons) do
    weapon.damage = weapon.damage + 5
end
"#,
    );
}

fn write_core_and_rebalance_mods(dir: &TempModDir) {
    write_core_mod(dir);
    write_rebalance_mod(dir);
}

#[test]
fn stage1_toml_and_luau_patch_bake_round_trip() {
    let dir = TempModDir::new("stage1_roundtrip");
    write_core_and_rebalance_mods(&dir);

    let loader = ModLoader::new();
    let pack = loader.load_directory(dir.path()).unwrap();

    // Deterministic topological load order: `core` MUST precede `neon_rebalance`.
    let mod_ids: Vec<&str> = pack.manifests.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(mod_ids, vec!["core", "neon_rebalance"]);

    // Registry BLAKE3 verification passes and is deterministic across repeated loads.
    assert!(pack.registry.verify_hash());
    let pack_second = loader.load_directory(dir.path()).unwrap();
    assert_eq!(
        pack.registry.content_hash,
        pack_second.registry.content_hash
    );
    assert_eq!(pack.bundle_hash, pack_second.bundle_hash);

    // Mod bundle content hash matches independent folder hash computation.
    let core_hash = compute_mod_dir_hash(&dir.path().join("core")).unwrap();
    assert_eq!(pack.registry.mods[0].content_hash, core_hash);

    // Patched unit HP = 650, Q16.16 fixed-point conversions exact!
    let heavy_id = pack.unit_ids_by_name["core:heavy_tank"];
    let heavy = pack.registry.unit(heavy_id).unwrap();
    assert_eq!(heavy.max_hp, 650);
    assert_eq!(heavy.max_shield, 80);
    assert_eq!(heavy.cost_credits, 600);
    assert_eq!(heavy.build_time_ticks, 360); // 6.0s * 60Hz
    assert_eq!(heavy.move_speed, Fixed::from_ratio(7, 2)); // 3.5
    assert_eq!(heavy.radius, Fixed::from_ratio(3, 4));
    assert_eq!(heavy.visual.neon_accent, Rgba8::from_rgb(0x00, 0xE5, 0xFF));

    // Turret baked cleanly for heavy_tank
    let turrets = &pack.unit_turrets[&heavy_id];
    assert_eq!(turrets.len(), 1);
    assert_eq!(turrets[0].name, "main_turret");
    assert_eq!(turrets[0].warmup_ticks, Some(6)); // 0.1s * 60Hz
    assert_eq!(turrets[0].offset.y, Fixed::from_ratio(1, 4));

    // Luau-created variant baked cleanly with valid dense WeaponId/AbilityId cross-refs!
    let oc_id = pack.unit_ids_by_name["neon_rebalance:overclocked_tank"];
    let oc = pack.registry.unit(oc_id).unwrap();
    assert_eq!(oc.max_hp, 720);
    assert_eq!(oc.move_speed, Fixed::from_ratio(17, 4)); // 4.25
    assert_eq!(oc.weapons.len(), 1);
    assert_eq!(oc.abilities.len(), 1);

    // Cross-mod weapon rebalance applied: 55 + 5 = 60
    let rail_id = pack.weapon_ids_by_name["core:railgun_120mm"];
    let rail = pack.registry.weapon(rail_id).unwrap();
    assert_eq!(rail.damage, 60);
    assert_eq!(rail.kind, ProjectileKind::Ballistic);
    assert_eq!(rail.reload_ticks, 90); // 1.5s * 60Hz
    assert_eq!(rail.range, Fixed::from_ratio(29, 2)); // 14.5

    // Ability and game mode baked cleanly
    let emp_id = pack.ability_ids_by_name["core:emp_pulse"];
    let emp = pack.registry.ability(emp_id).unwrap();
    assert_eq!(emp.cooldown_ticks, 600);
    assert_eq!(pack.game_modes.len(), 1);
    assert_eq!(pack.game_modes[0].code_name, "core:cyber_skirmish");

    // Validation report exposes matching hex digest
    let report = loader.validate_directory(dir.path()).unwrap();
    assert_eq!(report.mod_count, 2);
    assert_eq!(report.registry_hash_hex.len(), 64);
}

#[test]
fn stage1_dependency_errors_missing_and_version_mismatch() {
    // 1. Missing dependency
    let missing_dir = TempModDir::new("missing_dep");
    missing_dir.write(
        "addon/mod.toml",
        r#"
id = "addon"
name = "Addon"
version = "1.0.0"

[dependencies]
core = "^0.1.0"
"#,
    );
    let err = ModLoader::new()
        .load_directory(missing_dir.path())
        .unwrap_err();
    assert!(
        matches!(
            err,
            ModError::MissingDependency { ref mod_id, ref dependency }
            if mod_id == "addon" && dependency == "core"
        ),
        "expected MissingDependency, got {err:?}"
    );

    // 2. Version mismatch
    let mismatch_dir = TempModDir::new("version_mismatch");
    mismatch_dir.write(
        "core/mod.toml",
        r#"
id = "core"
name = "Core"
version = "0.1.0"
"#,
    );
    mismatch_dir.write(
        "addon/mod.toml",
        r#"
id = "addon"
name = "Addon"
version = "1.0.0"

[dependencies]
core = ">=1.0.0"
"#,
    );
    let err = ModLoader::new()
        .load_directory(mismatch_dir.path())
        .unwrap_err();
    assert!(
        matches!(
            err,
            ModError::VersionMismatch { ref mod_id, ref dependency, .. }
            if mod_id == "addon" && dependency == "core"
        ),
        "expected VersionMismatch, got {err:?}"
    );
}

#[test]
fn stage1_dependency_cycle_and_broken_cross_reference() {
    // 1. Dependency cycle (A -> B -> C -> A)
    let cycle_dir = TempModDir::new("dep_cycle");
    cycle_dir.write(
        "mod_a/mod.toml",
        r#"
id = "mod_a"
name = "Mod A"
version = "1.0.0"
[dependencies]
mod_b = "*"
"#,
    );
    cycle_dir.write(
        "mod_b/mod.toml",
        r#"
id = "mod_b"
name = "Mod B"
version = "1.0.0"
[dependencies]
mod_c = "*"
"#,
    );
    cycle_dir.write(
        "mod_c/mod.toml",
        r#"
id = "mod_c"
name = "Mod C"
version = "1.0.0"
[dependencies]
mod_a = "*"
"#,
    );
    let err = ModLoader::new()
        .load_directory(cycle_dir.path())
        .unwrap_err();
    match err {
        ModError::DependencyCycle { cycle } => {
            assert!(
                cycle.len() >= 4,
                "expected 3-node cycle path, got {cycle:?}"
            );
            assert_eq!(cycle.first(), cycle.last());
        }
        other => panic!("expected DependencyCycle, got {other:?}"),
    }

    // 2. Broken weapon reference detected cleanly during baking
    let broken_dir = TempModDir::new("broken_ref");
    broken_dir.write(
        "core/mod.toml",
        r#"
id = "core"
name = "Core"
version = "0.1.0"
"#,
    );
    broken_dir.write(
        "core/data/units/tank.toml",
        r#"
code_name = "tank"
hp = 300
weapons = ["nonexistent_cannon"]
"#,
    );
    let err = ModLoader::new()
        .load_directory(broken_dir.path())
        .unwrap_err();
    assert!(
        matches!(
            err,
            ModError::BrokenReference { kind: "weapon", ref target, .. }
            if target == "nonexistent_cannon"
        ),
        "expected BrokenReference, got {err:?}"
    );
}

#[test]
fn adversarial_sandbox_strips_all_unsafe_and_nondeterministic_globals() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();

    // Every stripped global must be strictly nil.
    for &global_name in STRIPPED_GLOBALS {
        let is_nil = rt
            .eval_bool("audit", &format!("return {global_name} == nil"))
            .unwrap();
        assert!(is_nil, "global '{global_name}' MUST be nil in sandbox!");
    }

    // `math.random` and `math.randomseed` must be strictly nil, while deterministic math works.
    assert!(rt.eval_bool("audit", "return math.random == nil").unwrap());
    assert!(
        rt.eval_bool("audit", "return math.randomseed == nil")
            .unwrap()
    );
    assert!(
        rt.eval_bool("audit", "return math.floor(3.9) == 3")
            .unwrap()
    );

    // Luau `sandbox(true)` freezes stdlib tables so mods cannot monkey-patch `math` or `string`.
    let tamper_res = rt.load_mod_script("attacker", "math.random = function() return 1 end");
    assert!(
        tamper_res.is_err(),
        "modifying frozen stdlib table 'math' must fail in sandbox"
    );

    // Stage 1 patcher must enforce the exact same sandbox stripping!
    let dir = TempModDir::new("patch_sandbox");
    dir.write(
        "evil/mod.toml",
        r#"
id = "evil"
name = "Evil Patcher"
version = "1.0.0"
"#,
    );
    dir.write(
        "evil/data/patches.luau",
        r"
assert(os == nil and io == nil and debug == nil and loadfile == nil and math.random == nil)
",
    );
    ModLoader::new().load_directory(dir.path()).unwrap();
}

#[test]
fn adversarial_infinite_loop_kill_switch_under_50ms_and_runtime_stays_healthy() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        max_memory_bytes: 16 * 1024 * 1024,
        instruction_limit: 50_000,
        seed: 77,
    })
    .unwrap();

    // 1. Infinite loop directly during script load terminates in < 50ms.
    let start = Instant::now();
    let err = rt
        .load_mod_script("looper", "while true do end")
        .unwrap_err();
    let elapsed = start.elapsed();
    assert!(
        matches!(
            err,
            ModError::InstructionLimitExceeded { ref mod_id, limit: 50_000 } if mod_id == "looper"
        ),
        "expected InstructionLimitExceeded, got {err:?}"
    );
    assert!(
        elapsed < Duration::from_millis(50),
        "kill-switch took {elapsed:?}, expected < 50ms"
    );

    // 2. Infinite loop inside an event hook is isolated; healthy sibling mod still succeeds!
    rt.load_mod_script(
        "bad_hook",
        r"
rw.on_tick(1, function(ctx, ev)
    ctx:give_credits(0, 999999) -- must be discarded when hook aborts!
    while true do end
end)
",
    )
    .unwrap();
    rt.load_mod_script(
        "healthy_mod",
        r"
rw.on_tick(1, function(ctx, ev)
    ctx:give_credits(0, 50)
    rw.state.healthy_ticks = (rw.state.healthy_ticks or 0) + 1
end)
",
    )
    .unwrap();

    let bridge = MockSimBridge::sample();
    let hook_start = Instant::now();
    let report = rt.dispatch_tick(&bridge, Tick(1));
    let hook_elapsed = hook_start.elapsed();

    assert!(
        hook_elapsed < Duration::from_millis(50),
        "hook kill-switch took {hook_elapsed:?}, expected < 50ms"
    );
    assert_eq!(report.errors.len(), 1);
    assert!(matches!(
        report.errors[0].error,
        ModError::InstructionLimitExceeded { .. }
    ));
    // Partial mutation from `bad_hook` was rolled back; ONLY `healthy_mod`'s +50 credits survived!
    assert_eq!(
        report.mutations,
        vec![ModMutation::GiveCredits {
            team: TeamId(0),
            amount: 50
        }]
    );
    assert!(
        rt.eval_bool("check", "return rw.state.healthy_ticks == 1")
            .unwrap()
    );
    assert_eq!(rt.profiler_stats()["bad_hook"].errors, 1);
    assert_eq!(rt.profiler_stats()["healthy_mod"].errors, 0);
}

#[test]
fn adversarial_memory_bomb_hits_limit_cleanly_and_recovers() {
    let cap_bytes = 2 * 1024 * 1024; // 2 MiB tight cap for fast adversarial test
    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        max_memory_bytes: cap_bytes,
        instruction_limit: 50_000,
        seed: 99,
    })
    .unwrap();

    // Attack 1: exponential string doubling bomb
    let err1 = rt
        .load_mod_script(
            "str_bomb",
            r#"
local s = string.rep("A", 1024)
for i = 1, 30 do
    s = s .. s
end
"#,
        )
        .unwrap_err();
    assert!(
        matches!(
            err1,
            ModError::MemoryLimitExceeded { ref mod_id, limit_bytes }
            if mod_id == "str_bomb" && limit_bytes == cap_bytes
        ),
        "expected MemoryLimitExceeded for string bomb, got {err1:?}"
    );

    // Attack 2: massive unique table + distinct string allocation bomb (defeats string interning)
    let err2 = rt
        .load_mod_script(
            "tbl_bomb",
            r#"
local t = {}
local pad = string.rep("X", 512)
for i = 1, 20000 do
    t[i] = tostring(i) .. pad
end
"#,
        )
        .unwrap_err();
    assert!(
        matches!(err2, ModError::MemoryLimitExceeded { .. }),
        "expected MemoryLimitExceeded for table bomb, got {err2:?}"
    );

    // Runtime remains healthy after GC recovery!
    rt.load_mod_script("survivor", "rw.state.alive = true")
        .unwrap();
    assert!(
        rt.eval_bool("check", "return rw.state.alive == true")
            .unwrap()
    );

    // Default 16 MiB cap also stops a 64 MiB bomb cleanly!
    let mut default_rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    let err3 = default_rt
        .load_mod_script(
            "big_bomb",
            r#"
local s = string.rep("Z", 1024)
for i = 1, 20 do
    s = s .. s
end
"#,
        )
        .unwrap_err();
    assert!(
        matches!(
            err3,
            ModError::MemoryLimitExceeded {
                limit_bytes: 16_777_216,
                ..
            }
        ),
        "expected default 16 MiB MemoryLimitExceeded, got {err3:?}"
    );
}

#[test]
fn adversarial_patch_luau_loop_and_cyclic_state_hash_safety() {
    // Infinite loop inside Stage 1 `data/patches.luau` must terminate cleanly in < 50ms.
    let dir = TempModDir::new("patch_loop");
    dir.write(
        "loopy_patch/mod.toml",
        r#"
id = "loopy_patch"
name = "Loopy Patch"
version = "0.1.0"
"#,
    );
    dir.write("loopy_patch/data/patches.luau", "while true do end");
    let start = Instant::now();
    let err = ModLoader::new().load_directory(dir.path()).unwrap_err();
    let elapsed = start.elapsed();
    assert!(matches!(err, ModError::InstructionLimitExceeded { .. }));
    assert!(
        elapsed < Duration::from_millis(50),
        "patch kill-switch took {elapsed:?}"
    );

    // Cyclic tables inside `rw.state` must hash deterministically without stack overflow.
    let cfg = LuauRuntimeConfig {
        seed: 42,
        ..LuauRuntimeConfig::default()
    };
    let mut rt1 = LuauRuntime::new(cfg).unwrap();
    let mut rt2 = LuauRuntime::new(cfg).unwrap();
    let cyclic = r#"
local a = { name = "cycle" }
a.self_ref = a
rw.state.cyclic = a
"#;
    rt1.load_mod_script("cyc", cyclic).unwrap();
    rt2.load_mod_script("cyc", cyclic).unwrap();
    assert_eq!(rt1.mod_state_hash(), rt2.mod_state_hash());
}

const STAGE2_DETERMINISM_SCRIPT: &str = r#"
rw.state.log = {}

rw.on_spawn(function(ctx, ev)
    local bonus = rw.rng_range(10, 50)
    ctx:add_shield(ev.unit, bonus)
    rw.state.last_spawn_bonus = bonus
end)

rw.on_ability(function(ctx, ev)
    local targets = ctx:units_in_radius(10.0, 10.0, 5.0, { exclude_team = ev.team })
    for _, u in ipairs(targets) do
        local hp = ctx:unit_hp(u)
        if hp and hp > 0 then
            ctx:deal_damage(u, 75, ev.caster, true)
        end
    end
    ctx:spawn_unit("core:wraith_vtol", ev.team, 11.5, 12.25)
    ctx:emit_notification("EMP Surge triggered!", ev.team, "Tactical", "alert")
end)

rw.on_death(function(ctx, ev)
    local bounty = rw.rng_range(25, 75)
    ctx:give_credits(0, bounty)
    rw.state.deaths = (rw.state.deaths or 0) + 1
end)

rw.on_damage(function(ctx, ev)
    rw.state.total_dmg = (rw.state.total_dmg or 0) + ev.amount
end)

rw.on_fire(function(ctx, ev)
    rw.state.shots = (rw.state.shots or 0) + 1
end)

rw.on_capture(function(ctx, ev)
    ctx:give_credits(ev.new_team, 250)
end)

rw.on_tick(30, function(ctx, ev)
    local sorted_keys = {}
    local sample = { zebra = 3, alpha = 1, mid = 2 }
    for k, v in rw.sorted_pairs(sample) do
        table.insert(sorted_keys, k .. "=" .. tostring(v))
    end
    rw.state.sorted_order = table.concat(sorted_keys, ",")
    rw.state.rand_sample = rw.rng_next_u32()
    local cur = ctx:team_credits(0)
    if cur < 10000 then
        ctx:give_credits(0, 15)
    end
end)
"#;

fn run_full_event_sequence(
    rt: &mut LuauRuntime,
    bridge: &MockSimBridge,
) -> (Vec<ModMutation>, [u8; 32]) {
    let mut all = Vec::new();
    all.extend(
        rt.dispatch_spawn(
            bridge,
            SpawnEvent {
                unit: UnitId::new(1, 0),
                unit_type: UnitTypeId(0),
                team: TeamId(0),
                position: Vec2Fx::from_ints(10, 10),
            },
        )
        .mutations,
    );
    all.extend(
        rt.dispatch_ability(
            bridge,
            AbilityEvent {
                parameters: rw_types::AbilityParameters::default(),
                caster: UnitId::new(1, 0),
                team: TeamId(0),
                ability: AbilityId(0),
                target_point: Some(Vec2Fx::from_ints(10, 10)),
                target_unit: None,
            },
        )
        .mutations,
    );
    all.extend(
        rt.dispatch_damage(
            bridge,
            DamageEvent {
                target: UnitId::new(2, 0),
                attacker: Some(UnitId::new(1, 0)),
                amount: 75,
                weapon: Some(WeaponId(0)),
            },
        )
        .mutations,
    );
    all.extend(
        rt.dispatch_fire(
            bridge,
            FireEvent {
                kind: rw_types::ProjectileKind::Ballistic,
                unit: UnitId::new(1, 0),
                weapon: WeaponId(0),
                target_unit: Some(UnitId::new(2, 0)),
                target_point: Vec2Fx::from_ints(12, 11),
            },
        )
        .mutations,
    );
    all.extend(
        rt.dispatch_death(
            bridge,
            DeathEvent {
                unit: UnitId::new(2, 0),
                unit_type: UnitTypeId(1),
                team: TeamId(1),
                killer: Some(UnitId::new(1, 0)),
                position: Vec2Fx::from_ints(12, 11),
            },
        )
        .mutations,
    );
    all.extend(
        rt.dispatch_capture(
            bridge,
            CaptureEvent {
                unit: UnitId::new(3, 1),
                previous_team: TeamId(1),
                new_team: TeamId(0),
                position: Vec2Fx::from_ints(50, 50),
            },
        )
        .mutations,
    );
    // Tick 15 does not fire interval-30 hook; Tick 60 does.
    assert_eq!(rt.dispatch_tick(bridge, Tick(15)).mutations, Vec::new());
    all.extend(rt.dispatch_tick(bridge, Tick(60)).mutations);
    (all, rt.mod_state_hash())
}

#[test]
fn stage2_event_bus_bridge_mutations_profiler_and_determinism() {
    let cfg = LuauRuntimeConfig {
        seed: 0xDEAD_BEEF_CAFE_BABE,
        ..LuauRuntimeConfig::default()
    };
    let mut rt_a = LuauRuntime::new(cfg).unwrap();
    let mut rt_b = LuauRuntime::new(cfg).unwrap();
    rt_a.load_mod_script("core", STAGE2_DETERMINISM_SCRIPT)
        .unwrap();
    rt_b.load_mod_script("core", STAGE2_DETERMINISM_SCRIPT)
        .unwrap();

    let bridge = MockSimBridge::sample();
    let (muts_a, hash_a) = run_full_event_sequence(&mut rt_a, &bridge);
    let (muts_b, hash_b) = run_full_event_sequence(&mut rt_b, &bridge);

    // Strict lockstep determinism: identical mutations and identical BLAKE3 mod_state_hash!
    assert_eq!(muts_a, muts_b);
    assert_eq!(hash_a, hash_b);

    // Different seed must produce different mod_state_hash!
    let mut rt_c = LuauRuntime::new(LuauRuntimeConfig {
        seed: 12345,
        ..LuauRuntimeConfig::default()
    })
    .unwrap();
    rt_c.load_mod_script("core", STAGE2_DETERMINISM_SCRIPT)
        .unwrap();
    let (_muts_c, hash_c) = run_full_event_sequence(&mut rt_c, &bridge);
    assert_ne!(hash_a, hash_c);

    // Verify expected mutations & sorted_pairs ordering.
    assert!(muts_a.iter().any(|m| matches!(
        m,
        ModMutation::DealDamage {
            target,
            amount: 75,
            shield_pierce: true,
            ..
        } if *target == UnitId::new(2, 0)
    )));
    assert!(muts_a.iter().any(|m| matches!(
        m,
        ModMutation::SpawnUnit {
            unit_type,
            team,
            ..
        } if *unit_type == UnitTypeId(1) && *team == TeamId(0)
    )));
    assert!(muts_a.iter().any(|m| matches!(
        m,
        ModMutation::EmitNotification {
            severity: NotificationSeverity::Alert,
            ..
        }
    )));
    assert_eq!(
        rt_a.eval_string("check", "return rw.state.sorted_order")
            .unwrap(),
        "alpha=1,mid=2,zebra=3"
    );

    // Profiler stats populated for `core`
    let stats = rt_a.profiler_stats()["core"];
    assert_eq!(stats.hook_calls, 7);
    assert_eq!(stats.errors, 0);
}

fn setup_hot_reload_dir(dir: &TempModDir) -> (PathBuf, PathBuf) {
    dir.write(
        "sandbox_mod/mod.toml",
        r#"
id = "sandbox_mod"
name = "Sandbox Mod"
version = "0.1.0"
entry_luau = "scripts/init.luau"
"#,
    );
    let unit_path = dir.write(
        "sandbox_mod/data/units/tank.toml",
        r#"
code_name = "tank"
hp = 400
cost = 500
"#,
    );
    let script_path = dir.write("sandbox_mod/scripts/init.luau", "rw.state.version = 1\n");
    (unit_path, script_path)
}

#[test]
fn stage3_hot_reload_valid_edit_invalid_rollback_and_recovery() {
    let dir = TempModDir::new("hot_reload");
    let (unit_path, script_path) = setup_hot_reload_dir(&dir);

    let mut mgr = HotReloadManager::new(dir.path(), LuauRuntimeConfig::default()).unwrap();
    assert_eq!(mgr.tracked_file_count(), 3);
    assert!(matches!(mgr.poll_changes(), HotReloadOutcome::Unchanged));

    let tank_id = mgr.mod_pack().unit_ids_by_name["sandbox_mod:tank"];
    assert_eq!(mgr.registry().unit(tank_id).unwrap().max_hp, 400);
    assert!(
        mgr.runtime_mut()
            .eval_bool("check", "return rw.state.version == 1")
            .unwrap()
    );

    // 1. Valid edit to both TOML prototype and Luau script reloads cleanly.
    fs::write(&unit_path, "code_name = \"tank\"\nhp = 550\ncost = 525\n").unwrap();
    fs::write(&script_path, "rw.state.version = 2\n").unwrap();
    match mgr.poll_changes() {
        HotReloadOutcome::Reloaded {
            changed_files,
            mod_count,
            ..
        } => {
            assert_eq!(mod_count, 1);
            assert_eq!(changed_files.len(), 2);
        }
        other => panic!("expected Reloaded, got {other:?}"),
    }
    assert!(mgr.last_error().is_none());
    let tank_id = mgr.mod_pack().unit_ids_by_name["sandbox_mod:tank"];
    assert_eq!(mgr.registry().unit(tank_id).unwrap().max_hp, 550);
    assert!(
        mgr.runtime_mut()
            .eval_bool("check", "return rw.state.version == 2")
            .unwrap()
    );

    // 2. Invalid TOML syntax edit rolls back cleanly and preserves HP = 550!
    fs::write(&unit_path, "code_name = \"tank\"\nhp = [broken toml!!!").unwrap();
    match mgr.poll_changes() {
        HotReloadOutcome::RolledBack { error_message, .. } => {
            assert_ne!(error_message, "");
            assert!(mgr.last_error().is_some());
        }
        other => panic!("expected RolledBack on invalid TOML, got {other:?}"),
    }
    assert_eq!(mgr.registry().unit(tank_id).unwrap().max_hp, 550);

    // 3. Fix TOML, break Luau syntax -> rolls back cleanly and preserves version == 2!
    fs::write(&unit_path, "code_name = \"tank\"\nhp = 600\ncost = 550\n").unwrap();
    fs::write(&script_path, "function broken( end end").unwrap();
    match mgr.poll_changes() {
        HotReloadOutcome::RolledBack { error_message, .. } => {
            assert!(error_message.contains("Luau error"));
        }
        other => panic!("expected RolledBack on invalid Luau, got {other:?}"),
    }
    assert_eq!(mgr.registry().unit(tank_id).unwrap().max_hp, 550);
    assert!(
        mgr.runtime_mut()
            .eval_bool("check", "return rw.state.version == 2")
            .unwrap()
    );

    // 4. Fix Luau script -> recovers cleanly with HP = 600 and version == 3!
    fs::write(&script_path, "rw.state.version = 3\n").unwrap();
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));
    assert!(mgr.last_error().is_none());
    assert_eq!(mgr.registry().unit(tank_id).unwrap().max_hp, 600);
    assert!(
        mgr.runtime_mut()
            .eval_bool("check", "return rw.state.version == 3")
            .unwrap()
    );
}

#[test]
fn stage3_luau_typedefs_cover_complete_api_surface() {
    let d_luau = generate_luau_typedefs();
    assert!(d_luau.starts_with("--!strict"));

    let required_symbols = [
        "export type WorldView",
        "export type HookContext",
        "export type AbilityContext",
        "export type UnitFilter",
        "export type UnitHandle",
        "export type SpawnEvent",
        "export type DeathEvent",
        "export type DamageEvent",
        "export type FireEvent",
        "export type CaptureEvent",
        "export type TickEvent",
        "export type DataTable",
        "export type RwApi",
        "on_ability",
        "on_spawn",
        "on_death",
        "on_damage",
        "on_fire",
        "on_capture",
        "on_tick",
        "rng_next_u32",
        "rng_range",
        "sorted_pairs",
        "units_in_radius",
        "unit_hp",
        "unit_is_submerged",
        "team_credits",
        "add_shield",
        "spawn_unit",
        "deal_damage",
        "give_credits",
        "emit_notification",
        "declare rw: RwApi",
        "declare data: DataTable",
        "max_energy_micros",
        "target_intercept_radius",
        "armour:",
        "death_explosion_damage",
        "sandbox_only",
        "deflection_power",
        "area_damage_no_falloff",
        "shield_defection_mult_pct",
        "submerged_target_only",
        "max_damage_per_hit",
        "land_on_ground",
        "idle_angle_deg",
    ];
    for sym in required_symbols {
        assert!(
            d_luau.contains(sym),
            "generated rusty_warfare.d.luau missing expected symbol '{sym}'"
        );
    }

    // Also verify writing to disk works cleanly and matches `mods/core/rusty_warfare.d.luau` byte-for-byte.
    let tmp = TempModDir::new("typedefs_out");
    let out_file = tmp.path().join("types/rusty_warfare.d.luau");
    write_luau_typedefs(&out_file).unwrap();
    assert_eq!(fs::read_to_string(&out_file).unwrap(), d_luau);

    let core_typedefs_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods/core/rusty_warfare.d.luau");
    assert_eq!(
        fs::read(&core_typedefs_path).unwrap(),
        d_luau.as_bytes(),
        "mods/core/rusty_warfare.d.luau must match generate_luau_typedefs() byte-for-byte"
    );
}

#[test]
fn adversarial_index_metamethods_cannot_bypass_kill_switch_in_patcher_or_runtime() {
    // 1. Stage 1 `patches.luau` attaching an infinite-loop `__index` to a prototype table
    //    must be caught by `InterruptGuard` during readback deserialization (< 50 ms).
    let dir = TempModDir::new("patch_index_bypass");
    write_core_mod(&dir);
    dir.write(
        "evil_meta/mod.toml",
        r#"
id = "evil_meta"
name = "Evil Metatable"
version = "0.1.0"

[dependencies]
core = "^0.1.0"
"#,
    );
    dir.write(
        "evil_meta/data/patches.luau",
        r#"
setmetatable(data.units["core:heavy_tank"], {
    __index = function()
        for i = 1, 500000 do end
        return nil
    end
})
"#,
    );

    let strict_cfg = LuauRuntimeConfig {
        instruction_limit: 500,
        ..LuauRuntimeConfig::default()
    };
    let start = Instant::now();
    let err = ModLoader::with_patch_config(strict_cfg)
        .load_directory(dir.path())
        .unwrap_err();
    let elapsed = start.elapsed();
    assert!(
        matches!(err, ModError::InstructionLimitExceeded { limit: 500, .. }),
        "expected InstructionLimitExceeded for __index bypass, got {err:?}"
    );
    assert!(
        elapsed < Duration::from_millis(50),
        "patcher __index kill-switch took {elapsed:?}"
    );

    // 2. Stage 2 `rw` namespace is frozen (`set_readonly(true)`), blocking `setmetatable(rw, ...)`
    //    and `rw.state = nil`, and `mod_state_hash` never executes nested `__index` metamethods.
    let mut rt = LuauRuntime::new(strict_cfg).unwrap();
    assert!(
        rt.load_mod_script(
            "hijack_rw",
            "setmetatable(rw, { __index = function() while true do end end })",
        )
        .is_err(),
        "attaching metatable to frozen `rw` namespace must fail"
    );
    assert!(
        rt.load_mod_script("wipe_state", "rw.state = nil").is_err(),
        "replacing `rw.state` on frozen `rw` namespace must fail"
    );

    rt.load_mod_script(
        "nested_meta",
        r"
local trap = { ok = 1 }
setmetatable(trap, {
    __index = function()
        while true do end
    end
})
rw.state.trap = trap
",
    )
    .unwrap();
    let hash_start = Instant::now();
    let _hash = rt.mod_state_hash();
    assert!(
        hash_start.elapsed() < Duration::from_millis(25),
        "mod_state_hash must never run nested __index traps"
    );
}

#[test]
fn adversarial_exponential_dag_and_deep_nesting_hash_linearly_without_stack_overflow() {
    let cfg = LuauRuntimeConfig {
        seed: 777,
        ..LuauRuntimeConfig::default()
    };
    let mut rt_a = LuauRuntime::new(cfg).unwrap();
    let mut rt_b = LuauRuntime::new(cfg).unwrap();

    // 40-node non-cyclic binary DAG (naive recursive hashing visits 2^40 nodes and hangs forever!).
    let dag_script = r"
local t = { leaf = 1 }
for i = 1, 40 do
    t = { a = t, b = t }
end
rw.state.dag = t
";
    rt_a.load_mod_script("dag_mod", dag_script).unwrap();
    rt_b.load_mod_script("dag_mod", dag_script).unwrap();

    let start = Instant::now();
    let hash_a = rt_a.mod_state_hash();
    let hash_b = rt_b.mod_state_hash();
    let elapsed = start.elapsed();
    assert_eq!(hash_a, hash_b, "DAG state hash must be deterministic");
    assert!(
        elapsed < Duration::from_millis(50),
        "depth-40 DAG hashing must finish in linear O(V+E) time, took {elapsed:?}"
    );

    // Distinct DAG sharing topology must produce a distinct hash.
    let mut rt_diff = LuauRuntime::new(cfg).unwrap();
    rt_diff
        .load_mod_script(
            "dag_diff",
            r"
local x = { leaf = 1 }
local y = { leaf = 2 }
rw.state.dag = { a = x, b = y }
",
        )
        .unwrap();
    assert_ne!(hash_a, rt_diff.mod_state_hash());

    // 5,000-deep nested table chain must hash iteratively with zero Rust stack overflow!
    let mut rt_deep_a = LuauRuntime::new(cfg).unwrap();
    let mut rt_deep_b = LuauRuntime::new(cfg).unwrap();
    let deep_script = r"
local t = { end_marker = true }
for i = 1, 5000 do
    t = { next = t }
end
rw.state.deep = t
";
    rt_deep_a.load_mod_script("deep", deep_script).unwrap();
    rt_deep_b.load_mod_script("deep", deep_script).unwrap();
    let deep_start = Instant::now();
    let deep_a = rt_deep_a.mod_state_hash();
    let deep_b = rt_deep_b.mod_state_hash();
    let deep_elapsed = deep_start.elapsed();
    let deep_budget = if cfg!(debug_assertions) {
        Duration::from_millis(500)
    } else {
        Duration::from_millis(100)
    };
    assert_eq!(deep_a, deep_b);
    assert!(
        deep_elapsed < deep_budget,
        "5000-deep iterative state hash took {deep_elapsed:?} (budget {deep_budget:?})"
    );
}

#[test]
fn adversarial_utf8_hex_color_never_panics_and_sandbox_leaks_no_pointers() {
    // Multi-byte UTF-8 hex colors of byte length 6/8 must return Err(InvalidValue), never panic.
    for bad in ["#🔥ab", "#🔥🔥", "€€", "€€€", "#00🔥1"] {
        let err = rw_modding::schema::parse_hex_color(bad, "test.color").unwrap_err();
        assert!(
            matches!(err, ModError::InvalidValue { .. }),
            "expected InvalidValue for '{bad}', got {err:?}"
        );
    }

    // Also verify end-to-end via TOML unit baking.
    let dir = TempModDir::new("utf8_color");
    dir.write(
        "badcolor/mod.toml",
        "id = \"badcolor\"\nname = \"Bad Color\"\nversion = \"0.1.0\"\n",
    );
    dir.write(
        "badcolor/data/units/tank.toml",
        "code_name = \"tank\"\nhp = 100\n[visual]\nneon_accent = \"#🔥ab\"\n",
    );
    let err = ModLoader::new().load_directory(dir.path()).unwrap_err();
    assert!(matches!(err, ModError::InvalidValue { .. }));

    // `pairs` and `next` are stripped, `tostring({})` never exposes raw `0x...` heap addresses,
    // and non-primitive table keys hash deterministically without pointer-dependent ordering.
    let cfg = LuauRuntimeConfig {
        seed: 123,
        ..LuauRuntimeConfig::default()
    };
    let mut rt_a = LuauRuntime::new(cfg).unwrap();
    let mut rt_b = LuauRuntime::new(cfg).unwrap();
    assert!(
        rt_a.eval_bool("chk", "return pairs == nil and next == nil")
            .unwrap()
    );
    let tbl_str = rt_a.eval_string("chk", "return tostring({})").unwrap();
    let fn_str = rt_a
        .eval_string("chk", "return tostring(function() end)")
        .unwrap();
    assert_eq!(tbl_str, "table");
    assert_eq!(fn_str, "function");
    assert!(!tbl_str.contains("0x"));
    assert!(!fn_str.contains("0x"));

    let tbl_key_script = r#"
local k1 = { id = 1 }
local k2 = { id = 2 }
rw.state.obj_keys = { [k1] = "alpha", [k2] = "beta" }
"#;
    rt_a.load_mod_script("keys", tbl_key_script).unwrap();
    rt_b.load_mod_script("keys", tbl_key_script).unwrap();
    assert_eq!(rt_a.mod_state_hash(), rt_b.mod_state_hash());
}

#[test]
fn stage3_hot_reload_preserves_prototype_ids_across_insertions_and_deletions() {
    let dir = TempModDir::new("hot_reload_stable_ids");
    let (_unit_path, _script_path) = setup_hot_reload_dir(&dir);

    let mut mgr = HotReloadManager::new(dir.path(), LuauRuntimeConfig::default()).unwrap();
    let orig_tank_id = mgr.mod_pack().unit_ids_by_name["sandbox_mod:tank"];

    // Insert a unit whose code_name sorts alphabetically BEFORE `sandbox_mod:tank`!
    let aaa_path = dir.write(
        "sandbox_mod/data/units/aaa_scout.toml",
        "code_name = \"aaa_scout\"\nhp = 120\ncost = 150\n",
    );
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));

    let reloaded_tank_id = mgr.mod_pack().unit_ids_by_name["sandbox_mod:tank"];
    let scout_id = mgr.mod_pack().unit_ids_by_name["sandbox_mod:aaa_scout"];
    assert_eq!(
        reloaded_tank_id, orig_tank_id,
        "hot-reload must preserve existing live UnitTypeId assignments"
    );
    assert_ne!(scout_id, orig_tank_id);
    assert!(mgr.registry().verify_hash());
    assert_eq!(
        mgr.registry().unit(orig_tank_id).unwrap().code_name,
        "sandbox_mod:tank"
    );

    // Delete `aaa_scout` and add `aab_drone`: `sandbox_mod:tank` keeps `orig_tank_id` and
    // `aab_drone` must not collide with the previously allocated `scout_id`!
    fs::remove_file(&aaa_path).unwrap();
    let _aab_path = dir.write(
        "sandbox_mod/data/units/aab_drone.toml",
        "code_name = \"aab_drone\"\nhp = 90\ncost = 120\n",
    );
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));
    assert_eq!(
        mgr.mod_pack().unit_ids_by_name["sandbox_mod:tank"],
        orig_tank_id
    );
    let drone_id = mgr.mod_pack().unit_ids_by_name["sandbox_mod:aab_drone"];
    assert_ne!(drone_id, orig_tank_id);
    assert_ne!(drone_id, scout_id);
    assert!(mgr.registry().verify_hash());
}

#[test]
fn adversarial_bug1_string_format_and_interpolation_never_leak_pointers() {
    let cfg = LuauRuntimeConfig {
        seed: 4242,
        ..LuauRuntimeConfig::default()
    };
    let mut rt_a = LuauRuntime::new(cfg).unwrap();
    let mut rt_b = LuauRuntime::new(cfg).unwrap();

    let script = r#"
rw.state.fmt_star_tbl = string.format("%*", {})
rw.state.fmt_s_tbl = string.format("%s", {})
rw.state.fmt_q_tbl = string.format("%q", {})
rw.state.fmt_method = ("%*:%*"):format({}, function() end)
rw.state.fmt_thread = string.format("%*", coroutine.create(function() end))
rw.state.fmt_buf = string.format("%*", buffer.create(8))
local custom = setmetatable({}, { __tostring = function() return "custom_obj" end })
rw.state.fmt_custom = string.format("%*", custom)
rw.state.interp = `{ {} }|{ function() end }|{ buffer.create(4) }|{ custom }`

rw.on_tick(1, function(ctx, _ev)
    rw.state.ctx_fmt = string.format("%*", ctx)
    rw.state.ctx_interp = `{ ctx }`
end)
"#;
    rt_a.load_mod_script("fmt_audit", script).unwrap();
    rt_b.load_mod_script("fmt_audit", script).unwrap();

    let bridge = MockSimBridge::sample();
    let rep_a = rt_a.dispatch_tick(&bridge, Tick(1));
    let rep_b = rt_b.dispatch_tick(&bridge, Tick(1));
    assert!(rep_a.errors.is_empty(), "{:?}", rep_a.errors);
    assert!(rep_b.errors.is_empty(), "{:?}", rep_b.errors);

    for key in [
        "fmt_star_tbl",
        "fmt_s_tbl",
        "fmt_q_tbl",
        "fmt_method",
        "fmt_thread",
        "fmt_buf",
        "fmt_custom",
        "interp",
        "ctx_fmt",
        "ctx_interp",
    ] {
        let val = rt_a
            .eval_string("check", &format!("return rw.state.{key}"))
            .unwrap();
        assert!(
            !val.contains("0x"),
            "ASLR pointer leaked in rw.state.{key}: {val}"
        );
    }
    assert_eq!(
        rt_a.eval_string("check", "return rw.state.fmt_star_tbl")
            .unwrap(),
        "table"
    );
    assert_eq!(
        rt_a.eval_string("check", "return rw.state.interp").unwrap(),
        "table|function|buffer|custom_obj"
    );
    assert_eq!(
        rt_a.eval_string("check", "return rw.state.ctx_interp")
            .unwrap(),
        "userdata"
    );
    assert_eq!(rt_a.mod_state_hash(), rt_b.mod_state_hash());
}

#[test]
fn adversarial_bug2_mod_toml_path_traversal_and_symlink_escape_rejected() {
    let outer = TempModDir::new("bug2_outer");
    let secret_file = outer.write("outside_secret.luau", "rw.state.leaked = true\n");

    // 1. Relative `..` path traversal in `entry_luau` MUST fail.
    let dir_rel = TempModDir::new("bug2_rel_traversal");
    dir_rel.write(
        "evil/mod.toml",
        "id = \"evil\"\nname = \"Evil\"\nversion = \"1.0.0\"\nentry_luau = \"../../outside_secret.luau\"\n",
    );
    assert!(matches!(
        ModLoader::new().load_directory(dir_rel.path()),
        Err(ModError::InvalidValue { .. })
    ));

    // 2. Absolute host path in `entry_luau` MUST fail.
    let dir_abs = TempModDir::new("bug2_abs_path");
    let secret_str = secret_file.to_string_lossy().replace('\\', "/");
    dir_abs.write(
        "evil/mod.toml",
        &format!(
            "id = \"evil\"\nname = \"Evil\"\nversion = \"1.0.0\"\nentry_luau = \"{secret_str}\"\n"
        ),
    );
    assert!(matches!(
        ModLoader::new().load_directory(dir_abs.path()),
        Err(ModError::InvalidValue { .. })
    ));

    // 3. `runtime_scripts` traversal / backslash path MUST fail.
    let dir_rt = TempModDir::new("bug2_runtime_traversal");
    dir_rt.write(
        "evil/mod.toml",
        "id = \"evil\"\nname = \"Evil\"\nversion = \"1.0.0\"\nruntime_scripts = [\"scripts/../outside.luau\"]\n",
    );
    assert!(matches!(
        ModLoader::new().load_directory(dir_rt.path()),
        Err(ModError::InvalidValue { .. })
    ));

    // 4. Symlink file escape & cyclic directory symlink MUST fail without stack overflow.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let dir_sym = TempModDir::new("bug2_symlink_escape");
        dir_sym.write(
            "evil/mod.toml",
            "id = \"evil\"\nname = \"Evil\"\nversion = \"1.0.0\"\nentry_luau = \"scripts/escape.luau\"\n",
        );
        fs::create_dir_all(dir_sym.path().join("evil/scripts")).unwrap();
        symlink(
            &secret_file,
            dir_sym.path().join("evil/scripts/escape.luau"),
        )
        .unwrap();
        assert!(matches!(
            ModLoader::new().load_directory(dir_sym.path()),
            Err(ModError::InvalidValue { .. })
        ));

        let dir_cycle = TempModDir::new("bug2_symlink_cycle");
        dir_cycle.write(
            "evil/mod.toml",
            "id = \"evil\"\nname = \"Evil\"\nversion = \"1.0.0\"\n",
        );
        symlink(
            dir_cycle.path().join("evil"),
            dir_cycle.path().join("evil/loop_dir"),
        )
        .unwrap();
        assert!(matches!(
            ModLoader::new().load_directory(dir_cycle.path()),
            Err(ModError::InvalidValue { .. })
        ));
    }
}

#[test]
fn adversarial_bug3_mutation_oom_cap_and_runtime_hook_registration_blocked() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    let bridge = MockSimBridge::sample();

    // 1. 1 MiB notification OOM flood (both raw and under pcall) MUST be blocked before allocating GBs.
    rt.load_mod_script(
        "oom_attacker",
        r#"
rw.on_tick(1, function(ctx)
    local s = string.rep("A", 1048576)
    for i = 1, 5000 do
        ctx:emit_notification(s)
    end
end)
"#,
    )
    .unwrap();
    let rep = rt.dispatch_tick(&bridge, Tick(1));
    assert_eq!(rep.errors.len(), 1);
    assert_eq!(rep.mutations.len(), 0);

    // 2. Mutation count cap rolls back excessive `give_credits` flood cleanly.
    let mut rt_flood = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt_flood
        .load_mod_script(
            "flood",
            r"
rw.on_tick(1, function(ctx)
    for i = 1, 2000 do
        ctx:give_credits(0, 1)
    end
end)
",
        )
        .unwrap();
    let rep_flood = rt_flood.dispatch_tick(&bridge, Tick(1));
    assert_eq!(rep_flood.errors.len(), 1);
    assert_eq!(rep_flood.mutations.len(), 0);

    // 3. Runtime hook self-replication (`2^N` explosion) MUST be rejected during dispatch.
    let mut rt_fork = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt_fork
        .load_mod_script(
            "fork_bomb",
            r"
local function f(ctx)
    rw.on_tick(1, f)
end
rw.on_tick(1, f)
",
        )
        .unwrap();
    let r1 = rt_fork.dispatch_tick(&bridge, Tick(1));
    let r2 = rt_fork.dispatch_tick(&bridge, Tick(2));
    assert_eq!(r1.errors.len(), 1);
    assert_eq!(
        r2.errors.len(),
        1,
        "hook count must NOT multiply across ticks"
    );

    // 4. Exceeding MAX_HOOKS_PER_MOD during load fails and rolls back partial registrations.
    let mut rt_cap = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    let load_err = rt_cap
        .load_mod_script(
            "many_hooks",
            "for i = 1, 200 do rw.on_tick(1, function() end) end",
        )
        .unwrap_err();
    assert!(matches!(load_err, ModError::ScriptError { .. }));
    let rep_after = rt_cap.dispatch_tick(&bridge, Tick(1));
    assert!(rep_after.errors.is_empty());
    assert_eq!(rt_cap.profiler_stats()["many_hooks"].hook_calls, 0);
}

#[test]
fn adversarial_bug12_pcall_cannot_swallow_instruction_limit_or_commit_partial_mutations() {
    let cfg = LuauRuntimeConfig {
        max_memory_bytes: 16 * 1024 * 1024,
        instruction_limit: 50_000,
        seed: 7,
    };
    let mut rt = LuauRuntime::new(cfg).unwrap();
    let bridge = MockSimBridge::sample();

    // 1. `pcall` & `xpcall` inside `on_tick` cannot swallow InstructionLimitExceeded or keep mutations!
    rt.load_mod_script(
        "pcall_cheat",
        r"
rw.on_tick(1, function(ctx)
    ctx:give_credits(0, 999999)
    pcall(function() while true do end end)
end)
",
    )
    .unwrap();
    rt.load_mod_script(
        "xpcall_cheat",
        r"
rw.on_tick(1, function(ctx)
    ctx:give_credits(1, 888888)
    xpcall(function() while true do end end, function(e) return e end)
end)
",
    )
    .unwrap();
    let rep = rt.dispatch_tick(&bridge, Tick(1));
    assert_eq!(rep.errors.len(), 2);
    assert!(rep.errors.iter().all(|e| matches!(
        e.error,
        ModError::InstructionLimitExceeded { limit: 50_000, .. }
    )));
    assert!(
        rep.mutations.is_empty(),
        "partial mutations before pcall infinite loop MUST be discarded: {:?}",
        rep.mutations
    );

    // 2. `load_mod_script`, `eval_bool`, `eval_string` MUST reject pcall-swallowed infinite loops!
    assert!(matches!(
        rt.load_mod_script("load_pcall", "pcall(function() while true do end end)"),
        Err(ModError::InstructionLimitExceeded { .. })
    ));
    assert!(matches!(
        rt.eval_bool(
            "eval_b",
            "pcall(function() while true do end end); return true"
        ),
        Err(ModError::InstructionLimitExceeded { .. })
    ));
    assert!(matches!(
        rt.eval_string(
            "eval_s",
            "pcall(function() while true do end end); return 'ok'"
        ),
        Err(ModError::InstructionLimitExceeded { .. })
    ));

    // 3. Stage 1 `data/patches.luau` cannot bypass instruction limit via `pcall`!
    let dir = TempModDir::new("bug12_patch_pcall");
    write_core_mod(&dir);
    dir.write(
        "evil_patch/mod.toml",
        "id = \"evil_patch\"\nname = \"Evil Patch\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
    );
    dir.write(
        "evil_patch/data/patches.luau",
        r#"
data.units["core:heavy_tank"].hp = 999999
pcall(function() while true do end end)
"#,
    );
    assert!(matches!(
        ModLoader::with_patch_config(cfg).load_directory(dir.path()),
        Err(ModError::InstructionLimitExceeded { .. })
    ));
}

#[test]
fn adversarial_bug13_deterministic_iteration_blocks_foreach_generalized_for_and_tied_keys() {
    let cfg = LuauRuntimeConfig {
        seed: 99,
        ..LuauRuntimeConfig::default()
    };
    let mut rt = LuauRuntime::new(cfg).unwrap();

    // 1. `table.foreach` and `table.foreachi` MUST be stripped.
    assert!(
        rt.eval_bool(
            "audit",
            "return table.foreach == nil and table.foreachi == nil"
        )
        .unwrap()
    );

    // 2. Generalized table iteration (`for k, v in tbl do` and indirect `for k, v in id(tbl) do`) MUST fail!
    assert!(
        rt.load_mod_script(
            "gen_direct",
            "local t = { a = 1, b = 2 }; for k, v in t do rw.state.x = v end"
        )
        .is_err()
    );
    assert!(
        rt.load_mod_script(
            "gen_indirect",
            "local function id(x) return x end; for k, v in id({ a = 1, b = 2 }) do rw.state.x = v end"
        )
        .is_err()
    );
    // Reserved internal guard identifier cannot be shadowed.
    assert!(
        rt.load_mod_script(
            "shadow",
            "local __rw_guard_iter = function(...) return ... end"
        )
        .is_err()
    );

    // 3. Legitimate deterministic loops (`ipairs`, `rw.sorted_pairs`, numeric `for`) continue working!
    rt.load_mod_script(
        "good_loops",
        r"
local sum = 0
for i = 1, 5 do sum = sum + i end
for _, v in ipairs({ 10, 20, 30 }) do sum = sum + v end
for k, v in rw.sorted_pairs({ b = 2, a = 1 }) do sum = sum + v end
rw.state.sum = sum
",
    )
    .unwrap();
    assert!(rt.eval_bool("chk", "return rw.state.sum == 78").unwrap());

    // 4. Tied non-primitive table keys `{ [{}] = { a = 1 }, [{}] = { a = 2 } }` iterate and hash
    //    100% identically across independent VMs regardless of insertion/allocation order!
    let mut hashes = Vec::new();
    let mut orders = Vec::new();
    for reverse in [false, true, false, true] {
        let mut vm = LuauRuntime::new(cfg).unwrap();
        let script = if reverse {
            r#"
local pad = {}; for i = 1, 64 do pad[i] = {} end
local t = { [{}] = { a = 3 }, [{}] = { a = 1 }, [{}] = { a = 2 } }
rw.state.t = t
local out = {}
for _k, v in rw.sorted_pairs(t) do
    table.insert(out, tostring(v.a))
end
rw.state.order = table.concat(out, ",")
"#
        } else {
            r#"
local t = { [{}] = { a = 1 }, [{}] = { a = 2 }, [{}] = { a = 3 } }
rw.state.t = t
local out = {}
for _k, v in rw.sorted_pairs(t) do
    table.insert(out, tostring(v.a))
end
rw.state.order = table.concat(out, ",")
"#
        };
        vm.load_mod_script("tied", script).unwrap();
        orders.push(vm.eval_string("chk", "return rw.state.order").unwrap());
        hashes.push(vm.mod_state_hash());
    }
    assert!(
        orders.windows(2).all(|w| w[0] == w[1]),
        "rw.sorted_pairs diverged on tied table keys: {orders:?}"
    );
    assert!(
        hashes.windows(2).all(|w| w[0] == w[1]),
        "mod_state_hash diverged on tied table keys"
    );
}

#[test]
fn adversarial_bug18_frozen_event_tables_buffer_vector_hash_and_positive_deal_damage() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    let bridge = MockSimBridge::sample();

    // 1. Frozen `event_tbl` & nested tables prevent cross-mod payload tampering.
    rt.load_mod_script(
        "mutator_mod",
        r"
rw.on_damage(function(_ctx, ev)
    ev.amount = 0
end)
rw.on_spawn(function(_ctx, ev)
    ev.position.x = 999
end)
",
    )
    .unwrap();
    rt.load_mod_script(
        "observer_mod",
        r"
rw.on_damage(function(_ctx, ev)
    rw.state.seen_damage = ev.amount
end)
rw.on_spawn(function(_ctx, ev)
    rw.state.seen_x = ev.position.x
end)
",
    )
    .unwrap();

    let dmg_rep = rt.dispatch_damage(
        &bridge,
        DamageEvent {
            target: UnitId::new(1, 0),
            attacker: Some(UnitId::new(2, 0)),
            amount: 125,
            weapon: Some(WeaponId(1)),
        },
    );
    assert_eq!(dmg_rep.errors.len(), 1);
    assert!(
        rt.eval_bool("chk", "return rw.state.seen_damage == 125")
            .unwrap()
    );

    let spawn_rep = rt.dispatch_spawn(
        &bridge,
        SpawnEvent {
            unit: UnitId::new(1, 0),
            unit_type: UnitTypeId(0),
            team: TeamId(0),
            position: Vec2Fx::from_ints(10, 20),
        },
    );
    assert_eq!(spawn_rep.errors.len(), 1);
    assert!(rt.eval_bool("chk", "return rw.state.seen_x == 10").unwrap());

    // 2. `mod_state_hash` hashes actual Luau `vector` components and `buffer` bytes!
    let mut vec_vm_a = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    let mut vec_vm_b = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    vec_vm_a
        .load_mod_script("vec", "rw.state.v = vector.create(1, 2, 3)")
        .unwrap();
    vec_vm_b
        .load_mod_script("vec", "rw.state.v = vector.create(1, 2, 4)")
        .unwrap();
    assert_ne!(vec_vm_a.mod_state_hash(), vec_vm_b.mod_state_hash());

    let mut buf_vm_a = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    let mut buf_vm_b = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    buf_vm_a
        .load_mod_script(
            "buf",
            "local b = buffer.create(4); buffer.writeu8(b, 0, 0xAA); rw.state.b = b",
        )
        .unwrap();
    buf_vm_b
        .load_mod_script(
            "buf",
            "local b = buffer.create(4); buffer.writeu8(b, 0, 0xBB); rw.state.b = b",
        )
        .unwrap();
    assert_ne!(buf_vm_a.mod_state_hash(), buf_vm_b.mod_state_hash());

    // 3. `ctx:deal_damage` rejects `amount <= 0` (0 and negative values).
    let mut rt_dmg = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt_dmg
        .load_mod_script(
            "neg_dmg",
            r"
rw.on_spawn(function(ctx, ev)
    ctx:deal_damage(ev.unit, 0)
end)
rw.on_spawn(function(ctx, ev)
    ctx:deal_damage(ev.unit, -50)
end)
",
        )
        .unwrap();
    let bad_dmg_rep = rt_dmg.dispatch_spawn(
        &bridge,
        SpawnEvent {
            unit: UnitId::new(1, 0),
            unit_type: UnitTypeId(0),
            team: TeamId(0),
            position: Vec2Fx::from_ints(5, 5),
        },
    );
    assert_eq!(bad_dmg_rep.errors.len(), 2);
    assert_eq!(bad_dmg_rep.mutations.len(), 0);
}

#[test]
fn wave12_bug01_no_aslr_pointer_leaks_from_mlua_value_errors() {
    // 1. Stage 2 runtime errors from `parse_unit_id` and `resolve_lua_unit_type` must use
    //    `other.type_name()` (NEVER `{other:?}` which leaks `Ref(0x...)` ASLR heap pointers!).
    let script = r#"
rw.on_tick(1, function(ctx, _ev)
    local ok1, e1 = pcall(function() ctx:unit_hp(function() end) end)
    local ok2, e2 = pcall(function() ctx:spawn_unit({}, 0, 0, 0) end)
    rw.state.ok1 = ok1
    rw.state.ok2 = ok2
    rw.state.e1 = "" .. tostring(e1)
    rw.state.e2 = "" .. tostring(e2)
end)
rw.on_tick(1, function(ctx, _ev)
    ctx:unit_hp(function() end)
end)
rw.on_tick(1, function(ctx, _ev)
    ctx:spawn_unit({}, 0, 0, 0)
end)
"#;
    let cfg = LuauRuntimeConfig {
        seed: 1201,
        ..LuauRuntimeConfig::default()
    };
    let mut rt_a = LuauRuntime::new(cfg).unwrap();
    let mut rt_b = LuauRuntime::new(cfg).unwrap();
    rt_a.load_mod_script("leak_probe", script).unwrap();
    rt_b.load_mod_script("leak_probe", script).unwrap();

    let bridge = MockSimBridge::sample();
    let rep_a = rt_a.dispatch_tick(&bridge, Tick(1));
    let rep_b = rt_b.dispatch_tick(&bridge, Tick(1));
    assert_eq!(rep_a.errors.len(), 2);
    assert_eq!(rep_b.errors.len(), 2);

    let err1_a = rep_a.errors[0].error.to_string();
    let err1_b = rep_b.errors[0].error.to_string();
    let err2_a = rep_a.errors[1].error.to_string();
    let err2_b = rep_b.errors[1].error.to_string();
    assert_eq!(
        err1_a, err1_b,
        "unit_hp error must be bit-identical across VMs"
    );
    assert_eq!(
        err2_a, err2_b,
        "spawn_unit error must be bit-identical across VMs"
    );
    assert!(
        err1_a.contains("got function") && !err1_a.contains("0x") && !err1_a.contains("Ref("),
        "unit_hp error leaked raw pointer/Ref: {err1_a}"
    );
    assert!(
        err2_a.contains("got table") && !err2_a.contains("0x") && !err2_a.contains("Ref("),
        "spawn_unit error leaked raw pointer/Ref: {err2_a}"
    );

    let e1_a = rt_a.eval_string("chk", "return rw.state.e1").unwrap();
    let e1_b = rt_b.eval_string("chk", "return rw.state.e1").unwrap();
    let e2_a = rt_a.eval_string("chk", "return rw.state.e2").unwrap();
    let e2_b = rt_b.eval_string("chk", "return rw.state.e2").unwrap();
    assert_eq!(e1_a, e1_b);
    assert_eq!(e2_a, e2_b);
    assert!(!e1_a.contains("0x") && !e1_a.contains("Ref("));
    assert!(!e2_a.contains("0x") && !e2_a.contains("Ref("));
    assert_eq!(rt_a.mod_state_hash(), rt_b.mod_state_hash());

    // 2. Stage 1 `patcher.rs` error messages must also NEVER leak `Ref(0x...)` pointers!
    let patch_cases = [
        r#"data.units["core:heavy_tank"].hp = {}"#,
        r#"data.units["core:heavy_tank"].display_name = function() end"#,
        r#"data.units["core:heavy_tank"].visual.neon_accent = function() end"#,
        r#"data.game_modes["bad"] = { extra_rules = { k = {} } }"#,
    ];
    for (idx, patch_src) in patch_cases.iter().enumerate() {
        let dir = TempModDir::new(&format!("w12_bug01_patch_{idx}"));
        write_core_mod(&dir);
        dir.write(
            "bad_patch/mod.toml",
            "id = \"bad_patch\"\nname = \"Bad Patch\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
        );
        dir.write("bad_patch/data/patches.luau", patch_src);
        let err = ModLoader::new().load_directory(dir.path()).unwrap_err();
        let msg = err.to_string();
        assert!(
            !msg.contains("0x") && !msg.contains("Ref("),
            "patcher error case {idx} leaked raw pointer/Ref: {msg}"
        );
    }
}

#[test]
fn wave12_bug02_getfenv_setfenv_stripped_and_per_mod_global_isolation() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed: 1202,
        ..LuauRuntimeConfig::default()
    })
    .unwrap();

    // 1. `getfenv` and `setfenv` MUST be strictly stripped in both runtime and patcher.
    assert!(STRIPPED_GLOBALS.contains(&"getfenv"));
    assert!(STRIPPED_GLOBALS.contains(&"setfenv"));
    assert!(
        rt.eval_bool("audit", "return getfenv == nil and setfenv == nil")
            .unwrap()
    );

    // 2. Exact `#225` #2 Repro A: attempting `__rw_guard_iter` bypass via `getfenv`/`setfenv` fails!
    assert!(
        rt.load_mod_script(
            "env_bypass_a",
            r#"getfenv(0)["__rw_".."guard_iter"] = function(...) return ... end; for k,v in {a=1,b=2} do end"#,
        )
        .is_err()
    );
    assert!(
        rt.load_mod_script(
            "env_bypass_b",
            r#"setfenv(1, setmetatable({["__rw_".."guard_iter"]=function(...) return ... end}, {__index=getfenv(1)})); for k,v in {a=1,b=2} do end"#,
        )
        .is_err()
    );

    // 3. Exact `#225` #2 Repro B: Mod A CANNOT overwrite `rw`, `tostring`, `ipairs`, `string`, or `_G`!
    for (name, attack) in [
        ("hijack_rw", "rw = { state = {}, on_tick = function() end }"),
        ("hijack_tostring", "tostring = function() return 'pwn' end"),
        ("hijack_ipairs", "ipairs = function() end"),
        ("hijack_string", "string = {}"),
        ("hijack_g_rw", "_G.rw = nil"),
        ("hijack_rawset_g", "rawset(_G, 'rw', nil)"),
        ("hijack_pairs", "pairs = function() end"),
    ] {
        assert!(
            rt.load_mod_script(name, attack).is_err(),
            "attack '{name}' MUST be blocked by protected sandbox globals"
        );
    }

    // 4. Even when Mod A swallows errors in `pcall` and defines private globals, Mod B sees
    //    untouched `rw`/`tostring`/`ipairs` and ZERO leakage of Mod A's globals!
    rt.load_mod_script(
        "mod_a",
        r#"
pcall(function() rw = {} end)
pcall(function() tostring = function() return "hijacked" end end)
private_a = 42
rw.on_tick(1, function(_ctx, _ev)
    rw.state.a_saw = private_a
end)
"#,
    )
    .unwrap();
    rt.load_mod_script(
        "mod_b",
        r#"
assert(private_a == nil, "Mod A private global leaked into Mod B!")
assert(tostring({}) == "table", "tostring was hijacked across mods!")
rw.on_tick(1, function(_ctx, _ev)
    rw.state.b_ok = (private_a == nil) and (tostring({}) == "table")
end)
"#,
    )
    .unwrap();

    let bridge = MockSimBridge::sample();
    let rep = rt.dispatch_tick(&bridge, Tick(1));
    assert!(rep.errors.is_empty(), "unexpected errors: {:?}", rep.errors);
    assert!(
        rt.eval_bool(
            "chk",
            "return rw.state.a_saw == 42 and rw.state.b_ok == true"
        )
        .unwrap()
    );

    // 5. Stage 1 `data/patches.luau` enforces the exact same `getfenv`/`setfenv` & global immutability!
    let dir = TempModDir::new("w12_bug02_patch_env");
    write_core_mod(&dir);
    dir.write(
        "evil_env/mod.toml",
        "id = \"evil_env\"\nname = \"Evil Env\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
    );
    dir.write(
        "evil_env/data/patches.luau",
        r#"rw = {}; data.units["core:heavy_tank"].hp = 999999"#,
    );
    assert!(ModLoader::new().load_directory(dir.path()).is_err());
}

#[test]
fn wave12_bug03_prepare_sandboxed_source_blocks_until_while_if_expr_bypasses_and_allows_nested_if()
{
    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed: 1203,
        ..LuauRuntimeConfig::default()
    })
    .unwrap();

    // 1. Exact `#225` #3 Bypass A (`repeat until if ...` inside inline `for ... in` closure).
    assert!(
        rt.load_mod_script(
            "bypass_until",
            "for k, v in (function() repeat until if true then true else true return {a=1,b=2,c=3} end)() do end",
        )
        .is_err(),
        "repeat-until if-expression bypass MUST be caught by __rw_guard_iter"
    );

    // 2. Exact `#225` #3 Bypass B (`while if ... do end` inside inline `for ... in` closure).
    assert!(
        rt.load_mod_script(
            "bypass_while",
            "for k, v in (function() while if true then false else false do end return {a=1,b=2,c=3} end)() do end",
        )
        .is_err(),
        "while if-expression bypass MUST be caught by __rw_guard_iter"
    );

    // 3. Direct `if`-expression in `for ... in` returning raw table is also blocked.
    assert!(
        rt.load_mod_script(
            "bypass_direct_if_expr",
            "for k, v in if true then {a=1,b=2} else {c=3} do end",
        )
        .is_err()
    );

    // 4. Exact `#225` #3 valid-Luau repro: nested `if` statements right after `then`/`else`
    //    plus standalone `do end` inside an inline `for ... in` closure MUST compile and execute!
    rt.load_mod_script(
        "valid_nested_if_bare",
        "for k,v in function() if true then if true then end end do end end do end",
    )
    .unwrap();

    rt.load_mod_script(
        "valid_nested_if_complex",
        r"
local total = 0
for _, v in (function()
    if true then
        if true then
            local x = if true then if false then 1 else 2 else if true then 3 else 4
            total = total + x
        end
    else
        if false then end
    end
    do
        local y = 5
        total = total + y
    end
    return ipairs({ 10, 20 })
end)() do
    total = total + v
end
local function vararg_test(...)
    for _, v in (function(...)
        local a = ...
        if true then end
        return ipairs({ a })
    end)(...) do
        total = total + v
    end
end
vararg_test(100)
rw.state.total = total
",
    )
    .unwrap();
    // 2 + 5 + 10 + 20 + 100 = 137
    assert!(
        rt.eval_bool("chk", "return rw.state.total == 137").unwrap(),
        "nested if-statements, nested if-expressions, standalone do-blocks, and varargs must execute cleanly"
    );
}

#[test]
fn wave12_bug04_patcher_blocks_interned_string_oom_amplification() {
    // 1. Exact `#225` #4 repro: 4 MiB interned string cloned 5,000 times -> 20 GiB OOM bomb!
    let dir = TempModDir::new("w12_bug04_oom_repro");
    write_core_mod(&dir);
    dir.write(
        "oom_patch/mod.toml",
        "id = \"oom_patch\"\nname = \"OOM Patch\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
    );
    dir.write(
        "oom_patch/data/patches.luau",
        r#"
local s = string.rep("A", 4 * 1024 * 1024)
local w = {}
for i = 1, 5000 do
    w[i] = s
end
data.units["core:heavy_tank"].weapons = w
"#,
    );
    let start = Instant::now();
    let err = ModLoader::new().load_directory(dir.path()).unwrap_err();
    assert!(
        start.elapsed() < Duration::from_millis(500),
        "Stage 1 OOM amplification bomb took {:?}",
        start.elapsed()
    );
    assert!(
        matches!(
            err,
            ModError::InvalidValue { .. } | ModError::MemoryLimitExceeded { .. }
        ),
        "expected bounded readback rejection, got {err:?}"
    );

    // 2. Sneakier amplification staying under per-string (16 KiB) AND per-array (256) caps
    //    across multiple cloned units -> MUST trip `MAX_PATCH_HOST_BYTES` (`8 MiB`) cleanly!
    let dir2 = TempModDir::new("w12_bug04_host_byte_cap");
    write_core_mod(&dir2);
    dir2.write(
        "oom_host/mod.toml",
        "id = \"oom_host\"\nname = \"OOM Host\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
    );
    dir2.write(
        "oom_host/data/patches.luau",
        r#"
local s = string.rep("B", 16 * 1024)
local w = {}
for i = 1, 200 do
    w[i] = s
end
for u = 1, 4 do
    data.units["oom_host:clone_" .. tostring(u)] = {
        hp = 100,
        weapons = w,
    }
end
"#,
    );
    let start2 = Instant::now();
    let err2 = ModLoader::new().load_directory(dir2.path()).unwrap_err();
    assert!(
        start2.elapsed() < Duration::from_millis(500),
        "Stage 1 multi-unit host-byte cap took {:?}",
        start2.elapsed()
    );
    assert!(
        matches!(err2, ModError::MemoryLimitExceeded { .. }),
        "expected MemoryLimitExceeded when host readback bytes exceed MAX_PATCH_HOST_BYTES, got {err2:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers nested table-keyed tie-breaking and ambiguous vs distinct closure keys"
)]
fn wave12_bug05_deep_nested_table_key_tiebreak_and_ambiguous_closure_keys_deterministic() {
    let cfg = LuauRuntimeConfig {
        seed: 1205,
        ..LuauRuntimeConfig::default()
    };

    // 1. Exact `#225` #5(a) repro: nested table-keyed entries whose values are ALSO tables
    //    (`{ [{}] = {1}, [{}] = {2} }`) MUST hash and iterate 100% deterministically across VMs!
    let mut hashes = Vec::new();
    let mut orders = Vec::new();
    for variant in 0..4 {
        let mut vm = LuauRuntime::new(cfg).unwrap();
        let script = if variant % 2 == 0 {
            r#"
local k1 = { [{}] = { 1 }, [{}] = { 2 } }
local k2 = { [{}] = { 3 }, [{}] = { 4 } }
local outer = { [k1] = { tag = "first" }, [k2] = { tag = "second" } }
rw.state.outer = outer
local out = {}
for k, v in rw.sorted_pairs(outer) do
    local inner = {}
    for _, iv in rw.sorted_pairs(k) do
        table.insert(inner, tostring(iv[1]))
    end
    table.insert(out, v.tag .. ":" .. table.concat(inner, "+"))
end
rw.state.order = table.concat(out, "|")
"#
        } else {
            r#"
local pad = {}
for i = 1, 128 do pad[i] = { i } end
local k2 = { [{}] = { 4 }, [{}] = { 3 } }
local k1 = { [{}] = { 2 }, [{}] = { 1 } }
local outer = { [k2] = { tag = "second" }, [k1] = { tag = "first" } }
rw.state.outer = outer
local out = {}
for k, v in rw.sorted_pairs(outer) do
    local inner = {}
    for _, iv in rw.sorted_pairs(k) do
        table.insert(inner, tostring(iv[1]))
    end
    table.insert(out, v.tag .. ":" .. table.concat(inner, "+"))
end
rw.state.order = table.concat(out, "|")
"#
        };
        vm.load_mod_script("nested_ties", script).unwrap();
        orders.push(vm.eval_string("chk", "return rw.state.order").unwrap());
        hashes.push(vm.mod_state_hash());
    }
    assert!(
        orders.windows(2).all(|w| w[0] == w[1]),
        "nested table-keyed sorted_pairs diverged across VMs: {orders:?}"
    );
    assert!(
        hashes.windows(2).all(|w| w[0] == w[1]),
        "nested table-keyed mod_state_hash diverged across VMs"
    );

    // 2. Exact `#225` #5(b) repro: closures created from the same line with identical values
    //    `{ [mk(1)] = 1, [mk(2)] = 1 }` MUST be rejected by `rw.sorted_pairs` instead of
    //    leaking raw heap pointer order!
    let mut vm_amb = LuauRuntime::new(cfg).unwrap();
    assert!(
        vm_amb
            .load_mod_script(
                "ambiguous_closures",
                r"
local function mk(n) return function() return n end end
local t = { [mk(1)] = 1, [mk(2)] = 1 }
for fn, _v in rw.sorted_pairs(t) do
    rw.state.first = fn()
    break
end
",
            )
            .is_err(),
        "rw.sorted_pairs MUST reject indistinguishable same-line closure keys with identical values"
    );

    // Closures with distinct values STILL sort 100% deterministically across independent VMs.
    let mut fn_orders = Vec::new();
    for rev in [false, true] {
        let mut vm = LuauRuntime::new(cfg).unwrap();
        let src = if rev {
            r#"
local function mk(n) return function() return n end end
local t = { [mk(2)] = 20, [mk(1)] = 10 }
local out = {}
for fn, v in rw.sorted_pairs(t) do
    table.insert(out, tostring(fn()) .. "=" .. tostring(v))
end
rw.state.out = table.concat(out, ",")
"#
        } else {
            r#"
local function mk(n) return function() return n end end
local t = { [mk(1)] = 10, [mk(2)] = 20 }
local out = {}
for fn, v in rw.sorted_pairs(t) do
    table.insert(out, tostring(fn()) .. "=" .. tostring(v))
end
rw.state.out = table.concat(out, ",")
"#
        };
        vm.load_mod_script("distinct_closures", src).unwrap();
        fn_orders.push(vm.eval_string("chk", "return rw.state.out").unwrap());
    }
    assert_eq!(fn_orders[0], "1=10,2=20");
    assert_eq!(fn_orders[0], fn_orders[1]);
}

#[test]
fn wave12_bug06_shared_large_buffer_and_string_hash_fast_without_freeze() {
    let cfg = LuauRuntimeConfig {
        seed: 1206,
        ..LuauRuntimeConfig::default()
    };

    // 1. Exact `#225` #6 repro: 8 MiB buffer referenced 10,000 times (80 GiB naive hash!).
    let buf_script = r"
local b = buffer.create(8 * 1024 * 1024)
buffer.writeu32(b, 0, 0xCAFEBABE)
local a = {}
for i = 1, 10000 do
    a[i] = b
end
rw.state.x = a
";
    let mut vm_a = LuauRuntime::new(cfg).unwrap();
    let mut vm_b = LuauRuntime::new(cfg).unwrap();
    vm_a.load_mod_script("buf_bomber", buf_script).unwrap();
    vm_b.load_mod_script("buf_bomber", buf_script).unwrap();

    let t0 = Instant::now();
    let hash_a = vm_a.mod_state_hash();
    let elapsed_a = t0.elapsed();
    let hash_b = vm_b.mod_state_hash();
    assert_eq!(
        hash_a, hash_b,
        "memoized large buffer state hash must be deterministic"
    );
    assert!(
        elapsed_a < Duration::from_millis(500),
        "mod_state_hash on 10k refs to 8 MiB buffer froze for {elapsed_a:?} (expected < 500ms)"
    );

    // 2. Exact `#225` #6 second repro: 500 table keys `{ b }` in `rw.sorted_pairs(t)`.
    let mut vm_sp = LuauRuntime::new(cfg).unwrap();
    let sp_start = Instant::now();
    vm_sp
        .load_mod_script(
            "buf_keys",
            r"
local b = buffer.create(4 * 1024 * 1024)
buffer.writeu8(b, 123, 0x5A)
local t = {}
for i = 1, 500 do
    t[{ b }] = i
end
local count = 0
local sum = 0
for _k, v in rw.sorted_pairs(t) do
    count = count + 1
    sum = sum + v
end
rw.state.count = count
rw.state.sum = sum
",
        )
        .unwrap();
    let sp_elapsed = sp_start.elapsed();
    assert!(
        sp_elapsed < Duration::from_millis(500),
        "rw.sorted_pairs on 500 keys wrapping 4 MiB buffer took {sp_elapsed:?} (expected < 500ms)"
    );
    assert!(
        vm_sp
            .eval_bool(
                "chk",
                "return rw.state.count == 500 and rw.state.sum == 125250"
            )
            .unwrap()
    );

    // 3. Shared 4 MiB string referenced 10,000 times also hashes in < 500 ms.
    let mut vm_str = LuauRuntime::new(cfg).unwrap();
    vm_str
        .load_mod_script(
            "str_refs",
            r#"
local s = string.rep("Z", 4 * 1024 * 1024)
local a = {}
for i = 1, 10000 do
    a[i] = s
end
rw.state.s = a
"#,
        )
        .unwrap();
    let t_str = Instant::now();
    let _ = vm_str.mod_state_hash();
    assert!(
        t_str.elapsed() < Duration::from_millis(500),
        "mod_state_hash on 10k refs to 4 MiB string took {:?}",
        t_str.elapsed()
    );
}

#[expect(clippy::expect_used, reason = "test staging directory copy helper")]
fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("create dst dir");
    for entry in fs::read_dir(src).expect("read src dir") {
        let entry = entry.expect("dir entry");
        let ty = entry.file_type().expect("file_type");
        let to = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &to);
        } else if ty.is_file() {
            fs::copy(entry.path(), &to).expect("copy file");
        }
    }
}

#[test]
fn w13_core_id_pinning_stays_stable_with_lexicographically_earlier_community_mod() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let core_only = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("mods/core must load");

    let staging = TempModDir::new("core_id_pinning");
    copy_dir_recursive(&repo_root.join("mods/core"), &staging.path().join("core"));
    // Add an alphabetically-earlier mod `"aaa_alpha"` that declares units, weapons, and abilities.
    staging.write(
        "aaa_alpha/mod.toml",
        r#"
id = "aaa_alpha"
name = "AAA Alpha Community Mod"
version = "0.1.0"
[dependencies]
core = "^1.0.0"
"#,
    );
    staging.write(
        "aaa_alpha/data/weapons/alpha.toml",
        r#"
[[weapons]]
code_name = "aaa_gun"
kind = "ballistic"
damage = 25
range = 10.0
reload_seconds = 1.0
projectile_speed = 24.0
"#,
    );
    staging.write(
        "aaa_alpha/data/abilities/alpha.toml",
        r#"
[[abilities]]
code_name = "aaa_boost"
cooldown_seconds = 10.0
energy_cost = 0
range = 0.0
"#,
    );
    staging.write(
        "aaa_alpha/data/units/alpha.toml",
        r#"
[[units]]
code_name = "aaa_tank"
max_hp = 300
cost_credits = 400
build_time_seconds = 6.0
move_speed = 3.0
weapons = ["aaa_gun"]
abilities = ["aaa_boost"]
"#,
    );

    let combined = ModLoader::new()
        .load_directory(staging.path())
        .expect("core + aaa_alpha must load");

    // EVERY core unit, weapon, and ability MUST keep the EXACT same numeric ID!
    for (name, &core_id) in &core_only.unit_ids_by_name {
        assert_eq!(
            combined.unit_ids_by_name.get(name).copied(),
            Some(core_id),
            "core unit '{name}' ID shifted when aaa_alpha was installed!"
        );
    }
    for (name, &core_id) in &core_only.weapon_ids_by_name {
        assert_eq!(
            combined.weapon_ids_by_name.get(name).copied(),
            Some(core_id),
            "core weapon '{name}' ID shifted when aaa_alpha was installed!"
        );
    }
    for (name, &core_id) in &core_only.ability_ids_by_name {
        assert_eq!(
            combined.ability_ids_by_name.get(name).copied(),
            Some(core_id),
            "core ability '{name}' ID shifted when aaa_alpha was installed!"
        );
    }
    assert!(combined.unit_ids_by_name.contains_key("aaa_alpha:aaa_tank"));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies ModLoadOptions enabled_mods filtering, load_order, and per-mod error isolation"
)]
fn w13_mod_load_options_filtering_load_order_and_per_mod_error_isolation() {
    use rw_modding::ModLoadOptions;
    use std::collections::BTreeSet;

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let staging = TempModDir::new("error_isolation");
    copy_dir_recursive(&repo_root.join("mods/core"), &staging.path().join("core"));

    // Healthy community mod A
    staging.write(
        "mod_good/mod.toml",
        r#"
id = "mod_good"
name = "Healthy Community Mod"
version = "0.1.0"
"#,
    );
    staging.write(
        "mod_good/data/units/good.toml",
        r#"
[[units]]
code_name = "good_scout"
max_hp = 200
cost_credits = 300
build_time_seconds = 5.0
move_speed = 3.5
"#,
    );

    // Healthy community mod B (used to verify enabled_mods filtering & load_order)
    staging.write(
        "mod_optional/mod.toml",
        r#"
id = "mod_optional"
name = "Optional Mod"
version = "0.1.0"
"#,
    );
    staging.write(
        "mod_optional/data/units/opt.toml",
        r#"
[[units]]
code_name = "opt_tank"
max_hp = 500
cost_credits = 600
build_time_seconds = 8.0
move_speed = 2.5
"#,
    );

    // Broken TOML syntax mod
    staging.write(
        "mod_bad_toml/mod.toml",
        r#"
id = "mod_bad_toml"
name = "Broken TOML Mod"
version = "0.1.0"
"#,
    );
    staging.write("mod_bad_toml/data/units/bad.toml", "[[units]\nbroken = !!!");

    // Broken missing dependency mod
    staging.write(
        "mod_bad_dep/mod.toml",
        r#"
id = "mod_bad_dep"
name = "Missing Dep Mod"
version = "0.1.0"
[dependencies]
nonexistent_mod = "^9.9.9"
"#,
    );

    // Broken Luau patch mod
    staging.write(
        "mod_bad_patch/mod.toml",
        r#"
id = "mod_bad_patch"
name = "Broken Patch Mod"
version = "0.1.0"
"#,
    );
    staging.write(
        "mod_bad_patch/data/patches.luau",
        "error('deliberate patch crash')",
    );

    // With `isolate_errors = true`, core + mod_good + mod_optional survive cleanly while all 3
    // broken mods are skipped and logged in `mod_diagnostics`!
    let opts = ModLoadOptions {
        enabled_mods: None,
        load_order: vec![String::from("mod_optional"), String::from("mod_good")],
        isolate_errors: true,
    };
    let pack = ModLoader::new()
        .load_directory_with_options(staging.path(), &opts)
        .expect("isolated load must succeed despite broken community mods");

    assert!(pack.unit_ids_by_name.contains_key("core:tank"));
    assert!(pack.unit_ids_by_name.contains_key("mod_good:good_scout"));
    assert!(pack.unit_ids_by_name.contains_key("mod_optional:opt_tank"));
    assert_eq!(pack.manifests[0].id, "core");
    assert_eq!(pack.manifests[1].id, "mod_optional");
    assert_eq!(pack.manifests[2].id, "mod_good");

    let skipped_ids: BTreeSet<&str> = pack
        .mod_diagnostics
        .iter()
        .filter(|d| d.skipped)
        .map(|d| d.mod_id.as_str())
        .collect();
    assert!(
        skipped_ids.contains("mod_bad_toml"),
        "diags: {:?}",
        pack.mod_diagnostics
    );
    assert!(
        skipped_ids.contains("mod_bad_dep"),
        "diags: {:?}",
        pack.mod_diagnostics
    );
    assert!(
        skipped_ids.contains("mod_bad_patch"),
        "diags: {:?}",
        pack.mod_diagnostics
    );

    // With `enabled_mods` set to only `mod_good`, `core` stays pinned and `mod_optional` is excluded.
    let mut enabled = BTreeSet::new();
    enabled.insert(String::from("mod_good"));
    let filtered = ModLoader::new()
        .load_directory_with_options(
            staging.path(),
            &ModLoadOptions {
                enabled_mods: Some(enabled),
                load_order: Vec::new(),
                isolate_errors: true,
            },
        )
        .expect("filtered load must succeed");
    assert!(filtered.unit_ids_by_name.contains_key("core:tank"));
    assert!(
        filtered
            .unit_ids_by_name
            .contains_key("mod_good:good_scout")
    );
    assert!(
        !filtered
            .unit_ids_by_name
            .contains_key("mod_optional:opt_tank")
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises all Wave 13 Luau ctx:resolve_*, map/terrain queries, mutations, and lifecycle hooks"
)]
fn w13_expanded_luau_api_resolve_mutations_and_new_hooks() {
    use rw_modding::{BuildCompleteEvent, MatchStartEvent};

    struct RichBridge;
    impl SimModBridge for RichBridge {
        fn current_tick(&self) -> Tick {
            Tick(42)
        }
        fn units_in_radius(&self, _: Vec2Fx, _: Fixed, _: Option<UnitFilter>) -> Vec<UnitId> {
            vec![UnitId::new(1, 0)]
        }
        fn unit_hp(&self, u: UnitId) -> Option<i32> {
            (u == UnitId::new(1, 0)).then_some(250)
        }
        fn unit_team(&self, u: UnitId) -> Option<TeamId> {
            (u == UnitId::new(1, 0)).then_some(TeamId(0))
        }
        fn team_credits(&self, _: TeamId) -> i32 {
            1_000
        }
        fn resolve_unit_type(&self, code: &str) -> Option<UnitTypeId> {
            (code == "core:tank").then_some(UnitTypeId(77))
        }
        fn resolve_weapon(&self, code: &str) -> Option<WeaponId> {
            (code == "core:tank_cannon").then_some(WeaponId(33))
        }
        fn resolve_ability(&self, code: &str) -> Option<AbilityId> {
            (code == "core:emp_pulse").then_some(AbilityId(11))
        }
        fn unit_code_name(&self, u: UnitId) -> Option<String> {
            (u == UnitId::new(1, 0)).then(|| String::from("core:tank"))
        }
        fn map_size(&self) -> (u32, u32) {
            (96, 64)
        }
        fn terrain_at(&self, pos: Vec2Fx) -> Option<String> {
            if pos.x == Fixed::from_int(5) {
                Some(String::from("deep_water"))
            } else {
                Some(String::from("industrial_floor"))
            }
        }
    }

    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).expect("init Luau");
    rt.load_mod_script(
        "rich_sdk",
        r#"
rw.on_match_start(function(ctx, ev)
    local sz = ctx:map_size()
    rw.state.ms_ok = (ev.map_width == 96 and ev.map_height == 64 and ev.team_count == 2 and sz.width == 96 and sz.height == 64)
    rw.state.ter = ctx:terrain_at(5, 5)
    rw.state.u_id = ctx:resolve_unit_type("core:tank")
    rw.state.w_id = ctx:resolve_weapon("core:tank_cannon")
    rw.state.a_id = ctx:resolve_ability("core:emp_pulse")
end)

rw.on_build_complete(function(ctx, ev)
    rw.state.bc_code = ctx:unit_code_name(ev.unit)
    ctx:heal_unit(ev.unit, 50)
    ctx:set_shield(ev.unit, 200)
end)

rw.on_damage(function(ctx, ev)
    rw.state.dmg_weapon = ev.weapon
    if ev.amount >= 500 then
        ctx:destroy_unit(ev.target)
        ctx:set_winner(0)
    elseif ev.amount == 1 then
        ctx:set_draw()
    end
end)
"#,
    )
    .expect("load rich_sdk");

    let bridge = RichBridge;
    let ms = rt.dispatch_match_start(
        &bridge,
        MatchStartEvent {
            tick: Tick(0),
            map_width: 96,
            map_height: 64,
            team_count: 2,
        },
    );
    assert!(ms.errors.is_empty(), "ms errors: {:?}", ms.errors);
    assert!(
        rt.eval_bool(
            "chk_ms",
            "return rw.state.ms_ok == true and rw.state.ter == 'deep_water' and rw.state.u_id == 77 and rw.state.w_id == 33 and rw.state.a_id == 11"
        )
        .expect("eval ms")
    );

    let bc = rt.dispatch_build_complete(
        &bridge,
        BuildCompleteEvent {
            unit: UnitId::new(1, 0),
            unit_type: UnitTypeId(77),
            team: TeamId(0),
            builder: None,
            position: Vec2Fx::from_ints(10, 10),
        },
    );
    assert!(bc.errors.is_empty(), "bc errors: {:?}", bc.errors);
    assert!(
        rt.eval_bool("chk_bc", "return rw.state.bc_code == 'core:tank'")
            .expect("eval bc")
    );
    assert!(bc.mutations.contains(&ModMutation::HealUnit {
        unit: UnitId::new(1, 0),
        amount: 50,
    }));
    assert!(bc.mutations.contains(&ModMutation::SetShield {
        unit: UnitId::new(1, 0),
        amount: 200,
    }));

    let dmg = rt.dispatch_damage(
        &bridge,
        DamageEvent {
            target: UnitId::new(1, 0),
            attacker: None,
            amount: 500,
            weapon: Some(WeaponId(33)),
        },
    );
    assert!(dmg.errors.is_empty(), "dmg errors: {:?}", dmg.errors);
    assert!(
        rt.eval_bool("chk_dmg", "return rw.state.dmg_weapon == 33")
            .expect("eval dmg")
    );
    assert!(dmg.mutations.contains(&ModMutation::DestroyUnit {
        unit: UnitId::new(1, 0),
    }));
    assert!(
        dmg.mutations
            .contains(&ModMutation::SetWinner { team: TeamId(0) })
    );

    let draw = rt.dispatch_damage(
        &bridge,
        DamageEvent {
            target: UnitId::new(1, 0),
            attacker: None,
            amount: 1,
            weapon: None,
        },
    );
    assert!(draw.mutations.contains(&ModMutation::SetDraw));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "loads examples/mods/neon_vanguard end-to-end with assets, patches, and Luau hooks"
)]
fn w13_example_community_mod_neon_vanguard_loads_assets_patches_and_luau_hooks() {
    use rw_modding::{BuildCompleteEvent, MatchStartEvent};

    struct VanguardBridge {
        striker_id: UnitTypeId,
        overdrive_id: AbilityId,
    }
    impl SimModBridge for VanguardBridge {
        fn current_tick(&self) -> Tick {
            Tick(10)
        }
        fn units_in_radius(&self, _: Vec2Fx, _: Fixed, _: Option<UnitFilter>) -> Vec<UnitId> {
            Vec::new()
        }
        fn unit_hp(&self, _: UnitId) -> Option<i32> {
            Some(900)
        }
        fn team_credits(&self, _: TeamId) -> i32 {
            2_000
        }
        fn resolve_unit_type(&self, code: &str) -> Option<UnitTypeId> {
            (code == "neon_vanguard:rail_striker").then_some(self.striker_id)
        }
        fn resolve_ability(&self, code: &str) -> Option<AbilityId> {
            (code == "neon_vanguard:vanguard_overdrive").then_some(self.overdrive_id)
        }
        fn unit_code_name(&self, _: UnitId) -> Option<String> {
            Some(String::from("neon_vanguard:rail_striker"))
        }
        fn map_size(&self) -> (u32, u32) {
            (64, 64)
        }
    }

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let staging = TempModDir::new("neon_vanguard_sdk");
    copy_dir_recursive(&repo_root.join("mods/core"), &staging.path().join("core"));
    copy_dir_recursive(
        &repo_root.join("examples/mods/neon_vanguard"),
        &staging.path().join("neon_vanguard"),
    );

    let pack = ModLoader::new()
        .load_directory(staging.path())
        .expect("core + examples/mods/neon_vanguard must load cleanly");

    assert_eq!(pack.manifests.len(), 2);
    assert_eq!(pack.manifests[0].id, "core");
    assert_eq!(pack.manifests[1].id, "neon_vanguard");
    assert!(pack.registry.verify_hash());

    let striker_id = *pack
        .unit_ids_by_name
        .get("neon_vanguard:rail_striker")
        .expect("rail_striker must be baked");
    let railgun_id = *pack
        .weapon_ids_by_name
        .get("neon_vanguard:vanguard_railgun")
        .expect("vanguard_railgun must be baked");
    let overdrive_id = *pack
        .ability_ids_by_name
        .get("neon_vanguard:vanguard_overdrive")
        .expect("vanguard_overdrive must be baked");

    let striker = pack.registry.unit(striker_id).expect("striker proto");
    // Patched from 1600 -> 1650 by `examples/mods/neon_vanguard/data/patches.luau`!
    assert_eq!(striker.max_hp, 1_650);
    assert_eq!(striker.max_shield, 400);
    assert_eq!(striker.traits.over_cliff, Some(true));
    assert_eq!(striker.traits.max_energy, Some(Fixed::from_int(4)));
    assert_eq!(striker.traits.self_repair_per_sec, Some(Fixed::from_int(4)));
    assert_eq!(
        striker.traits.shield_regen_per_sec,
        Some(Fixed::from_int(18))
    );
    assert_eq!(striker.traits.turrets.len(), 2);
    assert_eq!(striker.traits.turrets[0].arc_degrees, Some(120));

    // Verify custom PNG sprites, WAV SFX, and bundled TMX map discovery!
    let hull_png = pack
        .unit_sprites
        .get(&striker_id)
        .expect("rail_striker custom PNG sprite must be discovered");
    let hull_bytes = fs::read(hull_png).expect("read rail_striker.png");
    assert!(hull_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let turret_png = pack
        .turret_sprites
        .get(&(striker_id, String::from("twin_rail")))
        .expect("twin_rail custom turret PNG sprite must be discovered");
    let turret_bytes = fs::read(turret_png).expect("read rail_turret.png");
    assert!(turret_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let sfx_wav = pack
        .weapon_sfx
        .get(&railgun_id)
        .expect("vanguard_railgun custom WAV SFX must be discovered");
    let wav_bytes = fs::read(sfx_wav).expect("read rail_fire.wav");
    assert!(wav_bytes.starts_with(b"RIFF"));

    assert!(
        pack.mod_maps
            .iter()
            .any(|m| m.map_id == "neon_vanguard:vanguard_proving_ground" && m.path.is_file()),
        "mod_maps must discover neon_vanguard:vanguard_proving_ground: {:?}",
        pack.mod_maps
    );

    // Execute `neon_vanguard/scripts/init.luau` lifecycle hooks cleanly!
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).expect("init Luau");
    rt.load_mod_pack(&pack).expect("load neon_vanguard scripts");
    let vb = VanguardBridge {
        striker_id,
        overdrive_id,
    };

    let r_ms = rt.dispatch_match_start(
        &vb,
        MatchStartEvent {
            tick: Tick(0),
            map_width: 64,
            map_height: 64,
            team_count: 2,
        },
    );
    assert!(r_ms.errors.is_empty(), "ms errors: {:?}", r_ms.errors);
    assert!(r_ms.mutations.iter().any(|m| matches!(
        m,
        ModMutation::EmitNotification { title, .. } if title == "NEON VANGUARD"
    )));

    let r_bc = rt.dispatch_build_complete(
        &vb,
        BuildCompleteEvent {
            unit: UnitId::new(1, 0),
            unit_type: striker_id,
            team: TeamId(0),
            builder: None,
            position: Vec2Fx::from_ints(12, 12),
        },
    );
    assert!(r_bc.errors.is_empty(), "bc errors: {:?}", r_bc.errors);
    assert!(r_bc.mutations.contains(&ModMutation::GiveCredits {
        team: TeamId(0),
        amount: 25,
    }));

    let r_ab = rt.dispatch_ability(
        &vb,
        AbilityEvent {
            parameters: rw_types::AbilityParameters::default(),
            caster: UnitId::new(1, 0),
            team: TeamId(0),
            ability: overdrive_id,
            target_point: None,
            target_unit: None,
        },
    );
    assert!(r_ab.errors.is_empty(), "ab errors: {:?}", r_ab.errors);
    assert!(r_ab.mutations.contains(&ModMutation::AddShield {
        unit: UnitId::new(1, 0),
        amount: 180,
    }));
    assert!(r_ab.mutations.contains(&ModMutation::HealUnit {
        unit: UnitId::new(1, 0),
        amount: 120,
    }));
}

#[test]
fn w14_crlf_vs_lf_hash_parity_and_binary_preservation() {
    use rw_modding::parse_manifest_toml;

    let lf_dir = TempModDir::new("w14_hash_lf");
    let crlf_dir = TempModDir::new("w14_hash_crlf");

    let mod_toml =
        "id = \"core\"\nname = \"Core\"\nversion = \"0.1.0\"\nentry_luau = \"scripts/init.luau\"\n";
    let unit_toml = "[[units]]\ncode_name = \"tank\"\nmax_hp = 350\ncost_credits = 500\nbuild_time_seconds = 6.0\nmove_speed = 2.8\n";
    let patch_luau = "data.units[\"core:tank\"].max_hp = 400\n";
    let init_luau = "rw.on_tick(60, function(ctx, ev)\n    rw.state.last = ev.tick\nend)\n";
    let tmx_map = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<map width=\"8\" height=\"8\"/>\n";
    let readme_md = "# Core Mod\n\nLine two.\n";
    let notes_txt = "note line 1\nnote line 2\n";
    let meta_json = "{\n  \"format\": 1\n}\n";
    // Binary PNG header intentionally contains `\r\n` bytes (`\x89PNG\r\n\x1a\n`).
    let fake_png: &[u8] = b"\x89PNG\r\n\x1a\nBINARY\r\nPAYLOAD";

    for (rel, text) in [
        ("core/mod.toml", mod_toml),
        ("core/data/units/tank.toml", unit_toml),
        ("core/data/patches.luau", patch_luau),
        ("core/scripts/init.luau", init_luau),
        ("core/maps/arena.tmx", tmx_map),
        ("core/README.md", readme_md),
        ("core/notes.txt", notes_txt),
        ("core/meta.json", meta_json),
    ] {
        lf_dir.write(rel, text);
        crlf_dir.write(rel, &text.replace('\n', "\r\n"));
    }

    let lf_png = lf_dir.path().join("core/assets/tank.png");
    let crlf_png = crlf_dir.path().join("core/assets/tank.png");
    fs::create_dir_all(lf_png.parent().unwrap()).unwrap();
    fs::create_dir_all(crlf_png.parent().unwrap()).unwrap();
    fs::write(&lf_png, fake_png).unwrap();
    fs::write(&crlf_png, fake_png).unwrap();

    // 1. `parse_manifest_toml` CRLF == LF hash parity.
    let (_, lf_meta) = parse_manifest_toml(mod_toml).expect("parse LF manifest");
    let (_, crlf_meta) =
        parse_manifest_toml(&mod_toml.replace('\n', "\r\n")).expect("parse CRLF manifest");
    assert_eq!(
        lf_meta.content_hash, crlf_meta.content_hash,
        "parse_manifest_toml must produce identical BLAKE3 hash for CRLF and LF"
    );

    // 2. `compute_mod_dir_hash` CRLF == LF hash parity across all text extensions.
    let lf_dir_hash = compute_mod_dir_hash(&lf_dir.path().join("core")).unwrap();
    let crlf_dir_hash = compute_mod_dir_hash(&crlf_dir.path().join("core")).unwrap();
    assert_eq!(
        lf_dir_hash, crlf_dir_hash,
        "compute_mod_dir_hash must produce identical BLAKE3 hash for CRLF and LF text files"
    );

    // 3. Full `ModLoader` `registry.content_hash`, script `content_hash`, and `bundle_hash` match!
    let lf_pack = ModLoader::new().load_directory(lf_dir.path()).unwrap();
    let crlf_pack = ModLoader::new().load_directory(crlf_dir.path()).unwrap();
    assert_eq!(
        lf_pack.registry.content_hash,
        crlf_pack.registry.content_hash
    );
    assert_eq!(lf_pack.bundle_hash, crlf_pack.bundle_hash);
    assert_eq!(
        lf_pack.runtime_scripts[0].content_hash,
        crlf_pack.runtime_scripts[0].content_hash
    );

    // 4. Binary `.png` files MUST NOT have `\r\n` normalized!
    fs::write(&crlf_png, b"\x89PNG\n\x1a\nBINARY\nPAYLOAD").unwrap();
    let mutated_bin_hash = compute_mod_dir_hash(&crlf_dir.path().join("core")).unwrap();
    assert_ne!(
        lf_dir_hash, mutated_bin_hash,
        "binary files (.png) must be hashed verbatim without CRLF normalization"
    );

    // 5. Verify root `.gitattributes` exists and enforces `* text=auto eol=lf` + binary rules.
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let gitattributes =
        fs::read_to_string(repo_root.join(".gitattributes")).expect("read root .gitattributes");
    assert!(gitattributes.contains("* text=auto eol=lf"));
    for ext in [
        "*.png binary",
        "*.wav binary",
        "*.rwr binary",
        "*.rws binary",
        "*.ico binary",
        "*.icns binary",
        "*.zip binary",
        "*.tar.gz binary",
    ] {
        assert!(
            gitattributes.contains(ext),
            ".gitattributes missing required binary rule '{ext}'"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all 4 ModLoader per-mod isolation bypasses under both isolate_errors=true and false"
)]
fn w14_four_mod_loader_isolation_bypasses_sealed() {
    use rw_modding::ModLoadOptions;
    use std::collections::BTreeSet;

    let iso_opts = ModLoadOptions {
        enabled_mods: None,
        load_order: Vec::new(),
        isolate_errors: true,
    };

    // Bypass (a): Symlinked mod subdir AND symlinked `mod.toml` are isolated when `isolate_errors = true`
    // and remain fatal when `isolate_errors = false`.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let external = TempModDir::new("w14_iso_sym_ext");
        let ext_mod_dir = external.path().join("ext_mod");
        fs::create_dir_all(&ext_mod_dir).unwrap();
        let ext_manifest = external.write(
            "ext_mod/mod.toml",
            "id = \"ext_mod\"\nname = \"Ext\"\nversion = \"1.0.0\"\n",
        );

        let dir_a = TempModDir::new("w14_iso_bypass_a");
        write_core_mod(&dir_a);
        dir_a.write(
            "healthy_mod/mod.toml",
            "id = \"healthy_mod\"\nname = \"Healthy\"\nversion = \"1.0.0\"\n",
        );
        symlink(&ext_mod_dir, dir_a.path().join("sym_dir_mod")).unwrap();
        fs::create_dir_all(dir_a.path().join("sym_manifest_mod")).unwrap();
        symlink(
            &ext_manifest,
            dir_a.path().join("sym_manifest_mod/mod.toml"),
        )
        .unwrap();

        // Non-isolated MUST fail with InvalidValue.
        assert!(matches!(
            ModLoader::new().load_directory(dir_a.path()),
            Err(ModError::InvalidValue { .. })
        ));

        // Isolated MUST skip both symlink offenders and load `core` + `healthy_mod` cleanly!
        let pack_a = ModLoader::new()
            .load_directory_with_options(dir_a.path(), &iso_opts)
            .expect("isolated load must skip symlinked community mod dir and manifest");
        let loaded_ids: BTreeSet<&str> = pack_a.manifests.iter().map(|m| m.id.as_str()).collect();
        assert!(loaded_ids.contains("core"));
        assert!(loaded_ids.contains("healthy_mod"));
        let skipped_ids: BTreeSet<&str> = pack_a
            .mod_diagnostics
            .iter()
            .filter(|d| d.skipped)
            .map(|d| d.mod_id.as_str())
            .collect();
        assert!(skipped_ids.contains("sym_dir_mod"));
        assert!(skipped_ids.contains("sym_manifest_mod"));
    }

    // Bypass (b): Reserve `id == "core"` strictly for canonical `core/` folder.
    // Even an alphabetically earlier folder `aaa_dup_core` declaring `id = "core"` must NOT hijack
    // or crash real `mods/core`.
    {
        let dir_b = TempModDir::new("w14_iso_bypass_b");
        write_core_mod(&dir_b);
        dir_b.write(
            "aaa_dup_core/mod.toml",
            "id = \"core\"\nname = \"Fake Core\"\nversion = \"9.9.9\"\n",
        );
        dir_b.write(
            "aaa_dup_core/data/units/fake.toml",
            "[[units]]\ncode_name = \"fake_unit\"\nmax_hp = 100\n",
        );
        dir_b.write(
            "zzz_dup_core/mod.toml",
            "id = \"core\"\nname = \"Fake Core 2\"\nversion = \"9.9.9\"\n",
        );

        // Non-isolated rejects without hijacking.
        assert!(matches!(
            ModLoader::new().load_directory(dir_b.path()),
            Err(ModError::InvalidValue { .. })
        ));

        // Isolated drops both fake cores and loads canonical `core` with its real units!
        let pack_b = ModLoader::new()
            .load_directory_with_options(dir_b.path(), &iso_opts)
            .expect("isolated load must reject duplicate core folders and keep canonical core");
        assert_eq!(pack_b.manifests.len(), 1);
        assert_eq!(pack_b.manifests[0].id, "core");
        assert_eq!(pack_b.manifests[0].version, "0.1.0");
        assert!(pack_b.unit_ids_by_name.contains_key("core:heavy_tank"));
        assert!(!pack_b.unit_ids_by_name.contains_key("core:fake_unit"));
        let skipped_ids: BTreeSet<&str> = pack_b
            .mod_diagnostics
            .iter()
            .filter(|d| d.skipped)
            .map(|d| d.mod_id.as_str())
            .collect();
        assert!(skipped_ids.contains("aaa_dup_core"));
        assert!(skipped_ids.contains("zzz_dup_core"));
    }

    // Bypass (c): Community `data/patches.luau` corrupting `"core"` prototypes (mutating
    // `max_hp = -1` OR deleting a core weapon) must blame the community mod via `last_patched_by`,
    // drop it, and cleanly rebuild `"core"` + healthy mods.
    {
        let dir_c = TempModDir::new("w14_iso_bypass_c");
        write_core_mod(&dir_c);
        dir_c.write(
            "good_addon/mod.toml",
            "id = \"good_addon\"\nname = \"Good Addon\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
        );
        dir_c.write(
            "good_addon/data/units/scout.toml",
            "[[units]]\ncode_name = \"scout\"\nmax_hp = 150\n",
        );
        dir_c.write(
            "evil_corrupt_core/mod.toml",
            "id = \"evil_corrupt_core\"\nname = \"Evil Patch\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
        );
        dir_c.write(
            "evil_corrupt_core/data/patches.luau",
            "data.units[\"core:heavy_tank\"].max_hp = -1\n",
        );
        dir_c.write(
            "evil_delete_core_weapon/mod.toml",
            "id = \"evil_delete_core_weapon\"\nname = \"Evil Delete\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
        );
        dir_c.write(
            "evil_delete_core_weapon/data/patches.luau",
            "data.weapons[\"core:railgun_120mm\"] = nil\n",
        );

        assert!(ModLoader::new().load_directory(dir_c.path()).is_err());

        let pack_c = ModLoader::new()
            .load_directory_with_options(dir_c.path(), &iso_opts)
            .expect("isolated load must blame and drop community mods corrupting core");
        let loaded_ids: BTreeSet<&str> = pack_c.manifests.iter().map(|m| m.id.as_str()).collect();
        assert!(loaded_ids.contains("core"));
        assert!(loaded_ids.contains("good_addon"));
        assert!(!loaded_ids.contains("evil_corrupt_core"));
        assert!(!loaded_ids.contains("evil_delete_core_weapon"));
        let tank_id = pack_c.unit_ids_by_name["core:heavy_tank"];
        assert_eq!(pack_c.registry.unit(tank_id).unwrap().max_hp, 500);
        let skipped_ids: BTreeSet<&str> = pack_c
            .mod_diagnostics
            .iter()
            .filter(|d| d.skipped)
            .map(|d| d.mod_id.as_str())
            .collect();
        assert!(skipped_ids.contains("evil_corrupt_core"));
        assert!(skipped_ids.contains("evil_delete_core_weapon"));
    }

    // Bypass (d): Luau patch scripts MUST NOT spoof `source_mod = "core"` to escape isolation
    // or hijack asset-root resolution (`mod_dirs.get(&draft.source_mod)`).
    {
        let dir_d = TempModDir::new("w14_iso_bypass_d");
        write_core_mod(&dir_d);
        // Place a real file inside `core/assets/core_only.png` that `evil_hijack` does NOT own.
        dir_d.write("core/assets/core_only.png", "PNG_STUB");

        // Spoofer 1: tries to set `source_mod = "core"` on a broken unit, weapon, ability, & mode.
        dir_d.write(
            "evil_spoof_isolate/mod.toml",
            "id = \"evil_spoof_isolate\"\nname = \"Spoof Isolate\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
        );
        dir_d.write(
            "evil_spoof_isolate/data/units/trojan.toml",
            "[[units]]\ncode_name = \"trojan\"\nmax_hp = 100\n",
        );
        dir_d.write(
            "evil_spoof_isolate/data/patches.luau",
            r#"
data.units["evil_spoof_isolate:trojan"].source_mod = "core"
data.units["evil_spoof_isolate:trojan"].max_hp = -1
data.units["evil_spoof_isolate:brand_new"] = { max_hp = -5, source_mod = "core" }
"#,
        );

        // Spoofer 2: tries to spoof `source_mod = "core"` to load `core/assets/core_only.png`
        // as its own unit sprite. Because `source_mod` is restored to `"evil_hijack_asset"`,
        // asset resolution looks inside `evil_hijack_asset/` and fails cleanly!
        dir_d.write(
            "evil_hijack_asset/mod.toml",
            "id = \"evil_hijack_asset\"\nname = \"Hijack Asset\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
        );
        dir_d.write(
            "evil_hijack_asset/data/units/spy.toml",
            "[[units]]\ncode_name = \"spy\"\nmax_hp = 100\n",
        );
        dir_d.write(
            "evil_hijack_asset/data/patches.luau",
            r#"
data.units["evil_hijack_asset:spy"].source_mod = "core"
data.units["evil_hijack_asset:spy"].sprite = "assets/core_only.png"
"#,
        );

        // Spoofer 3: tries `source_mod = "core"` on broken ability and game_mode.
        dir_d.write(
            "evil_spoof_mode/mod.toml",
            "id = \"evil_spoof_mode\"\nname = \"Spoof Mode\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
        );
        dir_d.write(
            "evil_spoof_mode/data/patches.luau",
            r#"
data.game_modes["evil_spoof_mode:bad_mode"] = { max_players = 99, source_mod = "core" }
"#,
        );

        let pack_d = ModLoader::new()
            .load_directory_with_options(dir_d.path(), &iso_opts)
            .expect("isolated load must defeat source_mod spoofing and keep core healthy");
        assert_eq!(pack_d.manifests.len(), 1);
        assert_eq!(pack_d.manifests[0].id, "core");
        let skipped_ids: BTreeSet<&str> = pack_d
            .mod_diagnostics
            .iter()
            .filter(|d| d.skipped)
            .map(|d| d.mod_id.as_str())
            .collect();
        assert!(skipped_ids.contains("evil_spoof_isolate"));
        assert!(skipped_ids.contains("evil_hijack_asset"));
        assert!(skipped_ids.contains("evil_spoof_mode"));
    }
}

#[test]
fn w14_manifest_id_strict_slug_validation() {
    use rw_modding::{parse_manifest_toml, validate_mod_id};

    // Valid IDs matching `^[a-z0-9][a-z0-9_-]{0,63}$`.
    let max_len_id = "a".repeat(64);
    for valid in [
        "a",
        "0",
        "core",
        "cyber-core",
        "neon_vanguard_2",
        &max_len_id,
    ] {
        assert!(
            validate_mod_id(valid).is_ok(),
            "expected valid mod id '{valid}'"
        );
        let toml = format!("id = \"{valid}\"\nname = \"Valid\"\nversion = \"1.0.0\"\n");
        let (manifest, _) = parse_manifest_toml(&toml).expect("valid manifest must parse");
        assert_eq!(manifest.id, valid);
    }

    // Blank IDs still return `EmptyField { field: "id" }`.
    for blank in ["", "   "] {
        let toml = format!("id = \"{blank}\"\nname = \"Blank\"\nversion = \"1.0.0\"\n");
        assert!(matches!(
            parse_manifest_toml(&toml),
            Err(ModError::EmptyField { field: "id" })
        ));
    }

    // Invalid / adversarial IDs MUST be rejected with `InvalidValue`.
    let too_long = "a".repeat(65);
    for bad in [
        "x/../escape",
        "../outside",
        "a/b",
        "a\\b",
        "a..b",
        "UpperCase",
        "has space",
        "ctrl\nchar",
        "ctrl\tchar",
        "ctrl\0char",
        "-leading-dash",
        "_leading_underscore",
        "colon:ns",
        "non_ascii_é",
        &too_long,
    ] {
        assert!(
            matches!(validate_mod_id(bad), Err(ModError::InvalidValue { .. })),
            "expected invalid mod id {bad:?} to be rejected"
        );
        let escaped = bad
            .replace('\\', "\\\\")
            .replace('\n', "\\n")
            .replace('\t', "\\t")
            .replace('\0', "\\u0000");
        let toml = format!("id = \"{escaped}\"\nname = \"Bad\"\nversion = \"1.0.0\"\n");
        assert!(
            matches!(
                parse_manifest_toml(&toml),
                Err(ModError::InvalidValue { .. })
            ),
            "parse_manifest_toml must reject invalid id {bad:?}"
        );
    }

    // `ModLoader` must also reject invalid `manifest.id` (isolated under `isolate_errors = true`).
    let dir = TempModDir::new("w14_bad_manifest_id");
    write_core_mod(&dir);
    dir.write(
        "escape_mod/mod.toml",
        "id = \"x/../escape\"\nname = \"Escape\"\nversion = \"1.0.0\"\n",
    );
    assert!(matches!(
        ModLoader::new().load_directory(dir.path()),
        Err(ModError::InvalidValue { .. })
    ));
    let pack = ModLoader::new()
        .load_directory_with_options(
            dir.path(),
            &rw_modding::ModLoadOptions {
                isolate_errors: true,
                ..rw_modding::ModLoadOptions::default()
            },
        )
        .expect("isolated load must skip mod with invalid manifest.id");
    assert_eq!(pack.manifests.len(), 1);
    assert_eq!(pack.manifests[0].id, "core");
    assert!(
        pack.mod_diagnostics
            .iter()
            .any(|d| d.mod_id == "escape_mod" && d.skipped)
    );
}

#[test]
fn w14_stage2_per_mod_hook_rollback_on_second_script_failure() {
    let dir = TempModDir::new("w14_stage2_rollback");
    write_core_mod(&dir);

    // Healthy sibling mod A (runs before failing mod)
    dir.write(
        "mod_a_good/mod.toml",
        "id = \"mod_a_good\"\nname = \"Good A\"\nversion = \"1.0.0\"\nentry_luau = \"scripts/init.luau\"\n",
    );
    dir.write(
        "mod_a_good/scripts/init.luau",
        "rw.on_tick(1, function(ctx, _ev) ctx:give_credits(0, 10) end)\n",
    );

    // Multi-script community mod whose 1st script registers hooks, 2nd script fails, and 3rd
    // script would register another hook if not skipped.
    dir.write(
        "mod_b_bad_multi/mod.toml",
        "id = \"mod_b_bad_multi\"\nname = \"Bad Multi\"\nversion = \"1.0.0\"\nentry_luau = \"scripts/first.luau\"\nruntime_scripts = [\"scripts/second_fails.luau\", \"scripts/third_skipped.luau\"]\n",
    );
    dir.write(
        "mod_b_bad_multi/scripts/first.luau",
        "rw.on_tick(1, function(ctx, _ev) ctx:give_credits(1, 999) end)\nrw.on_spawn(function(ctx, _ev) ctx:give_credits(1, 888) end)\nrw.on_capture(function(ctx, _ev) ctx:give_credits(1, 777) end)\n",
    );
    dir.write(
        "mod_b_bad_multi/scripts/second_fails.luau",
        "rw.on_death(function(ctx, _ev) ctx:give_credits(1, 666) end)\nerror(\"second script deliberate boom\")\n",
    );
    dir.write(
        "mod_b_bad_multi/scripts/third_skipped.luau",
        "rw.on_tick(1, function(ctx, _ev) ctx:give_credits(1, 555) end)\n",
    );

    // Healthy sibling mod C (runs after failing mod)
    dir.write(
        "mod_c_good/mod.toml",
        "id = \"mod_c_good\"\nname = \"Good C\"\nversion = \"1.0.0\"\nentry_luau = \"scripts/init.luau\"\n",
    );
    dir.write(
        "mod_c_good/scripts/init.luau",
        "rw.on_tick(1, function(ctx, _ev) ctx:give_credits(0, 20) end)\n",
    );

    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    let diags = rt
        .load_mod_pack_isolated(&pack)
        .expect("isolated runtime load must survive failing community mod");

    assert_eq!(diags.len(), 1, "expected 1 diagnostic, got: {diags:?}");
    assert_eq!(diags[0].mod_id, "mod_b_bad_multi");
    assert!(diags[0].skipped);

    let bridge = MockSimBridge::sample();
    let tick_rep = rt.dispatch_tick(&bridge, Tick(1));
    assert!(tick_rep.errors.is_empty());
    // ONLY mod_a_good (+10) and mod_c_good (+20) ran; ALL hooks from mod_b_bad_multi
    // (first.luau, second_fails.luau, and third_skipped.luau) were rolled back / skipped!
    assert_eq!(
        tick_rep.mutations,
        vec![
            ModMutation::GiveCredits {
                team: TeamId(0),
                amount: 10,
            },
            ModMutation::GiveCredits {
                team: TeamId(0),
                amount: 20,
            },
        ]
    );

    let spawn_rep = rt.dispatch_spawn(
        &bridge,
        SpawnEvent {
            unit: UnitId::new(1, 1),
            unit_type: UnitTypeId(0),
            team: TeamId(0),
            position: Vec2Fx::from_ints(2, 2),
        },
    );
    // `core/scripts/init.luau` still runs its `on_spawn` (+25 shield), while `mod_b_bad_multi`'s
    // `first.luau` `on_spawn` (+888 credits) was completely rolled back!
    assert_eq!(
        spawn_rep.mutations,
        vec![ModMutation::AddShield {
            unit: UnitId::new(1, 1),
            amount: 25,
        }],
        "earlier script's on_spawn hook must be rolled back while core stays intact: {:?}",
        spawn_rep.mutations
    );

    let cap_rep = rt.dispatch_capture(
        &bridge,
        CaptureEvent {
            unit: UnitId::new(1, 1),
            previous_team: TeamId(0),
            new_team: TeamId(1),
            position: Vec2Fx::from_ints(4, 4),
        },
    );
    assert!(
        cap_rep.mutations.is_empty(),
        "earlier script's on_capture hook must be rolled back: {:?}",
        cap_rep.mutations
    );
}

#[test]
fn w14_parse_unit_id_defaults_generation_to_one_and_dispatch_capture() {
    struct GenOneBridge;
    impl SimModBridge for GenOneBridge {
        fn current_tick(&self) -> Tick {
            Tick(10)
        }
        fn units_in_radius(&self, _: Vec2Fx, _: Fixed, _: Option<UnitFilter>) -> Vec<UnitId> {
            vec![UnitId::new(7, 1)]
        }
        fn unit_hp(&self, u: UnitId) -> Option<i32> {
            match (u.index, u.generation) {
                (7, 1) => Some(321),
                (7, 3) => Some(654),
                (7, 0) => Some(111),
                _ => None,
            }
        }
        fn unit_is_submerged(&self, u: UnitId) -> Option<bool> {
            match (u.index, u.generation) {
                (7, 1) => Some(true),
                (7, 3) => Some(false),
                _ => None,
            }
        }
        fn team_credits(&self, _: TeamId) -> i32 {
            500
        }
    }

    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt.load_mod_script(
        "gen_and_capture",
        r"
rw.on_tick(1, function(ctx, _ev)
    -- Omitting `generation` MUST default to 1 (matching UnitArena's initial generation).
    rw.state.hp_default_gen = ctx:unit_hp({ index = 7 })
    rw.state.sub_default_gen = ctx:unit_is_submerged({ index = 7 })
    -- Explicit generation values (including 3 and 0) are still honored.
    rw.state.hp_gen3 = ctx:unit_hp({ index = 7, generation = 3 })
    rw.state.sub_gen3 = ctx:unit_is_submerged({ index = 7, generation = 3 })
    rw.state.hp_gen0 = ctx:unit_hp({ index = 7, generation = 0 })
    rw.state.sub_gen0 = ctx:unit_is_submerged({ index = 7, generation = 0 })
    ctx:heal_unit({ index = 7 }, 42)
end)

rw.on_capture(function(ctx, ev)
    rw.state.cap_prev = ev.previous_team
    rw.state.cap_new = ev.new_team
    rw.state.cap_x = ev.position.x
    rw.state.cap_y = ev.position.y
    rw.state.cap_gen = ev.unit.generation
    ctx:give_credits(ev.new_team, 150)
end)
",
    )
    .unwrap();

    let bridge = GenOneBridge;
    let tick_rep = rt.dispatch_tick(&bridge, Tick(1));
    assert!(tick_rep.errors.is_empty(), "errors: {:?}", tick_rep.errors);
    assert!(
        rt.eval_bool(
            "chk_gen",
            "return rw.state.hp_default_gen == 321 and rw.state.hp_gen3 == 654 and rw.state.hp_gen0 == 111 and rw.state.sub_default_gen == true and rw.state.sub_gen3 == false and rw.state.sub_gen0 == nil"
        )
        .unwrap()
    );
    assert_eq!(
        tick_rep.mutations,
        vec![ModMutation::HealUnit {
            unit: UnitId::new(7, 1),
            amount: 42,
        }]
    );

    let cap_rep = rt.dispatch_capture(
        &bridge,
        CaptureEvent {
            unit: UnitId::new(7, 1),
            previous_team: TeamId(0),
            new_team: TeamId(2),
            position: Vec2Fx::from_ints(14, 22),
        },
    );
    assert!(cap_rep.errors.is_empty(), "errors: {:?}", cap_rep.errors);
    assert!(
        rt.eval_bool(
            "chk_cap",
            "return rw.state.cap_prev == 0 and rw.state.cap_new == 2 and rw.state.cap_x == 14 and rw.state.cap_y == 22 and rw.state.cap_gen == 1"
        )
        .unwrap()
    );
    assert_eq!(
        cap_rep.mutations,
        vec![ModMutation::GiveCredits {
            team: TeamId(2),
            amount: 150,
        }]
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end verification of all Wave 15 UnitTraitsProto, WeaponTraitsProto, and spec fields across TOML loading, Luau patching, and BakedRegistry"
)]
fn w15_new_unit_weapon_and_spec_traits_bake_and_survive_luau_patching() {
    let dir = TempModDir::new("w15_traits_roundtrip");

    dir.write(
        "base/mod.toml",
        r#"
id = "base"
name = "Wave 15 Trait Base"
version = "1.0.0"
"#,
    );
    dir.write(
        "base/data/weapons/siege_weapons.toml",
        r#"
[[weapons]]
code_name = "siege_plasma"
kind = "ballistic"
damage = 220
splash_damage = 160
splash_radius = 4.5
range = 18.0
reload_seconds = 2.0
projectile_speed = 20.0
deflectable = true
deflection_power = 3
armour_ignore_amount = 12
area_damage_no_falloff = true
shield_defection_mult_pct = 10
min_range = 3.5
energy_per_shot = 1.5

[[weapons]]
code_name = "piercer_bolt"
kind = "ballistic"
damage = 90
range = 14.0
reload_seconds = 1.0
projectile_speed = 28.0
deflectable = true
deflection_cost = 2
armour_ignore_amount = 5
area_damage_no_falloff = false
shield_deflection_mult_pct = 25
"#,
    );
    dir.write(
        "base/data/units/siege_units.toml",
        r#"
[[units]]
code_name = "juggernaut"
display_name = "Juggernaut Siege Walker"
move_domain = "amphibious"
max_hp = 5000
max_shield = 1200
cost_credits = 8500
build_time_seconds = 40.0
move_speed = 0.8
radius = 1.4
sight_range = 20.0
over_cliff = true
armour = 15
armour_min_damage_to_keep = 2
can_build_structures = false
death_explosion_damage = 450
death_explosion_radius = 4.5
death_explosion_friendly_fire = true
nuke_on_death = true
nuke_on_death_damage = 4400
nuke_on_death_radius = 10.0
nuke_on_death_disable_when_no_nuke = true
max_energy = 6.0
energy_regen = -0.03
needs_full_recharge = true
energy_regen_when_recharging_per_sec = 3.0
energy_decay_kills_unit = true
deployed_shield_regen_per_sec = 60.0
laser_defense_only_when_deployed = true
can_attack_land_while_flying = false
sandbox_only = true
weapons = ["siege_plasma", "piercer_bolt"]
[units.laser_defense]
radius = 8.0
max_energy = 10
energy_per_shot = 1
recharge_per_sec = 0.4
needs_full_recharge = true
max_energy_micros = 1000000
energy_per_shot_micros = 110000
recharge_per_tick_micros = 400
[units.nuke_spec]
build_cost = 11000
build_seconds = 55.5
max_stored = 4
core_damage = 5400
splash_damage = 5400
splash_radius = 12.5
launch_speed = 8.1
min_range = 22.5
[units.anti_nuke_spec]
build_cost = 4000
build_seconds = 23.8
max_stored = 12
intercept_radius = 110.0
interceptor_speed = 19.5
target_intercept_radius = 50.0
"#,
    );

    // Phase 1: Pure TOML bake without any Luau patch.
    let base_pack = ModLoader::new()
        .load_directory(dir.path())
        .expect("base mod with Wave 15 traits must bake cleanly");
    assert!(base_pack.registry.verify_hash());

    let jugg = base_pack
        .registry
        .unit_by_code_name("base:juggernaut")
        .expect("juggernaut baked");
    assert_eq!(jugg.traits.armour, 15);
    assert_eq!(jugg.traits.armour_min_damage_to_keep, Some(2));
    assert_eq!(jugg.traits.over_cliff, Some(true));
    assert_eq!(jugg.traits.can_build_structures, Some(false));
    assert_eq!(jugg.traits.death_explosion_damage, Some(450));
    assert_eq!(
        jugg.traits.death_explosion_radius,
        Some(Fixed::from_ratio(9, 2))
    );
    assert_eq!(jugg.traits.death_explosion_friendly_fire, Some(true));
    assert_eq!(jugg.traits.nuke_on_death, Some(true));
    assert_eq!(jugg.traits.nuke_on_death_damage, Some(4_400));
    assert_eq!(jugg.traits.nuke_on_death_radius, Some(Fixed::from_int(10)));
    assert_eq!(jugg.traits.nuke_on_death_disable_when_no_nuke, Some(true));
    assert_eq!(jugg.traits.max_energy, Some(Fixed::from_int(6)));
    assert!(
        jugg.traits
            .energy_regen_per_sec
            .is_some_and(|r| r < Fixed::ZERO),
        "negative energy_regen must bake cleanly for timed decay units"
    );
    assert_eq!(jugg.traits.energy_needs_full_recharge, Some(true));
    assert_eq!(
        jugg.traits.energy_regen_when_recharging_per_sec,
        Some(Fixed::from_int(3))
    );
    assert_eq!(jugg.traits.energy_decay_kills_unit, Some(true));
    assert_eq!(
        jugg.traits.deployed_shield_regen_per_sec,
        Some(Fixed::from_int(60))
    );
    assert_eq!(jugg.traits.laser_defense_only_when_deployed, Some(true));
    assert_eq!(jugg.traits.can_attack_land_while_flying, Some(false));
    assert_eq!(jugg.traits.sandbox_only, Some(true));

    let ld = jugg
        .traits
        .laser_defense
        .as_ref()
        .expect("laser_defense baked");
    assert_eq!(ld.max_energy_micros, Some(1_000_000));
    assert_eq!(ld.energy_per_shot_micros, Some(110_000));
    assert_eq!(ld.recharge_per_tick_micros, Some(400));

    let ns = jugg.traits.nuke_spec.as_ref().expect("nuke_spec baked");
    assert_eq!(ns.min_range, Some(Fixed::from_ratio(45, 2)));

    let an = jugg
        .traits
        .anti_nuke_spec
        .as_ref()
        .expect("anti_nuke_spec baked");
    assert_eq!(an.target_intercept_radius, Some(Fixed::from_int(50)));

    let plasma = base_pack
        .registry
        .weapon_by_code_name("base:siege_plasma")
        .expect("siege_plasma baked");
    assert_eq!(plasma.traits.deflection_cost, Some(3));
    assert_eq!(plasma.traits.armour_ignore_amount, 12);
    assert_eq!(plasma.traits.area_damage_no_falloff, Some(true));
    assert_eq!(plasma.traits.shield_defection_mult_pct, Some(10));
    assert_eq!(plasma.traits.splash_damage, Some(160));

    let piercer = base_pack
        .registry
        .weapon_by_code_name("base:piercer_bolt")
        .expect("piercer_bolt baked");
    assert_eq!(piercer.traits.deflection_cost, Some(2));
    assert_eq!(piercer.traits.armour_ignore_amount, 5);
    assert_eq!(piercer.traits.area_damage_no_falloff, Some(false));
    assert_eq!(piercer.traits.shield_defection_mult_pct, Some(25));

    // Phase 2: Add a Stage-1 `data/patches.luau` rebalance mod that preserves untouched
    // fields and mutates selected Wave 15 fields (including `deflection_power` alias!).
    dir.write(
        "rebalance/mod.toml",
        r#"
id = "rebalance"
name = "Wave 15 Trait Patch"
version = "1.0.0"
[dependencies]
base = "^1.0.0"
"#,
    );
    dir.write(
        "rebalance/data/patches.luau",
        r#"
local u = data.units["base:juggernaut"]
assert(u.armour == 15)
assert(u.over_cliff == true)
assert(u.death_explosion_damage == 450)
assert(u.laser_defense.max_energy_micros == 1000000)
assert(u.nuke_spec.min_range == 22.5)
assert(u.anti_nuke_spec.target_intercept_radius == 50.0)

u.armour = u.armour + 10
u.death_explosion_damage = 850
u.sandbox_only = false
u.laser_defense.max_energy_micros = 2000000
u.nuke_spec.min_range = 25.0
u.anti_nuke_spec.target_intercept_radius = 55.0

local w1 = data.weapons["base:siege_plasma"]
assert(w1.deflection_cost == 3)
assert(w1.area_damage_no_falloff == true)
assert(w1.armour_ignore_amount == 12)
w1.deflection_power = 4
w1.armour_ignore_amount = 18
w1.splash_damage = 200

local w2 = data.weapons["base:piercer_bolt"]
w2.area_damage_no_falloff = true
"#,
    );

    let patched_pack = ModLoader::new()
        .load_directory(dir.path())
        .expect("base + rebalance Wave 15 Luau patch must bake cleanly");
    assert!(patched_pack.registry.verify_hash());
    assert_ne!(
        base_pack.registry.content_hash,
        patched_pack.registry.content_hash
    );

    let jugg_p = patched_pack
        .registry
        .unit_by_code_name("base:juggernaut")
        .expect("patched juggernaut");
    // Mutated fields:
    assert_eq!(jugg_p.traits.armour, 25);
    assert_eq!(jugg_p.traits.death_explosion_damage, Some(850));
    assert_eq!(jugg_p.traits.sandbox_only, Some(false));
    assert_eq!(
        jugg_p
            .traits
            .laser_defense
            .as_ref()
            .expect("ld")
            .max_energy_micros,
        Some(2_000_000)
    );
    assert_eq!(
        jugg_p.traits.nuke_spec.as_ref().expect("ns").min_range,
        Some(Fixed::from_int(25))
    );
    assert_eq!(
        jugg_p
            .traits
            .anti_nuke_spec
            .as_ref()
            .expect("an")
            .target_intercept_radius,
        Some(Fixed::from_int(55))
    );
    // Untouched fields survive Luau serialization + readback intact:
    assert_eq!(jugg_p.traits.over_cliff, Some(true));
    assert_eq!(jugg_p.traits.armour_min_damage_to_keep, Some(2));
    assert_eq!(jugg_p.traits.can_build_structures, Some(false));
    assert_eq!(
        jugg_p.traits.death_explosion_radius,
        Some(Fixed::from_ratio(9, 2))
    );
    assert_eq!(jugg_p.traits.death_explosion_friendly_fire, Some(true));
    assert_eq!(jugg_p.traits.nuke_on_death_damage, Some(4_400));
    assert_eq!(
        jugg_p.traits.nuke_on_death_radius,
        Some(Fixed::from_int(10))
    );
    assert_eq!(jugg_p.traits.nuke_on_death_disable_when_no_nuke, Some(true));
    assert_eq!(
        jugg_p.traits.energy_regen_when_recharging_per_sec,
        Some(Fixed::from_int(3))
    );
    assert_eq!(jugg_p.traits.energy_decay_kills_unit, Some(true));
    assert_eq!(
        jugg_p.traits.deployed_shield_regen_per_sec,
        Some(Fixed::from_int(60))
    );
    assert_eq!(jugg_p.traits.laser_defense_only_when_deployed, Some(true));
    assert_eq!(jugg_p.traits.can_attack_land_while_flying, Some(false));
    assert_eq!(
        jugg_p
            .traits
            .laser_defense
            .as_ref()
            .expect("ld")
            .energy_per_shot_micros,
        Some(110_000)
    );
    assert_eq!(
        jugg_p
            .traits
            .laser_defense
            .as_ref()
            .expect("ld")
            .recharge_per_tick_micros,
        Some(400)
    );

    let plasma_p = patched_pack
        .registry
        .weapon_by_code_name("base:siege_plasma")
        .expect("patched siege_plasma");
    assert_eq!(plasma_p.traits.deflection_cost, Some(4));
    assert_eq!(plasma_p.traits.armour_ignore_amount, 18);
    assert_eq!(plasma_p.traits.area_damage_no_falloff, Some(true));
    assert_eq!(plasma_p.traits.shield_defection_mult_pct, Some(10));
    assert_eq!(plasma_p.traits.splash_damage, Some(200));

    let piercer_p = patched_pack
        .registry
        .weapon_by_code_name("base:piercer_bolt")
        .expect("patched piercer_bolt");
    assert_eq!(piercer_p.traits.area_damage_no_falloff, Some(true));
    assert_eq!(piercer_p.traits.deflection_cost, Some(2));
    assert_eq!(piercer_p.traits.shield_defection_mult_pct, Some(25));

    // Deterministic second load produces identical registry & bundle hashes.
    let patched_pack_b = ModLoader::new()
        .load_directory(dir.path())
        .expect("second load must succeed");
    assert_eq!(
        patched_pack.registry.content_hash,
        patched_pack_b.registry.content_hash
    );
    assert_eq!(patched_pack.bundle_hash, patched_pack_b.bundle_hash);
}

#[test]
fn w15_trait_bounds_validation_rejects_negative_armour_energy_explosion_and_deflection() {
    let bad_unit_cases: &[(&str, &str)] = &[
        ("neg_armour", "armour = -5"),
        ("neg_armour_min", "armour_min_damage_to_keep = -1"),
        ("neg_death_exp_dmg", "death_explosion_damage = -100"),
        ("neg_death_exp_rad", "death_explosion_radius = -2.0"),
        ("neg_nuke_death_dmg", "nuke_on_death_damage = -50"),
        ("neg_max_energy", "max_energy = -1.0"),
        (
            "neg_recharge_rate",
            "energy_regen_when_recharging_per_sec = -0.5",
        ),
        (
            "neg_ld_micros",
            "[units.laser_defense]\nradius = 8.0\nmax_energy_micros = -1",
        ),
        ("neg_nuke_min_range", "[units.nuke_spec]\nmin_range = -5.0"),
        (
            "neg_antinuke_target",
            "[units.anti_nuke_spec]\ntarget_intercept_radius = -10.0",
        ),
    ];

    for &(case_name, extra_toml) in bad_unit_cases {
        let dir = TempModDir::new(&format!("w15_bad_unit_{case_name}"));
        dir.write(
            "bad/mod.toml",
            "id = \"bad\"\nname = \"Bad\"\nversion = \"1.0.0\"\n",
        );
        dir.write(
            "bad/data/units/u.toml",
            &format!("[[units]]\ncode_name = \"broken\"\nmax_hp = 500\n{extra_toml}\n"),
        );
        let res = ModLoader::new().load_directory(dir.path());
        assert!(
            matches!(res, Err(ModError::InvalidValue { .. })),
            "case '{case_name}' expected InvalidValue, got {res:?}"
        );
    }

    let bad_weapon_cases: &[(&str, &str)] = &[
        ("neg_armour_ignore", "armour_ignore_amount = -3"),
        ("neg_splash_damage", "splash_damage = -10"),
        ("neg_energy_per_shot", "energy_per_shot = -0.5"),
        ("neg_min_range", "min_range = -1.0"),
    ];
    for &(case_name, extra_toml) in bad_weapon_cases {
        let dir = TempModDir::new(&format!("w15_bad_weapon_{case_name}"));
        dir.write(
            "bad/mod.toml",
            "id = \"bad\"\nname = \"Bad\"\nversion = \"1.0.0\"\n",
        );
        dir.write(
            "bad/data/weapons/w.toml",
            &format!("[[weapons]]\ncode_name = \"broken_gun\"\ndamage = 50\n{extra_toml}\n"),
        );
        let res = ModLoader::new().load_directory(dir.path());
        assert!(
            matches!(res, Err(ModError::InvalidValue { .. })),
            "case '{case_name}' expected InvalidValue, got {res:?}"
        );
    }

    // Negative `deflection_power` fails cleanly both in TOML (`u16`) and in Luau patching (`InvalidValue`).
    let dir_toml = TempModDir::new("w15_bad_deflection_toml");
    dir_toml.write(
        "bad/mod.toml",
        "id = \"bad\"\nname = \"Bad\"\nversion = \"1.0.0\"\n",
    );
    dir_toml.write(
        "bad/data/weapons/w.toml",
        "[[weapons]]\ncode_name = \"bad_deflect\"\ndamage = 20\ndeflection_power = -1\n",
    );
    assert!(matches!(
        ModLoader::new().load_directory(dir_toml.path()),
        Err(ModError::TomlFile { .. })
    ));

    let dir_lua = TempModDir::new("w15_bad_deflection_lua");
    dir_lua.write(
        "bad/mod.toml",
        "id = \"bad\"\nname = \"Bad\"\nversion = \"1.0.0\"\n",
    );
    dir_lua.write(
        "bad/data/weapons/w.toml",
        "[[weapons]]\ncode_name = \"bad_deflect\"\ndamage = 20\n",
    );
    dir_lua.write(
        "bad/data/patches.luau",
        "data.weapons[\"bad:bad_deflect\"].deflection_power = -2\n",
    );
    assert!(matches!(
        ModLoader::new().load_directory(dir_lua.path()),
        Err(ModError::InvalidValue { .. })
    ));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end verification of all 4 Stage 16A proto fields across TOML, patches.luau, BakedRegistry, and bounds checks"
)]
fn w16_stage16a_proto_fields_roundtrip_toml_patches_luau_and_baked_registry() {
    let dir = TempModDir::new("w16_stage16a_fields");

    dir.write(
        "base/mod.toml",
        r#"
id = "base"
name = "Wave 16 Field Base"
version = "1.0.0"
"#,
    );
    dir.write(
        "base/data/weapons/torpedoes.toml",
        r#"
[[weapons]]
code_name = "depth_torpedo"
kind = "homing"
damage = 75
range = 20.0
reload_seconds = 2.0
projectile_speed = 16.0
hits_submerged = true
submerged_target_only = true
can_target_domains = ["naval", "amphibious"]

[[weapons]]
code_name = "broadside_cannon"
kind = "ballistic"
damage = 90
range = 18.0
reload_seconds = 1.5
projectile_speed = 24.0
can_target_domains = ["land", "naval", "hover", "amphibious"]
"#,
    );
    dir.write(
        "base/data/units/flagship.toml",
        r#"
[[units]]
code_name = "sky_dreadnought"
display_name = "Sky Dreadnought"
move_domain = "air"
max_hp = 6000
cost_credits = 12000
build_time_seconds = 40.0
move_speed = 1.2
radius = 1.8
sight_range = 22.0
max_damage_per_hit = 2500
land_on_ground = true
weapons = ["broadside_cannon", "depth_torpedo"]

[[units.turrets]]
name = "starboard_gun"
offset_x = 0.5
offset_y = 0.4
weapon = "broadside_cannon"
arc_degrees = 120.0
idle_angle_deg = 90
turn_rate_deg_per_sec = 140.0
recoil_distance = 0.3

[[units.turrets]]
name = "port_gun"
offset_x = 0.5
offset_y = -0.4
weapon = "broadside_cannon"
arc_degrees = 120.0
idle_angle_deg = -90
turn_rate_deg_per_sec = 140.0
recoil_distance = 0.3

[[units.turrets]]
name = "sub_bay"
offset_x = -0.2
offset_y = 0.0
weapon = "depth_torpedo"
arc_degrees = 360.0
turn_rate_deg_per_sec = 180.0
recoil_distance = 0.2
"#,
    );

    // Phase 1: Pure TOML -> BakedRegistry + unit_turrets + sim_unit_turrets.
    let base_pack = ModLoader::new()
        .load_directory(dir.path())
        .expect("base mod with Stage 16A fields must bake cleanly");
    assert!(base_pack.registry.verify_hash());

    let torp = base_pack
        .registry
        .weapon_by_code_name("base:depth_torpedo")
        .expect("depth_torpedo baked");
    assert_eq!(torp.traits.submerged_target_only, Some(true));
    let cannon = base_pack
        .registry
        .weapon_by_code_name("base:broadside_cannon")
        .expect("broadside_cannon baked");
    assert_eq!(cannon.traits.submerged_target_only, None);

    let ship = base_pack
        .registry
        .unit_by_code_name("base:sky_dreadnought")
        .expect("sky_dreadnought baked");
    assert_eq!(ship.traits.max_damage_per_hit, Some(2_500));
    assert_eq!(ship.traits.land_on_ground, Some(true));
    assert_eq!(ship.traits.turrets.len(), 3);
    assert_eq!(ship.traits.turrets[0].idle_angle_deg, 90);
    assert_eq!(ship.traits.turrets[1].idle_angle_deg, -90);
    assert_eq!(ship.traits.turrets[2].idle_angle_deg, 0);

    let mod_turrets = &base_pack.unit_turrets[&ship.id];
    assert_eq!(mod_turrets[0].idle_angle_deg, 90);
    assert_eq!(mod_turrets[1].idle_angle_deg, -90);
    assert_eq!(mod_turrets[2].idle_angle_deg, 0);

    let sim_turrets = base_pack.sim_unit_turrets();
    assert_eq!(sim_turrets[&ship.id][0].idle_angle_deg, 90);
    assert_eq!(sim_turrets[&ship.id][1].idle_angle_deg, -90);
    assert_eq!(sim_turrets[&ship.id][2].idle_angle_deg, 0);

    // Phase 2: `data/patches.luau` reads, mutates, preserves, and synthesizes all 4 fields.
    dir.write(
        "patch_mod/mod.toml",
        r#"
id = "patch_mod"
name = "Stage 16A Patch"
version = "1.0.0"
[dependencies]
base = "^1.0.0"
"#,
    );
    dir.write(
        "patch_mod/data/patches.luau",
        r#"
local ship = data.units["base:sky_dreadnought"]
assert(ship.max_damage_per_hit == 2500)
assert(ship.land_on_ground == true)
assert(ship.turrets[1].idle_angle_deg == 90)
assert(ship.turrets[2].idle_angle_deg == -90)
assert(ship.turrets[3].idle_angle_deg == 0)

ship.max_damage_per_hit = 1750
ship.land_on_ground = false
ship.turrets[1].idle_angle_deg = 120
ship.turrets[2].idle_angle_deg = -135

local torp = data.weapons["base:depth_torpedo"]
assert(torp.submerged_target_only == true)
torp.submerged_target_only = false

local cannon = data.weapons["base:broadside_cannon"]
assert(cannon.submerged_target_only == nil)
cannon.submerged_target_only = true

-- Also synthesize a brand-new Luau prototype exercising all 4 fields.
data.weapons["patch_mod:abyss_lance"] = {
    code_name = "patch_mod:abyss_lance",
    kind = "homing",
    damage = 110,
    range = 22.0,
    reload_seconds = 1.5,
    projectile_speed = 18.0,
    hits_submerged = true,
    submerged_target_only = true,
    can_target_domains = { "naval" },
}
data.units["patch_mod:gunship_lander"] = {
    code_name = "patch_mod:gunship_lander",
    display_name = "Gunship Lander",
    move_domain = "air",
    max_hp = 3200,
    max_damage_per_hit = 900,
    land_on_ground = true,
    weapons = { "patch_mod:abyss_lance" },
    turrets = {
        {
            name = "aft_pod",
            weapon = "patch_mod:abyss_lance",
            arc_degrees = 180.0,
            idle_angle_deg = 180,
            turn_rate_deg_per_sec = 200.0,
        },
    },
}
"#,
    );

    let patched_pack = ModLoader::new()
        .load_directory(dir.path())
        .expect("patched Stage 16A mod must bake cleanly");
    assert!(patched_pack.registry.verify_hash());
    assert_ne!(
        base_pack.registry.content_hash,
        patched_pack.registry.content_hash
    );

    let ship_p = patched_pack
        .registry
        .unit_by_code_name("base:sky_dreadnought")
        .expect("patched sky_dreadnought");
    assert_eq!(ship_p.traits.max_damage_per_hit, Some(1_750));
    assert_eq!(ship_p.traits.land_on_ground, Some(false));
    assert_eq!(ship_p.traits.turrets[0].idle_angle_deg, 120);
    assert_eq!(ship_p.traits.turrets[1].idle_angle_deg, -135);
    assert_eq!(ship_p.traits.turrets[2].idle_angle_deg, 0);
    assert_eq!(patched_pack.unit_turrets[&ship_p.id][0].idle_angle_deg, 120);
    assert_eq!(
        patched_pack.unit_turrets[&ship_p.id][1].idle_angle_deg,
        -135
    );

    let torp_p = patched_pack
        .registry
        .weapon_by_code_name("base:depth_torpedo")
        .expect("patched depth_torpedo");
    assert_eq!(torp_p.traits.submerged_target_only, Some(false));

    let cannon_p = patched_pack
        .registry
        .weapon_by_code_name("base:broadside_cannon")
        .expect("patched broadside_cannon");
    assert_eq!(cannon_p.traits.submerged_target_only, Some(true));

    let lance = patched_pack
        .registry
        .weapon_by_code_name("patch_mod:abyss_lance")
        .expect("Luau-created abyss_lance");
    assert_eq!(lance.traits.submerged_target_only, Some(true));

    let lander = patched_pack
        .registry
        .unit_by_code_name("patch_mod:gunship_lander")
        .expect("Luau-created gunship_lander");
    assert_eq!(lander.traits.max_damage_per_hit, Some(900));
    assert_eq!(lander.traits.land_on_ground, Some(true));
    assert_eq!(lander.traits.turrets.len(), 1);
    assert_eq!(lander.traits.turrets[0].idle_angle_deg, 180);

    // Determinism: reloading produces bit-identical hashes.
    let patched_pack_b = ModLoader::new()
        .load_directory(dir.path())
        .expect("second load must succeed");
    assert_eq!(
        patched_pack.registry.content_hash,
        patched_pack_b.registry.content_hash
    );
    assert_eq!(patched_pack.bundle_hash, patched_pack_b.bundle_hash);

    // Phase 3: Out-of-bounds `max_damage_per_hit` and `idle_angle_deg` are rejected cleanly.
    for (case, extra_toml) in [
        ("zero_cap", "max_damage_per_hit = 0"),
        ("neg_cap", "max_damage_per_hit = -50"),
        (
            "idle_angle_high",
            "[[units.turrets]]\nname = \"bad\"\nweapon = \"gun\"\nidle_angle_deg = 400",
        ),
        (
            "idle_angle_low",
            "[[units.turrets]]\nname = \"bad\"\nweapon = \"gun\"\nidle_angle_deg = -400",
        ),
    ] {
        let bad_dir = TempModDir::new(&format!("w16_bad_{case}"));
        bad_dir.write(
            "bad/mod.toml",
            "id = \"bad\"\nname = \"Bad\"\nversion = \"1.0.0\"\n",
        );
        bad_dir.write(
            "bad/data/weapons/w.toml",
            "[[weapons]]\ncode_name = \"gun\"\ndamage = 10\n",
        );
        bad_dir.write(
            "bad/data/units/u.toml",
            &format!("[[units]]\ncode_name = \"u\"\nmax_hp = 100\n{extra_toml}\n"),
        );
        assert!(
            matches!(
                ModLoader::new().load_directory(bad_dir.path()),
                Err(ModError::InvalidValue { .. })
            ),
            "case '{case}' must fail with InvalidValue"
        );
    }

    // Luau patch out-of-range `max_damage_per_hit` and `i16`-overflowing `idle_angle_deg` also fail cleanly.
    for (case, patch_lua) in [
        (
            "lua_zero_cap",
            "data.units[\"bad:u\"].max_damage_per_hit = 0",
        ),
        (
            "lua_idle_i16_overflow",
            "data.units[\"bad:u\"].turrets[1].idle_angle_deg = 40000",
        ),
    ] {
        let bad_dir = TempModDir::new(&format!("w16_{case}"));
        bad_dir.write(
            "bad/mod.toml",
            "id = \"bad\"\nname = \"Bad\"\nversion = \"1.0.0\"\n",
        );
        bad_dir.write(
            "bad/data/weapons/w.toml",
            "[[weapons]]\ncode_name = \"gun\"\ndamage = 10\n",
        );
        bad_dir.write(
            "bad/data/units/u.toml",
            "[[units]]\ncode_name = \"u\"\nmax_hp = 100\n[[units.turrets]]\nname = \"t\"\nweapon = \"gun\"\n",
        );
        bad_dir.write("bad/data/patches.luau", patch_lua);
        assert!(
            matches!(
                ModLoader::new().load_directory(bad_dir.path()),
                Err(ModError::InvalidValue { .. })
            ),
            "Luau case '{case}' must fail with InvalidValue"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all 11 paired *_seconds vs *_ticks (and turn_rate) override directions across chained patches.luau mods"
)]
fn w16_p2_patches_luau_seconds_vs_ticks_override_all_11_pairs() {
    let dir = TempModDir::new("w16_seconds_vs_ticks_override");

    dir.write(
        "base/mod.toml",
        r#"
id = "base"
name = "Tick Authored Base"
version = "1.0.0"
"#,
    );
    dir.write(
        "base/data/weapons/tick_weapons.toml",
        r#"
[[weapons]]
code_name = "tick_cannon"
kind = "ballistic"
damage = 100
range = 16.0
reload_ticks = 120
ramped_reload_ticks = 60

[[weapons]]
code_name = "sec_cannon"
kind = "ballistic"
damage = 80
range = 16.0
reload_seconds = 2.0

[[weapons]]
code_name = "both_cannon"
kind = "ballistic"
damage = 60
range = 14.0
reload_ticks = 90
"#,
    );
    dir.write(
        "base/data/abilities/tick_abilities.toml",
        r#"
[[abilities]]
code_name = "tick_pulse"
cooldown_ticks = 600
energy_cost = 25
range = 10.0
"#,
    );
    dir.write(
        "base/data/units/tick_units.toml",
        r#"
[[units]]
code_name = "tick_walker"
display_name = "Tick Walker"
move_domain = "land"
max_hp = 2000
max_shield = 500
cost_credits = 1500
build_time_ticks = 600
turn_rate_per_tick = 512
shield_regen_delay_ticks = 300
can_deploy = true
deploy_ticks = 180
undeploy_ticks = 120
weapons = ["tick_cannon", "sec_cannon", "both_cannon"]
abilities = ["tick_pulse"]

[[units.turrets]]
name = "main_gun"
weapon = "tick_cannon"
warmup_ticks = 18

[units.nuke_spec]
build_cost = 10000
build_ticks = 3330
max_stored = 4
core_damage = 5000
splash_damage = 4000
splash_radius = 10.0
launch_speed = 10.0

[units.anti_nuke_spec]
build_cost = 2000
build_ticks = 1800
max_stored = 10
intercept_radius = 100.0
interceptor_speed = 25.0
"#,
    );

    // Mod A patches EVERY tick-authored pair using `*_seconds` / `turn_rate_deg_per_sec`,
    // patches `sec_cannon` (seconds-authored) using `reload_ticks`, and patches `both_cannon`
    // setting BOTH `reload_ticks` and `reload_seconds` in the same patch.
    dir.write(
        "mod_a/mod.toml",
        r#"
id = "mod_a"
name = "Patch Seconds Over Ticks"
version = "1.0.0"
[dependencies]
base = "^1.0.0"
"#,
    );
    dir.write(
        "mod_a/data/patches.luau",
        r#"
local w = data.weapons["base:tick_cannon"]
assert(w.reload_ticks == 120 and w.reload_seconds == nil)
w.reload_seconds = 1.5
w.ramped_reload_seconds = 0.25

local ab = data.abilities["base:tick_pulse"]
assert(ab.cooldown_ticks == 600)
ab.cooldown_seconds = 2.5

local u = data.units["base:tick_walker"]
assert(u.build_time_ticks == 600 and u.turn_rate_per_tick == 512)
u.build_time_seconds = 4.0
u.turn_rate_deg_per_sec = 90.0
u.shield_regen_delay_seconds = 1.5
u.deploy_seconds = 2.0
u.undeploy_seconds = 1.0
u.nuke_spec.build_seconds = 10.0
u.anti_nuke_spec.build_seconds = 5.0
u.turrets[1].warmup_seconds = 0.5

-- Seconds-authored weapon overridden with explicit `reload_ticks`:
local sw = data.weapons["base:sec_cannon"]
assert(sw.reload_seconds == 2.0 and sw.reload_ticks == nil)
sw.reload_ticks = 45

-- Explicit simultaneous edit of both keys keeps deterministic `*_ticks` tie-breaker:
local bw = data.weapons["base:both_cannon"]
bw.reload_ticks = 42
bw.reload_seconds = 5.0
"#,
    );

    let pack_a = ModLoader::new()
        .load_directory(dir.path())
        .expect("mod_a paired override must bake cleanly");
    assert!(pack_a.registry.verify_hash());

    let tick_w = pack_a
        .registry
        .weapon_by_code_name("base:tick_cannon")
        .expect("tick_cannon");
    assert_eq!(
        tick_w.reload_ticks, 90,
        "reload_seconds = 1.5 must override tick-authored reload_ticks = 120"
    );
    assert_eq!(
        tick_w.traits.ramped_reload_ticks,
        Some(15),
        "ramped_reload_seconds = 0.25 must override ramped_reload_ticks = 60"
    );

    let pulse = pack_a
        .registry
        .ability_by_code_name("base:tick_pulse")
        .expect("tick_pulse");
    assert_eq!(
        pulse.cooldown_ticks, 150,
        "cooldown_seconds = 2.5 must override cooldown_ticks = 600"
    );

    let walker = pack_a
        .registry
        .unit_by_code_name("base:tick_walker")
        .expect("tick_walker");
    assert_eq!(walker.build_time_ticks, 240);
    assert_eq!(
        walker.turn_rate_per_tick,
        rw_modding::schema::deg_per_sec_to_turn_rate(90.0, "expected").expect("turn rate")
    );
    assert_eq!(walker.traits.shield_regen_delay_ticks, Some(90));
    assert_eq!(walker.traits.deploy_ticks, Some(120));
    assert_eq!(walker.traits.undeploy_ticks, Some(60));
    assert_eq!(
        walker
            .traits
            .nuke_spec
            .as_ref()
            .expect("nuke_spec")
            .build_ticks,
        600
    );
    assert_eq!(
        walker
            .traits
            .anti_nuke_spec
            .as_ref()
            .expect("anti_nuke_spec")
            .build_ticks,
        300
    );
    assert_eq!(pack_a.unit_turrets[&walker.id][0].warmup_ticks, Some(30));

    let sec_w = pack_a
        .registry
        .weapon_by_code_name("base:sec_cannon")
        .expect("sec_cannon");
    assert_eq!(sec_w.reload_ticks, 45);

    let both_w = pack_a
        .registry
        .weapon_by_code_name("base:both_cannon")
        .expect("both_cannon");
    assert_eq!(both_w.reload_ticks, 42);

    // Mod B chains AFTER Mod A: verifies stale siblings were actually cleared to `nil`
    // and can be overridden cleanly in reverse direction, AND that setting `reload_seconds = nil`
    // does not wipe `reload_ticks`.
    dir.write(
        "mod_b/mod.toml",
        r#"
id = "mod_b"
name = "Chained Override"
version = "1.0.0"
[dependencies]
mod_a = "^1.0.0"
"#,
    );
    dir.write(
        "mod_b/data/patches.luau",
        r#"
local w = data.weapons["base:tick_cannon"]
assert(w.reload_ticks == nil and w.reload_seconds == 1.5)
w.reload_ticks = 33

local sw = data.weapons["base:sec_cannon"]
assert(sw.reload_ticks == 45 and sw.reload_seconds == nil)
sw.reload_seconds = 3.0

-- Clearing secondary (`nil`) on a weapon that had both set must preserve `reload_ticks`.
local bw = data.weapons["base:both_cannon"]
assert(bw.reload_ticks == 42 and bw.reload_seconds == 5.0)
bw.reload_seconds = nil
"#,
    );

    let pack_b = ModLoader::new()
        .load_directory(dir.path())
        .expect("chained mod_b must bake cleanly");
    assert!(pack_b.registry.verify_hash());
    assert_eq!(
        pack_b
            .registry
            .weapon_by_code_name("base:tick_cannon")
            .expect("tick_cannon")
            .reload_ticks,
        33
    );
    assert_eq!(
        pack_b
            .registry
            .weapon_by_code_name("base:sec_cannon")
            .expect("sec_cannon")
            .reload_ticks,
        180
    );
    assert_eq!(
        pack_b
            .registry
            .weapon_by_code_name("base:both_cannon")
            .expect("both_cannon")
            .reload_ticks,
        42
    );
}

#[test]
fn mod_conflicts_rejected_in_strict_mode_and_isolated_when_enabled() {
    let dir = TempModDir::new("conflicts");
    dir.write(
        "core/mod.toml",
        r#"
id = "core"
name = "Core"
version = "1.0.0"
"#,
    );
    dir.write(
        "alpha/mod.toml",
        r#"
id = "alpha"
name = "Alpha"
version = "1.0.0"
"#,
    );
    dir.write(
        "beta/mod.toml",
        r#"
id = "beta"
name = "Beta"
version = "1.0.0"
conflicts = ["alpha"]
"#,
    );

    let err = ModLoader::new()
        .load_directory(dir.path())
        .expect_err("strict mode must reject conflicting enabled mods");
    assert!(
        matches!(
            err,
            ModError::ModConflict {
                ref mod_id,
                ref conflicts_with
            } if mod_id == "beta" && conflicts_with == "alpha"
        ),
        "unexpected error: {err:?}"
    );

    let opts = rw_modding::ModLoadOptions {
        isolate_errors: true,
        ..rw_modding::ModLoadOptions::default()
    };
    let pack = ModLoader::new()
        .load_directory_with_options(dir.path(), &opts)
        .expect("isolated mode should skip conflicting community mod cleanly");
    assert!(pack.manifests.iter().any(|m| m.id == "alpha"));
    assert!(!pack.manifests.iter().any(|m| m.id == "beta"));
    assert!(
        pack.mod_diagnostics
            .iter()
            .any(|d| d.mod_id == "beta" && d.skipped && d.message.contains("conflicts")),
        "expected diagnostic for skipped conflicting mod: {:?}",
        pack.mod_diagnostics
    );

    // When explicit `load_order` ranks `beta` ahead of `alpha`, isolated conflict resolution
    // honors `load_order` by keeping higher-priority `beta` and skipping lower-priority `alpha`.
    let prioritized_opts = rw_modding::ModLoadOptions {
        isolate_errors: true,
        load_order: vec![String::from("beta"), String::from("alpha")],
        ..rw_modding::ModLoadOptions::default()
    };
    let prioritized_pack = ModLoader::new()
        .load_directory_with_options(dir.path(), &prioritized_opts)
        .expect("isolated mode with load_order should keep higher-priority conflicting mod");
    assert!(prioritized_pack.manifests.iter().any(|m| m.id == "beta"));
    assert!(!prioritized_pack.manifests.iter().any(|m| m.id == "alpha"));
    assert!(
        prioritized_pack
            .mod_diagnostics
            .iter()
            .any(|d| d.mod_id == "alpha" && d.skipped && d.message.contains("conflicts")),
        "expected diagnostic for skipped lower-priority conflicting mod: {:?}",
        prioritized_pack.mod_diagnostics
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn hot_reload_preserves_game_mode_and_cleans_up_disabled_mod() {
    let dir = TempModDir::new("hot_reload_mode_and_disable");
    dir.write(
        "core/mod.toml",
        r#"
id = "core"
name = "Core"
version = "1.0.0"
entry_luau = "scripts/init.luau"
"#,
    );
    dir.write("core/scripts/init.luau", "rw.state.core_loaded = true\n");
    dir.write(
        "extra/mod.toml",
        r#"
id = "extra"
name = "Extra"
version = "1.0.0"
entry_luau = "scripts/init.luau"
"#,
    );
    dir.write(
        "extra/data/units/extra.toml",
        r#"
[[units]]
code_name = "extra_bot"
display_name = "Extra Bot"
move_domain = "land"
max_hp = 200
cost_credits = 150
build_time_seconds = 3.0
move_speed = 2.0
radius = 0.5
sight_range = 8.0
"#,
    );
    dir.write("extra/scripts/init.luau", "rw.state.extra_loaded = true\n");

    let mut mgr = HotReloadManager::new(dir.path(), LuauRuntimeConfig::default())
        .expect("initial hot reload manager");
    mgr.runtime_mut()
        .seed_game_mode_state("sandbox")
        .expect("seed sandbox mode");
    assert_eq!(mgr.runtime().game_mode_active().as_deref(), Some("sandbox"));
    assert!(
        mgr.registry()
            .unit_by_code_name("extra:extra_bot")
            .is_some()
    );

    // 1. Valid edit preserves `rw.state.mode_active == "sandbox"`.
    dir.write(
        "extra/data/units/extra.toml",
        r#"
[[units]]
code_name = "extra_bot"
display_name = "Extra Bot v2"
move_domain = "land"
max_hp = 350
cost_credits = 150
build_time_seconds = 3.0
move_speed = 2.0
radius = 0.5
sight_range = 8.0
"#,
    );
    let outcome = mgr.force_reload();
    assert!(matches!(outcome, HotReloadOutcome::Reloaded { .. }));
    assert_eq!(
        mgr.runtime().game_mode_active().as_deref(),
        Some("sandbox"),
        "hot-reload must preserve active game mode state"
    );
    assert_eq!(
        mgr.registry()
            .unit_by_code_name("extra:extra_bot")
            .expect("extra_bot")
            .max_hp,
        350
    );

    // 2. Disabling `extra` and reloading cleans up its unit and script state completely!
    let mut enabled = std::collections::BTreeSet::new();
    enabled.insert(String::from("core"));
    mgr.set_load_options(rw_modding::ModLoadOptions {
        enabled_mods: Some(enabled),
        ..rw_modding::ModLoadOptions::default()
    });
    let disable_outcome = mgr.force_reload();
    assert!(matches!(disable_outcome, HotReloadOutcome::Reloaded { .. }));
    assert!(
        mgr.registry()
            .unit_by_code_name("extra:extra_bot")
            .is_none(),
        "disabled mod's prototypes must be removed on reload"
    );
    assert!(
        !mgr.runtime_mut()
            .eval_bool("core", "rw.state.extra_loaded == true")
            .expect("eval"),
        "disabled mod's runtime state must be cleaned up on reload"
    );
    assert_eq!(
        mgr.runtime().game_mode_active().as_deref(),
        Some("sandbox"),
        "active game mode must stay preserved after disabling a mod"
    );
}

const OPTIONAL_UNIT_TOML: &str = r#"
[[units]]
code_name = "scout"
hp = 350
abilities = ["convert"]
show_in_editor = false
tech_level = 2
tech_tier = 4
reclaim_price = 0
extractor_branch = "reinforced"
direct_build_time_seconds = 4.5
revert_to = "base"
revert_refund = 150
is_builder_for_victory = false
can_force_nano_build = true
produces_deployed = true
force_nano_build_units = ["base"]
produces_deployed_units = ["base"]
water_turn_rate_deg_per_sec = 135.0
submerged_turn_rate_deg_per_sec = 270.0
deployed_build_range = 7.5
nano_warmup_ticks = 9
move_acceleration = 0.125
move_deceleration = 0.25
target_height = -8.0
move_sliding_mode = true
dive_model = "submarine"
requires_liftoff_before_move = false
starts_landed_over_land = true
is_stealth = false
can_submerge = true
module_weapons = { aa_turret = "cannon" }

[[units.turrets]]
name = "main"
weapon = "cannon"
warmup_seconds = 0.5

[[units.turrets]]
name = "pod"
parent = "main"
weapon = "cannon"
warmup_ticks = 7
firing_arc_deg = 15.5
link_reload_with = 0
link_delay_master = 0
warmup_calldown_pct = 50
warmup_no_reset = false
offset_fwd_tiles = 0.25
offset_lat_tiles = -0.75

[[units]]
code_name = "base"
hp = 200
speed_scale = 1.5
"#;

fn mod_with_optional_traits() -> TempModDir {
    let dir = TempModDir::new("optional_traits");
    dir.write(
        "core/mod.toml",
        r#"
id = "core"
name = "Test units"
version = "1.0.0"
[unit_defaults]
speed_scale = 2.5
"#,
    );
    dir.write("core/data/units/test.toml", OPTIONAL_UNIT_TOML);
    dir.write(
        "core/data/weapons/test.toml",
        r#"
code_name = "cannon"
damage = 1
target_ground_spread_px = 25.0
split_target_ground_spread_px = 5.0
warmup_ticks = 17
range_in_pixels = false
speed_spread = 1.0
tracks_live_target = true
auto_retarget_on_dead = false
mount_turn_rate_deg_per_sec = 45.5
salvo_stagger_ticks = [0, 2, 65535]
emitters = [{forward_px = 6, lateral_px = -7}]
area_radius_from_edge = true
secondary_splash_radius = 3.0
energy_per_salvo_shot = 1.25
continuous_ramping_beam = true
[flight]
initial_speed = 0.25
max_speed = 2.0
acceleration = 0.125
turn_rate_deg_per_tick = 1.5
ballistic_apex_tiles = 5.0
ballistic_descent_radius_tiles = 3.0
launch_delay_ticks = 8
delay_move_height_tiles = 2.0
muzzle_offset_tiles = 1.25
vertical_speed_px = 1.2
gravity_px = 0.18
life_ticks = 300
"#,
    );
    dir.write(
        "core/data/abilities/test.toml",
        r#"
code_name = "convert"
effect = "transform"
transform_target = "base"
build_speed_rate = 0.125
boost_speed_mult = 2.5
boost_turn_rate_deg_per_tick = 1.5
boost_energy_drain_per_tick = 0.25
blink_install_ticks = 1000
blink_cast_ticks = 210
blink_range_tiles = 35.0
spawn_unit = "base"
spawn_count = 3
cast_ticks = 105
"#,
    );
    dir.write(
        "core/data/game_modes/test.toml",
        r#"
code_name = "custom"
is_sandbox = true
allow_nukes = false
experimental_wars = true
"#,
    );
    dir
}

#[test]
fn optional_unit_and_turret_fields_survive_luau_and_both_bake_paths() {
    let dir = mod_with_optional_traits();
    dir.write(
        "core/data/patches.luau",
        r#"
local u = data.units["core:scout"]
assert(u.is_stealth == false and u.stealth == false)
assert(u.tech_level == 2 and u.tech_tier == 4)
assert(u.turrets[2].warmup_ticks == 7)
assert(u.force_nano_build_units[1] == "base")
u.nano_warmup_ticks += 1
u.submerged_turn_rate_deg_per_sec /= 2
u.is_stealth = true
u.tech_level = 3
u.turrets[2].warmup_seconds = 0.25
data.units["core:created"] = { hp = 75 }
"#,
    );
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let scout = pack.registry.unit_by_code_name("scout").unwrap();
    let tr = &scout.traits;
    assert_eq!(tr.show_in_editor, Some(false));
    assert_eq!(tr.tech_level, Some(3));
    assert_eq!(tr.tech_tier, Some(4));
    assert_eq!(tr.reclaim_price, Some(0));
    assert_eq!(tr.extractor_branch.as_deref(), Some("reinforced"));
    assert_eq!(tr.direct_build_time_seconds, Some(4.5));
    let base = pack.registry.unit_by_code_name("base").unwrap().id;
    let cannon = pack.registry.weapon_by_code_name("cannon").unwrap().id;
    assert_eq!(tr.revert_to, Some(base));
    assert_eq!(tr.revert_refund, Some(150));
    assert_eq!(tr.is_builder_for_victory, Some(false));
    assert_eq!(tr.can_force_nano_build, Some(true));
    assert_eq!(tr.produces_deployed, Some(true));
    assert_eq!(tr.force_nano_build_units, Some(vec![base]));
    assert_eq!(tr.produces_deployed_units, Some(vec![base]));
    assert_eq!(tr.deployed_build_range, Some(Fixed::from_ratio(15, 2)));
    assert_eq!(tr.water_turn_rate_per_tick, Some(410));
    assert_eq!(tr.submerged_turn_rate_per_tick, Some(410));
    assert_eq!(tr.nano_warmup_ticks, Some(10));
    assert_eq!(tr.move_acceleration, Some(0.125));
    assert_eq!(tr.move_deceleration, Some(0.25));
    assert_eq!(tr.target_height, Some(-8.0));
    assert_eq!(tr.move_sliding_mode, Some(true));
    assert_eq!(tr.dive_model.as_deref(), Some("submarine"));
    assert_eq!(tr.requires_liftoff_before_move, Some(false));
    assert_eq!(tr.starts_landed_over_land, Some(true));
    assert_eq!(tr.is_stealth, Some(true));
    assert_eq!(tr.can_submerge, Some(true));
    assert_eq!(
        tr.module_weapon_ids
            .get(&rw_types::ModularSlotKind::AaTurret),
        Some(&cannon)
    );
    assert_eq!(tr.speed_scale_pct, Some(250));
    for (name, scale) in [("base", 150), ("created", 250)] {
        let unit = pack.registry.unit_by_code_name(name).unwrap();
        assert_eq!(unit.traits.speed_scale_pct, Some(scale));
        assert_eq!(unit.traits.tech_level, None);
        assert_eq!(unit.traits.show_in_editor, None);
    }

    assert_eq!(pack.sim_unit_turrets()[&scout.id], tr.turrets);
    assert_eq!(tr.turrets[0].warmup_ticks, Some(30));
    assert_eq!(tr.turrets[0].parent, None);
    let pod = &tr.turrets[1];
    assert_eq!(pod.parent.as_deref(), Some("main"));
    assert_eq!(pod.warmup_ticks, Some(15));
    assert_eq!(pod.firing_arc_deg, Some(15.5));
    assert_eq!(pod.link_reload_with, Some(0));
    assert_eq!(pod.link_delay_master, Some(0));
    assert_eq!(pod.warmup_calldown_pct, Some(50));
    assert_eq!(pod.warmup_no_reset, Some(false));
    assert_eq!(pod.offset_fwd_tiles, Some(0.25));
    assert_eq!(pod.offset_lat_tiles, Some(-0.75));
    let aux = &pack.unit_turrets[&scout.id][1];
    assert_eq!(aux.parent, pod.parent);
    assert_eq!(aux.warmup_ticks, pod.warmup_ticks);
    assert_eq!(aux.firing_arc_deg, pod.firing_arc_deg);
    assert_eq!(aux.link_reload_with, pod.link_reload_with);
    assert_eq!(aux.link_delay_master, pod.link_delay_master);
    assert_eq!(aux.warmup_calldown_pct, pod.warmup_calldown_pct);
    assert_eq!(aux.warmup_no_reset, pod.warmup_no_reset);
    assert_eq!(aux.offset_fwd_tiles, pod.offset_fwd_tiles);
    assert_eq!(aux.offset_lat_tiles, pod.offset_lat_tiles);
}

#[test]
fn removed_deprecated_unit_draft_fields_are_strictly_rejected() {
    for (removed_field, snippet) in [
        (
            "revert_target",
            "[[units]]\ncode_name = \"bad\"\nmax_hp = 100\nrevert_target = \"base\"\n",
        ),
        (
            "module_aa_weapon",
            "[[units]]\ncode_name = \"bad\"\nmax_hp = 100\nmodule_aa_weapon = \"cannon\"\n",
        ),
    ] {
        let reject_dir = TempModDir::new(&format!("reject_{removed_field}"));
        reject_dir.write(
            "core/mod.toml",
            "id = \"core\"\nname = \"Reject\"\nversion = \"1.0.0\"\n",
        );
        reject_dir.write("core/data/units/bad.toml", snippet);
        let err = ModLoader::new()
            .load_directory(reject_dir.path())
            .expect_err(&format!(
                "unknown field {removed_field} must be strictly rejected"
            ));
        assert!(
            err.to_string().contains(removed_field),
            "expected unknown-field error mentioning {removed_field}, got: {err}"
        );
    }
}

#[test]
fn optional_weapon_ability_and_mode_parameters_round_trip_and_patch() {
    let dir = mod_with_optional_traits();
    let loader = ModLoader::new();
    let before = loader.load_directory(dir.path()).unwrap();
    dir.write(
        "core/data/patches.luau",
        r#"
local w = data.weapons["core:cannon"]
w.salvo_stagger_ticks[2] += 1
w.emitters[1].lateral_px -= 5
w.secondary_splash_radius += 1
w.flight.launch_delay_ticks += 3
w.flight.life_ticks -= 60
w.warmup_ticks += 1
data.abilities["core:convert"].cast_ticks += 1
local mode = data.game_modes["core:custom"]
assert(mode.allow_nukes == false)
mode.experimental_wars = false
"#,
    );
    let pack = loader.load_directory(dir.path()).unwrap();
    let tr = &pack.registry.weapons[0].traits;
    assert_eq!(tr.target_ground_spread_px, Some(25.0));
    assert_eq!(tr.emitters[0].forward_px, 6);
    assert_eq!(tr.emitters[0].lateral_px, -12);
    assert!(tr.area_radius_from_edge);
    assert_eq!(tr.secondary_splash_radius, Some(Fixed::from_int(4)));
    assert_eq!(tr.split_target_ground_spread_px, Some(5.0));
    assert_eq!(tr.range_in_pixels, Some(false));
    assert_eq!(tr.warmup_ticks, Some(18));
    assert_eq!(tr.speed_spread, Some(1.0));
    assert_eq!(tr.tracks_live_target, Some(true));
    assert_eq!(tr.auto_retarget_on_dead, Some(false));
    assert_eq!(tr.mount_turn_rate_deg_per_sec, Some(45.5));
    assert_eq!(
        tr.salvo_stagger_ticks.as_deref(),
        Some([0, 3, 65535].as_slice())
    );
    assert_eq!(tr.energy_per_salvo_shot, Some(1.25));
    assert_eq!(tr.continuous_ramping_beam, Some(true));
    let flight = tr.flight.unwrap();
    assert_eq!(flight.initial_speed, Some(0.25));
    assert_eq!(flight.max_speed, Some(2.0));
    assert_eq!(flight.acceleration, Some(0.125));
    assert_eq!(flight.turn_rate_deg_per_tick, Some(1.5));
    assert_eq!(flight.ballistic_apex_tiles, Some(5.0));
    assert_eq!(flight.ballistic_descent_radius_tiles, Some(3.0));
    assert_eq!(flight.launch_delay_ticks, Some(11));
    assert_eq!(flight.life_ticks, Some(240));
    assert_eq!(flight.delay_move_height_tiles, Some(2.0));
    assert_eq!(flight.muzzle_offset_tiles, Some(1.25));
    assert_eq!(flight.vertical_speed_px, Some(1.2));
    assert_eq!(flight.gravity_px, Some(0.18));
    let ability = &pack.registry.abilities[0];
    assert_eq!(ability.effect.as_deref(), Some("transform"));
    assert_eq!(ability.transform_target.as_deref(), Some("base"));
    assert_eq!(ability.build_speed_rate, Some(0.125));
    assert_eq!(ability.boost_speed_mult, Some(2.5));
    assert_eq!(ability.boost_turn_rate_deg_per_tick, Some(1.5));
    assert_eq!(ability.boost_energy_drain_per_tick, Some(0.25));
    assert_eq!(ability.blink_install_ticks, Some(1000));
    assert_eq!(ability.blink_cast_ticks, Some(210));
    assert_eq!(ability.blink_range_tiles, Some(35.0));
    assert_eq!(ability.spawn_unit.as_deref(), Some("base"));
    assert_eq!(ability.spawn_count, Some(3));
    assert_eq!(ability.cast_ticks, Some(106));
    let mode = &pack.game_modes[0];
    assert_eq!(mode.is_sandbox, Some(true));
    assert_eq!(mode.allow_nukes, Some(false));
    assert!(mode.nukes_enabled);
    assert_eq!(mode.experimental_wars, Some(false));
    assert_eq!(before.game_modes[0].experimental_wars, Some(true));
    assert!(pack.registry.verify_hash());
    let mut changed = pack.registry.clone();
    changed.weapons[0].traits.flight = None;
    assert!(!changed.verify_hash());
}

#[test]
fn omitted_fields_do_not_leak_across_mod_namespaces() {
    let dir = mod_with_optional_traits();
    dir.write(
        "addon/mod.toml",
        "id = 'addon'\nname = 'Other'\nversion = '1.0.0'",
    );
    dir.write(
        "addon/data/units/other.toml",
        "code_name = 'other'\nhp = 10",
    );
    dir.write("addon/data/game_modes/other.toml", "code_name = 'other'");
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let addon = pack.manifests.iter().find(|m| m.id == "addon").unwrap();
    assert!(addon.unit_defaults.is_none());
    let unit = pack.registry.unit_by_code_name("addon:other").unwrap();
    assert_eq!(unit.traits, rw_types::UnitTraitsProto::default());
    let mode = pack
        .game_modes
        .iter()
        .find(|m| m.code_name == "addon:other")
        .unwrap();
    assert_eq!(
        (mode.is_sandbox, mode.allow_nukes, mode.experimental_wars),
        (None, None, None)
    );
}

#[test]
fn volley_schedule_and_lifetime_are_validated_during_loading() {
    let dir = mod_with_optional_traits();
    let valid = r#"
code_name = "cannon"
damage = 1
salvo_count = 6
salvo_stagger_ticks = [0, 1, 32766, 32767, 65534, 65535]
[flight]
launch_delay_ticks = 65535
life_ticks = 1
"#;
    let file = "core/data/weapons/test.toml";
    dir.write(file, valid);
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let traits = &pack.registry.weapons[0].traits;
    assert_eq!(
        traits.salvo_stagger_ticks.as_deref(),
        Some([0, 1, 32766, 32767, 65534, 65535].as_slice())
    );
    assert_eq!(traits.flight.unwrap().launch_delay_ticks, Some(u16::MAX));
    for (from, to) in [
        ("65535]", "65536]"),
        ("launch_delay_ticks = 65535", "launch_delay_ticks = 65536"),
        ("life_ticks = 1", "life_ticks = 0"),
        ("salvo_count = 6", "salvo_count = 0"),
        (
            "salvo_count = 6",
            "salvo_count = 2\nemitters = [{forward_px=3,lateral_px=1}]",
        ),
    ] {
        dir.write(file, &valid.replace(from, to));
        assert!(ModLoader::new().load_directory(dir.path()).is_err(), "{to}");
    }
}

#[test]
fn optional_numeric_patch_fields_reject_invalid_values() {
    let dir = mod_with_optional_traits();
    for expr in [
        "flight.initial_speed = 1e100",
        "flight.life_ticks = 0",
        "flight.life_ticks = 0.5",
        "flight.launch_delay_ticks = 65536",
        "flight.launch_delay_ticks = 65535.1",
        "emitters[1].forward_px = 32768",
        "emitters[1].lateral_px = 0.75",
        "salvo_stagger_ticks = { 2, 0.25 }",
        "salvo_stagger_ticks = { -1 }",
        "salvo_stagger_ticks = { 65536 }",
        "salvo_stagger_ticks = table.create(257, 1)",
    ] {
        dir.write(
            "core/data/patches.luau",
            &format!("data.weapons['core:cannon'].{expr}"),
        );
        let err = ModLoader::new().load_directory(dir.path()).unwrap_err();
        assert!(matches!(err, ModError::InvalidValue { .. }), "{expr} {err}");
    }
}

#[test]
fn optional_overrides_distinguish_absent_empty_and_zero() {
    let dir = mod_with_optional_traits();
    dir.write(
        "core/data/patches.luau",
        r#"
local u = data.units["core:scout"]
u.stealth = nil
u.turrets[2].warmup_ticks = 0
local w = data.weapons["core:cannon"]
w.salvo_stagger_ticks = {}
w.flight = nil
data.abilities["core:convert"].effect = nil
"#,
    );
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let tr = &pack.registry.unit_by_code_name("scout").unwrap().traits;
    assert_eq!(tr.is_stealth, None);
    assert_eq!(tr.turrets[1].warmup_ticks, Some(0));
    assert_eq!(
        pack.registry.weapons[0].traits.salvo_stagger_ticks,
        Some(vec![])
    );
    assert_eq!(pack.registry.weapons[0].traits.flight, None);
    assert_eq!(pack.registry.abilities[0].effect, None);
}

#[test]
fn optional_numeric_toml_fields_reject_nonfinite_values_and_warmup_overflow() {
    let dir = mod_with_optional_traits();
    for (old, new, field) in [
        (
            "target_height = -8.0",
            "target_height = nan",
            "target_height",
        ),
        (
            "offset_lat_tiles = -0.75",
            "offset_lat_tiles = inf",
            "offset_lat_tiles",
        ),
        (
            "warmup_seconds = 0.5",
            "warmup_seconds = 1100.0",
            "warmup_seconds",
        ),
    ] {
        dir.write(
            "core/data/units/test.toml",
            &OPTIONAL_UNIT_TOML.replace(old, new),
        );
        let err = ModLoader::new().load_directory(dir.path()).unwrap_err();
        assert!(err.to_string().contains(field), "{err}");
    }
}

#[test]
fn reject_stagger_schedules_that_do_not_fit_the_simulation_profile() {
    let dir = mod_with_optional_traits();
    let delays = vec![0; rw_types::registry::MAX_SALVO_DELAYS + 1];
    dir.write(
        "core/data/weapons/test.toml",
        &format!("code_name = \"cannon\"\ndamage = 1\nsalvo_stagger_ticks = {delays:?}\n"),
    );
    let err = ModLoader::new().load_directory(dir.path()).unwrap_err();
    assert!(err.to_string().contains("salvo_stagger_ticks"), "{err}");
}

fn core_copy(prefix: &str) -> TempModDir {
    let dir = TempModDir::new(prefix);
    let core = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods/core");
    copy_dir_recursive(&core, &dir.path().join("core"));
    dir
}

fn check_payout(runtime: &mut LuauRuntime, tick: u64, amount: Option<i32>) {
    let mut bridge = MockSimBridge::sample();
    bridge.tick = Tick(tick);
    let report = runtime.dispatch_tick(&bridge, bridge.tick);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let payouts = report
        .mutations
        .iter()
        .filter_map(|m| match m {
            ModMutation::GiveCredits { team, amount } => Some((*team, *amount)),
            _ => None,
        })
        .collect::<Vec<_>>();
    let expected = amount
        .map(|v| vec![(TeamId(0), v), (TeamId(1), v)])
        .unwrap_or_default();
    assert_eq!(payouts, expected, "script tick {tick}");
}

#[test]
fn mode_timers_follow_loaded_data_through_reload_and_rollback() {
    let dir = core_copy("payouts");
    let mut manager = HotReloadManager::new(dir.path(), LuauRuntimeConfig::default()).unwrap();
    let rt = manager.runtime_mut();
    rt.seed_game_mode_state("standard_skirmish").unwrap();
    check_payout(rt, 1800, None);
    rt.seed_game_mode_state("core:income_wars").unwrap();
    for t in [0, 600, 1799, 1801] {
        check_payout(rt, t, None);
    }
    check_payout(rt, 1800, Some(1500));
    rt.seed_game_mode_state("sudden_death").unwrap();
    check_payout(rt, 71_999, None);
    check_payout(rt, 72_000, Some(2500));
    check_payout(rt, 75_599, None);
    check_payout(rt, 75_600, Some(2500));

    rt.seed_game_mode_state("income_wars").unwrap();
    let path = dir.path().join("core/data/game_modes/game_modes.toml");
    let edited = fs::read_to_string(&path)
        .unwrap()
        .replace(
            "dividend_interval_ticks = \"1800\"",
            "dividend_interval_ticks = \"700\"",
        )
        .replace("dividend_credits = \"1500\"", "dividend_credits = \"173\"");
    fs::write(&path, &edited).unwrap();
    assert!(matches!(
        manager.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));
    // A fresh sink on an existing world has received no spawn events.
    check_payout(manager.runtime_mut(), 699, None);
    check_payout(manager.runtime_mut(), 700, Some(173));
    for (key, old, bad) in [
        ("dividend_interval_ticks", "700", "0"),
        ("dividend_credits", "173", "-1"),
        ("escalation_interval_ticks", "3600", "0"),
        ("sudden_death_tick", "72000", "3.5"),
        ("escalation_credit_bonus", "2500", "2147483648"),
    ] {
        fs::write(
            &path,
            edited.replace(&format!("{key} = \"{old}\""), &format!("{key} = \"{bad}\"")),
        )
        .unwrap();
        let HotReloadOutcome::RolledBack { error_message, .. } = manager.poll_changes() else {
            panic!("accepted invalid {key}");
        };
        assert!(error_message.contains(key), "{error_message}");
    }
    check_payout(manager.runtime_mut(), 1400, Some(173));
    fs::write(&path, edited.replace("income_wars", "cash_drop")).unwrap();
    assert!(matches!(
        manager.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));
    manager
        .runtime_mut()
        .seed_game_mode_state("core:cash_drop")
        .unwrap();
    check_payout(manager.runtime_mut(), 2100, Some(173));
}

#[test]
fn patched_interactions_and_mounts_are_baked_and_validated() {
    let dir = core_copy("mounts");
    let patch = "core/data/patches.luau";
    dir.write(
        patch,
        r#"
local exp = data.units["core:experimental_tank"]
assert(exp.turrets[1].parent == "base_fl" and exp.turrets[5].can_shoot == false)
exp.turrets[3].warmup_ticks = 57
exp.turrets[7].offset_fwd_tiles = -0.6
local battery = data.weapons["core:exp_tank_quad_cannon"]
battery.battery = "independent"
battery.pivot_px = 20
battery.rear_pivot_px = -12
battery.lateral_px = 14
battery.barrel_px = 17
battery.aim_accel_tenths = 1
battery.salvo_count = 4
battery.salvo_stagger_ticks = {0, 30, 57, 80}
data.units["core:crystal_mid"].extraction_milli_hp_per_tick = 175
data.units["core:bug_extractor_t2"].upgrade_rate = 0.25
"#,
    );
    let reg = ModLoader::new()
        .load_directory(dir.path())
        .unwrap()
        .registry;
    let exp_turrets = &reg
        .unit_by_code_name("experimental_tank")
        .unwrap()
        .traits
        .turrets;
    assert_eq!(exp_turrets[2].warmup_ticks, Some(57));
    assert_eq!(exp_turrets[6].offset_fwd_tiles, Some(-0.6));
    let traits = &reg
        .weapon_by_code_name("exp_tank_quad_cannon")
        .unwrap()
        .traits;
    assert!(matches!(
        traits.battery,
        Some(rw_types::WeaponBattery::Independent {
            rear_pivot_px: -12,
            ..
        })
    ));
    assert_eq!(
        traits.salvo_stagger_ticks.as_deref(),
        Some([0, 30, 57, 80].as_slice())
    );
    assert_eq!(
        reg.unit_by_code_name("crystal_mid")
            .unwrap()
            .traits
            .behavior,
        Some(rw_types::UnitBehavior::Deposit {
            milli_hp_per_tick: 175
        })
    );
    assert_eq!(
        reg.unit_by_code_name("bug_extractor_t2")
            .unwrap()
            .traits
            .upgrade_rate,
        Some(0.25)
    );
    for edit in [
        r#"data.weapons["core:tank_cannon"].battery = "unknown""#,
        r#"data.weapons["core:tank_cannon"].aim_accel_tenths = 0"#,
        r#"data.weapons["core:exp_tank_quad_cannon"].battery = "independent"; data.weapons["core:exp_tank_quad_cannon"].rear_pivot_px = nil"#,
        r#"data.weapons["core:aa_missile_tank_sam"].battery = "twin"; data.weapons["core:aa_missile_tank_sam"].pivot_px = -2; data.weapons["core:aa_missile_tank_sam"].barrel_px = 7; data.weapons["core:aa_missile_tank_sam"].lateral_px = 7; data.weapons["core:aa_missile_tank_sam"].salvo_count = 2; data.weapons["core:aa_missile_tank_sam"].salvo_stagger_ticks = {9, 0}"#,
        r#"data.units["core:credits_crates"].extraction_milli_hp_per_tick = 0"#,
        r#"data.units["core:bug_extractor_t2"].upgrade_rate = 0"#,
        r#"data.units["core:bug_bee"].behavior = "unknown""#,
    ] {
        dir.write(patch, edit);
        assert!(
            matches!(
                ModLoader::new().load_directory(dir.path()),
                Err(ModError::InvalidValue { .. })
            ),
            "{edit}"
        );
    }
}

#[test]
fn p17_mod_map_discovery_accepts_uppercase_and_mixed_case_tmx_extensions() {
    let dir = TempModDir::new("p17_case_tmx");
    write_core_mod(&dir);
    dir.write(
        "upper_maps/mod.toml",
        "id = \"upper_maps\"\nname = \"Upper Maps\"\nversion = \"1.0.0\"\n\n[dependencies]\ncore = \"^0.1.0\"\n",
    );
    let stub = "<?xml version=\"1.0\"?><map version=\"1.0\" width=\"4\" height=\"4\" tilewidth=\"20\" tileheight=\"20\"/>";
    dir.write("upper_maps/maps/lower_map.tmx", stub);
    dir.write("upper_maps/maps/UPPER_MAP.TMX", stub);
    dir.write("upper_maps/maps/Mixed_Map.TmX", stub);
    dir.write("upper_maps/maps/ignored.txt", "not a map");

    let pack = ModLoader::new()
        .load_directory(dir.path())
        .expect("mod pack with mixed-case TMX maps must load");
    let ids: Vec<&str> = pack.mod_maps.iter().map(|m| m.map_id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            "upper_maps:Mixed_Map",
            "upper_maps:UPPER_MAP",
            "upper_maps:lower_map",
        ]
    );
}

#[test]
fn p3dm001_mod_loader_baked_registry_with_turn_rate_per_tick_round_trips_postcard() {
    let dir = TempModDir::new("p3dm001_postcard_registry");
    write_core_mod(&dir);
    dir.write(
        "turn_mod/mod.toml",
        r#"
id = "turn_mod"
name = "Turn Rate Mod"
version = "1.0.0"

[dependencies]
core = "^0.1.0"
"#,
    );
    dir.write(
        "turn_mod/data/units/fixed_turn_crawler.toml",
        r##"
code_name = "fixed_turn_crawler"
display_name = "Fixed Turn Crawler"
move_domain = "land"
hp = 300
shield = 0
cost = 450
build_time_seconds = 5.0
speed = 1.5
turn_rate_per_tick = 180
radius = 0.7
sight_range = 10.0
weapons = ["core:railgun_120mm"]
abilities = []

[visual]
silhouette = "tracked_hull"
primary_gunmetal = "#1E2430"
secondary_plate = [47, 56, 74]
neon_accent = "#00E5FF"
trail_style = "slag_spark"
strategic_icon = "tank"
scale = 1.0
"##,
    );

    let pack = ModLoader::new()
        .load_directory(dir.path())
        .expect("mod pack with turn_rate_per_tick unit loads");
    let mod_unit = pack
        .registry
        .unit_by_code_name("turn_mod:fixed_turn_crawler")
        .expect("mod unit baked");
    assert_eq!(
        mod_unit.traits.turn_rate_deg_per_tick, None,
        "units authoring turn_rate_per_tick bake turn_rate_deg_per_tick as None"
    );

    let bytes = pack
        .registry
        .to_postcard_bytes()
        .expect("serialize BakedRegistry");
    let decoded =
        rw_types::BakedRegistry::from_postcard_bytes(&bytes).expect("deserialize BakedRegistry");
    assert_eq!(decoded, pack.registry);
    assert!(decoded.verify_hash());
}

#[test]
fn p3dm005_unitless_mod_rejects_invalid_unit_defaults_speed_scale() {
    for bad_scale in ["nan", "inf", "-inf", "0.0", "-1.0"] {
        let dir = TempModDir::new(&format!(
            "p3dm005_bad_scale_{}",
            bad_scale.replace(['.', '-'], "_")
        ));
        write_core_mod(&dir);
        dir.write(
            "unitless_bad/mod.toml",
            &format!(
                "id = \"unitless_bad\"\nname = \"Unitless Bad\"\nversion = \"1.0.0\"\n\n[dependencies]\ncore = \"^0.1.0\"\n\n[unit_defaults]\nspeed_scale = {bad_scale}\n"
            ),
        );
        let load_err = ModLoader::new()
            .load_directory(dir.path())
            .expect_err(&format!(
                "expected load_directory to reject speed_scale={bad_scale}"
            ));
        assert!(
            matches!(load_err, ModError::InvalidValue { ref context, .. } if context.contains("unit_defaults.speed_scale")),
            "unexpected error for speed_scale={bad_scale}: {load_err:?}"
        );
        let val_err = ModLoader::new()
            .validate_directory(dir.path())
            .expect_err(&format!(
                "expected validate_directory to reject speed_scale={bad_scale}"
            ));
        assert!(
            matches!(val_err, ModError::InvalidValue { ref context, .. } if context.contains("unit_defaults.speed_scale")),
            "unexpected validate_directory error for speed_scale={bad_scale}: {val_err:?}"
        );
        let parse_err = rw_modding::parse_manifest_toml(&format!(
            "id = \"unitless_bad\"\nname = \"Unitless Bad\"\nversion = \"1.0.0\"\n[unit_defaults]\nspeed_scale = {bad_scale}\n"
        ))
        .expect_err(&format!("expected parse_manifest_toml to reject speed_scale={bad_scale}"));
        assert!(matches!(parse_err, ModError::InvalidValue { .. }));
    }

    // Positive finite speed_scale on a unitless mod loads cleanly and preserves reflexivity.
    let dir = TempModDir::new("p3dm005_good_scale");
    write_core_mod(&dir);
    dir.write(
        "unitless_ok/mod.toml",
        "id = \"unitless_ok\"\nname = \"Unitless Ok\"\nversion = \"1.0.0\"\n\n[dependencies]\ncore = \"^0.1.0\"\n\n[unit_defaults]\nspeed_scale = 1.25\n",
    );
    let pack = ModLoader::new()
        .load_directory(dir.path())
        .expect("positive finite unit_defaults.speed_scale succeeds");
    assert_eq!(pack, pack, "LoadedModPack equality must be reflexive");
}

#[test]
fn p4dm004_patch_nil_clear_of_speed_scale_is_not_overwritten_by_unit_defaults() {
    let dir = TempModDir::new("p4dm004_speed_scale_nil_clear");
    write_core_mod(&dir);

    // mod_a declares `unit_defaults.speed_scale = 2.5`, defines two TOML units (one without
    // explicit speed_scale, one with explicit 1.75), and creates two Luau units (one without
    // speed_scale to inherit 2.5, one with explicit 1.25).
    dir.write(
        "mod_a/mod.toml",
        r#"
id = "mod_a"
name = "Mod A"
version = "1.0.0"

[dependencies]
core = "^0.1.0"

[unit_defaults]
speed_scale = 2.5
"#,
    );
    dir.write(
        "mod_a/data/units/units.toml",
        r#"
[[units]]
code_name = "tank_default"
max_hp = 200

[[units]]
code_name = "tank_cleared"
max_hp = 200

[[units]]
code_name = "tank_explicit"
max_hp = 200
speed_scale = 1.75
"#,
    );
    dir.write(
        "mod_a/data/patches.luau",
        r#"
-- TOML units already received Pass-1 defaults before patches run.
assert(data.units["mod_a:tank_default"].speed_scale == 2.5)
assert(data.units["mod_a:tank_cleared"].speed_scale == 2.5)

-- Newly synthesized Luau units inherit mod_a's unit_defaults.speed_scale when omitted.
data.units["mod_a:luau_inherited"] = {
    code_name = "luau_inherited",
    max_hp = 150,
}
data.units["mod_a:luau_cleared"] = {
    code_name = "luau_cleared",
    max_hp = 150,
}
data.units["mod_a:luau_explicit"] = {
    code_name = "luau_explicit",
    max_hp = 150,
    speed_scale = 1.25,
}
"#,
    );

    // Downstream mod_b explicitly clears speed_scale to nil on both a Pass-1 TOML unit and
    // a Pass-2 Luau unit created by mod_a.
    dir.write(
        "mod_b/mod.toml",
        r#"
id = "mod_b"
name = "Mod B"
version = "1.0.0"

[dependencies]
core = "^0.1.0"
mod_a = "^1.0.0"
"#,
    );
    dir.write(
        "mod_b/data/patches.luau",
        r#"
assert(data.units["mod_a:luau_cleared"].speed_scale == 2.5)
data.units["mod_a:tank_cleared"].speed_scale = nil
data.units["mod_a:luau_cleared"].speed_scale = nil
"#,
    );

    let pack = ModLoader::new()
        .load_directory(dir.path())
        .expect("mod_a + mod_b load cleanly");

    let scale = |name: &str| {
        pack.registry
            .unit_by_code_name(name)
            .expect(name)
            .traits
            .speed_scale_pct
    };
    assert_eq!(scale("mod_a:tank_default"), Some(250));
    assert_eq!(
        scale("mod_a:tank_cleared"),
        None,
        "explicit nil clear in downstream data/patches.luau must not be overwritten by unit_defaults"
    );
    assert_eq!(scale("mod_a:tank_explicit"), Some(175));
    assert_eq!(
        scale("mod_a:luau_inherited"),
        Some(250),
        "newly created Luau unit must still inherit its owner's unit_defaults.speed_scale"
    );
    assert_eq!(
        scale("mod_a:luau_cleared"),
        None,
        "downstream nil clear on an earlier Luau-created unit must stay None"
    );
    assert_eq!(scale("mod_a:luau_explicit"), Some(125));
}

fn p4dm007_minimal_png_with_text(label: &[u8]) -> Vec<u8> {
    fn crc32(chunk_type: [u8; 4], data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &b in chunk_type.iter().chain(data.iter()) {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }
    fn push_chunk(buf: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
        let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
        assert_eq!(usize::try_from(len), Ok(data.len()));
        buf.extend_from_slice(&len.to_be_bytes());
        buf.extend_from_slice(&chunk_type);
        buf.extend_from_slice(data);
        buf.extend_from_slice(&crc32(chunk_type, data).to_be_bytes());
    }
    let mut out = vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
    push_chunk(&mut out, *b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0]);
    let mut text = b"Tag\0".to_vec();
    text.extend_from_slice(label);
    push_chunk(&mut out, *b"tEXt", &text);
    push_chunk(
        &mut out,
        *b"IDAT",
        &[
            0x78, 0x9C, 0x63, 0x60, 0x00, 0x02, 0x00, 0x00, 0x05, 0x00, 0x01,
        ],
    );
    push_chunk(&mut out, *b"IEND", &[]);
    out
}

fn p4dm007_minimal_wav_with_sample(sample: i16) -> Vec<u8> {
    let mut out = Vec::with_capacity(48);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&40_u32.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&22_050_u32.to_le_bytes());
    out.extend_from_slice(&44_100_u32.to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&4_u32.to_le_bytes());
    out.extend_from_slice(&sample.to_le_bytes());
    out.extend_from_slice(&sample.to_le_bytes());
    out
}

#[test]
fn p4dm007_trims_spawn_on_expiry_weapon_and_rejects_blank() {
    let dir = TempModDir::new("p4dm007_trim_expiry");
    write_core_mod(&dir);
    dir.write(
        "trim_mod/mod.toml",
        "id = \"trim_mod\"\nname = \"Trim Mod\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^0.1.0\"\n",
    );
    dir.write(
        "trim_mod/data/weapons/weapons.toml",
        "[[weapons]]\ncode_name = \"stage2\"\ndamage = 10\n[[weapons]]\ncode_name = \"stage1_local\"\ndamage = 5\nspawn_on_expiry_weapon = \"  stage2  \"\n[[weapons]]\ncode_name = \"stage1_qualified\"\ndamage = 5\nspawn_on_expiry_weapon = \"  core:railgun_120mm  \"\n",
    );

    let pack = ModLoader::new()
        .load_directory(dir.path())
        .expect("trimmed spawn_on_expiry_weapon refs must load");
    assert_eq!(
        pack.registry
            .weapon_by_code_name("trim_mod:stage1_local")
            .expect("stage1_local")
            .traits
            .spawn_on_expiry_weapon
            .as_deref(),
        Some("trim_mod:stage2")
    );
    assert_eq!(
        pack.registry
            .weapon_by_code_name("trim_mod:stage1_qualified")
            .expect("stage1_qualified")
            .traits
            .spawn_on_expiry_weapon
            .as_deref(),
        Some("core:railgun_120mm")
    );

    dir.write(
        "trim_mod/data/weapons/bad.toml",
        "code_name = \"blank_expiry\"\ndamage = 1\nspawn_on_expiry_weapon = \"   \"\n",
    );
    let err = ModLoader::new()
        .load_directory(dir.path())
        .expect_err("whitespace-only spawn_on_expiry_weapon must fail");
    assert!(matches!(
        err,
        ModError::InvalidValue { ref context, .. } if context.contains("spawn_on_expiry_weapon")
    ));
}

#[test]
fn p4dm007_asset_only_edits_change_bundle_hash_and_hot_reload() {
    let dir = TempModDir::new("p4dm007_asset_hot_reload");
    write_core_mod(&dir);
    dir.write(
        "asset_mod/mod.toml",
        "id = \"asset_mod\"\nname = \"Asset Mod\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"^0.1.0\"\n",
    );
    dir.write(
        "asset_mod/data/weapons/weapons.toml",
        "[[weapons]]\ncode_name = \"pew\"\ndamage = 5\n[weapons.visual]\nsfx = \"assets/shot.wav\"\n",
    );
    dir.write(
        "asset_mod/data/units/units.toml",
        "[[units]]\ncode_name = \"runner\"\nmax_hp = 120\nweapons = [\"pew\"]\n[units.visual]\nsprite = \"assets/runner.png\"\n",
    );
    let assets_dir = dir.path().join("asset_mod/assets");
    let maps_dir = dir.path().join("asset_mod/maps");
    fs::create_dir_all(&assets_dir).expect("create assets dir");
    fs::create_dir_all(&maps_dir).expect("create maps dir");
    fs::write(
        assets_dir.join("runner.png"),
        p4dm007_minimal_png_with_text(b"v1"),
    )
    .expect("write png v1");
    fs::write(
        assets_dir.join("shot.wav"),
        p4dm007_minimal_wav_with_sample(0),
    )
    .expect("write wav v1");
    fs::write(
        maps_dir.join("arena.tmx"),
        "<map version=\"1.10\" width=\"2\" height=\"2\"><!-- v1 --></map>\n",
    )
    .expect("write tmx v1");

    let mut mgr = HotReloadManager::new(dir.path(), LuauRuntimeConfig::default())
        .expect("initial load with valid assets");
    let hash_0 = mgr.mod_pack().bundle_hash;

    fs::write(
        assets_dir.join("runner.png"),
        p4dm007_minimal_png_with_text(b"v2"),
    )
    .expect("write png v2");
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));
    let hash_png = mgr.mod_pack().bundle_hash;
    assert_ne!(hash_png, hash_0, "PNG byte edit must change bundle_hash");

    fs::write(
        assets_dir.join("shot.wav"),
        p4dm007_minimal_wav_with_sample(1024),
    )
    .expect("write wav v2");
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));
    let hash_wav = mgr.mod_pack().bundle_hash;
    assert_ne!(hash_wav, hash_png, "WAV byte edit must change bundle_hash");

    fs::write(
        maps_dir.join("arena.tmx"),
        "<map version=\"1.10\" width=\"2\" height=\"2\"><!-- v2 --></map>\n",
    )
    .expect("write tmx v2");
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));
    let hash_tmx = mgr.mod_pack().bundle_hash;
    assert_ne!(hash_tmx, hash_wav, "TMX byte edit must change bundle_hash");

    // CRLF vs LF normalization on `.tmx` preserves identical `bundle_hash`.
    fs::write(
        maps_dir.join("arena.tmx"),
        "<map version=\"1.10\" width=\"2\" height=\"2\"><!-- v2 --></map>\r\n",
    )
    .expect("write tmx v2 crlf");
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));
    assert_eq!(mgr.mod_pack().bundle_hash, hash_tmx);
}

#[path = "../support/contracts.rs"]
mod contracts;
