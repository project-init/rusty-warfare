//! Comprehensive AI difficulty scaling test & benchmark suite.
//!
//! Exercises ALL 6 difficulties (`VeryEasy`, `Easy`, `Medium`, `Hard`, `VeryHard`, `Impossible`)
//! in deterministic native AI mode over
//! multi-minute deterministic `60 Hz` matches using REAL `mods/core` and REAL `.tmx` maps
//! (`maps/dual_ridge.tmx` and `maps/archipelago_eight.tmx`) with Fog-of-War active (0% cheating!).

use std::path::Path;
use std::sync::Arc;

use rw_ai::{AiCommander, AiDifficulty, RegistryCatalog};
use rw_modding::ModLoader;
use rw_sim::tmx::load_tmx_map;
use rw_sim::{MapData, SimCommand, SimWorld, UnitRole};
use rw_types::{
    AI_INCOME_PCT_EASY, AI_INCOME_PCT_HARD, AI_INCOME_PCT_IMPOSSIBLE, AI_INCOME_PCT_MEDIUM,
    AI_INCOME_PCT_VERY_EASY, AI_INCOME_PCT_VERY_HARD, BakedRegistry, BiomeKind, Fixed, MatchConfig,
    MoveDomain, PlayerCommand, PlayerId, TeamId, TerrainKind, Tick, TilePos, UnitTypeId, Vec2Fx,
};

struct CoreEnv {
    registry: Arc<BakedRegistry>,
    ids: std::collections::BTreeMap<String, UnitTypeId>,
}

fn load_core_env() -> CoreEnv {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    #[expect(clippy::expect_used, reason = "test fixture loader")]
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    CoreEnv {
        registry: Arc::new(pack.registry),
        ids: pack.unit_ids_by_name,
    }
}

fn load_map_by_name(file_name: &str) -> MapData {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    #[expect(clippy::expect_used, reason = "test map fixture loader")]
    let loaded = load_tmx_map(&repo_root.join("maps").join(file_name)).expect("load tmx map");
    loaded.map
}

#[derive(Clone, Debug, Default)]
struct TierMetrics {
    difficulty: AiDifficulty,
    stock_tactics: bool,
    income_per_sec: i32,
    credits: i32,
    extractors: usize,
    factories: usize,
    naval_factories: usize,
    air_factories: usize,
    fabricators: usize,
    exp_factories: usize,
    nuke_silos: usize,
    anti_nukes: usize,
    stored_nukes: u16,
    stored_anti_nukes: u16,
    nuke_queue_cmds: usize,
    anti_nuke_queue_cmds: usize,
    t2_engineers_built: usize,
    upgrades_issued: usize,
    max_tech_tier_reached: u8,
    combat_units_alive: usize,
    peak_combat_units: usize,
    air_naval_hover_units: usize,
    transports_built: usize,
    experimentals_built: usize,
    army_power: u64,
    offensive_orders_during_grace: usize,
}

fn seed_team_start(world: &mut SimWorld, env: &CoreEnv, team: TeamId, spawn: TilePos) {
    let cc_id = env.ids["core:command_center"];
    let builder_id = env.ids["core:builder"];
    let tile_size = world.map().tile_size;
    let cc_pos = spawn.to_world_center(tile_size);
    let builder_tile = TilePos::new(spawn.x + 2, spawn.y);
    let builder_pos = builder_tile.to_world_center(tile_size);
    assert!(world.spawn_unit(team, cc_id, cc_pos).is_some());
    assert!(world.spawn_unit(team, builder_id, builder_pos).is_some());
}

#[expect(
    clippy::too_many_lines,
    reason = "runs deterministic multi-minute match for one difficulty tier and records rich parity metrics"
)]
fn run_solo_progression_match(
    env: &CoreEnv,
    map: &MapData,
    difficulty: AiDifficulty,
    stock_tactics: bool,
    ticks: u64,
    seed: u64,
) -> TierMetrics {
    let mut cfg = MatchConfig::default_skirmish(seed, &map.name);
    cfg.biome = map.biome;
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.nukes_enabled = true;
    cfg.starting_credits = 4_000;
    cfg.team_income_multiplier_pct
        .insert(TeamId(0).0, difficulty.income_multiplier_pct());
    // Team 1 is a passive target HQ across the map so fog-of-war stays realistic.
    cfg.team_income_multiplier_pct.insert(TeamId(1).0, 100);

    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&env.registry), seed, 2, cfg);
    let spawn0 = map.spawns.first().copied().unwrap_or(TilePos::new(20, 60));
    let spawn1 = map
        .spawns
        .get(4)
        .or_else(|| map.spawns.get(1))
        .copied()
        .unwrap_or(TilePos::new(100, 60));
    seed_team_start(&mut world, env, TeamId(0), spawn0);
    // Passive enemy CC far away so the match runs the full progression window cleanly.
    let cc_id = env.ids["core:command_center"];
    let _ = world.spawn_unit(TeamId(1), cc_id, spawn1.to_world_center(map.tile_size));

    let mut cmdr = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(difficulty);
    cmdr.set_stock_tactics(stock_tactics);
    let catalog = RegistryCatalog::from_registry(&env.registry);
    let resource_nodes = map.resource_nodes.clone();
    let grace_ticks = cmdr.decision_profile().first_attack_grace_ticks();

    let mut metrics = TierMetrics {
        difficulty,
        stock_tactics,
        max_tech_tier_reached: 1,
        ..TierMetrics::default()
    };

    for _ in 0..ticks {
        let now = world.tick();
        let mut step_cmds = Vec::new();
        if cmdr.is_due_at(now) {
            let snap = world.snapshot();
            let ai_cmds =
                cmdr.tick_with_map(&snap, &env.registry, &resource_nodes, Some(map), false);
            for cmd in &ai_cmds {
                match cmd {
                    SimCommand::UpgradeStructure { .. }
                    | SimCommand::Player {
                        command: PlayerCommand::UpgradeStructure { .. },
                        ..
                    } => {
                        metrics.upgrades_issued = metrics.upgrades_issued.saturating_add(1);
                    }
                    SimCommand::Player {
                        command: PlayerCommand::QueueNukeMissile { .. },
                        ..
                    } => {
                        metrics.nuke_queue_cmds = metrics.nuke_queue_cmds.saturating_add(1);
                    }
                    SimCommand::Player {
                        command: PlayerCommand::QueueAntiNuke { .. },
                        ..
                    } => {
                        metrics.anti_nuke_queue_cmds =
                            metrics.anti_nuke_queue_cmds.saturating_add(1);
                    }
                    SimCommand::Player {
                        command: PlayerCommand::AttackMove { .. },
                        ..
                    } if now.0 < grace_ticks => {
                        metrics.offensive_orders_during_grace =
                            metrics.offensive_orders_during_grace.saturating_add(1);
                    }
                    _ => {}
                }
            }
            step_cmds.extend(ai_cmds);
        }

        let events = world.step(&step_cmds);
        for ev in &events.spawned {
            if ev.team != TeamId(0) {
                continue;
            }
            if let Some(entry) = catalog.get(ev.unit_type) {
                metrics.max_tech_tier_reached = metrics.max_tech_tier_reached.max(entry.tech_tier);
                if entry.is_t2_engineer() {
                    metrics.t2_engineers_built = metrics.t2_engineers_built.saturating_add(1);
                }
                if entry.is_transport {
                    metrics.transports_built = metrics.transports_built.saturating_add(1);
                }
                if !entry.is_structure && entry.is_experimental {
                    metrics.experimentals_built = metrics.experimentals_built.saturating_add(1);
                }
            }
        }
        for ev in &events.production_completed {
            if ev.team != TeamId(0) {
                continue;
            }
            if let Some(entry) = catalog.get(ev.unit_type) {
                metrics.max_tech_tier_reached = metrics.max_tech_tier_reached.max(entry.tech_tier);
            }
        }

        if now.0.is_multiple_of(120) {
            let live_combat = world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| {
                    u.team == TeamId(0)
                        && !u.is_structure
                        && catalog
                            .get(u.unit_type)
                            .is_some_and(|e| !e.is_builder && !e.is_pure_transport())
                })
                .count();
            metrics.peak_combat_units = metrics.peak_combat_units.max(live_combat);
        }
    }

    metrics.income_per_sec = world.team_income_per_sec(TeamId(0));
    metrics.credits = world.team_credits(TeamId(0));

    for u in world.units().dense_slice() {
        if u.team != TeamId(0) {
            continue;
        }
        let Some(entry) = catalog.get(u.unit_type) else {
            continue;
        };
        let profile = world.unit_profile(u.unit_type);
        metrics.max_tech_tier_reached = metrics.max_tech_tier_reached.max(entry.tech_tier);
        metrics.stored_nukes = metrics.stored_nukes.saturating_add(u.stored_nukes);
        metrics.stored_anti_nukes = metrics
            .stored_anti_nukes
            .saturating_add(u.stored_anti_nukes);

        if entry.is_extractor {
            metrics.extractors = metrics.extractors.saturating_add(1);
        }
        if matches!(profile.role, UnitRole::Fabricator { .. }) {
            metrics.fabricators = metrics.fabricators.saturating_add(1);
        }
        if entry.is_factory {
            metrics.factories = metrics.factories.saturating_add(1);
            if entry.is_experimental_factory() {
                metrics.exp_factories = metrics.exp_factories.saturating_add(1);
            } else if entry.move_domain == MoveDomain::Naval {
                metrics.naval_factories = metrics.naval_factories.saturating_add(1);
            } else if entry.can_produce.iter().any(|&pid| {
                catalog
                    .get(pid)
                    .is_some_and(|pe| pe.move_domain == MoveDomain::Air)
            }) {
                metrics.air_factories = metrics.air_factories.saturating_add(1);
            }
        }
        if entry.is_nuke {
            metrics.nuke_silos = metrics.nuke_silos.saturating_add(1);
        }
        if entry.is_anti_nuke {
            metrics.anti_nukes = metrics.anti_nukes.saturating_add(1);
        }
        if !entry.is_structure && !entry.is_builder && !entry.is_pure_transport() {
            metrics.combat_units_alive = metrics.combat_units_alive.saturating_add(1);
            if matches!(
                u.move_domain,
                MoveDomain::Air | MoveDomain::Naval | MoveDomain::Hover | MoveDomain::Amphibious
            ) {
                metrics.air_naval_hover_units = metrics.air_naval_hover_units.saturating_add(1);
            }
            metrics.army_power = metrics
                .army_power
                .saturating_add(u64::try_from(entry.cost_credits.max(0)).unwrap_or(0));
        }
    }

    metrics
}

fn print_metrics_header(title: &str) {
    println!("\n=== {title} ===");
    println!(
        "{:<11} {:<7} {:>6} {:>4} {:>4} {:>4} {:>4} {:>4} {:>5} {:>4} {:>10} {:>10} {:>6} {:>4} {:>9}",
        "Tier",
        "Mode",
        "Inc/s",
        "Ext",
        "Fac",
        "MaxT",
        "Upg",
        "Fab",
        "T2Eng",
        "ExpF",
        "AntiN(a/q)",
        "Nuke(a/q)",
        "Army",
        "ExpU",
        "ArmyPwr"
    );
}

fn print_metrics_row(m: &TierMetrics) {
    let mode = if m.stock_tactics { "Stock" } else { "Native" };
    println!(
        "{:<11} {:<7} {:>6} {:>4} {:>4} {:>4} {:>4} {:>4} {:>5} {:>4} {:>4}({}/{}) {:>4}({}/{}) {:>6} {:>4} {:>9} [cr={}]",
        m.difficulty.label(),
        mode,
        m.income_per_sec,
        m.extractors,
        m.factories,
        m.max_tech_tier_reached,
        m.upgrades_issued,
        m.fabricators,
        m.t2_engineers_built,
        m.exp_factories,
        m.anti_nukes,
        m.stored_anti_nukes,
        m.anti_nuke_queue_cmds,
        m.nuke_silos,
        m.stored_nukes,
        m.nuke_queue_cmds,
        m.combat_units_alive,
        m.experimentals_built,
        m.army_power,
        m.credits
    );
}

#[test]
fn ai_commander_is_due_at_exact_cadence_and_difficulty_table() {
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::income_multiplier_pct),
        [
            AI_INCOME_PCT_VERY_EASY,
            AI_INCOME_PCT_EASY,
            AI_INCOME_PCT_MEDIUM,
            AI_INCOME_PCT_HARD,
            AI_INCOME_PCT_VERY_HARD,
            AI_INCOME_PCT_IMPOSSIBLE,
        ]
    );
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::income_multiplier_pct),
        [40, 70, 100, 140, 180, 370]
    );
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::max_parallel_builds_per_tick),
        [1, 1, 2, 3, 4, 6]
    );
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::max_parallel_queues_per_tick),
        [1, 2, 3, 5, 8, usize::MAX]
    );
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::first_attack_grace_ticks),
        [7_200, 3_600, 1_200, 0, 0, 0]
    );
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::max_combat_units),
        [10, 24, 62, 140, 260, usize::MAX]
    );

    let env = load_core_env();
    let map = MapData::flat_industrial(32, 32);
    let mut cfg = MatchConfig::default_skirmish(42, "flat");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    let world = SimWorld::with_world(map.clone(), Arc::clone(&env.registry), 42, 2, cfg);
    let mut snap = world.snapshot();

    for diff in AiDifficulty::ALL {
        let mut cmdr = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(diff);
        assert!(!cmdr.is_due_at(Tick(0)), "Tick(0) must never be due");
        assert!(cmdr.is_due_at(Tick(1)), "first non-zero tick must be due");

        snap.tick = Tick(1);
        let _ = cmdr.tick_with_map(&snap, &env.registry, &[], Some(&map), false);

        let tac_cadence = diff.tactics_cadence_ticks();
        for dt in 1..tac_cadence {
            assert!(
                !cmdr.is_due_at(Tick(1 + dt)),
                "[{diff:?}] must NOT be due at tick {} (next tactics tick {})",
                1 + dt,
                1 + tac_cadence
            );
        }
        assert!(
            cmdr.is_due_at(Tick(1 + tac_cadence)),
            "[{diff:?}] MUST be due at exact tactics cadence tick {}",
            1 + tac_cadence
        );
    }
}

#[test]
fn ordnance_queuing_and_grace_period_home_defense_work() {
    let env = load_core_env();
    let map = MapData::flat_industrial(64, 64);

    for stock_tactics in [false, true] {
        let mut cfg = MatchConfig::default_skirmish(777, "ordnance_test");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.nukes_enabled = true;
        cfg.starting_credits = 40_000;
        let mut world = SimWorld::with_world(map.clone(), Arc::clone(&env.registry), 777, 2, cfg);

        let _ = world.spawn_unit(
            TeamId(0),
            env.ids["core:command_center"],
            Vec2Fx::from_ints(10, 10),
        );
        let silo = world
            .spawn_unit(
                TeamId(0),
                env.ids["core:nuke_launcher"],
                Vec2Fx::from_ints(14, 10),
            )
            .expect("spawn silo");
        let anti = world
            .spawn_unit(
                TeamId(0),
                env.ids["core:anti_nuke_defense"],
                Vec2Fx::from_ints(10, 14),
            )
            .expect("spawn anti-nuke");

        let mut hard = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
        hard.set_stock_tactics(stock_tactics);

        // Step 5,400 ticks so queued anti-nuke (1,429 ticks) and nuke warhead (3,333 ticks)
        // complete in both native and stock-tactics modes!
        for _ in 0..5_400 {
            let now = world.tick();
            let cmds = if hard.is_due_at(now) {
                let snap = world.snapshot();
                hard.tick_with_map(&snap, &env.registry, &[], Some(&map), false)
            } else {
                Vec::new()
            };
            let _ = world.step(&cmds);
        }

        let stored_nukes = world.units().get(silo).map_or(0, |u| u.stored_nukes);
        let stored_anti = world.units().get(anti).map_or(0, |u| u.stored_anti_nukes);
        assert!(
            stored_nukes >= 1,
            "[stock_tactics={stock_tactics}] Hard must queue & produce real stored_nukes > 0, got {stored_nukes}"
        );
        assert!(
            stored_anti >= 1,
            "[stock_tactics={stock_tactics}] Hard must queue & produce real stored_anti_nukes > 0, got {stored_anti}"
        );
    }

    // Verify early grace period holds when safe, but ALWAYS defends home immediately under threat!
    let mut cfg = MatchConfig::default_skirmish(778, "grace_test");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&env.registry), 778, 2, cfg);
    let _ = world.spawn_unit(
        TeamId(0),
        env.ids["core:command_center"],
        Vec2Fx::from_ints(10, 10),
    );
    let _ = world.spawn_unit(TeamId(0), env.ids["core:tank"], Vec2Fx::from_ints(12, 10));
    let _ = world.spawn_unit(TeamId(0), env.ids["core:tank"], Vec2Fx::from_ints(12, 11));
    let _ = world.step(&[]);

    let mut ve = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::VeryEasy);
    let mut snap_safe = world.snapshot();
    snap_safe.tick = Tick(100);
    let cmds_safe = ve.run_tactics_loop_with_map(&snap_safe, &env.registry, Some(&map));
    assert!(
        !cmds_safe.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackMove { .. },
                ..
            }
        )),
        "VeryEasy must NOT attack-move away during early grace when home is safe: {cmds_safe:?}"
    );

    // Spawn an enemy tank right next to Team 0's base -> home defense responds IMMEDIATELY!
    let _ = world.spawn_unit(TeamId(1), env.ids["core:tank"], Vec2Fx::from_ints(18, 10));
    let _ = world.step(&[]);
    let mut snap_threat = world.snapshot();
    snap_threat.tick = Tick(100);
    let cmds_threat = ve.run_tactics_loop_with_map(&snap_threat, &env.registry, Some(&map));
    assert!(
        cmds_threat.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackMove { .. } | PlayerCommand::AttackTarget { .. },
                ..
            }
        )),
        "VeryEasy MUST immediately defend home against threats inside home_radius during grace: {cmds_threat:?}"
    );
}

#[test]
fn land_map_six_tier_offline_difficulty_parity_benchmark() {
    // 36,000 ticks = 10.0 minutes of real 60 Hz gameplay with fog-of-war active & $4,000 start so
    // Hard/VeryHard/Impossible organically earn & build T2/T3 Extractors, T2 Engineers,
    // Experimental Factories, Experimentals, Anti-Nukes (+ stored interceptors), and Nuke Silos
    // (+ completed warheads) with ZERO credit or fog cheats!
    const BENCH_TICKS: u64 = 36_000;
    let env = load_core_env();
    let map = load_map_by_name("dual_ridge.tmx");

    // Run all 6 isolated deterministic worlds in parallel across cores, then print & assert in order.
    let results: Vec<TierMetrics> = std::thread::scope(|s| {
        let handles: Vec<_> = AiDifficulty::ALL
            .into_iter()
            .enumerate()
            .map(|(idx, diff)| {
                let env_ref = &env;
                let map_ref = &map;
                s.spawn(move || {
                    run_solo_progression_match(
                        env_ref,
                        map_ref,
                        diff,
                        false,
                        BENCH_TICKS,
                        0xD0A1_0000 + u64::try_from(idx).unwrap_or(0),
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("join offline parity tier thread"))
            .collect()
    });

    print_metrics_header("dual_ridge.tmx — 6-Tier OFFLINE Failsafe Parity (36,000 ticks = 10m)");
    for m in &results {
        print_metrics_row(m);
    }

    assert_six_tier_land_parity(&results, "offline");
}

#[expect(
    clippy::too_many_lines,
    reason = "asserts complete per-tier parity invariants across all 6 RW difficulties"
)]
fn assert_six_tier_land_parity(results: &[TierMetrics], label: &str) {
    let ve = &results[0];
    let easy = &results[1];
    let med = &results[2];
    let hard = &results[3];
    let vhard = &results[4];
    let imp = &results[5];

    // VeryEasy: gentle caps, T1 only, 2-min early grace.
    assert!(
        ve.extractors <= 2,
        "[{label}] VeryEasy extractors {} > 2",
        ve.extractors
    );
    assert!(
        ve.factories <= 1,
        "[{label}] VeryEasy factories {} > 1",
        ve.factories
    );
    assert!(
        ve.peak_combat_units <= 10,
        "[{label}] VeryEasy peak combat units {} > 10",
        ve.peak_combat_units
    );
    assert_eq!(
        ve.max_tech_tier_reached, 1,
        "[{label}] VeryEasy must stay T1-only, reached T{}",
        ve.max_tech_tier_reached
    );
    assert_eq!(
        ve.upgrades_issued, 0,
        "[{label}] VeryEasy must not upgrade structures"
    );
    assert_eq!(
        ve.offensive_orders_during_grace, 0,
        "[{label}] VeryEasy must respect 2-min attack grace"
    );

    // Easy: T1-T2, <=4 extractors, <=2 factories, <=24 combat units, 1-min grace, upgrades extractors.
    assert!(
        easy.extractors <= 4,
        "[{label}] Easy extractors {} > 4",
        easy.extractors
    );
    assert!(
        easy.factories <= 2,
        "[{label}] Easy factories {} > 2",
        easy.factories
    );
    assert!(
        easy.peak_combat_units <= 24,
        "[{label}] Easy peak combat units {} > 24",
        easy.peak_combat_units
    );
    assert!(
        easy.max_tech_tier_reached <= 2,
        "[{label}] Easy must stay <= T2, reached T{}",
        easy.max_tech_tier_reached
    );
    assert_eq!(
        easy.experimentals_built, 0,
        "[{label}] Easy must not build experimentals"
    );
    assert!(
        easy.upgrades_issued >= 1,
        "[{label}] Easy should upgrade structures when rich"
    );

    // Medium: balanced T1-T3, upgrades extractors/factories, trains T2 engineer, >1 factory.
    assert!(
        med.factories >= 2 && med.factories <= 4,
        "[{label}] Medium expected 2..=4 factories, got {}",
        med.factories
    );
    assert!(
        med.upgrades_issued >= 2,
        "[{label}] Medium should upgrade extractors/factories, got {}",
        med.upgrades_issued
    );
    assert!(
        med.max_tech_tier_reached >= 2,
        "[{label}] Medium must reach >= T2"
    );
    assert!(
        med.peak_combat_units <= 62,
        "[{label}] Medium must respect 62 combat unit cap"
    );
    assert_eq!(
        med.exp_factories, 0,
        "[{label}] Medium must not build Experimental Factory at this difficulty"
    );

    // Hard: fast expansion, T2 engineers, T3 upgrades/economy; Experimentals gated to VeryHard/Impossible
    // (or late-game Hard surplus > 15k ONLY when Loop 3 selects TechRush)!
    assert!(
        hard.upgrades_issued >= 3,
        "[{label}] Hard should upgrade structures, got {}",
        hard.upgrades_issued
    );
    assert!(
        hard.t2_engineers_built >= 1,
        "[{label}] Hard must train >= 1 T2 engineer"
    );
    assert!(
        hard.max_tech_tier_reached >= 2,
        "[{label}] Hard must reach >= T2 (got T{})",
        hard.max_tech_tier_reached
    );

    // VeryHard: Anti-Nuke + interceptors, Experimental Factory + Experimentals!
    assert!(
        vhard.t2_engineers_built >= 1,
        "[{label}] VeryHard must train >= 1 T2 engineer"
    );
    assert!(
        vhard.exp_factories >= 1,
        "[{label}] VeryHard must build >= 1 Experimental Factory"
    );
    assert!(
        vhard.anti_nukes >= 1 && (vhard.stored_anti_nukes > 0 || vhard.anti_nuke_queue_cmds > 0),
        "[{label}] VeryHard must build Anti-Nuke and queue interceptors (anti={}, stored={}, cmds={})",
        vhard.anti_nukes,
        vhard.stored_anti_nukes,
        vhard.anti_nuke_queue_cmds
    );
    assert!(
        vhard.experimentals_built >= 1,
        "[{label}] VeryHard must field >= 1 Experimental superunit"
    );

    // Impossible: uncapped parallel factories, T2 engineers, Fabricators, Anti-Nuke + stored ammo,
    // Experimental Factory + Experimentals, Nuke Silo + stored/queued warhead!
    assert!(
        imp.factories >= 5,
        "[{label}] Impossible must scale >= 5 factories in parallel, got {}",
        imp.factories
    );
    assert!(
        imp.t2_engineers_built >= 1,
        "[{label}] Impossible must train T2 engineers"
    );
    assert!(
        imp.exp_factories >= 1 && imp.experimentals_built >= 1,
        "[{label}] Impossible must build Experimental Factory and field Experimentals (exp_fac={}, exp_units={})",
        imp.exp_factories,
        imp.experimentals_built
    );
    assert!(
        imp.anti_nukes >= 1 && imp.stored_anti_nukes >= 1,
        "[{label}] Impossible must build Anti-Nuke and stock stored_anti_nukes >= 1 (anti={}, stored={})",
        imp.anti_nukes,
        imp.stored_anti_nukes
    );
    assert!(
        imp.nuke_silos >= 1 && (imp.stored_nukes >= 1 || imp.nuke_queue_cmds >= 1),
        "[{label}] Impossible must build Nuke Silo and queue real warheads (silos={}, stored={}, cmds={})",
        imp.nuke_silos,
        imp.stored_nukes,
        imp.nuke_queue_cmds
    );

    // Strict 6-tier monotonic income/sec with meaningful separation between EVERY adjacent tier!
    assert!(
        ve.income_per_sec < easy.income_per_sec
            && easy.income_per_sec < med.income_per_sec
            && med.income_per_sec < hard.income_per_sec
            && hard.income_per_sec < vhard.income_per_sec
            && vhard.income_per_sec < imp.income_per_sec,
        "[{label}] expected strictly monotonic income/sec across all 6 tiers: {:?}",
        results
            .iter()
            .map(|r| (r.difficulty.label(), r.income_per_sec))
            .collect::<Vec<_>>()
    );
    assert!(
        easy.income_per_sec >= ve.income_per_sec + 25
            && med.income_per_sec >= easy.income_per_sec + 30
            && hard.income_per_sec >= med.income_per_sec + 40
            && vhard.income_per_sec >= hard.income_per_sec + 40
            && imp.income_per_sec >= vhard.income_per_sec + 150,
        "[{label}] expected meaningful income separation between EVERY adjacent tier (no Hard≈VH collapse): {:?}",
        results
            .iter()
            .map(|r| (r.difficulty.label(), r.income_per_sec))
            .collect::<Vec<_>>()
    );

    // Strict 6-tier monotonic army power across ALL tiers (`VE < Easy < Med < Hard < VH < Imp`)!
    assert!(
        ve.army_power < easy.army_power
            && easy.army_power < med.army_power
            && med.army_power < hard.army_power
            && hard.army_power < vhard.army_power
            && vhard.army_power < imp.army_power,
        "[{label}] expected strictly monotonic army power across all 6 tiers (VE < Easy < Med < Hard < VH < Imp): {:?}",
        results
            .iter()
            .map(|r| (r.difficulty.label(), r.army_power, r.combat_units_alive))
            .collect::<Vec<_>>()
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies archipelago_eight.tmx naval/air/hover adaptation and live two-island transport drop"
)]
fn island_map_archipelago_adaptation_and_real_transport_drop() {
    let env = load_core_env();
    let island_map = load_map_by_name("archipelago_eight.tmx");

    // Part A: 6,000 ticks on `maps/archipelago_eight.tmx` for Medium & Hard (native and stock tactics).
    print_metrics_header("archipelago_eight.tmx — Island Map Adaptation (6,000 ticks = 100s)");
    for (diff, stock_tactics, seed) in [
        (AiDifficulty::Medium, false, 0x151A_0001),
        (AiDifficulty::Hard, false, 0x151A_0002),
        (AiDifficulty::Hard, true, 0x151A_0003),
    ] {
        let m = run_solo_progression_match(&env, &island_map, diff, stock_tactics, 6_000, seed);
        print_metrics_row(&m);
        println!(
            "   -> naval_fac={} air_fac={} air_naval_hover_units={} transports={}",
            m.naval_factories, m.air_factories, m.air_naval_hover_units, m.transports_built
        );
        assert!(
            m.naval_factories >= 1 || m.air_factories >= 1,
            "[{diff:?} stock_tactics={stock_tactics}] island map MUST build Naval Shipyard and/or Air Factory (naval={}, air={})",
            m.naval_factories,
            m.air_factories
        );
        assert!(
            m.air_naval_hover_units >= 2,
            "[{diff:?} stock_tactics={stock_tactics}] island map MUST produce >= 2 air/naval/hover combat units, got {}",
            m.air_naval_hover_units
        );
    }

    // Part B: Deterministic 2-island DeepWater channel proving real `LoadTransport` + `UnloadTransport`!
    let mut two_islands = MapData::new(48, 32, TerrainKind::DeepWater)
        .with_name("two_island_drop_test")
        .with_biome(BiomeKind::DarkArchipelago);
    // West island (x = 4..=14, y = 8..=22)
    for y in 8..=22 {
        for x in 4..=14 {
            let _ = two_islands.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }
    // East island (x = 32..=42, y = 8..=22) — separated by 17 tiles of DeepWater!
    for y in 8..=22 {
        for x in 32..=42 {
            let _ = two_islands.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }

    {
        let mut cfg = MatchConfig::default_skirmish(0x74A1_5907, "two_island_drop_test");
        cfg.biome = BiomeKind::DarkArchipelago;
        cfg.set_fog_mode(rw_types::FogMode::Los);
        let mut world = SimWorld::with_world(
            two_islands.clone(),
            Arc::clone(&env.registry),
            cfg.seed,
            2,
            cfg,
        );

        let _ = world.spawn_unit(
            TeamId(0),
            env.ids["core:command_center"],
            Vec2Fx::from_ints(7, 15),
        );
        let dropship = world
            .spawn_unit(
                TeamId(0),
                env.ids["core:dropship"],
                Vec2Fx::from_ints(10, 15),
            )
            .expect("spawn dropship");
        let tank1 = world
            .spawn_unit(TeamId(0), env.ids["core:tank"], Vec2Fx::from_ints(11, 14))
            .expect("spawn tank1");
        let tank2 = world
            .spawn_unit(TeamId(0), env.ids["core:tank"], Vec2Fx::from_ints(11, 16))
            .expect("spawn tank2");
        // Fair friendly air scout revealing the east island (offset north of the drop zone so
        // air-to-air separation never impedes the dropship's landing approach!).
        let _ = world.spawn_unit(
            TeamId(0),
            env.ids["core:spy_drone"],
            Vec2Fx::from_ints(36, 10),
        );
        let _ = world.spawn_unit(
            TeamId(1),
            env.ids["core:extractor_t1"],
            Vec2Fx::from_ints(37, 15),
        );

        let mut commander =
            AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);

        let mut saw_load = false;
        let mut saw_embarked = false;
        let mut saw_unload = false;
        let mut landed_on_east_island = false;

        for _ in 0..2_400 {
            let now = world.tick();
            let mut step_cmds = Vec::new();
            if now.0 > 0 && (now.0 - 1).is_multiple_of(AiDifficulty::Hard.tactics_cadence_ticks()) {
                let snap = world.snapshot();
                let out =
                    commander.run_tactics_loop_with_map(&snap, &env.registry, Some(&two_islands));
                for c in &out {
                    match c {
                        SimCommand::Player {
                            command: PlayerCommand::LoadTransport { .. },
                            ..
                        } => saw_load = true,
                        SimCommand::Player {
                            command: PlayerCommand::UnloadTransport { .. },
                            ..
                        } => saw_unload = true,
                        _ => {}
                    }
                }
                step_cmds.extend(out);
            }
            let _ = world.step(&step_cmds);

            if world
                .units()
                .get(dropship)
                .is_some_and(|u| !u.passengers.is_empty())
            {
                saw_embarked = true;
            }
            for tid in [tank1, tank2] {
                if let Some(t) = world.units().get(tid)
                    && !t.is_embarked()
                    && t.pos.x >= Fixed::from_int(30)
                {
                    landed_on_east_island = true;
                }
            }
            if saw_load && saw_embarked && saw_unload && landed_on_east_island {
                break;
            }
        }

        assert!(saw_load, "expected LoadTransport command");
        assert!(
            saw_embarked,
            "expected tanks to physically embark into dropship"
        );
        assert!(
            saw_unload,
            "expected UnloadTransport command across DeepWater"
        );
        assert!(
            landed_on_east_island,
            "expected embarked tanks to disembark onto the east island! dropship={:?} tank1={:?} tank2={:?}",
            world
                .units()
                .get(dropship)
                .map(|u| (u.pos, u.passengers.len(), &u.order)),
            world
                .units()
                .get(tank1)
                .map(|u| (u.pos, u.is_embarked(), &u.order)),
            world
                .units()
                .get(tank2)
                .map(|u| (u.pos, u.is_embarked(), &u.order)),
        );
    }
}

fn run_head_to_head(
    env: &CoreEnv,
    map: &MapData,
    diff_a: AiDifficulty,
    diff_b: AiDifficulty,
    max_ticks: u64,
    seed: u64,
) -> (Option<TeamId>, u64, u64, i32, i32, u64) {
    let mut cfg = MatchConfig::default_skirmish(seed, &map.name);
    cfg.biome = map.biome;
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.nukes_enabled = true;
    cfg.starting_credits = 4_000;
    cfg.team_income_multiplier_pct
        .insert(TeamId(0).0, diff_a.income_multiplier_pct());
    cfg.team_income_multiplier_pct
        .insert(TeamId(1).0, diff_b.income_multiplier_pct());

    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&env.registry), seed, 2, cfg);
    let opening = world.spawn_match_starting_units();
    assert!(opening.is_ok(), "{opening:?}");

    let mut cmd_a = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(diff_a);
    let mut cmd_b = AiCommander::new(TeamId(1), PlayerId(1)).with_difficulty(diff_b);
    let resource_nodes = map.resource_nodes.clone();

    let mut winner = None;
    let mut end_tick = max_ticks;

    for _ in 0..max_ticks {
        let now = world.tick();
        let due_a = cmd_a.is_due_at(now);
        let due_b = cmd_b.is_due_at(now);
        let mut step_cmds = Vec::new();
        if due_a || due_b {
            let snap = world.snapshot();
            if due_a {
                step_cmds.extend(cmd_a.tick_with_map(
                    &snap,
                    &env.registry,
                    &resource_nodes,
                    Some(map),
                    false,
                ));
            }
            if due_b {
                step_cmds.extend(cmd_b.tick_with_map(
                    &snap,
                    &env.registry,
                    &resource_nodes,
                    Some(map),
                    false,
                ));
            }
        }
        let _ = world.step(&step_cmds);

        if now.0 > 0 && now.0.is_multiple_of(120) {
            let a_alive = world
                .units()
                .dense_slice()
                .iter()
                .any(|u| u.team == TeamId(0));
            let b_alive = world
                .units()
                .dense_slice()
                .iter()
                .any(|u| u.team == TeamId(1));
            if a_alive && !b_alive {
                winner = Some(TeamId(0));
                end_tick = now.0;
                break;
            }
            if b_alive && !a_alive {
                winner = Some(TeamId(1));
                end_tick = now.0;
                break;
            }
        }
    }

    let power_for = |team: TeamId| -> u64 {
        world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.team == team)
            .map(|u| {
                let cost = world.unit_profile(u.unit_type).cumulative_cost.max(100);
                u64::try_from(cost).unwrap_or(100)
            })
            .sum()
    };
    (
        winner,
        power_for(TeamId(0)),
        power_for(TeamId(1)),
        world.team_income_per_sec(TeamId(0)),
        world.team_income_per_sec(TeamId(1)),
        end_tick,
    )
}

#[test]
fn head_to_head_impossible_beats_medium_and_medium_beats_very_easy() {
    let env = load_core_env();
    let map = load_map_by_name("dual_ridge.tmx");

    let ((w1, p_imp, p_med, inc_imp, inc_med, t1), (w2, p_m2, p_ve, inc_m2, inc_ve, t2)) =
        std::thread::scope(|s| {
            let h1 = s.spawn(|| {
                run_head_to_head(
                    &env,
                    &map,
                    AiDifficulty::Impossible,
                    AiDifficulty::Medium,
                    18_000,
                    0xBEEF_0001,
                )
            });
            let h2 = s.spawn(|| {
                run_head_to_head(
                    &env,
                    &map,
                    AiDifficulty::Medium,
                    AiDifficulty::VeryEasy,
                    18_000,
                    0xBEEF_0002,
                )
            });
            (
                h1.join().expect("join H2H 1"),
                h2.join().expect("join H2H 2"),
            )
        });

    println!(
        "\n[H2H 1] Impossible vs Medium (ended tick {t1}): winner={w1:?} | power={p_imp} vs {p_med} | income={inc_imp}/s vs {inc_med}/s"
    );
    assert!(
        w1 == Some(TeamId(0))
            || (w1.is_none() && p_imp >= p_med.saturating_mul(2) && inc_imp > inc_med),
        "Impossible MUST decisively beat Medium: winner={w1:?}, power={p_imp} vs {p_med}, income={inc_imp} vs {inc_med}"
    );

    println!(
        "[H2H 2] Medium vs VeryEasy (ended tick {t2}): winner={w2:?} | power={p_m2} vs {p_ve} | income={inc_m2}/s vs {inc_ve}/s"
    );
    assert!(
        w2 == Some(TeamId(0))
            || (w2.is_none() && p_m2 >= p_ve.saturating_mul(2) && inc_m2 > inc_ve),
        "Medium MUST decisively beat VeryEasy: winner={w2:?}, power={p_m2} vs {p_ve}, income={inc_m2} vs {inc_ve}"
    );
}

#[test]
fn head_to_head_hard_beats_medium_and_very_hard_beats_hard() {
    let env = load_core_env();
    let map = load_map_by_name("dual_ridge.tmx");

    let ((w3, p_hard, p_med, inc_hard, inc_med, t3), (w4, p_vh, p_h2, inc_vh, inc_h2, t4)) =
        std::thread::scope(|s| {
            let h3 = s.spawn(|| {
                run_head_to_head(
                    &env,
                    &map,
                    AiDifficulty::Hard,
                    AiDifficulty::Medium,
                    24_000,
                    0xBEEF_0003,
                )
            });
            let h4 = s.spawn(|| {
                run_head_to_head(
                    &env,
                    &map,
                    AiDifficulty::VeryHard,
                    AiDifficulty::Hard,
                    24_000,
                    0xBEEF_0004,
                )
            });
            (
                h3.join().expect("join H2H Hard vs Medium"),
                h4.join().expect("join H2H VeryHard vs Hard"),
            )
        });

    println!(
        "\n[H2H 3] Hard vs Medium (ended tick {t3}): winner={w3:?} | power={p_hard} vs {p_med} | income={inc_hard}/s vs {inc_med}/s"
    );
    assert!(
        w3 == Some(TeamId(0)) || (w3.is_none() && p_hard > p_med && inc_hard > inc_med),
        "Hard MUST decisively outperform Medium: winner={w3:?}, power={p_hard} vs {p_med}, income={inc_hard} vs {inc_med}"
    );

    println!(
        "[H2H 4] VeryHard vs Hard (ended tick {t4}): winner={w4:?} | power={p_vh} vs {p_h2} | income={inc_vh}/s vs {inc_h2}/s"
    );
    assert!(
        w4 == Some(TeamId(0)) || (w4.is_none() && p_vh > p_h2 && inc_vh > inc_h2),
        "VeryHard MUST decisively outperform Hard: winner={w4:?}, power={p_vh} vs {p_h2}, income={inc_vh} vs {inc_h2}"
    );
}

#[test]
fn stock_tactics_multi_tier_progression_parity() {
    // 7,200 ticks = 2.0 minutes of real 60 Hz gameplay with fog-of-war active in stock tactics
    // mode across VeryEasy, Medium, Hard, and Impossible, verifying real expansion, army buildup,
    // income-scaled progression, and Impossible escalation separation.
    const STOCK_TICKS: u64 = 7_200;
    let env = load_core_env();
    let map = load_map_by_name("dual_ridge.tmx");

    let tiers = [
        AiDifficulty::VeryEasy,
        AiDifficulty::Medium,
        AiDifficulty::Hard,
        AiDifficulty::Impossible,
    ];
    let results: Vec<TierMetrics> = std::thread::scope(|s| {
        let handles: Vec<_> = tiers
            .into_iter()
            .enumerate()
            .map(|(idx, diff)| {
                let env_ref = &env;
                let map_ref = &map;
                s.spawn(move || {
                    run_solo_progression_match(
                        env_ref,
                        map_ref,
                        diff,
                        true,
                        STOCK_TICKS,
                        0x570C_0000 + u64::try_from(idx).unwrap_or(0),
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("join stock tactics tier thread"))
            .collect()
    });

    print_metrics_header("dual_ridge.tmx — Stock Tactics Progression (7,200 ticks = 2m)");
    for m in &results {
        print_metrics_row(m);
    }

    let ve = &results[0];
    let med = &results[1];
    let hard = &results[2];
    let imp = &results[3];

    assert!(
        ve.factories >= 1 && med.factories >= 1 && hard.factories >= 1 && imp.factories >= 2,
        "all stock tactics tiers must build factories"
    );
    assert!(
        med.income_per_sec > ve.income_per_sec
            && hard.income_per_sec > med.income_per_sec
            && imp.income_per_sec > hard.income_per_sec,
        "stock tactics income must scale strictly with tier: ve={} med={} hard={} imp={}",
        ve.income_per_sec,
        med.income_per_sec,
        hard.income_per_sec,
        imp.income_per_sec
    );
    assert!(
        imp.peak_combat_units >= med.peak_combat_units && imp.army_power > med.army_power,
        "Impossible stock tactics must out-produce Medium: imp(peak={}, pwr={}) vs med(peak={}, pwr={})",
        imp.peak_combat_units,
        imp.army_power,
        med.peak_combat_units,
        med.army_power
    );
}
