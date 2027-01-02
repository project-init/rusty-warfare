//! 5,000-unit active movement & combat performance benchmarks for `rw-sim`.
//!
//! Run in release mode to enforce the okay-machine `p99 tick < 8 ms` budget:
//! `cargo test --release -p rw-sim --test bench_5k --locked --offline -- --test-threads=1 --nocapture`

#![expect(clippy::expect_used, reason = "benchmark fixture setup must succeed")]

use std::{
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld, UnitOrder, default_cyberpunk_registry, unit_ids};
use rw_types::{
    BakedRegistry, Formation, MatchConfig, OrderId, PERF_BUDGETS, PlayerCommand, PlayerId,
    RoutePolicy, TeamId, TerrainKind, TilePos, Vec2Fx,
};

fn bench_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn core_registry() -> &'static Arc<BakedRegistry> {
    static CORE: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    CORE.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("load shipped core mod registry")
                .registry,
        )
    })
}

#[expect(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "integration benchmark measures host wall-clock tick latency outside deterministic sim kernel"
)]
fn measure_tick_metrics_us(world: &mut SimWorld) -> (u64, usize, usize) {
    let start = std::time::Instant::now();
    let ev = world.step(&[]);
    let elapsed = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
    (elapsed, ev.shots.len(), ev.deaths.len())
}

#[expect(
    clippy::cast_precision_loss,
    reason = "wall-clock microseconds fit well within 52-bit f64 mantissa for diagnostic output"
)]
fn us_to_ms(us: u64) -> f64 {
    us as f64 / 1_000.0
}

#[test]
fn bench_5000_active_units_movement_and_combat_p99_under_8ms() {
    let _guard = bench_lock();
    let map = MapData::flat_industrial(128, 128);
    let mut cfg = MatchConfig::default_skirmish(0x5000_2077, "bench_5k_arena");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    let reg = Arc::new(default_cyberpunk_registry());
    let mut world = SimWorld::with_world(map, reg, 0x5000_2077, 2, cfg);

    // Spawn 5,000 active combat units (2,500 per team) facing each other across the center.
    let mut team0_units = Vec::with_capacity(2_500);
    let mut team1_units = Vec::with_capacity(2_500);

    for i in 0..2_500_i16 {
        let col = i % 25;
        let row = i / 25; // 0..100
        let pos0 = Vec2Fx::from_ints(10 + col * 2, 14 + row);
        let pos1 = Vec2Fx::from_ints(118 - col * 2, 14 + row);
        let utype = if i % 5 == 0 {
            unit_ids::GUNSHIP
        } else if i % 4 == 0 {
            unit_ids::HOVER_TANK
        } else {
            unit_ids::TANK
        };
        team0_units.push(world.spawn_unit(TeamId(0), utype, pos0).unwrap());
        team1_units.push(world.spawn_unit(TeamId(1), utype, pos1).unwrap());
    }
    assert_eq!(
        world.units().len(),
        usize::try_from(PERF_BUDGETS.stress_unit_count).unwrap()
    );

    // Issue synthetic MoveSquad orders across the center with the compiled test registry.
    let _ = world.step(&[
        SimCommand::MoveSquad {
            team: TeamId(0),
            order_id: OrderId(1),
            squad_id: None,
            units: team0_units,
            destination: Vec2Fx::from_ints(72, 64),
            policy: RoutePolicy::Direct,
            formation: Formation::Default,
            queued: false,
        },
        SimCommand::MoveSquad {
            team: TeamId(1),
            order_id: OrderId(2),
            squad_id: None,
            units: team1_units,
            destination: Vec2Fx::from_ints(56, 64),
            policy: RoutePolicy::Direct,
            formation: Formation::Default,
            queued: false,
        },
    ]);

    // Warm up flowfield cache & spatial grid.
    world.step_ticks(15);

    // Measure 300 active ticks (5 full seconds at 60 Hz) in release under movement + combat load.
    let sample_count = if cfg!(debug_assertions) { 10 } else { 300 };
    let mut samples_us = Vec::with_capacity(sample_count);
    let mut total_shots = 0_usize;
    let mut total_deaths = 0_usize;
    for _ in 0..sample_count {
        let (elapsed, shots, deaths) = measure_tick_metrics_us(&mut world);
        total_shots += shots;
        total_deaths += deaths;
        samples_us.push(elapsed);
    }

    samples_us.sort_unstable();
    let p50_us = samples_us[samples_us.len() / 2];
    let p95_us = samples_us[(samples_us.len() * 95) / 100];
    let p99_idx = ((samples_us.len() * 99) / 100).min(samples_us.len() - 1);
    let p99_us = samples_us[p99_idx];
    let max_us = *samples_us.last().unwrap();
    let mean_us = samples_us.iter().copied().sum::<u64>() / (samples_us.len() as u64);

    eprintln!(
        "bench_5k ({} live units, {} shots, {} deaths, {} ticks): mean={:.2}ms p50={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms (budget p99 < {}ms)",
        world.units().len(),
        total_shots,
        total_deaths,
        sample_count,
        us_to_ms(mean_us),
        us_to_ms(p50_us),
        us_to_ms(p95_us),
        us_to_ms(p99_us),
        us_to_ms(max_us),
        PERF_BUDGETS.p99_sim_tick_ms
    );

    // Enforce active combat engagement and strict `< 8 ms` p99 tick budget in release builds!
    #[cfg(not(debug_assertions))]
    {
        assert!(
            total_shots >= 500 && total_deaths > 0,
            "P2CM-026: bench_5k must measure active combat (shots={total_shots}, deaths={total_deaths})"
        );
        let budget_us = u64::from(PERF_BUDGETS.p99_sim_tick_ms) * 1_000;
        assert!(
            p99_us < budget_us,
            "5,000-unit p99 tick latency ({:.2} ms) exceeded budget ({} ms)",
            us_to_ms(p99_us),
            PERF_BUDGETS.p99_sim_tick_ms
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "W07/W08 stock 5,000-unit AttackMove setup, order verification, and latency gate"
)]
fn bench_5000_stock_attack_move_p99_under_8ms() {
    let _guard = bench_lock();
    let reg = Arc::clone(core_registry());
    let tank_proto = reg.unit_by_code_name("tank").expect("core tank");
    assert_eq!(
        tank_proto.max_hp, 210,
        "W07: benchmark must exercise shipped core Tank (210 HP), not compiled test fixture"
    );
    let hover_id = reg
        .unit_by_code_name("hovertank")
        .expect("core hovertank")
        .id;
    let gunship_id = reg.unit_by_code_name("gunship").expect("core gunship").id;
    let tank_id = tank_proto.id;

    let map = MapData::flat_industrial(128, 128);
    let mut cfg = MatchConfig::default_skirmish(0x5000_2078, "bench_5k_stock_attack_move");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    let mut world = SimWorld::with_world(map, reg, 0x5000_2078, 2, cfg);

    let mut team0_units = Vec::with_capacity(2_500);
    let mut team1_units = Vec::with_capacity(2_500);
    for i in 0..2_500_i16 {
        let col = i % 25;
        let row = i / 25;
        let pos0 = Vec2Fx::from_ints(10 + col * 2, 14 + row);
        let pos1 = Vec2Fx::from_ints(118 - col * 2, 14 + row);
        let utype = if i % 5 == 0 {
            gunship_id
        } else if i % 4 == 0 {
            hover_id
        } else {
            tank_id
        };
        team0_units.push(world.spawn_unit(TeamId(0), utype, pos0).unwrap());
        team1_units.push(world.spawn_unit(TeamId(1), utype, pos1).unwrap());
    }
    assert_eq!(
        world.units().len(),
        usize::try_from(PERF_BUDGETS.stress_unit_count).unwrap()
    );

    // W07: Issue real PlayerCommand::AttackMove on both sides and assert resulting orders before timing.
    let cmd0 = SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackMove {
            order_id: OrderId(1),
            units: team0_units.clone(),
            destination: Vec2Fx::from_ints(72, 64),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    };
    let cmd1 = SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::AttackMove {
            order_id: OrderId(2),
            units: team1_units.clone(),
            destination: Vec2Fx::from_ints(56, 64),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    };
    let _ = world.step(&[cmd0, cmd1]);

    let attack_move_t0 = team0_units
        .iter()
        .filter(|&&id| {
            world
                .unit(id)
                .is_some_and(|u| matches!(u.order, UnitOrder::AttackMove { .. }))
        })
        .count();
    let attack_move_t1 = team1_units
        .iter()
        .filter(|&&id| {
            world
                .unit(id)
                .is_some_and(|u| matches!(u.order, UnitOrder::AttackMove { .. }))
        })
        .count();
    let plain_move = team0_units
        .iter()
        .chain(team1_units.iter())
        .filter(|&&id| {
            world
                .unit(id)
                .is_some_and(|u| matches!(u.order, UnitOrder::Move { .. }))
        })
        .count();
    assert_eq!(
        attack_move_t0, 2_500,
        "W07: all 2,500 team 0 units must have AttackMove"
    );
    assert_eq!(
        attack_move_t1, 2_500,
        "W07: all 2,500 team 1 units must have AttackMove"
    );
    assert_eq!(plain_move, 0, "W07: zero units may fall back to plain Move");

    // Warm up flowfield cache & spatial grid.
    world.step_ticks(15);

    let sample_count = if cfg!(debug_assertions) { 10 } else { 300 };
    let mut samples_us = Vec::with_capacity(sample_count);
    let mut total_shots = 0_usize;
    let mut total_deaths = 0_usize;
    for _ in 0..sample_count {
        let (elapsed, shots, deaths) = measure_tick_metrics_us(&mut world);
        total_shots += shots;
        total_deaths += deaths;
        samples_us.push(elapsed);
    }

    samples_us.sort_unstable();
    let p50_us = samples_us[samples_us.len() / 2];
    let p95_us = samples_us[(samples_us.len() * 95) / 100];
    let p99_idx = ((samples_us.len() * 99) / 100).min(samples_us.len() - 1);
    let p99_us = samples_us[p99_idx];
    let max_us = *samples_us.last().unwrap();
    let mean_us = samples_us.iter().copied().sum::<u64>() / (samples_us.len() as u64);

    eprintln!(
        "bench_5k_stock_attack_move ({} live units, {} shots, {} deaths, {} ticks): mean={:.2}ms p50={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms (budget p99 < {}ms)",
        world.units().len(),
        total_shots,
        total_deaths,
        sample_count,
        us_to_ms(mean_us),
        us_to_ms(p50_us),
        us_to_ms(p95_us),
        us_to_ms(p99_us),
        us_to_ms(max_us),
        PERF_BUDGETS.p99_sim_tick_ms
    );

    #[cfg(not(debug_assertions))]
    {
        assert!(
            total_shots >= 500,
            "P2CM-026/W07: 5,000-unit stock AttackMove benchmark must sustain active combat (shots={total_shots}, deaths={total_deaths})"
        );
        let budget_us = u64::from(PERF_BUDGETS.p99_sim_tick_ms) * 1_000;
        assert!(
            p99_us < budget_us,
            "5,000-unit stock AttackMove p99 tick latency ({:.2} ms) exceeded budget ({} ms)",
            us_to_ms(p99_us),
            PERF_BUDGETS.p99_sim_tick_ms
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "P2CM-026 mixed-arms 5,000-unit obstacle-map benchmark exercises cliffs, bridges, buildings, splash, homing, beams, shields, laser defense, and multi-turret units"
)]
fn bench_5000_mixed_arms_obstacle_map_p99_under_8ms() {
    let _guard = bench_lock();
    let reg = Arc::clone(core_registry());
    let uid = |name: &str| reg.unit_by_code_name(name).expect(name).id;
    let roster = [
        uid("tank"),
        uid("heavy_tank"),
        uid("hovertank"),
        uid("gunship"),
        uid("artillery"),
        uid("aa_missile_tank"),
        uid("laser_tank"),
        uid("mammoth_tank"),
    ];
    let laser_def_id = uid("laser_defense_t1");
    let turret_t2_id = uid("turret_t2");
    let spider_id = uid("modular_spider");

    // 128x128 obstacle map with central river, 3 wide bridges, and flanking cliff ridges.
    let mut map = MapData::flat_industrial(128, 128);
    for y in 0..128_i32 {
        for x in 62..=65_i32 {
            let is_bridge =
                (24..=36).contains(&y) || (58..=70).contains(&y) || (92..=104).contains(&y);
            let kind = if is_bridge {
                TerrainKind::Bridge
            } else {
                TerrainKind::DeepWater
            };
            let _ = map.set_tile(TilePos::new(x, y), kind);
        }
    }
    for y in 42..=52_i32 {
        for x in 54..=56_i32 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::MegastructureCliff);
        }
        for x in 71..=73_i32 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::MegastructureCliff);
        }
    }

    let mut cfg = MatchConfig::default_skirmish(0x5000_2079, "bench_5k_mixed_obstacle");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    let mut world = SimWorld::with_world(map, reg, 0x5000_2079, 2, cfg);

    // Defensive structures + 2 Modular Spiders near the bridges.
    for &by in &[30_i32, 64, 98] {
        let _ = world.spawn_unit(
            TeamId(0),
            laser_def_id,
            world.structure_position(laser_def_id, TilePos::new(58, by)),
        );
        let _ = world.spawn_unit(
            TeamId(1),
            laser_def_id,
            world.structure_position(laser_def_id, TilePos::new(69, by)),
        );
        let _ = world.spawn_unit(
            TeamId(0),
            turret_t2_id,
            world.structure_position(turret_t2_id, TilePos::new(59, by + 3)),
        );
        let _ = world.spawn_unit(
            TeamId(1),
            turret_t2_id,
            world.structure_position(turret_t2_id, TilePos::new(68, by + 3)),
        );
    }
    let _ = world.spawn_unit(TeamId(0), spider_id, Vec2Fx::from_ints(56, 64));
    let _ = world.spawn_unit(TeamId(1), spider_id, Vec2Fx::from_ints(71, 64));

    let fixed_count = world.units().len();
    let per_team_mobile =
        (usize::try_from(PERF_BUDGETS.stress_unit_count).unwrap() - fixed_count) / 2;
    let mut team0_units = Vec::with_capacity(per_team_mobile);
    let mut team1_units = Vec::with_capacity(per_team_mobile);
    for i in 0..per_team_mobile {
        let i16_val = i16::try_from(i).unwrap();
        let col = i16_val % 25;
        let row = i16_val / 25;
        let pos0 = Vec2Fx::from_ints(8 + col * 2, 14 + row);
        let pos1 = Vec2Fx::from_ints(119 - col * 2, 14 + row);
        let utype = roster[i % roster.len()];
        team0_units.push(world.spawn_unit(TeamId(0), utype, pos0).unwrap());
        team1_units.push(world.spawn_unit(TeamId(1), utype, pos1).unwrap());
    }
    assert_eq!(
        world.units().len(),
        usize::try_from(PERF_BUDGETS.stress_unit_count).unwrap()
    );

    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackMove {
                order_id: OrderId(1),
                units: team0_units,
                destination: Vec2Fx::from_ints(74, 64),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::AttackMove {
                order_id: OrderId(2),
                units: team1_units,
                destination: Vec2Fx::from_ints(53, 64),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);

    // Warm up flowfields and let frontlines collide across the river bridges.
    world.step_ticks(30);

    let sample_count = if cfg!(debug_assertions) { 10 } else { 300 };
    let mut samples_us = Vec::with_capacity(sample_count);
    let mut total_shots = 0_usize;
    let mut total_deaths = 0_usize;
    for _ in 0..sample_count {
        let (elapsed, shots, deaths) = measure_tick_metrics_us(&mut world);
        total_shots += shots;
        total_deaths += deaths;
        samples_us.push(elapsed);
    }

    samples_us.sort_unstable();
    let p50_us = samples_us[samples_us.len() / 2];
    let p95_us = samples_us[(samples_us.len() * 95) / 100];
    let p99_idx = ((samples_us.len() * 99) / 100).min(samples_us.len() - 1);
    let p99_us = samples_us[p99_idx];
    let max_us = *samples_us.last().unwrap();
    let mean_us = samples_us.iter().copied().sum::<u64>() / (samples_us.len() as u64);

    eprintln!(
        "bench_5k_mixed_arms_obstacle ({} live units, {} shots, {} deaths, {} ticks): mean={:.2}ms p50={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms (budget p99 < {}ms)",
        world.units().len(),
        total_shots,
        total_deaths,
        sample_count,
        us_to_ms(mean_us),
        us_to_ms(p50_us),
        us_to_ms(p95_us),
        us_to_ms(p99_us),
        us_to_ms(max_us),
        PERF_BUDGETS.p99_sim_tick_ms
    );

    #[cfg(not(debug_assertions))]
    {
        assert!(
            total_shots >= 500 && total_deaths > 0,
            "P2CM-026: mixed-arms obstacle benchmark must engage in sustained combat (shots={total_shots}, deaths={total_deaths})"
        );
        let budget_us = u64::from(PERF_BUDGETS.p99_sim_tick_ms) * 1_000;
        assert!(
            p99_us < budget_us,
            "5,000-unit mixed-arms obstacle p99 tick latency ({:.2} ms) exceeded budget ({} ms)",
            us_to_ms(p99_us),
            PERF_BUDGETS.p99_sim_tick_ms
        );
    }
}
