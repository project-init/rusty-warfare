//! Pass 4 Wave 4.2B AI regressions covering `P4AH-002`, `P4AH-003`, `P4AH-004`, `P4AH-006`,
//! `P4AH-007`, `P4AH-008`, and `P4AH-012`.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use rw_ai::{
    AiCommander, AiDifficulty, MAX_MICRO_ASSIST_BATCH_CANDIDATES, MicroAssist, MoveOrderRequest,
    SmartPathAdvisor, SquadComposition, SquadTacticalContext, TransitAmbushCheck,
};
use rw_modding::ModLoader;
use rw_sim::{
    AiDirective, MapData, MapScenario, PathingEngine, ScenarioTeamInfo, SimCommand, SimWorld,
    ThreatSource,
};
use rw_types::{
    AiPosture, BakedRegistry, Fixed, FogMode, MatchConfig, MoveDomain, OrderId, PlayerCommand,
    PlayerId, SquadId, TargetPriority, TeamId, TerrainKind, Tick, TilePos, UnitId, Vec2Fx,
};

#[expect(
    clippy::expect_used,
    reason = "integration test helper fails cleanly if mods/core cannot load"
)]
fn core_registry() -> Arc<BakedRegistry> {
    let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
    Arc::new(
        ModLoader::new()
            .load_directory(&mods_dir)
            .expect("mods/core must load")
            .registry,
    )
}

/// `P4AH-002`: Trapped damaged candidates cannot cause unbounded BFS scans in `MicroAssist`,
/// precomputed safe anchors stay deterministic and fast at high unit counts, and reachable
/// damaged units are still pulled to safety when trapped units sit ahead of them in the pool.
#[test]
#[allow(clippy::too_many_lines)]
fn p4ah002_micro_assist_caps_evaluated_candidates_and_precomputes_safe_anchors() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;

    let mut map = MapData::flat_industrial(96, 96);
    // Create 100 1x1 land cells surrounded completely by DeepWater in `(10..=30, 10..=30)` so
    // land builders trapped on them have zero passable neighboring retreat tiles.
    for y in 9..=31 {
        for x in 9..=31 {
            let is_prison_cell = (10..=28).contains(&x)
                && (10..=28).contains(&y)
                && (x - 10) % 2 == 0
                && (y - 10) % 2 == 0;
            if !is_prison_cell {
                let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
    }

    let mut cfg = MatchConfig::default_skirmish(42_002, "p4ah002");
    cfg.set_fog_mode(FogMode::None);
    cfg.unit_cap_per_team = 2_000;
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 42_002, 2, cfg);

    // Safe rear Command Center + friendly units far from enemy cluster.
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(82, 82));
    for i in 0..80_i16 {
        let _ = w.spawn_unit(
            TeamId(0),
            tank_ty,
            Vec2Fx::from_ints(68 + (i % 16), 70 + (i / 16)),
        );
    }

    // 100 trapped fragile builders on isolated 1x1 water-locked tiles + 20 reachable builders.
    let mut trapped_ids = Vec::new();
    for i in 0..100_i16 {
        if let Some(id) = w.spawn_unit(
            TeamId(0),
            builder_ty,
            Vec2Fx::from_ints(10 + (i % 10) * 2, 10 + (i / 10) * 2),
        ) {
            trapped_ids.push(id);
        }
    }
    let mut reachable_ids = Vec::new();
    for i in 0..20_i16 {
        if let Some(id) = w.spawn_unit(
            TeamId(0),
            builder_ty,
            Vec2Fx::from_ints(42 + (i % 10), 46 + (i / 10)),
        ) {
            reachable_ids.push(id);
        }
    }

    // 250 visible enemies near the front so naive `O(C × F × E)` would perform millions of checks.
    for i in 0..250_i16 {
        let _ = w.spawn_unit(
            TeamId(1),
            tank_ty,
            Vec2Fx::from_ints(38 + (i % 25), 28 + (i / 25)),
        );
    }
    w.step_ticks(1);

    let base_snap = w.snapshot();
    let mut micro = MicroAssist::new(TeamId(0), true).with_owner(PlayerId(0));
    micro.observe_damage_tick(&base_snap);

    // Damage ALL 100 trapped builders heavily (`-80` HP) and the 20 reachable builders (`-40` HP).
    // Even with 100 trapped units at the front of the priority queue, evaluation is hard-capped
    // so the sweep stays fast and deterministic.
    let mut trapped_snap = base_snap.clone();
    trapped_snap.tick = Tick(30);
    for u in &mut trapped_snap.units {
        if trapped_ids.contains(&u.id) {
            u.hp = (u.hp - 80).max(1);
        }
    }
    let start = Instant::now();
    let trapped_actions =
        micro.evaluate_with_map(&trapped_snap, &reg, None, &BTreeSet::new(), Some(&map));
    let elapsed_ms = start.elapsed().as_millis();
    assert!(
        trapped_actions.is_empty(),
        "trapped builders on water-locked island have no reachable retreat tile: {trapped_actions:?}"
    );
    assert!(
        elapsed_ms < 2_000,
        "P4AH-002: capped MicroAssist sweep over 100 trapped units + 250 enemies took {elapsed_ms} ms"
    );

    // Now mix 8 trapped builders + 20 reachable damaged builders: reachable builders still receive
    // up to `MAX_MICRO_ASSIST_BATCH_CANDIDATES` safe retreat orders toward the rear CC.
    let mut micro2 = MicroAssist::new(TeamId(0), true).with_owner(PlayerId(0));
    micro2.observe_damage_tick(&base_snap);
    let mut mixed_snap = base_snap;
    mixed_snap.tick = Tick(30);
    for u in &mut mixed_snap.units {
        if trapped_ids[..8].contains(&u.id) {
            u.hp = (u.hp - 80).max(1);
        } else if reachable_ids.contains(&u.id) {
            u.hp = (u.hp - 40).max(1);
        }
    }
    let mixed_actions =
        micro2.evaluate_with_map(&mixed_snap, &reg, None, &BTreeSet::new(), Some(&map));
    assert_eq!(
        mixed_actions.len(),
        MAX_MICRO_ASSIST_BATCH_CANDIDATES,
        "P4AH-002: 8 trapped + 20 reachable damaged builders must still emit {MAX_MICRO_ASSIST_BATCH_CANDIDATES} safe retreats"
    );
    for act in &mixed_actions {
        assert!(
            reachable_ids.contains(&act.unit_id),
            "only reachable builders may receive retreat orders: {:?}",
            act.unit_id
        );
    }
}

/// `P4AH-003`: Naval targeting/ocean waypoints and multi-silo nuke cluster selection scale
/// smoothly at high unit counts while preserving exact coastal firing points and friendly-fire
/// exclusion.
#[test]
fn p4ah003_naval_targeting_waypoint_and_multi_silo_nuke_cluster_scale_and_correctness() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let battleship_ty = reg.unit_by_code_name("battleship").unwrap().id;
    let silo_ty = reg.unit_by_code_name("nuke_launcher").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;

    // 1. Large 160x160 ocean map with western island (friendly) and eastern island (enemy).
    let mut map = MapData::flat_industrial(160, 160);
    for y in 0..160 {
        for x in 0..160 {
            let on_west_island = (4..24).contains(&x) && (60..100).contains(&y);
            let on_east_island = (112..156).contains(&x) && (40..120).contains(&y);
            if !on_west_island && !on_east_island {
                let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
    }
    map.spawns = vec![TilePos::new(14, 80), TilePos::new(140, 80)];

    let mut cfg = MatchConfig::default_skirmish(42_003, "p4ah003");
    cfg.set_fog_mode(FogMode::None);
    cfg.unit_cap_per_team = 2_000;
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 42_003, 2, cfg);

    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(14, 80));
    // Multiple ready nuke silos + large friendly army on west island.
    for sy in [66_i16, 72, 88, 94] {
        let silo = w
            .spawn_unit(TeamId(0), silo_ty, Vec2Fx::from_ints(10, sy))
            .unwrap();
        w.unit_mut(silo).unwrap().stored_nukes = 1;
    }
    for i in 0..100_i16 {
        let _ = w.spawn_unit(
            TeamId(0),
            tank_ty,
            Vec2Fx::from_ints(6 + (i % 14), 64 + (i / 14)),
        );
    }
    // 10 Battleships (meets Impossible naval threshold) in open ocean.
    let mut ships = Vec::new();
    for i in 0..10_i16 {
        let ship = w
            .spawn_unit(
                TeamId(0),
                battleship_ty,
                Vec2Fx::from_ints(50 + (i % 5) * 3, 72 + (i / 5) * 4),
            )
            .unwrap();
        ships.push(ship);
    }

    // Coastal enemy structure reachable by naval fire + 120 deep-inland enemies + dense nuke cluster.
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(114, 80));
    for i in 0..10_i16 {
        let _ = w.spawn_unit(
            TeamId(1),
            fac_ty,
            Vec2Fx::from_ints(144 + (i % 2) * 3, 74 + (i / 2) * 3),
        );
    }
    for i in 0..120_i16 {
        let _ = w.spawn_unit(
            TeamId(1),
            tank_ty,
            Vec2Fx::from_ints(132 + (i % 20), 50 + (i / 20) * 4),
        );
    }
    w.step_ticks(1);

    let mut snap = w.snapshot();
    snap.tick = Tick(6_000);
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Impossible);
    let start = Instant::now();
    let cmds = ai.run_tactics_loop_with_map(&snap, &reg, Some(&map));
    let elapsed_ms = start.elapsed().as_millis();
    assert!(
        elapsed_ms < 2_000,
        "P4AH-003: naval targeting + 4-silo nuke cluster on 160x160 ocean map took {elapsed_ms} ms"
    );

    let naval_ordered = cmds.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackMove { units, .. }
                    | PlayerCommand::MoveSquad { units, .. },
                ..
            } if units.iter().any(|u| ships.contains(u))
        )
    });
    assert!(
        naval_ordered,
        "P4AH-003: battleship fleet must receive a valid coastal firing order: {cmds:?}"
    );

    let nuke_target = cmds.iter().find_map(|c| match c {
        SimCommand::Player {
            command: PlayerCommand::LaunchNuke { target, .. },
            ..
        } => Some(*target),
        _ => None,
    });
    let target =
        nuke_target.expect("P4AH-003: ready nuke silos must launch at dense enemy cluster");
    assert!(
        target.x >= Fixed::from_int(100),
        "P4AH-003: nuke must target east enemy island away from friendly west base, got {target:?}"
    );
}

/// `P4AH-004`: `analyze_map_water_profile` must NEVER read live tick-0 `snapshot.active_spawns`
/// for hidden enemy seats under fog, and land armies still advance toward unexplored land-reachable
/// static spawns (`SA048`) even when another static spawn sits across water.
#[test]
fn p4ah004_water_profile_does_not_leak_hidden_active_spawns_under_fog() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;

    // 4-spawn map: spawns[0] and spawns[1] share the west continent (36 tiles apart, well outside
    // tick-0 CC/builder sight range); spawns[2] and spawns[3] sit on an isolated east island.
    let mut map = MapData::flat_industrial(84, 40);
    for y in 0..40 {
        for x in 52..58 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    map.spawns = vec![
        TilePos::new(6, 20),
        TilePos::new(44, 20),
        TilePos::new(72, 12),
        TilePos::new(72, 28),
    ];

    let build_world = |enemy_spawn: TilePos, seed: u64| {
        let mut cfg = MatchConfig::default_skirmish(seed, "p4ah004");
        cfg.set_fog_mode(FogMode::Los);
        cfg.starting_credits = 4_000;
        let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), seed, 2, cfg);
        let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(6, 20));
        let _ = w.spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(8, 20));
        let _ = w.spawn_unit(TeamId(1), cc_ty, enemy_spawn.to_world_center(map.tile_size));
        w.step_ticks(2);
        assert_eq!(
            w.fog().tile_state(TeamId(0), enemy_spawn),
            rw_sim::FogState::Unexplored,
            "enemy spawn {enemy_spawn:?} must be strictly unexplored at tick 0"
        );
        let mut snap = w.snapshot();
        snap.tick = Tick(90);
        // Simulate tick-0 `SimWorld::player_spawn_tiles` exporting the hidden enemy seat.
        snap.active_spawns = vec![TilePos::new(6, 20), enemy_spawn];
        snap
    };

    // Enemy on west continent (hidden in fog) vs enemy on isolated east island (hidden in fog).
    let snap_same_island = build_world(TilePos::new(44, 20), 42_004);
    let snap_remote_island = build_world(TilePos::new(72, 12), 42_004);

    let mut ai_a = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let mut ai_b = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let cmds_a = ai_a.run_economy_loop_with_map(&snap_same_island, &reg, &[], Some(&map));
    let cmds_b = ai_b.run_economy_loop_with_map(&snap_remote_island, &reg, &[], Some(&map));
    assert_eq!(
        cmds_a, cmds_b,
        "P4AH-004: tick-1 economy decisions must be bit-identical when hidden enemy spawn moves across water under fog"
    );

    // SA048 under FogMode::Los: with land tanks on the west continent and unexplored static spawn
    // `(44, 20)` on the same continent, land squads must NOT be frozen by `land_isolated`.
    let mut cfg = MatchConfig::default_skirmish(42_005, "p4ah004_sa048_fog");
    cfg.set_fog_mode(FogMode::Los);
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 42_005, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(6, 20));
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(72, 12));
    for i in 0..8_i16 {
        let _ = w.spawn_unit(
            TeamId(0),
            tank_ty,
            Vec2Fx::from_ints(8 + (i % 4), 18 + (i / 4)),
        );
    }
    w.step_ticks(2);
    let mut snap = w.snapshot();
    snap.tick = Tick(5_000);
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let cmds = ai.run_tactics_loop_with_map(&snap, &reg, Some(&map));
    let moved_land = cmds.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackMove { .. } | PlayerCommand::MoveSquad { .. },
                ..
            }
        )
    });
    assert!(
        moved_land,
        "P4AH-004: land army must remain active to scout/attack land-reachable static spawn under fog: {cmds:?}"
    );
}

/// `P4AH-006`: Scenario `basicAI = true` must clamp `assault_wave_size()` to `Easy` (naval wave
/// threshold `5`) instead of reading unclamped `Impossible` (naval wave threshold `10`).
#[test]
fn p4ah006_basic_ai_clamps_assault_wave_size() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let gunboat_ty = reg.unit_by_code_name("gunboat").unwrap().id;

    let run_case = |basic_ai: bool| -> bool {
        let mut map = MapData::flat_industrial(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let on_west_island = (4..10).contains(&x) && (28..36).contains(&y);
                let on_east_island = (54..60).contains(&x) && (28..36).contains(&y);
                if !on_west_island && !on_east_island {
                    let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
                }
            }
        }
        map.spawns = vec![TilePos::new(6, 32), TilePos::new(56, 32)];
        let mut sc = MapScenario::default();
        sc.team_info.push(ScenarioTeamInfo {
            team: 1,
            disabled_ai: false,
            basic_ai,
            ally_group: None,
            lock_ai_difficulty: None,
            credits: None,
            ai_mode: None,
        });
        map.scenario = Some(sc);

        let mut cfg = MatchConfig::default_skirmish(42_006, "p4ah006");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 42_006, 2, cfg);
        let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(6, 32));
        let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(56, 32));
        // Spawn 6 gunboats for Team 1: >= Easy naval threshold (5), < Impossible naval threshold (10).
        let mut ships = Vec::new();
        for i in 0..6_i16 {
            ships.push(
                w.spawn_unit(
                    TeamId(1),
                    gunboat_ty,
                    Vec2Fx::from_ints(46 + (i % 3) * 2, 28 + (i / 3) * 3),
                )
                .unwrap(),
            );
        }
        w.step_ticks(1);

        let mut snap = w.snapshot();
        snap.tick = Tick(5_000);
        let mut ai =
            AiCommander::new(TeamId(1), PlayerId(1)).with_difficulty(AiDifficulty::Impossible);
        let cmds = ai.tick_with_world(&snap, &w, &[], false);
        cmds.iter().any(|c| {
            matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::AttackMove { units, .. },
                    ..
                } if units.iter().any(|u| ships.contains(u))
            )
        })
    };

    assert!(
        !run_case(false),
        "baseline Impossible AI without basicAI must stage 6 gunboats below naval threshold 10"
    );
    assert!(
        run_case(true),
        "P4AH-006: basicAI=true must clamp Impossible assault_wave_size() to Easy so 6 gunboats launch (>= 5)"
    );
}

/// `P4AH-007`: Naval squad splitting must NOT silently drop ships whose current tile returns
/// `routes.region(tile) == None` (e.g. pushed onto a naval factory footprint or shoreline edge).
#[test]
fn p4ah007_naval_squad_splitting_preserves_ships_on_unmapped_factory_or_shore_tiles() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let sea_fac_ty = reg.unit_by_code_name("sea_factory_t1").unwrap().id;
    let battleship_ty = reg.unit_by_code_name("battleship").unwrap().id;

    let mut map = MapData::flat_industrial(64, 64);
    for y in 0..64 {
        for x in 0..64 {
            let west = (4..10).contains(&x) && (28..36).contains(&y);
            let east = (54..60).contains(&x) && (28..36).contains(&y);
            if !west && !east {
                let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
    }
    map.spawns = vec![TilePos::new(6, 32), TilePos::new(56, 32)];

    let mut cfg = MatchConfig::default_skirmish(42_007, "p4ah007");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 42_007, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(6, 32));
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(56, 32));
    let fac = w
        .spawn_unit(TeamId(0), sea_fac_ty, Vec2Fx::from_ints(20, 32))
        .unwrap();
    let fac_pos = w.unit(fac).unwrap().pos;

    // Place 5 ships directly on the sea factory's blocked footprint tile (so `routes.region` is None!)
    // plus 1 ship on the shoreline edge tile `(9, 32)`.
    let mut ships = Vec::new();
    for _ in 0..5 {
        ships.push(w.spawn_unit(TeamId(0), battleship_ty, fac_pos).unwrap());
    }
    let shore_ship = w
        .spawn_unit(TeamId(0), battleship_ty, Vec2Fx::from_ints(9, 32))
        .unwrap();
    ships.push(shore_ship);
    w.step_ticks(1);

    let mut snap = w.snapshot();
    snap.tick = Tick(5_000);
    // Pin ship centers back onto the blocked factory/shoreline tiles in the snapshot so `routes.region`
    // is strictly `None` at decision time.
    for u in &mut snap.units {
        if ships[..5].contains(&u.id) {
            u.pos = fac_pos;
        } else if u.id == shore_ship {
            u.pos = Vec2Fx::from_ints(9, 32);
        }
    }

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let cmds = ai.run_tactics_loop_with_map(&snap, &reg, Some(&map));
    let ordered_units: BTreeSet<UnitId> = cmds
        .iter()
        .flat_map(|c| match c {
            SimCommand::Player {
                command: PlayerCommand::AttackMove { units, .. }
                    | PlayerCommand::MoveSquad { units, .. },
                ..
            } => units.clone(),
            _ => Vec::new(),
        })
        .collect();
    for &ship in &ships {
        assert!(
            ordered_units.contains(&ship),
            "P4AH-007: ship {ship:?} on blocked factory/shore tile must not be silently dropped from naval orders: {cmds:?}"
        );
    }
}

/// `P4AH-008` (AI unit side): `AiCommander::reassign_team` preserves `stock_tactics`, active
/// `AiDirective`, and freeze state while clearing stale enemy intel.
#[test]
fn p4ah008_reassign_team_preserves_stock_tactics_directive_and_freeze_state() {
    let mut ai = AiCommander::new(TeamId(1), PlayerId(1)).with_difficulty(AiDifficulty::Hard);
    ai.set_stock_tactics(true);
    let custom_dir = AiDirective {
        posture: AiPosture::AllIn,
        target_priority: TargetPriority::Structure,
        attack_sector: Some(TilePos::new(12, 34)),
        defend_sector: Some(TilePos::new(4, 4)),
        preferred_domain: Some(MoveDomain::Air),
        updated_tick: Tick(120),
    };
    ai.set_directive(custom_dir.clone());
    ai.set_frozen_at(Tick(120), true);

    ai.reassign_team(TeamId(2));

    assert!(
        ai.stock_tactics(),
        "stock_tactics must survive reassign_team"
    );
    assert_eq!(
        ai.directive(),
        &custom_dir,
        "active AiDirective must survive reassign_team"
    );
    assert!(ai.is_frozen(), "freeze state must survive reassign_team");
    assert_eq!(
        ai.export_state().team,
        TeamId(2),
        "exported state must reflect the rebound team"
    );
}

/// `P4AH-012`: `SmartPathAdvisor` double-click routes directly via `ForcedDirect` and ambush
/// re-checks wire `SquadTacticalContext` into `player_urgency`.
#[test]
fn p4ah012_path_advisor_double_click_direct_and_ambush_context_urgency() {
    let map = MapData::flat_industrial(32, 32);
    let mut pathing = PathingEngine::new(&map);
    pathing.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(16, 16),
            radius_tiles: 6,
            ground_dps: 120,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );

    let advisor = SmartPathAdvisor::new(true);
    let dc = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(10),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(1),
            order_id: OrderId(1),
            units: vec![UnitId::new(1, 1)],
            origin: Vec2Fx::from_ints(4, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition::default(),
            double_click: true,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
    );
    assert!(!dc.refinement_dispatched);
    assert_eq!(dc.skipped_reason, Some("force_direct"));

    let triggered = advisor.check_transit_ambush_with_context(
        TransitAmbushCheck {
            tick: Tick(20),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(2),
            order_id: OrderId(2),
            units: vec![UnitId::new(2, 1)],
            current_pos: Vec2Fx::from_ints(4, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition::default(),
            threat_delta: 200,
        },
        &mut pathing,
        None,
        32,
        32,
        SquadTacticalContext {
            under_fire: true,
            ..SquadTacticalContext::default()
        },
    );
    assert!(triggered);
    let refinements = advisor.poll_refinements();
    assert_eq!(refinements.len(), 1);
    assert_eq!(
        refinements[0].player_urgency, 5,
        "P4AH-012: ambush reroute while under fire must elevate player_urgency to 5"
    );
}
