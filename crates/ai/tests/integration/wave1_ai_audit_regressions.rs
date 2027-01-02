//! Wave 1 exhaustive AI audit regression suite covering:
//! - Fog-fair `SpawnPods` targeting (`AH-006`)
//! - 2v2 dual-island `land_isolated` classification (`AH-007`)
//! - `MicroAssist` eligibility-before-truncation, elevation fallback, and safe retreat (`AH-008`, `AH-010`, `AH-025`)
//! - `SmartPathAdvisor` final-leg passability, domain-specific `initial_threat`, shore-turret threat peaks, and high-cost tracing (`AH-009`, `AH-011`, `AH-027`, `AH-028`)
//! - Deployed unit undeploy (`AH-017`), `direct_build_cost` enforcement (`AH-018`), modular spider cooldown & snapshot parity (`AH-019`)
//! - `TeamPerception`/`IntelMemory` fail-closed missing-fog & spatial radar matching (`AH-021`, `AH-022`)
//! - Stock AI nuke eligibility (`AH-024`), Loop 3 posture hysteresis (`AH-050`), and commander state identity validation (`AH-051`)

#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    reason = "integration regression suite asserts exact setup and invariant behavior directly"
)]

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use rw_ai::{
    AiCommander, AiDifficulty, IntelMemory, MicroAssist, MoveOrderRequest, SmartPathAdvisor,
    SquadComposition, SquadTacticalContext, TeamPerception,
};
use rw_modding::ModLoader;
use rw_sim::{
    AiDirective, MapData, PathingEngine, SimCommand, SimWorld, ThreatSource,
    default_cyberpunk_registry,
};
use rw_types::{
    AiPosture, AngleFx, BakedRegistry, BiomeKind, Fixed, FogMode, MatchConfig, ModularSlotAction,
    MoveDomain, OrderId, PlayerCommand, PlayerControl, PlayerId, PlayerSlot, SquadId,
    TargetPriority, TeamId, TerrainKind, Tick, TilePos, UnitId, Vec2Fx, WreckId,
};

fn core_registry() -> Arc<BakedRegistry> {
    Arc::new(
        ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("load core mod")
            .registry,
    )
}

#[test]
fn ah006_spawn_pods_never_leaks_hidden_enemy_buildings_and_world_matches_map() {
    let reg = core_registry();
    let nautilus_ty = reg.unit_by_code_name("nautilus").unwrap().id;
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;

    let build_world = |with_hidden_building: bool| -> (SimWorld, MapData) {
        // P2AH-004: Place `nautilus` on dry land (`IndustrialFloor`) so `emit_sub_and_amphib_micro`
        // cannot dive it before `SpawnPods` fires, with visible enemy `tank` at `(28, 20)` and an
        // optional fogged enemy factory adjacent at `(29, 20)`.
        let map = MapData::flat_industrial(64, 64);
        let mut cfg = MatchConfig::default_skirmish(6_001, "ah006");
        cfg.set_fog_mode(FogMode::Los);
        cfg.starting_credits = 10_000;
        let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 6_001, 2, cfg);
        let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 20));
        let _ = w.spawn_unit(TeamId(0), nautilus_ty, Vec2Fx::from_ints(20, 20));
        let _ = w.spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(28, 20));
        if with_hidden_building {
            let _ = w.spawn_unit(TeamId(1), fac_ty, Vec2Fx::from_ints(29, 20));
        }
        let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(48, 20));
        w.step_ticks(2);
        (w, map)
    };

    let (mut w_clear, map_clear) = build_world(false);
    let (w_hidden, map_hidden) = build_world(true);

    let mut snap_clear = w_clear.snapshot();
    snap_clear.tick = Tick(2_000);
    let mut snap_hidden = w_hidden.snapshot();
    snap_hidden.tick = Tick(2_000);

    // Force Team 0 fog to see only up to x=28 (tank at 28 is visible, factory at 29 is fogged).
    for snap in [&mut snap_clear, &mut snap_hidden] {
        if let Some(f) = snap.fog.iter_mut().find(|f| f.team == TeamId(0)) {
            f.reveal_all = false;
            f.explicit_reveal_all = false;
            f.visible.fill(0);
            f.explored.fill(0);
            for y in 16..=24 {
                for x in 10..=28 {
                    let bit = y * 64 + x;
                    f.visible[bit / 64] |= 1_u64 << (bit % 64);
                    f.explored[bit / 64] |= 1_u64 << (bit % 64);
                }
            }
        }
    }

    let extract_pod_cast = |cmds: &[SimCommand]| -> Option<Option<Vec2Fx>> {
        cmds.iter().find_map(|c| match c {
            SimCommand::Player {
                command:
                    PlayerCommand::UseAbility {
                        ability,
                        target_point,
                        ..
                    },
                ..
            } if reg
                .ability(*ability)
                .is_some_and(|ab| ab.effect_kind() == rw_types::AbilityEffect::SpawnPods) =>
            {
                Some(*target_point)
            }
            _ => None,
        })
    };

    let mut ai_world_clear =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds_world_clear = ai_world_clear.tick_with_world(&snap_clear, &w_clear, &[], false);

    let mut ai_map_clear =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds_map_clear =
        ai_map_clear.tick_with_map(&snap_clear, &reg, &[], Some(&map_clear), false);

    let mut ai_world_hidden =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds_world_hidden = ai_world_hidden.tick_with_world(&snap_hidden, &w_hidden, &[], false);

    let mut ai_map_hidden =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds_map_hidden =
        ai_map_hidden.tick_with_map(&snap_hidden, &reg, &[], Some(&map_hidden), false);

    let pt_world_clear = extract_pod_cast(&cmds_world_clear);
    let pt_map_clear = extract_pod_cast(&cmds_map_clear);
    let pt_world_hidden = extract_pod_cast(&cmds_world_hidden);
    let pt_map_hidden = extract_pod_cast(&cmds_map_hidden);

    // P2AH-004: Non-vacuous assertion — `SpawnPods` MUST actually fire with a concrete target!
    let Some(Some(target)) = pt_world_clear else {
        panic!(
            "AH-006/P2AH-004: expected real SpawnPods cast with Some(target), got cmds={cmds_world_clear:?}"
        );
    };
    assert!(
        target.distance(Vec2Fx::from_ints(28, 20)) <= Fixed::from_int(4),
        "SpawnPods target must aim near visible enemy tank, got {target:?}"
    );
    assert_eq!(
        pt_world_clear, pt_map_clear,
        "SpawnPods target must agree between tick_with_world and tick_with_map"
    );
    assert_eq!(
        pt_world_hidden, pt_map_hidden,
        "SpawnPods target must agree between tick_with_world and tick_with_map with hidden building"
    );
    assert_eq!(
        pt_world_clear, pt_world_hidden,
        "hidden fogged enemy building must NEVER alter SpawnPods target selection"
    );

    // Verify the emitted SpawnPods command genuinely executes in SimWorld!
    let pod_cmd = cmds_world_clear
        .iter()
        .find(|c| {
            matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::UseAbility { ability, .. },
                    ..
                } if reg
                    .ability(*ability)
                    .is_some_and(|ab| ab.effect_kind() == rw_types::AbilityEffect::SpawnPods)
            )
        })
        .cloned()
        .expect("SpawnPods command must exist");
    let events = w_clear.step(&[pod_cmd]);
    assert_eq!(
        events.abilities.len(),
        1,
        "emitted SpawnPods command must execute in SimWorld"
    );
}

#[test]
fn ah007_2v2_dual_island_classified_land_isolated_with_teammate_on_home_island() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let flying_mech_ty = reg.unit_by_code_name("flying_mech").unwrap().id;

    // Two continents separated by a 6-tile DeepWater channel:
    // East island (x = 4..=24), West island (x = 32..=52).
    // 2v2 spawns: allies (0, 2) on East island > 10 tiles apart; enemies (1, 3) on West island.
    let mut map = MapData::new(56, 48, TerrainKind::DeepWater);
    for y in 4..=44 {
        for x in 4..=24 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
        for x in 32..=52 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }
    map.spawns = vec![
        TilePos::new(12, 10), // Player 0 (Team 0)
        TilePos::new(42, 10), // Player 1 (Team 1)
        TilePos::new(12, 34), // Player 2 (Team 0 ally, 24 tiles from Player 0 on same island!)
        TilePos::new(42, 34), // Player 3 (Team 1 enemy)
    ];

    let mut cfg = MatchConfig::default_skirmish(6_002, "ah007_2v2");
    cfg.set_fog_mode(FogMode::None);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("P0"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("P1"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(0),
            name: String::from("P2"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
        PlayerSlot {
            id: PlayerId(3),
            team: TeamId(1),
            name: String::from("P3"),
            control: PlayerControl::Ai,
            color_index: 3,
        },
    ];
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 6_002, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 10));
    let _ = w.spawn_unit(TeamId(0), flying_mech_ty, Vec2Fx::from_ints(14, 12));
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(42, 10));
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 34));
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(42, 34));
    w.step_ticks(2);

    let mut snap = w.snapshot();
    snap.tick = Tick(2_000);
    snap.active_spawns = map.spawns.clone();

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds = ai.run_tactics_loop_with_map(&snap, &reg, Some(&map));
    let transformed_to_air = cmds.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::UseAbility { ability, .. },
                ..
            } if reg
                .ability(*ability)
                .is_some_and(|ab| ab.effect_kind() == rw_types::AbilityEffect::Transform)
        )
    });
    assert!(
        transformed_to_air,
        "AH-007: 2v2 dual-island map with ally on home island must still classify land_isolated=true so flying_mech transforms to Air: {cmds:?}"
    );
}

#[test]
fn ah008_micro_assist_filters_eligibility_before_top16_truncation() {
    let reg = core_registry();
    let map = MapData::flat_industrial(48, 48);
    let mut cfg = MatchConfig::default_skirmish(6_003, "ah008");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 6_003, 2, cfg);

    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let heavy_tank_ty = reg.unit_by_code_name("heavy_tank").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(6, 6));
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(42, 42));

    let mut tank_ids = Vec::new();
    for i in 0..16_i16 {
        let id = w
            .spawn_unit(
                TeamId(0),
                heavy_tank_ty,
                Vec2Fx::from_ints(20 + (i % 4), 20 + (i / 4)),
            )
            .unwrap();
        tank_ids.push(id);
    }
    let mut builder_ids = Vec::new();
    for i in 0..5_i16 {
        let id = w
            .spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(30 + i, 30))
            .unwrap();
        builder_ids.push(id);
    }
    w.step_ticks(1);

    let mut micro = MicroAssist::new(TeamId(0), true).with_owner(PlayerId(0));
    let mut snap0 = w.snapshot();
    snap0.tick = Tick(10);
    // Baseline: tanks at 37% HP (non-fragile, max_hp > 500), builders at 90% HP (fragile).
    for u in &mut snap0.units {
        if tank_ids.contains(&u.id) {
            u.hp = (u.max_hp * 37) / 100;
        } else if builder_ids.contains(&u.id) {
            u.hp = (u.max_hp * 90) / 100;
        }
    }
    micro.observe_damage_tick(&snap0);

    // Next sweep: tanks drop 1 HP to 36% (still > 35%, ineligible!), builders drop to 80% (eligible!).
    let mut snap1 = snap0;
    snap1.tick = Tick(60);
    for u in &mut snap1.units {
        if tank_ids.contains(&u.id) {
            u.hp = (u.max_hp * 36) / 100;
        } else if builder_ids.contains(&u.id) {
            u.hp = (u.max_hp * 80) / 100;
        }
    }

    let actions = micro.evaluate_with_map(&snap1, &reg, None, &BTreeSet::new(), Some(&map));
    assert_eq!(
        actions.len(),
        5,
        "AH-008: all 5 eligible fragile builders must receive pullbacks without being starved by 16 ineligible 36% HP heavy tanks"
    );
    for a in &actions {
        assert!(
            builder_ids.contains(&a.unit_id),
            "only eligible builders should pull back, got {:?}",
            a.unit_id
        );
    }
}

#[test]
fn ah009_simplify_traced_waypoints_verifies_final_leg_passability() {
    let mut map = MapData::flat_industrial(32, 32);
    // Vertical cliff spur near destination at x=24, y=13..=18 so a straight final leg from the
    // flank apex to (28, 16) would cut across impassable cliffs unless subdivided!
    for y in 13..=18 {
        assert!(map.set_tile(TilePos::new(24, y), TerrainKind::MegastructureCliff));
        assert!(map.set_elevation(TilePos::new(24, y), 5));
    }
    let mut pathing = PathingEngine::new(&map);
    pathing.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(10, 16),
            radius_tiles: 5,
            ground_dps: 120,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );

    let advisor = SmartPathAdvisor::new(true);
    let dispatch = advisor.submit_move_order_ext(
        MoveOrderRequest {
            tick: Tick(10),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(1),
            order_id: OrderId(1),
            units: vec![UnitId::new(1, 0)],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Land,
                ..SquadComposition::default()
            },
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
        None,
        32,
        32,
        SquadTacticalContext::default(),
        false,
    );
    assert!(dispatch.refinement_dispatched);
    let refinements = advisor.poll_refinements();
    assert_eq!(refinements.len(), 1);
    let wps = &refinements[0].ghost_waypoints;
    assert!(wps.len() >= 2);
    assert_eq!(wps.last().copied(), Some(Vec2Fx::from_ints(28, 16)));

    // Verify EVERY consecutive segment — including the final leg to destination — avoids the cliff spur!
    let mut prev = Vec2Fx::from_ints(2, 16);
    for &wp in wps {
        let ta = TilePos::from_world(prev, Fixed::ONE);
        let tb = TilePos::from_world(wp, Fixed::ONE);
        let steps = ta.x.abs_diff(tb.x).max(ta.y.abs_diff(tb.y));
        for i in 0..=steps {
            let num = i64::from(i);
            let den = i64::from(steps.max(1));
            let tx = ta.x + i32::try_from(i64::from(tb.x - ta.x) * num / den).unwrap_or(0);
            let ty = ta.y + i32::try_from(i64::from(tb.y - ta.y) * num / den).unwrap_or(0);
            let tile = TilePos::new(tx, ty);
            assert!(
                pathing.is_tile_passable_ext(tile, MoveDomain::Land, false),
                "AH-009: simplified chord {ta:?} -> {tb:?} cut across impassable tile {tile:?} (waypoints={wps:?})"
            );
        }
        prev = wp;
    }
}

#[test]
fn ah010_micro_assist_elevation_fallback_rejects_elev5_and_handles_acid_swamp() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;
    let ship_ty = reg.unit_by_code_name("builder_ship").unwrap().id;
    let crab_ty = reg.unit_by_code_name("robot_crab").unwrap().id;

    // 1. `over_cliff` unit separated from CC by an `elev == 5` large-rock mountain wall must NOT
    //    route through `elev == 5` when `map == None`.
    let mut rock_map = MapData::flat_industrial(32, 32);
    for y in 0..32 {
        let _ = rock_map.set_tile(TilePos::new(16, y), TerrainKind::MegastructureCliff);
        let _ = rock_map.set_elevation(TilePos::new(16, y), 5);
    }
    let mut cfg = MatchConfig::default_skirmish(6_004, "ah010_rock");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(rock_map, Arc::clone(&reg), 6_004, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(6, 16));
    let crab = w
        .spawn_unit(TeamId(0), crab_ty, Vec2Fx::from_ints(24, 16))
        .unwrap();
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(28, 16));
    w.step_ticks(1);

    let mut micro = MicroAssist::new(TeamId(0), true).with_owner(PlayerId(0));
    let mut snap0 = w.snapshot();
    snap0.tick = Tick(10);
    for u in &mut snap0.units {
        if u.id == crab {
            u.hp = (u.max_hp * 30) / 100;
        }
    }
    micro.observe_damage_tick(&snap0);
    let mut snap1 = snap0;
    snap1.tick = Tick(60);
    for u in &mut snap1.units {
        if u.id == crab {
            u.hp = (u.max_hp * 25) / 100;
        }
    }
    // Call `evaluate` (map == None!) -> crab must emit a pullback AND NOT cross the elev==5 wall!
    let actions = micro.evaluate(&snap1, &reg, None);
    assert!(
        !actions.is_empty(),
        "AH-010/P2AH-029: damaged crab must emit a pullback action on its own side of the rock wall"
    );
    for a in &actions {
        if let SimCommand::MoveSquad { destination, .. } = a.cmd {
            let dest_tile = TilePos::from_world(destination, Fixed::ONE);
            assert!(
                dest_tile.x > 16,
                "AH-010: over_cliff unit must NOT cross elev==5 rock wall at x=16, got {dest_tile:?}"
            );
        }
    }
    let cmds1: Vec<SimCommand> = actions.iter().map(|a| a.cmd.clone()).collect();
    let _ = w.step(&cmds1);

    // 2. AcidWetlands: Land builder surrounded by AcidSwamp (`elev == 1`) CAN retreat across
    //    AcidSwamp, while Naval builder_ship in DeepWater (`elev == 0`) must NOT retreat onto
    //    AcidSwamp (`elev == 1`).
    let mut swamp_map =
        MapData::new(32, 32, TerrainKind::AcidSwamp).with_biome(BiomeKind::AcidWetlands);
    for y in 2..12 {
        for x in 2..12 {
            let _ = swamp_map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let _ = swamp_map.set_tile(TilePos::new(26, 26), TerrainKind::IndustrialFloor);
    let mut cfg2 = MatchConfig::default_skirmish(6_005, "ah010_swamp");
    cfg2.biome = BiomeKind::AcidWetlands;
    cfg2.set_fog_mode(FogMode::None);
    let mut w2 = SimWorld::with_world(swamp_map, Arc::clone(&reg), 6_005, 2, cfg2);
    let _ = w2.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(26, 26));
    let land_b = w2
        .spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let ship_b = w2
        .spawn_unit(TeamId(0), ship_ty, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let _ = w2.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(5, 5));
    w2.step_ticks(1);

    let mut micro2 = MicroAssist::new(TeamId(0), true).with_owner(PlayerId(0));
    let mut s0 = w2.snapshot();
    s0.tick = Tick(10);
    micro2.observe_damage_tick(&s0);
    let mut s1 = s0;
    s1.tick = Tick(60);
    for u in &mut s1.units {
        if u.id == land_b || u.id == ship_b {
            u.hp = (u.hp - 20).max(1);
        }
    }
    let actions2 = micro2.evaluate(&s1, &reg, None);
    assert!(
        actions2.iter().any(|a| a.unit_id == land_b),
        "AH-010: Land builder on AcidWetlands AcidSwamp (elev==1) must find a valid retreat path"
    );
    let ship_act = actions2
        .iter()
        .find(|a| a.unit_id == ship_b)
        .expect("AH-010/P2AH-029: damaged builder_ship in DeepWater must emit a pullback action");
    let SimCommand::MoveSquad { destination, .. } = ship_act.cmd else {
        panic!("expected MoveSquad for ship_b, got {:?}", ship_act.cmd);
    };
    let dt = TilePos::from_world(destination, Fixed::ONE);
    let idx = usize::try_from(dt.y).unwrap() * 32 + usize::try_from(dt.x).unwrap();
    assert_eq!(
        s1.elevation[idx], 0,
        "AH-010: Naval retreat on AcidWetlands without MapData must stay on DeepWater (elev==0), not AcidSwamp (elev==1) at {dt:?}"
    );
    let cmds2: Vec<SimCommand> = actions2.iter().map(|a| a.cmd.clone()).collect();
    let _ = w2.step(&cmds2);
}

#[test]
fn ah011_smart_path_advisor_ground_initial_threat_excludes_aa_exposure() {
    let map = MapData::flat_industrial(32, 32);
    let mut pathing = PathingEngine::new(&map);
    pathing.update_danger_map(
        TeamId(0),
        &[
            ThreatSource {
                pos: TilePos::new(15, 16),
                radius_tiles: 4,
                ground_dps: 25,
                air_dps: 0,
                naval_dps: 0,
            },
            ThreatSource {
                pos: TilePos::new(16, 16),
                radius_tiles: 6,
                ground_dps: 0,
                air_dps: 120,
                naval_dps: 0,
            },
        ],
        &[],
    );

    let advisor = SmartPathAdvisor::new(true);
    let land_dispatch = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(10),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(1),
            order_id: OrderId(1),
            units: vec![UnitId::new(1, 0)],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Land,
                ..SquadComposition::default()
            },
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
    );
    assert!(land_dispatch.refinement_dispatched);
    assert_eq!(
        land_dispatch.initial_threat, 25,
        "AH-011: ground squad initial_threat must use max_threat (25), NOT cumulative aa_exposure"
    );

    let air_dispatch = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(20),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(2),
            order_id: OrderId(2),
            units: vec![UnitId::new(2, 0)],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Air,
                ..SquadComposition::default()
            },
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
    );
    assert!(air_dispatch.refinement_dispatched);
    assert!(
        air_dispatch.initial_threat >= 120,
        "Air squad initial_threat must report aa_exposure, got {}",
        air_dispatch.initial_threat
    );
}

#[test]
fn ah017_deployed_mobile_turret_undeploys_when_enemies_die_or_rallying_home() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let mt_ty = reg.unit_by_code_name("mobile_turret").unwrap().id;

    let map = MapData::flat_industrial(80, 48);
    let mut cfg = MatchConfig::default_skirmish(6_006, "ah017");
    cfg.set_fog_mode(FogMode::Regular);
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 6_006, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(8, 24));
    let mut mt_ids = Vec::new();
    for i in 0..6_i16 {
        let id = w
            .spawn_unit(
                TeamId(0),
                mt_ty,
                Vec2Fx::from_ints(36 + (i % 2), 22 + (i / 2)),
            )
            .unwrap();
        mt_ids.push(id);
    }
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(72, 24));
    w.step_ticks(2);

    // Mark mobile_turret units as deployed with NO visible enemies (e.g., after local enemy died).
    let mut snap = w.snapshot();
    snap.tick = Tick(2_000);
    for u in &mut snap.units {
        if mt_ids.contains(&u.id) {
            u.is_deployed = true;
        }
    }

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds = ai.run_tactics_loop_with_map(&snap, &reg, Some(&map));
    let issued_undeploy = cmds.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::UseAbility { units, ability, .. },
                ..
            } if units.iter().any(|id| mt_ids.contains(id))
                && reg
                    .ability(*ability)
                    .is_some_and(|ab| ab.effect_kind() == rw_types::AbilityEffect::DeployToggle)
        )
    });
    assert!(
        issued_undeploy,
        "AH-017: deployed mobile_turret must undeploy when target is None and advancing or rallying: {cmds:?}"
    );
}

#[test]
fn ah018_economy_planner_uses_direct_build_cost_for_t2_engineer() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let eng_ty = reg.unit_by_code_name("combat_engineer").unwrap().id;
    let air_t2_ty = reg.unit_by_code_name("air_factory_t2").unwrap().id;
    let catalog = rw_ai::RegistryCatalog::from_registry(&reg);
    let air_t2_entry = catalog.get(air_t2_ty).unwrap();
    assert!(
        air_t2_entry.direct_build_cost > air_t2_entry.cost_credits,
        "air_factory_t2 direct_build_cost must exceed incremental cost_credits"
    );

    let mut map = MapData::flat_industrial(48, 48);
    let node = TilePos::new(18, 12);
    let _ = map.set_tile(node, TerrainKind::ResourceNode);
    map.resource_nodes.push(node);
    let mut cfg = MatchConfig::default_skirmish(6_007, "ah018");
    cfg.set_fog_mode(FogMode::None);
    // Credits strictly between incremental cost_credits and cumulative direct_build_cost!
    let starting_credits = air_t2_entry.cost_credits + 100;
    cfg.starting_credits = starting_credits;
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 6_007, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 12));
    let _ = w.spawn_unit(TeamId(0), eng_ty, Vec2Fx::from_ints(16, 12));
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(40, 40));
    w.step_ticks(2);

    let snap = w.snapshot();
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds = ai.run_economy_loop_with_map(&snap, &reg, &[node], Some(&map));
    let build_cmds: Vec<rw_types::UnitTypeId> = cmds
        .iter()
        .filter_map(|cmd| match cmd {
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { structure_type, .. },
                ..
            } => Some(*structure_type),
            _ => None,
        })
        .collect();
    assert!(
        !build_cmds.is_empty(),
        "AH-018/P2AH-029: positive control — economy loop must emit at least one affordable BuildStructure, got {cmds:?}"
    );
    for structure_type in &build_cmds {
        let built_cost = catalog.get(*structure_type).unwrap().direct_build_cost;
        assert!(
            built_cost <= starting_credits,
            "AH-018: emitted BuildStructure direct_build_cost ({built_cost}) exceeds available credits ({starting_credits})"
        );
        assert_ne!(
            *structure_type, air_t2_ty,
            "AH-018: must NOT emit air_factory_t2 when credits ({starting_credits}) < direct_build_cost ({})",
            air_t2_entry.direct_build_cost
        );
    }
    let _ = w.step(&cmds);
}

#[test]
fn ah019_modular_spider_outfitting_matches_between_world_and_map_and_honors_cooldown() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let spider_ty = reg.unit_by_code_name("modular_spider").unwrap().id;

    let map = MapData::flat_industrial(48, 48);
    let mut cfg = MatchConfig::default_skirmish(6_008, "ah019");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 30_000;
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 6_008, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(10, 10));
    let spider = w
        .spawn_unit(TeamId(0), spider_ty, Vec2Fx::from_ints(16, 16))
        .unwrap();
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(40, 40));
    w.step_ticks(2);

    let snap = w.snapshot();
    let mut ai_world = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds_world = ai_world.tick_with_world(&snap, &w, &[], false);

    let mut ai_map = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds_map = ai_map.tick_with_map(&snap, &reg, &[], Some(&map), false);

    let slot_cmds = |cmds: &[SimCommand]| -> Vec<(u8, ModularSlotAction)> {
        cmds.iter()
            .filter_map(|c| match c {
                SimCommand::Player {
                    command:
                        PlayerCommand::ModularSlotAction {
                            slot_index, action, ..
                        },
                    ..
                }
                | SimCommand::ModularSlotAction {
                    slot_index, action, ..
                } => Some((*slot_index, *action)),
                _ => None,
            })
            .collect()
    };
    let w_slots = slot_cmds(&cmds_world);
    let m_slots = slot_cmds(&cmds_map);
    assert!(!w_slots.is_empty(), "spider should outfit slots");
    assert_eq!(
        w_slots, m_slots,
        "AH-019: tick_with_world and tick_with_map must emit identical ModularSlotAction commands without same-tick install+upgrade"
    );
    assert!(
        !m_slots
            .iter()
            .any(|(_, a)| matches!(a, ModularSlotAction::Upgrade(_))),
        "AH-019: snapshot-only tick_with_map must NEVER upgrade a slot installed on the same tick"
    );

    // Put slot 0 on active wildcard cooldown -> tick_with_world must skip slot 0!
    w.unit_mut(spider).unwrap().modular_slot_children[0].cooldown_until_ms =
        w.sim_clock_ms() + 2_000;
    let snap_cd = w.snapshot();
    let mut ai_cd = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds_cd = ai_cd.tick_with_world(&snap_cd, &w, &[], false);
    assert!(
        !slot_cmds(&cmds_cd).iter().any(|(idx, _)| *idx == 0),
        "AH-019: tick_with_world must not install into slot 0 while on wildcard cooldown"
    );
}

#[test]
fn ah021_team_perception_and_intel_memory_fail_closed_when_fog_missing() {
    let reg = core_registry();
    let map = MapData::flat_industrial(48, 48);
    let mut cfg = MatchConfig::default_skirmish(6_009, "ah021");
    cfg.set_fog_mode(FogMode::Regular);
    let mut w = SimWorld::with_world(map, Arc::clone(&reg), 6_009, 2, cfg);
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let _ = w.spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(12, 12));
    let enemy = w
        .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(16, 12))
        .unwrap();
    w.step_ticks(2);

    // Record enemy in IntelMemory while Team 0 fog is present.
    let mut mem = IntelMemory::new();
    let snap_with_fog = w.snapshot();
    let _ = TeamPerception::from_snapshot(&snap_with_fog, TeamId(0), &reg, Some(&mut mem));
    assert_eq!(mem.len(), 1, "enemy must be recorded in IntelMemory");

    // Strip all fog entries and inject a wreck + enemy projectile -> must FAIL CLOSED everywhere!
    let mut snap_no_fog = snap_with_fog;
    snap_no_fog.fog.clear();
    snap_no_fog.wrecks.push(rw_sim::WreckSnapshot {
        id: WreckId::new(1, 0),
        unit_type: tank_ty,
        pos: Vec2Fx::from_ints(30, 30),
        heading: AngleFx::ZERO,
        remaining_credits: 500,
        max_credits: 500,
    });
    let perc = TeamPerception::from_snapshot(&snap_no_fog, TeamId(0), &reg, Some(&mut mem));
    assert!(
        perc.fog_active,
        "AH-021: missing fog must set fog_active=true"
    );
    assert_eq!(
        perc.explored_pct, 0,
        "AH-021: missing fog must report 0% explored"
    );
    assert_eq!(perc.visible_enemies.len(), 0);
    assert!(
        perc.visible_wrecks.is_empty(),
        "AH-021: missing fog must hide wrecks"
    );
    assert!(
        perc.visible_enemy_projectiles.is_empty(),
        "AH-021: missing fog must hide enemy projectiles"
    );
    assert_eq!(
        mem.len(),
        1,
        "AH-021: missing fog must preserve remembered contacts instead of wiping IntelMemory"
    );
    assert!(perc.remembered_enemies.iter().any(|c| c.unit_id == enemy));
}

#[test]
fn ah022_unremembered_radar_blips_uses_spatial_matching_not_hidden_unit_id() {
    let reg = core_registry();
    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(6_010, "ah022");
    cfg.set_fog_mode(FogMode::Regular);
    let mut w = SimWorld::with_world(map, Arc::clone(&reg), 6_010, 2, cfg);
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let _ = w.spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(10, 10));
    let enemy = w
        .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(12, 10))
        .unwrap();
    w.step_ticks(2);

    // Tick 1: Team 0 directly observes `enemy` at (12, 10) -> enters IntelMemory at (12, 10).
    let mut mem = IntelMemory::new();
    let snap1 = w.snapshot();
    let _ = TeamPerception::from_snapshot(&snap1, TeamId(0), &reg, Some(&mut mem));
    assert_eq!(mem.len(), 1);

    // Tick 2: Fog closes over (12, 10), and the SAME enemy unit moves 40 tiles east to (52, 10)
    // inside Team 0's radar ring. Without hidden UnitId cheating, this distant blip MUST appear
    // in `unremembered_radar_blips`!
    let mut snap2 = snap1.clone();
    snap2.tick = Tick(20);
    for u in &mut snap2.units {
        if u.id == enemy {
            u.pos = Vec2Fx::from_ints(52, 10);
        }
    }
    if let Some(f) = snap2.fog.iter_mut().find(|f| f.team == TeamId(0)) {
        f.visible.fill(0);
        f.radar.fill(0);
        let bit = 10 * 64 + 52;
        f.radar[bit / 64] |= 1_u64 << (bit % 64);
    }
    let perc_far = TeamPerception::from_snapshot(&snap2, TeamId(0), &reg, Some(&mut mem));
    assert_eq!(perc_far.radar_blips.len(), 1);
    assert_eq!(
        perc_far.unremembered_radar_blips.len(),
        1,
        "AH-022: radar ping 40 tiles away must NOT be suppressed via hidden UnitId correlation"
    );

    // Tick 3: Same-domain radar ping right next to the remembered position (13, 10) within 3 tiles
    // IS deduplicated fairly by spatial+domain proximity.
    let mut snap3 = snap1;
    snap3.tick = Tick(30);
    for u in &mut snap3.units {
        if u.id == enemy {
            u.pos = Vec2Fx::from_ints(13, 10);
        }
    }
    if let Some(f) = snap3.fog.iter_mut().find(|f| f.team == TeamId(0)) {
        f.visible.fill(0);
        f.radar.fill(0);
        let bit = 10 * 64 + 13;
        f.radar[bit / 64] |= 1_u64 << (bit % 64);
    }
    let perc_near = TeamPerception::from_snapshot(&snap3, TeamId(0), &reg, Some(&mut mem));
    assert_eq!(perc_near.radar_blips.len(), 1);
    assert_eq!(
        perc_near.unremembered_radar_blips.len(),
        0,
        "spatial+domain matching must still deduplicate a radar ping within 3 tiles of a remembered contact"
    );
}

#[test]
fn ah024_stock_ai_hard_and_medium_queue_and_launch_nukes() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let silo_ty = reg.unit_by_code_name("nuke_launcher").unwrap().id;

    let map = MapData::flat_industrial(64, 64);
    for diff in [AiDifficulty::Medium, AiDifficulty::Hard] {
        let mut cfg = MatchConfig::default_skirmish(6_011, "ah024");
        cfg.set_fog_mode(FogMode::None);
        cfg.nukes_enabled = true;
        cfg.starting_credits = 50_000;
        let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 6_011, 2, cfg);
        let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(10, 10));
        let silo = w
            .spawn_unit(TeamId(0), silo_ty, Vec2Fx::from_ints(14, 10))
            .unwrap();
        let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(50, 50));
        w.step_ticks(2);

        let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(diff);
        ai.set_stock_tactics(true);
        let mut queued = false;
        for step in 0..20 {
            let mut snap = w.snapshot();
            snap.tick = Tick(1 + step * 150);
            let cmds = ai.tick_with_world(&snap, &w, &[], false);
            if cmds.iter().any(|c| {
                matches!(
                    c,
                    SimCommand::Player {
                        command: PlayerCommand::QueueNukeMissile { silo: s, .. },
                        ..
                    } if *s == silo
                )
            }) {
                queued = true;
                break;
            }
        }
        assert!(
            queued,
            "AH-024: stock AI {diff:?} with nukes_enabled=true must queue warheads on nuke_launcher"
        );

        // Give the silo a stored warhead -> stock AI must launch it at the visible enemy HQ!
        w.unit_mut(silo).unwrap().stored_nukes = 1;
        let mut snap = w.snapshot();
        snap.tick = Tick(5_000);
        let tac_cmds = ai.run_tactics_loop_with_map(&snap, &reg, Some(&map));
        assert!(
            tac_cmds.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::LaunchNuke { silo: s, .. },
                    ..
                } if *s == silo
            )),
            "AH-024: stock AI {diff:?} must launch stored nuke at visible enemy HQ: {tac_cmds:?}"
        );
    }
}

#[test]
fn ah025_micro_assist_avoids_retreating_into_under_fire_structure() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;

    let map = MapData::flat_industrial(48, 48);
    let mut cfg = MatchConfig::default_skirmish(6_012, "ah025");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 6_012, 2, cfg);
    // Besieged CC at (10, 20), enemy tank at (12, 20), fragile builder east of enemy at (15, 20).
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(10, 20));
    let builder = w
        .spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(15, 20))
        .unwrap();
    let _ = w.spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(12, 20));
    w.step_ticks(1);

    let mut micro = MicroAssist::new(TeamId(0), true).with_owner(PlayerId(0));
    let mut s0 = w.snapshot();
    s0.tick = Tick(10);
    micro.observe_damage_tick(&s0);
    let mut s1 = s0;
    s1.tick = Tick(60);
    for u in &mut s1.units {
        if u.id == builder {
            u.hp = (u.hp - 25).max(1);
        }
    }
    let actions = micro.evaluate_with_map(&s1, &reg, None, &BTreeSet::new(), Some(&map));
    assert_eq!(actions.len(), 1);
    let SimCommand::MoveSquad { destination, .. } = actions[0].cmd else {
        panic!("expected MoveSquad pullback");
    };
    let dest_tile = TilePos::from_world(destination, Fixed::ONE);
    assert!(
        dest_tile.x > 15,
        "AH-025: builder east of besieging enemy at x=12 must fan out east away from enemy (x > 15), NOT retreat west through enemy into besieged CC at x=10; got {dest_tile:?}"
    );
}

#[test]
fn ah027_and_ah028_path_advisor_shore_turret_threat_peak_and_high_cost_terrain_trace() {
    // 1. AH-027: Naval squad along coastline flanked by a shore turret sitting on Land.
    let mut coast = MapData::new(32, 32, TerrainKind::DeepWater);
    for y in 0..14 {
        for x in 0..32 {
            let _ = coast.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }
    let mut coast_pathing = PathingEngine::new(&coast);
    coast_pathing.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(15, 13),
            radius_tiles: 6,
            ground_dps: 120,
            air_dps: 0,
            naval_dps: 120,
        }],
        &[],
    );
    let advisor = SmartPathAdvisor::new(true);
    let naval_dispatch = advisor.submit_move_order_ext(
        MoveOrderRequest {
            tick: Tick(10),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(1),
            order_id: OrderId(1),
            units: vec![UnitId::new(1, 0)],
            origin: Vec2Fx::from_ints(4, 17),
            destination: Vec2Fx::from_ints(26, 17),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Naval,
                ..SquadComposition::default()
            },
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut coast_pathing,
        None,
        32,
        32,
        SquadTacticalContext::default(),
        false,
    );
    assert!(naval_dispatch.refinement_dispatched);
    let naval_refs = advisor.poll_refinements();
    assert_eq!(naval_refs.len(), 1);
    let peak = naval_refs[0]
        .threat_peak_pos
        .expect("AH-027: shore turret must produce a valid threat_peak_pos");
    let peak_tile = TilePos::from_world(peak, Fixed::ONE);
    assert!(
        peak_tile.y <= 16,
        "AH-027: shore turret peak should center toward shore turret at y=13 rather than stalling on shoreline, got {peak_tile:?}"
    );

    // 2. AH-028: High extra_move_cost terrain (extra_move_cost = 65 -> speed scale ~10/75) must
    //    NOT abort flowfield waypoint tracing mid-map!
    let mut mud = MapData::flat_industrial(32, 32);
    mud.extra_move_cost = vec![65; 32 * 32];
    let mut mud_pathing = PathingEngine::new(&mud);
    mud_pathing.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(15, 16),
            radius_tiles: 4,
            ground_dps: 120,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );
    let mud_dispatch = advisor.submit_move_order_ext(
        MoveOrderRequest {
            tick: Tick(20),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(2),
            order_id: OrderId(2),
            units: vec![UnitId::new(2, 0)],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Land,
                ..SquadComposition::default()
            },
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut mud_pathing,
        None,
        32,
        32,
        SquadTacticalContext::default(),
        false,
    );
    assert!(mud_dispatch.refinement_dispatched);
    let mud_refs = advisor.poll_refinements();
    assert_eq!(mud_refs.len(), 1);
    assert!(
        mud_refs[0].ghost_waypoints.len() >= 2,
        "AH-028: high-cost terrain trace must produce flank waypoints instead of aborting on first tile: {:?}",
        mud_refs[0].ghost_waypoints
    );
    assert_eq!(
        mud_refs[0].ghost_waypoints.last().copied(),
        Some(Vec2Fx::from_ints(28, 16))
    );
}

#[test]
fn ah050_loop3_posture_hysteresis_holds_for_full_600_ticks() {
    let reg = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(48, 48);
    let mut cfg = MatchConfig::default_skirmish(6_013, "ah050");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 6_013, 2, cfg);
    let _ = w.spawn_unit(
        TeamId(0),
        rw_sim::unit_ids::COMMAND_CENTER,
        Vec2Fx::from_ints(8, 8),
    );
    for i in 0..16_i16 {
        let _ = w.spawn_unit(
            TeamId(0),
            rw_sim::unit_ids::TANK,
            Vec2Fx::from_ints(12 + (i % 4), 10 + (i / 4)),
        );
    }
    let _ = w.spawn_unit(
        TeamId(1),
        rw_sim::unit_ids::COMMAND_CENTER,
        Vec2Fx::from_ints(40, 40),
    );
    w.step_ticks(2);

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    ai.set_directive(AiDirective {
        posture: AiPosture::Boom,
        target_priority: TargetPriority::HighestThreat,
        attack_sector: None,
        defend_sector: Some(TilePos::new(8, 8)),
        preferred_domain: Some(MoveDomain::Land),
        updated_tick: Tick(0),
    });

    // At tick 300 (< POSTURE_MIN_HOLD_TICKS = 600), non-emergency TimingPush must NOT flip Boom!
    let mut snap300 = w.snapshot();
    snap300.tick = Tick(300);
    let _ = ai.run_grand_strategy_loop_with_map(&snap300, &reg, Some(&map));
    assert_eq!(
        ai.directive().posture,
        AiPosture::Boom,
        "AH-050: Loop 3 must hold posture for the full 600-tick hysteresis window"
    );

    // At tick 600 (>= POSTURE_MIN_HOLD_TICKS), posture flips cleanly to TimingPush!
    let mut snap600 = w.snapshot();
    snap600.tick = Tick(600);
    let _ = ai.run_grand_strategy_loop_with_map(&snap600, &reg, Some(&map));
    assert_eq!(
        ai.directive().posture,
        AiPosture::TimingPush,
        "AH-050: Loop 3 must flip posture once 600-tick hysteresis window elapses"
    );
}

#[test]
fn ah051_restore_rejects_mismatched_player_and_try_restore_validates_team_and_player() {
    let ai_src = AiCommander::new(TeamId(1), PlayerId(1)).with_difficulty(AiDifficulty::Impossible);
    let state = ai_src.export_state();
    let bytes = ai_src.to_state_bytes().expect("serialize");

    let mut wrong_slot = AiCommander::new(TeamId(0), PlayerId(0));
    assert!(
        wrong_slot.restore_from_state_bytes(&bytes).is_err(),
        "AH-051: restore_from_state_bytes must reject mismatched PlayerId"
    );
    assert!(
        wrong_slot.try_restore_state(state.clone()).is_err(),
        "AH-051: try_restore_state must reject mismatched (team, player)"
    );

    let mut wrong_team = AiCommander::new(TeamId(2), PlayerId(1));
    assert!(
        wrong_team.restore_from_state_bytes(&bytes).is_err(),
        "AH-051/P2AH-018: restore_from_state_bytes must reject mismatched TeamId even when PlayerId matches"
    );
    assert!(
        wrong_team.try_restore_state(state.clone()).is_err(),
        "AH-051: try_restore_state must reject mismatched TeamId even when PlayerId matches"
    );

    let mut exact = AiCommander::new(TeamId(1), PlayerId(1));
    exact
        .try_restore_state(state)
        .expect("exact (team, player) must restore cleanly");
    assert_eq!(exact.difficulty(), AiDifficulty::Impossible);
}
