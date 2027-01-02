//! Wave R4 regression tests for AI runtime bugs, intel memory, catalog costs, and map connectivity.
#![expect(
    clippy::expect_used,
    reason = "integration tests assert setup invariants directly"
)]

use std::path::Path;
use std::sync::Arc;

use rw_ai::{AiCommander, AiDifficulty, IntelMemory, MicroAssist, RegistryCatalog, TeamPerception};
use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerId, TeamId, TerrainKind,
    TilePos, Vec2Fx,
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
fn aik013_catalog_separates_direct_build_cost_from_upgrade_cost_and_aih009_structures_only() {
    let reg = core_registry();
    let catalog = RegistryCatalog::from_registry(&reg);
    let land_t2 = catalog
        .get(reg.unit_by_code_name("land_factory_t2").expect("t2").id)
        .expect("entry");
    assert!(
        land_t2.direct_build_cost > land_t2.cost_credits,
        "AIK013: direct_build_cost ({}) must reflect full cumulative price above upgrade price ({})",
        land_t2.direct_build_cost,
        land_t2.cost_credits
    );
    let builder = catalog
        .get(reg.unit_by_code_name("builder").expect("builder").id)
        .expect("builder entry");
    assert!(
        builder.structures_only_repair,
        "AIH009: stock T1 builder must be marked structures_only_repair"
    );
    let eng = catalog
        .get(
            reg.unit_by_code_name("combat_engineer")
                .expect("combat_engineer")
                .id,
        )
        .expect("eng entry");
    assert!(
        !eng.structures_only_repair,
        "AIH009: combat_engineer can repair mobile units"
    );
}

#[test]
fn ais009_captured_unit_is_purged_from_remembered_enemy_intel() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(40_001, "ais009");
    cfg.set_fog_mode(FogMode::Regular);
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        reg.clone(),
        40_001,
        2,
        cfg,
    );
    let tank_ty = reg.unit_by_code_name("tank").expect("tank").id;
    let scout = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(12, 12))
        .expect("scout");
    let enemy = w
        .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(16, 12))
        .expect("enemy");
    w.step_ticks(2);

    let mut mem = IntelMemory::default();
    let snap1 = w.snapshot();
    let _ = TeamPerception::from_snapshot(&snap1, TeamId(0), &reg, Some(&mut mem));
    assert!(
        mem.contacts().any(|c| c.unit_id == enemy),
        "enemy tank must enter intel memory when seen"
    );

    // Transfer the enemy tank to Team 0 -> TeamPerception must purge its ID from enemy contacts.
    let _ = w.step(&[SimCommand::SandboxSetUnitTeamAt {
        pos: Vec2Fx::from_ints(16, 12),
        radius: Fixed::from_int(2),
        new_team: TeamId(0),
    }]);
    let snap2 = w.snapshot();
    let _ = TeamPerception::from_snapshot(&snap2, TeamId(0), &reg, Some(&mut mem));
    assert!(
        !mem.contacts().any(|c| c.unit_id == enemy),
        "AIS009: captured friendly unit must be purged from remembered enemy contacts"
    );
    let _ = scout;
}

#[test]
fn ait009_tiny_map_does_not_panic_and_ail018_micro_assist_perspective_switches() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(40_002, "tiny");
    cfg.set_fog_mode(FogMode::None);
    let mut map = MapData::flat_industrial(2, 2);
    map.spawns = vec![TilePos::new(0, 0), TilePos::new(1, 1)];
    let mut w = SimWorld::with_world(map.clone(), reg.clone(), 40_002, 2, cfg);
    let cc_ty = reg.unit_by_code_name("command_center").expect("cc").id;
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(0, 0));
    w.step_ticks(1);
    let snap = w.snapshot();
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let _ = ai.run_economy_loop_with_map(&snap, &reg, &[], Some(&map));

    // AIL018: Switching perspective updates both team and owner and clears stale HP/damage/cooldown state.
    let mut p_cfg = MatchConfig::default_skirmish(40_004, "ail018");
    p_cfg.set_fog_mode(FogMode::None);
    let p_map = MapData::flat_industrial(48, 48);
    let mut pw = SimWorld::with_world(p_map.clone(), reg.clone(), 40_004, 2, p_cfg);
    let builder_ty = reg.unit_by_code_name("builder").expect("builder").id;
    let _ = pw.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(8, 8));
    let t0_builder = pw
        .spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(20, 20))
        .expect("t0 builder");
    let _ = pw.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(40, 40));
    let t1_builder = pw
        .spawn_unit(TeamId(1), builder_ty, Vec2Fx::from_ints(36, 36))
        .expect("t1 builder");
    pw.step_ticks(1);

    let mut micro = MicroAssist::new(TeamId(0), true).with_owner(PlayerId(0));
    let snap_base = pw.snapshot();
    micro.observe_damage_tick(&snap_base);
    assert_eq!(micro.tracked_unit_count(), 1);

    // Trigger damage + pullback cooldown on Team 0's builder, then buffer another damage hit.
    let mut snap_hit = snap_base.clone();
    snap_hit.tick = rw_types::Tick(60);
    for u in &mut snap_hit.units {
        if u.id == t0_builder {
            u.hp = (u.hp - 25).max(1);
        }
    }
    let actions = micro.evaluate_with_map(
        &snap_hit,
        &reg,
        None,
        &std::collections::BTreeSet::new(),
        Some(&p_map),
    );
    assert_eq!(actions.len(), 1, "Team 0 builder must trigger a pullback");
    assert_eq!(micro.active_cooldown_count(), 1);

    let mut snap_hit2 = snap_hit;
    snap_hit2.tick = rw_types::Tick(61);
    for u in &mut snap_hit2.units {
        if u.id == t0_builder {
            u.hp = (u.hp - 10).max(1);
        }
    }
    micro.observe_damage_tick(&snap_hit2);
    assert_eq!(micro.pending_damage_for(t0_builder), 10);

    // Switching perspective must clear all Team 0 HP baselines, pending damage, and cooldowns.
    micro.set_perspective(TeamId(1), Some(PlayerId(1)));
    assert_eq!(micro.tracked_unit_count(), 0);
    assert_eq!(micro.active_cooldown_count(), 0);
    assert_eq!(micro.pending_damage_for(t0_builder), 0);

    // Subsequent observation must track Team 1 / Player 1 and ignore Team 0 / Player 0.
    micro.observe_damage_tick(&snap_hit2);
    assert_eq!(micro.tracked_unit_count(), 1);
    let mut snap_t1_hit = snap_hit2;
    snap_t1_hit.tick = rw_types::Tick(62);
    for u in &mut snap_t1_hit.units {
        if u.id == t1_builder || u.id == t0_builder {
            u.hp = (u.hp - 15).max(1);
        }
    }
    micro.observe_damage_tick(&snap_t1_hit);
    assert_eq!(micro.pending_damage_for(t1_builder), 15);
    assert_eq!(micro.pending_damage_for(t0_builder), 0);
}

#[test]
fn sa048_unused_isolated_spawn_does_not_immobilize_reachable_land_army() {
    let reg = core_registry();
    let mut map = MapData::flat_industrial(48, 32);
    // Cut off the far-right third of the map with DeepWater; spawns[0] and spawns[1] share the
    // left continent, while an UNUSED 3rd spawn sits on the isolated right island!
    for y in 0..32 {
        for x in 32..36 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    map.spawns = vec![
        TilePos::new(6, 16),
        TilePos::new(24, 16),
        TilePos::new(42, 16),
    ];
    let mut cfg = MatchConfig::default_skirmish(40_003, "sa048");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map.clone(), reg.clone(), 40_003, 2, cfg);
    let cc_ty = reg.unit_by_code_name("command_center").expect("cc").id;
    let tank_ty = reg.unit_by_code_name("tank").expect("tank").id;
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(6, 16));
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(24, 16));
    for i in 0..10 {
        let _ = w.spawn_unit(
            TeamId(0),
            tank_ty,
            Vec2Fx::from_ints(8 + (i % 4), 14 + (i / 4)),
        );
    }
    w.step_ticks(2);
    let mut snap = w.snapshot();
    snap.tick = rw_types::Tick(5_000);
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let cmds = ai.run_tactics_loop_with_map(&snap, &reg, Some(&map));
    let issued_attack = cmds.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackMove { .. },
                ..
            }
        )
    });
    assert!(
        issued_attack,
        "SA048: unused 3rd island spawn must not block land squads from attacking reachable opponent"
    );
}

#[test]
fn stock_clocks_only_pause_for_observed_frozen_updates() {
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        core_registry(),
        1,
        2,
        MatchConfig::default_skirmish(1, "freeze"),
    );
    let new_commander =
        || AiCommander::new(TeamId(1), PlayerId(1)).with_difficulty(AiDifficulty::Medium);
    let mut commander = new_commander();
    commander.set_stock_tactics(true);
    let mut evaluations = Vec::new();
    for tick in 1..=73 {
        world.step_tick();
        commander.set_frozen(tick == 20);
        if tick == 20 {
            let bytes = commander.to_state_bytes().expect("save during freeze");
            commander = new_commander();
            commander
                .restore_from_state_bytes(&bytes)
                .expect("resume during freeze");
        }
        if commander.is_due_at(world.tick()) {
            evaluations.push(tick);
            let _ = commander.tick_with_world(&world.snapshot(), &world, &[], false);
        }
    }
    assert_eq!(evaluations, [1, 73]);
    let offset = |ai: &AiCommander| {
        serde_json::to_value(ai.export_state()).expect("state")["stock"]["frozen_offset"].as_u64()
    };
    assert_eq!(offset(&commander), Some(1));
    for tick in 74..=76 {
        commander.set_frozen_at(rw_types::Tick(tick), true);
        commander.restore_state(commander.export_state());
        commander.set_frozen_at(rw_types::Tick(tick), true);
    }
    assert_eq!(offset(&commander), Some(4));
}
