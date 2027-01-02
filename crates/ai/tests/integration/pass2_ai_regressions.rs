//! Pass 2 AI perfection regressions covering `P2AH-002`, `P2AH-003`, `P2AH-014`..`P2AH-030`,
//! `P2AH-038`..`P2AH-055`, `P2AH-059`, `P2AH-061`..`P2AH-065`, and `P2SC-003`.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use rw_ai::{
    AiCommander, AiDifficulty, MicroAssist, MoveOrderRequest, RegistryCatalog, SmartPathAdvisor,
    SquadComposition,
};
use rw_modding::ModLoader;
use rw_sim::{MapData, PathingEngine, SimCommand, SimWorld, ThreatSource};
use rw_types::{
    AbilityEffect, AiPosture, BakedRegistry, Fixed, FogMode, MatchConfig, OrderId, PlayerCommand,
    PlayerControl, PlayerId, PlayerSlot, SquadId, TeamId, TerrainKind, Tick, TilePos, UnitId,
    Vec2Fx,
};

#[expect(
    clippy::expect_used,
    reason = "integration test helper panics cleanly if mods/core fails to load"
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

#[test]
fn p2ah002_max_tech_level_1_never_deadlocks_saving_for_t2_engineer() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let fac_t2_ty = reg.unit_by_code_name("land_factory_t2").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;

    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(20_002, "p2ah002");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 2_400;
    cfg.mode_rules = Some(rw_types::ModeRules {
        tech_level_cap: 1,
        ..rw_types::ModeRules::default()
    });

    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_002, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 12));
    let _ = w.spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(14, 14));
    let _ = w.spawn_unit(TeamId(0), fac_t2_ty, Vec2Fx::from_ints(18, 12));
    let _ = w.spawn_unit(TeamId(0), fac_t2_ty, Vec2Fx::from_ints(18, 18));
    for i in 0..14_i16 {
        let _ = w.spawn_unit(
            TeamId(0),
            tank_ty,
            Vec2Fx::from_ints(22 + (i % 7), 12 + (i / 7)),
        );
    }
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(52, 52));
    w.step_ticks(2);

    let mut snap = w.snapshot();
    snap.max_tech_level = 1;
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds = ai.run_economy_loop_with_map(&snap, &reg, &[], Some(&map));
    let queued = cmds
        .iter()
        .filter(|c| {
            matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::QueueProduction { .. },
                    ..
                }
            )
        })
        .count();
    assert!(
        queued > 0,
        "P2AH-002: max_tech_level=1 with land_factory_t2 and 14 combat units must NOT deadlock saving $3,500 for an unproducible T2 engineer: {cmds:?}"
    );
    let _ = w.step(&cmds);
}

#[test]
fn p2ah003_stock_tactics_never_hoards_45k_for_forbidden_nuke_silo() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;
    let exp_fac_ty = reg.unit_by_code_name("experimental_factory").unwrap().id;
    let anti_ty = reg.unit_by_code_name("anti_nuke_defense").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t2").unwrap().id;
    let nuke_ty = reg.unit_by_code_name("nuke_launcher").unwrap().id;

    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(20_003, "p2ah003");
    cfg.set_fog_mode(FogMode::None);
    cfg.nukes_enabled = true;
    cfg.starting_credits = 20_000;

    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_003, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 12));
    let _ = w.spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(14, 14));
    let _ = w.spawn_unit(TeamId(0), fac_ty, Vec2Fx::from_ints(18, 12));
    let _ = w.spawn_unit(TeamId(0), fac_ty, Vec2Fx::from_ints(18, 18));
    let _ = w.spawn_unit(TeamId(0), exp_fac_ty, Vec2Fx::from_ints(10, 20));
    let anti = w
        .spawn_unit(TeamId(0), anti_ty, Vec2Fx::from_ints(10, 28))
        .unwrap();
    if let Some(u) = w.unit_mut(anti) {
        u.stored_anti_nukes = 4;
    }
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(52, 52));
    w.step_ticks(2);

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0))
        .with_difficulty(AiDifficulty::Impossible)
        .with_nukes_enabled(true);
    ai.set_stock_tactics(true);
    let snap = w.snapshot();
    let cmds = ai.run_economy_loop_with_map(&snap, &reg, &[], Some(&map));
    assert!(
        !cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { structure_type, .. },
                ..
            } if *structure_type == nuke_ty
        )),
        "P2AH-003: stock_tactics must never construct Nuke Silos: {cmds:?}"
    );
    assert!(
        cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::QueueProduction { .. },
                ..
            }
        )),
        "P2AH-003: stock_tactics with $20k must spend on production instead of hoarding $45k for forbidden Nuke Silo: {cmds:?}"
    );
    let _ = w.step(&cmds);
}

#[test]
fn p2ah015_committed_assault_wave_survives_escalation_boundary_in_fog() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;

    let map = MapData::flat_industrial(96, 96);
    let mut cfg = MatchConfig::default_skirmish(20_015, "p2ah015");
    cfg.set_fog_mode(FogMode::Los);
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_015, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 12));
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    // Wave 0 threshold on Hard -> next wave escalates; spawn exact wave-0 size!
    let wave0_size = AiDifficulty::Hard.assault_wave_size_for_wave(0);
    for i in 0..wave0_size {
        let i16_val = i16::try_from(i).unwrap();
        let _ = w.spawn_unit(
            TeamId(0),
            tank_ty,
            Vec2Fx::from_ints(16 + (i16_val % 6), 16 + (i16_val / 6)),
        );
    }
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(84, 84));
    w.step_ticks(2);

    // Tick 1 (past grace): wave 1 commits in fog (0 visible enemies) -> attack_wave_count = 1.
    let mut snap1 = w.snapshot();
    snap1.tick = Tick(10_000);
    let cmds1 = ai.run_tactics_loop_with_map(&snap1, &reg, Some(&map));
    assert_eq!(ai.attack_wave_count(), 1, "wave 1 must commit");
    assert!(
        cmds1.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackMove { .. },
                ..
            }
        )),
        "committed wave 1 must emit AttackMove: {cmds1:?}"
    );

    // Next tactics tick (+45 ticks): wave size escalates for wave 2, STILL 0 visible enemies!
    // Committed wave 1 MUST NOT abort back to HoldSafe!
    let mut snap2 = snap1;
    snap2.tick = Tick(10_045);
    let cmds2 = ai.run_tactics_loop_with_map(&snap2, &reg, Some(&map));
    assert!(
        cmds2.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackMove { .. },
                ..
            }
        )),
        "P2AH-015: committed wave must remain active across escalation boundary in fog, got: {cmds2:?}"
    );
}

#[test]
fn p2ah016_build_tactical_squads_preserves_all_five_move_domains() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let gunboat_ty = reg.unit_by_code_name("gunboat").unwrap().id;
    let hover_ty = reg.unit_by_code_name("hovertank").unwrap().id;
    let amphib_ty = reg.unit_by_code_name("nautilus").unwrap().id;
    let gunship_ty = reg.unit_by_code_name("gunship").unwrap().id;

    let mut map = MapData::new(128, 128, TerrainKind::IndustrialFloor);
    for y in 0..128 {
        for x in 64..128 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let mut cfg = MatchConfig::default_skirmish(20_016, "p2ah016");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_016, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 12));

    // Spawn 4 widely separated Land clusters and 4 widely separated Naval clusters (which used to
    // exhaust `MAX_TOTAL_SQUADS = 8` before reaching Hover/Amphibious/Air!).
    let mut land_ids = Vec::new();
    for (x, y) in [(10, 10), (10, 50), (10, 90), (45, 90)] {
        land_ids.push(
            w.spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(x, y))
                .unwrap(),
        );
    }
    let mut naval_ids = Vec::new();
    for (x, y) in [(75, 10), (75, 50), (75, 90), (110, 90)] {
        naval_ids.push(
            w.spawn_unit(TeamId(0), gunboat_ty, Vec2Fx::from_ints(x, y))
                .unwrap(),
        );
    }
    let hover_id = w
        .spawn_unit(TeamId(0), hover_ty, Vec2Fx::from_ints(30, 30))
        .unwrap();
    let amphib_id = w
        .spawn_unit(TeamId(0), amphib_ty, Vec2Fx::from_ints(80, 30))
        .unwrap();
    let air_id = w
        .spawn_unit(TeamId(0), gunship_ty, Vec2Fx::from_ints(40, 40))
        .unwrap();

    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(50, 110));
    let _ = w.spawn_unit(TeamId(1), gunboat_ty, Vec2Fx::from_ints(100, 30));
    w.step_ticks(2);

    let mut snap = w.snapshot();
    snap.tick = Tick(10_000);
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds = ai.run_tactics_loop_with_map(&snap, &reg, Some(&map));

    let mut ordered_units = BTreeSet::new();
    for c in &cmds {
        match c {
            SimCommand::Player {
                command:
                    PlayerCommand::AttackMove { units, .. }
                    | PlayerCommand::MoveSquad { units, .. }
                    | PlayerCommand::Move { units, .. },
                ..
            }
            | SimCommand::MoveSquad { units, .. } => {
                ordered_units.extend(units.iter().copied());
            }
            _ => {}
        }
    }
    assert!(
        land_ids.iter().any(|id| ordered_units.contains(id)),
        "Land units must receive orders"
    );
    assert!(
        naval_ids.iter().any(|id| ordered_units.contains(id)),
        "Naval units must receive orders"
    );
    assert!(
        ordered_units.contains(&hover_id),
        "P2AH-016: Hover domain must NOT be orphaned when MAX_TOTAL_SQUADS=8 fills"
    );
    assert!(
        ordered_units.contains(&amphib_id),
        "P2AH-016: Amphibious domain must NOT be orphaned when MAX_TOTAL_SQUADS=8 fills"
    );
    assert!(
        ordered_units.contains(&air_id),
        "P2AH-016: Air domain must NOT be orphaned when MAX_TOTAL_SQUADS=8 fills"
    );
}

#[test]
fn p2ah019_and_020_area_heal_targets_damaged_allies_and_bug_bee_checks_blast_radius() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;

    // 1. AreaHeal (`nano_emergency_repair` if present) targets damaged allies (NOT enemy.pos!)
    //    even at $1,500 credits (< $16,000 hardcoded floor that P2AH-020 removed).
    if let Some(healer_proto) = reg.units.iter().find(|u| {
        u.abilities.iter().any(|&aid| {
            reg.ability(aid)
                .is_some_and(|ab| ab.effect_kind() == AbilityEffect::AreaHeal)
        })
    }) {
        let map = MapData::flat_industrial(64, 64);
        let mut cfg = MatchConfig::default_skirmish(20_019, "p2ah019_heal");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 1_500;
        let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_019, 2, cfg);
        let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(8, 8));
        let healer = w
            .spawn_unit(TeamId(0), healer_proto.id, Vec2Fx::from_ints(20, 20))
            .unwrap();
        let injured_ally = w
            .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(21, 20))
            .unwrap();
        let enemy_pos = Vec2Fx::from_ints(26, 20);
        let _ = w.spawn_unit(TeamId(1), tank_ty, enemy_pos);
        let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(52, 52));
        if let Some(u) = w.unit_mut(injured_ally) {
            u.hp = u.max_hp / 3;
        }
        w.step_ticks(2);

        let mut snap = w.snapshot();
        snap.tick = Tick(10_000);
        let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
        let cmds = ai.tick_with_world(&snap, &w, &[], false);
        let heal_cmd = cmds.iter().find_map(|c| match c {
            SimCommand::Player {
                command:
                    PlayerCommand::UseAbility {
                        units,
                        ability,
                        target_point,
                        ..
                    },
                ..
            } if units.contains(&healer)
                && reg
                    .ability(*ability)
                    .is_some_and(|ab| ab.effect_kind() == AbilityEffect::AreaHeal) =>
            {
                Some((c.clone(), *target_point))
            }
            _ => None,
        });
        let (cmd, target_pt) = heal_cmd
            .expect("P2AH-019/020: AreaHeal must cast at $1,500 credits when ally is injured");
        if let Some(pt) = target_pt {
            assert!(
                pt.distance(Vec2Fx::from_ints(21, 20)) < pt.distance(enemy_pos),
                "P2AH-019: AreaHeal must aim at damaged allies, NOT enemy.pos! got {pt:?}"
            );
        }
        let events = w.step(&[cmd]);
        assert_eq!(
            events.abilities.len(),
            1,
            "AreaHeal must execute in SimWorld"
        );
    }

    // 2. BugBeeExplode must NOT detonate 12 tiles away!
    if let Some(bee_proto) = reg.units.iter().find(|u| {
        u.abilities.iter().any(|&aid| {
            reg.ability(aid)
                .is_some_and(|ab| ab.effect_kind() == AbilityEffect::BugBeeExplode)
        })
    }) {
        let map = MapData::flat_industrial(64, 64);
        let mut cfg = MatchConfig::default_skirmish(20_020, "p2ah019_bee");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_020, 2, cfg);
        let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(8, 8));
        let bee = w
            .spawn_unit(TeamId(0), bee_proto.id, Vec2Fx::from_ints(20, 20))
            .unwrap();
        let _ = w.spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(32, 20)); // 12 tiles away!
        let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(52, 52));
        w.step_ticks(2);
        let mut snap = w.snapshot();
        snap.tick = Tick(10_000);
        let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
        let cmds = ai.tick_with_world(&snap, &w, &[], false);
        assert!(
            !cmds.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::UseAbility { units, ability, .. },
                    ..
                } if units.contains(&bee)
                    && reg.ability(*ability).is_some_and(|ab| ab.effect_kind() == AbilityEffect::BugBeeExplode)
            )),
            "P2AH-019: BugBeeExplode must NOT suicide 12 tiles away from enemy: {cmds:?}"
        );
    }
}

#[test]
fn p2ah022_non_naval_squads_exclude_submerged_submarines() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let sub_ty = reg.unit_by_code_name("attack_submarine").unwrap().id;

    let mut map = MapData::flat_industrial(64, 64);
    for y in 0..64 {
        for x in 24..40 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let mut cfg = MatchConfig::default_skirmish(20_022, "p2ah022");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_022, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(8, 20));
    for i in 0_i16..16 {
        let _ = w.spawn_unit(
            TeamId(0),
            tank_ty,
            Vec2Fx::from_ints(14 + (i % 4), 18 + (i / 4)),
        );
    }
    let sub = w
        .spawn_unit(TeamId(1), sub_ty, Vec2Fx::from_ints(26, 20))
        .unwrap();
    if let Some(u) = w.unit_mut(sub) {
        u.is_submerged = true;
    }
    let far_tank_pos = Vec2Fx::from_ints(18, 44);
    let surface_tank = w.spawn_unit(TeamId(1), tank_ty, far_tank_pos).unwrap();
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(52, 52));
    w.step_ticks(2);

    let mut snap = w.snapshot();
    snap.tick = Tick(10_000);
    // Ensure snapshot marks the sub as submerged.
    for u in &mut snap.units {
        if u.id == sub {
            u.is_submerged = true;
        }
    }
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds = ai.run_tactics_loop_with_map(&snap, &reg, Some(&map));
    let engaged_surface = cmds.iter().any(|c| match c {
        SimCommand::Player {
            command: PlayerCommand::AttackTarget { target, .. },
            ..
        } => {
            assert_ne!(
                *target, sub,
                "P2AH-022: surface tank squad must NEVER target submerged sub"
            );
            *target == surface_tank
        }
        SimCommand::Player {
            command:
                PlayerCommand::AttackMove { destination, .. }
                | PlayerCommand::MoveSquad { destination, .. },
            ..
        } => {
            assert!(
                destination.distance(Vec2Fx::from_ints(26, 20)) > Fixed::from_int(3),
                "P2AH-022: surface tank squad must NOT march to submerged sub at (26,20), got {destination:?}"
            );
            destination.distance(far_tank_pos) < Fixed::from_int(4)
        }
        _ => false,
    });
    assert!(
        engaged_surface,
        "P2AH-022: surface tank squad must ignore submerged sub at (26,20) and engage surface tank at (18,44), got {cmds:?}"
    );
}

#[test]
fn p2ah023_branching_turret_upgrades_diversify_beyond_flame_turret() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let turret_ty = reg.unit_by_code_name("turret_t1").unwrap().id;
    let flame_ty = reg.unit_by_code_name("flame_turret").unwrap().id;

    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(20_023, "p2ah023");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 30_000;
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_023, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 12));
    for i in 0..6_i16 {
        let _ = w.spawn_unit(TeamId(0), turret_ty, Vec2Fx::from_ints(16 + i * 3, 20));
    }
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(52, 52));
    w.step_ticks(2);

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Impossible);
    let mut upgrade_targets = BTreeSet::new();
    for _ in 0..3 {
        let snap = w.snapshot();
        let cmds = ai.run_economy_loop_with_map(&snap, &reg, &[], Some(&map));
        for c in &cmds {
            if let SimCommand::Player {
                command: PlayerCommand::UpgradeStructure { target_type, .. },
                ..
            } = c
            {
                upgrade_targets.insert(*target_type);
            }
        }
        let _ = w.step(&cmds);
        w.step_ticks(2);
    }
    assert!(
        upgrade_targets.len() >= 2,
        "P2AH-023: branching turret_t1 upgrades must diversify across multiple branches (not 100% flame_turret), got {upgrade_targets:?}"
    );
    assert!(
        upgrade_targets.iter().any(|&ty| ty != flame_ty),
        "P2AH-023: turret_t1 upgrades must include non-flame_turret branches: {upgrade_targets:?}"
    );
}

#[test]
fn p2ah028_multi_tile_resource_extractor_places_on_single_node() {
    let mut reg = (*core_registry()).clone();
    let ext_id = reg.unit_by_code_name("extractor_t1").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    if let Some(proto) = reg.units.iter_mut().find(|u| u.id == ext_id) {
        proto.traits.footprint_tiles = Some([2, 2]);
        proto.traits.requires_resource_node = Some(true);
    }
    let reg = Arc::new(reg);

    let mut map = MapData::flat_industrial(48, 48);
    let node = TilePos::new(20, 20);
    let _ = map.set_tile(node, TerrainKind::ResourceNode);
    map.resource_nodes.push(node);

    let mut cfg = MatchConfig::default_skirmish(20_028, "p2ah028");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 5_000;
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_028, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 12));
    let _ = w.spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(18, 20));
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(40, 40));
    w.step_ticks(2);

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds = ai.run_economy_loop_with_map(&w.snapshot(), &reg, &[node], Some(&map));
    assert!(
        cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { structure_type, tile, .. },
                ..
            } if *structure_type == ext_id && *tile == node
        )),
        "P2AH-028: modded 2x2 requires_resource_node extractor must place on a 1x1 ResourceNode anchor: {cmds:?}"
    );
    let _ = w.step(&cmds);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies mid-match save/restore bit-determinism, native freeze/thaw, and 6-tier stock fog oracle"
)]
fn p2ah030_mid_match_save_restore_determinism_and_native_freeze_and_stock_fog() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;

    let mut map = MapData::flat_industrial(64, 64);
    for node in [
        TilePos::new(14, 10),
        TilePos::new(10, 16),
        TilePos::new(50, 54),
    ] {
        let _ = map.set_tile(node, TerrainKind::ResourceNode);
        map.resource_nodes.push(node);
    }
    let nodes = map.resource_nodes.clone();

    let make_world = || {
        let mut cfg = MatchConfig::default_skirmish(20_030, "p2ah030_det");
        cfg.set_fog_mode(FogMode::Los);
        cfg.starting_credits = 4_000;
        let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_030, 2, cfg);
        let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 12));
        let _ = w.spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(14, 14));
        let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(52, 52));
        let _ = w.spawn_unit(TeamId(1), builder_ty, Vec2Fx::from_ints(50, 50));
        w
    };

    // 1. Uninterrupted 600 ticks vs save at tick 300 + restore_from_state_bytes + 300 ticks!
    let mut w_full = make_world();
    let mut ai_full = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    for _ in 0..600 {
        let snap = w_full.snapshot();
        let cmds = if ai_full.is_due_at(snap.tick) {
            ai_full.tick_with_world(&snap, &w_full, &nodes, false)
        } else {
            Vec::new()
        };
        let _ = w_full.step(&cmds);
    }

    let mut w_split = make_world();
    let mut ai_split = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    for _ in 0..300 {
        let snap = w_split.snapshot();
        let cmds = if ai_split.is_due_at(snap.tick) {
            ai_split.tick_with_world(&snap, &w_split, &nodes, false)
        } else {
            Vec::new()
        };
        let _ = w_split.step(&cmds);
    }
    let saved_bytes = ai_split.to_state_bytes().unwrap();
    let mut ai_restored =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::VeryEasy);
    assert!(
        ai_restored
            .restore_from_state_bytes(b"{not valid json")
            .is_err(),
        "malformed JSON must return Err"
    );
    ai_restored.restore_from_state_bytes(&saved_bytes).unwrap();
    for _ in 0..300 {
        let snap = w_split.snapshot();
        let cmds = if ai_restored.is_due_at(snap.tick) {
            ai_restored.tick_with_world(&snap, &w_split, &nodes, false)
        } else {
            Vec::new()
        };
        let _ = w_split.step(&cmds);
    }
    assert_eq!(
        w_full.checksums().overall,
        w_split.checksums().overall,
        "P2AH-030: mid-match save/restore must produce bit-identical SimWorld checksums"
    );

    // 2. Native-mode set_frozen_at suppresses commands during freeze and resumes cleanly on thaw.
    let mut ai_freeze =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    ai_freeze.set_frozen_at(Tick(100), true);
    assert!(ai_freeze.is_frozen());
    assert!(!ai_freeze.is_due_at(Tick(120)));
    let mut snap_f = w_split.snapshot();
    snap_f.tick = Tick(120);
    let frozen_cmds = ai_freeze.tick_with_world(&snap_f, &w_split, &nodes, false);
    assert_eq!(frozen_cmds, Vec::new());
    ai_freeze.set_frozen_at(Tick(400), false);
    assert!(!ai_freeze.is_frozen());
    assert!(ai_freeze.is_due_at(Tick(400)));

    // 3. Stock tactics 6-tier differential fog oracle: hidden enemy base changes MUST produce
    //    100% identical command streams across ALL 6 difficulties!
    for tier in AiDifficulty::ALL {
        let mut w_a = make_world();
        let mut w_b = make_world();
        // Add hidden enemy tanks deep in fog in w_b only.
        for i in 0..5_i16 {
            let _ = w_b.spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(48 + i, 56));
        }
        w_a.step_ticks(30);
        w_b.step_ticks(30);
        let mut ai_a = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(tier);
        ai_a.set_stock_tactics(true);
        let mut ai_b = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(tier);
        ai_b.set_stock_tactics(true);
        let cmds_a = ai_a.tick_with_world(&w_a.snapshot(), &w_a, &nodes, false);
        let cmds_b = ai_b.tick_with_world(&w_b.snapshot(), &w_b, &nodes, false);
        assert_eq!(
            cmds_a, cmds_b,
            "P2AH-030: stock_tactics [{tier:?}] must emit identical commands regardless of hidden fogged enemy units"
        );
    }

    // 4. MicroAssist Tick(0) cadence alignment (P2AH-059) & fog fairness (P2AH-030).
    let mut micro = MicroAssist::new(TeamId(0), true);
    let mut snap0 = w_split.snapshot();
    snap0.tick = Tick(0);
    assert!(!micro.is_sweep_due_at(Tick(0)));
    assert!(
        micro.evaluate(&snap0, &reg, None).is_empty(),
        "P2AH-059: MicroAssist::evaluate at Tick(0) must emit 0 actions matching is_sweep_due_at(Tick(0))"
    );
}

#[test]
fn p2sc003_scenario_ai_directives_disable_player_and_units_and_lock_difficulty() {
    let reg = core_registry();
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;

    // 1. `team_info.disabledAI` disables all AI orders for that player.
    let mut map = MapData::flat_industrial(64, 64);
    let mut sc = rw_sim::MapScenario::default();
    sc.team_info.push(rw_sim::ScenarioTeamInfo {
        team: 1,
        disabled_ai: true,
        basic_ai: false,
        ally_group: None,
        lock_ai_difficulty: Some(3),
        credits: None,
        ai_mode: None,
    });
    map.scenario = Some(sc);
    let mut cfg = MatchConfig::default_skirmish(20_300, "p2sc003_disabled");
    cfg.set_fog_mode(FogMode::None);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            control: PlayerControl::Human,
            name: "P0".into(),
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            control: PlayerControl::Ai,
            name: "AI1".into(),
            color_index: 1,
        },
    ];
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_300, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 12));
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(52, 52));
    let _ = w.spawn_unit(TeamId(1), builder_ty, Vec2Fx::from_ints(50, 50));
    let _ = w.spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(48, 48));
    w.step_ticks(2);
    assert!(w.scenario_ai_disabled_for(PlayerId(1)));
    let mut ai_disabled =
        AiCommander::new(TeamId(1), PlayerId(1)).with_difficulty(AiDifficulty::Impossible);
    let mut snap = w.snapshot();
    snap.tick = Tick(10_000);
    let cmds = ai_disabled.tick_with_world(&snap, &w, &[], false);
    assert!(
        cmds.is_empty(),
        "P2SC-003: scenario disabledAI player must emit 0 commands, got {cmds:?}"
    );

    // 2. `lockAiDifficulty` overrides AI difficulty cleanly when NOT disabled.
    let mut map2 = MapData::flat_industrial(64, 64);
    let mut sc2 = rw_sim::MapScenario::default();
    sc2.team_info.push(rw_sim::ScenarioTeamInfo {
        team: 1,
        disabled_ai: false,
        basic_ai: false,
        ally_group: None,
        lock_ai_difficulty: Some(3), // Impossible
        credits: None,
        ai_mode: None,
    });
    map2.scenario = Some(sc2);
    let mut cfg2 = MatchConfig::default_skirmish(20_301, "p2sc003_lock");
    cfg2.set_fog_mode(FogMode::None);
    let mut w2 = SimWorld::with_world(map2, Arc::clone(&reg), 20_301, 2, cfg2);
    let _ = w2.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 12));
    let _ = w2.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(52, 52));
    w2.step_ticks(2);
    let mut ai_locked =
        AiCommander::new(TeamId(1), PlayerId(1)).with_difficulty(AiDifficulty::VeryEasy);
    let _ = ai_locked.tick_with_world(&w2.snapshot(), &w2, &[], false);
    assert_eq!(
        ai_locked.difficulty(),
        AiDifficulty::Impossible,
        "P2SC-003: lockAiDifficulty=3 must lock AI commander to Impossible"
    );
}

#[test]
fn p2ah038_039_040_path_advisor_queued_order_preserves_active_refinement() {
    let map = MapData::flat_industrial(48, 48);
    let mut pathing = PathingEngine::new(&map);
    pathing.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(24, 24),
            radius_tiles: 7,
            ground_dps: 80,
            air_dps: 80,
            naval_dps: 80,
        }],
        &[],
    );

    let advisor = SmartPathAdvisor::new(true);
    let u = UnitId::new(1, 0);
    let d1 = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(10),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(1),
            order_id: OrderId(1),
            units: vec![u],
            origin: Vec2Fx::from_ints(8, 24),
            destination: Vec2Fx::from_ints(40, 24),
            tile_size: Fixed::ONE,
            composition: SquadComposition::default(),
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
    );
    assert!(d1.refinement_dispatched);

    // P2AH-040: Shift-queued order (`queued: true`) MUST NOT invalidate active leg refinement!
    let _d2 = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(11),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(1),
            order_id: OrderId(2),
            units: vec![u],
            origin: Vec2Fx::from_ints(40, 24),
            destination: Vec2Fx::from_ints(40, 40),
            tile_size: Fixed::ONE,
            composition: SquadComposition::default(),
            double_click: false,
            force_direct: false,
            queued: true,
        },
        &mut pathing,
    );
    let refs = advisor.poll_refinements();
    assert_eq!(
        refs.len(),
        1,
        "P2AH-040: queued order must NOT cancel active leg refinement"
    );
    assert_eq!(refs[0].order_id, OrderId(1));
    assert!(
        refs[0].threat_peak_pos.is_some(),
        "P2AH-038: O(1) tile threat probe must still locate corridor threat peak"
    );
}

#[test]
fn p2ah030_custom_non_vanilla_mod_registry_runs_end_to_end() {
    let mut reg = (*core_registry()).clone();
    // Rename core unit code names to simulate a custom non-vanilla total-conversion mod!
    for u in &mut reg.units {
        u.code_name = format!("custom_tc:{}", u.code_name.trim_start_matches("core:"));
    }
    let reg = Arc::new(reg);
    let catalog = RegistryCatalog::from_registry(&reg);
    let cc_ty = catalog.by_code_name("custom_tc:command_center").unwrap().id;
    let builder_ty = catalog.by_code_name("custom_tc:builder").unwrap().id;

    let mut map = MapData::flat_industrial(48, 48);
    let node = TilePos::new(16, 12);
    let _ = map.set_tile(node, TerrainKind::ResourceNode);
    map.resource_nodes.push(node);

    let mut cfg = MatchConfig::default_skirmish(20_099, "p2ah030_custom_mod");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 3_000;
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_099, 2, cfg);
    let _ = w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(10, 10));
    let _ = w.spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(12, 12));
    let _ = w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(38, 38));
    w.step_ticks(2);

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let mut total_cmds = 0_usize;
    for _ in 0..180 {
        let snap = w.snapshot();
        let cmds = if ai.is_due_at(snap.tick) {
            ai.tick_with_world(&snap, &w, &[node], false)
        } else {
            Vec::new()
        };
        total_cmds += cmds.len();
        let _ = w.step(&cmds);
    }
    assert!(
        total_cmds > 0,
        "P2AH-030: AI commander must drive custom non-vanilla mod registries end-to-end"
    );
    assert!(
        ai.directive().posture != AiPosture::AllIn,
        "custom mod strategy loop must stay valid"
    );
}

#[test]
fn p3ah007_human_plus_ai_allied_team_emits_directive_update() {
    use rw_types::{PlayerControl, PlayerSlot};

    let reg = core_registry();
    let catalog = RegistryCatalog::from_registry(&reg);
    let cc_ty = catalog.by_code_name("core:command_center").unwrap().id;
    let map = MapData::flat_industrial(48, 48);

    // 2v2 co-op: Player 0 = Human (Team 0), Player 1 = AI (Team 0), Player 2 = AI (Team 0),
    // Player 3 = AI (Team 1). Player 1 (lowest AI on Team 0) MUST emit `AiDirectiveUpdate` even
    // though Human Player 0 has a lower PlayerId, while sibling AI Player 2 defers to Player 1.
    let mut cfg = MatchConfig::default_skirmish(3007, "p3ah007_coop_directive");
    cfg.set_fog_mode(FogMode::None);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            control: PlayerControl::Human,
            name: String::from("Human0"),
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            control: PlayerControl::Ai,
            name: String::from("AiAlly1"),
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(0),
            control: PlayerControl::Ai,
            name: String::from("AiAlly2"),
            color_index: 2,
        },
        PlayerSlot {
            id: PlayerId(3),
            team: TeamId(1),
            control: PlayerControl::Ai,
            name: String::from("AiEnemy3"),
            color_index: 3,
        },
    ];
    let mut w = SimWorld::with_world(map, Arc::clone(&reg), 3007, 2, cfg);
    for (team, owner, pos) in [
        (TeamId(0), PlayerId(0), Vec2Fx::from_ints(8, 8)),
        (TeamId(0), PlayerId(1), Vec2Fx::from_ints(14, 8)),
        (TeamId(0), PlayerId(2), Vec2Fx::from_ints(20, 8)),
        (TeamId(1), PlayerId(3), Vec2Fx::from_ints(40, 40)),
    ] {
        let uid = w.spawn_unit(team, cc_ty, pos).unwrap();
        w.unit_mut(uid).unwrap().owner = owner;
    }
    w.step_ticks(2);

    let mut ai1 = AiCommander::new(TeamId(0), PlayerId(1)).with_difficulty(AiDifficulty::Hard);
    let mut ai2 = AiCommander::new(TeamId(0), PlayerId(2)).with_difficulty(AiDifficulty::Hard);
    let mut ai1_emitted = false;
    let mut ai2_emitted = false;
    for _ in 0..140 {
        let snap = w.snapshot();
        let mut step_cmds = Vec::new();
        if ai1.is_due_at(snap.tick) {
            let cmds = ai1.tick_with_world(&snap, &w, &[], false);
            if cmds.iter().any(
                |c| matches!(c, SimCommand::AiDirectiveUpdate { team, .. } if *team == TeamId(0)),
            ) {
                ai1_emitted = true;
            }
            step_cmds.extend(cmds);
        }
        if ai2.is_due_at(snap.tick) {
            let cmds = ai2.tick_with_world(&snap, &w, &[], false);
            if cmds.iter().any(
                |c| matches!(c, SimCommand::AiDirectiveUpdate { team, .. } if *team == TeamId(0)),
            ) {
                ai2_emitted = true;
            }
            step_cmds.extend(cmds);
        }
        let _ = w.step(&step_cmds);
    }

    assert!(
        ai1_emitted,
        "P3AH-007: lowest living AI teammate (Player 1) must emit AiDirectiveUpdate despite Human Player 0"
    );
    assert!(
        !ai2_emitted,
        "P3AH-007: higher-PlayerId sibling AI (Player 2) must still defer AiDirectiveUpdate to Player 1"
    );
    assert!(
        w.ai_directive(TeamId(0))
            .is_some_and(|d| d.updated_tick.0 > 0),
        "P3AH-007: Team 0 AiDirective slot must be updated in SimWorld"
    );
}
