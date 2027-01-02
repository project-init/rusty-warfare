//! Pass 4 Wave 4.1A Sim Core, Fog, Scenarios, Classic TMX & Work regression tests
//! (`P4SC-001`..`P4SC-008`).

#![forbid(unsafe_code)]
#![expect(
    clippy::expect_used,
    reason = "integration regression fixtures expect valid core prototypes, maps, and handles"
)]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rw_sim::{
    ActionAvailability, CombatStateSnapshot, FogState, MapData, MapScenario, SimCommand, SimWorld,
    UnitVisibility,
    map::{ScenarioTeamInfo, ScenarioTriggerDef, ScenarioTriggerKind},
    tmx::{TmxError, parse_tmx_str_with_dir},
};
use rw_types::{
    AbilityId, Fixed, FogMode, MatchConfig, ModularSlotAction, ModularSlotKind, PlayerCommand,
    PlayerControl, PlayerId, PlayerSlot, TeamId, TerrainKind, TilePos, UnitTypeId, Vec2Fx,
};

use crate::common::core_registry;

fn core_type(slug: &str) -> UnitTypeId {
    core_registry()
        .unit_by_code_name(slug)
        .expect("missing core unit")
        .id
}

fn core_ability_id(slug: &str) -> AbilityId {
    core_registry()
        .ability_by_code_name(slug)
        .expect("missing core ability")
        .id
}

fn ability_slot_index(unit_slug: &str, ab_id: AbilityId) -> usize {
    core_registry()
        .unit_by_code_name(unit_slug)
        .expect("missing core unit")
        .abilities
        .iter()
        .position(|&a| a == ab_id)
        .expect("ability must belong to unit")
}

fn sandbox_world(seed: u64, w: u16, h: u16) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "p4_sim_core");
    cfg.starting_credits = 500_000;
    cfg.set_fog_mode(FogMode::None);
    cfg.fog_mode = Some(FogMode::None);
    cfg.mode_rules
        .get_or_insert_with(Default::default)
        .is_sandbox = true;
    SimWorld::with_world(
        MapData::flat_industrial(w, h),
        Arc::clone(core_registry()),
        seed,
        2,
        cfg,
    )
}

#[test]
fn p4sc_001_import_combat_state_preserves_cliff_los_on_default_elevation_map() {
    let mut map = MapData::flat_industrial(40, 40);
    for y in 6..34 {
        map.set_tile(TilePos::new(18, y), TerrainKind::MegastructureCliff);
    }
    // Simulate a procedural or classic TMX map without an explicit elevation layer:
    // default elevations (IndustrialFloor = 3, MegastructureCliff = 4) must survive serde round-trip.
    map.elevation.clear();

    let mut cfg = MatchConfig::default_skirmish(40_001, "p4sc_001_cliff_los");
    cfg.set_fog_mode(FogMode::Los);
    cfg.fog_mode = Some(FogMode::Los);
    cfg.elevation_tactics = true;

    let mut world = SimWorld::with_world(
        map.clone(),
        Arc::clone(core_registry()),
        40_001,
        2,
        cfg.clone(),
    );
    let tank_ty = core_type("tank");
    let _observer = world
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(14, 20))
        .expect("spawn team 0 tank");
    let enemy = world
        .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(22, 20))
        .expect("spawn team 1 tank behind cliff");

    world.step_ticks(3);
    assert_eq!(
        world.unit_visibility(TeamId(0), enemy),
        UnitVisibility::Hidden,
        "P4SC-001 control: cliff wall must block ground LOS before snapshot export"
    );
    assert_ne!(
        world.fog().tile_state(TeamId(0), TilePos::new(22, 20)),
        FogState::Visible,
        "P4SC-001 control: tile behind cliff must not be visible before export"
    );

    // Round-trip through postcard so `#[serde(skip)]` fields (`cliff_heights`) are rehydrated.
    let snap = world.export_combat_state();
    let encoded = postcard::to_stdvec(&snap).expect("encode CombatStateSnapshot");
    let decoded: CombatStateSnapshot =
        postcard::from_bytes(&encoded).expect("decode CombatStateSnapshot");

    let mut reloaded = SimWorld::with_world(map, Arc::clone(core_registry()), 40_001, 2, cfg);
    reloaded.import_combat_state(decoded);

    // Advance both worlds past several fog refresh cycles so rehydrated cliff_heights are exercised.
    world.step_ticks(20);
    reloaded.step_ticks(20);

    assert_eq!(
        reloaded.unit_visibility(TeamId(0), enemy),
        UnitVisibility::Hidden,
        "P4SC-001: cliff wall must still block ground LOS after import_combat_state"
    );
    assert_ne!(
        reloaded.fog().tile_state(TeamId(0), TilePos::new(22, 20)),
        FogState::Visible,
        "P4SC-001: tile behind cliff must remain occluded after import_combat_state"
    );
    assert_eq!(
        world.checksums(),
        reloaded.checksums(),
        "P4SC-001: live and snapshot-reloaded worlds must produce bit-identical checksums"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers mid-deploy, mid-InstallBlink, deployed hovertank, deployed mobile_turret, and modular spider clones"
)]
fn p4sc_002_sandbox_clone_resets_transient_timers_syncs_deployed_and_drops_unpaid_modular_queues() {
    let deploy_ab = core_ability_id("deploy_fortify");
    let install_blink_ab = core_ability_id("gunship_install_blink");

    // 1. Mid-deploy clone must not inherit `deploy_transition_ticks > 0` without a work queue.
    {
        let mut w = sandbox_world(40_002, 48, 48);
        let ht = w
            .spawn_unit(
                TeamId(0),
                core_type("support_hovertank"),
                Vec2Fx::from_ints(16, 16),
            )
            .expect("spawn support_hovertank");
        let ev = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![ht],
                ability: deploy_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(ev.abilities.len(), 1);
        w.step_ticks(5);
        assert!(
            w.unit(ht).unwrap().deploy_transition_ticks > 0,
            "source hovertank must be mid-deploy"
        );
        assert!(!w.unit(ht).unwrap().is_deployed);

        let _ = w.step(&[SimCommand::SandboxCloneAt {
            pos: Vec2Fx::from_ints(16, 16),
            count: 1,
        }]);
        let clone_id = w
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.id != ht)
            .expect("cloned hovertank")
            .id;
        let clone = w.unit(clone_id).unwrap();
        assert!(!clone.is_deployed);
        assert_eq!(clone.deploy_transition_ticks, 0);
        assert!(!clone.deploy_target_state);
        assert_eq!(clone.move_speed, clone.base_move_speed);
        assert!(clone.move_speed > Fixed::ZERO);

        // Clone must NOT be soft-locked: deploying it directly must activate and complete.
        let ev_clone = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![clone_id],
                ability: deploy_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(
            ev_clone.abilities.len(),
            1,
            "P4SC-002: mid-deploy clone must not be soft-locked out of DeployToggle"
        );
        w.step_ticks(200);
        assert!(
            w.unit(clone_id).unwrap().is_deployed,
            "P4SC-002: cloned hovertank must finish deploying cleanly"
        );
    }

    // 2. Mid-InstallBlink clone must clear `blink_install_ticks` and allow InstallBlink + Deploy.
    {
        let mut w = sandbox_world(40_003, 48, 48);
        let ht = w
            .spawn_unit(
                TeamId(0),
                core_type("support_hovertank"),
                Vec2Fx::from_ints(16, 16),
            )
            .expect("spawn support_hovertank");
        let ev = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![ht],
                ability: install_blink_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(ev.abilities.len(), 1);
        w.step_ticks(5);
        assert!(w.unit(ht).unwrap().blink_install_ticks > 0);
        assert!(!w.unit(ht).unwrap().has_blink_upgrade);

        let _ = w.step(&[SimCommand::SandboxCloneAt {
            pos: Vec2Fx::from_ints(16, 16),
            count: 1,
        }]);
        let clone_id = w
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.id != ht)
            .expect("cloned hovertank")
            .id;
        assert_eq!(w.unit(clone_id).unwrap().blink_install_ticks, 0);
        assert!(!w.unit(clone_id).unwrap().has_blink_upgrade);

        let ev_clone = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![clone_id],
                ability: install_blink_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(
            ev_clone.abilities.len(),
            1,
            "P4SC-002: mid-InstallBlink clone must not be soft-locked out of InstallBlink"
        );
    }

    // 3. Deployed support_hovertank clone synchronizes deployed max_shield and preserves shield.
    {
        let mut w = sandbox_world(40_004, 48, 48);
        let ht = w
            .spawn_unit(
                TeamId(0),
                core_type("support_hovertank"),
                Vec2Fx::from_ints(20, 20),
            )
            .expect("spawn support_hovertank");
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![ht],
                ability: deploy_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        w.step_ticks(300);
        let orig_shield = w.unit(ht).unwrap().shield;
        assert!(w.unit(ht).unwrap().is_deployed);
        assert_eq!(w.unit(ht).unwrap().max_shield, 5_000);
        assert!(
            orig_shield >= 100,
            "deployed support_hovertank must recharge shield before cloning (got {orig_shield})"
        );

        let _ = w.step(&[SimCommand::SandboxCloneAt {
            pos: Vec2Fx::from_ints(20, 20),
            count: 1,
        }]);
        let clone_id = w
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.id != ht)
            .expect("cloned deployed hovertank")
            .id;
        let clone = w.unit(clone_id).unwrap();
        assert!(clone.is_deployed);
        assert!(!clone.is_structure);
        assert_eq!(clone.max_shield, 5_000);
        assert!(
            clone.shield >= orig_shield,
            "deployed hovertank clone must keep shield clamped to deployed max_shield (got {}, expected >= {orig_shield})",
            clone.shield
        );
        assert_eq!(clone.move_speed, Fixed::ZERO);
        assert_eq!(clone.deploy_transition_ticks, 0);

        // Deployed clone must undeploy cleanly.
        let ev_undep = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![clone_id],
                ability: deploy_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(ev_undep.abilities.len(), 1);
        w.step_ticks(200);
        assert!(!w.unit(clone_id).unwrap().is_deployed);
    }

    // 4. Deployed mobile_turret clone synchronizes `is_structure`, `radius`, `max_shield`,
    //    pathing dynamic building obstacles, and `SellStructure`.
    {
        let mut w = sandbox_world(40_005, 48, 48);
        let mt = w
            .spawn_unit(
                TeamId(0),
                core_type("mobile_turret"),
                Vec2Fx::from_ints(20, 20),
            )
            .expect("spawn mobile_turret");
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![mt],
                ability: deploy_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        w.step_ticks(300);
        let orig = w.unit(mt).unwrap().clone();
        assert!(orig.is_deployed);
        assert!(orig.is_structure);
        assert_eq!(orig.max_shield, 500);
        assert!(orig.shield > 0);

        let _ = w.step(&[SimCommand::SandboxCloneAt {
            pos: Vec2Fx::from_ints(20, 20),
            count: 1,
        }]);
        let clone_id = w
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.id != mt)
            .expect("cloned deployed mobile_turret")
            .id;
        let clone = w.unit(clone_id).unwrap().clone();
        assert!(clone.is_deployed);
        assert!(
            clone.is_structure,
            "P4SC-002: deployed mobile_turret clone must set is_structure = true"
        );
        assert_eq!(clone.max_shield, 500);
        assert!(clone.shield >= orig.shield);
        assert_eq!(clone.radius, orig.radius);
        assert_eq!(clone.move_speed, Fixed::ZERO);
        let clone_tile = w.map().world_to_tile(clone.pos);
        assert!(
            w.pathing().is_building_blocked(clone_tile),
            "P4SC-002: deployed mobile_turret clone must register its building obstacle in pathing"
        );

        // Must be sellable as a deployed structure.
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SellStructure {
                structure: clone_id,
            },
        }]);
        assert!(
            w.unit(clone_id).is_none(),
            "P4SC-002: deployed mobile_turret clone must be sellable via SellStructure"
        );
    }

    // 5. Modular Spider clone keeps completed installed modules without ghost unpaid work queues.
    {
        let mut w = sandbox_world(40_006, 48, 48);
        let spider = w
            .spawn_unit(
                TeamId(0),
                core_type("modular_spider"),
                Vec2Fx::from_ints(20, 20),
            )
            .expect("spawn modular_spider");
        // Install SmallGun on slot 0 and let it complete.
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::ModularSlotAction {
                unit: spider,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
            },
        }]);
        w.step_ticks(1_010);
        assert!(w.unit(spider).unwrap().modular_slot_work[0].completed);

        // Queue a paid T2 upgrade on slot 0 AND start an incomplete GunTurret install on slot 1.
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::ModularSlotAction {
                    unit: spider,
                    slot_index: 0,
                    action: ModularSlotAction::Upgrade(ModularSlotKind::SmallGunT2),
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::ModularSlotAction {
                    unit: spider,
                    slot_index: 1,
                    action: ModularSlotAction::Install(ModularSlotKind::GunTurret),
                },
            },
        ]);
        w.step_ticks(5);
        assert_eq!(
            w.unit(spider).unwrap().modular_slot_children[0]
                .work_queue
                .len(),
            1
        );
        assert!(!w.unit(spider).unwrap().modular_slot_work[1].completed);

        let _ = w.step(&[SimCommand::SandboxCloneAt {
            pos: Vec2Fx::from_ints(20, 20),
            count: 1,
        }]);
        let clone_id = w
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.id != spider)
            .expect("cloned modular_spider")
            .id;
        let clone = w.unit(clone_id).unwrap();
        assert_eq!(clone.modular_slots[0].kind, ModularSlotKind::SmallGun);
        assert!(clone.modular_slot_work[0].completed);
        assert!(clone.modular_slot_work[0].pending_action.is_none());
        assert_eq!(clone.modular_slot_work[0].action_paid_credits, 0);
        assert!(
            clone.modular_slot_children[0].work_queue.is_empty(),
            "P4SC-002: clone must not inherit unpaid in-progress modular work queues"
        );
        assert!(
            !clone.modular_slots[1].is_occupied(),
            "P4SC-002: incomplete mid-install slot must not be cloned half-built"
        );

        // Destroying ONLY the cloned spider must NOT mint free credits from unpaid queued upgrades.
        let credits_before_kill = w.player_credits(PlayerId(0));
        let clone_pos = w.unit(clone_id).unwrap().pos;
        let _ = w.step(&[SimCommand::SandboxKillAt {
            pos: clone_pos,
            radius: Fixed::from_ratio(1, 4),
        }]);
        assert!(
            w.unit(spider).is_some(),
            "original spider must remain alive when killing only the clone"
        );
        assert!(
            w.unit(clone_id).is_none(),
            "cloned spider must be destroyed"
        );
        assert_eq!(
            w.player_credits(PlayerId(0)),
            credits_before_kill,
            "P4SC-002: killing cloned Modular Spider must not refund unspent credits"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies same-tick multi-socket install, T2 upgrade, and reclaim independence via UseAbility"
)]
fn p4sc_003_modular_spider_use_ability_sockets_independent_without_parent_cooldown() {
    let mut w = sandbox_world(40_007, 48, 48);
    let spider = w
        .spawn_unit(
            TeamId(0),
            core_type("modular_spider"),
            Vec2Fx::from_ints(24, 24),
        )
        .expect("spawn modular_spider");

    let install_sg = core_ability_id("modular_install_small_gun");
    let upgrade_sg = core_ability_id("modular_upgrade_small_gun_t2");
    let reclaim_ab = core_ability_id("modular_reclaim_slot");
    let install_sg_idx = ability_slot_index("modular_spider", install_sg);
    let upgrade_sg_idx = ability_slot_index("modular_spider", upgrade_sg);
    let reclaim_ab_idx = ability_slot_index("modular_spider", reclaim_ab);

    // 1. Six identical `UseAbility(modular_install_small_gun)` commands on the SAME tick must
    //    populate all 6 sockets independently with zero parent-wide cooldown!
    let install_cmds: Vec<SimCommand> = (0..6)
        .map(|_| SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![spider],
                ability: install_sg,
                target_point: None,
                target_unit: None,
            },
        })
        .collect();
    let ev_inst = w.step(&install_cmds);
    assert_eq!(
        ev_inst.abilities.len(),
        6,
        "P4SC-003: all 6 Modular Spider sockets must accept same-tick UseAbility installs"
    );
    assert_eq!(w.unit(spider).unwrap().modular_slots_used, 6);
    assert_eq!(
        w.unit(spider)
            .unwrap()
            .ability_cooldown_until_ms
            .get(install_sg_idx)
            .copied()
            .unwrap_or(0),
        0,
        "P4SC-003: modular_install_small_gun must not record a parent cooldown"
    );

    // Wait for all 6 SmallGun sockets to finish self-build.
    w.step_ticks(1_010);
    assert!((0..6).all(|i| w.unit(spider).unwrap().modular_slot_work[i].completed));

    // 2. Six identical `UseAbility(modular_upgrade_small_gun_t2)` commands on the SAME tick must
    //    start upgrades across all 6 sockets with zero parent cooldown, and action_availability
    //    must never report "Cooling down" while eligible sockets remain.
    assert_eq!(
        w.action_availability(spider, upgrade_sg, None, None),
        ActionAvailability::Valid
    );
    let upgrade_cmds: Vec<SimCommand> = (0..6)
        .map(|_| SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![spider],
                ability: upgrade_sg,
                target_point: None,
                target_unit: None,
            },
        })
        .collect();
    let ev_upg = w.step(&upgrade_cmds);
    assert_eq!(
        ev_upg.abilities.len(),
        6,
        "P4SC-003: all 6 sockets must accept same-tick UseAbility upgrades"
    );
    assert_eq!(
        w.unit(spider)
            .unwrap()
            .ability_cooldown_until_ms
            .get(upgrade_sg_idx)
            .copied()
            .unwrap_or(0),
        0,
        "P4SC-003: modular_upgrade_small_gun_t2 must not record a parent cooldown"
    );

    // Wait for T2 upgrades to finish.
    w.step_ticks(970);
    assert!(
        (0..6)
            .all(|i| w.unit(spider).unwrap().modular_slots[i].kind == ModularSlotKind::SmallGunT2)
    );

    // 3. Three same-tick `UseAbility(modular_reclaim_slot)` calls must queue reclaim on 3 sockets
    //    independently while leaving action_availability == Valid for the remaining 3 sockets!
    let reclaim_cmds: Vec<SimCommand> = (0..3)
        .map(|_| SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![spider],
                ability: reclaim_ab,
                target_point: None,
                target_unit: None,
            },
        })
        .collect();
    let ev_rec = w.step(&reclaim_cmds);
    assert_eq!(
        ev_rec.abilities.len(),
        3,
        "P4SC-003: multiple same-tick UseAbility reclaims must succeed across independent sockets"
    );
    assert_eq!(
        w.unit(spider)
            .unwrap()
            .ability_cooldown_until_ms
            .get(reclaim_ab_idx)
            .copied()
            .unwrap_or(0),
        0,
        "P4SC-003: modular_reclaim_slot must not record a parent cooldown"
    );
    assert_eq!(
        w.action_availability(spider, reclaim_ab, None, None),
        ActionAvailability::Valid,
        "P4SC-003: action_availability must stay Valid while 3 other completed sockets can reclaim"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies isolated shooter reveal scoping, victim mini-bubble restamp, snapshot parity, and expiry"
)]
fn p4sc_004_isolated_player_fog_shooter_reveals_scoped_to_victim_and_stamps_mini_bubble() {
    let mut map = MapData::flat_industrial(64, 64);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        share_fog_with_allies: false,
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        ..MapScenario::default()
    });
    let mut cfg = MatchConfig::default_skirmish(40_008, "p4sc_004_isolated_shooter");
    cfg.set_fog_mode(FogMode::Los);
    cfg.fog_mode = Some(FogMode::Los);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            control: PlayerControl::Human,
            name: String::from("Seat 0"),
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            control: PlayerControl::Human,
            name: String::from("Allied Seat 1"),
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            control: PlayerControl::Ai,
            name: String::from("Enemy Seat 2"),
            color_index: 2,
        },
    ];

    let mut w = SimWorld::with_world(
        map.clone(),
        Arc::clone(core_registry()),
        40_008,
        2,
        cfg.clone(),
    );
    w.set_reveal_on_fire(true);
    assert!(!w.shares_fog_with_allies());
    assert!(w.reveal_on_fire());

    // Seat 0 builder (sight = 14 t) at (48, 24) (due east of shooter), isolated allied Seat 1 far
    // away at (8, 56), and enemy Seat 2 artillery_turret_t1 (sight = 20 t, range = 17.5 t,
    // reload = 220 t) at (32, 24) -> 16 tiles apart (outside Seat 0 sight, inside enemy range!).
    let victim = w
        .spawn_unit_for_player(PlayerId(0), core_type("builder"), Vec2Fx::from_ints(48, 24))
        .expect("spawn victim");
    let _ally = w
        .spawn_unit_for_player(PlayerId(1), core_type("builder"), Vec2Fx::from_ints(8, 56))
        .expect("spawn isolated ally");
    let shooter = w
        .spawn_unit_for_player(
            PlayerId(2),
            core_type("artillery_turret_t1"),
            Vec2Fx::from_ints(32, 24),
        )
        .expect("spawn enemy artillery");
    let shooter_tile = TilePos::new(32, 24);

    // Give victim plenty of HP so it survives while testing reveal + expiry.
    if let Some(v) = w.unit_mut(victim) {
        v.max_hp = 5_000;
        v.hp = 5_000;
        v.hp_f32_bits = 5_000.0_f32.to_bits();
    }

    // Step 1 tick for initial fog; before firing, neither Seat 0 nor allied Seat 1 sees shooter.
    let ev0 = w.step(&[]);
    assert_eq!(ev0.shots.len(), 0);
    assert_eq!(
        w.unit_visibility_for_player(PlayerId(0), shooter),
        UnitVisibility::Hidden
    );
    assert_eq!(
        w.unit_visibility_for_player(PlayerId(1), shooter),
        UnitVisibility::Hidden
    );
    assert_eq!(
        w.player_fog_tile_state(PlayerId(0), shooter_tile),
        FogState::Unexplored
    );
    assert_eq!(
        w.player_fog_tile_state(PlayerId(1), shooter_tile),
        FogState::Unexplored
    );

    // Step until the enemy artillery fires from fog at Seat 0's unit.
    let mut fired = false;
    for _ in 0..160 {
        let ev = w.step(&[]);
        if ev.shots.iter().any(|s| s.shooter == shooter) {
            fired = true;
            break;
        }
    }
    assert!(fired, "enemy artillery must fire at Seat 0 unit from fog");

    // Immediately on the firing tick:
    // - Victim Seat 0 sees the shooter AND gets the mini-bubble on the shooter's tile.
    // - Isolated allied Seat 1 sees NEITHER the shooter NOR any mini-bubble!
    assert_eq!(
        w.unit_visibility_for_player(PlayerId(0), shooter),
        UnitVisibility::Visible,
        "P4SC-004: victim seat must see enemy firing from fog"
    );
    assert_eq!(
        w.player_fog_tile_state(PlayerId(0), shooter_tile),
        FogState::Visible,
        "P4SC-004: victim seat's isolated fog grid must stamp shooter mini-bubble"
    );
    assert_eq!(
        w.unit_visibility_for_player(PlayerId(1), shooter),
        UnitVisibility::Hidden,
        "P4SC-004: isolated allied seat must NOT receive enemy shooter-reveal visibility"
    );
    assert_eq!(
        w.player_fog_tile_state(PlayerId(1), shooter_tile),
        FogState::Unexplored,
        "P4SC-004: isolated allied seat must NOT receive victim's mini-bubble"
    );

    // Advance 15 ticks (across fog refresh cycles while still well within 105-tick reveal window):
    // restamp_active_shooter_reveals_isolated must maintain the victim mini-bubble without leaking.
    w.step_ticks(15);
    assert_eq!(
        w.unit_visibility_for_player(PlayerId(0), shooter),
        UnitVisibility::Visible
    );
    assert_eq!(
        w.player_fog_tile_state(PlayerId(0), shooter_tile),
        FogState::Visible,
        "P4SC-004: victim mini-bubble must persist across fog refreshes during reveal window"
    );
    assert_eq!(
        w.unit_visibility_for_player(PlayerId(1), shooter),
        UnitVisibility::Hidden
    );
    assert_eq!(
        w.player_fog_tile_state(PlayerId(1), shooter_tile),
        FogState::Unexplored
    );

    // Snapshot round-trip must preserve isolated shooter reveals and checksums identically.
    let snap = w.export_combat_state();
    let bytes = postcard::to_stdvec(&snap).expect("encode snapshot");
    let decoded: CombatStateSnapshot = postcard::from_bytes(&bytes).expect("decode snapshot");
    let mut w2 = SimWorld::with_world(map, Arc::clone(core_registry()), 40_008, 2, cfg);
    w2.import_combat_state(decoded);
    assert_eq!(w.checksums(), w2.checksums());
    assert_eq!(
        w2.unit_visibility_for_player(PlayerId(0), shooter),
        UnitVisibility::Visible
    );
    assert_eq!(
        w2.unit_visibility_for_player(PlayerId(1), shooter),
        UnitVisibility::Hidden
    );

    // Step past REVEAL_ON_FIRE_TICKS (105t) while artillery is still reloading (220t):
    // victim's temporary reveal and mini-bubble must expire cleanly without leaking into explored/retained.
    w.step_ticks(95);
    assert_eq!(
        w.unit_visibility_for_player(PlayerId(0), shooter),
        UnitVisibility::Hidden,
        "P4SC-004: isolated shooter reveal must expire cleanly after 105 ticks"
    );
    assert_eq!(
        w.player_fog_tile_state(PlayerId(0), shooter_tile),
        FogState::Unexplored,
        "P4SC-004: temporary shooter mini-bubble must not permanently mark explored/retained sight"
    );
}

#[test]
fn p4sc_005_tmx_classic_confined_parent_tsx_resolves_and_rejects_escapes() {
    static NEXT_TMP_DIR: AtomicU64 = AtomicU64::new(0);
    let unique = format!(
        "rw_p4sc_005_{}_{}",
        std::process::id(),
        NEXT_TMP_DIR.fetch_add(1, Ordering::Relaxed)
    );
    let root: PathBuf = std::env::temp_dir().join(unique);
    let maps_root = root.join("maps_root");
    let tilesets_dir = maps_root.join("tilesets");
    fs::create_dir_all(&tilesets_dir).expect("create temp tilesets dir");

    let valid_tsx = r#"<?xml version="1.0" encoding="UTF-8"?>
<tileset name="units" tilewidth="20" tileheight="20" tilecount="2" columns="2">
  <tile id="0">
    <properties>
      <property name="water" value="true"/>
    </properties>
  </tile>
</tileset>"#;
    fs::write(tilesets_dir.join("units.tsx"), valid_tsx).expect("write confined units.tsx");
    fs::write(tilesets_dir.join("misc.tsx"), valid_tsx).expect("write confined misc.tsx");
    // Place a real `.tsx` OUTSIDE `maps_root` to verify escape rejection even for `.tsx` files!
    fs::write(root.join("escape.tsx"), valid_tsx).expect("write outside escape.tsx");

    let make_tmx = |source: &str| -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.0" orientation="orthogonal" width="2" height="2" tilewidth="20" tileheight="20">
  <tileset firstgid="1" source="{source}"/>
  <layer name="Ground" width="2" height="2">
    <data encoding="csv">1,1,1,1</data>
  </layer>
</map>"#
        )
    };

    // 1. Confined classic `..` paths resolve cleanly to `maps_root/tilesets/*.tsx`.
    for allowed_source in [
        "../../units.tsx",
        "../customMaps-alpha/misc.tsx",
        "../customMaps-beta/misc.tsx",
    ] {
        let loaded = parse_tmx_str_with_dir(&make_tmx(allowed_source), "classic", Some(&maps_root))
            .unwrap_or_else(|e| {
                panic!("P4SC-005: confined classic source '{allowed_source}' must load, got {e:?}")
            });
        assert_eq!(
            loaded.map.tile_at(TilePos::new(0, 0)),
            Some(TerrainKind::ShallowWater),
            "P4SC-005: tile properties from '{allowed_source}' must be parsed from confined .tsx"
        );
    }

    // 2. Any path escaping `maps_root`, non-`.tsx` traversal, absolute path, or Windows drive
    //    prefix must still be strictly rejected with `InvalidAttribute`.
    for rejected_source in [
        "../escape.tsx",
        "../../escape.tsx",
        "../../../Cargo.toml",
        "/etc/hosts",
        "C:\\Windows\\win.ini",
    ] {
        let err = parse_tmx_str_with_dir(&make_tmx(rejected_source), "escape", Some(&maps_root))
            .expect_err("P4SC-005: escaping or forbidden external tileset must fail");
        assert!(
            matches!(
                err,
                TmxError::InvalidAttribute {
                    element: "tileset",
                    attribute: "source",
                    ..
                }
            ),
            "P4SC-005: source='{rejected_source}' must fail with InvalidAttribute, got {err:?}"
        );
    }

    // 3. On Unix, a symlink inside `maps_root/tilesets/` pointing outside `maps_root` must also fail.
    #[cfg(unix)]
    {
        let symlink_path = tilesets_dir.join("escape_link.tsx");
        std::os::unix::fs::symlink(root.join("escape.tsx"), &symlink_path)
            .expect("create escaping symlink");
        let err = parse_tmx_str_with_dir(
            &make_tmx("../../escape_link.tsx"),
            "symlink_escape",
            Some(&maps_root),
        )
        .expect_err("P4SC-005: symlink escaping base_dir must be rejected");
        assert!(matches!(
            err,
            TmxError::InvalidAttribute {
                element: "tileset",
                attribute: "source",
                ..
            }
        ));
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "sets up multi-seat allied scenario verifying seat-scoped TeamDefeatTech trigger"
)]
fn p4sc_006_team_defeat_tech_evaluates_target_seat_not_entire_alliance() {
    let mut map = MapData::flat_industrial(40, 40);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        team_info: vec![
            ScenarioTeamInfo {
                team: 0,
                credits: None,
                ally_group: Some(0),
                ai_mode: None,
                lock_ai_difficulty: None,
                disabled_ai: false,
                basic_ai: false,
            },
            ScenarioTeamInfo {
                team: 1,
                credits: None,
                ally_group: Some(1),
                ai_mode: None,
                lock_ai_difficulty: None,
                disabled_ai: false,
                basic_ai: false,
            },
            ScenarioTeamInfo {
                team: 2,
                credits: None,
                ally_group: Some(1),
                ai_mode: None,
                lock_ai_difficulty: None,
                disabled_ai: false,
                basic_ai: false,
            },
        ],
        triggers: vec![
            ScenarioTriggerDef {
                id: String::from("seat1_defeated"),
                unique_id: String::from("seat1_defeated"),
                name: String::from("seat1_defeated"),
                kind: ScenarioTriggerKind::TeamDefeatTech,
                team: Some(1),
                all_to_activate: true,
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                id: String::from("on_seat1_defeated"),
                unique_id: String::from("on_seat1_defeated"),
                name: String::from("on_seat1_defeated"),
                kind: ScenarioTriggerKind::TeamTags {
                    add: vec![String::from("seat1_tech_wiped")],
                    remove: Vec::new(),
                },
                team: Some(0),
                activated_by: vec![String::from("seat1_defeated")],
                all_to_activate: true,
                ..ScenarioTriggerDef::default()
            },
        ],
        ..MapScenario::default()
    });

    let mut cfg = MatchConfig::default_skirmish(40_009, "p4sc_006_seat_defeat");
    cfg.set_fog_mode(FogMode::None);
    cfg.fog_mode = Some(FogMode::None);
    cfg.mode_rules
        .get_or_insert_with(Default::default)
        .is_sandbox = true;
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            control: PlayerControl::Human,
            name: String::from("Human 0"),
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            control: PlayerControl::Ai,
            name: String::from("Enemy Seat 1"),
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            control: PlayerControl::Ai,
            name: String::from("Allied Enemy Seat 2"),
            color_index: 2,
        },
    ];

    let mut w = SimWorld::with_world(map, Arc::clone(core_registry()), 40_009, 2, cfg);

    let _p0_cc = w
        .spawn_unit_for_player(
            PlayerId(0),
            core_type("command_center"),
            Vec2Fx::from_ints(6, 6),
        )
        .expect("spawn seat 0 cc");
    let seat1_factory = w
        .spawn_unit_for_player(
            PlayerId(1),
            core_type("land_factory_t1"),
            Vec2Fx::from_ints(20, 10),
        )
        .expect("spawn seat 1 factory");
    let _seat1_tank = w
        .spawn_unit_for_player(PlayerId(1), core_type("tank"), Vec2Fx::from_ints(24, 10))
        .expect("spawn seat 1 non-tech tank");
    let seat2_cc = w
        .spawn_unit_for_player(
            PlayerId(2),
            core_type("command_center"),
            Vec2Fx::from_ints(30, 30),
        )
        .expect("spawn allied seat 2 cc on same TeamId(1)");

    assert_eq!(w.unit(seat1_factory).unwrap().team, TeamId(1));
    assert_eq!(w.unit(seat2_cc).unwrap().team, TeamId(1));

    let has_tag = |world: &SimWorld| -> bool {
        world.scenario_runtime().is_some_and(|rt| {
            rt.team_tags
                .get(&0)
                .is_some_and(|tags| tags.iter().any(|t| t == "seat1_tech_wiped"))
        })
    };

    // While seat 1 still owns its Land Factory, TeamDefeatTech(team=1) must NOT activate
    // even across multiple 250 ms scenario trigger evaluation intervals.
    w.step_ticks(30);
    assert!(
        !has_tag(&w),
        "P4SC-006 control: seat 1 still has a live structure"
    );

    // Destroy ONLY seat 1's Land Factory; seat 1's non-tech tank and allied seat 2's Command
    // Center on the SAME TeamId(1) remain alive.
    let _ = w.step(&[SimCommand::SandboxKillAt {
        pos: Vec2Fx::from_ints(20, 10),
        radius: Fixed::from_int(1),
    }]);
    assert!(w.unit(seat1_factory).is_none());
    assert!(w.unit(seat2_cc).is_some());

    w.step_ticks(30);
    assert!(
        has_tag(&w),
        "P4SC-006: TeamDefeatTech(team=1) must activate for seat 1 even while allied seat 2 on TeamId(1) survives"
    );
}
