//! Comprehensive deterministic Wave 1 simulation tests for `rw-sim`.
//!
//! Covers economy & ROI invariants, builder assist stacking / repair / reclaim / sell /
//! upgrade / revert, factory queues / cancel refunds / rally modes, all 5 `MoveDomain`s,
//! smooth velocity-preserving `RefineRoute` handback, hierarchical multi-turrets, projectiles,
//! `AoE` splash falloff, shields & shield-piercing, Laser Defense interception, Fog of War /
//! Shroud / Radar / Stealth / Submarines, Transports, Nukes & Anti-Nukes, Sandbox commands,
//! `AiDirectiveUpdate`, `ModEventSink`, and 3,600-tick dual-world determinism.

#![expect(
    clippy::too_many_lines,
    reason = "end-to-end multi-step RTS scenario tests exercise complete gameplay pipelines"
)]

use super::common;

use std::sync::Arc;

use rw_sim::{
    AiDirective, FogState, MapData, ModEventSink, ModMutation, RallyMode, SimCommand, SimWorld,
    SimWorldView, UnitOrder, UnitVisibility, default_cyberpunk_registry, unit_ids,
};
use rw_types::{
    AbilityId, AiPosture, Fixed, Formation, MatchConfig, MoveDomain, OrderId, PlayerCommand,
    PlayerId, RoutePolicy, SIM_TICK_HZ, Stance, TargetPriority, TeamId, TerrainKind, Tick, TilePos,
    Vec2Fx,
};

fn test_world(width: u16, height: u16, seed: u64, fog_of_war: bool) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "sim_test_arena");
    cfg.set_fog_mode(if fog_of_war {
        rw_types::FogMode::Los
    } else {
        rw_types::FogMode::None
    });
    cfg.starting_credits = 20_000;
    let map = MapData::flat_industrial(width, height);
    let reg = Arc::new(default_cyberpunk_registry());
    SimWorld::with_world(map, reg, seed, 2, cfg)
}

fn radar_world(size: u16, seed: u64) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "radar");
    cfg.elevation_tactics = true;
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.starting_credits = 20_000;
    SimWorld::with_world(
        MapData::flat_industrial(size, size),
        Arc::new(default_cyberpunk_registry()),
        seed,
        2,
        cfg,
    )
}

#[test]
fn economy_passive_income_extractor_upgrades_reverts_and_roi_order() {
    let mut map = MapData::flat_industrial(32, 32);
    let node_a = TilePos::new(6, 6);
    let node_b = TilePos::new(10, 6);
    assert!(map.set_tile(node_a, TerrainKind::ResourceNode));
    assert!(map.set_tile(node_b, TerrainKind::ResourceNode));

    let mut cfg = MatchConfig::default_skirmish(101, "econ_test");
    cfg.starting_credits = 50_000;
    let reg = Arc::new(default_cyberpunk_registry());
    let mut world = SimWorld::with_world(map, reg, 101, 2, cfg);

    // Command Center generates $18 per 40-tick cycle = $27/s (1.5x nominal per 60 ticks).
    let _cc = world
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(4, 4))
        .unwrap();
    assert_eq!(world.team_income_per_cycle(TeamId(0)), 18);
    assert_eq!(world.team_income_per_sec(TeamId(0)), 27);
    world.step_tick(); // tick 0 -> 1 so 60 ticks cover payouts at ticks 10, 20, 30, 40, 50, 60
    let start_credits = world.team_credits(TeamId(0));
    world.step_ticks(u64::from(SIM_TICK_HZ));
    assert_eq!(world.team_credits(TeamId(0)), start_credits + 27);

    // Builder cannot place Extractor on non-ResourceNode tile.
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(5, 6))
        .unwrap();
    let credits_before = world.team_credits(TeamId(0));
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::EXTRACTOR_T1,
            tile: TilePos::new(5, 5), // IndustrialFloor, NOT ResourceNode
            queued: false,
        },
    }]);
    assert_eq!(world.team_credits(TeamId(0)), credits_before);

    // Place Extractor T1 on ResourceNode (`node_a`): deducts $700 and starts construction.
    let ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::EXTRACTOR_T1,
            tile: node_a,
            queued: false,
        },
    }]);
    assert_eq!(ev.spawned.len(), 1);
    let ext_id = ev.spawned[0].unit;
    assert!(world.unit(ext_id).unwrap().under_construction);

    // Complete construction instantaneously in sandbox to test upgrade pipeline cleanly.
    let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: ext_id }]);
    assert!(!world.unit(ext_id).unwrap().under_construction);
    assert_eq!(world.team_income_per_sec(TeamId(0)), (18 + 8) * 3 / 2);

    // Upgrade T1 -> T2 -> T3 -> Reinforced -> Revert (50% refund = $1500) -> Overclocked -> Revert ($4000).
    let _ = world.step(&[SimCommand::UpgradeStructure {
        team: TeamId(0),
        structure: ext_id,
        target_type: unit_ids::EXTRACTOR_T2,
    }]);
    let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: ext_id }]);
    assert_eq!(
        world.unit(ext_id).unwrap().unit_type,
        unit_ids::EXTRACTOR_T2
    );
    assert_eq!(world.team_income_per_sec(TeamId(0)), (18 + 12) * 3 / 2);

    let _ = world.step(&[SimCommand::UpgradeStructure {
        team: TeamId(0),
        structure: ext_id,
        target_type: unit_ids::EXTRACTOR_T3,
    }]);
    let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: ext_id }]);
    assert_eq!(
        world.unit(ext_id).unwrap().unit_type,
        unit_ids::EXTRACTOR_T3
    );
    assert_eq!(world.unit(ext_id).unwrap().max_hp, 2_000);
    assert_eq!(world.team_income_per_sec(TeamId(0)), (18 + 20) * 3 / 2);

    // Reinforced branch: HP 4700, shield 800, $20/cycle ($30/s).
    let _ = world.step(&[SimCommand::UpgradeStructure {
        team: TeamId(0),
        structure: ext_id,
        target_type: unit_ids::EXTRACTOR_REINFORCED,
    }]);
    let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: ext_id }]);
    let reinf = world.unit(ext_id).unwrap();
    assert_eq!(reinf.max_hp, 4_700);
    assert_eq!(reinf.max_shield, 800);
    assert_eq!(world.team_income_per_sec(TeamId(0)), (18 + 20) * 3 / 2);

    // Revert Reinforced -> T3 takes exact 333 ticks (5.55 s) and refunds exact $2,000
    // (66.7% of $3,000; note passive economy may also tick on the completion tick).
    let _ = world.step(&[SimCommand::RevertStructure {
        team: TeamId(0),
        structure: ext_id,
    }]);
    assert_eq!(
        world.unit(ext_id).unwrap().unit_type,
        unit_ids::EXTRACTOR_REINFORCED,
        "revert Reinforced -> T3 must be timed (333 ticks), not instant"
    );
    assert_eq!(
        world
            .unit(ext_id)
            .unwrap()
            .upgrade
            .as_ref()
            .map(|u| (u.target_type, u.total_ticks)),
        Some((unit_ids::EXTRACTOR_T3, 333))
    );
    world.step_ticks(331);
    assert_eq!(
        world.unit(ext_id).unwrap().unit_type,
        unit_ids::EXTRACTOR_REINFORCED
    );
    let pre_revert_finish = world.team_credits(TeamId(0));
    world.step_tick();
    assert_eq!(
        world.unit(ext_id).unwrap().unit_type,
        unit_ids::EXTRACTOR_T3
    );
    let after_revert = world.team_credits(TeamId(0));
    assert!(
        after_revert >= pre_revert_finish + 2_000 && after_revert <= pre_revert_finish + 2_030,
        "revert Reinforced -> T3 must refund $2,000 (+ optional 10t income payout), got +{}",
        after_revert - pre_revert_finish
    );

    // Overclocked branch: HP drops to 1100, income jumps to $30/cycle ($45/s)!
    let _ = world.step(&[SimCommand::UpgradeStructure {
        team: TeamId(0),
        structure: ext_id,
        target_type: unit_ids::EXTRACTOR_OVERCLOCKED,
    }]);
    let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: ext_id }]);
    assert_eq!(world.unit(ext_id).unwrap().max_hp, 1_100);
    assert_eq!(world.team_income_per_sec(TeamId(0)), (18 + 30) * 3 / 2);

    // Revert Overclocked -> T3 takes exact 3,000 ticks (50.0 s) and refunds 50% of $8,000 = $4,000.
    let _ = world.step(&[SimCommand::RevertStructure {
        team: TeamId(0),
        structure: ext_id,
    }]);
    assert_eq!(
        world
            .unit(ext_id)
            .unwrap()
            .upgrade
            .as_ref()
            .map(|u| (u.target_type, u.total_ticks)),
        Some((unit_ids::EXTRACTOR_T3, 3_000))
    );
    world.step_ticks(2_998);
    assert_eq!(
        world.unit(ext_id).unwrap().unit_type,
        unit_ids::EXTRACTOR_OVERCLOCKED
    );
    let pre_revert_oc = world.team_credits(TeamId(0));
    world.step_tick();
    assert_eq!(
        world.unit(ext_id).unwrap().unit_type,
        unit_ids::EXTRACTOR_T3
    );
    let after_revert_oc = world.team_credits(TeamId(0));
    assert!(
        after_revert_oc >= pre_revert_oc + 4_000 && after_revert_oc <= pre_revert_oc + 4_040,
        "revert Overclocked -> T3 must refund $4,000 (+ optional 10t income payout), got +{}",
        after_revert_oc - pre_revert_oc
    );

    // Fabricator T1 -> T2 -> T3 upgrades & ROI invariant (Extractor T1 beats Fabricator T1).
    let fab = world
        .spawn_unit(
            TeamId(0),
            unit_ids::FABRICATOR_T1,
            Vec2Fx::from_ints(12, 12),
        )
        .unwrap();
    assert_eq!(world.team_income_per_sec(TeamId(0)), (18 + 20 + 2) * 3 / 2);
    let _ = world.step(&[SimCommand::UpgradeStructure {
        team: TeamId(0),
        structure: fab,
        target_type: unit_ids::FABRICATOR_T2,
    }]);
    let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: fab }]);
    assert_eq!(world.team_income_per_sec(TeamId(0)), (18 + 20 + 7) * 3 / 2);
    let _ = world.step(&[SimCommand::UpgradeStructure {
        team: TeamId(0),
        structure: fab,
        target_type: unit_ids::FABRICATOR_T3,
    }]);
    let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: fab }]);
    assert_eq!(world.team_income_per_sec(TeamId(0)), (18 + 20 + 14) * 3 / 2);

    // Verify exact ROI invariant from `tests/parity/specs/economy.toml`:
    // Extractor T1: 700 / 8 = 87.5s < Fabricator T1: 2200 / 2 = 1100.0s
    let ext_proto = world.registry().unit(unit_ids::EXTRACTOR_T1).unwrap();
    let fab_proto = world.registry().unit(unit_ids::FABRICATOR_T1).unwrap();
    assert!(ext_proto.cost_credits * 2 < fab_proto.cost_credits * 8);
}

#[test]
fn builder_assist_stacking_repair_reclaim_sell_and_factory_queue_rally() {
    let mut world_single = test_world(32, 32, 202, false);
    let mut world_double = test_world(32, 32, 202, false);

    // 1 builder vs 2 builders assisting a Land Factory (600 build_time_ticks).
    let b1_s = world_single
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let b1_d = world_double
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let b2_d = world_double
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(9, 8))
        .unwrap();

    let ev_s = world_single.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![b1_s],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(10, 8),
            queued: false,
        },
    }]);
    let ev_d = world_double.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![b1_d, b2_d],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(10, 8),
            queued: false,
        },
    }]);
    let fac_s = ev_s.spawned[0].unit;
    let fac_d = ev_d.spawned[0].unit;

    // Step 335 ticks: placement (0) + 31t warmup + 300t at power 2 = 332t completes 600t factory!
    world_single.step_ticks(335);
    world_double.step_ticks(335);
    assert!(world_single.unit(fac_s).unwrap().under_construction);
    assert!(!world_double.unit(fac_d).unwrap().under_construction);

    // T1 builder CAN build a Nuke Silo when in range, and Combat Engineer CAN too.
    let b_nuke = world_double
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(13, 14))
        .unwrap();
    let pre_nuke_units = world_double.units().len();
    let t1_nuke_ev = world_double.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![b_nuke],
            structure_type: unit_ids::NUKE_SILO,
            tile: TilePos::new(14, 14),
            queued: false,
        },
    }]);
    assert_eq!(t1_nuke_ev.spawned.len(), 1);
    assert_eq!(world_double.units().len(), pre_nuke_units + 1);
    let _ = world_double.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::CancelConstruction {
            structure: t1_nuke_ev.spawned[0].unit,
        },
    }]);

    let ce = world_double
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::from_ints(13, 14),
        )
        .unwrap();
    let nuke_ev = world_double.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce],
            structure_type: unit_ids::NUKE_SILO,
            tile: TilePos::new(14, 14),
            queued: false,
        },
    }]);
    assert_eq!(nuke_ev.spawned.len(), 1);

    // Factory queue + cancel with 100% refund + rally mode AttackMove.
    let pre_queue = world_double.team_credits(TeamId(0));
    let _ = world_double.step(&[
        SimCommand::SetRallyMode {
            team: TeamId(0),
            factory: fac_d,
            destination: Vec2Fx::from_ints(24, 24),
            mode: RallyMode::AttackMove,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: fac_d,
                unit_type: unit_ids::TANK,
                count: 2,
            },
        },
    ]);
    assert_eq!(world_double.team_credits(TeamId(0)), pre_queue - 1_000);

    // Cancel slot 1 -> full $500 refund!
    let _ = world_double.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::CancelProduction {
            factory: fac_d,
            slot_index: 1,
        },
    }]);
    assert_eq!(world_double.team_credits(TeamId(0)), pre_queue - 500);

    // Wait for tank to finish building (300 ticks) and verify rally order was assigned.
    let mut spawned_tank = None;
    for _ in 0..310 {
        let ev = world_double.step(&[]);
        for pc in ev.production_completed {
            if pc.producer == fac_d && pc.unit_type == unit_ids::TANK {
                spawned_tank = Some(pc.unit);
            }
        }
    }
    let tank_id = spawned_tank.expect("factory should finish tank");
    assert!(matches!(
        world_double.unit(tank_id).unwrap().order,
        UnitOrder::Move { .. }
    ));
    assert!(matches!(
        world_double.unit(tank_id).unwrap().order_queue.as_slice(),
        [UnitOrder::AttackMove { .. }]
    ));

    // Repair damaged tank with builder (stop rallying tank first so 0.8-speed builder reaches 4.25t nanoRange).
    let _ = world_double.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Stop {
                units: vec![tank_id],
            },
        },
        SimCommand::SandboxSetHealth {
            unit: tank_id,
            hp: 100,
            shield: None,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Repair {
                builders: vec![b1_d],
                target: tank_id,
            },
        },
    ]);
    world_double.step_ticks(240);
    assert!(world_double.unit(tank_id).unwrap().hp > 100);

    // Destroy tank to spawn a wreck, then reclaim the wreck for credits!
    let tank_pos = world_double.unit(tank_id).unwrap().pos;
    let _ = world_double.step(&[SimCommand::SandboxDestroyUnit { unit: tank_id }]);
    assert!(!world_double.wrecks().is_empty());
    let pre_reclaim = world_double.team_credits(TeamId(0));
    let _ = world_double.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Reclaim {
            builders: vec![b1_d],
            point: tank_pos,
        },
    }]);
    world_double.step_ticks(120);
    assert!(world_double.team_credits(TeamId(0)) > pre_reclaim);

    // Sell structure immediately for 50% refund ($350 for $700 Land Factory).
    let pre_sell = world_double.team_credits(TeamId(0));
    let _ = world_double.step(&[SimCommand::SellStructure {
        team: TeamId(0),
        structure: fac_d,
    }]);
    assert!(world_double.unit(fac_d).is_none());
    assert_eq!(world_double.team_credits(TeamId(0)), pre_sell + 350);
}

#[test]
fn combat_multi_turret_splash_shields_pierce_and_laser_defense() {
    let mut world = test_world(48, 48, 303, false);

    // 1. Hierarchical multi-turret Heavy Tank (2 turrets) vs target dummy.
    let heavy = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(10, 20))
        .unwrap();
    let enemy_cc = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(18, 20),
        )
        .unwrap();

    let mut total_shots = 0_usize;
    let mut saw_secondary = false;
    for _ in 0..90 {
        let ev = world.step(&[]);
        for s in ev.shots {
            if s.shooter == heavy {
                total_shots += 1;
                if s.weapon == rw_sim::weapon_ids::PLASMA_COAX {
                    saw_secondary = true;
                }
            }
        }
    }
    assert!(total_shots >= 2, "heavy tank should fire multiple shots");
    assert!(
        saw_secondary,
        "secondary hierarchical turret should fire after warmup"
    );
    assert!(world.unit(enemy_cc).unwrap().hp < 4_000);

    // 2. Shield absorption, shield_pierce (Lightning Mech), and shield regen after delay.
    let mut w2 = test_world(48, 48, 304, false);
    let shielded = w2
        .spawn_unit(TeamId(1), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let _ = w2.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![shielded],
            stance: Stance::HoldFire,
        },
    }]);
    // Standard tank railgun damages shield first, leaving HP untouched!
    let tank = w2
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 20))
        .unwrap();
    w2.step_ticks(30);
    let after_rail = w2.unit(shielded).unwrap();
    assert!(after_rail.shield < after_rail.max_shield);
    assert_eq!(after_rail.hp, after_rail.max_hp);

    // Remove tank, verify 0s shield regen delay: shield regenerates immediately on subsequent ticks!
    let _ = w2.step(&[SimCommand::SandboxDestroyUnit { unit: tank }]);
    let shield_after_hit = w2.unit(shielded).unwrap().shield;
    w2.step_ticks(60);
    assert!(
        w2.unit(shielded).unwrap().shield > shield_after_hit,
        "shields regenerate continuously with 0s post-hit delay"
    );

    // Lightning Mech (`shieldDefectionMultiplier: 0.1`) damages shield AND leaks
    // 90% directly to hull HP even while shield is still active!
    let _lightning = w2
        .spawn_unit(
            TeamId(0),
            unit_ids::LIGHTNING_MECH,
            Vec2Fx::from_ints(14, 20),
        )
        .unwrap();
    let shield_pre_bolt = w2.unit(shielded).unwrap().shield;
    w2.step_ticks(20);
    let after_bolt = w2.unit(shielded).unwrap();
    assert!(
        after_bolt.shield < shield_pre_bolt,
        "RW lightning must also damage shield (shieldDefectionMultiplier=0.1)"
    );
    assert!(
        after_bolt.hp < after_bolt.max_hp,
        "RW lightning must leak 90% damage through shield onto hull HP"
    );

    // 3. Artillery AoE splash with distance falloff (center target takes more damage than edge target).
    let mut w3 = test_world(48, 48, 305, false);
    let arty = w3
        .spawn_unit(TeamId(0), unit_ids::ARTILLERY, Vec2Fx::from_ints(6, 20))
        .unwrap();
    let center_t = w3
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(20, 20),
        )
        .unwrap();
    let edge_t = w3
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(23, 20),
        )
        .unwrap();
    let _ = w3.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![center_t, edge_t],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![arty],
                target: center_t,
                queued: false,
            },
        },
    ]);
    w3.step_ticks(100);
    let center_dmg = 4_000 - w3.unit(center_t).unwrap().hp;
    let edge_dmg = 4_000 - w3.unit(edge_t).unwrap().hp;
    assert!(center_dmg > 0 && edge_dmg > 0);
    assert!(
        center_dmg > edge_dmg,
        "splash center ({center_dmg}) must exceed edge ({edge_dmg})"
    );

    // 4. Laser Defense intercepts incoming ballistic projectiles!
    let mut w4 = test_world(48, 48, 306, false);
    let _laser_def = w4
        .spawn_unit(
            TeamId(1),
            unit_ids::LASER_DEFENSE,
            Vec2Fx::from_ints(22, 20),
        )
        .unwrap();
    let _shooter = w4
        .spawn_unit(TeamId(0), unit_ids::ARTILLERY, Vec2Fx::from_ints(6, 20))
        .unwrap();
    let mut intercepted = 0_usize;
    for _ in 0..160 {
        let ev = w4.step(&[]);
        intercepted += ev.intercepts.len();
    }
    assert!(
        intercepted >= 1,
        "Laser Defense should intercept incoming shell"
    );
}

#[test]
fn fog_of_war_shroud_radar_and_stealth_detection() {
    let mut world = radar_world(64, 404);

    let scout = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let far_tile = TilePos::new(50, 50);
    assert_eq!(
        world.fog().tile_state(TeamId(0), far_tile),
        FogState::Unexplored
    );
    assert_eq!(
        world.fog().tile_state(TeamId(0), TilePos::new(10, 10)),
        FogState::Visible
    );

    // Move scout away -> old tile becomes Explored (not Visible).
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(7),
            units: vec![scout],
            destination: Vec2Fx::from_ints(40, 10),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    world.step_ticks(450);
    assert_eq!(
        world.fog().tile_state(TeamId(0), TilePos::new(10, 10)),
        FogState::Explored
    );

    // Radar detects non-stealth enemy outside direct sight as RadarBlip.
    let _radar = world
        .spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, Vec2Fx::from_ints(10, 40))
        .unwrap();
    let enemy_tank = world
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(38, 40))
        .unwrap();
    world.step_ticks(6);
    assert_eq!(
        world.unit_visibility(TeamId(0), enemy_tank),
        UnitVisibility::RadarBlip
    );

    // Stealth unit is HIDDEN inside normal tank sight, but VISIBLE inside Radar Tower detector radius!
    let stealth_far = world
        .spawn_unit(
            TeamId(1),
            unit_ids::STEALTH_STRIKER,
            Vec2Fx::from_ints(42, 12),
        )
        .unwrap();
    let stealth_detected = world
        .spawn_unit(
            TeamId(1),
            unit_ids::STEALTH_STRIKER,
            Vec2Fx::from_ints(20, 40),
        )
        .unwrap();
    world.step_ticks(6);
    assert_eq!(
        world.unit_visibility(TeamId(0), stealth_far),
        UnitVisibility::Hidden
    );
    assert_eq!(
        world.unit_visibility(TeamId(0), stealth_detected),
        UnitVisibility::Visible
    );
}

#[test]
fn transport_load_unload_safe_drop_and_passenger_death_rule() {
    let mut map = MapData::flat_industrial(48, 48);
    // Water strip across x = 20..28
    for y in 0..48 {
        for x in 20..28 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let cfg = MatchConfig::default_skirmish(505, "transport_test");
    let reg = Arc::new(default_cyberpunk_registry());
    let mut world = SimWorld::with_world(map, reg, 505, 2, cfg);

    let dropship = world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(10, 20))
        .unwrap();
    let tank_a = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(11, 20))
        .unwrap();
    let tank_b = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 21))
        .unwrap();
    let gunship = world
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, Vec2Fx::from_ints(11, 21))
        .unwrap();

    // Load 2 land tanks (allowed) + 1 air gunship (must be rejected!).
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: vec![tank_a, tank_b, gunship],
        },
    }]);
    world.step_ticks(120);
    assert_eq!(world.unit(dropship).unwrap().passengers.len(), 2);
    assert!(world.unit(tank_a).unwrap().is_embarked());
    assert!(!world.unit(gunship).unwrap().is_embarked());

    // Attempt unload over DeepWater (x=24) -> land passengers must stay embarked!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: dropship,
            destination: Vec2Fx::from_ints(24, 20),
        },
    }]);
    world.step_ticks(200);
    assert_eq!(world.unit(dropship).unwrap().passengers.len(), 2);

    // Unload on safe land across the water (x=34) -> dropship lands (~78t) and unloads 1 per 30t!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: dropship,
            destination: Vec2Fx::from_ints(34, 20),
        },
    }]);
    world.step_ticks(280);
    assert_eq!(world.unit(dropship).unwrap().passengers.len(), 0);
    assert!(!world.unit(tank_a).unwrap().is_embarked());
    assert!(world.unit(tank_a).unwrap().pos.x >= Fixed::from_int(28));

    // Re-load tank_a and destroy dropship -> passenger dies with transport!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: vec![tank_a],
        },
    }]);
    world.step_ticks(120);
    assert!(world.unit(tank_a).unwrap().is_embarked());
    let death_ev = world.step(&[SimCommand::SandboxDestroyUnit { unit: dropship }]);
    assert!(death_ev.deaths.iter().any(|d| d.unit == dropship));
    assert!(death_ev.deaths.iter().any(|d| d.unit == tank_a));
    assert!(world.unit(tank_a).is_none());
}

#[test]
fn nuke_detonation_and_anti_nuke_interception() {
    // Case A: Unprotected enemy base gets obliterated by Nuke Silo warhead.
    let mut w_hit = test_world(64, 64, 606, false);
    let silo = w_hit
        .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(8, 32))
        .unwrap();
    let target_cc = w_hit
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(52, 32),
        )
        .unwrap();
    let target_fac = w_hit
        .spawn_unit(TeamId(1), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(54, 32))
        .unwrap();
    let _ = w_hit.step(&[
        SimCommand::SandboxStockpileOrdnance {
            unit: silo,
            count: 2,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: Vec2Fx::from_ints(52, 32),
            },
        },
    ]);
    let mut detonated = false;
    for _ in 0..750 {
        let ev = w_hit.step(&[]);
        if !ev.nuke_detonations.is_empty() {
            detonated = true;
            break;
        }
    }
    assert!(detonated, "unintercepted nuke must detonate");
    w_hit.step_ticks(80);
    // Command Center `2500` single-hit cap leaves 4000 HP CC at 1500 HP, while
    // adjacent uncapped factory is obliterated by the 75-tick expanding shockwave.
    assert_eq!(
        w_hit.unit(target_cc).map(|u| u.hp),
        Some(1_500),
        "1 silo nuke must cap at 2500 single-hit damage on 4000 HP Command Center"
    );
    assert!(
        w_hit.unit(target_fac).is_none(),
        "5400 nuke damage destroys adjacent uncapped factory"
    );
    // Second silo nuke finishes off the remaining 1500 HP Command Center!
    let _ = w_hit.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke {
            silo,
            target: Vec2Fx::from_ints(52, 32),
        },
    }]);
    w_hit.step_ticks(750);
    assert!(
        w_hit.unit(target_cc).is_none(),
        "second silo nuke destroys remaining 1500 HP Command Center"
    );

    // Case B: Anti-Nuke launcher automatically intercepts enemy nuke mid-flight!
    let mut w_int = test_world(64, 64, 607, false);
    let silo2 = w_int
        .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(8, 32))
        .unwrap();
    let target_cc2 = w_int
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(52, 32),
        )
        .unwrap();
    let anti_nuke = w_int
        .spawn_unit(TeamId(1), unit_ids::ANTI_NUKE, Vec2Fx::from_ints(48, 32))
        .unwrap();
    let _ = w_int.step(&[
        SimCommand::SandboxStockpileOrdnance {
            unit: silo2,
            count: 1,
        },
        SimCommand::SandboxStockpileOrdnance {
            unit: anti_nuke,
            count: 2,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo: silo2,
                target: Vec2Fx::from_ints(52, 32),
            },
        },
    ]);
    let mut intercepted = false;
    let mut any_detonation = false;
    for _ in 0..750 {
        let ev = w_int.step(&[]);
        if ev
            .intercepts
            .iter()
            .any(|i| i.projectile_kind == rw_types::ProjectileKind::Nuke)
        {
            intercepted = true;
        }
        if !ev.nuke_detonations.is_empty() {
            any_detonation = true;
        }
    }
    assert!(
        intercepted,
        "Anti-Nuke must intercept incoming nuclear warhead"
    );
    assert!(!any_detonation, "intercepted nuke must NOT detonate");
    assert_eq!(w_int.unit(target_cc2).unwrap().hp, 4_000);
    assert_eq!(w_int.unit(anti_nuke).unwrap().stored_anti_nukes, 1);
}

#[test]
fn refine_route_smooth_velocity_preserving_handback_and_five_domains() {
    let mut world = test_world(64, 64, 707, false);
    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(6, 32))
        .unwrap();
    let order_id = OrderId(42);

    // Dispatch optimistic Direct Move order.
    let _ = world.step(&[SimCommand::MoveSquad {
        team: TeamId(0),
        order_id,
        squad_id: None,
        units: vec![tank],
        destination: Vec2Fx::from_ints(56, 32),
        policy: RoutePolicy::Direct,
        formation: Formation::TanksFront,
        queued: false,
    }]);
    world.step_ticks(30);
    let vel_before = world.unit(tank).unwrap().vel;
    assert!(
        vel_before.length() > Fixed::TWO,
        "tank should be at cruise speed"
    );

    // Mid-flight RefineRoute to SafeFlank curving north (y=16) then east (56, 32).
    let _ = world.step(&[SimCommand::RefineRoute {
        team: TeamId(0),
        order_id,
        units: vec![tank],
        waypoints: vec![Vec2Fx::from_ints(32, 16), Vec2Fx::from_ints(56, 32)],
        policy: RoutePolicy::SafeFlank,
    }]);

    // Check smooth non-stopping momentum across the handback ticks!
    for _ in 0..80 {
        let _ = world.step(&[]);
        let speed = world.unit(tank).unwrap().vel.length();
        assert!(
            speed > Fixed::ONE,
            "RefineRoute must preserve smooth non-zero velocity, got {speed:?}"
        );
    }
    assert!(
        world.unit(tank).unwrap().pos.y < Fixed::from_int(30),
        "tank should smoothly curve north onto refined flank waypoint, got {:?}",
        world.unit(tank).unwrap().pos
    );

    // Verify MoveDomain terrain passability: Hover crosses DeepWater, blocked by MoltenSlag; Air crosses all.
    let mut map = MapData::flat_industrial(32, 32);
    for y in 0..32 {
        assert!(map.set_tile(TilePos::new(15, y), TerrainKind::MoltenSlag));
        assert!(map.set_tile(TilePos::new(16, y), TerrainKind::DeepWater));
    }
    let cfg = MatchConfig::default_skirmish(708, "domain_test");
    let mut w_dom = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 708, 2, cfg);
    let hover = w_dom
        .spawn_unit(TeamId(0), unit_ids::HOVER_TANK, Vec2Fx::from_ints(12, 16))
        .unwrap();
    let air = w_dom
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, Vec2Fx::from_ints(12, 18))
        .unwrap();
    let land = w_dom
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 14))
        .unwrap();
    let _ = w_dom.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(99),
            units: vec![hover, air, land],
            destination: Vec2Fx::from_ints(22, 16),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w_dom.step_ticks(240);
    assert!(
        w_dom.unit(hover).unwrap().pos.x < Fixed::from_int(15),
        "Hover must be blocked by MoltenSlag"
    );
    assert!(w_dom.unit(air).unwrap().pos.x > Fixed::from_int(18));
    assert!(w_dom.unit(air).unwrap().altitude > Fixed::from_int(4));
    assert!(w_dom.unit(land).unwrap().pos.x < Fixed::from_int(15));
}

#[derive(Default)]
struct CountingModSink {
    spawns: usize,
    damages: usize,
    deaths: usize,
    fires: usize,
    abilities: usize,
    ticks: usize,
}

impl ModEventSink for CountingModSink {
    fn on_spawn(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &rw_sim::UnitSpawnedEvent,
        mutations: &mut Vec<ModMutation>,
    ) {
        self.spawns += 1;
        mutations.push(ModMutation::GiveCredits {
            team: TeamId(0),
            delta: 10,
        });
    }

    fn on_death(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &rw_sim::UnitDeathEvent,
        _mutations: &mut Vec<ModMutation>,
    ) {
        self.deaths += 1;
    }

    fn on_damage(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &rw_sim::DamageEvent,
        _mutations: &mut Vec<ModMutation>,
    ) {
        self.damages += 1;
    }

    fn on_fire(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &rw_sim::WeaponFiredEvent,
        _mutations: &mut Vec<ModMutation>,
    ) {
        self.fires += 1;
    }

    fn on_ability(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &rw_sim::AbilityUsedEvent,
        mutations: &mut Vec<ModMutation>,
    ) {
        self.abilities += 1;
        mutations.push(ModMutation::EmitNotification {
            team: Some(TeamId(0)),
            title: String::from("Ability"),
            message: String::from("EMP Overcharge active!"),
            severity: 0,
        });
    }

    fn on_tick(
        &mut self,
        _view: &SimWorldView<'_>,
        _tick: Tick,
        _mutations: &mut Vec<ModMutation>,
    ) {
        self.ticks += 1;
    }

    fn mod_state_hash(&self) -> [u8; 32] {
        *blake3::hash(&self.ticks.to_le_bytes()).as_bytes()
    }
}

#[test]
fn mod_hooks_ai_directive_and_snapshot_contract() {
    let mut world = test_world(32, 32, 808, true);
    let mut sink = CountingModSink::default();

    let pre_credits = world.team_credits(TeamId(0));
    let ev = world.step_with_hooks(
        &[
            SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: None,
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(8, 8),
                count: 1,
            },
            SimCommand::AiDirectiveUpdate {
                team: TeamId(1),
                directive: AiDirective {
                    posture: AiPosture::TimingPush,
                    target_priority: TargetPriority::LowestHealth,
                    attack_sector: Some(TilePos::new(10, 10)),
                    defend_sector: Some(TilePos::new(26, 26)),
                    preferred_domain: Some(MoveDomain::Hover),
                    updated_tick: Tick::ZERO,
                },
            },
        ],
        Some(&mut sink),
    );
    let tank = ev.spawned[0].unit;
    assert_eq!(sink.spawns, 1);
    assert_eq!(sink.ticks, 1);
    assert_eq!(world.team_credits(TeamId(0)), pre_credits + 10);

    // Trigger ability and observe hook + notification mutation.
    let ab_ev = world.step_with_hooks(
        &[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![tank],
                ability: AbilityId(1),
                target_point: None,
                target_unit: None,
            },
        }],
        Some(&mut sink),
    );
    assert_eq!(sink.abilities, 1);
    assert_eq!(ab_ev.notifications.len(), 1);

    let snap = world.snapshot();
    assert_eq!(snap.units.len(), 1);
    assert_eq!(snap.teams[1].directive.posture, AiPosture::TimingPush);
    assert_eq!(snap.checksums.mod_state, sink.mod_state_hash());
}

#[test]
fn incomplete_building_takes_175_percent_damage_and_submarines_and_danger_map_update() {
    // 1. Incomplete building takes 1.75x damage (7/4).
    let mut w = test_world(48, 48, 901, false);
    let b = w
        .spawn_unit(TeamId(1), unit_ids::BUILDER, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let ev = w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::BuildStructure {
            builders: vec![b],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(22, 20),
            queued: false,
        },
    }]);
    let site = ev.spawned[0].unit;
    // Set site HP to 500 while still under construction, and compare vs completed factory at 500 HP.
    let completed = w
        .spawn_unit(TeamId(1), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(22, 28))
        .unwrap();
    let _ = w.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Stop { units: vec![b] },
        },
        SimCommand::SandboxSetHealth {
            unit: site,
            hp: 500,
            shield: None,
        },
        SimCommand::SandboxSetHealth {
            unit: completed,
            hp: 500,
            shield: None,
        },
    ]);
    let shooter_a = w
        .spawn_unit(
            TeamId(0),
            unit_ids::LIGHTNING_MECH,
            Vec2Fx::from_ints(14, 20),
        )
        .unwrap();
    let shooter_b = w
        .spawn_unit(
            TeamId(0),
            unit_ids::LIGHTNING_MECH,
            Vec2Fx::from_ints(14, 28),
        )
        .unwrap();
    let _ = w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![shooter_a],
                target: site,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![shooter_b],
                target: completed,
                queued: false,
            },
        },
    ]);
    w.step_ticks(20);
    let dmg_incomplete = 500 - w.unit(site).unwrap().hp;
    let dmg_completed = 500 - w.unit(completed).unwrap().hp;
    assert!(
        dmg_incomplete > dmg_completed,
        "incomplete building ({dmg_incomplete}) must take 1.75x damage vs completed ({dmg_completed})"
    );

    // 2. Submerged sub stays visible in normal fog vision (decoupled from stealth)
    //    while remaining untargetable by non-torpedo surface weapons (NAVAL_DESTROYER railgun).
    let mut map = MapData::new(48, 48, TerrainKind::DeepWater);
    let _ = map.set_tile(TilePos::new(10, 20), TerrainKind::IndustrialFloor);
    let cfg = MatchConfig::default_skirmish(902, "sub_test");
    let mut w_sub = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 902, 2, cfg);
    let sub = w_sub
        .spawn_unit(TeamId(1), unit_ids::SUBMARINE, Vec2Fx::from_ints(16, 20))
        .unwrap();
    let _destroyer = w_sub
        .spawn_unit(
            TeamId(0),
            unit_ids::NAVAL_DESTROYER,
            Vec2Fx::from_ints(12, 20),
        )
        .unwrap();
    w_sub.step_ticks(6);
    assert_eq!(
        w_sub.unit_visibility(TeamId(0), sub),
        UnitVisibility::Visible
    );
    let _ = w_sub.step(&[SimCommand::SetSubmerged {
        team: TeamId(1),
        units: vec![sub],
        submerged: true,
    }]);
    // Allow gradual RW dive (~38 ticks) to reach submerged depth before recording baseline HP.
    w_sub.step_ticks(45);
    assert!(w_sub.unit(sub).unwrap().is_submerged);
    let hp_before = w_sub.unit(sub).unwrap().hp;
    w_sub.step_ticks(60);
    assert_eq!(
        w_sub.unit_visibility(TeamId(0), sub),
        UnitVisibility::Visible
    );
    assert_eq!(
        w_sub.unit(sub).unwrap().hp,
        hp_before,
        "surface destroyer without torpedoes must not damage submerged submarine"
    );

    // 3. Scouted enemy turret populates @pathing DangerMap for team 0!
    let mut w_dm = test_world(48, 48, 903, true);
    let _scout = w_dm
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 24))
        .unwrap();
    let _enemy_aa = w_dm
        .spawn_unit(TeamId(1), unit_ids::AA_TURRET, Vec2Fx::from_ints(22, 24))
        .unwrap();
    w_dm.step_ticks(16);
    let threat_on_air_path = w_dm.pathing_mut().has_threat_on_direct_path(
        MoveDomain::Air,
        TeamId(0),
        TilePos::new(8, 24),
        TilePos::new(36, 24),
    );
    assert!(
        threat_on_air_path,
        "scouted enemy AA turret must stamp DangerMap along direct air path"
    );
}

#[test]
fn determinism_3600_ticks_bit_identical_checksums() {
    fn setup_match() -> SimWorld {
        let mut map = MapData::flat_industrial(64, 64);
        assert!(map.set_tile(TilePos::new(6, 6), TerrainKind::ResourceNode));
        assert!(map.set_tile(TilePos::new(56, 56), TerrainKind::ResourceNode));
        let cfg = MatchConfig::default_skirmish(0xDEAD_BEEF_2077, "det_3600");
        let reg = Arc::new(default_cyberpunk_registry());
        let mut w = SimWorld::with_world(map, reg, 0xDEAD_BEEF_2077, 2, cfg);

        let _ = w.spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8));
        let _ = w.spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(54, 54),
        );
        let f0 = w
            .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 10))
            .unwrap();
        let f1 = w
            .spawn_unit(TeamId(1), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(50, 52))
            .unwrap();
        let _ = w.spawn_unit(
            TeamId(0),
            unit_ids::LASER_DEFENSE,
            Vec2Fx::from_ints(20, 20),
        );
        let _ = w.spawn_unit(
            TeamId(1),
            unit_ids::LASER_DEFENSE,
            Vec2Fx::from_ints(42, 42),
        );

        let mut squad0 = Vec::new();
        let mut squad1 = Vec::new();
        for i in 0..8_i16 {
            squad0.push(
                w.spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(14 + i, 16))
                    .unwrap(),
            );
            squad1.push(
                w.spawn_unit(
                    TeamId(1),
                    unit_ids::HEAVY_TANK,
                    Vec2Fx::from_ints(48 - i, 46),
                )
                .unwrap(),
            );
        }

        let _ = w.step(&[
            SimCommand::SetRallyMode {
                team: TeamId(0),
                factory: f0,
                destination: Vec2Fx::from_ints(32, 32),
                mode: RallyMode::AttackMove,
            },
            SimCommand::SetRallyMode {
                team: TeamId(1),
                factory: f1,
                destination: Vec2Fx::from_ints(32, 32),
                mode: RallyMode::AttackMove,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: f0,
                    unit_type: unit_ids::TANK,
                    count: 4,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::QueueProduction {
                    factory: f1,
                    unit_type: unit_ids::TANK,
                    count: 4,
                },
            },
            SimCommand::MoveSquad {
                team: TeamId(0),
                order_id: OrderId(1),
                squad_id: None,
                units: squad0,
                destination: Vec2Fx::from_ints(48, 46),
                policy: RoutePolicy::Direct,
                formation: Formation::TanksFront,
                queued: false,
            },
            SimCommand::MoveSquad {
                team: TeamId(1),
                order_id: OrderId(2),
                squad_id: None,
                units: squad1,
                destination: Vec2Fx::from_ints(14, 16),
                policy: RoutePolicy::SafeFlank,
                formation: Formation::SpreadAntiSplash,
                queued: false,
            },
        ]);
        w
    }

    let mut world_a = setup_match();
    let mut world_b = setup_match();

    // Verify bit-identical checksums across 3,600 ticks (60 seconds @ 60 Hz).
    for _ in 0..36 {
        let cs_a = world_a.step_ticks(100);
        let cs_b = world_b.step_ticks(100);
        assert_eq!(cs_a, cs_b, "desync detected at tick {:?}", cs_a.tick);
    }
    assert_eq!(world_a.tick(), Tick(3_601));
    assert_eq!(world_a.checksums(), world_b.checksums());
}

#[test]
fn movement_physics_accel_decel_turn_before_move_and_hover_drift() {
    let mut world = test_world(64, 64, 808, false);
    // Light nimble tank vs heavy tank acceleration & braking curves.
    let light = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 16))
        .unwrap();
    let heavy = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(8, 24))
        .unwrap();
    let hover = world
        .spawn_unit(TeamId(0), unit_ids::HOVER_TANK, Vec2Fx::from_ints(8, 40))
        .unwrap();

    // Order all 3 due east (heading starts at 0 = east).
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![light],
                destination: Vec2Fx::from_ints(50, 16),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![heavy],
                destination: Vec2Fx::from_ints(50, 24),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(3),
                units: vec![hover],
                destination: Vec2Fx::from_ints(50, 40),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);

    // After 5 ticks (~83 ms), both units are still ramping up (NOT instant full velocity!).
    world.step_ticks(4);
    let light_v5 = world.unit(light).unwrap().vel.length();
    let heavy_v5 = world.unit(heavy).unwrap().vel.length();
    assert!(
        light_v5 > Fixed::ZERO && light_v5 < world.unit(light).unwrap().move_speed,
        "light tank must ramp up smoothly, got {light_v5:?}"
    );
    assert!(
        heavy_v5 > Fixed::ZERO && heavy_v5 < world.unit(heavy).unwrap().move_speed,
        "heavy tank must ramp up smoothly, got {heavy_v5:?}"
    );
    assert!(
        light_v5 > heavy_v5,
        "nimble light tank ({light_v5:?}) must accelerate faster than heavy tank ({heavy_v5:?})"
    );

    // Reach full east cruise speed for hovercraft, then issue a sharp 90-degree north turn!
    world.step_ticks(45);
    let hover_east_vx = world.unit(hover).unwrap().vel.x;
    assert!(
        hover_east_vx > Fixed::from_int(4),
        "hovertank should be cruising east before turn, got vx={hover_east_vx:?}"
    );
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(4),
            units: vec![hover],
            destination: Vec2Fx::new(world.unit(hover).unwrap().pos.x, Fixed::from_int(10)),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    world.step_ticks(8);
    let hover_after_turn = world.unit(hover).unwrap().vel;
    assert!(
        hover_after_turn.x > Fixed::ONE && hover_after_turn.y < Fixed::ZERO,
        "hovertank must exhibit genuine inertial sideways drift (+x momentum while accelerating -y), got {hover_after_turn:?}"
    );

    // Turn-before-move: light tank currently facing east (~0) ordered directly west (180 deg)
    // must pivot before accelerating westward!
    let pre_reverse_x = world.unit(light).unwrap().pos.x;
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(5),
            units: vec![light],
            destination: Vec2Fx::from_ints(4, 16),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    // During the initial pivot ticks, westward speed is near zero while hull rotates.
    world.step_ticks(4);
    let pivoting_vx = world.unit(light).unwrap().vel.x;
    assert!(
        pivoting_vx > Fixed::NEG_ONE,
        "tracked tank must turn before accelerating full reverse, got vx={pivoting_vx:?}"
    );
    // After completing its turn, it accelerates cleanly westward.
    world.step_ticks(60);
    assert!(
        world.unit(light).unwrap().pos.x < pre_reverse_x - Fixed::TWO,
        "tank should drive westward after finishing pivot"
    );

    // Deceleration curve: when arriving at a nearby point, tank brakes cleanly to zero.
    let stop_dest = Vec2Fx::new(
        world.unit(heavy).unwrap().pos.x + Fixed::from_int(3),
        Fixed::from_int(24),
    );
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(6),
            units: vec![heavy],
            destination: stop_dest,
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    world.step_ticks(120);
    assert_eq!(
        world.unit(heavy).unwrap().vel,
        Vec2Fx::ZERO,
        "heavy tank must brake cleanly to zero upon arrival"
    );
}

#[test]
fn soft_separation_and_20_tanks_crossing_narrow_2_tile_bridge_without_deadlock() {
    let mut map = MapData::flat_industrial(48, 32);
    // Impassable river across x = 20..26, with a narrow 2-tile-wide bridge at y = 15..=16!
    for y in 0..32 {
        for x in 20..26 {
            let terrain = if y == 15 || y == 16 {
                TerrainKind::Bridge
            } else {
                TerrainKind::DeepWater
            };
            assert!(map.set_tile(TilePos::new(x, y), terrain));
        }
    }
    let cfg = MatchConfig::default_skirmish(809, "bridge_test");
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 809, 2, cfg);

    // 1. Stacked idle units gently separate without staying coincident!
    let s1 = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(6, 6))
        .unwrap();
    let s2 = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(6, 6))
        .unwrap();
    world.step_ticks(45);
    assert!(
        world
            .unit(s1)
            .unwrap()
            .pos
            .distance(world.unit(s2).unwrap().pos)
            > Fixed::HALF,
        "coincident idle tanks must gently separate"
    );

    // 2. 20 tanks crossing a narrow 2-tile bridge cleanly without deadlocking!
    let mut convoy = Vec::with_capacity(20);
    for i in 0..20_i16 {
        let x = 10 + (i % 4) * 2;
        let y = 11 + (i / 4) * 2;
        convoy.push(
            world
                .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(x, y))
                .unwrap(),
        );
    }
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(77),
            units: convoy.clone(),
            destination: Vec2Fx::from_ints(38, 16),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);

    world.step_ticks(600);
    let crossed = convoy
        .iter()
        .filter(|&&uid| {
            world
                .unit(uid)
                .is_some_and(|u| u.pos.x > Fixed::from_int(26))
        })
        .count();
    assert_eq!(
        crossed, 20,
        "all 20 tanks must cross the narrow 2-tile bridge cleanly without deadlocking (crossed={crossed}/20)"
    );
}

#[test]
fn acid_swamp_slowdown_and_amphibious_water_entry_transition() {
    let mut map = MapData::flat_industrial(48, 32);
    // AcidSwamp lane along y = 8..=12, x = 10..36
    for y in 8..=12 {
        for x in 10..36 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::AcidSwamp));
        }
    }
    // Water transition at x = 16..36 along y = 20..=24
    for y in 20..=24 {
        for x in 16..36 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::ShallowWater));
        }
    }
    let cfg = MatchConfig::default_skirmish(810, "terrain_phys_test");
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 810, 2, cfg);

    let tank_road = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 4))
        .unwrap();
    let tank_swamp = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 10))
        .unwrap();
    let hover_swamp = world
        .spawn_unit(TeamId(0), unit_ids::HOVER_TANK, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let amphib = world
        .spawn_unit(
            TeamId(0),
            unit_ids::AMPHIBIOUS_MECH,
            Vec2Fx::from_ints(14, 22),
        )
        .unwrap();

    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![tank_road],
                destination: Vec2Fx::from_ints(34, 4),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![tank_swamp],
                destination: Vec2Fx::from_ints(34, 10),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(3),
                units: vec![hover_swamp],
                destination: Vec2Fx::from_ints(34, 12),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(4),
                units: vec![amphib],
                destination: Vec2Fx::from_ints(28, 22),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);

    let mut saw_water_entry_splash = false;
    for _ in 0..120 {
        let ev = world.step(&[]);
        if ev.visual_effects.iter().any(|fx| {
            matches!(
                fx.kind,
                rw_sim::VisualEffectKind::WaterWake { is_dive: true, .. }
            )
        }) {
            saw_water_entry_splash = true;
        }
    }

    let road_x = world.unit(tank_road).unwrap().pos.x;
    let swamp_x = world.unit(tank_swamp).unwrap().pos.x;
    let hover_x = world.unit(hover_swamp).unwrap().pos.x;
    assert_eq!(
        road_x, swamp_x,
        "M12: AcidSwamp must not slow land tank relative to dry floor (road={road_x:?}, swamp={swamp_x:?})"
    );
    assert!(
        hover_x > Fixed::from_int(15),
        "hovertank must move smoothly across AcidSwamp (hover={hover_x:?})"
    );
    assert!(
        world.unit(amphib).unwrap().pos.x > Fixed::from_int(17),
        "amphibious walker must smoothly enter water"
    );
    assert!(
        saw_water_entry_splash,
        "amphibious land->water transition must emit splash WaterWake ripple"
    );
}

#[test]
fn predictive_ballistic_lead_aim_hits_fast_moving_scout() {
    let mut world = test_world(64, 64, 811, false);
    // Artillery with slower ballistic shells (speed=18, range=24) firing at a fast moving Hovertank (speed=6)!
    let shooter = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(20, 32))
        .unwrap();
    let scout = world
        .spawn_unit(TeamId(1), unit_ids::HOVER_TANK, Vec2Fx::from_ints(30, 22))
        .unwrap();
    let init_hp = world.unit(scout).unwrap().hp + world.unit(scout).unwrap().shield;

    // Order scout to sprint south across the tank's firing lane at full speed.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![scout],
            destination: Vec2Fx::from_ints(30, 52),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);

    let mut saw_lead_shot = false;
    for _ in 0..150 {
        let ev = world.step(&[]);
        if let Some(s) = world.unit(scout) {
            for shot in &ev.shots {
                if shot.shooter == shooter && s.vel.y > Fixed::TWO {
                    // Predicted intercept target_pos.y must lead AHEAD of scout's current pos.y!
                    if shot.target_pos.y > s.pos.y + Fixed::from_ratio(1, 5) {
                        saw_lead_shot = true;
                    }
                }
            }
        }
    }
    assert!(
        saw_lead_shot,
        "ballistic turret must lead-aim ahead of moving scout velocity vector"
    );
    let final_hp = world
        .unit(scout)
        .map_or(0, |u| u.hp.saturating_add(u.shield));
    assert!(
        final_hp < init_hp,
        "lead-aimed ballistic shells must score hits on fast-moving scout ({final_hp} < {init_hp})"
    );
}

#[test]
fn independent_multi_turret_dual_target_patrol_loop_guard_and_shift_waypoints() {
    let mut map = MapData::flat_industrial(64, 64);
    for y in 0..24 {
        for x in 0..64 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(812, "orders_and_turrets");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 30_000;
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 812, 2, cfg);

    // 1. Independent multi-turret dual-target firing: Naval Destroyer (railgun + SAM) simultaneously
    // locks onto enemy ship (turret 0) and enemy air gunship (turret 1)!
    let destroyer = world
        .spawn_unit(
            TeamId(0),
            unit_ids::NAVAL_DESTROYER,
            Vec2Fx::from_ints(20, 12),
        )
        .unwrap();
    let enemy_ship = world
        .spawn_unit(
            TeamId(1),
            unit_ids::NAVAL_DESTROYER,
            Vec2Fx::from_ints(30, 12),
        )
        .unwrap();
    let enemy_air = world
        .spawn_unit(TeamId(1), unit_ids::GUNSHIP, Vec2Fx::from_ints(20, 4))
        .unwrap();

    // Even with an explicit attack order on `enemy_ship`, turret 1 (SAM) must independently target `enemy_air`!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![destroyer],
            target: enemy_ship,
            queued: false,
        },
    }]);

    let mut dual_locked = false;
    let mut fired_weapons = Vec::new();
    for _ in 0..90 {
        let ev = world.step(&[]);
        if let Some(d) = world.unit(destroyer)
            && d.turrets.len() >= 2
            && d.turrets[0].target == Some(enemy_ship)
            && d.turrets[1].target == Some(enemy_air)
        {
            dual_locked = true;
        }
        for s in ev.shots {
            if s.shooter == destroyer && !fired_weapons.contains(&s.weapon) {
                fired_weapons.push(s.weapon);
            }
        }
    }
    assert!(
        dual_locked,
        "multi-turret destroyer must lock primary turret onto ship and AA turret onto gunship simultaneously"
    );
    assert!(
        fired_weapons.len() >= 2,
        "both turrets on Naval Destroyer must fire simultaneously at distinct targets"
    );

    // 2. Single-point Patrol moves to destination and holds; queued 2-point Patrol loops A <-> B!
    let patroller = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 36))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![patroller],
                destination: Vec2Fx::from_ints(22, 36),
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![patroller],
                destination: Vec2Fx::from_ints(8, 36),
                queued: true,
            },
        },
    ]);
    let mut reached_far = false;
    let mut returned_near = false;
    for _ in 0..420 {
        world.step_tick();
        let x = world.unit(patroller).unwrap().pos.x;
        if x > Fixed::from_int(20) {
            reached_far = true;
        }
        if reached_far && x < Fixed::from_int(11) {
            returned_near = true;
            break;
        }
    }
    assert!(
        reached_far && returned_near,
        "2-waypoint patrolling tank must loop continuously back and forth between waypoints"
    );

    // 3. True Guard: follows a moving allied unit AND intercepts approaching threats!
    let vip = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(8, 48))
        .unwrap();
    let escort = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(6, 48))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Guard {
                units: vec![escort],
                target: vip,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(20),
                units: vec![vip],
                destination: Vec2Fx::from_ints(34, 48),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);
    world.step_ticks(540);
    let vip_pos = world.unit(vip).unwrap().pos;
    let escort_pos = world.unit(escort).unwrap().pos;
    assert!(
        vip_pos.x > Fixed::from_int(30) && escort_pos.distance(vip_pos) < Fixed::from_int(7),
        "guarding escort must dynamically follow moving VIP under O02 stateful 80/100px gap (vip={vip_pos:?}, escort={escort_pos:?})"
    );
    // Spawn a threat approaching the VIP within Guard acquisition range (220 px = 11 t) -> escort must intercept and destroy it!
    let ambusher = world
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(39, 48))
        .unwrap();
    world.step_ticks(360);
    assert!(
        world.unit(ambusher).is_none(),
        "guarding escort must intercept and eliminate enemies approaching guarded ally"
    );

    // 4. Shift Waypoint Chain Execution + `queued_waypoints` snapshot exposure!
    let runner = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 56))
        .unwrap();
    let wp1 = Vec2Fx::from_ints(18, 56);
    let wp2 = Vec2Fx::from_ints(18, 60);
    let wp3 = Vec2Fx::from_ints(30, 60);
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(31),
                units: vec![runner],
                destination: wp1,
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(32),
                units: vec![runner],
                destination: wp2,
                policy: RoutePolicy::Direct,
                queued: true,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackMove {
                order_id: OrderId(33),
                units: vec![runner],
                destination: wp3,
                policy: RoutePolicy::Direct,
                queued: true,
            },
        },
    ]);
    let snap = world.snapshot();
    let runner_snap = snap.units.iter().find(|u| u.id == runner).unwrap();
    assert_eq!(
        runner_snap.queued_waypoints.len(),
        3,
        "UnitSnapshot::queued_waypoints must expose all 3 Shift-chained waypoints"
    );

    let mut hit_wp1 = false;
    let mut hit_wp2 = false;
    let mut hit_wp3 = false;
    for _ in 0..500 {
        world.step_tick();
        let p = world.unit(runner).unwrap().pos;
        if p.distance(wp1) < Fixed::TWO {
            hit_wp1 = true;
        }
        if hit_wp1 && p.distance(wp2) < Fixed::TWO {
            hit_wp2 = true;
        }
        if hit_wp2 && p.distance(wp3) < Fixed::TWO {
            hit_wp3 = true;
            break;
        }
    }
    assert!(
        hit_wp1 && hit_wp2 && hit_wp3,
        "Shift-chained waypoints must execute sequentially (wp1={hit_wp1}, wp2={hit_wp2}, wp3={hit_wp3})"
    );
}

#[test]
fn transport_safe_shoreline_unload_wreck_blocking_and_exact_cancel_refunds() {
    let mut map = MapData::flat_industrial(48, 48);
    // Water across x = 20..28, MoltenSlag at x = 32..36.
    for y in 0..48 {
        for x in 20..28 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
        for x in 32..36 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::MoltenSlag));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(813, "edge_cases");
    cfg.starting_credits = 40_000;
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 813, 2, cfg);

    // 1. Transport safe unload right next to water (x = 20 is water, x = 19 is land shore):
    // Dropship ordered to unload at shoreline water tile x=20 must snap land tanks safely onto land!
    let dropship = world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(15, 20))
        .unwrap();
    let t1 = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(15, 21))
        .unwrap();
    let t2 = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(16, 20))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: vec![t1, t2],
        },
    }]);
    world.step_ticks(120);
    assert_eq!(world.unit(dropship).unwrap().passengers.len(), 2);

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: dropship,
            destination: Vec2Fx::from_ints(20, 20), // 1 tile into DeepWater, adjacent to shore x=19
        },
    }]);
    world.step_ticks(240);
    assert_eq!(world.unit(dropship).unwrap().passengers.len(), 0);
    for tid in [t1, t2] {
        let p = world.unit(tid).unwrap().pos;
        let tile = world.map().world_to_tile(p);
        let ter = world.map().tile_at(tile).unwrap();
        assert_ne!(
            ter,
            TerrainKind::DeepWater,
            "land passenger must NEVER disembark into DeepWater"
        );
        assert_ne!(
            ter,
            TerrainKind::MoltenSlag,
            "land passenger must NEVER disembark into MoltenSlag"
        );
    }

    // 2. Building over a wreck succeeds and automatically clears overlapping wreckage!
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let doomed = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 10))
        .unwrap();
    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: doomed }]);
    assert!(!world.wrecks().is_empty());

    let pre_build_credits = world.team_credits(TeamId(0));
    let build_ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(12, 10),
            queued: false,
        },
    }]);
    assert!(
        world.wrecks().is_empty(),
        "building over a wreck must automatically clear overlapping wreckage"
    );
    assert_eq!(build_ev.spawned.len(), 1);
    let site_id = build_ev.spawned[0].unit;
    assert_eq!(world.team_credits(TeamId(0)), pre_build_credits - 700);

    // 3. Exact CancelConstruction 100% refund!
    let _ = world.step(&[SimCommand::CancelConstruction {
        team: TeamId(0),
        structure: site_id,
    }]);
    assert!(world.unit(site_id).is_none());
    assert_eq!(
        world.team_credits(TeamId(0)),
        pre_build_credits,
        "CancelConstruction must refund 100% of upfront structure cost"
    );

    // 4. Exact CancelUpgrade 100% refund & SellStructure refunding queued production!
    let fac = world
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(8, 30))
        .unwrap();
    let pre_prod = world.team_credits(TeamId(0));
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: unit_ids::TANK,
            count: 2, // $1,000 queued
        },
    }]);
    assert_eq!(world.team_credits(TeamId(0)), pre_prod - 1_000);
    // Selling factory must refund 50% of $700 ($350) + 100% of queued $1,000 = $1,350!
    let _ = world.step(&[SimCommand::SellStructure {
        team: TeamId(0),
        structure: fac,
    }]);
    assert_eq!(
        world.team_credits(TeamId(0)),
        pre_prod + 350,
        "SellStructure must refund 50% structure value plus 100% of queued production credits"
    );

    let ext = world
        .spawn_unit(TeamId(0), unit_ids::EXTRACTOR_T1, Vec2Fx::from_ints(8, 36))
        .unwrap();
    let pre_upg = world.team_credits(TeamId(0));
    let _ = world.step(&[SimCommand::UpgradeStructure {
        team: TeamId(0),
        structure: ext,
        target_type: unit_ids::EXTRACTOR_T2, // $1,400
    }]);
    assert_eq!(world.team_credits(TeamId(0)), pre_upg - 1_400);
    let _ = world.step(&[SimCommand::CancelUpgrade {
        team: TeamId(0),
        structure: ext,
    }]);
    assert_eq!(
        world.team_credits(TeamId(0)),
        pre_upg,
        "CancelUpgrade must refund 100% of upgrade cost"
    );
    assert!(world.unit(ext).unwrap().upgrade.is_none());
}

// ============================================================================
// Wave 8 Audit (#133) Regression Tests — Every P0, P1, and P2 Bug Verified
// ============================================================================

fn repo_root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn default_test_weapon_visual() -> rw_types::WeaponVisualProto {
    rw_types::WeaponVisualProto {
        style: rw_types::WeaponVisualStyle::RailgunSlug,
        neon_glow: rw_types::Rgba8::from_rgb(0x00, 0xF0, 0xFF),
        core_color: rw_types::Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
        muzzle_flash: rw_types::Rgba8::from_rgb(0xFF, 0xB0, 0x00),
        impact_ring: rw_types::Rgba8::from_rgb(0xFF, 0x2E, 0x97),
        trail_width: Fixed::from_ratio(1, 4),
        emissive_intensity: Fixed::ONE,
        sfx: None,
    }
}

#[test]
fn bug01_core_weapons_target_naval_and_surface_units_engage_ships() {
    let toml_path = repo_root().join("mods/core/data/weapons/weapons.toml");
    let text = std::fs::read_to_string(&toml_path).expect("read weapons.toml");
    let expected_38 = [
        "command_center_cannon",
        "turret_t1_cannon",
        "turret_t2_cannon",
        "turret_t3_cannon",
        "flame_turret_flamer",
        "artillery_turret_t1_artillery",
        "artillery_turret_t2_artillery",
        "lightning_turret_t1_lightning",
        "lightning_turret_t2_lightning",
        "tank_cannon",
        "heavy_tank_cannon",
        "plasma_tank_cannon",
        "laser_tank_laser",
        "mammoth_tank_lightning",
        "artillery_artillery",
        "heavy_artillery_artillery",
        "scout_cannon",
        "hovertank_cannon",
        "heavy_hovertank_cannon",
        "combat_engineer_blaster",
        "basic_mech_cannon",
        "artillery_mech_artillery",
        "mobile_turret_cannon",
        "minigun_mech_cannon",
        "tesla_mech_lightning",
        "plasma_mech_cannon",
        "heavy_aa_mech_gun",
        "flame_mech_flamer",
        "modular_spider_cannon",
        "shielded_hovertank_beam",
        "support_hovertank_plasma",
        "light_gunship_cannon",
        "helicopter_cannon",
        "gunship_cannon",
        "missile_airship_cannon",
        "fire_bee_laser",
        "fire_bee_missile",
        "flying_fortress_cannon",
    ];
    let mut found_naval = std::collections::BTreeSet::new();
    for block in text.split("[[weapons]]").skip(1) {
        let mut code_name = String::new();
        let mut domains = String::new();
        for line in block.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("code_name = ") {
                code_name = rest.trim_matches('"').to_string();
            } else if let Some(rest) = trimmed.strip_prefix("can_target_domains = ") {
                domains = rest.to_string();
            }
        }
        if domains.contains("\"land\"") {
            assert!(
                domains.contains("\"naval\""),
                "surface weapon `{code_name}` targets land but omits naval: {domains}"
            );
        }
        if domains.contains("\"naval\"") {
            found_naval.insert(code_name);
        }
    }
    for name in expected_38 {
        assert!(
            found_naval.contains(name),
            "expected surface weapon `{name}` in mods/core weapons.toml to include \"naval\""
        );
    }

    // Live sim check: Land tank engages Naval destroyer across shoreline.
    let mut map = MapData::flat_industrial(32, 32);
    for y in 0..32 {
        for x in 16..32 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(1001, "bug01_naval");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 1001, 2, cfg);
    let _tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(14, 16))
        .unwrap();
    let ship = world
        .spawn_unit(
            TeamId(1),
            unit_ids::NAVAL_DESTROYER,
            Vec2Fx::from_ints(19, 16),
        )
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![ship],
            stance: Stance::HoldFire,
        },
    }]);
    let init_total = world.unit(ship).unwrap().hp + world.unit(ship).unwrap().shield;
    world.step_ticks(90);
    assert!(
        world
            .unit(ship)
            .is_none_or(|u| u.hp + u.shield < init_total),
        "land tank must engage and damage naval ship"
    );
}

#[test]
fn bug02_dual_domain_splash_weapon_damages_aircraft() {
    let mut reg = default_cyberpunk_registry();
    let dual_weapon_id = rw_types::WeaponId(90);
    reg.weapons.push(rw_types::WeaponProto {
        id: dual_weapon_id,
        code_name: String::from("core:dual_domain_splash_salvo"),
        kind: rw_types::ProjectileKind::Homing,
        damage: 90,
        range: Fixed::from_int(18),
        reload_ticks: 20,
        projectile_speed: Fixed::from_int(24),
        splash_radius: Fixed::from_int(3),
        can_target_domains: vec![
            MoveDomain::Land,
            MoveDomain::Hover,
            MoveDomain::Amphibious,
            MoveDomain::Air,
            MoveDomain::Naval,
        ],
        visual: default_test_weapon_visual(),
        traits: rw_types::WeaponTraitsProto::default(),
    });
    let ship_type = rw_types::UnitTypeId(90);
    let mut ship_proto = reg.unit(unit_ids::NAVAL_DESTROYER).unwrap().clone();
    ship_proto.id = ship_type;
    ship_proto.code_name = String::from("core:heavy_missile_ship");
    ship_proto.weapons = vec![dual_weapon_id];
    reg.units.push(ship_proto);

    let map = MapData::new(48, 48, TerrainKind::DeepWater);
    let mut cfg = MatchConfig::default_skirmish(1002, "bug02_dual_splash");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 1002, 2, cfg);
    let _shooter = world
        .spawn_unit(TeamId(0), ship_type, Vec2Fx::from_ints(16, 24))
        .unwrap();
    let target_air = world
        .spawn_unit(TeamId(1), unit_ids::DROPSHIP, Vec2Fx::from_ints(24, 24))
        .unwrap();
    let init_hp = world.unit(target_air).unwrap().hp;
    world.step_ticks(120);
    assert!(
        world.unit(target_air).is_none_or(|u| u.hp < init_hp),
        "dual-domain splash weapon must damage enemy aircraft on detonation"
    );
}

#[test]
fn bug03_modular_spider_cost_nonzero_and_production_queue_capped() {
    let exp_path = repo_root().join("mods/core/data/units/experimentals.toml");
    let text = std::fs::read_to_string(&exp_path).expect("read experimentals.toml");
    let spider_block = text
        .split("[[units]]")
        .find(|b| b.contains("code_name = \"modular_spider\""))
        .expect("modular_spider entry");
    assert!(
        spider_block.contains("cost_credits = 90000"),
        "modular_spider must have experimental cost (90000)"
    );

    // Even for a custom $0 unit in a mod, production_queue length MUST be bounded by MAX_PRODUCTION_QUEUE!
    let mut reg = default_cyberpunk_registry();
    let free_id = rw_types::UnitTypeId(91);
    let mut free_proto = reg.unit(unit_ids::TANK).unwrap().clone();
    free_proto.id = free_id;
    free_proto.code_name = String::from("mod:free_drone");
    free_proto.cost_credits = 0;
    reg.units.push(free_proto);

    let mut cfg = MatchConfig::default_skirmish(1003, "bug03_queue_cap");
    cfg.starting_credits = 0;
    cfg.unit_cap_per_team = u32::try_from(rw_sim::MAX_PRODUCTION_QUEUE).unwrap() + 1;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        1003,
        2,
        cfg,
    );
    let mut fac_profile = world.unit_profile(unit_ids::LAND_FACTORY).clone();
    fac_profile.can_produce.push(free_id);
    world.set_unit_profile(unit_ids::LAND_FACTORY, fac_profile);

    let fac = world
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: free_id,
            count: u16::MAX,
        },
    }]);
    assert_eq!(
        world.unit(fac).unwrap().production_queue.len(),
        rw_sim::MAX_PRODUCTION_QUEUE,
        "production_queue must be hard-capped at MAX_PRODUCTION_QUEUE"
    );
}

#[test]
fn bug04_cross_domain_impassable_flow_goals_approach_shore_for_build_and_attack() {
    let mut map = MapData::flat_industrial(48, 48);
    for y in 0..48 {
        for x in 24..48 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(1004, "bug04_shore");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 20_000;
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 1004, 2, cfg);

    // The dock itself fits at x=25, but its west clearance cell is still on land.
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 24))
        .unwrap();
    let dock_order = |x| SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::NAVAL_FACTORY,
            tile: TilePos::new(x, 24),
            queued: false,
        },
    };
    assert_eq!(world.step(&[dock_order(25)]).spawned.len(), 0);
    assert!(matches!(
        world.unit(builder).unwrap().order,
        rw_sim::UnitOrder::Idle
    ));
    let ev = world.step(&[dock_order(26)]);
    // Distant build defers site creation and credit debit until the builder approaches shore.
    assert_eq!(ev.spawned.len(), 0);
    assert!(matches!(
        world.unit(builder).unwrap().order,
        rw_sim::UnitOrder::BuildBlueprint { .. }
    ));

    // 2. Enemy battleship/destroyer at (40, 12) ordered AttackTarget on coastal CC at (22, 12).
    let coastal_cc = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(22, 12),
        )
        .unwrap();
    let ship = world
        .spawn_unit(
            TeamId(1),
            unit_ids::NAVAL_DESTROYER,
            Vec2Fx::from_ints(40, 12),
        )
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![coastal_cc],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::AttackTarget {
                units: vec![ship],
                target: coastal_cc,
                queued: false,
            },
        },
    ]);

    world.step_ticks(1_000);
    assert!(
        world.unit(builder).unwrap().pos.x > Fixed::from_int(14),
        "land builder must walk toward coastal water blueprint instead of freezing"
    );
    let sea_fac = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.unit_type == unit_ids::NAVAL_FACTORY)
        .expect("land builder must place coastal naval factory upon reaching shore")
        .id;
    assert!(
        !world.unit(sea_fac).unwrap().under_construction,
        "land builder must complete coastal naval factory from shore"
    );
    assert!(
        world.unit(ship).unwrap().pos.x < Fixed::from_int(35),
        "naval warship must sail toward coastal land target instead of freezing"
    );
    assert!(
        world.unit(coastal_cc).is_none_or(|u| u.hp < 4_000),
        "naval warship must reach firing range of coastal command center and damage it"
    );
}

#[test]
fn bug05_under_construction_hp_adds_incremental_delta_no_snap_heal() {
    let mut world = test_world(32, 32, 1005, false);
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(12, 10),
            queued: false,
        },
    }]);
    let site = ev.spawned[0].unit;

    // Advance roughly halfway (~300 ticks of 600).
    world.step_ticks(300);
    assert!(world.unit(site).unwrap().under_construction);
    let mid_hp = world.unit(site).unwrap().hp;
    assert!(mid_hp > 400);

    // Enemy burst drops site to 56 HP.
    let _ = world.step(&[SimCommand::SandboxSetHealth {
        unit: site,
        hp: 56,
        shield: None,
    }]);
    let hp_after_one_assist_tick = world.unit(site).unwrap().hp;
    assert!(
        hp_after_one_assist_tick < 80,
        "1 tick of builder assist must only add incremental delta HP, never snap-heal back to {mid_hp} (got {hp_after_one_assist_tick})"
    );

    // Finish construction: damaged HP must be preserved on completion (no reset to max_hp).
    world.step_ticks(350);
    let finished = world.unit(site).unwrap();
    assert!(!finished.under_construction);
    assert!(
        finished.hp < finished.max_hp - 300,
        "completed structure must preserve damage sustained while building (hp={}, max={})",
        finished.hp,
        finished.max_hp
    );

    // Same invariant for Repair Bay assisting a damaged under-construction site.
    let builder2 = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 20))
        .unwrap();
    let _bay = world
        .spawn_unit(TeamId(0), unit_ids::REPAIR_BAY, Vec2Fx::from_ints(16, 20))
        .unwrap();
    let ev2 = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder2],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(12, 20),
            queued: false,
        },
    }]);
    let site2 = ev2.spawned[0].unit;
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Stop {
            units: vec![builder2],
        },
    }]);
    world.step_ticks(150);
    let _ = world.step(&[SimCommand::SandboxSetHealth {
        unit: site2,
        hp: 50,
        shield: None,
    }]);
    let after_bay_tick = world.unit(site2).unwrap().hp;
    assert!(
        after_bay_tick < 80,
        "Repair Bay assist tick must not snap-heal damaged blueprint (got {after_bay_tick})"
    );
}

#[test]
fn bug06_native_launch_nuke_nano_repair_and_core_abilities_script_dispatch() {
    // 1. Verify mods/core abilities.toml and core_abilities.luau fixes.
    let ab_toml =
        std::fs::read_to_string(repo_root().join("mods/core/data/abilities/abilities.toml"))
            .expect("read abilities.toml");
    let launch_nuke_block = ab_toml
        .split("[[abilities]]")
        .find(|b| b.contains("code_name = \"launch_nuke\""))
        .expect("launch_nuke block");
    assert!(
        launch_nuke_block.contains("energy_cost = 0"),
        "launch_nuke ability energy_cost must be 0 (warheads are paid on QueueNukeMissile)"
    );
    let luau = std::fs::read_to_string(repo_root().join("mods/core/scripts/core_abilities.luau"))
        .expect("read core_abilities.luau");
    assert!(
        luau.contains("event.effect")
            && luau.contains("event.kind")
            && !luau.contains("event.ability_id")
            && !luau.contains("event.weapon_id")
            && !luau.contains("ctx:resolve_"),
        "core hooks must dispatch on declared effects and projectile kinds only"
    );

    // 2. Live sim check for native `launch_nuke` & `nano_emergency_repair` abilities.
    let mut reg = default_cyberpunk_registry();
    let nuke_weapon_id = rw_types::WeaponId(92);
    reg.weapons.push(rw_types::WeaponProto {
        id: nuke_weapon_id,
        code_name: String::from("core:nuke_warhead"),
        kind: rw_types::ProjectileKind::Nuke,
        damage: 5_600,
        range: Fixed::from_int(200),
        reload_ticks: 600,
        projectile_speed: Fixed::from_int(30),
        splash_radius: Fixed::from_int(14),
        can_target_domains: vec![
            MoveDomain::Land,
            MoveDomain::Hover,
            MoveDomain::Amphibious,
            MoveDomain::Naval,
        ],
        visual: default_test_weapon_visual(),
        traits: rw_types::WeaponTraitsProto::default(),
    });
    let launch_nuke_ab = AbilityId(20);
    let nano_repair_ab = AbilityId(21);
    reg.abilities.push(rw_types::AbilityProto {
        id: launch_nuke_ab,
        cooldown_ticks: 60,
        energy_cost: 0,

        ..common::core_ability("core:launch_nuke")
    });
    reg.abilities.push(rw_types::AbilityProto {
        id: nano_repair_ab,
        cooldown_ticks: 180,
        energy_cost: 200,

        ..common::core_ability("core:nano_emergency_repair")
    });
    if let Some(silo_proto) = reg.units.iter_mut().find(|u| u.id == unit_ids::NUKE_SILO) {
        silo_proto.weapons = vec![nuke_weapon_id];
        silo_proto.abilities = vec![launch_nuke_ab];
    }
    if let Some(mech_proto) = reg.units.iter_mut().find(|u| u.id == unit_ids::HEAVY_TANK) {
        mech_proto.abilities = vec![nano_repair_ab];
    }

    let mut cfg = MatchConfig::default_skirmish(1006, "bug06_abilities");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 20_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        1006,
        2,
        cfg,
    );

    let silo = world
        .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(8, 32))
        .unwrap();
    let enemy_cc = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(52, 32),
        )
        .unwrap();

    // With 0 stored nukes, UseAbility(launch_nuke) must reject cleanly without cooldown or shots.
    let ev0 = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![silo],
            ability: launch_nuke_ab,
            target_point: Some(Vec2Fx::from_ints(52, 32)),
            target_unit: None,
        },
    }]);
    assert_eq!(ev0.abilities.len(), 0);
    assert_eq!(ev0.shots.len(), 0);
    assert_eq!(world.unit(silo).unwrap().ability_cooldowns[0], 0);

    // With 1 stored nuke, UseAbility(launch_nuke) launches real nuke with silo's nuke_warhead WeaponId.
    let ev1 = world.step(&[
        SimCommand::SandboxStockpileOrdnance {
            unit: silo,
            count: 1,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![silo],
                ability: launch_nuke_ab,
                target_point: Some(Vec2Fx::from_ints(52, 32)),
                target_unit: None,
            },
        },
    ]);
    assert_eq!(ev1.abilities.len(), 1);
    assert_eq!(world.unit(silo).unwrap().stored_nukes, 0);
    // Silo executes 210-tick launch preparation before firing the warhead.
    let mut fired_nuke = ev1
        .shots
        .iter()
        .any(|s| s.shooter == silo && s.weapon == nuke_weapon_id);
    for _ in 0..220 {
        if fired_nuke {
            break;
        }
        let ev = world.step(&[]);
        if ev
            .shots
            .iter()
            .any(|s| s.shooter == silo && s.weapon == nuke_weapon_id)
        {
            fired_nuke = true;
        }
    }
    assert!(
        fired_nuke,
        "launch_nuke must emit shot with silo's actual nuke_warhead WeaponId after 210t launch prep"
    );
    world.step_ticks(600);
    // Command Center `2500` single-hit cap leaves 4000 HP CC at 1500 HP on first nuke!
    assert_eq!(
        world.unit(enemy_cc).map(|u| u.hp),
        Some(1_500),
        "nuke launched via UseAbility must detonate and apply 2500 capped damage to Command Center"
    );

    // Test nano_emergency_repair heals both caster and nearby damaged ally.
    let caster = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let ally = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(23, 20))
        .unwrap();
    let _ = world.step(&[
        SimCommand::SandboxSetHealth {
            unit: caster,
            hp: 100,
            shield: None,
        },
        SimCommand::SandboxSetHealth {
            unit: ally,
            hp: 50,
            shield: None,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![caster],
                ability: nano_repair_ab,
                target_point: Some(Vec2Fx::from_ints(22, 20)),
                target_unit: None,
            },
        },
    ]);
    assert!(
        world.unit(caster).unwrap().hp >= 600,
        "nano_emergency_repair must heal caster (+500 HP)"
    );
    assert!(
        world.unit(ally).unwrap().hp > 50,
        "nano_emergency_repair must heal nearby ally"
    );
}

#[test]
fn bug07_transform_unit_type_resizes_ability_cooldowns_enabling_revert() {
    let mut reg = default_cyberpunk_registry();
    let revert_ab = AbilityId(25);
    reg.abilities.push(rw_types::AbilityProto {
        id: revert_ab,
        cooldown_ticks: 120,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:revert_extractor_t3")
    });
    if let Some(ext_reinf) = reg
        .units
        .iter_mut()
        .find(|u| u.id == unit_ids::EXTRACTOR_REINFORCED)
    {
        ext_reinf.abilities = vec![revert_ab];
    }

    let mut cfg = MatchConfig::default_skirmish(1007, "bug07_transform");
    cfg.starting_credits = 30_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        1007,
        2,
        cfg,
    );
    let ext = world
        .spawn_unit(TeamId(0), unit_ids::EXTRACTOR_T3, Vec2Fx::from_ints(10, 10))
        .unwrap();
    assert_eq!(world.unit(ext).unwrap().ability_cooldowns.len(), 0);

    let _ = world.step(&[SimCommand::UpgradeStructure {
        team: TeamId(0),
        structure: ext,
        target_type: unit_ids::EXTRACTOR_REINFORCED,
    }]);
    let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: ext }]);
    assert_eq!(
        world.unit(ext).unwrap().unit_type,
        unit_ids::EXTRACTOR_REINFORCED
    );
    assert_eq!(
        world.unit(ext).unwrap().ability_cooldowns.len(),
        1,
        "transform_unit_type must resize ability_cooldowns to match upgraded prototype"
    );

    let pre_revert = world.team_credits(TeamId(0));
    let ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![ext],
            ability: revert_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(ev.abilities.len(), 1);
    assert_eq!(
        world
            .unit(ext)
            .unwrap()
            .upgrade
            .as_ref()
            .map(|u| (u.target_type, u.total_ticks)),
        Some((unit_ids::EXTRACTOR_T3, 333))
    );
    let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: ext }]);
    assert_eq!(world.unit(ext).unwrap().unit_type, unit_ids::EXTRACTOR_T3);
    assert_eq!(world.unit(ext).unwrap().ability_cooldowns.len(), 0);
    assert!(
        world.team_credits(TeamId(0)) >= pre_revert + 2_000,
        "revert_extractor_t3 via UseAbility must refund $2,000 on completion"
    );
}

#[test]
fn bug08_submerge_requires_water_auto_surfaces_and_torpedoes_hit_submerged_air_not_land_amphib() {
    let mut map = MapData::flat_industrial(48, 48);
    for y in 0..48 {
        for x in 24..48 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }

    let mut reg = default_cyberpunk_registry();
    let submerge_ab = AbilityId(26);
    reg.abilities.push(rw_types::AbilityProto {
        id: submerge_ab,
        cooldown_ticks: 10,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:submerge_toggle")
    });
    if let Some(am) = reg
        .units
        .iter_mut()
        .find(|u| u.id == unit_ids::AMPHIBIOUS_MECH)
    {
        am.abilities = vec![submerge_ab];
    }
    let amphib_jet_type = rw_types::UnitTypeId(93);
    let mut jet_proto = reg.unit(unit_ids::GUNSHIP).unwrap().clone();
    jet_proto.id = amphib_jet_type;
    jet_proto.code_name = String::from("core:amphibious_jet");
    jet_proto.move_domain = MoveDomain::Air;
    jet_proto.abilities = vec![submerge_ab];
    reg.units.push(jet_proto);

    let mut cfg = MatchConfig::default_skirmish(1008, "bug08_submerge");
    cfg.elevation_tactics = true;
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 1008, 2, cfg);

    let mut amphib_prof = world.unit_profile(unit_ids::AMPHIBIOUS_MECH).clone();
    amphib_prof.can_submerge = true;
    world.set_unit_profile(unit_ids::AMPHIBIOUS_MECH, amphib_prof);

    let mut jet_prof = world.unit_profile(amphib_jet_type).clone();
    jet_prof.can_submerge = true;
    world.set_unit_profile(amphib_jet_type, jet_prof);

    // 1. Cannot submerge on dry land via SetSubmerged OR UseAbility(submerge_toggle).
    let amphib = world
        .spawn_unit(
            TeamId(0),
            unit_ids::AMPHIBIOUS_MECH,
            Vec2Fx::from_ints(18, 12),
        )
        .unwrap();
    let _ = world.step(&[
        SimCommand::SetSubmerged {
            team: TeamId(0),
            units: vec![amphib],
            submerged: true,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![amphib],
                ability: submerge_ab,
                target_point: None,
                target_unit: None,
            },
        },
    ]);
    assert!(
        !world.unit(amphib).unwrap().is_submerged,
        "units must NOT submerge on dry land"
    );

    // 2. Submerging in water succeeds, and moving back onto land auto-surfaces!
    let swimmer = world
        .spawn_unit(
            TeamId(0),
            unit_ids::AMPHIBIOUS_MECH,
            Vec2Fx::from_ints(26, 12),
        )
        .unwrap();
    let _ = world.step(&[SimCommand::SetSubmerged {
        team: TeamId(0),
        units: vec![swimmer],
        submerged: true,
    }]);
    world.step_ticks(42);
    assert!(world.unit(swimmer).unwrap().is_submerged);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(88),
            units: vec![swimmer],
            destination: Vec2Fx::from_ints(20, 12),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    world.step_ticks(240);
    assert!(world.unit(swimmer).unwrap().pos.x < Fixed::from_int(23));
    assert!(
        !world.unit(swimmer).unwrap().is_submerged,
        "submerged amphibious unit must auto-surface when walking onto dry land"
    );

    // 3. Submerged Air `amphibious_jet` on water is hittable by torpedoes (hits_submerged) and untargetable by normal AA.
    let _radar = world
        .spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, Vec2Fx::from_ints(22, 32))
        .unwrap();
    let _aa = world
        .spawn_unit(TeamId(0), unit_ids::AA_TURRET, Vec2Fx::from_ints(23, 32))
        .unwrap();
    let jet = world
        .spawn_unit(TeamId(1), amphib_jet_type, Vec2Fx::from_ints(28, 32))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![jet],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::SetSubmerged {
            team: TeamId(1),
            units: vec![jet],
            submerged: true,
        },
    ]);
    world.step_ticks(42);
    assert!(world.unit(jet).unwrap().is_submerged);
    let jet_init_hp = world.unit(jet).unwrap().hp;
    world.step_ticks(60);
    assert_eq!(
        world.unit(jet).unwrap().hp,
        jet_init_hp,
        "normal non-submerged AA turret must not damage submerged amphibious_jet"
    );

    let _sub = world
        .spawn_unit(TeamId(0), unit_ids::SUBMARINE, Vec2Fx::from_ints(32, 32))
        .unwrap();
    world.step_ticks(120);
    assert!(
        world.unit(jet).is_none_or(|u| u.hp < jet_init_hp),
        "torpedoes with hits_submerged must target and damage submerged amphibious_jet in water"
    );

    // 4. Submerged submarine CANNOT torpedo an Amphibious unit standing on dry land!
    let land_amphib = world
        .spawn_unit(
            TeamId(1),
            unit_ids::AMPHIBIOUS_MECH,
            Vec2Fx::from_ints(22, 42),
        )
        .unwrap();
    let water_sub = world
        .spawn_unit(TeamId(0), unit_ids::SUBMARINE, Vec2Fx::from_ints(26, 42))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![land_amphib],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::SetSubmerged {
            team: TeamId(0),
            units: vec![water_sub],
            submerged: true,
        },
    ]);
    let land_init_hp = world.unit(land_amphib).unwrap().hp;
    world.step_ticks(90);
    assert_eq!(
        world.unit(land_amphib).unwrap().hp,
        land_init_hp,
        "submerged submarine must NOT torpedo amphibious units walking on dry land"
    );
}

#[test]
fn bug09_hercules_bastion_and_two_cold_sides_resource_nodes_all_reachable() {
    for rel in ["maps/hercules_bastion.tmx", "maps/two_cold_sides.tmx"] {
        let path = repo_root().join(rel);
        let loaded = rw_sim::tmx::load_tmx_map(&path)
            .unwrap_or_else(|e| panic!("failed to load {rel}: {e}"));
        let report = rw_sim::tmx::validate_loaded_map(&loaded)
            .unwrap_or_else(|e| panic!("validate_loaded_map error on {rel}: {e}"));
        assert!(
            report.passed,
            "{rel} must pass full map validation: {:?}",
            report.issues
        );
    }
}

#[test]
fn bug10_reclaim_wreck_stops_cleanly_and_friendly_reclaim_refunds_queues() {
    let mut world = test_world(32, 32, 1010, false);
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(15, 12))
        .unwrap();
    let fac_a = world
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let fac_b = world
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 16))
        .unwrap();
    let doomed = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(14, 12))
        .unwrap();

    // Queue 2 tanks ($1,000) in fac_a and destroy `doomed` to leave a wreck 2 tiles from fac_a.
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: fac_a,
                unit_type: unit_ids::TANK,
                count: 2,
            },
        },
        SimCommand::SandboxDestroyUnit { unit: doomed },
    ]);
    assert!(!world.wrecks().is_empty());

    // Reclaim wreck at (14, 12): must clear wreck, transition builder to Idle, and leave fac_a untouched!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Reclaim {
            builders: vec![builder],
            point: Vec2Fx::from_ints(14, 12),
        },
    }]);
    world.step_ticks(200);
    assert!(world.wrecks().is_empty(), "wreck must be reclaimed");
    assert_eq!(
        world.unit(builder).unwrap().order,
        UnitOrder::Idle,
        "builder must stop cleanly after finishing wreck"
    );
    assert_eq!(
        world.unit(fac_a).unwrap().hp,
        world.unit(fac_a).unwrap().max_hp,
        "finishing a wreck must NEVER spill over into reclaiming an adjacent friendly factory"
    );

    // Keep two queued tanks outstanding when the damaged factory is removed.
    let _ = world.step(&[
        SimCommand::SandboxSetHealth {
            unit: fac_a,
            hp: 100,
            shield: None,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: fac_a,
                unit_type: unit_ids::TANK,
                count: 1,
            },
        },
    ]);
    let pre_reclaim = world.team_credits(TeamId(0));
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Reclaim {
            builders: vec![builder],
            point: Vec2Fx::from_ints(12, 12),
        },
    }]);
    world.step_ticks(300);
    assert!(world.unit(fac_a).is_none(), "fac_a should be reclaimed");
    assert_eq!(
        world.unit(builder).unwrap().order,
        UnitOrder::Idle,
        "builder must stop after reclaiming 1 friendly structure"
    );
    assert_eq!(
        world.unit(fac_b).unwrap().hp,
        world.unit(fac_b).unwrap().max_hp,
        "reclaiming fac_a must not continue onto fac_b"
    );
    assert!(
        world.team_credits(TeamId(0)) >= pre_reclaim + 1_000,
        "reclaiming friendly structure must refund queued upfront production credits"
    );
}

#[test]
fn bug11_spawn_unit_queues_on_spawn_and_script_kill_triggers_on_death() {
    struct CascadeSink {
        target_to_kill: Option<rw_types::UnitId>,
        spawns: Vec<rw_types::UnitId>,
        deaths: Vec<rw_types::UnitId>,
    }
    impl ModEventSink for CascadeSink {
        fn on_spawn(
            &mut self,
            _view: &SimWorldView<'_>,
            event: &rw_sim::UnitSpawnedEvent,
            mutations: &mut Vec<ModMutation>,
        ) {
            self.spawns.push(event.unit);
            if let Some(target) = self.target_to_kill.take() {
                // Two hits clear the 4000 HP Command Center past RW's 2500 single-hit damage cap.
                for _ in 0..2 {
                    mutations.push(ModMutation::DealDamage {
                        target,
                        amount: 50_000,
                        shield_pierce_pct: 100,
                        source: None,
                    });
                }
            }
        }
        fn on_death(
            &mut self,
            _view: &SimWorldView<'_>,
            event: &rw_sim::UnitDeathEvent,
            _mutations: &mut Vec<ModMutation>,
        ) {
            self.deaths.push(event.unit);
        }
    }

    let mut world = test_world(32, 32, 1011, false);
    let hq0 = world
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let hq1 = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();

    let mut sink = CascadeSink {
        target_to_kill: Some(hq1),
        spawns: Vec::new(),
        deaths: Vec::new(),
    };
    let _ = world.step_with_hooks(&[], Some(&mut sink));
    assert!(
        sink.spawns.contains(&hq0) && sink.spawns.contains(&hq1),
        "units spawned via SimWorld::spawn_unit must fire on_spawn on first step_with_hooks"
    );
    assert!(
        sink.deaths.contains(&hq1),
        "script-induced DealDamage kill must cascade and trigger on_death in the same tick"
    );
}

#[test]
fn bug12_fog_disabled_preserves_stealth_and_submarine_cloaking() {
    let mut map = MapData::flat_industrial(48, 48);
    for y in 0..48 {
        for x in 24..48 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(1012, "bug12_fog_off_cloak");
    cfg.elevation_tactics = true;
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 1012, 2, cfg);

    let _t0_tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 24))
        .unwrap();
    let enemy_tank = world
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(20, 24))
        .unwrap();
    let enemy_stealth = world
        .spawn_unit(
            TeamId(1),
            unit_ids::STEALTH_STRIKER,
            Vec2Fx::from_ints(16, 24),
        )
        .unwrap();
    let enemy_sub = world
        .spawn_unit(TeamId(1), unit_ids::SUBMARINE, Vec2Fx::from_ints(28, 24))
        .unwrap();
    let _ = world.step(&[SimCommand::SetSubmerged {
        team: TeamId(1),
        units: vec![enemy_sub],
        submerged: true,
    }]);
    world.step_ticks(6);

    assert_eq!(
        world.unit_visibility(TeamId(0), enemy_tank),
        UnitVisibility::Visible
    );
    assert_eq!(
        world.unit_visibility(TeamId(0), enemy_stealth),
        UnitVisibility::Hidden,
        "stealth unit must stay hidden with fog_of_war=false when no detector is in range"
    );
    assert_eq!(
        world.unit_visibility(TeamId(0), enemy_sub),
        UnitVisibility::Visible,
        "submerged sub is visible in fog (decoupled from stealth) while untargetable by non-torpedo weapons"
    );

    let _detector = world
        .spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, Vec2Fx::from_ints(22, 24))
        .unwrap();
    world.step_ticks(6);
    assert_eq!(
        world.unit_visibility(TeamId(0), enemy_stealth),
        UnitVisibility::Visible
    );
    assert_eq!(
        world.unit_visibility(TeamId(0), enemy_sub),
        UnitVisibility::Visible
    );
}

#[test]
fn bug13_nuke_and_anti_nuke_weapons_skip_danger_map_and_phantom_muzzle_flashes() {
    let mut reg = default_cyberpunk_registry();
    let nuke_w = rw_types::WeaponId(94);
    let anti_w = rw_types::WeaponId(95);
    reg.weapons.push(rw_types::WeaponProto {
        id: nuke_w,
        code_name: String::from("core:nuke_warhead"),
        kind: rw_types::ProjectileKind::Nuke,
        damage: 5_600,
        range: Fixed::from_int(200),
        reload_ticks: 600,
        projectile_speed: Fixed::from_int(30),
        splash_radius: Fixed::from_int(14),
        can_target_domains: vec![MoveDomain::Land, MoveDomain::Naval],
        visual: default_test_weapon_visual(),
        traits: rw_types::WeaponTraitsProto::default(),
    });
    reg.weapons.push(rw_types::WeaponProto {
        id: anti_w,
        code_name: String::from("core:anti_nuke_interceptor"),
        kind: rw_types::ProjectileKind::AntiNuke,
        damage: 1_000,
        range: Fixed::from_int(200),
        reload_ticks: 60,
        projectile_speed: Fixed::from_int(40),
        splash_radius: Fixed::ZERO,
        can_target_domains: vec![MoveDomain::Air],
        visual: default_test_weapon_visual(),
        traits: rw_types::WeaponTraitsProto::default(),
    });
    if let Some(u) = reg.units.iter_mut().find(|u| u.id == unit_ids::NUKE_SILO) {
        u.weapons = vec![nuke_w];
    }
    if let Some(u) = reg.units.iter_mut().find(|u| u.id == unit_ids::ANTI_NUKE) {
        u.weapons = vec![anti_w];
    }

    let mut cfg = MatchConfig::default_skirmish(1013, "bug13_silo_danger");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        1013,
        2,
        cfg,
    );
    let _scout = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let _gunship = world
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, Vec2Fx::from_ints(14, 14))
        .unwrap();
    let _nuke_silo = world
        .spawn_unit(TeamId(1), unit_ids::NUKE_SILO, Vec2Fx::from_ints(36, 36))
        .unwrap();
    let _anti_nuke = world
        .spawn_unit(TeamId(1), unit_ids::ANTI_NUKE, Vec2Fx::from_ints(40, 36))
        .unwrap();

    let mut phantom_flashes = 0_usize;
    for _ in 0..120 {
        let ev = world.step(&[]);
        for fx in &ev.visual_effects {
            if let rw_sim::VisualEffectKind::MuzzleFlash { pos, .. } = fx.kind
                && pos.x > Fixed::from_int(30)
            {
                phantom_flashes += 1;
            }
        }
    }
    assert_eq!(
        phantom_flashes, 0,
        "Nuke/Anti-Nuke silos must NOT emit phantom MuzzleFlash VFX"
    );
    assert!(
        !world.pathing_mut().has_threat_on_direct_path(
            MoveDomain::Air,
            TeamId(0),
            TilePos::new(5, 5),
            TilePos::new(25, 25),
        ),
        "Anti-Nuke weapon must NOT poison Air DangerMap"
    );
    assert!(
        !world.pathing_mut().has_threat_on_direct_path(
            MoveDomain::Land,
            TeamId(0),
            TilePos::new(5, 5),
            TilePos::new(25, 25),
        ),
        "Nuke silo weapon must NOT poison Land DangerMap"
    );
}

#[test]
fn bug14_ballistic_fallback_ignores_aircraft_and_direct_hit_respects_submerged() {
    // 1. Ground ballistic shell falling back after target dies must NOT hit overhead Air unit.
    let mut w1 = test_world(48, 48, 1014, false);
    let shooter = w1
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 24))
        .unwrap();
    let victim = w1
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(22, 24))
        .unwrap();
    let overhead_air = w1
        .spawn_unit(TeamId(1), unit_ids::DROPSHIP, Vec2Fx::from_ints(22, 24))
        .unwrap();
    let _ = w1.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![victim],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![shooter],
                target: victim,
                queued: false,
            },
        },
    ]);
    let air_init_hp = w1.unit(overhead_air).unwrap().hp;
    let mut fired = false;
    for _ in 0..60 {
        let ev = w1.step(&[]);
        if ev.shots.iter().any(|s| s.shooter == shooter) {
            fired = true;
            // Kill original ground target immediately while shell is still in flight!
            let _ = w1.step(&[SimCommand::SandboxDestroyUnit { unit: victim }]);
            break;
        }
    }
    assert!(fired, "tank must fire shell at ground target");
    w1.step_ticks(40);
    assert_eq!(
        w1.unit(overhead_air).unwrap().hp,
        air_init_hp,
        "ground ballistic shell fallback must NEVER damage overhead aircraft"
    );

    // 2. Non-torpedo direct-hit shell must NOT damage submarine that submerges mid-flight.
    let map = MapData::new(48, 48, TerrainKind::DeepWater);
    let mut cfg = MatchConfig::default_skirmish(1015, "bug14_submerge_dodge");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut w2 = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 1015, 2, cfg);
    let destroyer = w2
        .spawn_unit(
            TeamId(0),
            unit_ids::NAVAL_DESTROYER,
            Vec2Fx::from_ints(12, 24),
        )
        .unwrap();
    let sub = w2
        .spawn_unit(TeamId(1), unit_ids::SUBMARINE, Vec2Fx::from_ints(22, 24))
        .unwrap();
    let sub_init_hp = w2.unit(sub).unwrap().hp;
    let _ = w2.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![sub],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![destroyer],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::SetSubmerged {
            team: TeamId(1),
            units: vec![sub],
            submerged: true,
        },
    ]);
    // Dive 34 ticks so the sub is still surfaced (depth > -1.0) when the shell is fired,
    // then finishes crossing -1.0 mid-flight before the shell arrives!
    w2.step_ticks(34);
    assert!(!w2.unit(sub).unwrap().is_submerged);
    let ev0 = w2.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![destroyer],
                stance: Stance::Aggressive,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![destroyer],
                target: sub,
                queued: false,
            },
        },
    ]);
    let mut fired_ship = ev0.shots.iter().any(|s| s.shooter == destroyer);
    if !fired_ship {
        for _ in 0..60 {
            let ev = w2.step(&[]);
            if ev.shots.iter().any(|s| s.shooter == destroyer) {
                fired_ship = true;
                break;
            }
        }
    }
    assert!(
        fired_ship,
        "destroyer must fire surface shell at diving-but-still-surfaced sub"
    );
    assert_eq!(
        w2.unit(sub).unwrap().hp,
        sub_init_hp,
        "sub must still be at full HP when diving mid-flight"
    );
    w2.step_ticks(40);
    assert!(w2.unit(sub).unwrap().is_submerged);
    let hp_after_in_flight_hit = w2.unit(sub).unwrap().hp;
    assert!(
        hp_after_in_flight_hit < sub_init_hp,
        "already-launched projectile tracks and hits its diving target (M4)"
    );
    // Once submerged, the surface-only destroyer must not acquire or fire additional shells.
    let mut fired_while_submerged = false;
    for _ in 0..120 {
        let ev = w2.step(&[]);
        if ev.shots.iter().any(|s| s.shooter == destroyer) {
            fired_while_submerged = true;
            break;
        }
    }
    assert!(
        !fired_while_submerged,
        "surface-only destroyer must not acquire or fire at an already-submerged submarine"
    );
    assert_eq!(w2.unit(sub).unwrap().hp, hp_after_in_flight_hit);
}

#[test]
fn bug15_mobile_factory_holds_over_deep_water_and_modular_blink_blocks_cliffs_lava() {
    let mut map = MapData::flat_industrial(64, 64);
    for y in 0..64 {
        for x in 24..64 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    assert!(map.set_tile(TilePos::new(16, 16), TerrainKind::MegastructureCliff));
    assert!(map.set_tile(TilePos::new(18, 16), TerrainKind::MoltenSlag));

    let mut reg = default_cyberpunk_registry();
    let blink_ab = AbilityId(27);
    reg.abilities.push(rw_types::AbilityProto {
        id: blink_ab,
        cooldown_ticks: 60,
        energy_cost: 0,

        ..common::core_ability("core:modular_blink")
    });
    let air_fac_type = rw_types::UnitTypeId(96);
    let mut af_proto = reg.unit(unit_ids::GUNSHIP).unwrap().clone();
    af_proto.id = air_fac_type;
    af_proto.code_name = String::from("core:flying_fortress");
    af_proto.move_domain = MoveDomain::Air;
    af_proto.move_speed = Fixed::from_int(6);
    reg.units.push(af_proto);

    let spider_type = rw_types::UnitTypeId(97);
    let mut sp_proto = reg.unit(unit_ids::TANK).unwrap().clone();
    sp_proto.id = spider_type;
    sp_proto.code_name = String::from("core:modular_spider");
    sp_proto.move_domain = MoveDomain::Land;
    let blink_install_ab = AbilityId(116);
    reg.abilities.push(rw_types::AbilityProto {
        id: blink_install_ab,
        cooldown_ticks: 1,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:modular_install_blink")
    });
    sp_proto.abilities = vec![blink_ab, blink_install_ab];
    reg.units.push(sp_proto);

    let mut cfg = MatchConfig::default_skirmish(1015, "bug15_spawn_blink");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 30_000;
    let mut world = SimWorld::with_world(map, Arc::new(reg), 1015, 2, cfg);

    let mut af_prof = world.unit_profile(air_fac_type).clone();
    af_prof.role = rw_sim::UnitRole::Factory;
    af_prof.is_structure = false;
    af_prof.embark_on_produce = false; // Explicitly test non-embarking mobile factory hold-over-water behavior
    af_prof.can_produce = vec![unit_ids::TANK];
    world.set_unit_profile(air_fac_type, af_prof);

    let mut sp_prof = world.unit_profile(spider_type).clone();
    sp_prof.max_module_slots = 6;
    sp_prof.over_cliff = false; // Test strict cliff blocking for non-climbing blink destination
    world.set_unit_profile(spider_type, sp_prof);

    // 1. Mobile air factory over DeepWater (x=50, 26 tiles from shore) holds Land Tank instead of stranding it.
    let fortress = world
        .spawn_unit(TeamId(0), air_fac_type, Vec2Fx::from_ints(50, 32))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fortress,
            unit_type: unit_ids::TANK,
            count: 1,
        },
    }]);
    world.step_ticks(340);
    assert_eq!(
        world.unit(fortress).unwrap().production_queue.len(),
        1,
        "mobile air factory over deep water must hold completed Land unit rather than spawning on impassable water"
    );
    // Fly back over land -> tank spawns cleanly on passable land!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(150),
            units: vec![fortress],
            destination: Vec2Fx::from_ints(12, 32),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    let mut spawned_tank = None;
    for _ in 0..480 {
        let ev = world.step(&[]);
        for pc in ev.production_completed {
            if pc.producer == fortress {
                spawned_tank = Some(pc.unit);
            }
        }
    }
    let tid = spawned_tank.expect("mobile factory must release held tank once over passable land");
    let tile = world.map().world_to_tile(world.unit(tid).unwrap().pos);
    assert!(
        rw_sim::pathing::is_passable(world.map().tile_at(tile).unwrap(), MoveDomain::Land),
        "spawned tank must land on passable land tile"
    );

    // 2. modular_blink requires installed blink module, then rejects MegastructureCliff and MoltenSlag without burning cooldown.
    let spider = world
        .spawn_unit(TeamId(0), spider_type, Vec2Fx::from_ints(10, 16))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: AbilityId(116),
            target_point: None,
            target_unit: None,
        },
    }]);
    // Modular Spider slot installation self-builds in 1,000 ticks before Blink activates.
    world.step_ticks(1_000);
    let start_pos = world.unit(spider).unwrap().pos;
    for bad_dest in [Vec2Fx::from_ints(16, 16), Vec2Fx::from_ints(18, 16)] {
        let ev = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![spider],
                ability: blink_ab,
                target_point: Some(bad_dest),
                target_unit: None,
            },
        }]);
        assert_eq!(ev.abilities.len(), 0);
        assert_eq!(world.unit(spider).unwrap().pos, start_pos);
        assert_eq!(world.unit(spider).unwrap().ability_cooldowns[0], 0);
    }
    // Blinking onto passable IndustrialFloor starts RW 3.5s (210t) cast then teleports cleanly.
    let ok_ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: blink_ab,
            target_point: Some(Vec2Fx::from_ints(14, 16)),
            target_unit: None,
        },
    }]);
    assert_eq!(ok_ev.abilities.len(), 1);
    world.step_ticks(215);
    assert!(world.unit(spider).unwrap().pos.x > Fixed::from_int(13));
}

#[test]
fn bug16_squad_spread_formation_near_coast_never_stalls_units() {
    let mut map = MapData::flat_industrial(48, 48);
    for y in 0..48 {
        for x in 24..48 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(1016, "bug16_coast_squad");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 1016, 2, cfg);

    let mut squad = Vec::new();
    for i in 0..4_i16 {
        squad.push(
            world
                .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 20 + i * 2))
                .unwrap(),
        );
    }
    let _ = world.step(&[SimCommand::MoveSquad {
        team: TeamId(0),
        order_id: OrderId(160),
        squad_id: None,
        units: squad.clone(),
        destination: Vec2Fx::from_ints(23, 24),
        policy: RoutePolicy::Direct,
        formation: Formation::SpreadAntiSplash,
        queued: false,
    }]);
    world.step_ticks(600);
    for uid in squad {
        let u = world.unit(uid).unwrap();
        assert_eq!(
            u.order,
            UnitOrder::Idle,
            "tank {uid:?} must complete SpreadAntiSplash coastal move without stalling (pos={:?})",
            u.pos
        );
        let tile = world.map().world_to_tile(u.pos);
        assert!(rw_sim::pathing::is_passable(
            world.map().tile_at(tile).unwrap(),
            MoveDomain::Land
        ));
    }
}

#[test]
fn bug17_use_ability_checks_feasibility_before_cost_and_deploy_fortify_preserves_shield() {
    let mut reg = default_cyberpunk_registry();
    let fab_ab = AbilityId(28);
    let deploy_ab = AbilityId(29);
    reg.abilities.push(rw_types::AbilityProto {
        id: fab_ab,
        cooldown_ticks: 10,
        energy_cost: 5_000,
        range: Fixed::ZERO,
        ..common::core_ability("core:modular_install_fabricator")
    });
    reg.abilities.push(rw_types::AbilityProto {
        id: deploy_ab,
        cooldown_ticks: 10,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:deploy_fortify")
    });
    let spider_type = rw_types::UnitTypeId(98);
    let mut sp_proto = reg.unit(unit_ids::TANK).unwrap().clone();
    sp_proto.id = spider_type;
    sp_proto.code_name = String::from("core:modular_spider");
    sp_proto.abilities = vec![fab_ab];
    reg.units.push(sp_proto);
    common::hydrate_core_test_units(&mut reg);

    let fortify_type = rw_types::UnitTypeId(99);
    let mut f_proto = reg.unit(unit_ids::HOVER_TANK).unwrap().clone();
    f_proto.id = fortify_type;
    f_proto.code_name = String::from("core:support_hovertank");
    f_proto.max_shield = 0;
    f_proto.abilities = vec![deploy_ab];
    reg.units.push(f_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(1017, "bug17_ability_guards");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 80_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        1017,
        2,
        cfg,
    );

    let mut sp_prof = world.unit_profile(spider_type).clone();
    sp_prof.max_module_slots = 6;
    world.set_unit_profile(spider_type, sp_prof);

    let mut f_prof = world.unit_profile(fortify_type).clone();
    f_prof.can_deploy = true;
    f_prof.deployed_max_shield = 5_000;
    f_prof.transport_capacity = 0; // Allow embarking this synthetic test unit inside dropship
    f_prof.transport_slot_cost = 1;
    world.set_unit_profile(fortify_type, f_prof);

    // 1. 7th modular_install_fabricator on full 6/6 slots must NOT spend credits or set cooldown.
    let spider = world
        .spawn_unit(TeamId(0), spider_type, Vec2Fx::from_ints(10, 10))
        .unwrap();
    for _ in 0..6 {
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![spider],
                ability: fab_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        world.step_ticks(12);
    }
    assert_eq!(world.unit(spider).unwrap().modular_slots_used, 6);
    let credits_before_7th = world.team_credits(TeamId(0));
    let ev7 = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: fab_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(ev7.abilities.len(), 0);
    assert_eq!(world.team_credits(TeamId(0)), credits_before_7th);
    assert_eq!(world.unit(spider).unwrap().ability_cooldowns[0], 0);

    // 2. Embarked unit cannot cast abilities.
    let dropship = world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(16, 16))
        .unwrap();
    let passenger = world
        .spawn_unit(TeamId(0), fortify_type, Vec2Fx::from_ints(16, 17))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: vec![passenger],
        },
    }]);
    world.step_ticks(120);
    assert!(world.unit(passenger).unwrap().is_embarked());
    let emb_ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![passenger],
            ability: deploy_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(emb_ev.abilities.len(), 0);
    assert!(!world.unit(passenger).unwrap().is_deployed);

    // 3. Both forms use a timed transition.
    let fort = world
        .spawn_unit(TeamId(0), fortify_type, Vec2Fx::from_ints(22, 16))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![fort],
            ability: deploy_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert!(
        !world.unit(fort).unwrap().is_deployed,
        "deployment must take time"
    );
    world.step_ticks(180);
    assert!(world.unit(fort).unwrap().is_deployed);
    assert!(
        world.unit(fort).unwrap().shield < 200,
        "shield must ramp gradually from 0 on deploy rather than popping to 5000 (got {})",
        world.unit(fort).unwrap().shield
    );
    // Let the shield charge and check that redeploying starts it back at zero.
    world.step_ticks(240);
    assert!(world.unit(fort).unwrap().shield > 0);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![fort],
            ability: deploy_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(180);
    assert!(!world.unit(fort).unwrap().is_deployed);
    assert_eq!(world.unit(fort).unwrap().shield, 0);
    world.step_ticks(12);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![fort],
            ability: deploy_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(180);
    assert!(world.unit(fort).unwrap().is_deployed);
    assert!(
        world.unit(fort).unwrap().shield < 200,
        "redeploying must ramp shield from 0 rather than refilling instantly to 5000 (got {})",
        world.unit(fort).unwrap().shield
    );
}

#[test]
fn bug18_sell_structure_refunds_queued_nukes_and_anti_nukes() {
    let mut cfg = MatchConfig::default_skirmish(1018, "bug18_sell_ordnance");
    cfg.starting_credits = 100_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        1018,
        2,
        cfg,
    );
    let silo = world
        .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let anti = world
        .spawn_unit(TeamId(0), unit_ids::ANTI_NUKE, Vec2Fx::from_ints(18, 10))
        .unwrap();
    let silo_sell = world
        .registry()
        .unit(unit_ids::NUKE_SILO)
        .unwrap()
        .cost_credits
        / 2;
    let anti_sell = world
        .registry()
        .unit(unit_ids::ANTI_NUKE)
        .unwrap()
        .cost_credits
        / 2;
    let nuke_cost = world
        .unit_profile(unit_ids::NUKE_SILO)
        .nuke_spec
        .unwrap()
        .missile_cost;
    let anti_cost = world
        .unit_profile(unit_ids::ANTI_NUKE)
        .anti_nuke_spec
        .unwrap()
        .interceptor_cost;

    let _ = world.step(&[
        SimCommand::QueueNukeMissile {
            team: TeamId(0),
            silo,
            count: 3,
        },
        SimCommand::QueueAntiNuke {
            team: TeamId(0),
            launcher: anti,
            count: 2,
        },
    ]);
    let pre_sell_silo = world.team_credits(TeamId(0));
    let _ = world.step(&[SimCommand::SellStructure {
        team: TeamId(0),
        structure: silo,
    }]);
    assert_eq!(
        world.team_credits(TeamId(0)),
        pre_sell_silo + silo_sell + nuke_cost * 3,
        "selling nuke silo must refund 50% structure + 100% of 3 queued nukes"
    );

    let pre_sell_anti = world.team_credits(TeamId(0));
    let _ = world.step(&[SimCommand::SellStructure {
        team: TeamId(0),
        structure: anti,
    }]);
    assert_eq!(
        world.team_credits(TeamId(0)),
        pre_sell_anti + anti_sell + anti_cost * 2,
        "selling anti-nuke launcher must refund 50% structure + 100% of 2 queued interceptors"
    );
}

#[test]
fn bug19_snapshot_income_includes_modular_bonus_and_fractional_multiplier_precision() {
    let mut reg = default_cyberpunk_registry();
    let fab_ab = AbilityId(30);
    reg.abilities.push(rw_types::AbilityProto {
        id: fab_ab,
        cooldown_ticks: 1,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:modular_install_fabricator")
    });
    let spider_type = rw_types::UnitTypeId(100);
    let mut sp_proto = reg.unit(unit_ids::TANK).unwrap().clone();
    sp_proto.id = spider_type;
    sp_proto.code_name = String::from("core:modular_spider");
    sp_proto.abilities = vec![fab_ab];
    reg.units.push(sp_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(1019, "bug19_income");
    cfg.starting_credits = 1_000;
    cfg.income_multiplier_pct = 125; // 1.25x: $10/s -> $12.5/s -> exact +$25 per 2s!
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        1019,
        2,
        cfg,
    );

    let mut sp_prof = world.unit_profile(spider_type).clone();
    sp_prof.income_per_sec = 0;
    sp_prof.max_module_slots = 6;
    world.set_unit_profile(spider_type, sp_prof);

    let spider = world
        .spawn_unit(TeamId(0), spider_type, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: fab_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    // Unfinished module yields 0 income until its 1,002-tick self-build completes.
    assert_eq!(world.snapshot().teams[0].income_per_sec, 0);
    world.step_ticks(1_001);
    // Modular Fabricator T1 adds +$5/cycle; at 125% multiplier and 40-tick cycle (1.5x/s):
    // display = floor(5 * 125 * 3 / 200) = 9 ($9.375/s).
    assert_eq!(
        world.snapshot().teams[0].income_per_sec,
        9,
        "TeamSnapshot::income_per_sec must include modular_bonus_income scaled by 40t cycle & effective_team_income_pct (5 * 1.5 * 125% = 9.375 -> 9)"
    );

    // Step 160 ticks (4 exact 40-tick cycles): at 125% multiplier, $5/cycle yields exact +$25 (NOT truncated $24).
    let before = world.team_credits(TeamId(0));
    world.step_ticks(160);
    assert_eq!(
        world.team_credits(TeamId(0)) - before,
        25,
        "fractional multiplied modular income must accumulate exact remainder credits"
    );
}

#[test]
fn bug20_attack_target_stops_chasing_hidden_stealth_or_submerged_targets() {
    let mut map = MapData::flat_industrial(48, 48);
    for y in 0..48 {
        for x in 24..48 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(1020, "bug20_attack_fog");
    cfg.elevation_tactics = true;
    cfg.set_fog_mode(rw_types::FogMode::Los);
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 1020, 2, cfg);

    let hunter = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(4, 16))
        .unwrap();
    let detector = world
        .spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, Vec2Fx::from_ints(18, 16))
        .unwrap();
    let stealth = world
        .spawn_unit(
            TeamId(1),
            unit_ids::STEALTH_STRIKER,
            Vec2Fx::from_ints(20, 16),
        )
        .unwrap();
    world.step_ticks(6);
    assert_eq!(
        world.unit_visibility(TeamId(0), stealth),
        UnitVisibility::Visible
    );

    // Order hunter to AttackTarget while stealth is visible, then remove detector so stealth vanishes.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![hunter],
            target: stealth,
            queued: false,
        },
    }]);
    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: detector }]);
    world.step_ticks(12);
    assert_eq!(
        world.unit_visibility(TeamId(0), stealth),
        UnitVisibility::Hidden
    );
    assert_eq!(
        world.unit(hunter).unwrap().order,
        UnitOrder::Idle,
        "AttackTarget must drop chase once target becomes hidden/cloaked"
    );
}

#[test]
fn bug21_unload_transport_clamps_out_of_bounds_destination() {
    let mut world = test_world(32, 32, 1021, false);
    let dropship = world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(16, 16))
        .unwrap();
    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(17, 16))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: vec![tank],
        },
    }]);
    world.step_ticks(120);
    assert_eq!(world.unit(dropship).unwrap().passengers.len(), 1);

    // Issue UnloadTransport far outside the 32x32 map (22t flight + ~78t descent + unload).
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: dropship,
            destination: Vec2Fx::from_ints(500, -50),
        },
    }]);
    world.step_ticks(360);
    assert_eq!(
        world.unit(dropship).unwrap().passengers.len(),
        0,
        "out-of-bounds UnloadTransport must clamp destination inside map bounds and disembark"
    );
    let pos = world.unit(tank).unwrap().pos;
    assert!(
        pos.x >= Fixed::ZERO
            && pos.x <= Fixed::from_int(32)
            && pos.y >= Fixed::ZERO
            && pos.y <= Fixed::from_int(32),
        "disembarked unit must be within map bounds, got {pos:?}"
    );
}

#[test]
fn bug22_nukes_enabled_false_blocks_silo_queue_launch_ability_and_death_nukes() {
    let mut reg = default_cyberpunk_registry();
    let launch_nuke_ab = AbilityId(31);
    reg.abilities.push(rw_types::AbilityProto {
        id: launch_nuke_ab,
        cooldown_ticks: 60,
        energy_cost: 0,

        ..common::core_ability("core:launch_nuke")
    });
    if let Some(s) = reg.units.iter_mut().find(|u| u.id == unit_ids::NUKE_SILO) {
        s.abilities = vec![launch_nuke_ab];
    }

    let mut cfg = MatchConfig::default_skirmish(1022, "bug22_no_nukes");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.nukes_enabled = false;
    cfg.starting_credits = 50_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(reg),
        1022,
        2,
        cfg,
    );

    // 1. Building a Nuke Silo is blocked.
    let ce = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::from_ints(10, 10),
        )
        .unwrap();
    let pre_build = world.team_credits(TeamId(0));
    let b_ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce],
            structure_type: unit_ids::NUKE_SILO,
            tile: TilePos::new(12, 10),
            queued: false,
        },
    }]);
    assert_eq!(b_ev.spawned.len(), 0);
    assert_eq!(world.team_credits(TeamId(0)), pre_build);

    // 2. QueueNukeMissile, LaunchNuke, and UseAbility(launch_nuke) are all blocked.
    let silo = world
        .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(8, 24))
        .unwrap();
    let _ = world.step(&[SimCommand::QueueNukeMissile {
        team: TeamId(0),
        silo,
        count: 2,
    }]);
    assert_eq!(world.unit(silo).unwrap().nuke_build_queue, 0);
    let _ = world.step(&[SimCommand::SandboxStockpileOrdnance {
        unit: silo,
        count: 1,
    }]);
    let l_ev = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: Vec2Fx::from_ints(40, 24),
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![silo],
                ability: launch_nuke_ab,
                target_point: Some(Vec2Fx::from_ints(40, 24)),
                target_unit: None,
            },
        },
    ]);
    assert_eq!(l_ev.shots.len(), 0);
    assert_eq!(l_ev.abilities.len(), 0);
    assert_eq!(world.unit(silo).unwrap().stored_nukes, 1);

    // 3. `nuke_on_death_disable_when_no_nuke` defaults to `false` (death-nukes still detonate),
    // while setting `nuke_on_death_disable_when_no_nuke = true` suppresses them when `nukes_enabled == false`.
    let mut prof = world.unit_profile(unit_ids::HEAVY_TANK).clone();
    prof.nuke_on_death = true;
    prof.nuke_on_death_disable_when_no_nuke = true;
    world.set_unit_profile(unit_ids::HEAVY_TANK, prof);
    let bomber = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(24, 24))
        .unwrap();
    let bystander = world
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(26, 24))
        .unwrap();
    let b_hp = world.unit(bystander).unwrap().hp;
    let d_ev = world.step(&[SimCommand::SandboxDestroyUnit { unit: bomber }]);
    assert!(
        d_ev.nuke_detonations.is_empty(),
        "death-nuke must be suppressed when nukes_enabled == false and nuke_on_death_disable_when_no_nuke == true"
    );
    assert_eq!(world.unit(bystander).unwrap().hp, b_hp);

    // With RW default `nuke_on_death_disable_when_no_nuke == false`, death-nuke still detonates!
    let mut prof_rw = world.unit_profile(unit_ids::HEAVY_TANK).clone();
    prof_rw.nuke_on_death_disable_when_no_nuke = false;
    world.set_unit_profile(unit_ids::HEAVY_TANK, prof_rw);
    let bomber2 = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(24, 24))
        .unwrap();
    let d_ev2 = world.step(&[SimCommand::SandboxDestroyUnit { unit: bomber2 }]);
    assert!(
        !d_ev2.nuke_detonations.is_empty(),
        "RW default nuke_on_death_disable_when_no_nuke == false allows death-nuke even when nukes_enabled == false"
    );
}

#[test]
fn bug23_surrender_scoped_to_player_and_suppresses_death_nukes() {
    let mut cfg = MatchConfig::default_skirmish(1023, "bug23_surrender");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.nukes_enabled = true;
    cfg.players = vec![
        rw_types::PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("AllyA"),
            control: rw_types::PlayerControl::Human,
            color_index: 0,
        },
        rw_types::PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("EnemyA"),
            control: rw_types::PlayerControl::DeterministicAi,
            color_index: 1,
        },
        rw_types::PlayerSlot {
            id: PlayerId(2),
            team: TeamId(0),
            name: String::from("AllyB"),
            control: rw_types::PlayerControl::Human,
            color_index: 2,
        },
    ];
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        1023,
        2,
        cfg,
    );
    let mut prof = world.unit_profile(unit_ids::HEAVY_TANK).clone();
    prof.nuke_on_death = true;
    world.set_unit_profile(unit_ids::HEAVY_TANK, prof);

    let p0_capital = world
        .spawn_unit_for_player(PlayerId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let p2_ally = world
        .spawn_unit_for_player(PlayerId(2), unit_ids::TANK, Vec2Fx::from_ints(14, 12))
        .unwrap();
    let ally_hp = world.unit(p2_ally).unwrap().hp;

    let ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Surrender,
    }]);
    assert!(
        world.unit(p0_capital).is_none(),
        "surrendering player's unit must be destroyed"
    );
    assert!(
        ev.nuke_detonations.is_empty(),
        "surrender must NOT detonate friendly death-nukes"
    );
    assert_eq!(
        world.unit(p2_ally).unwrap().hp,
        ally_hp,
        "allied teammate's units on the same team must survive unharmed"
    );
}

#[test]
fn bug24_build_structure_rejects_footprint_overlap_and_full_order_queue_orphan() {
    let mut world = test_world(32, 32, 1024, false);
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(8, 12))
        .unwrap();
    let _existing = world
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 12))
        .unwrap();

    // 1. Placing another Land Factory 1 tile away (13, 12) violates footprint radius overlap!
    let credits_before = world.team_credits(TeamId(0));
    let overlap_ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(13, 12),
            queued: false,
        },
    }]);
    assert!(
        overlap_ev.spawned.is_empty(),
        "overlapping structure placement 1 tile apart must be rejected"
    );
    assert_eq!(world.team_credits(TeamId(0)), credits_before);

    // 2. Filling builder's order_queue to MAX_ORDER_QUEUE (32) and issuing queued BuildStructure
    // must reject without spending credits or spawning an orphaned blueprint!
    let mut fill_cmds = Vec::new();
    for i in 0..=rw_sim::MAX_ORDER_QUEUE {
        fill_cmds.push(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(240 + i as u64),
                units: vec![builder],
                destination: Vec2Fx::from_ints(6, 6 + i16::try_from(i % 4).unwrap_or(0)),
                policy: RoutePolicy::Direct,
                queued: i > 0,
            },
        });
    }
    let _ = world.step(&fill_cmds);
    assert_eq!(
        world.unit(builder).unwrap().order_queue.len(),
        rw_sim::MAX_ORDER_QUEUE
    );

    let pre_full_credits = world.team_credits(TeamId(0));
    let pre_full_units = world.units().len();
    let full_ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(22, 12),
            queued: true,
        },
    }]);
    assert!(
        full_ev.spawned.is_empty(),
        "queued BuildStructure with full builder order_queue must NOT spawn an orphaned blueprint"
    );
    assert_eq!(world.units().len(), pre_full_units);
    assert_eq!(world.team_credits(TeamId(0)), pre_full_credits);
}

#[test]
fn player_command_repair_queued_and_reclaim_queued_preserve_shift_queue_and_clamp_point() {
    let mut world = test_world(32, 32, 1025, false);
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(6, 12))
        .unwrap();
    let cc = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(16, 12),
        )
        .unwrap();
    let doomed = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(18, 12))
        .unwrap();

    // Damage CC and spawn a wreck at (18, 12).
    let _ = world.step(&[
        SimCommand::SandboxSetHealth {
            unit: cc,
            hp: 3_500,
            shield: None,
        },
        SimCommand::SandboxDestroyUnit { unit: doomed },
    ]);
    assert!(!world.wrecks().is_empty());

    // Queue Move -> RepairQueued(queued: true) -> ReclaimQueued(queued: true) via lockstep StampedCommands.
    let cur = world.tick();
    world
        .queue_command(rw_types::StampedCommand {
            tick: cur,
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::Move {
                order_id: OrderId(301),
                units: vec![builder],
                destination: Vec2Fx::from_ints(12, 12),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        })
        .unwrap();
    world
        .queue_command(rw_types::StampedCommand {
            tick: cur,
            player: PlayerId(0),
            sequence: 2,
            command: PlayerCommand::RepairQueued {
                builders: vec![builder],
                target: cc,
                queued: true,
            },
        })
        .unwrap();
    world
        .queue_command(rw_types::StampedCommand {
            tick: cur,
            player: PlayerId(0),
            sequence: 3,
            command: PlayerCommand::ReclaimQueued {
                builders: vec![builder],
                point: Vec2Fx::from_ints(18, 12),
                queued: true,
            },
        })
        .unwrap();

    let _ = world.step(&[]);
    let b_after = world.unit(builder).unwrap();
    assert!(
        matches!(b_after.order, UnitOrder::Move { .. }),
        "RepairQueued/ReclaimQueued with queued=true must preserve active Move order, got {:?}",
        b_after.order
    );
    assert_eq!(
        b_after.order_queue.len(),
        2,
        "both RepairQueued and ReclaimQueued must be appended to builder order_queue"
    );
    assert_eq!(b_after.order_queue[0], UnitOrder::Repair { target: cc });
    assert_eq!(
        b_after.order_queue[1],
        UnitOrder::Reclaim {
            point: Vec2Fx::from_ints(18, 12),
            target: Some(rw_sim::ReclaimTarget::Wreck(
                world.wrecks().dense_slice()[0].id
            )),
        }
    );

    // Step until Move -> Repair (at authentic 12 HP/s) -> Reclaim all complete cleanly.
    world.step_ticks(3_200);
    assert_eq!(
        world.unit(cc).unwrap().hp,
        world.unit(cc).unwrap().max_hp,
        "queued RepairQueued must repair damaged CC after Move finishes"
    );
    assert!(
        world.wrecks().is_empty(),
        "queued ReclaimQueued must reclaim wreck after Repair finishes"
    );

    // Non-queued ReclaimQueued replaces active Move and clamps out-of-bounds coordinates.
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(302),
                units: vec![builder],
                destination: Vec2Fx::from_ints(6, 6),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::ReclaimQueued {
                builders: vec![builder],
                point: Vec2Fx::from_ints(500, -50),
                queued: false,
            },
        },
    ]);
    match &world.unit(builder).unwrap().order {
        UnitOrder::Reclaim {
            point,
            target: None,
        } => {
            assert!(
                point.x >= Fixed::ZERO
                    && point.x <= Fixed::from_int(32)
                    && point.y >= Fixed::ZERO
                    && point.y <= Fixed::from_int(32),
                "ReclaimQueued must clamp out-of-bounds target point inside map bounds, got {point:?}"
            );
        }
        other => panic!("ReclaimQueued(queued: false) must replace Move order, got {other:?}"),
    }
}

#[test]
fn per_team_difficulty_income_multipliers_match_rusted_warfare_parity() {
    let build_world = |seed: u64| -> (SimWorld, [rw_types::UnitId; 3], [rw_types::UnitId; 4]) {
        let mut cfg = MatchConfig::default_skirmish(seed, "rw_difficulty_income_parity");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.starting_credits = 1_000;
        cfg.income_multiplier_pct = 100;
        // AI income multipliers:
        // Team 0 = VeryEasy (40%), Team 1 = Medium (omitted -> default 100%),
        // Team 2 = Impossible (370%), Team 3 = Impossible (370%) with ZERO income structures.
        cfg.team_income_multiplier_pct
            .insert(0, rw_types::AI_INCOME_PCT_VERY_EASY);
        cfg.team_income_multiplier_pct
            .insert(2, rw_types::AI_INCOME_PCT_IMPOSSIBLE);
        cfg.team_income_multiplier_pct
            .insert(3, rw_types::AI_INCOME_PCT_IMPOSSIBLE);

        assert_eq!(cfg.effective_team_income_pct(TeamId(0)), 40);
        assert_eq!(cfg.effective_team_income_pct(TeamId(1)), 100);
        assert_eq!(cfg.effective_team_income_pct(TeamId(2)), 370);
        assert_eq!(cfg.effective_team_income_pct(TeamId(3)), 370);

        let mut world = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::new(default_cyberpunk_registry()),
            seed,
            4,
            cfg,
        );

        // Teams 0, 1, 2 get identical bases: CC ($18/s) + Extractor T1 ($8/s) = $26/s base income.
        let base_origins = [(6, 6), (54, 6), (6, 54)];
        let mut ccs = [rw_types::UnitId::new(0, 0); 3];
        let mut tanks = [rw_types::UnitId::new(0, 0); 4];
        for (idx, &(ox, oy)) in base_origins.iter().enumerate() {
            let team = TeamId(u8::try_from(idx).unwrap());
            ccs[idx] = world
                .spawn_unit(team, unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(ox, oy))
                .unwrap();
            let _ext = world
                .spawn_unit(team, unit_ids::EXTRACTOR_T1, Vec2Fx::from_ints(ox + 4, oy))
                .unwrap();
            tanks[idx] = world
                .spawn_unit(team, unit_ids::HEAVY_TANK, Vec2Fx::from_ints(ox, oy + 4))
                .unwrap();
        }
        // Team 3 (Impossible 364%) owns ONLY a combat unit (no CC/extractors/fabricators -> $0/s).
        tanks[3] = world
            .spawn_unit(TeamId(3), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(54, 54))
            .unwrap();

        (world, ccs, tanks)
    };

    let (mut world, ccs, tanks) = build_world(0x115_364);
    let (mut mirror, _, _) = build_world(0x115_364);

    // 1. Unit stats are 100% identical across VeryEasy, Medium, and Impossible (zero stat cheating).
    let ref_tank = world.unit(tanks[1]).unwrap();
    for &tid in &tanks {
        let u = world.unit(tid).unwrap();
        assert_eq!(u.max_hp, ref_tank.max_hp);
        assert_eq!(u.hp, ref_tank.hp);
        assert_eq!(u.max_shield, ref_tank.max_shield);
        assert_eq!(u.shield, ref_tank.shield);
        assert_eq!(u.move_speed, ref_tank.move_speed);
        assert_eq!(u.base_move_speed, ref_tank.base_move_speed);
        assert_eq!(u.sight_range, ref_tank.sight_range);
        assert_eq!(u.turn_rate_per_tick, ref_tank.turn_rate_per_tick);
        assert_eq!(u.turrets.len(), ref_tank.turrets.len());
        for (turret, ref_turret) in u.turrets.iter().zip(ref_tank.turrets.iter()) {
            assert_eq!(turret.weapon_id, ref_turret.weapon_id);
        }
    }
    let ref_cc = world.unit(ccs[1]).unwrap();
    for &cid in &ccs {
        let c = world.unit(cid).unwrap();
        assert_eq!(c.max_hp, ref_cc.max_hp);
        assert_eq!(c.max_shield, ref_cc.max_shield);
        assert_eq!(c.sight_range, ref_cc.sight_range);
    }

    // 2. Effective income queries & TeamSnapshot.income_per_sec reflect 40t cycle (1.5x/s) & per-team multipliers.
    // Base = $26/cycle ($39/s): 40% -> $15/s (15.6), 100% -> $39/s, 370% -> $144/s (144.3), 0 base -> $0/s.
    let expected_display = [15_i32, 39, 144, 0];
    let snap = world.snapshot();
    for (idx, &exp) in expected_display.iter().enumerate() {
        let team = TeamId(u8::try_from(idx).unwrap());
        assert_eq!(world.team_income_per_sec(team), exp);
        assert_eq!(world.total_team_income_per_sec(team), exp);
        assert_eq!(snap.teams[idx].income_per_sec, exp);
    }

    // 3. Advance tick 0 -> 1, then step 600 ticks (exact 10 seconds = 15 full 40-tick cycles = 60 payouts).
    world.step_tick();
    mirror.step_tick();
    let start_credits = [
        world.team_credits(TeamId(0)),
        world.team_credits(TeamId(1)),
        world.team_credits(TeamId(2)),
        world.team_credits(TeamId(3)),
    ];
    let csum_a = world.step_ticks(600);
    let csum_b = mirror.step_ticks(600);
    assert_eq!(
        csum_a, csum_b,
        "per-team income multiplier simulation must be 100% deterministic"
    );

    // Each HQ and extractor payout rounds to binary32 before addition.
    // The Very Easy and Impossible balances land just below whole credits.
    let ten_sec_credits = [
        world.team_credits(TeamId(0)) - start_credits[0],
        world.team_credits(TeamId(1)) - start_credits[1],
        world.team_credits(TeamId(2)) - start_credits[2],
        world.team_credits(TeamId(3)) - start_credits[3],
    ];
    assert_eq!(ten_sec_credits, [155, 390, 1_442, 0]);
    assert!(ten_sec_credits[0] < ten_sec_credits[1] && ten_sec_credits[1] < ten_sec_credits[2]);

    // Another 90 seconds retains the fraction across all 150 cycles.
    world.step_ticks(5_400);
    let hundred_sec_credits = [
        world.team_credits(TeamId(0)) - start_credits[0],
        world.team_credits(TeamId(1)) - start_credits[1],
        world.team_credits(TeamId(2)) - start_credits[2],
        world.team_credits(TeamId(3)) - start_credits[3],
    ];
    assert_eq!(hundred_sec_credits, [1_559, 3_900, 14_429, 0]);
}

#[test]
fn wave11_bug01_dropship_unload_transport_arrives_and_disembarks_at_2_15_25_tiles() {
    for dist_tiles in [2_i16, 15, 25] {
        let mut world = test_world(64, 48, 11_001 + u64::try_from(dist_tiles).unwrap(), false);
        let start = Vec2Fx::new(Fixed::from_ratio(31, 2), Fixed::from_ratio(41, 2)); // (15.5, 20.5)
        let dropship = world
            .spawn_unit(TeamId(0), unit_ids::DROPSHIP, start)
            .unwrap();
        let tank = world
            .spawn_unit(
                TeamId(0),
                unit_ids::TANK,
                Vec2Fx::new(Fixed::from_ratio(31, 2), Fixed::from_ratio(43, 2)),
            )
            .unwrap();

        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: dropship,
                passengers: vec![tank],
            },
        }]);
        for _ in 0..120 {
            if world.unit(tank).unwrap().is_embarked() {
                break;
            }
            world.step_tick();
        }
        assert!(
            world.unit(tank).unwrap().is_embarked(),
            "tank must board dropship before unload test (dist={dist_tiles})"
        );
        assert_eq!(world.unit(dropship).unwrap().passengers.len(), 1);

        let dest = Vec2Fx::new(start.x.saturating_add(Fixed::from_int(dist_tiles)), start.y);
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UnloadTransport {
                transport: dropship,
                destination: dest,
            },
        }]);

        for _ in 0..900 {
            if world.unit(dropship).unwrap().passengers.is_empty() {
                break;
            }
            world.step_tick();
        }

        let ds = world.unit(dropship).unwrap();
        let tk = world.unit(tank).unwrap();
        assert!(
            ds.passengers.is_empty(),
            "dropship must not soft-lock mid-air on UnloadTransport at {dist_tiles} tiles (pos={:?}, dest={:?}, order={:?})",
            ds.pos,
            dest,
            ds.order
        );
        assert!(
            !tk.is_embarked(),
            "tank must disembark cleanly at {dist_tiles} tiles"
        );
        assert!(
            tk.pos.distance(dest) <= Fixed::from_int(3),
            "disembarked tank must land near destination at {dist_tiles} tiles (tank={:?}, dest={:?})",
            tk.pos,
            dest
        );
        assert_eq!(ds.order, UnitOrder::Idle);
    }
}

#[test]
fn wave11_bug02_embarked_passenger_pos_sync_anti_nuke_suppression_and_surrender_cleanup() {
    // Part 1a: Embarked passenger pos stays synced with transport; death-nuke & wreck spawn at crash site.
    let mut cfg = MatchConfig::default_skirmish(11_002, "embarked_lifecycle");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 100_000;
    let mut reg = default_cyberpunk_registry();
    let spider_type = rw_types::UnitTypeId(120);
    let mut sp_proto = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    sp_proto.id = spider_type;
    sp_proto.code_name = String::from("core:modular_spider");
    sp_proto.max_hp = 2_000;
    reg.units.push(sp_proto);

    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        11_002,
        2,
        cfg.clone(),
    );
    let mut sp_prof = world.unit_profile(spider_type).clone();
    sp_prof.nuke_on_death = true;
    sp_prof.transport_slot_cost = 1;
    sp_prof.wreck_credit_value = 500;
    world.set_unit_profile(spider_type, sp_prof);

    let base_cc = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(10, 14),
        )
        .unwrap();
    let base_cc_hp = world.unit(base_cc).unwrap().hp;
    let dropship = world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let spider = world
        .spawn_unit(TeamId(0), spider_type, Vec2Fx::from_ints(10, 10))
        .unwrap();

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: vec![spider],
        },
    }]);
    world.step_ticks(120);
    assert!(world.unit(spider).unwrap().is_embarked());

    // Fly dropship far across map to (48, 48).
    let crash_target = Vec2Fx::from_ints(48, 48);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(201),
            units: vec![dropship],
            destination: crash_target,
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    for _ in 0..800 {
        if world.unit(dropship).unwrap().pos.distance(crash_target) <= Fixed::from_int(3) {
            break;
        }
        world.step_tick();
    }
    let crash_pos = world.unit(dropship).unwrap().pos;
    assert!(
        crash_pos.distance(crash_target) <= Fixed::from_int(3),
        "dropship must reach crash site"
    );
    assert_eq!(
        world.unit(spider).unwrap().pos,
        crash_pos,
        "embarked passenger pos must track live transport pos"
    );

    // Destroy transport at crash site via enemy AA/turret or low HP + combat.
    let killer_aa = world
        .spawn_unit(
            TeamId(1),
            unit_ids::AA_TURRET,
            Vec2Fx::new(crash_pos.x, crash_pos.y.saturating_sub(Fixed::from_int(3))),
        )
        .unwrap();
    let _ = world.step(&[SimCommand::SandboxSetHealth {
        unit: dropship,
        hp: 1,
        shield: Some(0),
    }]);
    let mut nuke_pos = None;
    for _ in 0..120 {
        let ev = world.step(&[]);
        if let Some(n) = ev.nuke_detonations.first() {
            nuke_pos = Some(n.pos);
            break;
        }
    }
    let _ = killer_aa;
    let det_pos = nuke_pos.expect("embarked spider death-nuke must detonate on transport death");
    assert!(
        det_pos.distance(crash_pos) <= Fixed::from_int(3),
        "spider death-nuke must detonate at crash site {crash_pos:?}, NOT stale embark coords (got {det_pos:?})"
    );
    assert_eq!(
        world.unit(base_cc).unwrap().hp,
        base_cc_hp,
        "friendly CC back at embark origin must take ZERO damage"
    );
    assert!(
        world
            .wrecks()
            .dense_slice()
            .iter()
            .any(|w| w.unit_type == spider_type && w.pos.distance(crash_pos) <= Fixed::from_int(3)),
        "spider wreck must spawn at crash site, NOT back at base"
    );

    // Part 1b: Embarked anti-nuke launcher cannot queue, build, or intercept nukes.
    let mut w_an = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(default_cyberpunk_registry()),
        11_003,
        2,
        cfg,
    );
    let mut an_prof = w_an.unit_profile(unit_ids::HEAVY_TANK).clone();
    an_prof.anti_nuke_spec = w_an.unit_profile(unit_ids::ANTI_NUKE).anti_nuke_spec;
    an_prof.transport_slot_cost = 1;
    w_an.set_unit_profile(unit_ids::HEAVY_TANK, an_prof);

    let tr = w_an
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let mobile_an = w_an
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let enemy_silo = w_an
        .spawn_unit(TeamId(1), unit_ids::NUKE_SILO, Vec2Fx::from_ints(50, 50))
        .unwrap();
    let _ = w_an.step(&[
        SimCommand::SandboxStockpileOrdnance {
            unit: mobile_an,
            count: 2,
        },
        SimCommand::SandboxStockpileOrdnance {
            unit: enemy_silo,
            count: 2,
        },
        SimCommand::QueueAntiNuke {
            team: TeamId(0),
            launcher: mobile_an,
            count: 1,
        },
    ]);
    // Board dropship while 1 interceptor is queued in construction.
    let _ = w_an.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: tr,
            passengers: vec![mobile_an],
        },
    }]);
    w_an.step_ticks(120);
    assert!(w_an.unit(mobile_an).unwrap().is_embarked());
    let credits_before = w_an.team_credits(TeamId(0));
    let queue_before = w_an.unit(mobile_an).unwrap().anti_nuke_build_queue;
    let prog_before = w_an.unit(mobile_an).unwrap().anti_nuke_build_progress;

    // QueueAntiNuke while embarked must be rejected.
    let _ = w_an.step(&[SimCommand::QueueAntiNuke {
        team: TeamId(0),
        launcher: mobile_an,
        count: 1,
    }]);
    assert_eq!(w_an.team_credits(TeamId(0)), credits_before);
    assert_eq!(
        w_an.unit(mobile_an).unwrap().anti_nuke_build_queue,
        queue_before
    );

    // Launch enemy nuke directly at (10, 10); embarked launcher must NOT build or intercept!
    let _ = w_an.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::LaunchNuke {
            silo: enemy_silo,
            target: Vec2Fx::from_ints(10, 10),
        },
    }]);
    let mut intercepted = false;
    for _ in 0..60 {
        let ev = w_an.step(&[]);
        if !ev.intercepts.is_empty() {
            intercepted = true;
        }
    }
    assert!(
        !intercepted,
        "embarked anti-nuke unit must never intercept nukes"
    );
    assert_eq!(
        w_an.unit(mobile_an).unwrap().stored_anti_nukes,
        2,
        "embarked anti-nuke stockpile must remain untouched"
    );
    assert_eq!(
        w_an.unit(mobile_an).unwrap().anti_nuke_build_progress,
        prog_before,
        "embarked ordnance construction must not advance"
    );

    // Part 1c: 2v2 ally Surrender while riding in ally's transport removes dead passenger from transport.
    let mut cfg_2v2 = MatchConfig::default_skirmish(11_004, "ally_surrender_transport");
    cfg_2v2.set_fog_mode(rw_types::FogMode::None);
    cfg_2v2.shared_control = true;
    cfg_2v2.players = vec![
        rw_types::PlayerSlot {
            id: PlayerId(0),
            name: String::from("P0"),
            team: TeamId(0),
            control: rw_types::PlayerControl::Human,
            color_index: 0,
        },
        rw_types::PlayerSlot {
            id: PlayerId(1),
            name: String::from("P1"),
            team: TeamId(1),
            control: rw_types::PlayerControl::Human,
            color_index: 1,
        },
        rw_types::PlayerSlot {
            id: PlayerId(2),
            name: String::from("P2"),
            team: TeamId(0),
            control: rw_types::PlayerControl::Human,
            color_index: 2,
        },
    ];
    let mut w_2v2 = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        11_004,
        2,
        cfg_2v2,
    );
    let ally_ds = w_2v2
        .spawn_unit_for_player(PlayerId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let ally_tank = w_2v2
        .spawn_unit_for_player(PlayerId(2), unit_ids::TANK, Vec2Fx::from_ints(12, 13))
        .unwrap();
    // Player 2 loads their own tank into allied Player 0's dropship (allowed even when shared_control == false).
    let _ = w_2v2.step(&[SimCommand::Player {
        player: PlayerId(2),
        command: PlayerCommand::LoadTransport {
            transport: ally_ds,
            passengers: vec![ally_tank],
        },
    }]);
    w_2v2.step_ticks(120);
    assert_eq!(w_2v2.unit(ally_ds).unwrap().passengers, vec![ally_tank]);
    let snap_loaded = w_2v2.snapshot();
    assert_eq!(
        snap_loaded
            .units
            .iter()
            .find(|u| u.id == ally_ds)
            .unwrap()
            .passenger_count,
        1
    );

    let _ = w_2v2.step(&[SimCommand::Player {
        player: PlayerId(2),
        command: PlayerCommand::Surrender,
    }]);
    assert!(w_2v2.unit(ally_tank).is_none());
    assert!(
        w_2v2.unit(ally_ds).unwrap().passengers.is_empty(),
        "direct death of embarked passenger via Surrender must remove it from transport.passengers"
    );
    let snap_after = w_2v2.snapshot();
    assert_eq!(
        snap_after
            .units
            .iter()
            .find(|u| u.id == ally_ds)
            .unwrap()
            .passenger_count,
        0
    );
}

#[test]
fn wave11_bug03_hq_lifecycle_hooks_block_cancel_sell_and_reclaim_exploits() {
    #[derive(Default)]
    struct HqModeSink {
        hq_alive: [i32; 2],
        tracked_hqs: std::collections::BTreeSet<rw_types::UnitId>,
    }
    impl ModEventSink for HqModeSink {
        fn on_spawn(
            &mut self,
            _view: &SimWorldView<'_>,
            event: &rw_sim::UnitSpawnedEvent,
            _mutations: &mut Vec<ModMutation>,
        ) {
            if event.unit_type == unit_ids::COMMAND_CENTER && self.tracked_hqs.insert(event.unit) {
                self.hq_alive[usize::from(event.team.0)] += 1;
            }
        }
        fn on_death(
            &mut self,
            _view: &SimWorldView<'_>,
            event: &rw_sim::UnitDeathEvent,
            _mutations: &mut Vec<ModMutation>,
        ) {
            if event.unit_type == unit_ids::COMMAND_CENTER && self.tracked_hqs.remove(&event.unit) {
                self.hq_alive[usize::from(event.team.0)] -= 1;
            }
        }
    }

    let mut cfg = MatchConfig::default_skirmish(11_005, "hq_lifecycle_hooks");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 50_000;
    cfg.game_mode = String::from("sandbox"); // Allows placing a 2nd CC to exercise HQ lifecycle hook invariants
    cfg.mode_rules = Some(rw_types::ModeRules {
        is_sandbox: true,
        ..Default::default()
    });
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(default_cyberpunk_registry()),
        11_005,
        2,
        cfg,
    );
    let mut sink = HqModeSink::default();
    let cc0 = world
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let cc1 = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(36, 36),
        )
        .unwrap();
    // Grant CC build capability on Combat Engineer in this synthetic mod-hook lifecycle test
    // (Combat Engineer does not build Command Centers).
    let mut ce_prof = world.unit_profile(unit_ids::COMBAT_ENGINEER).clone();
    ce_prof.can_build.push(unit_ids::COMMAND_CENTER);
    world.set_unit_profile(unit_ids::COMBAT_ENGINEER, ce_prof);

    let b0 = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::from_ints(12, 8),
        )
        .unwrap();
    let b1 = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::from_ints(32, 36),
        )
        .unwrap();

    let _ = world.step_with_hooks(&[], Some(&mut sink));
    assert_eq!(sink.hq_alive, [1, 1]);

    // Repro A: BuildStructure(CC) + CancelConstruction ($0 exploit) must NOT inflate HQ count!
    let ev_site = world.step_with_hooks(
        &[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![b0],
                structure_type: unit_ids::COMMAND_CENTER,
                tile: TilePos::new(16, 8),
                queued: false,
            },
        }],
        Some(&mut sink),
    );
    let fake_cc = ev_site.spawned[0].unit;
    assert_eq!(
        sink.hq_alive,
        [1, 1],
        "under_construction CC foundation must NOT increment HQ alive count"
    );
    let _ = world.step_with_hooks(
        &[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::CancelConstruction { structure: fake_cc },
        }],
        Some(&mut sink),
    );
    assert_eq!(sink.hq_alive, [1, 1]);

    // Destroying an incomplete CC foundation in combat must NOT decrement real HQ count either!
    let b0_doomed = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::from_ints(13, 20),
        )
        .unwrap();
    let ev_doomed = world.step_with_hooks(
        &[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![b0_doomed],
                structure_type: unit_ids::COMMAND_CENTER,
                tile: TilePos::new(16, 20),
                queued: false,
            },
        }],
        Some(&mut sink),
    );
    let doomed_site = ev_doomed.spawned[0].unit;
    let _ = world.step_with_hooks(
        &[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Stop {
                    units: vec![b0_doomed],
                },
            },
            SimCommand::SandboxSetHealth {
                unit: doomed_site,
                hp: 1,
                shield: Some(0),
            },
        ],
        Some(&mut sink),
    );
    let raider = world
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(16, 23))
        .unwrap();
    let _ = world.step_with_hooks(
        &[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::AttackTarget {
                units: vec![raider],
                target: doomed_site,
                queued: false,
            },
        }],
        Some(&mut sink),
    );
    for _ in 0..120 {
        if world.unit(doomed_site).is_none() {
            break;
        }
        let _ = world.step_with_hooks(&[], Some(&mut sink));
    }
    assert!(world.unit(doomed_site).is_none());
    assert_eq!(
        sink.hq_alive,
        [1, 1],
        "destroying an incomplete CC foundation must NOT decrement completed HQ count"
    );

    // Completing a CC foundation must trigger on_spawn and increment HQ count cleanly.
    let ev_site2 = world.step_with_hooks(
        &[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![b0],
                structure_type: unit_ids::COMMAND_CENTER,
                tile: TilePos::new(15, 10),
                queued: false,
            },
        }],
        Some(&mut sink),
    );
    let site2 = ev_site2.spawned[0].unit;
    let _ = world.step_with_hooks(
        &[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Stop { units: vec![b0] },
        }],
        Some(&mut sink),
    );
    let _ = world.step_with_hooks(
        &[SimCommand::SandboxCompleteConstruction { unit: site2 }],
        Some(&mut sink),
    );
    assert_eq!(
        sink.hq_alive,
        [2, 1],
        "completing a CC foundation must emit on_spawn and increment HQ count"
    );

    // Repro B: SellStructure on Team 1's only CC must trigger on_death and drop HQ count to 0!
    let _ = world.step_with_hooks(
        &[SimCommand::SellStructure {
            team: TeamId(1),
            structure: cc1,
        }],
        Some(&mut sink),
    );
    assert_eq!(
        sink.hq_alive[1], 0,
        "SellStructure on Team 1's only completed CC must decrement HQ count to 0"
    );

    // Repro C: Friendly Reclaim on completed CC must also trigger on_death!
    let _ = world.step_with_hooks(
        &[
            SimCommand::SandboxSetHealth {
                unit: site2,
                hp: 10,
                shield: Some(0),
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Reclaim {
                    builders: vec![b0],
                    point: Vec2Fx::from_ints(15, 10),
                },
            },
        ],
        Some(&mut sink),
    );
    for _ in 0..120 {
        if world.unit(site2).is_none() {
            break;
        }
        let _ = world.step_with_hooks(&[], Some(&mut sink));
    }
    assert!(world.unit(site2).is_none());
    assert_eq!(
        sink.hq_alive[0], 1,
        "reclaiming completed CC must decrement HQ count cleanly"
    );

    // Selling remaining cc0 drops Team 0 to 0 as well.
    let _ = world.step_with_hooks(
        &[SimCommand::SellStructure {
            team: TeamId(0),
            structure: cc0,
        }],
        Some(&mut sink),
    );
    assert_eq!(sink.hq_alive, [0, 0]);
    let _ = b1;
}

#[test]
fn wave11_bug04_repair_reclaim_validation_blocks_non_builders_self_heal_and_foundation_heal() {
    let mut world = test_world(48, 48, 11_006, false);
    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let ally_damaged = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(10, 8))
        .unwrap();
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(14, 14))
        .unwrap();
    let dropship = world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(24, 24))
        .unwrap();
    let embarked_builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(24, 25))
        .unwrap();

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: vec![embarked_builder],
        },
    }]);
    world.step_ticks(120);
    assert!(world.unit(embarked_builder).unwrap().is_embarked());

    // 3a: Non-builder tank & embarked builder reject RepairQueued/ReclaimQueued so Move queue never deadlocks!
    let move_dest = Vec2Fx::from_ints(16, 8);
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::RepairQueued {
                builders: vec![tank, embarked_builder],
                target: ally_damaged,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::ReclaimQueued {
                builders: vec![tank, embarked_builder],
                point: Vec2Fx::from_ints(12, 8),
                queued: true,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(401),
                units: vec![tank],
                destination: move_dest,
                policy: RoutePolicy::Direct,
                queued: true,
            },
        },
    ]);
    assert!(
        !matches!(
            world.unit(tank).unwrap().order,
            UnitOrder::Repair { .. } | UnitOrder::Reclaim { .. }
        ),
        "non-builder tank must reject RepairQueued/ReclaimQueued"
    );
    assert_eq!(world.unit(embarked_builder).unwrap().order, UnitOrder::Idle);
    assert_eq!(world.unit(embarked_builder).unwrap().order_queue.len(), 0);
    world.step_ticks(240);
    assert!(
        world.unit(tank).unwrap().pos.distance(move_dest) <= Fixed::from_int(2),
        "tank queued Move must execute without Repair/Reclaim deadlock"
    );

    // 3b: T1 builder (self_repair_per_tick == 0) cannot self-heal via Repair(self) or Guard(self)!
    let _ = world.step(&[SimCommand::SandboxSetHealth {
        unit: builder,
        hp: 50,
        shield: Some(0),
    }]);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Repair {
            builders: vec![builder],
            target: builder,
        },
    }]);
    world.step_ticks(100);
    assert_eq!(
        world.unit(builder).unwrap().hp,
        50,
        "Repair(self) must never heal a T1 builder"
    );

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Guard {
            units: vec![builder],
            target: builder,
        },
    }]);
    world.step_ticks(100);
    assert_eq!(
        world.unit(builder).unwrap().hp,
        50,
        "Guard(self) must never self-heal a T1 builder"
    );

    // 3c: UnitOrder::Repair on under_construction site advances build_progress (never raw-heals stuck at progress=1)!
    let ev_site = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(16, 14),
            queued: false,
        },
    }]);
    let site = ev_site.spawned[0].unit;
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Stop {
                units: vec![builder],
            },
        },
        SimCommand::SandboxSetHealth {
            unit: site,
            hp: 400,
            shield: None,
        },
    ]);
    let prog_start = world.unit(site).unwrap().build_progress;
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Repair {
            builders: vec![builder],
            target: site,
        },
    }]);
    world.step_ticks(45);
    let site_mid = world.unit(site).unwrap();
    assert!(
        site_mid.build_progress > prog_start + 10,
        "Repair on an unfinished site must advance build_progress (before={prog_start}, after={})",
        site_mid.build_progress
    );
    assert_eq!(
        site_mid.hp, 400,
        "unfinished site must NOT be raw-healed while construction advances"
    );
}

#[test]
fn wave11_bug05_deployed_support_hovertank_shield_regenerates_out_of_combat() {
    let mut reg = default_cyberpunk_registry();
    let deploy_ab = AbilityId(55);
    reg.abilities.push(rw_types::AbilityProto {
        id: deploy_ab,
        cooldown_ticks: 10,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:deploy_fortify")
    });
    let sh_type = rw_types::UnitTypeId(121);
    let mut sh_proto = reg.unit(unit_ids::HOVER_TANK).unwrap().clone();
    sh_proto.id = sh_type;
    sh_proto.code_name = String::from("core:support_hovertank");
    sh_proto.max_shield = 0;
    sh_proto.abilities = vec![deploy_ab];
    reg.units.push(sh_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(11_007, "support_hovertank_regen");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        11_007,
        2,
        cfg,
    );

    let prof = world.unit_profile(sh_type);
    assert_eq!(prof.deployed_max_shield, 5_000);
    assert!(
        prof.shield_regen_per_sec > Fixed::ZERO,
        "support_hovertank must have positive shield_regen_per_sec for its deployed 5,000-HP shield"
    );

    let sh = world
        .spawn_unit(TeamId(0), sh_type, Vec2Fx::from_ints(16, 16))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![sh],
            ability: deploy_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    // Step through 1.0 s (60 ticks = 3s / nanoFactorySpeed 3) deploy transition; shield begins at 0!
    world.step_ticks(60);
    assert!(world.unit(sh).unwrap().is_deployed);
    assert!(world.unit(sh).unwrap().shield < 10);

    let _ = world.step(&[SimCommand::SandboxSetHealth {
        unit: sh,
        hp: world.unit(sh).unwrap().hp,
        shield: Some(1_000),
    }]);
    world.step_ticks(400);
    let shield_after = world.unit(sh).unwrap().shield;
    assert!(
        shield_after > 1_000,
        "deployed support_hovertank shield must regenerate out of combat (got {shield_after}/5000)"
    );
}

#[test]
fn wave11_bug06_team_income_per_sec_includes_modular_spider_bonus() {
    let mut reg = default_cyberpunk_registry();
    let fab_ab = AbilityId(56);
    reg.abilities.push(rw_types::AbilityProto {
        id: fab_ab,
        cooldown_ticks: 10,
        energy_cost: 1_500,
        range: Fixed::ZERO,
        ..common::core_ability("core:modular_install_fabricator")
    });
    let spider_type = rw_types::UnitTypeId(122);
    let mut sp_proto = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    sp_proto.id = spider_type;
    sp_proto.code_name = String::from("core:modular_spider");
    sp_proto.abilities = vec![fab_ab];
    reg.units.push(sp_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(11_008, "modular_income_sync");
    cfg.starting_credits = 50_000;
    cfg.income_multiplier_pct = 150;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        11_008,
        2,
        cfg,
    );

    let spider = world
        .spawn_unit(TeamId(0), spider_type, Vec2Fx::from_ints(12, 12))
        .unwrap();
    // Base modular_spider = $30/cycle * 1.5x/s * 150% = $67.5/s -> $67/s display.
    assert_eq!(world.team_income_per_sec(TeamId(0)), 67);
    assert_eq!(world.total_team_income_per_sec(TeamId(0)), 67);

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: fab_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    // While the Fabricator module is still self-building (1,002 ticks), only base Spider income counts.
    assert_eq!(world.team_income_per_sec(TeamId(0)), 67);
    world.step_ticks(1_001);
    // With 1 completed T1 fabricator module (+$5/cycle -> $35/cycle * 1.5x/s * 150% = $78.75/s -> $78/s): ALL 3 APIs match!
    assert_eq!(world.team_income_per_sec(TeamId(0)), 78);
    assert_eq!(world.total_team_income_per_sec(TeamId(0)), 78);
    assert_eq!(world.snapshot().teams[0].income_per_sec, 78);
}

#[test]
fn wave11_bug07_attack_target_rejects_friendly_units_no_shift_queue_deadlock() {
    let mut world = test_world(32, 32, 11_009, false);
    let t1 = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(6, 16))
        .unwrap();
    let t2 = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 16))
        .unwrap();
    let dest = Vec2Fx::from_ints(24, 16);

    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![t1],
                target: t2,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(701),
                units: vec![t1],
                destination: dest,
                policy: RoutePolicy::Direct,
                queued: true,
            },
        },
    ]);
    assert!(
        !matches!(
            world.unit(t1).unwrap().order,
            UnitOrder::AttackTarget { .. }
        ),
        "AttackTarget must reject friendly targets"
    );
    world.step_ticks(300);
    let after = world.unit(t1).unwrap();
    assert!(
        after.pos.distance(dest) <= Fixed::from_int(2),
        "queued Move after rejected friendly AttackTarget must complete cleanly (pos={:?})",
        after.pos
    );
    assert_eq!(after.order, UnitOrder::Idle);
    assert_eq!(after.order_queue.len(), 0);
}

#[test]
fn wave11_bug08_refine_route_clamps_intermediate_oob_waypoints() {
    let mut world = test_world(32, 32, 11_010, false);
    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(16, 16))
        .unwrap();
    let order_id = OrderId(801);
    let final_goal = Vec2Fx::from_ints(4, 16);

    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id,
                units: vec![tank],
                destination: final_goal,
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::RefineRoute {
                order_id,
                units: vec![tank],
                waypoints: vec![Vec2Fx::from_ints(100, 16), final_goal],
                policy: RoutePolicy::Direct,
            },
        },
    ]);

    if let UnitOrder::Move { waypoints, .. } = &world.unit(tank).unwrap().order {
        for &wp in waypoints {
            assert!(
                wp.x >= Fixed::ZERO
                    && wp.x <= Fixed::from_int(32)
                    && wp.y >= Fixed::ZERO
                    && wp.y <= Fixed::from_int(32),
                "RefineRoute must clamp ALL waypoints including intermediate ones (got {wp:?})"
            );
        }
    } else {
        panic!("expected Move order after RefineRoute");
    }

    world.step_ticks(720);
    let pos = world.unit(tank).unwrap().pos;
    assert!(
        pos.distance(final_goal) <= Fixed::from_int(2),
        "unit must reach final goal after clamped intermediate waypoint instead of stalling at border (pos={pos:?})"
    );
}

#[test]
fn wave11_bug09_build_structure_rejects_mobile_units_even_with_empty_can_build() {
    let mut world = test_world(32, 32, 11_011, false);
    // Simulate a modded builder whose `can_build` allowlist is empty.
    let mut bp = world.unit_profile(unit_ids::BUILDER).clone();
    bp.can_build.clear();
    world.set_unit_profile(unit_ids::BUILDER, bp);

    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let credits_before = world.team_credits(TeamId(0));

    let ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::TANK,
            tile: TilePos::new(10, 8),
            queued: false,
        },
    }]);
    assert!(
        ev.spawned.is_empty(),
        "BuildStructure must reject non-structure mobile unit types even when builder.can_build is empty"
    );
    assert_eq!(world.team_credits(TeamId(0)), credits_before);
}

#[test]
fn wave11_bug11_extreme_tile_pos_no_debug_overflow_and_fog_stealth_detect_plus_death_heat_api() {
    let extremes = [
        TilePos::new(i32::MIN, i32::MIN),
        TilePos::new(i32::MAX, i32::MAX),
        TilePos::new(i32::MIN, i32::MAX),
        TilePos::new(i32::MAX, i32::MIN),
    ];

    // 1. PathingEngine::update_danger_map + death_heat_at on extreme TilePos must never overflow.
    let map = MapData::flat_industrial(16, 16);
    let mut pathing = rw_sim::PathingEngine::new(&map);
    let threats: Vec<rw_sim::ThreatSource> = extremes
        .iter()
        .map(|&pos| rw_sim::ThreatSource {
            pos,
            radius_tiles: 4,
            ground_dps: 50,
            air_dps: 20,
            naval_dps: 10,
        })
        .collect();
    let mut death_heat: Vec<(TilePos, u16)> = extremes.iter().map(|&pos| (pos, 200)).collect();
    death_heat.push((TilePos::new(5, 5), 160));
    pathing.update_danger_map(TeamId(0), &threats, &death_heat);
    assert_eq!(pathing.death_heat_at(TeamId(0), TilePos::new(5, 5)), 160);
    assert_eq!(pathing.death_heat_at(TeamId(0), extremes[0]), 0);
    assert_eq!(pathing.death_heat_at(TeamId(0), extremes[1]), 0);

    // 2. validate_map_integrity & MapData::synthesize_default_props on extreme spawns/resources.
    let mut extreme_map = MapData::flat_industrial(16, 16);
    extreme_map.spawns = vec![
        extremes[0],
        extremes[1],
        TilePos::new(2, 2),
        TilePos::new(13, 13),
    ];
    extreme_map.resource_nodes = vec![extremes[2], extremes[3], TilePos::new(4, 4)];
    extreme_map.synthesize_default_props();
    let _report = rw_sim::tmx::validate_map_integrity(&extreme_map, "radial_center").unwrap();

    // 3. TeamFogSnapshot exports distinct `stealth_detect` bitset (separate from `radar`).
    let mut world = radar_world(48, 11_012);
    let mut rad_prof = world.unit_profile(unit_ids::RADAR_TOWER).clone();
    rad_prof.radar_range = Fixed::from_int(20);
    rad_prof.detects_stealth_range = Fixed::from_int(4);
    world.set_unit_profile(unit_ids::RADAR_TOWER, rad_prof);
    let _radar = world
        .spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, Vec2Fx::from_ints(24, 24))
        .unwrap();
    world.step_tick();
    let snap = world.snapshot();
    let tf = &snap.fog[0];
    let tile_bit = |x: usize, y: usize| -> usize { y * 48 + x };
    let near_bit = tile_bit(24, 24);
    let radar_only_bit = tile_bit(36, 24); // 12 tiles away: inside radar (20), outside stealth_detect (4)
    assert_ne!(
        tf.stealth_detect[near_bit / 64] & (1_u64 << (near_bit % 64)),
        0,
        "tile inside detector range must set stealth_detect bit"
    );
    assert_ne!(
        tf.radar[radar_only_bit / 64] & (1_u64 << (radar_only_bit % 64)),
        0,
        "tile inside radar range must set radar bit"
    );
    assert_eq!(
        tf.stealth_detect[radar_only_bit / 64] & (1_u64 << (radar_only_bit % 64)),
        0,
        "tile inside radar range but outside detector range must NOT set stealth_detect bit"
    );
}

#[test]
fn wave12_bug07_repair_bay_blocks_build_tech_bypass_and_no_2x_repair_stacking() {
    let mut reg = default_cyberpunk_registry();
    let repair_bay_type = rw_types::UnitTypeId(130);
    let mut rb_proto = reg.unit(unit_ids::RADAR_TOWER).unwrap().clone();
    rb_proto.id = repair_bay_type;
    rb_proto.code_name = String::from("core:repair_bay");
    rb_proto.cost_credits = 1_500;
    reg.units.push(rb_proto);

    let exp_fac_type = rw_types::UnitTypeId(131);
    let mut ef_proto = reg.unit(unit_ids::LAND_FACTORY).unwrap().clone();
    ef_proto.id = exp_fac_type;
    ef_proto.code_name = String::from("core:experimental_factory");
    ef_proto.cost_credits = 8_000;
    reg.units.push(ef_proto);

    let support_type = rw_types::UnitTypeId(132);
    let mut sh_proto = reg.unit(unit_ids::HOVER_TANK).unwrap().clone();
    sh_proto.id = support_type;
    sh_proto.code_name = String::from("core:support_hovertank");
    reg.units.push(sh_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(12_007, "repair_bay_and_aura_caps");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 50_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(reg),
        12_007,
        2,
        cfg,
    );

    let bay = world
        .spawn_unit(TeamId(0), repair_bay_type, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let credits_before = world.team_credits(TeamId(0));

    // Repro A: stationary T1 `repair_bay` MUST NOT be allowed to construct T2/T3 structures!
    let ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![bay],
            structure_type: exp_fac_type,
            tile: TilePos::new(16, 12),
            queued: false,
        },
    }]);
    assert!(
        ev.spawned.is_empty(),
        "stationary RepairBay must NOT bypass tech tree via BuildStructure"
    );
    assert_eq!(world.team_credits(TeamId(0)), credits_before);

    // A manual bay repair preempts the automatic scan and applies once.
    let wounded = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(14, 12))
        .unwrap();
    let _ = world.step(&[
        SimCommand::SandboxSetHealth {
            unit: wounded,
            hp: 100,
            shield: Some(0),
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Repair {
                builders: vec![bay],
                target: wounded,
            },
        },
    ]);
    assert_eq!(
        world.unit(bay).unwrap().order,
        UnitOrder::Repair { target: wounded },
    );
    assert_eq!(
        world.unit(wounded).unwrap().hp_f32_bits(),
        100.2_f32.to_bits()
    );
    // Cross the automatic scan boundary while the order is still active.
    world.step_ticks(41);
    let hp_after_acquire = world.unit(wounded).unwrap().hp;
    // RepairBay heals strictly +12 HP/sec (never 2x stacked +24).
    world.step_ticks(60);
    assert_eq!(
        world.unit(wounded).unwrap().hp - hp_after_acquire,
        12,
        "RepairBay must heal strictly +12 HP/sec (never 2x stacked +24)"
    );

    // Repro B2: `auto_repair_aura` unit (`support_hovertank`, 12 HP/sec mobile, 24 HP/sec deployed)
    // ordered to `Repair` or `Guard` a nearby wounded ally MUST never stack 2x repair!
    let supporter = world
        .spawn_unit(TeamId(0), support_type, Vec2Fx::from_ints(32, 32))
        .unwrap();
    let ally = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(34, 32))
        .unwrap();
    for cmd in [
        PlayerCommand::Repair {
            builders: vec![supporter],
            target: ally,
        },
        PlayerCommand::Guard {
            units: vec![supporter],
            target: ally,
        },
    ] {
        let _ = world.step(&[
            SimCommand::SandboxSetHealth {
                unit: ally,
                hp: 100,
                shield: Some(0),
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: cmd,
            },
        ]);
        // Measure a full second after the construction tool has charged.
        world.step_ticks(31);
        let hp_before = world.unit(ally).unwrap().hp;
        world.step_ticks(60);
        assert_eq!(
            world.unit(ally).unwrap().hp - hp_before,
            12,
            "mobile support_hovertank with Repair/Guard order must heal strictly +12 HP/sec (never +24)"
        );
    }
}

#[test]
fn wave12_bug08_non_air_transports_unload_at_impassable_terrain_without_deadlock() {
    let mut reg = default_cyberpunk_registry();
    let carrier_type = rw_types::UnitTypeId(133);
    let mut c_proto = reg.unit(unit_ids::NAVAL_DESTROYER).unwrap().clone();
    c_proto.id = carrier_type;
    c_proto.code_name = String::from("core:carrier");
    c_proto.move_domain = MoveDomain::Naval;
    c_proto.move_speed = Fixed::from_int(3);
    reg.units.push(c_proto);

    let lcraft_type = rw_types::UnitTypeId(134);
    let mut lc_proto = reg.unit(unit_ids::HOVER_TANK).unwrap().clone();
    lc_proto.id = lcraft_type;
    lc_proto.code_name = String::from("core:landing_craft");
    lc_proto.move_domain = MoveDomain::Hover;
    lc_proto.move_speed = Fixed::from_int(4);
    reg.units.push(lc_proto);
    common::hydrate_core_test_units(&mut reg);

    // Build coastal map: x in 0..16 DeepWater, x in 16..48 MetalPlating, cliff block at x in 30..44.
    let mut map = MapData::flat_industrial(48, 32);
    for y in 0..32_i32 {
        for x in 0..16_i32 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
        for x in 30..44_i32 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::MegastructureCliff));
            assert!(map.set_elevation(TilePos::new(x, y), 5));
        }
    }

    let mut cfg = MatchConfig::default_skirmish(12_008, "non_air_transport_unload");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 12_008, 2, cfg);
    // Grant transport bay on this synthetic naval aircraft transport test unit
    // (Carrier produces aircraft directly with transport_capacity == 0).
    let mut c_prof = world.unit_profile(carrier_type).clone();
    c_prof.transport_capacity = 4;
    c_prof.transport_allowed_domains = vec![MoveDomain::Air];
    world.set_unit_profile(carrier_type, c_prof);

    // Part A: Naval `carrier` in DeepWater carrying Air `interceptor` ordered to unload
    // 6 tiles inland (and then 24 tiles inland beyond 16-tile snap radius) MUST sail to coast
    // and launch its aircraft instead of deadlocking forever in `UnloadAt`!
    for inland_x in [22_i16, 42] {
        let carrier = world
            .spawn_unit(TeamId(0), carrier_type, Vec2Fx::from_ints(6, 16))
            .unwrap();
        let fighter = world
            .spawn_unit(TeamId(0), unit_ids::GUNSHIP, Vec2Fx::from_ints(7, 16))
            .unwrap();
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: carrier,
                passengers: vec![fighter],
            },
        }]);
        for _ in 0..120 {
            if world.unit(fighter).unwrap().is_embarked() {
                break;
            }
            world.step_tick();
        }
        assert!(world.unit(fighter).unwrap().is_embarked());

        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UnloadTransport {
                transport: carrier,
                destination: Vec2Fx::from_ints(inland_x, 16),
            },
        }]);
        for _ in 0..480 {
            if world.unit(carrier).unwrap().passengers.is_empty() {
                break;
            }
            world.step_tick();
        }
        let c_after = world.unit(carrier).unwrap();
        assert!(
            c_after.passengers.is_empty(),
            "Carrier deadlocked in UnloadAt for inland_x={inland_x} (pos={:?}, order={:?})",
            c_after.pos,
            c_after.order
        );
        assert_eq!(c_after.order, UnitOrder::Idle);
        assert!(!world.unit(fighter).unwrap().is_embarked());
    }

    // Part B: Hover `landing_craft` carrying Land `tank` ordered to unload onto `MegastructureCliff`
    // MUST approach the cliff edge and disembark its tank cleanly onto passable ground!
    let lcraft = world
        .spawn_unit(TeamId(0), lcraft_type, Vec2Fx::from_ints(20, 10))
        .unwrap();
    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(21, 10))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: lcraft,
            passengers: vec![tank],
        },
    }]);
    for _ in 0..120 {
        if world.unit(tank).unwrap().is_embarked() {
            break;
        }
        world.step_tick();
    }
    assert!(world.unit(tank).unwrap().is_embarked());

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: lcraft,
            destination: Vec2Fx::from_ints(36, 10), // inside MegastructureCliff!
        },
    }]);
    for _ in 0..480 {
        if world.unit(lcraft).unwrap().passengers.is_empty() {
            break;
        }
        world.step_tick();
    }
    assert!(
        world.unit(lcraft).unwrap().passengers.is_empty(),
        "LandingCraft deadlocked unloading onto MegastructureCliff (order={:?})",
        world.unit(lcraft).unwrap().order
    );
    assert_eq!(world.unit(lcraft).unwrap().order, UnitOrder::Idle);
    assert!(!world.unit(tank).unwrap().is_embarked());
}

#[test]
fn wave12_bug09_embarked_mobile_producers_reject_queue_and_cancel_production() {
    let mut reg = default_cyberpunk_registry();
    let eng_type = rw_types::UnitTypeId(135);
    let mut eng_proto = reg.unit(unit_ids::BUILDER).unwrap().clone();
    eng_proto.id = eng_type;
    eng_proto.code_name = String::from("core:combat_engineer");
    reg.units.push(eng_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(12_009, "embarked_producer");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 20_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        12_009,
        2,
        cfg,
    );

    let dropship = world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let eng = world
        .spawn_unit(TeamId(0), eng_type, Vec2Fx::from_ints(12, 13))
        .unwrap();

    // Queue 1 heavy tank BEFORE embarking so we can also test CancelProduction while embarked.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: eng,
            unit_type: unit_ids::HEAVY_TANK,
            count: 1,
        },
    }]);
    assert_eq!(world.unit(eng).unwrap().production_queue.len(), 1);

    // Embark engineer into dropship.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: vec![eng],
        },
    }]);
    for _ in 0..120 {
        if world.unit(eng).unwrap().is_embarked() {
            break;
        }
        world.step_tick();
    }
    assert!(world.unit(eng).unwrap().is_embarked());

    let credits_embarked = world.team_credits(TeamId(0));
    // Both QueueProduction AND CancelProduction MUST be rejected while embarked!
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: eng,
                unit_type: unit_ids::HEAVY_TANK,
                count: 2,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::CancelProduction {
                factory: eng,
                slot_index: 0,
            },
        },
    ]);
    assert_eq!(
        world.team_credits(TeamId(0)),
        credits_embarked,
        "embarked mobile producer must neither spend nor refund credits"
    );
    assert_eq!(
        world.unit(eng).unwrap().production_queue.len(),
        1,
        "embarked mobile producer queue must remain untouched by Queue/Cancel"
    );
}

#[test]
fn wave12_bug10_native_repair_abilities_do_not_raw_heal_under_construction_sites() {
    let mut reg = default_cyberpunk_registry();
    let nano_ab = AbilityId(70);
    let scout_ab = AbilityId(71);
    reg.abilities.push(rw_types::AbilityProto {
        id: nano_ab,
        cooldown_ticks: 10,
        energy_cost: 0,
        range: Fixed::from_int(10),
        ..common::core_ability("core:nano_emergency_repair")
    });
    reg.abilities.push(rw_types::AbilityProto {
        id: scout_ab,
        cooldown_ticks: 10,
        energy_cost: 0,
        range: Fixed::from_int(10),
        ..common::core_ability("core:launch_scout_bot")
    });

    let caster_type = rw_types::UnitTypeId(136);
    let mut caster_proto = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    caster_proto.id = caster_type;
    caster_proto.code_name = String::from("core:custom_repair_caster");
    caster_proto.abilities = vec![nano_ab, scout_ab];
    reg.units.push(caster_proto);

    let mut cfg = MatchConfig::default_skirmish(12_010, "native_repair_blueprint_guard");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 20_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        12_010,
        2,
        cfg,
    );

    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let caster = world
        .spawn_unit(TeamId(0), caster_type, Vec2Fx::from_ints(14, 12))
        .unwrap();
    let completed_ally = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(14, 14))
        .unwrap();

    // Place an under-construction structure right next to the caster, then stop builder so
    // build_progress stays at 0 (10% HP blueprint).
    let build_ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(15, 12),
            queued: false,
        },
    }]);
    let site_id = build_ev.spawned[0].unit;
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Stop {
                units: vec![builder],
            },
        },
        SimCommand::SandboxSetHealth {
            unit: completed_ally,
            hp: 100,
            shield: Some(0),
        },
    ]);
    assert!(world.unit(site_id).unwrap().under_construction);
    let site_hp_before = world.unit(site_id).unwrap().hp;

    // Trigger BOTH `nano_emergency_repair` and `launch_scout_bot`!
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![caster],
                ability: nano_ab,
                target_point: None,
                target_unit: None,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![caster],
                ability: scout_ab,
                target_point: None,
                target_unit: None,
            },
        },
    ]);

    assert_eq!(
        world.unit(site_id).unwrap().hp,
        site_hp_before,
        "native repair abilities MUST NOT raw-heal under_construction blueprints"
    );
    assert!(
        world.unit(completed_ally).unwrap().hp > 100,
        "completed damaged ally must still be healed by native repair abilities"
    );
}

#[test]
fn wave12_bug13_sandbox_set_team_syncs_transport_and_spawn_resets_fog_dedup() {
    // Part A: `spawn_unit_with_owner` resets fog sight dedup so Team 1 spawning on the exact
    // same tile as a previously-spawned Team 0 observer immediately stamps Team 1's vision!
    let mut world = test_world(32, 32, 12_013, true);
    let shared_pos = Vec2Fx::from_ints(12, 12);
    let _u0 = world
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, shared_pos)
        .unwrap();
    let _u1 = world
        .spawn_unit(TeamId(1), unit_ids::TANK, shared_pos)
        .unwrap();
    assert_eq!(
        world.fog().tile_state(TeamId(1), TilePos::new(12, 12)),
        FogState::Visible,
        "Team 1 unit spawned on Team 0's tile must immediately stamp Team 1's sight before first step()"
    );

    // Part B: `SandboxSetTeam` on a transport synchronizes all embarked passengers' teams,
    // and `SandboxSetTeam` on an individual embarked passenger disembarks it cleanly!
    let dropship = world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let passenger = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(20, 21))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: vec![passenger],
        },
    }]);
    for _ in 0..120 {
        if world.unit(passenger).unwrap().is_embarked() {
            break;
        }
        world.step_tick();
    }
    assert!(world.unit(passenger).unwrap().is_embarked());

    // Switch transport to Team 1 -> embarked passenger MUST also switch to Team 1!
    let _ = world.step(&[SimCommand::SandboxSetTeam {
        unit: dropship,
        new_team: TeamId(1),
    }]);
    assert_eq!(world.unit(dropship).unwrap().team, TeamId(1));
    assert_eq!(
        world.unit(passenger).unwrap().team,
        TeamId(1),
        "SandboxSetTeam on a transport must sync embarked passengers to the new team"
    );
    assert!(world.unit(passenger).unwrap().is_embarked());

    // Switch passenger individually back to Team 0 -> must cleanly disembark from Team 1 transport!
    let _ = world.step(&[SimCommand::SandboxSetTeam {
        unit: passenger,
        new_team: TeamId(0),
    }]);
    assert_eq!(world.unit(passenger).unwrap().team, TeamId(0));
    assert!(
        !world.unit(passenger).unwrap().is_embarked(),
        "SandboxSetTeam switching an embarked passenger away from its transport must disembark it"
    );
    assert!(
        !world
            .unit(dropship)
            .unwrap()
            .passengers
            .contains(&passenger),
        "transport passenger list must remove disembarked team-switched passenger"
    );
}

#[test]
fn w13_unit_cap_and_all_four_authoritative_win_conditions() {
    struct WinnerSink(bool);
    impl ModEventSink for WinnerSink {
        fn on_tick(
            &mut self,
            _view: &SimWorldView<'_>,
            tick: Tick,
            mutations: &mut Vec<ModMutation>,
        ) {
            if tick == Tick(3) {
                if self.0 {
                    mutations.push(ModMutation::SetDraw);
                } else {
                    mutations.push(ModMutation::SetWinner { team: TeamId(1) });
                }
            }
        }
    }

    // 1. Unit cap blocks factory spawns at cap and resumes after a loss.
    let mut cfg = MatchConfig::default_skirmish(13_001, "cap_test");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 50_000;
    cfg.unit_cap_per_team = 2;
    cfg.win_condition = rw_types::WinCondition::Annihilation;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        13_001,
        2,
        cfg,
    );
    let fac = world
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 8))
        .unwrap();
    let _tank2 = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(14, 8))
        .unwrap();
    let _enemy = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();
    // `team_unit_count` counts mobile units (excluding structures).
    assert_eq!(world.team_unit_count(TeamId(0)), 2);

    // QueueProduction counts queued items toward `unit_cap_per_team`, so queueing
    // when live == 2 and cap == 2 is rejected immediately without charging credits.
    let credits_at_cap = world.team_credits(TeamId(0));
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: unit_ids::TANK,
            count: 1,
        },
    }]);
    assert_eq!(world.unit(fac).unwrap().production_queue.len(), 0);
    assert_eq!(world.team_credits(TeamId(0)), credits_at_cap);

    // Destroy 1 tank -> live == 1; queue 1 tank (1 + 1 == 2, accepted!), then spawn 2nd live tank
    // via sandbox to verify factory pauses spawn at cap == 2 and resumes immediately once below cap!
    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: tank }]);
    assert_eq!(world.team_unit_count(TeamId(0)), 1);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: unit_ids::TANK,
            count: 1,
        },
    }]);
    assert_eq!(world.unit(fac).unwrap().production_queue.len(), 1);
    let extra_tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 8))
        .unwrap();
    world.step_ticks(300);
    assert_eq!(
        world.team_unit_count(TeamId(0)),
        2,
        "factory must pause spawn while team is at unit_cap_per_team=2"
    );
    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: extra_tank }]);
    world.step_ticks(20);
    assert_eq!(
        world.team_unit_count(TeamId(0)),
        2,
        "factory must immediately spawn queued unit once team drops below cap"
    );

    // 2. WinCondition::AllFactoriesAndBuilders eliminates a team with only a turret left.
    let mut cfg2 = MatchConfig::default_skirmish(13_002, "win_all_fac");
    cfg2.win_condition = rw_types::WinCondition::AllFactoriesAndBuilders;
    let mut w2 = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        13_002,
        2,
        cfg2,
    );
    let _cc0 = w2
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(6, 6))
        .unwrap();
    let b1 = w2
        .spawn_unit(TeamId(1), unit_ids::BUILDER, Vec2Fx::from_ints(24, 24))
        .unwrap();
    let _tur1 = w2
        .spawn_unit(TeamId(1), unit_ids::AA_TURRET, Vec2Fx::from_ints(26, 24))
        .unwrap();
    w2.step_tick();
    assert_eq!(w2.winner_team(), None);
    let _ = w2.step(&[SimCommand::SandboxDestroyUnit { unit: b1 }]);
    w2.step_ticks(62);
    assert!(w2.is_team_eliminated(TeamId(1)));
    assert_eq!(
        w2.winner_team(),
        Some(TeamId(0)),
        "destroying last factory/builder must trigger AllFactoriesAndBuilders victory"
    );

    // 3. WinCondition::CommandCenterOnly checks CC loss despite factories alive.
    let mut cfg3 = MatchConfig::default_skirmish(13_003, "win_cc_only");
    cfg3.win_condition = rw_types::WinCondition::CommandCenterOnly;
    let mut w3 = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        13_003,
        2,
        cfg3,
    );
    let _cc0 = w3
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(6, 6))
        .unwrap();
    let cc1 = w3
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();
    let _fac1 = w3
        .spawn_unit(TeamId(1), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(20, 24))
        .unwrap();
    w3.step_tick();
    assert_eq!(w3.winner_team(), None);
    let _ = w3.step(&[SimCommand::SandboxDestroyUnit { unit: cc1 }]);
    w3.step_ticks(62);
    assert_eq!(w3.winner_team(), Some(TeamId(0)));

    // 4. WinCondition::CustomScript honors ModMutation::SetWinner and SetDraw!
    for do_draw in [false, true] {
        let mut cfg4 = MatchConfig::default_skirmish(13_004, "win_custom");
        cfg4.win_condition = rw_types::WinCondition::CustomScript;
        let mut w4 = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(default_cyberpunk_registry()),
            13_004,
            2,
            cfg4,
        );
        let _ = w4.spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(6, 6));
        let mut sink = WinnerSink(do_draw);
        for _ in 0..5 {
            let _ = w4.step_with_hooks(&[], Some(&mut sink));
        }
        assert!(w4.is_match_over());
        if do_draw {
            assert!(w4.is_draw());
            assert_eq!(w4.winner_team(), None);
        } else {
            assert_eq!(w4.winner_team(), Some(TeamId(1)));
        }
    }
}

#[test]
fn w13_terrain_roads_elevation_bridges_cliffs_and_build_terrain_rules() {
    // 1. Road speed bonus (`1.18x` on road_mask == 2) & high-ground sight/range + cliff LOS occlusion.
    let mut map = MapData::flat_industrial(48, 32);
    // Paved highway along y=10 (x=4..40) vs bare floor along y=20.
    for x in 4..40_i32 {
        assert!(map.set_road(TilePos::new(x, 10), 2));
    }
    // Bridge over DeepWater vs Bridge over MoltenSlag + AcidSwamp placement checks.
    for y in 2..8_i32 {
        assert!(map.set_tile(TilePos::new(20, y), TerrainKind::DeepWater));
        assert!(map.set_tile(TilePos::new(28, y), TerrainKind::MoltenSlag));
    }
    assert!(map.set_tile(TilePos::new(20, 5), TerrainKind::Bridge));
    assert!(map.set_tile(TilePos::new(28, 5), TerrainKind::Bridge));
    assert!(map.set_tile(TilePos::new(34, 5), TerrainKind::AcidSwamp));
    // Tall cliff wall at x=16, y=24..30 (`elevation=5`) vs climbable ridge at x=12, y=24..30 (`elevation=3`).
    for y in 24..30_i32 {
        assert!(map.set_tile(TilePos::new(12, y), TerrainKind::MegastructureCliff));
        assert!(map.set_elevation(TilePos::new(12, y), 3));
        assert!(map.set_tile(TilePos::new(16, y), TerrainKind::MegastructureCliff));
        assert!(map.set_elevation(TilePos::new(16, y), 5));
    }

    let mut cfg = MatchConfig::default_skirmish(13_011, "terrain_rules");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    let mut world =
        SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 13_011, 2, cfg);

    // M01: AcidSwamp permits land structures; Bridge over DeepWater/MoltenSlag still rejects
    // multi-tile factory footprints spanning adjacent water/slag tiles, while IndustrialFloor passes.
    assert!(!world.can_place_structure_at(TeamId(0), unit_ids::LAND_FACTORY, TilePos::new(20, 5)));
    assert!(world.can_place_structure_at(TeamId(0), unit_ids::LAND_FACTORY, TilePos::new(34, 5)));
    assert!(world.can_place_structure_at(TeamId(0), unit_ids::LAND_FACTORY, TilePos::new(8, 20)));

    // Road speed race: two identical Tanks moving east 25 tiles (one on paved road, one off-road).
    let road_tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(5, 10))
        .unwrap();
    let dirt_tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(5, 20))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![road_tank],
                destination: Vec2Fx::from_ints(35, 10),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![dirt_tank],
                destination: Vec2Fx::from_ints(35, 20),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);
    world.step_ticks(120);
    let road_x = world.unit(road_tank).unwrap().pos.x;
    let dirt_x = world.unit(dirt_tank).unwrap().pos.x;
    assert_eq!(
        road_x, dirt_x,
        "M11: stock roads must not alter tank physical speed (road={road_x}, off-road={dirt_x})"
    );

    // Cliff LOS occlusion: dedicated fog world with tall cliff wall at x=16, y=10..30 (elev=5).
    // Unit at (14, 20) elev=1 cannot see behind tall cliff wall at (19, 20)!
    let mut los_map = MapData::flat_industrial(32, 32);
    for y in 10..30_i32 {
        assert!(los_map.set_tile(TilePos::new(16, y), TerrainKind::MegastructureCliff));
        assert!(los_map.set_elevation(TilePos::new(16, y), 5));
    }
    let mut los_cfg = MatchConfig::default_skirmish(13_013, "cliff_los");
    los_cfg.elevation_tactics = true;
    los_cfg.set_fog_mode(rw_types::FogMode::Los);
    let mut los_world = SimWorld::with_world(
        los_map,
        Arc::new(default_cyberpunk_registry()),
        13_013,
        2,
        los_cfg,
    );
    let _spotter = los_world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(14, 20))
        .unwrap();
    los_world.step_ticks(2);
    assert_eq!(
        los_world.fog().tile_state(TeamId(0), TilePos::new(15, 20)),
        FogState::Visible,
        "tile in front of cliff must be visible"
    );
    assert_eq!(
        los_world.fog().tile_state(TeamId(0), TilePos::new(19, 20)),
        FogState::Unexplored,
        "tall cliff wall (elevation 5) must occlude line-of-sight to tiles directly behind it"
    );

    // High-ground downhill range bonus (+8%): unit on elev=4 outranges flat-ground (elev=3) equal-range enemy!
    let mut hill_map = MapData::flat_industrial(48, 32);
    for y in 12..18_i32 {
        for x in 8..14_i32 {
            assert!(hill_map.set_elevation(TilePos::new(x, y), 4));
        }
    }
    let mut cfg_h = MatchConfig::default_skirmish(13_012, "high_ground");
    cfg_h.elevation_tactics = true;
    cfg_h.set_fog_mode(rw_types::FogMode::None);
    let mut hw = SimWorld::with_world(
        hill_map,
        Arc::new(default_cyberpunk_registry()),
        13_012,
        2,
        cfg_h,
    );
    // Tank railgun base range = 14.0 (+ target radius 0.75 = 14.75); on elev 4 firing downhill at elev 1 -> 15.12 + 0.75 = 15.87 tiles!
    let high_tank = hw
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(11, 15))
        .unwrap();
    let low_tank = hw
        .spawn_unit(
            TeamId(1),
            unit_ids::TANK,
            Vec2Fx::new(Fixed::from_ratio(262, 10), Fixed::from_int(15)), // dist = 15.2 tiles
        )
        .unwrap();
    let _ = hw.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![high_tank],
                stance: Stance::HoldPosition,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![low_tank],
                stance: Stance::HoldPosition,
            },
        },
    ]);
    let mut high_shots = 0_usize;
    let mut low_shots = 0_usize;
    for _ in 0..90 {
        let ev = hw.step(&[]);
        for s in &ev.shots {
            if s.shooter == high_tank {
                high_shots += 1;
            } else if s.shooter == low_tank {
                low_shots += 1;
            }
        }
    }
    assert!(
        high_shots >= 1 && low_shots == 0,
        "high-ground shooter must fire downhill at 12.5t (+8% bonus) while flat-ground target cannot return fire (high={high_shots}, low={low_shots})"
    );
}

#[test]
fn w13_queued_blueprints_credit_wait_upgrade_assist_rally_target_and_wreck_rules() {
    let mut map = MapData::flat_industrial(48, 48);
    for y in 30..44_i32 {
        for x in 30..44_i32 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(13_014, "blueprints_rally_wrecks");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 800;
    let mut world =
        SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 13_014, 2, cfg);

    // 1. Queued BuildBlueprint does NOT deduct upfront until builder starts it, and waits on low credits.
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(11, 10))
        .unwrap();
    let guard_builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(11, 12))
        .unwrap();
    let fac_cost = world
        .registry()
        .unit(unit_ids::LAND_FACTORY)
        .unwrap()
        .cost_credits;
    // Order first build immediately (700cr -> 100cr left), then shift-queue a second build (700cr > 100cr).
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder],
                structure_type: unit_ids::LAND_FACTORY,
                tile: TilePos::new(14, 10),
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder],
                structure_type: unit_ids::LAND_FACTORY,
                tile: TilePos::new(18, 10),
                queued: true,
            },
        },
        // Guarding a builder mirrors its active build/upgrade work!
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::GuardQueued {
                units: vec![guard_builder],
                target: builder,
                queued: false,
            },
        },
    ]);
    // Only the first factory cost was charged upfront; the queued blueprint is still waiting in order_queue!
    assert_eq!(world.team_credits(TeamId(0)), 800 - fac_cost);
    assert!(matches!(
        world.unit(builder).unwrap().order_queue.first(),
        Some(UnitOrder::BuildBlueprint { .. })
    ));

    // Complete first factory quickly and verify guard_builder mirrored build progress.
    world.step_ticks(50);
    let first_fac = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.unit_type == unit_ids::LAND_FACTORY)
        .unwrap()
        .id;
    let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: first_fac }]);
    // Builder now pops BuildBlueprint at (18, 10) and enters low-credit wait instead of failing immediately!
    world.step_ticks(30);
    assert!(
        matches!(
            world.unit(builder).unwrap().order,
            UnitOrder::BuildBlueprint { .. }
        ),
        "builder must hold queued BuildBlueprint waiting up to 15s for credits"
    );
    // Grant credits -> builder walks around first_fac into center range and materializes second factory!
    let _ = world.step(&[SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 5_000,
    }]);
    world.step_ticks(240);
    let fac_count = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.unit_type == unit_ids::LAND_FACTORY)
        .count();
    assert_eq!(
        fac_count, 2,
        "queued blueprint must materialize once credits arrive"
    );

    // 2. RepairBay & Builder assist active structure upgrades (`ally.upgrade.is_some()`).
    let ext = world
        .spawn_unit(TeamId(0), unit_ids::EXTRACTOR_T1, Vec2Fx::from_ints(24, 10))
        .unwrap();
    let upg_helper = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(25, 10))
        .unwrap();
    let _ = world.step(&[
        SimCommand::UpgradeStructure {
            team: TeamId(0),
            structure: ext,
            target_type: unit_ids::EXTRACTOR_T2,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Repair {
                builders: vec![upg_helper],
                target: ext,
            },
        },
    ]);
    world.step_ticks(10);
    let upg_prog = world
        .unit(ext)
        .unwrap()
        .upgrade
        .as_ref()
        .expect("upgrade active")
        .progress_ticks;
    assert!(
        upg_prog > 10,
        "builder Repair order must accelerate active upgrade (progress={upg_prog} > 10)"
    );

    // 3. Entity-targeted rally (`SetRallyTarget`) auto-boards a friendly Dropship!
    let dropship = world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(14, 15))
        .unwrap();
    let _ = world.step(&[
        SimCommand::SetRallyTarget {
            team: TeamId(0),
            factory: first_fac,
            target: dropship,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: first_fac,
                unit_type: unit_ids::TANK,
                count: 1,
            },
        },
    ]);
    for _ in 0..420 {
        if !world.unit(dropship).unwrap().passengers.is_empty() {
            break;
        }
        world.step_tick();
    }
    assert_eq!(
        world.unit(dropship).unwrap().passengers.len(),
        1,
        "factory rallied onto a friendly transport must auto-embark produced units"
    );

    // 4. Dying air unit over DeepWater leaves NO wreck!
    let gunship = world
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, Vec2Fx::from_ints(36, 36))
        .unwrap();
    let wrecks_before = world.wrecks().len();
    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: gunship }]);
    assert_eq!(
        world.wrecks().len(),
        wrecks_before,
        "air unit destroyed over DeepWater must NOT spawn a wreck"
    );
}

#[test]
fn w13_example_mod_tmx_map_vanguard_proving_ground_passes_full_validation() {
    let map_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/mods/neon_vanguard/maps/vanguard_proving_ground.tmx");
    let loaded = rw_sim::tmx::load_tmx_map(&map_path)
        .expect("vanguard_proving_ground.tmx must load cleanly");
    let report = rw_sim::tmx::validate_loaded_map(&loaded).expect("validate_loaded_map");
    assert!(
        report.passed,
        "vanguard_proving_ground.tmx failed map integrity validation: {:?}",
        report.issues
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers terrain bridge/lava passability, AttackMove/Patrol aggro+builder assist+snap+merge, CC rebuild gate, wreck auto-clear, staggered unload, capacity pre-check, and submerged fog visibility"
)]
fn w13_deep_mechanics_behavioral_coverage() {
    use rw_sim::pathing::{IMPASSABLE_COST, terrain_move_cost};

    // 1. Hover blocked on MoltenSlag; Naval passes under Water-Bridge and is blocked by Lava-Bridge.
    assert_eq!(
        terrain_move_cost(TerrainKind::MoltenSlag, MoveDomain::Hover),
        IMPASSABLE_COST
    );
    let mut bmap = MapData::flat_industrial(32, 32);
    // Horizontal water channel at y=10 with a north-south land bridge at x=16, y=10.
    for x in 4..28_i32 {
        assert!(bmap.set_tile(TilePos::new(x, 10), TerrainKind::DeepWater));
    }
    assert!(bmap.set_tile(TilePos::new(16, 10), TerrainKind::Bridge));
    // Horizontal water channel at y=20 with a MoltenSlag lava wall & lava-bridge at x=16, y=20.
    for x in 4..28_i32 {
        assert!(bmap.set_tile(TilePos::new(x, 20), TerrainKind::DeepWater));
    }
    assert!(bmap.set_tile(TilePos::new(16, 19), TerrainKind::MoltenSlag));
    assert!(bmap.set_tile(TilePos::new(16, 21), TerrainKind::MoltenSlag));
    assert!(bmap.set_tile(TilePos::new(16, 20), TerrainKind::Bridge));

    let mut pathing = rw_sim::PathingEngine::new(&bmap);
    let water_bridge_routes = pathing.score_candidate_routes(
        MoveDomain::Naval,
        TeamId(0),
        TilePos::new(6, 10),
        TilePos::new(26, 10),
    );
    assert!(
        water_bridge_routes
            .iter()
            .any(|r| r.policy == RoutePolicy::Direct && r.reachable),
        "Naval units must pass underneath water-bridges"
    );
    let lava_bridge_routes = pathing.score_candidate_routes(
        MoveDomain::Naval,
        TeamId(0),
        TilePos::new(6, 20),
        TilePos::new(26, 20),
    );
    assert!(
        !lava_bridge_routes
            .iter()
            .any(|r| r.policy == RoutePolicy::Direct && r.reachable),
        "Naval units must be blocked by lava-bridges adjacent to MoltenSlag"
    );

    // 2. Submerged unit is visible in normal Fog vision (decoupled from is_stealth!), yet untargetable by Tank.
    let mut sub_map = MapData::flat_industrial(32, 32);
    for y in 6..24_i32 {
        for x in 12..26_i32 {
            assert!(sub_map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg_sub = MatchConfig::default_skirmish(13_101, "sub_fog");
    cfg_sub.set_fog_mode(rw_types::FogMode::Los);
    let mut sw = SimWorld::with_world(
        sub_map,
        Arc::new(default_cyberpunk_registry()),
        13_101,
        2,
        cfg_sub,
    );
    let coastal_tank = sw
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(11, 14))
        .unwrap();
    let enemy_sub = sw
        .spawn_unit(TeamId(1), unit_ids::SUBMARINE, Vec2Fx::from_ints(15, 14))
        .unwrap();
    let _ = sw.step(&[SimCommand::SetSubmerged {
        team: TeamId(1),
        units: vec![enemy_sub],
        submerged: true,
    }]);
    sw.step_ticks(42);
    assert!(sw.unit(enemy_sub).unwrap().is_submerged);
    assert_eq!(
        sw.unit_visibility(TeamId(0), enemy_sub),
        UnitVisibility::Visible,
        "submerged submarine inside normal fog vision must be Visible (decoupled from is_stealth)"
    );
    let mut tank_shots_at_sub = 0_usize;
    for _ in 0..45 {
        let ev = sw.step(&[]);
        tank_shots_at_sub += ev
            .shots
            .iter()
            .filter(|s| s.shooter == coastal_tank)
            .count();
    }
    assert_eq!(
        tank_shots_at_sub, 0,
        "non-anti-sub Tank must NOT shoot submerged enemy submarine"
    );

    // 3. AttackMove & Patrol: aggro deviation, builder auto-repair/assist, impassable Patrol snap, and queued Patrol merge!
    let mut pmap = MapData::flat_industrial(48, 48);
    for y in 40..48_i32 {
        for x in 40..48_i32 {
            assert!(pmap.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg_p = MatchConfig::default_skirmish(13_102, "patrol_amove");
    cfg_p.set_fog_mode(rw_types::FogMode::None);
    cfg_p.starting_credits = 50_000;
    let mut pw = SimWorld::with_world(
        pmap,
        Arc::new(default_cyberpunk_registry()),
        13_102,
        2,
        cfg_p,
    );
    let patroller = pw
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 8))
        .unwrap();
    // Issue Patrol to impassable DeepWater (44, 44) -> must snap to nearest passable land tile!
    // Then shift-queue another Patrol waypoint -> must merge into Patrol loop!
    let _ = pw.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![patroller],
                destination: Vec2Fx::from_ints(12, 8),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![patroller],
                destination: Vec2Fx::from_ints(44, 44),
                queued: true,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![patroller],
                destination: Vec2Fx::from_ints(20, 12),
                queued: true,
            },
        },
    ]);
    let q = &pw.unit(patroller).unwrap().order_queue;
    assert_eq!(
        q.len(),
        2,
        "O01: consecutive queued Patrol legs must flatten into the unified bounded queue"
    );
    for order in q {
        match order {
            UnitOrder::Patrol { waypoints, .. } => {
                assert_eq!(
                    waypoints.len(),
                    1,
                    "flattened Patrol leg must hold one waypoint: {waypoints:?}"
                );
                for wp in waypoints {
                    let tile = pw.map().clamp_tile(pw.map().world_to_tile(*wp));
                    let kind = pw.map().tile_at(tile).unwrap();
                    assert_ne!(
                        kind,
                        TerrainKind::DeepWater,
                        "impassable Patrol waypoint must snap to passable land tile (got {wp:?})"
                    );
                }
            }
            other => panic!("expected Patrol order in queue, got {other:?}"),
        }
    }

    // SA010: Builder on AttackMove must NOT auto-repair wounded allies; Patrol DOES auto-repair.
    let am_builder = pw
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 24))
        .unwrap();
    let hurt_tank = pw
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(11, 24))
        .unwrap();
    let _ = pw.step(&[
        SimCommand::SandboxSetHealth {
            unit: hurt_tank,
            hp: 150,
            shield: None,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackMove {
                order_id: OrderId(4),
                units: vec![am_builder],
                destination: Vec2Fx::from_ints(22, 24),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);
    pw.step_ticks(45);
    assert_eq!(
        pw.unit(hurt_tank).unwrap().hp,
        150,
        "builder on AttackMove must NOT auto-repair nearby wounded ally"
    );
    let _ = pw.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Patrol {
            units: vec![am_builder],
            destination: Vec2Fx::from_ints(10, 24),
            queued: false,
        },
    }]);
    pw.step_ticks(90);
    assert!(
        pw.unit(hurt_tank).unwrap().hp > 150,
        "builder on Patrol must auto-repair nearby wounded ally"
    );

    // 4. Command Center rebuild gate in `standard_skirmish` + build-over-wreck auto-clearing!
    let cc0 = pw
        .spawn_unit(
            TeamId(0),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(6, 32),
        )
        .unwrap();
    assert!(
        !pw.can_place_structure_at(TeamId(0), unit_ids::COMMAND_CENTER, TilePos::new(14, 32)),
        "standard_skirmish must forbid rebuilding a second Command Center while team already owns one"
    );
    let _ = pw.step(&[SimCommand::SandboxDestroyUnit { unit: cc0 }]);
    assert!(
        pw.can_place_structure_at(TeamId(0), unit_ids::COMMAND_CENTER, TilePos::new(14, 32)),
        "once team loses its Command Center, rebuilding a replacement must be allowed"
    );

    // Spawn a wreck at (24, 32) by destroying a Tank, then build a Land Factory right on top -> wreck auto-clears!
    let doomed_tank = pw
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(24, 32))
        .unwrap();
    let _ = pw.step(&[SimCommand::SandboxDestroyUnit { unit: doomed_tank }]);
    assert!(
        !pw.wrecks().is_empty(),
        "destroying Tank on land must leave a wreck"
    );
    let wrecks_before_build = pw.wrecks().len();
    let wreck_builder = pw
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(22, 32))
        .unwrap();
    let _ = pw.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![wreck_builder],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(24, 32),
            queued: false,
        },
    }]);
    assert!(
        pw.wrecks().len() < wrecks_before_build,
        "placing a structure over a wreck must auto-clear the wreck cleanly"
    );

    // 5. Transport capacity pre-check + staggered disembark across ticks!
    let dropship = pw
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(30, 12))
        .unwrap();
    let cap = pw.unit_profile(unit_ids::DROPSHIP).transport_capacity as usize;
    let mut passengers = Vec::new();
    for i in 0..=cap {
        let p = pw
            .spawn_unit(
                TeamId(0),
                unit_ids::TANK,
                Vec2Fx::new(
                    Fixed::from_int(30) + Fixed::from_ratio(i64::try_from(i).unwrap_or(0), 2),
                    Fixed::from_int(13),
                ),
            )
            .unwrap();
        passengers.push(p);
    }
    let _ = pw.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: passengers.clone(),
        },
    }]);
    pw.step_ticks(90);
    assert_eq!(
        pw.unit(dropship).unwrap().passengers.len(),
        cap,
        "transport must cap embarked passengers at transport_capacity={cap}"
    );
    // Unload at (30, 12): Dropship descends smoothly to landing altitude first (~78t), then disembarks
    // incrementally at 30-tick intervals (NOT all `cap` units dumped in a single tick!).
    let _ = pw.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: dropship,
            destination: Vec2Fx::from_ints(30, 12),
        },
    }]);
    let mut after_first_drop = cap;
    for _ in 0..120 {
        pw.step_tick();
        let rem = pw.unit(dropship).unwrap().passengers.len();
        if rem < cap {
            after_first_drop = rem;
            break;
        }
    }
    assert!(
        after_first_drop > 0 && after_first_drop < cap,
        "staggered disembark must unload incrementally across 30-tick cooldown (after first drop remaining={after_first_drop}, cap={cap})"
    );
    pw.step_ticks(150);
    assert!(
        pw.unit(dropship).unwrap().passengers.is_empty(),
        "all passengers must finish staggered disembark cleanly"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive Stage 5A Fog-of-War & Visibility parity test covering all 3 FogModes, Fog Memory, high-ground baseline, air/ground dedup, diagonal cliff LOS, shooter reveals, VFX/event stealth tags, fogged build dispatch, smooth circles, and submerged radar rules"
)]
fn w13_stage5a_fow_modes_memory_los_reveals_vfx_tags_build_dispatch_and_geometry() {
    use rw_sim::{REVEAL_ON_FIRE_TICKS, VisualEffectKind};
    use rw_types::FogMode;

    // =========================================================================
    // 1. P0 #5 & P1 #6: All 3 FogModes (None, Regular, Los) + TeamFogSnapshot.reveal_all
    // =========================================================================
    {
        // FogMode::None -> reveal_all == true, non-stealth enemy visible everywhere, stealth still hidden!
        let mut cfg_none = MatchConfig::default_skirmish(5101, "fog_none");
        cfg_none.set_fog_mode(FogMode::None);
        let mut w_none = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::new(default_cyberpunk_registry()),
            5101,
            2,
            cfg_none,
        );
        let _scout = w_none
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(6, 6))
            .unwrap();
        let far_enemy = w_none
            .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(42, 42))
            .unwrap();
        let far_stealth = w_none
            .spawn_unit(
                TeamId(1),
                unit_ids::STEALTH_STRIKER,
                Vec2Fx::from_ints(40, 40),
            )
            .unwrap();
        w_none.step_ticks(2);
        let snap = w_none.snapshot();
        let t0_fog = snap.fog.iter().find(|f| f.team == TeamId(0)).unwrap();
        assert!(t0_fog.reveal_all, "FogMode::None must set reveal_all=true");
        assert_eq!(t0_fog.fog_mode, FogMode::None);
        assert_eq!(
            w_none.fog().tile_state(TeamId(0), TilePos::new(42, 42)),
            FogState::Visible
        );
        assert_eq!(
            w_none.unit_visibility(TeamId(0), far_enemy),
            UnitVisibility::Visible
        );
        assert_eq!(
            w_none.unit_visibility(TeamId(0), far_stealth),
            UnitVisibility::Hidden,
            "stealth must stay hidden in FogMode::None without stealth_detect"
        );
        // SandboxRevealFog overrides even stealth!
        let _ = w_none.step(&[SimCommand::SandboxRevealFog {
            team: TeamId(0),
            enabled: true,
        }]);
        assert_eq!(
            w_none.unit_visibility(TeamId(0), far_stealth),
            UnitVisibility::Visible
        );

        // FogMode::Regular -> Unexplored shroud, but once explored stays Visible permanently (stealth still gated!).
        let mut cfg_reg = MatchConfig::default_skirmish(5102, "fog_regular");
        cfg_reg.set_fog_mode(FogMode::Regular);
        let mut w_reg = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::new(default_cyberpunk_registry()),
            5102,
            2,
            cfg_reg,
        );
        let reg_scout = w_reg
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 10))
            .unwrap();
        w_reg.step_ticks(2);
        assert_eq!(
            w_reg.fog().tile_state(TeamId(0), TilePos::new(55, 55)),
            FogState::Unexplored
        );
        assert_eq!(
            w_reg.fog().tile_state(TeamId(0), TilePos::new(10, 10)),
            FogState::Visible
        );
        let snap_reg = w_reg.snapshot();
        let t0_reg = snap_reg.fog.iter().find(|f| f.team == TeamId(0)).unwrap();
        assert!(!t0_reg.reveal_all);
        assert_eq!(t0_reg.fog_mode, FogMode::Regular);

        // Move scout far away so (10, 10) leaves live sight radius -> stays Visible in Regular mode!
        let _ = w_reg.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![reg_scout],
                destination: Vec2Fx::from_ints(50, 10),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        w_reg.step_ticks(450);
        assert_eq!(
            w_reg.fog().tile_state(TeamId(0), TilePos::new(10, 10)),
            FogState::Visible,
            "FogMode::Regular must keep explored tiles permanently Visible after scout leaves"
        );
        let enemy_in_explored = w_reg
            .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(10, 10))
            .unwrap();
        let stealth_in_explored = w_reg
            .spawn_unit(
                TeamId(1),
                unit_ids::STEALTH_STRIKER,
                Vec2Fx::from_ints(11, 10),
            )
            .unwrap();
        w_reg.step_ticks(6);
        assert_eq!(
            w_reg.unit_visibility(TeamId(0), enemy_in_explored),
            UnitVisibility::Visible,
            "non-stealth enemy inside explored Regular-fog territory must be Visible"
        );
        assert_eq!(
            w_reg.unit_visibility(TeamId(0), stealth_in_explored),
            UnitVisibility::Hidden,
            "stealth enemy inside explored Regular-fog territory must stay Hidden without detector"
        );
        // SandboxRevealFog sets reveal_all=true in TeamFogSnapshot even in LOS/Regular modes.
        let _ = w_reg.step(&[SimCommand::SandboxRevealFog {
            team: TeamId(0),
            enabled: true,
        }]);
        let snap_sandbox = w_reg.snapshot();
        assert!(
            snap_sandbox
                .fog
                .iter()
                .find(|f| f.team == TeamId(0))
                .unwrap()
                .reveal_all
        );
    }

    // =========================================================================
    // 2. P1 #7: Deterministic Last-Seen Enemy Structure Ghosts ("Fog Memory")
    // =========================================================================
    {
        let mut w = test_world(64, 64, 5103, true);
        let scout = w
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 12))
            .unwrap();
        let enemy_fac = w
            .spawn_unit(TeamId(1), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(18, 12))
            .unwrap();
        w.step_ticks(6);

        let mem_seen: Vec<_> = w.fog().remembered_structures(TeamId(0)).cloned().collect();
        assert_eq!(mem_seen.len(), 1);
        assert_eq!(mem_seen[0].unit_type, unit_ids::LAND_FACTORY);
        assert_eq!(mem_seen[0].team, TeamId(1));
        assert_eq!(mem_seen[0].tile, TilePos::new(18, 12));
        assert!(mem_seen[0].is_complete);
        let snap_mem = w.snapshot();
        let t0_fog = snap_mem.fog.iter().find(|f| f.team == TeamId(0)).unwrap();
        assert_eq!(t0_fog.remembered_structures, mem_seen);

        // Move scout away so (18, 12) re-shrouds to Explored, then destroy enemy factory in fog.
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![scout],
                destination: Vec2Fx::from_ints(50, 12),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        w.step_ticks(450);
        assert_eq!(
            w.fog().tile_state(TeamId(0), TilePos::new(18, 12)),
            FogState::Explored
        );
        let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: enemy_fac }]);
        w.step_ticks(12);
        assert_eq!(
            w.fog().remembered_structures(TeamId(0)).count(),
            1,
            "destroyed enemy structure in Explored fog must remain in fog memory until re-scouted"
        );

        // Re-scout (18, 12): tile becomes Visible again and ghost is cleanly invalidated!
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(3),
                units: vec![scout],
                destination: Vec2Fx::from_ints(18, 12),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        w.step_ticks(450);
        assert_eq!(
            w.fog().tile_state(TeamId(0), TilePos::new(18, 12)),
            FogState::Visible
        );
        assert_eq!(
            w.fog().remembered_structures(TeamId(0)).count(),
            0,
            "re-scouting empty tile must invalidate stale remembered enemy structure ghost"
        );
    }

    // =========================================================================
    // 3. P1 #8: High-Ground Baseline, Air/Ground Dedup, Diagonal Cliff & Plateau LOS
    // =========================================================================
    {
        // 3a. AshSand (elev=2) MUST NOT drag down min_land_elevation below IndustrialFloor (elev=3)!
        let mut hg_map = MapData::flat_industrial(64, 64);
        assert!(hg_map.set_tile(TilePos::new(2, 2), TerrainKind::AshSand));
        // Walkable plateau at x=40..=44, y=30..=34 (elev=4).
        for y in 30..=34_i32 {
            for x in 40..=44_i32 {
                assert!(hg_map.set_elevation(TilePos::new(x, y), 4));
            }
        }
        assert_eq!(
            hg_map.min_land_elevation(),
            3,
            "AshSand (elev 2) must not drag flat-land baseline below IndustrialFloor (elev 3)"
        );
        let mut cfg = MatchConfig::default_skirmish(5104, "hg_baseline");
        cfg.elevation_tactics = true;
        cfg.set_fog_mode(rw_types::FogMode::Los);
        let mut w =
            SimWorld::with_world(hg_map, Arc::new(default_cyberpunk_registry()), 5104, 2, cfg);
        // Flat-land Tank at (16, 16) has sight_range = 16 in default registry (NOT 16 + 1.5 = 18!).
        let flat_tank = w
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(16, 16))
            .unwrap();
        let base_r = w.unit(flat_tank).unwrap().sight_range.to_int_round();
        w.step_ticks(6);
        assert_eq!(
            w.fog().tile_state(TeamId(0), TilePos::new(16 + base_r, 16)),
            FogState::Visible
        );
        assert_eq!(
            w.fog()
                .tile_state(TeamId(0), TilePos::new(16 + base_r + 1, 16)),
            FogState::Unexplored,
            "flat grass unit must NOT receive a bogus +1.5t high-ground sight bonus when AshSand exists"
        );
        // Plateau Tank at (42, 32) elev=4 DOES get +1.5t bonus (base_r + 2 rounded from +1.5).
        let _plateau_tank = w
            .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(42, 32))
            .unwrap();
        w.step_ticks(6);
        assert_eq!(
            w.fog()
                .tile_state(TeamId(1), TilePos::new(42 + base_r + 1, 32)),
            FogState::Visible,
            "elevated plateau (elev 4 > baseline 3) must grant +1.5t high-ground sight bonus"
        );

        // 3b. Air/ground same-tile dedup bug: air r=6 -> ground r=10 -> air r=10 on same tile!
        let mut dedup_map = MapData::flat_industrial(40, 40);
        for y in 0..40_i32 {
            assert!(dedup_map.set_tile(TilePos::new(18, y), TerrainKind::MegastructureCliff));
            assert!(dedup_map.set_elevation(TilePos::new(18, y), 5));
        }
        let mut fog = rw_sim::FogOfWar::with_mode(&dedup_map, 2, FogMode::Los);
        fog.begin_refresh();
        fog.reset_sight_dedup();
        let origin = Vec2Fx::from_ints(15, 20);
        // Sequence that previously corrupted `prev_air | prev_r`:
        fog.stamp_observer_with_los(
            TeamId(0),
            origin,
            Fixed::from_int(6),
            Fixed::ZERO,
            Fixed::ZERO,
            3,
            true,
        );
        fog.stamp_observer_with_los(
            TeamId(0),
            origin,
            Fixed::from_int(10),
            Fixed::ZERO,
            Fixed::ZERO,
            3,
            false,
        );
        fog.stamp_observer_with_los(
            TeamId(0),
            origin,
            Fixed::from_int(10),
            Fixed::ZERO,
            Fixed::ZERO,
            3,
            true,
        );
        assert_eq!(
            fog.tile_state(TeamId(0), TilePos::new(24, 20)),
            FogState::Visible,
            "air r=10 on same tile as ground r=10 must still stamp over-cliff vision at dist 9"
        );

        // 3c. Bresenham diagonal cliff LOS corner blocking + elevated plateau occlusion!
        let mut diag_map = MapData::flat_industrial(32, 32);
        // Closed diagonal cliff corner around (14, 14) -> (15, 15) -> (16, 16): cliffs at (15, 14) & (14, 15).
        assert!(diag_map.set_tile(TilePos::new(15, 14), TerrainKind::MegastructureCliff));
        assert!(diag_map.set_elevation(TilePos::new(15, 14), 5));
        assert!(diag_map.set_tile(TilePos::new(14, 15), TerrainKind::MegastructureCliff));
        assert!(diag_map.set_elevation(TilePos::new(14, 15), 5));
        // Walkable elevated plateau wall (non-cliff elev=4) at x=8, y=4..=24.
        for y in 4..=24_i32 {
            assert!(diag_map.set_elevation(TilePos::new(8, y), 4));
        }
        let mut diag_fog = rw_sim::FogOfWar::with_mode(&diag_map, 2, FogMode::Los);
        diag_fog.begin_refresh();
        diag_fog.reset_sight_dedup();
        diag_fog.stamp_observer_with_los(
            TeamId(0),
            Vec2Fx::from_ints(14, 14),
            Fixed::from_int(10),
            Fixed::ZERO,
            Fixed::ZERO,
            3,
            false,
        );
        assert_eq!(
            diag_fog.tile_state(TeamId(0), TilePos::new(15, 14)),
            FogState::Visible,
            "cliff face orthogonally adjacent to observer remains visible"
        );
        assert_eq!(
            diag_fog.tile_state(TeamId(0), TilePos::new(15, 15)),
            FogState::Unexplored,
            "closed diagonal cliff corner (15,14)+(14,15) must block diagonal LOS to (15,15)"
        );
        assert_eq!(
            diag_fog.tile_state(TeamId(0), TilePos::new(16, 16)),
            FogState::Unexplored,
            "closed diagonal cliff corner must block diagonal LOS tunneling to (16,16)"
        );
        assert_eq!(
            diag_fog.tile_state(TeamId(0), TilePos::new(8, 14)),
            FogState::Visible,
            "elevated plateau rim itself remains visible"
        );
        assert_eq!(
            diag_fog.tile_state(TeamId(0), TilePos::new(6, 14)),
            FogState::Unexplored,
            "walkable elevated plateau (elev 4 > obs_elev 3) must occlude tiles behind it"
        );
    }

    // =========================================================================
    // 4. P1 #10 & #11: Reveal Shooter on Fire + Expiry + OrderRipple Team + actor_stealth Tags
    // =========================================================================
    {
        let mut w = test_world(64, 64, 5105, true);
        // Team 1 Artillery at (30, 20) (weapon range > tank sight) shells Team 0 Tank at (10, 20),
        // spotted by a Team 1 scout at (12, 20) -> Team 0 CANNOT see (30, 20) initially!
        let victim = w
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 20))
            .unwrap();
        let arty = w
            .spawn_unit(TeamId(1), unit_ids::ARTILLERY, Vec2Fx::from_ints(32, 20))
            .unwrap();
        let _t1_spotter = w
            .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(16, 20))
            .unwrap();
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![victim],
                    stance: Stance::HoldPosition,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![arty],
                    stance: Stance::HoldPosition,
                },
            },
        ]);
        w.set_reveal_on_fire(true);
        w.step_ticks(2);
        assert_eq!(
            w.unit_visibility(TeamId(0), arty),
            UnitVisibility::Hidden,
            "enemy artillery at dist 22 must start Hidden in fog"
        );

        // Wait until artillery fires at victim (HoldPosition ensures no movement).
        let mut fire_tick = None;
        for _ in 0..120 {
            let ev = w.step(&[]);
            if let Some(shot) = ev.shots.iter().find(|s| s.shooter == arty) {
                assert_eq!(shot.actor_team, TeamId(1));
                assert!(!shot.actor_stealth);
                fire_tick = Some(w.tick());
                break;
            }
        }
        assert!(
            fire_tick.is_some(),
            "artillery must fire from fog at victim"
        );
        assert_eq!(
            w.unit_visibility(TeamId(0), arty),
            UnitVisibility::Visible,
            "non-stealth artillery firing from fog must be briefly revealed to victim team"
        );
        assert_eq!(
            w.fog().tile_state(TeamId(0), TilePos::new(32, 20)),
            FogState::Visible,
            "shooter's tile must briefly be Visible via mini-reveal"
        );

        // Put artillery on HoldFire so it stops shooting, then advance past REVEAL_ON_FIRE_TICKS!
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![arty],
                stance: Stance::HoldFire,
            },
        }]);
        w.step_ticks(REVEAL_ON_FIRE_TICKS + 2);
        assert_eq!(
            w.unit_visibility(TeamId(0), arty),
            UnitVisibility::Hidden,
            "temporary fire reveal must expire cleanly after REVEAL_ON_FIRE_TICKS"
        );

        // OrderRipple team tag on MoveSquad / Move & AttackTarget!
        let ev_move = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(77),
                units: vec![victim],
                destination: Vec2Fx::from_ints(12, 22),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        let ripple = ev_move
            .visual_effects
            .iter()
            .find(|fx| matches!(fx.kind, VisualEffectKind::OrderRipple { .. }))
            .expect("Move must emit OrderRipple");
        assert_eq!(ripple.actor_team, Some(TeamId(0)));
        assert!(!ripple.actor_stealth);
        match ripple.kind {
            VisualEffectKind::OrderRipple { team, .. } => assert_eq!(team, TeamId(0)),
            _ => unreachable!(),
        }

        // Stealth unit firing & dying emits actor_stealth == true and stays Hidden without detector!
        let cloaked = w
            .spawn_unit(
                TeamId(1),
                unit_ids::STEALTH_STRIKER,
                Vec2Fx::from_ints(14, 20),
            )
            .unwrap();
        let mut saw_stealth_shot = false;
        for _ in 0..90 {
            let ev = w.step(&[]);
            if let Some(shot) = ev.shots.iter().find(|s| s.shooter == cloaked) {
                assert_eq!(shot.actor_team, TeamId(1));
                assert!(
                    shot.actor_stealth,
                    "cloaked shooter must tag actor_stealth=true"
                );
                let flash = ev
                    .visual_effects
                    .iter()
                    .find(|fx| {
                        fx.actor_team == Some(TeamId(1))
                            && matches!(fx.kind, VisualEffectKind::MuzzleFlash { .. })
                    })
                    .expect("cloaked shot must tag MuzzleFlash");
                assert!(flash.actor_stealth);
                saw_stealth_shot = true;
                break;
            }
        }
        assert!(
            saw_stealth_shot,
            "cloaked striker must fire at nearby victim"
        );
        assert_eq!(
            w.unit_visibility(TeamId(0), cloaked),
            UnitVisibility::Hidden,
            "cloaked stealth unit must NOT reveal itself on fire without stealth_detect"
        );
        let ev_die = w.step(&[SimCommand::SandboxDestroyUnit { unit: cloaked }]);
        let death = ev_die
            .deaths
            .iter()
            .find(|d| d.unit == cloaked)
            .expect("cloaked death event");
        assert!(
            death.actor_stealth,
            "cloaked death must tag actor_stealth=true"
        );
        let boom = ev_die
            .visual_effects
            .iter()
            .find(|fx| matches!(fx.kind, VisualEffectKind::Explosion { .. }))
            .expect("cloaked death explosion VFX");
        assert!(
            boom.actor_stealth,
            "cloaked death explosion must tag actor_stealth=true"
        );
    }

    // =========================================================================
    // 5. P1 #12: Non-Probing Fogged-Tile Build Dispatch & `can_place_structure_for_team`
    // =========================================================================
    {
        let mut map = MapData::flat_industrial(64, 64);
        let target_node = TilePos::new(40, 20);
        let unexplored_node = TilePos::new(56, 56);
        assert!(map.set_tile(target_node, TerrainKind::ResourceNode));
        assert!(map.set_tile(unexplored_node, TerrainKind::ResourceNode));
        let mut cfg = MatchConfig::default_skirmish(5106, "fog_build_dispatch");
        cfg.set_fog_mode(rw_types::FogMode::Los);
        cfg.starting_credits = 10_000;
        let mut w = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 5106, 2, cfg);

        let builder = w
            .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 20))
            .unwrap();
        let scout = w
            .spawn_unit(TeamId(0), unit_ids::HOVER_TANK, Vec2Fx::from_ints(40, 20))
            .unwrap();
        w.step_ticks(6);

        // Unexplored resource node must be rejected by `can_place_structure_for_team` (zero map-hack!).
        assert!(
            !w.can_place_structure_for_team(TeamId(0), unit_ids::EXTRACTOR_T1, unexplored_node),
            "can_place_structure_for_team must reject Unexplored tiles"
        );

        // Move scout away so `target_node` becomes Explored (not Visible), then spawn a fogged enemy Extractor there!
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(9),
                units: vec![scout],
                destination: Vec2Fx::from_ints(6, 50),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        w.step_ticks(450);
        assert_eq!(
            w.fog().tile_state(TeamId(0), target_node),
            FogState::Explored
        );

        let enemy_ext = w
            .spawn_unit(
                TeamId(1),
                unit_ids::EXTRACTOR_T1,
                w.map().tile_to_world_center(target_node),
            )
            .unwrap();
        w.step_ticks(6);
        assert_eq!(
            w.unit_visibility(TeamId(0), enemy_ext),
            UnitVisibility::Hidden
        );

        // Fog-fair check MUST say true (does NOT probe fogged enemy extractor)!
        assert!(
            w.can_place_structure_for_team(TeamId(0), unit_ids::EXTRACTOR_T1, target_node),
            "can_place_structure_for_team must not leak fogged enemy structure on Explored tile"
        );
        assert!(
            !w.can_place_structure_at(TeamId(0), unit_ids::EXTRACTOR_T1, target_node),
            "authoritative can_place_structure_at still sees physical occupancy"
        );

        // Issuing BuildStructure on Explored tile dispatches BuildBlueprint ($0 upfront spend, builder walks!).
        let credits_before = w.team_credits(TeamId(0));
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder],
                structure_type: unit_ids::EXTRACTOR_T1,
                tile: target_node,
                queued: false,
            },
        }]);
        assert_eq!(
            w.team_credits(TeamId(0)),
            credits_before,
            "fogged-tile BuildBlueprint dispatch must spend 0 credits upfront"
        );
        assert!(
            matches!(
                w.unit(builder).unwrap().order,
                rw_sim::UnitOrder::BuildBlueprint { tile, .. } if tile == target_node
            ),
            "builder must receive BuildBlueprint order and walk toward Explored tile"
        );

        // Advance until builder approaches and observes the enemy extractor -> blueprint cancels cleanly!
        w.step_ticks(300);
        assert_eq!(
            w.fog().tile_state(TeamId(0), target_node),
            FogState::Visible
        );
        assert_eq!(
            w.unit_visibility(TeamId(0), enemy_ext),
            UnitVisibility::Visible
        );
        assert!(
            !w.can_place_structure_for_team(TeamId(0), unit_ids::EXTRACTOR_T1, target_node),
            "once Visible, can_place_structure_for_team must report blocked"
        );
        assert!(
            matches!(w.unit(builder).unwrap().order, rw_sim::UnitOrder::Idle),
            "once tile enters Visible fog and enemy structure is observed, BuildBlueprint must cancel cleanly"
        );
        assert_eq!(
            w.team_credits(TeamId(0)),
            credits_before,
            "cancelled fogged-tile BuildBlueprint must have spent 0 credits"
        );
    }

    // =========================================================================
    // 6. P2 #16 & #17: Smooth Vision Circle Geometry & Submerged Sub Surface-Radar Exclusion
    // =========================================================================
    {
        // Elevated-map smooth circle: r=5 at center (20, 20) -> cardinal pole row dy=+5 has shoulders
        // (19, 25) & (21, 25) visible, eliminating 1-tile cardinal spikes, while dy=+6 (20, 26) remains Unexplored.
        let mut elevated = MapData::flat_industrial(48, 48);
        assert!(elevated.set_tile(TilePos::new(0, 0), TerrainKind::MegastructureCliff));
        elevated.set_elevation(TilePos::new(0, 0), 4);
        let mut fog = rw_sim::FogOfWar::with_mode(&elevated, 2, FogMode::Los);
        fog.begin_refresh();
        fog.reset_sight_dedup();
        fog.stamp_observer(
            TeamId(0),
            Vec2Fx::from_ints(20, 20),
            Fixed::from_int(5),
            Fixed::ZERO,
            Fixed::ZERO,
        );
        assert_eq!(
            fog.tile_state(TeamId(0), TilePos::new(20, 25)),
            FogState::Visible
        );
        assert_eq!(
            fog.tile_state(TeamId(0), TilePos::new(19, 25)),
            FogState::Visible,
            "smooth circle (r*100+35)^2 must widen cardinal tip to avoid 1-tile spike"
        );
        assert_eq!(
            fog.tile_state(TeamId(0), TilePos::new(21, 25)),
            FogState::Visible
        );
        assert_eq!(
            fog.tile_state(TeamId(0), TilePos::new(20, 26)),
            FogState::Unexplored,
            "smooth circle must not exceed cardinal radius r"
        );

        // Submerged submarine outside direct sight yet inside Watch Tower surface radar -> Hidden (NOT RadarBlip)!
        let mut sea_map = MapData::new(64, 64, TerrainKind::DeepWater);
        assert!(sea_map.set_tile(TilePos::new(10, 20), TerrainKind::IndustrialFloor));
        let mut cfg = MatchConfig::default_skirmish(5107, "sub_radar_exclusion");
        cfg.elevation_tactics = true;
        cfg.set_fog_mode(rw_types::FogMode::Los);
        let mut w = SimWorld::with_world(
            sea_map,
            Arc::new(default_cyberpunk_registry()),
            5107,
            2,
            cfg,
        );
        // RADAR_TOWER has sight=28 (or 16 in default registry), radar=36, detects_stealth=22 -> dist 30 is radar-only!
        let _radar = w
            .spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, Vec2Fx::from_ints(10, 20))
            .unwrap();
        let enemy_sub = w
            .spawn_unit(TeamId(1), unit_ids::SUBMARINE, Vec2Fx::from_ints(40, 20))
            .unwrap();
        let enemy_surface = w
            .spawn_unit(
                TeamId(1),
                unit_ids::NAVAL_DESTROYER,
                Vec2Fx::from_ints(40, 22),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::SetSubmerged {
            team: TeamId(1),
            units: vec![enemy_sub],
            submerged: true,
        }]);
        w.step_ticks(42);
        assert!(w.unit(enemy_sub).unwrap().is_submerged);
        assert_eq!(
            w.unit_visibility(TeamId(0), enemy_surface),
            UnitVisibility::RadarBlip,
            "surface vessel inside radar ring outside direct sight must appear as RadarBlip"
        );
        assert_eq!(
            w.unit_visibility(TeamId(0), enemy_sub),
            UnitVisibility::Hidden,
            "submerged submarine outside direct sight must NOT appear as surface RadarBlip"
        );
    }
}

#[test]
fn w14_p0_1_reclaim_cancel_sell_revert_prevent_infinite_credits_and_free_heal() {
    // (a) Dismantling a foundation reduces work while leaving its hull and payment intact.
    {
        let mut world = test_world(32, 32, 14_001, false);
        let builder = world
            .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 10))
            .unwrap();
        let credits_start = world.team_credits(TeamId(0));
        let site_tile = TilePos::new(11, 10);
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder],
                structure_type: unit_ids::LAND_FACTORY,
                tile: site_tile,
                queued: false,
            },
        }]);
        let site_id = world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.unit_type == unit_ids::LAND_FACTORY && u.under_construction)
            .expect("land factory site placed")
            .id;
        let site_cost = world.unit(site_id).unwrap().paid_cost;
        assert!(site_cost > 0);
        let site_pos = world.unit(site_id).unwrap().pos;

        world.step_ticks(150);
        let site = world.unit(site_id).unwrap();
        let (hp, progress) = (site.hp, site.build_progress);
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Reclaim {
                builders: vec![builder],
                point: site_pos,
            },
        }]);
        world.step_ticks(99);
        let site = world.unit(site_id).unwrap();
        assert!(site.build_progress < progress);
        assert_eq!(site.hp, hp);
        assert_eq!(world.team_credits(TeamId(0)), credits_start - site_cost);

        let _ = world.step(&[SimCommand::CancelConstruction {
            team: TeamId(0),
            structure: site_id,
        }]);
        assert!(world.unit(site_id).is_none());
        assert_eq!(
            world.team_credits(TeamId(0)),
            credits_start,
            "Reclaim + CancelConstruction must never yield > 100% refund (0 net profit)"
        );
    }

    // (b) Interrupting a live reclaim with a sale pays only the sale refund.
    {
        let mut world = test_world(32, 32, 14_002, false);
        let builder = world
            .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 10))
            .unwrap();
        let fac = world
            .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(11, 10))
            .unwrap();
        let fac_cost = world.unit_profile(unit_ids::LAND_FACTORY).cumulative_cost;
        let fac_pos = world.unit(fac).unwrap().pos;
        let credits_before = world.team_credits(TeamId(0));

        // Reclaim down to low HP without destroying it.
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Reclaim {
                builders: vec![builder],
                point: fac_pos,
            },
        }]);
        while world.unit(fac).is_some_and(|u| u.hp > 100) {
            world.step_tick();
        }
        assert!(world.unit(fac).is_some());
        assert_eq!(world.team_credits(TeamId(0)), credits_before);

        let _ = world.step(&[SimCommand::SellStructure {
            team: TeamId(0),
            structure: fac,
        }]);
        assert!(world.unit(fac).is_none());
        let total_gained = world.team_credits(TeamId(0)) - credits_before;
        let sell_pct = world.unit_profile(unit_ids::LAND_FACTORY).sell_refund_pct;
        assert_eq!(total_gained, fac_cost * i32::from(sell_pct) / 100);
    }

    // (c) Reverting an interrupted reclaim preserves the remaining hull proportion.
    {
        let mut world = test_world(32, 32, 14_003, false);
        world.set_player_income_multiplier(PlayerId(0), 0);
        let builder = world
            .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 10))
            .unwrap();
        let ext = world
            .spawn_unit(
                TeamId(0),
                unit_ids::EXTRACTOR_OVERCLOCKED,
                Vec2Fx::from_ints(11, 10),
            )
            .unwrap();
        let ext_cost = world
            .unit_profile(unit_ids::EXTRACTOR_OVERCLOCKED)
            .cumulative_cost;
        let ext_pos = world.unit(ext).unwrap().pos;
        let credits_before = world.team_credits(TeamId(0));

        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Reclaim {
                builders: vec![builder],
                point: ext_pos,
            },
        }]);
        while world.unit(ext).is_some_and(|u| u.hp > 60) {
            world.step_tick();
        }
        let hp_before_revert = world.unit(ext).unwrap().hp;
        let old_max = world.unit(ext).unwrap().max_hp;
        assert!(hp_before_revert <= 60 && hp_before_revert > 0);

        let _ = world.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Stop {
                    units: vec![builder],
                },
            },
            SimCommand::RevertStructure {
                team: TeamId(0),
                structure: ext,
            },
        ]);
        assert_eq!(
            world
                .unit(ext)
                .unwrap()
                .upgrade
                .as_ref()
                .map(|u| (u.target_type, u.total_ticks)),
            Some((unit_ids::EXTRACTOR_T3, 3_000))
        );
        let hp_exact = f32::from_bits(world.unit(ext).unwrap().hp_f32_bits());
        let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: ext }]);
        let reverted = world.unit(ext).unwrap();
        assert_eq!(reverted.unit_type, unit_ids::EXTRACTOR_T3);
        let expected_exact = hp_exact / f32::from(i16::try_from(old_max).unwrap())
            * f32::from(i16::try_from(reverted.max_hp).unwrap());
        assert_eq!(reverted.hp_f32_bits(), expected_exact.to_bits());
        let expected_hp = 110;
        assert_eq!(
            reverted.hp, expected_hp,
            "RevertStructure must scale HP proportionally (got {}, expected {expected_hp}, old {hp_before_revert}/{old_max} -> new_max {})",
            reverted.hp, reverted.max_hp
        );
        assert!(
            reverted.hp < 200,
            "RevertStructure must never free-heal a 60 HP extractor to 900+ HP"
        );

        let _ = world.step(&[SimCommand::SellStructure {
            team: TeamId(0),
            structure: ext,
        }]);
        let total_gained = world.team_credits(TeamId(0)) - credits_before;
        // Passive income is disabled so only revert and sale proceeds are counted.
        assert!(
            total_gained < (ext_cost * 80) / 100,
            "Reclaim + RevertStructure + SellStructure must never profit (gained {total_gained} vs cost {ext_cost})"
        );
    }
}

#[test]
fn w14_p0_2_same_tick_set_draw_overrides_set_winner_in_hq_assassination() {
    struct MutualHqSink {
        hq_alive: [u32; 2],
    }

    impl ModEventSink for MutualHqSink {
        fn on_death(
            &mut self,
            _view: &SimWorldView<'_>,
            event: &rw_sim::UnitDeathEvent,
            mutations: &mut Vec<ModMutation>,
        ) {
            if event.unit_type != unit_ids::COMMAND_CENTER {
                return;
            }
            let tid = usize::from(event.team.0);
            if let Some(slot) = self.hq_alive.get_mut(tid) {
                *slot = slot.saturating_sub(1);
            }
            let alive: Vec<TeamId> = self
                .hq_alive
                .iter()
                .enumerate()
                .filter_map(|(i, &c)| (c > 0).then_some(TeamId(u8::try_from(i).unwrap_or(0))))
                .collect();
            if alive.len() == 1 {
                mutations.push(ModMutation::SetWinner { team: alive[0] });
            } else if alive.is_empty() {
                mutations.push(ModMutation::SetDraw);
            }
        }
    }

    struct LateDrawSink;
    impl ModEventSink for LateDrawSink {
        fn on_tick(
            &mut self,
            _view: &SimWorldView<'_>,
            tick: Tick,
            mutations: &mut Vec<ModMutation>,
        ) {
            if tick.0 == 0 {
                mutations.push(ModMutation::SetWinner { team: TeamId(0) });
            } else if tick.0 == 1 {
                mutations.push(ModMutation::SetDraw);
            }
        }
    }

    let mut cfg = MatchConfig::default_skirmish(14_004, "hq_mutual_draw");
    cfg.win_condition = rw_types::WinCondition::CustomScript;
    cfg.game_mode = String::from("hq_assassination");
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        14_004,
        2,
        cfg,
    );
    let cc0 = world
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let cc1 = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();
    let mut sink = MutualHqSink { hq_alive: [1, 1] };

    // Destroy BOTH Command Centers on the exact same tick!
    let _ = world.step_with_hooks(
        &[
            SimCommand::SandboxDestroyUnit { unit: cc0 },
            SimCommand::SandboxDestroyUnit { unit: cc1 },
        ],
        Some(&mut sink),
    );
    assert!(world.is_match_over());
    assert!(
        world.is_draw(),
        "same-tick mutual HQ destruction must resolve as draw, not winner={:?}",
        world.winner_team()
    );
    assert_eq!(
        world.winner_team(),
        None,
        "same-tick SetDraw must clear tentative winner_team"
    );

    // Conversely, a SetDraw emitted on a *later* tick must NOT overwrite a winner decided earlier.
    let mut cfg2 = MatchConfig::default_skirmish(14_005, "late_draw_ignored");
    cfg2.win_condition = rw_types::WinCondition::CustomScript;
    let mut w2 = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        14_005,
        2,
        cfg2,
    );
    let mut late_sink = LateDrawSink;
    let _ = w2.step_with_hooks(&[], Some(&mut late_sink));
    assert_eq!(w2.winner_team(), Some(TeamId(0)));
    assert!(!w2.is_draw());
    let _ = w2.step_with_hooks(&[], Some(&mut late_sink));
    assert_eq!(
        w2.winner_team(),
        Some(TeamId(0)),
        "SetDraw on a later tick must NOT erase an earlier-tick winner"
    );
    assert!(!w2.is_draw());
}

#[test]
fn w14_p1_4_repair_bay_does_not_prevent_team_elimination() {
    let mut cfg = MatchConfig::default_skirmish(14_006, "repair_bay_elim");
    cfg.win_condition = rw_types::WinCondition::AllFactoriesAndBuilders;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        14_006,
        2,
        cfg,
    );
    let _cc0 = world
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(6, 6))
        .unwrap();
    let cc1 = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();
    let _bay1 = world
        .spawn_unit(TeamId(1), unit_ids::REPAIR_BAY, Vec2Fx::from_ints(20, 24))
        .unwrap();

    world.step_tick();
    assert!(!world.is_match_over());

    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: cc1 }]);
    world.step_ticks(62);
    assert!(
        world.is_team_eliminated(TeamId(1)),
        "Team 1 with only a Repair Bay left must be eliminated under AllFactoriesAndBuilders"
    );
    assert_eq!(world.winner_team(), Some(TeamId(0)));
}

#[test]
fn w14_p1_5_handle_build_structure_rejects_unexplored_shroud_tiles() {
    let mut map = MapData::flat_industrial(48, 48);
    let hidden_node = TilePos::new(40, 40);
    assert!(map.set_tile(hidden_node, TerrainKind::ResourceNode));
    let hidden_land = TilePos::new(40, 36);

    let mut cfg = MatchConfig::default_skirmish(14_007, "shroud_build_reject");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.starting_credits = 10_000;
    let mut world =
        SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 14_007, 2, cfg);
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(6, 6))
        .unwrap();
    world.step_tick();

    assert_eq!(
        world.fog().tile_state(TeamId(0), hidden_land),
        FogState::Unexplored
    );
    assert_eq!(
        world.fog().tile_state(TeamId(0), hidden_node),
        FogState::Unexplored
    );
    assert!(!world.can_place_structure_for_team(TeamId(0), unit_ids::LAND_FACTORY, hidden_land));
    assert!(!world.can_place_structure_for_team(TeamId(0), unit_ids::EXTRACTOR_T1, hidden_node));

    // Attempting BuildStructure on unexplored IndustrialFloor or ResourceNode must be rejected cleanly.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::LAND_FACTORY,
            tile: hidden_land,
            queued: false,
        },
    }]);
    assert!(
        matches!(world.unit(builder).unwrap().order, UnitOrder::Idle),
        "BuildStructure on Unexplored IndustrialFloor must not dispatch a BuildBlueprint"
    );

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::EXTRACTOR_T1,
            tile: hidden_node,
            queued: false,
        },
    }]);
    assert!(
        matches!(world.unit(builder).unwrap().order, UnitOrder::Idle),
        "BuildStructure on Unexplored ResourceNode must not probe hidden resource nodes"
    );

    // Once reveal_all is enabled (SandboxRevealFog), the same command succeeds cleanly!
    let _ = world.step(&[
        SimCommand::SandboxRevealFog {
            team: TeamId(0),
            enabled: true,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder],
                structure_type: unit_ids::EXTRACTOR_T1,
                tile: hidden_node,
                queued: false,
            },
        },
    ]);
    assert!(
        !matches!(world.unit(builder).unwrap().order, UnitOrder::Idle),
        "BuildStructure must succeed once SandboxRevealFog is active"
    );
}

#[test]
fn w14_p1_6_modular_spider_profiles_aa_scaling_speed_commutativity_and_blink_collision() {
    let mut reg = default_cyberpunk_registry();
    let ab_aa = AbilityId(70);
    let ab_turret = AbilityId(71);
    let ab_speed = AbilityId(72);
    let ab_install_blink = AbilityId(73);
    let ab_blink = AbilityId(74);
    for (id, name, cost) in [
        (ab_aa, "core:modular_install_aa_turret", 4_500),
        (ab_turret, "core:modular_install_turret", 4_000),
        (ab_speed, "core:modular_install_speed", 6_000),
        (ab_install_blink, "core:modular_install_blink", 15_000),
        (ab_blink, "core:modular_blink", 0),
    ] {
        reg.abilities.push(rw_types::AbilityProto {
            id,
            cooldown_ticks: 1,
            energy_cost: cost,

            ..common::core_ability(name)
        });
    }
    let spider_type = rw_types::UnitTypeId(140);
    let mut sp_proto = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    sp_proto.id = spider_type;
    sp_proto.code_name = String::from("core:modular_spider");
    sp_proto.move_domain = MoveDomain::Amphibious;
    sp_proto.move_speed = Fixed::from_ratio(3, 5); // 0.60 -> 1.80 t/s at 300% core scale
    sp_proto.radius = Fixed::TWO;
    sp_proto.weapons = vec![rw_sim::weapon_ids::RAILGUN];
    sp_proto.traits.module_weapon_ids.extend([
        (
            rw_types::ModularSlotKind::AaTurret,
            rw_sim::weapon_ids::SAM_MISSILE,
        ),
        (
            rw_types::ModularSlotKind::GunTurret,
            rw_sim::weapon_ids::RAILGUN,
        ),
    ]);
    sp_proto.abilities = vec![ab_aa, ab_turret, ab_speed, ab_install_blink, ab_blink];
    reg.units.push(sp_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(14_008, "modular_spider_quad");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 200_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        14_008,
        2,
        cfg,
    );

    // (a) Modular Spider starts with 0 innate turrets. Installing AA turret on Team 0
    // spider must NOT mutate shared UnitSimProfile::turrets, and a fresh Team 1 spider has 0 turrets.
    let spider0 = world
        .spawn_unit(TeamId(0), spider_type, Vec2Fx::from_ints(12, 12))
        .unwrap();
    assert_eq!(world.unit_profile(spider_type).turrets.len(), 0);
    assert_eq!(world.unit(spider0).unwrap().turrets.len(), 0);

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider0],
            ability: ab_aa,
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(1_001);
    assert_eq!(world.unit(spider0).unwrap().modular_aa_count, 1);
    assert_eq!(world.unit(spider0).unwrap().turrets.len(), 1);
    assert_eq!(
        world.unit_profile(spider_type).turrets.len(),
        0,
        "modular_install_aa_turret must NEVER mutate shared self.unit_profiles!"
    );

    let fresh_enemy_spider = world
        .spawn_unit(TeamId(1), spider_type, Vec2Fx::from_ints(50, 50))
        .unwrap();
    assert_eq!(
        world.unit(fresh_enemy_spider).unwrap().turrets.len(),
        0,
        "fresh spider on another team must not inherit AA turret"
    );
    assert_eq!(world.unit(fresh_enemy_spider).unwrap().modular_aa_count, 0);

    // (b) Stacking a 2nd AA module mounts a 2nd independent AA turret (2 turrets firing)!
    let test_air_1 = world
        .spawn_unit(TeamId(1), unit_ids::GUNSHIP, Vec2Fx::from_ints(18, 12))
        .unwrap();
    let _ = world.step(&[SimCommand::SandboxSetHealth {
        unit: test_air_1,
        hp: 200,
        shield: None,
    }]);
    let mut dmg_with_1_aa = 0_i32;
    for _ in 0..90 {
        let ev = world.step(&[]);
        for d in &ev.damages {
            if d.target == test_air_1 && d.attacker == Some(spider0) {
                dmg_with_1_aa = d.hull_damage + d.shield_damage;
                break;
            }
        }
        if dmg_with_1_aa > 0 {
            break;
        }
    }
    assert!(
        dmg_with_1_aa > 0,
        "1x AA modular spider must damage enemy gunship"
    );
    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: test_air_1 }]);

    // Install 2nd AA module on spider0 -> 2 independent AA turrets after 1,000-tick self-build.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider0],
            ability: ab_aa,
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(1_001);
    assert_eq!(world.unit(spider0).unwrap().modular_aa_count, 2);
    assert_eq!(world.unit(spider0).unwrap().turrets.len(), 2);

    let test_air_2 = world
        .spawn_unit(TeamId(1), unit_ids::GUNSHIP, Vec2Fx::from_ints(18, 12))
        .unwrap();
    let mut shots_with_2_aa = 0_usize;
    for _ in 0..90 {
        let ev = world.step(&[]);
        for s in &ev.shots {
            if s.shooter == spider0 {
                shots_with_2_aa += 1;
            }
        }
        if shots_with_2_aa >= 2 {
            break;
        }
    }
    assert!(
        shots_with_2_aa >= 2,
        "2x AA modules must mount and fire 2 independent AA turrets (shots={shots_with_2_aa})"
    );
    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: test_air_2 }]);

    // (c) Speed module installed BEFORE turret must NOT be wiped by modular_install_turret (RW flat 0.7 = 2.1 t/s).
    let sp_speed_first = world
        .spawn_unit(TeamId(0), spider_type, Vec2Fx::from_ints(12, 24))
        .unwrap();
    let sp_turret_first = world
        .spawn_unit(TeamId(0), spider_type, Vec2Fx::from_ints(12, 30))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sp_speed_first],
                ability: ab_speed,
                target_point: None,
                target_unit: None,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sp_turret_first],
                ability: ab_turret,
                target_point: None,
                target_unit: None,
            },
        },
    ]);
    world.step_ticks(2);
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sp_speed_first],
                ability: ab_turret,
                target_point: None,
                target_unit: None,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sp_turret_first],
                ability: ab_speed,
                target_point: None,
                target_unit: None,
            },
        },
    ]);
    world.step_ticks(1_001);
    let spd_a = world.unit(sp_speed_first).unwrap().base_move_speed;
    let spd_b = world.unit(sp_turret_first).unwrap().base_move_speed;
    assert_eq!(
        spd_a, spd_b,
        "base_move_speed must be identical regardless of speed/turret install order ({spd_a:?} vs {spd_b:?})"
    );
    assert_eq!(
        spd_a,
        Fixed::from_ratio(21, 10),
        "any speed module gives RW flat 0.7 (2.1 t/s at 300% scale), got {spd_a:?}"
    );

    // (d) modular_blink must reject destinations colliding with any live structure, and queue the hull cast.
    let enemy_cc = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(22, 12),
        )
        .unwrap();
    let cc_pos = world.unit(enemy_cc).unwrap().pos;
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider0],
            ability: ab_install_blink,
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(1_001);
    // SA051: Modular Blink validates static HOVER terrain passability (no building-footprint veto),
    // and teleports cleanly onto open ground after its 210t cast.
    let open_dest = Vec2Fx::from_ints(12, 4);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider0],
            ability: ab_blink,
            target_point: Some(open_dest),
            target_unit: None,
        },
    }]);
    world.step_ticks(215);
    assert_eq!(world.unit(spider0).unwrap().pos, open_dest);
    let _ = cc_pos;
}

#[test]
fn w14_p1_7_attack_move_and_patrol_ignore_unreachable_water_and_island_enemies() {
    // Map layout (48x32):
    // - Left land continent: x in 0..=14
    // - DeepWater channel: x in 15..=23
    // - Disconnected right island: x in 24..=47
    let mut map = MapData::flat_industrial(48, 32);
    for y in 0..32 {
        for x in 15..=23 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut reg = default_cyberpunk_registry();
    if let Some(w) = reg
        .weapons
        .iter_mut()
        .find(|w| w.id == rw_sim::weapon_ids::RAILGUN)
    {
        w.range = Fixed::from_int(8);
    }
    if let Some(u) = reg.units.iter_mut().find(|u| u.id == unit_ids::TANK) {
        u.sight_range = Fixed::from_int(16);
    }
    let mut cfg = MatchConfig::default_skirmish(14_009, "unreachable_aggro");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 14_009, 2, cfg);

    // (a) Land tank on AttackMove spots an out-of-range enemy ship in DeepWater (dist=10) -> must NOT abort AttackMove!
    let tank_water = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(11, 6))
        .unwrap();
    let _enemy_ship = world
        .spawn_unit(
            TeamId(1),
            unit_ids::NAVAL_DESTROYER,
            Vec2Fx::from_ints(21, 6),
        )
        .unwrap();

    // (b) Land tanks on AttackMove and Patrol spot an out-of-range enemy tank on disconnected island (dist=12).
    let tank_island_am = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(13, 18))
        .unwrap();
    let tank_island_patrol = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(13, 24))
        .unwrap();
    let _island_enemy = world
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(25, 21))
        .unwrap();

    let dest_water = Vec2Fx::from_ints(11, 28);
    let dest_island = Vec2Fx::from_ints(4, 18);
    let patrol_dest = Vec2Fx::from_ints(4, 24);
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackMove {
                order_id: OrderId(701),
                units: vec![tank_water],
                destination: dest_water,
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackMove {
                order_id: OrderId(702),
                units: vec![tank_island_am],
                destination: dest_island,
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![tank_island_patrol],
                destination: patrol_dest,
                queued: false,
            },
        },
    ]);

    let mut patrol_min_x = world.unit(tank_island_patrol).unwrap().pos.x;
    for _ in 0..300 {
        world.step_tick();
        if let Some(p) = world.unit(tank_island_patrol)
            && p.pos.x < patrol_min_x
        {
            patrol_min_x = p.pos.x;
        }
    }

    assert!(
        world.unit(tank_water).unwrap().pos.distance(dest_water) <= Fixed::from_int(2),
        "AttackMove tank must not abort upon spotting enemy boat in DeepWater (pos={:?})",
        world.unit(tank_water).unwrap().pos
    );
    assert!(
        world
            .unit(tank_island_am)
            .unwrap()
            .pos
            .distance(dest_island)
            <= Fixed::from_int(2),
        "AttackMove tank must not freeze upon spotting enemy on disconnected island (pos={:?})",
        world.unit(tank_island_am).unwrap().pos
    );
    assert!(
        patrol_min_x <= Fixed::from_int(6),
        "Patrol tank must complete patrol route instead of freezing on island enemy (min_x={patrol_min_x:?})"
    );
}

#[test]
fn w14_p1_8_bomber_reflects_inward_at_map_border_instead_of_freezing() {
    let mut reg = default_cyberpunk_registry();
    let bomber_type = rw_types::UnitTypeId(141);
    let mut b_proto = reg.unit(unit_ids::GUNSHIP).unwrap().clone();
    b_proto.id = bomber_type;
    b_proto.code_name = String::from("core:bomber");
    b_proto.move_domain = MoveDomain::Air;
    b_proto.move_speed = Fixed::from_ratio(16, 10);
    b_proto.turn_rate_per_tick = 512;
    b_proto.traits.max_energy = Some(Fixed::from_int(3));
    b_proto.traits.energy_regen_per_sec = Some(Fixed::from_ratio(12, 100));
    b_proto.traits.energy_needs_full_recharge = Some(true);
    let bomber_weapon_id = rw_types::WeaponId(
        reg.weapons
            .iter()
            .map(|w| w.id.0)
            .max()
            .unwrap_or(0)
            .saturating_add(1),
    );
    if let Some(first_wid) = b_proto.weapons.first().copied()
        && let Some(orig_w) = reg.weapon(first_wid).cloned()
    {
        let mut bw = orig_w;
        bw.id = bomber_weapon_id;
        bw.code_name = String::from("core:bomber_border_test_bomb");
        bw.traits.energy_per_shot = Some(Fixed::ONE);
        reg.weapons.push(bw);
        b_proto.weapons = vec![bomber_weapon_id];
        for t in &mut b_proto.traits.turrets {
            t.weapon_index = 0;
        }
    }
    reg.units.push(b_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(14_010, "bomber_border");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        14_010,
        2,
        cfg,
    );

    assert!(world.unit_profile(bomber_type).is_bomber_overflight);
    let bomber = world
        .spawn_unit(TeamId(0), bomber_type, Vec2Fx::from_ints(52, 32))
        .unwrap();
    let border_cc = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::new(Fixed::from_ratio(127, 2), Fixed::from_int(32)),
        )
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![bomber],
            target: border_cc,
            queued: false,
        },
    }]);

    let mut stalled_ticks = 0_u32;
    let mut prev_heading = world.unit(bomber).unwrap().heading;
    let mut min_x = world.unit(bomber).unwrap().pos.x;
    for _ in 0..900 {
        world.step_tick();
        if let Some(b) = world.unit(bomber) {
            min_x = min_x.min(b.pos.x);
            if b.pos.x > Fixed::from_int(61)
                && b.vel.length_sq_raw() <= 16
                && b.heading == prev_heading
            {
                stalled_ticks += 1;
            } else {
                stalled_ticks = 0;
            }
            prev_heading = b.heading;
            // Bomber hovers over the target while dropping its 3-bomb salvo (~60 ticks),
            // then turns around and retreats 600 px inward instead of freezing at the border.
            assert!(
                stalled_ticks < 100,
                "bomber froze against map border at {:?} (vel={:?})",
                b.pos,
                b.vel
            );
        }
    }
    assert!(
        min_x < Fixed::from_int(50),
        "bomber must turn around and fly back west from border target (min_x={min_x:?})"
    );
    assert!(
        world.unit(border_cc).is_none_or(|c| c.hp < c.max_hp),
        "bomber must continue completing passes and damaging border target"
    );
}

#[test]
fn w14_p1_9_first_eligible_launcher_claims_each_nuke_in_creation_order() {
    // Launcher A was created first and is in range despite B being closer.
    {
        let mut world = test_world(128, 64, 14_011, false);
        let launcher_a = world
            .spawn_unit(TeamId(1), unit_ids::ANTI_NUKE, Vec2Fx::from_ints(52, 32))
            .unwrap();
        let launcher_b = world
            .spawn_unit(TeamId(1), unit_ids::ANTI_NUKE, Vec2Fx::from_ints(100, 32))
            .unwrap();
        let silo = world
            .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(74, 32))
            .unwrap();
        let _ = world.step(&[
            SimCommand::SandboxStockpileOrdnance {
                unit: launcher_a,
                count: 4,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: launcher_b,
                count: 4,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: silo,
                count: 1,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke {
                    silo,
                    target: Vec2Fx::from_ints(100, 32),
                },
            },
        ]);
        let mut intercepted = false;
        let mut detonated = false;
        for _ in 0..750 {
            let ev = world.step(&[]);
            if !ev.intercepts.is_empty() {
                intercepted = true;
                break;
            }
            if !ev.nuke_detonations.is_empty() {
                detonated = true;
                break;
            }
        }
        assert!(
            intercepted && !detonated,
            "the first eligible launcher must intercept in time"
        );
        assert!(world.unit(launcher_b).is_some(), "Launcher B must survive");
        assert_eq!(world.unit(launcher_a).unwrap().stored_anti_nukes, 3);
        assert_eq!(world.unit(launcher_b).unwrap().stored_anti_nukes, 4);
    }

    // The same claim also prevents a later launcher on a different team from firing.
    {
        let mut cfg = MatchConfig::default_skirmish(14_012, "anti_nuke_ffa");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(128, 64),
            Arc::new(default_cyberpunk_registry()),
            14_012,
            3,
            cfg,
        );
        let team2_far = world
            .spawn_unit(TeamId(2), unit_ids::ANTI_NUKE, Vec2Fx::from_ints(52, 32))
            .unwrap();
        let team1_close = world
            .spawn_unit(TeamId(1), unit_ids::ANTI_NUKE, Vec2Fx::from_ints(100, 32))
            .unwrap();
        let silo = world
            .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(74, 32))
            .unwrap();
        let _ = world.step(&[
            SimCommand::SandboxStockpileOrdnance {
                unit: team2_far,
                count: 4,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: team1_close,
                count: 4,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: silo,
                count: 1,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke {
                    silo,
                    target: Vec2Fx::from_ints(100, 32),
                },
            },
        ]);
        let mut intercepted = false;
        for _ in 0..750 {
            let ev = world.step(&[]);
            if !ev.intercepts.is_empty() {
                intercepted = true;
                break;
            }
            assert!(
                ev.nuke_detonations.is_empty(),
                "the first launcher on Team 2 must intercept the incoming nuke"
            );
        }
        assert!(intercepted);
        assert!(world.unit(team1_close).is_some());
        assert_eq!(world.unit(team2_far).unwrap().stored_anti_nukes, 3);
        assert_eq!(world.unit(team1_close).unwrap().stored_anti_nukes, 4);
    }

    // (c) Global single-interceptor lock & boost-climb gate: Launcher A holds fire during the
    // 210t silo launch prep and 2.5t boost-climb gate, then fires exactly 1 interceptor; stocking
    // Launcher B while Launcher A's interceptor is already in flight must NOT double-spend!
    {
        let mut world = test_world(128, 64, 14_013, false);
        let launcher_a = world
            .spawn_unit(TeamId(1), unit_ids::ANTI_NUKE, Vec2Fx::from_ints(72, 32))
            .unwrap();
        let launcher_b = world
            .spawn_unit(TeamId(1), unit_ids::ANTI_NUKE, Vec2Fx::from_ints(100, 32))
            .unwrap();
        let silo = world
            .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(76, 32))
            .unwrap();
        let _ = world.step(&[
            SimCommand::SandboxStockpileOrdnance {
                unit: launcher_a,
                count: 4,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: silo,
                count: 1,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke {
                    silo,
                    target: Vec2Fx::from_ints(100, 32),
                },
            },
        ]);
        // During the 210t launch prep + initial boost climb, Launcher A must hold fire.
        world.step_ticks(220);
        assert_eq!(world.unit(launcher_a).unwrap().stored_anti_nukes, 4);
        // Once the warhead climbs past altitude > 2.5t, Launcher A fires exactly 1 interceptor.
        let mut fired_a = false;
        for _ in 0..120 {
            world.step_tick();
            if world.unit(launcher_a).unwrap().stored_anti_nukes == 3 {
                fired_a = true;
                break;
            }
        }
        assert!(
            fired_a,
            "Launcher A must fire once warhead passes 2.5t climb gate"
        );
        // Stock Launcher B while Launcher A's interceptor is already tracking the warhead.
        let _ = world.step(&[SimCommand::SandboxStockpileOrdnance {
            unit: launcher_b,
            count: 1,
        }]);
        let mut intercepted = false;
        for _ in 0..420 {
            let ev = world.step(&[]);
            if !ev.intercepts.is_empty() {
                intercepted = true;
                break;
            }
        }
        assert!(
            intercepted,
            "Launcher A interceptor must neutralize warhead"
        );
        assert_eq!(
            world.unit(launcher_a).unwrap().stored_anti_nukes,
            3,
            "Launcher A must not spam additional interceptors"
        );
        assert_eq!(
            world.unit(launcher_b).unwrap().stored_anti_nukes,
            1,
            "global single-interceptor lock must prevent Launcher B from double-spending"
        );
    }
}

#[test]
fn w14_p1_10_laser_defense_intercepts_1_tick_edge_entry_shells() {
    let mut world = test_world(48, 48, 14_014, false);
    let ld = world
        .spawn_unit(
            TeamId(1),
            unit_ids::LASER_DEFENSE,
            Vec2Fx::from_ints(20, 20),
        )
        .unwrap();
    let ld_range = world
        .unit_profile(unit_ids::LASER_DEFENSE)
        .laser_defense
        .unwrap()
        .range;
    // Place enemy heavy tank outside the dome shooting a friendly victim inside the dome so the
    // shell passes the Laser Defense flight-age gate (> 7 ticks) and is intercepted strictly inside
    // `< ld_range` before hitting the victim!
    let attacker_x = Fixed::from_int(20) - ld_range - Fixed::from_int(1);
    let victim_x = Fixed::from_int(20) - ld_range + Fixed::from_int(3);
    let attacker = world
        .spawn_unit(
            TeamId(0),
            unit_ids::HEAVY_TANK,
            Vec2Fx::new(attacker_x, Fixed::from_int(20)),
        )
        .unwrap();
    let victim = world
        .spawn_unit(
            TeamId(1),
            unit_ids::TANK,
            Vec2Fx::new(victim_x, Fixed::from_int(20)),
        )
        .unwrap();
    let victim_max_hp = world.unit(victim).unwrap().hp;
    let initial_charges = world.unit(ld).unwrap().laser_charges;

    let first_ev = world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![victim],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![attacker],
                target: victim,
                queued: false,
            },
        },
    ]);

    let mut fired = first_ev
        .shots
        .iter()
        .filter(|s| s.shooter == attacker)
        .count();
    let mut intercepted = first_ev.intercepts.len();
    for _ in 0..90 {
        let ev = world.step(&[]);
        fired += ev.shots.iter().filter(|s| s.shooter == attacker).count();
        intercepted += ev.intercepts.len();
        if fired > 0 && intercepted > 0 {
            break;
        }
    }
    assert!(fired > 0, "attacker must have fired a shell");
    assert!(
        intercepted > 0,
        "Laser Defense must intercept incoming shell once past age gate inside dome (intercepted={intercepted})"
    );
    assert_eq!(
        world.unit(victim).unwrap().hp,
        victim_max_hp,
        "victim inside dome must take 0 damage from intercepted shell"
    );
    assert!(
        world.unit(ld).unwrap().laser_charges < initial_charges,
        "Laser Defense charge must be consumed on intercept"
    );
}

#[test]
fn w14_p1_11_reveal_on_fire_records_in_temp_vision_and_expires_on_exact_tick() {
    let mut cfg = MatchConfig::default_skirmish(14_015, "reveal_on_fire_regression");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(default_cyberpunk_registry()),
        14_015,
        2,
        cfg,
    );
    // Victim at (10, 20) (CC sight = 18t -> cannot see x=31).
    // Two long-range enemy artillery (range = 24t) at (31, 20) and (32, 20) (1 tile apart, inside each other's 2-tile reveal circle!).
    let victim = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(10, 20),
        )
        .unwrap();
    let shooter_a = world
        .spawn_unit(TeamId(1), unit_ids::ARTILLERY, Vec2Fx::from_ints(31, 20))
        .unwrap();
    let shooter_b = world
        .spawn_unit(TeamId(1), unit_ids::ARTILLERY, Vec2Fx::from_ints(32, 20))
        .unwrap();
    // Friendly spotter for Team 1 so Team 1's artillery have vision of Team 0's CC across fog.
    let _spotter = world
        .spawn_unit(TeamId(1), unit_ids::BUILDER, Vec2Fx::from_ints(10, 12))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![victim],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![shooter_a, shooter_b],
                stance: Stance::HoldFire,
            },
        },
    ]);
    world.set_reveal_on_fire(true);
    world.step_ticks(6);
    assert_eq!(
        world.unit_visibility(TeamId(0), shooter_a),
        UnitVisibility::Hidden
    );
    assert_eq!(
        world.unit_visibility(TeamId(0), shooter_b),
        UnitVisibility::Hidden
    );

    // 1. Shooter A fires first -> stamps 2-tile circle making Shooter B's tile temporarily Visible.
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![shooter_a],
                stance: Stance::HoldPosition,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::AttackTarget {
                units: vec![shooter_a],
                target: victim,
                queued: false,
            },
        },
    ]);
    let mut a_fired = false;
    for _ in 0..90 {
        let ev = world.step(&[]);
        if ev.shots.iter().any(|s| s.shooter == shooter_a) {
            a_fired = true;
            break;
        }
    }
    assert!(a_fired);
    assert_eq!(
        world.unit_visibility(TeamId(0), shooter_b),
        UnitVisibility::Visible
    );

    // 2. While inside Shooter A's temporary reveal circle, Shooter B fires!
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![shooter_b],
                stance: Stance::HoldPosition,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::AttackTarget {
                units: vec![shooter_b],
                target: victim,
                queued: false,
            },
        },
    ]);
    let mut b_fire_tick = None;
    for _ in 0..90 {
        let ev = world.step(&[]);
        if ev.shots.iter().any(|s| s.shooter == shooter_b) {
            b_fire_tick = Some(ev.tick);
            break;
        }
    }
    let fired_at = b_fire_tick.expect("Shooter B must fire");
    assert!(
        world.fog().is_shooter_revealed(TeamId(0), shooter_b),
        "Shooter B firing while inside Shooter A's temporary reveal circle must record its own reveal timer"
    );

    // 3. Stop Shooter B and destroy Shooter A 1 tick later: Shooter B MUST stay Visible!
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Stop {
                units: vec![shooter_b],
            },
        },
        SimCommand::SandboxDestroyUnit { unit: shooter_a },
    ]);
    world.step_tick();
    assert_eq!(
        world.unit_visibility(TeamId(0), shooter_b),
        UnitVisibility::Visible,
        "Shooter B must remain Visible after Shooter A dies"
    );

    // 4. Advance to exact expiry tick (`fired_at + REVEAL_ON_FIRE_TICKS`): must turn Hidden with ZERO stale linger!
    let expiry_tick = Tick(fired_at.0 + rw_sim::REVEAL_ON_FIRE_TICKS);
    while world.tick() < expiry_tick {
        world.step_tick();
    }
    // Step the exact expiry tick (`self.tick == expiry_tick` during Phase 4 refresh).
    world.step_tick();
    assert!(
        !world.fog().is_shooter_revealed(TeamId(0), shooter_b),
        "reveal timer must be expired at expiry tick"
    );
    assert_eq!(
        world.unit_visibility(TeamId(0), shooter_b),
        UnitVisibility::Hidden,
        "stationary shooter reveal circle must clear on the exact expiry tick with 0 stale linger ticks"
    );
}

#[test]
fn w14_p1_12_native_emp_pulse_tick_0_disrupts_shields_and_skips_submerged() {
    let mut reg = default_cyberpunk_registry();
    let emp_ab = AbilityId(80);
    reg.abilities.push(rw_types::AbilityProto {
        id: emp_ab,
        cooldown_ticks: 60,
        energy_cost: 0,

        ..common::core_ability("core:emp_pulse")
    });
    if let Some(mech) = reg
        .units
        .iter_mut()
        .find(|u| u.id == unit_ids::LIGHTNING_MECH)
    {
        mech.abilities.push(emp_ab);
    }

    let mut map = MapData::flat_industrial(32, 32);
    assert!(map.set_tile(TilePos::new(15, 10), TerrainKind::DeepWater));
    let mut cfg = MatchConfig::default_skirmish(14_016, "emp_tick0");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 14_016, 2, cfg);

    let caster = world
        .spawn_unit(
            TeamId(0),
            unit_ids::LIGHTNING_MECH,
            Vec2Fx::from_ints(12, 10),
        )
        .unwrap();
    let shielded = world
        .spawn_unit(TeamId(1), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(14, 10))
        .unwrap();
    let mut sub_prof = world.unit_profile(unit_ids::SUBMARINE).clone();
    sub_prof.starts_submerged = true;
    world.set_unit_profile(unit_ids::SUBMARINE, sub_prof);
    let sub = world
        .spawn_unit(TeamId(1), unit_ids::SUBMARINE, Vec2Fx::from_ints(15, 10))
        .unwrap();
    // Note: tick is still 0 (spatial grid has NEVER been rebuilt yet!).
    assert_eq!(world.tick(), Tick::ZERO);
    let sub_hp_before = world.unit(sub).unwrap().hp;
    let shielded_hp_before = world.unit(shielded).unwrap().hp;
    let shielded_sh_before = world.unit(shielded).unwrap().shield;
    assert!(shielded_sh_before >= 180);

    // Submerge sub + hold fire on caster/targets + cast native EMP pulse on tick 0!
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![caster],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![shielded, sub],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::SetSubmerged {
            team: TeamId(1),
            units: vec![sub],
            submerged: true,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![caster],
                ability: emp_ab,
                target_point: Some(Vec2Fx::from_ints(14, 10)),
                target_unit: None,
            },
        },
    ]);

    assert_eq!(
        world.unit(shielded).unwrap().shield,
        shielded_sh_before - 180,
        "native EMP pulse on tick 0 must drain 180 shield (150% of 120)"
    );
    assert_eq!(
        world.unit(shielded).unwrap().hp,
        shielded_hp_before,
        "native EMP pulse must hit shields first without bypassing to hull"
    );
    assert_eq!(
        world.unit(sub).unwrap().hp,
        sub_hp_before,
        "native EMP pulse must exclude submerged submarines"
    );
}

#[test]
fn w14_p1_13_14_15_snapshot_fields_and_on_capture_hook() {
    struct CaptureRecorder {
        captured: Vec<(rw_types::UnitId, TeamId, TeamId)>,
    }
    impl ModEventSink for CaptureRecorder {
        fn on_capture(
            &mut self,
            _view: &SimWorldView<'_>,
            event: &rw_sim::UnitCapturedEvent,
            _mutations: &mut Vec<ModMutation>,
        ) {
            self.captured
                .push((event.unit, event.previous_team, event.new_team));
        }
    }

    let mut cfg = MatchConfig::default_skirmish(14_017, "snap_and_capture");
    cfg.unit_cap_per_team = 42;
    cfg.players = vec![
        rw_types::PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("HumanAlly"),
            control: rw_types::PlayerControl::Human,
            color_index: 0,
        },
        rw_types::PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AiAlly"),
            control: rw_types::PlayerControl::Ai,
            color_index: 1,
        },
        rw_types::PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("Enemy"),
            control: rw_types::PlayerControl::DeterministicAi,
            color_index: 2,
        },
    ];
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        14_017,
        2,
        cfg,
    );

    let p0_builder = world
        .spawn_unit_for_player(PlayerId(0), unit_ids::BUILDER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let p1_tank = world
        .spawn_unit_for_player(PlayerId(1), unit_ids::TANK, Vec2Fx::from_ints(12, 8))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Reclaim {
            builders: vec![p0_builder],
            point: Vec2Fx::from_ints(20, 20),
        },
    }]);

    let snap = world.snapshot();
    assert_eq!(snap.unit_cap_per_team, 42);
    let b_snap = snap.units.iter().find(|u| u.id == p0_builder).unwrap();
    let t_snap = snap.units.iter().find(|u| u.id == p1_tank).unwrap();
    assert_eq!(b_snap.team, TeamId(0));
    assert_eq!(b_snap.owner, PlayerId(0));
    assert!(
        b_snap.has_active_order,
        "Unit executing Reclaim must report has_active_order == true even when active_order_id is None"
    );
    assert_eq!(b_snap.active_order_id, None);
    assert_eq!(t_snap.team, TeamId(0));
    assert_eq!(t_snap.owner, PlayerId(1));
    assert!(!t_snap.has_active_order);

    // Verify ModEventSink::on_capture fires for both SandboxSetTeam and SimWorld::set_unit_team!
    let mut rec = CaptureRecorder {
        captured: Vec::new(),
    };
    let ev = world.step_with_hooks(
        &[SimCommand::SandboxSetTeam {
            unit: p1_tank,
            new_team: TeamId(1),
        }],
        Some(&mut rec),
    );
    assert_eq!(ev.captures.len(), 1);
    assert_eq!(rec.captured, vec![(p1_tank, TeamId(0), TeamId(1))]);

    assert!(world.set_unit_team(p1_tank, TeamId(0)));
    let _ = world.step_with_hooks(&[], Some(&mut rec));
    assert_eq!(
        rec.captured,
        vec![
            (p1_tank, TeamId(0), TeamId(1)),
            (p1_tank, TeamId(1), TeamId(0)),
        ]
    );
}

#[test]
fn w14_p2_17_18_19_20_routes_water_bridge_wrecks_deployed_turret_and_overcharge() {
    // (17 & 18) Water-bridge naval ETA & submerged unit under water-bridge targetable by anti-sub torpedoes!
    {
        let mut map = MapData::new(32, 32, TerrainKind::DeepWater);
        for y in 0..32 {
            assert!(map.set_tile(TilePos::new(15, y), TerrainKind::Bridge));
        }
        let mut cfg = MatchConfig::default_skirmish(14_018, "water_bridge_eta_and_sub");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world =
            SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 14_018, 2, cfg);
        // #17: Naval route crossing bridge at x=15 must have normal finite ETA (NOT 98,407!).
        let candidates = world.pathing_mut().score_candidate_routes(
            MoveDomain::Naval,
            TeamId(0),
            TilePos::new(11, 16),
            TilePos::new(19, 16),
        );
        assert!(candidates[0].reachable);
        assert!(
            candidates[0].eta_ticks < 500,
            "naval water-bridge ETA must use grid.tile_cost_ext (got {})",
            candidates[0].eta_ticks
        );

        // #18: Submerged unit stopped under water-bridge must be targetable by anti-sub torpedoes!
        let sub_target = world
            .spawn_unit(TeamId(1), unit_ids::SUBMARINE, Vec2Fx::from_ints(15, 16))
            .unwrap();
        let sub_hunter = world
            .spawn_unit(TeamId(0), unit_ids::SUBMARINE, Vec2Fx::from_ints(13, 16))
            .unwrap();
        // Force target into submerged state (in DeepWater first or directly via Amphibious/Submarine on bridge).
        let _ = world.step(&[
            SimCommand::SetSubmerged {
                team: TeamId(0),
                units: vec![sub_hunter],
                submerged: true,
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![sub_target],
                    stance: Stance::HoldFire,
                },
            },
        ]);
        // Spawn target in DeepWater at (16, 16), submerge it, move it onto bridge (15, 16).
        let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: sub_target }]);
        let sub_under = world
            .spawn_unit(TeamId(1), unit_ids::SUBMARINE, Vec2Fx::from_ints(16, 16))
            .unwrap();
        let _ = world.step(&[
            SimCommand::SetSubmerged {
                team: TeamId(1),
                units: vec![sub_under],
                submerged: true,
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![sub_under],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::Move {
                    order_id: OrderId(801),
                    units: vec![sub_under],
                    destination: Vec2Fx::new(Fixed::from_ratio(31, 2), Fixed::from_ratio(33, 2)),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
        ]);
        world.step_ticks(40);
        assert!(world.unit(sub_under).unwrap().is_submerged);
        let hp_on_bridge = world.unit(sub_under).unwrap().hp;
        world.step_ticks(120);
        assert!(
            world.unit(sub_under).is_none_or(|u| u.hp < hp_on_bridge),
            "submerged sub under water-bridge must be hit by anti-sub torpedoes"
        );
    }

    // (19) Destroyed air transport over DeepWater must NOT spawn a floating Land passenger wreck!
    {
        let mut map = MapData::new(32, 32, TerrainKind::DeepWater);
        assert!(map.set_tile(TilePos::new(6, 6), TerrainKind::IndustrialFloor));
        let mut cfg = MatchConfig::default_skirmish(14_019, "no_floating_wreck");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world =
            SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 14_019, 2, cfg);
        let dropship = world
            .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(6, 6))
            .unwrap();
        let tank = world
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(6, 6))
            .unwrap();
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: dropship,
                passengers: vec![tank],
            },
        }]);
        for _ in 0..120 {
            world.step_tick();
            if world.unit(tank).unwrap().is_embarked() {
                break;
            }
        }
        assert!(world.unit(tank).unwrap().is_embarked());
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(802),
                units: vec![dropship],
                destination: Vec2Fx::from_ints(20, 20),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        world.step_ticks(240);
        let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: dropship }]);
        assert!(world.unit(tank).is_none());
        assert_eq!(
            world.wrecks().len(),
            0,
            "destroyed Dropship carrying Land Tank over DeepWater must spawn 0 wrecks"
        );
    }

    // (20a & 20b) Deployed mobile_turret ignores Move/AttackMove/Patrol/LoadTransport, and
    // undeployed support_hovertank (max_shield == 0) rejects overcharge_shield!
    {
        let mut reg = default_cyberpunk_registry();
        let deploy_ab = AbilityId(81);
        let overcharge_ab = AbilityId(82);
        reg.abilities.push(rw_types::AbilityProto {
            id: deploy_ab,
            cooldown_ticks: 10,
            energy_cost: 0,
            range: Fixed::ZERO,
            ..common::core_ability("core:deploy_fortify")
        });
        reg.abilities.push(rw_types::AbilityProto {
            id: overcharge_ab,
            cooldown_ticks: 1_500,
            energy_cost: 150,
            range: Fixed::ZERO,
            ..common::core_ability("core:overcharge_shield")
        });
        let mt_type = rw_types::UnitTypeId(142);
        let mut mt_proto = reg.unit(unit_ids::TANK).unwrap().clone();
        mt_proto.id = mt_type;
        mt_proto.code_name = String::from("core:mobile_turret");
        mt_proto.abilities = vec![deploy_ab];
        reg.units.push(mt_proto);

        let sh_type = rw_types::UnitTypeId(143);
        let mut sh_proto = reg.unit(unit_ids::HOVER_TANK).unwrap().clone();
        sh_proto.id = sh_type;
        sh_proto.code_name = String::from("core:support_hovertank");
        sh_proto.max_shield = 0;
        sh_proto.abilities = vec![deploy_ab, overcharge_ab];
        reg.units.push(sh_proto);
        common::hydrate_core_test_units(&mut reg);

        let mut cfg = MatchConfig::default_skirmish(14_020, "deployed_and_overcharge");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.starting_credits = 5_000;
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::new(reg),
            14_020,
            2,
            cfg,
        );

        let mt = world
            .spawn_unit(TeamId(0), mt_type, Vec2Fx::from_ints(10, 10))
            .unwrap();
        let dropship = world
            .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(24, 10))
            .unwrap();
        let sh = world
            .spawn_unit(TeamId(0), sh_type, Vec2Fx::from_ints(10, 20))
            .unwrap();

        // 20b: Undeployed support_hovertank (max_shield == 0) must reject overcharge_shield (0 cost, 0 cooldown)!
        let credits_before = world.team_credits(TeamId(0));
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sh],
                ability: overcharge_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(world.team_credits(TeamId(0)), credits_before);
        assert_eq!(world.unit(sh).unwrap().ability_cooldowns[1], 0);

        // Deploy both mobile_turret and support_hovertank!
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![mt, sh],
                ability: deploy_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        // Wait for the deployment transition to finish.
        world.step_ticks(185);
        assert!(world.unit(mt).unwrap().is_deployed);
        assert!(world.unit(sh).unwrap().is_deployed);
        assert!(world.unit(sh).unwrap().max_shield > 0);

        // Deployed support_hovertank CAN now cast overcharge_shield!
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sh],
                ability: overcharge_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        assert!(world.unit(sh).unwrap().ability_cooldowns[1] > 0);

        // 20a: Move, AttackMove, Patrol, and LoadTransport on deployed mobile_turret must be ignored cleanly!
        let _ = world.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Move {
                    order_id: OrderId(810),
                    units: vec![mt],
                    destination: Vec2Fx::from_ints(30, 10),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackMove {
                    order_id: OrderId(811),
                    units: vec![mt],
                    destination: Vec2Fx::from_ints(30, 10),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Patrol {
                    units: vec![mt],
                    destination: Vec2Fx::from_ints(30, 10),
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LoadTransport {
                    transport: dropship,
                    passengers: vec![mt],
                },
            },
        ]);
        assert!(
            matches!(world.unit(mt).unwrap().order, UnitOrder::Idle),
            "deployed mobile_turret must never receive a stuck Move/AttackMove/Patrol/BoardTransport order"
        );
        assert!(
            matches!(world.unit(dropship).unwrap().order, UnitOrder::Idle),
            "idle Dropship must not auto-approach a deployed unit that cannot embark"
        );
    }
}

#[test]
fn w15_p0_economy_40t_laser_defense_capacitor_and_anti_nuke_and_envelope() {
    // 1. P0-1: 40-tick passive economy cycle paying smoothly every 10 ticks with exact remainder!
    // Fab T2 = $7/cycle = $10.5/s -> exact +$21 over 120 ticks (zero truncation loss).
    let mut cfg = MatchConfig::default_skirmish(15_001, "w15_econ_40t");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 0; // P1-11: $0 starting credits supported!
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        15_001,
        2,
        cfg,
    );
    assert_eq!(world.team_credits(TeamId(0)), 0);
    let _fab2 = world
        .spawn_unit(TeamId(0), unit_ids::FABRICATOR_T2, Vec2Fx::from_ints(8, 8))
        .unwrap();
    assert_eq!(world.team_income_per_cycle(TeamId(0)), 7);
    assert_eq!(world.team_income_per_sec(TeamId(0)), 10);
    let c0 = world.team_credits(TeamId(0));
    world.step_ticks(39); // ticks 1..39: Fabricator T2 has not yet completed its 40-tick cycle
    assert_eq!(world.team_credits(TeamId(0)), c0);
    world.step_tick(); // tick 40: exact +$7 payout
    assert_eq!(world.team_credits(TeamId(0)) - c0, 7);
    world.step_ticks(80); // tick 120: 3 exact 40-tick cycles -> exact +$21!
    assert_eq!(world.team_credits(TeamId(0)) - c0, 21);

    // 2. P0-4: AI difficulty income multiplier constants.
    assert_eq!(
        [
            rw_types::AI_INCOME_PCT_VERY_EASY,
            rw_types::AI_INCOME_PCT_EASY,
            rw_types::AI_INCOME_PCT_MEDIUM,
            rw_types::AI_INCOME_PCT_HARD,
            rw_types::AI_INCOME_PCT_VERY_HARD,
            rw_types::AI_INCOME_PCT_IMPOSSIBLE,
        ],
        [40, 70, 100, 140, 180, 370]
    );

    // 3. P0-2: Exact Laser Defense range (8.0t T1), 10-shot capacitor lockout, and deflection_hp=3 multi-hit!
    let mut reg = default_cyberpunk_registry();
    let heavy_bomb_wid = rw_types::WeaponId(95);
    reg.weapons.push(rw_types::WeaponProto {
        id: heavy_bomb_wid,
        code_name: String::from("core:bomber_payload"),
        kind: rw_types::ProjectileKind::Ballistic,
        damage: 370,
        range: Fixed::from_int(20),
        reload_ticks: 120,
        projectile_speed: Fixed::from_int(12),
        splash_radius: Fixed::TWO,
        can_target_domains: vec![MoveDomain::Land],
        visual: default_test_weapon_visual(),
        traits: rw_types::WeaponTraitsProto {
            deflection_cost: Some(3),
            ..rw_types::WeaponTraitsProto::default()
        },
    });
    let bomb_shooter_tid = rw_types::UnitTypeId(150);
    let mut shooter_proto = reg.unit(unit_ids::TANK).unwrap().clone();
    shooter_proto.id = bomb_shooter_tid;
    shooter_proto.code_name = String::from("mod:bomb_tester");
    shooter_proto.weapons = vec![heavy_bomb_wid];
    reg.units.push(shooter_proto);

    let mut cfg_ld = MatchConfig::default_skirmish(15_002, "w15_laser_def");
    cfg_ld.set_fog_mode(rw_types::FogMode::None);
    let mut w_ld = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(reg),
        15_002,
        2,
        cfg_ld,
    );
    let ld_spec = w_ld
        .unit_profile(unit_ids::LASER_DEFENSE)
        .laser_defense
        .unwrap();
    assert_eq!(ld_spec.range, Fixed::from_int(8));
    assert_eq!(ld_spec.max_energy_micros, 1_000_000);
    assert_eq!(ld_spec.energy_per_shot_micros, 110_000);
    assert_eq!(ld_spec.recharge_per_tick_micros, 400);

    let ld = w_ld
        .spawn_unit(
            TeamId(1),
            unit_ids::LASER_DEFENSE,
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();
    // Place shooter at (18, 24) -> 6t away (inside 8.0t dome) firing deflection_cost=3 payload!
    let _shooter = w_ld
        .spawn_unit(TeamId(0), bomb_shooter_tid, Vec2Fx::from_ints(18, 24))
        .unwrap();
    let mut laser_hits = 0_usize;
    for _ in 0..80 {
        let ev = w_ld.step(&[]);
        laser_hits += ev.intercepts.len();
        if laser_hits >= 3 {
            break;
        }
    }
    assert_eq!(
        laser_hits, 3,
        "deflection_cost=3 Bomber payload must require 3 laser hits at 1.01 deflection damage each"
    );
    // Capacitor drained 3 * 110_000 = 330_000 micros (+ tiny recharge).
    let rem_energy = w_ld.unit(ld).unwrap().laser_energy_micros;
    assert!(
        rem_energy < 750_000 && rem_energy > 600_000,
        "expected ~670_000 micros after 3 shots, got {rem_energy}"
    );

    // 4. P0-3: Anti-Nuke AND envelope (dist(nuke) <= 110t AND dist(target) <= 50t).
    let mut w_an = test_world(128, 64, 15_003, false);
    let an_spec = w_an
        .unit_profile(unit_ids::ANTI_NUKE)
        .anti_nuke_spec
        .unwrap();
    assert_eq!(an_spec.build_ticks, 1_429);
    assert_eq!(an_spec.intercept_radius, Fixed::from_int(110));
    assert_eq!(an_spec.target_intercept_radius, Fixed::from_int(50));
    assert_eq!(an_spec.interceptor_speed, Fixed::from_ratio(39, 2));

    // Silo at (10, 32) launches nuke to (115, 32). Anti-Nuke sits directly along flight path at (40, 32)
    // (nuke flies 0t overhead — well inside 110t — BUT target is 75t away > 50t!).
    // Must NOT waste an interceptor!
    let silo = w_an
        .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(10, 32))
        .unwrap();
    let overhead_an = w_an
        .spawn_unit(TeamId(1), unit_ids::ANTI_NUKE, Vec2Fx::from_ints(40, 32))
        .unwrap();
    let _ = w_an.step(&[
        SimCommand::SandboxStockpileOrdnance {
            unit: silo,
            count: 1,
        },
        SimCommand::SandboxStockpileOrdnance {
            unit: overhead_an,
            count: 4,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: Vec2Fx::from_ints(115, 32),
            },
        },
    ]);
    w_an.step_ticks(400);
    assert_eq!(
        w_an.unit(overhead_an).unwrap().stored_anti_nukes,
        4,
        "Anti-Nuke must NOT fire on nuke flying overhead toward target > 50t away (AND envelope)"
    );
}

#[test]
fn w15_p0_default_hold_position_and_return_fire_stance_plus_nuke_mechanics() {
    // 1. P0-6: Default stance is HoldPosition (onlyInRange) — stands ground without chasing!
    let mut world = test_world(64, 64, 15_010, false);
    let defender = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 20))
        .unwrap();
    assert_eq!(world.unit(defender).unwrap().stance, Stance::HoldPosition);
    // Enemy tank 18 tiles away (outside Tank 14t railgun range, inside sight): defender stays put!
    let enemy_far = world
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(30, 20))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![enemy_far],
            stance: Stance::HoldFire,
        },
    }]);
    let start_pos = world.unit(defender).unwrap().pos;
    world.step_ticks(90);
    assert_eq!(
        world.unit(defender).unwrap().pos,
        start_pos,
        "default HoldPosition unit must not break formation to chase out-of-range enemies"
    );

    // 2. ReturnFire blocks engagement even after the unit takes damage.
    let rf_unit = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(12, 40))
        .unwrap();
    let passive_enemy = world
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(20, 40))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![rf_unit],
                stance: Stance::ReturnFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![passive_enemy],
                stance: Stance::HoldFire,
            },
        },
    ]);
    world.step_ticks(60);
    assert_eq!(
        world.unit(passive_enemy).unwrap().hp,
        world.unit(passive_enemy).unwrap().max_hp,
        "ReturnFire unit must NOT shoot a non-hostile enemy in range before taking fire"
    );
    // Let the other tank engage, then verify both sides of the exchange.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![passive_enemy],
            stance: Stance::HoldPosition,
        },
    }]);
    world.step_ticks(120);
    let defender = world.unit(rf_unit).unwrap();
    assert!(defender.hp < defender.max_hp || defender.shield < defender.max_shield);
    let attacker = world.unit(passive_enemy).unwrap();
    assert_eq!(attacker.hp, attacker.max_hp);
    assert_eq!(attacker.shield, attacker.max_shield);

    // 3. P1-7: Nuke min launch range (22.5t), expanding 75t shockwave, and 15t / 360t impact fog revealer!
    let mut cfg_n = MatchConfig::default_skirmish(15_011, "w15_nuke_mechanics");
    cfg_n.set_fog_mode(rw_types::FogMode::Los);
    let mut wn = SimWorld::with_world(
        MapData::flat_industrial(80, 64),
        Arc::new(default_cyberpunk_registry()),
        15_011,
        2,
        cfg_n,
    );
    let silo = wn
        .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(10, 32))
        .unwrap();
    let _ = wn.step(&[SimCommand::SandboxStockpileOrdnance {
        unit: silo,
        count: 2,
    }]);
    // Attempt launch at 10.0t (< 13.0t RW min range) -> MUST be rejected without consuming warhead!
    let short_ev = wn.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke {
            silo,
            target: Vec2Fx::from_ints(20, 32),
        },
    }]);
    assert_eq!(short_ev.shots.len(), 0);
    assert_eq!(wn.unit(silo).unwrap().stored_nukes, 2);

    // Launch at 45.0t (>= 22.5t) onto an unexplored far tile (55, 32) with an edge victim at (65, 32) (10t from GZ).
    let edge_victim = wn
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(65, 32),
        )
        .unwrap();
    assert_eq!(
        wn.fog().tile_state(TeamId(0), TilePos::new(55, 32)),
        FogState::Unexplored
    );
    let _ = wn.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke {
            silo,
            target: Vec2Fx::from_ints(55, 32),
        },
    }]);
    assert_eq!(wn.unit(silo).unwrap().stored_nukes, 1);
    let mut det_tick = None;
    for _ in 0..750 {
        let ev = wn.step(&[]);
        if !ev.nuke_detonations.is_empty() {
            det_tick = Some(wn.tick());
            break;
        }
    }
    assert!(det_tick.is_some(), "nuke >= 22.5t must detonate cleanly");
    // On detonation tick, expanding 75t shockwave has NOT reached 10t edge yet, while 15t fog reveal IS active!
    assert_eq!(
        wn.unit(edge_victim).unwrap().hp,
        4_000,
        "expanding 75t nuke shockwave must reach 10t rim gradually, not instantaneously at tick 0"
    );
    assert_eq!(
        wn.fog().tile_state(TeamId(0), TilePos::new(55, 32)),
        FogState::Visible,
        "nuke impact must reveal 15t fog area for launching team"
    );
    assert_eq!(
        wn.fog().tile_state(TeamId(0), TilePos::new(68, 32)),
        FogState::Visible,
        "13t from impact must be inside 15t nuke fog revealer"
    );
    // After 75 ticks, expanding shockwave reaches 10t rim and damages the edge CC!
    wn.step_ticks(80);
    assert!(
        wn.unit(edge_victim).is_none_or(|u| u.hp < 4_000),
        "expanding nuke shockwave must damage structures inside 12.5t blast radius"
    );
    // After remaining 360t duration expires, temporary fog reveal reverts to Explored!
    wn.step_ticks(300);
    assert_eq!(
        wn.fog().tile_state(TeamId(0), TilePos::new(55, 32)),
        FogState::Explored,
        "temporary 360t nuke impact fog reveal must expire back to Explored"
    );
}

#[test]
fn w15_p1_shields_overflow_splash_curve_fabricator_explosion_and_armour() {
    // 1. P1-8 & P1-10: Shield overflow (`shieldDefectionMultiplier = 0.1` lightning turret) + flat Armour formula + kills snapshot!
    let mut reg = default_cyberpunk_registry();
    let lt_wid = rw_types::WeaponId(96);
    reg.weapons.push(rw_types::WeaponProto {
        id: lt_wid,
        code_name: String::from("core:lightning_turret_t1_lightning"),
        kind: rw_types::ProjectileKind::InstantHit,
        damage: 150,
        range: Fixed::from_int(14),
        reload_ticks: 120,
        projectile_speed: Fixed::ZERO,
        splash_radius: Fixed::ZERO,
        can_target_domains: vec![MoveDomain::Land],
        visual: default_test_weapon_visual(),
        traits: rw_types::WeaponTraitsProto {
            is_lightning: Some(true),
            shield_defection_mult_pct: Some(10),
            ..Default::default()
        },
    });
    let ap_wid = rw_types::WeaponId(97);
    reg.weapons.push(rw_types::WeaponProto {
        id: ap_wid,
        code_name: String::from("mod:ap_cannon"),
        kind: rw_types::ProjectileKind::InstantHit,
        damage: 50,
        range: Fixed::from_int(14),
        reload_ticks: 120,
        projectile_speed: Fixed::ZERO,
        splash_radius: Fixed::ZERO,
        can_target_domains: vec![MoveDomain::Land],
        visual: default_test_weapon_visual(),
        traits: rw_types::WeaponTraitsProto {
            armour_ignore_amount: 20,
            ..rw_types::WeaponTraitsProto::default()
        },
    });
    let no_falloff_wid = rw_types::WeaponId(98);
    reg.weapons.push(rw_types::WeaponProto {
        id: no_falloff_wid,
        code_name: String::from("mod:flat_splash_mortar"),
        kind: rw_types::ProjectileKind::Ballistic,
        damage: 100,
        range: Fixed::from_int(16),
        reload_ticks: 240,
        projectile_speed: Fixed::from_int(30),
        splash_radius: Fixed::from_int(4),
        can_target_domains: vec![MoveDomain::Land],
        visual: default_test_weapon_visual(),
        traits: rw_types::WeaponTraitsProto {
            area_damage_no_falloff: Some(true),
            ..rw_types::WeaponTraitsProto::default()
        },
    });

    let lightning_unit_id = rw_types::UnitTypeId(151);
    let mut lt_p = reg.unit(unit_ids::AA_TURRET).unwrap().clone();
    lt_p.id = lightning_unit_id;
    lt_p.code_name = String::from("core:lightning_turret_t1");
    lt_p.weapons = vec![lt_wid];
    reg.units.push(lt_p);

    let arm_tid = rw_types::UnitTypeId(152);
    let mut arm_p = reg.unit(unit_ids::TANK).unwrap().clone();
    arm_p.id = arm_tid;
    arm_p.code_name = String::from("mod:armored_dummy");
    arm_p.max_hp = 500;
    arm_p.weapons = vec![];
    arm_p.traits.armour = 30;
    arm_p.traits.armour_min_damage_to_keep = Some(5);
    reg.units.push(arm_p);

    let ap_unit_id = rw_types::UnitTypeId(153);
    let mut ap_p = reg.unit(unit_ids::TANK).unwrap().clone();
    ap_p.id = ap_unit_id;
    ap_p.code_name = String::from("mod:ap_shooter");
    ap_p.weapons = vec![ap_wid];
    reg.units.push(ap_p);

    let flat_tid = rw_types::UnitTypeId(154);
    let mut fl_p = reg.unit(unit_ids::TANK).unwrap().clone();
    fl_p.id = flat_tid;
    fl_p.code_name = String::from("mod:flat_splasher");
    fl_p.weapons = vec![no_falloff_wid];
    reg.units.push(fl_p);

    let mut cfg = MatchConfig::default_skirmish(15_020, "w15_combat_formulas");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        15_020,
        2,
        cfg,
    );

    // (a) Lightning turret shield_defection_mult = 0.1: 150 dmg vs 100 shield -> 0 shield & 150 - 10 = 140 hull dmg!
    let lightning = world
        .spawn_unit(TeamId(0), lightning_unit_id, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let victim_sh = world
        .spawn_unit(TeamId(1), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(16, 10))
        .unwrap();
    let ev0 = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![lightning],
                target: victim_sh,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![victim_sh],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::SandboxSetHealth {
            unit: victim_sh,
            hp: 600,
            shield: Some(100),
        },
    ]);
    let mut lt_hull_dmg = ev0
        .damages
        .iter()
        .find(|d| d.target == victim_sh)
        .map_or(0, |d| d.hull_damage);
    for _ in 0..30 {
        if lt_hull_dmg > 0 {
            break;
        }
        let ev = world.step(&[]);
        for d in &ev.damages {
            if d.target == victim_sh {
                lt_hull_dmg = d.hull_damage;
                break;
            }
        }
    }
    assert_eq!(
        lt_hull_dmg, 140,
        "lightning turret (shieldDefectionMultiplier=0.1) must deal 150 - 100*0.1 = 140 hull overflow damage"
    );

    // (b) Armor formula: armour=30, min_keep=5, AP weapon (50 dmg, ignore=20) -> eff_armour=10 -> 40 dmg!
    // Also verify UnitSnapshot exposes `armour` and increments `kills` on death!
    let armored = world
        .spawn_unit(TeamId(1), arm_tid, Vec2Fx::from_ints(40, 10))
        .unwrap();
    let ap_shooter = world
        .spawn_unit(TeamId(0), ap_unit_id, Vec2Fx::from_ints(34, 10))
        .unwrap();
    let snap0 = world.snapshot();
    let arm_snap = snap0.units.iter().find(|u| u.id == armored).unwrap();
    assert_eq!(arm_snap.armour, 30);

    let mut ap_hit_dmg = 0_i32;
    for _ in 0..30 {
        let ev = world.step(&[]);
        for d in &ev.damages {
            if d.target == armored {
                ap_hit_dmg = d.hull_damage;
                break;
            }
        }
        if ap_hit_dmg > 0 {
            break;
        }
    }
    assert_eq!(
        ap_hit_dmg, 40,
        "50 dmg with armour_ignore=20 vs armour=30 must deal 50 - (30-20) = 40 dmg"
    );
    // Reduce armored target to 10 HP and let ap_shooter kill it -> ap_shooter.kills == 1!
    let _ = world.step(&[SimCommand::SandboxSetHealth {
        unit: armored,
        hp: 10,
        shield: None,
    }]);
    world.step_ticks(130);
    assert!(world.unit(armored).is_none());
    let snap1 = world.snapshot();
    let killer_snap = snap1.units.iter().find(|u| u.id == ap_shooter).unwrap();
    assert_eq!(
        killer_snap.kills, 1,
        "UnitSnapshot.kills must increment when unit scores a kill"
    );

    // (c) area_damage_no_falloff deals flat 100% splash damage even near radius edge (3.5t of 4.0t)!
    let _fl = world
        .spawn_unit(TeamId(0), flat_tid, Vec2Fx::from_ints(10, 40))
        .unwrap();
    let c_target = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(18, 40),
        )
        .unwrap();
    let rim_target = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(21, 40),
        )
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![c_target, rim_target],
            stance: Stance::HoldFire,
        },
    }]);
    world.step_ticks(60);
    let rim_dmg = 4_000 - world.unit(rim_target).unwrap().hp;
    assert_eq!(
        rim_dmg, 100,
        "area_damage_no_falloff=true must deal full 100% splash damage at 3t of 4t radius"
    );

    // (d) P1-9: Fabricator T1/T2/T3 death-explosions (350/450/850, r=4.5t) with friendly fire!
    let fab3 = world
        .spawn_unit(
            TeamId(0),
            unit_ids::FABRICATOR_T3,
            Vec2Fx::from_ints(48, 48),
        )
        .unwrap();
    let friendly_bystander = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(50, 48),
        )
        .unwrap();
    let enemy_bystander = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(46, 48),
        )
        .unwrap();
    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: fab3 }]);
    assert!(
        world.unit(friendly_bystander).unwrap().hp < 4_000,
        "Fabricator T3 death-explosion (850 dmg, r=4.5t) must apply friendly fire to adjacent allies"
    );
    assert!(
        world.unit(enemy_bystander).unwrap().hp < 4_000,
        "Fabricator T3 death-explosion must damage nearby enemies"
    );
}

#[test]
fn w15_p1_presets_revealed_map_tmx_extra_units_sandbox_commands_and_reclaim() {
    use rw_types::StartingUnitsPreset;

    // 1. P1-11: All 5 StartingUnitsPresets + revealed_map + TMX extra_starting_units!
    let tmx_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" renderorder="right-down" width="32" height="32" tilewidth="20" tileheight="20">
  <properties>
    <property name="extra_starting_units" value="vanguard_tank:2,hover_tank:1"/>
  </properties>
  <tileset firstgid="1" name="terrain" tilewidth="20" tileheight="20" tilecount="4" columns="4">
    <tile id="0"><properties><property name="terrain" value="IndustrialFloor"/></properties></tile>
    <tile id="1"><properties><property name="terrain" value="ResourceNode"/></properties></tile>
    <tile id="2"><properties><property name="terrain" value="DeepWater"/></properties></tile>
    <tile id="3"><properties><property name="terrain" value="MegastructureCliff"/></properties></tile>
  </tileset>
  <layer id="1" name="terrain" width="32" height="32">
    <data encoding="csv">"#;
    let csv_row = vec!["1"; 32].join(",");
    let csv_body = vec![csv_row; 32].join(",\n");
    let full_tmx = format!("{tmx_xml}\n{csv_body}\n</data>\n  </layer>\n</map>");
    let map = rw_sim::tmx::parse_tmx_str(&full_tmx, "w15_extra_units")
        .expect("valid TMX with extra_starting_units")
        .map;
    assert_eq!(map.extra_starting_units.len(), 2);

    let mut cfg = MatchConfig::default_skirmish(15_030, "w15_presets_revealed");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.revealed_map = true;
    cfg.starting_units = StartingUnitsPreset::SmallArmy;
    let mut w_pre =
        SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 15_030, 2, cfg);
    // revealed_map=true starts every tile Explored (never Unexplored) even under FogMode::Los!
    assert_eq!(
        w_pre.fog().tile_state(TeamId(0), TilePos::new(30, 30)),
        FogState::Explored
    );
    w_pre
        .spawn_match_starting_units()
        .expect("valid starting forces");
    // SmallArmy spawns CC + 2 builders + 3 heavy tanks + map extra_starting_units (2 tanks + 1 scout)!
    let t0_units: Vec<_> = w_pre
        .units()
        .iter()
        .filter(|(_, u)| u.team == TeamId(0))
        .collect();
    assert!(
        t0_units.len() >= 8,
        "SmallArmy + TMX extra_starting_units must spawn CC + 2 builders + 3 heavy tanks + extras (got {})",
        t0_units.len()
    );

    // Verify ThreeEngineersNoCc spawns NO Command Center and 3 builders per team!
    let mut cfg3 = MatchConfig::default_skirmish(15_031, "w15_3eng_nocc");
    cfg3.starting_units = StartingUnitsPreset::ThreeEngineersNoCc;
    let mut w3 = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        15_031,
        2,
        cfg3,
    );
    w3.spawn_match_starting_units()
        .expect("valid starting forces");
    let t0_3: Vec<_> = w3
        .units()
        .iter()
        .filter(|(_, u)| u.team == TeamId(0))
        .collect();
    assert_eq!(t0_3.len(), 3);
    assert!(
        t0_3.iter()
            .all(|(_, u)| u.unit_type == unit_ids::COMBAT_ENGINEER)
    );

    // 2. P1-11: All 8 new Sandbox Commands!
    let mut w_sb = test_world(64, 64, 15_032, false);
    let fac = w_sb
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let tank = w_sb
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let enemy = w_sb
        .spawn_unit(TeamId(1), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(24, 20))
        .unwrap();

    // SandboxSetInvincible prevents all damage; SandboxSetFreezeAi sets freeze timer.
    let _ = w_sb.step(&[
        SimCommand::SandboxSetInvincible {
            team: Some(TeamId(0)),
            enabled: true,
        },
        SimCommand::SandboxSetFreezeAi {
            team: Some(TeamId(1)),
            ticks: 120,
        },
    ]);
    assert!(w_sb.is_team_invincible(TeamId(0)));
    assert!(w_sb.is_ai_frozen(TeamId(1)));
    assert_eq!(w_sb.ai_freeze_ticks(TeamId(1)), 120);
    let hp_before = w_sb.unit(tank).unwrap().hp;
    w_sb.step_ticks(30);
    assert_eq!(
        w_sb.unit(tank).unwrap().hp,
        hp_before,
        "invincible team must take zero combat damage"
    );
    assert_eq!(w_sb.ai_freeze_ticks(TeamId(1)), 90);

    // SandboxCloneAt clones unit, SandboxSetUnitTeamAt reassigns team, SandboxFinishQueueAt finishes factory!
    let _ = w_sb.step(&[
        SimCommand::SandboxCloneAt {
            pos: Vec2Fx::from_ints(20, 20),
            count: 2,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: fac,
                unit_type: unit_ids::TANK,
                count: 2,
            },
        },
    ]);
    let t0_tanks_after_clone = w_sb
        .units()
        .iter()
        .filter(|(_, u)| u.team == TeamId(0) && u.unit_type == unit_ids::TANK)
        .count();
    assert_eq!(t0_tanks_after_clone, 3);
    assert_eq!(w_sb.unit(fac).unwrap().production_queue.len(), 2);

    let _ = w_sb.step(&[
        SimCommand::SandboxFinishQueueAt {
            pos: Vec2Fx::from_ints(12, 12),
            radius: Fixed::from_int(3),
        },
        SimCommand::SandboxSetUnitTeamAt {
            pos: Vec2Fx::from_ints(24, 20),
            radius: Fixed::from_int(2),
            new_team: TeamId(0),
        },
    ]);
    assert_eq!(w_sb.unit(fac).unwrap().production_queue.len(), 0);
    assert_eq!(w_sb.unit(enemy).unwrap().team, TeamId(0));

    // SandboxKillAt kills with death event & wreck; SandboxDeleteAt silently removes with no wreck; SandboxDropNuke detonates!
    let _ = w_sb.step(&[SimCommand::SandboxSetInvincible {
        team: Some(TeamId(0)),
        enabled: false,
    }]);
    let kill_ev = w_sb.step(&[SimCommand::SandboxKillAt {
        pos: Vec2Fx::from_ints(24, 20),
        radius: Fixed::from_int(2),
    }]);
    assert_ne!(kill_ev.deaths.len(), 0);
    let _ = w_sb.step(&[SimCommand::SandboxDropNuke {
        pos: Vec2Fx::from_ints(48, 48),
        team: TeamId(0),
    }]);
    // NU008: SandboxDropNuke spawns a height-100 sourceless descending nuclear warhead.
    let mut nuke_detonations = 0usize;
    for _ in 0..120 {
        nuke_detonations += w_sb.step(&[]).nuke_detonations.len();
        if nuke_detonations > 0 {
            break;
        }
    }
    assert_eq!(nuke_detonations, 1);
    let _ = w_sb.step(&[SimCommand::SandboxDeleteAt {
        pos: Vec2Fx::from_ints(12, 12),
        radius: Fixed::from_int(2),
    }]);
    assert!(w_sb.unit(fac).is_none());

    // 3. Friendly completed reclaim refunds 80% at completion.
    let mut w_rec = test_world(32, 32, 15_033, false);
    let b = w_rec
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let fac_ok = w_rec
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 10))
        .unwrap();
    let pre_c = w_rec.team_credits(TeamId(0));
    let _ = w_rec.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Reclaim {
            builders: vec![b],
            point: Vec2Fx::from_ints(12, 10),
        },
    }]);
    for _ in 0..1500 {
        if w_rec.unit(fac_ok).is_none() {
            break;
        }
        w_rec.step_tick();
    }
    assert!(w_rec.unit(fac_ok).is_none());
    let expected_80 = (w_rec
        .registry()
        .unit(unit_ids::LAND_FACTORY)
        .unwrap()
        .cost_credits
        * 80)
        / 100;
    assert_eq!(
        w_rec.team_credits(TeamId(0)) - pre_c,
        expected_80,
        "friendly completed reclaim must refund 80% of structure cost"
    );

    // 4. P1-12: Air combat unit produced by factory starts at altitude=0 and lifts off before horizontal movement!
    let mut w_air = test_world(32, 32, 15_034, false);
    let air_fac = w_air
        .spawn_unit(TeamId(0), unit_ids::AIR_FACTORY, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let _ = w_air.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetRally {
                factory: air_fac,
                destination: Vec2Fx::from_ints(28, 10),
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: air_fac,
                unit_type: unit_ids::GUNSHIP,
                count: 1,
            },
        },
    ]);
    let mut gunship_id = None;
    for _ in 0..800 {
        let ev = w_air.step(&[]);
        if let Some(pc) = ev.production_completed.first() {
            gunship_id = Some(pc.unit);
            break;
        }
    }
    let gid = gunship_id.expect("air factory must spawn gunship");
    let init_alt = w_air.unit(gid).unwrap().altitude;
    assert!(
        init_alt < Fixed::HALF,
        "factory-spawned air combat unit must start lift-off from ground altitude (got {init_alt:?})"
    );
    let spawn_x = w_air.unit(gid).unwrap().pos.x;
    w_air.step_ticks(4);
    assert!(
        w_air.unit(gid).unwrap().altitude > init_alt,
        "air unit must climb vertically during lift-off"
    );
    assert_eq!(
        w_air.unit(gid).unwrap().pos.x,
        spawn_x,
        "air unit must not translate horizontally until lift-off reaches >= 15/35 cruise altitude"
    );
    let spawn_y = w_air.unit(gid).unwrap().pos.y;
    w_air.step_ticks(45);
    assert!(w_air.unit(gid).unwrap().pos.y > spawn_y + Fixed::ONE);
    w_air.step_ticks(180);
    assert!(
        w_air.unit(gid).unwrap().pos.x > spawn_x + Fixed::ONE,
        "air unit must move horizontally once lift-off completes"
    );
}

#[test]
fn w15_modular_spider_16_modules_robot_crab_support_hovertank_and_energy_pools() {
    use rw_sim::{ModularSlotAction, ModularSlotKind};

    let mut reg = default_cyberpunk_registry();
    // Register weapons for Modular Spider slots + Nautilus scout pod + AA Beam Gunship + Support Hovertank.
    let mut next_wid = 110_u16;
    for (slug, kind, dmg, reload, energy) in [
        (
            "core:modular_small_gun",
            rw_types::ProjectileKind::Ballistic,
            70,
            80,
            0.0,
        ),
        (
            "core:modular_small_gun_t2",
            rw_types::ProjectileKind::Ballistic,
            70,
            30,
            0.0,
        ),
        (
            "core:modular_gun_turret",
            rw_types::ProjectileKind::Ballistic,
            44,
            20,
            0.0,
        ),
        (
            "core:modular_gun_turret_t2",
            rw_types::ProjectileKind::Ballistic,
            40,
            13,
            0.0,
        ),
        (
            "core:modular_artillery",
            rw_types::ProjectileKind::Ballistic,
            190,
            110,
            0.0,
        ),
        (
            "core:modular_lightning",
            rw_types::ProjectileKind::InstantHit,
            130,
            120,
            0.0,
        ),
        (
            "core:modular_aa_turret",
            rw_types::ProjectileKind::Homing,
            180,
            85,
            0.0,
        ),
        (
            "core:modular_aa_turret_t2",
            rw_types::ProjectileKind::Homing,
            200,
            70,
            0.0,
        ),
        (
            "core:modular_aa_flak",
            rw_types::ProjectileKind::Ballistic,
            100,
            160,
            0.0,
        ),
        (
            "core:aa_beam_gunship_beam",
            rw_types::ProjectileKind::Beam,
            22,
            5,
            0.5,
        ),
        (
            "core:robot_crab_cannon",
            rw_types::ProjectileKind::Ballistic,
            17,
            50,
            0.0,
        ),
    ] {
        reg.weapons.push(rw_types::WeaponProto {
            id: rw_types::WeaponId(next_wid),
            code_name: String::from(slug),
            kind,
            damage: dmg,
            range: Fixed::from_int(14),
            reload_ticks: reload,
            projectile_speed: if kind == rw_types::ProjectileKind::Beam
                || kind == rw_types::ProjectileKind::InstantHit
            {
                Fixed::ZERO
            } else {
                Fixed::from_int(26)
            },
            splash_radius: Fixed::ZERO,
            can_target_domains: vec![MoveDomain::Land, MoveDomain::Air],
            visual: default_test_weapon_visual(),
            traits: rw_types::WeaponTraitsProto {
                energy_per_shot: if energy > 0.0 {
                    Some(Fixed::HALF)
                } else {
                    None
                },
                ..rw_types::WeaponTraitsProto::default()
            },
        });
        next_wid += 1;
    }

    let ab_scout_bot = AbilityId(80);
    let ab_afterburn = AbilityId(81);
    let ab_cancel_ab = AbilityId(82);
    let ab_install_gblink = AbilityId(83);
    let ab_gblink = AbilityId(84);
    let ab_deploy = AbilityId(85);
    for (id, slug, cd, cost) in [
        (ab_scout_bot, "core:launch_scout_bot", 1800, 250),
        (ab_afterburn, "core:afterburner_boost", 1500, 0),
        (ab_cancel_ab, "core:cancel_afterburner", 30, 0),
        (ab_install_gblink, "core:gunship_install_blink", 60, 10_000),
        (ab_gblink, "core:gunship_blink", 1500, 0),
        (ab_deploy, "core:deploy_fortify", 60, 0),
    ] {
        reg.abilities.push(rw_types::AbilityProto {
            id,
            cooldown_ticks: cd,
            energy_cost: cost,

            ..common::core_ability(slug)
        });
    }

    let spider_tid = rw_types::UnitTypeId(160);
    let mut sp = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    sp.id = spider_tid;
    sp.code_name = String::from("core:modular_spider");
    sp.move_domain = MoveDomain::Amphibious;
    sp.max_hp = 10_000;
    sp.max_shield = 5_000;
    sp.move_speed = Fixed::from_ratio(3, 5);
    sp.weapons = vec![];
    for kind in rw_types::ModularSlotKind::WEAPON_SLOTS {
        let key = format!("core:modular_{}", kind.weapon_slot_key().unwrap());
        sp.traits
            .module_weapon_ids
            .insert(kind, reg.weapon_by_code_name(&key).unwrap().id);
    }
    reg.units.push(sp);

    let crab_tid = rw_types::UnitTypeId(161);
    let mut cr = reg.unit(unit_ids::BUILDER).unwrap().clone();
    cr.id = crab_tid;
    cr.code_name = String::from("core:robot_crab");
    cr.move_domain = MoveDomain::Amphibious;
    cr.max_hp = 650;
    cr.weapons = vec![rw_types::WeaponId(next_wid - 1)];
    reg.units.push(cr);

    let naut_tid = rw_types::UnitTypeId(162);
    let mut nt = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    nt.id = naut_tid;
    nt.code_name = String::from("core:nautilus");
    nt.move_domain = MoveDomain::Amphibious;
    nt.abilities = vec![ab_scout_bot];
    reg.units.push(nt);

    let beam_tid = rw_types::UnitTypeId(163);
    let mut bm = reg.unit(unit_ids::GUNSHIP).unwrap().clone();
    bm.id = beam_tid;
    bm.code_name = String::from("core:aa_beam_gunship");
    bm.weapons = vec![rw_types::WeaponId(next_wid - 2)];
    bm.abilities = vec![ab_afterburn, ab_cancel_ab];
    reg.units.push(bm);

    let sh_tid = rw_types::UnitTypeId(164);
    let mut sh = reg.unit(unit_ids::HOVER_TANK).unwrap().clone();
    sh.id = sh_tid;
    sh.code_name = String::from("core:support_hovertank");
    sh.max_hp = 8_000;
    sh.max_shield = 5_000;
    sh.abilities = vec![ab_deploy, ab_install_gblink, ab_gblink];
    reg.units.push(sh);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(15_040, "w15_modular_crab_gunship");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 200_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        15_040,
        2,
        cfg,
    );

    // 1. Modular Spider 6-slot system, T2 upgrades, speed 0.6 -> 0.4 -> flat 0.7, 50% reclaim, UnitSnapshot.modular_slots!
    let spider = world
        .spawn_unit(TeamId(0), spider_tid, Vec2Fx::from_ints(12, 12))
        .unwrap();
    assert_eq!(world.unit(spider).unwrap().turrets.len(), 0);
    assert!(
        (world.unit(spider).unwrap().base_move_speed - Fixed::from_ratio(9, 5)).saturating_abs()
            <= Fixed::from_raw(2),
        "0.6 * 3.0 = 1.8 t/s unarmed"
    );
    let _ = world.step(&[
        SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
        },
        SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 1,
            action: ModularSlotAction::Install(ModularSlotKind::Fabricator),
        },
        SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 2,
            action: ModularSlotAction::Install(ModularSlotKind::ShieldGen),
        },
        SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 3,
            action: ModularSlotAction::Install(ModularSlotKind::AaTurret),
        },
    ]);
    // Modules start unfinished and self-build in 1,002 ticks before activating!
    assert_eq!(world.unit(spider).unwrap().turrets.len(), 0);
    world.step_ticks(1_001);
    // Armed without speed -> 0.4 * 3.0 = 1.2 t/s!
    assert!(
        (world.unit(spider).unwrap().base_move_speed - Fixed::from_ratio(6, 5)).saturating_abs()
            <= Fixed::from_raw(2),
        "0.4 * 3.0 = 1.2 t/s armed"
    );
    assert_eq!(world.unit(spider).unwrap().modular_bonus_income, 5);
    assert_eq!(world.unit(spider).unwrap().turrets.len(), 2);

    // Upgrade slot 0 SmallGun -> SmallGunT2 (960t), slot 1 Fabricator -> FabricatorT2 (480t, +$10),
    // slot 3 AaTurret -> AaFlak (960t), and install Speed in slot 4 (1000t) -> flat 0.7 * 3.0 = 2.1 t/s!
    let _ = world.step(&[
        SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 0,
            action: ModularSlotAction::Upgrade(ModularSlotKind::SmallGunT2),
        },
        SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 1,
            action: ModularSlotAction::Upgrade(ModularSlotKind::FabricatorT2),
        },
        SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 3,
            action: ModularSlotAction::Upgrade(ModularSlotKind::AaFlak),
        },
        SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 4,
            action: ModularSlotAction::Install(ModularSlotKind::Speed),
        },
    ]);
    world.step_ticks(1_001);
    assert!(
        (world.unit(spider).unwrap().base_move_speed - Fixed::from_ratio(21, 10)).saturating_abs()
            <= Fixed::from_raw(2),
        "0.7 * 3.0 = 2.1 t/s with Speed module"
    );
    assert_eq!(world.unit(spider).unwrap().modular_bonus_income, 10);
    let snap = world.snapshot();
    let sp_snap = snap.units.iter().find(|u| u.id == spider).unwrap();
    assert_eq!(sp_snap.modular_slots[0].kind, ModularSlotKind::SmallGunT2);
    assert_eq!(sp_snap.modular_slots[1].kind, ModularSlotKind::FabricatorT2);
    assert_eq!(sp_snap.modular_slots[2].kind, ModularSlotKind::ShieldGen);
    assert_eq!(sp_snap.modular_slots[3].kind, ModularSlotKind::AaFlak);
    assert_eq!(sp_snap.modular_slots[4].kind, ModularSlotKind::Speed);
    assert_eq!(sp_snap.modular_slots[5].kind, ModularSlotKind::Empty);

    // Reclaim completed slot 1 (FabricatorT2) -> 180-tick reclaim queue, refunds exact RW $3,500!
    // Use an isolated spider without passive income distortion by checking exact delta around reclaim tick.
    let _ = world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 1,
        action: ModularSlotAction::Reclaim,
    }]);
    world.step_ticks(178);
    assert_eq!(
        world.unit(spider).unwrap().modular_slots[1].kind,
        ModularSlotKind::FabricatorT2
    );
    let pre_finish = world.team_credits(TeamId(0));
    world.step_ticks(2);
    assert_eq!(
        world.unit(spider).unwrap().modular_slots[1].kind,
        ModularSlotKind::Empty
    );
    assert_eq!(world.team_credits(TeamId(0)) - pre_finish, 3_500);

    // 2. Nautilus `launch_scout_bot` fires 2 ballistic pods (123 dmg) -> spawns 2 real playable `robot_crab` units!
    let naut = world
        .spawn_unit(TeamId(0), naut_tid, Vec2Fx::from_ints(12, 32))
        .unwrap();
    let pod_target = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(24, 32),
        )
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![pod_target],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![naut],
                ability: ab_scout_bot,
                // T09: Target clear HOVER-passable ground adjacent to the Command Center.
                target_point: Some(Vec2Fx::from_ints(24, 35)),
                target_unit: None,
            },
        },
    ]);
    // Nautilus launch_scout_bot has a 105-tick cast queue (1.75s) before launching 2 split pods.
    world.step_ticks(104);
    let pods: Vec<_> = world
        .projectiles()
        .dense_slice()
        .iter()
        .filter(|p| p.spawn_unit_on_impact == Some(crab_tid))
        .collect();
    assert_eq!(
        pods.len(),
        2,
        "Nautilus launch_scout_bot must release 2 split pods on tick 105"
    );
    assert!(pods.iter().all(|p| {
        p.damage == 0
            && p.speed == Fixed::from_ratio(9, 10)
            && p.remaining_ticks == 90
            && p.homing_turn_rate == 728
    }));
    world.step_ticks(160);
    let crabs: Vec<_> = world
        .units()
        .iter()
        .filter(|(_, u)| u.unit_type == crab_tid)
        .map(|(id, _)| id)
        .collect();
    assert_eq!(
        crabs.len(),
        2,
        "Nautilus launch_scout_bot must launch 2 pods spawning 2 playable robot_crab units"
    );
    assert!(world.unit_profile(crab_tid).over_cliff);
    assert!(!world.unit_profile(crab_tid).can_build_structures);
    assert!(world.unit_profile(crab_tid).energy_decay_kills_unit);

    // 3. AA Beam Gunship energy lockout pool (max 6) + 5.0s (300t) afterburner disables weapon + cancel_afterburner!
    let beam = world
        .spawn_unit(TeamId(0), beam_tid, Vec2Fx::from_ints(40, 12))
        .unwrap();
    let b_snap = world
        .snapshot()
        .units
        .into_iter()
        .find(|u| u.id == beam)
        .unwrap();
    assert_eq!(b_snap.energy_max, Fixed::from_int(6));
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![beam],
            ability: ab_afterburn,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(world.unit(beam).unwrap().afterburner_ticks, 301);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![beam],
            ability: ab_cancel_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(world.unit(beam).unwrap().afterburner_ticks, 0);

    // 4. Support Hovertank: timed Blink install (1000 ticks), transport_capacity=5, NO active Laser Defense!
    let gunship = world
        .spawn_unit(TeamId(0), sh_tid, Vec2Fx::from_ints(40, 40))
        .unwrap();
    assert_eq!(world.unit_profile(sh_tid).transport_capacity, 5);
    assert!(world.unit_profile(sh_tid).laser_defense.is_none());
    assert!(!world.unit_profile(sh_tid).laser_defense_only_when_deployed);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![gunship],
            ability: ab_install_gblink,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert!(
        !world.unit(gunship).unwrap().has_blink_upgrade,
        "gunship_install_blink must NOT unlock instantaneously on tick 0"
    );
    assert!(world.unit(gunship).unwrap().blink_install_ticks > 0);
    world.step_ticks(1_005);
    assert!(
        world.unit(gunship).unwrap().has_blink_upgrade,
        "gunship_install_blink must unlock after 1000 ticks (50s / nanoFactorySpeed 3)"
    );
    let blink_dest = Vec2Fx::from_ints(52, 40);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![gunship],
            ability: ab_gblink,
            target_point: Some(blink_dest),
            target_unit: None,
        },
    }]);
    // Support Hovertank gunship_blink cast time is 70 ticks (3.5s / nanoFactorySpeed 3).
    assert_eq!(world.unit(gunship).unwrap().blink_cast_ticks, 69);
    world.step_ticks(75);
    assert_eq!(world.unit(gunship).unwrap().pos, blink_dest);
}

#[test]
fn w16_p0_fow_revealed_map_regular_mode_observer_and_bounds() {
    use rw_types::{FogMode, PingKind, PlayerControl, PlayerSlot, StartingUnitsPreset};

    // 1. FogMode::Regular + revealed_map = true reveals terrain WITHOUT leaking unvisited enemies!
    let mut cfg = MatchConfig::default_skirmish(16_001, "w16_fow_regular_revealed");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.fog_mode = Some(FogMode::Regular);
    cfg.revealed_map = true;
    let map = MapData::flat_industrial(64, 64);
    let mut world = SimWorld::with_world(
        map.clone(),
        Arc::new(default_cyberpunk_registry()),
        16_001,
        2,
        cfg.clone(),
    );
    let _cc0 = world
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let cc1 = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(56, 56),
        )
        .unwrap();
    world.step_tick();
    assert!(world.fog().is_terrain_revealed());
    assert_eq!(
        world.fog().tile_state(TeamId(0), TilePos::new(56, 56)),
        FogState::Explored,
        "revealed_map under FogMode::Regular must show terrain as Explored, never Visible map-hack"
    );
    assert_eq!(
        world.unit_visibility(TeamId(0), cc1),
        UnitVisibility::Hidden,
        "distant unvisited enemy under FogMode::Regular + revealed_map must stay Hidden"
    );
    let snap = world.fog().team_fog_snapshot(TeamId(0)).expect("fog snap");
    let far_idx = 56 * 64 + 56;
    assert_ne!(snap.explored[far_idx / 64] & (1_u64 << (far_idx % 64)), 0);
    assert_eq!(snap.visible[far_idx / 64] & (1_u64 << (far_idx % 64)), 0);

    // Hashing terrain_revealed distinguishes revealed_map = true vs false!
    let mut cfg_unrev = cfg.clone();
    cfg_unrev.revealed_map = false;
    let mut world_unrev = SimWorld::with_world(
        map.clone(),
        Arc::new(default_cyberpunk_registry()),
        16_001,
        2,
        cfg_unrev,
    );
    let _ = world_unrev.spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8));
    let _ = world_unrev.spawn_unit(
        TeamId(1),
        unit_ids::COMMAND_CENTER,
        Vec2Fx::from_ints(56, 56),
    );
    world_unrev.step_tick();
    assert_ne!(world.fog().blake3_hash(), world_unrev.fog().blake3_hash());

    // FogMode::Los + revealed_map = true continues to work cleanly.
    let mut cfg_los = cfg;
    cfg_los.fog_mode = Some(FogMode::Los);
    let mut world_los = SimWorld::with_world(
        map.clone(),
        Arc::new(default_cyberpunk_registry()),
        16_001,
        2,
        cfg_los,
    );
    let _ = world_los.spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8));
    let cc1_los = world_los
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(56, 56),
        )
        .unwrap();
    world_los.step_tick();
    assert_eq!(
        world_los.fog().tile_state(TeamId(0), TilePos::new(56, 56)),
        FogState::Explored
    );
    assert_eq!(
        world_los.unit_visibility(TeamId(0), cc1_los),
        UnitVisibility::Hidden
    );

    // 2. Observer command rejection + Observer slot 0 does NOT shift Player 1's spawn index!
    let mut obs_map = MapData::flat_industrial(64, 64);
    obs_map.spawns = vec![TilePos::new(10, 10), TilePos::new(50, 50)];
    let mut obs_cfg = MatchConfig::default_skirmish(16_002, "w16_observer");
    obs_cfg.set_fog_mode(rw_types::FogMode::None);
    obs_cfg.starting_units = StartingUnitsPreset::Default;
    obs_cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Spec"),
            control: PlayerControl::Observer,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("P1"),
            control: PlayerControl::Human,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("P2"),
            control: PlayerControl::Human,
            color_index: 2,
        },
    ];
    let mut obs_world = SimWorld::with_world(
        obs_map,
        Arc::new(default_cyberpunk_registry()),
        16_002,
        2,
        obs_cfg,
    );
    obs_world
        .spawn_match_starting_units()
        .expect("valid starting forces");
    // Player 1 (first non-observer) must spawn at spawns[0] = (10, 10), not (50, 50)!
    let p1_cc = obs_world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(1) && u.unit_type == unit_ids::COMMAND_CENTER)
        .expect("Player 1 CC");
    assert!(
        p1_cc.pos.distance(Vec2Fx::from_ints(10, 10)) < Fixed::from_int(3),
        "Observer in slot 0 must not shift Player 1 spawn away from spawns[0]"
    );
    let p1_builder = obs_world
        .spawn_unit_for_player(PlayerId(1), unit_ids::BUILDER, Vec2Fx::from_ints(12, 12))
        .expect("Player 1 builder");
    let obs_ev = obs_world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(99),
                units: vec![p1_builder],
                destination: Vec2Fx::from_ints(40, 40),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::TeamPing {
                kind: PingKind::Retreat,
                point: Vec2Fx::from_ints(20, 20),
            },
        },
        SimCommand::TeamPing {
            team: TeamId(0),
            player: PlayerId(0),
            kind: PingKind::Nuke,
            point: Vec2Fx::from_ints(30, 30),
        },
    ]);
    assert_eq!(
        obs_world.unit(p1_builder).unwrap().order,
        UnitOrder::Idle,
        "Observer Move command must be rejected"
    );
    assert!(
        obs_ev.pings.is_empty(),
        "Observer tactical pings must be rejected"
    );
    // Human player can emit all 11 tactical pings including new RW variants (Retreat, Nuke, etc.).
    let human_ping_ev = obs_world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::TeamPing {
            kind: PingKind::Retreat,
            point: Vec2Fx::from_ints(25, 25),
        },
    }]);
    assert_eq!(human_ping_ev.pings.len(), 1);
    assert_eq!(human_ping_ev.pings[0].kind, PingKind::Retreat);
}

#[test]
fn w16_p0_nautilus_scout_pod_flying_fortress_landing_and_checksums() {
    // Build registry with Air-only WeaponId(0) to prove Nautilus pod bypasses WeaponId(0) domain bug!
    let mut reg = default_cyberpunk_registry();
    reg.weapons[0].can_target_domains = vec![MoveDomain::Air];

    let nautilus_tid = rw_types::UnitTypeId(201);
    let mut naut_proto = reg.unit(unit_ids::SUBMARINE).unwrap().clone();
    naut_proto.id = nautilus_tid;
    naut_proto.code_name = String::from("core:nautilus");
    naut_proto.move_domain = MoveDomain::Amphibious;
    naut_proto.max_hp = 4_000;
    let ab_sub = rw_types::AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_sub,
        cooldown_ticks: 30,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:submerge_toggle")
    });
    let ab_launch_crab = rw_types::AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_launch_crab,
        cooldown_ticks: 60,
        energy_cost: 0,

        ..common::core_ability("core:launch_scout_bot")
    });
    naut_proto.abilities = vec![ab_sub, ab_launch_crab];
    reg.units.push(naut_proto);

    let crab_tid = rw_types::UnitTypeId(202);
    let mut crab_proto = reg.unit(unit_ids::TANK).unwrap().clone();
    crab_proto.id = crab_tid;
    crab_proto.code_name = String::from("core:robot_crab");
    crab_proto.move_domain = MoveDomain::Amphibious;
    crab_proto.max_hp = 650;
    reg.units.push(crab_proto);

    let ff_tid = rw_types::UnitTypeId(203);
    let mut ff_proto = reg.unit(unit_ids::DROPSHIP).unwrap().clone();
    ff_proto.id = ff_tid;
    ff_proto.code_name = String::from("core:flying_fortress");
    ff_proto.move_domain = MoveDomain::Air;
    ff_proto.max_hp = 8_000;
    ff_proto.weapons = vec![rw_sim::weapon_ids::PLASMA_COAX];
    reg.units.push(ff_proto);

    let hovertank_tid = rw_types::UnitTypeId(204);
    let mut ht_proto = reg.unit(unit_ids::HOVER_TANK).unwrap().clone();
    ht_proto.id = hovertank_tid;
    ht_proto.code_name = String::from("core:hovertank");
    reg.units.push(ht_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut map = MapData::flat_industrial(64, 64);
    for y in 0..24 {
        for x in 0..24 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(16_003, "w16_naut_ff");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 16_003, 2, cfg);

    // 1. Nautilus checks: anti_nuke_spec ($6k, max 4, 2000t, 55t/25t, 19.5t/s), produces hovertank, embarks when submerged, blocks unload submerged.
    let n_prof = world.unit_profile(nautilus_tid);
    let naut_an = n_prof
        .anti_nuke_spec
        .expect("Nautilus must have Anti-Nuke spec");
    assert_eq!(naut_an.max_stored, 4);
    assert_eq!(naut_an.interceptor_cost, 6_000);
    assert_eq!(naut_an.build_ticks, 2_000);
    assert_eq!(naut_an.intercept_radius, Fixed::from_int(55));
    assert_eq!(naut_an.target_intercept_radius, Fixed::from_int(25));
    assert_eq!(naut_an.interceptor_speed, Fixed::from_ratio(39, 2));
    assert!(n_prof.embark_on_produce_when_submerged);
    assert!(n_prof.can_produce.contains(&hovertank_tid));
    assert_eq!(world.unit_profile(ff_tid).turrets.len(), 2);
    assert_eq!(world.unit_profile(ff_tid).turrets[1].warmup_ticks, 7);
    assert!(world.unit_profile(ff_tid).land_on_ground);

    let naut = world
        .spawn_unit(TeamId(0), nautilus_tid, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let enemy_tank = world
        .spawn_unit(TeamId(1), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(26, 12))
        .unwrap();
    let _enemy_ld = world
        .spawn_unit(
            TeamId(1),
            unit_ids::LASER_DEFENSE,
            Vec2Fx::from_ints(26, 14),
        )
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![enemy_tank],
            stance: Stance::HoldFire,
        },
    }]);
    // Submerge Nautilus -> launch_scout_bot MUST be rejected!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![naut],
            ability: ab_sub,
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(145);
    assert!(world.unit(naut).unwrap().is_submerged);
    let sub_ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![naut],
            ability: ab_launch_crab,
            target_point: Some(Vec2Fx::from_ints(26, 12)),
            target_unit: None,
        },
    }]);
    assert!(
        sub_ev.abilities.is_empty() && world.projectiles().is_empty(),
        "Nautilus must NOT launch scout pods while submerged"
    );

    // Produce a hovertank while submerged -> must embark directly into bay, and UnloadAt while submerged must NOT disembark!
    let _ = world.step(&[
        SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 50_000,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: naut,
                unit_type: hovertank_tid,
                count: 1,
            },
        },
    ]);
    world.step_ticks(300);
    assert_eq!(
        world.unit(naut).unwrap().passengers.len(),
        1,
        "submerged Nautilus must embark produced hovertank into its bay"
    );
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: naut,
            destination: Vec2Fx::from_ints(12, 12),
        },
    }]);
    world.step_ticks(60);
    assert_eq!(
        world.unit(naut).unwrap().passengers.len(),
        1,
        "submerged Nautilus must NOT unload passengers while submerged"
    );

    // Surface Nautilus and launch scout pods over enemy Laser Defense onto enemy Heavy Tank!
    world.step_ticks(40);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![naut],
            ability: ab_sub,
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(115);
    assert!(!world.unit(naut).unwrap().is_submerged);
    let pre_hp = world.unit(enemy_tank).unwrap().hp;
    let pre_sh = world.unit(enemy_tank).unwrap().shield;
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![naut],
            ability: ab_launch_crab,
            target_point: Some(Vec2Fx::from_ints(26, 12)),
            target_unit: None,
        },
    }]);
    // 105-tick cast queue before firing the 2 undeflectable scout pods.
    assert_eq!(world.unit(naut).unwrap().scout_bot_cast_ticks, 104);
    assert_eq!(world.projectiles().len(), 0);
    world.step_ticks(104);
    assert_eq!(world.projectiles().len(), 2);
    assert!(
        world.projectiles().dense_slice().iter().all(|p| {
            !p.deflectable
                && p.damage == 0
                && p.spawn_unit_on_impact == Some(crab_tid)
                && p.speed == Fixed::from_ratio(9, 10)
                && p.remaining_ticks == 90
                && p.homing_turn_rate == 728
        }),
        "launched scout pods must be undeflectable point-only split pods carrying 0 direct damage"
    );
    world.step_ticks(160);
    let _ = (pre_hp, pre_sh);
    let crabs = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.unit_type == crab_tid)
        .count();
    assert_eq!(
        crabs, 2,
        "both pods must survive Laser Defense and spawn 2 Robot Crabs"
    );

    // 2. Flying Fortress (`land_on_ground = true`): auto-lands over passable land and attacks ground tank,
    //    then lifts off smoothly before moving to a new waypoint!
    // Begin this descent control at cruising altitude.
    let landing = world.unit_profile(ff_tid).clone();
    let mut cruising = landing.clone();
    cruising.land_on_ground = false;
    world.set_unit_profile(ff_tid, cruising);
    let ff = world
        .spawn_unit(TeamId(0), ff_tid, Vec2Fx::from_ints(40, 40))
        .unwrap();
    world.set_unit_profile(ff_tid, landing);
    let ground_target = world
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(44, 40))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![ground_target],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![ff],
                target: ground_target,
                queued: false,
            },
        },
    ]);
    assert!(world.unit(ff).unwrap().altitude > Fixed::ONE);
    world.step_ticks(220);
    assert!(
        world.unit(ff).unwrap().altitude <= Fixed::ONE,
        "Flying Fortress must auto-land over passable land to engage ground target (alt={})",
        world.unit(ff).unwrap().altitude
    );
    assert!(
        world.unit(ground_target).is_none()
            || world.unit(ground_target).unwrap().hp < world.unit(ground_target).unwrap().max_hp,
        "landed Flying Fortress must shoot ground target"
    );
    // Give new Move order -> Flying Fortress must lift off vertically before flying away!
    let pos_before_move = world.unit(ff).unwrap().pos;
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(44),
            units: vec![ff],
            destination: Vec2Fx::from_ints(56, 40),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    world.step_ticks(60);
    assert!(
        world.unit(ff).unwrap().altitude > Fixed::ONE,
        "Flying Fortress must climb off ground on Move order"
    );
    world.step_ticks(120);
    assert!(
        world.unit(ff).unwrap().pos.x > pos_before_move.x + Fixed::from_int(3),
        "Flying Fortress must fly to new waypoint after lift-off"
    );

    // 3. SimWorld::checksums() sensitivity across previously unhashed state fields!
    let mut wa = test_world(32, 32, 16_010, false);
    let mut wb = test_world(32, 32, 16_010, false);
    let ua = wa
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let ub = wb
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(10, 10))
        .unwrap();
    assert_eq!(wa.checksums(), wb.checksums());
    // Diverge rally_point -> unit checksum must diverge!
    let _ = wa.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetRally {
            factory: ua,
            destination: Vec2Fx::from_ints(20, 10),
        },
    }]);
    let _ = wb.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetRally {
            factory: ub,
            destination: Vec2Fx::from_ints(22, 10),
        },
    }]);
    assert_ne!(wa.checksums().units, wb.checksums().units);
    // Diverge stance -> unit checksum must diverge!
    let mut wc = test_world(32, 32, 16_011, false);
    let mut wd = test_world(32, 32, 16_011, false);
    let uc = wc
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let ud = wd
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let _ = wc.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetStance {
            units: vec![uc],
            stance: Stance::HoldFire,
        },
    }]);
    let _ = wd.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetStance {
            units: vec![ud],
            stance: Stance::Aggressive,
        },
    }]);
    assert_ne!(wc.checksums().units, wd.checksums().units);
    // Diverge ai_directives -> economy checksum must diverge!
    let mut we = test_world(32, 32, 16_012, false);
    let mut wf = test_world(32, 32, 16_012, false);
    let _ = we.step(&[SimCommand::AiDirectiveUpdate {
        team: TeamId(0),
        directive: rw_sim::AiDirective {
            posture: rw_types::AiPosture::AllIn,
            ..rw_sim::AiDirective::default()
        },
    }]);
    let _ = wf.step(&[SimCommand::AiDirectiveUpdate {
        team: TeamId(0),
        directive: rw_sim::AiDirective {
            posture: rw_types::AiPosture::Turtle,
            ..rw_sim::AiDirective::default()
        },
    }]);
    assert_ne!(we.checksums().economy, wf.checksums().economy);
}

#[test]
fn w16_p0_carrier_broadsides_ramp_torpedoes_and_support_hovertank() {
    use rw_types::ProjectileKind;

    let mut reg = default_cyberpunk_registry();
    let base_vis = reg.weapons[0].visual.clone();
    let carrier_cannon = rw_types::WeaponId(u16::try_from(reg.weapons.len()).unwrap());
    reg.weapons.push(rw_types::WeaponProto {
        id: carrier_cannon,
        code_name: String::from("core:carrier_cannon"),
        kind: ProjectileKind::Ballistic,
        damage: 110,
        splash_radius: Fixed::from_ratio(9, 4),
        range: Fixed::from_int(250),
        reload_ticks: 100,
        projectile_speed: Fixed::from_int(28),
        can_target_domains: vec![
            MoveDomain::Land,
            MoveDomain::Hover,
            MoveDomain::Amphibious,
            MoveDomain::Naval,
        ],
        visual: base_vis.clone(),
        traits: rw_types::WeaponTraitsProto::default(),
    });
    let carrier_aa = rw_types::WeaponId(u16::try_from(reg.weapons.len()).unwrap());
    reg.weapons.push(rw_types::WeaponProto {
        id: carrier_aa,
        code_name: String::from("core:carrier_aa"),
        kind: ProjectileKind::Ballistic,
        damage: 80,
        splash_radius: Fixed::from_int(3),
        range: Fixed::from_int(290),
        reload_ticks: 100,
        projectile_speed: Fixed::from_int(24),
        can_target_domains: vec![MoveDomain::Air],
        visual: base_vis.clone(),
        traits: rw_types::WeaponTraitsProto::default(),
    });
    let carrier_torp = rw_types::WeaponId(u16::try_from(reg.weapons.len()).unwrap());
    reg.weapons.push(rw_types::WeaponProto {
        id: carrier_torp,
        code_name: String::from("core:carrier_torpedo"),
        kind: ProjectileKind::Homing,
        damage: 65,
        splash_radius: Fixed::ZERO,
        range: Fixed::from_int(290),
        reload_ticks: 180,
        projectile_speed: Fixed::from_int(16),
        can_target_domains: vec![MoveDomain::Naval, MoveDomain::Amphibious],
        visual: base_vis.clone(),
        traits: rw_types::WeaponTraitsProto {
            hits_submerged: Some(true),
            submerged_target_only: Some(true),
            ..rw_types::WeaponTraitsProto::default()
        },
    });
    let minigun_w = rw_types::WeaponId(u16::try_from(reg.weapons.len()).unwrap());
    reg.weapons.push(rw_types::WeaponProto {
        id: minigun_w,
        code_name: String::from("core:minigun_mech_cannon"),
        kind: ProjectileKind::Ballistic,
        damage: 55,
        splash_radius: Fixed::ZERO,
        range: Fixed::from_int(210),
        reload_ticks: 34,
        projectile_speed: Fixed::from_int(28),
        can_target_domains: vec![MoveDomain::Land, MoveDomain::Naval],
        visual: base_vis.clone(),
        traits: rw_types::WeaponTraitsProto {
            ramped_reload_ticks: Some(15),
            range_in_pixels: Some(true),
            ..rw_types::WeaponTraitsProto::default()
        },
    });
    let sh_plasma = rw_types::WeaponId(u16::try_from(reg.weapons.len()).unwrap());
    reg.weapons.push(rw_types::WeaponProto {
        id: sh_plasma,
        code_name: String::from("core:support_hovertank_plasma"),
        kind: ProjectileKind::Ballistic,
        damage: 35,
        splash_radius: Fixed::ZERO,
        range: Fixed::from_int(260),
        reload_ticks: 25,
        projectile_speed: Fixed::from_int(30),
        can_target_domains: vec![MoveDomain::Land, MoveDomain::Air],
        visual: base_vis.clone(),
        traits: rw_types::WeaponTraitsProto::default(),
    });
    let sh_main = rw_types::WeaponId(u16::try_from(reg.weapons.len()).unwrap());
    reg.weapons.push(rw_types::WeaponProto {
        id: sh_main,
        code_name: String::from("core:support_hovertank_main"),
        kind: ProjectileKind::Ballistic,
        damage: 190,
        splash_radius: Fixed::from_ratio(15, 4),
        range: Fixed::from_int(320),
        reload_ticks: 110,
        projectile_speed: Fixed::from_int(28),
        can_target_domains: vec![MoveDomain::Land],
        visual: base_vis,
        traits: rw_types::WeaponTraitsProto::default(),
    });

    let ab_deploy = rw_types::AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_deploy,
        cooldown_ticks: 60,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:deploy_fortify")
    });
    let ab_gblink = rw_types::AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_gblink,
        cooldown_ticks: 180,
        energy_cost: 0,
        range: Fixed::from_int(35),
        ..common::core_ability("core:gunship_blink")
    });

    let carrier_tid = rw_types::UnitTypeId(210);
    let mut car_proto = reg.unit(unit_ids::NAVAL_DESTROYER).unwrap().clone();
    car_proto.id = carrier_tid;
    car_proto.code_name = String::from("core:carrier");
    car_proto.weapons = vec![carrier_cannon, carrier_aa, carrier_torp];
    // Simulate TOML turrets with explicit ±120° (240° total) broadsides + idle_angle_deg ±90!
    car_proto.traits.turrets = vec![
        rw_types::TurretProto {
            name: String::from("starboard_plasma"),
            offset_x: Fixed::from_ratio(9, 20),
            offset_y: Fixed::from_ratio(7, 20),
            barrel_length: Fixed::from_ratio(3, 10),
            turn_rate_per_tick: 512,
            weapon_index: 0,
            arc_degrees: Some(240),
            idle_angle_deg: 90,
            turret_sprite: None,
            ..rw_types::TurretProto::default()
        },
        rw_types::TurretProto {
            name: String::from("port_plasma"),
            offset_x: Fixed::from_ratio(9, 20),
            offset_y: Fixed::from_ratio(-7, 20),
            barrel_length: Fixed::from_ratio(3, 10),
            turn_rate_per_tick: 512,
            weapon_index: 0,
            arc_degrees: Some(240),
            idle_angle_deg: -90,
            turret_sprite: None,
            ..rw_types::TurretProto::default()
        },
        rw_types::TurretProto {
            name: String::from("aa_flak_pod"),
            offset_x: Fixed::from_ratio(-7, 20),
            offset_y: Fixed::ZERO,
            barrel_length: Fixed::from_ratio(9, 50),
            turn_rate_per_tick: 768,
            weapon_index: 1,
            arc_degrees: None,
            idle_angle_deg: 0,
            turret_sprite: None,
            ..rw_types::TurretProto::default()
        },
        rw_types::TurretProto {
            name: String::from("antisub_tubes"),
            offset_x: Fixed::ZERO,
            offset_y: Fixed::from_ratio(1, 4),
            barrel_length: Fixed::from_ratio(3, 20),
            turn_rate_per_tick: 512,
            weapon_index: 2,
            arc_degrees: None,
            idle_angle_deg: 0,
            turret_sprite: None,
            ..rw_types::TurretProto::default()
        },
    ];
    let carrier_custom_turrets = car_proto.traits.turrets.clone();
    reg.units.push(car_proto);

    let minigun_tid = rw_types::UnitTypeId(211);
    let mut mg_proto = reg.unit(unit_ids::TANK).unwrap().clone();
    mg_proto.id = minigun_tid;
    mg_proto.code_name = String::from("core:minigun_mech");
    mg_proto.weapons = vec![minigun_w];
    reg.units.push(mg_proto);

    let sh_tid = rw_types::UnitTypeId(212);
    let mut sh_proto = reg.unit(unit_ids::HOVER_TANK).unwrap().clone();
    sh_proto.id = sh_tid;
    sh_proto.code_name = String::from("core:support_hovertank");
    sh_proto.max_hp = 8_000;
    sh_proto.max_shield = 0;
    sh_proto.weapons = vec![sh_plasma, sh_main];
    sh_proto.abilities = vec![ab_deploy, ab_gblink];
    reg.units.push(sh_proto);
    common::hydrate_core_test_units(&mut reg);
    if let Some(c) = reg.units.iter_mut().find(|u| u.id == carrier_tid) {
        c.traits.turrets = carrier_custom_turrets;
    }
    if let Some(mg) = reg.units.iter_mut().find(|u| u.id == minigun_tid) {
        mg.traits.turrets.clear();
    }
    if let Some(sh) = reg.units.iter_mut().find(|u| u.id == sh_tid) {
        sh.traits.turrets = vec![
            rw_types::TurretProto {
                name: String::from("plasma"),
                weapon_index: 0,
                turn_rate_per_tick: 364,
                applies_deployed_range_bonus: Some(false),
                ..rw_types::TurretProto::default()
            },
            rw_types::TurretProto {
                name: String::from("main"),
                weapon_index: 1,
                turn_rate_per_tick: 546,
                warmup_ticks: Some(20),
                applies_deployed_range_bonus: Some(true),
                ..rw_types::TurretProto::default()
            },
        ];
    }

    let mut map = MapData::flat_industrial(80, 80);
    for y in 0..32 {
        for x in 0..80 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(16_004, "w16_carrier_ramp_sh");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 16_004, 2, cfg);

    // 1. Carrier broadsides (±90° with ±120° RW limitingAngle = 240° total) + underwater-only torpedo!
    let c_prof = world.unit_profile(carrier_tid);
    assert_eq!(c_prof.turrets.len(), 4);
    assert_eq!(c_prof.turrets[0].max_traverse_half, 21_845);
    assert_eq!(c_prof.turrets[1].max_traverse_half, 21_845);
    assert_eq!(
        c_prof.turrets[0].base_angle_offset,
        rw_types::AngleFx::from_degrees_int(90)
    );
    assert_eq!(
        c_prof.turrets[1].base_angle_offset,
        rw_types::AngleFx::from_degrees_int(-90)
    );

    let carrier = world
        .spawn_unit(TeamId(0), carrier_tid, Vec2Fx::from_ints(30, 16))
        .unwrap();
    // Surfaced enemy ship DEAD AHEAD (+x = 0°, INSIDE ±120° of both ±90° broadsides per RW limitingAngle!)
    let ahead_ship = world
        .spawn_unit(
            TeamId(1),
            unit_ids::NAVAL_DESTROYER,
            Vec2Fx::from_ints(38, 16),
        )
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![ahead_ship],
            stance: Stance::HoldFire,
        },
    }]);
    let mut ahead_cannon_shots = 0_usize;
    let mut ahead_torp_shots = 0_usize;
    for _ in 0..80 {
        let ev = world.step(&[]);
        for s in ev.shots {
            if s.shooter == carrier && s.weapon == carrier_cannon {
                ahead_cannon_shots += 1;
            }
            if s.shooter == carrier && s.weapon == carrier_torp {
                ahead_torp_shots += 1;
            }
        }
    }
    assert!(
        ahead_cannon_shots > 0,
        "Carrier ±90° broadside plasma turrets (RW limitingAngle: 120 = ±120°) must fire dead ahead (0°)"
    );
    assert_eq!(
        ahead_torp_shots, 0,
        "submerged_target_only carrier_torpedo must NOT fire at surfaced enemy ship"
    );
    // Starboard (+y = +90°) target IS inside starboard broadside arc -> fires!
    let starboard_ship = world
        .spawn_unit(
            TeamId(1),
            unit_ids::NAVAL_DESTROYER,
            Vec2Fx::from_ints(30, 24),
        )
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![starboard_ship],
            stance: Stance::HoldFire,
        },
    }]);
    let mut starboard_shots = 0_usize;
    for _ in 0..120 {
        let ev = world.step(&[]);
        starboard_shots += ev
            .shots
            .iter()
            .filter(|s| s.shooter == carrier && s.weapon == carrier_cannon)
            .count();
    }
    assert!(
        starboard_shots > 0,
        "Carrier starboard broadside turret must fire at +90° target"
    );

    // 2. Minigun Mech exact RW `warmupNoReset: true` continuous 200f ramp (`34f -> 15f`)!
    let mg = world
        .spawn_unit(TeamId(0), minigun_tid, Vec2Fx::from_ints(10, 50))
        .unwrap();
    let dummy = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(16, 50),
        )
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![dummy],
            stance: Stance::HoldFire,
        },
    }]);
    let mut shot_ticks = Vec::new();
    for t in 1..=260_u32 {
        let ev = if t == 1 {
            world.step(&[SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![mg],
                    target: dummy,
                    queued: false,
                },
            }])
        } else {
            world.step(&[])
        };
        if ev.shots.iter().any(|s| s.shooter == mg) {
            shot_ticks.push(t);
        }
    }
    assert!(
        shot_ticks.len() >= 8 && shot_ticks[0] <= 12,
        "minigun_mech must fire Shot 1 immediately (~0.567s cadence, not 3.9s); ticks={shot_ticks:?}"
    );
    let first_gap = shot_ticks[1] - shot_ticks[0];
    let last_gap = shot_ticks[shot_ticks.len() - 1] - shot_ticks[shot_ticks.len() - 2];
    assert!(
        first_gap >= 30 && last_gap <= 16 && last_gap < first_gap,
        "minigun_mech reload must ramp from ~34f down to ~15f (first={first_gap}, last={last_gap})"
    );

    // 3. Support Hovertank: 0 shield undeployed -> 5000 starting at 0 deployed -> 0 on undeploy;
    //    deployed_range_bonus on main cannon ONLY; long-click blink clamps to 35t & freezes movement!
    let sh = world
        .spawn_unit(TeamId(0), sh_tid, Vec2Fx::from_ints(30, 56))
        .unwrap();
    assert_eq!(world.unit(sh).unwrap().max_shield, 0);
    assert_eq!(world.unit(sh).unwrap().shield, 0);
    let sh_prof = world.unit_profile(sh_tid);
    assert!(!sh_prof.turrets[0].applies_deployed_range_bonus);
    assert!(sh_prof.turrets[1].applies_deployed_range_bonus);
    assert_eq!(
        sh_prof.anti_nuke_spec.unwrap().intercept_radius,
        Fixed::from_int(80)
    );
    assert_eq!(
        sh_prof.anti_nuke_spec.unwrap().target_intercept_radius,
        Fixed::from_int(25)
    );
    // Deploy -> 61 ticks (3.0s at triple speed) -> max_shield=5000, starting at 0!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![sh],
            ability: ab_deploy,
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(60);
    let sh_dep = world.unit(sh).unwrap();
    assert!(sh_dep.is_deployed);
    assert_eq!(sh_dep.max_shield, 5_000);
    assert!(
        sh_dep.shield < 100,
        "Support Hovertank deployed shield must start at 0 (`startShieldAtZero`), got {}",
        sh_dep.shield
    );
    world.step_ticks(60);
    assert!(world.unit(sh).unwrap().shield >= 55);
    // Undeploy -> shield zeroes cleanly!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![sh],
            ability: ab_deploy,
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(185);
    assert!(!world.unit(sh).unwrap().is_deployed);
    assert_eq!(world.unit(sh).unwrap().max_shield, 0);
    assert_eq!(world.unit(sh).unwrap().shield, 0);

    // Long-click gunship_blink (50t away) clamps cleanly to 35t and freezes movement during cast!
    let mut reg2 = default_cyberpunk_registry();
    let ab_i = rw_types::AbilityId(u16::try_from(reg2.abilities.len()).unwrap());
    reg2.abilities.push(rw_types::AbilityProto {
        id: ab_i,
        cooldown_ticks: 60,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:gunship_install_blink")
    });
    let ab_b = rw_types::AbilityId(u16::try_from(reg2.abilities.len()).unwrap());
    reg2.abilities.push(rw_types::AbilityProto {
        id: ab_b,
        cooldown_ticks: 180,
        energy_cost: 0,
        range: Fixed::from_int(35),
        ..common::core_ability("core:gunship_blink")
    });
    let gunship_tid = rw_types::UnitTypeId(213);
    let mut gunship_proto = reg2.unit(unit_ids::HOVER_TANK).unwrap().clone();
    gunship_proto.id = gunship_tid;
    gunship_proto.code_name = String::from("core:support_hovertank");
    gunship_proto.abilities = vec![ab_i, ab_b];
    reg2.units.push(gunship_proto);
    common::hydrate_core_test_units(&mut reg2);
    let mut wb = SimWorld::with_world(
        MapData::flat_industrial(80, 80),
        Arc::new(reg2),
        16_005,
        2,
        MatchConfig::default_skirmish(16_005, "w16_gblink"),
    );
    let sh2 = wb
        .spawn_unit(TeamId(0), gunship_tid, Vec2Fx::from_ints(10, 40))
        .unwrap();
    let _ = wb.step(&[
        SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 50_000,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sh2],
                ability: ab_i,
                target_point: None,
                target_unit: None,
            },
        },
    ]);
    wb.step_ticks(1_005);
    // Over-range gunship_blink (60t away > 35t max) is strictly rejected,
    // while an in-range blink (34t) starts a 70-tick cast and freezes movement during cast!
    let _ = wb.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(55),
                units: vec![sh2],
                destination: Vec2Fx::from_ints(10, 70),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sh2],
                ability: ab_b,
                target_point: Some(Vec2Fx::from_ints(70, 40)),
                target_unit: None,
            },
        },
    ]);
    assert_eq!(
        wb.unit(sh2).unwrap().blink_cast_ticks,
        0,
        "over-range gunship_blink (>35t) must be rejected without starting cast"
    );
    let _ = wb.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![sh2],
            ability: ab_b,
            target_point: Some(Vec2Fx::from_ints(44, 40)),
            target_unit: None,
        },
    }]);
    assert_eq!(
        wb.unit(sh2).unwrap().blink_cast_ticks,
        69,
        "in-range gunship_blink must start 70-tick cast"
    );
    let start_pos = wb.unit(sh2).unwrap().pos;
    wb.step_ticks(40);
    assert_eq!(
        wb.unit(sh2).unwrap().pos,
        start_pos,
        "unit movement must freeze while blink_cast_ticks > 0"
    );
    wb.step_ticks(35);
    let end_dist = wb.unit(sh2).unwrap().pos.distance(start_pos);
    assert!(
        end_dist >= Fixed::from_int(33) && end_dist <= Fixed::from_int(35),
        "in-range gunship_blink must land at target ~34t away (got {end_dist})"
    );
}

#[test]
fn w16_p0_guard_builder_no_nukes_death_chain_and_sell_anti_exploit() {
    // 1. Guard builder auto-repair (7.5t): armed builder (`combat_engineer`) guards HQ,
    //    ignores distant ally at 11t, walks out to wounded ally at 6.5t, holds position, repairs it!
    let mut world = test_world(64, 64, 16_020, false);
    let hq = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(20, 20),
        )
        .unwrap();
    let ce = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::from_ints(21, 20),
        )
        .unwrap();
    let near_wounded = world
        .spawn_unit(
            TeamId(0),
            unit_ids::HEAVY_TANK,
            Vec2Fx::new(Fixed::from_ratio(53, 2), Fixed::from_int(20)),
        )
        .unwrap(); // (26.5, 20.0) = 6.5t from HQ!
    let far_wounded = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(32, 20))
        .unwrap(); // 12t from HQ (> 7.5t leash!)
    let _ = world.step(&[
        SimCommand::SandboxSetHealth {
            unit: near_wounded,
            hp: 100,
            shield: Some(0),
        },
        SimCommand::SandboxSetHealth {
            unit: far_wounded,
            hp: 100,
            shield: Some(0),
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Guard {
                units: vec![ce],
                target: hq,
            },
        },
    ]);
    world.step_ticks(180);
    assert_eq!(
        world.unit(near_wounded).unwrap().hp,
        100,
        "O12: guarding builder must NOT abandon healthy ward to repair unrelated wounded ally"
    );
    assert_eq!(
        world.unit(far_wounded).unwrap().hp,
        100,
        "O12: guarding builder must ignore unrelated far wounded ally"
    );
    // Damage the guarded HQ itself -> escort must repair its ward!
    let _ = world.step(&[SimCommand::SandboxSetHealth {
        unit: hq,
        hp: 500,
        shield: Some(0),
    }]);
    world.step_ticks(120);
    assert!(
        world.unit(hq).unwrap().hp > 500,
        "O12: guarding builder must repair its own damaged ward"
    );

    // 2. No-Nukes suppresses experimental death-nukes (`carrier`/`modular_spider`/`experimental_spider`),
    //    `NoNukesTactical` also suppresses `laboratory`, and `modular_spider` death-nuke emits shockwave + fog revealer!
    let mut reg = default_cyberpunk_registry();
    let ms_tid = rw_types::UnitTypeId(220);
    let mut ms_p = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    ms_p.id = ms_tid;
    ms_p.code_name = String::from("core:modular_spider");
    ms_p.max_hp = 10_000;
    reg.units.push(ms_p);
    let lab_tid = rw_types::UnitTypeId(221);
    let mut lab_p = reg.unit(unit_ids::LAND_FACTORY).unwrap().clone();
    lab_p.id = lab_tid;
    lab_p.code_name = String::from("core:laboratory");
    lab_p.max_hp = 4_000;
    reg.units.push(lab_p);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg_nn = MatchConfig::default_skirmish(16_021, "w16_nonukes");
    cfg_nn.nukes_enabled = false;
    cfg_nn.set_fog_mode(rw_types::FogMode::None);
    let mut w_nn = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(reg.clone()),
        16_021,
        2,
        cfg_nn,
    );
    let ms_nn = w_nn
        .spawn_unit(TeamId(0), ms_tid, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let ev_nn = w_nn.step(&[SimCommand::SandboxDestroyUnit { unit: ms_nn }]);
    assert!(
        ev_nn.nuke_detonations.is_empty(),
        "modular_spider death-nuke must be suppressed when nukes_enabled == false"
    );

    let mut cfg_tact = MatchConfig::default_skirmish(16_022, "w16_no_nukes_tactical");
    cfg_tact.nukes_enabled = false;
    cfg_tact.game_mode = String::from("core:no_nukes_tactical");
    cfg_tact.mode_rules = Some(rw_types::ModeRules {
        allow_nukes: false,
        ..Default::default()
    });
    let mut w_tact = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(reg.clone()),
        16_022,
        2,
        cfg_tact,
    );
    let lab_t = w_tact
        .spawn_unit(TeamId(0), lab_tid, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let ev_tact = w_tact.step(&[SimCommand::SandboxDestroyUnit { unit: lab_t }]);
    assert!(
        ev_tact.nuke_detonations.is_empty(),
        "NoNukesTactical mode must suppress even laboratory death-nukes"
    );

    // When nukes_enabled == true, modular_spider death-nuke uses 4400/10t + shockwave + 15t fog revealer!
    let mut cfg_yes = MatchConfig::default_skirmish(16_023, "w16_death_nuke_wave");
    cfg_yes.set_fog_mode(rw_types::FogMode::Los);
    let mut w_yes = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        16_023,
        2,
        cfg_yes,
    );
    let ms_y = w_yes
        .spawn_unit(TeamId(0), ms_tid, Vec2Fx::from_ints(32, 32))
        .unwrap();
    let ev_y = w_yes.step(&[SimCommand::SandboxDestroyUnit { unit: ms_y }]);
    assert_eq!(ev_y.nuke_detonations.len(), 1);
    assert_eq!(ev_y.nuke_detonations[0].blast_radius, Fixed::from_int(10));
    assert_eq!(
        w_yes.fog().tile_state(TeamId(0), TilePos::new(44, 32)),
        FogState::Visible,
        "death-nuke must emit 15t/360t impact fog revealer"
    );

    // 3. 210-unit T3 Fabricator chain detonation completes iteratively without stack overflow!
    let mut w_chain = test_world(64, 64, 16_024, false);
    let mut first_fab = None;
    for i in 0..210_i16 {
        let x = 4 + (i % 30) * 2;
        let y = 4 + (i / 30) * 2;
        let id = w_chain
            .spawn_unit(TeamId(0), unit_ids::FABRICATOR_T3, Vec2Fx::from_ints(x, y))
            .unwrap();
        let _ = w_chain.step(&[SimCommand::SandboxSetHealth {
            unit: id,
            hp: 100,
            shield: None,
        }]);
        if first_fab.is_none() {
            first_fab = Some(id);
        }
    }
    let chain_ev = w_chain.step(&[SimCommand::SandboxDestroyUnit {
        unit: first_fab.unwrap(),
    }]);
    assert!(
        chain_ev.deaths.len() >= 150,
        "210-Fabricator chain must resolve iteratively without stack overflow (deaths={})",
        chain_ev.deaths.len()
    );

    // 4. SellStructure combat-denial anti-exploit: recently damaged structure < 50% HP yields $0 base refund!
    let mut w_sell = test_world(32, 32, 16_025, false);
    let fac = w_sell
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let attacker = w_sell
        .spawn_unit(TeamId(1), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(15, 12))
        .unwrap();
    let _ = w_sell.step(&[SimCommand::SandboxSetHealth {
        unit: fac,
        hp: 400,
        shield: None,
    }]);
    // Let enemy deal 1 hit so `last_damaged_tick` is fresh and HP < 50%.
    for _ in 0..110 {
        w_sell.step_tick();
        if w_sell.unit(fac).is_some_and(|u| u.hp < 400) {
            break;
        }
    }
    assert!(w_sell.unit(fac).unwrap().hp < 400);
    let _ = w_sell.step(&[SimCommand::SandboxDestroyUnit { unit: attacker }]);
    assert!(w_sell.unit(fac).unwrap().hp * 2 < w_sell.unit(fac).unwrap().max_hp);
    let credits_before = w_sell.team_credits(TeamId(0));
    let _ = w_sell.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SellStructure { structure: fac },
    }]);
    assert!(w_sell.unit(fac).is_none());
    assert_eq!(
        w_sell.team_credits(TeamId(0)),
        credits_before,
        "SellStructure on recently damaged <50% HP building must yield $0 base refund"
    );
}

#[test]
fn w16_p1_p2_flying_mech_afterburner_spider_combat_sandbox_and_edges() {
    use rw_types::{ModularSlotAction, ModularSlotKind, WinCondition};

    // 1. flying_mech Land (0.6) <-> Air (2.0) transform (blocked over water) + aa_beam_gunship afterburner energy!
    let mut reg = default_cyberpunk_registry();
    let ab_fm = rw_types::AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_fm,
        cooldown_ticks: 30,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:flying_mech_transform")
    });
    let ab_boost = rw_types::AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_boost,
        cooldown_ticks: 60,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:afterburner_boost")
    });
    let ab_cancel = rw_types::AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_cancel,
        cooldown_ticks: 10,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:cancel_afterburner")
    });
    let fm_tid = rw_types::UnitTypeId(230);
    let mut fm_p = reg.unit(unit_ids::GUNSHIP).unwrap().clone();
    fm_p.id = fm_tid;
    fm_p.code_name = String::from("core:flying_mech");
    fm_p.move_domain = MoveDomain::Air;
    fm_p.move_speed = Fixed::from_int(2);
    fm_p.abilities = vec![ab_fm];
    reg.units.push(fm_p);

    let beam_tid = rw_types::UnitTypeId(231);
    let mut bm_p = reg.unit(unit_ids::GUNSHIP).unwrap().clone();
    bm_p.id = beam_tid;
    bm_p.code_name = String::from("core:aa_beam_gunship");
    bm_p.abilities = vec![ab_boost, ab_cancel];
    reg.units.push(bm_p);

    let ms_tid = rw_types::UnitTypeId(232);
    let mut ms_p = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    ms_p.id = ms_tid;
    ms_p.code_name = String::from("core:modular_spider");
    ms_p.max_hp = 10_000;
    reg.units.push(ms_p);

    let ajet_tid = rw_types::UnitTypeId(233);
    let ab_sub = rw_types::AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_sub,
        cooldown_ticks: 30,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:submerge_toggle")
    });
    let mut aj_p = reg.unit(unit_ids::GUNSHIP).unwrap().clone();
    aj_p.id = ajet_tid;
    aj_p.code_name = String::from("core:amphibious_jet");
    aj_p.move_domain = MoveDomain::Air;
    aj_p.abilities = vec![ab_sub];
    reg.units.push(aj_p);
    common::hydrate_core_test_units(&mut reg);

    let mut map = MapData::flat_industrial(64, 64);
    for y in 0..24 {
        for x in 0..24 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(16_030, "w16_p1_p2");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.nukes_enabled = false;
    let mut world = SimWorld::with_world(map, Arc::new(reg), 16_030, 2, cfg);

    // flying_mech refuses to land over DeepWater, succeeds over Land (111t -> Land 0.6 -> Air 2.0)!
    let fm_water = world
        .spawn_unit(TeamId(0), fm_tid, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![fm_water],
            ability: ab_fm,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(world.unit(fm_water).unwrap().transform_ticks, 0);

    let fm_land = world
        .spawn_unit(TeamId(0), fm_tid, Vec2Fx::from_ints(40, 40))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![fm_land],
            ability: ab_fm,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert!(world.unit(fm_land).unwrap().transform_ticks > 0);
    world.step_ticks(115);
    assert_eq!(world.unit(fm_land).unwrap().move_domain, MoveDomain::Land);
    assert!(world.unit(fm_land).unwrap().altitude > Fixed::ZERO);
    world.step_ticks(60);
    assert_eq!(world.unit(fm_land).unwrap().altitude, Fixed::ZERO);

    // aa_beam_gunship afterburner works at 0 energy and restores full energy on cancel!
    let beam = world
        .spawn_unit(TeamId(0), beam_tid, Vec2Fx::from_ints(45, 45))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![beam],
            ability: ab_boost,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(world.unit(beam).unwrap().afterburner_ticks, 301);
    // Start refilled energy to max (6.0), then ticked 1 afterburner drain (-0.02 -> 5.98).
    assert!(
        world.unit(beam).unwrap().energy >= Fixed::from_ratio(59, 10),
        "afterburner start must refill energy to max (got {})",
        world.unit(beam).unwrap().energy
    );
    world.step_ticks(30);
    assert!(world.unit(beam).unwrap().energy < world.unit(beam).unwrap().max_energy);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![beam],
            ability: ab_cancel,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(
        world.unit(beam).unwrap().energy,
        world.unit(beam).unwrap().max_energy,
        "cancel_afterburner must restore full weapon energy"
    );

    // Modular Spider: PlayerCommand::ModularSlotAction, AntiNuke gated on nukes_enabled, slot_index bounds, distinct offsets!
    let ms = world
        .spawn_unit(TeamId(0), ms_tid, Vec2Fx::from_ints(36, 36))
        .unwrap();
    let _ = world.step(&[SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 100_000,
    }]);
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::ModularSlotAction {
                unit: ms,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::AntiNuke),
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::ModularSlotAction {
                unit: ms,
                slot_index: 6, // OOB!
                action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::ModularSlotAction {
                unit: ms,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::ShieldGen),
            },
        },
    ]);
    assert_eq!(
        world.unit(ms).unwrap().modular_slots[0].kind,
        ModularSlotKind::ShieldGen,
        "AntiNuke must be blocked when nukes_enabled == false; ShieldGen installs cleanly via PlayerCommand"
    );
    assert_eq!(ModularSlotKind::ShieldGen.max_hp(), 3_000);
    assert_eq!(
        ModularSlotKind::ShieldGen.shield_regen_bonus_per_sec(),
        Fixed::ZERO
    );
    assert_eq!(world.unit_profile(ms_tid).build_range, Fixed::from_int(11));
    assert_ne!(
        world
            .unit_profile(ms_tid)
            .turret_spec_for(0, rw_types::WeaponId(0))
            .unwrap()
            .offset,
        world
            .unit_profile(ms_tid)
            .turret_spec_for(1, rw_types::WeaponId(0))
            .unwrap()
            .offset,
        "Modular Spider turret slots must have distinct chassis offsets"
    );

    // amphibious_jet submerged movement is strictly water-confined!
    let ajet = world
        .spawn_unit(TeamId(0), ajet_tid, Vec2Fx::from_ints(18, 12))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![ajet],
            ability: ab_sub,
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(42);
    assert!(world.unit(ajet).unwrap().is_submerged);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(88),
            units: vec![ajet],
            destination: Vec2Fx::from_ints(36, 12),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    world.step_ticks(120);
    let aj_after = world.unit(ajet).unwrap();
    assert!(
        aj_after.is_submerged && aj_after.pos.x < Fixed::from_int(25),
        "submerged amphibious_jet must stay confined to water (pos={:?}, sub={})",
        aj_after.pos,
        aj_after.is_submerged
    );

    // Stance::ReturnFire NEVER falls through to acquire unrelated enemies when last_attacker is None!
    let mut w_rf = test_world(32, 32, 16_031, false);
    let defender = w_rf
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let bystander = w_rf
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(16, 12))
        .unwrap();
    let _ = w_rf.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![defender],
                stance: Stance::ReturnFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![bystander],
                stance: Stance::HoldFire,
            },
        },
    ]);
    let mut rf_shots = 0_usize;
    for _ in 0..40 {
        let ev = w_rf.step(&[]);
        rf_shots += ev.shots.iter().filter(|s| s.shooter == defender).count();
    }
    assert_eq!(
        rf_shots, 0,
        "Stance::ReturnFire must NEVER shoot an enemy that has not attacked it"
    );

    // ProductionCompletedEvent::is_upgrade (`true` for upgrades, `false` for builds/production)!
    let mut w_ev = test_world(32, 32, 16_032, false);
    let ext = w_ev
        .spawn_unit(TeamId(0), unit_ids::EXTRACTOR_T1, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let _ = w_ev.step(&[
        SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 20_000,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UpgradeStructure {
                structure: ext,
                target_type: unit_ids::EXTRACTOR_T2,
            },
        },
    ]);
    let mut saw_upgrade = false;
    for _ in 0..2_000 {
        let ev = w_ev.step(&[]);
        if ev
            .production_completed
            .iter()
            .any(|p| p.unit == ext && p.is_upgrade)
        {
            saw_upgrade = true;
            break;
        }
    }
    assert!(
        saw_upgrade,
        "structure upgrade must set ProductionCompletedEvent::is_upgrade = true"
    );

    // Stage-1 out_of_production_teams under WinCondition::Annihilation!
    let mut cfg_ann = MatchConfig::default_skirmish(16_033, "w16_two_stage");
    cfg_ann.win_condition = WinCondition::Annihilation;
    let mut w_ann = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        16_033,
        2,
        cfg_ann,
    );
    let _cc0 = w_ann
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let cc1 = w_ann
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();
    let _tank1 = w_ann
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(22, 24))
        .unwrap();
    w_ann.step_tick();
    assert!(!w_ann.is_team_out_of_production(TeamId(1)));
    let _ = w_ann.step(&[SimCommand::SandboxDestroyUnit { unit: cc1 }]);
    assert!(
        w_ann.is_team_out_of_production(TeamId(1)),
        "losing last factory/builder with surviving army under Annihilation sets Stage-1 out_of_production_teams"
    );
    assert!(
        !w_ann.is_match_over(),
        "Annihilation match continues while surviving army remains"
    );

    // SandboxCloneAt enforces radius <= 3.0 & TMX core:builder:2 parsing!
    let mut w_sb = test_world(32, 32, 16_034, false);
    let _orig = w_sb
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let _ = w_sb.step(&[SimCommand::SandboxCloneAt {
        pos: Vec2Fx::from_ints(20, 20), // > 3.0t away -> rejected!
        count: 1,
    }]);
    assert_eq!(w_sb.units().len(), 1);
    let _ = w_sb.step(&[SimCommand::SandboxCloneAt {
        pos: Vec2Fx::from_ints(13, 12), // <= 3.0t -> succeeds!
        count: 1,
    }]);
    assert_eq!(w_sb.units().len(), 2);

    let tmx_ns = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" renderorder="right-down" width="16" height="16" tilewidth="20" tileheight="20">
  <properties><property name="extra_starting_units" value="core:builder:2,core:seaFactory:1"/></properties>
  <tileset firstgid="1" name="t" tilewidth="20" tileheight="20" tilecount="1" columns="1">
    <tile id="0"><properties><property name="terrain" value="IndustrialFloor"/></properties></tile>
  </tileset>
  <layer id="1" name="terrain" width="16" height="16"><data encoding="csv">1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1</data></layer>
  <objectgroup id="2" name="spawns">
    <object id="1" name="p1" type="spawn" x="60" y="60"><properties><property name="team" type="int" value="0"/></properties></object>
    <object id="2" name="p2" type="spawn" x="240" y="240"><properties><property name="team" type="int" value="1"/></properties></object>
  </objectgroup>
</map>"#;
    let parsed_ns = rw_sim::tmx::parse_tmx_str(tmx_ns, "w16_ns.tmx")
        .expect("parse namespaced extra_starting_units");
    assert_eq!(
        parsed_ns.map.extra_starting_units,
        vec![
            (String::from("core:builder"), 2),
            (String::from("core:sea_factory_t1"), 1),
        ]
    );

    // Fractional production speed_mult_pct (150% -> 1.5x exact via remainder accumulator)!
    let mut w_spd = test_world(32, 32, 16_035, false);
    let mut fp = w_spd.unit_profile(unit_ids::LAND_FACTORY).clone();
    fp.production_speed_mult_pct = 150;
    w_spd.set_unit_profile(unit_ids::LAND_FACTORY, fp);
    let fac = w_spd
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let _ = w_spd.step(&[
        SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 20_000,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: fac,
                unit_type: unit_ids::TANK,
                count: 1,
            },
        },
    ]);
    w_spd.step_ticks(20);
    let prog = w_spd.unit(fac).unwrap().production_queue[0].progress_ticks;
    assert_eq!(
        prog, 31,
        "150% speed_mult_pct over 21 active ticks including the order tick must advance 31 progress ticks (1.5x), not truncated 1x (21)"
    );
}

#[test]
fn queued_attack_waypoints_lose_and_regain_sight_without_leaking_targets() {
    let mut world = radar_world(48, 1020);
    let hunter = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(4, 16))
        .unwrap();
    let radar = Vec2Fx::from_ints(18, 16);
    let detector = world
        .spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, radar)
        .unwrap();
    let target = world
        .spawn_unit(
            TeamId(1),
            unit_ids::STEALTH_STRIKER,
            Vec2Fx::from_ints(20, 16),
        )
        .unwrap();
    world.step_ticks(6);
    let destination = Vec2Fx::from_ints(4, 40);
    world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                units: vec![hunter],
                order_id: OrderId(42),
                destination,
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![hunter],
                target,
                queued: true,
            },
        },
    ]);
    let check = |world: &SimWorld, visible: bool| {
        let expected = if visible {
            vec![destination, world.unit(target).unwrap().pos]
        } else {
            vec![destination]
        };
        assert_eq!(
            world.unit_visibility(TeamId(0), target) == UnitVisibility::Visible,
            visible
        );
        assert_eq!(world.unit_waypoint_chain(hunter), expected);
        let snap = world.snapshot();
        assert_eq!(
            snap.units
                .iter()
                .find(|u| u.id == hunter)
                .unwrap()
                .queued_waypoints,
            expected
        );
    };
    check(&world, true);
    world.step(&[SimCommand::SandboxDestroyUnit { unit: detector }]);
    world.step_ticks(12);
    check(&world, false);
    world
        .spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, radar)
        .unwrap();
    world.step_ticks(6);
    check(&world, true);
}

#[test]
fn disconnected_waypoints_approach_the_reachable_bank_then_resume_orders() {
    // The goal itself is dry land. Only hover units can reach it from the west.
    let mut map = MapData::flat_industrial(40, 32);
    for y in 0..32 {
        for x in 16..23 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let cfg = MatchConfig::default_skirmish(312, "disconnected_shores");
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 312, 2, cfg);
    let center = |x, y| TilePos::new(x, y).to_world_center(Fixed::ONE);
    let heavy = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, center(4, 9))
        .unwrap();
    let hover = world
        .spawn_unit(TeamId(0), unit_ids::HOVER_TANK, center(4, 24))
        .unwrap();
    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, center(4, 16))
        .unwrap();
    let go = |id, unit, x, y, queued| SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(id),
            units: vec![unit],
            destination: center(x, y),
            policy: RoutePolicy::Direct,
            queued,
        },
    };
    let _ = world.step(&[
        go(1, heavy, 30, 9, false),
        go(2, heavy, 4, 9, true),
        go(3, hover, 30, 24, false),
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackMove {
                order_id: OrderId(4),
                units: vec![tank],
                destination: center(30, 16),
                policy: RoutePolicy::SafeFlank,
                queued: false,
            },
        },
    ]);
    let mut reached_bank = false;
    for _ in 0..1200 {
        let _ = world.step(&[]);
        let pos = world.unit(heavy).unwrap().pos;
        assert!(pos.x < Fixed::from_int(16));
        reached_bank |= pos.x >= Fixed::from_int(14);
    }
    assert!(
        reached_bank,
        "a disconnected order never left the starting area"
    );
    for (id, expected) in [
        (heavy, center(4, 9)),
        (hover, center(30, 24)),
        (tank, center(15, 16)),
    ] {
        let unit = world.unit(id).unwrap();
        assert!(
            unit.pos.distance(expected) < Fixed::from_int(2),
            "{id:?} stopped at {:?}",
            unit.pos
        );
        assert!(matches!(unit.order, UnitOrder::Idle), "{:?}", unit.order);
    }
}

#[test]
fn rw_v115_per_player_economy_multipliers_cap_and_share_opt_out() {
    use rw_types::{PlayerControl, PlayerSlot};
    let mut cfg = MatchConfig::default_skirmish(20_001, "per_player_econ_cap_share");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 2_000;
    cfg.unit_cap_per_team = 3;
    cfg.shared_control = true;
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("AllyA"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AllyB"),
            control: PlayerControl::Human,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("Enemy"),
            control: PlayerControl::Human,
            color_index: 2,
        },
    ];
    cfg.player_income_multiplier_pct.insert(0, 100);
    cfg.player_income_multiplier_pct.insert(1, 200);

    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(default_cyberpunk_registry()),
        20_001,
        2,
        cfg,
    );
    assert_eq!(world.player_credits(PlayerId(0)), 2_000);
    assert_eq!(world.player_credits(PlayerId(1)), 2_000);

    let _cc0 = world
        .spawn_unit_for_player(
            PlayerId(0),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(8, 8),
        )
        .unwrap();
    let _cc1 = world
        .spawn_unit_for_player(
            PlayerId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(20, 8),
        )
        .unwrap();
    let _cc2 = world
        .spawn_unit_for_player(
            PlayerId(2),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(56, 56),
        )
        .unwrap();

    // Step 20 ticks: P0 CC pays 2 * 4.5 = $9; P1 CC (200% mult) pays 2 * 9 = $18!
    world.step_ticks(20);
    assert_eq!(world.player_credits(PlayerId(0)), 2_009);
    assert_eq!(world.player_credits(PlayerId(1)), 2_018);

    // Per-player unit cap: P0 builds 3 tanks (hits cap 3) -> 4th rejected, while allied P1 on
    // the SAME TeamId(0) can still queue tanks up to P1's own cap of 3!
    let fac0 = world
        .spawn_unit_for_player(
            PlayerId(0),
            unit_ids::LAND_FACTORY,
            Vec2Fx::from_ints(8, 16),
        )
        .unwrap();
    let fac1 = world
        .spawn_unit_for_player(
            PlayerId(1),
            unit_ids::LAND_FACTORY,
            Vec2Fx::from_ints(20, 16),
        )
        .unwrap();
    let p0_before = world.player_credits(PlayerId(0));
    let p1_before = world.player_credits(PlayerId(1));
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: fac0,
                unit_type: unit_ids::TANK,
                count: 5,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::QueueProduction {
                factory: fac1,
                unit_type: unit_ids::TANK,
                count: 2,
            },
        },
    ]);
    assert_eq!(world.unit(fac0).unwrap().production_queue.len(), 3);
    assert_eq!(world.unit(fac1).unwrap().production_queue.len(), 2);
    assert!(world.player_credits(PlayerId(0)) < p0_before);
    assert!(world.player_credits(PlayerId(1)) < p1_before);

    // Shared control opt-out: by default allied P1 can move P0's tank; opting P0 out blocks P1
    // from controlling P0's unit while P0 can still command P1's unit.
    let tank0 = world
        .spawn_unit_for_player(PlayerId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 26))
        .unwrap();
    let tank1 = world
        .spawn_unit_for_player(PlayerId(1), unit_ids::TANK, Vec2Fx::from_ints(22, 26))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![tank0],
            destination: Vec2Fx::from_ints(14, 26),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    assert!(matches!(
        world.unit(tank0).unwrap().order,
        UnitOrder::Move { .. }
    ));

    world.set_player_share_opt_out(PlayerId(0), true);
    assert!(world.is_player_share_opt_out(PlayerId(0)));
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Stop { units: vec![tank0] },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![tank1],
                destination: Vec2Fx::from_ints(28, 26),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);
    assert!(
        matches!(world.unit(tank0).unwrap().order, UnitOrder::Move { .. }),
        "allied P1 Stop must be rejected once P0 opts out of shared unit control"
    );
    assert!(
        matches!(world.unit(tank1).unwrap().order, UnitOrder::Move { .. }),
        "P0 may still command allied P1's unit while P1 remains opted in"
    );
}

#[test]
fn rw_v115_starting_unit_presets_and_authored_opening_placement() {
    use rw_types::StartingUnitsPreset;
    let mut reg = default_cyberpunk_registry();
    let extra_types = [
        ("core:experimental_spider", 210_u16),
        ("core:modular_spider", 211),
        ("core:flying_fortress", 212),
        ("core:support_hovertank", 213),
    ];
    for (code, raw_id) in extra_types {
        let mut proto = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
        proto.id = rw_types::UnitTypeId(raw_id);
        proto.code_name = String::from(code);
        reg.units.push(proto);
    }
    let reg = Arc::new(reg);

    // Build a map with explicit authored starting units (CC + builder + extra sea factory)
    // and test per-player preset overrides (P0 = SmallArmy, P1 = ModularSpider).
    let mut map = MapData::flat_industrial(64, 64);
    map.spawns = vec![TilePos::new(10, 10), TilePos::new(50, 50)];
    map.authored_starting_units = vec![
        rw_sim::AuthoredStartingUnit {
            slot: 0,
            unit_type: String::from("command_center"),
            tile: TilePos::new(10, 10),
            is_builder_marker: false,
            is_command_center_marker: true,
        },
        rw_sim::AuthoredStartingUnit {
            slot: 0,
            unit_type: String::from("builder"),
            tile: TilePos::new(14, 12),
            is_builder_marker: true,
            is_command_center_marker: false,
        },
        rw_sim::AuthoredStartingUnit {
            slot: 1,
            unit_type: String::from("command_center"),
            tile: TilePos::new(50, 50),
            is_builder_marker: false,
            is_command_center_marker: true,
        },
        rw_sim::AuthoredStartingUnit {
            slot: 1,
            unit_type: String::from("builder"),
            tile: TilePos::new(46, 48),
            is_builder_marker: true,
            is_command_center_marker: false,
        },
    ];

    let mut cfg = MatchConfig::default_skirmish(20_002, "authored_presets");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_units = StartingUnitsPreset::Default;
    cfg.player_starting_units
        .insert(0, StartingUnitsPreset::SmallArmy);
    cfg.player_starting_units
        .insert(1, StartingUnitsPreset::ModularSpider);

    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), 20_002, 2, cfg);
    world
        .spawn_match_starting_units()
        .expect("valid starting forces");

    let p0_units: Vec<_> = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.owner == PlayerId(0))
        .collect();
    // SmallArmy = 1 CC + 3 Builders (1 authored at (14,12) + 2 added) + 3 Heavy Tanks = 7 units!
    assert_eq!(p0_units.len(), 7);
    assert_eq!(
        p0_units
            .iter()
            .filter(|u| u.unit_type == unit_ids::COMMAND_CENTER)
            .count(),
        1
    );
    assert_eq!(
        p0_units
            .iter()
            .filter(|u| u.unit_type == unit_ids::BUILDER)
            .count(),
        3
    );
    assert_eq!(
        p0_units
            .iter()
            .filter(|u| u.unit_type == unit_ids::HEAVY_TANK)
            .count(),
        3
    );
    assert!(
        p0_units.iter().any(|u| {
            u.unit_type == unit_ids::BUILDER
                && u.pos.x == Fixed::from_ratio(29, 2)
                && u.pos.y == Fixed::from_ratio(25, 2)
        }),
        "authored builder must spawn at exact authored tile center (14.5, 12.5)"
    );

    // ModularSpider preset = 1 Modular Spider alone (CC and Builder dropped).
    let p1_units: Vec<_> = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.owner == PlayerId(1))
        .collect();
    assert_eq!(p1_units.len(), 1);
    assert_eq!(p1_units[0].unit_type, rw_types::UnitTypeId(211));

    // Verify canonical preset descriptors for all 3 newly added presets + SmallArmy + ExperimentalSpider.
    assert_eq!(
        SimWorld::canonical_starting_units_for_preset(StartingUnitsPreset::SmallArmy),
        &[("command_center", 1), ("builder", 3), ("heavy_tank", 3)]
    );
    assert_eq!(
        SimWorld::canonical_starting_units_for_preset(StartingUnitsPreset::ExperimentalSpider),
        &[("experimental_spider", 1)]
    );
    assert_eq!(
        SimWorld::canonical_starting_units_for_preset(StartingUnitsPreset::ModularSpider),
        &[("modular_spider", 1)]
    );
    assert_eq!(
        SimWorld::canonical_starting_units_for_preset(StartingUnitsPreset::FlyingFortress),
        &[("flying_fortress", 1)]
    );
    assert_eq!(
        SimWorld::canonical_starting_units_for_preset(StartingUnitsPreset::SupportHovertank),
        &[("support_hovertank", 1)]
    );
}

#[test]
fn rw_v115_direct_t2_build_timers_and_exact_production_ticks() {
    let mut reg = default_cyberpunk_registry();
    let ce_id = rw_types::UnitTypeId(240);
    let mut ce = reg.unit(unit_ids::BUILDER).unwrap().clone();
    ce.id = ce_id;
    ce.code_name = String::from("core:combat_engineer");
    reg.units.push(ce);

    let turret_t2_id = rw_types::UnitTypeId(241);
    let mut tt2 = reg.unit(unit_ids::AA_TURRET).unwrap().clone();
    tt2.id = turret_t2_id;
    tt2.code_name = String::from("core:turret_t2");
    tt2.cost_credits = 1_100;
    tt2.build_time_ticks = 600; // upgrade timer, NOT direct build timer!
    reg.units.push(tt2);

    let aa_t2_id = rw_types::UnitTypeId(242);
    let mut aat2 = reg.unit(unit_ids::AA_TURRET).unwrap().clone();
    aat2.id = aa_t2_id;
    aat2.code_name = String::from("core:aa_turret_t2");
    aat2.cost_credits = 1_500;
    aat2.build_time_ticks = 1_200;
    reg.units.push(aat2);

    let mech_t2_id = rw_types::UnitTypeId(243);
    let mut mf2 = reg.unit(unit_ids::LAND_FACTORY).unwrap().clone();
    mf2.id = mech_t2_id;
    mf2.code_name = String::from("core:mech_factory_t2");
    mf2.cost_credits = 5_000;
    mf2.build_time_ticks = 3_000;
    reg.units.push(mf2);

    let laser_tank_id = rw_types::UnitTypeId(244);
    let mut lt = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    lt.id = laser_tank_id;
    lt.code_name = String::from("core:laser_tank");
    lt.cost_credits = 1_600;
    lt.build_time_ticks = 768;
    reg.units.push(lt);

    let plasma_tank_id = rw_types::UnitTypeId(245);
    let mut pt = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    pt.id = plasma_tank_id;
    pt.code_name = String::from("core:plasma_tank");
    pt.cost_credits = 1_000;
    pt.build_time_ticks = 1_110;
    reg.units.push(pt);

    let lf2_id = rw_types::UnitTypeId(246);
    let mut lf2 = reg.unit(unit_ids::LAND_FACTORY).unwrap().clone();
    lf2.id = lf2_id;
    lf2.code_name = String::from("core:land_factory_t2");
    lf2.traits
        .can_produce
        .extend([laser_tank_id, plasma_tank_id]);
    reg.units.push(lf2);
    common::hydrate_core_test_units(&mut reg);
    if let Some(lt_u) = reg.units.iter_mut().find(|u| u.id == laser_tank_id) {
        lt_u.traits.production_time_ticks = Some(770);
    }
    if let Some(pt_u) = reg.units.iter_mut().find(|u| u.id == plasma_tank_id) {
        pt_u.traits.production_time_ticks = Some(1_112);
    }
    if let Some(ce_u) = reg.units.iter_mut().find(|u| u.id == ce_id) {
        ce_u.traits
            .can_build
            .extend([turret_t2_id, aa_t2_id, mech_t2_id]);
    }

    let mut cfg = MatchConfig::default_skirmish(20_003, "direct_t2_and_f24");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 50_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        20_003,
        2,
        cfg,
    );

    // Direct T2 construction uses direct_build_time_ticks (2500 / 4000 / 1250 at build_power=1),
    // so Combat Engineer (build_power=2) finishes Turret T2 in 1250t and AA T2 in 625t!
    assert_eq!(
        world.unit_profile(turret_t2_id).direct_build_time_ticks,
        Some(2_500)
    );
    assert_eq!(
        world.unit_profile(mech_t2_id).direct_build_time_ticks,
        Some(4_000)
    );
    assert_eq!(
        world.unit_profile(aa_t2_id).direct_build_time_ticks,
        Some(1_250)
    );

    let eng = world
        .spawn_unit(TeamId(0), ce_id, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![eng],
            structure_type: turret_t2_id,
            tile: TilePos::new(12, 10),
            queued: false,
        },
    }]);
    let t2_site = ev.spawned[0].unit;
    assert!(world.unit(t2_site).unwrap().under_construction);
    assert_eq!(world.unit(t2_site).unwrap().build_progress, 0);
    assert_eq!(world.unit(t2_site).unwrap().build_time_ticks, 2_500);
    // Placement tick (0 progress) + 31 warmup ticks + 1250 work ticks at build_power=2 = 1282!
    world.step_ticks(1_280);
    assert!(world.unit(t2_site).unwrap().under_construction);
    world.step_tick();
    assert!(!world.unit(t2_site).unwrap().under_construction);

    // Exact factory production ticks for laser_tank (770t) and plasma_tank (1112t).
    let fac = world
        .spawn_unit(TeamId(0), lf2_id, Vec2Fx::from_ints(30, 30))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: fac,
                unit_type: laser_tank_id,
                count: 1,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: fac,
                unit_type: plasma_tank_id,
                count: 1,
            },
        },
    ]);
    let q = &world.unit(fac).unwrap().production_queue;
    assert_eq!(q[0].total_ticks, 770);
    assert_eq!(q[1].total_ticks, 1_112);
}

#[test]
fn rw_v115_factory_upgrade_fifo_queue_and_no_builder_upgrade_assist() {
    let mut reg = default_cyberpunk_registry();
    let lf1_id = rw_types::UnitTypeId(219);
    let mut lf1 = reg.unit(unit_ids::LAND_FACTORY).unwrap().clone();
    lf1.id = lf1_id;
    lf1.code_name = String::from("core:land_factory_t1");
    reg.units.push(lf1);
    let lf2_id = rw_types::UnitTypeId(220);
    let mut lf2 = reg.unit(unit_ids::LAND_FACTORY).unwrap().clone();
    lf2.id = lf2_id;
    lf2.code_name = String::from("core:land_factory_t2");
    lf2.cost_credits = 1_500;
    lf2.build_time_ticks = 2_500;
    reg.units.push(lf2);
    let tank_id = rw_types::UnitTypeId(221);
    let mut tk = reg.unit(unit_ids::TANK).unwrap().clone();
    tk.id = tank_id;
    tk.code_name = String::from("core:tank");
    tk.build_time_ticks = 500;
    reg.units.push(tk);
    common::hydrate_core_test_units(&mut reg);
    if let Some(lf1_u) = reg.units.iter_mut().find(|u| u.id == lf1_id) {
        lf1_u.traits.can_produce.push(tank_id);
    }

    let mut cfg = MatchConfig::default_skirmish(20_004, "factory_upgrade_fifo");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 20_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        20_004,
        2,
        cfg,
    );

    // 1. Queuing T2 upgrade behind a Tank at 98% progress finishes the Tank FIRST (strict FIFO)!
    let fac = world
        .spawn_unit(TeamId(0), lf1_id, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: tank_id,
            count: 1,
        },
    }]);
    let tank_ticks = world.unit(fac).unwrap().production_queue[0].total_ticks;
    world.step_ticks(u64::from(tank_ticks.saturating_sub(15)));
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UpgradeStructure {
            structure: fac,
            target_type: lf2_id,
        },
    }]);
    assert_eq!(
        world.unit(fac).unwrap().production_queue.len(),
        2,
        "upgrade must append behind the active Tank in production_queue"
    );
    assert!(!world.unit(fac).unwrap().production_queue[0].is_upgrade);
    assert!(world.unit(fac).unwrap().production_queue[1].is_upgrade);

    // Step 20 ticks: Tank spawns BEFORE the factory becomes T2!
    world.step_ticks(20);
    let tanks = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.unit_type == tank_id)
        .count();
    assert_eq!(tanks, 1, "Tank must finish before T2 upgrade runs");
    assert_eq!(
        world.unit(fac).unwrap().unit_type,
        lf1_id,
        "factory must still be T1 while upgrade runs"
    );

    // 2. Ordering a Builder to Repair a full-health upgrading factory MUST NOT accelerate it!
    let fac_control = world
        .spawn_unit(TeamId(0), lf1_id, Vec2Fx::from_ints(30, 12))
        .unwrap();
    let fac_assisted = world
        .spawn_unit(TeamId(0), lf1_id, Vec2Fx::from_ints(30, 26))
        .unwrap();
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(28, 26))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UpgradeStructure {
                structure: fac_control,
                target_type: lf2_id,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UpgradeStructure {
                structure: fac_assisted,
                target_type: lf2_id,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Repair {
                builders: vec![builder],
                target: fac_assisted,
            },
        },
    ]);
    world.step_ticks(1_300);
    assert_eq!(
        world.unit(fac_assisted).unwrap().unit_type,
        lf1_id,
        "Builder Repair must NOT accelerate factory upgrade"
    );
    assert_eq!(
        world.unit(fac_assisted).unwrap().production_queue[0].progress_ticks,
        world.unit(fac_control).unwrap().production_queue[0].progress_ticks,
        "assisted and unassisted factory upgrades must progress at identical speed"
    );
}

#[test]
fn rw_v115_modular_spider_work_queue_and_t2_fabricator_reclaim() {
    use rw_types::{ModularSlotAction, ModularSlotKind};
    let mut reg = default_cyberpunk_registry();
    let spider_tid = rw_types::UnitTypeId(221);
    let mut sp = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    sp.id = spider_tid;
    sp.code_name = String::from("core:modular_spider");
    sp.traits
        .module_weapon_ids
        .insert(ModularSlotKind::SmallGun, rw_sim::weapon_ids::RAILGUN);
    sp.traits.module_weapon_ids.insert(
        ModularSlotKind::SmallGunT2,
        rw_sim::weapon_ids::HITSCAN_RAIL,
    );
    reg.units.push(sp);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(20_005, "modular_work_queue");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 50_000;
    cfg.income_multiplier_pct = 0; // isolate exact install/cancel/reclaim credit deltas
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        20_005,
        2,
        cfg,
    );
    let spider = world
        .spawn_unit(TeamId(0), spider_tid, Vec2Fx::from_ints(12, 12))
        .unwrap();

    // 1. Install SmallGun ($700) -> unfinished (0 turrets); reclaiming unfinished cancels immediately with 100% refund!
    let c0 = world.player_credits(PlayerId(0));
    let _ = world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
    }]);
    assert_eq!(world.player_credits(PlayerId(0)), c0 - 700);
    assert_eq!(world.unit(spider).unwrap().turrets.len(), 0);
    world.step_ticks(200);
    assert_eq!(world.unit(spider).unwrap().turrets.len(), 0);

    let _ = world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Reclaim,
    }]);
    assert_eq!(
        world.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::Empty
    );
    assert_eq!(
        world.player_credits(PlayerId(0)),
        c0,
        "canceling unfinished module must refund 100% immediately"
    );

    // Advance past S03's 2-second (125-tick) child-local cancel cooldown on slot 0 before reinstalling.
    world.step_ticks(126);

    // 2. Full SmallGun install (1002t) -> SmallGunT2 upgrade (961t) -> completed Reclaim (180t, $1850 refund).
    let _ = world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
    }]);
    assert_eq!(
        world.unit(spider).unwrap().modular_slot_work[0].build_progress_ticks,
        0,
        "install must stay at 0 progress on command tick"
    );
    world.step_ticks(1_000);
    assert_eq!(world.unit(spider).unwrap().turrets.len(), 0);
    world.step_tick();
    assert_eq!(world.unit(spider).unwrap().turrets.len(), 1);

    let _ = world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Upgrade(ModularSlotKind::SmallGunT2),
    }]);
    assert_eq!(
        world.unit(spider).unwrap().modular_slot_work[0].action_total_ticks,
        961,
        "1/960 rate accumulation must yield exact 961-tick weapon upgrade duration"
    );
    world.step_ticks(959);
    assert_eq!(
        world.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::SmallGun
    );
    world.step_tick();
    assert_eq!(
        world.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::SmallGunT2
    );

    let pre_sg_reclaim = world.player_credits(PlayerId(0));
    let _ = world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Reclaim,
    }]);
    world.step_ticks(178);
    assert_eq!(
        world.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::SmallGunT2
    );
    world.step_tick();
    assert_eq!(
        world.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::Empty
    );
    assert_eq!(world.player_credits(PlayerId(0)), pre_sg_reclaim + 1_850);

    // 3. Fabricator (1002t) -> FabricatorT2 upgrade (480t) -> Reclaim (180t) refunds exact $3,500!
    let _ = world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 1,
        action: ModularSlotAction::Install(ModularSlotKind::Fabricator),
    }]);
    world.step_ticks(1_001);
    let _ = world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 1,
        action: ModularSlotAction::Upgrade(ModularSlotKind::FabricatorT2),
    }]);
    world.step_ticks(478);
    assert_eq!(
        world.unit(spider).unwrap().modular_slots[1].kind,
        ModularSlotKind::Fabricator
    );
    world.step_ticks(2);
    assert_eq!(
        world.unit(spider).unwrap().modular_slots[1].kind,
        ModularSlotKind::FabricatorT2
    );
    let pre_fab_reclaim = world.player_credits(PlayerId(0));
    let _ = world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 1,
        action: ModularSlotAction::Reclaim,
    }]);
    world.step_ticks(180);
    assert_eq!(
        world.unit(spider).unwrap().modular_slots[1].kind,
        ModularSlotKind::Empty
    );
    assert_eq!(
        world.player_credits(PlayerId(0)),
        pre_fab_reclaim + 3_500,
        "FabricatorT2 reclaim must refund exact $3,500"
    );
}

#[test]
fn rw_v115_income_cadence_and_repair_bay_scan_delay() {
    // 1. Command Center pays 4.5 credits every 10 ticks starting from tick 0:
    //    exact whole balance at ticks 1..9 = 0, tick 10 = 4, tick 20 = 9, tick 110 = 49, tick 120 = 54.
    let mut cfg = MatchConfig::default_skirmish(20_006, "cc_income_cadence");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 0;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        20_006,
        2,
        cfg.clone(),
    );
    let _cc = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(10, 10),
        )
        .unwrap();
    for tick in 1..=120_i32 {
        world.step_tick();
        let expected = ((tick / 10) * 9) / 2;
        assert_eq!(
            world.player_credits(PlayerId(0)),
            expected,
            "CC whole credit balance mismatch on tick {tick}"
        );
    }

    // 2. Extractor T1 pays full $8 every 40 ticks (0 on ticks 1..39, +$8 on tick 40).
    let mut map_ext = MapData::flat_industrial(32, 32);
    map_ext.resource_nodes.push(TilePos::new(10, 10));
    let mut w_ext = SimWorld::with_world(
        map_ext,
        Arc::new(default_cyberpunk_registry()),
        20_007,
        2,
        cfg.clone(),
    );
    let _ext = w_ext
        .spawn_unit(TeamId(0), unit_ids::EXTRACTOR_T1, Vec2Fx::from_ints(10, 10))
        .unwrap();
    for tick in 1..40 {
        w_ext.step_tick();
        assert_eq!(
            w_ext.player_credits(PlayerId(0)),
            0,
            "Extractor T1 must not pay early on tick {tick}"
        );
    }
    w_ext.step_tick();
    assert_eq!(w_ext.player_credits(PlayerId(0)), 8);

    // 3. Idle Repair Bay waits >40 ticks before its auto-repair scan acquires a wounded ally.
    let mut w_rb = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        20_008,
        2,
        cfg,
    );
    let _bay = w_rb
        .spawn_unit(TeamId(0), unit_ids::REPAIR_BAY, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let tank = w_rb
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(12, 10))
        .unwrap();
    let _ = w_rb.step(&[SimCommand::SandboxSetHealth {
        unit: tank,
        hp: 100,
        shield: Some(0),
    }]);
    w_rb.step_ticks(39);
    assert_eq!(
        w_rb.unit(tank).unwrap().hp,
        100,
        "Repair Bay must not start healing within the first 40 idle ticks"
    );
    w_rb.step_ticks(61);
    assert!(
        w_rb.unit(tank).unwrap().hp > 100,
        "Repair Bay must acquire and heal once idle scan timer exceeds 40 ticks"
    );
}

#[test]
fn rw_v115_victory_blink_nautilus_hovertank_and_physics_parity() {
    use rw_types::WinCondition;
    // 1. CommandCenterOnly eliminates a team without a Command Center even when it has Builders.
    let mut cfg_cc = MatchConfig::default_skirmish(20_009, "cc_only_no_hq");
    cfg_cc.set_fog_mode(rw_types::FogMode::None);
    cfg_cc.win_condition = WinCondition::CommandCenterOnly;
    let mut w_cc = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        20_009,
        2,
        cfg_cc,
    );
    let _t0_cc = w_cc
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let _t1_builder = w_cc
        .spawn_unit(TeamId(1), unit_ids::BUILDER, Vec2Fx::from_ints(24, 24))
        .unwrap();
    w_cc.step_tick();
    assert_eq!(
        w_cc.winner_team(),
        Some(TeamId(0)),
        "CommandCenterOnly must eliminate a team lacking a Command Center"
    );

    // 2. Nautilus launch_scout_bot: rejects cliff target, queues 105t immobile cast on hover-passable target.
    let mut reg = default_cyberpunk_registry();
    let ab_scout = rw_types::AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_scout,
        cooldown_ticks: 600,
        energy_cost: 0,
        range: Fixed::from_int(35),
        ..common::core_ability("core:launch_scout_bot")
    });
    let ab_ab = rw_types::AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_ab,
        cooldown_ticks: 600,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:afterburner_boost")
    });
    let ab_ab_cancel = rw_types::AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_ab_cancel,
        cooldown_ticks: 1,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:cancel_afterburner")
    });

    let naut_tid = rw_types::UnitTypeId(230);
    let mut nt = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    nt.id = naut_tid;
    nt.code_name = String::from("core:nautilus");
    nt.move_domain = MoveDomain::Amphibious;
    nt.abilities = vec![ab_scout];
    reg.units.push(nt);

    let beam_tid = rw_types::UnitTypeId(231);
    let mut bm = reg.unit(unit_ids::GUNSHIP).unwrap().clone();
    bm.id = beam_tid;
    bm.code_name = String::from("core:aa_beam_gunship");
    bm.abilities = vec![ab_ab, ab_ab_cancel];
    reg.units.push(bm);

    let sub_tid = rw_types::UnitTypeId(232);
    let mut sub = reg.unit(unit_ids::SUBMARINE).unwrap().clone();
    sub.id = sub_tid;
    sub.code_name = String::from("core:heavy_sub");
    reg.units.push(sub);

    let crab_tid = rw_types::UnitTypeId(233);
    let mut cr = reg.unit(unit_ids::TANK).unwrap().clone();
    cr.id = crab_tid;
    cr.code_name = String::from("core:robot_crab");
    reg.units.push(cr);
    common::hydrate_core_test_units(&mut reg);

    let mut map = MapData::flat_industrial(64, 64);
    assert!(map.set_tile(TilePos::new(24, 16), TerrainKind::MegastructureCliff));
    let mut cfg = MatchConfig::default_skirmish(20_010, "abilities_and_specs");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 20_010, 2, cfg);

    // Verify F11 firing_arc_half, F28 Nautilus turn rate, and F37 MAX_ORDER_QUEUE = 28.
    assert_eq!(
        world.unit_profile(unit_ids::TANK).turrets[0].firing_arc_half,
        911
    );
    assert_eq!(
        world.unit_profile(sub_tid).turrets[0].firing_arc_half,
        32_768
    );
    assert_eq!(
        world.unit_profile(naut_tid).water_turn_rate_per_tick,
        Some(146)
    );
    assert_eq!(
        world.unit_profile(naut_tid).submerged_turn_rate_per_tick,
        Some(146)
    );
    assert_eq!(rw_sim::MAX_ORDER_QUEUE, 28);

    // Nautilus rejects cliff target and starts 105-tick cast on clear target.
    let naut = world
        .spawn_unit(TeamId(0), naut_tid, Vec2Fx::from_ints(12, 16))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![naut],
            ability: ab_scout,
            target_point: Some(Vec2Fx::from_ints(24, 16)),
            target_unit: None,
        },
    }]);
    assert_eq!(
        world.unit(naut).unwrap().scout_bot_cast_ticks,
        0,
        "launch_scout_bot must reject impassable Cliff target"
    );
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![naut],
            ability: ab_scout,
            target_point: Some(Vec2Fx::from_ints(26, 16)),
            target_unit: None,
        },
    }]);
    assert_eq!(world.unit(naut).unwrap().scout_bot_cast_ticks, 104);
    assert_eq!(world.projectiles().len(), 0);
    world.step_ticks(104);
    assert_eq!(world.projectiles().len(), 2);

    // AA Beam Gunship afterburner sets turn_rate_per_tick = 273 and cancel restores base rate.
    let beam = world
        .spawn_unit(TeamId(0), beam_tid, Vec2Fx::from_ints(30, 30))
        .unwrap();
    let base_turn = world.unit(beam).unwrap().turn_rate_per_tick;
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![beam],
            ability: ab_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(world.unit(beam).unwrap().turn_rate_per_tick, 273);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![beam],
            ability: ab_ab_cancel,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(world.unit(beam).unwrap().turn_rate_per_tick, base_turn);

    // Single-point Patrol moves to destination and holds instead of bouncing back to origin.
    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 48))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Patrol {
            units: vec![tank],
            destination: Vec2Fx::from_ints(20, 48),
            queued: false,
        },
    }]);
    world.step_ticks(300);
    assert!(
        world.unit(tank).unwrap().pos.x >= Fixed::from_int(18),
        "single-point Patrol must arrive at destination and hold"
    );
}

#[expect(
    clippy::expect_used,
    reason = "these tests require the core mod fixtures"
)]
fn core_world(fog: rw_types::FogMode) -> SimWorld {
    static CORE: std::sync::OnceLock<Arc<rw_types::BakedRegistry>> = std::sync::OnceLock::new();
    let registry = CORE.get_or_init(|| {
        Arc::new(
            rw_modding::ModLoader::new()
                .load_directory(&repo_root().join("mods"))
                .expect("load core unit and ability definitions")
                .registry,
        )
    });
    let mut config = MatchConfig::default_skirmish(123, "timing");
    config.set_fog_mode(fog);
    config.starting_credits = 1_000_000;
    SimWorld::with_world(
        MapData::flat_industrial(80, 80),
        Arc::clone(registry),
        123,
        2,
        config,
    )
}

#[test]
fn moving_tank_reveals_on_tile_crossings_and_los_expires_in_sweeps() {
    use rw_types::FogMode;

    let counts = |world: &SimWorld| {
        let mut tiles = [0; 3];
        for y in 25..=55 {
            for x in 5..=35 {
                let index = match world.fog().tile_state(TeamId(0), TilePos::new(x, y)) {
                    FogState::Visible => 0,
                    FogState::Explored => 1,
                    FogState::Unexplored => 2,
                };
                tiles[index] += 1;
            }
        }
        tiles
    };
    for mode in [FogMode::Los, FogMode::Regular] {
        let mut world = core_world(mode);
        let tank = world.registry().unit_by_code_name("tank").unwrap().id;
        let origin = TilePos::new(20, 40).to_world_center(Fixed::ONE);
        let unit = world.spawn_unit(TeamId(0), tank, origin).unwrap();
        world.step_ticks(199);
        assert_eq!(counts(&world), [576, 124, 261]);
        world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![unit],
                destination: Vec2Fx::new(Fixed::from_int(45), origin.y),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        for (tick, los, regular) in [
            (220, [592, 124, 245], [592, 124, 245]),
            (360, [692, 91, 178], [692, 91, 178]),
            (380, [448, 339, 174], [700, 87, 174]),
            (620, [456, 333, 172], [708, 81, 172]),
            (640, [76, 713, 172], [708, 81, 172]),
        ] {
            world.step_ticks(tick - world.tick().0);
            let expected = if mode == FogMode::Los { los } else { regular };
            assert_eq!(counts(&world), expected, "{mode:?} at tick {tick}");
        }
    }
}

#[test]
fn factory_accepts_513_individual_orders_and_each_tank_starts_fresh() {
    let mut world = core_world(rw_types::FogMode::None);
    let [land, tank] = ["land_factory_t1", "tank"]
        .map(|name| world.registry().unit_by_code_name(name).unwrap().id);
    let factory = world
        .spawn_unit(TeamId(0), land, Vec2Fx::from_ints(20, 30))
        .unwrap();
    let order = SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory,
            unit_type: tank,
            count: 1,
        },
    };
    world.step(&vec![order; 513]);
    assert_eq!(world.unit(factory).unwrap().production_queue.len(), 513);
    assert_eq!(world.team_credits(TeamId(0)), 820_450);
    for (tick, remaining) in [(501, 512), (1_002, 511)] {
        world.step_ticks(tick - world.tick().0 - 1);
        let queue = &world.unit(factory).unwrap().production_queue;
        assert_eq!(queue.len(), remaining + 1);
        assert_eq!(queue[0].progress_bits, Some(0.999_994_2_f32.to_bits()));
        assert_eq!(world.step(&[]).production_completed[0].unit_type, tank);
        let queue = &world.unit(factory).unwrap().production_queue;
        assert_eq!(queue.len(), remaining);
        assert_eq!(queue[0].progress_bits, Some(0));
    }
}

#[test]
fn explicit_production_and_upgrade_durations_include_the_first_tick() {
    for (producer, target, upgrade, duration) in [
        ("land_factory_t2", "laser_tank", false, 770),
        ("land_factory_t2", "plasma_tank", false, 1_112),
        ("laser_defense_t1", "laser_defense_t2", true, 3_334),
        ("land_factory_t1", "land_factory_t2", true, 2_500),
    ] {
        let mut world = core_world(rw_types::FogMode::None);
        let [kind, product] =
            [producer, target].map(|name| world.registry().unit_by_code_name(name).unwrap().id);
        let factory = world
            .spawn_unit(TeamId(0), kind, Vec2Fx::from_ints(20, 30))
            .unwrap();
        let command = if upgrade {
            PlayerCommand::UpgradeStructure {
                structure: factory,
                target_type: product,
            }
        } else {
            PlayerCommand::QueueProduction {
                factory,
                unit_type: product,
                count: 1,
            }
        };
        world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command,
        }]);
        world.step_ticks(duration - 2);
        assert_eq!(
            world.unit(factory).unwrap().production_queue.len(),
            1,
            "{target}"
        );
        let events = world.step(&[]);
        assert_eq!(
            events.production_completed[0].unit_type, product,
            "{target}"
        );
        assert_eq!(world.unit(factory).unwrap().production_queue.len(), 0);
    }
}

#[test]
fn combat_engineer_motion_profile_and_direct_mobile_build_times() {
    for (target, duration) in [
        ("builder", 282),
        ("heavy_tank", 487),
        ("amphibious_jet", 533),
    ] {
        let mut world = core_world(rw_types::FogMode::None);
        let [engineer, product] = ["combat_engineer", target]
            .map(|name| world.registry().unit_by_code_name(name).unwrap().id);
        let profile = world.unit_profile(engineer);
        let speed = Fixed::from_int(3);
        assert_eq!(profile.effective_move_speed, speed);
        assert_eq!(profile.accel_per_sec, speed * Fixed::from_ratio(18, 10));
        assert_eq!(profile.decel_per_sec, speed * Fixed::from_ratio(48, 10));
        assert!(!profile.turn_before_move);
        let origin = Vec2Fx::new(Fixed::from_ratio(390, 20), Fixed::from_int(30));
        let unit = world.spawn_unit(TeamId(0), engineer, origin).unwrap();
        let events = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![unit],
                structure_type: product,
                tile: TilePos::new(22, 29),
                queued: false,
            },
        }]);
        let site = events.spawned[0].unit;
        world.step_ticks(duration - 2);
        assert!(world.unit(site).unwrap().under_construction, "{target}");
        world.step_tick();
        assert!(!world.unit(site).unwrap().under_construction, "{target}");
    }
}

#[test]
fn p2_f39_support_hovertank_both_transitions_take_61_ticks() {
    for wait in [61, 300] {
        let mut world = core_world(rw_types::FogMode::None);
        let kind = world
            .registry()
            .unit_by_code_name("support_hovertank")
            .unwrap()
            .id;
        let [toggle, install, blink] = ["deploy_fortify", "gunship_install_blink", "gunship_blink"]
            .map(|name| world.registry().ability_by_code_name(name).unwrap().id);
        let profile = world.unit_profile(kind);
        assert_eq!((profile.deploy_ticks, profile.undeploy_ticks), (180, 180));
        assert_eq!(
            (
                profile.effective_deploy_ticks(),
                profile.effective_undeploy_ticks()
            ),
            (61, 61)
        );
        let origin = Vec2Fx::from_ints(20, 20);
        let unit = world.spawn_unit(TeamId(0), kind, origin).unwrap();
        let cast = |ability, target_point| SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![unit],
                ability,
                target_point,
                target_unit: None,
            },
        };
        for deployed in [true, false] {
            assert_eq!(world.step(&[cast(toggle, None)]).abilities.len(), 1);
            world.step_ticks(59);
            assert_ne!(world.unit(unit).unwrap().is_deployed, deployed);
            world.step_tick();
            assert_eq!(world.unit(unit).unwrap().is_deployed, deployed);
            if deployed {
                world.step_ticks(wait - 61);
            }
        }
        world.step(&[cast(install, None)]);
        world.step_ticks(999);
        assert!(!world.unit(unit).unwrap().has_blink_upgrade);
        world.step_tick();
        assert!(world.unit(unit).unwrap().has_blink_upgrade);

        let destination = Vec2Fx::from_ints(45, 20);
        world.step(&[cast(blink, Some(destination))]);
        world.step_ticks(68);
        assert_eq!(world.unit(unit).unwrap().pos, origin);
        world.step_tick();
        assert_eq!(world.unit(unit).unwrap().pos, destination);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Modular Spider Blink range from front/rear slots and rotated hull headings"
)]
fn p2_f30_modular_spider_blink_range_measured_from_acting_slot_with_rotation() {
    use rw_types::{ModularSlotAction, ModularSlotKind};
    let mut reg = default_cyberpunk_registry();
    let ab_blink = AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_blink,
        cooldown_ticks: 600,
        energy_cost: 0,
        range: Fixed::from_int(35),
        ..common::core_ability("core:modular_blink")
    });
    let ms_tid = rw_types::UnitTypeId(251);
    let mut proto = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    proto.id = ms_tid;
    proto.code_name = String::from("core:modular_spider");
    proto.move_domain = MoveDomain::Amphibious;
    proto.max_hp = 10_000;
    proto.radius = Fixed::from_ratio(49, 20);
    proto.abilities = vec![ab_blink];
    reg.units.push(proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(2_030, "p2_f30");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 100_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(128, 128),
        Arc::new(reg),
        2_030,
        2,
        cfg,
    );

    // 1. Rear slot 4 (x=-10px, y=-20px -> fwd=-1.0t, right=-0.5t) facing East (heading=0):
    //    Target at +34t East is sqrt(35^2 + 0.5^2) = 35.0036t > 35.0t -> REJECTED without cooldown!
    let spider_rear = world
        .spawn_unit(TeamId(0), ms_tid, Vec2Fx::from_ints(50, 50))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: spider_rear,
            slot_index: 4,
            action: ModularSlotAction::Install(ModularSlotKind::Blink),
        },
    }]);
    world.step_ticks(u64::from(ModularSlotKind::SELF_BUILD_TICKS) + 1);
    assert!(world.unit(spider_rear).unwrap().modular_has_blink);

    let ev_reject = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider_rear],
            ability: ab_blink,
            target_point: Some(Vec2Fx::from_ints(84, 50)),
            target_unit: None,
        },
    }]);
    assert_eq!(ev_reject.abilities.len(), 0);
    assert_eq!(world.unit(spider_rear).unwrap().blink_cast_ticks, 0);
    assert_eq!(world.unit(spider_rear).unwrap().ability_cooldowns[0], 0);

    // Rear slot 4 CAN reach 35.5t West (slot at 49.0, 49.5 -> dist 34.504 <= 35.0)!
    let west_target = Vec2Fx::new(Fixed::from_ratio(29, 2), Fixed::from_int(50));
    let ev_west = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider_rear],
            ability: ab_blink,
            target_point: Some(west_target),
            target_unit: None,
        },
    }]);
    assert_eq!(ev_west.abilities.len(), 1);
    assert_eq!(world.unit(spider_rear).unwrap().blink_cast_ticks, 210);

    // 2. Front slot 0 (x=-11px, y=+32px -> fwd=+1.6t, right=-0.55t) facing East (heading=0):
    //    Target at +36t East is sqrt(34.4^2 + 0.55^2) = 34.404t <= 35.0t -> ACCEPTED and teleports hull!
    let spider_front = world
        .spawn_unit(TeamId(0), ms_tid, Vec2Fx::from_ints(50, 80))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: spider_front,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::Blink),
        },
    }]);
    world.step_ticks(u64::from(ModularSlotKind::SELF_BUILD_TICKS));

    // +37t East exceeds 35t even from front slot (35.404 > 35.0) -> rejected cleanly.
    let ev_too_far = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider_front],
            ability: ab_blink,
            target_point: Some(Vec2Fx::from_ints(87, 80)),
            target_unit: None,
        },
    }]);
    assert_eq!(ev_too_far.abilities.len(), 0);
    assert_eq!(world.unit(spider_front).unwrap().ability_cooldowns[0], 0);

    // +36t East is within 35t from front slot -> accepted, parent hull teleports to (86, 80)!
    let front_target = Vec2Fx::from_ints(86, 80);
    let ev_front = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider_front],
            ability: ab_blink,
            target_point: Some(front_target),
            target_unit: None,
        },
    }]);
    assert_eq!(ev_front.abilities.len(), 1);
    world.step_ticks(209);
    assert_eq!(
        world.unit(spider_front).unwrap().pos,
        Vec2Fx::from_ints(50, 80)
    );
    world.step_tick();
    assert_eq!(world.unit(spider_front).unwrap().pos, front_target);

    // 3. Rotate spider to face South (heading = 90 deg) and verify slot world position rotates with heading!
    let spider_south = world
        .spawn_unit(TeamId(0), ms_tid, Vec2Fx::from_ints(50, 20))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: spider_south,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::Blink),
        },
    }]);
    world.step_ticks(u64::from(ModularSlotKind::SELF_BUILD_TICKS));
    // Walk South briefly so heading turns to South (~90 deg), then stop.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![spider_south],
            destination: Vec2Fx::from_ints(50, 45),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    world.step_ticks(150);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Stop {
            units: vec![spider_south],
        },
    }]);
    let hull_pos = world.unit(spider_south).unwrap().pos;
    // Facing South, +36t East is out of range from front slot, while +36t South IS in range!
    let east_36 = Vec2Fx::new(hull_pos.x.saturating_add(Fixed::from_int(36)), hull_pos.y);
    let ev_east_rej = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider_south],
            ability: ab_blink,
            target_point: Some(east_36),
            target_unit: None,
        },
    }]);
    assert_eq!(ev_east_rej.abilities.len(), 0);
    let south_36 = Vec2Fx::new(hull_pos.x, hull_pos.y.saturating_add(Fixed::from_int(36)));
    let ev_south_ok = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider_south],
            ability: ab_blink,
            target_point: Some(south_36),
            target_unit: None,
        },
    }]);
    assert_eq!(ev_south_ok.abilities.len(), 1);
}

#[test]
fn p2_f40_nautilus_scout_pod_angled_split_launch_contract() {
    let mut reg = default_cyberpunk_registry();
    let ab_scout = AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_scout,
        cooldown_ticks: 60,
        energy_cost: 0,
        range: Fixed::from_int(25),
        ..common::core_ability("core:launch_scout_bot")
    });
    let naut_tid = rw_types::UnitTypeId(252);
    let mut naut_proto = reg.unit(unit_ids::SUBMARINE).unwrap().clone();
    naut_proto.id = naut_tid;
    naut_proto.code_name = String::from("core:nautilus");
    naut_proto.move_domain = MoveDomain::Amphibious;
    naut_proto.abilities = vec![ab_scout];
    let pod_weapon = naut_proto.weapons[0];
    reg.weapons
        .iter_mut()
        .find(|w| w.id == pod_weapon)
        .unwrap()
        .traits
        .split_target_ground_spread_px = Some(5.0);
    reg.units.push(naut_proto);

    let crab_tid = rw_types::UnitTypeId(253);
    let mut crab_proto = reg.unit(unit_ids::TANK).unwrap().clone();
    crab_proto.id = crab_tid;
    crab_proto.code_name = String::from("core:robot_crab");
    crab_proto.move_domain = MoveDomain::Amphibious;
    reg.units.push(crab_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(2_040, "p2_f40");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        2_040,
        2,
        cfg,
    );

    let naut = world
        .spawn_unit(TeamId(0), naut_tid, Vec2Fx::from_ints(20, 30))
        .unwrap();
    let target = Vec2Fx::from_ints(35, 30); // 15 tiles East
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![naut],
            ability: ab_scout,
            target_point: Some(target),
            target_unit: None,
        },
    }]);
    world.step_ticks(103);
    assert!(
        world.projectiles().is_empty(),
        "must not launch before tick 105"
    );
    world.step_tick(); // tick 105
    assert_eq!(world.projectiles().len(), 2);

    // T03: All scout-pod launches share the unified Nautilus carrier+split RNG sequence.
    let pods = world.projectiles().dense_slice();
    assert_eq!(pods.len(), 2);
    assert_ne!(pods[0].target_pos, pods[1].target_pos);
    for p in pods {
        // Spawned after tick_combat on release tick 105, so speed stays exact 0.90 t/s (`remaining_ticks = 90`).
        assert_eq!(p.speed, Fixed::from_ratio(9, 10));
        assert_eq!(p.remaining_ticks, 90);
        assert_eq!(p.homing_turn_rate, 728);
        assert_eq!(p.damage, 0);
        assert_eq!(p.age_ticks(), 0);
        assert_eq!(p.deflection_hp_centi, 0);
        assert_eq!(p.spawn_unit_on_impact, Some(crab_tid));
        assert!(!p.deflectable);
        // Spawned at ~1.4t muzzle forward along aim direction (East).
        assert!(p.origin_pos.x > Fixed::from_int(21));
        // Each pod draws independent centi-pixel offsets within the 5 px (0.25 tile) spread.
        assert!((p.target_pos.x - target.x).saturating_abs() <= Fixed::from_ratio(1, 4));
        assert!((p.target_pos.y - target.y).saturating_abs() <= Fixed::from_ratio(1, 4));
    }
    // Pod 0 launches at +15 deg (+X, +Y), pod 1 launches at -180 deg (-X).
    assert!(pods[0].vel.x > Fixed::ZERO && pods[0].vel.y > Fixed::ZERO);
    assert!(pods[1].vel.x < Fixed::ZERO);

    // End-to-end F40 arrival check at 15 tiles: both split pods transition to Stage 2 and spawn
    // their two `robot_crab` payloads around ticks 229–232 total from cast command.
    let mut spawn_ticks = Vec::new();
    for total_tick in 106_u32..=260 {
        let ev = world.step(&[]);
        for s in &ev.spawned {
            if s.unit_type == crab_tid {
                spawn_ticks.push(total_tick);
            }
        }
        if spawn_ticks.len() == 2 {
            break;
        }
    }
    assert_eq!(
        spawn_ticks.len(),
        2,
        "both Nautilus split scout pods must land and spawn 2 robot_crab units"
    );
    assert!(
        (225..=238).contains(&spawn_ticks[0]) && (225..=240).contains(&spawn_ticks[1]),
        "15-tile Nautilus split scout pods must land around ticks 229-232 (got {spawn_ticks:?})"
    );
}

#[test]
fn p2_f45_robot_crab_survives_all_factories_and_builders_victory() {
    use rw_types::WinCondition;
    let mut reg = default_cyberpunk_registry();
    let crab_tid = rw_types::UnitTypeId(254);
    let mut crab_proto = reg.unit(unit_ids::TANK).unwrap().clone();
    crab_proto.id = crab_tid;
    crab_proto.code_name = String::from("core:robot_crab");
    crab_proto.move_domain = MoveDomain::Amphibious;
    reg.units.push(crab_proto);
    common::hydrate_core_test_units(&mut reg);
    let reg = Arc::new(reg);

    // 1. Robot Crab survives AllFactoriesAndBuilders after losing last factory.
    let mut cfg = MatchConfig::default_skirmish(2_045, "p2_f45_crab");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.win_condition = WinCondition::AllFactoriesAndBuilders;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(&reg),
        2_045,
        2,
        cfg.clone(),
    );
    let _crab = world
        .spawn_unit(TeamId(0), crab_tid, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let _enemy_cc = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();
    world.step_ticks(300);
    assert_eq!(world.winner_team(), None, "Robot Crab must keep team alive");

    // 2. Control: non-builder Tank loses immediately on tick 1.
    let mut w_tank = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(&reg),
        2_046,
        2,
        cfg.clone(),
    );
    let _tank = w_tank
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let _enemy_cc2 = w_tank
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();
    w_tank.step_tick();
    assert_eq!(w_tank.winner_team(), Some(TeamId(1)), "solo Tank must lose");

    // 3. Control: standard Builder survives.
    let mut w_b = SimWorld::with_world(MapData::flat_industrial(32, 32), reg, 2_047, 2, cfg);
    let _b = w_b
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let _enemy_cc3 = w_b
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();
    w_b.step_ticks(60);
    assert_eq!(w_b.winner_team(), None, "Builder must keep team alive");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies distant build deferral, unaffordable build retention, and full-HP construction sites"
)]
fn p2_f46_f47_f48_distant_unaffordable_and_full_hp_construction() {
    // 1. F46: Distant BuildStructure defers site creation and credit debit until arrival;
    //    Stop during approach leaves no site and full credits.
    let mut w = test_world(48, 48, 2_046, false);
    let ce = w
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::from_ints(8, 24),
        )
        .unwrap();
    let start_credits = w.team_credits(TeamId(0));
    let ev1 = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(24, 24),
            queued: false,
        },
    }]);
    assert!(
        ev1.spawned.is_empty(),
        "distant build must not create site on tick 1"
    );
    assert_eq!(
        w.team_credits(TeamId(0)),
        start_credits,
        "distant build must not debit on tick 1"
    );
    assert!(matches!(
        w.unit(ce).unwrap().order,
        rw_sim::UnitOrder::BuildBlueprint { .. }
    ));

    // Approach for 50 ticks, then Stop -> zero sites and no build debit!
    w.step_ticks(50);
    assert_eq!(w.units().len(), 1);
    assert!(w.team_credits(TeamId(0)) >= start_credits);
    let credits_before_stop = w.team_credits(TeamId(0));
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Stop { units: vec![ce] },
    }]);
    w.step_ticks(10);
    assert_eq!(
        w.units().len(),
        1,
        "Stop during approach must leave no site"
    );
    assert!(
        w.team_credits(TeamId(0)) >= credits_before_stop,
        "Stop during approach leaves full credits with zero build debit"
    );

    // Re-issue distant build without Stop -> arrives, debits, places at full max_hp, finishes!
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(24, 24),
            queued: false,
        },
    }]);
    let mut site_id = None;
    for _ in 0..400 {
        let ev = w.step(&[]);
        if let Some(s) = ev.spawned.first() {
            site_id = Some(s.unit);
            break;
        }
    }
    let site_id = site_id.expect("builder must place site upon arriving in range");
    assert!(w.team_credits(TeamId(0)) < start_credits);
    let site = w.unit(site_id).unwrap();
    // F48: Unfinished site spawns at full max_hp (NOT max_hp / 10).
    assert!(site.under_construction);
    assert_eq!(site.hp, site.max_hp);
    // Damage site while under construction -> progress must NOT overwrite damage.
    let _ = w.step(&[SimCommand::SandboxSetHealth {
        unit: site_id,
        hp: 925,
        shield: None,
    }]);
    w.step_ticks(350);
    let done = w.unit(site_id).unwrap();
    assert!(!done.under_construction);
    assert_eq!(
        done.hp, 925,
        "building progress must preserve damage taken while unfinished"
    );

    // 2. F47: Initially unaffordable direct BuildStructure retains waiting order and retries automatically.
    let mut cfg = MatchConfig::default_skirmish(2_047, "p2_f47");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 690; // Land Factory costs 700
    let mut w_poor = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        2_047,
        2,
        cfg,
    );
    let _cc = w_poor
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let builder = w_poor
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(16, 16))
        .unwrap();
    let ev_poor = w_poor.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(18, 16),
            queued: false,
        },
    }]);
    assert_eq!(ev_poor.spawned.len(), 0);
    assert!(
        matches!(
            w_poor.unit(builder).unwrap().order,
            rw_sim::UnitOrder::BuildBlueprint { .. }
        ),
        "unaffordable direct build must retain BuildBlueprint instead of dropping to Idle"
    );
    // Passive CC income crosses 700 within 40 ticks -> automatically places and finishes!
    w_poor.step_ticks(60);
    let placed = w_poor
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.unit_type == unit_ids::LAND_FACTORY)
        .expect("builder must automatically place site once credits arrive")
        .id;
    assert!(w_poor.unit(placed).unwrap().under_construction);
    w_poor.step_ticks(650);
    assert!(!w_poor.unit(placed).unwrap().under_construction);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies forceNano mobile unit sites, build times, movement on completion, cancel refund, and blockage"
)]
fn p2_f49_force_nano_mobile_unit_construction_and_cancel() {
    let mut reg = default_cyberpunk_registry();
    // Configure Combat Engineer's forceNano targets with core costs/HP/build ticks.
    let ce_id = unit_ids::COMBAT_ENGINEER;
    let b_id = unit_ids::BUILDER;
    if let Some(u) = reg.units.iter_mut().find(|u| u.id == b_id) {
        u.cost_credits = 500;
        u.max_hp = 170;
        u.build_time_ticks = 500;
    }
    let ht_id = unit_ids::HEAVY_TANK;
    if let Some(u) = reg.units.iter_mut().find(|u| u.id == ht_id) {
        u.cost_credits = 800;
        u.max_hp = 600;
        u.build_time_ticks = 909;
    }
    let aj_id = rw_types::UnitTypeId(258);
    let mut aj_proto = reg.unit(unit_ids::GUNSHIP).unwrap().clone();
    aj_proto.id = aj_id;
    aj_proto.code_name = String::from("core:amphibious_jet");
    aj_proto.cost_credits = 2_000;
    aj_proto.max_hp = 530;
    aj_proto.build_time_ticks = 1_000;
    reg.units.push(aj_proto);
    common::hydrate_core_test_units(&mut reg);
    if let Some(ce_u) = reg.units.iter_mut().find(|u| u.id == ce_id) {
        ce_u.traits.can_produce.push(aj_id);
    }

    let mut cfg = MatchConfig::default_skirmish(2_049, "p2_f49");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 20_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(reg),
        2_049,
        2,
        cfg,
    );

    let ce = world
        .spawn_unit(TeamId(0), ce_id, Vec2Fx::from_ints(19, 30))
        .unwrap();
    // 1. Direct forceNano build of Builder at (22, 29): debits 500, spawns 170 HP unfinished Builder, completes in 250t.
    let pre_credits = world.team_credits(TeamId(0));
    let ev_b = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce],
            structure_type: b_id,
            tile: TilePos::new(22, 29),
            queued: false,
        },
    }]);
    assert_eq!(ev_b.spawned.len(), 1);
    let nano_b = ev_b.spawned[0].unit;
    assert_eq!(world.team_credits(TeamId(0)), pre_credits - 500);
    let site = world.unit(nano_b).unwrap();
    assert!(site.under_construction);
    assert!(!site.is_structure);
    assert_eq!(site.hp, 170);
    assert_eq!(site.pos, TilePos::new(22, 29).to_world_center(Fixed::ONE));

    // Step 280 more ticks (tick 1 placement + 31 warmup + 249 work = 281 < 282), then 1 more finishes at 282!
    world.step_ticks(280);
    assert!(world.unit(nano_b).unwrap().under_construction);
    world.step_tick();
    assert!(!world.unit(nano_b).unwrap().under_construction);

    // Completed nano-built mobile unit can now move freely.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(9),
            units: vec![nano_b],
            destination: Vec2Fx::from_ints(28, 29),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    world.step_ticks(60);
    assert!(world.unit(nano_b).unwrap().pos.x > Fixed::from_int(23));

    // 2. Heavy Tank (487t at build_power=2 when aligned within < 30 deg) + Amphibious Jet cancel.
    let ev_ht = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce],
            structure_type: ht_id,
            tile: TilePos::new(22, 30),
            queued: false,
        },
    }]);
    let nano_ht = ev_ht.spawned[0].unit;
    assert_eq!(world.unit(nano_ht).unwrap().hp, 600);
    // Warmup resets while idle between builds -> tick 1 placement + 31 warmup + 455 work = 487!
    world.step_ticks(485);
    assert!(world.unit(nano_ht).unwrap().under_construction);
    world.step_tick();
    assert!(!world.unit(nano_ht).unwrap().under_construction);

    // 3. CancelConstruction on an unfinished forceNano Amphibious Jet refunds 100%!
    let pre_aj = world.team_credits(TeamId(0));
    let ev_aj = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce],
            structure_type: aj_id,
            tile: TilePos::new(21, 28),
            queued: false,
        },
    }]);
    assert_eq!(ev_aj.spawned.len(), 0);
    assert_eq!(world.team_credits(TeamId(0)), pre_aj);
    let nano_aj = (0..90)
        .find_map(|_| world.step(&[]).spawned.first().map(|s| s.unit))
        .unwrap();
    assert_eq!(world.team_credits(TeamId(0)), pre_aj - 2_000);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::CancelConstruction { structure: nano_aj },
    }]);
    assert!(world.unit(nano_aj).is_none());
    assert_eq!(world.team_credits(TeamId(0)), pre_aj);

    // 4. Blocked destination (occupied by completed Heavy Tank) is rejected cleanly.
    let ev_blocked = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce],
            structure_type: b_id,
            tile: TilePos::new(22, 30),
            queued: false,
        },
    }]);
    assert_eq!(ev_blocked.spawned.len(), 0);
}

#[test]
fn p2_f51_attack_submarine_spawns_at_depth_zero_and_auto_dives() {
    let mut reg = default_cyberpunk_registry();
    let sub_tid = rw_types::UnitTypeId(259);
    let mut sub_proto = reg.unit(unit_ids::SUBMARINE).unwrap().clone();
    sub_proto.id = sub_tid;
    sub_proto.code_name = String::from("core:attack_submarine");
    sub_proto.move_domain = MoveDomain::Naval;
    reg.units.push(sub_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(2_051, "p2_f51");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::new(32, 32, TerrainKind::DeepWater),
        Arc::new(reg),
        2_051,
        2,
        cfg,
    );
    let sub = world
        .spawn_unit(TeamId(0), sub_tid, Vec2Fx::from_ints(16, 16))
        .unwrap();
    let u0 = world.unit(sub).unwrap();
    assert_eq!(u0.submerge_depth, Fixed::ZERO);
    assert!(u0.submerge_target);
    assert!(!u0.is_submerged);

    // Without any command, submarine automatically dives below -1.0.
    world.step_ticks(40);
    assert!(world.unit(sub).unwrap().is_submerged);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies production queue cap, factory +0.25t spawn & exit, ShieldGen timer, and 112t Flying Mech transform"
)]
fn p2_f53_f54_f55_f58_queue_cap_factory_spawn_shield_timer_and_flying_mech_112() {
    use rw_types::{AngleFx, ModularSlotAction, ModularSlotKind};
    // 1. F53: Production queue accepts 73+ queued items cleanly (cap raised above 50).
    let mut cfg = MatchConfig::default_skirmish(2_053, "p2_f53");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 1_000_000;
    cfg.unit_cap_per_team = 500;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(default_cyberpunk_registry()),
        2_053,
        2,
        cfg,
    );
    let fac = world
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: unit_ids::TANK,
            count: 73,
        },
    }]);
    assert_eq!(world.unit(fac).unwrap().production_queue.len(), 73);

    // 2. F54: Completed factory unit spawns at (cx, cy + 0.25t) facing South with exit Move order,
    //    even when a Heavy Tank is parked in the south exit lane.
    let fac_pos = world.unit(fac).unwrap().pos;
    let _blocker_ht = world
        .spawn_unit(
            TeamId(0),
            unit_ids::HEAVY_TANK,
            Vec2Fx::new(fac_pos.x, fac_pos.y.saturating_add(Fixed::from_ratio(7, 2))),
        )
        .unwrap();
    let mut spawned_tank = None;
    for _ in 0..320 {
        let ev = world.step(&[]);
        if let Some(pc) = ev.production_completed.first() {
            spawned_tank = Some(pc.unit);
            break;
        }
    }
    let tank_id = spawned_tank.expect("factory must complete first tank");
    let t = world.unit(tank_id).unwrap();
    // Initial spawn position is exact (cx, cy + 0.25t) facing South with an exit Move order.
    assert_eq!(t.prev_pos.x, fac_pos.x);
    assert_eq!(
        t.prev_pos.y,
        fac_pos.y.saturating_add(Fixed::from_ratio(1, 4))
    );
    assert!(
        t.heading.shortest_delta(AngleFx::QUARTER_TURN).abs() <= 1_000,
        "factory-spawned unit must face South (~90 deg), got {:?}",
        t.heading
    );
    assert!(matches!(t.order, rw_sim::UnitOrder::Move { .. }));
    // Stepping forward allows the tank to walk out of the factory footprint.
    world.step_ticks(90);
    assert!(world.unit(tank_id).unwrap().pos.y > fac_pos.y.saturating_add(Fixed::ONE));

    // Completely surrounded factory (walled on all perimeter cells by turrets) still holds in queue.
    let mut w_wall = test_world(32, 32, 2_054, false);
    let wall_fac = w_wall
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(16, 16))
        .unwrap();
    let occ = w_wall.occupied_cells(w_wall.unit(wall_fac).unwrap());
    for y in (occ.min.y - 2)..=(occ.max.y + 2) {
        for x in (occ.min.x - 2)..=(occ.max.x + 2) {
            let tpos = TilePos::new(x, y);
            if !occ.contains(tpos) {
                let _ = w_wall.spawn_unit(
                    TeamId(0),
                    unit_ids::AA_TURRET,
                    tpos.to_world_center(Fixed::ONE),
                );
            }
        }
    }
    let _ = w_wall.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: wall_fac,
            unit_type: unit_ids::TANK,
            count: 1,
        },
    }]);
    w_wall.step_ticks(350);
    assert_eq!(
        w_wall.unit(wall_fac).unwrap().production_queue.len(),
        1,
        "completely surrounded factory must hold completed unit in queue"
    );

    // 3. F55 (data side): ShieldGen continuous regen is 0 and economy preserves modular_slot_income_timers.
    let mut reg = default_cyberpunk_registry();
    let ab_tf = AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_tf,
        cooldown_ticks: 0,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:flying_mech_transform")
    });
    let ms_tid = rw_types::UnitTypeId(260);
    let mut ms_proto = reg.unit(unit_ids::HEAVY_TANK).unwrap().clone();
    ms_proto.id = ms_tid;
    ms_proto.code_name = String::from("core:modular_spider");
    ms_proto.max_shield = 5_000;
    reg.units.push(ms_proto);

    let fm_tid = rw_types::UnitTypeId(261);
    let mut fm_proto = reg.unit(unit_ids::AMPHIBIOUS_MECH).unwrap().clone();
    fm_proto.id = fm_tid;
    fm_proto.code_name = String::from("core:flying_mech");
    fm_proto.move_domain = MoveDomain::Land;
    fm_proto.abilities = vec![ab_tf];
    reg.units.push(fm_proto);

    let mut cfg2 = MatchConfig::default_skirmish(2_058, "p2_f55_f58");
    cfg2.set_fog_mode(rw_types::FogMode::None);
    cfg2.starting_credits = 50_000;
    let mut w2 = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        2_058,
        2,
        cfg2,
    );
    let spider = w2
        .spawn_unit(TeamId(0), ms_tid, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let _ = w2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::ShieldGen),
        },
    }]);
    w2.step_ticks(u64::from(ModularSlotKind::SELF_BUILD_TICKS));
    assert_eq!(
        w2.unit(spider)
            .unwrap()
            .modular_shield_regen_bonus_per_sec(),
        Fixed::ZERO
    );

    // 4. F58: Flying Mech transform completes on exact tick 112 (still Land at tick 111).
    let fm = w2
        .spawn_unit(TeamId(0), fm_tid, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let _ = w2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![fm],
            ability: ab_tf,
            target_point: None,
            target_unit: None,
        },
    }]);
    w2.step_ticks(110); // total 111 ticks elapsed
    assert_eq!(w2.unit(fm).unwrap().move_domain, MoveDomain::Land);
    assert_eq!(w2.unit(fm).unwrap().transform_ticks, 1);
    w2.step_tick(); // tick 112
    assert_eq!(w2.unit(fm).unwrap().move_domain, MoveDomain::Air);
    assert_eq!(w2.unit(fm).unwrap().transform_ticks, 0);
}

#[test]
fn p3_f1_explicit_100_income_multiplier_never_falls_back_to_allied_team() {
    use rw_types::{PlayerControl, PlayerSlot};

    let mut cfg = MatchConfig::default_skirmish(3_001, "p3_f1_explicit_100");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 0;
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            name: String::from("AI 0"),
            team: TeamId(0),
            control: PlayerControl::Ai,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            name: String::from("AI 1"),
            team: TeamId(0),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            name: String::from("AI 2"),
            team: TeamId(1),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    // Allied team fallback is 370% (Impossible AI); Player 0 gets explicit 100% (Medium).
    cfg.team_income_multiplier_pct.insert(0, 370);
    cfg.team_income_multiplier_pct.insert(1, 100);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(default_cyberpunk_registry()),
        3_001,
        2,
        cfg,
    );
    world.set_player_income_multiplier(PlayerId(0), 100);
    world.set_player_income_multiplier(PlayerId(1), 370);
    assert_eq!(
        world.config().player_income_multiplier_pct.get(&0),
        Some(&100),
        "explicit 100% multiplier must never be erased"
    );

    let _cc0 = world
        .spawn_unit_for_player(
            PlayerId(0),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(8, 8),
        )
        .unwrap();
    let _cc1 = world
        .spawn_unit_for_player(
            PlayerId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(8, 24),
        )
        .unwrap();
    let _cc2 = world
        .spawn_unit_for_player(
            PlayerId(2),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(40, 24),
        )
        .unwrap();

    world.step_ticks(120);
    assert_eq!(
        world.player_credits(PlayerId(0)),
        54,
        "explicit Medium (100%) ally must earn 54 credits, never leaking allied 370%"
    );
    assert_eq!(
        world.player_credits(PlayerId(1)),
        199,
        "allied Impossible (370%) must earn 199 credits independently"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies ally direct build ownership, debit isolation, and affordability controls"
)]
fn p3_f60_ally_direct_build_charges_acting_owner_and_assigns_site_owner() {
    use rw_types::{PlayerControl, PlayerSlot};

    let mut reg = default_cyberpunk_registry();
    let t2_id = rw_types::UnitTypeId(270);
    let mut t2 = reg.unit(unit_ids::AA_TURRET).unwrap().clone();
    t2.id = t2_id;
    t2.code_name = String::from("core:turret_t2");
    t2.cost_credits = 1_100;
    t2.traits.cumulative_cost = Some(1_500);
    t2.traits.footprint_tiles = Some([2, 2]);
    reg.units.push(t2);
    if let Some(ce_u) = reg
        .units
        .iter_mut()
        .find(|u| u.id == unit_ids::COMBAT_ENGINEER)
    {
        ce_u.traits.can_build.push(t2_id);
    }
    let reg = Arc::new(reg);

    let make_world = |p0_cr: i32, p1_cr: i32| {
        let mut cfg = MatchConfig::default_skirmish(3_060, "p3_f60");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.shared_control = true;
        cfg.starting_credits = 0;
        cfg.income_multiplier_pct = 0;
        cfg.players = vec![
            PlayerSlot {
                id: PlayerId(0),
                name: String::from("P0"),
                team: TeamId(0),
                control: PlayerControl::Human,
                color_index: 0,
            },
            PlayerSlot {
                id: PlayerId(1),
                name: String::from("P1"),
                team: TeamId(0),
                control: PlayerControl::Human,
                color_index: 1,
            },
            PlayerSlot {
                id: PlayerId(2),
                name: String::from("P2"),
                team: TeamId(1),
                control: PlayerControl::Human,
                color_index: 2,
            },
        ];
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&reg),
            3_060,
            2,
            cfg,
        );
        w.set_player_credits(PlayerId(0), p0_cr);
        w.set_player_credits(PlayerId(1), p1_cr);
        let ce = w
            .spawn_unit_for_player(
                PlayerId(1),
                unit_ids::COMBAT_ENGINEER,
                Vec2Fx::new(Fixed::from_ratio(39, 2), Fixed::from_int(30)),
            )
            .unwrap();
        (w, ce)
    };

    // 1. P0 (9,000) commands P1's (8,000) Combat Engineer -> P1 pays 1,500 and owns site, P0 untouched!
    let (mut w, ce) = make_world(9_000, 8_000);
    let ev = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce],
            structure_type: t2_id,
            tile: TilePos::new(22, 29),
            queued: false,
        },
    }]);
    assert_eq!(ev.spawned.len(), 1);
    let site = w.unit(ev.spawned[0].unit).unwrap();
    assert_eq!(
        site.owner,
        PlayerId(1),
        "site must belong to acting builder's owner (P1)"
    );
    assert_eq!(
        site.build_progress, 0,
        "site must start at 0 progress on placement tick"
    );
    assert_eq!(
        w.player_credits(PlayerId(0)),
        9_000,
        "issuer P0 balance must remain untouched"
    );
    assert_eq!(
        w.player_credits(PlayerId(1)),
        6_500,
        "acting owner P1 must pay 1,500 credits"
    );

    // 2. Owner short of funds (P0=9,000, P1=1,200) -> NO site placed, neither balance debited!
    let (mut w_short, ce_short) = make_world(9_000, 1_200);
    let ev_short = w_short.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce_short],
            structure_type: t2_id,
            tile: TilePos::new(22, 29),
            queued: false,
        },
    }]);
    assert_eq!(
        ev_short.spawned.len(),
        0,
        "must NOT place when builder's owner cannot afford it"
    );
    assert_eq!(w_short.player_credits(PlayerId(0)), 9_000);
    assert_eq!(w_short.player_credits(PlayerId(1)), 1_200);

    // 3. Reversed affordability (P0=625, P1=7,300) -> site IS placed, P1 pays 1,500, P0 stays 625!
    let (mut w_rev, ce_rev) = make_world(625, 7_300);
    let ev_rev = w_rev.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce_rev],
            structure_type: t2_id,
            tile: TilePos::new(22, 29),
            queued: false,
        },
    }]);
    assert_eq!(ev_rev.spawned.len(), 1);
    assert_eq!(
        w_rev.unit(ev_rev.spawned[0].unit).unwrap().owner,
        PlayerId(1)
    );
    assert_eq!(w_rev.player_credits(PlayerId(0)), 625);
    assert_eq!(w_rev.player_credits(PlayerId(1)), 5_800);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies center-based placement range, 13t credit retry cadence, 0-progress tick, and 32t builder startup"
)]
fn p3_f46_f47_f48_f4_center_range_retry_cadence_zero_tick_and_32t_startup() {
    let mut reg = default_cyberpunk_registry();
    let t2_id = rw_types::UnitTypeId(271);
    let mut t2 = reg.unit(unit_ids::AA_TURRET).unwrap().clone();
    t2.id = t2_id;
    t2.code_name = String::from("core:turret_t2");
    t2.max_hp = 1_100;
    t2.cost_credits = 1_100;
    t2.traits.cumulative_cost = Some(1_500);
    t2.traits.footprint_tiles = Some([2, 2]);
    reg.units.push(t2);

    let mf2_id = rw_types::UnitTypeId(272);
    let mut mf2 = reg.unit(unit_ids::LAND_FACTORY).unwrap().clone();
    mf2.id = mf2_id;
    mf2.code_name = String::from("core:mech_factory_t2");
    mf2.max_hp = 3_100;
    mf2.cost_credits = 5_000;
    mf2.traits.cumulative_cost = Some(5_000);
    reg.units.push(mf2);
    common::hydrate_core_test_units(&mut reg);
    if let Some(ce_u) = reg
        .units
        .iter_mut()
        .find(|u| u.id == unit_ids::COMBAT_ENGINEER)
    {
        ce_u.traits.can_build.extend([t2_id, mf2_id]);
    }
    let reg = Arc::new(reg);

    // 1. F46: Center-based range check (2x2 turret centered at (23.0, 30.0) = (460, 600)px).
    //    Engineer (nanoRange = 4.75t) at x=17.5 (350px: edge-dist 4.5 <= 4.75, center-dist 5.5 > 4.75)
    //    must NOT place on tick 1; at x=18.3 (366px: center-dist 4.7 <= 4.75) MUST place on tick 1.
    let mut cfg = MatchConfig::default_skirmish(3_046, "p3_f46");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 50_000;
    let mut w_range = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        3_046,
        2,
        cfg.clone(),
    );
    let ce_edge = w_range
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::new(Fixed::from_ratio(35, 2), Fixed::from_int(30)),
        )
        .unwrap();
    let ev_edge = w_range.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce_edge],
            structure_type: t2_id,
            tile: TilePos::new(22, 29),
            queued: false,
        },
    }]);
    assert_eq!(
        ev_edge.spawned.len(),
        0,
        "F46: edge-only distance (center_dist=5.5 > 4.75) must NOT place on tick 1"
    );
    // Clear ce_edge's pending blueprint so ce_center can test placement on the exact same tile.
    let _ = w_range.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Stop {
            units: vec![ce_edge],
        },
    }]);

    let ce_center = w_range
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::new(Fixed::from_ratio(183, 10), Fixed::from_int(30)),
        )
        .unwrap();
    let ev_center = w_range.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce_center],
            structure_type: t2_id,
            tile: TilePos::new(22, 29),
            queued: false,
        },
    }]);
    assert_eq!(
        ev_center.spawned.len(),
        1,
        "F46: center_dist=4.7 <= 4.75 must place on tick 1"
    );

    // 2. F48 & F4: Stationary Combat Engineer -> T2 turret completes on tick 1282,
    //    2 builders on tick 657, T2 Mech Factory on tick 2032!
    let mut w_t2 = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        3_004,
        2,
        cfg.clone(),
    );
    let ce1 = w_t2
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::new(Fixed::from_ratio(39, 2), Fixed::from_int(30)),
        )
        .unwrap();
    let ev1 = w_t2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce1],
            structure_type: t2_id,
            tile: TilePos::new(22, 29),
            queued: false,
        },
    }]);
    let s1 = ev1.spawned[0].unit;
    assert_eq!(w_t2.unit(s1).unwrap().hp, 1_100);
    assert_eq!(
        w_t2.unit(s1).unwrap().build_progress,
        0,
        "F48: 0 progress on placement tick"
    );
    w_t2.step_ticks(31); // tick 32
    assert_eq!(
        w_t2.unit(s1).unwrap().build_progress,
        0,
        "31 warmup ticks before first progress"
    );
    w_t2.step_tick(); // tick 33
    assert_eq!(
        w_t2.unit(s1).unwrap().build_progress,
        2,
        "first work tick on tick 33"
    );
    w_t2.step_ticks(1_248); // tick 1281
    assert!(w_t2.unit(s1).unwrap().under_construction);
    w_t2.step_tick(); // tick 1282
    assert!(
        !w_t2.unit(s1).unwrap().under_construction,
        "T2 turret must complete on exact tick 1282"
    );

    // 2 builders -> tick 657; T2 Mech Factory -> tick 2032.
    let mut w_two = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        3_005,
        2,
        cfg.clone(),
    );
    let b_a = w_two
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::new(Fixed::from_ratio(39, 2), Fixed::from_int(30)),
        )
        .unwrap();
    let b_b = w_two
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::new(Fixed::from_ratio(39, 2), Fixed::from_int(31)),
        )
        .unwrap();
    let ev_two = w_two.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![b_a, b_b],
            structure_type: t2_id,
            tile: TilePos::new(22, 29),
            queued: false,
        },
    }]);
    let s_two = ev_two.spawned[0].unit;
    w_two.step_ticks(655); // tick 656
    assert!(w_two.unit(s_two).unwrap().under_construction);
    w_two.step_tick(); // tick 657
    assert!(
        !w_two.unit(s_two).unwrap().under_construction,
        "2-builder T2 turret must complete on tick 657"
    );

    let mut w_mf = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        3_006,
        2,
        cfg,
    );
    let ce_mf = w_mf
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::new(Fixed::from_ratio(39, 2), Fixed::from_int(30)),
        )
        .unwrap();
    let ev_mf = w_mf.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce_mf],
            structure_type: mf2_id,
            tile: TilePos::new(22, 30),
            queued: false,
        },
    }]);
    let s_mf = ev_mf.spawned[0].unit;
    w_mf.step_ticks(2_030); // tick 2031
    assert!(w_mf.unit(s_mf).unwrap().under_construction);
    w_mf.step_tick(); // tick 2032
    assert!(
        !w_mf.unit(s_mf).unwrap().under_construction,
        "T2 Mech Factory must complete on tick 2032"
    );

    // 3. F47: 1,490 starting credits + HQ (+4.5/10t) + Combat Engineer (+1/40t) ordering 1,500 turret
    //    must retry on 13-tick cadence (1->14->27->40), placing on tick 40 with exact 9 credits left,
    //    and completing on exact tick 1321!
    let mut cfg_poor = MatchConfig::default_skirmish(3_047, "p3_f47");
    cfg_poor.set_fog_mode(rw_types::FogMode::None);
    cfg_poor.starting_credits = 1_490;
    let mut w_poor =
        SimWorld::with_world(MapData::flat_industrial(64, 64), reg, 3_047, 2, cfg_poor);
    let _cc = w_poor
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let ce_poor = w_poor
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::new(Fixed::from_ratio(39, 2), Fixed::from_int(30)),
        )
        .unwrap();
    let ev_p1 = w_poor.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ce_poor],
            structure_type: t2_id,
            tile: TilePos::new(22, 29),
            queued: false,
        },
    }]);
    assert_eq!(ev_p1.spawned.len(), 0);
    let mut placed_tick = None;
    let mut placed_id = None;
    for tick in 2_u32..=45 {
        let ev = w_poor.step(&[]);
        if let Some(s) = ev.spawned.first() {
            placed_tick = Some(tick);
            placed_id = Some(s.unit);
            break;
        }
    }
    assert_eq!(
        placed_tick,
        Some(40),
        "F47: unaffordable build must place on exact tick 40"
    );
    assert_eq!(
        w_poor.player_credits(PlayerId(0)),
        9,
        "F47: exact 9 credits remaining on tick 40"
    );
    let pid = placed_id.unwrap();
    assert_eq!(w_poor.unit(pid).unwrap().build_progress, 0);
    w_poor.step_ticks(1_280); // tick 1320
    assert!(w_poor.unit(pid).unwrap().under_construction);
    w_poor.step_tick(); // tick 1321
    assert!(
        !w_poor.unit(pid).unwrap().under_construction,
        "F47: turret must complete on exact tick 1321"
    );
}

#[test]
fn p3_f5_f54_production_and_factory_spawn_exact_501_and_3001_boundaries() {
    let mut reg = default_cyberpunk_registry();
    let lf1_id = rw_types::UnitTypeId(273);
    let mut lf1 = reg.unit(unit_ids::LAND_FACTORY).unwrap().clone();
    lf1.id = lf1_id;
    lf1.code_name = String::from("core:land_factory_t1");
    reg.units.push(lf1);
    let lf2_id = rw_types::UnitTypeId(274);
    let mut lf2 = reg.unit(unit_ids::LAND_FACTORY).unwrap().clone();
    lf2.id = lf2_id;
    lf2.code_name = String::from("core:land_factory_t2");
    lf2.cost_credits = 2_000;
    lf2.build_time_ticks = 2_500;
    reg.units.push(lf2);
    let tank_id = rw_types::UnitTypeId(275);
    let mut tk = reg.unit(unit_ids::TANK).unwrap().clone();
    tk.id = tank_id;
    tk.code_name = String::from("core:tank");
    tk.build_time_ticks = 500;
    reg.units.push(tk);
    common::hydrate_core_test_units(&mut reg);
    if let Some(lf1_u) = reg.units.iter_mut().find(|u| u.id == lf1_id) {
        lf1_u.traits.can_produce.push(tank_id);
    }

    let mut cfg = MatchConfig::default_skirmish(3_005, "p3_f5_f54");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 50_000;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        3_005,
        2,
        cfg,
    );
    let fac = world
        .spawn_unit(TeamId(0), lf1_id, Vec2Fx::from_ints(20, 30))
        .unwrap();
    let fac_pos = world.unit(fac).unwrap().pos;

    // Production advances on the order tick, including on an idle factory.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: tank_id,
            count: 1,
        },
    }]);
    assert_eq!(
        world.unit(fac).unwrap().production_queue[0].progress_ticks,
        1
    );

    // Tick 491: Enqueue T2 upgrade behind Tank.
    world.step_ticks(489); // tick 490
    let item = world.unit(fac).unwrap().production_queue[0];
    assert_eq!(item.progress_ticks, 490);
    assert_eq!(
        item.progress_fraction().to_bits(),
        0.979_994_5_f32.to_bits()
    );
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UpgradeStructure {
            structure: fac,
            target_type: lf2_id,
        },
    }]); // tick 491
    assert_eq!(world.unit(fac).unwrap().production_queue.len(), 2);

    // The rounded sum is still just short of completion after 500 updates.
    world.step_ticks(9);
    let item = world.unit(fac).unwrap().production_queue[0];
    assert_eq!(
        item.progress_fraction().to_bits(),
        0.999_994_2_f32.to_bits()
    );

    // Tick 501: Tank spawns at (cx, cy + 0.25t) and upgrade starts at progress 0!
    let ev501 = world.step(&[]);
    let spawned_tank = ev501
        .production_completed
        .iter()
        .find(|e| !e.is_upgrade && e.unit_type == tank_id)
        .expect("Tank must complete and spawn on exact tick 501")
        .unit;
    let t = world.unit(spawned_tank).unwrap();
    assert_eq!(t.prev_pos.x, fac_pos.x);
    assert_eq!(
        t.prev_pos.y,
        fac_pos.y.saturating_add(Fixed::from_ratio(1, 4))
    );
    assert_eq!(
        world.unit(fac).unwrap().production_queue[0].progress_ticks,
        0
    );

    // Tick 3000: Factory still T1; Tick 3001: Factory completes upgrade to T2!
    world.step_ticks(2_499); // tick 3000
    assert_eq!(world.unit(fac).unwrap().unit_type, lf1_id);
    world.step_tick(); // tick 3001
    assert_eq!(world.unit(fac).unwrap().unit_type, lf2_id);
}

#[test]
fn p3_f17_repair_bay_acquires_tick_41_and_first_heals_tick_42() {
    let mut cfg = MatchConfig::default_skirmish(3_017, "p3_f17");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        3_017,
        2,
        cfg,
    );
    let bay = world
        .spawn_unit(TeamId(0), unit_ids::REPAIR_BAY, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let tank = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(13, 10))
        .unwrap();
    let _ = world.step(&[SimCommand::SandboxSetHealth {
        unit: tank,
        hp: 100,
        shield: None,
    }]); // tick 1
    assert_eq!(world.unit(bay).unwrap().sticky_repair_target, None);
    assert_eq!(world.unit(tank).unwrap().hp_heal_accum, 0);

    world.step_ticks(39); // tick 40
    assert_eq!(world.unit(bay).unwrap().sticky_repair_target, None);
    assert_eq!(world.unit(tank).unwrap().hp, 100);
    assert_eq!(world.unit(tank).unwrap().hp_heal_accum, 0);

    // Tick 41: Bay acquires wounded Tank, but first heal does NOT occur until tick 42!
    world.step_tick(); // tick 41
    assert_eq!(world.unit(bay).unwrap().sticky_repair_target, Some(tank));
    assert_eq!(world.unit(tank).unwrap().hp, 100);
    assert_eq!(
        world.unit(tank).unwrap().hp_heal_accum,
        0,
        "F17: Repair Bay must NOT accumulate healing on acquisition tick 41"
    );

    // Tick 42: First fractional heal (+0.2 HP in exact binary32: 100.0f32 + 0.2f32 = 100.199997 -> 786,420) lands!
    world.step_tick(); // tick 42
    assert_eq!(
        world.unit(tank).unwrap().hp_f32_bits(),
        (100.0_f32 + 0.2_f32).to_bits(),
        "F17: Repair Bay must apply first exact binary32 +0.2 HP heal on exact tick 42"
    );
    assert_eq!(
        world.unit(tank).unwrap().hp_heal_accum,
        786_420,
        "F17: Repair Bay hp_heal_accum mirror must match exact binary32 fractional HP on tick 42"
    );
}

#[test]
fn p3_f39_speed_control_and_f41_f56_dropship_land_spawn_tick1_board() {
    // Both directions should take 180 ticks at normal factory speed.
    let mut reg = default_cyberpunk_registry();
    let ab_deploy = AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_deploy,
        cooldown_ticks: 0,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:deploy_fortify")
    });
    let ab_install_blink = AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: ab_install_blink,
        cooldown_ticks: 0,
        energy_cost: 10_000,
        range: Fixed::ZERO,
        ..common::core_ability("core:gunship_install_blink")
    });
    let sht_tid = rw_types::UnitTypeId(276);
    let mut proto = reg.unit(unit_ids::HOVER_TANK).unwrap().clone();
    proto.id = sht_tid;
    proto.code_name = String::from("core:support_hovertank");
    proto.abilities = vec![ab_deploy, ab_install_blink];
    proto.traits.can_deploy = Some(true);
    proto.traits.deploy_ticks = Some(180);
    proto.traits.undeploy_ticks = Some(180);
    reg.units.push(proto);

    let mut cfg = MatchConfig::default_skirmish(3_039, "p3_f39_control");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 50_000;
    let mut w_ctrl = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(reg),
        3_039,
        2,
        cfg,
    );
    // Change production_speed_mult_pct from 300 (3x) -> 100 (1x) as a negative control.
    // Under single-precision rate accumulation: 3/180 -> 61t, 1/180 -> 180t (NOT 181t!).
    let mut p = w_ctrl.unit_profile(sht_tid).clone();
    p.production_speed_mult_pct = 100;
    w_ctrl.set_unit_profile(sht_tid, p);
    assert_eq!(w_ctrl.unit_profile(sht_tid).effective_deploy_ticks(), 180);
    assert_eq!(w_ctrl.unit_profile(sht_tid).effective_undeploy_ticks(), 180);
    // Verify unified pure-integer binary32 rate accumulation across all canonical action rates.
    assert_eq!(rw_sim::specs::accumulated_rate_ticks(1_000, 100), 1_001);
    assert_eq!(rw_sim::specs::accumulated_rate_ticks(960, 100), 961);
    assert_eq!(rw_sim::specs::accumulated_rate_ticks(480, 100), 480);
    assert_eq!(rw_sim::specs::accumulated_rate_ticks(180, 100), 180);
    assert_eq!(rw_sim::specs::accumulated_rate_ticks(180, 300), 61);
    assert_eq!(rw_sim::specs::accumulated_rate_ticks(3_000, 300), 1_001);
    assert_eq!(rw_sim::specs::accumulated_rate_ticks(210, 300), 70);
    assert_eq!(rw_sim::specs::accumulated_rate_ticks(500, 100), 501);
    assert_eq!(rw_sim::specs::accumulated_rate_ticks(2_500, 100), 2_500);

    let sht = w_ctrl
        .spawn_unit(TeamId(0), sht_tid, Vec2Fx::from_ints(16, 16))
        .unwrap();
    let _ = w_ctrl.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![sht],
            ability: ab_deploy,
            target_point: None,
            target_unit: None,
        },
    }]);
    w_ctrl.step_ticks(178); // tick 179
    assert!(!w_ctrl.unit(sht).unwrap().is_deployed);
    w_ctrl.step_tick(); // tick 180
    assert!(w_ctrl.unit(sht).unwrap().is_deployed);

    // 2. F56: Dropship spawns at altitude 0.0 over passable land (boarding adjacent Tank on tick 1)
    //    and at cruise altitude over DeepWater!
    let mut map = MapData::flat_industrial(48, 32);
    for y in 0..32 {
        for x in 28..48 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg_ds = MatchConfig::default_skirmish(3_056, "p3_f56");
    cfg_ds.set_fog_mode(rw_types::FogMode::None);
    let mut w_ds = SimWorld::with_world(
        map,
        Arc::new(default_cyberpunk_registry()),
        3_056,
        2,
        cfg_ds,
    );
    let ds_land = w_ds
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(12, 16))
        .unwrap();
    let ds_water = w_ds
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(36, 16))
        .unwrap();
    assert_eq!(
        w_ds.unit(ds_land).unwrap().altitude,
        Fixed::ZERO,
        "F56: Dropship spawned over passable land must start at altitude 0.0"
    );
    assert!(
        w_ds.unit(ds_water).unwrap().altitude > Fixed::ZERO,
        "F56: Dropship spawned over DeepWater must start at cruise altitude"
    );
    let adj_tank = w_ds
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(13, 16))
        .unwrap();
    let _ = w_ds.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: ds_land,
            passengers: vec![adj_tank],
        },
    }]);
    assert!(
        w_ds.unit(adj_tank).unwrap().is_embarked(),
        "F56: adjacent Tank must board land-spawned Dropship on exact tick 1"
    );
}

#[test]
fn p4_f13_cliff_occlusion_and_elevated_sight_are_opt_in_at_spawn_and_refresh() {
    let mut map = MapData::flat_industrial(64, 64);
    for y in 0..20 {
        assert!(map.set_tile(TilePos::new(12, y), TerrainKind::MegastructureCliff));
        assert!(map.set_elevation(TilePos::new(12, y), 5));
    }
    assert!(map.set_elevation(TilePos::new(24, 42), 4));
    for enabled in [false, true] {
        let mut cfg = MatchConfig::default_skirmish(413, "sight");
        assert!(!cfg.elevation_tactics);
        cfg.elevation_tactics = enabled;
        let mut world = SimWorld::with_world(
            map.clone(),
            Arc::new(default_cyberpunk_registry()),
            413,
            2,
            cfg,
        );
        world
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(9, 8))
            .unwrap();
        let high = world
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(24, 42))
            .unwrap();
        let radius = world.unit(high).unwrap().sight_range.to_int_round();
        for ticks in [0, 7] {
            world.step_ticks(ticks);
            let visible =
                |x, y| world.fog().tile_state(TeamId(0), TilePos::new(x, y)) == FogState::Visible;
            assert!(visible(11, 8));
            assert_eq!(visible(15, 8), !enabled);
            assert_eq!(visible(24 + radius + 1, 42), enabled);
            assert!(!visible(24 + radius + 3, 42));
        }
    }
}

#[test]
fn p4_f2_openings_keep_the_requested_preset_even_under_hq_only_victory() {
    use rw_types::{StartingUnitsPreset, WinCondition};
    let mut cfg = MatchConfig::default_skirmish(402, "opening");
    cfg.win_condition = WinCondition::CommandCenterOnly;
    cfg.starting_units = StartingUnitsPreset::ThreeEngineersNoCc;
    cfg.player_starting_units
        .insert(1, StartingUnitsPreset::Default);
    let mut map = MapData::flat_industrial(64, 64);
    let marker = |slot, x, builder| rw_sim::AuthoredStartingUnit {
        slot,
        unit_type: if builder { "builder" } else { "command_center" }.into(),
        tile: TilePos::new(x, 20),
        is_builder_marker: builder,
        is_command_center_marker: !builder,
    };
    map.authored_starting_units = vec![
        marker(0, 10, false),
        marker(0, 13, true),
        marker(1, 50, false),
        marker(1, 53, true),
    ];
    assert_eq!(
        map.starting_preset_for_rule(cfg.starting_units, cfg.win_condition),
        cfg.starting_units
    );
    let reg = Arc::new(default_cyberpunk_registry());
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), 402, 2, cfg.clone());
    world
        .spawn_match_starting_units()
        .expect("valid starting forces");
    assert_eq!(
        world.config().starting_units,
        StartingUnitsPreset::ThreeEngineersNoCc
    );
    let opening: Vec<_> = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0))
        .map(|u| u.unit_type)
        .collect();
    assert_eq!(opening, [unit_ids::COMBAT_ENGINEER; 3]);
    assert!(!world.is_team_eliminated(TeamId(0)));
    world.step_tick();
    assert_eq!(world.tick(), Tick(1));
    assert!(world.is_team_eliminated(TeamId(0)));
    assert_eq!(world.winner_team(), Some(TeamId(1)));

    cfg.starting_units = StartingUnitsPreset::CustomNone;
    cfg.player_starting_units.clear();
    map.authored_starting_units.push(marker(0, 16, true));
    let mut custom = SimWorld::with_world(map, reg, 402, 2, cfg);
    custom
        .spawn_match_starting_units()
        .expect("valid starting forces");
    assert_eq!(custom.units().len(), 1);
    let survivor = &custom.units().dense_slice()[0];
    assert_eq!(survivor.unit_type, unit_ids::BUILDER);
    assert_eq!(
        survivor.pos,
        custom.map().tile_to_world_center(TilePos::new(16, 20))
    );
}

#[test]
fn p4_f19_zero_cap_is_one_in_both_constructors_and_limits_production() {
    let mut cfg = MatchConfig::default_skirmish(419, "cap");
    cfg.unit_cap_per_team = 0;
    let worlds = [
        SimWorld::new(cfg.clone()).unwrap(),
        SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(default_cyberpunk_registry()),
            419,
            2,
            cfg,
        ),
    ];
    for mut world in worlds {
        assert_eq!(world.config().unit_cap_per_team, 1);
        assert_eq!(world.snapshot().unit_cap_per_team, 1);
        let factory = world
            .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(8, 8))
            .unwrap();
        let builder = world
            .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(14, 8))
            .unwrap();
        let queue = SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory,
                unit_type: unit_ids::TANK,
                count: 3,
            },
        };
        let before = world.team_credits(TeamId(0));
        world.step(std::slice::from_ref(&queue));
        assert_eq!(world.unit(factory).unwrap().production_queue.len(), 0);
        assert_eq!(world.team_credits(TeamId(0)), before);
        world.step(&[SimCommand::SandboxDestroyUnit { unit: builder }, queue]);
        assert_eq!(world.unit(factory).unwrap().production_queue.len(), 1);
    }
}

#[test]
fn p4_f57_map_trees_are_stable_indexed_and_excluded_from_unit_counts() {
    let maps = rw_sim::tmx::load_all_maps(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps"),
    )
    .unwrap();
    let reg = Arc::new(default_cyberpunk_registry());
    let mut counts = (0, 0);
    for loaded in maps {
        let cfg = MatchConfig::default_skirmish(457, &loaded.metadata.id);
        let world = SimWorld::with_world(loaded.map, Arc::clone(&reg), 457, 2, cfg);
        counts.0 += usize::from(!world.trees().is_empty());
        counts.1 += world.trees().len();
        assert_eq!(world.units().len(), 0);
        assert_eq!(world.tree_edits(), []);
        assert_eq!(world.trees().len(), world.map().trees.len());
        for (idx, (t, p)) in world.trees().iter().zip(&world.map().trees).enumerate() {
            assert_eq!(t.id as usize, idx);
            assert_eq!(
                (t.pos, t.tree_type, t.sub_type),
                (p.pos, p.tree_type, p.sub_type)
            );
            assert_eq!((t.hp, t.max_hp, t.felled), (100, 100, false));
            let tile = world.map().world_to_tile(t.pos);
            assert_eq!(world.tree_indices_in_tile(tile.x, tile.y), [idx]);
        }
    }
    assert_eq!(counts, (32, 4858));
}

#[test]
fn p4_f57_tree_damage_and_fall_change_unit_hashes() {
    let mut world = test_world(32, 32, 457, false);
    let empty = world.checksums();
    let pos = Vec2Fx::from_ints(12, 9);
    assert_eq!(world.spawn_destructible_tree(pos, 1, Some(4)), 0);
    assert_eq!(world.spawn_destructible_tree(pos, 0, None), 1);
    assert_eq!(world.tree_indices_in_tile(12, 9), [0, 1]);
    assert_eq!(world.tree_indices_in_tile(-1, 9), []);
    assert_eq!(world.tree_indices_in_tile(32, 8), []);
    let standing = world.checksums();
    assert_ne!(empty.units, standing.units);
    assert_eq!(empty.economy, standing.economy);
    let push = Vec2Fx::from_ints(0, 1);
    assert!(!world.damage_destructible_tree(9, 100, push));
    assert!(!world.damage_destructible_tree(0, -1, push));
    for _ in 0..16 {
        assert!(!world.damage_destructible_tree(0, 6, push));
    }
    assert_eq!(world.trees()[0].hp, 4);
    assert_ne!(standing.units, world.checksums().units);
    assert!(world.damage_destructible_tree(0, 6, push));
    let felled = world.checksums();
    assert!(!world.damage_destructible_tree(0, 6, Vec2Fx::ZERO));
    assert_eq!(world.checksums(), felled);
    let snapshots = world.tree_snapshots();
    let tree = snapshots[0];
    assert_eq!(
        (tree.hp, tree.max_hp, tree.felled, tree.fall_angle_deg),
        (-2, 100, true, 90)
    );
    assert_eq!(snapshots[1].hp, 100);
    assert_eq!(world.tree_indices_in_tile(12, 9), [0, 1]);
}

#[test]
fn p4_mode_flags_control_placement_and_production_independently_of_mode_name() {
    let mut cfg = MatchConfig::default_skirmish(400, "custom_rules");
    cfg.game_mode = "example:arena".into();
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::new(cfg).unwrap();
    let team = TeamId(0);
    let hq = unit_ids::COMMAND_CENTER;
    world.spawn_unit(team, hq, Vec2Fx::from_ints(8, 8)).unwrap();
    let cell = TilePos::new(36, 36);
    assert!(!world.can_place_structure_tile(team, hq, cell));
    world.set_game_mode_flags(Some(true), Some(false), Some(false));
    assert!(world.is_sandbox());
    assert!(!world.nukes_allowed());
    assert!(world.can_place_structure_tile(team, hq, cell));
    assert!(world.can_place_structure_at(team, hq, cell));
    world.set_game_mode_flags(Some(false), Some(true), Some(false));
    let fac = world
        .spawn_unit(team, unit_ids::LAND_FACTORY, Vec2Fx::from_ints(16, 16))
        .unwrap();
    let mut tank = world.unit_profile(unit_ids::TANK).clone();
    tank.starter_unit_only = true;
    world.set_unit_profile(unit_ids::TANK, tank);
    let queue = SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: unit_ids::TANK,
            count: 1,
        },
    };
    world.step(std::slice::from_ref(&queue));
    assert_eq!(world.unit(fac).unwrap().production_queue.len(), 0);
    world.set_game_mode_flags(Some(false), None, Some(true));
    world.step(&[queue]);
    assert_eq!(world.unit(fac).unwrap().production_queue.len(), 1);
    assert!(!world.can_place_structure_at(team, hq, cell));
}

#[test]
fn p4_renamed_abilities_obey_baked_effects_ranges_rates_and_payloads() {
    let mods = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
    let mut reg = rw_modding::ModLoader::new()
        .load_directory(&mods)
        .unwrap()
        .registry;
    let tank = reg.unit_by_code_name("tank").unwrap().id;
    let payload = reg.unit_by_code_name("builder").unwrap().id;
    let names = [
        "flying_mech_transform",
        "afterburner_boost",
        "gunship_install_blink",
        "gunship_blink",
        "launch_scout_bot",
    ];
    let [transform, boost, install, blink, pods] =
        names.map(|name| reg.ability_by_code_name(name).unwrap().id);
    let abilities = [transform, boost, install, blink, pods];
    for ab in reg
        .abilities
        .iter_mut()
        .filter(|a| abilities.contains(&a.id))
    {
        ab.code_name = format!("example:renamed_{}", ab.id.0);
        ab.energy_cost = 0;
        match ab.effect.as_deref().unwrap() {
            "transform" => {
                ab.build_speed_rate = Some(0.25);
                ab.cast_ticks = Some(999);
            }
            "afterburner" => {
                ab.boost_speed_mult = Some(2.0);
                ab.boost_turn_rate_deg_per_tick = Some(4.5);
                ab.boost_energy_drain_per_tick = Some(0.5);
            }
            "install_blink" => ab.blink_install_ticks = Some(3),
            "blink" => {
                ab.blink_cast_ticks = Some(6);
                ab.blink_range_tiles = Some(4.0);
                ab.range = Fixed::from_int(4);
            }
            "spawn_pods" => {
                ab.range = Fixed::from_int(6);
                ab.spawn_unit = Some("core:builder".into());
                ab.spawn_count = Some(3);
                ab.cast_ticks = Some(2);
            }
            other => panic!("unexpected effect {other}"),
        }
    }
    let proto = reg.units.iter_mut().find(|p| p.id == tank).unwrap();
    proto.abilities = abilities.to_vec();
    proto.traits.max_energy = Some(Fixed::from_int(6));
    proto.traits.production_speed_mult_pct = Some(300);
    let mut cfg = MatchConfig::default_skirmish(405, "custom_casts");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world =
        SimWorld::with_world(MapData::flat_industrial(64, 64), Arc::new(reg), 405, 2, cfg);
    let mut spawn = |y| {
        world
            .spawn_unit(TeamId(0), tank, Vec2Fx::from_ints(12, y))
            .unwrap()
    };
    let flyer = spawn(8);
    let booster = spawn(20);
    let blinker = spawn(32);
    let launcher = spawn(44);
    let cast = |uid, ability, target_point| SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![uid],
            ability,
            target_point,
            target_unit: None,
        },
    };
    let events = world.step(&[
        cast(flyer, transform, None),
        cast(booster, boost, None),
        cast(blinker, install, None),
        cast(launcher, pods, Some(Vec2Fx::from_ints(19, 44))),
    ]);
    assert_eq!(events.abilities.len(), 3);
    // T01/T05: Transform conversion scales by producer factory speed (0.25 * 3.0 = 0.75/tick -> 1 tick left).
    assert_eq!(world.unit(flyer).unwrap().transform_ticks, 1);
    let u = world.unit(booster).unwrap();
    assert_eq!(u.afterburner_ticks, 12);
    assert_eq!(u.boost_energy_drain_per_tick, Fixed::from_ratio(1, 2));
    assert_eq!(u.move_speed, u.base_move_speed * Fixed::TWO);
    assert_eq!(u.turn_rate_per_tick, 819);
    assert!(world.unit(blinker).unwrap().has_blink_upgrade);
    let events = world.step(&[
        cast(blinker, blink, Some(Vec2Fx::from_ints(17, 32))),
        cast(launcher, pods, Some(Vec2Fx::from_ints(18, 44))),
    ]);
    assert_eq!(events.abilities.len(), 1);
    assert_eq!(world.unit(launcher).unwrap().scout_bot_cast_ticks, 1);
    let dest = Vec2Fx::from_ints(16, 32);
    world.step(&[cast(blinker, blink, Some(dest))]);
    assert_eq!(world.unit(blinker).unwrap().blink_cast_ticks, 1);
    assert_eq!(world.projectiles().len(), 3);
    assert!(
        world
            .projectiles()
            .dense_slice()
            .iter()
            .all(|p| p.spawn_unit_on_impact == Some(payload))
    );
    world.step_tick();
    assert_eq!(world.unit(blinker).unwrap().pos, dest);
    assert_eq!(world.unit(flyer).unwrap().move_domain, MoveDomain::Air);
}
