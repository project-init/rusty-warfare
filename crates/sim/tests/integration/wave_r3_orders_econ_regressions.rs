//! Wave R3 regression tests for orders, economy, builders, production, transports, and abilities.
#![expect(
    clippy::panic,
    reason = "integration tests assert setup invariants directly"
)]

use std::sync::Arc;

use rw_sim::{MapData, SimCommand, SimWorld, UnitOrder};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    TeamId, UnitId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    Arc::clone(crate::common::core_registry())
}

fn flat_world(reg: Arc<BakedRegistry>, seed: u64) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "wave_r3");
    cfg.set_fog_mode(FogMode::None);
    SimWorld::with_world(MapData::flat_industrial(64, 64), reg, seed, 2, cfg)
}

fn uid(reg: &BakedRegistry, code: &str) -> rw_types::UnitTypeId {
    reg.unit_by_code_name(code)
        .unwrap_or_else(|| panic!("missing unit {code}"))
        .id
}

#[test]
fn ecp001_destroyed_producer_refunds_upfront_queued_credits() {
    let reg = core_registry();
    let mut w = flat_world(reg.clone(), 30_001);
    let fac_ty = uid(&reg, "land_factory_t1");
    let tank_ty = uid(&reg, "tank");
    let tank_cost = reg.unit(tank_ty).unwrap().cost_credits;

    let fac = w
        .spawn_unit(TeamId(0), fac_ty, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let before = w.player_credits(PlayerId(0));
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: tank_ty,
            count: 2,
        },
    }]);
    assert_eq!(w.player_credits(PlayerId(0)), before - 2 * tank_cost);

    let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: fac }]);
    assert_eq!(
        w.player_credits(PlayerId(0)),
        before,
        "ECP001: destroying a producer must refund 100% of queued upfront credits"
    );
}

#[test]
fn sa013_sa017_repair_bay_build_power_one_and_prefers_lower_hp_ally() {
    let reg = core_registry();
    let bay_ty = uid(&reg, "repair_bay");
    assert_eq!(
        reg.unit(bay_ty).unwrap().traits.build_power,
        Some(1),
        "SA017: repair_bay must have build_power = 1"
    );

    let mut w = flat_world(reg.clone(), 30_002);
    let bay = w
        .spawn_unit(TeamId(0), bay_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let low_tank = w
        .spawn_unit(TeamId(0), uid(&reg, "tank"), Vec2Fx::from_ints(23, 20))
        .unwrap();
    let high_tank = w
        .spawn_unit(TeamId(0), uid(&reg, "tank"), Vec2Fx::from_ints(21, 20))
        .unwrap();
    let _ = w.step(&[
        SimCommand::SandboxSetHealth {
            unit: low_tank,
            hp: 40,
            shield: None,
        },
        SimCommand::SandboxSetHealth {
            unit: high_tank,
            hp: 180,
            shield: None,
        },
    ]);
    w.step_ticks(55);
    assert!(
        w.unit(low_tank).unwrap().hp > 40,
        "SA013: repair bay must prioritize the lowest-HP wounded ally"
    );
    assert_eq!(
        w.unit(bay).unwrap().sticky_repair_target,
        Some(low_tank),
        "repair bay should lock onto the lowest-HP ally"
    );
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Stop { units: vec![bay] },
    }]);
    assert_eq!(
        w.unit(bay).unwrap().sticky_repair_target,
        None,
        "SA016/SA037: Stop/clear_orders must clear sticky_repair_target"
    );
}

#[test]
fn ecw010_robot_crab_zero_reclaim_and_ecw011_transport_reclaim_clears_cargo() {
    let reg = core_registry();
    let mut w = flat_world(reg.clone(), 30_003);
    let crab = w
        .spawn_unit(
            TeamId(0),
            uid(&reg, "robot_crab"),
            Vec2Fx::from_ints(15, 15),
        )
        .unwrap();
    let builder = w
        .spawn_unit(
            TeamId(0),
            uid(&reg, "combat_engineer"),
            Vec2Fx::from_ints(16, 15),
        )
        .unwrap();
    let credits_before = w.player_credits(PlayerId(0));
    let mut reclaim_earned = 0_i32;
    let ev0 = w.step(&[
        SimCommand::SandboxSetHealth {
            unit: crab,
            hp: 20,
            shield: None,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Reclaim {
                builders: vec![builder],
                point: Vec2Fx::from_ints(15, 15),
            },
        },
    ]);
    for e in &ev0.credit_earnings {
        if matches!(e.kind, rw_sim::CreditEarningKind::StructureReclaim) {
            reclaim_earned += e.amount;
        }
    }
    for _ in 0..200 {
        let ev = w.step(&[]);
        for e in &ev.credit_earnings {
            if matches!(e.kind, rw_sim::CreditEarningKind::StructureReclaim) {
                reclaim_earned += e.amount;
            }
        }
    }
    assert!(
        w.unit(crab).is_none(),
        "robot_crab should finish reclaiming"
    );
    assert_eq!(
        reclaim_earned, 0,
        "ECW010: reclaiming robot_crab must honor reclaim_price = 0"
    );
    let _ = credits_before;

    // ECW011: removing a loaded transport without wreck cleans up embarked passengers too.
    let drop = w
        .spawn_unit(TeamId(0), uid(&reg, "dropship"), Vec2Fx::from_ints(25, 25))
        .unwrap();
    let passenger = w
        .spawn_unit(TeamId(0), uid(&reg, "tank"), Vec2Fx::from_ints(25, 25))
        .unwrap();
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            passengers: vec![passenger],
            transport: drop,
        },
    }]);
    w.step_ticks(60);
    assert!(
        w.unit(passenger).unwrap().is_embarked(),
        "passenger must embark before transport deletion"
    );
    let _ = w.step(&[SimCommand::SandboxDeleteAt {
        pos: Vec2Fx::from_ints(25, 25),
        radius: Fixed::from_int(2),
    }]);
    assert!(w.unit(drop).is_none());
    assert!(
        w.unit(passenger).is_none(),
        "ECW011: removing loaded transport without wreck must clean up embarked passengers"
    );
}

#[test]
fn risk1200_team_income_preserves_player_overrides_and_ecq012_rally_producer_only() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(30_004, "wave_r3_income");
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
            team: TeamId(0),
            control: PlayerControl::Ai,
            name: "AllyAI".into(),
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            control: PlayerControl::Ai,
            name: "EnemyAI".into(),
            color_index: 2,
        },
    ];
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        reg.clone(),
        30_004,
        2,
        cfg,
    );
    w.set_player_income_multiplier(PlayerId(1), 140);
    w.set_team_income_multiplier(TeamId(0), 120);
    assert_eq!(
        w.config().player_income_multiplier_pct.get(&1).copied(),
        Some(140),
        "Risk 1200: set_team_income_multiplier must not clobber explicit player override"
    );
    assert_eq!(
        w.config().team_income_multiplier_pct.get(&0).copied(),
        Some(120)
    );

    let tank = w
        .spawn_unit(TeamId(0), uid(&reg, "tank"), Vec2Fx::from_ints(12, 12))
        .unwrap();
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetRally {
            factory: tank,
            destination: Vec2Fx::from_ints(20, 20),
        },
    }]);
    assert_eq!(
        w.unit(tank).unwrap().rally_point,
        None,
        "ECQ012: SetRally must be ignored on non-producer units"
    );
}

#[test]
fn sa002_surrender_preserves_teammate_cargo_and_sa024_turret_clears_dead_attack() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(30_005, "wave_r3_surrender");
    cfg.set_fog_mode(FogMode::None);
    cfg.shared_control = true;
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
            team: TeamId(0),
            control: PlayerControl::Human,
            name: "P1".into(),
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            control: PlayerControl::Ai,
            name: "Enemy".into(),
            color_index: 2,
        },
    ];
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        reg.clone(),
        30_005,
        2,
        cfg,
    );
    let drop: UnitId = w
        .spawn_unit_for_player(
            PlayerId(0),
            uid(&reg, "dropship"),
            Vec2Fx::from_ints(18, 18),
        )
        .unwrap();
    let ally_tank: UnitId = w
        .spawn_unit_for_player(PlayerId(1), uid(&reg, "tank"), Vec2Fx::from_ints(18, 18))
        .unwrap();
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::LoadTransport {
            passengers: vec![ally_tank],
            transport: drop,
        },
    }]);
    w.step_ticks(60);
    assert!(w.unit(ally_tank).unwrap().is_embarked());

    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Surrender,
    }]);
    assert!(w.unit(drop).is_none());
    let survivor = w
        .unit(ally_tank)
        .expect("SA002: teammate's embarked cargo must survive carrier owner's surrender");
    assert!(!survivor.is_embarked());

    // SA024: stationary turret must clear/advance a dead explicit AttackTarget order.
    let turret = w
        .spawn_unit_for_player(
            PlayerId(1),
            uid(&reg, "turret_t1"),
            Vec2Fx::from_ints(10, 10),
        )
        .unwrap();
    let enemy = w
        .spawn_unit_for_player(PlayerId(2), uid(&reg, "tank"), Vec2Fx::from_ints(14, 10))
        .unwrap();
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::AttackTarget {
            units: vec![turret],
            target: enemy,
            queued: false,
        },
    }]);
    assert!(matches!(
        w.unit(turret).unwrap().order,
        UnitOrder::AttackTarget { target } if target == enemy
    ));
    let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: enemy }]);
    w.step_ticks(2);
    assert!(
        matches!(w.unit(turret).unwrap().order, UnitOrder::Idle),
        "SA024: stationary turret must clear dead explicit AttackTarget order"
    );
}
