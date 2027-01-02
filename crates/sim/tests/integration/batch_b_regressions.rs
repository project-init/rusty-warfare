//! Regression tests for Batch B cross-crate parity fixes:
//! - `N08`: `RefineRoute` respects per-player sharing opt-out even with empty `units` under `shared_control`.
//! - `P14`: Empty `can_build` / `can_produce` lists never act as wildcards.
//! - `P27`: Qualified map starting unit references never lose their mod namespace to core fallback.
//! - `P22`: Explicit zero turret `arc_degrees`, `turn_rate_per_tick`, and `recoil_distance` are preserved.
//! - `D02`: Categorized `TickEvents::credit_earnings` records gross income independently of spending/refunds.
//! - `E10`: Repair Bay actor eligibility and per-target repair/reclaim permissions.
//! - `V13`: Previously seen ordinary ballistic shells remain visible on entering fog without leaking hidden shooters.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use rw_sim::{
    CreditEarningKind, MapData, ProjectileSnapshot, SimCommand, SimWorld, UnitOrder,
    default_cyberpunk_registry, turret_specs_from_protos, unit_ids,
};
use rw_types::{
    Fixed, FogMode, MatchConfig, OrderId, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    ProjectileId, ProjectileKind, RoutePolicy, TeamId, TurretProto, UnitId, UnitTypeId, Vec2Fx,
    WeaponId,
};

fn core_registry() -> Arc<rw_types::BakedRegistry> {
    Arc::clone(crate::common::core_registry())
}

#[test]
fn n08_empty_refine_route_respects_sharing_opt_out_under_shared_control() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(101, "n08_refine");
    cfg.shared_control = true;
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
    let mut world =
        SimWorld::with_world(MapData::flat_industrial(40, 40), reg.clone(), 101, 2, cfg);
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let t0 = world
        .spawn_unit_for_player(PlayerId(0), tank_ty, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let t1 = world
        .spawn_unit_for_player(PlayerId(1), tank_ty, Vec2Fx::from_ints(8, 12))
        .unwrap();

    // P0 issues shared Move with OrderId(77) to both P0's and P1's tanks.
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(77),
            units: vec![t0, t1],
            destination: Vec2Fx::from_ints(30, 10),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    assert_eq!(world.unit(t0).unwrap().active_order_id, Some(OrderId(77)));
    assert_eq!(world.unit(t1).unwrap().active_order_id, Some(OrderId(77)));

    // P1 opts out of sharing control with allies.
    world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetShareOptOut { opt_out: true },
    }]);

    // P0 sends an empty-units RefineRoute for OrderId(77) aiming south to (10, 35).
    let refined_goal = Vec2Fx::from_ints(10, 35);
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::RefineRoute {
            order_id: OrderId(77),
            units: Vec::new(),
            waypoints: vec![refined_goal],
            policy: RoutePolicy::Direct,
        },
    }]);

    // P0's tank must receive the refined route, while P1's tank keeps its original destination.
    assert!(matches!(
        &world.unit(t0).unwrap().order,
        UnitOrder::Move { waypoints, .. } if waypoints.last() == Some(&refined_goal)
    ));
    assert!(matches!(
        &world.unit(t1).unwrap().order,
        UnitOrder::Move { waypoints, .. } if waypoints.last() != Some(&refined_goal)
    ));
}

#[test]
fn p14_empty_can_build_and_can_produce_are_never_wildcards() {
    let mut reg = default_cyberpunk_registry();
    let base_unit = reg.units[0].clone();
    let custom_id = UnitTypeId(u16::try_from(reg.units.len()).unwrap());
    let mut proto = base_unit.clone();
    proto.id = custom_id;
    proto.code_name = String::from("custom:restricted_worker");
    proto.display_name = String::from("Restricted Worker");
    proto.traits.role = Some(String::from("builder"));
    proto.traits.build_power = Some(10);
    proto.traits.can_build_structures = Some(true);
    proto.traits.can_build = Vec::new();
    proto.traits.can_produce = Vec::new();
    reg.units.push(proto);

    let fac_id = UnitTypeId(u16::try_from(reg.units.len()).unwrap());
    let mut fac = base_unit;
    fac.id = fac_id;
    fac.code_name = String::from("custom:empty_factory");
    fac.display_name = String::from("Empty Factory");
    fac.traits.role = Some(String::from("factory"));
    fac.traits.is_structure = Some(true);
    fac.traits.can_produce = Vec::new();
    reg.units.push(fac);

    let cfg = MatchConfig::default_skirmish(102, "p14");
    let world = SimWorld::with_world(MapData::flat_industrial(24, 24), Arc::new(reg), 102, 2, cfg);

    assert_eq!(world.build_action(custom_id, unit_ids::EXTRACTOR_T1), None);
    assert_eq!(world.build_action(fac_id, unit_ids::TANK), None);
}

#[test]
fn p27_qualified_extra_starting_units_never_strip_mod_namespace() {
    let tmx = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" renderorder="right-down" width="16" height="16" tilewidth="20" tileheight="20">
 <properties>
  <property name="extra_starting_units" value="addon:tank:1,my_mod:land_factory:1,core:LandFactory:1"/>
 </properties>
 <tileset firstgid="1" name="ground" tilewidth="20" tileheight="20" tilecount="1" columns="1"/>
 <layer id="1" name="terrain" width="16" height="16">
  <data encoding="csv">
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
  </data>
 </layer>
</map>"#;
    let loaded = rw_sim::tmx::parse_tmx_str(tmx, "p27_test").unwrap();
    assert_eq!(
        loaded.map.extra_starting_units,
        vec![
            (String::from("addon:tank"), 1),
            (String::from("my_mod:land_factory"), 1),
            (String::from("core:land_factory_t1"), 1),
        ]
    );
    // Attempting to plan starting forces against the core registry must report the unresolved
    // `addon:tank` reference rather than silently spawning `core:tank`.
    let reg = core_registry();
    let cfg = MatchConfig::default_skirmish(103, "p27_fail");
    let world = SimWorld::with_world(loaded.map, reg, 103, 2, cfg);
    assert!(world.plan_match_starting_unit_commands(None).is_err());
}

#[test]
fn p22_explicit_zero_turret_arc_turn_rate_and_recoil_preserved() {
    let reg = default_cyberpunk_registry();
    let mut proto = reg.units[0].clone();
    proto.weapons = vec![WeaponId(0)];
    proto.turn_rate_per_tick = 1_024;
    let turrets = vec![TurretProto {
        name: String::from("locked"),
        weapon_index: 0,
        arc_degrees: Some(0),
        turn_rate_per_tick: 0,
        barrel_length: Fixed::ZERO,
        ..TurretProto::default()
    }];
    let specs = turret_specs_from_protos(&proto, &turrets);
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].max_traverse_half, 0);
    assert_eq!(specs[0].turn_rate_per_tick, 0);
    assert_eq!(specs[0].recoil_distance, Fixed::ZERO);
}

#[test]
fn d02_credit_earnings_exclude_refunds_and_are_spending_invariant() {
    let reg = core_registry();
    let hq_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;

    let run = |order_tick: Option<u64>, cancel_tick: Option<u64>| -> i64 {
        let cfg = MatchConfig::default_skirmish(104, "d02");
        let mut world =
            SimWorld::with_world(MapData::flat_industrial(32, 32), reg.clone(), 104, 2, cfg);
        let hq = world
            .spawn_unit_for_player(PlayerId(0), hq_ty, Vec2Fx::from_ints(10, 10))
            .unwrap();
        let mut earned = 0_i64;
        for tick in 0..80_u64 {
            let mut cmds = Vec::new();
            if order_tick == Some(tick) {
                cmds.push(SimCommand::Player {
                    player: PlayerId(0),
                    command: PlayerCommand::QueueProduction {
                        factory: hq,
                        unit_type: builder_ty,
                        count: 1,
                    },
                });
            }
            if cancel_tick == Some(tick) {
                cmds.push(SimCommand::Player {
                    player: PlayerId(0),
                    command: PlayerCommand::CancelProduction {
                        factory: hq,
                        slot_index: 0,
                    },
                });
            }
            let ev = world.step(&cmds);
            for e in &ev.credit_earnings {
                if e.player == PlayerId(0) {
                    assert_eq!(e.kind, CreditEarningKind::PassiveIncome);
                    earned += i64::from(e.amount);
                }
            }
        }
        earned
    };

    let baseline = run(None, None);
    assert!(baseline > 0);
    assert_eq!(run(Some(9), None), baseline);
    assert_eq!(run(Some(10), None), baseline);
    assert_eq!(run(Some(10), Some(11)), baseline);
    assert_eq!(run(Some(39), Some(40)), baseline);
}

#[test]
fn e10_repair_bay_is_valid_repair_and_reclaim_actor() {
    let reg = core_registry();
    let cfg = MatchConfig::default_skirmish(105, "e10");
    let mut world =
        SimWorld::with_world(MapData::flat_industrial(32, 32), reg.clone(), 105, 2, cfg);
    let bay_ty = reg.unit_by_code_name("repair_bay").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let bay = world
        .spawn_unit_for_player(PlayerId(0), bay_ty, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let tank = world
        .spawn_unit_for_player(PlayerId(0), tank_ty, Vec2Fx::from_ints(12, 10))
        .unwrap();
    let bay_state = world.unit(bay).unwrap();
    let tank_state = world.unit(tank).unwrap();
    assert!(world.can_repair_target(bay_state, tank_state));
    assert!(world.can_reclaim_actor(bay_state));
    assert!(world.can_reclaim_unit(bay_state, tank_state));
}

#[test]
fn v13_seen_ordinary_shell_persists_in_fog_without_leaking_stealth_shooter() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(106, "v13");
    cfg.fog_mode = Some(FogMode::Los);
    let mut world =
        SimWorld::with_world(MapData::flat_industrial(40, 40), reg.clone(), 106, 2, cfg);
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let _observer = world
        .spawn_unit_for_player(PlayerId(0), tank_ty, Vec2Fx::from_ints(4, 4))
        .unwrap();
    world.step_tick();

    let hidden_pos = Vec2Fx::from_ints(35, 35);
    let ordinary = ProjectileSnapshot {
        creation_seq: 1,
        apex_reached: false,
        id: ProjectileId::new(0, 1),
        weapon_id: WeaponId(0),
        kind: ProjectileKind::Ballistic,
        team: TeamId(1),
        source: UnitId::new(99, 1),
        source_stealth: false,
        source_submerged: false,
        source_pos: hidden_pos,
        pos: hidden_pos,
        prev_pos: hidden_pos,
        vel: Vec2Fx::ZERO,
        target_pos: hidden_pos,
        splash_radius: Fixed::ZERO,
    };
    assert!(!world.is_projectile_visible_with_seen(TeamId(0), &ordinary, false, false));
    assert!(world.is_projectile_visible_with_seen(TeamId(0), &ordinary, false, true));

    let stealthed = ProjectileSnapshot {
        source_stealth: true,
        ..ordinary
    };
    assert!(!world.is_projectile_visible_with_seen(TeamId(0), &stealthed, false, true));

    // Submerged shooter also remains hidden even if `already_seen` is requested.
    let submerged = ProjectileSnapshot {
        source_submerged: true,
        ..ordinary
    };
    assert!(!world.is_projectile_visible_with_seen(TeamId(0), &submerged, false, true));
}
