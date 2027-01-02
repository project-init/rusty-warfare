//! Wave R5 regression tests for `SmartPathAdvisor`, `MicroAssist`, `ForcedDirect`, and Desktop Input/HUD.
#![expect(
    clippy::expect_used,
    reason = "integration tests assert setup invariants directly"
)]

use std::path::Path;
use std::sync::Arc;

use rw_ai::MicroAssist;
use rw_client::adapters::SmartPathBridge;
use rw_client::audio::SynthAudioEngine;
use rw_client::input::{RtsInputController, find_enemy_at_world};
use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, FogMode, MatchConfig, OrderId, PlayerCommand, PlayerControl, PlayerId,
    PlayerSlot, RoutePolicy, TeamId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    Arc::new(
        ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("load core mod")
            .registry,
    )
}

fn flat_world(reg: Arc<BakedRegistry>, seed: u64) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "wave_r5");
    cfg.set_fog_mode(FogMode::None);
    SimWorld::with_world(MapData::flat_industrial(64, 64), reg, seed, 2, cfg)
}

#[test]
fn sa005_sa030_forced_direct_blocks_refine_route_and_persists_on_unit_order() {
    let reg = core_registry();
    let mut w = flat_world(reg.clone(), 50_001);
    let tank_ty = reg.unit_by_code_name("tank").expect("tank").id;
    let tank = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(10, 10))
        .expect("tank");

    let oid = OrderId(42);
    let dest = Vec2Fx::from_ints(40, 10);
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: oid,
            units: vec![tank],
            destination: dest,
            policy: RoutePolicy::ForcedDirect,
            queued: false,
        },
    }]);

    // Attempt to override with SafeFlank refinement (simulating another peer's advisor).
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::RefineRoute {
            order_id: oid,
            units: vec![tank],
            waypoints: vec![Vec2Fx::from_ints(25, 25), dest],
            policy: RoutePolicy::SafeFlank,
        },
    }]);

    match &w.unit(tank).expect("tank").order {
        rw_sim::UnitOrder::Move {
            policy, waypoints, ..
        } => {
            assert_eq!(
                *policy,
                RoutePolicy::ForcedDirect,
                "SA005/SA030: ForcedDirect must never be overwritten by RefineRoute"
            );
            assert_eq!(waypoints.len(), 1);
            assert_eq!(waypoints[0], dest);
        }
        other => panic!("expected Move order, got {other:?}"),
    }
}

#[test]
fn sa004_sa031_issuer_scoped_order_ids_and_post_load_seeding() {
    let reg = core_registry();
    let mut w = flat_world(reg.clone(), 50_002);
    let tank_ty = reg.unit_by_code_name("tank").expect("tank").id;
    let tank = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(10, 10))
        .expect("tank");

    let mut input_p0 = RtsInputController::new(PlayerId(0), TeamId(0), [10.0, 10.0]);
    let mut input_p1 = RtsInputController::new(PlayerId(1), TeamId(0), [10.0, 10.0]);
    input_p0.selected.insert(tank);
    input_p1.selected.insert(tank);
    let mut bridge = SmartPathBridge::new(false, false);
    let mut audio = SynthAudioEngine::default();

    let r0 = input_p0.right_click_order(
        &mut w,
        &mut bridge,
        [20.0, 10.0],
        false,
        false,
        1.0,
        &mut audio,
    );
    let r1 = input_p1.right_click_order(
        &mut w,
        &mut bridge,
        [20.0, 10.0],
        false,
        false,
        1.0,
        &mut audio,
    );
    assert_ne!(
        r0.order_id, r1.order_id,
        "SA004: two players' initial moves must produce distinct issuer-scoped OrderIds"
    );

    // SA031: Fresh controller seeded from world must allocate strictly above live active_order_id.
    let _ = w.step(&r0.commands);
    let mut fresh_p0 = RtsInputController::new(PlayerId(0), TeamId(0), [10.0, 10.0]);
    fresh_p0.seed_next_order_id_from_world(&w);
    fresh_p0.selected.insert(tank);
    let r0_next = fresh_p0.right_click_order(
        &mut w,
        &mut bridge,
        [30.0, 10.0],
        false,
        false,
        2.0,
        &mut audio,
    );
    assert!(
        r0_next.order_id.0 > r0.order_id.0,
        "SA031: seeded controller must advance past restored order IDs ({:?} <= {:?})",
        r0_next.order_id,
        r0.order_id
    );
}

#[test]
fn sa019_sa021_sa022_sa023_contextual_right_click_parity() {
    let reg = core_registry();
    let mut w = flat_world(reg.clone(), 50_003);
    let tank_ty = reg.unit_by_code_name("tank").expect("tank").id;
    let builder_ty = reg.unit_by_code_name("builder").expect("builder").id;
    let drop_ty = reg.unit_by_code_name("dropship").expect("dropship").id;
    let crate_ty = reg.unit_by_code_name("credits_crates").expect("crates").id;

    let neutral = w
        .spawn_unit(
            rw_sim::world::NEUTRAL_TEAM,
            crate_ty,
            Vec2Fx::from_ints(30, 30),
        )
        .expect("neutral crate");
    w.step_ticks(1);
    assert_eq!(
        find_enemy_at_world(&w, [30.0, 30.0], TeamId(0)),
        None,
        "SA019: neutral credit crates must NOT be picked as hostile attack targets"
    );
    let _ = neutral;

    // SA023: Unarmed builder right-clicking an enemy must NOT emit AttackTarget.
    let builder = w
        .spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(10, 10))
        .expect("builder");
    let enemy = w
        .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(15, 10))
        .expect("enemy");
    w.step_ticks(1);
    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [10.0, 10.0]);
    let mut bridge = SmartPathBridge::new(false, false);
    let mut audio = SynthAudioEngine::default();
    input.selected.clear();
    input.selected.insert(builder);
    let rep_enemy = input.right_click_order(
        &mut w,
        &mut bridge,
        [15.0, 10.0],
        false,
        false,
        1.0,
        &mut audio,
    );
    assert!(
        !rep_enemy.commands.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackTarget { .. },
                ..
            }
        )),
        "SA023: unarmed builder must not emit AttackTarget on right-clicking an enemy"
    );
    let _ = enemy;

    // SA021/SA022: Mixed builder + tank right-clicking a damaged Dropship must board it rather
    // than issuing Repair for builder-only and stranding the tank.
    let tank = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
        .expect("tank");
    let dropship = w
        .spawn_unit(TeamId(0), drop_ty, Vec2Fx::from_ints(24, 20))
        .expect("dropship");
    let _ = w.step(&[SimCommand::SandboxSetHealth {
        unit: dropship,
        hp: 100,
        shield: None,
    }]);
    input.selected.clear();
    input.selected.insert(builder);
    input.selected.insert(tank);
    let rep_drop = input.right_click_order(
        &mut w,
        &mut bridge,
        [24.0, 20.0],
        false,
        false,
        2.0,
        &mut audio,
    );
    assert!(
        rep_drop.commands.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::LoadTransport { transport, .. },
                ..
            } if *transport == dropship
        )),
        "SA021/SA022: mixed builder+tank clicking a damaged transport must board it: {:?}",
        rep_drop.commands
    );
}

#[test]
fn sa028_sa032_sa006_toggle_off_clears_state_and_opt_out_isolates_transit_ambush() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(50_004, "wave_r5_shared");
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
        50_004,
        2,
        cfg,
    );
    let tank_ty = reg.unit_by_code_name("tank").expect("tank").id;
    let p1_tank = w
        .spawn_unit_for_player(PlayerId(1), tank_ty, Vec2Fx::from_ints(10, 10))
        .expect("p1 tank");
    // P1 opts out of shared control.
    let _ = w.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetShareOptOut { opt_out: true },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Move {
                order_id: OrderId(99),
                units: vec![p1_tank],
                destination: Vec2Fx::from_ints(40, 10),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);
    let mut bridge = SmartPathBridge::new(true, true);
    assert_eq!(
        bridge.check_transit_ambushes(&mut w, TeamId(0), PlayerId(0)),
        0,
        "SA006: P0 transit sweep must ignore opted-out P1 units"
    );

    // SA032 & AIZ033: Disabling Smart Pathing flushes refinements; reset_for_new_match clears state.
    bridge.set_toggles(false, false);
    assert_eq!(bridge.poll_async_refinements().len(), 0);
    bridge.reset_for_new_match();

    // SA028: Re-enabling MicroAssist clears stale damage deltas from before disable.
    let mut micro = MicroAssist::new(TeamId(0), true).with_owner(PlayerId(0));
    micro.set_enabled(false);
    micro.set_enabled(true);
    assert_eq!(micro.tracked_unit_count(), 0);
}
