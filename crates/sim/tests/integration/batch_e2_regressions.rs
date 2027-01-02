//! Batch E2 regressions (`M05`, `M06`, `M07`, `M08`, `M10`, `M13`, `M14`, `M15`, `M16`, `M22`, `M23`).

#![expect(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "regression tests unwrap fixture setup and exact invariants"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_modding::ModLoader;
use rw_sim::map::MapTreePlacement;
use rw_sim::{MapData, SimCommand, SimWorld, UnitOrder};
use rw_types::{
    BakedRegistry, Fixed, MatchConfig, OrderId, PlayerCommand, PlayerId, RoutePolicy, TeamId,
    TerrainKind, UnitId, UnitTypeId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(REG.get_or_init(|| {
        let pack = ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("load core content");
        Arc::new(pack.registry)
    }))
}

fn unit_type(reg: &BakedRegistry, slug: &str) -> UnitTypeId {
    reg.unit_by_code_name(slug).expect("missing core unit").id
}

fn px(x: f32, y: f32) -> Vec2Fx {
    Vec2Fx::new(
        Fixed::from_raw((x / 20.0 * Fixed::SCALE as f32).round() as i32),
        Fixed::from_raw((y / 20.0 * Fixed::SCALE as f32).round() as i32),
    )
}

fn pos_px(pos: Vec2Fx) -> (f32, f32) {
    (
        pos.x.to_raw() as f32 / Fixed::SCALE as f32 * 20.0,
        pos.y.to_raw() as f32 / Fixed::SCALE as f32 * 20.0,
    )
}

fn make_world(cfg: MatchConfig, map: MapData, reg: Arc<BakedRegistry>) -> SimWorld {
    let seed = cfg.seed;
    SimWorld::with_world(map, reg, seed, 2, cfg)
}

fn p0_cmd(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command,
    }
}

fn direct_move(units: Vec<UnitId>, destination: Vec2Fx) -> SimCommand {
    p0_cmd(PlayerCommand::Move {
        units,
        order_id: OrderId(1),
        destination,
        policy: RoutePolicy::Direct,
        queued: false,
    })
}

#[test]
fn m05_stateful_yaw_first_turns_and_zero_turn_accel_control() {
    let reg = core_registry();
    let cfg = MatchConfig::default_skirmish(5001, "m05");

    // East start (1510, 1210) ground or water, goal +460 Y:
    // First turn degrees: Artillery 0.05, Builder 0.35, Gunboat 0.35, Tank 0.25, Heavy Tank 0.20.
    for (slug, water, expected_first_turn) in [
        ("artillery", false, 0.05_f32),
        ("builder", false, 0.35_f32),
        ("gunboat", true, 0.35_f32),
        ("tank", false, 0.25_f32),
        ("heavy_tank", false, 0.20_f32),
    ] {
        let ty = unit_type(&reg, slug);
        let terrain = if water {
            TerrainKind::DeepWater
        } else {
            TerrainKind::IndustrialFloor
        };
        let mut w = make_world(
            cfg.clone(),
            MapData::new(120, 120, terrain),
            Arc::clone(&reg),
        );
        let u = w.spawn_unit(TeamId(0), ty, px(1510.0, 1210.0)).unwrap();
        let _ = w.step(&[direct_move(vec![u], px(1510.0, 1670.0))]);
        // Tick 1 plans; tick 2 performs the first turn.
        w.step_tick();
        let h2 = w.unit(u).unwrap().signed_heading_deg();
        assert!(
            (h2 - expected_first_turn).abs() < 0.005,
            "M05 {slug}: expected first turn {expected_first_turn} deg, got {h2:.4}"
        );
    }

    // Zero turn_accel_deg control on Artillery: first turn jumps immediately to full A=1.7 deg.
    let art_ty = unit_type(&reg, "artillery");
    let mut w = make_world(cfg, MapData::flat_industrial(120, 120), Arc::clone(&reg));
    let mut rules = w.work_rules(art_ty);
    if let Some(m) = rules.motion.as_mut() {
        m.turn_accel_deg = 0.0;
    }
    w.set_work_rules(art_ty, rules);
    let u = w.spawn_unit(TeamId(0), art_ty, px(1510.0, 1210.0)).unwrap();
    let _ = w.step(&[direct_move(vec![u], px(1510.0, 1670.0))]);
    w.step_tick();
    let h2 = w.unit(u).unwrap().signed_heading_deg();
    assert!(
        (h2 - 1.7_f32).abs() < 0.005,
        "M05 Artillery B=0 control: expected 1.7 deg first turn, got {h2:.4}"
    );
}

#[test]
fn m06_steering_permission_cutoffs_tank_destroyer_and_mega_tank() {
    let reg = core_registry();
    let cfg = MatchConfig::default_skirmish(5002, "m06");

    // Perpendicular +460 Y first translation tick: Tank Destroyer 26, Mega Tank 63, Ladybug 10.
    for (slug, expected_tick) in [
        ("tank_destroyer", 26_u64),
        ("mega_tank", 63_u64),
        ("ladybug", 10_u64),
    ] {
        let ty = unit_type(&reg, slug);
        let mut w = make_world(
            cfg.clone(),
            MapData::flat_industrial(120, 120),
            Arc::clone(&reg),
        );
        let start = px(1510.0, 1210.0);
        let u = w.spawn_unit(TeamId(0), ty, start).unwrap();
        let _ = w.step(&[direct_move(vec![u], px(1510.0, 1670.0))]);
        let mut first_move_tick = None;
        for t in 2..=100_u64 {
            w.step_tick();
            let (x, y) = pos_px(w.unit(u).unwrap().pos);
            if ((x - 1510.0).hypot(y - 1210.0)) > 0.001 {
                first_move_tick = Some(t);
                break;
            }
        }
        assert_eq!(
            first_move_tick,
            Some(expected_tick),
            "M06 {slug}: first perpendicular translation tick mismatch"
        );
    }
}

#[test]
fn m07_reverse_gear_heavy_tank_experimental_tank_and_missile_ship() {
    let reg = core_registry();
    let cfg = MatchConfig::default_skirmish(5003, "m07");

    // West 300 px facing east: X displacement at update 30:
    // Missile Ship -29.399, Experimental Tank -3.915, Heavy Tank -19.601.
    for (slug, water, expected_dx) in [
        ("missile_ship", true, -29.399_f32),
        ("experimental_tank", false, -3.915_f32),
        ("heavy_tank", false, -19.601_f32),
    ] {
        let ty = unit_type(&reg, slug);
        let terrain = if water {
            TerrainKind::DeepWater
        } else {
            TerrainKind::IndustrialFloor
        };
        let mut w = make_world(cfg.clone(), MapData::new(80, 40, terrain), Arc::clone(&reg));
        let u = w.spawn_unit(TeamId(0), ty, px(600.0, 400.0)).unwrap();
        let _ = w.step(&[direct_move(vec![u], px(300.0, 400.0))]);
        for _ in 2..=30 {
            w.step_tick();
        }
        let dx = pos_px(w.unit(u).unwrap().pos).0 - 600.0;
        assert!(
            (dx - expected_dx).abs() < 0.15,
            "M07 {slug}: expected X delta ~{expected_dx} at tick 30, got {dx:.3}"
        );
    }
}

#[test]
fn m08_gliding_and_independent_bearing_false_on_fixed_wing_and_landing_craft() {
    let reg = core_registry();
    let cfg = MatchConfig::default_skirmish(5004, "m08");

    // West 300 px facing east: first displacement > 0.001 px at updates 125, 99, 130, 56.
    for (slug, expected_tick) in [
        ("landing_craft", 125_u64),
        ("dropship", 99_u64),
        ("bomber", 130_u64),
        ("spy_drone", 56_u64),
    ] {
        let ty = unit_type(&reg, slug);
        let mut w = make_world(
            cfg.clone(),
            MapData::flat_industrial(80, 40),
            Arc::clone(&reg),
        );
        let u = w.spawn_unit(TeamId(0), ty, px(600.0, 400.0)).unwrap();
        let _ = w.step(&[direct_move(vec![u], px(300.0, 400.0))]);
        let mut first_move_tick = None;
        for t in 2..=180_u64 {
            w.step_tick();
            let (x, y) = pos_px(w.unit(u).unwrap().pos);
            if (x - 600.0).hypot(y - 400.0) > 0.001 {
                first_move_tick = Some(t);
                break;
            }
        }
        assert_eq!(
            first_move_tick,
            Some(expected_tick),
            "M08 {slug}: first west displacement tick mismatch"
        );
    }

    // Dropship east control moves immediately at update 2 (even at takeoff).
    let ds_ty = unit_type(&reg, "dropship");
    let mut w = make_world(cfg, MapData::flat_industrial(80, 40), Arc::clone(&reg));
    let ds = w.spawn_unit(TeamId(0), ds_ty, px(400.0, 400.0)).unwrap();
    let _ = w.step(&[direct_move(vec![ds], px(700.0, 400.0))]);
    assert!(
        (pos_px(w.unit(ds).unwrap().pos).0 - 400.0).abs() < 0.001,
        "M08 Dropship east control: tick 1 plans"
    );
    w.step_tick();
    assert!(
        pos_px(w.unit(ds).unwrap().pos).0 - 400.0 > 0.001,
        "M08 Dropship east control: must displace on tick 2"
    );
}

#[test]
fn m10_nautilus_active_form_propulsion_surface_and_dive() {
    let reg = core_registry();
    let naut_ty = unit_type(&reg, "nautilus");
    let cfg = MatchConfig::default_skirmish(5005, "m10");

    // Surface water form: 435 * 0.015 * 0.6 ≈ 3.915 px at update 30.
    let mut w = make_world(
        cfg.clone(),
        MapData::new(120, 40, TerrainKind::DeepWater),
        Arc::clone(&reg),
    );
    let u = w.spawn_unit(TeamId(0), naut_ty, px(200.0, 400.0)).unwrap();
    let _ = w.step(&[direct_move(vec![u], px(1960.0, 400.0))]);
    for _ in 2..=30 {
        w.step_tick();
    }
    let dx_surf = pos_px(w.unit(u).unwrap().pos).0 - 200.0;
    assert!(
        (dx_surf - 3.915).abs() < 0.12,
        "M10 Nautilus surface form: expected ~3.915 px at tick 30, got {dx_surf:.3}"
    );

    // Land form: z=0.35, C=0.05 -> faster ramp (0.05) to lower top speed (0.35).
    let mut w_land = make_world(cfg, MapData::flat_industrial(120, 40), Arc::clone(&reg));
    let ul = w_land
        .spawn_unit(TeamId(0), naut_ty, px(200.0, 400.0))
        .unwrap();
    let _ = w_land.step(&[direct_move(vec![ul], px(1960.0, 400.0))]);
    for _ in 2..=30 {
        w_land.step_tick();
    }
    let dx_land = pos_px(w_land.unit(ul).unwrap().pos).0 - 200.0;
    assert!(
        dx_land > dx_surf + 2.0,
        "M10 Nautilus land form (C=0.05, z=0.35) accelerates much faster at tick 30 than surface (C=0.015), got land={dx_land:.3} vs surf={dx_surf:.3}"
    );
}

#[test]
fn m13_contact_aware_waypoint_completion_stops_tank_at_tree() {
    let reg = core_registry();
    let tank_ty = unit_type(&reg, "tank");
    let cfg = MatchConfig::default_skirmish(5006, "m13");

    let mut map = MapData::flat_industrial(60, 40);
    map.trees.push(MapTreePlacement {
        pos: px(530.0, 400.0),
        tree_type: 1,
        sub_type: Some(0),
    });
    let mut w = make_world(cfg, map, Arc::clone(&reg));
    let tank = w.spawn_unit(TeamId(0), tank_ty, px(350.0, 400.0)).unwrap();
    let _ = w.step(&[direct_move(vec![tank], px(530.0, 400.0))]);
    let mut end_tick = None;
    for t in 2..=300_u64 {
        w.step_tick();
        if matches!(w.unit(tank).unwrap().order, UnitOrder::Idle) {
            end_tick = Some(t);
            break;
        }
    }
    assert!(
        end_tick.is_some_and(|t| t <= 165),
        "M13: Tank must complete Move via tree contact coverage around tick 160, got {end_tick:?}"
    );
    // Run to tick 600 and confirm the tree remained standing (was NOT felled!).
    for _ in 0..300 {
        w.step_tick();
    }
    assert!(
        !w.trees()[0].felled && w.trees()[0].hp > 40,
        "M13: tree must remain standing after Tank completes Move via contact, hp={}",
        w.trees()[0].hp
    );
}

#[test]
fn m14_current_position_arrival_does_not_finish_early_on_preview() {
    let reg = core_registry();
    let builder_ty = unit_type(&reg, "builder");
    let cfg = MatchConfig::default_skirmish(5007, "m14");

    // Exact 7 px boundary at Y <= 240 must NOT finish Move (strict < 7 px).
    let mut w = make_world(cfg, MapData::flat_industrial(40, 40), Arc::clone(&reg));
    let b = w
        .spawn_unit(TeamId(0), builder_ty, px(300.0, 300.0))
        .unwrap();
    let _ = w.step(&[direct_move(vec![b], px(307.0, 300.0))]);
    assert!(
        !matches!(w.unit(b).unwrap().order, UnitOrder::Idle),
        "M14: at exact 7.0 px distance with Y <= 240, Move must NOT advance"
    );
}

#[test]
fn m15_m23_absolute_glider_step_and_vector_damping() {
    let reg = core_registry();
    let cfg = MatchConfig::default_skirmish(5008, "m15");

    // Scout & Combat Engineer: C=0.03 -> 0.03 * 1.41 = 0.0423 px at update 2!
    for slug in ["scout", "combat_engineer"] {
        let ty = unit_type(&reg, slug);
        let mut w = make_world(
            cfg.clone(),
            MapData::flat_industrial(60, 40),
            Arc::clone(&reg),
        );
        let u = w.spawn_unit(TeamId(0), ty, px(300.0, 300.0)).unwrap();
        let _ = w.step(&[direct_move(vec![u], px(600.0, 300.0))]);
        assert!(
            (pos_px(w.unit(u).unwrap().pos).0 - 300.0).abs() < 0.001,
            "M15 {slug}: tick 1 plans"
        );
        w.step_tick();
        let dx2 = pos_px(w.unit(u).unwrap().pos).0 - 300.0;
        assert!(
            (dx2 - 0.0423).abs() < 0.002,
            "M15 {slug}: expected ~0.0423 px at update 2, got {dx2:.5}"
        );
    }

    // Doubling speed z with fixed C produces the SAME initial glider step 0.0423 px!
    let scout_ty = unit_type(&reg, "scout");
    let mut w2 = make_world(cfg, MapData::flat_industrial(60, 40), Arc::clone(&reg));
    let mut rules = w2.work_rules(scout_ty);
    if let Some(m) = rules.motion.as_mut() {
        m.speed_px *= 2.0;
    }
    w2.set_work_rules(scout_ty, rules);
    let u = w2
        .spawn_unit(TeamId(0), scout_ty, px(300.0, 300.0))
        .unwrap();
    let _ = w2.step(&[direct_move(vec![u], px(600.0, 300.0))]);
    w2.step_tick();
    let dx2 = pos_px(w2.unit(u).unwrap().pos).0 - 300.0;
    assert!(
        (dx2 - 0.0423).abs() < 0.002,
        "M15 doubled-z control: absolute glider step must remain 0.0423 px, got {dx2:.5}"
    );
}

#[test]
fn m16_stop_cancels_orders_immediately_and_brakes_physically() {
    let reg = core_registry();
    let tank_ty = unit_type(&reg, "tank");
    let gunship_ty = unit_type(&reg, "aa_beam_gunship");
    let cfg = MatchConfig::default_skirmish(5009, "m16");

    // Tank: east Move 60 updates, then Stop on 61 -> coasts ~2.695 px further while decelerating.
    let mut w = make_world(
        cfg.clone(),
        MapData::flat_industrial(80, 40),
        Arc::clone(&reg),
    );
    let t = w.spawn_unit(TeamId(0), tank_ty, px(200.0, 400.0)).unwrap();
    let _ = w.step(&[
        direct_move(vec![t], px(1000.0, 400.0)),
        p0_cmd(PlayerCommand::Move {
            units: vec![t],
            order_id: OrderId(2),
            destination: px(1200.0, 400.0),
            policy: RoutePolicy::Direct,
            queued: true,
        }),
    ]);
    for _ in 2..=60 {
        w.step_tick();
    }
    let x60 = pos_px(w.unit(t).unwrap().pos).0;
    let _ = w.step(&[p0_cmd(PlayerCommand::Stop { units: vec![t] })]);
    assert_eq!(w.unit(t).unwrap().order, UnitOrder::Idle);
    assert_eq!(w.unit(t).unwrap().order_queue.len(), 0);
    for _ in 62..=205 {
        w.step_tick();
    }
    let x205 = pos_px(w.unit(t).unwrap().pos).0;
    let coast = x205 - x60;
    assert!(
        (coast - 2.695).abs() < 0.25,
        "M16 Tank Stop coast: expected ~2.695 px, got {coast:.3} (before={:.3})",
        x60 - 200.0
    );
    assert_eq!(w.unit(t).unwrap().vel, Vec2Fx::ZERO);

    // AA Beam Gunship: east Move 60 updates, Stop on 61 -> glides ~23.143 px further.
    let mut wg = make_world(cfg, MapData::flat_industrial(80, 40), Arc::clone(&reg));
    let g = wg
        .spawn_unit(TeamId(0), gunship_ty, px(200.0, 400.0))
        .unwrap();
    let _ = wg.step(&[direct_move(vec![g], px(1000.0, 400.0))]);
    for _ in 2..=60 {
        wg.step_tick();
    }
    let gx60 = pos_px(wg.unit(g).unwrap().pos).0;
    let _ = wg.step(&[p0_cmd(PlayerCommand::Stop { units: vec![g] })]);
    for _ in 62..=205 {
        wg.step_tick();
    }
    let g_coast = pos_px(wg.unit(g).unwrap().pos).0 - gx60;
    assert!(
        (g_coast - 23.143).abs() < 1.5,
        "M16 AA Beam Gunship Stop glide: expected ~23.143 px, got {g_coast:.3}"
    );
}

#[test]
fn m22_leader_relative_default_formations_spacing_grouping_and_exclusions() {
    let reg = core_registry();
    let tank_ty = unit_type(&reg, "tank");
    let spy_ty = unit_type(&reg, "spy_drone");
    let bomber_ty = unit_type(&reg, "bomber");
    let hover_ty = unit_type(&reg, "hovertank");
    let cfg = MatchConfig::default_skirmish(5010, "m22");

    // 1. Two nearby radius-11 Tanks -> leader at goal (offset 0), follower at ±35 px perpendicular.
    let mut w = make_world(
        cfg.clone(),
        MapData::flat_industrial(80, 60),
        Arc::clone(&reg),
    );
    let t1 = w.spawn_unit(TeamId(0), tank_ty, px(200.0, 400.0)).unwrap();
    let t2 = w.spawn_unit(TeamId(0), tank_ty, px(200.0, 430.0)).unwrap();
    let _ = w.step(&[direct_move(vec![t1, t2], px(800.0, 415.0))]);
    let o1 = match &w.unit(t1).unwrap().order {
        UnitOrder::Move {
            formation_offset,
            leader,
            ..
        } => (*leader, pos_px(*formation_offset)),
        _ => panic!("expected Move"),
    };
    let o2 = match &w.unit(t2).unwrap().order {
        UnitOrder::Move {
            formation_offset,
            leader,
            ..
        } => (*leader, pos_px(*formation_offset)),
        _ => panic!("expected Move"),
    };
    assert_eq!(o1.0, o2.0);
    assert!(o1.0.is_some());
    let (leader_off, follower_off) = if o1.0 == Some(t1) {
        (o1.1, o2.1)
    } else {
        (o2.1, o1.1)
    };
    assert!(
        leader_off.0.hypot(leader_off.1) < 0.05,
        "M22: leader offset must be 0, got {leader_off:?}"
    );
    let follower_dist = follower_off.0.hypot(follower_off.1);
    assert!(
        (follower_dist - 35.0).abs() < 0.5,
        "M22: Tank follower spacing must be 2 + 11*3 = 35 px, got {follower_dist:.3}"
    );

    // 2. Two Tanks 500 px apart -> two independent solo orders (no leader link).
    let mut w_far = make_world(
        cfg.clone(),
        MapData::flat_industrial(80, 60),
        Arc::clone(&reg),
    );
    let f1 = w_far
        .spawn_unit(TeamId(0), tank_ty, px(200.0, 200.0))
        .unwrap();
    let f2 = w_far
        .spawn_unit(TeamId(0), tank_ty, px(200.0, 700.0))
        .unwrap();
    let _ = w_far.step(&[direct_move(vec![f1, f2], px(800.0, 450.0))]);
    assert_eq!(w_far.unit(f1).unwrap().order.leader(), None);
    assert_eq!(w_far.unit(f2).unwrap().order.leader(), None);

    // 3. Spy Drone & Bomber excluded via joins_group_formations=false; Hover & Land never pair.
    let mut w_ex = make_world(cfg, MapData::flat_industrial(80, 60), Arc::clone(&reg));
    let s1 = w_ex
        .spawn_unit(TeamId(0), spy_ty, px(300.0, 300.0))
        .unwrap();
    let s2 = w_ex
        .spawn_unit(TeamId(0), spy_ty, px(310.0, 300.0))
        .unwrap();
    let b1 = w_ex
        .spawn_unit(TeamId(0), bomber_ty, px(300.0, 320.0))
        .unwrap();
    let b2 = w_ex
        .spawn_unit(TeamId(0), bomber_ty, px(310.0, 320.0))
        .unwrap();
    let lt = w_ex
        .spawn_unit(TeamId(0), tank_ty, px(300.0, 340.0))
        .unwrap();
    let ht = w_ex
        .spawn_unit(TeamId(0), hover_ty, px(310.0, 340.0))
        .unwrap();
    let _ = w_ex.step(&[direct_move(vec![s1, s2, b1, b2, lt, ht], px(800.0, 340.0))]);
    for uid in [s1, s2, b1, b2, lt, ht] {
        assert_eq!(
            w_ex.unit(uid).unwrap().order.leader(),
            None,
            "M22: excluded / mismatched-class units must not form a shared leader group"
        );
    }
}
