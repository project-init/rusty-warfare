//! Deterministic regressions for Batch F2 transport boarding, pickup, lift, and unload (`T14`–`T17`, `T21`–`T22`).

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::similar_names
)]

use std::path::Path;
use std::sync::{Arc, LazyLock};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld, UnitOrder};
use rw_types::{
    AngleFx, BakedRegistry, Fixed, FogMode, MatchConfig, OrderId, PlayerCommand, PlayerId,
    RoutePolicy, TeamId, TerrainKind, TilePos, UnitTypeId, Vec2Fx,
};

static CORE_REG: LazyLock<Arc<BakedRegistry>> = LazyLock::new(|| {
    Arc::new(
        ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("core registry")
            .registry,
    )
});

fn core_registry() -> Arc<BakedRegistry> {
    Arc::clone(&CORE_REG)
}

fn find_unit_type(reg: &BakedRegistry, code_name: &str) -> UnitTypeId {
    reg.unit_by_code_name(code_name)
        .unwrap_or_else(|| panic!("missing core unit {code_name}"))
        .id
}

fn open_land_world(seed: u64, w: u16, h: u16) -> (SimWorld, Arc<BakedRegistry>) {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(seed, "batch_f2");
    cfg.set_fog_mode(FogMode::None);
    let map = MapData::flat_industrial(w, h);
    let world = SimWorld::with_world(map, Arc::clone(&reg), seed, 2, cfg);
    (world, reg)
}

fn coast_world(seed: u64, water_from_x: u16) -> (SimWorld, Arc<BakedRegistry>) {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(seed, "batch_f2_coast");
    cfg.set_fog_mode(FogMode::None);
    let mut map = MapData::flat_industrial(48, 48);
    for y in 0..48_i32 {
        for x in i32::from(water_from_x)..48_i32 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let world = SimWorld::with_world(map, Arc::clone(&reg), seed, 2, cfg);
    (world, reg)
}

fn px(pixels: f32) -> Fixed {
    Fixed::from_raw((f64::from(pixels) / 20.0 * f64::from(Fixed::SCALE)).round() as i32)
}

#[test]
fn t14_carrier_issued_pickup_exact_21px_boundary_and_dry_nautilus_denial() {
    let (mut world, reg) = open_land_world(1401, 48, 48);
    let lc_ty = find_unit_type(&reg, "landing_craft");
    let tank_ty = find_unit_type(&reg, "tank");
    let naut_ty = find_unit_type(&reg, "nautilus");

    // Just inside 21.0 px center-to-center: carrier-issued pickup boards immediately (dist_sq <= 441).
    let lc = world
        .spawn_unit(TeamId(0), lc_ty, Vec2Fx::new(px(400.0), px(400.0)))
        .unwrap();
    let tank = world
        .spawn_unit(
            TeamId(0),
            tank_ty,
            Vec2Fx::new(Fixed::from_ratio(421, 20), px(400.0)),
        )
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::PickupPassenger {
            transports: vec![lc],
            passenger: tank,
            queued: false,
        },
    }]);
    assert!(
        world.unit(tank).unwrap().is_embarked(),
        "carrier pickup at exact 21 px must board on tick 1"
    );
    assert_eq!(world.unit(lc).unwrap().passengers, vec![tank]);
    assert!(matches!(world.unit(lc).unwrap().order, UnitOrder::Idle));

    // Dry-land Nautilus must reject carrier pickup cleanly with no synthesized Move.
    let naut = world
        .spawn_unit(TeamId(0), naut_ty, Vec2Fx::new(px(600.0), px(400.0)))
        .unwrap();
    let tank2 = world
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::new(px(640.0), px(400.0)))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::PickupPassenger {
            transports: vec![naut],
            passenger: tank2,
            queued: false,
        },
    }]);
    assert!(
        matches!(world.unit(naut).unwrap().order, UnitOrder::Idle),
        "dry-land Nautilus must deny carrier pickup"
    );
    assert!(!world.unit(tank2).unwrap().is_embarked());

    // Distant carrier pickup pursues live passenger and embarks.
    let dropship_ty = find_unit_type(&reg, "dropship");
    let ds = world
        .spawn_unit(TeamId(0), dropship_ty, Vec2Fx::new(px(200.0), px(200.0)))
        .unwrap();
    let tank3 = world
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::new(px(420.0), px(200.0)))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::PickupPassenger {
            transports: vec![ds],
            passenger: tank3,
            queued: false,
        },
    }]);
    assert!(matches!(
        world.unit(ds).unwrap().order,
        UnitOrder::PickupPassenger { passenger } if passenger == tank3
    ));
    world.step_ticks(260);
    assert!(
        world.unit(tank3).unwrap().is_embarked(),
        "dropship pickup must pursue and embark distant passenger"
    );
}

#[test]
fn t15_passenger_boarding_never_moves_unselected_carrier_and_strict_21px() {
    let (mut world, reg) = open_land_world(1501, 48, 48);
    let lc_ty = find_unit_type(&reg, "landing_craft");
    let builder_ty = find_unit_type(&reg, "builder");

    // 240 px apart: unselected Landing Craft must stay stationary while Builder approaches.
    let lc_start = Vec2Fx::new(px(200.0), px(400.0));
    let lc = world.spawn_unit(TeamId(0), lc_ty, lc_start).unwrap();
    let b = world
        .spawn_unit(TeamId(0), builder_ty, Vec2Fx::new(px(440.0), px(400.0)))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: lc,
            passengers: vec![b],
        },
    }]);
    assert!(
        matches!(world.unit(lc).unwrap().order, UnitOrder::Idle),
        "unselected carrier must not receive centroid Move order"
    );
    world.step_ticks(360);
    let lc_now = world.unit(lc).unwrap();
    assert!(
        lc_now.pos.distance(lc_start) <= Fixed::from_ratio(1, 20),
        "unselected carrier moved away from start: {:?}",
        lc_now.pos
    );
    assert!(
        world.unit(b).unwrap().is_embarked(),
        "builder must board stationary Landing Craft"
    );

    // Exact 21.0 px: passenger-issued boarding uses strict < 21 px (441), so it must approach first.
    let lc2 = world
        .spawn_unit(TeamId(0), lc_ty, Vec2Fx::new(px(200.0), px(600.0)))
        .unwrap();
    let b2 = world
        .spawn_unit(TeamId(0), builder_ty, Vec2Fx::new(px(221.0), px(600.0)))
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: lc2,
            passengers: vec![b2],
        },
    }]);
    assert!(
        !world.unit(b2).unwrap().is_embarked(),
        "passenger boarding at exact 21 px must not embark on tick 1"
    );
    world.step_ticks(40);
    assert!(
        world.unit(b2).unwrap().is_embarked(),
        "passenger must close the 21 px gap and embark"
    );

    // Queued LoadTransport behind Move, then Stop -> carrier stays completely idle.
    let lc3 = world
        .spawn_unit(TeamId(0), lc_ty, Vec2Fx::new(px(600.0), px(600.0)))
        .unwrap();
    let b3 = world
        .spawn_unit(TeamId(0), builder_ty, Vec2Fx::new(px(200.0), px(600.0)))
        .unwrap();
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![b3],
                destination: Vec2Fx::new(px(700.0), px(600.0)),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransportQueued {
                transport: lc3,
                passengers: vec![b3],
                queued: true,
            },
        },
    ]);
    world.step_ticks(12);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Stop { units: vec![b3] },
    }]);
    assert!(matches!(world.unit(lc3).unwrap().order, UnitOrder::Idle));
    assert_eq!(
        world.unit(lc3).unwrap().pos,
        Vec2Fx::new(px(600.0), px(600.0))
    );
}

#[test]
fn t16_all_726_carrier_passenger_permissions_and_shoreline_boarding() {
    // 1. Full 6 x 121 = 726 matrix matching stock counts: 35/36/36/39/40/15 = 201 yes.
    let carriers = [
        ("bug_pickup", 35_usize, false),
        ("landing_craft", 36, false),
        ("dropship", 36, false),
        ("support_hovertank", 39, false),
        ("flying_fortress", 40, false),
        ("nautilus", 15, true),
    ];
    let mut total_yes = 0_usize;
    for (cname, expected_yes, needs_water) in carriers {
        let (mut world, reg) = if needs_water {
            coast_world(1601, 0) // all water for surfaced Nautilus
        } else {
            open_land_world(1601, 48, 48)
        };
        let cid = world
            .spawn_unit(
                TeamId(0),
                find_unit_type(&reg, cname),
                Vec2Fx::new(px(400.0), px(400.0)),
            )
            .unwrap();
        let mut yes = 0_usize;
        for u in &reg.units {
            let pid = world
                .spawn_unit(TeamId(0), u.id, Vec2Fx::new(px(412.0), px(400.0)))
                .unwrap();
            if world.can_transport_unit(cid, pid, false) {
                yes += 1;
            }
        }
        assert_eq!(
            yes, expected_yes,
            "carrier {cname} admitted {yes} of 121 units, expected {expected_yes}"
        );
        total_yes += yes;
    }
    assert_eq!(total_yes, 201);

    // 2. Shoreline boarding: Tank inland 11/17/50 px from coast x=20 (400 px), air carrier
    //    3 px into water (x=403 px) -> gaps 14/20/53 px -> 14 & 20 board on tick 1 without
    //    carrier landing or moving!
    for cname in ["dropship", "flying_fortress", "bug_pickup"] {
        for (inland_px, expect_tick_1) in [(11.0_f32, true), (17.0_f32, true), (50.0_f32, false)] {
            let (mut world, reg) = coast_world(1602, 20);
            let carrier = world
                .spawn_unit(
                    TeamId(0),
                    find_unit_type(&reg, cname),
                    Vec2Fx::new(px(403.0), px(400.0)),
                )
                .unwrap();
            let tank = world
                .spawn_unit(
                    TeamId(0),
                    find_unit_type(&reg, "tank"),
                    Vec2Fx::new(px(400.0 - inland_px), px(400.0)),
                )
                .unwrap();
            let _ = world.step(&[SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LoadTransport {
                    transport: carrier,
                    passengers: vec![tank],
                },
            }]);
            if expect_tick_1 {
                assert!(
                    world.unit(tank).unwrap().is_embarked(),
                    "{cname} with tank inland {inland_px} px must board on tick 1 over shoreline"
                );
            } else {
                assert!(!world.unit(tank).unwrap().is_embarked());
                world.step_ticks(90);
                assert!(
                    world.unit(tank).unwrap().is_embarked(),
                    "{cname} with tank inland 50 px must walk to shore and board"
                );
            }
        }
    }
}

#[test]
fn t17_bug_pickup_initial_dry_height_and_first_tick_024px() {
    let (mut world, reg) = open_land_world(1701, 48, 48);
    let bp = world
        .spawn_unit(
            TeamId(0),
            find_unit_type(&reg, "bug_pickup"),
            Vec2Fx::new(px(400.0), px(400.0)),
        )
        .unwrap();
    assert_eq!(
        world.unit(bp).unwrap().altitude,
        Fixed::ZERO,
        "bug_pickup dry spawn starts at height 0 px"
    );
    world.step_tick();
    let alt_px = world.unit(bp).unwrap().altitude.to_f32() * 20.0;
    assert!(
        (alt_px - 0.24_f32).abs() < 0.005,
        "bug_pickup first update height must be 0.24 px, got {alt_px}"
    );

    // Tank gaps 14/19/20/28 px board immediately for < 21 and approach for 28.
    for (gap_px, immediate) in [
        (14.0_f32, true),
        (19.0_f32, true),
        (20.0_f32, true),
        (28.0_f32, false),
    ] {
        let (mut w2, reg2) = open_land_world(1702, 48, 48);
        let c = w2
            .spawn_unit(
                TeamId(0),
                find_unit_type(&reg2, "bug_pickup"),
                Vec2Fx::new(px(400.0), px(400.0)),
            )
            .unwrap();
        let t = w2
            .spawn_unit(
                TeamId(0),
                find_unit_type(&reg2, "tank"),
                Vec2Fx::new(px(400.0 + gap_px), px(400.0)),
            )
            .unwrap();
        let _ = w2.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: c,
                passengers: vec![t],
            },
        }]);
        assert_eq!(w2.unit(t).unwrap().is_embarked(), immediate);
        if !immediate {
            w2.step_ticks(60);
            assert!(w2.unit(t).unwrap().is_embarked());
        }
    }
}

#[test]
fn t21_t22_unload_geometry_dropship_asymmetry_lifo_retry_and_height_gate() {
    // 1. Landing Craft East heading (0 deg): odd/even offsets (-7, +9) and (-7, -9) px.
    let (mut world, reg) = open_land_world(2101, 48, 48);
    let lc_pos = Vec2Fx::new(px(400.0), px(400.0));
    let lc = world
        .spawn_unit(TeamId(0), find_unit_type(&reg, "landing_craft"), lc_pos)
        .unwrap();
    let t_a = world
        .spawn_unit(TeamId(0), find_unit_type(&reg, "tank"), lc_pos)
        .unwrap();
    let t_b = world
        .spawn_unit(TeamId(0), find_unit_type(&reg, "tank"), lc_pos)
        .unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: lc,
            passengers: vec![t_a, t_b],
        },
    }]);
    assert_eq!(world.unit(lc).unwrap().passengers, vec![t_a, t_b]);

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: lc,
            destination: lc_pos,
        },
    }]);
    // Tick 1 decremented 30 -> 29; 29 more ticks hits tick 30 -> drops t_b (even count=2 -> p=-1).
    world.step_ticks(28);
    assert_eq!(world.unit(lc).unwrap().passengers.len(), 2);
    world.step_tick();
    assert_eq!(world.unit(lc).unwrap().passengers, vec![t_a]);
    let b_pos = world.unit(t_b).unwrap().pos;
    let bx = b_pos.x.to_f32() * 20.0 - 400.0;
    let by = b_pos.y.to_f32() * 20.0 - 400.0;
    assert!(
        (bx - (-7.0)).abs() < 0.25 && (by - (-9.0)).abs() < 0.25,
        "Landing Craft even unload offset expected (-7, -9), got ({bx:.3}, {by:.3})"
    );
    // 30 more ticks -> drops t_a (odd count=1 -> p=+1 -> (-7, +9)).
    world.step_ticks(30);
    assert_eq!(world.unit(lc).unwrap().passengers.len(), 0);
    let a_pos = world.unit(t_a).unwrap().pos;
    let ax = a_pos.x.to_f32() * 20.0 - 400.0;
    let ay = a_pos.y.to_f32() * 20.0 - 400.0;
    assert!(
        (ax - (-7.0)).abs() < 0.25 && (ay - 9.0).abs() < 0.25,
        "Landing Craft odd unload offset expected (-7, +9), got ({ax:.3}, {ay:.3})"
    );

    // 2. Dropship East heading (0 deg): preserves classic X-both asymmetry (-16, 0) / (-2, 0)
    //    and holds countdown while height >= 4 px.
    let (mut w_ds, reg_ds) = open_land_world(2102, 48, 48);
    let ds_pos = Vec2Fx::new(px(400.0), px(400.0));
    let ds = w_ds
        .spawn_unit(TeamId(0), find_unit_type(&reg_ds, "dropship"), ds_pos)
        .unwrap();
    let d_a = w_ds
        .spawn_unit(TeamId(0), find_unit_type(&reg_ds, "tank"), ds_pos)
        .unwrap();
    let d_b = w_ds
        .spawn_unit(TeamId(0), find_unit_type(&reg_ds, "tank"), ds_pos)
        .unwrap();
    let _ = w_ds.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: ds,
            passengers: vec![d_a, d_b],
        },
    }]);
    let _ = w_ds.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: ds,
            destination: ds_pos,
        },
    }]);
    // Dropship spawned landed on dry land (height = 0 < 4 px), so tick 30 drops d_b (even -> -16, 0).
    w_ds.step_ticks(29);
    assert_eq!(w_ds.unit(ds).unwrap().passengers, vec![d_a]);
    let db_pos = w_ds.unit(d_b).unwrap().pos;
    let dbx = db_pos.x.to_f32() * 20.0 - 400.0;
    let dby = db_pos.y.to_f32() * 20.0 - 400.0;
    assert!(
        (dbx - (-16.0)).abs() < 0.25 && dby.abs() < 0.25,
        "Dropship even unload offset expected (-16, 0), got ({dbx:.3}, {dby:.3})"
    );
    w_ds.step_ticks(30);
    assert_eq!(w_ds.unit(ds).unwrap().passengers.len(), 0);
    let da_pos = w_ds.unit(d_a).unwrap().pos;
    let dax = da_pos.x.to_f32() * 20.0 - 400.0;
    let day = da_pos.y.to_f32() * 20.0 - 400.0;
    assert!(
        (dax - (-2.0)).abs() < 0.25 && day.abs() < 0.25,
        "Dropship odd unload offset expected (-2, 0), got ({dax:.3}, {day:.3})"
    );

    // 3. T22 LIFO retry: block all 5 exit offsets for last passenger B with buildings -> at tick 30
    //    B stays embarked (no skip to A, order remains active); remove building covering (-20, +10)
    //    on tick 31 -> B drops at tick 60 and A drops at tick 90!
    let (mut w_r, reg_r) = open_land_world(2201, 48, 48);
    let c_pos = Vec2Fx::new(px(400.0), px(400.0));
    let lc_r = w_r
        .spawn_unit(TeamId(0), find_unit_type(&reg_r, "landing_craft"), c_pos)
        .unwrap();
    let p_a = w_r
        .spawn_unit(TeamId(0), find_unit_type(&reg_r, "tank"), c_pos)
        .unwrap();
    let p_b = w_r
        .spawn_unit(TeamId(0), find_unit_type(&reg_r, "tank"), c_pos)
        .unwrap();
    let _ = w_r.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: lc_r,
            passengers: vec![p_a, p_b],
        },
    }]);
    // For Landing Craft facing East (0 deg) at (400, 400), even base is (393, 391):
    // 5 offsets: (393,391) [19,19], (403,391) [20,19], (383,391) [19,19], (373,401) [18,20], (373,381) [18,19].
    // Place turrets (1x1 structures) on tiles (19,19), (20,19), (18,19), and (18,20).
    let turret_ty = find_unit_type(&reg_r, "turret_t1");
    let _b1 = w_r
        .spawn_unit(TeamId(0), turret_ty, Vec2Fx::from_ints(19, 19))
        .unwrap();
    let _b2 = w_r
        .spawn_unit(TeamId(0), turret_ty, Vec2Fx::from_ints(20, 19))
        .unwrap();
    let _b3 = w_r
        .spawn_unit(TeamId(0), turret_ty, Vec2Fx::from_ints(18, 19))
        .unwrap();
    let blocker_offset_4 = w_r
        .spawn_unit(TeamId(0), turret_ty, Vec2Fx::from_ints(18, 20))
        .unwrap();
    assert_eq!(w_r.unit(lc_r).unwrap().heading, AngleFx::ZERO);

    let _ = w_r.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: lc_r,
            destination: c_pos,
        },
    }]);
    // Tick 30: all 5 offsets for p_b blocked -> p_b pushed back, order stays active, timer resets to 30.
    w_r.step_ticks(29);
    assert_eq!(
        w_r.unit(lc_r).unwrap().passengers,
        vec![p_a, p_b],
        "blocked LIFO drop must push p_b back without skipping to p_a"
    );
    assert!(matches!(
        w_r.unit(lc_r).unwrap().order,
        UnitOrder::UnloadAt { .. }
    ));
    // Tick 31: clear tile (18, 20) covering offset (-20, +10) -> p_b drops at tick 60, p_a at tick 90!
    let _ = w_r.step(&[SimCommand::SandboxDestroyUnit {
        unit: blocker_offset_4,
    }]);
    w_r.step_ticks(29);
    assert_eq!(
        w_r.unit(lc_r).unwrap().passengers,
        vec![p_a],
        "p_b must disembark at retry tick 60 once offset (-20, +10) opens"
    );
    w_r.step_ticks(30);
    assert!(
        w_r.unit(lc_r).unwrap().passengers.is_empty(),
        "p_a must disembark 30 ticks later at tick 90"
    );
}
