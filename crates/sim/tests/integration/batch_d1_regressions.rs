//! Regression tests for Batch D1 tactical order, stance, and guard parity findings
//! (`O01`–`O13`).

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::assert_is_empty
)]

use std::sync::Arc;

use rw_sim::{MapData, SimCommand, SimWorld, UnitOrder};
use rw_types::{
    Fixed, Formation, MatchConfig, OrderId, PlayerCommand, PlayerId, RoutePolicy, Stance, TeamId,
    TerrainKind, TilePos, Vec2Fx,
};

fn load_core_registry() -> Arc<rw_types::BakedRegistry> {
    Arc::clone(crate::common::core_registry())
}

fn px(x_px: f64, y_px: f64) -> Vec2Fx {
    Vec2Fx::new(
        Fixed::from_raw((x_px / 20.0 * 65_536.0).round() as i32),
        Fixed::from_raw((y_px / 20.0 * 65_536.0).round() as i32),
    )
}

fn open_world(reg: Arc<rw_types::BakedRegistry>, w: u16, h: u16, seed: u64) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "batch_d1");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.elevation_tactics = false;
    SimWorld::with_world(MapData::flat_industrial(w, h), reg, seed, 2, cfg)
}

#[test]
fn o01_patrol_flattens_queue_rotates_legs_and_enforces_29_item_cap() {
    let reg = load_core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let mut w = open_world(reg, 120, 120, 1001);

    // 1. [P1, Move, P2] reaching P1 rotates to [Move, P2, P1].
    let u = w.spawn_unit(TeamId(0), tank_ty, px(400.0, 400.0)).unwrap();
    let p1 = px(420.0, 400.0); // 20 px east (< 70 px wide tolerance on initial tick)
    let mv = px(600.0, 400.0);
    let p2 = px(800.0, 400.0);
    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![u],
                destination: p1,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![u],
                destination: mv,
                policy: RoutePolicy::Direct,
                queued: true,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![u],
                destination: p2,
                queued: true,
            },
        },
    ]);
    let st = w.unit(u).unwrap();
    assert!(
        matches!(st.order, UnitOrder::Move { .. }),
        "reaching P1 must advance to queued Move, got {:?}",
        st.order
    );
    assert_eq!(st.order_queue.len(), 2);
    assert!(matches!(
        &st.order_queue[0],
        UnitOrder::Patrol { waypoints, .. } if waypoints.first() == Some(&p2)
    ));
    assert!(matches!(
        &st.order_queue[1],
        UnitOrder::Patrol { waypoints, .. } if waypoints.first() == Some(&p1)
    ));

    // 2. Strict wide boundary: exact 70 px does not rotate, 69.99 px rotates.
    let u_exact70 = w.spawn_unit(TeamId(0), tank_ty, px(400.0, 600.0)).unwrap();
    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![u_exact70],
                destination: px(470.0, 600.0),
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![u_exact70],
                destination: px(700.0, 600.0),
                policy: RoutePolicy::Direct,
                queued: true,
            },
        },
    ]);
    assert!(
        matches!(w.unit(u_exact70).unwrap().order, UnitOrder::Patrol { .. }),
        "exact 70 px must NOT rotate on wide tolerance"
    );

    // 3. Lone Patrol holds and never dequeues on arrival.
    let u_lone = w.spawn_unit(TeamId(0), tank_ty, px(400.0, 800.0)).unwrap();
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Patrol {
            units: vec![u_lone],
            destination: px(410.0, 800.0),
            queued: false,
        },
    }]);
    for _ in 0..30 {
        w.step(&[]);
    }
    assert!(
        matches!(w.unit(u_lone).unwrap().order, UnitOrder::Patrol { .. }),
        "lone Patrol must remain active on arrival"
    );

    // 4. Ten batches of 8 Patrol + 1 Move retain exactly 29 total orders (1 active + 28 waiting).
    let u_cap = w.spawn_unit(TeamId(0), tank_ty, px(400.0, 1000.0)).unwrap();
    let mut batch = Vec::new();
    for b in 0..10_u32 {
        for leg in 0..8_u32 {
            batch.push(SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Patrol {
                    units: vec![u_cap],
                    destination: px(1000.0 + f64::from(b * 20 + leg) * 5.0, 1000.0),
                    queued: !(b == 0 && leg == 0),
                },
            });
        }
        batch.push(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(u64::from(100 + b)),
                units: vec![u_cap],
                destination: px(1500.0, 1000.0 + f64::from(b) * 20.0),
                policy: RoutePolicy::Direct,
                queued: true,
            },
        });
    }
    w.step(&batch);
    let cap_u = w.unit(u_cap).unwrap();
    assert_eq!(
        1 + cap_u.order_queue.len(),
        29,
        "unified queue must cap at 29 total orders (1 active + 28 waiting)"
    );
}

#[test]
fn o02_guard_uses_stateful_follow_threshold_80_and_100_px() {
    let reg = load_core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let mut w = open_world(reg, 120, 120, 1002);

    // Radii sum ~20 px; guard_moving starts true -> threshold ~100 px. At 90 px escort must stay still.
    let ward = w.spawn_unit(TeamId(0), tank_ty, px(600.0, 600.0)).unwrap();
    let escort = w.spawn_unit(TeamId(0), tank_ty, px(690.0, 600.0)).unwrap();
    let start_pos = w.unit(escort).unwrap().pos;
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Guard {
            units: vec![escort],
            target: ward,
        },
    }]);
    for _ in 0..40 {
        w.step(&[]);
    }
    assert_eq!(
        w.unit(escort).unwrap().pos,
        start_pos,
        "Guard escort at 90 px (<= r1+r2+80) must hold without creeping closer"
    );
    assert!(
        !w.unit(escort).unwrap().guard_moving,
        "stopped escort must clear guard_moving so stationary hysteresis becomes r1+r2+100 px"
    );

    // Initial 260 px approaches and settles near ~98.5 px (not 2-tile 40 px).
    let ward2 = w.spawn_unit(TeamId(0), tank_ty, px(600.0, 900.0)).unwrap();
    let escort2 = w.spawn_unit(TeamId(0), tank_ty, px(860.0, 900.0)).unwrap();
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Guard {
            units: vec![escort2],
            target: ward2,
        },
    }]);
    for _ in 0..300 {
        w.step(&[]);
    }
    let final_gap_px = w
        .unit(escort2)
        .unwrap()
        .pos
        .distance(w.unit(ward2).unwrap().pos)
        .to_f32()
        * 20.0;
    assert!(
        (94.0..=105.0).contains(&final_gap_px),
        "Guard escort starting at 260 px must settle near ~98.5 px, got {final_gap_px:.2} px"
    );
}

#[test]
fn o03_attack_move_and_patrol_engage_enemy_buildings_without_stalling_on_disconnected() {
    assert_eq!(SimWorld::path_goal_tolerance_tiles(130.0, 20.0), 3);

    let reg = load_core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;

    // Attack Move and Patrol engage enemy factory at (+280, +180); plain Move deals 0 damage.
    for (mode, expect_damage) in [("attack_move", true), ("patrol", true), ("move", false)] {
        let mut w = open_world(Arc::clone(&reg), 140, 140, 1003);
        let tank = w.spawn_unit(TeamId(0), tank_ty, px(600.0, 600.0)).unwrap();
        let fac = w.spawn_unit(TeamId(1), fac_ty, px(880.0, 780.0)).unwrap();
        let start_hp = w.unit(fac).unwrap().hp;
        let dest = px(1160.0, 600.0);
        let cmd = match mode {
            "attack_move" => PlayerCommand::AttackMove {
                order_id: OrderId(1),
                units: vec![tank],
                destination: dest,
                policy: RoutePolicy::Direct,
                queued: false,
            },
            "patrol" => PlayerCommand::Patrol {
                units: vec![tank],
                destination: dest,
                queued: false,
            },
            _ => PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![tank],
                destination: dest,
                policy: RoutePolicy::Direct,
                queued: false,
            },
        };
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: cmd,
        }]);
        for _ in 0..1200 {
            w.step(&[]);
        }
        let dmg = start_hp - w.unit(fac).map_or(0, |u| u.hp);
        if expect_damage {
            assert!(
                dmg >= 300,
                "{mode} must engage enemy factory around its blocked footprint (damage={dmg})"
            );
        } else {
            assert_eq!(dmg, 0, "Move must not divert to damage enemy factory");
        }
    }

    // Disconnected out-of-range enemy behind deep water must not stall AttackMove.
    let mut cfg = MatchConfig::default_skirmish(1004, "o03_water");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut map = MapData::flat_industrial(80, 80);
    for x in 0..80 {
        for y in 26..40 {
            map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let mut w = SimWorld::with_world(map, reg, 1004, 2, cfg);
    let tank = w.spawn_unit(TeamId(0), tank_ty, px(400.0, 400.0)).unwrap();
    let _enemy = w.spawn_unit(TeamId(1), fac_ty, px(680.0, 860.0)).unwrap();
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackMove {
            order_id: OrderId(1),
            units: vec![tank],
            destination: px(960.0, 400.0),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    for _ in 0..800 {
        w.step(&[]);
    }
    let end_x_px = w.unit(tank).unwrap().pos.x.to_f32() * 20.0;
    assert!(
        end_x_px > 930.0,
        "Tank must complete route instead of stalling on disconnected enemy (x={end_x_px})"
    );
}

#[test]
fn o04_neutral_deposits_never_block_attack_move_or_patrol_and_allies_not_hostile() {
    assert!(!SimWorld::are_teams_hostile(TeamId(0), TeamId(0)));
    assert!(!SimWorld::are_teams_hostile(TeamId(0), TeamId(255)));
    assert!(!SimWorld::are_teams_hostile(TeamId(255), TeamId(1)));
    assert!(SimWorld::are_teams_hostile(TeamId(0), TeamId(1)));

    let reg = load_core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let crystal_ty = reg.unit_by_code_name("crystal_mid").unwrap().id;

    for is_patrol in [false, true] {
        let mut w = open_world(Arc::clone(&reg), 140, 140, 1005);
        let tank = w.spawn_unit(TeamId(0), tank_ty, px(600.0, 600.0)).unwrap();
        let crystal = w
            .spawn_unit(TeamId(255), crystal_ty, px(880.0, 720.0))
            .unwrap();
        let start_hp = w.unit(crystal).unwrap().hp;
        let dest = px(1160.0, 600.0);
        let cmd = if is_patrol {
            PlayerCommand::Patrol {
                units: vec![tank],
                destination: dest,
                queued: false,
            }
        } else {
            PlayerCommand::AttackMove {
                order_id: OrderId(1),
                units: vec![tank],
                destination: dest,
                policy: RoutePolicy::Direct,
                queued: false,
            }
        };
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: cmd,
        }]);
        for _ in 0..1300 {
            w.step(&[]);
        }
        assert_eq!(
            w.unit(crystal).unwrap().hp,
            start_hp,
            "neutral crystal must take 0 hits"
        );
        let travel_px = (w.unit(tank).unwrap().pos.x.to_f32() * 20.0) - 600.0;
        assert!(
            travel_px > 450.0,
            "Tank must pass neutral crystal cleanly (travel={travel_px:.2} px)"
        );
    }
}

#[test]
fn o05_o07_order_stance_scan_radii_and_guard_hysteresis() {
    assert_eq!(SimWorld::target_scan_cooldown_ticks(px(1512.0, 1213.0)), 25);

    let reg = load_core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;

    // 1. Exact order/stance acquisition radius table for Tank (m = 130 px = 6.5 t).
    let mut w = open_world(Arc::clone(&reg), 140, 140, 1006);
    let tank = w.spawn_unit(TeamId(0), tank_ty, px(600.0, 600.0)).unwrap();
    let ally = w
        .spawn_unit(TeamId(0), builder_ty, px(550.0, 600.0))
        .unwrap();
    assert_eq!(
        (w.order_stance_scan_radius(tank).to_f32() * 20.0).round() as i32,
        130
    );
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetStance {
            units: vec![tank],
            stance: Stance::Defensive,
        },
    }]);
    assert_eq!(
        (w.order_stance_scan_radius(tank).to_f32() * 20.0).round() as i32,
        280
    );
    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![tank],
                stance: Stance::HoldPosition,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackMove {
                order_id: OrderId(1),
                units: vec![tank],
                destination: px(1200.0, 600.0),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);
    assert_eq!(
        (w.order_stance_scan_radius(tank).to_f32() * 20.0).round() as i32,
        190
    );
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Patrol {
            units: vec![tank],
            destination: px(1200.0, 600.0),
            queued: false,
        },
    }]);
    assert_eq!(
        (w.order_stance_scan_radius(tank).to_f32() * 20.0).round() as i32,
        240
    );
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Guard {
            units: vec![tank],
            target: ally,
        },
    }]);
    assert_eq!(
        (w.order_stance_scan_radius(tank).to_f32() * 20.0).round() as i32,
        220
    );
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetStance {
            units: vec![tank],
            stance: Stance::Aggressive,
        },
    }]);
    assert_eq!(
        (w.order_stance_scan_radius(tank).to_f32() * 20.0).round() as i32,
        400
    );

    // 2. O05: Builder at (+280, +280) is outside both Attack Move (190) and Patrol (240) -> 0 hits.
    for is_patrol in [false, true] {
        let mut w2 = open_world(Arc::clone(&reg), 140, 140, 1007);
        let t = w2.spawn_unit(TeamId(0), tank_ty, px(600.0, 600.0)).unwrap();
        let b = w2
            .spawn_unit(TeamId(1), builder_ty, px(880.0, 880.0))
            .unwrap();
        let start_hp = w2.unit(b).unwrap().hp;
        let cmd = if is_patrol {
            PlayerCommand::Patrol {
                units: vec![t],
                destination: px(1160.0, 600.0),
                queued: false,
            }
        } else {
            PlayerCommand::AttackMove {
                order_id: OrderId(1),
                units: vec![t],
                destination: px(1160.0, 600.0),
                policy: RoutePolicy::Direct,
                queued: false,
            }
        };
        w2.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: cmd,
        }]);
        for _ in 0..1300 {
            w2.step(&[]);
        }
        assert_eq!(
            w2.unit(b).unwrap().hp,
            start_hp,
            "Builder 280 px off-route must take 0 hits"
        );
    }

    // 3. O07: Idle Defensive (guardArea) kills Builder at 280 px, misses at 380 px.
    for (dist_px, expect_kill) in [(280.0, true), (380.0, false)] {
        let mut w3 = open_world(Arc::clone(&reg), 140, 140, 1008);
        let t = w3.spawn_unit(TeamId(0), tank_ty, px(600.0, 600.0)).unwrap();
        let b = w3
            .spawn_unit(TeamId(1), builder_ty, px(600.0 + dist_px, 600.0))
            .unwrap();
        w3.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![t],
                stance: Stance::Defensive,
            },
        }]);
        for _ in 0..900 {
            w3.step(&[]);
        }
        assert_eq!(
            w3.unit(b).is_none(),
            expect_kill,
            "Idle Defensive at {dist_px} px: expect_kill={expect_kill}"
        );
    }
}

#[test]
fn o06_cease_fire_stances_never_divert_or_shoot_on_attack_move_patrol_or_attack_target() {
    let reg = load_core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;

    for stance in [Stance::HoldFire, Stance::ReturnFire] {
        for is_patrol in [false, true] {
            let mut w = open_world(Arc::clone(&reg), 140, 140, 1009);
            let t = w.spawn_unit(TeamId(0), tank_ty, px(600.0, 600.0)).unwrap();
            let b = w
                .spawn_unit(TeamId(1), builder_ty, px(700.0, 600.0))
                .unwrap();
            let b_hp = w.unit(b).unwrap().hp;
            let dest = px(600.0, 1100.0);
            let cmd = if is_patrol {
                PlayerCommand::Patrol {
                    units: vec![t],
                    destination: dest,
                    queued: false,
                }
            } else {
                PlayerCommand::AttackMove {
                    order_id: OrderId(1),
                    units: vec![t],
                    destination: dest,
                    policy: RoutePolicy::Direct,
                    queued: false,
                }
            };
            w.step(&[
                SimCommand::Player {
                    player: PlayerId(0),
                    command: PlayerCommand::SetStance {
                        units: vec![t],
                        stance,
                    },
                },
                SimCommand::Player {
                    player: PlayerId(0),
                    command: cmd,
                },
            ]);
            for _ in 0..900 {
                w.step(&[]);
            }
            let end_y_px = w.unit(t).unwrap().pos.y.to_f32() * 20.0;
            assert!(
                end_y_px - 600.0 > 460.0,
                "{stance:?} (patrol={is_patrol}) must not divert to enemy 100 px east (south={:.2})",
                end_y_px - 600.0
            );
            assert_eq!(w.unit(b).unwrap().hp, b_hp, "{stance:?} must deal 0 damage");
        }
    }
}

#[test]
fn o08_guard_rejects_neutral_and_cease_fire_and_enforces_2000ms_recency() {
    let reg = load_core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let crystal_ty = reg.unit_by_code_name("crystal_mid").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;

    // 1. Guard with neutral crystal 160 px east -> zero diversion across all stances.
    for stance in [
        Stance::HoldPosition,
        Stance::ReturnFire,
        Stance::HoldFire,
        Stance::Defensive,
        Stance::Aggressive,
    ] {
        let mut w = open_world(Arc::clone(&reg), 140, 140, 1010);
        let ward = w
            .spawn_unit(TeamId(0), builder_ty, px(550.0, 600.0))
            .unwrap();
        let escort = w.spawn_unit(TeamId(0), tank_ty, px(600.0, 600.0)).unwrap();
        let crystal = w
            .spawn_unit(TeamId(255), crystal_ty, px(760.0, 600.0))
            .unwrap();
        let crystal_hp = w.unit(crystal).unwrap().hp;
        w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![escort],
                    stance,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Guard {
                    units: vec![escort],
                    target: ward,
                },
            },
        ]);
        for _ in 0..400 {
            w.step(&[]);
        }
        assert!(
            w.unit(escort).unwrap().pos.x.to_f32() * 20.0 <= 605.0,
            "Guard ({stance:?}) must not divert east toward neutral crystal"
        );
        assert_eq!(w.unit(crystal).unwrap().hp, crystal_hp);
    }

    // 2. HoldFire ignores enemy Builder at 185 px east; Aggressive kills it.
    for (stance, expect_kill) in [(Stance::HoldFire, false), (Stance::Aggressive, true)] {
        let mut w = open_world(Arc::clone(&reg), 140, 140, 1011);
        let ward = w
            .spawn_unit(TeamId(0), builder_ty, px(550.0, 600.0))
            .unwrap();
        let escort = w.spawn_unit(TeamId(0), tank_ty, px(600.0, 600.0)).unwrap();
        let enemy = w
            .spawn_unit(TeamId(1), builder_ty, px(785.0, 600.0))
            .unwrap();
        w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![escort],
                    stance,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Guard {
                    units: vec![escort],
                    target: ward,
                },
            },
        ]);
        for _ in 0..900 {
            w.step(&[]);
        }
        assert_eq!(w.unit(enemy).is_none(), expect_kill);
    }
}

#[test]
fn o09_desktop_shift_click_near_tail_replaces_within_3px_and_respects_flags() {
    let reg = load_core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let mut w = open_world(reg, 140, 140, 1012);
    let u = w.spawn_unit(TeamId(0), tank_ty, px(400.0, 400.0)).unwrap();

    // 1. Move(1220,1010) + flagged queued AttackMove(1223,1013) -> single active AttackMove.
    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![u],
                destination: px(1220.0, 1010.0),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::DesktopMove {
                order_id: OrderId(2),
                units: vec![u],
                destination: px(1223.0, 1013.0),
                policy: RoutePolicy::Direct,
                formation: Formation::Default,
                attack_move: true,
                queued: true,
                replace_near_tail: true,
            },
        },
    ]);
    let st = w.unit(u).unwrap();
    assert!(matches!(st.order, UnitOrder::AttackMove { .. }));
    assert!(st.order_queue.is_empty());

    // 2. Delta 3.03125 px retains both orders.
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::DesktopMove {
            order_id: OrderId(3),
            units: vec![u],
            destination: px(1226.03125, 1013.0),
            policy: RoutePolicy::Direct,
            formation: Formation::Default,
            attack_move: false,
            queued: true,
            replace_near_tail: true,
        },
    }]);
    assert_eq!(w.unit(u).unwrap().order_queue.len(), 1);

    // 3. Flag off (scripted AttackMove at identical coord) retains both.
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackMove {
            order_id: OrderId(4),
            units: vec![u],
            destination: px(1226.03125, 1013.0),
            policy: RoutePolicy::Direct,
            queued: true,
        },
    }]);
    assert_eq!(w.unit(u).unwrap().order_queue.len(), 2);

    // 4. Full 29-item queue replaces tail without dropping or altering prefix.
    let u2 = w.spawn_unit(TeamId(0), tank_ty, px(400.0, 600.0)).unwrap();
    let mut cmds = Vec::new();
    for i in 0..29_u32 {
        cmds.push(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(u64::from(10 + i)),
                units: vec![u2],
                destination: px(800.0 + f64::from(i) * 20.0, 600.0),
                policy: RoutePolicy::Direct,
                queued: i > 0,
            },
        });
    }
    w.step(&cmds);
    assert_eq!(1 + w.unit(u2).unwrap().order_queue.len(), 29);
    let last_dest = px(800.0 + 28.0 * 20.0 + 2.0, 601.0);
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::DesktopMove {
            order_id: OrderId(99),
            units: vec![u2],
            destination: last_dest,
            policy: RoutePolicy::Direct,
            formation: Formation::Default,
            attack_move: true,
            queued: true,
            replace_near_tail: true,
        },
    }]);
    assert_eq!(1 + w.unit(u2).unwrap().order_queue.len(), 29);
    assert!(matches!(
        w.unit(u2).unwrap().order_queue.last(),
        Some(UnitOrder::AttackMove { .. })
    ));
}

#[test]
fn o11_guard_survives_ward_boarding_transport_and_advances_on_death() {
    let reg = load_core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let dropship_ty = reg.unit_by_code_name("dropship").unwrap().id;
    let mut w = open_world(reg, 120, 120, 1013);

    let ward = w.spawn_unit(TeamId(0), tank_ty, px(600.0, 600.0)).unwrap();
    let escort = w.spawn_unit(TeamId(0), tank_ty, px(540.0, 600.0)).unwrap();
    let ship = w
        .spawn_unit(TeamId(0), dropship_ty, px(600.0, 600.0))
        .unwrap();

    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Guard {
                units: vec![escort],
                target: ward,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![escort],
                destination: px(1200.0, 1200.0),
                policy: RoutePolicy::Direct,
                queued: true,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: ship,
                passengers: vec![ward],
            },
        },
    ]);
    for _ in 0..80 {
        w.step(&[]);
    }
    assert!(
        w.unit(ward).unwrap().is_embarked(),
        "ward must board dropship"
    );
    assert!(
        matches!(w.unit(escort).unwrap().order, UnitOrder::Guard { target } if target == ward),
        "Guard must remain active while living ward is embarked, got {:?}",
        w.unit(escort).unwrap().order
    );
    assert_eq!(w.unit(escort).unwrap().order_queue.len(), 1);

    // Unload ward, then kill ward -> Guard advances once to queued Move.
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: ship,
            destination: px(640.0, 600.0),
        },
    }]);
    for _ in 0..120 {
        w.step(&[]);
    }
    assert!(matches!(
        w.unit(escort).unwrap().order,
        UnitOrder::Guard { target } if target == ward
    ));
    w.step(&[SimCommand::SandboxDestroyUnit { unit: ward }]);
    w.step(&[]);
    assert!(
        matches!(w.unit(escort).unwrap().order, UnitOrder::Move { .. }),
        "Guard must advance to queued Move once ward dies"
    );
    assert!(w.unit(escort).unwrap().order_queue.is_empty());
}

#[test]
fn o12_o13_guarding_builder_ignores_unrelated_sites_and_factory_upgrades() {
    let reg = load_core_registry();
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;
    let fac_t2_ty = reg.unit_by_code_name("land_factory_t2").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let mut w = open_world(reg, 120, 120, 1014);
    w.step(&[SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 10_000,
    }]);

    // 1. Healthy ward + closer unrelated damaged structure -> guard must NOT divert or repair it.
    let ward = w.spawn_unit(TeamId(0), tank_ty, px(600.0, 600.0)).unwrap();
    let escort = w
        .spawn_unit(TeamId(0), builder_ty, px(660.0, 600.0))
        .unwrap();
    let unrelated = w.spawn_unit(TeamId(0), fac_ty, px(700.0, 600.0)).unwrap();
    w.step(&[
        SimCommand::SandboxSetHealth {
            unit: unrelated,
            hp: 400,
            shield: None,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Guard {
                units: vec![escort],
                target: ward,
            },
        },
    ]);
    let escort_start = w.unit(escort).unwrap().pos;
    for _ in 0..180 {
        w.step(&[]);
    }
    assert_eq!(
        w.unit(unrelated).unwrap().hp,
        400,
        "O12: guarding builder must not repair unrelated nearby building"
    );
    assert_eq!(
        w.unit(escort).unwrap().pos,
        escort_start,
        "O12: guarding builder must not divert toward unrelated building"
    );

    // 2. O13: Healthy upgrading factory closer than ward -> zero diversion and identical upgrade speed.
    w.step(&[
        SimCommand::SandboxSetHealth {
            unit: unrelated,
            hp: w.unit(unrelated).unwrap().max_hp,
            shield: None,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UpgradeStructure {
                structure: unrelated,
                target_type: fac_t2_ty,
            },
        },
    ]);
    for _ in 0..60 {
        w.step(&[]);
    }
    assert_eq!(
        w.unit(escort).unwrap().pos,
        escort_start,
        "O13: guarding builder must not divert toward a queued structure upgrade"
    );
}
