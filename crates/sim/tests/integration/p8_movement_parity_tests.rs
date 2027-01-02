//! Per-tick movement, contact and order transitions using the shipped profiles.

#![expect(
    clippy::expect_used,
    reason = "test fixtures require the shipped profiles and live units"
)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld, UnitOrder, UnitState};
use rw_types::{
    BakedRegistry, Fixed, MatchConfig, OrderId, PlayerCommand, PlayerId, RoutePolicy, TeamId,
    TerrainKind, TilePos, UnitId, Vec2Fx,
};

fn px(x: i64, y: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20))
}

fn spawn(w: &mut SimWorld, name: &str, pos: Vec2Fx) -> UnitId {
    let ty = w.registry().unit_by_code_name(name).expect("unit type").id;
    w.spawn_unit(TeamId(0), ty, pos).expect("mobile unit")
}

fn arena() -> SimWorld {
    static REGISTRY: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    let registry = REGISTRY.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("core registry")
                .registry,
        )
    });
    let mut config = MatchConfig::default_skirmish(123, "movement");
    config.set_fog_mode(rw_types::FogMode::None);
    config.starting_credits = 1_000_000;
    let mut map = MapData::flat_industrial(80, 80);
    for x in 50..80 {
        for y in 0..80 {
            map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let mut w = SimWorld::with_world(map, Arc::clone(registry), 123, 2, config);
    let base = registry
        .unit_by_code_name("command_center")
        .expect("base type")
        .id;
    w.spawn_unit(TeamId(0), base, px(100, 100))
        .expect("first base");
    w.spawn_unit(TeamId(1), base, px(100, 1480))
        .expect("second base");
    w
}

fn player(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command,
    }
}

fn direct(id: UnitId, dest: Vec2Fx, queued: bool) -> SimCommand {
    player(PlayerCommand::Move {
        units: vec![id],
        order_id: OrderId(if queued { 2 } else { 1 }),
        destination: dest,
        policy: RoutePolicy::Direct,
        queued,
    })
}

fn position(u: &UnitState) -> (f64, f64) {
    (u.pos.x.to_f64() * 20., u.pos.y.to_f64() * 20.)
}

fn check_pose(u: &UnitState, expected: (f64, f64, f64), tick: u64) {
    let (x, y) = position(u);
    let heading = f64::from(u.heading.to_raw().cast_signed()) * 360. / 65536.;
    assert!(
        (x - expected.0).hypot(y - expected.1) < 0.015,
        "tick {tick} at ({x},{y}), expected {expected:?}"
    );
    assert!(
        (heading - expected.2).abs() < 0.075,
        "tick {tick} heading {heading}, expected {expected:?}"
    );
}

type Pose = (f64, f64, f64);

struct Trial {
    dest: (i64, i64),
    first_motion: u64,
    clear: u64,
    sample: (u64, Pose),
    on_clear: Pose,
    settled: Pose,
}

// Positions in pixels and signed hull bearings in degrees. Sample the
// initial turn or a waypoint transition as well as braking and rest.
const TANKS: [Trial; 10] = [
    Trial {
        dest: (800, 600),
        first_motion: 2,
        clear: 548,
        sample: (522, (765.78107, 600.2196, 0.0)),
        on_clear: (794.1934, 600.04364, -0.447_614_2),
        settled: (795.97534, 600.03064, -0.447_614_2),
    },
    Trial {
        dest: (200, 1200),
        first_motion: 21,
        clear: 567,
        sample: (541, (199.78174, 1165.5514, 90.0)),
        on_clear: (199.96193, 1193.9637, 89.60834),
        settled: (199.97353, 1195.7457, 89.60834),
    },
    Trial {
        dest: (600, 1000),
        first_motion: 2,
        clear: 518,
        sample: (20, (212.0771, 605.3462, 45.549_995)),
        on_clear: (595.7122, 995.75635, 44.71887),
        settled: (596.9785, 997.01013, 44.71887),
    },
    Trial {
        dest: (600, 200),
        first_motion: 2,
        clear: 518,
        sample: (160, (317.46094, 482.65546, -45.05601)),
        on_clear: (595.75836, 204.29945, -45.366_016),
        settled: (597.0111, 203.03217, -45.366_016),
    },
    Trial {
        dest: (200, 200),
        first_motion: 21,
        clear: 386,
        sample: (141, (200.06325, 474.4385, -90.055_954)),
        on_clear: (200.02936, 205.12442, -90.27977),
        settled: (200.02184, 203.34244, -90.27977),
    },
    Trial {
        dest: (210, 630),
        first_motion: 16,
        clear: 46,
        sample: (28, (203.27762, 606.0291, 74.34323)),
        on_clear: (208.56796, 624.89246, 74.34323),
        settled: (209.04916, 626.6083, 74.34323),
    },
    Trial {
        dest: (225, 600),
        first_motion: 2,
        clear: 26,
        sample: (21, (214.68504, 600.00555, 0.0)),
        on_clear: (219.99806, 600.0035, -0.055_952_895),
        settled: (221.78006, 600.0028, -0.055_952_895),
    },
    Trial {
        dest: (260, 640),
        first_motion: 2,
        clear: 79,
        sample: (33, (213.94269, 608.633, 34.99953)),
        on_clear: (255.60184, 637.0217, 34.126_846),
        settled: (257.07703, 638.0214, 34.126_846),
    },
    Trial {
        dest: (410, 610),
        first_motion: 2,
        clear: 194,
        sample: (47, (243.23506, 602.0681, 2.795_425_4)),
        on_clear: (404.56424, 609.7488, 2.683_775_2),
        settled: (406.34427, 609.83276, 2.683_775_2),
    },
    Trial {
        dest: (220, 680),
        first_motion: 17,
        clear: 95,
        sample: (46, (206.04344, 622.1308, 77.60753)),
        on_clear: (218.61215, 674.35156, 76.22737),
        settled: (219.03653, 676.08234, 76.22737),
    },
];

const HEAVY_TANKS: [Trial; 10] = [
    Trial {
        dest: (800, 600),
        first_motion: 2,
        clear: 753,
        sample: (717, (765.19244, 600.21576, 0.0)),
        on_clear: (793.912, 600.0456, -0.447_614_2),
        settled: (796.7919, 600.0246, -0.447_614_2),
    },
    Trial {
        dest: (200, 1200),
        first_motion: 30,
        clear: 782,
        sample: (746, (199.78453, 1165.3523, 90.0)),
        on_clear: (199.96153, 1194.0698, 89.66429),
        settled: (199.97809, 1196.9497, 89.66429),
    },
    Trial {
        dest: (600, 1000),
        first_motion: 2,
        clear: 712,
        sample: (32, (214.47507, 608.35425, 50.20001)),
        on_clear: (595.8302, 995.87177, 44.6906),
        settled: (597.87836, 997.8964, 44.6906),
    },
    Trial {
        dest: (600, 200),
        first_motion: 2,
        clear: 712,
        sample: (194, (302.93637, 497.17545, -45.05601)),
        on_clear: (595.87415, 204.18367, -45.394_363),
        settled: (597.8988, 202.13551, -45.394_363),
    },
    Trial {
        dest: (200, 200),
        first_motion: 30,
        clear: 532,
        sample: (78, (201.13696, 569.0376, -93.27599)),
        on_clear: (200.03317, 205.93588, -90.27977),
        settled: (200.02103, 203.05591, -90.27977),
    },
    Trial {
        dest: (210, 630),
        first_motion: 20,
        clear: 62,
        sample: (32, (202.63872, 602.4782, 50.80001)),
        on_clear: (209.0889, 624.36554, 80.84645),
        settled: (209.5475, 627.2088, 80.84645),
    },
    Trial {
        dest: (225, 600),
        first_motion: 2,
        clear: 34,
        sample: (33, (218.00003, 600.00397, -0.055_952_895)),
        on_clear: (218.72003, 600.00366, -0.055_952_895),
        settled: (221.60004, 600.00244, -0.055_952_895),
    },
    Trial {
        dest: (260, 640),
        first_motion: 2,
        clear: 104,
        sample: (47, (217.35884, 610.86975, 35.41045)),
        on_clear: (254.93564, 636.55994, 34.16517),
        settled: (257.31857, 638.17737, 34.16517),
    },
    Trial {
        dest: (410, 610),
        first_motion: 2,
        clear: 266,
        sample: (64, (242.7511, 602.0455, 2.739_603)),
        on_clear: (404.087, 609.7247, 2.627_942_3),
        settled: (406.96402, 609.8561, 2.627_942_3),
    },
    Trial {
        dest: (220, 680),
        first_motion: 23,
        clear: 140,
        sample: (67, (204.90096, 617.3394, 77.40004)),
        on_clear: (218.53636, 674.0424, 76.22737),
        settled: (219.22221, 676.83954, 76.22737),
    },
];

fn check_moves(name: &str, trials: &[Trial]) {
    for trial in trials {
        let mut w = arena();
        let origin = px(200, 600);
        let id = spawn(&mut w, name, origin);
        let (x, y) = trial.dest;
        w.step(&[direct(id, px(x, y), false)]);
        for t in 1..=1000 {
            let u = w.unit(id).expect("live unit");
            assert_eq!(
                matches!(u.order, UnitOrder::Move { .. }),
                t < trial.clear,
                "{name} to ({x},{y}) at tick {t} {:?}",
                position(u)
            );
            if t == 1 {
                assert_eq!(u.heading.to_raw(), 0);
                assert_eq!(u.vel, Vec2Fx::ZERO);
            }
            if t <= trial.first_motion {
                assert_eq!(
                    u.pos == origin,
                    t < trial.first_motion,
                    "{name} to ({x},{y}) at tick {t} {:?}",
                    position(u)
                );
            }
            if t == trial.sample.0 {
                check_pose(u, trial.sample.1, t);
            }
            if t == trial.clear {
                assert_eq!(u.order, UnitOrder::Idle);
                assert_ne!(u.vel, Vec2Fx::ZERO);
                check_pose(u, trial.on_clear, t);
            }
            if t == 1000 {
                assert_eq!(u.vel, Vec2Fx::ZERO);
                check_pose(u, trial.settled, t);
            } else {
                w.step_tick();
            }
        }
        eprintln!(
            "F14 {name} ({x},{y}) first motion {}, cleared {}",
            trial.first_motion, trial.clear
        );
    }
}

#[test]
fn f14_tank_motion_and_order_completion() {
    check_moves("tank", &TANKS);
}

#[test]
fn f14_heavy_tank_motion_and_order_completion() {
    check_moves("heavy_tank", &HEAVY_TANKS);
}

#[test]
fn f14_arrival_requires_less_than_seven_pixels_before_travel() {
    for name in ["tank", "heavy_tank"] {
        let mut w = arena();
        let origin = px(200, 600);
        let id = spawn(&mut w, name, origin);
        let target = origin + px(7, 0);
        w.step(&[direct(id, target, false)]);
        assert_eq!(w.unit_waypoint_chain(id), [target]);
        w.step_tick();
        assert_eq!(w.unit_waypoint_chain(id), [target]);
        assert!(w.unit(id).unwrap().pos.distance(target) < Fixed::from_ratio(7, 20));
        w.step_tick();
        assert_eq!(w.unit(id).unwrap().order, UnitOrder::Idle);

        let mut w = arena();
        let id = spawn(&mut w, name, origin);
        w.step(&[direct(id, origin + px(6, 0), false)]);
        assert_eq!(w.unit(id).unwrap().order, UnitOrder::Idle);
        assert_eq!(w.unit(id).unwrap().pos, origin);
    }
}

#[test]
fn f14_queue_advances_on_clear_and_short_reverse_uses_signed_throttle() {
    for (name, clear, step) in [("tank", 26, 0.187), ("heavy_tank", 34, 0.08)] {
        let mut w = arena();
        let id = spawn(&mut w, name, px(200, 600));
        w.step(&[
            direct(id, px(225, 600), false),
            direct(id, px(200, 600), true),
        ]);
        w.step_ticks(clear - 2);
        assert_eq!(w.unit_waypoint_chain(id), [px(225, 600), px(200, 600)]);
        w.step_tick();
        assert_eq!(
            w.unit(id).expect("live unit").active_order_id,
            Some(OrderId(2))
        );
        assert_eq!(w.unit_waypoint_chain(id), [px(200, 600)]);
        w.step_ticks(100);
        assert_eq!(w.unit(id).expect("live unit").order, UnitOrder::Idle);
        assert!(
            w.unit(id).expect("live unit").pos.distance(px(200, 600)) < Fixed::from_ratio(7, 20)
        );

        let mut w = arena();
        let id = spawn(&mut w, name, px(200, 600));
        w.step(&[direct(id, px(175, 600), false)]);
        w.step_tick();
        let u = w.unit(id).expect("live unit");
        assert_eq!(u.heading.to_raw(), 0);
        assert!((position(u).0 - (200. - step)).abs() < 0.00031);
    }
}

#[test]
fn f14_only_the_heavy_tank_reverses_on_a_long_course() {
    for name in ["tank", "heavy_tank"] {
        let mut w = arena();
        let start = px(600, 600);
        let id = spawn(&mut w, name, start);
        w.step(&[direct(id, px(200, 600), false)]);
        w.step_tick();
        let u = w.unit(id).unwrap();
        if name == "tank" {
            assert_ne!(u.heading.to_raw(), 0);
            assert_eq!(u.pos, start);
        } else {
            assert_eq!(u.heading.to_raw(), 0);
            assert!((position(u).0 - 599.92).abs() < 0.00031);
        }
    }
}

#[test]
fn f32_mixed_pair_has_the_same_mass_split_in_both_spawn_orders() {
    let mut forward = Vec::new();
    for reverse in [false, true] {
        let mut w = arena();
        let heavy = |w: &mut SimWorld| spawn(w, "heavy_tank", px(400, 400));
        let light = |w: &mut SimWorld| spawn(w, "tank_destroyer", px(420, 400));
        let (a, b) = if reverse {
            let b = light(&mut w);
            (heavy(&mut w), b)
        } else {
            (heavy(&mut w), light(&mut w))
        };
        for (index, (tick, expected)) in [
            (1, [400., 400., 420., 400.]),
            (2, [398.89197, 399.99957, 422.58542, 400.00098]),
            (10, [398.19974, 399.9993, 424.20062, 400.00156]),
            (30, [398.19974, 399.9993, 424.20062, 400.00156]),
        ]
        .into_iter()
        .enumerate()
        {
            w.step_ticks(tick - w.tick().0);
            let units = [a, b].map(|id| w.unit(id).expect("live unit"));
            let coords = units.map(|u| u.pos);
            if reverse {
                assert_eq!(coords, forward[index]);
            } else {
                forward.push(coords);
            }
            let [(heavy_x, heavy_y), (light_x, light_y)] = units.map(position);
            let max_error = [heavy_x, heavy_y, light_x, light_y]
                .into_iter()
                .zip(expected)
                .map(|(observed, target)| (observed - target).abs())
                .fold(0.0, f64::max);
            assert!(
                max_error <= 0.0003,
                "tick {tick}, max coordinate error {max_error}"
            );
            eprintln!("F32 reversed={reverse} tick {tick} max error {max_error:.7} px");
        }
    }
}

#[test]
fn f36_patrol_brakes_along_the_last_leg_and_keeps_its_goal() {
    let mut w = arena();
    let id = spawn(&mut w, "heavy_tank", px(100, 200));
    let destination = px(300, 200);
    w.step(&[player(PlayerCommand::Patrol {
        units: vec![id],
        destination,
        queued: false,
    })]);
    for (t, expected_x, expected_y) in [
        (10, 101.8, 200.00069),
        (120, 187.60031, 200.03342),
        (210, 259.60052, 200.06088),
        (220, 267.6004, 200.06027),
        (230, 273.36038, 200.05368),
        (1200, 273.60037, 200.0534),
    ] {
        w.step_ticks(t - w.tick().0);
        let u = w.unit(id).expect("live unit");
        let (x, y) = position(u);
        assert!((x - expected_x).abs() < 0.001, "tick {t} ({x},{y})");
        assert!((y - expected_y).abs() < 0.00031, "tick {t} ({x},{y})");
        assert_eq!(w.unit_waypoint_chain(id), [destination]);
        if t == 1200 {
            assert_eq!(u.vel, Vec2Fx::ZERO);
            eprintln!("F36 tick {t} ({x:.6},{y:.6})");
        }
    }
}

#[test]
fn f49_mobile_sites_stay_at_the_placement_point_through_completion() {
    for (name, done) in [
        ("builder", 282),
        ("heavy_tank", 487),
        ("amphibious_jet", 533),
    ] {
        let mut w = arena();
        let engineer = spawn(&mut w, "combat_engineer", px(390, 600));
        let ty = w.registry().unit_by_code_name(name).expect("unit type").id;
        let ev = w.step(&[player(PlayerCommand::BuildStructure {
            builders: vec![engineer],
            structure_type: ty,
            tile: TilePos::new(22, 29),
            queued: false,
        })]);
        assert_eq!(ev.spawned.len(), 1);
        let id = ev.spawned[0].unit;
        for tick in 1..=done {
            let u = w.unit(id).expect("live unit");
            assert_eq!(u.pos, px(450, 590), "{name} tick {tick}");
            assert_eq!(u.vel, Vec2Fx::ZERO);
            assert_eq!(u.under_construction, tick < done, "{name} tick {tick}");
            w.step_tick();
        }
        if name == "amphibious_jet" {
            // G06: Idle Amphibious Jet holds position instead of orbiting.
            assert_eq!(w.unit(id).expect("live unit").pos, px(450, 590));
        }
    }
}

#[test]
fn f56_boarding_uses_the_approach_bearing_and_strict_pickup_radius() {
    // Route delivery varied across 22 timed trials per carrier. By tick 242,
    // 10 Dropship and 12 Landing Craft pickups were still pending. Check the
    // turn and pickup conditions independently of that wait.
    for (name, carrier_x) in [("dropship", 401.5791), ("landing_craft", 401.00018)] {
        let mut w = arena();
        let tr = spawn(&mut w, name, px(400, 600));
        let tank = spawn(&mut w, "tank", px(420, 600));
        let builder = spawn(&mut w, "builder", px(380, 600));
        let load = |id| {
            player(PlayerCommand::LoadTransport {
                transport: tr,
                passengers: vec![id],
            })
        };
        w.step(&[load(tank)]);
        assert_eq!(w.unit(tr).unwrap().passengers, [tank]);
        w.step_ticks(120);
        let carrier = w.unit(tr).unwrap().pos;
        assert!((position(w.unit(tr).unwrap()).0 - carrier_x).abs() < 0.00031);
        let mut first_step = None;
        for t in 122..=242 {
            let distance = w.unit(builder).unwrap().pos.distance(carrier);
            if t == 122 {
                w.step(&[load(builder)]);
            } else {
                w.step_tick();
            }
            let b = w.unit(builder).unwrap();
            assert_eq!(w.unit(tr).unwrap().pos, carrier);
            assert_eq!(b.is_embarked(), distance < Fixed::from_ratio(21, 20));
            if b.is_embarked() {
                eprintln!("F56 {name} boarded on tick {t}");
                break;
            }
            if b.pos != b.prev_pos && first_step.is_none() {
                first_step = Some(t);
                assert!(b.pos.x > b.prev_pos.x && b.vel.y < Fixed::ZERO);
            }
        }
        // The nearer approach starts with the tighter turn gate.
        assert_eq!(first_step, Some(if name == "dropship" { 123 } else { 132 }));
        assert_eq!(w.unit(tr).unwrap().passengers, [tank, builder]);
    }
}
