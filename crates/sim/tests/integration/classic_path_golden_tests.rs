//! Full routes through six controlled obstacle masks, ten requests per mask.

use rw_sim::MapData;
use rw_sim::pathing::{ClassicPathRequest, ClassicPathSolver, PathingEngine};
use rw_types::{MoveDomain, RoutePolicy, TeamId, TerrainKind, TilePos, Vec2Fx};

const ROUTES: &str = include_str!("../fixtures/classic_routes_60.csv");

fn mask(kind: &str, obstacle: TerrainKind) -> MapData {
    let mut map = MapData::flat_industrial(32, 32);
    for x in 0..32 {
        for y in 0..32 {
            let blocked = match kind {
                "flat" | "straight" => false,
                "center" => (13..=16).contains(&x) && (10..=20).contains(&y),
                "gaps" => x == 16 && y != 16 && !(5..=10).contains(&y),
                "corner" => matches!((x, y), (8, 14 | 15) | (9, 16 | 17) | (10, 18) | (11, 19)),
                "stair" => {
                    ((9..=23).contains(&x) && y == (x / 3) * 2 + 6)
                        || (x == 12 && (10..=14).contains(&y))
                }
                _ => unreachable!(),
            };
            if blocked {
                assert!(map.set_tile(TilePos::new(x, y), obstacle));
            }
        }
    }
    map
}

#[test]
fn all_60_routes_match_every_waypoint() {
    let mut rows = ROUTES.lines();
    let mut solver = ClassicPathSolver::default();
    let mut steps = 0;
    for kind in ["flat", "center", "gaps", "corner", "stair", "straight"] {
        let map = mask(kind, TerrainKind::MegastructureCliff);
        let mut engine = PathingEngine::new(&map);
        for n in 1..=10 {
            let name = format!("{kind}{n}");
            let start = TilePos::new(4, 11 + n);
            let end_y = if kind == "straight" {
                start.y
            } else if n % 2 == 0 {
                10 + n
            } else {
                17
            };
            let goal = TilePos::new(27, end_y);
            let mut fields = rows.next().expect("missing route").split(',');
            assert_eq!(fields.next(), Some("PATH"));
            assert_eq!(fields.next(), Some(name.as_str()));
            let mut tiles = fields.map(|field| {
                let (x, y) = field.split_once(':').expect("tile coordinate");
                TilePos::new(x.parse().expect("column"), y.parse().expect("row"))
            });
            assert_eq!(tiles.next(), Some(start), "{name} start");
            let expected: Vec<_> = tiles.collect();
            assert_eq!(expected.last(), Some(&goal), "{name} goal");
            let route = solver.solve(
                engine.classic_cost_view(MoveDomain::Land, false),
                &ClassicPathRequest {
                    start,
                    goal,
                    ..Default::default()
                },
            );
            assert!(route.reached, "{name}");
            assert_eq!(route.waypoints, expected, "{name}");
            // Stateless flowfield sampling must reach the same goal cleanly without
            // stalling or clipping obstacles, independent of LRU residency.
            let mut cur = start;
            let mut reached_flow = false;
            for _ in 0..128 {
                if cur == goal {
                    reached_flow = true;
                    break;
                }
                let velocity = engine.sample_velocity(
                    MoveDomain::Land,
                    TeamId(0),
                    map.tile_to_world_center(cur),
                    goal,
                    RoutePolicy::Direct,
                );
                assert_ne!(
                    velocity,
                    Vec2Fx::ZERO,
                    "{name} flowfield stalled at {cur:?}"
                );
                let dx = if velocity.x.to_raw() > 19_660 {
                    1
                } else if velocity.x.to_raw() < -19_660 {
                    -1
                } else {
                    0
                };
                let dy = if velocity.y.to_raw() > 19_660 {
                    1
                } else if velocity.y.to_raw() < -19_660 {
                    -1
                } else {
                    0
                };
                let next = TilePos::new(cur.x + dx, cur.y + dy);
                assert!(
                    engine.is_tile_passable_ext(next, MoveDomain::Land, false),
                    "{name} flowfield stepped into blocked tile {next:?} from {cur:?}"
                );
                cur = next;
            }
            assert!(
                reached_flow,
                "{name} flowfield failed to reach {goal:?} from {start:?}"
            );
            steps += expected.len();
        }
    }
    assert!(rows.next().is_none());
    assert_eq!(steps, 1380);
}

#[test]
fn live_tank_traversals_through_water_masks() {
    use rw_modding::ModLoader;
    use rw_sim::{SimCommand, SimWorld, UnitOrder};
    use rw_types::{FogMode, MatchConfig, OrderId, PlayerCommand, PlayerId};
    use std::{path::Path, sync::Arc};
    let registry = Arc::new(
        ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("core registry")
            .registry,
    );
    let tank = registry.unit_by_code_name("tank").expect("tank").id;
    let mut rows = include_str!("../fixtures/live_routes_60.csv").lines();
    for kind in ["flat", "center", "gaps", "corner", "stair", "straight"] {
        let map = mask(kind, TerrainKind::DeepWater);
        for n in 1..=10 {
            let mut cfg = MatchConfig::default_skirmish(123, "movement");
            cfg.set_fog_mode(FogMode::None);
            let mut w = SimWorld::with_world(map.clone(), Arc::clone(&registry), 123, 2, cfg);
            let start = TilePos::new(4, 11 + n);
            let end_y = if kind == "straight" {
                start.y
            } else if n % 2 == 0 {
                10 + n
            } else {
                17
            };
            let id = w
                .spawn_unit(TeamId(0), tank, map.tile_to_world_center(start))
                .expect("spawn");
            w.step(&[SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Move {
                    order_id: OrderId(1),
                    units: vec![id],
                    destination: map.tile_to_world_center(TilePos::new(27, end_y)),
                    queued: false,
                    policy: RoutePolicy::Direct,
                },
            }]);
            while matches!(w.unit(id).unwrap().order, UnitOrder::Move { .. }) && w.tick().0 < 1000 {
                w.step_tick();
            }
            let mut row = rows.next().unwrap().split(',');
            let name = format!("{kind}{n}");
            assert_eq!(row.next(), Some(name.as_str()));
            let tick: u64 = row.next().unwrap().parse().unwrap();
            let x: f64 = row.next().unwrap().parse().unwrap();
            let y: f64 = row.next().unwrap().parse().unwrap();
            let pos = w.unit(id).unwrap().pos;
            let dist = (pos.x.to_f64() * 20.0 - x).hypot(pos.y.to_f64() * 20.0 - y);
            assert_eq!(w.tick().0, tick, "{name}");
            assert!(dist < 0.01, "{name} endpoint off by {dist} px");
        }
    }
    assert!(rows.next().is_none());
}
