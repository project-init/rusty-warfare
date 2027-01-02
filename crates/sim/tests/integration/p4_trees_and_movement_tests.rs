//! Live movement regressions with the shipped unit profiles.

#![expect(
    clippy::expect_used,
    reason = "failed core fixtures must stop the regression tests"
)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{
    MapData, SimCommand, SimWorld, UnitOrder,
    pathing::{ClassicPathRequest, ClassicPathSolver, PathingEngine},
    world::TreeEdit,
};
use rw_types::{
    BakedRegistry, Fixed, MatchConfig, MoveDomain, OrderId, PlayerCommand, PlayerId, RoutePolicy,
    SimChecksums, TeamId, TerrainKind, Tick, TilePos, UnitId, Vec2Fx,
};

fn core() -> Arc<BakedRegistry> {
    static REGISTRY: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(REGISTRY.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("load core registry")
                .registry,
        )
    }))
}

fn with_registry(map: MapData, registry: Arc<BakedRegistry>) -> SimWorld {
    let mut config = MatchConfig::default_skirmish(457, "movement");
    config.set_fog_mode(rw_types::FogMode::None);
    SimWorld::with_world(map, registry, 457, 2, config)
}

fn arena() -> SimWorld {
    with_registry(MapData::flat_industrial(64, 64), core())
}

fn spawn(world: &mut SimWorld, name: &str, pos: Vec2Fx) -> UnitId {
    let id = world
        .registry()
        .unit_by_code_name(name)
        .expect("unit prototype")
        .id;
    world
        .spawn_unit(TeamId(0), id, pos)
        .expect("spawn mobile unit")
}

fn player(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command,
    }
}

fn direct(units: Vec<UnitId>, destination: Vec2Fx) -> PlayerCommand {
    PlayerCommand::Move {
        units,
        order_id: OrderId(1),
        destination,
        policy: RoutePolicy::Direct,
        queued: false,
    }
}

fn pixels(value: Fixed) -> f64 {
    value.to_f64() * 20.0
}

fn tank_run(tree: bool, felled: bool) -> (SimWorld, UnitId) {
    let mut world = arena();
    let id = spawn(&mut world, "core:tank", Vec2Fx::from_ints(15, 30));
    if tree {
        world.spawn_destructible_tree(Vec2Fx::from_ints(25, 30), 1, None);
        if felled {
            assert!(world.damage_destructible_tree(0, 100, Vec2Fx::UNIT_X));
        }
    }
    world.step(&[player(direct(vec![id], Vec2Fx::from_ints(38, 30)))]);
    (world, id)
}

#[test]
fn f57_tank_fells_tree_on_contact_17_without_a_final_push() {
    let (mut world, tank) = tank_run(true, false);
    let (mut clear, other) = tank_run(false, false);
    let (mut down, third) = tank_run(true, true);
    // Match the contact history through hit 16. Remove the control trunk
    // explicitly so the seventeenth hit cannot contribute any displacement.
    let (mut cleared_lane, fourth) = tank_run(true, false);
    for tick in 2..=210 {
        world.step_tick();
        clear.step_tick();
        down.step_tick();
        if tick == 193 {
            assert_eq!(cleared_lane.trees()[0].hp, 4);
            assert!(cleared_lane.damage_destructible_tree(0, 4, Vec2Fx::UNIT_X));
        }
        cleared_lane.step_tick();
        let u = world.unit(tank).unwrap();
        let synchronized = cleared_lane.unit(fourth).unwrap();
        assert_eq!(
            u.pos - u.prev_pos,
            synchronized.pos - synchronized.prev_pos,
            "update {tick}"
        );
        assert_eq!(u.pending_sep_disp, synchronized.pending_sep_disp);
        let control = clear.unit(other).unwrap();
        let tree = world.trees()[0];
        assert_eq!(down.unit(third).unwrap().pos, control.pos);
        if matches!(tick, 176 | 177 | 180 | 192 | 193 | 210) {
            eprintln!(
                "F57 tick {tick} HP {} x {:.4} y {:.5} px, clear {:.4} px",
                tree.hp,
                pixels(u.pos.x),
                pixels(u.pos.y),
                pixels(control.pos.x)
            );
        }
        assert_eq!(tree.hp, 100 - (tick - 176).clamp(0, 17) * 6);
        assert_eq!(tree.felled, tick >= 193);
        let expected = match tick {
            176 => Some((485.18597, 600.0718)),
            177 => Some((486.28598, 600.0722)),
            180 => Some((487.5928, 600.08325)),
            192 => Some((487.6547, 600.2043)),
            193 => Some((487.65494, 600.2178)),
            210 => Some((506.35483, 600.14996)),
            _ => None,
        };
        if let Some((x, y)) = expected {
            assert!((pixels(u.pos.x) - x).abs() < 0.01);
            assert!(
                (pixels(u.pos.y) - y).abs() < 0.01,
                "tick {tick} y {}",
                pixels(u.pos.y)
            );
        }
        if tick >= 193 {
            // The trunk falls away from (487.655, 600.218), just north of east.
            assert_eq!(tree.fall_angle_deg, 359);
            assert_eq!(u.pending_sep_disp, Vec2Fx::ZERO);
        }
        if tick > 193 {
            // After felling, the tank straightens out at full speed. The clear
            // run still has a different bearing due to the sideways impulse.
            assert!((pixels(u.pos.distance(u.prev_pos)) - 1.1).abs() < 0.001);
            assert!(u.pos.y < u.prev_pos.y);
        }
    }
    assert!((pixels(world.unit(tank).unwrap().pos.x) - 506.35).abs() < 0.05);
    assert!((pixels(clear.unit(other).unwrap().pos.x) - 522.59).abs() < 0.05);
}

#[test]
fn f57_mid_felling_save_replays_only_explicit_tree_edits() {
    let (mut live, tank) = tank_run(true, false);
    live.step_ticks(179);
    assert_eq!(live.trees()[0].hp, 76);
    assert_ne!(live.unit(tank).unwrap().pending_sep_disp, Vec2Fx::ZERO);
    let order = direct(vec![tank], Vec2Fx::from_ints(38, 30));
    let save = postcard::to_allocvec(&(live.checksums(), live.tree_edits(), order)).unwrap();
    let (expected, edits, command): (SimChecksums, Vec<(Tick, TreeEdit)>, PlayerCommand) =
        postcard::from_bytes(&save).unwrap();
    let mut restored = arena();
    assert_eq!(
        spawn(&mut restored, "core:tank", Vec2Fx::from_ints(15, 30)),
        tank
    );
    let [(Tick(0), TreeEdit::Spawn(tree))] = edits.as_slice() else {
        panic!("automatic contacts must not be recorded twice");
    };
    restored.spawn_destructible_tree(tree.pos, tree.tree_type, tree.sub_type);
    restored.step(&[player(command)]);
    assert_eq!(restored.step_ticks(expected.tick.0 - 1), expected);
    for _ in 0..30 {
        restored.step_tick();
        live.step_tick();
        assert_eq!(live.checksums(), restored.checksums());
        assert_eq!(live.trees(), restored.trees());
    }
    assert!(restored.trees()[0].felled);
}

#[test]
fn f57_mass_scales_damage_and_only_surviving_trunks_push() {
    for (name, damage) in [
        ("core:scout", 1),
        ("core:tank", 6),
        ("core:heavy_tank", 14),
        ("core:experimental_tank", 160),
    ] {
        let mut world = arena();
        let pos = Vec2Fx::from_ints(20, 20);
        let unit = spawn(&mut world, name, pos);
        let tree = pos + Vec2Fx::new(Fixed::HALF, Fixed::ZERO);
        world.spawn_destructible_tree(tree, 1, None);
        world.step_tick();
        let u = world.unit(unit).unwrap();
        assert_eq!(u.pos, pos);
        assert_eq!(world.trees()[0].hp, 100 - damage, "{name}");
        assert_eq!(world.trees()[0].felled, damage >= 100);
        assert_eq!(u.pending_sep_disp.x < Fixed::ZERO, damage < 100);
        // A horizontal impact uses the midpoint of the first angular sector.
        let expected_y = pixels(u.pending_sep_disp.x) * (std::f64::consts::PI / 8192.0).tan();
        assert!((pixels(u.pending_sep_disp.y) - expected_y).abs() < 0.00031);
        let depth = pixels(u.radius + Fixed::from_ratio(3, 20) - Fixed::HALF) + 0.001;
        let mut force = if damage >= 100 { 0.0 } else { depth * 0.95 };
        if force > 1.0 {
            force *= 0.7;
        }
        for threshold in [3., 6., 10.] {
            if force > threshold {
                force = threshold + 0.7 * (force - threshold);
            }
        }
        let (sin, cos) = (std::f64::consts::PI / 8192.0).sin_cos();
        let expected = [cos, sin].map(|v| (-force * v * f64::from(Fixed::SCALE) / 20.).round());
        assert_eq!(
            [u.pending_sep_disp.x, u.pending_sep_disp.y].map(|v| f64::from(v.to_raw())),
            expected
        );
    }
}

#[test]
fn f57_air_and_submerged_units_ignore_trunks() {
    for name in ["core:gunship", "core:underwater_probe"] {
        let mut world = with_registry(MapData::new(32, 32, TerrainKind::DeepWater), core());
        let start = Vec2Fx::from_ints(10, 10);
        let id = spawn(&mut world, name, start);
        if name == "core:gunship" {
            world.step_ticks(300);
        }
        world.spawn_destructible_tree(start, 0, None);
        world.step(&[player(direct(vec![id], Vec2Fx::from_ints(20, 10)))]);
        world.step_ticks(60);
        let u = world.unit(id).unwrap();
        assert!(u.is_submerged || u.altitude > Fixed::ZERO);
        assert!(u.pos.x > start.x + Fixed::ONE);
        assert_eq!(world.trees()[0].hp, 100);
        assert_eq!(u.pending_sep_disp, Vec2Fx::ZERO);
    }
}

#[test]
fn f32_heavy_pair_resolves_one_tick_after_contact() {
    let mut world = arena();
    let left = spawn(&mut world, "core:heavy_tank", Vec2Fx::from_ints(10, 10));
    let right = spawn(&mut world, "core:heavy_tank", Vec2Fx::from_ints(11, 10));
    for (tick, expected) in [(1, 20.0), (2, 25.555), (10, 30.001), (30, 30.001)] {
        world.step_ticks(tick - world.tick().0);
        let a = world.unit(left).unwrap();
        let b = world.unit(right).unwrap();
        let distance = pixels(a.pos.distance(b.pos));
        eprintln!("F32 tick {tick} distance {distance:.5} px");
        assert!((distance - expected).abs() < 0.002);
        if tick == 1 {
            assert_eq!(b.pos - a.pos, Vec2Fx::UNIT_X);
            assert!(a.pending_sep_disp.x < Fixed::ZERO);
            assert!(b.pending_sep_disp.x > Fixed::ZERO);
        }
        if tick >= 10 {
            assert_eq!(a.pending_sep_disp, Vec2Fx::ZERO);
            assert_eq!(b.pending_sep_disp, Vec2Fx::ZERO);
        }
    }
}

fn center(x: i32, y: i32) -> Vec2Fx {
    TilePos::new(x, y).to_world_center(Fixed::ONE)
}

fn route(world: &SimWorld, id: UnitId) -> &[Vec2Fx] {
    if let UnitOrder::Move { waypoints, .. } = &world.unit(id).expect("live mover").order {
        waypoints
    } else {
        &[]
    }
}

#[test]
fn f33_grid_routes_and_live_ground_steering_on_both_masks() {
    for blocked in [false, true] {
        let mut map = MapData::flat_industrial(32, 32);
        if blocked {
            for x in 13..=16 {
                for y in 10..=20 {
                    assert!(map.set_tile(TilePos::new(x, y), TerrainKind::MegastructureCliff));
                }
            }
        }
        let mut world = with_registry(map, core());
        let start = center(4, 12);
        let goal = center(27, 17);
        let tank = spawn(&mut world, "core:tank", start);
        world.step(&[player(direct(vec![tank], goal))]);
        let case = if blocked {
            "PATH,center1,"
        } else {
            "PATH,flat1,"
        };
        let expected: Vec<_> = include_str!("../fixtures/classic_routes_60.csv")
            .lines()
            .find_map(|line| line.strip_prefix(case))
            .unwrap()
            .split(',')
            .skip(1)
            .map(|pair| {
                let (x, y) = pair.split_once(':').unwrap();
                center(x.parse().unwrap(), y.parse().unwrap())
            })
            .collect();
        // Grid queries retain every tile on both masks. Only a clear live
        // course can take the direct bearing instead of visiting those centers.
        let mut paths = PathingEngine::new(world.map());
        let grid = ClassicPathSolver::default().solve(
            paths.classic_cost_view(MoveDomain::Land, false),
            &ClassicPathRequest {
                start: TilePos::new(4, 12),
                goal: TilePos::new(27, 17),
                ..Default::default()
            },
        );
        assert!(grid.reached);
        assert_eq!(
            grid.world_waypoints(Fixed::ONE, goal).collect::<Vec<_>>(),
            expected
        );
        if blocked {
            // The steering prefix ends at the explicit queued destination.
            let (destination, points) = route(&world, tank).split_last().unwrap();
            assert_eq!(*destination, goal);
            assert_eq!(points, expected);
        } else {
            let points = route(&world, tank);
            assert_eq!(points.len(), 23);
            // The rounded slope is 223/1024, at the center of sector 279.
            let angle = 279.5 * std::f64::consts::TAU / 8192.0;
            for (index, point) in (2..=22).zip(points) {
                let step = |offset| pixels(offset) / f64::from(index);
                assert!((step(point.x - start.x) - 20. * angle.cos()).abs() < 0.00031);
                assert!((step(point.y - start.y) - 20. * angle.sin()).abs() < 0.00031);
            }
            assert_eq!(points[21..], [goal, goal]);
        }
        assert_eq!(world.unit_waypoint_chain(tank), [goal]);
        check_grid_motion(&mut world, tank, start, goal, blocked);
    }
}

fn check_grid_motion(
    world: &mut SimWorld,
    tank: UnitId,
    start: Vec2Fx,
    goal: Vec2Fx,
    blocked: bool,
) {
    let mut first_heading_change = None;
    let mut first_northward_step = None;
    for _ in 0..639 {
        world.step_tick();
        let u = world.unit(tank).expect("live mover");
        let tile = world.map().world_to_tile(u.pos);
        assert_eq!(
            world.map().tile_at(tile),
            Some(TerrainKind::IndustrialFloor)
        );
        if world.tick().0 == 20 {
            assert_eq!(tile, TilePos::new(5, 12));
            if blocked {
                // At motion update 19 the grid search has completed. Sampling
                // the center of sector zero causes drift before hull rotation.
                assert!((pixels(u.pos.x - start.x) - 13.584_999).abs() < 0.001);
                assert!((pixels(u.pos.y - start.y) - 0.005_234).abs() < 0.001);
                assert_eq!(u.heading.to_raw(), 0);
            } else {
                assert!(u.pos.y > start.y);
                assert!(u.heading.to_raw() > 0);
            }
        }
        if u.heading.to_raw() != 0 {
            first_heading_change.get_or_insert(world.tick().0);
        }
        if u.pos.y < start.y {
            first_northward_step.get_or_insert((world.tick().0, tile.x));
        }
        if blocked && world.tick().0 == 91 {
            assert!((pixels(u.pos.y - start.y) + 0.160_431).abs() < 0.002);
            assert_eq!(tile.x, 9);
            let angle_step = 360. / 65536.;
            let degrees = f64::from(u.heading.to_raw().cast_signed()) * angle_step;
            assert!((degrees + 3.805_953).abs() < 2. * angle_step);
        }
        if u.order == UnitOrder::Idle {
            break;
        }
    }
    let unit = world.unit(tank).expect("live mover");
    if blocked {
        assert_eq!(first_heading_change, Some(29));
        assert_eq!(first_northward_step, Some((88, 8)));
    } else {
        assert_eq!(first_heading_change, Some(2));
    }
    assert_eq!(unit.order, UnitOrder::Idle);
    assert!(unit.pos.distance(goal) <= Fixed::HALF);
}

#[test]
fn f33_replans_when_a_building_blocks_a_live_route() {
    let mut world = arena();
    let tank = spawn(&mut world, "core:tank", center(5, 15));
    let goal = center(30, 15);
    world.step(&[player(direct(vec![tank], goal))]);
    world.step_ticks(60);
    let lane = route(&world, tank)
        .iter()
        .find(|p| world.map().world_to_tile(**p) == TilePos::new(14, 15))
        .unwrap();
    assert_eq!(lane.x, center(14, 15).x);
    assert!((pixels(lane.y - center(14, 15).y) - 0.069).abs() < 0.001);
    let ty = core().unit_by_code_name("core:turret_t1").unwrap().id;
    for y in [12, 14, 16] {
        let pos = world.structure_position(ty, TilePos::new(14, y));
        world.spawn_unit(TeamId(0), ty, pos).unwrap();
    }
    let mut crossed = false;
    for _ in 0..720 {
        world.step_tick();
        let unit = world.unit(tank).unwrap();
        let tile = world.map().world_to_tile(unit.pos);
        assert!(!world.pathing().is_building_blocked(tile));
        if (14..=15).contains(&tile.x) {
            assert!(!(12..=17).contains(&tile.y));
            crossed = true;
        }
        if unit.order == UnitOrder::Idle {
            break;
        }
    }
    let u = world.unit(tank).unwrap();
    eprintln!(
        "F33 building detour arrival tick {}, position {:?}",
        world.tick().0,
        u.pos
    );
    assert!(crossed);
    assert_eq!(u.order, UnitOrder::Idle);
    assert!(u.pos.distance(goal) < Fixed::HALF);
}

#[test]
fn f33_segment_cap_preserves_the_exact_destination_and_shift_queue() {
    let mut world = with_registry(MapData::flat_industrial(160, 24), core());
    let tank = spawn(&mut world, "core:tank", center(5, 12));
    let goal = Vec2Fx::new(Fixed::from_ratio(575, 4), Fixed::from_ratio(27, 2));
    let tail = center(152, 14);
    world.step(&[
        player(direct(vec![tank], goal)),
        player(PlayerCommand::Move {
            order_id: OrderId(2),
            units: vec![tank],
            destination: tail,
            policy: RoutePolicy::Direct,
            queued: true,
        }),
    ]);
    assert_eq!(route(&world, tank).len(), 120);
    assert_eq!(route(&world, tank).last(), Some(&goal));
    assert_eq!(world.unit_waypoint_chain(tank), [goal, tail]);
    let mut passed = false;
    for _ in 0..3100 {
        world.step_tick();
        let unit = world.unit(tank).unwrap();
        if unit.order == UnitOrder::Idle {
            break;
        }
        assert!(route(&world, tank).len() <= 120);
        if unit.active_order_id == Some(OrderId(2)) && !passed {
            assert!(unit.pos.distance(goal) < Fixed::HALF);
            passed = true;
        }
    }
    assert!(passed);
    let u = world.unit(tank).unwrap();
    assert_eq!(u.order, UnitOrder::Idle);
    assert!(u.pos.distance(tail) < Fixed::HALF);
}

#[test]
fn f33_squad_members_follow_distinct_routes_to_their_formation_slots() {
    let mut world = arena();
    let a = spawn(&mut world, "core:tank", center(5, 9));
    let b = spawn(&mut world, "core:tank", center(5, 13));
    let target = center(29, 16);
    world.step(&[player(direct(vec![a, b], target))]);
    let [first, second] = [a, b].map(|id| world.unit_waypoint_chain(id)[0]);
    assert_ne!(first, second);
    // Under leader-relative formations (`M22`), `b` is closer to the destination so it leads
    // directly with zero offset while follower `a` plans a grid route to its offset slot.
    assert_eq!(second, target);
    assert_eq!(route(&world, a)[0], center(6, 9));
    assert_eq!(route(&world, a).last(), Some(&target));
    assert_eq!(route(&world, b).last(), Some(&target));
    world.step_ticks(650);
    for (id, goal) in [(a, first), (b, second)] {
        let u = world.unit(id).unwrap();
        assert_eq!(u.order, UnitOrder::Idle);
        assert!(u.pos.distance(goal) < Fixed::ONE);
    }
}

fn dive(id: UnitId) -> SimCommand {
    player(PlayerCommand::SetSubmerged {
        units: vec![id],
        submerged: true,
    })
}

#[test]
fn f57_amphibious_units_hit_trees_only_at_the_surface() {
    for submerged in [false, true] {
        let mut world = with_registry(MapData::new(32, 32, TerrainKind::DeepWater), core());
        let pos = Vec2Fx::from_ints(12, 15);
        let id = spawn(&mut world, "core:nautilus", pos);
        if submerged {
            world.step(&[dive(id)]);
            world.step_ticks(200);
        }
        assert_eq!(world.unit(id).unwrap().is_submerged, submerged);
        world.spawn_destructible_tree(pos + Vec2Fx::UNIT_X, 2, None);
        world.step_tick();
        assert_eq!(world.trees()[0].hp == 100, submerged);
    }
}

#[test]
fn f57_contact_is_strict_and_adjacent_buckets_are_checked_in_order() {
    let mut world = arena();
    let pos = Vec2Fx::from_ints(10, 10);
    let tank = spawn(&mut world, "core:tank", pos);
    let reach = world.unit(tank).unwrap().radius + Fixed::from_ratio(3, 20);
    let touching = pos - Vec2Fx::new(reach, Fixed::ZERO);
    world.spawn_destructible_tree(touching, 1, None);
    world.step_tick();
    assert_eq!(world.trees()[0].hp, 100);
    assert_eq!(world.unit(tank).unwrap().pending_sep_disp, Vec2Fx::ZERO);
    let overlap = touching + Vec2Fx::new(Fixed::from_ratio(1, 40), Fixed::ZERO);
    world.spawn_destructible_tree(overlap, 1, None);
    world.spawn_destructible_tree(overlap, 1, None);
    assert_eq!(world.tree_indices_in_tile(9, 10), [0, 1, 2]);
    world.step_tick();
    assert_eq!(world.trees()[0].hp, 100);
    assert_eq!(world.trees()[1].hp, 94);
    assert_eq!(world.trees()[2].hp, 94);
    let push = world.unit(tank).unwrap().pending_sep_disp;
    assert!((pixels(push.x) - 0.5).abs() < 0.002);
    world.step_tick();
    assert_eq!(world.unit(tank).unwrap().pos, pos + push);
}

#[test]
fn f32_moving_pair_uses_the_same_buffer_as_idle_units() {
    let mut world = arena();
    let a = spawn(&mut world, "core:heavy_tank", center(10, 10));
    let b = spawn(&mut world, "core:heavy_tank", center(10, 11));
    world.step(&[
        player(direct(vec![a], center(32, 10))),
        player(direct(vec![b], center(32, 11))),
    ]);
    let first = world.unit(a).unwrap();
    // The route is planned on tick one, before the first throttle step.
    assert_eq!(first.vel, Vec2Fx::ZERO);
    assert_eq!(first.pos, center(10, 10));
    let pending = first.pending_sep_disp;
    assert!(pending.y < Fixed::ZERO);
    world.step_tick();
    let second = world.unit(a).unwrap();
    assert!((pixels(second.pos.x - second.prev_pos.x - pending.x) - 0.04).abs() < 0.00031);
    assert!((second.vel.x.to_f64() - 0.12).abs() < 0.0001);
    assert_eq!(second.pos.y - second.prev_pos.y, pending.y);
    assert!((pixels(world.unit(b).unwrap().pos.y - second.pos.y) - 25.555).abs() < 0.002);
}

fn renamed(name: &str) -> Arc<BakedRegistry> {
    let mut registry = core();
    let proto = Arc::make_mut(&mut registry)
        .units
        .iter_mut()
        .find(|u| u.code_name == name)
        .expect("unit prototype to rename");
    proto.code_name = "custom:runner".into();
    registry
}

#[test]
fn stage_e_renamed_units_keep_their_vertical_controllers() {
    for (name, crossing) in [
        ("core:nautilus", 142),
        ("core:amphibious_jet", 70),
        ("core:attack_submarine", 26),
    ] {
        let mut world = with_registry(MapData::new(32, 32, TerrainKind::DeepWater), renamed(name));
        let id = spawn(&mut world, "custom:runner", center(12, 12));
        if name == "core:amphibious_jet" {
            world.step_ticks(300);
        }
        world.step(&[dive(id)]);
        world.step_ticks(crossing - 2);
        assert!(!world.unit(id).unwrap().is_submerged, "{name}");
        world.step_tick();
        assert!(world.unit(id).unwrap().is_submerged, "{name}");
    }
}

#[test]
fn stage_e_renamed_air_transport_stays_landed_then_lifts_off() {
    let mut world = with_registry(MapData::flat_industrial(32, 32), renamed("core:dropship"));
    let start = center(10, 10);
    let id = spawn(&mut world, "custom:runner", start);
    assert_eq!(world.unit(id).unwrap().altitude, Fixed::ZERO);
    world.step_ticks(100);
    let landed = world.unit(id).unwrap();
    assert!(landed.altitude > Fixed::ZERO && landed.altitude < Fixed::HALF);
    world.step(&[player(direct(vec![id], center(25, 10)))]);
    assert_eq!(world.unit(id).unwrap().pos, start);
    world.step_ticks(60);
    assert!(world.unit(id).unwrap().pos.x > start.x);
}

#[test]
fn stage_e_afterburner_respects_slower_authored_turn_rate() {
    for (custom, expected) in [(false, 273), (true, 91)] {
        let mut registry = core();
        let boost = Arc::make_mut(&mut registry)
            .abilities
            .iter_mut()
            .find(|a| a.effect.as_deref() == Some("afterburner"))
            .unwrap();
        if custom {
            boost.boost_turn_rate_deg_per_tick = Some(0.5);
        }
        let ability = boost.id;
        let mut world = with_registry(MapData::flat_industrial(32, 32), registry);
        let id = spawn(&mut world, "core:aa_beam_gunship", center(10, 10));
        world.step(&[
            player(PlayerCommand::UseAbility {
                units: vec![id],
                ability,
                target_point: None,
                target_unit: None,
            }),
            player(direct(vec![id], center(10, 26))),
        ]);
        let u = world.unit(id).unwrap();
        assert!(u.afterburner_ticks > 0);
        assert_eq!(u.turn_rate_per_tick, expected);
        assert_eq!(u.heading.to_raw(), 0);
        world.step_tick();
        assert_eq!(world.unit(id).unwrap().heading.to_raw(), 18);
        world.step_ticks(14);
        let heading = world.unit(id).unwrap().heading;
        world.step_tick();
        let delta = heading.shortest_delta(world.unit(id).unwrap().heading);
        assert!(delta.unsigned_abs().abs_diff(expected) <= 1);
    }
}

#[test]
fn f33_a_sealed_route_keeps_its_destination_until_the_wall_reopens() {
    let mut world = with_registry(MapData::flat_industrial(32, 16), core());
    let ty = core().unit_by_code_name("core:turret_t1").unwrap().id;
    let wall: Vec<_> = (0..16)
        .step_by(2)
        .map(|y| {
            let pos = world.structure_position(ty, TilePos::new(14, y));
            world.spawn_unit(TeamId(0), ty, pos).unwrap()
        })
        .collect();
    let tank = spawn(&mut world, "core:tank", center(6, 8));
    let goal = center(23, 8);
    world.step(&[player(direct(vec![tank], goal))]);
    assert!(world.pathing().is_building_blocked(TilePos::new(14, 8)));
    assert_eq!(world.unit_waypoint_chain(tank), [goal]);
    world.step_ticks(40);
    world.step(&[SimCommand::SandboxDestroyUnit { unit: wall[4] }]);
    world.step_ticks(480);
    let unit = world.unit(tank).unwrap();
    assert_eq!(unit.order, UnitOrder::Idle);
    assert!(unit.pos.distance(goal) <= Fixed::HALF);
}

#[test]
fn f14_f36_straight_travel_and_patrol_braking() {
    for (name, patrol, endpoint) in [
        ("tank", false, 795.97534),
        ("heavy_tank", false, 796.7919),
        ("heavy_tank", true, 273.60037),
    ] {
        let mut w = arena();
        let start = if patrol {
            Vec2Fx::from_ints(5, 10)
        } else {
            Vec2Fx::from_ints(10, 30)
        };
        let id = spawn(&mut w, name, start);
        let command = if patrol {
            PlayerCommand::Patrol {
                units: vec![id],
                destination: Vec2Fx::from_ints(15, 10),
                queued: false,
            }
        } else {
            direct(vec![id], Vec2Fx::from_ints(40, 30))
        };
        w.step(&[player(command)]);
        w.step_ticks(59);
        if name == "tank" {
            assert!((pixels(w.unit(id).unwrap().pos.x) - 257.585).abs() < 0.02);
        }
        w.step_ticks(60);
        if patrol {
            assert!((pixels(w.unit(id).unwrap().pos.x) - 187.60031).abs() < 0.02);
        }
        w.step_ticks(1080);
        let u = w.unit(id).unwrap();
        let x = pixels(u.pos.x);
        assert_eq!(u.vel, Vec2Fx::ZERO);
        assert!((x - endpoint).abs() < 0.04);
    }
}

#[test]
fn f28_nautilus_accelerates_into_a_quarter_turn() {
    for (terrain, expected) in [
        (TerrainKind::IndustrialFloor, 29.1),
        (TerrainKind::DeepWater, 41.2),
    ] {
        let mut w = with_registry(MapData::new(80, 80, terrain), core());
        let id = spawn(&mut w, "nautilus", Vec2Fx::from_ints(20, 30));
        w.step(&[player(direct(vec![id], Vec2Fx::from_ints(20, 55)))]);
        w.step_ticks(59);
        let u = w.unit(id).unwrap();
        let heading = f64::from(u.heading.to_raw()) * 360.0 / 65536.0;
        assert!((heading - expected).abs() < 0.02);
        assert_eq!(u.pos, Vec2Fx::from_ints(20, 30));
    }
}

#[test]
fn f41_boosted_gunship_brakes_at_the_move_destination() {
    let mut w = arena();
    let id = spawn(&mut w, "aa_beam_gunship", Vec2Fx::from_ints(20, 30));
    let ability = core().ability_by_code_name("afterburner_boost").unwrap().id;
    w.step(&[player(PlayerCommand::UseAbility {
        units: vec![id],
        ability,
        target_point: None,
        target_unit: None,
    })]);
    w.step_tick();
    w.step(&[player(direct(vec![id], Vec2Fx::from_ints(20, 60)))]);
    for (tick, expected) in [(60, 717.7968), (260, 1177.7985), (301, 1202.6012)] {
        w.step_ticks(tick - w.tick().0);
        let u = w.unit(id).unwrap();
        let y = pixels(u.pos.y);
        assert!(
            (y - expected).abs() < 0.04,
            "tick {tick}: y={y} expected={expected} order={:?} vel={:?}",
            u.order,
            u.vel
        );
        assert!(u.afterburner_ticks > 0);
    }
    w.step_tick();
    assert_eq!(w.unit(id).unwrap().afterburner_ticks, 0);
}

#[test]
fn f46_sliding_engineer_approaches_and_builds() {
    let mut w = arena();
    let id = spawn(&mut w, "combat_engineer", Vec2Fx::from_ints(8, 30));
    let ty = core().unit_by_code_name("turret_t2").unwrap().id;
    w.step(&[player(PlayerCommand::BuildStructure {
        builders: vec![id],
        structure_type: ty,
        tile: TilePos::new(22, 29),
        queued: false,
    })]);
    let mut started = None;
    let mut finished = None;
    for t in 2..=1510 {
        w.step_tick();
        if t == 60 || t == 219 {
            let x = pixels(w.unit(id).unwrap().pos.x);
            eprintln!("F46 tick {t} x {x:.5}");
            assert!((x - if t == 60 { 207.6748 } else { 366.562 }).abs() < 0.01);
        }
        if let Some(site) = w.units().dense_slice().iter().find(|u| u.unit_type == ty) {
            started.get_or_insert(t);
            if !site.under_construction {
                finished = Some(t);
                break;
            }
        }
    }
    assert_eq!((started, finished), (Some(219), Some(1500)));
}

#[test]
fn f14_tank_stops_inside_the_last_fog_cell() {
    let mut w = arena();
    let id = spawn(&mut w, "tank", center(20, 40));
    w.step(&[player(direct(
        vec![id],
        Vec2Fx::new(Fixed::from_int(45), center(20, 40).y),
    ))]);
    w.step_ticks(899);
    let x = pixels(w.unit(id).unwrap().pos.x);
    eprintln!("F50 stopped at x {x:.5}");
    assert!((x - 895.972).abs() < 0.04);
}

#[test]
fn mobile_boarding_requires_a_close_approach_and_preserves_unload_order() {
    for carrier in ["dropship", "landing_craft"] {
        let mut w = arena();
        let tr = spawn(&mut w, carrier, Vec2Fx::from_ints(20, 30));
        let tank = spawn(&mut w, "tank", Vec2Fx::from_ints(21, 30));
        let builder = spawn(&mut w, "builder", Vec2Fx::from_ints(19, 30));
        let load = |id| {
            player(PlayerCommand::LoadTransport {
                transport: tr,
                passengers: vec![id],
            })
        };
        w.step(&[load(tank)]);
        assert_eq!(w.unit(tr).expect("live unit").passengers, [tank]);
        w.step_ticks(120);
        let distance = || {
            pixels(
                w.unit(tr)
                    .expect("live unit")
                    .pos
                    .distance(w.unit(builder).expect("live unit").pos),
            )
        };
        let expected = if carrier == "dropship" { 30.0 } else { 25.0 };
        assert!(
            (distance() - expected).abs() < 0.02,
            "{carrier} idle separation {}",
            distance()
        );
        w.step(&[load(builder)]);
        assert!(!w.unit(builder).expect("live unit").is_embarked());
        for _ in 123..=242 {
            w.step_tick();
            if w.unit(builder).expect("live unit").is_embarked() {
                break;
            }
        }
        assert_eq!(w.unit(tr).expect("live unit").passengers, [tank, builder]);
        let destination = w.unit(tr).expect("live unit").pos;
        w.step(&[player(PlayerCommand::UnloadTransport {
            transport: tr,
            destination,
        })]);
        w.step_ticks(28);
        assert_eq!(w.unit(tr).expect("live unit").passengers, [tank, builder]);
        w.step_tick();
        assert_eq!(w.unit(tr).expect("live unit").passengers, [tank]);
        w.step_ticks(29);
        assert_eq!(w.unit(tr).expect("live unit").passengers, [tank]);
        w.step_tick();
        assert_eq!(w.unit(tr).expect("live unit").passengers, [] as [UnitId; 0]);
    }
}

#[test]
fn mobile_boarding_range_is_strict() {
    for carrier in ["dropship", "landing_craft"] {
        for (offset, aboard) in [(20, true), (21, false), (22, false)] {
            let mut w = arena();
            let pos = Vec2Fx::from_ints(20, 30);
            let tr = spawn(&mut w, carrier, pos);
            let tank = spawn(
                &mut w,
                "tank",
                pos + Vec2Fx::new(Fixed::from_ratio(offset, 20), Fixed::ZERO),
            );
            w.step(&[player(PlayerCommand::LoadTransport {
                transport: tr,
                passengers: vec![tank],
            })]);
            assert_eq!(
                w.unit(tank).expect("live unit").is_embarked(),
                aboard,
                "{carrier} at {offset} px"
            );
        }
    }
}

#[test]
fn factory_exit_tracks_clear_and_crowded_lanes() {
    for blocked in [false, true] {
        let mut w = arena();
        let factory = spawn(
            &mut w,
            "land_factory_t1",
            Vec2Fx::new(Fixed::from_ratio(390, 20), Fixed::from_int(30)),
        );
        if blocked {
            spawn(
                &mut w,
                "heavy_tank",
                Vec2Fx::new(Fixed::from_ratio(390, 20), Fixed::from_ratio(670, 20)),
            );
        }
        let unit_type = w
            .registry()
            .unit_by_code_name("tank")
            .expect("live unit")
            .id;
        w.step(&[player(PlayerCommand::QueueProduction {
            factory,
            unit_type,
            count: 1,
        })]);
        w.step_ticks(499);
        let completed = w.step(&[]).production_completed;
        assert_eq!(completed.len(), 1);
        let id = completed[0].unit;
        let fresh = w.unit(id).expect("completed tank");
        assert_eq!(
            fresh.prev_pos,
            Vec2Fx::new(Fixed::from_ratio(390, 20), Fixed::from_ratio(605, 20))
        );
        let check = |w: &SimWorld, x: f64, y: f64, tolerance: f64| {
            let pos = w.unit(id).expect("tank").pos;
            let (px, py) = (pixels(pos.x), pixels(pos.y));
            eprintln!("F54 blocked={blocked} tick={:?} ({px},{py})", w.tick());
            assert!(
                (px - x).abs() < tolerance && (py - y).abs() < tolerance,
                "blocked={blocked} tick={:?} at ({px},{py}), expected ({x},{y})",
                w.tick()
            );
        };
        check(&w, 389.99966, 605.077, 0.00032);
        w.step_ticks(39);
        if blocked {
            check(&w, 389.66864, 632.2779, 0.02);
        } else {
            check(&w, 389.56198, 641.3522, 0.02);
        }
        w.step_ticks(60);
        if blocked {
            // Check the immediate route. In nine timed runs, seven settled by
            // tick 720. Two still waited at the tick 540 point through 660
            // and only reached (389.86783, 633.4142) at 720.
            check(&w, 410.3756, 669.52496, 0.05);
        } else {
            check(&w, 389.0147, 685.8437, 0.02);
        }
        for _ in 0..2 {
            w.step_ticks(60);
            assert!(matches!(w.unit(id).expect("tank").order, UnitOrder::Idle));
            if blocked {
                check(&w, 393.83908, 691.4778, 0.02);
            } else {
                check(&w, 389.0147, 685.8437, 0.02);
            }
        }
    }
}

#[test]
fn reinforced_extractor_only_pays_passive_income_while_being_reclaimed() {
    let mut w = arena();
    let point = Vec2Fx::from_ints(20, 30);
    let id = spawn(&mut w, "extractor_reinforced", point);
    let builder = spawn(&mut w, "builder", Vec2Fx::from_ints(18, 30));
    let initial = w.player_credits(PlayerId(0));
    w.step(&[player(PlayerCommand::Reclaim {
        builders: vec![builder],
        point,
    })]);
    w.step_ticks(39);
    let extractor = w.unit(id).expect("partially reclaimed");
    assert!(extractor.hp < extractor.max_hp);
    assert_eq!(w.player_credits(PlayerId(0)) - initial, 20);
}

#[test]
fn move_rally_uses_two_radii_before_continuing_to_the_offset_destination() {
    let mut w = arena();
    let origin = Vec2Fx::new(Fixed::from_ratio(390, 20), Fixed::from_int(30));
    let factory = spawn(&mut w, "land_factory_t1", origin);
    let unit_type = w.registry().unit_by_code_name("tank").expect("tank").id;
    let destination = Vec2Fx::from_ints(35, 35);
    w.step(&[
        player(PlayerCommand::SetRally {
            factory,
            destination,
        }),
        player(PlayerCommand::QueueProduction {
            factory,
            unit_type,
            count: 1,
        }),
    ]);
    w.step_ticks(499);
    let id = w.step(&[]).production_completed[0].unit;
    let tank = w.unit(id).expect("completed tank");
    let UnitOrder::Move { waypoints, .. } = &tank.order else {
        panic!("missing exit move")
    };
    let exit = *waypoints.last().expect("exit destination");
    assert!((pixels(exit.y) - 660.0).abs() < 0.01);
    assert!((pixels(exit.x) - 389.977).abs() < 0.01);
    let [UnitOrder::Move { waypoints, .. }] = tank.order_queue.as_slice() else {
        panic!("missing rally move")
    };
    assert_eq!(
        waypoints,
        &[destination + Vec2Fx::new(Fixed::from_ratio(1, 20), Fixed::ZERO)]
    );
    w.step_ticks(480);
    let tank = w.unit(id).expect("tank at rally");
    assert!(tank.pos.distance(destination) < Fixed::ONE);
}

type CourseSample = (u64, i16, i16, &'static str, [(u64, f64, f64, f64); 4]);
const COURSE_SAMPLES: [CourseSample; 6] = [
    (
        19697,
        27,
        25,
        "heavy_tank",
        [
            (1, 0.0, 0.0, 0.0),
            (30, 0.027_282_715, 0.029_266_357, 47.000_008),
            (120, 0.204_040_53, 64.549_255, 90.895_17),
            (240, -0.060_424_805, 160.547_67, 90.0),
        ],
    ),
    (
        19697,
        27,
        25,
        "tank",
        [
            (1, 0.0, 0.0, 0.0),
            (30, 1.108_642_6, 4.026_031_5, 85.799_98),
            (120, -0.023_498_535, 102.461_55, 90.055_954),
            (240, -0.089_294_43, 234.458_62, 90.0),
        ],
    ),
    (
        7331,
        62,
        32,
        "heavy_tank",
        [
            (1, 0.0, 0.0, 0.0),
            (30, 0.027_221_68, 0.029_235_84, 47.000_008),
            (120, 0.203_979_49, 64.549_38, 90.895_17),
            (240, -0.061_523_438, 160.547_79, 90.0),
        ],
    ),
    (
        7331,
        62,
        32,
        "tank",
        [
            (1, 0.0, 0.0, 0.0),
            (30, 1.108_764_6, 4.026_001, 85.799_98),
            (120, -0.022_094_727, 102.461_61, 90.055_954),
            (240, -0.088_256_836, 234.458_68, 90.0),
        ],
    ),
    (
        77,
        40,
        20,
        "heavy_tank",
        [
            (1, 0.0, 0.0, 0.0),
            (30, 0.027_282_715, 0.029_266_357, 47.000_008),
            (120, 0.204_040_53, 64.5488, 90.895_17),
            (240, -0.060_424_805, 160.547_18, 90.0),
        ],
    ),
    (
        77,
        40,
        20,
        "tank",
        [
            (1, 0.0, 0.0, 0.0),
            (30, 1.108_642_6, 4.026_031_5, 85.799_98),
            (120, -0.023_498_535, 102.462_65, 90.055_954),
            (240, -0.089_294_43, 234.459_96, 90.0),
        ],
    ),
];

// On a flat 180×180 map the first 240 updates are identical for all six
// distances at a given start. Samples use pixel offsets and degrees.
#[test]
fn direct_courses_across_the_node_limit() {
    for (seed, x, y, name, samples) in COURSE_SAMPLES {
        for distance in [800, 2380, 2399, 2400, 2401, 2420] {
            let mut config = MatchConfig::default_skirmish(seed, "level");
            config.set_fog_mode(rw_types::FogMode::None);
            let mut world =
                SimWorld::with_world(MapData::flat_industrial(180, 180), core(), seed, 2, config);
            let start = Vec2Fx::from_ints(x, y);
            let end = start + Vec2Fx::new(Fixed::ZERO, Fixed::from_ratio(distance, 20));
            let id = spawn(&mut world, name, start);
            world.step(&[player(direct(vec![id], end))]);
            for (tick, dx, dy, angle) in samples {
                world.step_ticks(tick - world.tick().0);
                let u = world.unit(id).expect("live mover");
                let delta = u.pos - start;
                let heading = f64::from(u.heading.to_raw()) * 360. / 65536.;
                let error = (pixels(delta.x) - dx).hypot(pixels(delta.y) - dy);
                assert!(
                    error < 0.005,
                    "{name} {distance} px tick {tick} error {error} px"
                );
                if tick == 1 {
                    assert_eq!(u.heading.to_raw(), 0, "{name} {distance} px");
                }
                assert!(
                    (heading - angle).abs() < 0.061,
                    "{name} {distance} px tick {tick} heading {heading}"
                );
                assert!(route(&world, id).len() <= 120);
                assert_eq!(route(&world, id).last(), Some(&end));
            }
            assert_arrival(&mut world, id, end);
        }
    }
}

fn assert_arrival(world: &mut SimWorld, id: UnitId, end: Vec2Fx) {
    for _ in 0..4000 {
        if world.unit(id).expect("live mover").order == UnitOrder::Idle {
            break;
        }
        assert!(route(world, id).len() <= 120);
        world.step_tick();
    }
    let u = world.unit(id).expect("live mover");
    assert_eq!(u.order, UnitOrder::Idle);
    assert!(u.pos.distance(end) < Fixed::HALF);
}

type BearingSample = (&'static str, i16, i16, (f64, f64, f64), (u64, f64, f64));
const BEARING_SAMPLES: [BearingSample; 14] = [
    (
        "tank",
        108,
        81,
        (12.165_649, 5.244_568, 42.5),
        (2459, 2_155.371, 1_616.525_5),
    ),
    (
        "tank",
        -108,
        81,
        (0.0, 0.0, 46.299_995),
        (2491, -2_155.907_7, 1_616.928_2),
    ),
    (
        "tank",
        -108,
        -81,
        (0.0, 0.0, -46.299_995),
        (2491, -2_155.820_8, -1_616.910_5),
    ),
    (
        "tank",
        108,
        -81,
        (12.169_708, -5.234_863_3, -42.5),
        (2459, 2_155.311_3, -1_616.393_2),
    ),
    (
        "tank",
        0,
        -135,
        (0.0, 0.0, -46.299_995),
        (2478, 0.070_037_84, -2_694.831_5),
    ),
    (
        "tank",
        135,
        0,
        (13.585_022, 0.005_340_576, 0.0),
        (2458, 2_693.963_1, 0.077_575_68),
    ),
    (
        "tank",
        -135,
        0,
        (0.0, 0.0, -46.299_995),
        (2500, -2_694.836_7, -0.028_503_418),
    ),
    (
        "heavy_tank",
        108,
        81,
        (7.198_608_4, 2.186_218_3, 27.999_996),
        (3380, 2_155.463_4, 1_616.595),
    ),
    (
        "heavy_tank",
        -108,
        81,
        (-11.093_018, 2.964_843_8, -27.999_996),
        (3375, -2_155.303_2, 1_616.461_3),
    ),
    (
        "heavy_tank",
        -108,
        -81,
        (-11.090_82, -2.974_121, 27.999_996),
        (3375, -2_155.343_8, -1_616.547),
    ),
    (
        "heavy_tank",
        108,
        -81,
        (7.200_287, -2.179_931_6, -27.999_996),
        (3380, 2_155.503_4, -1_616.539_7),
    ),
    (
        "heavy_tank",
        0,
        -135,
        (0.0, 0.0, -27.999_996),
        (3408, 0.072_357_18, -2_694.493_4),
    ),
    (
        "heavy_tank",
        135,
        0,
        (7.600_006, 0.003_051_757_8, 0.0),
        (3379, 2_694.356_4, 0.072_906_494),
    ),
    (
        "heavy_tank",
        -135,
        0,
        (-11.600_342, -0.004_425_049, 0.0),
        (3373, -2_693.949_2, -0.044_708_252),
    ),
];

#[test]
fn reflected_and_rotated_long_courses() {
    // Independent 135-tile bearings at update 20 and at order completion.
    for (name, x, y, initial, arrival) in BEARING_SAMPLES {
        let mut world = with_registry(MapData::flat_industrial(180, 180), core());
        let start = Vec2Fx::from_ints(if x < 0 { 150 } else { 20 }, if y < 0 { 150 } else { 20 });
        let end = start + Vec2Fx::from_ints(x, y);
        let id = spawn(&mut world, name, start);
        world.step(&[player(direct(vec![id], end))]);
        assert_eq!(world.unit(id).expect("live mover").heading.to_raw(), 0);
        world.step_ticks(19);
        let unit = world.unit(id).expect("live mover");
        let (dx, dy, bearing) = initial;
        let delta = unit.pos - start;
        let heading = f64::from(unit.heading.to_raw()) * 360. / 65536.;
        let error = (pixels(delta.x) - dx).hypot(pixels(delta.y) - dy);
        let turn = (heading - bearing + 180.).rem_euclid(360.) - 180.;
        assert!(
            error < 0.005 && turn.abs() < 0.01,
            "{name} ({x}, {y}) {error} px {turn} deg"
        );
        // A 45-tile order along the same bearing must produce identical
        // motion until the two courses approach different terminal points.
        let mut short = with_registry(MapData::flat_industrial(180, 180), core());
        let other = spawn(&mut short, name, start);
        short.step(&[player(direct(
            vec![other],
            start + Vec2Fx::from_ints(x / 3, y / 3),
        ))]);
        for tick in [20, 30, 120, 240] {
            world.step_ticks(tick - world.tick().0);
            short.step_ticks(tick - short.tick().0);
            let a = world.unit(id).expect("long course");
            let b = short.unit(other).expect("short course");
            assert_eq!(
                (a.pos, a.heading, a.vel),
                (b.pos, b.heading, b.vel),
                "{name} ({x},{y}) tick {tick}"
            );
        }
        assert_arrival(&mut world, id, end);
        let (tick, dx, dy) = arrival;
        let delta = world.unit(id).expect("arrived").pos - start;
        // The order can finish one motion update apart at the final approach.
        assert!(world.tick().0.abs_diff(tick) <= 1);
        assert!((pixels(delta.x) - dx).hypot(pixels(delta.y) - dy) < 1.0);
    }
}

#[test]
fn long_course_replans_around_a_wall_beyond_the_first_segment() {
    let mut map = MapData::flat_industrial(180, 42);
    for y in 10..=30 {
        assert!(map.set_tile(TilePos::new(139, y), TerrainKind::DeepWater));
    }
    let mut world = with_registry(map, core());
    let mover = spawn(&mut world, "tank", center(7, 20));
    let end = center(164, 20);
    world.step(&[player(direct(vec![mover], end))]);
    // M21: truncated solver installs all 120 active prefix centers ahead of the persistent goal.
    assert_eq!(route(&world, mover).len(), 121);
    let mut crossed = false;
    for _ in 0..3800 {
        let u = world.unit(mover).expect("live mover");
        let tile = world.map().world_to_tile(u.pos);
        assert_ne!(world.map().tile_at(tile), Some(TerrainKind::DeepWater));
        if tile.x == 139 {
            crossed = true;
        }
        if u.order == UnitOrder::Idle {
            break;
        }
        assert!(route(&world, mover).len() <= 121);
        assert_eq!(world.unit_waypoint_chain(mover), [end]);
        world.step_tick();
    }
    assert!(crossed);
    let u = world.unit(mover).expect("live mover");
    assert_eq!(u.order, UnitOrder::Idle);
    assert!(u.pos.distance(end) < Fixed::HALF);
}

#[test]
fn long_course_with_a_crossing_mobile_blocker() {
    let mut world = with_registry(MapData::flat_industrial(170, 64), core());
    let mover = spawn(&mut world, "tank", center(5, 30));
    let blocker = spawn(&mut world, "tank", center(26, 10));
    let end = center(157, 30);
    let crossing = center(26, 54);
    world.step(&[
        player(direct(vec![mover], end)),
        player(direct(vec![blocker], crossing)),
    ]);
    let mut contact = false;
    for _ in 0..550 {
        let u = world.unit(mover).expect("live mover");
        contact |= u.pending_sep_disp != Vec2Fx::ZERO
            && world.unit(blocker).expect("live mover").vel != Vec2Fx::ZERO;
        assert_eq!(world.unit_waypoint_chain(mover), [end]);
        world.step_tick();
    }
    assert!(contact);
    assert_arrival(&mut world, mover, end);
    assert_arrival(&mut world, blocker, crossing);
}

#[test]
fn formation_offsets_survive_segment_refill() {
    let mut world = with_registry(MapData::flat_industrial(170, 48), core());
    // Place within the 200 px leader-relative formation grouping radius (`M22`).
    let ids = [12, 18].map(|y| spawn(&mut world, "tank", center(7, y)));
    let target = center(155, 20);
    world.step(&[player(direct(ids.to_vec(), target))]);
    let slots = ids.map(|id| world.unit_waypoint_chain(id)[0]);
    assert_ne!(slots[0], slots[1]);
    for _ in 0..2000 {
        for (id, slot) in ids.into_iter().zip(slots) {
            assert_eq!(world.unit_waypoint_chain(id), [slot]);
            assert!(route(&world, id).len() <= 121);
        }
        world.step_tick();
    }
    for id in ids {
        let unit = world.unit(id).expect("live mover");
        assert!(unit.pos.x > Fixed::from_int(90));
        assert!(unit.pos.x < target.x);
    }
    world.step_ticks(1300);
    for (id, slot) in ids.into_iter().zip(slots) {
        let unit = world.unit(id).expect("live mover");
        assert_eq!(unit.order, UnitOrder::Idle);
        assert!(unit.pos.distance(slot) < Fixed::ONE);
    }
}

#[test]
fn hover_height_and_live_controller_changes_follow_the_registry() {
    let mut world = arena();
    let id = spawn(&mut world, "support_hovertank", center(12, 12));
    let ty = world.unit(id).expect("hover unit").unit_type;
    let check = |world: &mut SimWorld, height: Fixed| {
        world.step_ticks(180);
        let altitude = world.unit(id).expect("hover unit").altitude;
        assert!((altitude - height).saturating_abs() <= Fixed::from_ratio(1, 20));
    };
    check(&mut world, Fixed::from_ratio(5, 20));
    let mut registry = (*core()).clone();
    let traits = &mut registry
        .units
        .iter_mut()
        .find(|u| u.id == ty)
        .expect("hover type")
        .traits;
    traits.target_height = Some(0.75);
    traits.display_height = Some(1.5);
    world.swap_registry(Arc::new(registry.clone()));
    check(&mut world, Fixed::from_ratio(15, 20));
    let physical = world.unit(id).expect("hover unit").altitude;
    let snapshot = world.snapshot();
    assert_eq!(snapshot.units[0].altitude, physical * Fixed::TWO);
    registry
        .units
        .iter_mut()
        .find(|u| u.id == ty)
        .expect("hover type")
        .traits
        .vertical_flight = Some(false);
    world.swap_registry(Arc::new(registry));
    world.step_ticks(180);
    assert!(world.unit(id).expect("hover unit").altitude < Fixed::from_ratio(1, 20));
    world.swap_registry(core());
    check(&mut world, Fixed::from_ratio(5, 20));
}

#[test]
fn contact_mass_alone_controls_tree_hits_and_hull_shares() {
    let sample = |hp, mass| {
        let mut registry = core();
        let proto = Arc::make_mut(&mut registry)
            .units
            .iter_mut()
            .find(|p| p.code_name == "core:heavy_tank")
            .unwrap();
        proto.max_hp = hp;
        proto.traits.contact_mass = mass;
        let mut w = with_registry(MapData::flat_industrial(64, 64), registry);
        let pos = Vec2Fx::from_ints(22, 22);
        spawn(&mut w, "heavy_tank", pos);
        w.spawn_destructible_tree(pos + Vec2Fx::new(Fixed::HALF, Fixed::ZERO), 0, None);
        let a = spawn(&mut w, "heavy_tank", Vec2Fx::from_ints(10, 10));
        let b = spawn(&mut w, "tank_destroyer", Vec2Fx::from_ints(11, 10));
        w.step_tick();
        (
            w.trees()[0].hp_bits,
            [a, b].map(|id| w.unit(id).unwrap().pending_sep_disp),
        )
    };
    for (mass, weight) in [
        (Some(7.), 7_000.),
        (Some(3.5), 3_500.),
        (Some(0.25), 250.),
        (Some(1.125), 1125.),
        (None, 3000.),
    ] {
        let (bits, push) = sample(600, mass);
        assert_eq!(sample(120, mass), (bits, push));
        assert_eq!(sample(8000, mass), (bits, push));
        let damage = weight / 3000.0_f32 * 100.0 * 0.06;
        assert_eq!(bits, (100.0 - damage).to_bits());
        let [left, right] = push.map(|v| pixels(v.x).abs());
        let expected = 3. + ((6.001 * 0.95 * 0.7) - 3.) * 0.7;
        let share = f64::from(weight) / (f64::from(weight) + 3000.);
        assert!((left - expected * (1. - share)).abs() < 0.0003);
        assert!((right - expected * share).abs() < 0.0003);
    }
}

#[test]
fn coincident_and_one_quantum_bearings_ignore_unrelated_creation() {
    let pair = |extra, offset| {
        let mut world = with_registry(MapData::flat_industrial(96, 96), core());
        if extra {
            spawn(&mut world, "tank", Vec2Fx::from_ints(81, 8));
        }
        let p = Vec2Fx::from_ints(11, 42);
        let a = spawn(&mut world, "tank", p);
        let b = spawn(&mut world, "tank", p + offset);
        world.step_tick();
        [a, b].map(|id| world.unit(id).unwrap().pending_sep_disp)
    };
    for offset in [
        Vec2Fx::ZERO,
        Vec2Fx::new(Fixed::EPSILON, Fixed::ZERO),
        Vec2Fx::new(-Fixed::EPSILON, Fixed::ZERO),
        Vec2Fx::new(Fixed::ZERO, Fixed::EPSILON),
    ] {
        let [a, b] = pair(false, offset);
        assert_eq!([a, b], pair(true, offset));
        assert_eq!(a, -b);
        if offset.y > Fixed::ZERO {
            assert!(a.y < Fixed::ZERO && a.x > Fixed::ZERO);
        } else {
            assert_eq!(a.x < Fixed::ZERO, offset.x >= Fixed::ZERO);
            assert!(
                (pixels(a.y) - pixels(a.x) * (std::f64::consts::PI / 8192.).tan()).abs() < 0.00031
            );
        }
    }
}

#[test]
fn idle_age_does_not_change_local_steering_or_arrival() {
    let trace = |delay, name: &str, goal| {
        let mut world = with_registry(MapData::flat_industrial(96, 96), core());
        let origin = Vec2Fx::from_ints(23, 47);
        let id = spawn(&mut world, name, origin);
        let control = spawn(&mut world, name, Vec2Fx::from_ints(80, 12));
        world.step_ticks(delay);
        world.step(&[player(direct(vec![id], goal))]);
        (1..=80)
            .map(|_| {
                let u = world.unit(id).unwrap();
                assert_eq!(u.altitude, world.unit(control).unwrap().altitude, "{name}");
                let sample = (
                    u.pos - origin,
                    u.heading,
                    u.vel,
                    // Compare against the hover cycle at the same age.
                    u.altitude - world.unit(control).unwrap().altitude,
                    u.pending_sep_disp,
                    matches!(u.order, UnitOrder::Idle),
                );
                world.step_tick();
                sample
            })
            .collect::<Vec<_>>()
    };
    for (name, goal) in [
        ("tank", Vec2Fx::from_ints(65, 79)),
        (
            "heavy_tank",
            Vec2Fx::new(Fixed::from_ratio(485, 20), Fixed::from_int(47)),
        ),
        ("aa_beam_gunship", Vec2Fx::from_ints(23, 79)),
        ("nautilus", Vec2Fx::from_ints(23, 79)),
    ] {
        let base = trace(0, name, goal);
        for delay in [1, 17, 60, 61] {
            let delayed = trace(delay, name, goal);
            assert_eq!(delayed[34], base[34], "{name} after 35 updates");
            assert_eq!(delayed, base, "{name} after {delay} idle updates");
        }
    }
}
