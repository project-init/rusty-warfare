//! End-to-end production and release through stock factory orders.
#![expect(
    clippy::expect_used,
    reason = "test setup requires the core registry and live factory handles"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld, UnitOrder};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerId, TeamId, TerrainKind,
    TilePos, UnitId, UnitTypeId, Vec2Fx,
};

const OWNER: PlayerId = PlayerId(0);
const TEAM: TeamId = TeamId(0);
const START: i32 = 200_000;

fn core() -> &'static Arc<BakedRegistry> {
    static CORE: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    CORE.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("core content")
                .registry,
        )
    })
}

fn kind(name: &str) -> UnitTypeId {
    core().unit_by_code_name(name).expect("core unit").id
}

fn queue(factory: UnitId, unit_type: UnitTypeId) -> SimCommand {
    SimCommand::Player {
        player: OWNER,
        command: PlayerCommand::QueueProduction {
            factory,
            unit_type,
            count: 1,
        },
    }
}

fn arena(sea: bool, registry: Arc<BakedRegistry>) -> SimWorld {
    let terrain = if sea {
        TerrainKind::DeepWater
    } else {
        TerrainKind::IndustrialFloor
    };
    let map = MapData::new(56, 56, terrain);
    let mut cfg = MatchConfig::default_skirmish(726, "production");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = START;
    SimWorld::with_world(map, registry, cfg.seed, 2, cfg)
}

// Close each face with one-cell obstacles. Leave the four corners
// passable so an illegal diagonal escape also fails the test.
fn enclose(w: &mut SimWorld, factory: UnitId, side: (i32, i32)) -> Vec<SimCommand> {
    let area = w.occupied_cells(w.unit(factory).expect("factory"));
    let mut breach = Vec::new();
    for y in area.min.y - 1..=area.max.y + 1 {
        for x in area.min.x - 1..=area.max.x + 1 {
            let dx = x - x.clamp(area.min.x, area.max.x);
            let dy = y - y.clamp(area.min.y, area.max.y);
            if dx.abs() + dy.abs() == 1 {
                let pos = w.map().tile_to_world_center(TilePos::new(x, y));
                w.spawn_unit(TEAM, kind("credits_crates"), pos)
                    .expect("wall");
                if (dx, dy) == side {
                    breach.push(SimCommand::SandboxDeleteAt {
                        pos,
                        radius: Fixed::ZERO,
                    });
                }
            }
        }
    }
    breach
}

fn check_egress(w: &mut SimWorld, product: UnitTypeId, factory: UnitId, gate: Option<(i32, i32)>) {
    let area = w.occupied_cells(w.unit(factory).expect("factory"));
    let side = gate.unwrap_or((0, 1));
    w.step_ticks(1000);
    let u = w
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.unit_type == product)
        .expect("launched product");
    let t = w.map().world_to_tile(u.pos);
    let direction = (
        t.x - t.x.clamp(area.min.x, area.max.x),
        t.y - t.y.clamp(area.min.y, area.max.y),
    );
    assert!(
        direction.0 * side.0 + direction.1 * side.1 > 0,
        "{product:?} at {t:?} exit {side:?} area {area:?} order {:?}",
        u.order
    );
}

fn check_blocked(w: &mut SimWorld, factory: UnitId, balance: u64) {
    for _ in 0..5 {
        let blocked = w.step(&[]);
        assert!(blocked.spawned.is_empty() && blocked.production_completed.is_empty());
        let paid = &w.unit(factory).expect("factory").production_queue;
        assert_eq!(paid.len(), 2);
        assert_eq!(paid[0].progress_ticks, paid[0].total_ticks);
        assert_eq!(paid[1].progress_ticks, 0);
        assert_eq!(w.player_credit_bits(OWNER), balance);
    }
}

fn launch(name: &str, ticks: u64, anchor: TilePos, gate: Option<(i32, i32)>) {
    let sea = name == "carrier";
    let producer = kind(if sea {
        "sea_factory_t2"
    } else {
        "experimental_factory"
    });
    let product = kind(name);
    let next = kind(if sea { "gunboat" } else { "fire_bee" });
    let mut w = arena(sea, Arc::clone(core()));
    let pos = w.structure_position(producer, anchor);
    let factory = w.spawn_unit(TEAM, producer, pos).expect("producer");
    if w.unit_profile(product).starter_unit_only {
        w.step(&[queue(factory, product)]);
        assert_eq!(w.unit(factory).expect("factory").production_queue.len(), 0);
        assert_eq!(w.player_credits(OWNER), START);
        w.set_game_mode_flags(None, None, Some(true));
    }
    let breach = gate.map(|side| enclose(&mut w, factory, side));
    let price = |id| core().unit(id).expect("product").cost_credits;
    let after_purchase = START - price(product) - price(next);
    let balance = f64::from(after_purchase).to_bits();
    w.step(&[queue(factory, product), queue(factory, next)]);
    let pending = &w.unit(factory).expect("factory").production_queue;
    assert_eq!(pending.len(), 2);
    assert_eq!(pending[0].paid_credits, price(product));
    assert_eq!(pending[1].paid_credits, price(next));
    assert_eq!(w.player_credit_bits(OWNER), balance);
    for (index, (id, duration)) in [(product, ticks), (next, if sea { 201 } else { 5001 })]
        .into_iter()
        .enumerate()
    {
        w.step_ticks(duration - if index == 0 { 2 } else { 1 });
        let pending = &w.unit(factory).expect("factory").production_queue;
        assert_eq!(pending.len(), 2 - index, "{name} before {duration}");
        assert_eq!(pending[0].unit_type, id);
        assert!(!w.units().dense_slice().iter().any(|u| u.unit_type == id));
        let events = if let (0, Some(open)) = (index, &breach) {
            check_blocked(&mut w, factory, balance);
            w.step(open)
        } else {
            w.step(&[])
        };
        assert_eq!(
            events.production_completed.len(),
            1,
            "{name} update {duration} at {anchor:?}"
        );
        let birth = &events.production_completed[0];
        assert_eq!((birth.producer, birth.unit_type), (factory, id));
        assert_eq!(events.spawned.len(), 1);
        assert_eq!(events.spawned[0].unit, birth.unit);
        assert_eq!(
            w.unit(factory).expect("factory").production_queue.len(),
            1 - index
        );
        if index == 0 {
            let offset = if sea {
                core().unit(id).expect("product").radius - Fixed::ONE
            } else {
                Fixed::from_ratio(1, 4)
            };
            assert_eq!(
                events.spawned[0].pos,
                pos + Vec2Fx::new(Fixed::ZERO, offset)
            );
            if let Some((x, y)) = gate {
                let order = &w.unit(birth.unit).expect("new unit").order;
                let UnitOrder::Move { waypoints, .. } = order else {
                    unreachable!()
                };
                let delta = waypoints[0] - pos;
                assert!(
                    delta.x.to_raw() * x + delta.y.to_raw() * y > 0,
                    "{name} {order:?} {gate:?}"
                );
            }
            assert_eq!(w.player_credit_bits(OWNER), balance);
            assert_eq!(
                w.unit(factory).expect("factory").production_queue[0].progress_ticks,
                0
            );
        } else {
            let cycles = i32::try_from(duration / 40).expect("income cycles");
            let income = cycles * w.unit_profile(product).income_per_sec;
            assert_eq!(
                w.player_credit_bits(OWNER),
                f64::from(after_purchase + income).to_bits()
            );
        }
    }
    check_egress(&mut w, product, factory, gate);
    assert_eq!(
        w.units()
            .dense_slice()
            .iter()
            .filter(|u| u.team == TEAM)
            .count(),
        3
    );
}

macro_rules! check_release {
    ($($product:ident => $ticks:literal),+ $(,)?) => {$(
        #[test]
        fn $product() {
            for anchor in [TilePos::new(30, 30), TilePos::new(12, 18)] {
                launch(stringify!($product), $ticks, anchor, None);
            }
            for side in [(1,0), (0,1), (-1,0), (0,-1)] {
                launch(stringify!($product), $ticks, TilePos::new(26, 21), Some(side));
            }
        }
    )+};
}

check_release!(
    experimental_tank => 5001,
    experimental_spider => 5001,
    nautilus => 3334,
    carrier => 3847,
    modular_spider => 5001,
    support_hovertank => 5001,
    shielded_hovertank => 5001,
    combat_engineer => 2000,
);

#[test]
fn original_rate_determines_factory_duration() {
    let mut work = 0.0_f32;
    let mut duration = 0;
    while work < 1.0 {
        work += 0.0003;
        duration += 1;
    }
    assert_eq!(
        core()
            .unit(kind("nautilus"))
            .unwrap()
            .traits
            .production_time_ticks,
        None
    );
    let world = arena(true, Arc::clone(core()));
    let rate = world.work_rules(kind("nautilus")).build_rate.unwrap();
    assert_eq!(rate.to_bits(), 0.0003_f32.to_bits());
    assert_eq!(duration, 3334);
    assert_eq!(rw_sim::specs::rate_ticks(rate, 100), duration);
}

#[test]
fn oversized_launch_cannot_skip_a_wall_on_the_closed_face() {
    let producer = kind("experimental_factory");
    let product = kind("experimental_tank");
    let mut reg = Arc::clone(core());
    for u in &mut Arc::make_mut(&mut reg).units {
        if u.id == product {
            u.radius = Fixed::from_int(10);
        }
    }
    let mut w = arena(false, reg);
    let p = w.structure_position(producer, TilePos::new(25, 25));
    let factory = w.spawn_unit(TEAM, producer, p).unwrap();
    let breach = enclose(&mut w, factory, (1, 0));
    w.step(&[queue(factory, product)]);
    w.step_ticks(5000);
    assert_eq!(w.unit(factory).unwrap().production_queue.len(), 1);
    let events = w.step(&breach);
    assert_eq!(events.spawned.len(), 1);
    let pos = events.spawned[0].pos;
    assert!(
        w.occupied_cells(w.unit(factory).unwrap())
            .contains(w.map().world_to_tile(pos))
    );
    check_egress(&mut w, product, factory, Some((1, 0)));
}

#[test]
fn cancel_a_completed_blocked_order_then_release_past_a_parked_mobile() {
    let mut w = arena(false, Arc::clone(core()));
    let producer = kind("experimental_factory");
    let product = kind("experimental_tank");
    let p = w.structure_position(producer, TilePos::new(25, 25));
    let factory = w.spawn_unit(TEAM, producer, p).unwrap();
    let breach = enclose(&mut w, factory, (0, 1));
    w.step(&[queue(factory, product), queue(factory, product)]);
    w.step_ticks(5000);
    let price = core().unit(product).unwrap().cost_credits;
    assert_eq!(w.player_credits(OWNER), START - 2 * price);
    w.step(&[SimCommand::Player {
        player: OWNER,
        command: PlayerCommand::CancelProduction {
            factory,
            slot_index: 0,
        },
    }]);
    assert_eq!(w.player_credits(OWNER), START - price);
    assert_eq!(w.unit(factory).unwrap().production_queue.len(), 1);
    w.step(&breach);
    w.spawn_unit(TEAM, kind("tank"), p + Vec2Fx::from_ints(0, 4))
        .unwrap();
    w.step_ticks(4998);
    assert_eq!(w.unit(factory).unwrap().production_queue.len(), 1);
    let events = w.step(&[]);
    assert_eq!(events.production_completed.len(), 1);
    assert_eq!(events.spawned.len(), 1);
    assert_eq!(w.unit(factory).unwrap().production_queue.len(), 0);
    assert_eq!(w.player_credits(OWNER), START - price);
}

#[test]
fn off_center_factories_at_map_edges_release_two_custom_hulls_together() {
    let producer = kind("experimental_factory");
    let product = kind("experimental_tank");
    for radius in [
        Fixed::EPSILON,
        Fixed::from_ratio(3, 2),
        Fixed::from_ratio(151, 100),
        Fixed::from_int(7),
    ] {
        let mut reg = Arc::clone(core());
        for u in &mut Arc::make_mut(&mut reg).units {
            if u.id == producer {
                u.code_name = "addon:assembly".into();
                u.traits.footprint_tiles = Some([9, 6]);
                u.traits.footprint_anchor = Some([1, 4]);
                u.traits.construction_padding = Some([0, 1, 0, 3]);
            } else if u.id == product {
                u.code_name = "addon:vehicle".into();
                u.radius = radius;
            }
        }
        for row in [4, 54] {
            let mut w = arena(false, Arc::clone(&reg));
            let factories = [1, 48].map(|col| {
                let p = w.structure_position(producer, TilePos::new(col, row));
                w.spawn_unit(TEAM, producer, p).unwrap()
            });
            w.step(&factories.map(|factory| queue(factory, product)));
            w.step_ticks(4999);
            let events = w.step(&[]);
            assert_eq!(events.production_completed.len(), 2);
            assert_eq!(events.spawned.len(), 2);
            for (birth, factory) in events.production_completed.iter().zip(factories) {
                assert_eq!(birth.producer, factory);
                assert_eq!(w.unit(birth.unit).unwrap().radius, radius);
                assert_eq!(w.unit(factory).unwrap().production_queue.len(), 0);
            }
            assert_eq!(
                w.player_credits(OWNER),
                START - 2 * core().unit(product).unwrap().cost_credits
            );
        }
    }
}

#[test]
fn all_stock_production_edges_release_on_open_terrain() {
    let catalog = arena(false, Arc::clone(core()));
    let mut edges = 0;
    for producer in &core().units {
        let profile = catalog.unit_profile(producer.id);
        for &child in &profile.can_produce {
            let product = core().unit(child).unwrap();
            let mut w = arena(
                producer.move_domain == rw_types::MoveDomain::Naval
                    || product.move_domain == rw_types::MoveDomain::Naval,
                Arc::clone(core()),
            );
            w.set_game_mode_flags(Some(true), None, None);
            let origin = w.structure_position(producer.id, TilePos::new(22, 25));
            let factory = w.spawn_unit(TEAM, producer.id, origin).unwrap();
            w.step(&[queue(factory, child)]);
            let pending = &w.unit(factory).unwrap().production_queue;
            assert_eq!(
                pending.len(),
                1,
                "{} -> {}",
                producer.code_name,
                product.code_name
            );
            let total = pending[0].total_ticks;
            let speed = u32::from(profile.production_speed_mult_pct);
            let duration = if pending[0].progress_bits.is_some() {
                if let Some(rate) = w.work_rules(child).build_rate {
                    let mut sum = 0.0_f32;
                    let mut ticks = 0;
                    let step = rate * (f32::from(profile.production_speed_mult_pct) / 100.0);
                    assert_eq!(pending[0].progress_bits, Some(step.to_bits()));
                    while sum < 1.0 {
                        sum += step;
                        ticks += 1;
                    }
                    ticks
                } else {
                    rw_sim::specs::accumulated_rate_ticks(total, speed)
                }
            } else {
                (total * 100).div_ceil(speed)
            };
            w.step_ticks(u64::from(duration - 2));
            assert_eq!(
                w.unit(factory).unwrap().production_queue.len(),
                1,
                "{} -> {}",
                producer.code_name,
                product.code_name
            );
            w.step_tick();
            assert!(
                w.unit(factory).unwrap().production_queue.is_empty(),
                "{} -> {}",
                producer.code_name,
                product.code_name
            );
            assert_eq!(
                w.units()
                    .dense_slice()
                    .iter()
                    .filter(|u| u.unit_type == child)
                    .count(),
                1
            );
            edges += 1;
        }
    }
    assert_eq!(edges, 141);
    eprintln!("Verified {edges} producer and product pairs");
}

fn order(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: OWNER,
        command,
    }
}

fn site(worker: UnitId, name: &str, tile: TilePos) -> SimCommand {
    order(PlayerCommand::BuildStructure {
        builders: vec![worker],
        structure_type: kind(name),
        tile,
        queued: false,
    })
}

fn complete(w: &mut SimWorld, factory: UnitId, product: &str) -> UnitId {
    w.set_game_mode_flags(Some(true), None, None);
    let pos = w.unit(factory).expect("factory").pos;
    let events = w.step(&[
        queue(factory, kind(product)),
        SimCommand::SandboxFinishQueueAt {
            pos,
            radius: Fixed::ONE,
        },
    ]);
    assert_eq!(events.production_completed.len(), 1);
    events.production_completed[0].unit
}

#[test]
fn launch_legs_precede_point_rallies_on_land_water_and_air() {
    for (producer, product, sea, length) in [
        ("mech_factory_t1", "basic_mech", false, 120),
        ("air_factory_t1", "helicopter", false, 60),
        ("land_factory_t1", "hovertank", false, 60),
        ("sea_factory_t2", "heavy_battleship", true, 90),
    ] {
        let mut w = arena(sea, Arc::clone(core()));
        let at = Vec2Fx::from_ints(20, 20);
        let dest = Vec2Fx::from_ints(6, 6);
        let factory = w.spawn_unit(TEAM, kind(producer), at).unwrap();
        w.step(&[order(PlayerCommand::SetRally {
            factory,
            destination: dest,
        })]);
        let id = complete(&mut w, factory, product);
        let unit = w.unit(id).unwrap();
        let UnitOrder::Move { waypoints, .. } = &unit.order else {
            panic!("missing launch for {product}")
        };
        assert!(
            (waypoints[0].y - at.y - Fixed::from_ratio(length, 20))
                .to_raw()
                .abs()
                < Fixed::from_ratio(1, 1000).to_raw(),
            "{product}"
        );
        assert!(
            matches!(unit.order_queue.as_slice(),[UnitOrder::Move{waypoints,..}] if waypoints[0]==dest+Vec2Fx::new(Fixed::from_ratio(1,20),Fixed::ZERO))
        );
        if product == "basic_mech" {
            assert!(unit.pos.y < at.y);
        }
        if product == "heavy_battleship" {
            assert_eq!(unit.prev_pos.y - at.y, Fixed::ONE);
            w.step_ticks(120);
            assert!(w.unit(id).unwrap().pos.y > at.y + Fixed::from_int(3));
        }
    }
}

#[test]
fn stale_entity_rally_uses_full_unrallied_departure() {
    let mut w = arena(false, Arc::clone(core()));
    let origin = Vec2Fx::from_ints(18, 18);
    let f = w.spawn_unit(TEAM, kind("air_factory_t2"), origin).unwrap();
    let target = w
        .spawn_unit(TEAM, kind("tank"), Vec2Fx::from_ints(9, 9))
        .unwrap();
    w.step(&[
        SimCommand::SetRallyTarget {
            team: TEAM,
            factory: f,
            target,
        },
        SimCommand::SandboxDestroyUnit { unit: target },
    ]);
    let id = complete(&mut w, f, "gunship");
    assert!(w.unit(f).unwrap().rally_target.is_none());
    assert_eq!(w.unit(id).unwrap().order_queue.len(), 0);
    assert!(
        matches!(&w.unit(id).unwrap().order,UnitOrder::Move{waypoints,..} if waypoints[0].y>origin.y+Fixed::from_int(4))
    );
    w.step_ticks(120);
    let child = w.unit(id).unwrap();
    assert_eq!(
        child.pos,
        origin + Vec2Fx::new(Fixed::ZERO, Fixed::from_ratio(1, 4))
    );
    assert!((child.altitude.to_f64() * 20.0 - 12.1).abs() < 0.001);
    w.step_ticks(60);
    assert!(w.unit(id).unwrap().pos.y > origin.y + Fixed::from_ratio(1, 4));
}

#[test]
fn naval_launch_starts_diving_and_grounded_carrier_releases_its_product() {
    let pos = Vec2Fx::from_ints(20, 20);
    let mut sea = arena(true, Arc::clone(core()));
    let f = sea.spawn_unit(TEAM, kind("sea_factory_t2"), pos).unwrap();
    let sub = complete(&mut sea, f, "nautilus");
    let u = sea.unit(sub).unwrap();
    assert!(u.submerge_target && !u.is_submerged);
    assert!(u.submerge_depth < Fixed::ZERO);
    sea.step_ticks(10);
    assert!(sea.unit(sub).unwrap().is_submerged);
    let mut w = arena(false, Arc::clone(core()));
    let carrier = w.spawn_unit(TEAM, kind("flying_fortress"), pos).unwrap();
    w.step_ticks(80);
    w.step(&[queue(carrier, kind("tank"))]);
    w.step_ticks(165);
    assert_eq!(w.unit(carrier).unwrap().passengers.len(), 0);
    let child = w.step(&[]).production_completed[0].unit;
    assert!(!w.unit(child).unwrap().is_embarked());
    assert!(matches!(
        w.unit(child).unwrap().order,
        UnitOrder::Move { .. }
    ));
    assert_eq!(w.unit(carrier).unwrap().passengers.len(), 0);
}

#[test]
fn normal_interaction_depends_on_both_producer_and_product() {
    use rw_sim::work::BuildAction;
    let w = arena(false, Arc::clone(core()));
    let mut placed = 0;
    for producer in &core().units {
        for &product in &w.unit_profile(producer.id).can_produce {
            let action = w.build_action(producer.id, product);
            if w.unit_profile(producer.id)
                .can_force_nano_build
                .contains(&product)
            {
                assert_eq!(action, Some(BuildAction::Place));
                placed += 1;
            } else {
                assert_eq!(action, Some(BuildAction::Produce));
            }
        }
    }
    assert_eq!(placed, 23);
    assert_eq!(w.build_action(kind("tank"), kind("builder")), None);
}

#[test]
fn mobile_projects_charge_the_tool_and_apply_the_live_target_level() {
    for (worker, product, placed, done) in [
        ("experimental_spider", "bomber", 2, 1034),
        ("modular_spider", "bomber", 1, 1033),
        ("experimental_spider", "combat_engineer", 2, 534),
        ("mech_engineer", "mobile_turret", 1, 835),
    ] {
        let mut w = arena(false, Arc::clone(core()));
        let tile = TilePos::new(24, 24);
        let at = w.map().tile_to_world_center(tile);
        let id = w
            .spawn_unit(TEAM, kind(worker), at - Vec2Fx::from_ints(4, 0))
            .unwrap();
        assert!(w.can_place_build_target(id, kind(product), tile));
        let mut ev = w.step(&[site(id, product, tile)]);
        if placed == 2 {
            assert_eq!(ev.spawned.len(), 0);
            assert_eq!(w.player_credits(OWNER), START);
            ev = w.step(&[]);
        }
        let target = ev.spawned[0].unit;
        assert_eq!(w.unit(target).unwrap().pos, at);
        assert_eq!(w.unit(id).unwrap().production_queue.len(), 0);
        w.step_ticks(done - placed - 1);
        assert!(w.unit(target).unwrap().under_construction);
        w.step_tick();
        let u = w.unit(target).unwrap();
        assert!(!u.under_construction);
        if product == "mobile_turret" {
            assert!(u.is_deployed);
            assert_eq!(
                (u.max_shield, u.shield, u.move_speed),
                (500, 0, Fixed::ZERO)
            );
            w.step_ticks(60);
            assert!(w.unit(target).unwrap().shield > 0);
        }
    }
}

#[test]
fn construction_checks_altitude_before_consuming_the_last_worker() {
    for (worker, name, placement, defeat) in [
        ("bug_fly", "bug_generator", 127, 189),
        ("bug_fly", "bug_turret", 123, 126),
        ("bug_fly", "bug_extractor", 46, 63),
    ] {
        let mut map = MapData::flat_industrial(72, 72);
        let tile = TilePos::new(32, 28);
        let origin = map.tile_to_world_center(tile) - Vec2Fx::from_ints(4, 0);
        if name == "bug_extractor" {
            map.set_tile(tile, TerrainKind::ResourceNode);
        }
        let mut cfg = MatchConfig::default_skirmish(881, "construction");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(core()), cfg.seed, 2, cfg);
        w.spawn_unit(TeamId(1), kind("command_center"), Vec2Fx::from_ints(65, 65))
            .unwrap();
        let id = w.spawn_unit(TEAM, kind(worker), origin).unwrap();
        w.step_tick();
        w.step(&[site(id, name, tile)]);
        w.step_ticks(placement - 2);
        assert!(w.unit(id).is_some(), "{name}");
        let ev = w.step(&[]);
        assert_eq!(ev.spawned.len(), 1, "{name}");
        assert!(w.unit(id).is_none());
        w.step_ticks(defeat - placement - 1);
        assert_eq!(w.winner_team(), None);
        w.step_tick();
        assert_eq!(w.winner_team(), Some(TeamId(1)));
    }
}

#[test]
fn short_reach_worker_can_consume_itself_beside_a_resource_node() {
    let tile = TilePos::new(28, 24);
    let mut map = MapData::flat_industrial(56, 56);
    map.set_tile(tile, TerrainKind::ResourceNode);
    let mut cfg = MatchConfig::default_skirmish(41, "spore");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map, Arc::clone(core()), cfg.seed, 2, cfg);
    let at = w.structure_position(kind("bug_extractor"), tile);
    let id = w
        .spawn_unit(TEAM, kind("bug_spore"), at - Vec2Fx::from_ints(1, 0))
        .unwrap();
    let ev = w.step(&[site(id, "bug_extractor", tile)]);
    assert_eq!(ev.spawned.len(), 1);
    assert!(w.unit(id).is_none());
    assert_eq!(w.unit(ev.spawned[0].unit).unwrap().pos, at);
}

#[test]
fn repair_mount_turning_is_independent_of_the_hull_and_weapon_warmup() {
    for (worker, target, first) in [
        ("builder_ship", "sea_factory_t1", 56),
        ("mech_engineer", "land_factory_t1", 27),
    ] {
        let mut w = arena(worker == "builder_ship", Arc::clone(core()));
        let at = Vec2Fx::from_ints(24, 24);
        let id = w
            .spawn_unit(
                TEAM,
                kind(worker),
                at - Vec2Fx::new(Fixed::ZERO, Fixed::from_ratio(11, 2)),
            )
            .unwrap();
        let t = w.spawn_unit(TEAM, kind(target), at).unwrap();
        w.step(&[
            SimCommand::SandboxSetHealth {
                unit: t,
                hp: 100,
                shield: None,
            },
            order(PlayerCommand::Repair {
                builders: vec![id],
                target: t,
            }),
        ]);
        w.step_ticks(first - 2);
        assert_eq!(w.unit(t).unwrap().hp_f32_bits(), 100.0_f32.to_bits());
        w.step_tick();
        assert!(w.unit(t).unwrap().hp_f32_bits() > 100.0_f32.to_bits());
        assert_eq!(w.unit(id).unwrap().heading, rw_types::AngleFx::ZERO);
    }
}

#[test]
fn gathering_retargets_a_nearby_deposit_without_overwriting_queued_orders() {
    for queued in [false, true] {
        let mut w = arena(false, Arc::clone(core()));
        let at = Vec2Fx::from_ints(20, 20);
        let miner = w
            .spawn_unit(TEAM, kind("robot_crab"), at - Vec2Fx::from_ints(2, 0))
            .unwrap();
        let node = w.spawn_unit(TEAM, kind("credits_crates"), at).unwrap();
        let next = w
            .spawn_unit(TEAM, kind("credits_crates"), at + Vec2Fx::from_ints(6, 0))
            .unwrap();
        let mut commands = vec![
            SimCommand::SandboxSetHealth {
                unit: node,
                hp: 5,
                shield: None,
            },
            order(PlayerCommand::Reclaim {
                builders: vec![miner],
                point: at,
            }),
        ];
        if queued {
            commands.push(order(PlayerCommand::Move {
                units: vec![miner],
                order_id: rw_types::OrderId(2),
                destination: Vec2Fx::from_ints(10, 20),
                policy: rw_types::RoutePolicy::Direct,
                queued: true,
            }));
        }
        w.step(&commands);
        // Robot Crab has a 30-tick authored nano warmup before its first mining work on tick 32.
        w.step_ticks(30);
        assert!(w.unit(node).is_some());
        w.step_tick();
        assert!(w.unit(node).is_none());
        let worker = w.unit(miner).unwrap();
        if queued {
            assert!(matches!(worker.order, UnitOrder::Move { .. }));
        } else {
            assert!(
                matches!(worker.order,UnitOrder::Reclaim{target:Some(rw_sim::ReclaimTarget::Deposit(id)),..} if id==next)
            );
            w.step_ticks(240);
            assert!(w.unit(next).unwrap().hp < 1800);
        }
    }
}

#[test]
fn direct_selections_are_ordered_sets_and_invalid_surrenders_do_not_force_a_check() {
    let mut w = arena(false, Arc::clone(core()));
    let a = w
        .spawn_unit(TEAM, kind("builder"), Vec2Fx::from_ints(10, 10))
        .unwrap();
    let b = w
        .spawn_unit(TEAM, kind("builder"), Vec2Fx::from_ints(9, 9))
        .unwrap();
    let enemy = w
        .spawn_unit(TeamId(1), kind("command_center"), Vec2Fx::from_ints(46, 46))
        .unwrap();
    for i in 0..2 {
        w.step(&[SimCommand::MoveSquad {
            team: TEAM,
            order_id: rw_types::OrderId(i),
            squad_id: None,
            units: vec![b, a, b, a],
            destination: Vec2Fx::from_ints(26, 26),
            policy: rw_types::RoutePolicy::Direct,
            formation: rw_types::Formation::Default,
            queued: i > 0,
        }]);
    }
    for id in [a, b] {
        assert_eq!(w.unit(id).unwrap().order_queue.len(), 1);
    }
    w.step(&[SimCommand::SandboxDestroyUnit { unit: enemy }]);
    for player in [PlayerId(1), PlayerId(211)] {
        w.step(&[SimCommand::Player {
            player,
            command: PlayerCommand::Surrender,
        }]);
        assert_eq!(w.winner_team(), None);
    }
    w.step_ticks(64);
    assert_eq!(w.winner_team(), Some(TEAM));
}

#[test]
fn upgrade_and_revert_boundaries_follow_action_work() {
    for (producer, target, duration) in [
        ("aa_turret_t1", "aa_turret_t2", 1001),
        ("aa_turret_t1", "flak_turret", 2000),
        ("aa_turret_t2", "aa_turret_t3", 2000),
        ("air_factory_t1", "air_factory_t2", 2500),
        ("artillery_turret_t1", "artillery_turret_t2", 3337),
        ("bug_extractor", "bug_extractor_t2", 1112),
        ("bug_generator", "bug_generator_t2", 5001),
        ("bug_generator_n", "bug_generator_n_t2", 1429),
        ("extractor_t1", "extractor_t2", 1667),
        ("extractor_t2", "extractor_t3", 3334),
        ("extractor_t3", "extractor_overclocked", 5001),
        ("extractor_t3", "extractor_reinforced", 1429),
        ("fabricator_t1", "fabricator_t2", 3936),
        ("fabricator_t2", "fabricator_t3", 5599),
        ("land_factory_t1", "land_factory_t2", 2500),
        ("laser_defense_t1", "laser_defense_t2", 3334),
        ("lightning_turret_t1", "lightning_turret_t2", 1800),
        ("mech_factory_t1", "mech_factory_t2", 2500),
        ("sea_factory_t1", "sea_factory_t2", 2500),
        ("supply_depot", "supply_depot_t2", 2500),
        ("turret_t1", "artillery_turret_t1", 2500),
        ("turret_t1", "flame_turret", 499),
        ("turret_t1", "lightning_turret_t1", 1741),
        ("turret_t1", "turret_t2", 1001),
        ("turret_t2", "turret_t3", 3334),
        ("watch_tower_t1", "watch_tower_t2", 2400),
    ] {
        let mut w = arena(producer == "sea_factory_t1", Arc::clone(core()));
        let f = w
            .spawn_unit(TEAM, kind(producer), Vec2Fx::from_ints(20, 20))
            .unwrap();
        w.step(&[SimCommand::UpgradeStructure {
            team: TEAM,
            structure: f,
            target_type: kind(target),
        }]);
        assert_eq!(
            w.unit(f).unwrap().upgrade.as_ref().map(|u| u.total_ticks),
            Some(duration),
            "{producer} -> {target}"
        );
        w.step_ticks(u64::from(duration - 2));
        assert_eq!(w.unit(f).unwrap().unit_type, kind(producer));
        w.step_tick();
        assert_eq!(w.unit(f).unwrap().unit_type, kind(target));
    }
    for (producer, duration, refund) in [
        ("extractor_reinforced", 334, 2000),
        ("extractor_overclocked", 3001, 4000),
    ] {
        let mut w = arena(false, Arc::clone(core()));
        let f = w
            .spawn_unit(TEAM, kind(producer), Vec2Fx::from_ints(20, 20))
            .unwrap();
        w.step(&[SimCommand::RevertStructure {
            team: TEAM,
            structure: f,
        }]);
        w.step_ticks(duration - 2);
        assert_eq!(w.unit(f).unwrap().unit_type, kind(producer));
        let before = w.player_credits(OWNER);
        w.step_tick();
        assert_eq!(w.unit(f).unwrap().unit_type, kind("extractor_t3"));
        assert_eq!(w.player_credits(OWNER) - before, refund);
    }
}

#[test]
fn automatic_tools_wait_for_the_scan_alignment_and_charge() {
    for (actor, first) in [("modular_spider", 73), ("experimental_spider", 74)] {
        let mut w = arena(false, Arc::clone(core()));
        let at = Vec2Fx::from_ints(20, 20);
        let worker = w.spawn_unit(TEAM, kind(actor), at).unwrap();
        let target = w
            .spawn_unit(TEAM, kind("tank"), at + Vec2Fx::from_ints(4, 0))
            .unwrap();
        w.step(&[SimCommand::SandboxSetHealth {
            unit: target,
            hp: 120,
            shield: None,
        }]);
        w.step_ticks(first - 2);
        assert_eq!(
            w.unit(target).unwrap().hp_f32_bits(),
            120.0_f32.to_bits(),
            "{actor}"
        );
        assert_eq!(w.unit(worker).unwrap().nano_warmup_ticks, 30);
        w.step_tick();
        assert_eq!(w.unit(target).unwrap().hp_f32_bits(), 120.4_f32.to_bits());
    }
}

#[test]
fn only_eligible_workers_reach_the_center_before_manual_repair() {
    for (actor, distance, can_repair, immediate) in [
        ("builder", 60, false, false),
        ("combat_engineer", 60, true, false),
        ("repair_bay", 230, true, true),
        ("repair_bay", 231, true, false),
    ] {
        let mut w = arena(false, Arc::clone(core()));
        let at = Vec2Fx::from_ints(20, 20);
        let worker = w.spawn_unit(TEAM, kind(actor), at).unwrap();
        let target = w
            .spawn_unit(
                TEAM,
                kind("tank"),
                at + Vec2Fx::new(Fixed::from_ratio(distance, 20), Fixed::ZERO),
            )
            .unwrap();
        assert_eq!(
            w.can_repair_target(w.unit(worker).unwrap(), w.unit(target).unwrap()),
            can_repair
        );
        w.step(&[
            SimCommand::SandboxSetHealth {
                unit: target,
                hp: 120,
                shield: None,
            },
            order(PlayerCommand::Repair {
                builders: vec![worker],
                target,
            }),
        ]);
        assert_eq!(
            w.unit(target).unwrap().hp_f32_bits() > 120.0_f32.to_bits(),
            immediate
        );
    }
    assert!(!arena(false, Arc::clone(core())).can_gather_resources(kind("support_hovertank")));
}

#[test]
fn idle_landing_starts_while_the_aircraft_is_still_coasting() {
    let mut w = arena(false, Arc::clone(core()));
    let at = Vec2Fx::from_ints(20, 20);
    let factory = w.spawn_unit(TEAM, kind("air_factory_t2"), at).unwrap();
    let id = complete(&mut w, factory, "bomber");
    let height = |world: &SimWorld| world.unit(id).unwrap().altitude.to_f64() * 20.0;
    assert!((height(&w) - 0.24).abs() < 0.001);
    w.step_ticks(120);
    assert!((height(&w) - 32.301_003).abs() < 0.001);
    w.step_ticks(60);
    assert!(matches!(w.unit(id).unwrap().order, UnitOrder::Idle));
    assert_ne!(w.unit(id).unwrap().vel, Vec2Fx::ZERO);
    assert!((height(&w) - 12.516_428).abs() < 0.001);
    w.step_ticks(60);
    assert!((height(&w) - 2.0).abs() < 0.001);
    w.step_ticks(360);
    assert_eq!(w.unit(id).unwrap().vel, Vec2Fx::ZERO);
    assert!((height(&w) - 2.0).abs() < 0.001);
}

#[test]
fn ground_builder_starts_charging_at_the_center_range_boundary() {
    for (distance, first) in [(100, 64), (105, 70), (115, 83), (125, 95)] {
        let mut cfg = MatchConfig::default_skirmish(881, "approach");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(96, 96),
            Arc::clone(core()),
            cfg.seed,
            2,
            cfg,
        );
        let pos = |x| Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(1250, 20));
        let worker = w
            .spawn_unit(TEAM, kind("builder"), pos(1510 - distance))
            .unwrap();
        let target = w
            .spawn_unit(TEAM, kind("land_factory_t1"), pos(1510))
            .unwrap();
        w.step(&[SimCommand::SandboxSetHealth {
            unit: target,
            hp: 1110,
            shield: None,
        }]);
        w.step(&[order(PlayerCommand::Repair {
            builders: vec![worker],
            target,
        })]);
        w.step_ticks(first - 2);
        assert_eq!(
            w.unit(target).unwrap().hp_f32_bits(),
            1110.0f32.to_bits(),
            "{distance}"
        );
        w.step_tick();
        assert_eq!(
            w.unit(target).unwrap().hp_f32_bits(),
            1110.2f32.to_bits(),
            "{distance}"
        );
    }
}

#[test]
fn construction_power_does_not_multiply_a_deposits_extraction_rate() {
    for (name, first) in [
        ("experimental_spider", 33),
        ("modular_spider", 32),
        ("mech_engineer", 1),
        ("combat_engineer", 32),
        ("repair_bay", 1),
    ] {
        let mut w = arena(false, Arc::clone(core()));
        let at = Vec2Fx::from_ints(20, 20);
        let worker = w
            .spawn_unit(TEAM, kind(name), at - Vec2Fx::from_ints(4, 0))
            .unwrap();
        let deposit = w.spawn_unit(TEAM, kind("credits_crates"), at).unwrap();
        w.step_tick();
        w.step(&[order(PlayerCommand::Reclaim {
            builders: vec![worker],
            point: at,
        })]);
        w.step_ticks(first - 1);
        assert_eq!(w.unit(deposit).unwrap().hp, 1795, "{name}");
        w.step_ticks(358);
        assert_eq!(w.unit(deposit).unwrap().hp, 5, "{name}");
        w.step_tick();
        assert!(w.unit(deposit).is_none(), "{name}");
    }
}

#[test]
fn transport_and_diving_aircraft_keep_their_own_vertical_rates() {
    for (name, expected) in [("dropship", 14.600_012), ("amphibious_jet", 11.346_002)] {
        let mut w = arena(false, Arc::clone(core()));
        let factory = w
            .spawn_unit(TEAM, kind("air_factory_t2"), Vec2Fx::from_ints(20, 20))
            .unwrap();
        let id = complete(&mut w, factory, name);
        w.step_ticks(60);
        let height = w.unit(id).unwrap().altitude.to_f64() * 20.0;
        assert!((height - expected).abs() < 0.001, "{name} at {height}");
    }
}
