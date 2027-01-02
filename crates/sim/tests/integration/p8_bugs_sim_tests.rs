//! Classic bug construction, production, combat and neutral resource deposits.

#![expect(
    clippy::expect_used,
    reason = "missing core fixtures should stop the test"
)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{
    MapData, ModEventSink, ModMutation, SimCommand, SimWorld, SimWorldView, UnitOrder,
    UnitVisibility,
    specs::BUG_BEE_EXPLODE,
    world::{NEUTRAL_OWNER, NEUTRAL_TEAM},
};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, OrderId, PlayerCommand, PlayerControl, PlayerId,
    PlayerSlot, RoutePolicy, Stance, TeamId, TerrainKind, TilePos, UnitId, UnitTypeId, Vec2Fx,
    WinCondition,
};

const OWNER: PlayerId = PlayerId(0);
const TEAM: TeamId = TeamId(0);
const POOL: TilePos = TilePos::new(12, 12);
const LAND: TilePos = TilePos::new(20, 20);

fn core() -> &'static Arc<BakedRegistry> {
    static CORE: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    CORE.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("load core content")
                .registry,
        )
    })
}

fn kind(name: &str) -> UnitTypeId {
    core().unit_by_code_name(name).expect("core unit").id
}

fn world(credits: i32) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(920, "classic");
    cfg.starting_credits = credits;
    cfg.set_fog_mode(FogMode::None);
    cfg.win_condition = WinCondition::Annihilation;
    let mut map = MapData::flat_industrial(48, 48);
    assert!(map.set_tile(POOL, TerrainKind::ResourceNode));
    SimWorld::with_world(map, Arc::clone(core()), cfg.seed, 2, cfg)
}

fn spawn(w: &mut SimWorld, team: u8, name: &str, pos: Vec2Fx) -> UnitId {
    w.spawn_unit(TeamId(team), kind(name), pos).expect("spawn")
}

fn order(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: OWNER,
        command,
    }
}

fn build(builders: &[UnitId], name: &str, tile: TilePos) -> SimCommand {
    order(PlayerCommand::BuildStructure {
        builders: builders.to_vec(),
        structure_type: kind(name),
        tile,
        queued: false,
    })
}

fn set_hp(unit: UnitId, hp: i32) -> SimCommand {
    SimCommand::SandboxSetHealth {
        unit,
        hp,
        shield: None,
    }
}

fn dx(px: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(px, 20), Fixed::ZERO)
}

#[test]
fn each_builder_pays_once_and_grows_all_four_sites_without_an_assistant() {
    for builder in ["bug_spore", "bug_fly"] {
        for (name, cost, tile, size) in [
            ("bug_nest", 600, LAND, [3, 3]),
            ("bug_turret", 1_000, LAND, [1, 1]),
            ("bug_generator", 1_000, LAND, [2, 2]),
            ("bug_extractor", 1_200, POOL, [1, 1]),
        ] {
            let mut w = world(cost);
            let ty = kind(name);
            let center = w.structure_position(ty, tile);
            let id = spawn(&mut w, 0, builder, center - dx(12));
            let ev = w.step(&[build(&[id], name, tile)]);
            assert!(w.unit(id).is_none(), "{builder} placing {name}");
            assert_eq!(ev.deaths.len(), 1);
            assert_eq!(ev.deaths[0].unit, id);
            assert_eq!(ev.spawned.len(), 1);
            assert!(ev.spawned[0].under_construction);
            let site = ev.spawned[0].unit;
            let u = w.unit(site).unwrap();
            assert_eq!((u.pos, u.unit_type, u.owner), (center, ty, OWNER));
            assert_eq!((u.hp, u.max_hp, u.paid_cost), (800, 800, cost));
            assert_eq!((u.build_progress, u.build_time_ticks), (0, 501));
            assert_eq!(w.structure_layout(ty).size, size);
            assert_eq!(u.resource_tile, (tile == POOL).then_some(POOL));
            assert_eq!(w.player_credit_bits(OWNER), 0);
            assert!(w.wrecks().is_empty());
            w.step(&[set_hp(site, 600)]);
            // EN003: Unfinished self-growing sites advance build progress without running
            // autonomous self-repair until construction completes.
            assert_eq!(w.unit(site).unwrap().hp_f32_bits(), 600.0_f32.to_bits());
            w.step_ticks(499);
            let u = w.unit(site).unwrap();
            assert_eq!(u.build_progress, 500);
            assert!(u.under_construction);
            assert_eq!(u.hp_f32_bits(), 600.0_f32.to_bits());
            assert_eq!(w.player_income_per_cycle(OWNER), 0);
            let ev = w.step(&[]);
            assert_eq!(ev.production_completed.len(), 1);
            assert_eq!(ev.production_completed[0].unit, site);
            let u = w.unit(site).unwrap();
            assert!(!u.under_construction);
            assert_eq!(u.build_progress, u.build_time_ticks);
            // First completed update runs self-repair (+0.1 HP/tick).
            assert_eq!(u.hp_f32_bits(), 600.1_f32.to_bits());
            assert_eq!(w.player_credit_bits(OWNER), 0);
            assert_eq!(w.step(&[]).production_completed, []);
            assert_eq!(w.unit(site).unwrap().build_progress, 501);
        }
    }
}

#[test]
fn placement_failures_preserve_the_builder_and_retry_only_when_funded() {
    for name in ["bug_spore", "bug_fly"] {
        let mut w = world(599);
        let center = w.structure_position(kind("bug_nest"), LAND);
        let worker = spawn(&mut w, 0, name, center);
        let blocker = spawn(&mut w, 0, "bug_turret", center + dx(20));
        for (building, tile) in [
            ("bug_extractor", LAND),
            ("bug_turret", POOL),
            ("bug_nest", LAND),
            ("turret_t1", LAND),
            ("bug_nest", TilePos::new(0, 0)),
        ] {
            let ev = w.step(&[build(&[worker], building, tile)]);
            assert!(ev.spawned.is_empty() && ev.deaths.is_empty());
            assert_eq!(w.unit(worker).unwrap().order, UnitOrder::Idle);
            assert_eq!(w.player_credits(OWNER), 599);
        }
        w.step(&[SimCommand::SandboxDestroyUnit { unit: blocker }]);
        w.step(&[build(&[worker], "bug_nest", LAND)]);
        assert!(matches!(
            w.unit(worker).unwrap().order,
            UnitOrder::BuildBlueprint { .. }
        ));
        assert_eq!(w.player_credits(OWNER), 599);
        w.add_player_credits(OWNER, 1);
        w.step_ticks(12);
        assert!(w.unit(worker).is_some());
        let ev = w.step(&[]);
        assert_eq!(ev.deaths[0].unit, worker);
        assert_eq!(ev.spawned[0].unit_type, kind("bug_nest"));
        assert_eq!(w.player_credits(OWNER), 0);
    }
}

#[test]
fn out_of_range_dispatch_waits_for_contact_and_only_the_placer_is_consumed() {
    for name in ["bug_spore", "bug_fly"] {
        let mut w = world(1_200);
        let center = w.structure_position(kind("bug_nest"), LAND);
        let id = spawn(&mut w, 0, name, center - dx(13));
        let ev = w.step(&[build(&[id], "bug_nest", LAND)]);
        assert_eq!(ev.spawned, []);
        assert_eq!(w.player_credits(OWNER), 1_200);
        assert!(w.unit(id).is_some());
        w.step_ticks(90);
        assert!(w.unit(id).is_none(), "{name} should approach within 12 px");
        assert_eq!(w.player_credits(OWNER), 600);
    }
    let mut w = world(1_200);
    let center = w.structure_position(kind("bug_nest"), LAND);
    let spore = spawn(&mut w, 0, "bug_spore", center);
    let fly = spawn(&mut w, 0, "bug_fly", center);
    let ev = w.step(&[build(&[spore, fly], "bug_nest", LAND)]);
    assert_eq!((ev.deaths.len(), ev.spawned.len()), (1, 1));
    assert!(w.unit(spore).is_none());
    assert_eq!(w.unit(fly).unwrap().order, UnitOrder::Idle);
    assert_eq!(w.player_credits(OWNER), 600);
    w.step_tick();
    assert_eq!(w.unit(ev.spawned[0].unit).unwrap().build_progress, 1);
}

#[test]
fn an_unfinished_nest_cannot_replace_the_last_builder_for_victory() {
    for condition in [
        WinCondition::Annihilation,
        WinCondition::AllFactoriesAndBuilders,
    ] {
        let mut cfg = MatchConfig::default_skirmish(9, "nest");
        cfg.win_condition = condition;
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 600;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(core()),
            9,
            2,
            cfg,
        );
        spawn(&mut w, 1, "builder", Vec2Fx::from_ints(40, 40));
        let center = w.structure_position(kind("bug_nest"), LAND);
        let id = spawn(&mut w, 0, "bug_spore", center);
        let ev = w.step(&[build(&[id], "bug_nest", LAND)]);
        assert!(w.unit(ev.spawned[0].unit).unwrap().under_construction);
        assert!(w.is_team_eliminated(TEAM));
        assert!(!w.is_team_out_of_production(TEAM));
        assert_eq!(w.winner_team(), Some(TeamId(1)));
    }
}

#[test]
fn nest_releases_all_eight_products_from_its_exit_and_applies_rally() {
    let products = [
        "bug_spore",
        "bug_fly",
        "bug_melee",
        "bug_ranged",
        "bug_pickup",
        "bug_wasp",
        "bug_bee",
        "bug_ranged_t2",
    ]
    .map(kind);
    let mut w = world(30_000);
    let pos = Vec2Fx::from_ints(20, 18);
    let factory = spawn(&mut w, 0, "bug_nest", pos);
    let destination = Vec2Fx::from_ints(30, 36);
    assert_eq!(w.unit_profile(kind("bug_nest")).can_produce, products);
    let mut commands = vec![order(PlayerCommand::SetRally {
        factory,
        destination,
    })];
    for unit_type in products
        .into_iter()
        .chain([kind("bug_melee_large"), kind("tank")])
    {
        commands.push(order(PlayerCommand::QueueProduction {
            factory,
            unit_type,
            count: 1,
        }));
    }
    w.step(&commands);
    assert_eq!(w.unit(factory).unwrap().production_queue.len(), 8);
    let mut completed = Vec::new();
    for _ in 0..3_000 {
        let ev = w.step(&[]);
        for result in ev.production_completed {
            assert_eq!(result.producer, factory);
            let u = w.unit(result.unit).unwrap();
            assert_eq!(
                u.prev_pos,
                pos + Vec2Fx::new(Fixed::ZERO, Fixed::from_ratio(-1, 20))
            );
            assert!(std::iter::once(&u.order).chain(&u.order_queue).any(|order| {
                matches!(order, UnitOrder::Move {waypoints,..} if waypoints.last().is_some_and(|p| p.distance(destination) <= dx(2).x))
            }), "rally for {:?}", result.unit_type);
            completed.push(result.unit_type);
        }
        if completed.len() == products.len() {
            break;
        }
    }
    assert_eq!(completed, products);
    assert_eq!(w.unit(factory).unwrap().production_queue, []);
}

#[test]
fn upgrades_charge_the_action_price_and_preserve_the_forty_tick_cycle() {
    for (base, upgrade, price, first, second, rate, ticks) in [
        (
            "bug_generator",
            "bug_generator_t2",
            1_400,
            2,
            6,
            0.0002_f32,
            5_001,
        ),
        (
            "bug_extractor",
            "bug_extractor_t2",
            1_000,
            10,
            18,
            0.0009_f32,
            1_112,
        ),
    ] {
        let mut w = world(price);
        let pos = w.structure_position(kind(base), if first == 2 { LAND } else { POOL });
        let structure = spawn(&mut w, 0, base, pos);
        let target_type = kind(upgrade);
        w.step_ticks(39);
        assert_eq!(w.player_credits(OWNER), price);
        w.step_tick();
        assert_eq!(w.player_credits(OWNER), price + first);
        w.step(&[order(PlayerCommand::UpgradeStructure {
            structure,
            target_type,
        })]);
        assert_eq!(w.player_credits(OWNER), first);
        let u = w.unit(structure).unwrap();
        assert_eq!(u.production_queue[0].progress_bits, Some(rate.to_bits()));
        assert_eq!(u.upgrade.unwrap().paid_credits, price);
        w.step_ticks(ticks - 2);
        assert_eq!(w.unit(structure).unwrap().unit_type, kind(base));
        let ev = w.step(&[]);
        assert!(ev.production_completed[0].is_upgrade);
        let u = w.unit(structure).unwrap();
        assert_eq!((u.unit_type, u.max_hp, u.hp), (target_type, 1_600, 1_600));
        assert_eq!(w.player_income_per_cycle(OWNER), second);
        let earned = (1 + i32::try_from(ticks / 40).unwrap()) * first;
        assert_eq!(w.player_credits(OWNER), earned);
        w.step_ticks(39 - ticks % 40);
        assert_eq!(w.player_credits(OWNER), earned);
        w.step_tick();
        assert_eq!(w.player_credits(OWNER), earned + second);
        w.step(&[set_hp(structure, 1000)]);
        assert_eq!(
            w.unit(structure).unwrap().hp_f32_bits(),
            1_000.1_f32.to_bits()
        );
    }
}

fn explode(bee: UnitId) -> SimCommand {
    order(PlayerCommand::UseAbility {
        units: vec![bee],
        ability: BUG_BEE_EXPLODE,
        target_point: None,
        target_unit: None,
    })
}

#[test]
fn contact_sting_hits_one_tile_around_target_and_consumes_the_bee_once() {
    let mut w = world(0);
    let center = Vec2Fx::from_ints(20, 20);
    let bee = spawn(&mut w, 0, "bug_bee", center - dx(5));
    let target = spawn(&mut w, 1, "land_factory_t1", center);
    let near = spawn(&mut w, 1, "land_factory_t1", center + dx(20));
    let far = spawn(&mut w, 1, "land_factory_t1", center - dx(21));
    let ev = w.step(&[order(PlayerCommand::AttackTarget {
        units: vec![bee],
        target,
        queued: false,
    })]);
    assert_eq!(ev.shots.len(), 1);
    assert_eq!(ev.shots[0].target_unit, Some(target));
    assert_eq!(ev.shots[0].target_pos, center);
    assert_eq!(ev.deaths.len(), 1);
    assert_eq!(ev.deaths[0].unit, bee);
    assert_eq!(ev.damages.len(), 2);
    assert_eq!(w.unit(target).unwrap().hp, 1_000);
    assert_eq!(w.unit(near).unwrap().hp_f32_bits(), 1_180.0_f32.to_bits());
    assert_eq!(w.unit(far).unwrap().hp, 1_200);
    assert!(w.unit(bee).is_none());
    assert!(w.wrecks().is_empty());
    w.step_ticks(60);
    assert_eq!(w.unit(target).unwrap().hp, 1_000);
}

#[test]
fn contact_falloff_is_radial_after_translation_and_rotation() {
    for (x, y, ax, ay) in [
        (8, 10, 1, 0),
        (18, 13, 0, 1),
        (24, 25, -1, 0),
        (31, 35, 0, -1),
    ] {
        let center = Vec2Fx::from_ints(x, y);
        for (distance, hp) in [
            (2, 1000_f32),
            (10, 1080.),
            (15, 1130.),
            (20, 1180.),
            (21, 1200.),
        ] {
            let mut w = world(0);
            let bee = spawn(&mut w, 0, "bug_bee", center - dx(5));
            let target = spawn(&mut w, 1, "land_factory_t1", center);
            let offset = Vec2Fx::new(
                Fixed::from_ratio(ax * distance, 20),
                Fixed::from_ratio(ay * distance, 20),
            );
            let bystander = spawn(&mut w, 1, "land_factory_t1", center + offset);
            let ev = w.step(&[order(PlayerCommand::AttackTarget {
                units: vec![bee],
                target,
                queued: false,
            })]);
            assert_eq!(ev.shots[0].target_pos, center);
            assert_eq!(
                w.unit(bystander).unwrap().hp_f32_bits(),
                hp.to_bits(),
                "{distance} px at {center:?}"
            );
        }
    }
}

#[test]
fn stationary_manual_explosion_releases_on_tick_61_with_radial_falloff() {
    for (distance, damage) in [(4, 200), (50, 120), (80, 60), (100, 20), (101, 0)] {
        let mut w = world(0);
        let center = Vec2Fx::from_ints(23, 23);
        let bee = spawn(&mut w, 0, "bug_bee", center);
        let target = spawn(&mut w, 1, "land_factory_t1", center + dx(distance));
        // 51.25 px is exactly representable in tile coordinates.
        let fractional = spawn(
            &mut w,
            1,
            "land_factory_t1",
            center - Vec2Fx::new(Fixed::from_ratio(41, 16), Fixed::ZERO),
        );
        w.step(&[
            order(PlayerCommand::SetStance {
                units: vec![bee],
                stance: Stance::ReturnFire,
            }),
            explode(bee),
        ]);
        w.step_ticks(59);
        assert_eq!(w.unit(bee).unwrap().pos, center);
        assert_eq!(w.unit(target).unwrap().hp, 1200);
        let events = w.step(&[]);
        assert_eq!(w.tick().0, 61);
        assert_eq!(events.shots.len(), 1);
        assert_eq!(events.shots[0].origin, center);
        assert_eq!(
            w.unit(fractional).unwrap().hp_f32_bits(),
            1_082.5_f32.to_bits()
        );
        assert!(w.unit(bee).is_none());
        assert_eq!(w.unit(target).unwrap().hp, 1200 - damage, "{distance} px");
    }
}

#[test]
fn explode_is_free_ground_only_and_ordinary_sting_precedes_manual_blast() {
    let mut w = world(0);
    let action = w.unit_abilities(kind("bug_bee")).next().expect("Explode");
    assert_eq!(action.id, BUG_BEE_EXPLODE);
    assert_eq!(
        (action.energy_cost, action.cooldown_ticks, action.cast_ticks),
        (0, 0, Some(60))
    );
    // BE003: When a target is already in ordinary sting range, the Bee's normal weapon runs
    // first and consumes the Bee before the 60-tick manual ground blast can complete.
    let center = Vec2Fx::from_ints(20, 20);
    let bee_sting = spawn(&mut w, 0, "bug_bee", center);
    let close_sting = spawn(&mut w, 1, "land_factory_t1", center + dx(4));
    let ev_sting = w.step(&[
        order(PlayerCommand::AttackTarget {
            units: vec![bee_sting],
            target: close_sting,
            queued: false,
        }),
        explode(bee_sting),
    ]);
    assert_eq!(ev_sting.shots.len(), 1);
    assert!(w.unit(bee_sting).is_none());
    assert_eq!(w.unit(close_sting).unwrap().hp, 1_000);

    // Without a sting target in 20 px range (e.g. HoldFire), manual Explode completes at tick 60.
    let mut w = world(0);
    let bee = spawn(&mut w, 0, "bug_bee", center);
    let close = spawn(&mut w, 1, "land_factory_t1", center + dx(4));
    let edge = spawn(&mut w, 1, "land_factory_t1", center + dx(100));
    let outside = spawn(&mut w, 1, "land_factory_t1", center - dx(101));
    let ally = spawn(&mut w, 0, "land_factory_t1", center - dx(50));
    let flyer = spawn(&mut w, 1, "bug_wasp", center + dx(70));
    let ev = w.step(&[
        order(PlayerCommand::SetStance {
            units: vec![bee],
            stance: rw_types::Stance::HoldFire,
        }),
        explode(bee),
        explode(bee),
    ]);
    assert_eq!(ev.abilities.len(), 2);
    assert_eq!(ev.shots, []);
    assert_eq!(w.unit(bee).unwrap().bee_explode_ticks, 60);
    w.step_ticks(59);
    assert_eq!(w.unit(bee).unwrap().bee_explode_ticks, 1);
    assert_eq!(w.unit(close).unwrap().hp, 1_200);
    let ev = w.step(&[]);
    assert_eq!(ev.shots.len(), 1);
    let shot = &ev.shots[0];
    assert_eq!((shot.origin, shot.target_pos), (center, center));
    assert!(shot.target_unit.is_none() && shot.projectile.is_none());
    assert_eq!(ev.damages.len(), 2);
    assert!(ev.damages.iter().all(|d| d.attacker == Some(bee)));
    assert_eq!(ev.deaths.len(), 1);
    assert_eq!(ev.deaths[0].unit, bee);
    assert!(w.unit(bee).is_none());
    assert!(w.wrecks().is_empty());
    assert_eq!(w.player_credit_bits(OWNER), 0);
    assert_eq!(w.unit(close).unwrap().hp, 1_000);
    assert_eq!(w.unit(edge).unwrap().hp, 1_180);
    for id in [ally, flyer, outside] {
        let u = w.unit(id).unwrap();
        assert_eq!(u.hp, u.max_hp);
    }
    assert_eq!(w.step(&[explode(bee)]).shots, []);
    assert_eq!(w.unit(close).unwrap().hp, 1_000);
}

#[test]
fn a_moving_bee_fires_at_its_release_position_and_reports_one_death_to_hooks() {
    #[derive(Default)]
    struct StingHook {
        deaths: Vec<UnitId>,
        shots: Vec<UnitId>,
    }
    impl ModEventSink for StingHook {
        fn on_fire(
            &mut self,
            _: &SimWorldView<'_>,
            event: &rw_sim::WeaponFiredEvent,
            mutations: &mut Vec<ModMutation>,
        ) {
            self.shots.push(event.shooter);
            mutations.push(ModMutation::DestroyUnit {
                target: event.shooter,
            });
        }

        fn on_death(
            &mut self,
            _: &SimWorldView<'_>,
            event: &rw_sim::UnitDeathEvent,
            _: &mut Vec<ModMutation>,
        ) {
            self.deaths.push(event.unit);
        }
    }
    let mut w = world(0);
    let mut hook = StingHook::default();
    let origin = Vec2Fx::from_ints(10, 10);
    let bee = spawn(&mut w, 0, "bug_bee", origin);
    let fly = order(PlayerCommand::Move {
        order_id: OrderId(7),
        units: vec![bee],
        destination: Vec2Fx::from_ints(40, 10),
        policy: RoutePolicy::Direct,
        queued: false,
    });
    w.step_with_hooks(&[fly, explode(bee)], Some(&mut hook));
    for _ in 0..59 {
        w.step_with_hooks(&[], Some(&mut hook));
    }
    assert!(hook.shots.is_empty() && hook.deaths.is_empty());
    let ev = w.step_with_hooks(&[], Some(&mut hook));
    assert_eq!(hook.shots, [bee]);
    assert_eq!(hook.deaths, [bee]);
    assert_eq!(ev.deaths.len(), 1);
    assert_ne!(ev.deaths[0].pos, origin);
    assert_eq!(ev.shots[0].target_pos, ev.deaths[0].pos);
    assert_eq!(ev.shots[0].origin, ev.deaths[0].pos);
    assert!(w.wrecks().is_empty());
}

#[test]
fn explode_cancels_on_the_last_tick_and_restarts_with_a_full_fuse() {
    // T23 policy: Stop clears movement/combat orders without withdrawing committed producer work;
    // explicit queue cancellation (`CancelProduction`) withdraws the fuse cleanly.
    let mut w = world(17);
    let pos = Vec2Fx::from_ints(20, 20);
    let bee = spawn(&mut w, 0, "bug_bee", pos);
    let other = spawn(&mut w, 0, "bug_spore", pos - dx(60));
    let target = spawn(&mut w, 1, "land_factory_t1", pos + dx(70));
    assert_eq!(
        w.step(&[
            order(PlayerCommand::SetStance {
                units: vec![bee],
                stance: rw_types::Stance::HoldFire,
            }),
            explode(other),
        ])
        .abilities,
        []
    );
    w.step(&[explode(bee)]);
    w.step_ticks(59);
    let cancel = PlayerCommand::CancelProduction {
        factory: bee,
        slot_index: 0,
    };
    assert_eq!(w.step(&[order(cancel)]).shots, []);
    assert_eq!(w.unit(bee).unwrap().bee_explode_ticks, 0);
    assert_eq!(w.unit(target).unwrap().hp, 1_200);
    assert_eq!(w.player_credits(OWNER), 17);
    w.step(&[explode(bee)]);
    assert_eq!(w.unit(bee).unwrap().bee_explode_ticks, 60);
    w.step_ticks(60);
    assert!(w.unit(bee).is_none());
    assert_eq!(w.unit(target).unwrap().hp, 1_120);
}

#[test]
fn early_bee_death_cannot_trigger_a_delayed_blast_or_hit_a_reused_slot() {
    let mut w = world(0);
    let pos = Vec2Fx::from_ints(20, 20);
    let bee = spawn(&mut w, 0, "bug_bee", pos);
    let target = spawn(&mut w, 1, "land_factory_t1", pos + dx(70));
    w.step(&[
        order(PlayerCommand::SetStance {
            units: vec![bee],
            stance: rw_types::Stance::HoldFire,
        }),
        explode(bee),
    ]);
    w.step_ticks(58);
    let ev = w.step(&[SimCommand::SandboxDestroyUnit { unit: bee }]);
    assert_eq!(ev.shots, []);
    let replacement = spawn(&mut w, 0, "bug_bee", pos);
    assert_eq!(bee.index, replacement.index);
    w.step(&[order(PlayerCommand::SetStance {
        units: vec![replacement],
        stance: rw_types::Stance::HoldFire,
    })]);
    w.step_ticks(59);
    assert_eq!(w.unit(replacement).unwrap().hp, 200);
    assert_eq!(w.unit(target).unwrap().hp, 1_200);
}

#[test]
fn deposits_are_neutral_stationary_obstacles_outside_player_economies_and_victory() {
    for (name, size, price) in [("credits_crates", 1, 800), ("crystal_mid", 3, 5_000)] {
        let mut w = world(100);
        let pos = w.map().tile_to_world_center(LAND);
        let ev = w.step(&[SimCommand::SandboxSpawnUnit {
            team: TEAM,
            owner: Some(OWNER),
            unit_type: kind(name),
            pos,
            count: 1,
        }]);
        let id = ev.spawned[0].unit;
        assert_eq!(ev.spawned[0].team, NEUTRAL_TEAM);
        let u = w.unit(id).unwrap();
        assert_eq!((u.team, u.owner), (NEUTRAL_TEAM, NEUTRAL_OWNER));
        assert!(u.is_structure && u.turrets.is_empty());
        assert_eq!((u.move_speed, u.hp, u.max_hp), (Fixed::ZERO, 1800, 1800));
        assert_eq!(w.occupied_cells(u).tiles().count(), size * size);
        assert_eq!(core().unit(kind(name)).unwrap().cost_credits, price);
        assert!(!w.can_place_structure_at(TEAM, kind("bug_turret"), LAND));
        assert!(!w.can_place_structure_at(TEAM, kind(name), TilePos::new(35, 35)));
        assert!(!w.set_unit_team(id, TeamId(1)));
        let ev = w.step(&[
            SimCommand::SandboxSetTeam {
                unit: id,
                new_team: TEAM,
            },
            SimCommand::SellStructure {
                team: NEUTRAL_TEAM,
                structure: id,
            },
            order(PlayerCommand::SellStructure { structure: id }),
        ]);
        assert_eq!(ev.captures, []);
        let snapshot = w.snapshot();
        assert!(snapshot.teams.iter().all(|team| team.structure_count == 0));
        assert!(
            snapshot
                .players
                .iter()
                .all(|player| player.structure_count == 0)
        );
        assert_eq!(w.credits(NEUTRAL_OWNER), None);
        assert_eq!(w.player_credits(OWNER), 100);
        let tank = spawn(&mut w, 1, "tank", pos - dx(70));
        w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::AttackTarget {
                units: vec![tank],
                target: id,
                queued: false,
            },
        }]);
        assert!(matches!(w.unit(tank).unwrap().order, UnitOrder::Idle));
        w.step_ticks(100);
        assert!(!w.is_match_over());
        let u = w.unit(id).unwrap();
        assert_eq!((u.pos, u.team, u.hp), (pos, NEUTRAL_TEAM, 1_800));
        let worker = spawn(&mut w, 0, "builder", Vec2Fx::from_ints(4, 4));
        w.step(&[SimCommand::SandboxDestroyUnit { unit: worker }]);
        w.step_ticks(63);
        assert_eq!(w.winner_team(), Some(TeamId(1)));
    }
}

fn reclaim(owner: u8, id: UnitId, point: Vec2Fx) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(owner),
        command: PlayerCommand::Reclaim {
            builders: vec![id],
            point,
        },
    }
}

#[test]
fn mining_pays_proportionally_through_the_last_fraction_of_both_deposits() {
    for (name, ticks, price, after_one, first_credit, halfway) in [
        ("credits_crates", 360, 800, 1795.0_f32, 2, 900.0_f32),
        ("crystal_mid", 18_000, 5_000, 1799.9_f32, 0, 900.2197_f32),
    ] {
        let mut w = world(0);
        w.set_player_income_multiplier(OWNER, 370);
        let pos = w.map().tile_to_world_center(LAND);
        let deposit = w.spawn_unit_for_player(OWNER, kind(name), pos).unwrap();
        let worker = spawn(&mut w, 0, "builder", pos - dx(60));
        w.step(&[reclaim(0, worker, pos)]);
        w.step_ticks(30);
        assert_eq!(w.unit(deposit).unwrap().hp, 1_800);
        assert_eq!(w.player_credit_bits(OWNER), 0);
        w.step_tick();
        assert_eq!(w.unit(deposit).unwrap().hp_f32_bits(), after_one.to_bits());
        assert_eq!(w.player_credits(OWNER), first_credit);
        assert_eq!(
            w.player_credit_bits(OWNER),
            f64::from(first_credit).to_bits()
        );
        w.step_ticks(ticks / 2 - 1);
        assert_eq!(w.unit(deposit).unwrap().hp_f32_bits(), halfway.to_bits());
        assert_eq!(w.player_credit_bits(OWNER), f64::from(price / 2).to_bits());
        w.step_ticks(ticks / 2 - 1);
        assert!(w.unit(deposit).is_some());
        assert!(w.player_credits(OWNER) < price);
        w.step_tick();
        if name == "crystal_mid" {
            assert_eq!(w.tick().0, 18_031);
            assert_eq!(
                w.unit(deposit).unwrap().hp_f32_bits(),
                0.292_473_64_f32.to_bits()
            );
            assert_eq!(w.player_credit_bits(OWNER), 5_000.0_f64.to_bits());
            w.step_ticks(2);
            assert!(w.unit(deposit).is_some());
            w.step_tick();
            assert_eq!(w.tick().0, 18_034);
        } else {
            assert_eq!(w.tick().0, 391);
        }
        assert_eq!(w.player_credit_bits(OWNER), f64::from(price).to_bits());
        assert!(w.unit(deposit).is_none() && w.wrecks().is_empty());
        assert_eq!(w.unit(worker).unwrap().order, UnitOrder::Idle);
        assert!(w.can_place_structure_at(TEAM, kind("bug_turret"), LAND));
        w.step_ticks(100);
        assert_eq!(w.team_credits(TEAM), price);
    }
}

#[test]
fn concurrent_enemy_workers_recover_their_own_fractions_and_finish_together() {
    for name in ["credits_crates", "crystal_mid"] {
        let mut w = world(0);
        let pos = w.map().tile_to_world_center(LAND);
        let deposit = spawn(&mut w, 1, name, pos);
        let a = spawn(&mut w, 0, "builder", pos - dx(60));
        let b = spawn(
            &mut w,
            1,
            "builder",
            pos - dx(60) + Vec2Fx::new(Fixed::ZERO, Fixed::ONE),
        );
        let (hp, work_ticks, each) = if name == "credits_crates" {
            (180, 18, [40, 40])
        } else {
            // The second worker takes the shorter final step, just
            // under the threshold for another whole credit.
            (18, 90, [25, 24])
        };
        w.step(&[set_hp(deposit, hp), reclaim(0, a, pos), reclaim(1, b, pos)]);
        w.step_ticks(30 + work_ticks - 1);
        assert!(w.unit(deposit).is_some());
        assert_eq!(
            w.player_credit_bits(OWNER),
            w.player_credit_bits(PlayerId(1))
        );
        w.step_tick();
        assert!(w.unit(deposit).is_none());
        for ((owner, worker), credits) in [(OWNER, a), (PlayerId(1), b)].into_iter().zip(each) {
            assert_eq!(w.player_credit_bits(owner), f64::from(credits).to_bits());
            assert_eq!(w.unit(worker).unwrap().order, UnitOrder::Idle);
        }
        assert!(w.wrecks().is_empty());
    }
}

#[test]
fn deposit_work_is_independent_of_build_power_and_respects_eligibility() {
    for (name, warmup, crate_hp, crystal_hp) in [
        ("combat_engineer", 31, 1_795.0_f32, 1_799.9_f32),
        ("robot_crab", 31, 1_795.0, 1_799.9),
        ("bug_spore", 50, 1_800.0, 1_800.0),
        ("tank", 50, 1_800.0, 1_800.0),
    ] {
        for (resource, expected) in [("credits_crates", crate_hp), ("crystal_mid", crystal_hp)] {
            let mut w = world(0);
            let pos = w.map().tile_to_world_center(LAND);
            let id = spawn(&mut w, 1, resource, pos);
            let worker = spawn(&mut w, 0, name, pos - dx(65));
            let point = if resource == "crystal_mid" {
                pos - dx(20)
            } else {
                pos
            };
            w.step(&[reclaim(0, worker, point)]);
            w.step_ticks(warmup);
            assert_eq!(
                w.unit(id).unwrap().hp_f32_bits(),
                expected.to_bits(),
                "{name} {resource}"
            );
        }
    }
}

#[test]
fn partial_mining_survives_stop_and_resume_and_caps_the_last_payout() {
    let mut w = world(0);
    let pos = w.map().tile_to_world_center(LAND);
    let id = spawn(&mut w, 1, "credits_crates", pos);
    let worker = spawn(&mut w, 0, "robot_crab", pos - dx(65));
    w.step(&[set_hp(id, 23), reclaim(0, worker, pos)]);
    w.step_ticks(30);
    assert_eq!(w.unit(id).unwrap().hp, 23);
    w.step_tick();
    assert_eq!(w.unit(id).unwrap().hp, 18);
    w.step(&[order(PlayerCommand::Stop {
        units: vec![worker],
    })]);
    w.step_ticks(8);
    assert_eq!(w.unit(id).unwrap().hp, 18);
    assert_eq!(w.player_credits(OWNER), 2);
    w.step(&[order(PlayerCommand::ReclaimQueued {
        builders: vec![worker],
        point: pos,
        queued: true,
    })]);
    w.step_ticks(31);
    assert_eq!(w.unit(id).unwrap().hp, 13);
    w.step_ticks(2);
    assert_eq!(w.unit(id).unwrap().hp, 3);
    assert_eq!(w.player_credits(OWNER), 8);
    w.step_tick();
    // The final step mines three HP and preserves the fractional remainder.
    assert_eq!(w.player_credit_bits(OWNER), 10.0_f64.to_bits());
    assert!(w.unit(id).is_none());
    spawn(&mut w, 1, "credits_crates", pos);
    w.step(&[reclaim(0, worker, pos)]);
    assert_eq!(w.player_credit_bits(OWNER), 12.0_f64.to_bits());
}

#[test]
fn shared_orders_mine_and_pay_for_the_nest_from_the_workers_own_wallet() {
    let mut cfg = MatchConfig::default_skirmish(920, "allied mining");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 9_000;
    cfg.shared_control = true;
    cfg.players = (0..3)
        .map(|index| PlayerSlot {
            id: PlayerId(index),
            name: index.to_string(),
            control: PlayerControl::Human,
            team: if index == 2 { TeamId(1) } else { TEAM },
            color_index: index,
        })
        .collect();
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::clone(core()),
        cfg.seed,
        2,
        cfg,
    );
    let ally = PlayerId(1);
    w.set_player_credits(ally, 599);
    let site = w.structure_position(kind("bug_nest"), LAND);
    let spore = w
        .spawn_unit_for_player(ally, kind("bug_spore"), site)
        .unwrap();
    let pos = Vec2Fx::from_ints(10, 10);
    let deposit = w
        .spawn_unit_for_player(ally, kind("credits_crates"), pos)
        .unwrap();
    let miner = w
        .spawn_unit_for_player(ally, kind("robot_crab"), pos - dx(60))
        .unwrap();
    let ev = w.step(&[
        set_hp(deposit, 9),
        reclaim(0, miner, pos),
        build(&[spore], "bug_nest", LAND),
    ]);
    assert_eq!(ev.spawned, []);
    // Robot Crab warms up for 31 ticks before its first mining payout on tick 32.
    w.step_ticks(30);
    assert_eq!(w.player_credits(ally), 599);
    w.step_tick();
    assert_eq!(w.player_credits(ally), 601);
    assert_eq!(w.player_credit_bits(ally), 601.0_f64.to_bits());
    // Spore retries every 13 ticks (ticks 1, 14, 27, 40): 7 more ticks reaches tick 39.
    w.step_ticks(7);
    assert!(w.unit(spore).is_some() && w.unit(deposit).is_none());
    assert_eq!(w.player_credit_bits(ally), 603.0_f64.to_bits());
    let ev = w.step(&[]);
    assert_eq!(w.unit(ev.spawned[0].unit).unwrap().owner, ally);
    assert!(w.unit(spore).is_none());
    assert_eq!(w.player_credit_bits(ally), 3.0_f64.to_bits());
    assert_eq!(w.player_credit_bits(OWNER), 9_000.0_f64.to_bits());
}

#[test]
fn deposits_grant_no_vision_and_leave_watch_tower_radar_opt_in() {
    for enabled in [false, true] {
        let mut cfg = MatchConfig::default_skirmish(920, "neutral vision");
        cfg.set_fog_mode(FogMode::Los);
        cfg.elevation_tactics = enabled;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(core()),
            cfg.seed,
            2,
            cfg,
        );
        spawn(&mut w, 0, "watch_tower_t1", Vec2Fx::from_ints(3, 20));
        spawn(&mut w, 0, "crystal_mid", Vec2Fx::from_ints(41, 17));
        let tank = spawn(&mut w, 1, "tank", Vec2Fx::from_ints(41, 20));
        w.step_ticks(60);
        let expected = if enabled {
            UnitVisibility::RadarBlip
        } else {
            UnitVisibility::Hidden
        };
        assert_eq!(w.unit_visibility(TEAM, tank), expected);
    }
}

#[test]
fn neutral_work_leaves_ordinary_reclaim_income_and_repair_timing_intact() {
    let mut w = world(0);
    let pos = w.map().tile_to_world_center(LAND);
    let deposit = spawn(&mut w, 0, "crystal_mid", pos);
    let miner = spawn(&mut w, 0, "builder", pos - dx(60));
    let factory_pos = Vec2Fx::from_ints(28, 20);
    let factory = spawn(&mut w, 0, "land_factory_t1", factory_pos);
    let worker = spawn(&mut w, 0, "builder", factory_pos - dx(60));
    let bay = spawn(&mut w, 0, "repair_bay", Vec2Fx::from_ints(5, 35));
    let tank = spawn(&mut w, 0, "tank", Vec2Fx::from_ints(8, 35));
    spawn(&mut w, 0, "bug_generator", Vec2Fx::from_ints(35, 8));
    w.step(&[
        set_hp(factory, 2),
        set_hp(tank, 100),
        reclaim(0, worker, factory_pos),
        reclaim(0, miner, pos),
    ]);
    w.step_ticks(40);
    assert_eq!(w.unit(bay).unwrap().sticky_repair_target, Some(tank));
    assert_eq!(w.unit(tank).unwrap().hp_f32_bits(), 100.0_f32.to_bits());
    assert_eq!(
        w.unit(deposit).unwrap().hp_f32_bits(),
        1_799.000_2_f32.to_bits()
    );
    assert_eq!(w.player_credits(OWNER), 4);
    w.step_tick();
    assert_eq!(w.unit(tank).unwrap().hp_f32_bits(), 100.2_f32.to_bits());
    w.step_ticks(58);
    assert!(w.unit(factory).is_some());
    assert_eq!(w.player_credits(OWNER), 4 + 69 * 5 / 18);
    w.step_tick();
    assert!(w.unit(factory).is_none());
    assert_eq!(w.player_credits(OWNER), 560 + 4 + 70 * 5 / 18);
}

#[test]
fn renamed_foundations_builders_deposits_and_detonators_use_authored_rules() {
    let mut edited = Arc::clone(core());
    for u in &mut Arc::make_mut(&mut edited).units {
        if u.traits.behavior.is_some() {
            u.code_name = format!("swarm:member_{}", u.id.0);
        }
        if u.id == kind("bug_generator_t2") {
            u.traits.upgrade_rate = Some(0.25);
        }
        if u.id == kind("crystal_mid") {
            u.traits.behavior = Some(rw_types::UnitBehavior::Deposit {
                milli_hp_per_tick: 750,
            });
        }
    }
    let arena = || {
        let mut w = world(10_000);
        w.swap_registry(Arc::clone(&edited));
        w
    };
    for (builder, building) in [("bug_fly", "bug_nest"), ("bug_spore", "bug_generator")] {
        let mut w = arena();
        let center = w.structure_position(kind(building), LAND);
        let worker = spawn(&mut w, 0, builder, center - dx(12));
        let ev = w.step(&[build(&[worker], building, LAND)]);
        let site = ev.spawned[0].unit;
        assert!(w.unit(worker).is_none());
        w.step_ticks(500);
        assert!(w.unit(site).unwrap().under_construction);
        assert_eq!(w.step(&[]).production_completed[0].unit, site);
        if building == "bug_generator" {
            let target_type = kind("bug_generator_t2");
            w.step(&[order(PlayerCommand::UpgradeStructure {
                structure: site,
                target_type,
            })]);
            w.step_ticks(2);
            assert_eq!(w.unit(site).unwrap().unit_type, kind(building));
            assert_eq!(w.step(&[]).production_completed[0].unit_type, target_type);
        }
    }
    for (name, hp) in [("credits_crates", 1795.0_f32), ("crystal_mid", 1799.25)] {
        let mut w = arena();
        let point = w.map().tile_to_world_center(LAND);
        let node = spawn(&mut w, 0, name, point);
        let worker = spawn(&mut w, 0, "builder", point - dx(60));
        assert_eq!(w.unit(node).unwrap().team, NEUTRAL_TEAM);
        w.step(&[reclaim(0, worker, point)]);
        w.step_ticks(31);
        assert_eq!(w.unit(node).unwrap().hp_f32_bits(), hp.to_bits());
    }
    let mut w = arena();
    let bee = spawn(&mut w, 0, "bug_bee", Vec2Fx::from_ints(20, 20));
    assert_eq!(
        w.unit_abilities(kind("bug_bee")).next().unwrap().id,
        BUG_BEE_EXPLODE
    );
    w.step(&[explode(bee)]);
    w.step_ticks(59);
    assert_eq!(w.step(&[]).deaths[0].unit, bee);
}
