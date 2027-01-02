//! Combat controls at 60 ticks per second using the shipped unit definitions.

#![expect(
    clippy::expect_used,
    reason = "missing fixture content or an absent shot must fail the test"
)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{MapData, ModEventSink, ModMutation, SimCommand, SimWorld, SimWorldView};
use rw_types::{
    AngleFx, BakedRegistry, Fixed, FogMode, MatchConfig, ModularSlotAction, ModularSlotKind,
    MoveDomain, OrderId, PlayerCommand, PlayerId, RoutePolicy, Stance, TeamId, TerrainKind, Tick,
    TilePos, UnitId, Vec2Fx,
};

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

fn scene(registry: Arc<BakedRegistry>, map: MapData) -> SimWorld {
    seeded_scene(registry, map, 123)
}

fn seeded_scene(registry: Arc<BakedRegistry>, map: MapData, seed: u64) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "combat_controls");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 100_000;
    SimWorld::with_world(map, registry, seed, 2, cfg)
}

fn world() -> SimWorld {
    scene(Arc::clone(core()), MapData::flat_industrial(80, 80))
}

fn px(x: i64, y: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20))
}

fn spawn(w: &mut SimWorld, team: u8, name: &str, pos: Vec2Fx) -> UnitId {
    let id = core().unit_by_code_name(name).expect("core unit").id;
    w.spawn_unit(TeamId(team), id, pos).expect("spawn unit")
}

fn order(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command,
    }
}

fn attack(unit: UnitId, target: UnitId) -> SimCommand {
    order(PlayerCommand::AttackTarget {
        units: vec![unit],
        target,
        queued: false,
    })
}

fn tank_facing(w: &mut SimWorld, team: u8, pos: Vec2Fx, angle: AngleFx) -> UnitId {
    let unit = spawn(w, team, "tank", pos);
    assert!(w.set_turret_local_angle(unit, 0, angle));
    unit
}

#[test]
fn f11_one_degree_traverse_and_strict_five_degree_residual() {
    let step = AngleFx::from_degrees_int(1).to_raw();
    for (residual, fires) in [
        (908, true),
        (909, true),
        (910, true),
        (911, false),
        (1456, false),
        (2048, false),
    ] {
        for sign in [-1_i16, 1] {
            let mut w = world();
            let start = (step + residual).cast_signed() * sign;
            let gun = tank_facing(
                &mut w,
                0,
                px(400, 600),
                AngleFx::from_raw(start.cast_unsigned()),
            );
            // Isolate traversal from the normal radius-dependent aim draw.
            assert!(w.set_mount_aim_spread(gun, 0, Some(0.0)));
            let target = spawn(&mut w, 1, "land_factory_t1", px(520, 600));
            let ev = w.step(&[attack(gun, target)]);
            let turret = &w.unit(gun).unwrap().turrets[0];
            assert_eq!(
                turret
                    .world_angle
                    .shortest_delta(AngleFx::ZERO)
                    .unsigned_abs(),
                residual
            );
            let degrees = f32::from(start) * (360.0 / 65_536.0) - f32::from(sign);
            assert_eq!(turret.world_angle_f32_bits, degrees.to_bits());
            assert_eq!(ev.shots.len(), usize::from(fires), "starting angle {start}");
        }
    }
}

#[test]
fn f11_exact_five_degree_residual_blocks_until_the_next_step() {
    // 135 degrees is exactly representable. A 1, 2, 3, then 4 degree
    // traverse leaves exactly five degrees after 34 updates.
    for sign in [-1, 1] {
        let mut w = world();
        let gun = tank_facing(
            &mut w,
            0,
            px(400, 600),
            AngleFx::from_degrees_int(sign * 135),
        );
        // Isolate traversal from the normal radius-dependent aim draw.
        assert!(w.set_mount_aim_spread(gun, 0, Some(0.0)));
        let target = spawn(&mut w, 1, "land_factory_t1", px(520, 600));
        assert_eq!(w.step(&[attack(gun, target)]).shots, []);
        for _ in 2..=34 {
            assert_eq!(w.step(&[]).shots, []);
        }
        let t = &w.unit(gun).unwrap().turrets[0];
        assert_eq!(
            f32::from_bits(t.world_angle_f32_bits).abs().to_bits(),
            5.0_f32.to_bits()
        );
        assert_eq!(
            t.world_angle.shortest_delta(AngleFx::ZERO).unsigned_abs(),
            910
        );
        assert_eq!(w.step(&[]).shots[0].shooter, gun);
    }
}

#[test]
fn f13_idle_guns_scan_by_position_and_keep_their_reload_phase() {
    for (distance, first_b) in [
        (100, 21),
        (120, 21),
        (129, 25),
        (130, 0),
        (131, 0),
        (140, 0),
        (141, 0),
        (142, 0),
        (146, 0),
    ] {
        let mut w = world();
        let a = spawn(&mut w, 0, "tank", px(400, 400));
        let b = tank_facing(&mut w, 1, px(400 + distance, 400), AngleFx::HALF_TURN);
        let mut releases = [Vec::new(), Vec::new()];
        for tick in 1..=300 {
            for shot in w.step(&[]).shots {
                assert!(shot.shooter == a || shot.shooter == b);
                releases[usize::from(shot.shooter == b)].push(tick);
            }
        }
        if first_b == 0 {
            assert!(releases.iter().all(Vec::is_empty), "{distance} px");
        } else {
            assert_eq!(releases[0], [21, 96, 171, 246]);
            assert_eq!(releases[1], [0, 75, 150, 225].map(|dt| first_b + dt));
        }
    }
}

#[test]
fn f13_missed_search_waits_another_interval_but_orders_bypass_it() {
    for ordered in [false, true] {
        let mut w = world();
        let tank = spawn(&mut w, 0, "tank", px(403, 402));
        w.step_ticks(26);
        let victim = spawn(&mut w, 1, "land_factory_t1", px(503, 402));
        let commands = if ordered {
            vec![attack(tank, victim)]
        } else {
            vec![]
        };
        let mut shots = w.step(&commands).shots;
        if !ordered {
            assert_eq!(shots.len(), 0);
            for _ in 28..51 {
                assert_eq!(w.step(&[]).shots.len(), 0);
            }
            shots = w.step(&[]).shots;
        }
        assert_eq!(shots.len(), 1);
        assert_eq!(shots[0].target_unit, Some(victim));
    }
}

fn artillery_duel(seed: u64) -> (SimWorld, UnitId, UnitId) {
    let mut w = seeded_scene(Arc::clone(core()), MapData::flat_industrial(80, 80), seed);
    spawn(&mut w, 0, "command_center", px(100, 100));
    spawn(&mut w, 1, "command_center", px(100, 1480));
    let gun = spawn(&mut w, 0, "artillery", px(400, 600));
    assert_eq!(gun.index, 2);
    let target = spawn(&mut w, 1, "land_factory_t1", px(660, 600));
    (w, gun, target)
}

// Each sample records horizontal and vertical scatter in hundredths of a pixel
// and the update of the resulting detonation.
type ArtillerySamples = [(i64, i64, i32); 13];
const ARTILLERY_STREAMS: [(u64, ArtillerySamples); 5] = [
    (
        123,
        [
            (-985, -2835, 64),
            (-1560, 190, 303),
            (265, -385, 545),
            (-1510, 1440, 784),
            (-885, -335, 1026),
            (2140, 290, 1271),
            (1565, -2685, 1514),
            (-2610, 2740, 1742),
            (1615, -1435, 1991),
            (2240, 2790, 2237),
            (-735, -2585, 2469),
            (-1310, 440, 2703),
            (515, -135, 2952),
        ],
    ),
    (
        41,
        [
            (-1067, -2917, 62),
            (-1642, 108, 300),
            (183, -467, 552),
            (-1592, 1358, 781),
            (-967, -417, 1023),
            (2058, 208, 1279),
            (1483, -2767, 1511),
            (-2692, 2658, 1740),
            (1533, -1517, 1988),
            (2158, 2708, 2234),
            (-817, -2667, 2465),
            (-1392, 358, 2700),
            (433, -217, 2949),
        ],
    ),
    (
        777,
        [
            (-331, -2181, 69),
            (-906, 844, 307),
            (919, 269, 549),
            (-856, 2094, 788),
            (-231, 319, 1029),
            (2794, 944, 1275),
            (2219, -2031, 1517),
            (-1956, -2606, 1746),
            (2269, -781, 1994),
            (2894, -2556, 2241),
            (-81, -1931, 2472),
            (-656, 1094, 2707),
            (1169, 519, 2956),
        ],
    ),
    (
        7349,
        [
            (241, -1609, 65),
            (-334, 1416, 304),
            (1491, 841, 556),
            (-284, 2666, 785),
            (341, 891, 1027),
            (-2634, 1516, 1266),
            (2791, -1459, 1514),
            (-1384, -2034, 1742),
            (2841, -209, 1991),
            (-2534, -1984, 2220),
            (491, -1359, 2469),
            (-84, 1666, 2705),
            (1741, 1091, 2953),
        ],
    ),
    (
        9943,
        [
            (2835, 985, 73),
            (2260, -1990, 312),
            (-1915, -2565, 547),
            (2310, -740, 792),
            (2935, -2515, 1035),
            (-40, -1890, 1273),
            (-615, 1135, 1505),
            (1210, 560, 1751),
            (-565, 2385, 1983),
            (60, 610, 2228),
            (-2915, 1235, 2459),
            (2510, -1740, 2712),
            (-1665, -2315, 2944),
        ],
    ),
];

#[test]
fn f34_artillery_impact_times_across_weapon_streams() {
    for (seed, expected) in ARTILLERY_STREAMS {
        let (mut w, gun, target) = artillery_duel(seed);
        let mut launches = 0;
        let mut detonations = Vec::new();
        for tick in 1..=3000 {
            let ev = if tick == 1 {
                w.step(&[attack(gun, target)])
            } else {
                w.step(&[])
            };
            for shot in ev.shots.iter().filter(|s| s.shooter == gun) {
                let (dx, dy, _) = expected[launches];
                let offset = Vec2Fx::new(Fixed::from_ratio(dx, 2000), Fixed::from_ratio(dy, 2000));
                assert_eq!(
                    shot.target_pos,
                    px(660, 600) + offset,
                    "seed {seed} shot {launches}"
                );
                launches += 1;
            }
            for fx in ev.visual_effects {
                if matches!(fx.kind, rw_sim::VisualEffectKind::Explosion { .. }) {
                    detonations.push(tick);
                }
            }
        }
        assert_eq!(launches, expected.len());
        assert_eq!(
            detonations,
            expected.map(|(_, _, tick)| tick),
            "seed {seed}"
        );
    }
}

#[test]
fn f34_artillery_scatter_and_release_intervals() {
    let (mut w, gun, target) = artillery_duel(123);
    let expected = [
        (65015, 57165),
        (64440, 60190),
        (66265, 59615),
        (64490, 61440),
        (65115, 59665),
        (68140, 60290),
        (67565, 57315),
        (63390, 62740),
        (67615, 58565),
        (68240, 62790),
        (65265, 57415),
        (64690, 60440),
        (66515, 59865),
    ];
    let mut count = 0;
    for tick in 1..=3000 {
        let ev = if tick == 1 {
            w.step(&[attack(gun, target)])
        } else {
            w.step(&[])
        };
        for shot in ev.shots.iter().filter(|s| s.shooter == gun) {
            assert_eq!(tick, 1 + 240 * count);
            let (x, y) = expected[count];
            let aim = Vec2Fx::new(Fixed::from_ratio(x, 2000), Fixed::from_ratio(y, 2000));
            assert!(
                shot.target_pos.distance(aim) <= Fixed::from_raw(2),
                "shot {count} aimed at {:?}",
                shot.target_pos
            );
            assert_eq!(
                w.projectiles()
                    .get(shot.projectile.unwrap())
                    .unwrap()
                    .target_pos,
                shot.target_pos
            );
            count += 1;
            assert_eq!(
                w.unit(gun).unwrap().rng_counter,
                i32::try_from(count).unwrap() * 5
            );
        }
    }
    assert_eq!(count, expected.len());
}

#[test]
fn f34_artillery_detonations_and_fractional_factory_damage() {
    let (mut w, gun, target) = artillery_duel(123);
    let expected = [
        (64, 643.665_7, 587.794, 1_148.250_7),
        (303, 639.765_14, 618.772_2, 1_109.320_2),
        (545, 646.547_55, 578.345_03, 1_066.641_5),
        (784, 643.026_8, 621.318_4, 1_027.085_9),
        (1026, 650.255_2, 580.724_9, 977.483_1),
        (1271, 668.228_76, 588.004_5, 915.343_75),
        (1514, 677.650_15, 583.151_37, 870.723_14),
        (1742, 636.433_6, 614.366, 831.789_73),
        (1991, 667.186_34, 573.754_94, 792.165_1),
        (2237, 686.522, 640.77, 792.165_1),
        (2469, 658.650_27, 564.151_73, 767.940_5),
        (2703, 640.454_4, 595.430_24, 715.625_24),
        (2952, 671.610_3, 614.567_75, 660.742_43),
    ];
    let mut impacts = 0;
    let mut hits = vec![];
    let mut last_hp = 1200.0;
    for tick in 1..=3000 {
        let ev = if tick == 1 {
            w.step(&[attack(gun, target)])
        } else {
            w.step(&[])
        };
        if tick == 1 {
            let shot = &ev.shots[0];
            let shell = w.projectiles().get(shot.projectile.unwrap()).unwrap();
            assert!((shot.origin.distance(px(400, 600)).to_f64() * 20. - 20.).abs() < 0.001);
            assert_eq!(shell.remaining_ticks, 149);
            assert!((shell.pos.x.to_f64() * 20. - 423.494_87).abs() < 0.001);
            assert!((shell.pos.y.to_f64() * 20. - 599.833_86).abs() < 0.001);
            assert!((shell.altitude.to_f64() * 20. - 1.004_24).abs() < 0.001);
        }
        let factory = w.unit(target).unwrap();
        let hp = f64::from(factory.hp)
            + f64::from(i32::try_from(factory.hp_heal_accum).unwrap())
                / f64::from(i32::try_from(rw_sim::FRACTIONAL_ACCUM_UNIT).unwrap());
        if (last_hp - hp).abs() > f64::EPSILON {
            hits.push(tick);
            last_hp = hp;
        }
        for fx in ev.visual_effects {
            if let rw_sim::VisualEffectKind::Explosion { pos, .. } = fx.kind {
                let (contact, x, y, remaining) = expected[impacts];
                assert_eq!(tick, contact);
                assert!(
                    (pos.x.to_f64() * 20. - x).abs() < 0.001,
                    "tick {tick} at {pos:?}"
                );
                assert!(
                    (pos.y.to_f64() * 20. - y).abs() < 0.001,
                    "tick {tick} at {pos:?}"
                );
                assert!((hp - remaining).abs() < 0.000_1, "tick {tick} left {hp} HP");
                impacts += 1;
            }
        }
        if tick == 300 {
            assert!((hp - 1_148.250_7).abs() < 0.000_1, "tick 300 left {hp} HP");
        }
    }
    assert_eq!(impacts, expected.len());
    assert_eq!(
        hits,
        [
            64, 303, 545, 784, 1026, 1271, 1514, 1742, 1991, 2469, 2703, 2952
        ]
    );
    assert!(
        (last_hp - 660.742_43).abs() < 0.000_1,
        "tick 3000 left {last_hp} HP"
    );
}

fn spider_duel(damage: i32, splash: bool, ordered: bool) -> (SimWorld, UnitId) {
    let mut registry = Arc::clone(core());
    let cannon = registry
        .weapon_by_code_name("tank_cannon")
        .expect("tank cannon");
    assert_eq!(cannon.damage, 25);
    if damage != cannon.damage || splash {
        let id = cannon.id;
        let shell = Arc::make_mut(&mut registry)
            .weapons
            .iter_mut()
            .find(|w| w.id == id)
            .expect("tank cannon");
        shell.damage = damage;
        if splash {
            shell.splash_radius = Fixed::ONE;
            shell.traits.area_damage_no_falloff = Some(true);
        }
    }
    let mut w = scene(registry, MapData::flat_industrial(80, 80));
    spawn(&mut w, 0, "command_center", px(100, 100));
    spawn(&mut w, 1, "command_center", px(100, 1480));
    let spider = spawn(&mut w, 1, "modular_spider", px(520, 410));
    w.step_ticks(20);
    w.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![spider],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::ModularSlotAction {
                unit: spider,
                slot_index: 4,
                action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
            },
        },
    ]);
    w.step_ticks(1003);
    let parent = w.unit(spider).expect("live spider");
    assert_eq!(parent.modular_slots[4].hp, 1000);
    assert_eq!(parent.turrets.len(), 1);
    let aim = if ordered {
        parent.pos
    } else {
        parent.modular_slot_world_pos(4)
    };
    let gun = spawn(&mut w, 0, "tank", px(400, 400));
    let release = if ordered {
        w.step(&[attack(gun, spider)])
    } else {
        w.step(&[])
    };
    let shot = &release.shots[0];
    let offset = if ordered { px(-18, -6) } else { px(-4, -2) };
    assert_eq!(shot.target_unit, Some(spider));
    assert_eq!(shot.target_pos, aim + offset);
    let p = w
        .projectiles()
        .get(shot.projectile.expect("shell ID"))
        .expect("live shell");
    assert_eq!(p.target_slot, (!ordered).then_some(4));
    assert_eq!(p.splash_radius > Fixed::ZERO, splash);
    let (x, y, tick) = if ordered {
        (424.991_97, 400.569_4, if damage == 25 { 7 } else { 17 })
    } else {
        (424.996_1, 399.560_9, 16)
    };
    assert!((p.pos.x.to_f64() * 20.0 - x).abs() < 0.01, "{:?}", p.pos);
    assert!((p.pos.y.to_f64() * 20.0 - y).abs() < 0.01, "{:?}", p.pos);
    for _ in 2..tick {
        assert_eq!(w.step(&[]).damages, []);
    }
    let hit = w
        .step(&[])
        .damages
        .into_iter()
        .find(|d| d.target == spider)
        .expect("shell struck spider");
    assert_eq!(hit.shield_damage, damage.min(5000));
    assert_eq!(hit.hull_damage, (damage - 5000).max(0));
    (w, spider)
}

#[test]
fn f7_stock_round_hits_the_shield_before_the_parent_hull() {
    for ordered in [true, false] {
        let (w, id) = spider_duel(25, false, ordered);
        let u = w.unit(id).unwrap();
        assert_eq!((u.shield, u.hp, u.modular_slots[4].hp), (4975, 10000, 1000));
    }
}

#[test]
fn f7_direct_parent_and_mount_hits_use_different_hulls() {
    for ordered in [true, false] {
        let (w, id) = spider_duel(5949, false, ordered);
        let u = w.unit(id).unwrap();
        let expected = if ordered {
            (0, 9051, 1000)
        } else {
            (0, 10000, 51)
        };
        assert_eq!((u.shield, u.hp, u.modular_slots[4].hp), expected);
    }
}

#[test]
fn f7_splash_can_reach_a_mount_outside_the_hull_query_and_remove_it() {
    for splash in [true, false] {
        let (w, id) = spider_duel(6450, splash, false);
        let u = w.unit(id).unwrap();
        assert_eq!((u.shield, u.hp), (0, 10000));
        assert!(!u.modular_slots[4].is_occupied());
        assert!(!u.modular_slot_work[4].completed);
        assert_eq!(u.modular_slots_used, 0);
        assert_eq!(u.turrets.len(), 0);
    }
}

struct LethalHit(UnitId);

impl ModEventSink for LethalHit {
    fn on_tick(&mut self, _view: &SimWorldView<'_>, _tick: Tick, mutations: &mut Vec<ModMutation>) {
        mutations.push(ModMutation::DealDamage {
            target: self.0,
            amount: 10000,
            shield_pierce_pct: 0,
            source: None,
        });
    }
}

#[test]
fn f15_only_falling_experimental_carriers_delay_cargo_death() {
    for (name, sandbox) in [
        ("flying_fortress", false),
        ("flying_fortress", true),
        ("support_hovertank", false),
        ("support_hovertank", true),
        ("dropship", false),
        ("landing_craft", false),
    ] {
        let mut w = world();
        let carrier = spawn(&mut w, 0, name, px(400, 600));
        let tank = spawn(&mut w, 0, "tank", px(415, 600));
        let builder = spawn(&mut w, 0, "builder", px(385, 600));
        let load = order(PlayerCommand::LoadTransport {
            transport: carrier,
            passengers: vec![tank, builder],
        });
        let ev = if sandbox {
            w.step(&[load]);
            assert_eq!(w.unit(carrier).unwrap().passengers.len(), 2);
            w.step(&[SimCommand::SandboxDestroyUnit { unit: carrier }])
        } else {
            w.step_with_hooks(&[load], Some(&mut LethalHit(carrier)))
        };
        assert!(w.unit(carrier).is_none());
        if matches!(name, "flying_fortress" | "support_hovertank") && !sandbox {
            assert_eq!(ev.deaths.len(), 1);
            for tick in 1..=3 {
                let step = w.step(&[]);
                assert!(step.deaths.is_empty(), "tick {tick}");
                for id in [tank, builder] {
                    assert_eq!(w.unit(id).unwrap().transported_by, Some(carrier));
                }
            }
            assert_eq!(w.step(&[]).deaths.len(), 2);
        } else {
            assert_eq!(ev.deaths.len(), 3, "{name}");
        }
        assert!(w.unit(tank).is_none() && w.unit(builder).is_none());
    }
}

#[test]
fn f15_cargo_survives_until_the_falling_carrier_contacts_the_ground() {
    for (kind, wait, delay) in [("flying_fortress", 18, 9), ("support_hovertank", 14, 12)] {
        let mut w = world();
        let carrier = spawn(&mut w, 0, kind, px(400, 600));
        let tank = spawn(&mut w, 0, "tank", px(415, 600));
        w.step(&[order(PlayerCommand::LoadTransport {
            transport: carrier,
            passengers: vec![tank],
        })]);
        w.step_ticks(wait);
        let altitude = w.unit(carrier).unwrap().altitude;
        if kind == "flying_fortress" {
            assert_eq!(altitude, Fixed::from_ratio(2, 20));
        } else {
            assert!((altitude.to_f64() * 20.0 - 3.3).abs() < 0.001);
        }
        w.step_with_hooks(&[], Some(&mut LethalHit(carrier)));
        assert!(w.unit(carrier).is_none());
        for tick in 1..delay {
            assert_eq!(w.step(&[]).deaths, [], "{kind} at +{tick}");
            assert_eq!(w.unit(tank).unwrap().transported_by, Some(carrier));
        }
        assert_eq!(w.step(&[]).deaths.len(), 1);
        assert!(w.unit(tank).is_none());
    }
}

fn transform(mech: UnitId) -> SimCommand {
    order(PlayerCommand::UseAbility {
        units: vec![mech],
        ability: core()
            .ability_by_code_name("flying_mech_transform")
            .expect("transform action")
            .id,
        target_point: None,
        target_unit: None,
    })
}

#[test]
fn f58_rifle_ready_on_conversion_before_leaving_surface_targeting() {
    let mut w = world();
    let mech = spawn(&mut w, 0, "flying_mech", px(400, 600));
    w.step(&[transform(mech)]);
    w.step_ticks(110);
    let tank = tank_facing(&mut w, 1, px(520, 600), AngleFx::HALF_TURN);
    let response = SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::AttackTarget {
            units: vec![tank],
            target: mech,
            queued: false,
        },
    };
    let shots = w.step(&[attack(mech, tank), response]).shots;
    assert_eq!(w.unit(mech).unwrap().move_domain, MoveDomain::Air);
    assert!(shots.iter().any(|s| s.shooter == mech));
    assert!(shots.iter().any(|s| s.shooter == tank));
    w.step_ticks(17);
    assert_eq!(w.unit(tank).unwrap().turrets[0].target, Some(mech));
    w.step_tick();
    assert_eq!(w.unit(tank).unwrap().turrets[0].target, None);
}

#[test]
fn f58_transform_climb_fly_across_obstacles_fire_and_land() {
    let mut map = MapData::flat_industrial(80, 80);
    for y in 0..80 {
        for x in 23..28 {
            map.set_tile(
                TilePos::new(x, y),
                if x < 26 {
                    TerrainKind::DeepWater
                } else {
                    TerrainKind::MegastructureCliff
                },
            );
        }
    }
    let mut w = scene(Arc::clone(core()), map);
    let mech = spawn(&mut w, 0, "flying_mech", px(400, 600));
    w.step(&[transform(mech)]);
    w.step_ticks(110);
    let u = w.unit(mech).unwrap();
    assert_eq!(
        (u.move_domain, u.altitude, u.transform_ticks),
        (MoveDomain::Land, Fixed::ZERO, 1)
    );
    for (tick, height) in [
        (112, 0.24),
        (120, 1.99503),
        (130, 4.18412),
        (160, 14.06985),
        (200, 26.96643),
        (500, 36.27188),
    ] {
        w.step_ticks(tick - w.tick().0);
        let u = w.unit(mech).unwrap();
        assert_eq!(u.move_domain, MoveDomain::Air);
        assert_eq!(u.turn_rate_per_tick, AngleFx::from_degrees_int(7).to_raw());
        assert_eq!(u.move_speed, Fixed::from_int(6));
        assert!(
            (u.altitude.to_f64() * 20. - height).abs() < 0.005,
            "tick {tick} height {}",
            u.altitude.to_f64() * 20.
        );
    }
    w.step(&[order(PlayerCommand::Move {
        order_id: OrderId(1),
        units: vec![mech],
        destination: px(720, 600),
        policy: RoutePolicy::Direct,
        queued: false,
    })]);
    let mut crossed = [false; 2];
    for _ in 0..240 {
        let x = w.unit(mech).unwrap().pos.x.to_int_floor();
        if (23..28).contains(&x) {
            let i = usize::from(x >= 26);
            if !crossed[i] {
                crossed[i] = true;
                assert_eq!(w.step(&[transform(mech)]).abilities.len(), 0);
                continue;
            }
        }
        w.step_tick();
    }
    assert_eq!(crossed, [true, true]);
    assert!(w.unit(mech).unwrap().pos.x > Fixed::from_int(34));
    let target = spawn(&mut w, 1, "land_factory_t1", px(940, 600));
    let mut launches = vec![];
    for tick in 1..=62 {
        let ev = if tick == 1 {
            w.step(&[attack(mech, target)])
        } else {
            w.step(&[])
        };
        for shot in ev.shots {
            assert_eq!(
                shot.weapon,
                core().weapon_by_code_name("flying_mech_rifle").unwrap().id
            );
            launches.push(tick);
        }
    }
    assert_eq!(launches, [1, 21, 41, 61]);
    assert!(w.unit(target).unwrap().hp < 1200);
    assert_eq!(w.step(&[transform(mech)]).abilities.len(), 1);
    w.step_ticks(110);
    assert_eq!(w.unit(mech).unwrap().move_domain, MoveDomain::Air);
    w.step_tick();
    assert_eq!(w.unit(mech).unwrap().move_domain, MoveDomain::Land);
    assert_eq!(
        w.unit(mech).unwrap().turn_rate_per_tick,
        AngleFx::from_degrees_int(5).to_raw()
    );
    assert!(w.unit(mech).unwrap().altitude > Fixed::ONE);
    w.step_ticks(60);
    assert_eq!(w.unit(mech).unwrap().altitude, Fixed::ZERO);
}
