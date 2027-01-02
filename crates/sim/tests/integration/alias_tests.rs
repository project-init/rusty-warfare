//! Exercise live orders and projectiles with independent aliases, holding numeric IDs fixed.

#![expect(
    clippy::expect_used,
    reason = "the core fixtures and trial spawns must be valid"
)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, Fixed, MatchConfig, MoveDomain, OrderId, PlayerCommand, PlayerId, RoutePolicy,
    TeamId, TerrainKind, UnitTypeId, Vec2Fx, WeaponBattery, WeaponId,
};

fn core() -> &'static Arc<BakedRegistry> {
    static CORE: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    CORE.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("core pack")
                .registry,
        )
    })
}

fn unit(name: &str) -> UnitTypeId {
    core().unit_by_code_name(name).expect("core unit").id
}

#[derive(Clone, Copy, Debug)]
enum Trial {
    Move,
    Contact(UnitTypeId, i16),
    Load(UnitTypeId),
    Attack(UnitTypeId),
}

fn setup(
    registry: &Arc<BakedRegistry>,
    actor: UnitTypeId,
    trial: Trial,
    reverse: bool,
) -> (SimWorld, Vec<SimCommand>) {
    let seed = if reverse { 31_821 } else { 497_121 };
    let mut cfg = MatchConfig::default_skirmish(seed, "aliases");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let terrain =
        if reverse && registry.unit(actor).expect("trial actor").move_domain == MoveDomain::Naval {
            TerrainKind::DeepWater
        } else {
            TerrainKind::IndustrialFloor
        };
    let mut w = SimWorld::with_world(
        MapData::new(52, 52, terrain),
        Arc::clone(registry),
        seed,
        2,
        cfg,
    );
    let (other, team, distance) = match trial {
        Trial::Move => (None, 0, 0),
        Trial::Attack(target) => (Some(target), 1, 6),
        Trial::Contact(partner, d) => (Some(partner), 0, d),
        Trial::Load(transport) => (Some(transport), 0, 6),
    };
    let start = if reverse {
        Vec2Fx::from_ints(27, 21)
    } else if matches!(trial, Trial::Contact(..) | Trial::Load(_)) {
        Vec2Fx::from_ints(20, 20)
    } else {
        Vec2Fx::from_ints(19, 17)
    };
    let spawn_other = |world: &mut SimWorld| {
        other.map(|ty| {
            let pos = start + Vec2Fx::from_ints(0, distance);
            // Weapon cadence fixtures start with a valid airborne target.
            if matches!(trial, Trial::Attack(_))
                && registry.unit(ty).expect("trial target").move_domain == MoveDomain::Air
            {
                // Keep the airborne target on its original loitering course
                // at 150 px throughout the projectile flight.
                let mut rules = world.work_rules(ty);
                if let Some(lift) = &mut rules.lift {
                    lift.speed = Some(0.0);
                    lift.only_idle = false;
                }
                world.set_work_rules(ty, rules);
                world.spawn_airborne_unit(
                    TeamId(team),
                    ty,
                    pos,
                    rw_types::Fixed::from_ratio(150, 20),
                )
            } else {
                world.spawn_unit(TeamId(team), ty, pos)
            }
            .expect("partner spawn")
        })
    };
    let partner = if reverse { spawn_other(&mut w) } else { None };
    let id = w.spawn_unit(TeamId(0), actor, start).expect("actor spawn");
    let partner = partner.or_else(|| spawn_other(&mut w));
    let command = match trial {
        Trial::Move => PlayerCommand::Move {
            units: vec![id],
            order_id: OrderId(1),
            destination: start + Vec2Fx::from_ints(0, 22),
            policy: RoutePolicy::Direct,
            queued: false,
        },
        Trial::Contact(..) => return (w, vec![]),
        Trial::Load(_) => PlayerCommand::LoadTransport {
            transport: partner.expect("transport"),
            passengers: vec![id],
        },
        Trial::Attack(_) => PlayerCommand::AttackTarget {
            units: vec![id],
            target: partner.expect("attack target"),
            queued: false,
        },
    };
    (
        w,
        vec![SimCommand::Player {
            player: PlayerId(0),
            command,
        }],
    )
}

fn compare(
    base: &Arc<BakedRegistry>,
    actor: UnitTypeId,
    trial: Trial,
    weapon: Option<WeaponId>,
    reverse: bool,
) {
    let mut alias = Arc::clone(base);
    let changed = Arc::make_mut(&mut alias);
    if let Some(id) = weapon {
        changed
            .weapons
            .iter_mut()
            .find(|w| w.id == id)
            .expect("mounted weapon")
            .code_name = format!("arsenal:launcher_{}", id.0);
    } else {
        changed
            .units
            .iter_mut()
            .find(|u| u.id == actor)
            .expect("actor")
            .code_name = format!("fleet:hull_{}", actor.0);
    }
    let (mut stock, mut orders) = setup(base, actor, trial, reverse);
    let (mut renamed, _) = setup(&alias, actor, trial, reverse);
    let ticks = if matches!(trial, Trial::Contact(..) | Trial::Load(_)) {
        400
    } else {
        240
    };
    let label = format!("{actor:?} {weapon:?} {trial:?} reversed={reverse}");
    for tick in 1..=ticks {
        // All muzzle and impact coordinates, target changes, damage, deaths and intercepts.
        assert_eq!(
            stock.step(&orders),
            renamed.step(&orders),
            "{label} tick {tick}"
        );
        orders.clear();
        let states = |world: &SimWorld| {
            world
                .units()
                .dense_slice()
                .iter()
                .map(|u| {
                    (
                        u.id,
                        u.pos,
                        u.heading,
                        u.altitude,
                        u.hp_f32_bits(),
                        u.shield,
                        u.is_embarked(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(states(&stock), states(&renamed), "{label} tick {tick}");
    }
    assert_eq!(stock.checksums(), renamed.checksums(), "{label}");
}

#[test]
fn mobile_units_keep_their_course_contact_and_boarding_under_aliases() {
    let mut counts = [0; 3];
    for u in core().units.iter().filter(|u| u.move_speed > Fixed::ZERO) {
        for reverse in [false, true] {
            for trial in [
                Trial::Move,
                Trial::Contact(unit("tank"), 1),
                Trial::Contact(unit("heavy_tank"), 0),
                Trial::Load(unit("landing_craft")),
                Trial::Load(unit("dropship")),
            ] {
                compare(core(), u.id, trial, None, reverse);
                if !reverse {
                    counts[match trial {
                        Trial::Move => 0,
                        Trial::Contact(..) => 1,
                        _ => 2,
                    }] += 1;
                }
            }
        }
    }
    assert_eq!(counts, [72, 144, 144]);
}

#[test]
fn every_direct_mount_keeps_its_launches_impacts_and_damage_under_either_alias() {
    let mut attacks = 0;
    let mut referenced = std::collections::BTreeSet::new();
    for u in &core().units {
        for &id in &u.weapons {
            referenced.insert(id);
            for target in [unit("land_factory_t1"), unit("bomber")] {
                let trial = Trial::Attack(target);
                compare(core(), u.id, trial, Some(id), false);
                compare(core(), u.id, trial, None, false);
                attacks += 1;
            }
        }
    }
    assert_eq!((referenced.len(), attacks), (93, 186));
}

#[test]
fn stock_mounts_keep_their_firing_ticks_and_target_hp() {
    let factory = unit("land_factory_t1");
    let bomber = unit("bomber");
    let check = |owner, target, ticks: &[u32], hp| {
        let (mut w, mut orders) = setup(core(), unit(owner), Trial::Attack(target), false);
        let shooter = w.units().dense_slice()[0].id;
        let victim = w.units().dense_slice()[1].id;
        let mut shots = Vec::new();
        let mut health = Vec::new();
        for t in 1..=240 {
            let events = w.step(&orders);
            orders.clear();
            shots.extend(
                events
                    .shots
                    .iter()
                    .filter(|s| s.shooter == shooter)
                    .map(|_| t),
            );
            if t == 120 || t == 240 {
                health.push(w.unit(victim).map_or(0, |u| u.hp));
            }
        }
        assert_eq!(shots, ticks, "{owner} vs {target:?}");
        assert_eq!(health, hp, "{owner} vs {target:?}");
    };
    check("aa_missile_tank", bomber, &[34, 47], [2771, 2783]);
    check("experimental_tank", bomber, &[28, 43, 233], [2883, 2895]);
    check(
        "experimental_tank",
        factory,
        &[59, 93, 111, 134, 219],
        [1053, 822],
    );
    check(
        "flying_mech",
        factory,
        &[33, 53, 73, 93, 113, 133, 153, 173, 193, 213, 233],
        [650, 0],
    );
    check(
        "flying_mech",
        bomber,
        &[33, 53, 73, 93, 113, 133, 153, 173, 193, 213, 233],
        [2567, 1919],
    );
    check("heavy_missile_ship", factory, &[3, 23, 43, 63], [306, 306]);
    check("heavy_missile_ship", bomber, &[3, 23, 43, 63], [2266, 2032]);
    check("tank", factory, &[22, 97, 172], [1150, 1125]);
}

#[test]
fn changing_geometry_acceleration_and_stagger_affects_live_shots_with_either_name() {
    let trial = Trial::Attack(unit("land_factory_t1"));
    let shot = |reg: &Arc<BakedRegistry>| {
        let (mut world, mut orders) = setup(reg, unit("tank"), trial, false);
        (1..=120)
            .find_map(|tick| {
                let events = world.step(&orders);
                orders.clear();
                events.shots.first().map(|s| (tick, s.origin))
            })
            .unwrap()
    };
    let mut edited = Arc::clone(core());
    let id = core().weapon_by_code_name("tank_cannon").unwrap().id;
    let set = |reg: &mut Arc<BakedRegistry>, barrel_px, aim_accel_tenths| {
        Arc::make_mut(reg)
            .weapons
            .iter_mut()
            .find(|w| w.id == id)
            .unwrap()
            .traits
            .battery = Some(WeaponBattery::Accelerating {
            barrel_px,
            aim_accel_tenths,
        });
    };
    let original = shot(core());
    set(&mut edited, 9, 10);
    let shorter = shot(&edited);
    assert_eq!(original.0, shorter.0);
    assert_ne!(original.1, shorter.1);
    set(&mut edited, 9, 5);
    assert!(shot(&edited).0 > shorter.0);
    compare(&edited, unit("tank"), trial, Some(id), false);
    let id = core()
        .weapon_by_code_name("aa_missile_tank_sam")
        .unwrap()
        .id;
    let actor = unit("aa_missile_tank");
    Arc::make_mut(&mut edited)
        .units
        .iter_mut()
        .find(|u| u.id == actor)
        .unwrap()
        .traits
        .turrets[2]
        .warmup_ticks = Some(23);
    let trial = Trial::Attack(unit("bomber"));
    let (mut world, mut orders) = setup(&edited, actor, trial, false);
    let launches: Vec<_> = (1..=100)
        .filter(|_| {
            let events = world.step(&orders);
            orders.clear();
            events.shots.iter().any(|s| s.weapon == id)
        })
        .collect();
    assert_eq!(launches, [34, 55]);
    compare(&edited, actor, trial, Some(id), false);
    compare(&edited, actor, trial, None, false);
}

#[test]
fn authored_drive_contact_and_boarding_edits_survive_a_rename() {
    for (actor, trial) in [
        (unit("tank"), Trial::Move),
        (unit("heavy_tank"), Trial::Contact(unit("tank"), 1)),
        (unit("builder"), Trial::Load(unit("dropship"))),
    ] {
        let mut edited = Arc::clone(core());
        let u = Arc::make_mut(&mut edited)
            .units
            .iter_mut()
            .find(|u| u.id == actor)
            .unwrap();
        if matches!(trial, Trial::Contact(..)) {
            u.traits.contact_mass = Some(1.0);
        } else {
            u.traits.steering_model = Some(rw_types::SteeringModel::Standard);
        }
        let sample = |reg| {
            let (mut w, orders) = setup(reg, actor, trial, false);
            w.step(&orders);
            (2..=200)
                .map(|_| {
                    w.step(&[]);
                    let actor = &w.units().dense_slice()[0];
                    (actor.pos, actor.heading, actor.is_embarked())
                })
                .collect::<Vec<_>>()
        };
        assert!(sample(core()) != sample(&edited), "{trial:?}");
        compare(&edited, actor, trial, None, false);
    }
}
