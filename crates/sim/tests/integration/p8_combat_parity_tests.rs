//! Combat timing and health boundaries at 60 updates per second.
#![expect(clippy::expect_used, reason = "fixture setup must succeed")]

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, OrderId, PlayerCommand, PlayerId, ProjectileKind,
    RoutePolicy, Stance, TeamId, UnitId, Vec2Fx,
};
use std::{
    path::Path,
    sync::{Arc, OnceLock},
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

fn px(x: i64, y: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20))
}

fn spawn(w: &mut SimWorld, team: u8, name: &str, x: i64, y: i64) -> UnitId {
    let id = core().unit_by_code_name(name).expect("core unit").id;
    w.spawn_unit(TeamId(team), id, px(x, y))
        .expect("spawn unit")
}

fn scene() -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(123, "combat_boundaries");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 1_000_000;
    cfg.nukes_enabled = true;
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(80, 80),
        Arc::clone(core()),
        123,
        3,
        cfg,
    );
    spawn(&mut w, 0, "command_center", 100, 100);
    spawn(&mut w, 1, "command_center", 100, 1480);
    w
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

fn stock(unit: UnitId) -> SimCommand {
    SimCommand::SandboxStockpileOrdnance { unit, count: 1 }
}

fn launch(silo: UnitId) -> SimCommand {
    order(PlayerCommand::LaunchNuke {
        silo,
        target: px(740, 600),
    })
}

#[test]
fn f9_first_eligible_launcher_claims_the_warhead_across_teams() {
    for team in [1, 2] {
        for (x, clear) in [(660, 390), (800, 398), (940, 410), (440, 395)] {
            for reverse in [false, true] {
                let mut w = scene();
                let silo = spawn(&mut w, 0, "nuke_launcher", 340, 600);
                let other_x = if x == 660 { 800 } else { 660 };
                let mut positions = [(1, x, 400), (team, other_x, 350)];
                if reverse {
                    positions.reverse();
                }
                let [first, second] =
                    positions.map(|(owner, x, y)| spawn(&mut w, owner, "anti_nuke_defense", x, y));
                w.step(&[stock(silo), stock(first), stock(second)]);
                w.step(&[launch(silo)]);
                w.step_ticks(275);
                assert_eq!(w.projectiles().len(), 1);
                assert_eq!(w.unit(first).unwrap().stored_anti_nukes, 1);
                w.step_tick();
                assert_eq!(w.projectiles().len(), 2);
                assert_eq!(w.unit(first).unwrap().stored_anti_nukes, 0);
                let missile = w
                    .projectiles()
                    .dense_slice()
                    .iter()
                    .find(|p| p.kind == ProjectileKind::AntiNuke)
                    .unwrap();
                assert_eq!((missile.source, missile.age_ticks()), (first, 1));
                let expected = if reverse {
                    if other_x == 800 { 404 } else { 397 }
                } else {
                    clear
                };
                for tick in 278..=expected {
                    let ev = w.step(&[]);
                    assert_eq!(ev.nuke_detonations, []);
                    assert_eq!(w.unit(second).unwrap().stored_anti_nukes, 1);
                    assert_eq!(
                        ev.intercepts.len(),
                        usize::from(tick == expected),
                        "{positions:?} at {tick}"
                    );
                    assert_eq!(w.projectiles().len(), if tick == expected { 0 } else { 2 });
                }
            }
        }
    }
}

#[test]
fn f9_packed_removal_and_slot_reuse_preserve_launcher_priority() {
    for reuse in [false, true] {
        let mut w = scene();
        let silo = spawn(&mut w, 0, "nuke_launcher", 340, 600);
        let filler = spawn(&mut w, 1, "land_factory_t1", 1200, 400);
        let older = spawn(&mut w, 1, "anti_nuke_defense", 940, 400);
        let remove = SimCommand::SandboxDestroyUnit { unit: filler };
        let newer = if reuse {
            w.step(&[remove]);
            let id = spawn(&mut w, 1, "anti_nuke_defense", 660, 350);
            assert_eq!(id.index, filler.index);
            id
        } else {
            let id = spawn(&mut w, 1, "anti_nuke_defense", 660, 350);
            w.step(&[remove]);
            let packed: Vec<_> = w
                .units()
                .dense_slice()
                .iter()
                .filter(|u| u.id == older || u.id == id)
                .map(|u| u.id)
                .collect();
            assert_eq!(packed, [id, older]);
            id
        };
        w.step(&[stock(silo), stock(older), stock(newer)]);
        w.step(&[launch(silo)]);
        w.step_ticks(276);
        assert_eq!(w.unit(older).unwrap().stored_anti_nukes, 0);
        assert_eq!(w.unit(newer).unwrap().stored_anti_nukes, 1);
    }
}

#[test]
fn f8_only_live_warheads_enter_the_projectile_list() {
    let mut w = scene();
    let silo = spawn(&mut w, 0, "nuke_launcher", 340, 600);
    let factory = spawn(&mut w, 1, "land_factory_t1", 740, 850);
    // T07: Multiple launches are allowed when ammo is available; stock 1 warhead so a repeat
    // request on tick 209 is rejected for zero ammo while verifying the exact F8 warhead lifecycle.
    w.step(&[stock(silo)]);
    for tick in 1..210 {
        let ev = if tick == 1 || tick == 209 {
            w.step(&[launch(silo)])
        } else {
            w.step(&[])
        };
        assert!(w.projectiles().is_empty() && ev.shots.is_empty());
        let silo = w.unit(silo).unwrap();
        assert_eq!(silo.stored_nukes, 0);
        let prep = silo.pending_nuke_launch.unwrap();
        assert_eq!(
            (prep.ticks_remaining, prep.target),
            (210 - tick, px(740, 600))
        );
    }
    let release = w.step(&[]);
    assert!(w.unit(silo).unwrap().pending_nuke_launch.is_none());
    assert_eq!(release.shots.len(), 1);
    let id = release.shots[0].projectile.unwrap();
    let warhead = w.projectiles().get(id).unwrap();
    assert_eq!(
        (warhead.age_ticks(), warhead.kind),
        (1, ProjectileKind::Nuke)
    );
    assert!((warhead.pos.x.to_f64() * 20. - 339.998).abs() < 0.001);
    assert!((warhead.pos.y.to_f64() * 20. - 604.).abs() < 0.001);
    for tick in 211..=558 {
        let ev = w.step(&[]);
        assert_eq!(ev.nuke_detonations.len(), usize::from(tick == 485));
        assert!(w.projectiles().get(id).is_some());
        assert_eq!(w.unit(factory).unwrap().hp, 1200);
    }
    w.step_tick();
    assert!(w.projectiles().is_empty());
    assert_eq!(w.unit(factory).unwrap().hp, 660);
}

#[test]
fn f23_expanding_front_reaches_each_distance_once() {
    for (distance, hit, hp) in [
        (0, 485, 0.0_f32),
        (40, 496, 0.),
        (80, 508, 0.),
        (120, 520, 0.),
        (160, 532, 0.),
        (190, 541, 0.),
        (200, 544, 0.),
        (210, 547, 0.),
        (219, 550, 0.),
        (220, 550, 12.),
        (221, 551, 33.600_098),
        (225, 552, 119.999_88),
        (240, 556, 443.999_94),
        (249, 559, 638.399_96),
        (250, 559, 660.),
        (251, 0, 1200.),
        (260, 0, 1200.),
        (280, 0, 1200.),
    ] {
        let mut w = scene();
        let silo = spawn(&mut w, 0, "nuke_launcher", 340, 600);
        let factory = spawn(&mut w, 1, "land_factory_t1", 740, 600 + distance);
        w.step(&[stock(silo)]);
        w.step(&[launch(silo)]);
        w.step_ticks(483);
        for tick in 485..=600 {
            let ev = w.step(&[]);
            assert_eq!(
                ev.damages.iter().filter(|d| d.target == factory).count(),
                usize::from(tick == hit),
                "{distance} px at {tick}"
            );
            let expected = if tick < hit { 1200.0 } else { hp };
            let actual = w.unit(factory).map_or(0, rw_sim::UnitState::hp_f32_bits);
            assert_eq!(
                actual,
                expected.to_bits(),
                "{distance} px at {tick} left {} HP",
                f32::from_bits(actual)
            );
            assert_eq!(w.unit(factory).is_none(), expected == 0.0);
        }
    }
}

#[test]
fn f27_beam_rounds_each_ramp_step_and_hull_subtraction() {
    let controls = [
        (100_i16, 49_i16),
        (113, 53),
        (114, 54),
        (115, 54),
        (205, 79),
        (1200, 254),
    ];
    let sweep = (0..29).map(|i| (665 + 19 * i, 169 + 3 * i));
    for (life, death) in controls.into_iter().chain(sweep) {
        let mut w = scene();
        let shooter = spawn(&mut w, 0, "shielded_hovertank", 400, 600);
        let target = spawn(&mut w, 1, "land_factory_t1", 520, 600);
        let mut hp = f32::from(life);
        for tick in 1..=death {
            if tick == 1 {
                w.step(&[
                    SimCommand::SandboxSetHealth {
                        unit: target,
                        hp: i32::from(life),
                        shield: None,
                    },
                    attack(shooter, target),
                ]);
            } else {
                w.step_tick();
            }
            if tick == death {
                assert!(w.unit(target).is_none(), "{life} HP at {tick}");
                break;
            }
            if tick >= 9 {
                let ramp = f32::from((tick + 61).min(230)) / 230.;
                hp -= (380.0 / 60.0) * ramp;
            }
            let unit = w.unit(target).expect("target still alive");
            assert_eq!(unit.hp_f32_bits(), hp.to_bits(), "{life} HP at {tick}");
            if life == 114 && tick == 53 {
                assert_eq!(unit.hp_f32_bits(), 2.861_023e-6_f32.to_bits());
                assert_eq!(unit.hp, 0);
            }
        }
    }
}

#[test]
fn f27_repair_and_interruption_preserve_fractional_hull_health() {
    let mut w = scene();
    let shooter = spawn(&mut w, 0, "shielded_hovertank", 400, 600);
    let target = spawn(&mut w, 1, "land_factory_t1", 520, 600);
    let bay = spawn(&mut w, 1, "repair_bay", 620, 600);
    w.step(&[attack(shooter, target)]);
    let mut hp = 1200.0_f32;
    for tick in 2_i16..=65 {
        if tick == 53 {
            w.step(&[order(PlayerCommand::SetStance {
                units: vec![shooter],
                stance: Stance::HoldFire,
            })]);
            // The last refresh was on update 41, so the existing beam
            // finishes its 21 updates without another discharge.
            assert_eq!(w.projectiles().len(), 1);
        } else {
            w.step_tick();
        }
        assert_eq!(w.projectiles().len(), usize::from((9..61).contains(&tick)));
        if tick >= 42 {
            assert_eq!(w.unit(bay).unwrap().sticky_repair_target, Some(target));
            hp += 0.2;
        }
        if (9..=61).contains(&tick) {
            hp -= (380.0 / 60.0) * (f32::from(tick + 61) / 230.);
        }
        assert_eq!(
            w.unit(target).unwrap().hp_f32_bits(),
            hp.to_bits(),
            "tick {tick}"
        );
    }
}

fn transforming_mech(w: &mut SimWorld) -> UnitId {
    let mech = spawn(w, 0, "flying_mech", 400, 600);
    let ability = core()
        .ability_by_code_name("flying_mech_transform")
        .expect("transform ability")
        .id;
    w.step(&[order(PlayerCommand::UseAbility {
        units: vec![mech],
        ability,
        target_point: None,
        target_unit: None,
    })]);
    w.step_ticks(110);
    mech
}

#[test]
fn f58_rifle_rotates_with_the_torso_and_tracks_a_moving_tank() {
    let mut w = scene();
    let mech = transforming_mech(&mut w);
    let tank = spawn(&mut w, 1, "tank", 400, 800);
    w.step(&[
        attack(mech, tank),
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![tank],
                destination: px(620, 800),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);
    let shot = (0..60)
        .find_map(|_| w.step(&[]).shots.into_iter().find(|s| s.shooter == mech))
        .expect("torso aligned");
    let muzzle = shot.origin - w.unit(mech).unwrap().pos;
    assert!(muzzle.y > Fixed::from_ratio(46, 20));
    assert!(muzzle.x.saturating_abs() < Fixed::ONE);
    assert!((muzzle.distance(Vec2Fx::ZERO).to_f64() * 20. - 49_f64.hypot(13.)).abs() < 0.002);
    let id = shot.projectile.unwrap();
    let target = w.unit(tank).unwrap().pos;
    let offset = w.projectiles().get(id).unwrap().target_pos - target;
    for _ in 0..5 {
        w.step_tick();
        let pos = w.unit(tank).unwrap().pos;
        assert!(pos.x > target.x);
        assert_eq!(w.projectiles().get(id).unwrap().target_pos, pos + offset);
    }
}

#[test]
fn f58_attached_rifle_reaches_the_tank_before_the_third_release() {
    for (distance, first, second, x, y) in [
        (100, 116, 136, 459.655_15, 610.780_6),
        (120, 118, 137, 459.784_67, 611.434_27),
        (150, 121, 140, 459.858_43, 611.952_1),
        (180, 124, 143, 459.889_16, 612.245_7),
        (240, 129, 148, 459.913_1, 612.557),
    ] {
        let mut w = scene();
        let mech = transforming_mech(&mut w);
        let tank = spawn(&mut w, 1, "tank", 400 + distance, 600);
        let mut releases = Vec::new();
        let mut impacts = Vec::new();
        for tick in 112..=180 {
            let ev = if tick == 112 {
                w.step(&[attack(mech, tank)])
            } else {
                w.step(&[])
            };
            for shot in ev.shots.iter().filter(|s| s.shooter == mech) {
                releases.push(tick);
                assert_eq!(shot.target_unit, Some(tank));
                let p = w.projectiles().get(shot.projectile.unwrap()).unwrap();
                assert_eq!(p.origin_pos, w.unit(mech).unwrap().turrets[0].world_pos);
                if tick == 112 {
                    assert!((p.pos.x.to_f64() * 20.0 - x).abs() < 0.001, "{distance} px");
                    assert!((p.pos.y.to_f64() * 20.0 - y).abs() < 0.001, "{distance} px");
                }
            }
            if ev.damages.iter().any(|hit| hit.target == tank) {
                impacts.push(tick);
            }
        }
        assert_eq!(impacts, [first, second], "{distance} px");
        assert_eq!(releases, [112, 132], "{distance} px");
        assert!(w.unit(tank).is_none());
    }
}
