//! Regression suite for Batch G2A flight, steering, bomber, and submarine-birth parity findings:
//! `G01, G02, G03, G06, G27, G35`.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    reason = "integration regression suite asserts exact movement, flight, and combat parity"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, FogMode, MatchConfig, PlayerCommand, PlayerId, Stance, TeamId, TerrainKind,
    TilePos, UnitTypeId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(REG.get_or_init(|| {
        Arc::new(
            rw_modding::ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("load core mods")
                .registry,
        )
    }))
}

fn unit_id(reg: &BakedRegistry, code: &str) -> UnitTypeId {
    reg.unit_by_code_name(code)
        .unwrap_or_else(|| panic!("missing unit '{code}'"))
        .id
}

fn px(x: f32, y: f32) -> Vec2Fx {
    Vec2Fx::new(
        rw_types::Fixed::from_raw(
            (f64::from(x) / 20.0 * f64::from(rw_types::Fixed::SCALE)).round() as i32,
        ),
        rw_types::Fixed::from_raw(
            (f64::from(y) / 20.0 * f64::from(rw_types::Fixed::SCALE)).round() as i32,
        ),
    )
}

fn make_world(map: MapData, seed: u64) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "batch_g2a");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 50_000;
    SimWorld::with_world(map, core_registry(), seed, 2, cfg)
}

fn deep_water_map(w: u16, h: u16) -> MapData {
    let mut map = MapData::flat_industrial(w, h);
    for y in 0..h {
        for x in 0..w {
            map.set_tile(
                TilePos::new(i32::from(x), i32::from(y)),
                TerrainKind::DeepWater,
            );
        }
    }
    map
}

#[test]
fn g01_flying_fortress_lifts_and_engages_from_grounded_start() {
    let reg = core_registry();
    let fortress_ty = unit_id(&reg, "flying_fortress");
    let factory_ty = unit_id(&reg, "land_factory_t1");

    for offset_px in [209.0_f32, 210.0, 211.0, 220.0, 250.0, 300.0, 340.0, 440.0] {
        let mut w = make_world(MapData::flat_industrial(96, 96), 101);
        let fortress = w
            .spawn_unit(TeamId(0), fortress_ty, px(1210.0, 1450.0))
            .unwrap();
        let factory = w
            .spawn_unit(TeamId(1), factory_ty, px(1210.0 + offset_px, 1450.0))
            .unwrap();
        // Let Flying Fortress settle grounded before issuing AttackTarget.
        for _ in 0..20 {
            w.step(&[]);
        }
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![fortress],
                target: factory,
                queued: false,
            },
        }]);
        let mut first_damage_tick = None;
        let mut death_tick = None;
        let start_hp = w.unit(factory).unwrap().hp;
        for t in 1..=900 {
            w.step(&[]);
            match w.unit(factory) {
                Some(f) if f.hp < start_hp && first_damage_tick.is_none() => {
                    first_damage_tick = Some(t);
                }
                None => {
                    death_tick = Some(t);
                    break;
                }
                _ => {}
            }
        }
        assert!(
            first_damage_tick.is_some(),
            "G01: Flying Fortress at +{offset_px} px must engage and damage factory"
        );
        assert!(
            death_tick.is_some(),
            "G01: Flying Fortress at +{offset_px} px must destroy factory within 900 ticks"
        );
    }
}

#[test]
fn g03_mega_tank_due_north_turns_enters_range_and_destroys_target() {
    let reg = core_registry();
    let mega_ty = unit_id(&reg, "mega_tank");
    let factory_ty = unit_id(&reg, "land_factory_t1");

    let mut w = make_world(MapData::flat_industrial(80, 80), 303);
    let mega = w.spawn_unit(TeamId(0), mega_ty, px(800.0, 800.0)).unwrap();
    let target = w
        .spawn_unit(TeamId(1), factory_ty, px(800.0, 580.0))
        .unwrap();
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![mega],
            target,
            queued: false,
        },
    }]);

    let mut first_shot_tick = None;
    let mut first_loss_tick = None;
    let mut death_tick = None;
    let start_hp = w.unit(target).unwrap().hp;
    for t in 1..=2000 {
        let ev = w.step(&[]);
        if first_shot_tick.is_none() && ev.shots.iter().any(|s| s.shooter == mega) {
            first_shot_tick = Some(t);
        }
        match w.unit(target) {
            Some(f) if f.hp < start_hp && first_loss_tick.is_none() => {
                first_loss_tick = Some(t);
            }
            None => {
                death_tick = Some(t);
                break;
            }
            _ => {}
        }
    }
    let shot = first_shot_tick.expect("G03: Mega Tank must fire");
    let death = death_tick.expect("G03: Mega Tank must destroy Land Factory");
    assert!(
        (160..=190).contains(&shot),
        "G03: Mega Tank due-north +220 px first shot expected near tick 174, got {shot}"
    );
    assert!(
        (1780..=1860).contains(&death),
        "G03: Mega Tank due-north +220 px kill expected near tick 1818, got {death}"
    );
}

#[test]
fn g06_idle_aircraft_stay_stationary_and_bomber_lands_on_land_only() {
    let reg = core_registry();
    let aircraft = [
        "amphibious_jet",
        "interceptor",
        "heavy_interceptor",
        "spy_drone",
        "bomber",
    ];

    // All 5 idle aircraft must hold XY over land and over water for 1,800 ticks (no idle orbit).
    for is_water in [false, true] {
        let map = if is_water {
            deep_water_map(64, 64)
        } else {
            MapData::flat_industrial(64, 64)
        };
        let mut w = make_world(map, 606);
        let mut spawned = Vec::new();
        for (i, code) in aircraft.iter().enumerate() {
            let p = px(
                200.0 + f32::from(u16::try_from(i).unwrap_or(0)) * 160.0,
                500.0,
            );
            let id = w.spawn_unit(TeamId(0), unit_id(&reg, code), p).unwrap();
            spawned.push((code, id, p));
        }
        for _ in 0..1800 {
            w.step(&[]);
        }
        for (code, id, start) in spawned {
            let u = w.unit(id).expect("idle aircraft alive");
            assert_eq!(
                u.pos, start,
                "G06: idle {code} (water={is_water}) must not orbit away from spawn"
            );
            if *code == "bomber" {
                let alt_px = u.altitude.to_f32() * 20.0;
                if is_water {
                    assert!(
                        (33.0..=37.0).contains(&alt_px),
                        "G06: idle Bomber over water must cruise ~35 px, got {alt_px}"
                    );
                } else {
                    assert!(
                        (alt_px - 2.0).abs() <= 0.1,
                        "G06: idle Bomber over land must settle at z=2 px, got {alt_px}"
                    );
                }
            }
        }
    }

    // Landed Bomber (z=2 < 4) is classified as ground target: Tank damages it, AA Turret cannot.
    let mut w = make_world(MapData::flat_industrial(64, 64), 607);
    let bomber = w
        .spawn_unit(TeamId(1), unit_id(&reg, "bomber"), px(720.0, 600.0))
        .unwrap();
    let tank = w
        .spawn_unit(TeamId(0), unit_id(&reg, "tank"), px(600.0, 600.0))
        .unwrap();
    let aa_turret = w
        .spawn_unit(TeamId(0), unit_id(&reg, "aa_turret_t1"), px(600.0, 640.0))
        .unwrap();
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetStance {
            units: vec![tank, aa_turret],
            stance: Stance::HoldFire,
        },
    }]);
    for _ in 0..300 {
        w.step(&[]);
    }
    let landed_z = w.unit(bomber).unwrap().altitude.to_f32() * 20.0;
    assert!(
        (landed_z - 2.0).abs() <= 0.1,
        "G06: Bomber should be landed at z=2 px after 300 idle ticks, got {landed_z}"
    );
    let hp_before = w.unit(bomber).unwrap().hp;
    // Allow only AA turret first: must deal zero damage to landed Bomber.
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetStance {
            units: vec![aa_turret],
            stance: Stance::HoldPosition,
        },
    }]);
    for _ in 0..120 {
        w.step(&[]);
    }
    assert_eq!(
        w.unit(bomber).unwrap().hp,
        hp_before,
        "G06: AA turret must not damage landed Bomber (z=2 < 4)"
    );
    // Now allow Tank to attack landed Bomber: must damage it.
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
            command: PlayerCommand::AttackTarget {
                units: vec![tank],
                target: bomber,
                queued: false,
            },
        },
    ]);
    for _ in 0..120 {
        w.step(&[]);
    }
    assert!(
        w.unit(bomber).unwrap().hp < hp_before,
        "G06: Tank must be able to damage landed Bomber (z=2 < 4)"
    );
}

#[test]
fn g27_bomber_executes_600px_retreat_leg_and_reengages_after_recharge() {
    let reg = core_registry();
    let bomber_ty = unit_id(&reg, "bomber");
    let exp_tank_ty = unit_id(&reg, "experimental_tank");

    let mut w = make_world(MapData::flat_industrial(80, 80), 544_669_729);
    let bomber = w
        .spawn_unit(TeamId(0), bomber_ty, px(480.0, 640.0))
        .unwrap();
    let target = w
        .spawn_unit(TeamId(1), exp_tank_ty, px(640.0, 640.0))
        .unwrap();
    w.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![target],
                stance: Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![bomber],
                target,
                queued: false,
            },
        },
    ]);

    let mut max_dist_px = 0.0_f32;
    let mut retreated_west_of_start = false;
    let mut second_pass_bomb = false;
    let mut bomb_count = 0_u32;
    for _ in 1..=2500 {
        let ev = w.step(&[]);
        for s in ev.shots {
            if s.shooter == bomber {
                bomb_count += 1;
                if bomb_count >= 4 {
                    second_pass_bomb = true;
                }
            }
        }
        let b = w.unit(bomber).expect("bomber alive");
        let bx = b.pos.x.to_f32() * 20.0;
        let by = b.pos.y.to_f32() * 20.0;
        let dist = ((bx - 640.0).powi(2) + (by - 640.0).powi(2)).sqrt();
        max_dist_px = max_dist_px.max(dist);
        if bx < 200.0 {
            retreated_west_of_start = true;
        }
    }
    assert!(
        retreated_west_of_start && max_dist_px >= 500.0,
        "G27: Bomber must retreat ~600 px on its reverse leg after energy lock (max_dist={max_dist_px})"
    );
    assert!(
        second_pass_bomb,
        "G27: Bomber must clear retreat and return for a second bombing pass after recharging (bombs={bomb_count})"
    );
}

#[test]
fn g35_underwater_probe_and_heavy_sub_birth_dive_from_zero() {
    let reg = core_registry();
    let sea_factory_ty = unit_id(&reg, "sea_factory_t1");
    let probe_ty = unit_id(&reg, "underwater_probe");
    let heavy_sub_ty = unit_id(&reg, "heavy_sub");
    let gunboat_ty = unit_id(&reg, "gunboat");

    // 1. Direct factory birth of Underwater Probe: z ≈ -0.24979 on birth tick, crosses <= -1 at age 3.
    let mut w = make_world(deep_water_map(64, 64), 350);
    let factory = w
        .spawn_unit(TeamId(0), sea_factory_ty, px(500.0, 500.0))
        .unwrap();
    let gunboat = w
        .spawn_unit(TeamId(1), gunboat_ty, px(500.0, 620.0))
        .unwrap();
    w.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![gunboat],
                stance: Stance::HoldPosition,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory,
                unit_type: probe_ty,
                count: 1,
            },
        },
    ]);

    let mut probe_id = None;
    let mut birth_tick = 0_u64;
    let mut birth_z = 0.0_f32;
    let mut submerge_age = None;
    let mut gunboat_fired_at_probe = false;
    for t in 1..=600 {
        let cmds = if let Some(pid) = probe_id
            && t - birth_tick == 1
        {
            vec![SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::AttackTarget {
                    units: vec![gunboat],
                    target: pid,
                    queued: false,
                },
            }]
        } else {
            Vec::new()
        };
        let ev = w.step(&cmds);
        if probe_id.is_none() {
            if let Some(p) = w
                .units()
                .dense_slice()
                .iter()
                .find(|u| u.unit_type == probe_ty)
            {
                probe_id = Some(p.id);
                birth_tick = t;
                birth_z = p.submerge_depth.to_f32();
                assert!(
                    !p.is_submerged,
                    "G35: Underwater Probe must not be submerged on birth tick (z={birth_z})"
                );
            }
        } else if let Some(pid) = probe_id {
            let age = t - birth_tick;
            if ev.shots.iter().any(|s| s.shooter == gunboat) {
                gunboat_fired_at_probe = true;
            }
            if let Some(p) = w.unit(pid)
                && p.is_submerged
                && submerge_age.is_none()
            {
                submerge_age = Some(age);
            }
            if age >= 20 {
                break;
            }
        }
    }
    assert!(
        probe_id.is_some(),
        "G35: Sea Factory must produce Underwater Probe"
    );
    assert!(
        (birth_z - (-0.24979)).abs() < 0.01,
        "G35: Underwater Probe birth z must be ~ -0.24979 px, got {birth_z}"
    );
    assert_eq!(
        submerge_age,
        Some(3),
        "G35: Underwater Probe must cross submerged threshold (z <= -1) at age 3"
    );
    assert!(
        gunboat_fired_at_probe,
        "G35: Surface Gunboat must fire at newly born Underwater Probe before it dives past -1"
    );

    // 2. Heavy Sub direct spawn starts at z=0, not submerged on spawn, crosses <= -1 at tick 4 (3 steps after birth).
    let mut w2 = make_world(deep_water_map(64, 64), 351);
    let hsub = w2
        .spawn_unit(TeamId(0), heavy_sub_ty, px(500.0, 500.0))
        .unwrap();
    assert!(!w2.unit(hsub).unwrap().is_submerged);
    assert_eq!(w2.unit(hsub).unwrap().submerge_depth.to_f32(), 0.0);
    let mut hsub_cross = None;
    for t in 1..=10 {
        w2.step(&[]);
        if w2.unit(hsub).unwrap().is_submerged && hsub_cross.is_none() {
            hsub_cross = Some(t);
        }
    }
    assert_eq!(
        hsub_cross,
        Some(4),
        "G35: Heavy Sub spawned before tick 1 crosses <= -1 on update 4 (after 4 height updates)"
    );
}
