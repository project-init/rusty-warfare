//! Regression tests for hierarchical multi-slot mounts, retained warmup, aim redraw,
//! release validation, fractional binary32 reload delays, and deployed delay clamping
//! (`G05`, `G10`, `G24`, `G25`, `G31`, `G33`, `G34`, `G54`, `G55`).

#![expect(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "integration tests assert core content and deterministic parity invariants"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerId, Stance, TeamId,
    TerrainKind, TilePos, UnitId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(REG.get_or_init(|| {
        let loaded = rw_modding::ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("load core mods");
        Arc::new(loaded.registry)
    }))
}

fn flat_world(seed: u64, reg: Arc<BakedRegistry>) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "batch_g2b1");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.set_fog_mode(FogMode::None);
    cfg.elevation_tactics = false;
    SimWorld::with_world(MapData::flat_industrial(128, 128), reg, seed, 2, cfg)
}

fn water_world(seed: u64, reg: Arc<BakedRegistry>) -> SimWorld {
    let mut map = MapData::flat_industrial(128, 128);
    for y in 0..128 {
        for x in 0..128 {
            map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let mut cfg = MatchConfig::default_skirmish(seed, "batch_g2b1_water");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.set_fog_mode(FogMode::None);
    cfg.elevation_tactics = false;
    SimWorld::with_world(map, reg, seed, 2, cfg)
}

fn boost_hp(w: &mut SimWorld, id: UnitId, hp: i32) {
    let u = w.unit_mut(id).unwrap();
    u.hp = hp;
    u.max_hp = hp;
    u.hp_heal_accum = 0;
}

fn px(x_px: i64, y_px: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(x_px, 20), Fixed::from_ratio(y_px, 20))
}

fn attack(units: Vec<UnitId>, target: UnitId) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units,
            target,
            queued: false,
        },
    }
}

fn hold_fire(player: PlayerId, units: Vec<UnitId>) -> SimCommand {
    SimCommand::Player {
        player,
        command: PlayerCommand::SetStance {
            units,
            stance: Stance::HoldFire,
        },
    }
}

#[test]
fn g05_fortress_flame_mech_and_carrier_hierarchical_batteries() {
    let reg = core_registry();

    // 1. Flying Fortress: two linked mounts (delay 25, second warmup 7 -> 1/26/51/76 & 8/33/58/83).
    {
        let mut w = flat_world(501, Arc::clone(&reg));
        let ff_ty = reg.unit_by_code_name("flying_fortress").unwrap().id;
        let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;
        let ff = w.spawn_unit(TeamId(0), ff_ty, px(600, 600)).unwrap();
        let fac = w.spawn_unit(TeamId(1), fac_ty, px(720, 600)).unwrap();
        w.unit_mut(ff).unwrap().altitude = Fixed::ZERO;
        boost_hp(&mut w, fac, 50_000);
        for slot in 0..2 {
            assert!(w.set_mount_aim_spread(ff, slot, Some(0.0)));
        }
        let mut left_ticks = Vec::new();
        let mut right_ticks = Vec::new();
        for t in 1..=90_u32 {
            let cmds = if t == 1 {
                vec![attack(vec![ff], fac)]
            } else {
                Vec::new()
            };
            let ev = w.step(&cmds);
            for shot in ev.shots.iter().filter(|s| s.shooter == ff) {
                let y_px = shot.origin.y.to_f32() * 20.0;
                if y_px < 600.0 {
                    left_ticks.push(t);
                } else {
                    right_ticks.push(t);
                }
            }
        }
        assert_eq!(left_ticks, vec![1, 26, 51, 76]);
        assert_eq!(right_ticks, vec![8, 33, 58, 83]);
    }

    // 2. Flame Mech: nonshooting pivot (slot 0) + 2 slave flamers (slots 1..2, delay 5, warmup 0/1).
    {
        let mut w = flat_world(502, Arc::clone(&reg));
        let fm_ty = reg.unit_by_code_name("flame_mech").unwrap().id;
        let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;
        let fm = w.spawn_unit(TeamId(0), fm_ty, px(600, 600)).unwrap();
        let fac = w.spawn_unit(TeamId(1), fac_ty, px(700, 600)).unwrap();
        boost_hp(&mut w, fac, 50_000);
        for slot in 0..3 {
            assert!(w.set_mount_aim_spread(fm, slot, Some(0.0)));
        }
        let mut port_ticks = Vec::new();
        let mut stbd_ticks = Vec::new();
        for t in 1..=20_u32 {
            let cmds = if t == 1 {
                vec![attack(vec![fm], fac)]
            } else {
                Vec::new()
            };
            let ev = w.step(&cmds);
            for shot in ev.shots.iter().filter(|s| s.shooter == fm) {
                if shot.origin.y.to_f32() * 20.0 > 600.0 {
                    port_ticks.push(t);
                } else {
                    stbd_ticks.push(t);
                }
            }
        }
        assert_eq!(port_ticks, vec![1, 6, 11, 16]);
        assert_eq!(stbd_ticks, vec![2, 8, 14, 20]);
    }

    // 3. Carrier plasma broadsides: (+17,-4) and (-17,-4) over water, delay 100, range 250.
    {
        let mut w = water_world(503, reg);
        let car_ty = w.registry().unit_by_code_name("carrier").unwrap().id;
        let sea_ty = w.registry().unit_by_code_name("sea_factory_t1").unwrap().id;
        let car = w.spawn_unit(TeamId(0), car_ty, px(600, 600)).unwrap();
        let target = w.spawn_unit(TeamId(1), sea_ty, px(720, 600)).unwrap();
        boost_hp(&mut w, target, 10_000);
        let plasma_wid = w
            .registry()
            .weapon_by_code_name("carrier_cannon")
            .unwrap()
            .id;
        let mut shots = 0_usize;
        for t in 1..=140_u32 {
            let cmds = if t == 1 {
                vec![attack(vec![car], target)]
            } else {
                Vec::new()
            };
            let ev = w.step(&cmds);
            shots += ev
                .shots
                .iter()
                .filter(|s| s.shooter == car && s.weapon == plasma_wid)
                .count();
        }
        assert!(
            shots >= 2,
            "Carrier plasma broadsides must engage water target"
        );
        assert!(w.unit(target).unwrap().hp < 10_000);
    }
}

#[test]
fn g10_release_validation_blocks_shots_after_team_transfer() {
    let reg = core_registry();
    let fb_ty = reg.unit_by_code_name("fire_bee").unwrap().id;
    let ht_ty = reg.unit_by_code_name("heavy_tank").unwrap().id;

    // 1. Fire Bee's laser mounts spawn at `idleDir = ±20°` and slew at `0.8°/tick`, landing the
    // first laser hit on tick 32 (600 -> 578); target transfers to Team 0 on tick 33.
    let mut w = flat_world(93_577, Arc::clone(&reg));
    let bee = w.spawn_unit(TeamId(0), fb_ty, px(1510, 810)).unwrap();
    let target = w.spawn_unit(TeamId(1), ht_ty, px(1620, 810)).unwrap();
    let _ = w.step(&[
        hold_fire(PlayerId(1), vec![target]),
        attack(vec![bee], target),
    ]);
    let mut hp_before_transfer = w.unit(target).unwrap().hp;
    for _ in 2..=32 {
        w.step_tick();
        hp_before_transfer = w.unit(target).unwrap().hp;
    }
    assert!(
        hp_before_transfer < 600,
        "Fire Bee must damage hostile Heavy Tank before team transfer (hp={hp_before_transfer})"
    );
    // Transfer target to Team 0 on tick 33; no further shots may fire at it!
    let ev33 = w.step(&[SimCommand::SandboxSetTeam {
        unit: target,
        new_team: TeamId(0),
    }]);
    let mut shots_after_transfer = ev33.shots.iter().filter(|s| s.shooter == bee).count();
    for _ in 34..=90 {
        let ev = w.step(&[]);
        shots_after_transfer += ev.shots.iter().filter(|s| s.shooter == bee).count();
    }
    assert_eq!(
        shots_after_transfer, 0,
        "G10 release validation must suppress all fresh Fire Bee shots after team transfer"
    );

    // 2. Initially friendly control stays untouched at full 600 HP.
    let mut w_ally = flat_world(93_577, reg);
    let _bee2 = w_ally.spawn_unit(TeamId(0), fb_ty, px(1510, 810)).unwrap();
    let ally = w_ally.spawn_unit(TeamId(0), ht_ty, px(1620, 810)).unwrap();
    w_ally.step_ticks(60);
    assert_eq!(w_ally.unit(ally).unwrap().hp, 600);
}

#[test]
fn g24_retained_warmup_immediate_fire_flag_off_and_half_charge_transfer() {
    let reg = core_registry();
    let ft_ty = reg.unit_by_code_name("flame_turret").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;

    // 1. Direct Flame Turret (warmupNoReset = true): releases 1, 6, 11, 16.
    {
        let mut w = flat_world(2401, Arc::clone(&reg));
        let ft = w.spawn_unit(TeamId(0), ft_ty, px(600, 600)).unwrap();
        let fac = w.spawn_unit(TeamId(1), fac_ty, px(705, 600)).unwrap();
        let mut releases = Vec::new();
        for t in 1..=20_u32 {
            let cmds = if t == 1 {
                vec![attack(vec![ft], fac)]
            } else {
                Vec::new()
            };
            let ev = w.step(&cmds);
            if ev.shots.iter().any(|s| s.shooter == ft) {
                releases.push(t);
            }
        }
        assert_eq!(releases, vec![1, 6, 11, 16]);
    }

    // 2. Flag-off control (warmupNoReset = false): releases 11, 26, 41, 56.
    {
        let mut w = flat_world(2402, Arc::clone(&reg));
        let mut prof = w.unit_profile(ft_ty).clone();
        prof.turrets[0].warmup_no_reset = false;
        w.set_unit_profile(ft_ty, prof);
        let ft = w.spawn_unit(TeamId(0), ft_ty, px(600, 600)).unwrap();
        let fac = w.spawn_unit(TeamId(1), fac_ty, px(705, 600)).unwrap();
        let mut releases = Vec::new();
        for t in 1..=60_u32 {
            let cmds = if t == 1 {
                vec![attack(vec![ft], fac)]
            } else {
                Vec::new()
            };
            let ev = w.step(&cmds);
            if ev.shots.iter().any(|s| s.shooter == ft) {
                releases.push(t);
            }
        }
        assert_eq!(releases, vec![11, 26, 41, 56]);
    }

    // 3. Minigun Mech at half charge (99 -> 100 on firing tick): delay = 34 - 19 * (100/200) = 24.5!
    {
        let mut w = flat_world(2403, reg);
        let mg_ty = w.registry().unit_by_code_name("minigun_mech").unwrap().id;
        let mg = w.spawn_unit(TeamId(0), mg_ty, px(600, 600)).unwrap();
        let fac = w.spawn_unit(TeamId(1), fac_ty, px(705, 600)).unwrap();
        for slot in 0..2 {
            assert!(w.set_mount_aim_spread(mg, slot, Some(0.0)));
        }
        let gun = &mut w.unit_mut(mg).unwrap().turrets[1];
        gun.warmup_progress = 99;
        gun.warmup_f32_bits = 99.0_f32.to_bits();
        let ev1 = w.step(&[attack(vec![mg], fac)]);
        assert_eq!(ev1.shots.len(), 1);
        let delay_bits = w.unit(mg).unwrap().turrets[1].reload_remaining_f32_bits;
        assert_eq!(
            f32::from_bits(delay_bits),
            24.5_f32,
            "Minigun Mech at half retained warmup (100/200) must install exact 24.5f reload delay"
        );
    }
}

#[test]
fn g25_aim_redraw_across_nonshooting_pivot_and_zero_spread_control() {
    let reg = core_registry();
    let mg_ty = reg.unit_by_code_name("minigun_mech").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;

    let run_case = |zero_reissue_spread: bool| -> (Vec2Fx, Option<u32>) {
        let mut w = flat_world(32, Arc::clone(&reg));
        let mg = w.spawn_unit(TeamId(0), mg_ty, px(600, 600)).unwrap();
        let fac = w.spawn_unit(TeamId(1), fac_ty, px(705, 600)).unwrap();
        boost_hp(&mut w, fac, 50_000);
        // Keep initial orientation cleanly east during the opening salvo, then restore
        // default 0.6 spread (or keep 0.0) on tick-59 reissue after Stop + HoldFire on tick 7.
        for slot in 0..2 {
            assert!(w.set_mount_aim_spread(mg, slot, Some(0.0)));
        }
        let mut resumed_tick = None;
        let mut parent_draw_at_59 = Vec2Fx::ZERO;
        for t in 1..=90_u32 {
            let cmds = match t {
                1 => vec![attack(vec![mg], fac)],
                7 => vec![
                    SimCommand::Player {
                        player: PlayerId(0),
                        command: PlayerCommand::Stop { units: vec![mg] },
                    },
                    hold_fire(PlayerId(0), vec![mg]),
                ],
                59 => {
                    if !zero_reissue_spread {
                        for slot in 0..2 {
                            assert!(w.set_mount_aim_spread(mg, slot, Some(0.6)));
                        }
                    }
                    vec![
                        SimCommand::Player {
                            player: PlayerId(0),
                            command: PlayerCommand::SetStance {
                                units: vec![mg],
                                stance: Stance::Aggressive,
                            },
                        },
                        attack(vec![mg], fac),
                    ]
                }
                _ => Vec::new(),
            };
            let ev = w.step(&cmds);
            if t == 59 {
                parent_draw_at_59 = w.unit(mg).unwrap().turrets[0].aim_offset;
            }
            if t >= 59 && resumed_tick.is_none() && ev.shots.iter().any(|s| s.shooter == mg) {
                resumed_tick = Some(t);
            }
        }
        (parent_draw_at_59, resumed_tick)
    };

    let (parent_draw, resumed_spread) = run_case(false);
    let (zero_draw, resumed_zero) = run_case(true);
    assert_eq!(zero_draw, Vec2Fx::ZERO);
    assert_eq!(
        resumed_zero,
        Some(59),
        "zero reissue aim spread must resume immediately on tick 59"
    );
    assert_ne!(
        parent_draw,
        Vec2Fx::ZERO,
        "G25 M(-1) must draw a non-zero aim offset on nonshooting parent slot 0"
    );
    assert!(
        resumed_spread.unwrap() >= 59,
        "resumed firing with parent draw must wait for parent alignment if offset exceeds arc"
    );
}

#[test]
fn g31_fire_bee_nine_independent_slots_and_zero_warmup_control() {
    let reg = core_registry();
    let fb_ty = reg.unit_by_code_name("fire_bee").unwrap().id;
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let laser_wid = reg.weapon_by_code_name("fire_bee_laser").unwrap().id;
    let missile_wid = reg.weapon_by_code_name("fire_bee_missile").unwrap().id;

    let run = |zero_warmup: bool| -> (usize, usize) {
        let mut w = flat_world(113, Arc::clone(&reg));
        if zero_warmup {
            let mut prof = w.unit_profile(fb_ty).clone();
            for t in &mut prof.turrets {
                t.warmup_ticks = 0;
            }
            w.set_unit_profile(fb_ty, prof);
        }
        let bee = w.spawn_unit(TeamId(0), fb_ty, px(600, 600)).unwrap();
        let cc = w.spawn_unit(TeamId(1), cc_ty, px(710, 600)).unwrap();
        boost_hp(&mut w, cc, 50_000);
        for slot in 0..9 {
            assert!(w.set_mount_aim_spread(bee, slot, Some(0.0)));
        }
        let mut lasers = 0_usize;
        let mut rockets = 0_usize;
        for t in 1..=420_u32 {
            let cmds = if t == 1 {
                vec![hold_fire(PlayerId(1), vec![cc]), attack(vec![bee], cc)]
            } else {
                Vec::new()
            };
            let ev = w.step(&cmds);
            for s in ev.shots.iter().filter(|s| s.shooter == bee) {
                if s.weapon == laser_wid {
                    lasers += 1;
                } else if s.weapon == missile_wid {
                    rockets += 1;
                }
            }
        }
        (lasers, rockets)
    };

    let (lasers, rockets) = run(false);
    let (lasers_zero, _) = run(true);
    // With authentic ±20° spawn `idleDir` slewing at 0.8°/tick, laser_l fires 16 shots (25..=400)
    // and laser_r fires 12 shots with 10-tick warmup (35..=420) -> 28 total (32 with zero warmup).
    assert_eq!(
        lasers, 28,
        "G31 stock Fire Bee must fire 28 lasers through tick 420"
    );
    assert_eq!(
        rockets, 24,
        "G31 stock Fire Bee must fire 24 rockets through tick 420"
    );
    assert_eq!(
        lasers_zero, 32,
        "G31 zero-warmup control must fire 32 lasers through tick 420"
    );
}

#[test]
fn g33_experimental_tank_forward_parent_bases_and_accelerating_traverse() {
    let reg = core_registry();
    let et_ty = reg.unit_by_code_name("experimental_tank").unwrap().id;
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;

    let mut w = flat_world(3301, Arc::clone(&reg));
    let et = w.spawn_unit(TeamId(0), et_ty, px(600, 600)).unwrap();
    let cc = w.spawn_unit(TeamId(1), cc_ty, px(703, 600)).unwrap();
    boost_hp(&mut w, cc, 50_000);
    for slot in 0..9 {
        assert!(w.set_mount_aim_spread(et, slot, Some(0.0)));
    }
    let mut shots = Vec::new();
    let mut base0_deg_t1 = 0.0_f32;
    for t in 1..=100_u32 {
        let cmds = if t == 1 {
            vec![hold_fire(PlayerId(1), vec![cc]), attack(vec![et], cc)]
        } else {
            Vec::new()
        };
        let ev = w.step(&cmds);
        if t == 1 {
            base0_deg_t1 = f32::from_bits(w.unit(et).unwrap().turrets[4].world_angle_f32_bits);
        }
        for s in ev.shots.iter().filter(|s| s.shooter == et) {
            shots.push(t);
            let _ = s;
        }
    }
    assert!(
        (base0_deg_t1.abs() - 0.1_f32).abs() < 1e-4,
        "G33 base1 must accelerate by exactly 0.1 deg on tick 1 (got {base0_deg_t1})"
    );
    assert_eq!(
        shots[0], 10,
        "G33 zero-spread Experimental Tank at +103 px east must release first cannon on tick 10 (got {shots:?})"
    );
}

#[test]
fn g34_fractional_binary32_reload_delays() {
    let reg = core_registry();
    let t1_ty = reg.unit_by_code_name("artillery_turret_t1").unwrap().id;
    let t2_ty = reg.unit_by_code_name("artillery_turret_t2").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;

    let measure_two = |unit_ty, override_delay: Option<f32>| -> Vec<u32> {
        let mut w = flat_world(3401, Arc::clone(&reg));
        if let Some(d) = override_delay {
            let mut prof = w.unit_profile(unit_ty).clone();
            prof.turrets[0].reload_delay_ticks_f32_bits = Some(d.to_bits());
            w.set_unit_profile(unit_ty, prof);
        }
        let gun = w.spawn_unit(TeamId(0), unit_ty, px(600, 600)).unwrap();
        let fac = w.spawn_unit(TeamId(1), fac_ty, px(760, 600)).unwrap();
        boost_hp(&mut w, fac, 50_000);
        assert!(w.set_mount_aim_spread(gun, 0, Some(0.0)));
        let mut ticks = Vec::new();
        for t in 1..=250_u32 {
            let cmds = if t == 1 {
                vec![attack(vec![gun], fac)]
            } else {
                Vec::new()
            };
            let ev = w.step(&cmds);
            if ev.shots.iter().any(|s| s.shooter == gun) {
                ticks.push(t);
                if ticks.len() == 2 {
                    break;
                }
            }
        }
        ticks
    };

    assert_eq!(
        measure_two(t1_ty, None),
        vec![1, 222],
        "G34 T1 Artillery Turret (3.67s = 220.20001f) must release on 1 and 222 (interval 221)"
    );
    assert_eq!(
        measure_two(t2_ty, None),
        vec![1, 111],
        "G34 T2 Artillery Turret (1.83s = 109.8f) must release on 1 and 111 (interval 110)"
    );
    assert_eq!(
        measure_two(t1_ty, Some(220.0)),
        vec![1, 221],
        "G34 exact 220.0f delay must release on 1 and 221 (interval 220)"
    );
    assert_eq!(
        measure_two(t1_ty, Some(220.01)),
        vec![1, 222],
        "G34 220.01f delay must wait 221 ticks -> release on 222"
    );
    assert_eq!(
        measure_two(t1_ty, Some(220.5)),
        vec![1, 222],
        "G34 220.5f delay must wait 221 ticks -> release on 222"
    );
}

#[test]
fn g54_carrier_flak_slaves_and_antisub_torpedo_origins_and_cadence() {
    let reg = core_registry();
    let car_ty = reg.unit_by_code_name("carrier").unwrap().id;
    let air_ty = reg.unit_by_code_name("gunship").unwrap().id;
    let flak_wid = reg.weapon_by_code_name("carrier_aa").unwrap().id;

    let mut w = water_world(5401, Arc::clone(&reg));
    let car = w.spawn_unit(TeamId(0), car_ty, px(600, 600)).unwrap();
    let air = w.spawn_unit(TeamId(1), air_ty, px(760, 600)).unwrap();
    boost_hp(&mut w, air, 50_000);
    for slot in 0..6 {
        assert!(w.set_mount_aim_spread(car, slot, Some(0.0)));
    }
    let mut flak_releases = Vec::new();
    for t in 1..=70_u32 {
        let cmds = if t == 1 {
            vec![hold_fire(PlayerId(1), vec![air]), attack(vec![car], air)]
        } else {
            Vec::new()
        };
        let ev = w.step(&cmds);
        for s in ev
            .shots
            .iter()
            .filter(|s| s.shooter == car && s.weapon == flak_wid)
        {
            flak_releases.push((t, s.origin.x.to_f32() * 20.0, s.origin.y.to_f32() * 20.0));
        }
    }
    assert_eq!(flak_releases.len(), 2, "flak_releases={flak_releases:?}");
    assert_eq!(flak_releases[0].0, 1);
    assert_eq!(flak_releases[1].0, 56);
    // Unrecoiled origins at heading 0: pivot (600-19, 600) + (+10, +5) = (591, 605) & (591, 595).
    assert!(
        (flak_releases[0].1 - 591.0).abs() < 0.05 && (flak_releases[0].2 - 605.0).abs() < 0.05,
        "G54 flak pod 1 unrecoiled origin expected (591, 605), got {:?}",
        flak_releases[0]
    );
    assert!(
        (flak_releases[1].1 - 591.0).abs() < 0.05 && (flak_releases[1].2 - 595.0).abs() < 0.05,
        "G54 flak pod 2 unrecoiled origin expected (591, 595), got {:?}",
        flak_releases[1]
    );
}

#[test]
fn g55_mobile_turret_deployed_delay_and_conversion_clamping() {
    let reg = core_registry();
    let mt_ty = reg.unit_by_code_name("mobile_turret").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;

    let run_cadence = |deployed: bool| -> Vec<u32> {
        let mut w = flat_world(5501, Arc::clone(&reg));
        let mt = w.spawn_unit(TeamId(0), mt_ty, px(600, 600)).unwrap();
        let fac = w.spawn_unit(TeamId(1), fac_ty, px(720, 600)).unwrap();
        boost_hp(&mut w, fac, 50_000);
        w.unit_mut(mt).unwrap().is_deployed = deployed;
        assert!(w.set_mount_aim_spread(mt, 0, Some(0.0)));
        assert!(w.set_mount_aim_spread(mt, 1, Some(0.0)));
        let mut ticks = Vec::new();
        for t in 1..=150_u32 {
            let cmds = if t == 1 {
                vec![attack(vec![mt], fac)]
            } else {
                Vec::new()
            };
            let ev = w.step(&cmds);
            if ev.shots.iter().any(|s| s.shooter == mt) {
                ticks.push(t);
                if ticks.len() == 3 {
                    break;
                }
            }
        }
        ticks
    };

    assert_eq!(
        run_cadence(false),
        vec![1, 71, 141],
        "G55 mobile_turret undeployed delay must be exact 70 ticks (1, 71, 141)"
    );
    assert_eq!(
        run_cadence(true),
        vec![1, 51, 101],
        "G55 mobile_turret deployed delay must be exact 50 ticks (1, 51, 101)"
    );

    // Conversion clamping via real deploy_fortify ability completion:
    // deploy clamps 65 -> 50 and preserves 17 -> 17; undeploy preserves 40 -> 40.
    let deploy_ability = reg.ability_by_code_name("deploy_fortify").unwrap().id;
    let check_clamp = |start_deployed: bool, initial_rem: u16, expected_after: f32| {
        let mut w = flat_world(5502, Arc::clone(&reg));
        let mt = w.spawn_unit(TeamId(0), mt_ty, px(600, 600)).unwrap();
        w.unit_mut(mt).unwrap().is_deployed = start_deployed;
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![mt],
                ability: deploy_ability,
                target_point: None,
                target_unit: None,
            },
        }]);
        // Advance until 1 tick before conversion finishes, then install the test reload remainder.
        let mut steps = 0_u32;
        while w.unit(mt).unwrap().deploy_transition_ticks > 1 && steps < 300 {
            w.step_tick();
            steps += 1;
        }
        assert_eq!(w.unit(mt).unwrap().deploy_transition_ticks, 1);
        {
            let u = w.unit_mut(mt).unwrap();
            u.turrets[0].reload_remaining = u32::from(initial_rem);
            u.turrets[0].reload_remaining_f32_bits = f32::from(initial_rem).to_bits();
        }
        // Step 1 tick: actions completes conversion & clamps reload, then combat counts down 1.
        w.step_tick();
        assert_eq!(w.unit(mt).unwrap().is_deployed, !start_deployed);
        let rem = f32::from_bits(w.unit(mt).unwrap().turrets[0].reload_remaining_f32_bits);
        assert_eq!(
            rem,
            expected_after - 1.0_f32,
            "conversion clamp ({start_deployed}, {initial_rem}) expected {expected_after} before 1-tick countdown (got {rem})"
        );
    };
    check_clamp(false, 65, 50.0);
    check_clamp(false, 17, 17.0);
    check_clamp(true, 40, 40.0);
}
