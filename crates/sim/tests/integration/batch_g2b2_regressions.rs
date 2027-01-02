//! Regression tests for Batch G2B-2 combat flight, muzzle, and variant parity
//! (`G15`, `G18`, `G28`, `G29`, `G32`, `G36`, `G37`, `G38`, `G39`, `G40`, `G41`).

#![expect(clippy::expect_used, reason = "fixture setup must succeed")]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    AngleFx, BakedRegistry, Fixed, FogMode, MatchConfig, OrderId, PlayerCommand, PlayerId,
    RoutePolicy, TeamId, TerrainKind, TilePos, UnitId, Vec2Fx,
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

#[expect(
    clippy::cast_possible_truncation,
    reason = "test pixel coordinates fit comfortably in Q16.16"
)]
fn px(x: f64, y: f64) -> Vec2Fx {
    Vec2Fx::new(
        Fixed::from_raw((x / 20.0 * f64::from(Fixed::SCALE)).round() as i32),
        Fixed::from_raw((y / 20.0 * f64::from(Fixed::SCALE)).round() as i32),
    )
}

fn flat_world(seed: u64, water: bool) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "batch_g2b2");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 1_000_000;
    cfg.nukes_enabled = true;
    let mut map = MapData::flat_industrial(128, 128);
    if water {
        for y in 0..128 {
            for x in 0..128 {
                let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
    }
    SimWorld::with_world(map, Arc::clone(core()), seed, 2, cfg)
}

fn spawn(w: &mut SimWorld, team: u8, name: &str, x_px: f64, y_px: f64) -> UnitId {
    let ty = core().unit_by_code_name(name).expect("core unit exists").id;
    w.spawn_unit(TeamId(team), ty, px(x_px, y_px))
        .expect("spawn unit")
}

fn attack(unit: UnitId, target: UnitId) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![unit],
            target,
            queued: false,
        },
    }
}

#[test]
fn g15_command_center_missile_fixed_arc_and_hit_tick() {
    let mut w = flat_world(15, false);
    let hq = spawn(&mut w, 0, "command_center", 400.0, 600.0);
    let target = spawn(&mut w, 1, "land_factory_t1", 500.0, 600.0);
    assert!(w.set_mount_aim_spread(hq, 0, Some(0.0)));
    let init_hp = w.unit(target).unwrap().hp;

    let ev1 = w.step(&[attack(hq, target)]);
    assert_eq!(ev1.shots.len(), 1, "G15 must release on tick 1");
    let pid = ev1.shots[0].projectile.expect("missile id");
    // Tick 1: launched at z=0, stepped once -> z=2 px, XY unchanged, speed stays 2 px/t (6 t/s)
    let p1 = w.projectiles().get(pid).expect("missile alive");
    assert!((p1.pos.x.to_f64() * 20.0 - 400.0).abs() < 0.01);
    assert!((p1.altitude.to_f64() * 20.0 - 2.0).abs() < 0.01);
    assert!((p1.speed.to_f64() - 6.0).abs() < 0.01);

    w.step_tick();
    let p2 = w.projectiles().get(pid).unwrap();
    assert!((p2.pos.x.to_f64() * 20.0 - 400.0).abs() < 0.01);
    assert!((p2.altitude.to_f64() * 20.0 - 4.0).abs() < 0.01);

    w.step_tick();
    let p3 = w.projectiles().get(pid).unwrap();
    assert!((p3.pos.x.to_f64() * 20.0 - 400.0).abs() < 0.01);
    assert!((p3.altitude.to_f64() * 20.0 - 6.0).abs() < 0.01);

    // Step to tick 21: old z = 40 (not > 40), so XY still unchanged, z becomes 42, speed still 2 px/t.
    w.step_ticks(18);
    let p21 = w.projectiles().get(pid).unwrap();
    assert!(
        (p21.pos.x.to_f64() * 20.0 - 400.0).abs() < 0.01,
        "tick 21 must not move XY yet, got x={}",
        p21.pos.x.to_f64() * 20.0
    );
    assert!((p21.altitude.to_f64() * 20.0 - 42.0).abs() < 0.01);
    assert!((p21.speed.to_f64() - 6.0).abs() < 0.01);

    // Tick 22: first horizontal travel at old z=42 with speed=2 px/t -> x=402, speed accelerates to 2.1 px/t.
    w.step_tick();
    let p22 = w.projectiles().get(pid).unwrap();
    assert!(
        (p22.pos.x.to_f64() * 20.0 - 402.0).abs() < 0.02,
        "tick 22 must move +2 px east, got {}",
        p22.pos.x.to_f64() * 20.0
    );
    assert!((p22.speed.to_f64() - 6.3).abs() < 0.02);

    let mut hit_tick = None;
    for tick in 23..=120 {
        w.step_tick();
        if w.unit(target).unwrap().hp < init_hp {
            hit_tick = Some(tick);
            break;
        }
    }
    // Exact binary32 zero-spread hit tick: at t=47 d²=400.00122 >= 400,
    // descent starts t=48 from z=60 by 2 px/t -> pre-descent |z_err|=2 < 3 at t=77!
    assert_eq!(
        hit_tick,
        Some(77),
        "G15 zero-spread east factory +100 px must hit at tick 77"
    );
}

#[test]
fn g18_nautilus_anti_nuke_binary32_height_and_range_boundaries() {
    let mut w = flat_world(18, true);
    let silo = spawn(&mut w, 0, "nuke_launcher", 200.0, 1200.0);
    let naut = spawn(&mut w, 1, "nautilus", 1200.0, 1200.0);
    let target = px(1200.0, 1200.0);
    w.step(&[
        SimCommand::SandboxStockpileOrdnance {
            unit: silo,
            count: 1,
        },
        SimCommand::SandboxStockpileOrdnance {
            unit: naut,
            count: 1,
        },
    ]);
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke { silo, target },
    }]);
    // Step until nuke climbs above 50 px height (209-tick prep + ~67 ticks climb = ~276).
    w.step_ticks(290);
    // Nautilus at 1000 px away (< 1100 px intercept, 0 < 500 px target) must have claimed & fired!
    assert_eq!(
        w.unit(naut).unwrap().stored_anti_nukes,
        0,
        "Nautilus inside 1100/500 umbrella must fire interceptor"
    );
    // Verify a Nautilus strictly at distance 1100 px (or target at 500 px) does NOT claim.
    let mut w2 = flat_world(18, true);
    let silo2 = spawn(&mut w2, 0, "nuke_launcher", 200.0, 1200.0);
    let naut_far = spawn(&mut w2, 1, "nautilus", 1300.0, 1200.0); // 1100 px from silo, target 500 px away
    w2.step(&[
        SimCommand::SandboxStockpileOrdnance {
            unit: silo2,
            count: 1,
        },
        SimCommand::SandboxStockpileOrdnance {
            unit: naut_far,
            count: 1,
        },
    ]);
    w2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke {
            silo: silo2,
            target: px(800.0, 1200.0), // exact 500 px from naut_far (strict < 500 fails!)
        },
    }]);
    w2.step_ticks(400);
    assert_eq!(
        w2.unit(naut_far).unwrap().stored_anti_nukes,
        1,
        "target at exact 500 px fails strict < 500 protected radius"
    );
}

#[test]
fn g28_bomber_straight_vertical_bomb_and_torpedo_tracking() {
    let mut w = flat_world(28, false);
    // Start far enough west that the bomber climbs to cruise altitude (~35 px) before overflight.
    let bomber = spawn(&mut w, 0, "bomber", 400.0, 640.0);
    let target = spawn(&mut w, 1, "command_center", 640.0, 640.0);
    assert!(w.set_mount_aim_spread(bomber, 0, Some(0.0)));
    let init_hp = w.unit(target).unwrap().hp;

    let mut releases = Vec::new();
    let mut hits = Vec::new();
    let mut prev_hp = init_hp;
    let mut first_z_after_launch = None;
    for tick in 1..=400 {
        let ev = if tick == 1 {
            w.step(&[attack(bomber, target)])
        } else {
            w.step(&[])
        };
        for s in &ev.shots {
            if s.shooter == bomber {
                releases.push(tick);
                if first_z_after_launch.is_none()
                    && let Some(pid) = s.projectile
                    && let Some(p) = w.projectiles().get(pid)
                {
                    first_z_after_launch = Some(p.altitude.to_f64() * 20.0);
                }
            }
        }
        let cur_hp = w.unit(target).unwrap().hp;
        if cur_hp < prev_hp {
            hits.push((tick, prev_hp - cur_hp));
            prev_hp = cur_hp;
        }
    }
    assert_eq!(
        releases.len(),
        3,
        "bomber must drop 3 bombs on full energy (got {releases:?})"
    );
    assert!(
        first_z_after_launch.unwrap_or(0.0) > 20.0,
        "bomb must spawn at bomber cruise altitude (~35 px), got {first_z_after_launch:?}"
    );
    assert_eq!(hits.len(), 3, "all 3 bombs must detonate");
    for &(_, dmg) in &hits {
        assert_eq!(dmg, 370, "zero-spread bomb must deal full 370 area damage");
    }

    // Underwater alternate torpedo tracks submerged submarine for 70 direct damage.
    let mut w_sub = flat_world(28, true);
    let b2 = spawn(&mut w_sub, 0, "bomber", 620.0, 640.0);
    let sub = spawn(&mut w_sub, 1, "heavy_sub", 640.0, 640.0);
    let sub_hp0 = w_sub.unit(sub).unwrap().hp;
    let ev = w_sub.step(&[attack(b2, sub)]);
    assert_eq!(
        ev.shots.len(),
        1,
        "bomber torpedo must launch at submerged sub"
    );
    for _ in 0..80 {
        w_sub.step_tick();
        if w_sub.unit(sub).unwrap().hp < sub_hp0 {
            break;
        }
    }
    assert_eq!(
        sub_hp0 - w_sub.unit(sub).unwrap().hp,
        70,
        "bomber underwater torpedo must deal 70 direct damage"
    );
}

#[test]
fn g29_artillery_mech_parent_slave_recoil_and_ground_flight() {
    let mut w = flat_world(29, false);
    let mech = spawn(&mut w, 0, "artillery_mech", 500.0, 600.0);
    let hq = spawn(&mut w, 1, "command_center", 785.0, 600.0);
    assert!(w.set_mount_aim_spread(mech, 0, Some(0.0)));
    assert!(w.set_mount_aim_spread(mech, 1, Some(0.0)));
    let hp0 = w.unit(hq).unwrap().hp;

    let mut release_tick = None;
    let mut first_x = None;
    let mut hit_tick = None;
    for tick in 1..=120 {
        let ev = if tick == 1 {
            w.step(&[attack(mech, hq)])
        } else {
            w.step(&[])
        };
        if release_tick.is_none()
            && let Some(s) = ev.shots.iter().find(|s| s.shooter == mech)
        {
            release_tick = Some(tick);
            if let Some(pid) = s.projectile
                && let Some(p) = w.projectiles().get(pid)
            {
                first_x = Some(p.pos.x.to_f64() * 20.0);
            }
        }
        if hit_tick.is_none() && w.unit(hq).unwrap().hp < hp0 {
            hit_tick = Some(tick);
        }
    }
    assert_eq!(
        release_tick,
        Some(1),
        "aligned artillery mech must release on tick 1"
    );
    // Slave offset y=31 px forward -> muzzle at x=531, after 1 step at speed 4.5 px/t -> ~535.5 px.
    let fx = first_x.expect("first shell x");
    assert!(
        (fx - 535.5).abs() < 1.0,
        "slave muzzle (+31 fwd) + 1 step (4.5 px) expected ~535.5, got {fx}"
    );
    assert!(
        hit_tick.is_some(),
        "artillery mech ground shell must detonate on HQ"
    );
}

#[test]
fn g32_heavy_artillery_and_towers_profiles_and_t2_alternation() {
    // Heavy Artillery: slot 1 shooting cannon (barrel 32 px), directDamage=1 NOT applied on ground shot.
    let mut w = flat_world(32, false);
    let heavy = spawn(&mut w, 0, "heavy_artillery", 1530.0, 600.0);
    let hq = spawn(&mut w, 1, "command_center", 1633.0, 600.0);
    assert!(w.set_mount_aim_spread(heavy, 1, Some(0.0)));
    let hp0 = w.unit(hq).unwrap().hp;
    let ev = w.step(&[attack(heavy, hq)]);
    assert_eq!(ev.shots.len(), 1);
    let pid = ev.shots[0].projectile.unwrap();
    let p1 = w.projectiles().get(pid).unwrap();
    // Muzzle at 1530 + 32 = 1562, + 1 step at 4 px/t = ~1566 px!
    assert!(
        (p1.pos.x.to_f64() * 20.0 - 1566.0).abs() < 0.5,
        "heavy artillery first sample expected ~1566, got {}",
        p1.pos.x.to_f64() * 20.0
    );
    let mut dmg_tick = None;
    for tick in 2..=60 {
        w.step_tick();
        if w.unit(hq).unwrap().hp < hp0 {
            dmg_tick = Some(tick);
            break;
        }
    }
    assert!(dmg_tick.is_some(), "heavy artillery must damage HQ");
    let lost = hp0 - w.unit(hq).unwrap().hp;
    assert!(
        lost <= 110,
        "ground shot must apply only splash (<=110), never directDamage=1 + splash (got {lost})"
    );

    // Artillery Turret T2: barrel_x=-3, barrel_odd_dx=+6 alternates lateral muzzle between -3 and +3 px.
    let mut w2 = flat_world(32, false);
    let t2 = spawn(&mut w2, 0, "artillery_turret_t2", 1530.0, 600.0);
    let hq2 = spawn(&mut w2, 1, "command_center", 1633.0, 600.0);
    assert!(w2.set_mount_aim_spread(t2, 0, Some(0.0)));
    let mut origins_y = Vec::new();
    for tick in 1..=230 {
        let ev = if tick == 1 {
            w2.step(&[attack(t2, hq2)])
        } else {
            w2.step(&[])
        };
        for s in &ev.shots {
            if s.shooter == t2 {
                origins_y.push(s.origin.y.to_f64() * 20.0);
            }
        }
    }
    assert!(
        origins_y.len() >= 2,
        "T2 must fire at least twice in 230 ticks"
    );
    assert!(
        (origins_y[0] - 597.0).abs() < 0.05 && (origins_y[1] - 603.0).abs() < 0.05,
        "T2 muzzle Y must alternate -3 / +3 around 600.0, got {origins_y:?}"
    );
}

#[test]
fn g36_heavy_sub_linked_tubes_and_staged_expiry_torpedo() {
    let mut w = flat_world(36, true);
    let sub = spawn(&mut w, 0, "heavy_sub", 600.0, 600.0);
    let sea_fac = spawn(&mut w, 1, "sea_factory_t1", 400.0, 600.0); // 200 px astern (West)
    let mut releases = Vec::new();
    let mut first_pid = None;
    let mut stage2_at_30 = None;
    let hp0 = w.unit(sea_fac).unwrap().hp;
    let mut first_dmg_tick = None;

    for tick in 1..=200 {
        let ev = if tick == 1 {
            w.step(&[attack(sub, sea_fac)])
        } else {
            w.step(&[])
        };
        for s in &ev.shots {
            if s.shooter == sub {
                releases.push(tick);
                if first_pid.is_none() {
                    first_pid = s.projectile;
                }
            }
        }
        if tick == 30 {
            // Stage 1 expires on tick 30 and spawns Stage 2 child which steps once on tick 30!
            let p1_id = first_pid.unwrap();
            assert!(
                w.projectiles().get(p1_id).is_none(),
                "stage-1 torpedo must retire on tick 30"
            );
            let child = w
                .projectiles()
                .dense_slice()
                .iter()
                .find(|p| p.source == sub && p.id != p1_id)
                .expect("stage-2 torpedo must spawn and step on tick 30");
            stage2_at_30 = Some((
                child.pos.x.to_f64() * 20.0,
                child.pos.y.to_f64() * 20.0,
                child.speed.to_f64() / 3.0,
                child.remaining_ticks,
            ));
        }
        if first_dmg_tick.is_none() && w.unit(sea_fac).unwrap().hp < hp0 {
            first_dmg_tick = Some(tick);
        }
    }

    assert_eq!(
        &releases[..2],
        &[1, 31],
        "linked tubes must fire at ticks 1 and 31 (got {releases:?})"
    );
    let (cx, cy, c_spd, c_rem) = stage2_at_30.expect("stage2 sample");
    assert!(
        (c_spd - 1.25).abs() < 0.01,
        "stage-2 child must start at 1.2 and accelerate to 1.25 after its tick-30 step (got {c_spd})"
    );
    assert_eq!(
        c_rem, 299,
        "stage-2 child life 300 -> 299 after tick-30 step"
    );
    assert!(
        cx > 635.0 && cy < 590.0,
        "stage-2 child must curve east-north from barrel heading 0 deg (got ({cx}, {cy}))"
    );
    assert!(
        first_dmg_tick.is_some(),
        "stage-2 torpedo must turn back and hit astern Sea Factory"
    );
    assert_eq!(
        hp0 - w.unit(sea_fac).unwrap().hp,
        190.max(hp0 - w.unit(sea_fac).unwrap().hp)
    );
}

#[test]
fn g37_nautilus_six_linked_missiles_direct_plus_area_and_submerge_gate() {
    let mut w = flat_world(37, true);
    let naut = spawn(&mut w, 0, "nautilus", 400.0, 600.0);
    let target = spawn(&mut w, 1, "command_center", 600.0, 600.0);
    for slot in 1..=6 {
        assert!(w.set_mount_aim_spread(naut, slot, Some(0.0)));
    }
    let hp0 = w.unit(target).unwrap().hp;
    let mut releases = Vec::new();
    for tick in 1..=200 {
        let ev = if tick == 1 {
            w.step(&[attack(naut, target)])
        } else {
            w.step(&[])
        };
        for s in &ev.shots {
            if s.shooter == naut {
                releases.push(tick);
            }
        }
    }
    assert_eq!(
        releases,
        vec![1, 21, 41, 61, 81, 101],
        "Nautilus 6 linked missile bays must release at 1/21/41/61/81/101"
    );
    // All 6 hits apply 35 direct + 180 area = 215 damage each -> 1290 total damage!
    assert_eq!(
        hp0 - w.unit(target).unwrap().hp,
        6 * 215,
        "each Nautilus surfaced missile must apply both 35 direct and 180 area splash"
    );
}

#[test]
fn g38_hover_launch_ramps_old_speed_then_accel() {
    for (unit_name, expected_spd1, expected_hit_tick) in
        [("hovertank", 2.2_f64, 21), ("heavy_hovertank", 1.2_f64, 22)]
    {
        let mut w = flat_world(38, false);
        let u = spawn(&mut w, 0, unit_name, 400.0, 600.0);
        let fac = spawn(&mut w, 1, "land_factory_t1", 500.0, 600.0);
        assert!(w.set_mount_aim_spread(u, 0, Some(0.0)));
        let hp0 = w.unit(fac).unwrap().hp;

        let ev1 = w.step(&[attack(u, fac)]);
        assert_eq!(ev1.shots.len(), 1, "{unit_name} must release on tick 1");
        let pid = ev1.shots[0].projectile.unwrap();
        let p1 = w.projectiles().get(pid).unwrap();
        assert!(
            (p1.speed.to_f64() / 3.0 - expected_spd1).abs() < 0.01,
            "{unit_name} displayed speed after tick 1 must be {expected_spd1} px/t, got {}",
            p1.speed.to_f64() / 3.0
        );
        let mut hit = None;
        for tick in 2..=60 {
            w.step(&[]);
            if w.unit(fac).unwrap().hp < hp0 {
                hit = Some(tick);
                break;
            }
        }
        assert_eq!(
            hit,
            Some(expected_hit_tick),
            "{unit_name} east factory +100 px must hit at tick {expected_hit_tick}"
        );
    }
}

#[test]
fn g39_tank_aa_variants_centered_fixed_arc_no_accel_during_climb() {
    for (unit_name, aa_weapon_name, init_spd_px, expected_dmg) in [
        ("heavy_tank", "heavy_tank_aa", 0.5_f64, 50),
        ("mega_tank", "mega_tank_aa", 4.0_f64, 40),
    ] {
        let mut w = flat_world(39, false);
        let bee = spawn(&mut w, 1, "fire_bee", 500.0, 600.0);
        // Ensure target air unit is airborne (not landed at z=0) before spawning the AA tank.
        w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![bee],
                destination: px(500.0, 600.0),
                policy: RoutePolicy::default(),
                queued: false,
            },
        }]);
        w.step_ticks(40);
        let tank = spawn(&mut w, 0, unit_name, 400.0, 600.0);
        let hp0 = w.unit(bee).unwrap().hp;
        let expected_wid = core().weapon_by_code_name(aa_weapon_name).unwrap().id;

        let ev1 = w.step(&[attack(tank, bee)]);
        let shot = ev1
            .shots
            .iter()
            .find(|s| s.shooter == tank)
            .expect("tank AA must release on tick 1");
        assert_eq!(shot.weapon, expected_wid, "{unit_name} must fire AA weapon");
        // Centered at hull (400, 600), no copied aim offset (target_pos == bee center)
        assert!(
            (shot.origin.x.to_f64() * 20.0 - 400.0).abs() < 0.01,
            "{unit_name} AA origin X expected 400, got {}",
            shot.origin.x.to_f64() * 20.0
        );
        assert!(
            (shot.origin.y.to_f64() * 20.0 - 600.0).abs() < 0.01,
            "{unit_name} AA origin Y expected 600, got {}",
            shot.origin.y.to_f64() * 20.0
        );
        let bee_pos = w.unit(bee).unwrap().pos;
        assert!(
            (shot.target_pos.x.to_f64() - bee_pos.x.to_f64()).abs() < 0.05
                && (shot.target_pos.y.to_f64() - bee_pos.y.to_f64()).abs() < 0.05
        );
        let pid = shot.projectile.unwrap();
        // Step to tick 5 (z=10): still NO horizontal movement and NO speed acceleration!
        w.step_ticks(4);
        let p5 = w.projectiles().get(pid).unwrap();
        assert!(
            (p5.altitude.to_f64() * 20.0 - 10.0).abs() < 0.01,
            "{unit_name} AA tick 5 z must be 10 px"
        );
        assert!(
            (p5.pos.x.to_f64() * 20.0 - 400.0).abs() < 0.01,
            "{unit_name} AA at z=10 must not travel XY yet"
        );
        assert!(
            (p5.speed.to_f64() / 3.0 - init_spd_px).abs() < 0.01,
            "{unit_name} AA must not accelerate during fixed-rate climb"
        );
        // Tick 6: old z=10 not > 10, z becomes 12, still no XY. Tick 7: first XY travel!
        w.step_tick();
        assert!((w.projectiles().get(pid).unwrap().pos.x.to_f64() * 20.0 - 400.0).abs() < 0.01);
        w.step_tick();
        assert!(
            w.projectiles().get(pid).unwrap().pos.x.to_f64() * 20.0 > 400.1,
            "{unit_name} AA must begin XY travel on tick 7"
        );
        for _ in 0..80 {
            w.step(&[]);
            if w.unit(bee).unwrap().hp < hp0 {
                break;
            }
        }
        assert_eq!(hp0 - w.unit(bee).unwrap().hp, expected_dmg);
    }
}

#[test]
fn g40_missile_ship_surface_arc_vs_submerged_torpedo() {
    // Missile Ship surfaced vs Sea Factory +100 east: release 1, first XY tick 22 (zBefore=42), hit tick 89.
    let mut w = flat_world(40, true);
    let ship = spawn(&mut w, 0, "missile_ship", 400.0, 600.0);
    let fac = spawn(&mut w, 1, "sea_factory_t1", 500.0, 600.0);
    assert!(w.set_mount_aim_spread(ship, 0, Some(0.0)));
    let hp0 = w.unit(fac).unwrap().hp;
    let ev1 = w.step(&[attack(ship, fac)]);
    assert_eq!(ev1.shots.len(), 1);
    assert!((ev1.shots[0].origin.x.to_f64() * 20.0 - 406.0).abs() < 0.05);
    let pid = ev1.shots[0].projectile.unwrap();
    w.step_ticks(20);
    assert!((w.projectiles().get(pid).unwrap().pos.x.to_f64() * 20.0 - 406.0).abs() < 0.05);
    w.step_tick(); // tick 22: first XY travel
    assert!((w.projectiles().get(pid).unwrap().pos.x.to_f64() * 20.0 - 408.0).abs() < 0.05);
    let mut hit = None;
    for tick in 23..=100 {
        w.step_tick();
        if w.unit(fac).unwrap().hp < hp0 {
            hit = Some(tick);
            break;
        }
    }
    // Exact zero-spread binary32 tick: 21 climb + 38 cruise (406+38*2=482, d²=324<400) + 30 descent = 89.
    assert_eq!(
        hit,
        Some(89),
        "zero-spread missile ship surface missile must hit at tick 89"
    );
    assert_eq!(hp0 - w.unit(fac).unwrap().hp, 62);

    // Missile Ship underwater alternate vs submerged Heavy Sub: straight (no climb!), z starts at shooter-1.
    let mut w2 = flat_world(40, true);
    let sub_t = spawn(&mut w2, 1, "heavy_sub", 500.0, 600.0);
    w2.step_ticks(80);
    assert!(
        w2.unit(sub_t).unwrap().is_submerged,
        "heavy_sub must finish diving"
    );
    let ship2 = spawn(&mut w2, 0, "missile_ship", 400.0, 600.0);
    let ev_sub = w2.step(&[attack(ship2, sub_t)]);
    assert_eq!(ev_sub.shots.len(), 1);
    let p_torp = w2
        .projectiles()
        .get(ev_sub.shots[0].projectile.unwrap())
        .unwrap();
    assert!(
        p_torp.pos.x.to_f64() * 20.0 > 407.0 && p_torp.altitude.to_f64() * 20.0 <= 0.0,
        "missile ship underwater torpedo must travel straight without climb (got x={}, z={}, weapon={:?})",
        p_torp.pos.x.to_f64() * 20.0,
        p_torp.altitude.to_f64() * 20.0,
        p_torp.weapon_id
    );
}

#[test]
fn g40_attack_submarine_surface_arc_vs_submerged_torpedo() {
    // Attack Submarine: surfaced uses arc (warmup 10 -> release 11, hit 102); submerged travels straight.
    let mut w3 = flat_world(40, true);
    let asub = spawn(&mut w3, 0, "attack_submarine", 400.0, 600.0);
    let fac3 = spawn(&mut w3, 1, "sea_factory_t1", 500.0, 600.0);
    assert!(w3.set_mount_aim_spread(asub, 0, Some(0.0)));
    let hp3 = w3.unit(fac3).unwrap().hp;
    let mut rel3 = None;
    let mut hit3 = None;
    for tick in 1..=120 {
        let ev = if tick == 1 {
            w3.step(&[attack(asub, fac3)])
        } else {
            w3.step(&[])
        };
        if rel3.is_none() && ev.shots.iter().any(|s| s.shooter == asub) {
            rel3 = Some(tick);
        }
        if hit3.is_none() && w3.unit(fac3).unwrap().hp < hp3 {
            hit3 = Some(tick);
            break;
        }
    }
    // Exact zero-spread binary32 tick: warmup 10 (release 11) + 21 climb + 41 cruise (400+41*2=482) + 30 descent = 102.
    assert_eq!(
        rel3,
        Some(11),
        "surfaced attack sub warmup 10 releases at tick 11"
    );
    assert_eq!(
        hit3,
        Some(102),
        "zero-spread surfaced attack sub east +100 hits at tick 102"
    );

    // Submerged attack sub control: auto_dives_on_spawn submerges it; torpedo has no vertical climb.
    let mut w4 = flat_world(40, true);
    let asub4 = spawn(&mut w4, 0, "attack_submarine", 400.0, 600.0);
    w4.step_ticks(120);
    assert!(w4.unit(asub4).unwrap().is_submerged);
    let fac4 = spawn(&mut w4, 1, "sea_factory_t1", 500.0, 600.0);
    let mut sub_pid = None;
    for tick in 1..=30 {
        let ev = if tick == 1 {
            w4.step(&[attack(asub4, fac4)])
        } else {
            w4.step(&[])
        };
        if let Some(s) = ev.shots.iter().find(|s| s.shooter == asub4) {
            sub_pid = s.projectile;
            break;
        }
    }
    let sp = w4
        .projectiles()
        .get(sub_pid.expect("submerged torpedo"))
        .unwrap();
    assert!(
        sp.pos.x.to_f64() * 20.0 > 401.0 && sp.altitude.to_f64() * 20.0 <= 0.0,
        "submerged attack sub torpedo must move horizontally immediately with no climb"
    );
}

#[test]
fn g41_twelve_muzzle_corrections_and_tank_control() {
    let cases: &[(&str, f64, f64, bool)] = &[
        ("heavy_tank", 21.0, 0.0, true),
        ("mega_tank", 12.0, 0.0, false),
        ("tank_destroyer", 10.0, 0.0, false),
        ("gunship", 15.0, 0.0, true),
        ("scout", 7.0, 0.0, true),
        ("light_gunship", 9.0, 0.0, true),
        ("hovertank", 2.0, 0.0, true),
        ("heavy_hovertank", 16.0, 0.0, true),
        ("bug_ranged", 15.0, 0.0, true),
        ("bug_ranged_t2", 30.0, 0.0, true),
        ("bug_wasp", 10.0, 0.0, true),
        ("basic_mech", 16.0, 5.0, true),
        ("tank", 20.0, 0.0, true), // explicit control
    ];
    for &(name, expected_fwd, expected_lat, expects_copy_kl) in cases {
        let mut w = flat_world(41, false);
        let u = spawn(&mut w, 0, name, 400.0, 600.0);
        let t = spawn(&mut w, 1, "land_factory_t1", 500.0, 600.0);
        assert!(w.set_mount_aim_spread(u, 0, Some(0.0)));
        let mut shot_origin = None;
        for tick in 1..=20 {
            let ev = if tick == 1 {
                w.step(&[attack(u, t)])
            } else {
                w.step(&[])
            };
            if let Some(s) = ev.shots.iter().find(|s| s.shooter == u) {
                shot_origin = Some((s.origin.x.to_f64() * 20.0, s.origin.y.to_f64() * 20.0));
                break;
            }
        }
        let (ox, oy) = shot_origin.expect("unit must fire");
        assert!(
            (ox - (400.0 + expected_fwd)).abs() < 0.1 && (oy - (600.0 + expected_lat)).abs() < 0.1,
            "G41 {name}: expected muzzle ({}, {}), got ({ox}, {oy})",
            400.0 + expected_fwd,
            600.0 + expected_lat
        );

        // Verify copy_aim_offset policy (non-zero spread).
        let mut w2 = flat_world(41, false);
        let u2 = spawn(&mut w2, 0, name, 400.0, 600.0);
        let t2 = spawn(&mut w2, 1, "command_center", 500.0, 600.0);
        if name == "mega_tank" || name == "tank_destroyer" {
            for tick in 1..=20 {
                let ev = if tick == 1 {
                    w2.step(&[attack(u2, t2)])
                } else {
                    w2.step(&[])
                };
                if let Some(s) = ev.shots.iter().find(|s| s.shooter == u2) {
                    assert!(
                        !expects_copy_kl
                            && (s.target_pos.x.to_f64() * 20.0 - 500.0).abs() < 0.05
                            && (s.target_pos.y.to_f64() * 20.0 - 600.0).abs() < 0.05,
                        "G41 {name} must NOT copy aim offset (got {:?})",
                        s.target_pos
                    );
                    break;
                }
            }
        }
    }

    // Verify rotated turret produces exact rotated forward + lateral muzzle for basic_mech (+16 fwd, +5 lat at 90 deg South).
    let mut wr = flat_world(41, false);
    let bm = spawn(&mut wr, 0, "basic_mech", 400.0, 600.0);
    assert!(wr.set_turret_local_angle(bm, 0, AngleFx::QUARTER_TURN));
    let south = spawn(&mut wr, 1, "land_factory_t1", 400.0, 700.0);
    assert!(wr.set_mount_aim_spread(bm, 0, Some(0.0)));
    for tick in 1..=20 {
        let ev = if tick == 1 {
            wr.step(&[attack(bm, south)])
        } else {
            wr.step(&[])
        };
        if let Some(s) = ev.shots.iter().find(|s| s.shooter == bm) {
            // At 90° (+Y forward): cos=0, sin=1 -> x = 400 - 1*5 = 395, y = 600 + 1*16 = 616!
            assert!(
                (s.origin.x.to_f64() * 20.0 - 395.0).abs() < 0.1
                    && (s.origin.y.to_f64() * 20.0 - 616.0).abs() < 0.1,
                "rotated basic_mech muzzle expected (395, 616), got ({}, {})",
                s.origin.x.to_f64() * 20.0,
                s.origin.y.to_f64() * 20.0
            );
            break;
        }
    }
}
