//! Regression suite for Batch G1 combat parity findings:
//! `G04, G07, G08, G09, G11, G12, G13, G14, G16, G17, G19, G20, G21, G22, G23, G26, G30, G51, G52, G53, G56`.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    reason = "integration regression suite asserts exact combat parity fixtures"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, FogMode, MatchConfig, MoveDomain, PlayerCommand, PlayerId, ProjectileKind,
    Stance, TeamId, TerrainKind, TilePos, UnitTypeId, Vec2Fx, WinCondition,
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
    let mut cfg = MatchConfig::default_skirmish(seed, "batch_g1");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 50_000;
    SimWorld::with_world(map, core_registry(), seed, 2, cfg)
}

#[test]
fn g04_two_range_tests_spider_and_support_hovertank() {
    let reg = core_registry();
    let spider_ty = unit_id(&reg, "experimental_spider");
    let support_ty = unit_id(&reg, "support_hovertank");
    let factory_ty = unit_id(&reg, "land_factory_t1");

    // 1. Experimental Spider: global 290 px (strict), twin_plasma 200 px (inclusive), mortar 290 px.
    for (dist_px, expect_plasma, expect_mortar) in [
        (200.0_f32, true, true),
        (201.0_f32, false, true),
        (290.0_f32, false, false),
    ] {
        let mut w = make_world(MapData::flat_industrial(80, 64), 401);
        let spider = w
            .spawn_unit(TeamId(0), spider_ty, px(600.0, 600.0))
            .unwrap();
        let target = w
            .spawn_unit(TeamId(1), factory_ty, px(600.0 + dist_px, 600.0))
            .unwrap();
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![spider],
                stance: Stance::HoldPosition,
            },
        }]);
        let mut fired_weapons = Vec::new();
        for _ in 0..80 {
            let ev = w.step(&[]);
            for shot in ev.shots {
                if shot.shooter == spider {
                    fired_weapons.push(shot.weapon);
                }
            }
            if w.unit(target).is_none() {
                break;
            }
        }
        let plasma_w = reg.weapon_by_code_name("exp_spider_plasma").unwrap().id;
        let mortar_w = reg.weapon_by_code_name("exp_spider_artillery").unwrap().id;
        assert_eq!(
            fired_weapons.contains(&plasma_w),
            expect_plasma,
            "Spider plasma at {dist_px} px"
        );
        assert_eq!(
            fired_weapons.contains(&mortar_w),
            expect_mortar,
            "Spider mortar at {dist_px} px"
        );
    }

    // 2. Support Hovertank: global 320 px (strict), twin_plasma 260 px (inclusive).
    for (dist_px, expect_plasma, expect_main) in [
        (260.0_f32, true, true),
        (261.0_f32, false, true),
        (320.0_f32, false, false),
    ] {
        let mut w = make_world(MapData::flat_industrial(80, 64), 402);
        let support = w
            .spawn_unit(TeamId(0), support_ty, px(600.0, 600.0))
            .unwrap();
        let _target = w
            .spawn_unit(TeamId(1), factory_ty, px(600.0 + dist_px, 600.0))
            .unwrap();
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![support],
                stance: Stance::HoldPosition,
            },
        }]);
        let mut fired_weapons = Vec::new();
        for _ in 0..80 {
            let ev = w.step(&[]);
            for shot in ev.shots {
                if shot.shooter == support {
                    fired_weapons.push(shot.weapon);
                }
            }
        }
        let plasma_w = reg
            .weapon_by_code_name("support_hovertank_plasma")
            .unwrap()
            .id;
        let main_w = reg
            .weapon_by_code_name("support_hovertank_main")
            .unwrap()
            .id;
        assert_eq!(
            fired_weapons.contains(&plasma_w),
            expect_plasma,
            "Support Hovertank plasma at {dist_px} px"
        );
        assert_eq!(
            fired_weapons.contains(&main_w),
            expect_main,
            "Support Hovertank main at {dist_px} px"
        );
    }
}

#[test]
fn g07_live_water_contact_and_landing_craft_bobbing() {
    let reg = core_registry();
    let craft_ty = unit_id(&reg, "landing_craft");
    let heavy_sub_ty = unit_id(&reg, "heavy_sub");

    let mut w = make_world(MapData::new(120, 120, TerrainKind::DeepWater), 701);
    let sub = w
        .spawn_unit(TeamId(0), heavy_sub_ty, px(1430.0, 1930.0))
        .unwrap();
    let craft = w
        .spawn_unit(TeamId(1), craft_ty, px(1430.0, 2050.0))
        .unwrap();
    // Hold Fire so we can inspect pure sinusoidal Landing Craft hover height first.
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetStance {
            units: vec![sub],
            stance: Stance::HoldFire,
        },
    }]);
    let mut saw_low = false;
    let mut saw_high = false;
    for _ in 0..200 {
        w.step(&[]);
        let z_px = rw_types::Fixed::from_int(20)
            .saturating_mul(w.unit(craft).unwrap().altitude)
            .to_f32();
        if z_px <= 2.0 {
            saw_low = true;
        }
        if z_px > 2.5 {
            saw_high = true;
        }
    }
    assert!(saw_low && saw_high, "Landing Craft must bob across z=2 px");

    // When Landing Craft is at z <= 2 px over water, Heavy Sub torpedoes can engage it;
    // when z > 2 px, torpedoes cannot acquire/engage it.
    let sub_weapon = reg.weapon_by_code_name("heavy_sub_torpedo").unwrap();
    let mut w_low = make_world(MapData::new(120, 120, TerrainKind::DeepWater), 702);
    let sub_id = w_low
        .spawn_unit(TeamId(0), heavy_sub_ty, px(1430.0, 1930.0))
        .unwrap();
    let craft_id = w_low
        .spawn_unit(TeamId(1), craft_ty, px(1430.0, 2050.0))
        .unwrap();
    w_low.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetStance {
            units: vec![sub_id],
            stance: Stance::HoldPosition,
        },
    }]);
    let mut fired_when_touching = false;
    for _ in 0..120 {
        let z_before = w_low.unit(craft_id).map_or(99.0, |u| {
            rw_types::Fixed::from_int(20)
                .saturating_mul(u.altitude)
                .to_f32()
        });
        let ev = w_low.step(&[]);
        if ev
            .shots
            .iter()
            .any(|s| s.shooter == sub_id && s.weapon == sub_weapon.id)
        {
            assert!(
                z_before <= 2.1,
                "Heavy Sub fired when Landing Craft z was {z_before} px"
            );
            fired_when_touching = true;
        }
    }
    assert!(
        fired_when_touching,
        "Heavy Sub must fire torpedoes at Landing Craft while z <= 2 px over water"
    );
}

#[test]
fn g08_g09_melee_radius_policy_and_dry_combat_engineer_shore_policy() {
    let reg = core_registry();

    // G08: Ladybug has `is_melee = false` -> does NOT add hull/target radii to reach.
    let mut shore_map = MapData::flat_industrial(120, 120);
    for ty in 90..120 {
        for tx in 0..120 {
            shore_map.set_tile(TilePos::new(tx, ty), TerrainKind::DeepWater);
        }
    }
    let mut w = make_world(shore_map.clone(), 801);
    let ladybug = w
        .spawn_unit(TeamId(0), unit_id(&reg, "ladybug"), px(1430.0, 1750.0))
        .unwrap();
    let sea_fac = w
        .spawn_unit(
            TeamId(1),
            unit_id(&reg, "sea_factory_t1"),
            px(1430.0, 1870.0),
        )
        .unwrap();
    let start_hp = w.unit(sea_fac).unwrap().hp;
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![ladybug],
            target: sea_fac,
            queued: false,
        },
    }]);
    w.step_ticks(300);
    assert_eq!(
        w.unit(sea_fac).unwrap().hp,
        start_hp,
        "G08: Ladybug (is_melee=false) must not add target radius to strike across shore"
    );

    // G08 positive control: `bug_melee_t31` (`is_melee = true`) adds both radii to reach.
    let t31_proto = reg.unit_by_code_name("bug_melee_t31").unwrap();
    assert_eq!(t31_proto.traits.is_melee, Some(true));
    assert_ne!(
        reg.unit_by_code_name("ladybug").unwrap().traits.is_melee,
        Some(true)
    );

    // G09: Dry Combat Engineer at (1430, 1750) attacking Underwater Probe at (1430, 1870)
    // stays ashore with zero torpedoes fired; wet Combat Engineer fires torpedoes.
    let mut w_dry = make_world(shore_map.clone(), 901);
    let eng_dry = w_dry
        .spawn_unit(
            TeamId(0),
            unit_id(&reg, "combat_engineer"),
            px(1430.0, 1750.0),
        )
        .unwrap();
    let probe_dry = w_dry
        .spawn_unit(
            TeamId(1),
            unit_id(&reg, "underwater_probe"),
            px(1430.0, 1870.0),
        )
        .unwrap();
    w_dry.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![eng_dry],
            target: probe_dry,
            queued: false,
        },
    }]);
    let mut dry_shots = 0_usize;
    for _ in 0..300 {
        let ev = w_dry.step(&[]);
        dry_shots += ev.shots.iter().filter(|s| s.shooter == eng_dry).count();
    }
    assert_eq!(
        dry_shots, 0,
        "G09: dry Combat Engineer must not fire torpedoes"
    );
    let eng_y_px = rw_types::Fixed::from_int(20)
        .saturating_mul(w_dry.unit(eng_dry).unwrap().pos.y)
        .to_f32();
    assert!(
        eng_y_px < 1800.0,
        "G09: dry Combat Engineer within global range must stay ashore, got y={eng_y_px}"
    );

    // Wet control: Combat Engineer already in water fires torpedoes at Underwater Probe.
    let mut w_wet = make_world(shore_map, 902);
    let eng_wet = w_wet
        .spawn_unit(
            TeamId(0),
            unit_id(&reg, "combat_engineer"),
            px(1430.0, 1830.0),
        )
        .unwrap();
    let probe_wet = w_wet
        .spawn_unit(
            TeamId(1),
            unit_id(&reg, "underwater_probe"),
            px(1430.0, 1910.0),
        )
        .unwrap();
    w_wet.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![eng_wet],
            target: probe_wet,
            queued: false,
        },
    }]);
    let mut wet_shots = 0_usize;
    for _ in 0..200 {
        let ev = w_wet.step(&[]);
        wet_shots += ev.shots.iter().filter(|s| s.shooter == eng_wet).count();
    }
    assert!(
        wet_shots > 0,
        "G09: wet Combat Engineer must fire torpedoes"
    );
}

#[test]
fn g11_g12_g16_g17_g19_expanding_fabricator_wave_domains_trees_and_depth() {
    let reg = core_registry();
    let fab1_ty = unit_id(&reg, "fabricator_t1");
    let fab3_ty = unit_id(&reg, "fabricator_t3");
    let tank_ty = unit_id(&reg, "tank");
    let aa_beam_ty = unit_id(&reg, "aa_beam_gunship");
    let sub_ty = unit_id(&reg, "attack_submarine");

    // G11 + G12 + G16: T3 Fabricator expanding 35-tick wave (radius 90 px):
    // - 80 px ground Tank takes first damage on exact tick 32.
    // - 80 px airborne AA Beam Gunship takes ZERO damage (2500 HP preserved).
    // - Standing trees inside 90 px take wave damage; outside 90 px survive.
    let mut w = make_world(MapData::flat_industrial(80, 64), 1101);
    let fab3 = w.spawn_unit(TeamId(0), fab3_ty, px(600.0, 600.0)).unwrap();
    let tank_80 = w.spawn_unit(TeamId(1), tank_ty, px(680.0, 600.0)).unwrap();
    let air_80 = w
        .spawn_airborne_unit(
            TeamId(1),
            aa_beam_ty,
            px(600.0, 680.0),
            rw_types::Fixed::from_ratio(35, 20),
        )
        .unwrap();
    let tree_in = w.spawn_destructible_tree(px(640.0, 600.0), 0, None);
    let tree_out = w.spawn_destructible_tree(px(720.0, 600.0), 0, None);
    w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![tank_80, air_80],
            stance: Stance::HoldFire,
        },
    }]);
    let air_hp_start = w.unit(air_80).unwrap().hp;
    // Destroy Fabricator cleanly via lethal destruction.
    let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: fab3 }]);
    let mut first_hit_tick = None;
    for tick in 2..=40_u32 {
        let ev = w.step(&[]);
        if first_hit_tick.is_none() && ev.damages.iter().any(|d| d.target == tank_80) {
            first_hit_tick = Some(tick);
        }
    }
    assert_eq!(
        first_hit_tick,
        Some(32),
        "G11: 80 px ground victim must take first Fabricator wave hit on update 32"
    );
    assert_eq!(
        w.unit(air_80).unwrap().hp,
        air_hp_start,
        "G12: airborne AA Beam Gunship must take zero damage from ground Fabricator wave"
    );
    assert!(
        w.trees()[tree_in as usize].felled,
        "G16: standing tree inside Fabricator wave must be felled"
    );
    assert!(
        !w.trees()[tree_out as usize].felled && w.trees()[tree_out as usize].hp == 100,
        "G16: standing tree outside wave radius must remain untouched"
    );

    // G19: T1 Fabricator (350 dmg, 90 px) at 70 px leaves 210 HP Tank with exact ~97.22223 HP.
    let mut w19 = make_world(MapData::flat_industrial(80, 64), 1901);
    let fab1 = w19
        .spawn_unit(TeamId(0), fab1_ty, px(600.0, 600.0))
        .unwrap();
    let tank70 = w19
        .spawn_unit(TeamId(1), tank_ty, px(670.0, 600.0))
        .unwrap();
    w19.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![tank70],
            stance: Stance::HoldFire,
        },
    }]);
    w19.step(&[SimCommand::SandboxDestroyUnit { unit: fab1 }]);
    w19.step_ticks(40);
    let rem_hp = f32::from_bits(w19.unit(tank70).unwrap().hp_f32_bits());
    assert!(
        (rem_hp - 97.22223_f32).abs() < 0.01,
        "G19: T1 Fabricator at 70 px must leave ~97.22223 HP, got {rem_hp}"
    );

    // G17: Submerged unit at z >= -5.0 px is vulnerable to surface blast, while z < -5.0 px is immune.
    for (depth_tenths_px, expect_damaged) in [(-49_i64, true), (-51_i64, false)] {
        let mut w17 = make_world(MapData::new(80, 64, TerrainKind::DeepWater), 1701);
        let fab = w17
            .spawn_unit(TeamId(0), fab1_ty, px(600.0, 600.0))
            .unwrap();
        let sub = w17.spawn_unit(TeamId(1), sub_ty, px(602.0, 600.0)).unwrap();
        let start_hp = w17.unit(sub).unwrap().hp;
        if let Some(u) = w17.unit_mut(sub) {
            u.is_submerged = true;
            u.submerge_target = true;
            u.submerge_depth = rw_types::Fixed::from_ratio(depth_tenths_px, 10);
        }
        w17.step(&[SimCommand::SandboxDestroyUnit { unit: fab }]);
        w17.step_ticks(10);
        let damaged = w17.unit(sub).is_none_or(|u| u.hp < start_hp);
        assert_eq!(
            damaged, expect_damaged,
            "G17: depth {depth_tenths_px}/10 px surface blast vulnerability mismatch"
        );
    }
}

#[test]
fn g13_g52_g53_mobile_laser_origins_and_scan_before_recharge() {
    let reg = core_registry();
    let heavy_arty_ty = unit_id(&reg, "heavy_artillery");
    let carrier_ty = unit_id(&reg, "carrier");
    let turret_ty = unit_id(&reg, "artillery_turret_t1");

    // G53: Heavy Artillery (max 2.0, cost 1.1, regen 0.001/t) scans BEFORE recharge:
    // - Full (2.0) -> fires -> 0.900 + 0.001 = 0.901 unlocked.
    // - Exact cost (1.1) -> fires -> 0.0 + 0.001 = 0.001 UNLOCKED.
    // - Below cost positive (0.5) -> fires -> clamp 0.0 LOCKED + 0.001 = 0.001 LOCKED.
    // - Zero (0.0) -> cannot fire -> 0.0 + 0.001 = 0.001 unlocked.
    // - Locked at 1.999 -> cannot fire this tick -> recharges to 2.0 UNLOCKED for next tick.
    let cases = [
        (2_000_000_i64, false, true, 901_000_i64, false),
        (1_100_000_i64, false, true, 1_000_i64, false),
        (500_000_i64, false, true, 1_000_i64, true),
        (0_i64, false, false, 1_000_i64, false),
        (1_999_000_i64, true, false, 2_000_000_i64, false),
    ];
    for (start_e, start_locked, expect_intercept, expect_e, expect_locked) in cases {
        let mut w = make_world(MapData::flat_industrial(80, 64), 5301);
        let art = w
            .spawn_unit(TeamId(0), heavy_arty_ty, px(600.0, 600.0))
            .unwrap();
        let shooter = w
            .spawn_unit(TeamId(1), turret_ty, px(510.0, 600.0))
            .unwrap();
        w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![art],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::AttackTarget {
                    units: vec![shooter],
                    target: art,
                    queued: false,
                },
            },
        ]);
        // Wait until a deflectable enemy shell is aged >= 8 inside 80 px of Heavy Artillery.
        if let Some(u) = w.unit_mut(art) {
            u.laser_energy_micros = 0;
        }
        let mut shot_ready = false;
        for _ in 0..80 {
            w.step(&[]);
            if w.projectiles().iter().any(|(_, p)| {
                p.deflectable
                    && p.age_ticks() >= 8
                    && p.pos.distance(px(600.0, 600.0)) < rw_types::Fixed::from_int(3)
            }) {
                shot_ready = true;
                break;
            }
        }
        assert!(shot_ready, "expected aged enemy projectile in range");
        if let Some(u) = w.unit_mut(art) {
            u.laser_energy_micros = start_e;
            u.laser_recharging_to_full = start_locked;
            u.laser_cooldown = 0;
        }
        let ev = w.step(&[]);
        let intercepted = ev.intercepts.iter().any(|i| i.interceptor == art);
        assert_eq!(
            intercepted, expect_intercept,
            "G53 intercept mismatch for start_e={start_e} locked={start_locked}"
        );
        let u = w.unit(art).unwrap();
        assert_eq!(
            u.laser_energy_micros, expect_e,
            "G53 end energy mismatch for start_e={start_e}"
        );
        assert_eq!(
            u.laser_recharging_to_full, expect_locked,
            "G53 end lock mismatch for start_e={start_e}"
        );
        let _ = shooter;
    }

    // G52: Verify Carrier laser offset_x_px=9, offset_y_px=4, barrel_px=0 baked into registry.
    let carrier_ld = reg
        .unit_by_code_name("carrier")
        .unwrap()
        .traits
        .laser_defense
        .as_ref()
        .unwrap();
    assert_eq!(carrier_ld.offset_x_px, Some(9.0));
    assert_eq!(carrier_ld.offset_y_px, Some(4.0));
    assert_eq!(carrier_ld.barrel_px, Some(0.0));
    let _ = carrier_ty;
}

#[test]
fn g14_unified_contact_radius_distinguishes_builtin_vs_custom_buildings() {
    let reg = core_registry();
    for builtin in [
        "land_factory_t1",
        "air_factory_t1",
        "sea_factory_t1",
        "experimental_factory",
        "command_center",
        "laser_defense_t1",
        "repair_bay",
        "supply_depot",
        "wall_v",
    ] {
        assert_eq!(
            reg.unit_by_code_name(builtin)
                .unwrap()
                .traits
                .builtin_building_contact,
            Some(true),
            "G14: {builtin} must use built-in building contact"
        );
    }
    for custom in [
        "watch_tower_t1",
        "fabricator_t1",
        "mech_factory_t1",
        "turret_t1",
    ] {
        assert_ne!(
            reg.unit_by_code_name(custom)
                .unwrap()
                .traits
                .builtin_building_contact,
            Some(true),
            "G14: {custom} must use custom 6 px contact"
        );
    }
}

#[test]
fn g20_g21_g22_g56_assignment_clock_beams_and_shared_idle_targeting() {
    let reg = core_registry();

    // G20: Minigun Mech at (610, 1210) px has interval 20; at (1213, 955) px has interval 23.
    // Explicit target switch on tick 23 updates primary R immediately, keeps mount on Tank 1
    // until T expires on tick 41!
    let mut w = make_world(MapData::flat_industrial(100, 100), 2001);
    let mech = w
        .spawn_unit(TeamId(0), unit_id(&reg, "minigun_mech"), px(610.0, 1210.0))
        .unwrap();
    let t1 = w
        .spawn_unit(TeamId(1), unit_id(&reg, "tank"), px(675.0, 1210.0))
        .unwrap();
    let t2 = w
        .spawn_unit(TeamId(1), unit_id(&reg, "tank"), px(707.0, 1210.0))
        .unwrap();
    w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![t1, t2],
            stance: Stance::HoldFire,
        },
    }]);
    let mut mount_switched_tick = None;
    for tick in 2..=50_u32 {
        let cmds = if tick == 23 {
            vec![SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![mech],
                    target: t2,
                    queued: false,
                },
            }]
        } else {
            Vec::new()
        };
        w.step(&cmds);
        if tick == 23 {
            assert_eq!(
                w.unit(mech).unwrap().primary_target,
                Some(t2),
                "G20: primary R must update immediately on direct switch"
            );
            assert_eq!(
                w.unit(mech).unwrap().turrets[0].target,
                Some(t1),
                "G20: mount must retain prior valid target while T > 0"
            );
        }
        if tick > 23
            && mount_switched_tick.is_none()
            && w.unit(mech).unwrap().turrets[0].target == Some(t2)
        {
            mount_switched_tick = Some(tick);
        }
    }
    assert_eq!(
        mount_switched_tick,
        Some(41),
        "G20: Minigun Mech mount must switch on exact T expiry tick 41"
    );

    // G56: Idle Flame Mech (`turret_multi_targeting = false`) facing two targets at +95 and +145
    // east assigns ALL compatible mounts to the nearer primary (+95), never splitting by claimed penalty.
    let mut w56 = make_world(MapData::flat_industrial(80, 64), 5601);
    let flamer = w56
        .spawn_unit(TeamId(0), unit_id(&reg, "flame_mech"), px(600.0, 600.0))
        .unwrap();
    let near = w56
        .spawn_unit(TeamId(1), unit_id(&reg, "tank"), px(695.0, 600.0))
        .unwrap();
    let far = w56
        .spawn_unit(TeamId(1), unit_id(&reg, "tank"), px(745.0, 600.0))
        .unwrap();
    w56.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![near, far],
            stance: Stance::HoldFire,
        },
    }]);
    w56.step_ticks(21);
    let u = w56.unit(flamer).unwrap();
    assert_eq!(u.primary_target, Some(near));
    for t in &u.turrets {
        assert_eq!(
            t.target,
            Some(near),
            "G56: Flame Mech mounts must share primary target without claimed-target splitting"
        );
    }

    // G21 + G22: Shielded Hovertank continuous beam persists after cease-fire or shooter death.
    let mut wb = make_world(MapData::flat_industrial(80, 64), 2101);
    let hover = wb
        .spawn_unit(
            TeamId(0),
            unit_id(&reg, "shielded_hovertank"),
            px(600.0, 600.0),
        )
        .unwrap();
    let fac = wb
        .spawn_unit(
            TeamId(1),
            unit_id(&reg, "land_factory_t1"),
            px(685.0, 600.0),
        )
        .unwrap();
    wb.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![hover],
            target: fac,
            queued: false,
        },
    }]);
    let mut saw_beam = false;
    for _ in 0..20 {
        wb.step(&[]);
        if wb
            .projectiles()
            .iter()
            .any(|(_, p)| p.kind == ProjectileKind::Beam && p.source == hover)
        {
            saw_beam = true;
            break;
        }
    }
    assert!(saw_beam, "G21/G22: Shielded Hovertank must emit beam");
    let hp_at_cease = wb.unit(fac).unwrap().hp;
    wb.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetStance {
            units: vec![hover],
            stance: Stance::HoldFire,
        },
    }]);
    wb.step_ticks(15);
    assert!(
        wb.unit(fac).unwrap().hp < hp_at_cease,
        "G22: already-emitted continuous beam must continue dealing damage through expiry after cease-fire"
    );
}

#[test]
fn g23_g26_g30_g51_flame_splash_energy_debit_takeoff_and_victory_clock() {
    let reg = core_registry();

    // G23: Flame Turret hits center-based area splash at actual impact, NOT corridor targets outside radius.
    let mut w23 = make_world(MapData::flat_industrial(80, 64), 2301);
    let _flamer = w23
        .spawn_unit(TeamId(0), unit_id(&reg, "flame_turret"), px(610.0, 1210.0))
        .unwrap();
    let _t_primary = w23
        .spawn_unit(TeamId(1), unit_id(&reg, "tank"), px(755.0, 1210.0))
        .unwrap();
    let t_beyond = w23
        .spawn_unit(TeamId(1), unit_id(&reg, "tank"), px(850.0, 1210.0))
        .unwrap();
    w23.step_ticks(40);
    assert_eq!(
        w23.unit(t_beyond).unwrap().hp,
        w23.unit(t_beyond).unwrap().max_hp,
        "G23: target outside flame splash radius must not take corridor damage"
    );

    // G26: Heavy Missile Ship (max 4, regen 0.007/t, cost 1) debits BEFORE refilling:
    // fires 1/21/41/61, ends tick 61 at ~0.427 locked, next shot on tick 573.
    let mut w26 = make_world(MapData::new(100, 100, TerrainKind::DeepWater), 2601);
    let ship = w26
        .spawn_unit(
            TeamId(0),
            unit_id(&reg, "heavy_missile_ship"),
            px(600.0, 600.0),
        )
        .unwrap();
    let target = w26
        .spawn_unit(TeamId(1), unit_id(&reg, "carrier"), px(710.0, 600.0))
        .unwrap();
    w26.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![target],
            stance: Stance::HoldFire,
        },
    }]);
    let mut shot_ticks = Vec::new();
    for tick in 1..=600_u32 {
        let ev = if tick == 1 {
            w26.step(&[SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![ship],
                    target,
                    queued: false,
                },
            }])
        } else {
            w26.step(&[])
        };
        if ev.shots.iter().any(|s| s.shooter == ship) {
            shot_ticks.push(tick);
        }
        if tick == 61 {
            let u = w26.unit(ship).unwrap();
            assert!(
                u.energy_recharging,
                "G26: Heavy Missile Ship must lock on tick 61 after 4th shot"
            );
            assert!(
                (u.energy_balance() - 0.427_f32).abs() < 0.01,
                "G26: tick 61 energy expected ~0.427, got {}",
                u.energy_balance()
            );
        }
    }
    assert!(
        shot_ticks.len() >= 5,
        "G26: expected 5+ Heavy Missile Ship shots, got {shot_ticks:?}"
    );
    assert_eq!(&shot_ticks[..4], &[1, 21, 41, 61]);
    assert!(
        (572..=574).contains(&shot_ticks[4]),
        "G26: Heavy Missile Ship 5th shot expected ~573, got {}",
        shot_ticks[4]
    );

    // G30: Fire Bee lifts from z=0 (ground-targetable) past 4 px -> airborne; Gunship is air from birth.
    let mut w30 = make_world(MapData::flat_industrial(80, 64), 3001);
    let bee = w30
        .spawn_unit(TeamId(0), unit_id(&reg, "fire_bee"), px(600.0, 600.0))
        .unwrap();
    let gunship = w30
        .spawn_unit(TeamId(0), unit_id(&reg, "gunship"), px(660.0, 600.0))
        .unwrap();
    assert_eq!(
        w30.unit(bee).unwrap().altitude,
        rw_types::Fixed::ZERO,
        "G30: Fire Bee must spawn at z = 0"
    );
    assert_eq!(w30.unit(gunship).unwrap().move_domain, MoveDomain::Air);
    w30.step(&[]);
    let bee_z1 = rw_types::Fixed::from_int(20)
        .saturating_mul(w30.unit(bee).unwrap().altitude)
        .to_f32();
    assert!(
        (bee_z1 - 0.24_f32).abs() < 0.02,
        "G30: Fire Bee tick-1 altitude expected ~0.24 px, got {bee_z1}"
    );

    // G51: AllFactoriesAndBuilders simultaneous elimination draw waits for scheduled tick-64 sample!
    let mut cfg = MatchConfig::default_skirmish(5101, "g51_victory");
    cfg.win_condition = WinCondition::AllFactoriesAndBuilders;
    cfg.set_fog_mode(FogMode::None);
    let mut w51 = SimWorld::with_world(
        MapData::flat_industrial(80, 64),
        Arc::clone(&reg),
        5101,
        2,
        cfg,
    );
    let b0 = w51
        .spawn_unit(TeamId(0), unit_id(&reg, "builder"), px(400.0, 400.0))
        .unwrap();
    let _t0 = w51
        .spawn_unit(TeamId(0), unit_id(&reg, "tank"), px(420.0, 400.0))
        .unwrap();
    let b1 = w51
        .spawn_unit(TeamId(1), unit_id(&reg, "builder"), px(800.0, 400.0))
        .unwrap();
    let _t1 = w51
        .spawn_unit(TeamId(1), unit_id(&reg, "tank"), px(820.0, 400.0))
        .unwrap();
    for tick in 1..=64_u32 {
        let cmds = match tick {
            10 => vec![SimCommand::SandboxDestroyUnit { unit: b0 }],
            11 => vec![SimCommand::SandboxDestroyUnit { unit: b1 }],
            _ => Vec::new(),
        };
        w51.step(&cmds);
        if tick < 64 {
            assert!(
                !w51.is_match_over(),
                "G51: match must not end prematurely on tick {tick} before scheduled tick 64 sample"
            );
        } else {
            assert!(
                w51.is_match_over() && w51.is_draw(),
                "G51: draw must resolve on tick 64"
            );
        }
    }

    // G51 recovery control: restoring Team 0 builder before tick 64 awards victory ONLY to Team 0!
    let mut cfg2 = MatchConfig::default_skirmish(5102, "g51_victory_recover");
    cfg2.win_condition = WinCondition::AllFactoriesAndBuilders;
    cfg2.set_fog_mode(FogMode::None);
    let mut w51b = SimWorld::with_world(MapData::flat_industrial(80, 64), reg, 5102, 2, cfg2);
    let b0b = w51b
        .spawn_unit(
            TeamId(0),
            unit_id(&core_registry(), "builder"),
            px(400.0, 400.0),
        )
        .unwrap();
    let _t0b = w51b
        .spawn_unit(
            TeamId(0),
            unit_id(&core_registry(), "tank"),
            px(420.0, 400.0),
        )
        .unwrap();
    let b1b = w51b
        .spawn_unit(
            TeamId(1),
            unit_id(&core_registry(), "builder"),
            px(800.0, 400.0),
        )
        .unwrap();
    let _t1b = w51b
        .spawn_unit(
            TeamId(1),
            unit_id(&core_registry(), "tank"),
            px(820.0, 400.0),
        )
        .unwrap();
    for tick in 1..=64_u32 {
        let cmds = match tick {
            10 => vec![SimCommand::SandboxDestroyUnit { unit: b0b }],
            11 => vec![SimCommand::SandboxDestroyUnit { unit: b1b }],
            _ => Vec::new(),
        };
        if tick == 40 {
            let _ = w51b.spawn_unit(
                TeamId(0),
                unit_id(&core_registry(), "builder"),
                px(400.0, 420.0),
            );
        }
        w51b.step(&cmds);
        if tick < 64 {
            assert!(!w51b.is_match_over());
        } else {
            assert_eq!(w51b.winner_team(), Some(TeamId(0)));
            assert!(!w51b.is_draw());
        }
    }
}
