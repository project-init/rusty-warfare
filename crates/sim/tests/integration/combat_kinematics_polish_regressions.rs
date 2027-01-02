//! Root-cause combat, turret kinematics, and rotation parity regressions covering:
//! 1. Fresh fixed-wing `interceptor` (2-turret pivot+slave) & `heavy_interceptor` unrestricted
//!    360-degree turret acquisition at 90/180 degrees.
//! 2. `aa_turret_t2` / `aa_turret_t3` 3-turret linked hierarchy aborting second-barrel shots when
//!    an evading air target leaves range, plus declarative turret `idle_spin_deg` and 70-tick
//!    engagement hold across all 9 spinning mounts.
//! 3. `mega_tank` single physical turret AA handoff, built-in RNG stream parity
//!    (`heavy_hovertank`, `command_center`), `flying_fortress` aim-offset copy, and
//!    `underwater_probe` post-movement fixed-firing unlock on tick 3.
//! 4. Rising air-target AA splash & flight wobble parity (`carrier`, `mech_engineer`,
//!    `anti_air_mech`, `missile_airship`).
//! 5. `helicopter` `turret_rotate_with_body = false` approach heading hold, `heavy_battleship`
//!    torpedo aim-offset arrival timing, and exact binary32 turret turn speeds
//!    (`support_hovertank`, `fire_bee`).

#![expect(
    clippy::expect_used,
    reason = "parity regression fixtures require intact core mod registry and valid spawns"
)]

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    TeamId, TerrainKind, Vec2Fx,
};

fn core_registry() -> &'static Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    REG.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("load core mod registry")
                .registry,
        )
    })
}

fn px(x: i64, y: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20))
}

fn duel_config() -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(123, "combat_kinematics_polish");
    cfg.starting_credits = 1_000_000;
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.fog_mode = Some(FogMode::None);
    cfg.players = (0..3)
        .map(|i| PlayerSlot {
            id: PlayerId(i),
            name: format!("p{i}"),
            team: TeamId(i % 2),
            control: PlayerControl::Human,
            color_index: i,
        })
        .collect();
    cfg
}

struct DuelResult {
    flight_starts: Vec<u32>,
    damage_ticks: Vec<u32>,
    end_hp: f32,
}

fn run_duel(
    actor: &str,
    water: bool,
    target: &str,
    distance_px: i64,
    angle_deg: i32,
    ticks: u32,
) -> DuelResult {
    let reg = Arc::clone(core_registry());
    let terrain = if water {
        TerrainKind::DeepWater
    } else {
        TerrainKind::IndustrialFloor
    };
    let mut world =
        SimWorld::with_world(MapData::new(128, 72, terrain), reg, 123, 2, duel_config());
    let actor_ty = world
        .registry()
        .unit_by_code_name(actor)
        .expect("actor type")
        .id;
    let target_ty = world
        .registry()
        .unit_by_code_name(target)
        .expect("target type")
        .id;
    let a = world
        .spawn_unit_for_player(PlayerId(0), actor_ty, px(610, 610))
        .expect("spawn actor");
    let (dx, dy) = match angle_deg {
        0 => (distance_px, 0),
        90 => (0, distance_px),
        180 => (-distance_px, 0),
        _ => unreachable!("test matrix only uses 0, 90, or 180 degrees"),
    };
    let b = world
        .spawn_unit_for_player(PlayerId(1), target_ty, px(610 + dx, 610 + dy))
        .expect("spawn target");
    let atk = SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![a],
            target: b,
            queued: false,
        },
    };
    let mut hp = f32::from_bits(world.unit(b).expect("target alive").hp_f32_bits());
    let mut seen: BTreeMap<u64, u32> = BTreeMap::new();
    let mut flight_starts = Vec::new();
    let mut damage_ticks = Vec::new();
    for tick in 1..=ticks {
        let _ = world.step(if tick == 1 {
            std::slice::from_ref(&atk)
        } else {
            &[]
        });
        for q in world.projectiles().dense_slice() {
            if q.source == a && !seen.contains_key(&q.spawn_seq) {
                seen.insert(q.spawn_seq, tick);
                flight_starts.push(tick);
            }
        }
        let now = world
            .unit(b)
            .map_or(0.0_f32, |u| f32::from_bits(u.hp_f32_bits()));
        if now < hp {
            damage_ticks.push(tick);
        }
        hp = now;
        if world.unit(b).is_none() {
            break;
        }
    }
    DuelResult {
        flight_starts,
        damage_ticks,
        end_hp: hp,
    }
}

#[test]
fn cluster1_fresh_fixed_wing_interceptors_turn_without_spurious_hull_arc() {
    // Neither interceptor nor heavy_interceptor restricts turret traverse; both turn their
    // unrestricted nose pivot from tick 19 when the air target clears lift height instead of
    // pre-turning their hull from tick 1.
    let ic90 = run_duel("interceptor", false, "spy_drone", 100, 90, 240);
    let ic180 = run_duel("interceptor", false, "spy_drone", 100, 180, 240);
    assert_eq!(ic90.flight_starts[0], 38);
    assert_eq!(ic180.flight_starts[0], 54);
    assert!(
        (ic90.end_hp - 1393.8).abs() < 0.2,
        "interceptor 90 deg end HP: {}",
        ic90.end_hp
    );
    assert!(
        (ic180.end_hp - 1392.1).abs() < 0.2,
        "interceptor 180 deg end HP: {}",
        ic180.end_hp
    );

    let hi90 = run_duel("heavy_interceptor", false, "spy_drone", 100, 90, 240);
    let hi180 = run_duel("heavy_interceptor", false, "spy_drone", 100, 180, 240);
    assert_eq!(&hi90.flight_starts[..2], &[43, 43]);
    assert_eq!(&hi180.flight_starts[..2], &[69, 69]);
    assert!(
        (hi90.end_hp - 1230.4).abs() < 0.2,
        "heavy_interceptor 90 deg end HP: {}",
        hi90.end_hp
    );
    assert!(
        (hi180.end_hp - 1275.9).abs() < 0.2,
        "heavy_interceptor 180 deg end HP: {}",
        hi180.end_hp
    );
}

#[test]
fn cluster2_aa_turret_t3_evade_aborts_second_barrel_and_idle_spin_advances() {
    // 1. Linked 3-turret AA T3 aborts its 25-tick second barrel when an evading spy_drone
    //    leaves range immediately after the first launch (evade case 4).
    let reg = Arc::clone(core_registry());
    let mut world = SimWorld::with_world(
        MapData::new(128, 72, TerrainKind::IndustrialFloor),
        reg,
        123,
        2,
        duel_config(),
    );
    let aa_ty = world
        .registry()
        .unit_by_code_name("aa_turret_t3")
        .expect("aa_turret_t3")
        .id;
    let drone_ty = world
        .registry()
        .unit_by_code_name("spy_drone")
        .expect("spy_drone")
        .id;
    let a = world
        .spawn_unit_for_player(PlayerId(0), aa_ty, px(610, 610))
        .expect("spawn aa_turret_t3");
    let b = world
        .spawn_unit_for_player(PlayerId(1), drone_ty, px(710, 610))
        .expect("spawn spy_drone");
    let atk = SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![a],
            target: b,
            queued: false,
        },
    };
    let mut seen_seqs = BTreeMap::<u64, u32>::new();
    let mut jumped = false;
    for tick in 1..=900 {
        let _ = world.step(if tick == 1 {
            std::slice::from_ref(&atk)
        } else {
            &[]
        });
        for q in world.projectiles().dense_slice() {
            if q.source == a {
                seen_seqs.entry(q.spawn_seq).or_insert(tick);
            }
        }
        if !seen_seqs.is_empty() && !jumped {
            jumped = true;
            // Relocate target to (2100, 910) px (~1520 px away, well beyond 400 px AA range).
            let u = world.unit_mut(b).expect("drone alive");
            u.pos = px(2100, 910);
            u.prev_pos = u.pos;
        }
    }
    assert_eq!(
        seen_seqs.len(),
        1,
        "linked second barrel must not fire after target evades out of range"
    );
    let end_hp = f32::from_bits(world.unit(b).expect("drone survives").hp_f32_bits());
    assert!(
        (end_hp - 1365.684).abs() < 0.5,
        "evading spy_drone takes only 1 missile (~1365.68 HP), got {end_hp}"
    );

    // 2. Idle spin advances turret yaw continuously while idle, then locks for 70 ticks on aim.
    let mut spin_world = SimWorld::with_world(
        MapData::new(64, 64, TerrainKind::DeepWater),
        Arc::clone(core_registry()),
        123,
        2,
        duel_config(),
    );
    let ship_ty = spin_world
        .registry()
        .unit_by_code_name("heavy_aa_ship")
        .expect("heavy_aa_ship")
        .id;
    let ship = spin_world
        .spawn_unit_for_player(PlayerId(0), ship_ty, px(400, 400))
        .expect("spawn heavy_aa_ship");
    spin_world.step_ticks(10);
    let pivot = &spin_world.unit(ship).expect("ship alive").turrets[0];
    let deg = f32::from_bits(pivot.world_angle_f32_bits);
    assert!(
        (deg - 8.0_f32).abs() < 1e-4,
        "heavy_aa_ship pivot should spin +0.8 deg/tick * 10 = 8.0 deg, got {deg}"
    );
    assert_eq!(pivot.idle_recenter_ticks, 0);
}

#[test]
fn cluster3_mega_tank_shared_turret_builtin_rng_and_probe_fixed_firing() {
    // 1. mega_tank 180 deg AA turn (long case 47): exact launch tick 88 with shared physical turret.
    let mega = run_duel("mega_tank", false, "spy_drone", 100, 180, 300);
    assert_eq!(&mega.flight_starts[..3], &[88, 158, 228]);

    // 2. Built-in unit RNG stream parity: heavy_hovertank (yaw 143) & command_center (yaw 69).
    let hh = run_duel("heavy_hovertank", false, "land_factory_t1", 100, 180, 240);
    assert_eq!(hh.damage_ticks, vec![94, 168, 239]);
    assert!((hh.end_hp - 1080.0).abs() < 0.01);

    let cc = run_duel("command_center", false, "land_factory_t1", 100, 0, 240);
    assert_eq!(cc.damage_ticks, vec![75, 145, 218]);

    // 3. flying_fortress copy_aim_offset (yaw 102) exact end HP.
    let ff = run_duel("flying_fortress", false, "land_factory_t1", 100, 0, 240);
    assert!((ff.end_hp - 570.0).abs() < 0.01, "ff end_hp={}", ff.end_hp);

    // 4. underwater_probe post-movement fixed-firing unlock (yaw 288): fires at tick 3.
    let probe = run_duel("underwater_probe", true, "land_factory_t1", 100, 0, 240);
    assert_eq!(probe.flight_starts, vec![3, 103, 203]);
    assert!((probe.end_hp - 1180.0).abs() < 0.01);
}

#[test]
fn cluster4_aa_splash_and_wobble_parity_against_rising_air_target() {
    // carrier (idleSpin 0.5 + copy_aim_offset), anti_air_mech (copy_aim_offset),
    // missile_airship (copy_aim_offset + wobble), and mech_engineer (barrel_x_px -14 + copy_aim_offset).
    let car0 = run_duel("carrier", true, "spy_drone", 100, 0, 240);
    assert!(
        (car0.end_hp - 1134.182).abs() < 0.1,
        "carrier 0 deg end_hp={}",
        car0.end_hp
    );
    let aam0 = run_duel("anti_air_mech", false, "spy_drone", 100, 0, 240);
    assert!(
        (aam0.end_hp - 1291.07).abs() < 0.2,
        "anti_air_mech 0 deg end_hp={}",
        aam0.end_hp
    );
    let ma0 = run_duel("missile_airship", false, "land_factory_t1", 100, 0, 240);
    assert!(
        (ma0.end_hp - 1059.951).abs() < 0.1,
        "missile_airship 0 deg end_hp={}",
        ma0.end_hp
    );
    let me90 = run_duel("mech_engineer", false, "spy_drone", 100, 90, 240);
    assert!(
        (me90.end_hp - 1246.913).abs() < 0.5,
        "mech_engineer 90 deg end_hp={}",
        me90.end_hp
    );
}

#[test]
fn cluster5_helicopter_world_turret_hold_battleship_torpedo_and_exact_turn_speeds() {
    // 1. helicopter (`turret_rotate_with_body = false`) keeps turret at 0 deg while hull rotates
    //    toward a 90 deg target during the 140 px closing approach (aim case 58).
    let reg = Arc::clone(core_registry());
    let mut world = SimWorld::with_world(
        MapData::new(128, 72, TerrainKind::IndustrialFloor),
        reg,
        123,
        2,
        duel_config(),
    );
    let heli_ty = world
        .registry()
        .unit_by_code_name("helicopter")
        .expect("helicopter")
        .id;
    let fac_ty = world
        .registry()
        .unit_by_code_name("land_factory_t1")
        .expect("land_factory_t1")
        .id;
    let h = world
        .spawn_unit_for_player(PlayerId(0), heli_ty, px(610, 610))
        .expect("spawn heli");
    let f = world
        .spawn_unit_for_player(PlayerId(1), fac_ty, px(610, 750))
        .expect("spawn factory");
    let atk = SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![h],
            target: f,
            queued: false,
        },
    };
    let _ = world.step(&[atk]);
    world.step_ticks(19);
    let u = world.unit(h).expect("heli alive");
    let hull_deg = u.signed_heading_deg();
    let turret_deg = f32::from_bits(u.turrets[0].world_angle_f32_bits);
    assert!(
        hull_deg > 70.0_f32,
        "hull should have turned toward 90 deg by tick 20, got {hull_deg}"
    );
    assert!(
        turret_deg.abs() < 0.1_f32,
        "helicopter turret must hold 0 deg while body turns (`turret_rotate_with_body = false`), got {turret_deg}"
    );

    // 2. heavy_battleship torpedo copy_aim_offset (yaw 138..140) exact impact ticks.
    let battleship_east = run_duel("heavy_battleship", true, "heavy_sub", 100, 0, 240);
    let battleship_south = run_duel("heavy_battleship", true, "heavy_sub", 100, 90, 240);
    let battleship_west = run_duel("heavy_battleship", true, "heavy_sub", 100, 180, 240);
    assert_eq!(battleship_east.damage_ticks, vec![12, 102]);
    assert_eq!(battleship_south.damage_ticks, vec![110]);
    assert_eq!(battleship_west.damage_ticks, vec![117]);

    // 3. Exact binary32 turret turn speeds: support_hovertank (3.0 deg/t) & fire_bee (0.8 deg/t).
    let sh = run_duel("support_hovertank", false, "land_factory_t1", 100, 180, 240);
    assert!(
        (sh.end_hp - 115.0805).abs() < 0.05,
        "support_hovertank 180 deg end_hp={}",
        sh.end_hp
    );
    let fb90 = run_duel("fire_bee", false, "land_factory_t1", 100, 90, 240);
    let fb180 = run_duel("fire_bee", false, "land_factory_t1", 100, 180, 240);
    assert_eq!(fb90.flight_starts[0], 53);
    assert!(
        (fb90.end_hp - 699.662).abs() < 0.1,
        "fire_bee 90 deg end_hp={}",
        fb90.end_hp
    );
    assert!(
        (fb180.end_hp - 1013.662).abs() < 0.1,
        "fire_bee 180 deg end_hp={}",
        fb180.end_hp
    );
}

#[test]
fn d1_turret_kinematics_cache_coherence_across_overrides() {
    // Repro A: Stripped registry + apply_unit_turrets restores idle_spin_deg binding.
    let base_reg = Arc::clone(core_registry());
    let mut reg_a = (*base_reg).clone();
    let ship_entry = reg_a
        .units
        .iter_mut()
        .find(|u| u.code_name.ends_with("heavy_aa_ship"))
        .expect("heavy_aa_ship");
    let ship_id = ship_entry.id;
    let stock_ship_turrets = ship_entry.traits.turrets.clone();
    ship_entry.traits.turrets.clear();
    let stripped_reg = Arc::new(
        rw_types::BakedRegistry::bake(reg_a.mods, reg_a.units, reg_a.weapons, reg_a.abilities)
            .expect("rebake"),
    );

    let mut ship_world = SimWorld::with_world(
        MapData::new(64, 64, TerrainKind::DeepWater),
        stripped_reg,
        123,
        2,
        duel_config(),
    );
    ship_world.apply_unit_turrets(&std::collections::BTreeMap::from([(
        ship_id,
        stock_ship_turrets,
    )]));
    let ship = ship_world
        .spawn_unit_for_player(PlayerId(0), ship_id, px(400, 400))
        .expect("spawn heavy_aa_ship");
    ship_world.step_ticks(10);
    let spin_deg =
        f32::from_bits(ship_world.unit(ship).expect("ship").turrets[0].world_angle_f32_bits);
    assert!(
        (spin_deg - 8.0_f32).abs() < 1e-4,
        "apply_unit_turrets must bind heavy_aa_ship idle_spin_deg (expected 8.0 deg, got {spin_deg})"
    );

    // Repro B1: apply_unit_turrets with 1 non-spinning mount on aa_turret_t2 clears stale idleSpin.
    let mut turret_world = SimWorld::with_world(
        MapData::new(64, 64, TerrainKind::IndustrialFloor),
        Arc::clone(&base_reg),
        123,
        2,
        duel_config(),
    );
    let aa2 = base_reg
        .unit_by_code_name("aa_turret_t2")
        .expect("aa_turret_t2");
    let mut custom_mount = aa2.traits.turrets[1].clone();
    custom_mount.name = String::from("custom_static");
    custom_mount.parent = None;
    turret_world.apply_unit_turrets(&std::collections::BTreeMap::from([(
        aa2.id,
        vec![custom_mount],
    )]));
    let t2 = turret_world
        .spawn_unit_for_player(PlayerId(0), aa2.id, px(400, 400))
        .expect("spawn aa_turret_t2");
    turret_world.step_ticks(10);
    let t2_turret = &turret_world.unit(t2).expect("t2").turrets[0];
    assert!(
        !t2_turret.has_precise_angle && t2_turret.world_angle.to_raw() == 0,
        "overriding aa_turret_t2 with a non-spinning mount must clear stale idleSpin"
    );

    // Repro B2: set_unit_profile modifying turn_rate_per_tick clears stale exact turn_speed_deg.
    let mut hover_world = SimWorld::with_world(
        MapData::new(64, 64, TerrainKind::IndustrialFloor),
        Arc::clone(&base_reg),
        123,
        2,
        duel_config(),
    );
    let hh_id = base_reg
        .unit_by_code_name("heavy_hovertank")
        .expect("heavy_hovertank")
        .id;
    let fac_id = base_reg
        .unit_by_code_name("land_factory_t1")
        .expect("land_factory_t1")
        .id;
    let mut slow_prof = hover_world.unit_profile(hh_id).clone();
    slow_prof.turrets[0].turn_rate_per_tick = 182;
    hover_world.set_unit_profile(hh_id, slow_prof);
    let hh = hover_world
        .spawn_unit_for_player(PlayerId(0), hh_id, px(610, 610))
        .expect("spawn hh");
    let fac = hover_world
        .spawn_unit_for_player(PlayerId(1), fac_id, px(610, 710))
        .expect("spawn fac");
    let _ = hover_world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![hh],
            target: fac,
            queued: false,
        },
    }]);
    hover_world.step_ticks(9);
    let hh_deg = f32::from_bits(hover_world.unit(hh).expect("hh").turrets[0].world_angle_f32_bits);
    assert!(
        hh_deg < 12.0_f32,
        "set_unit_profile slow turn rate (~1 deg/t) must not retain stale 2.4 deg/t override; got {hh_deg} deg at tick 10"
    );
}

#[test]
fn d2_single_turret_fast_path_preserves_precise_world_angle() {
    let base_reg = Arc::clone(core_registry());
    let mut tank_world = SimWorld::with_world(
        MapData::new(64, 64, TerrainKind::IndustrialFloor),
        Arc::clone(&base_reg),
        123,
        2,
        duel_config(),
    );
    let tank_id = base_reg.unit_by_code_name("tank").expect("tank").id;
    let tank = tank_world
        .spawn_unit_for_player(PlayerId(0), tank_id, px(400, 400))
        .expect("spawn tank");
    let prof = tank_world.unit_profile(tank_id).clone();
    let u = tank_world.unit_mut(tank).expect("tank");
    u.heading = rw_types::AngleFx::from_raw(746);
    u.turrets[0].has_precise_angle = true;
    u.turrets[0].world_angle_f32_bits = 14.1_f32.to_bits();
    u.turrets[0].local_angle = rw_types::AngleFx::ZERO;
    u.update_turret_world_transforms(&prof);
    // 14.1 deg / (360 / 65536) = 2566.8267 -> nearest Q0.16 bin is 2567.
    assert_eq!(
        u.turrets[0].world_angle.to_raw(),
        2_567,
        "single-turret fast path must project world_angle_f32_bits with nearest bin rounding"
    );
    assert_eq!(
        u.turrets[0].local_angle.to_raw(),
        2_567_u16.wrapping_sub(746),
        "single-turret fast path must keep local_angle synchronized with rounded world_angle"
    );

    // Consistently resetting both packed projections (`local_angle` and `world_angle`) to a new
    // angle supersedes a stale cached `world_angle_f32_bits` on both single- and multi-turret
    // transform paths.
    let reset_world = rw_types::AngleFx::from_raw(1_088);
    let reset_local = rw_types::AngleFx::from_raw(reset_world.to_raw().wrapping_sub(746));
    u.turrets[0].local_angle = reset_local;
    u.turrets[0].world_angle = reset_world;
    u.update_turret_world_transforms(&prof);
    assert!(
        !u.turrets[0].has_precise_angle,
        "consistent packed projection reset must clear stale has_precise_angle on single-turret path"
    );
    assert_eq!(u.turrets[0].world_angle, reset_world);
    assert_eq!(u.turrets[0].local_angle, reset_local);

    let ht_id = base_reg
        .unit_by_code_name("heavy_tank")
        .expect("heavy_tank")
        .id;
    let ht = tank_world
        .spawn_unit_for_player(PlayerId(0), ht_id, px(500, 400))
        .expect("spawn heavy_tank");
    let ht_prof = tank_world.unit_profile(ht_id).clone();
    let hu = tank_world.unit_mut(ht).expect("heavy_tank");
    assert!(hu.turrets.len() > 1);
    hu.heading = rw_types::AngleFx::from_raw(746);
    hu.turrets[0].has_precise_angle = true;
    hu.turrets[0].world_angle_f32_bits = 14.1_f32.to_bits();
    hu.turrets[0].local_angle = rw_types::AngleFx::ZERO;
    hu.update_turret_world_transforms(&ht_prof);
    assert_eq!(hu.turrets[0].world_angle.to_raw(), 2_567);
    assert_eq!(
        hu.turrets[0].local_angle.to_raw(),
        2_567_u16.wrapping_sub(746)
    );

    hu.turrets[0].local_angle = reset_local;
    hu.turrets[0].world_angle = reset_world;
    hu.update_turret_world_transforms(&ht_prof);
    assert!(
        !hu.turrets[0].has_precise_angle,
        "consistent packed projection reset must clear stale has_precise_angle on multi-turret path"
    );
    assert_eq!(hu.turrets[0].world_angle, reset_world);
    assert_eq!(hu.turrets[0].local_angle, reset_local);
}
