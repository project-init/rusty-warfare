//! Wave W1B parity regressions:
//! - Strategic nuke launch range bounds (`260..=9,999 px`, `B05`/`V08`)
//! - Surfaced Attack Submarine dry-land & initial airborne targeting (`I01`)
//! - Deployed Support Hovertank carrier boarding & unloading (`I03`)
//! - Fixed-wing movement, combat & fresh airborne target acquisition (`V06`)
//! - Robot Crab water & shore-transition movement (`A10`)

#![expect(
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "regression tests unwrap fixture setup and verify exact gameplay invariants"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld, UnitOrder};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, OrderId, PlayerCommand, PlayerId, ProjectileKind,
    RoutePolicy, TerrainKind, TilePos, UnitId, UnitTypeId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(REG.get_or_init(|| {
        let pack = ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("load core content");
        Arc::new(pack.registry)
    }))
}

fn unit_type(reg: &BakedRegistry, slug: &str) -> UnitTypeId {
    reg.unit_by_code_name(slug).expect("missing core unit").id
}

fn px(x: i64, y: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20))
}

fn pos_px(pos: Vec2Fx) -> (f32, f32) {
    (
        pos.x.to_raw() as f32 / Fixed::SCALE as f32 * 20.0,
        pos.y.to_raw() as f32 / Fixed::SCALE as f32 * 20.0,
    )
}

fn skirmish_cfg(seed: u64, name: &str) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(seed, name);
    cfg.starting_credits = 1_000_000;
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.fog_mode = Some(FogMode::None);
    cfg
}

fn cmd(player: u8, command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(player),
        command,
    }
}

fn spawn(world: &mut SimWorld, player: u8, slug: &str, pos: Vec2Fx) -> UnitId {
    let ty = unit_type(world.registry(), slug);
    world
        .spawn_unit_for_player(PlayerId(player), ty, pos)
        .expect("spawn unit")
}

fn shore_map(width: u16, height: u16, water_cols: u16) -> MapData {
    let mut map = MapData::new(width, height, TerrainKind::IndustrialFloor);
    for y in 0..height {
        for x in 0..water_cols {
            let _ = map.set_tile(
                TilePos::new(i32::from(x), i32::from(y)),
                TerrainKind::DeepWater,
            );
        }
    }
    map
}

// =============================================================================
// B05 / V08: Strategic Nuke Launch Range Bounds (260..=9,999 px)
// =============================================================================

#[test]
fn b05_v08_nuke_launch_bounds_all_16_matrix_rotated_and_offmap() {
    let reg = core_registry();
    // 1. All 16 boundary cases from origin (300, 600) on a large map covering >10,400 px.
    let matrix: &[(i64, i64, bool)] = &[
        (259, 0, false),
        (260, 0, true),
        (261, 0, true),
        (155, 208, false),
        (156, 208, false), // quantized (455.99976, 807.9999) has d^2 = 67599.83 < 67600
        (157, 208, true),
        (9_998, 0, true),
        (9_999, 0, true),
        (10_000, 0, false),
        (10_400, 0, false),
        (5_998, 8_000, true),
        (5_999, 8_000, false),
        (6_000, 8_000, false),
        (8_000, 5_998, true),
        (8_000, 5_999, false),
        (8_000, 6_000, false),
    ];

    let big_map = MapData::flat_industrial(600, 500);
    let mut world = SimWorld::with_world(
        big_map,
        Arc::clone(&reg),
        101,
        2,
        skirmish_cfg(101, "b05_16"),
    );
    let silo = spawn(&mut world, 0, "nuke_launcher", px(300, 600));
    let ab_id = world
        .unit_abilities(world.unit(silo).expect("silo").unit_type)
        .find(|ab| ab.code_name.ends_with("launch_nuke"))
        .expect("launch_nuke ability")
        .id;

    // Verify authored ability range & public range-bounds query match 260..=9,999 px (not 20,000 px).
    let ab_proto = reg.ability(ab_id).expect("ability proto");
    let authored_range_px = ab_proto.range.to_raw() as f32 / Fixed::SCALE as f32 * 20.0;
    assert!(
        (authored_range_px - 9_999.0_f32).abs() < 0.01,
        "launch_nuke authored range must be 9,999 px, got {authored_range_px}"
    );
    let silo_ty = world.unit(silo).expect("silo").unit_type;
    assert_eq!(
        world.nuke_launch_range_bounds_px(silo_ty),
        Some((260.0_f32, Some(9_999.0_f32))),
        "nuke_launch_range_bounds_px must expose exact 260..=9,999 px bounds"
    );

    for &(dx, dy, expected) in matrix {
        let target = px(300 + dx, 600 + dy);
        // Check LaunchNuke command path with fresh silo stock & empty queue.
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(600, 500),
            Arc::clone(&reg),
            102,
            2,
            skirmish_cfg(102, "b05_row"),
        );
        let s = spawn(&mut w, 0, "nuke_launcher", px(300, 600));
        w.unit_mut(s).expect("silo").stored_nukes = 2;

        let gate = w.can_activate_ability(s, ab_proto, Some(target), false);
        assert_eq!(
            gate, expected,
            "can_activate_ability mismatch at ({dx}, {dy})"
        );
        assert_eq!(
            w.can_launch_nuke_at(s, target),
            expected,
            "can_launch_nuke_at mismatch at ({dx}, {dy})"
        );

        w.step(&[cmd(0, PlayerCommand::LaunchNuke { silo: s, target })]);
        let after = w.unit(s).expect("silo after LaunchNuke");
        let paid = 2 - after.stored_nukes;
        let queued = after.work_queue.len();
        assert_eq!(
            paid == 1,
            expected,
            "LaunchNuke debit mismatch at ({dx}, {dy}): paid={paid}"
        );
        assert_eq!(
            queued == 1,
            expected,
            "LaunchNuke queue mismatch at ({dx}, {dy}): queued={queued}"
        );

        // Check UseAbility(launch_nuke) path agrees identically.
        let mut w2 = SimWorld::with_world(
            MapData::flat_industrial(600, 500),
            Arc::clone(&reg),
            103,
            2,
            skirmish_cfg(103, "b05_ab"),
        );
        let s2 = spawn(&mut w2, 0, "nuke_launcher", px(300, 600));
        w2.unit_mut(s2).expect("silo").stored_nukes = 2;
        w2.step(&[cmd(
            0,
            PlayerCommand::UseAbility {
                units: vec![s2],
                ability: ab_id,
                target_point: Some(target),
                target_unit: None,
            },
        )]);
        let after2 = w2.unit(s2).expect("silo after UseAbility");
        assert_eq!(
            2 - after2.stored_nukes == 1,
            expected,
            "UseAbility(launch_nuke) debit mismatch at ({dx}, {dy})"
        );
        assert_eq!(
            after2.work_queue.len() == 1,
            expected,
            "UseAbility(launch_nuke) queue mismatch at ({dx}, {dy})"
        );
    }

    // 2. Rotated directions, negative offsets, and shifted non-tile-aligned origin (301, 600).
    let rotated_cases: &[(i64, i64, i64, i64, bool)] = &[
        (10_500, 10_500, -9_999, 0, true),
        (10_500, 10_500, -10_000, 0, false),
        (10_500, 10_500, 0, -9_999, true),
        (10_500, 10_500, 0, -10_000, false),
        (10_500, 10_500, 0, 9_999, true),
        (10_500, 10_500, 0, 10_000, false),
        (10_500, 10_500, -260, 0, true),
        (10_500, 10_500, -259, 0, false),
        (301, 600, 9_999, 0, true),
        (301, 600, 10_000, 0, false),
        (301, 600, 260, 0, true),
        (301, 600, 259, 0, false),
    ];
    for &(ox, oy, dx, dy, expected) in rotated_cases {
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(1_100, 1_100),
            Arc::clone(&reg),
            104,
            2,
            skirmish_cfg(104, "b05_rot"),
        );
        let s = spawn(&mut w, 0, "nuke_launcher", px(ox, oy));
        w.unit_mut(s).expect("silo").stored_nukes = 1;
        let target = px(ox + dx, oy + dy);
        assert_eq!(
            w.can_activate_ability(s, ab_proto, Some(target), false),
            expected,
            "rotated gate mismatch at origin=({ox},{oy}) delta=({dx},{dy})"
        );
        w.step(&[cmd(0, PlayerCommand::LaunchNuke { silo: s, target })]);
        let u = w.unit(s).expect("silo");
        assert_eq!(
            u.stored_nukes == 0 && u.work_queue.len() == 1,
            expected,
            "rotated launch mismatch at origin=({ox},{oy}) delta=({dx},{dy})"
        );
    }

    // 3. Off-map targets: a point beyond 9,999 px on a small map must NOT clamp into range!
    let mut small = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        105,
        2,
        skirmish_cfg(105, "b05_offmap"),
    );
    let s_small = spawn(&mut small, 0, "nuke_launcher", px(600, 600));
    small.unit_mut(s_small).expect("silo").stored_nukes = 2;
    let far_offmap = px(15_000, 600);
    assert!(
        !small.can_activate_ability(s_small, ab_proto, Some(far_offmap), false)
            && !small.can_launch_nuke_at(s_small, far_offmap),
        "off-map target 14,400 px away must be rejected by gate and can_launch_nuke_at"
    );
    small.step(&[cmd(
        0,
        PlayerCommand::LaunchNuke {
            silo: s_small,
            target: far_offmap,
        },
    )]);
    assert_eq!(
        small.unit(s_small).expect("silo").stored_nukes,
        2,
        "off-map target beyond 9,999 px must not clamp into range or debit missile"
    );
    assert!(
        small.unit(s_small).expect("silo").work_queue.is_empty(),
        "rejected off-map launch must not enqueue work"
    );

    // Off-map target strictly inside 260..=9,999 px (e.g. (-100, 600) is 700 px away) is accepted
    // and actually releases a Nuke warhead after the 210-tick launch preparation.
    let near_offmap = px(-100, 600);
    assert!(
        small.can_activate_ability(s_small, ab_proto, Some(near_offmap), false)
            && small.can_launch_nuke_at(s_small, near_offmap),
        "off-map target 700 px away must be accepted"
    );
    small.step(&[cmd(
        0,
        PlayerCommand::LaunchNuke {
            silo: s_small,
            target: near_offmap,
        },
    )]);
    assert_eq!(small.unit(s_small).expect("silo").stored_nukes, 1);
    let mut fired_nuke = false;
    for _ in 0..220 {
        let ev = small.step(&[]);
        if ev
            .shots
            .iter()
            .any(|sh| sh.shooter == s_small && sh.kind == ProjectileKind::Nuke)
        {
            fired_nuke = true;
            break;
        }
    }
    assert!(fired_nuke, "accepted nuke launch must release warhead");

    // 4. Equal represented coordinates & stock/construction guards on `can_launch_nuke_at`.
    let exact_tile_260 = Vec2Fx::from_ints(15 + 13, 30); // (560, 600) == px(300 + 260, 600)
    let ratio_260 = px(300 + 260, 600);
    assert_eq!(exact_tile_260, ratio_260);
    let mut w_eq = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        106,
        2,
        skirmish_cfg(106, "b05_eq"),
    );
    let s_eq = spawn(&mut w_eq, 0, "nuke_launcher", px(300, 600));
    assert!(
        !w_eq.can_launch_nuke_at(s_eq, exact_tile_260),
        "zero-stock silo must fail can_launch_nuke_at"
    );
    w_eq.unit_mut(s_eq).expect("silo").stored_nukes = 1;
    assert_eq!(
        w_eq.can_launch_nuke_at(s_eq, exact_tile_260),
        w_eq.can_launch_nuke_at(s_eq, ratio_260),
        "equal represented coordinates must produce identical nuke launch gate decisions"
    );
    assert!(w_eq.can_launch_nuke_at(s_eq, exact_tile_260));
    w_eq.unit_mut(s_eq).expect("silo").under_construction = true;
    assert!(
        !w_eq.can_launch_nuke_at(s_eq, exact_tile_260),
        "under-construction silo must fail can_launch_nuke_at"
    );
}

#[test]
fn cond2_no_nukes_blocks_stocked_launch_nuke_and_matches_use_ability() {
    let reg = core_registry();
    let target = px(300 + 600, 600); // 600 px away: strictly inside [260, 9999] px

    // 1. MatchConfig::nukes_enabled == false must reject LaunchNuke, UseAbility(launch_nuke),
    //    and can_launch_nuke_at even when a silo already holds pre-stocked warheads.
    let mut cfg_disabled = skirmish_cfg(107, "cond2_no_nukes_cfg");
    cfg_disabled.nukes_enabled = false;
    let mut w_off = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        107,
        2,
        cfg_disabled,
    );
    let silo_off = spawn(&mut w_off, 0, "nuke_launcher", px(300, 600));
    w_off.unit_mut(silo_off).expect("silo").stored_nukes = 2;
    let launch_ab = w_off
        .unit_abilities(w_off.unit(silo_off).expect("silo").unit_type)
        .find(|ab| ab.code_name.ends_with("launch_nuke"))
        .expect("launch_nuke ability")
        .id;
    let launch_ab_proto = reg.ability(launch_ab).expect("launch_nuke proto");

    assert!(
        !w_off.can_launch_nuke_at(silo_off, target),
        "Cond-2: can_launch_nuke_at must reject stocked silo when nukes_enabled == false"
    );
    assert!(
        !w_off.can_activate_ability(silo_off, launch_ab_proto, Some(target), false),
        "Cond-2: can_activate_ability(launch_nuke) must agree when nukes_enabled == false"
    );

    w_off.step(&[
        cmd(
            0,
            PlayerCommand::LaunchNuke {
                silo: silo_off,
                target,
            },
        ),
        cmd(
            0,
            PlayerCommand::UseAbility {
                units: vec![silo_off],
                ability: launch_ab,
                target_point: Some(target),
                target_unit: None,
            },
        ),
    ]);
    let after_off = w_off.unit(silo_off).expect("silo after rejected launches");
    assert_eq!(
        after_off.stored_nukes, 2,
        "Cond-2: neither LaunchNuke nor UseAbility may debit stocked warheads when nukes_enabled == false"
    );
    assert!(
        after_off.work_queue.is_empty(),
        "Cond-2: rejected LaunchNuke must not enqueue launch work when nukes_enabled == false"
    );
    for _ in 0..220 {
        let ev = w_off.step(&[]);
        assert!(
            ev.shots.iter().all(|sh| sh.kind != ProjectileKind::Nuke),
            "Cond-2: no nuclear warhead may fire when nukes_enabled == false"
        );
    }

    // 2. Mode-level allow_nukes == false (`!world.nukes_allowed()`) must also reject LaunchNuke
    //    even if MatchConfig::nukes_enabled == true and missiles are stocked.
    let mut cfg_mode_ban = skirmish_cfg(108, "cond2_no_nukes_mode");
    cfg_mode_ban.nukes_enabled = true;
    cfg_mode_ban.mode_rules = Some(rw_types::ModeRules {
        allow_nukes: false,
        ..rw_types::ModeRules::default()
    });
    let mut w_mode = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        108,
        2,
        cfg_mode_ban,
    );
    assert!(!w_mode.nukes_allowed());
    let silo_mode = spawn(&mut w_mode, 0, "nuke_launcher", px(300, 600));
    w_mode.unit_mut(silo_mode).expect("silo").stored_nukes = 2;
    assert!(
        !w_mode.can_launch_nuke_at(silo_mode, target),
        "Cond-2: can_launch_nuke_at must reject stocked silo when !nukes_allowed()"
    );
    w_mode.step(&[cmd(
        0,
        PlayerCommand::LaunchNuke {
            silo: silo_mode,
            target,
        },
    )]);
    let after_mode = w_mode.unit(silo_mode).expect("silo");
    assert_eq!(after_mode.stored_nukes, 2);
    assert_eq!(after_mode.work_queue.len(), 0);

    // 3. Positive control: with both nukes_allowed() and nukes_enabled == true, LaunchNuke succeeds.
    let mut cfg_on = skirmish_cfg(109, "cond2_nukes_enabled");
    cfg_on.nukes_enabled = true;
    let mut w_on = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        109,
        2,
        cfg_on,
    );
    let silo_on = spawn(&mut w_on, 0, "nuke_launcher", px(300, 600));
    w_on.unit_mut(silo_on).expect("silo").stored_nukes = 2;
    assert!(w_on.can_launch_nuke_at(silo_on, target));
    w_on.step(&[cmd(
        0,
        PlayerCommand::LaunchNuke {
            silo: silo_on,
            target,
        },
    )]);
    assert_eq!(w_on.unit(silo_on).expect("silo").stored_nukes, 1);
    assert_eq!(w_on.unit(silo_on).expect("silo").work_queue.len(), 1);
}

// =============================================================================
// I01: Surfaced Attack Submarine Dry-Land & Initial Airborne Targeting
// =============================================================================

#[test]
fn i01_attack_submarine_surfaced_shore_submerged_control_and_fresh_aa() {
    let reg = core_registry();

    let run_shore_case = |water_only: bool, surfaced: bool, target_slug: &str, dist_px: i64| {
        // Shore map: x < 640 px (tiles 0..32) is DeepWater, x >= 640 px (tiles 32..64) is land.
        let map = if water_only {
            MapData::new(64, 64, TerrainKind::DeepWater)
        } else {
            shore_map(64, 64, 32)
        };
        let mut w = SimWorld::with_world(
            map,
            Arc::clone(&reg),
            201,
            2,
            skirmish_cfg(201, "i01_shore"),
        );
        let sub_x = 600;
        let sub = spawn(&mut w, 0, "attack_submarine", px(sub_x, 600));
        if surfaced {
            w.step(&[cmd(
                0,
                PlayerCommand::SetSubmerged {
                    units: vec![sub],
                    submerged: false,
                },
            )]);
            w.step_ticks(239);
            assert!(
                !w.unit(sub).expect("sub").is_submerged,
                "attack_submarine must be surfaced"
            );
        } else {
            w.step_ticks(240);
            assert!(
                w.unit(sub).expect("sub").is_submerged,
                "attack_submarine must be submerged"
            );
        }
        let target = spawn(&mut w, 1, target_slug, px(sub_x + dist_px, 600));
        let atk = cmd(
            0,
            PlayerCommand::AttackTarget {
                units: vec![sub],
                target,
                queued: false,
            },
        );
        let mut shots = 0usize;
        for t in 1..=420 {
            let ev = w.step(if t == 1 {
                std::slice::from_ref(&atk)
            } else {
                &[]
            });
            shots += ev.shots.iter().filter(|s| s.shooter == sub).count();
        }
        let end_hp = w.unit(target).map_or(0, |u| u.hp);
        (shots, end_hp)
    };

    // 1. Surfaced sub vs dry-land Builder at 120, 160, 220 px: 170 -> 86 HP (3 shots * 28 = 84 dmg).
    for dist in [120, 160, 220] {
        let (shots, hp) = run_shore_case(false, true, "builder", dist);
        assert_eq!(
            (shots, hp),
            (3, 86),
            "surfaced sub vs dry-land builder at {dist} px must deal 84 dmg (170 -> 86 HP)"
        );
    }
    // 2. Surfaced sub vs dry-land Builder at 260 px (just outside 230 px range): closes and hits once.
    let (shots_260, hp_260) = run_shore_case(false, true, "builder", 260);
    assert!(
        shots_260 >= 1 && hp_260 < 170,
        "surfaced sub vs dry-land builder at 260 px must close to shore and damage target (shots={shots_260}, hp={hp_260})"
    );
    // 3. Surfaced sub vs dry-land Turret T1 at 220 px: 700 -> 616 HP.
    let (shots_turret, hp_turret) = run_shore_case(false, true, "turret_t1", 220);
    assert_eq!(
        (shots_turret, hp_turret),
        (3, 616),
        "surfaced sub vs dry-land turret_t1 at 220 px must reach 616 HP"
    );
    // 4. STRICT submerged dry-land control: 0 shots, 170 HP across 120/160/220 px!
    for dist in [120, 160, 220] {
        let (shots, hp) = run_shore_case(false, false, "builder", dist);
        assert_eq!(
            (shots, hp),
            (0, 170),
            "submerged sub must NOT engage dry-land builder at {dist} px"
        );
    }
    // 5. Open-water control: surfaced sub vs over-water Builder at 120 px: 170 -> 86 HP.
    let (shots_water, hp_water) = run_shore_case(true, true, "builder", 120);
    assert_eq!(
        (shots_water, hp_water),
        (3, 86),
        "surfaced sub open-water control at 120 px must reach 86 HP"
    );

    // 6. Freshly spawned Attack Submarine vs fresh Spy Drone at 100 px:
    //    Spawns surfaced (auto-dives past -1.0 px on tick 26), must fire on tick 11 and hit!
    let mut w_fresh = SimWorld::with_world(
        MapData::new(64, 64, TerrainKind::DeepWater),
        Arc::clone(&reg),
        202,
        2,
        skirmish_cfg(202, "i01_fresh_aa"),
    );
    let fresh_sub = spawn(&mut w_fresh, 0, "attack_submarine", px(600, 600));
    let fresh_drone = spawn(&mut w_fresh, 1, "spy_drone", px(700, 600));
    let atk_drone = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![fresh_sub],
            target: fresh_drone,
            queued: false,
        },
    );
    let mut fire_ticks = Vec::new();
    let mut first_damage_tick = None;
    let mut prev_hp = w_fresh.unit(fresh_drone).expect("drone").hp;
    for t in 1..=200 {
        let ev = w_fresh.step(if t == 1 {
            std::slice::from_ref(&atk_drone)
        } else {
            &[]
        });
        if ev.shots.iter().any(|s| s.shooter == fresh_sub) {
            fire_ticks.push(t);
        }
        let hp = w_fresh.unit(fresh_drone).map_or(0, |u| u.hp);
        if hp < prev_hp && first_damage_tick.is_none() {
            first_damage_tick = Some(t);
        }
        prev_hp = hp;
    }
    assert_eq!(
        fire_ticks,
        vec![11],
        "fresh attack_submarine vs fresh spy_drone must fire once at tick 11 before auto-diving on tick 26"
    );
    assert!(
        first_damage_tick.is_some_and(|t| (70..=100).contains(&t)),
        "fresh attack_submarine AA missile must hit spy_drone near tick 86, got {first_damage_tick:?}"
    );
    assert!(
        w_fresh.unit(fresh_sub).expect("sub").is_submerged,
        "fresh attack_submarine must still auto-dive cleanly after initial shot"
    );

    // 7. Settled surfaced Attack Submarine vs fresh Spy Drone at 100 px:
    //    Must fire on tick 11 without dropping lock on tick 8 when the drone rises past z=2 px.
    let mut w_surf_aa = SimWorld::with_world(
        MapData::new(64, 64, TerrainKind::DeepWater),
        Arc::clone(&reg),
        203,
        2,
        skirmish_cfg(203, "i01_surf_aa"),
    );
    let surf_sub = spawn(&mut w_surf_aa, 0, "attack_submarine", px(600, 600));
    w_surf_aa.step(&[cmd(
        0,
        PlayerCommand::SetSubmerged {
            units: vec![surf_sub],
            submerged: false,
        },
    )]);
    w_surf_aa.step_ticks(239);
    let rising_drone = spawn(&mut w_surf_aa, 1, "spy_drone", px(700, 600));
    let atk_rising = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![surf_sub],
            target: rising_drone,
            queued: false,
        },
    );
    let mut first_surf_aa_fire = None;
    for t in 1..=60 {
        let ev = w_surf_aa.step(if t == 1 {
            std::slice::from_ref(&atk_rising)
        } else {
            &[]
        });
        if first_surf_aa_fire.is_none() && ev.shots.iter().any(|s| s.shooter == surf_sub) {
            first_surf_aa_fire = Some(t);
        }
    }
    assert_eq!(
        first_surf_aa_fire,
        Some(11),
        "surfaced attack_submarine must keep lock through z=2..4 px rise and fire on tick 11"
    );
}

// =============================================================================
// I03: Deployed Support Hovertank Boarding & Unloading
// =============================================================================

#[test]
fn i03_deployed_support_hovertank_boarding_unloading_and_controls() {
    let reg = core_registry();

    // 1. All 27 live command sequences: 3 passenger types x 3 distances x 3 stages.
    for passenger_slug in ["tank", "builder", "heavy_tank"] {
        for dist_px in [18_i64, 90, 150] {
            for stage in ["mobile", "deployFirst", "loadFirst"] {
                let mut w = SimWorld::with_world(
                    MapData::new(128, 72, TerrainKind::IndustrialFloor),
                    Arc::clone(&reg),
                    301,
                    2,
                    skirmish_cfg(301, "i03_matrix"),
                );
                let carrier = spawn(&mut w, 0, "support_hovertank", px(610, 610));
                let deploy_id = w
                    .unit_abilities(w.unit(carrier).expect("carrier").unit_type)
                    .find(|ab| ab.code_name.ends_with("deploy_fortify"))
                    .expect("deploy_fortify")
                    .id;
                let deploy_cmd = cmd(
                    0,
                    PlayerCommand::UseAbility {
                        units: vec![carrier],
                        ability: deploy_id,
                        target_point: None,
                        target_unit: None,
                    },
                );

                if stage == "deployFirst" {
                    w.step(std::slice::from_ref(&deploy_cmd));
                    w.step_ticks(239);
                    assert!(
                        w.unit(carrier).expect("carrier").is_deployed,
                        "deployFirst carrier must be deployed"
                    );
                } else {
                    w.step_ticks(240);
                }

                let pax = spawn(&mut w, 0, passenger_slug, px(610 + dist_px, 610));
                let load_cmd = cmd(
                    0,
                    PlayerCommand::LoadTransport {
                        transport: carrier,
                        passengers: vec![pax],
                    },
                );
                let mut board_tick = 0_u32;
                for t in 1..=600 {
                    w.step(if t == 1 {
                        std::slice::from_ref(&load_cmd)
                    } else {
                        &[]
                    });
                    if board_tick == 0 && w.unit(pax).expect("pax").is_embarked() {
                        board_tick = t;
                    }
                }
                assert!(
                    board_tick > 0,
                    "I03 ({passenger_slug}, {dist_px}, {stage}): passenger failed to board"
                );
                if dist_px == 18 {
                    assert_eq!(
                        board_tick, 1,
                        "I03 ({passenger_slug}, 18, {stage}): adjacent passenger must board on tick 1"
                    );
                }

                if stage == "loadFirst" {
                    w.step(&[deploy_cmd]);
                    w.step_ticks(239);
                    assert!(
                        w.unit(carrier).expect("carrier").is_deployed,
                        "loadFirst carrier must complete deploy"
                    );
                } else {
                    w.step_ticks(240);
                }

                assert!(
                    w.unit(pax).expect("pax").is_embarked(),
                    "I03 ({passenger_slug}, {dist_px}, {stage}): passenger must remain held before unload"
                );

                let unload_cmd = cmd(
                    0,
                    PlayerCommand::UnloadTransportNow {
                        transports: vec![carrier],
                    },
                );
                let mut drop_tick = 0_u32;
                for t in 1..=120 {
                    w.step(if t == 1 {
                        std::slice::from_ref(&unload_cmd)
                    } else {
                        &[]
                    });
                    if drop_tick == 0 && !w.unit(pax).expect("pax").is_embarked() {
                        drop_tick = t;
                    }
                }
                assert_eq!(
                    drop_tick, 30,
                    "I03 ({passenger_slug}, {dist_px}, {stage}): passenger must unload on tick 30"
                );
                assert!(
                    !w.unit(pax).expect("pax").is_embarked(),
                    "I03 ({passenger_slug}, {dist_px}, {stage}): passenger must be disembarked at end"
                );
            }
        }
    }

    // 2. Control: Deployed PASSENGER (`mobile_turret` deployed) must be REJECTED by deployed carrier.
    {
        let mut w = SimWorld::with_world(
            MapData::new(64, 64, TerrainKind::IndustrialFloor),
            Arc::clone(&reg),
            302,
            2,
            skirmish_cfg(302, "i03_deployed_pax"),
        );
        let carrier = spawn(&mut w, 0, "support_hovertank", px(600, 600));
        let pax = spawn(&mut w, 0, "mobile_turret", px(618, 600));
        let deploy_sh = w
            .unit_abilities(w.unit(carrier).expect("carrier").unit_type)
            .find(|ab| ab.code_name.ends_with("deploy_fortify"))
            .expect("deploy")
            .id;
        let deploy_mt = w
            .unit_abilities(w.unit(pax).expect("pax").unit_type)
            .find(|ab| ab.code_name.ends_with("deploy_fortify"))
            .expect("deploy")
            .id;
        w.step(&[
            cmd(
                0,
                PlayerCommand::UseAbility {
                    units: vec![carrier],
                    ability: deploy_sh,
                    target_point: None,
                    target_unit: None,
                },
            ),
            cmd(
                0,
                PlayerCommand::UseAbility {
                    units: vec![pax],
                    ability: deploy_mt,
                    target_point: None,
                    target_unit: None,
                },
            ),
        ]);
        w.step_ticks(300);
        assert!(w.unit(carrier).expect("carrier").is_deployed);
        assert!(w.unit(pax).expect("pax").is_deployed);
        assert!(
            !w.can_transport_unit(carrier, pax, false),
            "deployed passenger must NOT be eligible to board"
        );
        w.step(&[cmd(
            0,
            PlayerCommand::LoadTransport {
                transport: carrier,
                passengers: vec![pax],
            },
        )]);
        w.step_ticks(30);
        assert!(
            !w.unit(pax).expect("pax").is_embarked(),
            "deployed passenger must never embark onto deployed carrier"
        );
    }

    // 3. Control: Forbidden terrain (deployed Support Hovertank over DeepWater cannot unload).
    {
        let mut w = SimWorld::with_world(
            MapData::new(64, 64, TerrainKind::DeepWater),
            Arc::clone(&reg),
            303,
            2,
            skirmish_cfg(303, "i03_water_forbid"),
        );
        let carrier = spawn(&mut w, 0, "support_hovertank", px(600, 600));
        let hover = spawn(&mut w, 0, "hovertank", px(618, 600));
        w.step(&[cmd(
            0,
            PlayerCommand::LoadTransport {
                transport: carrier,
                passengers: vec![hover],
            },
        )]);
        w.step_ticks(10);
        assert!(w.unit(hover).expect("hover").is_embarked());
        let deploy_id = w
            .unit_abilities(w.unit(carrier).expect("carrier").unit_type)
            .find(|ab| ab.code_name.ends_with("deploy_fortify"))
            .expect("deploy")
            .id;
        w.step(&[cmd(
            0,
            PlayerCommand::UseAbility {
                units: vec![carrier],
                ability: deploy_id,
                target_point: None,
                target_unit: None,
            },
        )]);
        w.step_ticks(240);
        assert!(w.unit(carrier).expect("carrier").is_deployed);
        w.step(&[cmd(
            0,
            PlayerCommand::UnloadTransportNow {
                transports: vec![carrier],
            },
        )]);
        w.step_ticks(90);
        assert!(
            w.unit(hover).expect("hover").is_embarked(),
            "deployed Support Hovertank over DeepWater must NOT unload"
        );
    }

    // 4. Control: Full capacity (5 slots) & in-progress deploy conversion blocked.
    {
        let mut w = SimWorld::with_world(
            MapData::new(64, 64, TerrainKind::IndustrialFloor),
            Arc::clone(&reg),
            304,
            2,
            skirmish_cfg(304, "i03_cap_and_conv"),
        );
        let carrier = spawn(&mut w, 0, "support_hovertank", px(600, 600));
        let deploy_id = w
            .unit_abilities(w.unit(carrier).expect("carrier").unit_type)
            .find(|ab| ab.code_name.ends_with("deploy_fortify"))
            .expect("deploy")
            .id;
        // Start deploying, and verify mid-conversion boarding is rejected.
        w.step(&[cmd(
            0,
            PlayerCommand::UseAbility {
                units: vec![carrier],
                ability: deploy_id,
                target_point: None,
                target_unit: None,
            },
        )]);
        w.step_ticks(5);
        assert!(
            w.unit(carrier).expect("carrier").deploy_transition_ticks > 0,
            "carrier must be mid-deploy conversion"
        );
        let tank_mid = spawn(&mut w, 0, "tank", px(618, 600));
        assert!(
            !w.can_transport_unit(carrier, tank_mid, false),
            "mid-conversion carrier must reject boarding"
        );

        // Finish deploying, then load 5 tanks (full capacity) and confirm 6th is rejected.
        w.step_ticks(240);
        assert!(w.unit(carrier).expect("carrier").is_deployed);
        let mut tanks = Vec::new();
        for i in 0..6 {
            tanks.push(spawn(&mut w, 0, "tank", px(618, 595 + i * 2)));
        }
        w.step(&[cmd(
            0,
            PlayerCommand::LoadTransport {
                transport: carrier,
                passengers: tanks.clone(),
            },
        )]);
        w.step_ticks(200);
        assert_eq!(
            w.unit(carrier).expect("carrier").passengers.len(),
            5,
            "deployed Support Hovertank must hold exactly 5 tanks (capacity 5)"
        );
        assert!(
            !w.unit(tanks[5]).expect("6th tank").is_embarked(),
            "6th tank must be rejected at full capacity"
        );
        assert!(
            !w.can_transport_unit(carrier, tanks[5], false),
            "full-capacity deployed Support Hovertank must reject additional passenger"
        );

        // Distant UnloadTransport must NOT teleport-unload a stationary deployed carrier;
        // local UnloadTransport at carrier position unloads on tick 30.
        w.step(&[cmd(
            0,
            PlayerCommand::UnloadTransport {
                transport: carrier,
                destination: px(900, 600),
            },
        )]);
        w.step_ticks(40);
        assert_eq!(
            w.unit(carrier).expect("carrier").passengers.len(),
            5,
            "distant UnloadTransport must not teleport-unload stationary deployed carrier"
        );
        w.step(&[cmd(
            0,
            PlayerCommand::UnloadTransport {
                transport: carrier,
                destination: px(600, 600),
            },
        )]);
        w.step_ticks(29);
        assert_eq!(
            w.unit(carrier).expect("carrier").passengers.len(),
            4,
            "local UnloadTransport on deployed carrier must disembark first passenger on tick 30"
        );
        // Cancel remaining unload so we can test mid-undeploy blocking cleanly.
        w.step(&[cmd(
            0,
            PlayerCommand::CancelUnloadTransport {
                transports: vec![carrier],
            },
        )]);

        // Begin undeploying and confirm unloading cannot start/advance mid-conversion.
        w.step(&[cmd(
            0,
            PlayerCommand::UseAbility {
                units: vec![carrier],
                ability: deploy_id,
                target_point: None,
                target_unit: None,
            },
        )]);
        w.step_ticks(5);
        assert!(w.unit(carrier).expect("carrier").deploy_transition_ticks > 0);
        w.step(&[cmd(
            0,
            PlayerCommand::UnloadTransportNow {
                transports: vec![carrier],
            },
        )]);
        w.step_ticks(40);
        assert_eq!(
            w.unit(carrier).expect("carrier").passengers.len(),
            4,
            "in-progress deploy/undeploy conversion must not unload passengers"
        );
    }

    // 5. Control: Nautilus over dry land still enforces `transport_requires_water` for boarding.
    {
        let mut w = SimWorld::with_world(
            MapData::new(64, 64, TerrainKind::IndustrialFloor),
            Arc::clone(&reg),
            305,
            2,
            skirmish_cfg(305, "i03_nautilus_land"),
        );
        let naut = spawn(&mut w, 0, "nautilus", px(600, 600));
        let hover = spawn(&mut w, 0, "hovertank", px(618, 600));
        assert!(
            !w.can_transport_unit(naut, hover, false),
            "Nautilus on dry land must still reject manual boarding"
        );
    }
}

// =============================================================================
// V06: Fixed-Wing Movement, Interceptor / Heavy Interceptor Combat & Fresh Air
// =============================================================================

#[test]
fn v06_fixed_wing_combat_fresh_air_acquisition_and_controls() {
    let reg = core_registry();

    let run_settled_target_combat = |shooter_slug: &str, target_slug: &str, dist_px: i64| {
        let mut w = SimWorld::with_world(
            MapData::new(128, 72, TerrainKind::IndustrialFloor),
            Arc::clone(&reg),
            401,
            2,
            skirmish_cfg(401, "v06_settled"),
        );
        let target = spawn(&mut w, 1, target_slug, px(610 + dist_px, 610));
        w.step_ticks(240);
        let shooter = spawn(&mut w, 0, shooter_slug, px(610, 610));
        let atk = cmd(
            0,
            PlayerCommand::AttackTarget {
                units: vec![shooter],
                target,
                queued: false,
            },
        );
        let mut shots = 0usize;
        let mut kill_tick = None;
        for t in 1..=420 {
            let ev = w.step(if t == 1 {
                std::slice::from_ref(&atk)
            } else {
                &[]
            });
            shots += ev.shots.iter().filter(|s| s.shooter == shooter).count();
            if kill_tick.is_none() && w.unit(target).is_none() {
                kill_tick = Some(t);
            }
        }
        let end_hp = w.unit(target).map_or(0, |u| u.hp);
        (shots, end_hp, kill_tick)
    };

    // 1. Heavy Interceptor vs settled Spy Drone at 100, 180, 340 px.
    //    Reference: 100 px -> 72 shots / ~724 HP; 180 px -> 68 shots / ~770 HP; 340 px -> 56 shots / ~907 HP.
    let (shots_100, hp_100, _) = run_settled_target_combat("heavy_interceptor", "spy_drone", 100);
    assert!(
        shots_100 >= 70 && (700..=750).contains(&hp_100),
        "V06 Heavy Interceptor vs settled Spy Drone at 100 px: expected ~72 shots / ~724 HP, got shots={shots_100}, hp={hp_100}"
    );
    let (shots_180, hp_180, _) = run_settled_target_combat("heavy_interceptor", "spy_drone", 180);
    assert!(
        shots_180 >= 64 && (740..=810).contains(&hp_180),
        "V06 Heavy Interceptor vs settled Spy Drone at 180 px: expected ~68 shots / ~770 HP, got shots={shots_180}, hp={hp_180}"
    );
    let (shots_340, hp_340, _) = run_settled_target_combat("heavy_interceptor", "spy_drone", 340);
    assert!(
        shots_340 >= 52 && (880..=940).contains(&hp_340),
        "V06 Heavy Interceptor vs settled Spy Drone at 340 px: expected ~56 shots / ~907 HP, got shots={shots_340}, hp={hp_340}"
    );

    // 2. Regular Interceptor vs settled Helicopter at 340 px: kills around tick 300!
    let (int_shots, int_hp, int_kill) = run_settled_target_combat("interceptor", "helicopter", 340);
    assert_eq!(
        int_hp, 0,
        "V06 Interceptor vs settled Helicopter at 340 px must kill target (shots={int_shots}, hp={int_hp}, kill={int_kill:?})"
    );
    assert!(
        int_kill.is_some_and(|t| (275..=325).contains(&t)),
        "V06 Interceptor vs settled Helicopter at 340 px must kill near tick 300, got {int_kill:?}"
    );

    // 3. Heavy Interceptor vs FRESH Helicopter & FRESH Spy Drone at 180 px (taking off from z=0):
    //    Must keep explicit AttackTarget order, close in, acquire once airborne, and engage!
    for (fresh_slug, expect_dead) in [("helicopter", true), ("spy_drone", false)] {
        let mut w = SimWorld::with_world(
            MapData::new(128, 72, TerrainKind::IndustrialFloor),
            Arc::clone(&reg),
            402,
            2,
            skirmish_cfg(402, "v06_fresh_air"),
        );
        let shooter = spawn(&mut w, 0, "heavy_interceptor", px(610, 610));
        w.step_ticks(240);
        let victim = spawn(&mut w, 1, fresh_slug, px(610 + 180, 610));
        let atk = cmd(
            0,
            PlayerCommand::AttackTarget {
                units: vec![shooter],
                target: victim,
                queued: false,
            },
        );
        let mut shots = 0usize;
        for t in 1..=420 {
            let ev = w.step(if t == 1 {
                std::slice::from_ref(&atk)
            } else {
                &[]
            });
            shots += ev.shots.iter().filter(|s| s.shooter == shooter).count();
        }
        if expect_dead {
            assert!(
                shots >= 12 && w.unit(victim).is_none(),
                "V06 Heavy Interceptor vs fresh {fresh_slug} at 180 px must kill (shots={shots})"
            );
        } else {
            let hp = w.unit(victim).map_or(0, |u| u.hp);
            assert!(
                shots >= 60 && (740..=820).contains(&hp),
                "V06 Heavy Interceptor vs fresh {fresh_slug} at 180 px: expected ~68 shots / ~782 HP, got shots={shots}, hp={hp}"
            );
        }
    }

    // 4. Control: Bomber still executes overflight attack passes (does not hover-stop like fighters).
    {
        let mut w = SimWorld::with_world(
            MapData::new(128, 72, TerrainKind::IndustrialFloor),
            Arc::clone(&reg),
            405,
            2,
            skirmish_cfg(405, "v06_bomber_overflight"),
        );
        let bomber = spawn(&mut w, 0, "bomber", px(600, 600));
        let factory = spawn(&mut w, 1, "land_factory_t1", px(700, 600));
        w.step(&[cmd(
            0,
            PlayerCommand::AttackTarget {
                units: vec![bomber],
                target: factory,
                queued: false,
            },
        )]);
        let mut max_x = 600.0_f32;
        for _ in 0..420 {
            w.step(&[]);
            let (bx, _) = pos_px(w.unit(bomber).expect("bomber").pos);
            if bx > max_x {
                max_x = bx;
            }
        }
        assert!(
            max_x > 740.0,
            "V06 control: bomber must fly past target in overflight pass instead of stopping in place (max_x={max_x})"
        );
    }

    // 4. Control: Idle fixed-wing Heavy Interceptor still stays stationary when no enemy is present,
    //    and acquires & fires when an airborne enemy is in range (including behind the nose!).
    {
        let mut w = SimWorld::with_world(
            MapData::new(64, 64, TerrainKind::IndustrialFloor),
            Arc::clone(&reg),
            403,
            2,
            skirmish_cfg(403, "v06_idle_ctrl"),
        );
        let start = px(600, 600);
        let hi = spawn(&mut w, 0, "heavy_interceptor", start);
        w.step_ticks(240);
        assert_eq!(
            w.unit(hi).expect("hi").pos,
            start,
            "idle heavy_interceptor with no enemies must stay stationary"
        );
        // Spawn an airborne enemy Spy Drone due West (behind East-facing nose) at 100 px.
        let drone = spawn(&mut w, 1, "spy_drone", px(500, 600));
        let mut shots = 0usize;
        for _ in 0..200 {
            let ev = w.step(&[]);
            shots += ev.shots.iter().filter(|s| s.shooter == hi).count();
        }
        assert!(
            shots >= 10 && w.unit(drone).expect("drone").hp < 1500,
            "idle heavy_interceptor must acquire & engage rear airborne target (shots={shots})"
        );
    }

    // 5. Control: AA-only Heavy Interceptor ordered to AttackTarget a Land Tank drops order cleanly.
    {
        let mut w = SimWorld::with_world(
            MapData::new(64, 64, TerrainKind::IndustrialFloor),
            Arc::clone(&reg),
            404,
            2,
            skirmish_cfg(404, "v06_land_drop"),
        );
        let hi = spawn(&mut w, 0, "heavy_interceptor", px(600, 600));
        let tank = spawn(&mut w, 1, "tank", px(900, 600));
        w.step(&[cmd(
            0,
            PlayerCommand::AttackTarget {
                units: vec![hi],
                target: tank,
                queued: false,
            },
        )]);
        w.step_ticks(3);
        assert!(
            matches!(w.unit(hi).expect("hi").order, UnitOrder::Idle),
            "AA-only heavy_interceptor must drop AttackTarget on land tank"
        );
    }
}

// =============================================================================
// A10: Robot Crab Water & Shore-Transition Movement
// =============================================================================

#[test]
fn a10_robot_crab_water_and_shore_round_trips_and_lifetime() {
    type RouteSpec<'a> = (&'a str, i64, &'a [(u32, f32, f32)]);
    let reg = core_registry();

    // Reference checkpoints across all 6 routes (land, audit water, shore x start 350, 910).
    // Each route spawns robot_crab at (start, 610), moves to (1260 - start, 610) at tick 1,
    // reverses to (start, 610) at tick 1001, and expires on tick 2000.
    let routes: &[RouteSpec<'_>] = &[
        (
            "land",
            350,
            &[(39, 388.0, 610.014), (1999, 356.197, 609.978)],
        ),
        (
            "land",
            910,
            &[(39, 909.257, 609.330), (1999, 903.041, 610.024)],
        ),
        (
            "audit",
            350,
            &[
                (1039, 903.186, 610.050),
                (1045, 902.737, 609.652),
                (1941, 365.669, 609.946),
                (1999, 356.669, 609.978),
            ],
        ),
        (
            "audit",
            910,
            &[
                (39, 910.000, 610.000),
                (45, 909.554, 609.598),
                (955, 364.106, 609.910),
                (1999, 903.419, 610.023),
            ],
        ),
        (
            "shore",
            350,
            &[(1072, 870.572, 608.655), (1999, 356.998, 609.976)],
        ),
        (
            "shore",
            910,
            &[
                (1039, 356.641, 609.958),
                (1045, 357.089, 610.356),
                (1743, 865.364, 610.154),
                (1999, 903.364, 610.023),
            ],
        ),
    ];

    for &(terrain, start, checkpoints) in routes {
        let map = match terrain {
            "land" => MapData::new(64, 64, TerrainKind::IndustrialFloor),
            "audit" => MapData::new(64, 64, TerrainKind::DeepWater),
            "shore" => shore_map(64, 64, 32),
            _ => unreachable!(),
        };
        let mut w =
            SimWorld::with_world(map, Arc::clone(&reg), 501, 2, skirmish_cfg(501, "a10_crab"));
        let _cc = spawn(&mut w, 0, "command_center", px(210, 210));
        let crab = spawn(&mut w, 0, "robot_crab", px(start, 610));

        let move_out = cmd(
            0,
            PlayerCommand::Move {
                units: vec![crab],
                order_id: OrderId(1),
                destination: px(1260 - start, 610),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        );
        let move_back = cmd(
            0,
            PlayerCommand::Move {
                units: vec![crab],
                order_id: OrderId(2),
                destination: px(start, 610),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        );

        for t in 1..=2000_u32 {
            if t == 1 {
                w.step(std::slice::from_ref(&move_out));
            } else if t == 1001 {
                w.step(std::slice::from_ref(&move_back));
            } else {
                w.step(&[]);
            }
            if t < 2000 {
                let u = w
                    .unit(crab)
                    .expect("robot_crab must remain alive until tick 1999");
                for &(ct, rx, ry) in checkpoints {
                    if t == ct {
                        let (x, y) = pos_px(u.pos);
                        let err = (x - rx).hypot(y - ry);
                        assert!(
                            err < 0.01,
                            "A10 ({terrain}, {start}) tick {t}: drift={err:.4} px (got ({x:.3}, {y:.3}), expected ({rx:.3}, {ry:.3}))"
                        );
                    }
                }
            } else {
                assert!(
                    w.unit(crab).is_none(),
                    "A10 ({terrain}, {start}): robot_crab must expire from energy decay on tick 2000"
                );
            }
        }
    }

    // Control: Robot Crab firing reach (110 px) & repair work eligibility preserved on water.
    let mut w_ctrl = SimWorld::with_world(
        MapData::new(64, 64, TerrainKind::DeepWater),
        Arc::clone(&reg),
        502,
        2,
        skirmish_cfg(502, "a10_ctrl"),
    );
    let crab = spawn(&mut w_ctrl, 0, "robot_crab", px(600, 600));
    let ally_ship = spawn(&mut w_ctrl, 0, "gunboat", px(680, 600));
    w_ctrl.unit_mut(ally_ship).expect("ship").hp = 100;
    w_ctrl.step(&[cmd(
        0,
        PlayerCommand::Repair {
            builders: vec![crab],
            target: ally_ship,
        },
    )]);
    w_ctrl.step_ticks(90);
    assert!(
        w_ctrl.unit(ally_ship).expect("ship").hp > 100,
        "A10 control: robot_crab over water must still repair damaged ally within 110 px"
    );

    let enemy_ship = spawn(&mut w_ctrl, 1, "gunboat", px(700, 600));
    w_ctrl.step(&[cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![crab],
            target: enemy_ship,
            queued: false,
        },
    )]);
    let mut crab_shots = 0usize;
    for _ in 0..90 {
        let ev = w_ctrl.step(&[]);
        crab_shots += ev.shots.iter().filter(|s| s.shooter == crab).count();
    }
    assert!(
        crab_shots > 0,
        "A10 control: robot_crab over water must fire at enemy within 110 px reach"
    );
}
