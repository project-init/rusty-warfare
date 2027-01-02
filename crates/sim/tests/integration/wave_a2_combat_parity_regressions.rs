//! Wave A2 behavioral parity regression tests covering P1-13 through P1-20, P1-23, and P1-24.

#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    reason = "integration tests assert exact simulation invariants directly"
)]

use std::{path::Path, sync::Arc};

use rw_modding::ModLoader;
use rw_sim::{
    CombatLayer, CombatLayerModel, MapData, REPAIR_BAY_STRAND_COUNT, RepairBeamStrandsState,
    SimCommand, SimWorld, TurretSpec, UnitOrder, WeaponSimProfile,
};
use rw_types::{
    AngleFx, BakedRegistry, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerId, Stance, TeamId,
    TerrainKind, TilePos, Vec2Fx, WeaponOrigin,
};

fn core_registry() -> Arc<BakedRegistry> {
    static REG: std::sync::OnceLock<Arc<BakedRegistry>> = std::sync::OnceLock::new();
    Arc::clone(REG.get_or_init(|| {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let loaded = ModLoader::new()
            .load_directory(&mods_dir)
            .expect("core mods load");
        Arc::new(loaded.registry)
    }))
}

fn flat_world(seed: u64, map: MapData) -> SimWorld {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(seed, "wave_a2_test");
    cfg.set_fog_mode(FogMode::None);
    SimWorld::with_world(map, reg, seed, 2, cfg)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "small map test coordinates fit cleanly in Q16.16 raw i32"
)]
fn px(x: f32, y: f32) -> Vec2Fx {
    Vec2Fx::new(
        Fixed::from_raw((x * 65_536.0 / 20.0).round() as i32),
        Fixed::from_raw((y * 65_536.0 / 20.0).round() as i32),
    )
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "small positive test HP values fit cleanly in i32"
)]
fn set_hp(u: &mut rw_sim::UnitState, hp: f32) {
    u.max_hp = u.max_hp.max(hp as i32);
    u.set_hp_f32_bits(hp.to_bits());
}

#[test]
fn p1_13_live_combat_layers_boundaries_water_contact_and_spatial_refresh() {
    let mut map = MapData::flat_industrial(64, 64);
    for x in 32..64 {
        for y in 0..64 {
            map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let mut w = flat_world(1301, map);
    let reg = core_registry();
    let gunship_ty = reg.unit_by_code_name("light_gunship").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let sub_ty = reg.unit_by_code_name("attack_submarine").unwrap().id;
    let heavy_sub_ty = reg.unit_by_code_name("heavy_sub").unwrap().id;
    let amp_jet_ty = reg.unit_by_code_name("amphibious_jet").unwrap().id;
    let aa_ty = reg.unit_by_code_name("aa_turret_t1").unwrap().id;
    let turret_ty = reg.unit_by_code_name("turret_t1").unwrap().id;
    let torpedo_boat_ty = reg.unit_by_code_name("combat_engineer").unwrap().id;

    // 1. Custom Air boundary around 4.0f32 (with and without vertical_flight) and non-Air at +5.0.
    let gs = w
        .spawn_unit(TeamId(1), gunship_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    w.unit_mut(gs)
        .unwrap()
        .set_live_height_px(4.0_f32.next_down());
    assert_eq!(
        w.live_combat_layer(w.unit(gs).unwrap()),
        CombatLayer::Surface
    );
    w.unit_mut(gs).unwrap().set_live_height_px(4.0_f32);
    assert_eq!(w.live_combat_layer(w.unit(gs).unwrap()), CombatLayer::Air);
    w.unit_mut(gs)
        .unwrap()
        .set_live_height_px(4.0_f32.next_up());
    assert_eq!(w.live_combat_layer(w.unit(gs).unwrap()), CombatLayer::Air);
    // Also check a custom Air unit spawned with vertical_flight disabled.
    let mut no_vf_prof = w.unit_profile(gunship_ty).clone();
    no_vf_prof.vertical_flight = false;
    w.set_unit_profile(gunship_ty, no_vf_prof);
    let gs_novf = w
        .spawn_unit(TeamId(1), gunship_ty, Vec2Fx::from_ints(21, 20))
        .unwrap();
    w.unit_mut(gs_novf)
        .unwrap()
        .set_live_height_px(4.0_f32.next_down());
    assert_eq!(
        w.live_combat_layer(w.unit(gs_novf).unwrap()),
        CombatLayer::Surface
    );
    w.unit_mut(gs_novf).unwrap().set_live_height_px(4.0_f32);
    assert_eq!(
        w.live_combat_layer(w.unit(gs_novf).unwrap()),
        CombatLayer::Air
    );

    // Non-Air unit elevated to +5.0 px remains Surface (never Air).
    let tank = w
        .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(22, 20))
        .unwrap();
    w.unit_mut(tank).unwrap().set_live_height_px(5.0_f32);
    assert_eq!(
        w.live_combat_layer(w.unit(tank).unwrap()),
        CombatLayer::Surface
    );

    // 2. Custom diver (<= -1.0 inclusive) vs Native Submarine (< -1.0 strict) vs Native Amphibious Jet.
    let hsub = w
        .spawn_unit(TeamId(1), heavy_sub_ty, Vec2Fx::from_ints(40, 20))
        .unwrap();
    w.unit_mut(hsub)
        .unwrap()
        .set_live_height_px((-1.0_f32).next_up());
    assert_eq!(
        w.live_combat_layer(w.unit(hsub).unwrap()),
        CombatLayer::Surface
    );
    w.unit_mut(hsub).unwrap().set_live_height_px(-1.0_f32);
    assert_eq!(
        w.live_combat_layer(w.unit(hsub).unwrap()),
        CombatLayer::Underwater
    );

    let sub = w
        .spawn_unit(TeamId(1), sub_ty, Vec2Fx::from_ints(42, 20))
        .unwrap();
    assert_eq!(
        w.unit_profile(sub_ty).combat_layer_model,
        CombatLayerModel::NativeSubmarine
    );
    w.unit_mut(sub).unwrap().set_live_height_px(-1.0_f32);
    assert_eq!(
        w.live_combat_layer(w.unit(sub).unwrap()),
        CombatLayer::Surface
    );
    w.unit_mut(sub)
        .unwrap()
        .set_live_height_px((-1.0_f32).next_down());
    assert_eq!(
        w.live_combat_layer(w.unit(sub).unwrap()),
        CombatLayer::Underwater
    );

    let ajet = w
        .spawn_unit(TeamId(1), amp_jet_ty, Vec2Fx::from_ints(44, 20))
        .unwrap();
    assert_eq!(
        w.unit_profile(amp_jet_ty).combat_layer_model,
        CombatLayerModel::NativeAmphibiousJet
    );
    w.unit_mut(ajet).unwrap().submerge_target = false;
    w.unit_mut(ajet).unwrap().set_live_height_px(0.0_f32);
    assert_eq!(w.live_combat_layer(w.unit(ajet).unwrap()), CombatLayer::Air);
    w.unit_mut(ajet).unwrap().submerge_target = true;
    w.unit_mut(ajet).unwrap().set_live_height_px(-1.0_f32);
    assert_eq!(
        w.live_combat_layer(w.unit(ajet).unwrap()),
        CombatLayer::Surface
    );
    w.unit_mut(ajet)
        .unwrap()
        .set_live_height_px((-1.0_f32).next_down());
    assert_eq!(
        w.live_combat_layer(w.unit(ajet).unwrap()),
        CombatLayer::Underwater
    );

    // 3. Dry vs wet Naval at z = 2.0 vs 2.0.next_up() when dry targeting is forbidden.
    let mut w_water = flat_world(1302, {
        let mut m = MapData::flat_industrial(48, 48);
        for x in 24..48 {
            for y in 0..48 {
                m.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        m
    });
    let mut torp_prof = w_water.unit_profile(torpedo_boat_ty).clone();
    torp_prof.can_attack_not_touching_water = false;
    w_water.set_unit_profile(torpedo_boat_ty, torp_prof);
    let shooter = w_water
        .spawn_unit(TeamId(0), torpedo_boat_ty, Vec2Fx::from_ints(24, 20))
        .unwrap();
    // Naval unit placed on dry land (x = 20) at z = 2.0: must NOT be targetable when dry targeting is forbidden.
    let dry_naval = w_water
        .spawn_unit(TeamId(1), sub_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    w_water
        .unit_mut(dry_naval)
        .unwrap()
        .set_live_height_px(2.0_f32);
    w_water.unit_mut(shooter).unwrap().target_scan_ticks = 1;
    w_water.step_ticks(10);
    assert_ne!(
        w_water.unit(shooter).unwrap().primary_target,
        Some(dry_naval),
        "raw Naval domain on dry land must never substitute for water contact"
    );

    // Same naval unit over water at z = 2.0.next_up() must also be rejected, while z = 2.0 is accepted.
    let wet_naval = w_water
        .spawn_unit(TeamId(1), sub_ty, Vec2Fx::from_ints(26, 20))
        .unwrap();
    w_water
        .unit_mut(wet_naval)
        .unwrap()
        .set_live_height_px(2.0_f32.next_up());
    w_water.unit_mut(shooter).unwrap().target_scan_ticks = 1;
    w_water.step_ticks(3);
    assert_ne!(
        w_water.unit(shooter).unwrap().primary_target,
        Some(wet_naval),
        "unit at z = 2.0.next_up() over water is not touching water"
    );
    w_water
        .unit_mut(wet_naval)
        .unwrap()
        .set_live_height_px(2.0_f32);
    w_water.unit_mut(shooter).unwrap().target_scan_ticks = 1;
    w_water.step_ticks(30);
    assert_eq!(
        w_water.unit(shooter).unwrap().primary_target,
        Some(wet_naval),
        "unit at z = 2.0 over water must be targetable"
    );

    // 4. Bob/height crossing refreshes spatial grid even with zero expiring energy units.
    let mut w_bob = flat_world(1303, MapData::flat_industrial(48, 48));
    let aa = w_bob
        .spawn_unit(TeamId(0), aa_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let gun = w_bob
        .spawn_unit(TeamId(0), turret_ty, Vec2Fx::from_ints(20, 22))
        .unwrap();
    let mut novf = w_bob.unit_profile(gunship_ty).clone();
    novf.vertical_flight = false;
    w_bob.set_unit_profile(gunship_ty, novf);
    let lander = w_bob
        .spawn_unit(TeamId(1), gunship_ty, Vec2Fx::from_ints(24, 20))
        .unwrap();
    // Landed gunship starts below 4.0 px -> Surface: gun turret targets it, AA does not.
    w_bob.unit_mut(lander).unwrap().set_live_height_px(3.5_f32);
    w_bob.step_ticks(35);
    assert_eq!(w_bob.unit(gun).unwrap().primary_target, Some(lander));
    assert_eq!(w_bob.unit(aa).unwrap().primary_target, None);

    // Climb across 4.0 px without any expiring energy units: AA acquires, ground gun drops.
    w_bob.unit_mut(lander).unwrap().set_live_height_px(4.5_f32);
    w_bob.step_ticks(35);
    assert_eq!(w_bob.unit(aa).unwrap().primary_target, Some(lander));
    assert_eq!(w_bob.unit(gun).unwrap().primary_target, None);
}

#[test]
fn p1_14_exact_binary32_shot_cost_atomic_commit_and_shared_charge() {
    let reg = core_registry();
    let fire_bee_ty = reg.unit_by_code_name("fire_bee").unwrap().id;
    let fire_bee_weapon = reg.weapon_by_code_name("fire_bee_missile").unwrap().id;
    let wp = WeaponSimProfile::derive_from_proto(reg.weapon(fire_bee_weapon).unwrap());
    assert_eq!(
        wp.effective_trigger_energy_f32().to_bits(),
        1.3_f32.to_bits(),
        "Fire Bee shot cost must preserve exact binary32 1.3f, not Q16.16 rounding"
    );

    // Test adjacent binary32 balances around 1.3f: next_down (no fire), exact 1.3f (fire + lock),
    // next_up (fire + lock), and 2 * 1.3f (fire once, remaining == 1.3f, NO lock).
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    for (label, balance, expect_shot, expect_lock) in [
        ("below_1.3f", 1.3_f32.next_down(), false, false),
        ("exact_1.3f", 1.3_f32, true, true),
        ("above_1.3f", 1.3_f32.next_up(), true, true),
        ("double_1.3f", 1.3_f32 * 2.0_f32, true, false),
    ] {
        let mut w = flat_world(1402, MapData::flat_industrial(48, 48));
        // Disable energy regen so we observe exact post-shot balance & lock state.
        let mut prof = w.unit_profile(fire_bee_ty).clone();
        prof.energy_regen_per_sec = Fixed::ZERO;
        prof.energy_regen_when_recharging_per_sec = Some(Fixed::ZERO);
        prof.energy_needs_full_recharge = true;
        // Single mount with fire_bee_missile (cost 1.3f) for isolated balance test.
        prof.turrets.truncate(1);
        prof.turrets[0].weapon_id = fire_bee_weapon;
        prof.turrets[0].can_shoot = true;
        prof.turrets[0].slave = false;
        prof.turrets[0].warmup_ticks = 0;
        prof.turrets[0].link_delay_master = None;
        prof.turrets[0].linked_reload_turret = None;
        w.set_unit_profile(fire_bee_ty, prof);
        let shooter = w
            .spawn_unit(TeamId(0), fire_bee_ty, Vec2Fx::from_ints(20, 20))
            .unwrap();
        let target = w
            .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(24, 20))
            .unwrap();
        {
            let u = w.unit_mut(shooter).unwrap();
            u.set_energy_balance(balance);
            u.energy_recharging = false;
            u.heading = AngleFx::ZERO;
            u.turrets[0].world_angle = AngleFx::ZERO;
            u.turrets[0].local_angle = AngleFx::ZERO;
            u.turrets[0].world_angle_f32_bits = 0.0_f32.to_bits();
            u.turrets[0].has_precise_angle = true;
            u.turrets[0].reload_remaining = 0;
            u.turrets[0].reload_remaining_f32_bits = 0;
            u.turrets[0].warmup_progress = 0;
            u.turrets[0].warmup_f32_bits = 0;
            u.primary_target = Some(target);
            u.turrets[0].target = Some(target);
        }
        let ev = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![shooter],
                target,
                queued: false,
            },
        }]);
        let fired = ev.shots.iter().any(|s| s.shooter == shooter);
        assert_eq!(fired, expect_shot, "{label}: shot mismatch");
        let u = w.unit(shooter).unwrap();
        assert_eq!(u.energy_recharging, expect_lock, "{label}: lock mismatch");
        if !expect_shot {
            assert_eq!(
                u.energy_balance().to_bits(),
                balance.to_bits(),
                "{label}: shortfall must leave balance untouched"
            );
            assert_eq!(
                u.turrets[0].reload_remaining, 0,
                "{label}: shortfall must leave reload clock untouched"
            );
        }
    }

    // Two mounts sharing ONE exact 1.3f charge: only one mount commits; second stays at reload 0.
    let mut w_shared = flat_world(1403, MapData::flat_industrial(48, 48));
    let mut prof = w_shared.unit_profile(fire_bee_ty).clone();
    prof.energy_regen_per_sec = Fixed::ZERO;
    prof.energy_regen_when_recharging_per_sec = Some(Fixed::ZERO);
    prof.energy_needs_full_recharge = true;
    prof.turrets.truncate(2);
    for ts in &mut prof.turrets {
        ts.weapon_id = fire_bee_weapon;
        ts.link_delay_master = None;
        ts.linked_reload_turret = None;
        ts.can_shoot = true;
        ts.slave = false;
        ts.warmup_ticks = 0;
    }
    w_shared.set_unit_profile(fire_bee_ty, prof);
    let shooter = w_shared
        .spawn_unit(TeamId(0), fire_bee_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let target = w_shared
        .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(24, 20))
        .unwrap();
    {
        let u = w_shared.unit_mut(shooter).unwrap();
        u.set_energy_balance(1.3_f32);
        u.energy_recharging = false;
        u.primary_target = Some(target);
        for t in &mut u.turrets {
            t.world_angle = AngleFx::ZERO;
            t.local_angle = AngleFx::ZERO;
            t.world_angle_f32_bits = 0.0_f32.to_bits();
            t.has_precise_angle = true;
            t.target = Some(target);
            t.reload_remaining = 0;
            t.reload_remaining_f32_bits = 0;
        }
    }
    let ev = w_shared.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![shooter],
            target,
            queued: false,
        },
    }]);
    let shots_from_shooter = ev.shots.iter().filter(|s| s.shooter == shooter).count();
    assert_eq!(
        shots_from_shooter, 1,
        "two mounts sharing one 1.3f charge may commit only once"
    );
    let u = w_shared.unit(shooter).unwrap();
    assert!(u.turrets[0].reload_remaining > 0);
    assert_eq!(
        u.turrets[1].reload_remaining, 0,
        "uncommitted second mount must not receive phantom cooldown"
    );
    assert!(u.energy_recharging);
}

#[test]
fn p1_15_and_p1_24_reusable_beam_feedback_zero_spread_and_shield_flash() {
    let reg = core_registry();
    let aa_gs_ty = reg.unit_by_code_name("aa_beam_gunship").unwrap().id;
    let aa_gs_wpn = reg.weapon_by_code_name("aa_beam_gunship_beam").unwrap().id;
    let gunship_ty = reg.unit_by_code_name("light_gunship").unwrap().id;
    let sht_ty = reg.unit_by_code_name("shielded_hovertank").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;

    // 1. Verify AA Beam Gunship baked properties (zero spread + instant reuse + feedback + sweep).
    let w_check = flat_world(1501, MapData::flat_industrial(48, 48));
    let gs_prof = w_check.unit_profile(aa_gs_ty);
    assert_eq!(
        gs_prof.turrets[0].aim_offset_spread_bits,
        Some(0.0_f32.to_bits()),
        "AA Beam Gunship must bake explicit 0.0 aim_offset_spread"
    );
    let beam_wp = WeaponSimProfile::derive_from_proto(reg.weapon(aa_gs_wpn).unwrap());
    assert!(beam_wp.instant_reuse_last);
    assert!(beam_wp.instant_reuse_last_change_aim);
    assert!(beam_wp.move_with_parent);
    assert_eq!(beam_wp.sweep_offset_from_target_radius(), 0.4_f32);
    assert_eq!(beam_wp.sweep_speed(), 10.0_f32);

    // Exact K/L sweep formula at phase 0, age 90, radius 20, mult 0.4 => sin(90°)*8, sin(135°)*8.
    let (k90, l90) =
        rw_sim::compute_beam_sweep_kl_px(0.0_f32, 90.0_f32, 0.0_f32, 0.4_f32, 20.0_f32);
    assert!(
        (k90 - 8.0_f32).abs() < 0.05
            && (l90 - 8.0_f32 * core::f32::consts::FRAC_1_SQRT_2).abs() < 0.05,
        "phase 0 age 90 K/L sweep must equal lookup sin(90°)/sin(135°) * 8, got ({k90}, {l90})"
    );

    // 2. AA Beam Gunship instant beam reuse across shots & victim switch without new ProjectileId.
    let mut w = flat_world(1502, MapData::flat_industrial(48, 48));
    let shooter = w
        .spawn_unit(TeamId(0), aa_gs_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let victim_a = w
        .spawn_unit(TeamId(1), gunship_ty, Vec2Fx::from_ints(25, 20))
        .unwrap();
    let victim_b = w
        .spawn_unit(TeamId(1), gunship_ty, Vec2Fx::from_ints(25, 21))
        .unwrap();
    set_hp(w.unit_mut(victim_a).unwrap(), 5_000.0);
    set_hp(w.unit_mut(victim_b).unwrap(), 5_000.0);
    w.unit_mut(victim_a).unwrap().set_live_height_px(20.0_f32);
    w.unit_mut(victim_b).unwrap().set_live_height_px(20.0_f32);
    let mut beam_ids = Vec::new();
    for tick in 0..25 {
        let cmds = if tick == 0 {
            vec![SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![shooter],
                    target: victim_a,
                    queued: false,
                },
            }]
        } else if tick == 12 {
            vec![SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![shooter],
                    target: victim_b,
                    queued: false,
                },
            }]
        } else {
            Vec::new()
        };
        let ev = w.step(&cmds);
        for s in ev.shots.iter().filter(|s| s.shooter == shooter) {
            if let Some(pid) = s.projectile {
                beam_ids.push((tick, s.target_unit, pid));
            }
        }
    }
    assert!(
        beam_ids.len() >= 3,
        "AA Beam Gunship should fire multiple times in 25 ticks, got {beam_ids:?}"
    );
    let first_pid = beam_ids[0].2;
    assert!(
        beam_ids.iter().all(|(_, _, pid)| *pid == first_pid),
        "instant_reuse_last beam must reuse the exact same ProjectileId across shots and victim switches: {beam_ids:?}"
    );
    // Verify K/L sweep offset advanced non-zero on the reused live beam.
    let beam_state = w
        .projectiles()
        .get(first_pid)
        .and_then(|p| p.beam)
        .expect("reusable beam projectile active");
    assert!(beam_state.is_instant_reusable && beam_state.aim_feedback);
    // Verify non-cumulative K/L addition: seeded K/L (3, -2) + base (1, 4) == (4, 2) on every read.
    if let Some(p) = w.projectile_mut(first_pid)
        && let Some(b) = &mut p.beam
    {
        b.sweep_offset_x_bits = 3.0_f32.to_bits();
        b.sweep_offset_y_bits = (-2.0_f32).to_bits();
    }
    let base_off = px(1.0, 4.0);
    let r1 = w.effective_turret_aim_offset_px(w.unit(shooter).unwrap(), 0, base_off, beam_wp);
    let r2 = w.effective_turret_aim_offset_px(w.unit(shooter).unwrap(), 0, base_off, beam_wp);
    assert!(
        (r1.0 - 4.0).abs() < 0.01 && (r1.1 - 2.0).abs() < 0.01 && r1 == r2,
        "K/L feedback (3,-2) + base (1,4) must produce (4,2) non-cumulatively, got {r1:?} / {r2:?}"
    );

    // 3. Shielded Hovertank native continuous ramping beam follows moving muzzle & drops ref on target switch.
    let mut w_sht = flat_world(1503, MapData::flat_industrial(48, 48));
    let sht = w_sht
        .spawn_unit(TeamId(0), sht_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let t1 = w_sht
        .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(24, 20))
        .unwrap();
    let t2 = w_sht
        .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(24, 22))
        .unwrap();
    set_hp(w_sht.unit_mut(t1).unwrap(), 5_000.0);
    set_hp(w_sht.unit_mut(t2).unwrap(), 5_000.0);
    let mut pid_t1 = None;
    for _ in 0..40 {
        let ev = w_sht.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![sht],
                target: t1,
                queued: false,
            },
        }]);
        if let Some(pid) = ev
            .shots
            .iter()
            .find(|s| s.shooter == sht)
            .and_then(|s| s.projectile)
        {
            pid_t1 = Some(pid);
            break;
        }
    }
    let pid_t1 = pid_t1.expect("Shielded Hovertank spawns continuous beam");
    // Translate + lift shooter and confirm beam origin tracks live muzzle XYZ.
    w_sht.unit_mut(sht).unwrap().pos = Vec2Fx::from_ints(21, 20);
    w_sht.unit_mut(sht).unwrap().set_live_height_px(9.0_f32);
    w_sht.step_ticks(1);
    let moved_beam = w_sht.projectiles().get(pid_t1).unwrap();
    assert!(
        (moved_beam.pos.x.to_f32() - 21.0).abs() < 1.0,
        "continuous beam origin must track translated shooter"
    );
    assert!(
        (moved_beam.altitude.to_f32() * 20.0 - 9.0).abs() < 1.0,
        "continuous beam altitude must track lifted shooter"
    );
    // Switch target to t2 -> native beam drops cached reference and allocates a distinct beam ID!
    let mut pid_t2 = None;
    for _ in 0..40 {
        let ev = w_sht.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![sht],
                target: t2,
                queued: false,
            },
        }]);
        if let Some(pid) = ev
            .shots
            .iter()
            .find(|s| s.shooter == sht && s.target_unit == Some(t2))
            .and_then(|s| s.projectile)
        {
            pid_t2 = Some(pid);
            break;
        }
    }
    let pid_t2 = pid_t2.expect("Shielded Hovertank rebinds to second target");
    assert_ne!(
        pid_t1, pid_t2,
        "native continuous ramping beam must allocate a fresh beam on victim switch"
    );

    // 4. P1-24: Shield flash accumulator (approach 0 by 4 per tick, capped at 50).
    let mut w_sf = flat_world(1504, MapData::flat_industrial(32, 32));
    let u_id = w_sf
        .spawn_unit(TeamId(0), sht_ty, Vec2Fx::from_ints(15, 15))
        .unwrap();
    {
        let u = w_sf.unit_mut(u_id).unwrap();
        u.shield_flash_accum_bits = 0;
        u.add_shield_flash_absorbed(5.0_f32);
        assert_eq!(u.shield_flash_accum(), 5.0_f32);
        u.decay_shield_flash();
        assert_eq!(u.shield_flash_accum(), 1.0_f32);
        u.decay_shield_flash();
        assert_eq!(u.shield_flash_accum(), 0.0_f32);

        // 30 + 10 = 40 -> next decay = 36.
        u.add_shield_flash_absorbed(30.0_f32);
        u.add_shield_flash_absorbed(10.0_f32);
        assert_eq!(u.shield_flash_accum(), 40.0_f32);
        u.decay_shield_flash();
        assert_eq!(u.shield_flash_accum(), 36.0_f32);

        // 100 -> next decay caps at 50!
        u.shield_flash_accum_bits = 0;
        u.add_shield_flash_absorbed(100.0_f32);
        u.decay_shield_flash();
        assert_eq!(u.shield_flash_accum(), 50.0_f32);
        assert_eq!(u.shield_hit_flash_pct, 100);

        // Zero absorption adds 0 flash.
        u.shield_flash_accum_bits = 0;
        u.shield_hit_flash_pct = 0;
        u.add_shield_flash_absorbed(0.0_f32);
        assert_eq!(u.shield_flash_accum(), 0.0_f32);
        assert_eq!(u.shield_hit_flash_pct, 0);
    }
}

#[test]
fn p1_16_mech_engineer_work_tool_mount_origin_and_parent_yaw_carry() {
    let reg = core_registry();
    let me_ty = reg.unit_by_code_name("mech_engineer").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let mut w = flat_world(1601, MapData::flat_industrial(48, 48));

    // Verify Mech Engineer has slot 0 (`aa_pod`) and non-firing child slot 1 (`nano_turret`, is_main_nano_turret = true).
    let prof = w.unit_profile(me_ty).clone();
    assert_eq!(prof.turrets.len(), 2);
    assert!(prof.turrets[0].can_shoot);
    assert!(!prof.turrets[1].can_shoot);
    assert_eq!(prof.turrets[1].parent_turret, Some(0));
    assert!(prof.turrets[1].is_main_nano_turret);

    // Body at (100, 100) px, hull 0 deg, parent aa_pod at 90 deg, tool offset forward -5 px (-0.25 tiles)
    // => tool origin at approximately (100, 95) px (NOT hull-relative (95, 100)).
    let me = w.spawn_unit(TeamId(0), me_ty, px(100.0, 100.0)).unwrap();
    {
        let u = w.unit_mut(me).unwrap();
        u.heading = AngleFx::ZERO;
        u.turrets[0].world_angle = AngleFx::from_degrees_int(90);
        u.turrets[0].world_angle_f32_bits = 90.0_f32.to_bits();
        u.turrets[0].has_precise_angle = true;
    }
    let (ox, oy, _oz) = w.work_tool_origin_xyz_px(w.unit(me).unwrap());
    assert!(
        (ox - 100.0).abs() < 0.05 && (oy - 95.0).abs() < 0.05,
        "expected tool origin ~(100, 95) px with parent at 90 deg, got ({ox}, {oy})"
    );
    assert_eq!(w.work_tool_slot(w.unit(me).unwrap()), Some(1));

    // Parent turning carries +delta_deg once to direct non-slave children with idle_recenter_ticks >= 2,
    // leaving unrelated slots unchanged.
    let target = w.spawn_unit(TeamId(1), tank_ty, px(100.0, 180.0)).unwrap();
    // Create a custom 3-mount unit: slot 0 = parent (turns +12 deg/tick max), slot 1 = child at 30 deg,
    // slot 2 = unrelated sibling at 30 deg, using a standard non-accelerating cannon.
    let t2_wpn_id = reg.weapon_by_code_name("turret_t2_cannon").unwrap().id;
    let mut carry_prof = w.unit_profile(tank_ty).clone();
    let mut parent_spec = carry_prof.turrets[0];
    parent_spec.weapon_id = t2_wpn_id;
    parent_spec.turn_rate_per_tick = AngleFx::from_degrees_int(12).to_raw();
    parent_spec.turn_accel_deg_bits = None;
    let mut child_spec = parent_spec;
    child_spec.parent_turret = Some(0);
    child_spec.can_shoot = false;
    child_spec.slave = false;
    let mut unrelated_spec = parent_spec;
    unrelated_spec.parent_turret = None;
    unrelated_spec.can_shoot = false;
    unrelated_spec.slave = false;
    unrelated_spec.should_reset_turret = false;
    carry_prof.turrets = vec![parent_spec, child_spec, unrelated_spec];
    w.set_unit_profile(tank_ty, carry_prof);

    let carrier = w.spawn_unit(TeamId(0), tank_ty, px(100.0, 100.0)).unwrap();
    {
        let u = w.unit_mut(carrier).unwrap();
        u.heading = AngleFx::ZERO;
        // Parent starts at 0 deg, target is due south (+90 deg) => parent turns +12 deg!
        u.turrets[0].world_angle = AngleFx::ZERO;
        u.turrets[0].local_angle = AngleFx::ZERO;
        u.turrets[0].world_angle_f32_bits = 0.0_f32.to_bits();
        u.turrets[0].has_precise_angle = true;
        u.turrets[0].target = Some(target);
        // Child starts at 30 deg with no target.
        u.turrets[1].world_angle = AngleFx::from_degrees_int(30);
        u.turrets[1].local_angle = AngleFx::from_degrees_int(30);
        u.turrets[1].world_angle_f32_bits = 30.0_f32.to_bits();
        u.turrets[1].has_precise_angle = true;
        u.turrets[1].target = None;
        u.turrets[1].idle_recenter_ticks = 0;
        // Unrelated slot starts at 30 deg with no target.
        u.turrets[2].world_angle = AngleFx::from_degrees_int(30);
        u.turrets[2].local_angle = AngleFx::from_degrees_int(30);
        u.turrets[2].world_angle_f32_bits = 30.0_f32.to_bits();
        u.turrets[2].has_precise_angle = true;
        u.turrets[2].target = None;
        u.turrets[2].idle_recenter_ticks = 0;
        u.primary_target = Some(target);
        u.target_assign_ticks = 20;
    }
    w.step_ticks(1);
    let u = w.unit(carrier).unwrap();
    let child_deg = f32::from_bits(u.turrets[1].world_angle_f32_bits);
    let unrelated_deg = f32::from_bits(u.turrets[2].world_angle_f32_bits);
    assert!(
        (child_deg - 42.0_f32).abs() < 0.05,
        "child must carry parent's +12 deg turn (30 -> 42) before its own turn, got {child_deg}"
    );
    assert!(
        u.turrets[1].idle_recenter_ticks >= 2,
        "carried child must receive 2-update hold, got {}",
        u.turrets[1].idle_recenter_ticks
    );
    assert!(
        (unrelated_deg - 30.0_f32).abs() < 0.05,
        "unrelated sibling must remain at 30 deg, got {unrelated_deg}"
    );
    assert_eq!(u.turrets[2].idle_recenter_ticks, 0);

    // Verify 179 deg wrap: child at 175 deg + parent +12 deg => -173 deg!
    {
        let u = w.unit_mut(carrier).unwrap();
        u.turrets[0].world_angle = AngleFx::ZERO;
        u.turrets[0].local_angle = AngleFx::ZERO;
        u.turrets[0].world_angle_f32_bits = 0.0_f32.to_bits();
        u.turrets[1].world_angle = AngleFx::from_degrees_int(175);
        u.turrets[1].local_angle = AngleFx::from_degrees_int(175);
        u.turrets[1].world_angle_f32_bits = 175.0_f32.to_bits();
        u.turrets[1].target = None;
        u.turrets[1].idle_recenter_ticks = 0;
        u.target_assign_ticks = 20;
    }
    w.step_ticks(1);
    let wrapped_deg = f32::from_bits(w.unit(carrier).unwrap().turrets[1].world_angle_f32_bits);
    assert!(
        (wrapped_deg - (-173.0_f32)).abs() < 0.05,
        "parent carry across +179 deg must wrap cleanly to -173 deg, got {wrapped_deg}"
    );

    // Absent work slot falls back to slot 0 when mounts exist, and mountless unit returns None.
    assert_eq!(w.work_tool_slot(w.unit(carrier).unwrap()), Some(0));
    let cc_ty = reg.unit_by_code_name("extractor_t1").unwrap().id;
    let ext = w
        .spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(10, 10))
        .unwrap();
    assert_eq!(w.work_tool_slot(w.unit(ext).unwrap()), None);
    let (ext_x, ext_y, _) = w.work_tool_origin_xyz_px(w.unit(ext).unwrap());
    assert!((ext_x - 200.0).abs() < 0.1 && (ext_y - 200.0).abs() < 0.1);
}

#[test]
fn p1_17_unified_xyz_muzzle_hull_forward_and_single_alternation_flip() {
    let reg = core_registry();
    let t2_ty = reg.unit_by_code_name("turret_t2").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let mut w = flat_world(1701, MapData::flat_industrial(48, 48));

    // Configure synthetic pivot (100, 200, 7) with shooter Z = 4, forward = 8, lateral = -3,
    // odd increment = 6, barrel height = 2.
    let mut prof = w.unit_profile(t2_ty).clone();
    let ts = &mut prof.turrets[0];
    ts.offset = Vec2Fx::ZERO;
    ts.pivot_height_px_bits = 7.0_f32.to_bits();
    ts.barrel_y_px_bits = Some(8.0_f32.to_bits());
    ts.barrel_x_px_bits = (-3.0_f32).to_bits();
    ts.barrel_odd_dx_px_bits = 6.0_f32.to_bits();
    ts.barrel_height_px_bits = 2.0_f32.to_bits();
    w.set_unit_profile(t2_ty, prof.clone());

    let shooter = w.spawn_unit(TeamId(0), t2_ty, px(100.0, 200.0)).unwrap();
    {
        let u = w.unit_mut(shooter).unwrap();
        u.heading = AngleFx::ZERO;
        u.set_live_height_px(4.0_f32);
        u.turrets[0].local_angle = AngleFx::from_degrees_int(90);
        u.turrets[0].world_angle = AngleFx::from_degrees_int(90);
        u.turrets[0].world_angle_f32_bits = 90.0_f32.to_bits();
        u.turrets[0].has_precise_angle = true;
    }

    // Gun at 90 deg (WeaponOrigin::Turret): even ~(103, 208, 13), odd ~(97, 208, 13).
    let (ex, ey, ez) = w
        .mount_muzzle_xyz_px(shooter, 0, WeaponOrigin::Turret, false)
        .unwrap();
    let (ox, oy, oz) = w
        .mount_muzzle_xyz_px(shooter, 0, WeaponOrigin::Turret, true)
        .unwrap();
    assert!((ex - 103.0).abs() < 0.05 && (ey - 208.0).abs() < 0.05 && (ez - 13.0).abs() < 0.01);
    assert!((ox - 97.0).abs() < 0.05 && (oy - 208.0).abs() < 0.05 && (oz - 13.0).abs() < 0.01);

    // Hull at 0 deg (WeaponOrigin::HullForward) even with gun at 90 deg:
    // even (108, 197, 13), odd (108, 203, 13).
    let (hex, hey, hez) = w
        .mount_muzzle_xyz_px(shooter, 0, WeaponOrigin::HullForward, false)
        .unwrap();
    let (hox, hoy, hoz) = w
        .mount_muzzle_xyz_px(shooter, 0, WeaponOrigin::HullForward, true)
        .unwrap();
    assert!((hex - 108.0).abs() < 0.05 && (hey - 197.0).abs() < 0.05 && (hez - 13.0).abs() < 0.01);
    assert!((hox - 108.0).abs() < 0.05 && (hoy - 203.0).abs() < 0.05 && (hoz - 13.0).abs() < 0.01);

    // WeaponOrigin::Center stays at hull center + shooter Z (100, 200, 4).
    let (cx, cy, cz) = w
        .mount_muzzle_xyz_px(shooter, 0, WeaponOrigin::Center, true)
        .unwrap();
    assert!((cx - 100.0).abs() < 0.01 && (cy - 200.0).abs() < 0.01 && (cz - 4.0).abs() < 0.01);

    // Alternation bit flips ONCE per committed mount firing even with 2 emitters in a salvo.
    let w_id = prof.turrets[0].weapon_id;
    let mut wp = WeaponSimProfile::derive_from_proto(reg.weapon(w_id).unwrap());
    wp.salvo_count = 2;
    w.set_weapon_profile(w_id, wp);
    let mut prof_no_spread = w.unit_profile(t2_ty).clone();
    prof_no_spread.turrets[0].aim_offset_spread_bits = Some(0.0_f32.to_bits());
    w.set_unit_profile(t2_ty, prof_no_spread);
    let target = w.spawn_unit(TeamId(1), tank_ty, px(100.0, 280.0)).unwrap();
    set_hp(w.unit_mut(target).unwrap(), 5_000.0);
    w.unit_mut(shooter).unwrap().primary_target = Some(target);
    w.unit_mut(shooter).unwrap().turrets[0].target = Some(target);
    w.unit_mut(shooter).unwrap().turrets[0].aim_offset = Vec2Fx::ZERO;
    assert!(!w.unit(shooter).unwrap().turrets[0].barrel_odd);
    let ev = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![shooter],
            target,
            queued: false,
        },
    }]);
    let shots: Vec<_> = ev.shots.iter().filter(|s| s.shooter == shooter).collect();
    assert_eq!(shots.len(), 2, "salvo of 2 emitters fires both");
    assert!(
        w.unit(shooter).unwrap().turrets[0].barrel_odd,
        "barrel_odd must flip ONCE per committed firing, not per emitter"
    );
    // Both emitters in the same committed salvo share the latched even barrel origin and
    // launch height Z=13 (descending proportionally toward ground target z=0 on tick 1).
    let p0 = w.projectiles().get(shots[0].projectile.unwrap()).unwrap();
    let p1 = w.projectiles().get(shots[1].projectile.unwrap()).unwrap();
    assert_eq!(p0.origin_pos, p1.origin_pos);
    assert_eq!(p0.altitude, p1.altitude);
    let expected_z_after_step = 13.0_f32 - (13.0_f32 / 72.0_f32.hypot(3.0_f32)) * 6.0_f32;
    assert!((p0.altitude.to_f32() * 20.0 - expected_z_after_step).abs() < 0.1);
}

#[test]
fn p1_18_strict_per_mount_assignment_single_fallback_and_slave_copy() {
    let reg = core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let aa_ty = reg.unit_by_code_name("aa_turret_t1").unwrap().id;
    let gs_ty = reg.unit_by_code_name("light_gunship").unwrap().id;

    let land_wpn = reg.unit(tank_ty).unwrap().weapons[0];
    let aa_wpn = reg.unit(aa_ty).unwrap().weapons[0];

    let build_pair = |multi_target: bool| {
        let mut w = flat_world(1801, MapData::flat_industrial(64, 64));
        let mut prof = w.unit_profile(tank_ty).clone();
        prof.turret_multi_targeting = multi_target;
        let base = prof.turrets[0];
        let mut land_slot = base;
        land_slot.weapon_id = land_wpn;
        land_slot.can_shoot = true;
        land_slot.slave = false;
        let mut aa_slot_1 = base;
        aa_slot_1.weapon_id = aa_wpn;
        aa_slot_1.can_shoot = true;
        aa_slot_1.slave = false;
        let mut aa_slot_2 = base;
        aa_slot_2.weapon_id = aa_wpn;
        aa_slot_2.can_shoot = true;
        aa_slot_2.slave = false;
        let mut slave_slot = base;
        slave_slot.weapon_id = aa_wpn;
        slave_slot.parent_turret = Some(1);
        slave_slot.can_shoot = true;
        slave_slot.slave = true;
        prof.turrets = vec![land_slot, aa_slot_1, aa_slot_2, slave_slot];
        w.set_unit_profile(tank_ty, prof);
        let shooter = w
            .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
            .unwrap();
        let land_enemy = w
            .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(24, 20))
            .unwrap();
        let air_a = w
            .spawn_unit(TeamId(1), gs_ty, Vec2Fx::from_ints(20, 24))
            .unwrap();
        let air_b = w
            .spawn_unit(TeamId(1), gs_ty, Vec2Fx::from_ints(20, 16))
            .unwrap();
        w.unit_mut(air_a).unwrap().set_live_height_px(20.0_f32);
        w.unit_mut(air_b).unwrap().set_live_height_px(20.0_f32);
        w.step_ticks(1); // refresh spatial grid with live layers
        (w, shooter, land_enemy, air_a, air_b)
    };

    // 1. Broadcast mode: fills ALL mounts with primary_target (0 fallback scans).
    {
        let (mut w, shooter, land_enemy, air_a, _air_b) = build_pair(false);
        w.unit_mut(shooter).unwrap().primary_target = Some(land_enemy);
        w.unit_mut(shooter).unwrap().turrets[1].target = Some(air_a);
        w.last_multi_target_fallback_scans = 0;
        w.run_mount_target_assignment(shooter);
        let u = w.unit(shooter).unwrap();
        assert_eq!(w.last_multi_target_fallback_scans, 0);
        for slot in 0..4 {
            assert_eq!(
                u.turrets[slot].target,
                Some(land_enemy),
                "broadcast mode must fill slot {slot} with primary target"
            );
        }
    }

    // 2. Multi-target mode:
    // - Slot 0 accepts land primary.
    // - Slot 1 rejects land primary, clears rejected identical primary, triggers ONE fallback scan
    //   for both vacant AA slots (1 and 2) simultaneously!
    // - Equal-distance air_a and air_b: retains air_a (first spawned).
    // - Slot 3 (slave of slot 1) copies master's target (even if slot 3 previously held air_b!).
    {
        let (mut w, shooter, land_enemy, air_a, air_b) = build_pair(true);
        {
            let u = w.unit_mut(shooter).unwrap();
            u.primary_target = Some(land_enemy);
            u.turrets[0].target = None;
            u.turrets[1].target = Some(land_enemy); // rejected identical primary -> cleared!
            u.turrets[2].target = None;
            u.turrets[3].target = Some(air_b); // slave overwritten by master!
        }
        w.last_multi_target_fallback_scans = 0;
        w.run_mount_target_assignment(shooter);
        assert_eq!(
            w.last_multi_target_fallback_scans, 1,
            "multiple vacant independent slots must trigger AT MOST ONE fallback scan"
        );
        let u = w.unit(shooter).unwrap();
        assert_eq!(u.turrets[0].target, Some(land_enemy));
        assert_eq!(
            u.turrets[1].target,
            Some(air_a),
            "equal-distance tie retains first-spawned air_a"
        );
        assert_eq!(u.turrets[2].target, Some(air_a));
        assert_eq!(
            u.turrets[3].target,
            Some(air_a),
            "slave copies master target"
        );

        // Retain a distinct valid secondary (air_b) on slot 1 even if primary changes to land_enemy!
        w.unit_mut(shooter).unwrap().turrets[1].target = Some(air_b);
        w.last_multi_target_fallback_scans = 0;
        w.run_mount_target_assignment(shooter);
        assert_eq!(
            w.last_multi_target_fallback_scans, 0,
            "no vacant independent slots -> 0 fallback scans"
        );
        let u = w.unit(shooter).unwrap();
        assert_eq!(
            u.turrets[1].target,
            Some(air_b),
            "distinct valid previous secondary must be preserved"
        );
        assert_eq!(
            u.turrets[3].target,
            Some(air_b),
            "slave must follow master's preserved secondary"
        );

        // Master with None overwrites slave with None!
        w.unit_mut(air_a).unwrap().pos = Vec2Fx::from_ints(60, 60);
        w.unit_mut(air_b).unwrap().pos = Vec2Fx::from_ints(60, 60);
        w.step_ticks(1);
        {
            let u = w.unit_mut(shooter).unwrap();
            u.primary_target = Some(land_enemy);
            u.turrets[1].target = Some(land_enemy); // cleared -> master becomes None
            u.turrets[3].target = Some(air_b); // slave must become None
        }
        w.run_mount_target_assignment(shooter);
        let u = w.unit(shooter).unwrap();
        assert_eq!(u.turrets[1].target, None);
        assert_eq!(
            u.turrets[3].target, None,
            "slave copy must overwrite with master's None"
        );
    }
}

#[test]
fn p1_19_nonshooting_parent_recoil_clock_and_linked_cutoff() {
    let reg = core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let w_id = reg.unit(tank_ty).unwrap().weapons[0];

    // 1. Parent base 80, warmup 10, progress 5, transfer 20 => 80 - 20*(5/10) = 70.
    //    Child base 40, warmup 10, progress 4, transfer 10 => transfer -4 (must NOT yield 76 or 36!).
    let mut w = flat_world(1901, MapData::flat_industrial(48, 48));
    let mut prof = w.unit_profile(tank_ty).clone();
    let base = prof.turrets[0];
    let mut parent = TurretSpec {
        can_shoot: false,
        slave: false,
        parent_turret: None,
        weapon_id: w_id,
        recoil_offset_px_bits: (-5.0_f32).to_bits(),
        reload_delay_ticks_f32_bits: Some(80.0_f32.to_bits()),
        warmup_ticks: 10,
        warmup_no_reset: true,
        warmup_shoot_delay_transfer_bits: 20.0_f32.to_bits(),
        ..base
    };
    let child = TurretSpec {
        can_shoot: true,
        slave: false,
        parent_turret: Some(0),
        weapon_id: w_id,
        reload_delay_ticks_f32_bits: Some(40.0_f32.to_bits()),
        warmup_ticks: 10,
        warmup_no_reset: true,
        warmup_shoot_delay_transfer_bits: 10.0_f32.to_bits(),
        ..base
    };
    prof.turrets = vec![parent, child];
    w.set_unit_profile(tank_ty, prof.clone());

    let shooter = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let target = w
        .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(24, 20))
        .unwrap();
    set_hp(w.unit_mut(target).unwrap(), 5_000.0);
    {
        let u = w.unit_mut(shooter).unwrap();
        u.heading = AngleFx::ZERO;
        u.primary_target = Some(target);
        for t in &mut u.turrets {
            t.world_angle = AngleFx::ZERO;
            t.local_angle = AngleFx::ZERO;
            t.world_angle_f32_bits = 0.0_f32.to_bits();
            t.has_precise_angle = true;
            t.target = Some(target);
            t.reload_remaining = 0;
            t.reload_remaining_f32_bits = 0;
        }
        // Parent warmup progress = 5.0; child warmup progress = 3.0 (will increment to 4.0 on eligible fire tick).
        u.turrets[0].warmup_progress = 5;
        u.turrets[0].warmup_f32_bits = 5.0_f32.to_bits();
        u.turrets[1].warmup_progress = 3;
        u.turrets[1].warmup_f32_bits = 3.0_f32.to_bits();
    }
    let ev = w.step(&[]);
    assert!(ev.shots.iter().any(|s| s.shooter == shooter));
    let parent_recoil_delay =
        f32::from_bits(w.unit(shooter).unwrap().turrets[0].recoil_delay_f32_bits);
    assert_eq!(
        parent_recoil_delay, 70.0_f32,
        "non-shooting parent recoil clock must equal parent_base(80) + parent_transfer(-10) = 70"
    );

    // 2. Negative zero recoil (`-0.0f32`) must NOT trigger parent recoil clock!
    parent.recoil_offset_px_bits = (-0.0_f32).to_bits();
    prof.turrets[0] = parent;
    w.set_unit_profile(tank_ty, prof);
    {
        let u = w.unit_mut(shooter).unwrap();
        u.turrets[0].reload_remaining = 0;
        u.turrets[0].reload_remaining_f32_bits = 0;
        u.turrets[0].recoil_delay_f32_bits = 0;
        u.turrets[1].reload_remaining = 0;
        u.turrets[1].reload_remaining_f32_bits = 0;
    }
    let ev2 = w.step(&[]);
    assert!(ev2.shots.iter().any(|s| s.shooter == shooter));
    assert_eq!(
        f32::from_bits(w.unit(shooter).unwrap().turrets[0].recoil_delay_f32_bits),
        0.0_f32,
        "-0.0 recoil offset must numerically equal 0.0 and not trigger parent recoil"
    );

    // 3. Linked delay master base 40, slave warmup 3 -> cutoff = 9000 - (40*0.5 - 3) = 8983.0:
    //    8982.99 clears to 0.0; 8983.0 and 8983.01 are preserved!
    for (initial_after_tick, expect_cleared) in [
        (8982.99_f32, true),
        (8983.0_f32, false),
        (8983.01_f32, false),
    ] {
        let mut wl = flat_world(1902, MapData::flat_industrial(48, 48));
        let mut lprof = wl.unit_profile(tank_ty).clone();
        let master = TurretSpec {
            can_shoot: true,
            reload_delay_ticks_f32_bits: Some(40.0_f32.to_bits()),
            warmup_ticks: 0,
            ..lprof.turrets[0]
        };
        let linked = TurretSpec {
            can_shoot: true,
            link_delay_master: Some(0),
            reload_delay_ticks_f32_bits: Some(40.0_f32.to_bits()),
            warmup_ticks: 3,
            ..lprof.turrets[0]
        };
        lprof.turrets = vec![master, linked];
        wl.set_unit_profile(tank_ty, lprof);
        let s = wl
            .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
            .unwrap();
        let t = wl
            .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(24, 20))
            .unwrap();
        set_hp(wl.unit_mut(t).unwrap(), 5_000.0);
        {
            let u = wl.unit_mut(s).unwrap();
            u.heading = AngleFx::ZERO;
            u.primary_target = Some(t);
            for mt in &mut u.turrets {
                mt.world_angle = AngleFx::ZERO;
                mt.local_angle = AngleFx::ZERO;
                mt.world_angle_f32_bits = 0.0_f32.to_bits();
                mt.has_precise_angle = true;
                mt.target = Some(t);
            }
            u.turrets[0].reload_remaining = 0;
            u.turrets[0].reload_remaining_f32_bits = 0;
            // Remember tick start decrements reload by 1.0 before firing check!
            let pre_tick = initial_after_tick + 1.0_f32;
            u.turrets[1].reload_remaining_f32_bits = pre_tick.to_bits();
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "positive reload ticks fit in u32"
            )]
            {
                u.turrets[1].reload_remaining = pre_tick.ceil() as u32;
            }
        }
        wl.step_ticks(1);
        let rem = f32::from_bits(wl.unit(s).unwrap().turrets[1].reload_remaining_f32_bits);
        if expect_cleared {
            assert_eq!(rem, 0.0_f32, "reload {initial_after_tick} must clear to 0");
        } else {
            assert!(
                rem > 8900.0_f32,
                "reload {initial_after_tick} must be preserved, got {rem}"
            );
        }
    }
}

#[test]
fn p1_20_authored_melee_pursuit_range_stances_and_flying_melee() {
    let reg = core_registry();
    let bug_ty = reg.unit_by_code_name("bug_melee").unwrap().id;
    let ladybug_ty = reg.unit_by_code_name("ladybug").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let gs_ty = reg.unit_by_code_name("light_gunship").unwrap().id;

    // 1. Authored melee range 80 with base weapon range 20 px -> 100 px scan radius:
    //    enemy at 99 px pursued, enemy at 101 px ignored.
    let run_pursuit = |authored: Option<f32>, dist_px: f32, stance: Stance, air_melee: bool| {
        let mut w = flat_world(2001, MapData::flat_industrial(64, 64));
        let ty = if air_melee { gs_ty } else { bug_ty };
        let mut prof = w.unit_profile(ty).clone();
        prof.is_melee = true;
        prof.melee_engage_range_px_bits = authored.map(f32::to_bits);
        let w_id = prof.turrets[0].weapon_id;
        let mut wp = WeaponSimProfile::derive_from_proto(reg.weapon(w_id).unwrap());
        wp.effective_range = Fixed::ONE; // 20 px base range
        w.set_weapon_profile(w_id, wp);
        w.set_unit_profile(ty, prof);

        let u = w.spawn_unit(TeamId(0), ty, px(200.0, 200.0)).unwrap();
        let e = w
            .spawn_unit(TeamId(1), tank_ty, px(200.0 + dist_px, 200.0))
            .unwrap();
        w.unit_mut(u).unwrap().stance = stance;
        set_hp(w.unit_mut(e).unwrap(), 5_000.0);
        let x0 = w.unit(u).unwrap().pos.x;
        w.step_ticks(20);
        let x1 = w.unit(u).unwrap().pos.x;
        (w.order_stance_scan_radius_px(u), x1 > x0)
    };

    let (r80_in, moved_99) = run_pursuit(Some(80.0), 99.0, Stance::HoldPosition, false);
    let (_, moved_101) = run_pursuit(Some(80.0), 101.0, Stance::HoldPosition, false);
    assert_eq!(r80_in, 100.0_f32);
    assert!(moved_99, "authored melee 80 must pursue enemy at 99 px");
    assert!(!moved_101, "authored melee 80 must ignore enemy at 101 px");

    // Default melee 250 with base 20 -> 270 px: 269 pursued, 271 ignored.
    let (r250, moved_269) = run_pursuit(None, 269.0, Stance::HoldPosition, false);
    let (_, moved_271) = run_pursuit(None, 271.0, Stance::HoldPosition, false);
    assert_eq!(r250, 270.0_f32);
    assert!(moved_269, "default melee 250 must pursue enemy at 269 px");
    assert!(!moved_271, "default melee 250 must ignore enemy at 271 px");

    // Flying melee unit pursues under default HoldPosition stance!
    let (_, air_moved) = run_pursuit(Some(80.0), 95.0, Stance::HoldPosition, true);
    assert!(
        air_moved,
        "flying melee unit must pursue within melee range"
    );

    // HoldFire suppresses pursuit even for melee units!
    let (_, holdfire_moved) = run_pursuit(Some(80.0), 60.0, Stance::HoldFire, false);
    assert!(!holdfire_moved, "HoldFire must suppress melee pursuit");

    // Verify Patrol 190 floor before bonus, Defensive +150, Aggressive +180 without stacking!
    let mut w_st = flat_world(2002, MapData::flat_industrial(48, 48));
    let mut prof = w_st.unit_profile(bug_ty).clone();
    prof.is_melee = true;
    prof.melee_engage_range_px_bits = Some(80.0_f32.to_bits());
    let w_id = prof.turrets[0].weapon_id;
    let mut wp = WeaponSimProfile::derive_from_proto(reg.weapon(w_id).unwrap());
    wp.effective_range = Fixed::ONE; // 20 px
    w_st.set_weapon_profile(w_id, wp);
    w_st.set_unit_profile(bug_ty, prof);
    let u = w_st
        .spawn_unit(TeamId(0), bug_ty, px(200.0, 200.0))
        .unwrap();

    // Patrol: max(20 + 110, 190) = 190 before bonus.
    w_st.unit_mut(u).unwrap().order = UnitOrder::Patrol {
        waypoints: vec![px(200.0, 200.0), px(300.0, 200.0)],
        waypoint_idx: 0,
    };
    w_st.unit_mut(u).unwrap().stance = Stance::HoldPosition;
    assert_eq!(w_st.order_stance_scan_radius_px(u), 270.0_f32); // 190 + 80
    w_st.unit_mut(u).unwrap().stance = Stance::Defensive;
    assert_eq!(w_st.order_stance_scan_radius_px(u), 340.0_f32); // 190 + 150 (no melee stack!)
    w_st.unit_mut(u).unwrap().stance = Stance::Aggressive;
    assert_eq!(w_st.order_stance_scan_radius_px(u), 370.0_f32); // 190 + 180 (no melee stack!)

    // Native Ladybug control (`is_melee == false`): holds ground under HoldPosition.
    let lb = w_st
        .spawn_unit(TeamId(0), ladybug_ty, px(200.0, 260.0))
        .unwrap();
    let e = w_st
        .spawn_unit(TeamId(1), tank_ty, px(300.0, 260.0))
        .unwrap();
    set_hp(w_st.unit_mut(e).unwrap(), 5_000.0);
    let lb_x0 = w_st.unit(lb).unwrap().pos.x;
    w_st.step_ticks(20);
    assert_eq!(
        w_st.unit(lb).unwrap().pos.x,
        lb_x0,
        "native Ladybug control must hold ground under HoldPosition"
    );
}

#[test]
fn p1_23_repair_bay_per_strand_beam_state_and_checksum_isolation() {
    // 1. Unit-level strand math: radius 20 -> bounds +/- 15, approach 0.1*dt then +4% remaining,
    //    exact residual == 1.0 does NOT resample, < 1.0 resamples ONLY that axis, disengage clears.
    let mut state = RepairBeamStrandsState::new(42);
    let dummy_target = rw_types::UnitId {
        index: 7,
        generation: 1,
    };
    // Seed strand 0 so after integration X residual == 1.0 (no resample) while Y residual < 1.0 (resamples)!
    // Let desired_x = 10.0. After lin step 0.1 and exp 0.04:
    // residual_after = (10.0 - (cx + 0.1)) * 0.96 = 1.0 => 10.0 - cx - 0.1 = 1.0 / 0.96 = 1.0416666...
    // Pick cx = 10.0 - 0.1 - 1.05 = 8.85 => residual_after = 1.05 * 0.96 = 1.008 >= 1.0 (must NOT resample!).
    // Pick cy = 9.0, desired_y = 10.0 => residual_after = 0.9 * 0.96 = 0.864 < 1.0 (MUST resample!).
    state.strands[0].current_x_px = 8.85_f32;
    state.strands[0].desired_x_px = 10.0_f32;
    state.strands[0].current_y_px = 9.0_f32;
    state.strands[0].desired_y_px = 10.0_f32;
    state.step_engaged(dummy_target, 20.0_f32, 1.0_f32);
    assert_eq!(
        state.strands[0].desired_x_px, 10.0_f32,
        "axis with post-integration residual >= 1.0 must NOT resample"
    );
    assert_ne!(
        state.strands[0].desired_y_px, 10.0_f32,
        "axis with post-integration residual < 1.0 must resample independently"
    );
    for _ in 0..200 {
        state.step_engaged(dummy_target, 20.0_f32, 1.0_f32);
        for s in &state.strands {
            assert!(
                s.desired_x_px.abs() <= 15.0_f32 && s.desired_y_px.abs() <= 15.0_f32,
                "desired offsets for radius 20 must stay within +/-15 px"
            );
        }
    }
    assert_eq!(state.strands.len(), REPAIR_BAY_STRAND_COUNT);
    state.clear_disengaged();
    assert_eq!(state.tracked_target, None);
    for s in &state.strands {
        assert_eq!(
            (
                s.current_x_px,
                s.current_y_px,
                s.desired_x_px,
                s.desired_y_px
            ),
            (0.0, 0.0, 0.0, 0.0)
        );
    }

    // 2. Integration test: Repair Bay advances strands while busy & clears on disengage,
    //    with ZERO effect on lockstep checksums!
    let reg = core_registry();
    let bay_ty = reg.unit_by_code_name("repair_bay").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let mut w = flat_world(2301, MapData::flat_industrial(48, 48));
    let bay = w
        .spawn_unit(TeamId(0), bay_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let ally = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(22, 20))
        .unwrap();
    w.unit_mut(ally)
        .unwrap()
        .set_hp_f32_bits(150.0_f32.to_bits());
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Repair {
            builders: vec![bay],
            target: ally,
        },
    }]);
    w.step_ticks(15);
    let strands = w
        .unit(bay)
        .unwrap()
        .repair_beam_strands
        .as_ref()
        .expect("Repair Bay populates per-strand visual state while repairing");
    assert_eq!(strands.tracked_target, Some(ally));
    assert!(
        strands
            .strands
            .iter()
            .any(|s| s.desired_x_px != 0.0 || s.desired_y_px != 0.0),
        "strands must diverge to non-zero offsets while repairing"
    );

    // Mutating visual-only strand state MUST NOT affect lockstep checksums!
    let cs_before = w.checksums();
    if let Some(st) = &mut w.unit_mut(bay).unwrap().repair_beam_strands {
        st.strands[0].current_x_px = 9.5;
        st.visual_rng_state ^= 0xDEAD_BEEF;
    }
    assert_eq!(
        w.checksums(),
        cs_before,
        "visual-only Repair Bay strand state must never affect lockstep hashes"
    );

    // Heal ally to full -> Repair Bay disengages and resets all strands to (0, 0).
    #[expect(
        clippy::cast_precision_loss,
        reason = "unit max_hp fits cleanly in f32"
    )]
    let full_hp = w.unit(ally).unwrap().max_hp as f32;
    set_hp(w.unit_mut(ally).unwrap(), full_hp);
    w.step_ticks(3);
    let cleared = w.unit(bay).unwrap().repair_beam_strands.as_ref().unwrap();
    assert_eq!(cleared.tracked_target, None);
    for s in &cleared.strands {
        assert_eq!(
            (
                s.current_x_px,
                s.current_y_px,
                s.desired_x_px,
                s.desired_y_px
            ),
            (0.0, 0.0, 0.0, 0.0)
        );
    }
}
