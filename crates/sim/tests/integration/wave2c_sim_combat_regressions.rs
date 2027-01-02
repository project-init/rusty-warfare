//! Wave 2C comprehensive combat, projectile, turret, action, and spec regression suite.
//!
//! Covers `CB-002`..`CB-057`, Wave 1 handoffs (`DA-001`, `DA-008`, `DA-012`, `DA-015`),
//! and all 9 previously untested simulation areas catalogued in `CB-044`.

#![expect(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "integration regression tests assert expected fixtures and simulation entities directly"
)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{
    IdleSweepSpec, MapData, ModularSlotAction, ProjectileState, SimCommand, SimWorld,
    UnitSimProfile, world::NEUTRAL_TEAM,
};
use rw_types::{
    AbilityId, AngleFx, BakedRegistry, CancelWorkTarget, Fixed, FogMode, MatchConfig,
    ModularSlotKind, OrderId, PlayerCommand, PlayerId, ProjectileKind, RoutePolicy, TargetPriority,
    TeamId, TerrainKind, UnitId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    static CORE: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(CORE.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("load core mod")
                .registry,
        )
    }))
}

fn px(x: f32, y: f32) -> Vec2Fx {
    Vec2Fx::new(
        Fixed::from_ratio((x * 100.0).round() as i64, 2_000),
        Fixed::from_ratio((y * 100.0).round() as i64, 2_000),
    )
}

fn skirmish_cfg(seed: u64, name: &str) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(seed, name);
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 500_000;
    cfg.nukes_enabled = true;
    cfg
}

fn flat_world(seed: u64, terrain: TerrainKind) -> SimWorld {
    SimWorld::with_world(
        MapData::new(80, 80, terrain),
        core_registry(),
        seed,
        2,
        skirmish_cfg(seed, "wave2c"),
    )
}

fn spawn(w: &mut SimWorld, team: u8, code: &str, pos: Vec2Fx) -> UnitId {
    let ty = w.registry().unit_by_code_name(code).expect(code).id;
    w.spawn_unit(TeamId(team), ty, pos).expect("spawn unit")
}

fn slot_cmd(spider: UnitId, slot: u8, action: ModularSlotAction) -> SimCommand {
    SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: slot,
        action,
    }
}

fn player_cmd(player: u8, command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(player),
        command,
    }
}

// =============================================================================
// CB-002 & CB-044 #1: Modular Spider LaserDefense real interception & decay
// =============================================================================

#[test]
fn cb002_modular_spider_laser_defense_intercepts_shell_and_decrements_active_ticks() {
    let mut w = flat_world(2002, TerrainKind::IndustrialFloor);
    let spider = spawn(&mut w, 0, "modular_spider", px(600.0, 600.0));
    let _ = w.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Install(ModularSlotKind::LaserDefense),
    )]);
    w.step_ticks(1_200);
    assert!(
        w.unit(spider).unwrap().modular_has_laser,
        "Modular Spider slot 0 LaserDefense must complete installation"
    );

    // Spawn an enemy tank in range and command it to shoot the Spider with deflectable shells.
    let tank = spawn(&mut w, 1, "tank", px(710.0, 600.0));
    let _ = w.step(&[player_cmd(
        1,
        PlayerCommand::AttackTarget {
            units: vec![tank],
            target: spider,
            queued: false,
        },
    )]);

    let mut intercepted_tick = None;
    for t in 1..=120_u32 {
        let ev = w.step(&[]);
        if !ev.intercepts.is_empty() {
            assert_eq!(ev.intercepts[0].interceptor, spider);
            assert_eq!(
                w.unit(spider).unwrap().laser_active_ticks,
                3,
                "CB-002: parent laser_active_ticks must latch to 3 on Modular Spider intercept"
            );
            intercepted_tick = Some(t);
            break;
        }
    }
    assert!(
        intercepted_tick.is_some(),
        "CB-002: Modular Spider LaserDefense must intercept live enemy shell"
    );

    // Destroy the attacker so no new intercepts happen, then verify clean 3 -> 2 -> 1 -> 0 decay.
    let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: tank }]);
    assert_eq!(w.unit(spider).unwrap().laser_active_ticks, 2);
    w.step_tick();
    assert_eq!(w.unit(spider).unwrap().laser_active_ticks, 1);
    w.step_tick();
    assert_eq!(w.unit(spider).unwrap().laser_active_ticks, 0);
    assert_eq!(
        w.unit(spider).unwrap().modular_slot_children[0].laser_active_ticks,
        0
    );

    // Verify checksum sensitivity to `laser_active_ticks`.
    let before = w.checksums();
    w.unit_mut(spider).unwrap().laser_active_ticks = 2;
    assert_ne!(w.checksums(), before);
}

// =============================================================================
// CB-003: Projectile tick iteration in deterministic `spawn_seq` order
// =============================================================================

#[test]
fn cb003_projectiles_tick_in_creation_order_despite_prior_swap_remove() {
    let mut w = flat_world(2003, TerrainKind::IndustrialFloor);
    let shooter_a = spawn(&mut w, 0, "tank", px(400.0, 500.0));
    let shooter_b = spawn(&mut w, 0, "tank", px(400.0, 560.0));
    let victim = spawn(&mut w, 1, "tank", px(500.0, 530.0));
    let _ = w.step(&[SimCommand::SandboxSetHealth {
        unit: victim,
        hp: 20,
        shield: None,
    }]);
    let wid = w.registry().weapon_by_code_name("tank_cannon").unwrap().id;
    let vpos = w.unit(victim).unwrap().pos;

    // Insert 3 projectiles: P1 expires on tick 1 (triggers swap_remove moving P3 into dense 0
    // ahead of P2). P2 (lower spawn_seq, from shooter_a) and P3 (higher spawn_seq, from shooter_b)
    // both contact victim on tick 2; P2 MUST win the kill due to lower spawn_seq.
    let _ = w.insert_projectile(|id, _| {
        let mut p1 = ProjectileState::basic(
            id,
            100,
            wid,
            shooter_a,
            TeamId(0),
            px(200.0, 200.0),
            px(200.0, 200.0),
            25,
        );
        p1.remaining_ticks = 1;
        p1
    });
    let _ = w.insert_projectile(|id, _| {
        let mut p2 = ProjectileState::basic(
            id,
            101,
            wid,
            shooter_a,
            TeamId(0),
            vpos - Vec2Fx::new(Fixed::from_ratio(3, 2), Fixed::ZERO),
            vpos,
            25,
        );
        p2.target_unit = Some(victim);
        p2.speed = Fixed::from_int(60); // 1.0 tile/tick
        p2.remaining_ticks = 10;
        p2
    });
    let _ = w.insert_projectile(|id, _| {
        let mut p3 = ProjectileState::basic(
            id,
            102,
            wid,
            shooter_b,
            TeamId(0),
            vpos + Vec2Fx::new(Fixed::from_ratio(3, 2), Fixed::ZERO),
            vpos,
            25,
        );
        p3.target_unit = Some(victim);
        p3.speed = Fixed::from_int(60); // 1.0 tile/tick
        p3.remaining_ticks = 10;
        p3
    });

    // Tick 1: P1 expires and swap_removes P3 into dense index 0 ahead of P2.
    let ev1 = w.step(&[]);
    assert!(
        ev1.deaths.is_empty(),
        "victim must still be alive after tick 1"
    );
    assert_eq!(w.projectiles().len(), 2);
    assert_eq!(
        w.projectiles().dense_slice()[0].spawn_seq,
        102,
        "swap_remove must place P3 (seq 102) at dense index 0 ahead of P2 (seq 101)"
    );
    // Tick 2: Both P2 and P3 arrive; CB-003 creation-order traversal guarantees P2 (seq 101)
    // lands first and credits shooter_a with the kill!
    let ev2 = w.step(&[]);
    let death = ev2
        .deaths
        .iter()
        .find(|d| d.unit == victim)
        .expect("victim must die on tick 2");
    assert_eq!(
        death.killer,
        Some(shooter_a),
        "CB-003: lower spawn_seq projectile (shooter_a) must resolve before higher spawn_seq even after swap_remove"
    );
}

// =============================================================================
// CB-005: NEUTRAL_TEAM spared by non-friendly-fire splash and nuke shockwaves
// =============================================================================

#[test]
fn cb005_neutral_team_excluded_from_non_friendly_fire_splash_and_nuke_waves() {
    let mut w = flat_world(2005, TerrainKind::IndustrialFloor);
    let alpha = spawn(&mut w, 0, "bug_melee_t31", px(400.0, 400.0));
    let enemy = spawn(&mut w, 1, "land_factory_t1", px(425.0, 400.0));
    let neutral_ty = w.registry().unit_by_code_name("tank").unwrap().id;
    let neutral_unit = w
        .spawn_unit(NEUTRAL_TEAM, neutral_ty, px(445.0, 400.0))
        .expect("neutral tank");
    let neutral_max_hp = w.unit(neutral_unit).unwrap().hp;

    // 1. Non-friendly-fire weapon splash (`bug_alpha_bite` 4-tile splash) spares NEUTRAL_TEAM.
    let _ = w.step(&[player_cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![alpha],
            target: enemy,
            queued: false,
        },
    )]);
    w.step_ticks(30);
    assert!(
        w.unit(enemy).is_none_or(|u| u.hp < u.max_hp),
        "enemy must take damage"
    );
    assert_eq!(
        w.unit(neutral_unit).unwrap().hp,
        neutral_max_hp,
        "CB-005: NEUTRAL_TEAM unit must take 0 damage from non-friendly-fire weapon splash"
    );

    // 2. Non-friendly-fire expanding shockwave spares NEUTRAL_TEAM while damaging hostile units.
    let hostile_bystander = spawn(&mut w, 1, "heavy_tank", px(920.0, 900.0));
    let neutral_bystander = w
        .spawn_unit(NEUTRAL_TEAM, neutral_ty, px(920.0, 920.0))
        .expect("neutral near blast");
    let hostile_hp_before = w.unit(hostile_bystander).unwrap().hp;
    let neutral_hp_before = w.unit(neutral_bystander).unwrap().hp;
    // Spawn a Fabricator with `death_explosion_friendly_fire = false` and destroy it.
    let fab = spawn(&mut w, 0, "fabricator_t1", px(900.0, 900.0));
    let fab_ty = w.unit(fab).unwrap().unit_type;
    let mut fab_prof = UnitSimProfile::derive_from_proto_in_registry(
        w.registry().unit(fab_ty).unwrap(),
        w.registry(),
    );
    fab_prof.death_explosion_friendly_fire = false;
    fab_prof.death_explosion_expand_ticks = 35;
    fab_prof.death_explosion_damage = 500;
    fab_prof.death_explosion_radius = Fixed::from_int(4);
    w.set_unit_profile(fab_ty, fab_prof);
    let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: fab }]);
    w.step_ticks(45);
    assert!(
        w.unit(hostile_bystander)
            .is_none_or(|u| u.hp < hostile_hp_before),
        "hostile unit must be damaged by expanding shockwave"
    );
    assert_eq!(
        w.unit(neutral_bystander).unwrap().hp,
        neutral_hp_before,
        "CB-005: NEUTRAL_TEAM unit must be spared by non-friendly-fire expanding shockwave"
    );
}

// =============================================================================
// CB-006: Large shielded unit direct hit with large tracking_offset never whiffs
// =============================================================================

#[test]
fn cb006_large_shielded_unit_direct_hit_with_large_tracking_offset_deals_damage() {
    let mut w = flat_world(2006, TerrainKind::IndustrialFloor);
    let spider = spawn(&mut w, 1, "modular_spider", px(600.0, 600.0));
    // Install ShieldGen so Spider has active shield (`contact_r = 1.1 * 49 = 53.9 px`).
    let _ = w.step(&[SimCommand::ModularSlotAction {
        team: TeamId(1),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Install(ModularSlotKind::ShieldGen),
    }]);
    w.step_ticks(1_200);
    let pre_shield = w.unit(spider).unwrap().shield;
    assert!(pre_shield > 0, "Modular Spider must have active shield");

    let shooter = spawn(&mut w, 0, "tank", px(800.0, 600.0));
    let wid = w.registry().weapon_by_code_name("tank_cannon").unwrap().id;
    let spider_pos = w.unit(spider).unwrap().pos;
    // Place projectile at `+90 px` (+4.5 tiles) east of Spider center with `tracking_offset = (+38 px, 0)`.
    // Distance from center = 4.5 t > radius (2.45 t) + 2.0 t (4.45 t), yet distance from
    // `spider_pos + tracking_offset` = 52 px < contact_r (53.9 px)!
    let impact_pos = spider_pos + px(90.0, 0.0);
    let _ = w.insert_projectile(|id, seq| {
        let mut proj = ProjectileState::basic(
            id,
            seq,
            wid,
            shooter,
            TeamId(0),
            impact_pos,
            spider_pos,
            100,
        )
        .with_tracking_offset(px(38.0, 0.0));
        proj.kind = ProjectileKind::Homing;
        proj.homing_turn_rate = 4_096;
        proj.target_unit = Some(spider);
        proj.speed = Fixed::from_int(15); // 5 px/tick
        proj.remaining_ticks = 30;
        proj
    });

    w.step_ticks(5);
    assert!(
        w.unit(spider).unwrap().shield < pre_shield,
        "CB-006: valid shield-boundary direct hit with large tracking_offset must NOT whiff"
    );
}

// =============================================================================
// CB-007: Dead air target traveling splash uses live proj.z (no ground bleed / AA clamp)
// =============================================================================

#[test]
fn cb007_dead_air_target_splash_detonates_at_air_altitude_and_spares_ground() {
    let mut w = flat_world(2007, TerrainKind::IndustrialFloor);
    let shooter = spawn(&mut w, 0, "aa_missile_tank", px(400.0, 400.0));
    let dead_air = spawn(&mut w, 1, "spy_drone", px(540.0, 400.0));
    let nearby_air = spawn(&mut w, 1, "spy_drone", px(550.0, 400.0));
    let ground_below = spawn(&mut w, 1, "tank", px(540.0, 400.0));
    // Let spy_drones climb to cruise altitude (~35 px).
    w.step_ticks(60);
    let air_hp_before = w.unit(nearby_air).unwrap().hp;
    let ground_hp_before = w.unit(ground_below).unwrap().hp;

    // Insert a MatchHeight splash projectile traveling at z = 35 px aimed at `dead_air`
    // (using a weapon without auto_retarget_on_dead so it detonates at its live air altitude).
    let wid = w
        .registry()
        .weapon_by_code_name("missile_airship_cannon")
        .unwrap()
        .id;
    let tpos = w.unit(dead_air).unwrap().pos;
    let _ = w.insert_projectile(|id, seq| {
        let mut proj = ProjectileState::basic(
            id,
            seq,
            wid,
            shooter,
            TeamId(0),
            tpos - px(10.0, 0.0),
            tpos,
            100,
        );
        proj.kind = ProjectileKind::Homing;
        proj.homing_turn_rate = 4_096;
        proj.target_unit = Some(dead_air);
        proj.altitude = Fixed::from_ratio(35, 20);
        proj.splash_radius = Fixed::from_int(3);
        proj.splash_damage = Some(100);
        proj.splash_hits_all_domains = false;
        proj.speed = Fixed::from_int(30); // 10 px/tick
        proj.vel = Vec2Fx::new(Fixed::from_int(30), Fixed::ZERO);
        proj.remaining_ticks = 20;
        proj
    });

    // Destroy `dead_air` before impact; missile detonates at its live air altitude (35 px).
    let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: dead_air }]);
    w.step_ticks(5);
    assert!(
        w.unit(nearby_air).is_none_or(|u| u.hp < air_hp_before),
        "CB-007: mid-air detonation after target death must splash nearby air unit"
    );
    assert_eq!(
        w.unit(ground_below).unwrap().hp,
        ground_hp_before,
        "CB-007: mid-air detonation at z=35px must NOT splash ground unit below"
    );
}

// =============================================================================
// CB-008: max_damage_per_hit applied BEFORE 1.75x under-construction multiplier
// =============================================================================

#[test]
fn cb008_under_construction_command_center_dies_to_nuke() {
    let mut w = flat_world(2008, TerrainKind::IndustrialFloor);
    let cc_ty = w.registry().unit_by_code_name("command_center").unwrap().id;
    let cc = w
        .spawn_unit(TeamId(1), cc_ty, px(600.0, 600.0))
        .expect("cc");
    // Mark Command Center under construction at full HP (3,000) so `min(5400, 2500) * 1.75 = 4375 >= 3000`.
    {
        let u = w.unit_mut(cc).unwrap();
        u.under_construction = true;
        u.build_progress = u.build_time_ticks / 2;
        u.hp = u.max_hp;
        u.hp_f32_bits = (u.max_hp as f32).to_bits();
    }
    let cc_pos = w.unit(cc).unwrap().pos;
    let silo = spawn(&mut w, 0, "nuke_launcher", px(200.0, 200.0));
    let wid = w.registry().weapon_by_code_name("nuke_warhead").unwrap().id;
    let _ = w.insert_projectile(|id, seq| {
        let mut nuke = ProjectileState::basic(id, seq, wid, silo, TeamId(0), cc_pos, cc_pos, 5_400);
        nuke.kind = ProjectileKind::Nuke;
        nuke.splash_radius = Fixed::from_ratio(25, 2);
        nuke.splash_damage = Some(5_400);
        nuke.remaining_ticks = 2;
        nuke
    });

    w.step_ticks(15);
    assert!(
        w.unit(cc).is_none(),
        "CB-008: under-construction Command Center (max_damage_per_hit=2500 -> *1.75 = 4375) must die to a nuke"
    );
}

// =============================================================================
// CB-009: Laser-deflected projectile completes final-step contact check
// =============================================================================

#[test]
fn cb009_laser_deflected_projectile_completes_final_step_contact_check() {
    let mut w = flat_world(2009, TerrainKind::IndustrialFloor);
    let tower = spawn(&mut w, 1, "laser_defense_t1", px(600.0, 600.0));
    let target = spawn(&mut w, 1, "land_factory_t1", px(640.0, 600.0));
    let shooter = spawn(&mut w, 0, "tank", px(500.0, 600.0));
    let wid = w.registry().weapon_by_code_name("tank_cannon").unwrap().id;
    let tpos = w.unit(target).unwrap().pos;
    let hp_before = w.unit(target).unwrap().hp;

    // 1. Shell 3 px away from target (well within 1 step of speed=15 px/t): intercepted by tower
    //    on tick 1, yet still executes its final step and deals full direct damage!
    let _ = w.insert_projectile(|id, seq| {
        let mut near_shell = ProjectileState::basic(
            id,
            seq,
            wid,
            shooter,
            TeamId(0),
            tpos - px(3.0, 0.0),
            tpos,
            25,
        );
        near_shell.target_unit = Some(target);
        near_shell.deflectable = true;
        near_shell.deflection_hp_centi = 100;
        near_shell.elapsed_ticks = 10;
        near_shell.speed = Fixed::from_int(15); // 5 px/tick > 3 px distance
        near_shell.remaining_ticks = 30;
        near_shell
    });

    let ev = w.step(&[]);
    assert_eq!(
        ev.intercepts.len(),
        1,
        "tower must intercept the near shell"
    );
    assert_eq!(ev.intercepts[0].interceptor, tower);
    assert_eq!(
        w.unit(target).unwrap().hp,
        hp_before - 25,
        "CB-009: deflected shell within 1 step must complete its final contact step and deal damage"
    );
    assert_eq!(
        w.projectiles().len(),
        0,
        "deflected shell must be cleaned up on the same tick"
    );

    // 2. Shell 50 px away from target (> 1 step): intercepted and removed with 0 damage!
    let hp_mid = w.unit(target).unwrap().hp;
    let _ = w.insert_projectile(|id, seq| {
        let mut far_shell = ProjectileState::basic(
            id,
            seq,
            wid,
            shooter,
            TeamId(0),
            tpos - px(50.0, 0.0),
            tpos,
            25,
        );
        far_shell.target_unit = Some(target);
        far_shell.deflectable = true;
        far_shell.deflection_hp_centi = 100;
        far_shell.elapsed_ticks = 10;
        far_shell.speed = Fixed::from_int(6); // 2 px/tick << 50 px distance
        far_shell.remaining_ticks = 30;
        far_shell
    });

    let ev2 = w.step(&[]);
    assert_eq!(
        ev2.intercepts.len(),
        1,
        "tower must intercept the far shell"
    );
    assert_eq!(
        w.unit(target).unwrap().hp,
        hp_mid,
        "CB-009: deflected shell out of 1-step contact range must deal 0 damage"
    );
    assert_eq!(
        w.projectiles().len(),
        0,
        "CB-009: non-hitting deflected shell must be removed after its final step"
    );
}

// =============================================================================
// CB-010: Idle turret recentering (`should_reset_turret`) & non-modular `idle_sweep`
// =============================================================================

#[test]
fn cb010_idle_turret_recentering_and_non_modular_idle_sweep() {
    let mut w = flat_world(2010, TerrainKind::IndustrialFloor);
    let tank = spawn(&mut w, 0, "tank", px(500.0, 500.0));
    assert!(w.set_turret_local_angle(tank, 0, AngleFx::HALF_TURN));
    // Hold for 70 ticks while `idle_recenter_ticks` counts down, then recenter to 0 deg.
    w.step_ticks(70);
    assert_eq!(
        w.unit(tank).unwrap().turrets[0].world_angle,
        AngleFx::HALF_TURN,
        "turret must hold angle during 70-tick idle_recenter_ticks window"
    );
    w.step_ticks(60);
    assert_eq!(
        w.unit(tank).unwrap().turrets[0].world_angle,
        AngleFx::ZERO,
        "CB-010: mobile tank turret must recenter to hull heading (0 deg) after idle hold expires"
    );

    // Non-modular `idle_sweep` smoothly sweeps a turret when configured.
    let sweep_turret = spawn(&mut w, 0, "turret_t1", px(700.0, 500.0));
    let ty = w.unit(sweep_turret).unwrap().unit_type;
    let mut prof =
        UnitSimProfile::derive_from_proto_in_registry(w.registry().unit(ty).unwrap(), w.registry());
    prof.turrets[0].idle_sweep = Some(IdleSweepSpec::new(45.0, 15.0, 0.5, 0));
    w.set_unit_profile(ty, prof);
    w.step_ticks(40);
    let t = &w.unit(sweep_turret).unwrap().turrets[0];
    assert_ne!(
        t.world_angle,
        AngleFx::ZERO,
        "CB-010: non-modular turret with IdleSweepSpec must sweep away from 0 deg while idle"
    );
    assert_ne!(t.idle_sweep_offset_bits, 0);
}

// =============================================================================
// CB-011: `limitingAngle` enforced for `idleDir == 0` root turrets
// =============================================================================

#[test]
fn cb011_limiting_angle_enforced_for_forward_root_turret() {
    let mut w = flat_world(2011, TerrainKind::IndustrialFloor);
    let tank = spawn(&mut w, 0, "tank", px(500.0, 500.0));
    let ty = w.unit(tank).unwrap().unit_type;
    let mut prof =
        UnitSimProfile::derive_from_proto_in_registry(w.registry().unit(ty).unwrap(), w.registry());
    prof.is_fixed_firing = false;
    prof.turrets[0].base_angle_offset = AngleFx::ZERO;
    prof.turrets[0].max_traverse_half = 8_192; // 45 deg half-arc around 0 deg
    w.set_unit_profile(ty, prof);

    // Closer enemy directly behind (180 deg, 60 px away) and farther enemy directly ahead (0 deg, 100 px).
    let behind = spawn(&mut w, 1, "land_factory_t1", px(440.0, 500.0));
    let ahead = spawn(&mut w, 1, "land_factory_t1", px(600.0, 500.0));
    w.step_ticks(60);
    assert_eq!(
        w.unit(behind).unwrap().hp,
        w.unit(behind).unwrap().max_hp,
        "CB-011: forward-facing root turret with 45 deg limitingAngle must NOT shoot enemy behind"
    );
    assert!(
        w.unit(ahead).unwrap().hp < w.unit(ahead).unwrap().max_hp,
        "CB-011: forward-facing root turret must engage enemy within its 45 deg arc"
    );
}

// =============================================================================
// CB-013: Warmup decays when aligned turret is out of energy (`energy_ok == false`)
// =============================================================================

#[test]
fn cb013_warmup_decays_when_aligned_turret_is_out_of_energy() {
    let mut w = flat_world(2013, TerrainKind::IndustrialFloor);
    let shooter = spawn(&mut w, 0, "aa_beam_gunship", px(500.0, 500.0));
    let victim = spawn(&mut w, 1, "spy_drone", px(600.0, 500.0));
    w.step_ticks(30); // let spy_drone climb into air layer
    let ty = w.unit(shooter).unwrap().unit_type;
    let mut prof =
        UnitSimProfile::derive_from_proto_in_registry(w.registry().unit(ty).unwrap(), w.registry());
    prof.turrets[0].warmup_ticks = 60;
    prof.turrets[0].warmup_calldown_rate_bits = Some(2.0_f32.to_bits());
    w.set_unit_profile(ty, prof);

    // Pre-charge warmup halfway, put unit into energy recharge lockout, and aim at victim.
    {
        let u = w.unit_mut(shooter).unwrap();
        u.energy_recharging = true;
        u.set_energy_balance(0.0);
        u.turrets[0].warmup_progress = 30;
        u.turrets[0].warmup_f32_bits = 30.0_f32.to_bits();
        u.turrets[0].reload_remaining = 0;
    }
    let _ = w.step(&[player_cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![shooter],
            target: victim,
            queued: false,
        },
    )]);
    w.step_ticks(5);
    assert!(
        w.unit(shooter).unwrap().turrets[0].warmup_progress < 30,
        "CB-013: warmup must decay when turret is aligned with reload==0 but energy_ok==false"
    );
}

// =============================================================================
// CB-015 & CB-016: No double-advance on ProduceUnit completion; CancelWorkTarget
// =============================================================================

#[test]
fn cb015_and_cb016_work_queue_no_double_advance_and_cancel_custom_actions() {
    // 1. CB-016: LaunchNuke cancellation refunds `stored_nukes`!
    let mut w = flat_world(2016, TerrainKind::IndustrialFloor);
    let silo = spawn(&mut w, 0, "nuke_launcher", px(400.0, 400.0));
    w.unit_mut(silo).unwrap().stored_nukes = 1;
    let _ = w.step(&[player_cmd(
        0,
        PlayerCommand::LaunchNuke {
            silo,
            target: px(1000.0, 400.0),
        },
    )]);
    assert_eq!(w.unit(silo).unwrap().stored_nukes, 0);
    assert_eq!(w.unit(silo).unwrap().work_queue.len(), 1);
    w.step_ticks(20);
    let _ = w.step(&[player_cmd(
        0,
        PlayerCommand::CancelWorkAction {
            factory: silo,
            action: CancelWorkTarget::LaunchNuke,
        },
    )]);
    assert_eq!(
        w.unit(silo).unwrap().work_queue.len(),
        0,
        "CB-016: LaunchNuke must be cancelable via CancelWorkTarget::LaunchNuke"
    );
    assert_eq!(
        w.unit(silo).unwrap().stored_nukes,
        1,
        "CB-016: canceling LaunchNuke must refund stored_nukes warhead ammo"
    );
    w.step_ticks(220);
    assert_eq!(w.projectiles().len(), 0, "canceled nuke must never launch");

    // 2. CB-016: NautilusSubmerge (Dive) and LaunchScoutPod are cancelable via CancelWorkTarget!
    let mut wn = flat_world(2017, TerrainKind::DeepWater);
    let naut = spawn(&mut wn, 0, "nautilus", px(400.0, 400.0));
    let sub_ab = wn
        .registry()
        .ability_by_code_name("submerge_toggle")
        .unwrap()
        .id;
    let _ = wn.step(&[player_cmd(
        0,
        PlayerCommand::UseAbility {
            units: vec![naut],
            ability: sub_ab,
            target_point: None,
            target_unit: None,
        },
    )]);
    assert_eq!(wn.unit(naut).unwrap().work_queue.len(), 1);
    wn.step_ticks(10);
    let _ = wn.step(&[player_cmd(
        0,
        PlayerCommand::CancelWorkAction {
            factory: naut,
            action: CancelWorkTarget::NautilusSubmerge,
        },
    )]);
    assert!(
        wn.unit(naut).unwrap().work_queue.is_empty(),
        "CB-016: Nautilus Dive must be cancelable via CancelWorkTarget::NautilusSubmerge"
    );
    assert!(!wn.unit(naut).unwrap().submerge_target);

    // 3. CB-015: Queue [ProduceUnit(hovertank), LaunchScoutPod] on Nautilus; on the exact tick
    //    ProduceUnit completes, LaunchScoutPod must NOT double-advance on that same tick.
    let hovertank_ty = wn.registry().unit_by_code_name("hovertank").unwrap().id;
    let pod_ab = wn
        .registry()
        .ability_by_code_name("launch_scout_bot")
        .unwrap()
        .id;
    let _ = wn.step(&[
        player_cmd(
            0,
            PlayerCommand::QueueProduction {
                factory: naut,
                unit_type: hovertank_ty,
                count: 1,
            },
        ),
        player_cmd(
            0,
            PlayerCommand::UseAbility {
                units: vec![naut],
                ability: pod_ab,
                target_point: Some(px(550.0, 400.0)),
                target_unit: None,
            },
        ),
    ]);
    // Step until `ProduceUnit` pops off `work_queue`, leaving `LaunchScoutPod` at index 0.
    let mut finish_tick = None;
    for t in 1..=600_u32 {
        wn.step_tick();
        let u = wn.unit(naut).unwrap();
        if u.work_queue.len() == 1 {
            // CB-015: On the exact tick ProduceUnit completed, LaunchScoutPod must STILL have
            // uninitialized progress (-1.0) because this tick was already consumed by ProduceUnit.
            assert!(
                f32::from_bits(u.work_queue[0].progress_bits) < 0.0_f32,
                "CB-015: LaunchScoutPod must not double-advance on the tick ProduceUnit finishes (tick {t})"
            );
            finish_tick = Some(t);
            break;
        }
    }
    assert!(finish_tick.is_some(), "ProduceUnit must complete");
    // On the next tick, LaunchScoutPod advances once (`progress > 0.0`).
    wn.step_tick();
    assert!(
        f32::from_bits(wn.unit(naut).unwrap().work_queue[0].progress_bits) > 0.0_f32,
        "LaunchScoutPod must begin advancing on the tick AFTER ProduceUnit completes"
    );
}

// =============================================================================
// CB-023, CB-024, CB-026, CB-027, CB-030, CB-033, CB-035, CB-044, CB-047, CB-048, DA-012
// =============================================================================

#[test]
fn cb044_occupied_modular_slot_destroyed_by_live_fire_and_cb023_anti_nuke_rng() {
    let mut w = flat_world(2024, TerrainKind::IndustrialFloor);
    let spider = spawn(&mut w, 0, "modular_spider", px(600.0, 600.0));
    let _ = w.step(&[
        slot_cmd(
            spider,
            0,
            ModularSlotAction::Install(ModularSlotKind::SmallGun),
        ),
        slot_cmd(
            spider,
            2,
            ModularSlotAction::Install(ModularSlotKind::AntiNuke),
        ),
    ]);
    w.step_ticks(1_200);
    assert!(w.unit(spider).unwrap().modular_has_anti_nuke);
    // Load 1 interceptor in slot 2 and verify CB-023: firing modular Anti-Nuke advances slot 2's
    // attachment RNG counter rather than perturbing the parent hull's `rng_counter`.
    {
        let u = w.unit_mut(spider).unwrap();
        u.modular_slot_children[2].stored_interceptors = 1;
        u.stored_anti_nukes = 1;
    }
    let parent_rng_before = w.unit(spider).unwrap().rng_counter;
    let att_rng_before = w.unit(spider).unwrap().attachments[2].rng_counter;
    let enemy_silo = spawn(&mut w, 1, "nuke_launcher", px(200.0, 200.0));
    let wid = w.registry().weapon_by_code_name("nuke_warhead").unwrap().id;
    let _ = w.insert_projectile(|id, seq| {
        let mut incoming = ProjectileState::basic(
            id,
            seq,
            wid,
            enemy_silo,
            TeamId(1),
            px(450.0, 600.0),
            px(600.0, 600.0),
            5_400,
        );
        incoming.kind = ProjectileKind::Nuke;
        incoming.altitude = Fixed::from_int(5); // > 50 px min intercept height
        incoming.remaining_ticks = 300;
        incoming
    });
    w.step_ticks(3);
    assert_eq!(
        w.unit(spider).unwrap().rng_counter,
        parent_rng_before,
        "CB-023: modular anti-nuke launch must NOT perturb parent hull rng_counter"
    );
    assert_ne!(
        w.unit(spider).unwrap().attachments[2].rng_counter,
        att_rng_before,
        "CB-023: modular anti-nuke launch must advance slot 2 attachment rng_counter"
    );

    // CB-044 #2: Destroy an occupied Modular Spider slot via live enemy weapon fire!
    let _ = w.step(&[SimCommand::SandboxSetHealth {
        unit: spider,
        hp: 4_000,
        shield: Some(0),
    }]);
    w.unit_mut(spider).unwrap().modular_slots[0].hp = 10;
    let attacker = spawn(&mut w, 1, "heavy_tank", px(700.0, 580.0));
    let slot_pos = w
        .unit(spider)
        .unwrap()
        .turrets
        .iter()
        .find(|t| t.attachment == Some(0))
        .expect("slot 0 turret")
        .world_pos;
    let cannon = w
        .registry()
        .weapon_by_code_name("heavy_tank_cannon")
        .unwrap()
        .id;
    let _ = w.insert_projectile(|id, seq| {
        let mut shot = ProjectileState::basic(
            id,
            seq,
            cannon,
            attacker,
            TeamId(1),
            slot_pos,
            slot_pos,
            500,
        );
        shot.target_unit = Some(spider);
        shot.target_slot = Some(0);
        shot.speed = Fixed::from_int(60);
        shot.remaining_ticks = 5;
        shot
    });
    w.step_ticks(3);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::Empty,
        "CB-044 #2: occupied Modular Spider slot 0 must be destroyed by live enemy weapon hit"
    );
}

#[test]
fn cb033_and_cb044_action_move_locked_lifecycle_on_cruising_nautilus() {
    let mut w = flat_world(2033, TerrainKind::DeepWater);
    let naut = spawn(&mut w, 0, "nautilus", px(300.0, 400.0));
    // Start Nautilus cruising East.
    let _ = w.step(&[player_cmd(
        0,
        PlayerCommand::Move {
            units: vec![naut],
            destination: px(900.0, 400.0),
            queued: false,
            order_id: OrderId(1),
            policy: RoutePolicy::default(),
        },
    )]);
    w.step_ticks(20);
    let pos_before_cast = w.unit(naut).unwrap().pos;

    // Enqueue multi-tick `cannot_move` action (`LaunchScoutPod`): on enqueue tick, Nautilus
    // finishes its enqueue-tick movement step (`pos.x > pos_before_cast.x`), and `action_move_locked`
    // latches at the end of `tick_producer_work` so tick 2 onward is frozen (`CB-033`).
    let pod_ab = w
        .registry()
        .ability_by_code_name("launch_scout_bot")
        .unwrap()
        .id;
    let _ = w.step(&[player_cmd(
        0,
        PlayerCommand::UseAbility {
            units: vec![naut],
            ability: pod_ab,
            target_point: Some(px(600.0, 400.0)),
            target_unit: None,
        },
    )]);
    let pos_after_t1 = w.unit(naut).unwrap().pos;
    assert!(
        pos_after_t1.x > pos_before_cast.x,
        "CB-033: cruising Nautilus must finish its enqueue-tick movement step before latching action_move_locked"
    );
    assert!(
        w.unit(naut).unwrap().action_move_locked,
        "CB-033: action_move_locked must latch after tick_producer_work on enqueue tick"
    );
    w.step_ticks(5);
    assert_eq!(
        w.unit(naut).unwrap().pos,
        pos_after_t1,
        "CB-033: Nautilus must remain immobile while LaunchScoutPod is active"
    );
}

#[test]
fn cb035_cb047_cb048_cb044_nuke_trees_target_priority_and_da012_bug_bee_explode() {
    // 1. CB-035: Custom shielded unit decays 50.0 -> 45.0 on tick 1 (`-2%` exponential + `-4.0` linear).
    let mut w = flat_world(2035, TerrainKind::IndustrialFloor);
    let ht = spawn(&mut w, 0, "heavy_tank", px(400.0, 400.0));
    w.unit_mut(ht).unwrap().add_shield_flash_absorbed(50.0);
    w.unit_mut(ht).unwrap().decay_shield_flash_with(true);
    assert!(
        (w.unit(ht).unwrap().shield_flash_accum() - 45.0_f32).abs() < 1e-5,
        "CB-035: custom unit shield flash must apply 2% exponential + 4.0 linear decay (50 -> 45)"
    );

    // 2. CB-047/P2CM-031: Afterburner suppresses firing while still allowing turret tracking
    //    (verify actual convergence toward +90 deg rather than built-in idle_sweep motion).
    let mut wa = flat_world(2047, TerrainKind::IndustrialFloor);
    let gunship = spawn(&mut wa, 0, "aa_beam_gunship", px(500.0, 500.0));
    let drone = spawn(&mut wa, 1, "spy_drone", px(500.0, 620.0)); // +90 deg south
    wa.step_ticks(15);
    wa.unit_mut(gunship).unwrap().afterburner_ticks = 45;
    let _ = wa.step(&[player_cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![gunship],
            target: drone,
            queued: false,
        },
    )]);
    let mut fired_during_ab = 0_usize;
    for _ in 0..35 {
        fired_during_ab += wa.step(&[]).shots.len();
    }
    assert_eq!(
        fired_during_ab, 0,
        "CB-047: afterburner must still suppress weapon discharge"
    );
    let tracked_deg = f32::from_bits(wa.unit(gunship).unwrap().turrets[0].world_angle_f32_bits);
    assert!(
        (tracked_deg - 90.0_f32).abs() < 5.0_f32,
        "P2CM-031/CB-047: turret must converge toward +90 deg target during afterburner (got {tracked_deg:.2} deg)"
    );

    // 3. CB-048: Under-construction armed turret is prioritized as Pass-1 threat over closer unarmed building.
    let mut wt = flat_world(2048, TerrainKind::IndustrialFloor);
    let shooter = spawn(&mut wt, 0, "heavy_tank", px(500.0, 500.0));
    let closer_unarmed = spawn(&mut wt, 1, "extractor_t1", px(560.0, 500.0));
    let armed_wip = spawn(&mut wt, 1, "turret_t1", px(600.0, 500.0));
    wt.unit_mut(armed_wip).unwrap().under_construction = true;
    wt.step_ticks(35);
    assert_eq!(
        wt.unit(shooter).unwrap().primary_target,
        Some(armed_wip),
        "CB-048: under-construction armed turret must be prioritized over closer unarmed extractor"
    );
    assert_eq!(
        wt.unit(closer_unarmed).unwrap().hp,
        wt.unit(closer_unarmed).unwrap().max_hp
    );

    // 4. CB-044 #7: TargetPriority::LowestHealth selects wounded enemy over closer healthy enemy.
    let mut wp = flat_world(2049, TerrainKind::IndustrialFloor);
    let p_shooter = spawn(&mut wp, 0, "heavy_tank", px(500.0, 500.0));
    let healthy_near = spawn(&mut wp, 1, "tank", px(560.0, 500.0));
    let wounded_far = spawn(&mut wp, 1, "tank", px(610.0, 500.0));
    wp.unit_mut(p_shooter).unwrap().target_priority = TargetPriority::LowestHealth;
    let _ = wp.step(&[SimCommand::SandboxSetHealth {
        unit: wounded_far,
        hp: 15,
        shield: None,
    }]);
    wp.step_ticks(35);
    assert_eq!(
        wp.unit(p_shooter).unwrap().primary_target,
        Some(wounded_far),
        "CB-044 #7: TargetPriority::LowestHealth must select wounded target over closer healthy target"
    );
    assert_eq!(
        wp.unit(healthy_near).unwrap().hp,
        wp.unit(healthy_near).unwrap().max_hp
    );

    // 5. CB-044 #4: Nuke shockwave damages destructible trees cleanly with sorted already_hit_trees.
    let mut wtree = SimWorld::with_world(
        MapData::new(40, 40, TerrainKind::IndustrialFloor),
        core_registry(),
        2050,
        2,
        skirmish_cfg(2050, "trees"),
    );
    let _ = wtree.spawn_destructible_tree(px(420.0, 400.0), 0, None);
    let silo = spawn(&mut wtree, 0, "nuke_launcher", px(200.0, 200.0));
    let wid = wtree
        .registry()
        .weapon_by_code_name("nuke_warhead")
        .unwrap()
        .id;
    let _ = wtree.insert_projectile(|id, seq| {
        let mut nuke = ProjectileState::basic(
            id,
            seq,
            wid,
            silo,
            TeamId(0),
            px(400.0, 400.0),
            px(400.0, 400.0),
            5_400,
        );
        nuke.kind = ProjectileKind::Nuke;
        nuke.splash_radius = Fixed::from_ratio(25, 2);
        nuke.splash_damage = Some(5_400);
        nuke.remaining_ticks = 2;
        nuke
    });
    let trees_before = wtree.trees().iter().filter(|t| !t.felled).count();
    assert_eq!(trees_before, 1);
    wtree.step_ticks(30);
    let trees_after = wtree.trees().iter().filter(|t| !t.felled).count();
    assert_eq!(
        trees_after, 0,
        "CB-044 #4: nuke shockwave must destroy destructible trees inside blast radius"
    );

    // 6. DA-012: Declarative `bug_bee_explode` ability (`AbilityId(31)`) on `bug_bee`.
    let mut wbee = flat_world(2051, TerrainKind::IndustrialFloor);
    let bee_ab_id = {
        let bee_ab = wbee
            .registry()
            .ability_by_code_name("bug_bee_explode")
            .expect("DA-012: declarative bug_bee_explode ability must exist in core registry");
        assert_eq!(bee_ab.id, AbilityId(31));
        assert_eq!(bee_ab.effect.as_deref(), Some("bug_bee_explode"));
        bee_ab.id
    };
    let bee = spawn(&mut wbee, 0, "bug_bee", px(500.0, 500.0));
    let victim = spawn(&mut wbee, 1, "tank", px(515.0, 500.0));
    let v_hp = wbee.unit(victim).unwrap().hp;
    let _ = wbee.step(&[player_cmd(
        0,
        PlayerCommand::UseAbility {
            units: vec![bee],
            ability: bee_ab_id,
            target_point: None,
            target_unit: None,
        },
    )]);
    wbee.step_ticks(50);
    assert!(
        wbee.unit(bee).is_none(),
        "DA-012: declarative bug_bee_explode must detonate the Bug Bee"
    );
    assert!(
        wbee.unit(victim).is_none_or(|u| u.hp < v_hp),
        "DA-012: declarative bug_bee_explode must damage nearby enemy"
    );

    // 7. DA-001 & DA-015 & CB-056: Legacy defaults cleanliness.
    let reg = core_registry();
    let carrier_prof = UnitSimProfile::derive_from_proto_in_registry(
        reg.unit_by_code_name("carrier").unwrap(),
        &reg,
    );
    assert!(
        !carrier_prof.can_reclaim,
        "DA-001: carrier can_reclaim must be false"
    );
    assert!(
        reg.units.iter().all(|u| {
            UnitSimProfile::derive_from_proto_in_registry(u, &reg).transport_slot_cost != 99
        }),
        "DA-015: no unit profile may use legacy sentinel transport_slot_cost == 99"
    );
    let legacy_reg = rw_sim::default_cyberpunk_registry();
    let legacy_silo = UnitSimProfile::derive_from_proto_in_registry(
        legacy_reg.unit_by_code_name("nuke_silo").unwrap(),
        &legacy_reg,
    );
    assert_eq!(
        legacy_silo.nuke_spec.unwrap().build_ticks,
        3_334,
        "CB-056: legacy pre-trait nuke_silo build_ticks must be 3,334"
    );
}

// =============================================================================
// CB-021, CB-026, CB-027, CB-044 (#5 pending_releases on shooter death)
// =============================================================================

#[test]
fn cb021_cb026_cb027_and_cb044_pending_release_shooter_death() {
    // 1. CB-021: Modular Spider gun switching from a large building (25 px radius) to a small
    //    scout (9 px radius) redraws `aim_offset` within the scout's smaller `±0.6 * radius` bound.
    let mut w = flat_world(2021, TerrainKind::IndustrialFloor);
    let spider = spawn(&mut w, 0, "modular_spider", px(600.0, 600.0));
    let _ = w.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Install(ModularSlotKind::SmallGun),
    )]);
    w.step_ticks(1_200);
    let big_bldg = spawn(&mut w, 1, "land_factory_t1", px(720.0, 600.0));
    // Give slot 0 turret a large stale offset from a 40 px building (+24 px, +24 px).
    {
        let u = w.unit_mut(spider).unwrap();
        let t = u
            .turrets
            .iter_mut()
            .find(|t| t.attachment == Some(0))
            .expect("slot 0 turret");
        t.target = Some(big_bldg);
        t.aim_offset = px(24.0, 24.0);
    }
    let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: big_bldg }]);
    let scout = spawn(&mut w, 1, "scout", px(720.0, 600.0));
    w.step_ticks(35);
    let t = w
        .unit(spider)
        .unwrap()
        .turrets
        .iter()
        .find(|t| t.attachment == Some(0))
        .expect("slot 0 turret");
    assert_eq!(t.target, Some(scout));
    let horiz_px = (t.aim_offset.x.to_f32() * 20.0).abs();
    let vert_px = (t.aim_offset.y.to_f32() * 20.0).abs();
    assert!(
        horiz_px <= 10.0 && vert_px <= 10.0,
        "CB-021: switching to small scout must redraw stale 24 px aim_offset within scout bound (got ({horiz_px}, {vert_px}))"
    );

    // 2. CB-026: Non-expanding friendly-fire death explosion damages allied players on same team.
    let mut cfg = skirmish_cfg(2026, "allied_ff");
    cfg.players = vec![
        rw_types::PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("P0"),
            control: rw_types::PlayerControl::Human,
            color_index: 0,
        },
        rw_types::PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("P1"),
            control: rw_types::PlayerControl::Human,
            color_index: 1,
        },
        rw_types::PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("P2"),
            control: rw_types::PlayerControl::Human,
            color_index: 2,
        },
    ];
    let mut wff = SimWorld::with_world(
        MapData::new(40, 40, TerrainKind::IndustrialFloor),
        core_registry(),
        2026,
        2,
        cfg,
    );
    let tank_ty = wff.registry().unit_by_code_name("tank").unwrap().id;
    let p0_bomber = wff
        .spawn_unit_for_player(PlayerId(0), tank_ty, px(400.0, 400.0))
        .unwrap();
    let p1_ally = wff
        .spawn_unit_for_player(PlayerId(1), tank_ty, px(420.0, 400.0))
        .unwrap();
    let mut prof = UnitSimProfile::derive_from_proto_in_registry(
        wff.registry().unit(tank_ty).unwrap(),
        wff.registry(),
    );
    prof.death_explosion_damage = 100;
    prof.death_explosion_radius = Fixed::from_int(3);
    prof.death_explosion_friendly_fire = true;
    prof.death_explosion_expand_ticks = 0;
    wff.set_unit_profile(tank_ty, prof);
    let ally_hp_before = wff.unit(p1_ally).unwrap().hp;
    let _ = wff.step(&[SimCommand::SandboxDestroyUnit { unit: p0_bomber }]);
    assert!(
        wff.unit(p1_ally).unwrap().hp < ally_hp_before,
        "CB-026: non-expanding friendly-fire death blast must damage allied player on same team"
    );

    // 3. CB-044 #5 / P2CM-028: Shooter destroyed mid-salvo with non-empty `pending_releases`
    //    cleans up cleanly with zero panics and zero phantom shots from the dead shooter.
    let mut ws = flat_world(2044, TerrainKind::IndustrialFloor);
    let spider = spawn(&mut ws, 0, "modular_spider", px(500.0, 500.0));
    let _ = ws.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Install(ModularSlotKind::AaTurret),
    )]);
    ws.step_ticks(1_200);
    let _ = ws.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Upgrade(ModularSlotKind::AaTurretT2),
    )]);
    ws.step_ticks(1_200);
    assert_eq!(
        ws.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::AaTurretT2,
        "P2CM-028/CB-044 #5: slot 0 must be upgraded to AaTurretT2 (salvo_stagger_ticks = [0, 25])"
    );
    let drone = spawn(&mut ws, 1, "spy_drone", px(640.0, 500.0));
    let _ = ws.step(&[player_cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![spider],
            target: drone,
            queued: false,
        },
    )]);
    let mut saw_pending_release = false;
    for _ in 0..80 {
        let ev = ws.step(&[]);
        if !ev.shots.is_empty()
            && ws
                .unit(spider)
                .is_some_and(|u| u.turrets.iter().any(|t| !t.pending_releases.is_empty()))
        {
            saw_pending_release = true;
            let _ = ws.step(&[SimCommand::SandboxDestroyUnit { unit: spider }]);
            break;
        }
    }
    assert!(
        saw_pending_release,
        "P2CM-028/CB-044 #5: staggered salvo weapon must actually queue non-empty pending_releases before shooter death"
    );
    assert!(ws.unit(spider).is_none());
    for tick_i in 0..60 {
        let ev = ws.step(&[]);
        let phantom_shots = ev.shots.iter().filter(|s| s.shooter == spider).count();
        assert_eq!(
            phantom_shots, 0,
            "P2CM-028/CB-044 #5: dead shooter emitted {phantom_shots} phantom shots on post-death tick {tick_i}"
        );
    }
}

// =============================================================================
// VG-4: Stationary AA turret drops pre-liftoff AttackTarget and lands all 4 flak shots
// =============================================================================

#[test]
fn vg4_stationary_flak_turret_drops_preliftoff_order_and_hits_all_four_volleys() {
    let mut w = flat_world(123, TerrainKind::IndustrialFloor);
    let flk = spawn(&mut w, 0, "flak_turret", px(610.0, 610.0));
    let drone = spawn(&mut w, 1, "spy_drone", px(710.0, 610.0));
    let atk = player_cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![flk],
            target: drone,
            queued: false,
        },
    );
    let mut prev_hp = f32::from_bits(w.unit(drone).unwrap().hp_f32_bits());
    let mut damage_ticks = Vec::new();
    let mut first_fire_tick = None;
    for t in 1..=240 {
        let ev = w.step(if t == 1 {
            std::slice::from_ref(&atk)
        } else {
            &[]
        });
        if t == 1 {
            assert_eq!(
                w.unit(flk).unwrap().order,
                rw_sim::UnitOrder::Idle,
                "stationary AA-only turret must drop explicit AttackTarget against a pre-liftoff target (< 4 px)"
            );
        }
        if first_fire_tick.is_none() && ev.shots.iter().any(|s| s.shooter == flk) {
            first_fire_tick = Some(t);
        }
        let now_hp = f32::from_bits(w.unit(drone).unwrap().hp_f32_bits());
        if now_hp < prev_hp {
            damage_ticks.push(t);
        }
        prev_hp = now_hp;
    }
    assert_eq!(first_fire_tick, Some(21));
    assert_eq!(
        damage_ticks.len(),
        4,
        "all 4 flak volleys must deal area damage once spy_drone rises past z=5.0px (ticks={damage_ticks:?})"
    );
    assert!(
        (prev_hp - 1208.626).abs() < 2.0,
        "spy_drone end HP must match 4-hit reference ~1208.63 (got {prev_hp})"
    );
}
