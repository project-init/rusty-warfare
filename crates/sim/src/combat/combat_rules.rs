use std::{path::Path, sync::Arc, sync::OnceLock};

use rw_modding::ModLoader;
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerId, Stance, TeamId, UnitId,
    Vec2Fx,
};

use crate::{FRACTIONAL_ACCUM_UNIT, MapData, SimCommand, SimWorld, TickEvents};

fn core() -> BakedRegistry {
    static DATA: OnceLock<BakedRegistry> = OnceLock::new();
    DATA.get_or_init(|| {
        ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .unwrap()
            .registry
    })
    .clone()
}

fn scene(data: BakedRegistry, seed: u64) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "combat_rules");
    cfg.set_fog_mode(FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(120, 90),
        Arc::new(data),
        seed,
        2,
        cfg,
    );
    for (team, x) in [(0, 5), (1, 110)] {
        let id = world
            .registry
            .unit_by_code_name("command_center")
            .unwrap()
            .id;
        world
            .spawn_unit(TeamId(team), id, Vec2Fx::from_ints(x, 5))
            .unwrap();
    }
    world
}

fn spawn(w: &mut SimWorld, team: u8, name: &str, dx: i64) -> UnitId {
    let ty = w.registry.unit_by_code_name(name).unwrap().id;
    let pos = Vec2Fx::new(
        Fixed::from_ratio(1530 + dx, 20),
        Fixed::from_ratio(1150, 20),
    );
    w.spawn_unit(TeamId(team), ty, pos).unwrap()
}

fn attack(shooter: UnitId, target: UnitId) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![shooter],
            target,
            queued: false,
        },
    }
}

fn hp(w: &SimWorld, target: UnitId) -> f32 {
    f32::from_bits(w.unit(target).unwrap().hp_f32_bits())
}

#[test]
fn aim_and_flight_do_not_depend_on_empty_attachment_capacity() {
    for capacity in [0, 1, 6] {
        let mut w = scene(core(), 199_603);
        let gun = spawn(&mut w, 0, "tank", 0);
        let ty = w.registry.unit_by_code_name("builder").unwrap().id;
        let mut profile = w.unit_profile(ty).clone();
        profile.max_module_slots = capacity;
        w.set_unit_profile(ty, profile);
        let target = spawn(&mut w, 1, "builder", 109);
        w.units.get_mut(gun).unwrap().stance = Stance::HoldFire;
        w.step_ticks(601);
        w.units.get_mut(gun).unwrap().stance = Stance::Aggressive;
        let first = w.step(&[attack(gun, target)]);
        let shot = first.shots.iter().find(|s| s.shooter == gun).unwrap();
        let offset = shot.target_pos - w.unit(target).unwrap().pos;
        assert_eq!(
            offset,
            Vec2Fx::new(Fixed::from_ratio(-5, 20), Fixed::from_ratio(-4, 20))
        );
        let hit = (2..=25).find(|_| w.step(&[]).damages.iter().any(|d| d.target == target));
        assert_eq!(hit, Some(17));
    }
}

#[test]
fn shield_contact_uses_fraction_above_damage_plus_ten() {
    let mut w = scene(core(), 220_249);
    let gun = spawn(&mut w, 0, "tank", 0);
    let target = spawn(&mut w, 1, "builder", 101);
    let victim = w.units.get_mut(target).unwrap();
    victim.max_shield = 50;
    victim.shield = 50;
    victim.radius = Fixed::from_ratio(11, 20);
    let ty = victim.unit_type;
    let mut p = w.unit_profile(ty).clone();
    p.shield_regen_per_sec = Fixed::from_ratio(17, 2);
    p.shield_regen_delay_ticks = 0;
    w.set_unit_profile(ty, p);
    w.units.get_mut(gun).unwrap().stance = Stance::HoldFire;
    w.step_ticks(61);
    w.units.get_mut(gun).unwrap().stance = Stance::Aggressive;
    let mut commands = vec![attack(gun, target)];
    let mut hits = vec![];
    for tick in 1..=100 {
        let events = w.step(&commands);
        commands.clear();
        if events.damages.iter().any(|d| d.target == target) {
            hits.push(tick);
        }
    }
    assert_eq!(hits, [15, 89]);
}

fn drain(rate: Fixed, fatal: bool, regen: i16) -> Vec<Fixed> {
    let mut w = scene(core(), 517);
    let target = spawn(&mut w, 1, "robot_crab", 100);
    let victim = w.units.get_mut(target).unwrap();
    victim.shield = 175;
    victim.max_shield = 200;
    let ty = victim.unit_type;
    let mut p = w.unit_profile(ty).clone();
    p.shield_regen_per_sec = Fixed::from_int(regen);
    p.energy_regen_per_sec = rate;
    p.energy_decay_kills_unit = fatal;
    w.set_unit_profile(ty, p);
    let mut balances = vec![];
    let mut events = TickEvents::new(w.tick);
    for _ in 0..2200 {
        w.tick_shields_and_self_repair();
        w.tick_unit_energy_recharge(&mut events);
        let energy = w.unit(target).map_or(Fixed::ZERO, |u| u.energy);
        balances.push(energy);
        if energy == Fixed::ZERO {
            assert_eq!(w.unit(target).is_none(), fatal);
            break;
        }
    }
    balances
}

#[test]
fn shield_regeneration_does_not_consume_energy() {
    let rate = Fixed::from_ratio(-3, 100);
    let plain = drain(rate, true, 0);
    for regen in [3, 9, 15, 18, 60] {
        let with_shield = drain(rate, true, regen);
        assert_eq!(with_shield.len(), 2000);
        assert_eq!(plain, with_shield);
    }
}

#[test]
fn fatal_policy_only_applies_at_depletion() {
    for (raw, ticks) in [
        (-1960, 2007),
        (-1966, 2000),
        (-1973, 1994),
        (-3932, 1001),
        (-7864, 501),
        (-31457, 125),
    ] {
        let rate = Fixed::from_raw(raw);
        let fatal = drain(rate, true, 0);
        let survives = drain(rate, false, 0);
        assert_eq!(fatal[42], survives[42]);
        assert_eq!(survives.len(), ticks);
        assert_eq!(fatal, survives);
    }
}

fn strike(
    w: &mut SimWorld,
    target: UnitId,
    damage: i32,
    building: u16,
    cost: u16,
    deflection: u16,
) {
    let mut events = TickEvents::new(w.tick);
    w.apply_damage_full(
        target,
        None,
        None,
        damage,
        0,
        building,
        cost,
        deflection,
        0,
        &mut events,
    );
}

#[test]
fn building_damage_preserves_half_points_through_lethal_hit() {
    for (max_hp, hits) in [(1200, 54), (1000, 45), (1800, 80), (3200, 143), (1500, 67)] {
        let mut w = scene(core(), 71);
        let target = spawn(&mut w, 1, "land_factory_t1", 100);
        let u = w.units.get_mut(target).unwrap();
        u.max_hp = max_hp;
        u.set_hp(max_hp);
        for _ in 1..hits {
            strike(&mut w, target, 45, 50, 100, 100);
        }
        assert!(hp(&w, target) > 0.0);
        strike(&mut w, target, 45, 50, 100, 100);
        assert!(w.unit(target).is_none(), "{max_hp} HP survived hit {hits}");
    }
}

#[test]
fn fractional_deflection_keeps_the_last_half_point() {
    let mut w = scene(core(), 948);
    let target = spawn(&mut w, 1, "shielded_hovertank", 100);
    for _ in 0..86 {
        strike(&mut w, target, 45, 100, 100, 10);
    }
    assert_eq!(hp(&w, target), 17.0);
    assert_eq!(w.unit(target).unwrap().shield, 1130);
    strike(&mut w, target, 45, 100, 100, 10);
    assert!(w.unit(target).is_none());
}

#[test]
fn construction_scales_after_building_and_armor() {
    for (raw, scale, loss) in [
        (25, 100, 43.75),
        (50, 100, 87.5),
        (45, 50, 39.375),
        (27, 100, 47.25),
        (28, 100, 49.0),
    ] {
        let mut w = scene(core(), 100);
        let target = spawn(&mut w, 1, "land_factory_t1", 100);
        w.units.get_mut(target).unwrap().under_construction = true;
        strike(&mut w, target, raw, scale, 100, 100);
        assert_eq!(hp(&w, target), 1200.0 - loss);
    }
}

#[test]
fn a_shield_break_spends_the_last_fraction_and_preserves_the_hull() {
    let mut w = scene(core(), 777);
    let target = spawn(&mut w, 1, "shielded_hovertank", 100);
    let u = w.units.get_mut(target).unwrap();
    u.shield = 0;
    u.shield_regen_accum = FRACTIONAL_ACCUM_UNIT * 75 / 128;
    u.set_hp(633);
    strike(&mut w, target, 25, 100, 100, 100);
    assert_eq!(hp(&w, target), 608.585_94);
    assert_eq!(w.unit(target).unwrap().shield_regen_accum, 0);
    strike(&mut w, target, 25, 100, 100, 100);
    assert_eq!(hp(&w, target), 583.585_94);
}

#[test]
fn zero_multipliers_preserve_balances_and_record_the_hit() {
    let mut w = scene(core(), 78);
    let building = spawn(&mut w, 1, "land_factory_t1", 100);
    strike(&mut w, building, 25, 0, 100, 100);
    assert_eq!(hp(&w, building), 1200.0);
    assert_eq!(w.unit(building).unwrap().last_damaged_tick, Some(0));
    for deflection in [0, 40, 100] {
        let target = spawn(&mut w, 1, "shielded_hovertank", 200);
        w.units.get_mut(target).unwrap().shield = 8;
        strike(&mut w, target, 25, 100, 0, deflection);
        assert_eq!(w.unit(target).unwrap().shield, 8);
        assert_eq!(
            hp(&w, target),
            3475.0 + 25.0 * f32::from(deflection) / 100.0
        );
    }
}

fn beam_scene(reload: u32, damage: i32, mounts: usize) -> (SimWorld, UnitId, UnitId) {
    let mut data = core();
    let weapon = data
        .weapons
        .iter_mut()
        .find(|w| w.code_name.ends_with(":shielded_hovertank_beam"))
        .unwrap();
    weapon.code_name = "test:emitter".into();
    weapon.reload_ticks = reload;
    weapon.damage = damage;
    let unit = data
        .units
        .iter_mut()
        .find(|u| u.code_name.ends_with(":shielded_hovertank"))
        .unwrap();
    unit.traits
        .turrets
        .resize(mounts, unit.traits.turrets[0].clone());
    unit.code_name = "test:emitter_hull".into();
    let mut w = scene(data, 951);
    let gun = spawn(&mut w, 0, "test:emitter_hull", 0);
    let target = spawn(&mut w, 1, "land_factory_t1", 100);
    (w, gun, target)
}

#[test]
fn beam_reload_and_lifetime_use_mount_timing() {
    for reload in [1, 6, 8, 117] {
        let (mut w, gun, target) = beam_scene(reload, 19, 1);
        w.step(&[attack(gun, target)]);
        w.step_ticks(7);
        let first = w.step(&[]);
        assert_eq!(first.shots.len(), 1);
        let id = first.shots[0].projectile.unwrap();
        assert_eq!(
            w.projectiles.get(id).unwrap().remaining_ticks,
            reload + 8 + 5 - 1
        );
        for _ in 1..reload + 8 {
            assert_eq!(w.step(&[]).shots.len(), 0);
        }
        assert_eq!(w.step(&[]).shots[0].projectile, Some(id));
    }
}

#[test]
fn zero_beam_damage_stays_zero() {
    let (mut w, gun, target) = beam_scene(8, 0, 1);
    w.step(&[attack(gun, target)]);
    w.step_ticks(99);
    assert_eq!(hp(&w, target), 1200.0);
}

#[test]
fn beams_from_separate_mounts_have_separate_lifetimes() {
    let (mut w, gun, target) = beam_scene(8, 19, 2);
    for i in 0..2 {
        assert!(w.set_mount_aim_spread(gun, i, Some(0.0)));
    }
    w.step(&[attack(gun, target)]);
    w.step_ticks(7);
    let pair = w.step(&[]);
    assert_eq!(pair.shots.len(), 2);
    assert_ne!(pair.shots[0].projectile, pair.shots[1].projectile);
}

#[test]
fn independent_emitter_layout_cannot_add_lift() {
    for gravity in [0.0, 2.0] {
        let mut data = core();
        let cannon = data
            .weapons
            .iter_mut()
            .find(|w| w.code_name.ends_with(":exp_tank_quad_cannon"))
            .unwrap();
        cannon.code_name = "test:flat_cannon".into();
        cannon.damage = 13;
        let flight = cannon.traits.flight.as_mut().unwrap();
        flight.vertical_speed_px = Some(0.0);
        flight.gravity_px = Some(gravity);
        let mut w = scene(data, 500);
        let gun = spawn(&mut w, 0, "experimental_tank", 0);
        let target = spawn(&mut w, 1, "land_factory_t1", 180);
        w.step(&[attack(gun, target)]);
        let mut observed = false;
        for _ in 0..100 {
            for shell in w
                .projectiles
                .dense_slice()
                .iter()
                .filter(|p| p.source == gun)
            {
                observed = true;
                assert_eq!(shell.altitude, Fixed::ZERO);
            }
            w.step(&[]);
        }
        assert!(observed);
    }
}

#[test]
fn center_splash_preserves_the_same_fraction_for_every_layout() {
    let mut w = scene(core(), 77);
    let gun = spawn(&mut w, 0, "tank", 0);
    let target = spawn(&mut w, 1, "builder", 100);
    let event = w.step(&[attack(gun, target)]);
    let mut shot = w
        .projectiles
        .get(event.shots[0].projectile.unwrap())
        .unwrap()
        .clone();
    shot.splash_radius = Fixed::from_ratio(55, 20);
    let center = w.unit(target).unwrap().pos - Vec2Fx::new(Fixed::ZERO, Fixed::from_ratio(23, 20));
    let mut events = TickEvents::new(w.tick);
    w.rebuild_spatial_grid_combat();
    for name in ["missile_airship_cannon", "exp_tank_quad_cannon"] {
        let weapon = w.registry.weapon_by_code_name(name).unwrap();
        shot.weapon_id = weapon.id;
        w.units.get_mut(target).unwrap().set_hp(170);
        w.apply_splash_damage(&shot, 30, center, &mut events);
        assert_eq!(hp(&w, target), 149.545_38);
    }
}

#[test]
fn a_mount_can_disable_or_scale_its_aim_draw() {
    let mut w = scene(core(), 199_603);
    let gun = spawn(&mut w, 0, "tank", 0);
    let target = spawn(&mut w, 1, "builder", 109);
    let draw = |sim: &SimWorld| {
        sim.ground_aim_offset(sim.unit(gun).unwrap(), 0, sim.unit(target).unwrap(), None)
    };
    let default = draw(&w);
    assert_ne!(default, Vec2Fx::ZERO);
    assert!(w.set_mount_aim_spread(gun, 0, Some(0.0)));
    assert_eq!(draw(&w), Vec2Fx::ZERO);
    assert!(!w.set_mount_aim_spread(gun, 0, Some(-0.5)));
    assert!(w.set_mount_aim_spread(gun, 0, Some(0.2)));
    let narrow = draw(&w);
    assert!(narrow.x.saturating_abs() <= Fixed::from_ratio(2, 20));
    assert!(narrow.y.saturating_abs() <= Fixed::from_ratio(2, 20));
    assert!(w.set_mount_aim_spread(gun, 0, None));
    assert_eq!(draw(&w), default);
}

#[test]
fn beam_power_and_ramp_are_independent_of_preparation() {
    let (mut w, gun, target) = beam_scene(6, 120, 1);
    let ty = w.unit(gun).unwrap().unit_type;
    let mut profile = w.unit_profile(ty).clone();
    profile.turrets[0].warmup_ticks = 20;
    w.set_unit_profile(ty, profile);
    assert!(w.set_mount_beam_ramp(gun, 0, Some((1, 4))));
    w.step(&[attack(gun, target)]);
    w.step_ticks(19);
    assert_eq!(hp(&w, target), 1200.0);
    let id = w.step(&[]).shots[0].projectile.unwrap();
    assert_eq!(w.projectiles.get(id).unwrap().remaining_ticks, 30);
    for expected in [1199.5, 1198.5, 1197.0, 1195.0] {
        assert_eq!(hp(&w, target), expected);
        w.step(&[]);
    }
    w.step_ticks(21);
    assert_eq!(w.step(&[]).shots[0].projectile, Some(id));
    assert_eq!(hp(&w, target), 1149.0);
}

#[test]
fn unequal_beams_keep_their_rates_and_only_the_retargeted_mount_restarts() {
    for rates in [[120, 60], [60, 120]] {
        let mut data = core();
        let first = data
            .weapon_by_code_name("shielded_hovertank_beam")
            .unwrap()
            .clone();
        let second = data.weapon_by_code_name("tank_cannon").unwrap().id;
        for (id, rate) in [first.id, second].into_iter().zip(rates) {
            let weapon = data.weapons.iter_mut().find(|w| w.id == id).unwrap();
            *weapon = first.clone();
            weapon.id = id;
            weapon.code_name = format!("test:beam_{rate}");
            weapon.damage = rate;
            weapon.reload_ticks = 1;
        }
        let u = data
            .units
            .iter_mut()
            .find(|u| u.code_name.ends_with(":shielded_hovertank"))
            .unwrap();
        u.weapons = vec![first.id, second];
        u.traits.turrets[0].warmup_ticks = Some(0);
        let mut additional = u.traits.turrets[0].clone();
        additional.name = "other".into();
        additional.weapon_index = 1;
        u.traits.turrets.push(additional);
        let mut w = scene(data, 555);
        let gun = spawn(&mut w, 0, "shielded_hovertank", 0);
        let target = spawn(&mut w, 1, "land_factory_t1", 100);
        for i in 0..2 {
            assert!(w.set_mount_beam_ramp(gun, i, Some((0, 0))));
            assert!(w.set_mount_aim_spread(gun, i, Some(0.0)));
        }
        let shots = w.step(&[attack(gun, target)]).shots;
        assert_eq!(shots.len(), 2);
        let [left, right] = [0, 1].map(|i| shots[i].projectile.unwrap());
        assert_ne!(left, right);
        assert_eq!(hp(&w, target), 1197.0);
        assert_eq!(w.projectiles.get(left).unwrap().damage, rates[0]);
        assert_eq!(w.projectiles.get(right).unwrap().damage, rates[1]);
        let other = spawn(&mut w, 1, "builder", 130);
        w.units.get_mut(gun).unwrap().order = crate::UnitOrder::Idle;
        w.units.get_mut(gun).unwrap().turrets[1].target = Some(other);
        let second_shots = w.step(&[]).shots;
        assert_eq!(second_shots.len(), 2);
        assert_eq!(second_shots[0].projectile, Some(left));
        let old = w.projectiles.get(right).unwrap();
        assert_eq!(old.target_unit, Some(target));
        assert_eq!(old.remaining_ticks, 4);
        assert!(!old.beam.unwrap().attached);
        assert_eq!(hp(&w, target), 1194.0);
        assert_eq!(w.projectiles.get(left).unwrap().elapsed_ticks, 2);
        let new = w
            .projectiles
            .get(second_shots[1].projectile.unwrap())
            .unwrap();
        assert_eq!(new.elapsed_ticks, 1);
        assert_eq!(new.target_unit, Some(other));
        assert_eq!(new.damage, rates[1]);
        w.units.get_mut(gun).unwrap().turrets[1].target = Some(target);
        let back = w.step(&[]).shots;
        assert_eq!(back[0].projectile, Some(left));
        assert_ne!(back[1].projectile, Some(right));
        w.step_ticks(3);
        assert!(w.projectiles.get(right).is_none());
        assert!(w.projectiles.get(left).is_some());
    }
}

#[test]
fn pool_remainders_survive_snapshots_and_extend_current_checksums() {
    let mut w = scene(core(), 77);
    let id = spawn(&mut w, 1, "robot_crab", 100);
    let u = w.units.get_mut(id).unwrap();
    u.max_shield = 200;
    u.set_shield_balance(0.000_001);
    u.set_energy_balance(0.5);
    let current = w.checksums().units;
    let u = w.units.get_mut(id).unwrap();
    u.set_energy_balance(0.500_001);
    let encoded = postcard::to_stdvec(u).unwrap();
    *u = postcard::from_bytes(&encoded).unwrap();
    assert_eq!(u.energy_balance(), 0.500_001);
    assert_eq!(u.shield_balance(), 0.000_001);
    assert_ne!(w.checksums().units, current);
}

#[test]
fn draw_counter_and_frame_mix_independently() {
    // Frame zero, zero salt and a large interval isolate the counter term.
    let draw =
        |tick, counter| super::unit_scatter_rand(0, tick, 0, 0.0, 0.0, counter, 0, 1_000_000, 0);
    assert_eq!(draw(-1, 1), 13_131);
    assert_eq!(draw(2, 0), 42);
    assert_eq!(draw(2, 2), 26_310);
}

#[test]
fn strategic_missiles_start_with_the_full_flight_lifetime() {
    let mut w = scene(core(), 70);
    let silo = spawn(&mut w, 0, "nuke_launcher", -900);
    let defense = spawn(&mut w, 1, "anti_nuke_defense", 0);
    let weapon_id = w.registry.weapon_by_code_name("nuke_warhead").unwrap().id;
    let target = w.unit(defense).unwrap().pos;
    let mut events = TickEvents::new(w.tick);
    w.launch_warhead(
        silo,
        super::PendingNukeLaunch {
            target,
            ticks_remaining: 0,
            weapon_id,
        },
        &mut events,
    );
    let warhead = &w.projectiles.dense_slice()[0];
    let (id, pos) = (warhead.id, warhead.pos);
    let spec = w
        .unit_profile(w.unit(defense).unwrap().unit_type)
        .anti_nuke_spec
        .unwrap();
    w.units.get_mut(defense).unwrap().stored_anti_nukes = 1;
    let origin = w.unit(defense).unwrap().pos;
    w.fire_interceptor(defense, None, origin, id, pos, spec);
    assert_eq!(w.projectiles.dense_slice().len(), 2);
    for ticks in [99_999, 99_998] {
        for missile in w.projectiles.dense_slice() {
            assert_eq!(missile.remaining_ticks, ticks);
        }
        w.tick_projectiles(&mut events);
    }
}

#[test]
fn break_uses_the_authored_deflection_and_cannot_heal() {
    for (charge, expected) in [(8, 341), (23, 350), (25, 350)] {
        let mut data = core();
        let cannon = data
            .weapons
            .iter_mut()
            .find(|w| w.code_name.ends_with(":tank_cannon"))
            .unwrap();
        cannon.code_name = "test:shield_control".into();
        cannon.traits.shield_defection_mult_pct = Some(200);
        let mut w = scene(data, 317);
        let gun = spawn(&mut w, 0, "tank", 0);
        let target = spawn(&mut w, 1, "builder", 97);
        let v = w.units.get_mut(target).unwrap();
        v.max_hp = 350;
        v.set_hp(350);
        v.max_shield = charge;
        v.set_shield(charge);
        w.step(&[attack(gun, target)]);
        w.step_ticks(35);
        assert_eq!(w.unit(target).unwrap().shield_balance(), 0.0);
        assert_eq!(w.unit(target).unwrap().hp, expected);
    }
}

#[test]
fn zero_preparation_overrides_the_weapon_default_and_zero_cost_needs_live_charge() {
    let mut data = core();
    let weapon = data
        .weapons
        .iter_mut()
        .find(|w| w.code_name.ends_with(":shielded_hovertank_beam"))
        .unwrap();
    weapon.traits.warmup_ticks = Some(37);
    weapon.traits.shield_damage_mult_pct = Some(0);
    weapon.damage = 60;
    let unit = data
        .units
        .iter_mut()
        .find(|u| u.code_name.ends_with(":shielded_hovertank"))
        .unwrap();
    unit.traits.turrets[0].warmup_ticks = Some(0);
    let mut w = scene(data, 955);
    let gun = spawn(&mut w, 0, "shielded_hovertank", 0);
    assert!(w.set_mount_beam_ramp(gun, 0, Some((0, 0))));
    let target = spawn(&mut w, 1, "land_factory_t1", 100);
    let u = w.units.get_mut(target).unwrap();
    u.max_shield = 1;
    u.set_shield_balance(0.25);
    let ev = w.step(&[attack(gun, target)]);
    assert_eq!(ev.shots.len(), 1);
    assert_eq!(hp(&w, target), 1200.0);
    assert_eq!(w.unit(target).unwrap().shield_balance(), 0.25);
    w.units.get_mut(target).unwrap().set_shield(0);
    w.step(&[]);
    assert_eq!(hp(&w, target), 1199.0);
}

#[test]
fn armor_precedes_site_vulnerability_and_survives_a_snapshot() {
    let mut w = scene(core(), 93);
    let target = spawn(&mut w, 1, "land_factory_t1", 100);
    let ty = w.unit(target).unwrap().unit_type;
    let mut p = w.unit_profile(ty).clone();
    p.armour = 3;
    w.set_unit_profile(ty, p);
    w.units.get_mut(target).unwrap().under_construction = true;
    strike(&mut w, target, 45, 50, 100, 100);
    assert_eq!(hp(&w, target), 1165.875);
    let saved = postcard::to_stdvec(w.unit(target).unwrap()).unwrap();
    let u = w.units.get_mut(target).unwrap();
    *u = postcard::from_bytes(&saved).unwrap();
    u.under_construction = false;
    strike(&mut w, target, 45, 50, 100, 100);
    assert_eq!(hp(&w, target), 1146.375);
}
