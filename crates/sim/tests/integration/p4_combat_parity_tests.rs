//! Combat timing and boundary checks using the live core content.

#![expect(
    clippy::expect_used,
    reason = "missing fixture content must fail these tests"
)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{
    MapData, SimCommand, SimWorld, WeaponSimProfile, combat::unit_scatter_rand,
    specs::ProjectileFlightSpec,
};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerId, ProjectileKind, Stance,
    TeamId, TerrainKind, TilePos, UnitId, UnitTypeId, Vec2Fx,
};

const SEED: u64 = 4034;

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

fn unit(name: &str) -> UnitTypeId {
    core().unit_by_code_name(name).expect("core unit").id
}

fn config() -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(SEED, "combat_parity");
    cfg.set_fog_mode(FogMode::None);
    cfg.nukes_enabled = true;
    cfg.starting_credits = 100_000;
    cfg
}

fn world() -> SimWorld {
    SimWorld::with_world(
        MapData::flat_industrial(144, 64),
        Arc::clone(core()),
        SEED,
        2,
        config(),
    )
}

fn spawn(w: &mut SimWorld, team: u8, name: &str, pos: Vec2Fx) -> UnitId {
    w.spawn_unit(TeamId(team), unit(name), pos)
        .expect("spawn fixture unit")
}

fn order(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command,
    }
}

fn attack(shooter: UnitId, target: UnitId) -> SimCommand {
    order(PlayerCommand::AttackTarget {
        units: vec![shooter],
        target,
        queued: false,
    })
}

fn stance(shooter: UnitId, stance: Stance) -> SimCommand {
    order(PlayerCommand::SetStance {
        units: vec![shooter],
        stance,
    })
}

fn stock(unit: UnitId, count: u16) -> SimCommand {
    SimCommand::SandboxStockpileOrdnance { unit, count }
}

fn launch(silo: UnitId, target: Vec2Fx) -> SimCommand {
    order(PlayerCommand::LaunchNuke { silo, target })
}

#[test]
fn f13_flat_attack_range_is_strict_and_measured_between_centers() {
    for name in ["tank", "land_factory_t1"] {
        for distance in [129, 130, 131, 140, 141, 142, 146] {
            let mut w = world();
            let shooter = spawn(&mut w, 0, "tank", Vec2Fx::from_ints(20, 20));
            let enemy = spawn(
                &mut w,
                1,
                name,
                Vec2Fx::new(Fixed::from_ratio(400 + distance, 20), Fixed::from_int(20)),
            );
            // Face the opposing gun west before its first autonomous scan.
            if let Some(t) = w.unit_mut(enemy).unwrap().turrets.first_mut() {
                t.local_angle = rw_types::AngleFx::HALF_TURN;
                t.world_angle = rw_types::AngleFx::HALF_TURN;
            }
            w.step_ticks(75);
            let damage = if distance < 130 { 25 } else { 0 };
            let victim = w.unit(enemy).unwrap();
            assert_eq!(victim.max_hp - victim.hp, damage, "{name} at {distance} px");
            if name == "tank" {
                assert_eq!(w.unit(shooter).unwrap().hp, 210 - damage);
            }
        }
    }
}

#[test]
fn f13_extra_downhill_range_requires_elevation_tactics() {
    assert!(!config().elevation_tactics);
    for enabled in [false, true] {
        let mut cfg = config();
        cfg.elevation_tactics = enabled;
        let mut map = MapData::flat_industrial(48, 48);
        assert!(map.set_elevation(TilePos::new(20, 20), 5));
        let mut w = SimWorld::with_world(map, Arc::clone(core()), SEED, 2, cfg);
        let high = spawn(&mut w, 0, "tank", Vec2Fx::from_ints(20, 20));
        // 7.30 tiles lies between the flat (6.50) and enhanced (7.57) limits.
        let low = spawn(
            &mut w,
            1,
            "tank",
            Vec2Fx::new(Fixed::from_ratio(273, 10), Fixed::from_int(20)),
        );
        let mut fired = false;
        for _ in 0..75 {
            let ev = w.step(&[]);
            assert!(ev.shots.iter().all(|s| s.shooter != low));
            fired |= ev.shots.iter().any(|s| s.shooter == high);
        }
        assert_eq!(fired, enabled);
        assert_eq!(w.unit(low).unwrap().hp < 210, enabled);
    }
}

#[test]
fn f22_tank_takes_fire_and_receives_explicit_attack_on_tick_151() {
    for mode in [Stance::ReturnFire, Stance::HoldFire, Stance::HoldPosition] {
        let mut w = world();
        let defender = spawn(&mut w, 0, "tank", Vec2Fx::from_ints(20, 30));
        let enemy = spawn(&mut w, 1, "tank", Vec2Fx::from_ints(26, 30));
        let mut incoming = Vec::new();
        let mut shots = 0;
        for tick in 1..=300 {
            let ev = match tick {
                1 => w.step(&[
                    stance(defender, mode),
                    SimCommand::Player {
                        player: PlayerId(1),
                        command: PlayerCommand::AttackTarget {
                            units: vec![enemy],
                            target: defender,
                            queued: false,
                        },
                    },
                ]),
                151 => {
                    assert!(w.unit(defender).unwrap().hp < 210);
                    w.step(&[attack(defender, enemy)])
                }
                _ => w.step(&[]),
            };
            if ev.damages.iter().any(|d| d.target == defender) {
                incoming.push(tick);
            }
            shots += ev.shots.iter().filter(|s| s.shooter == defender).count();
            if mode != Stance::HoldPosition {
                assert!(w.unit(defender).unwrap().turrets[0].target.is_none());
                assert!(ev.damages.iter().all(|d| d.target != enemy));
            }
        }
        assert_eq!(incoming, [64, 140, 214, 288]);
        assert_eq!(w.unit(defender).unwrap().hp, 110);
        if mode == Stance::HoldPosition {
            assert!(shots > 0 && w.unit(enemy).unwrap().hp < 210);
        } else {
            assert_eq!(shots, 0);
            assert_eq!(w.unit(enemy).unwrap().hp, 210);
        }
    }
}

#[test]
fn f9_warhead_climbs_on_tick_210_and_point_blank_defense_fires_on_277() {
    let mut w = world();
    let target = Vec2Fx::from_ints(33, 30);
    let silo = spawn(&mut w, 0, "nuke_launcher", Vec2Fx::from_ints(20, 30));
    let defense = spawn(&mut w, 1, "anti_nuke_defense", target);
    w.step(&[stock(silo, 1), stock(defense, 2), launch(silo, target)]);
    w.step_ticks(208);
    assert!(w.projectiles().is_empty());
    assert_eq!(
        w.unit(silo)
            .unwrap()
            .pending_nuke_launch
            .unwrap()
            .ticks_remaining,
        1
    );
    let release = w.step(&[]);
    assert_eq!(release.shots[0].kind, ProjectileKind::Nuke);
    let warhead = release.shots[0].projectile.unwrap();
    let p = w.projectiles().get(warhead).unwrap();
    assert_eq!((w.tick().0, p.age_ticks()), (210, 1));
    assert!(p.altitude > Fixed::ZERO && p.altitude < Fixed::from_ratio(1, 100));
    w.step_ticks(65);
    assert!(w.projectiles().get(warhead).unwrap().altitude <= Fixed::from_ratio(5, 2));
    w.step_tick();
    assert!(w.projectiles().get(warhead).unwrap().altitude > Fixed::from_ratio(5, 2));
    assert_eq!(w.unit(defense).unwrap().stored_anti_nukes, 2);
    w.step_tick();
    assert_eq!(w.tick().0, 277);
    let interceptor = w
        .projectiles()
        .dense_slice()
        .iter()
        .find(|p| p.target_nuke == Some(warhead))
        .unwrap();
    assert_eq!(interceptor.age_ticks(), 1);
    assert_eq!(interceptor.remaining_ticks, 99_998);
    assert!(interceptor.altitude > Fixed::ZERO);
    assert_eq!(
        interceptor.pos,
        target - Vec2Fx::new(Fixed::ZERO, Fixed::from_ratio(11, 20))
    );
    let id = interceptor.id;
    let mut saw_apex = false;
    let mut intercepted = false;
    while w.tick().0 < 550 {
        let prev = w.projectiles().get(id).unwrap();
        let climbing = prev.altitude <= Fixed::from_int(4);
        let ev = w.step(&[]);
        assert_eq!(ev.nuke_detonations, []);
        if let Some(hit) = ev.intercepts.first() {
            assert_eq!((hit.interceptor, hit.projectile), (defense, warhead));
            intercepted = true;
            break;
        }
        let p = w.projectiles().get(id).unwrap();
        if climbing {
            assert_eq!((p.pos, p.vel), (p.origin_pos, Vec2Fx::ZERO));
        }
        saw_apex |= p.altitude == Fixed::from_ratio(11, 2);
    }
    assert!(saw_apex && intercepted);
    assert!(w.projectiles().is_empty());
    assert_eq!(w.unit(defense).unwrap().stored_anti_nukes, 1);
    assert_eq!(w.unit(defense).unwrap().hp, 2800);
}

#[test]
fn f9_strict_detection_and_target_radii_and_unlimited_target_radius() {
    for (silo_px, target_px, unlimited, fired) in [
        (2200, 0, false, false),
        (2199, 0, false, true),
        (1600, 1000, false, false),
        (1600, 999, false, true),
        (1600, 1100, true, true),
        (2200, 1100, true, false),
    ] {
        let mut w = world();
        let ty = unit("anti_nuke_defense");
        if unlimited {
            let mut profile = w.unit_profile(ty).clone();
            profile
                .anti_nuke_spec
                .as_mut()
                .unwrap()
                .target_intercept_radius = Fixed::NEG_ONE;
            w.set_unit_profile(ty, profile);
        }
        let from_defense =
            |px: i64| Vec2Fx::new(Fixed::from_ratio(2600 - px, 20), Fixed::from_int(30));
        let defense = spawn(&mut w, 1, "anti_nuke_defense", from_defense(0));
        let silo = spawn(&mut w, 0, "nuke_launcher", from_defense(silo_px));
        w.step(&[
            stock(defense, 1),
            stock(silo, 1),
            launch(silo, from_defense(target_px)),
        ]);
        w.step_ticks(276);
        assert_eq!(
            w.unit(defense).unwrap().stored_anti_nukes == 0,
            fired,
            "{silo_px} {target_px} {unlimited}"
        );
    }
}

#[test]
fn f9_multiple_nukes_have_distinct_claims_and_one_release_per_launcher_per_tick() {
    for paired in [false, true] {
        let mut w = world();
        let first = spawn(&mut w, 0, "nuke_launcher", Vec2Fx::from_ints(15, 25));
        let last = spawn(&mut w, 0, "nuke_launcher", Vec2Fx::from_ints(15, 35));
        let dest = Vec2Fx::from_ints(48, 30);
        let defense = spawn(&mut w, 1, "anti_nuke_defense", dest);
        let backup = spawn(&mut w, 1, "anti_nuke_defense", Vec2Fx::from_ints(53, 30));
        w.step(&[
            stock(defense, 2),
            stock(backup, u16::from(paired)),
            stock(first, 1),
            stock(last, 1),
            launch(first, dest),
            launch(last, dest),
        ]);
        assert!(w.projectiles().is_empty());
        w.step_ticks(209);
        let incoming = w.projectiles().dense_keys().to_vec();
        assert_eq!(incoming.len(), 2);
        w.step_ticks(67);
        let claims = |w: &SimWorld| {
            w.projectiles()
                .dense_slice()
                .iter()
                .filter_map(|p| p.target_nuke)
                .collect::<Vec<_>>()
        };
        if !paired {
            assert_eq!(claims(&w), vec![incoming[1]]);
            w.step_tick();
        }
        assert_eq!(claims(&w), vec![incoming[1], incoming[0]]);
        assert_eq!(
            w.unit(defense).unwrap().stored_anti_nukes,
            u16::from(paired)
        );
        assert_eq!(w.unit(backup).unwrap().stored_anti_nukes, 0);
        let mut hits = 0;
        for _ in 0..400 {
            let ev = w.step(&[]);
            assert_eq!(ev.nuke_detonations, []);
            hits += ev.intercepts.len();
        }
        assert_eq!(hits, 2);
    }
}

// A tunable tank shell isolates dome geometry and age without bypassing the firing pipeline.
fn laser_fixture(tower: &str, origin: Vec2Fx, speed: Fixed, count: u8) -> (SimWorld, UnitId) {
    laser_fixture_with_registry(core().clone(), tower, origin, speed, count)
}

fn laser_fixture_with_registry(
    registry: Arc<BakedRegistry>,
    tower: &str,
    origin: Vec2Fx,
    speed: Fixed,
    count: u8,
) -> (SimWorld, UnitId) {
    let weapon = registry
        .weapon_by_code_name("tank_cannon")
        .expect("tank weapon");
    let mut profile = WeaponSimProfile::derive_from_proto(weapon);
    profile.salvo_count = count;
    profile.flight_spec = Some(ProjectileFlightSpec {
        initial_speed: speed,
        target_speed: speed,
        life_ticks: 240,
        ..ProjectileFlightSpec::default()
    });
    let weapon_id = weapon.id;
    let mut registry = registry;
    // Isolate dome geometry with a zero-barrel test launcher so a 0-speed shell rests at `(20, 30)`.
    {
        let reg_mut = Arc::make_mut(&mut registry);
        if let Some(w_mut) = reg_mut.weapons.iter_mut().find(|w| w.id == weapon_id) {
            w_mut.traits.battery = Some(rw_types::WeaponBattery::Standard);
        }
        if let Some(u_mut) = reg_mut
            .units
            .iter_mut()
            .find(|u| u.code_name.ends_with(":tank") || u.code_name == "tank")
            && let Some(t0) = u_mut.traits.turrets.first_mut()
        {
            t0.barrel_y_px = None;
        }
    }
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(144, 64),
        registry,
        SEED,
        2,
        config(),
    );
    w.set_weapon_profile(weapon_id, profile);
    let shooter = spawn(&mut w, 0, "tank", Vec2Fx::from_ints(20, 30));
    let victim = spawn(&mut w, 1, "land_factory_t1", Vec2Fx::from_ints(26, 30));
    // Fix the release tick before adding the tower.
    let release = w.step(&[attack(shooter, victim)]);
    assert_eq!(release.shots[0].shooter, shooter);
    assert_eq!(release.shots[0].target_unit, Some(victim));
    let defense = spawn(
        &mut w,
        1,
        tower,
        origin + Vec2Fx::new(Fixed::ZERO, Fixed::from_ratio(13, 20)),
    );
    assert_eq!(release.intercepts, []);
    assert_eq!(release.shots.len(), usize::from(count));
    (w, defense)
}

#[test]
fn f10_turret_origin_strict_radius_and_age_speed_thresholds() {
    for (tower, radius) in [("laser_defense_t1", 160), ("laser_defense_t2", 210)] {
        for inset in [0, 5] {
            // Inset by 0.05 pixels. A scan from the tower center would still miss.
            let origin = Vec2Fx::new(
                Fixed::from_int(20) - Fixed::from_ratio(radius * 100 - inset, 2000),
                Fixed::from_int(30),
            );
            let (mut w, _) = laser_fixture(tower, origin, Fixed::ZERO, 1);
            w.step_ticks(7);
            assert_eq!(w.projectiles().dense_slice()[0].age_ticks(), 8);
            assert_eq!(
                w.projectiles().dense_slice()[0].pos,
                Vec2Fx::from_ints(20, 30)
            );
            assert_eq!(
                w.step(&[]).intercepts.len(),
                usize::from(inset > 0),
                "{tower} {inset}"
            );
        }
    }
    for (speed, intercept_tick) in [(Fixed::from_int(24), 9), (Fixed::from_ratio(241, 10), 4)] {
        let (mut w, _) = laser_fixture("laser_defense_t1", Vec2Fx::from_ints(22, 27), speed, 1);
        for tick in 2..=intercept_tick {
            assert_eq!(
                w.step(&[]).intercepts.len(),
                usize::from(tick == intercept_tick)
            );
        }
    }
}

#[test]
fn f10_same_age_rounds_leave_the_dome_one_per_update() {
    let (mut w, _) = laser_fixture(
        "laser_defense_t1",
        Vec2Fx::from_ints(17, 30),
        Fixed::ZERO,
        2,
    );
    let ids = w.projectiles().dense_keys().to_vec();
    for tick in 2..=8 {
        assert_eq!(w.step(&[]).intercepts, []);
        assert_eq!(w.projectiles().dense_keys(), ids, "tick {tick}");
    }
    assert_eq!(w.step(&[]).intercepts[0].projectile, ids[0]);
    assert_eq!(w.projectiles().dense_keys(), &[ids[1]]);
    assert_eq!(w.step(&[]).intercepts[0].projectile, ids[1]);
    assert_eq!(w.projectiles().len(), 0);
}

#[test]
fn f10_swap_remove_keeps_oldest_eligible_shot_ahead_of_closer_shots() {
    let origin = Vec2Fx::from_ints(17, 30);
    let mut registry = core().clone();
    let gun = registry.weapon_by_code_name("tank_cannon").unwrap().id;
    let weapon = Arc::make_mut(&mut registry)
        .weapons
        .iter_mut()
        .find(|w| w.id == gun)
        .unwrap();
    // Put newer rounds closer to the tower, without depending on their packed order.
    weapon.traits.emitters = [0, -5, -10]
        .map(|forward_px| rw_types::registry::EmitterOffset {
            forward_px,
            lateral_px: 0,
        })
        .to_vec();
    let (mut w, _) =
        laser_fixture_with_registry(registry, "laser_defense_t1", origin, Fixed::ZERO, 3);
    let ids = w.projectiles().dense_keys().to_vec();
    let p = w.projectiles().dense_slice();
    assert!(
        p[1].spawn_seq < p[2].spawn_seq && p[1].pos.distance(origin) > p[2].pos.distance(origin)
    );
    w.step_ticks(7);
    assert_eq!(w.step(&[]).intercepts[0].projectile, ids[0]);
    assert_eq!(w.projectiles().dense_keys(), &[ids[2], ids[1]]);
    assert_eq!(w.step(&[]).intercepts[0].projectile, ids[1]);
    assert_eq!(w.step(&[]).intercepts[0].projectile, ids[2]);
}

#[test]
fn authored_laser_cooldown_outlasts_the_flash() {
    let mut registry = core().clone();
    let tower = Arc::make_mut(&mut registry)
        .units
        .iter_mut()
        .find(|u| u.id == unit("laser_defense_t1"))
        .unwrap();
    tower.traits.laser_defense_cooldown_ticks = Some(12);
    let (mut w, defense) = laser_fixture_with_registry(
        registry,
        "laser_defense_t1",
        Vec2Fx::from_ints(17, 30),
        Fixed::ZERO,
        2,
    );
    w.step_ticks(7);
    for elapsed in 0_u32..=12 {
        let ev = w.step(&[]);
        let fired = elapsed == 0 || elapsed == 12;
        assert_eq!(ev.intercepts.len(), usize::from(fired));
        let tower = w.unit(defense).unwrap();
        assert_eq!(tower.laser_cooldown, if fired { 12 } else { 12 - elapsed });
        assert_eq!(
            u32::from(tower.laser_active_ticks),
            if fired {
                3
            } else {
                3_u32.saturating_sub(elapsed)
            }
        );
    }
}

#[test]
fn rotated_air_only_volley_uses_only_the_declared_emitter_offsets() {
    use rw_types::{WeaponBattery, registry::EmitterOffset};
    for count in [1, 2, 3] {
        for explicit in [false, true] {
            let mut reg = core().clone();
            let id = reg.weapon_by_code_name("aa_missile_tank_sam").unwrap().id;
            let weapon = Arc::make_mut(&mut reg)
                .weapons
                .iter_mut()
                .find(|w| w.id == id)
                .unwrap();
            weapon.traits.battery = Some(WeaponBattery::Standard);
            weapon.traits.flight = None;
            weapon.traits.salvo_count = Some(count);
            weapon.traits.salvo_stagger_ticks = Some(vec![0; usize::from(count)]);
            weapon.traits.emitters = if explicit {
                vec![
                    EmitterOffset {
                        forward_px: 10,
                        lateral_px: 0
                    };
                    usize::from(count)
                ]
            } else {
                Vec::new()
            };
            let unit_id = reg.unit_by_code_name("aa_missile_tank").unwrap().id;
            let aa_unit = Arc::make_mut(&mut reg)
                .units
                .iter_mut()
                .find(|u| u.id == unit_id)
                .unwrap();
            // Collapse synthetic test unit to a single zero-barrel mount so emitter offsets are isolated.
            aa_unit.traits.turrets.truncate(1);
            aa_unit.traits.turrets[0].can_shoot = Some(true);
            aa_unit.traits.turrets[0].offset_fwd_tiles = Some(0.0);
            aa_unit.traits.turrets[0].offset_lat_tiles = Some(0.0);
            aa_unit.traits.turrets[0].barrel_y_px = None;
            aa_unit.traits.turrets[0].recoil_offset_px = None;
            let mut w =
                SimWorld::with_world(MapData::flat_industrial(144, 64), reg, SEED, 2, config());
            let origin = Vec2Fx::from_ints(30, 30);
            let shooter = spawn(&mut w, 0, "aa_missile_tank", origin);
            let target = spawn(&mut w, 1, "gunship", Vec2Fx::from_ints(30, 37));
            let mut shots = Vec::new();
            for tick in 0..120 {
                let ev = if tick == 0 {
                    w.step(&[attack(shooter, target)])
                } else {
                    w.step(&[])
                };
                for shot in ev.shots.iter().filter(|s| s.shooter == shooter) {
                    let mount = &w.unit(shooter).unwrap().turrets[0];
                    let axis = Vec2Fx::from_angle(mount.world_angle);
                    assert!(axis.y > Fixed::from_ratio(1, 2));
                    let expected = if explicit {
                        mount.world_pos + axis.scale(Fixed::from_ratio(1, 2))
                    } else {
                        mount.world_pos
                    };
                    assert_eq!(shot.origin, expected);
                    shots.push(shot.origin);
                }
                if !shots.is_empty() {
                    break;
                }
            }
            assert_eq!(shots.len(), usize::from(count));
        }
    }
}

#[test]
fn f10_t2_intercepts_every_tick_until_shot_21_then_locks_until_full() {
    let (mut w, defense) = laser_fixture(
        "laser_defense_t2",
        Vec2Fx::from_ints(17, 30),
        Fixed::ZERO,
        22,
    );
    w.step_ticks(7);
    for shot in 1..=21 {
        assert_eq!(w.step(&[]).intercepts.len(), 1);
        let tower = w.unit(defense).unwrap();
        assert_eq!(tower.laser_cooldown, 1);
        assert_eq!(tower.laser_active_ticks, 3);
        assert_eq!(tower.laser_recharging_to_full, shot == 21);
        if shot == 20 {
            assert_eq!(tower.laser_energy_micros, 11_400);
        }
    }
    assert_eq!(w.unit(defense).unwrap().laser_energy_micros, 0);
    assert_eq!(w.step(&[]).intercepts, []);
    assert_eq!(w.projectiles().len(), 1);
    w.step_ticks(1665);
    assert!(w.unit(defense).unwrap().laser_recharging_to_full);
    w.step_tick();
    assert!(!w.unit(defense).unwrap().laser_recharging_to_full);
}

#[test]
fn f10_inside_dome_point_blank_fire_hits_before_age_gate_but_longer_shot_is_deflected() {
    for (distance, expected_hits) in [(2, 0), (6, 1)] {
        let mut w = world();
        let shooter = spawn(&mut w, 0, "tank", Vec2Fx::from_ints(20, 30));
        let victim = spawn(
            &mut w,
            1,
            "land_factory_t1",
            Vec2Fx::from_ints(20 + distance, 30),
        );
        spawn(
            &mut w,
            1,
            "laser_defense_t1",
            Vec2Fx::new(Fixed::from_int(24), Fixed::from_ratio(67, 2)),
        );
        let first = w.step(&[attack(shooter, victim)]);
        assert_eq!(first.shots.len(), 1);
        assert_eq!(first.intercepts, []);
        let mut hits = 0;
        for _ in 0..30 {
            hits += w.step(&[]).intercepts.len();
        }
        assert_eq!(hits, expected_hits);
        assert_eq!(
            w.unit(victim).unwrap().hp,
            if distance == 2 { 1175 } else { 1200 }
        );
    }
}

fn ship_duel(destination: Vec2Fx) -> (SimWorld, UnitId, UnitId) {
    let map = MapData::new(80, 80, TerrainKind::DeepWater);
    let mut w = SimWorld::with_world(map, Arc::clone(core()), SEED, 2, config());
    let ship = spawn(&mut w, 0, "heavy_missile_ship", Vec2Fx::from_ints(30, 30));
    let target = spawn(&mut w, 1, "land_factory_t1", destination);
    (w, ship, target)
}

#[test]
fn f12_pre_aimed_linked_bays_create_one_live_missile_per_release() {
    let (mut w, ship, target) = ship_duel(Vec2Fx::from_ints(46, 30));
    let mut releases = Vec::new();
    let mut energy = 4.0_f32;
    for tick in 1..=61 {
        let ev = if tick == 1 {
            w.step(&[attack(ship, target)])
        } else {
            w.step(&[])
        };
        for shot in &ev.shots {
            releases.push(tick);
            energy -= 1.0;
            let p = w.projectiles().get(shot.projectile.unwrap()).unwrap();
            assert_eq!((p.age_ticks(), p.remaining_ticks), (1, 239));
            assert_eq!(p.speed, Fixed::from_ratio(9, 10) + Fixed::from_ratio(3, 10));
            assert_eq!(p.altitude, Fixed::from_ratio(3, 200));
            assert_eq!(p.vel, Vec2Fx::ZERO);
            assert_eq!(p.target_unit, Some(target));
        }
        // G26: Energy debits during combat and refills afterward in the same tick.
        energy = (energy + 0.007).min(4.0);
        let launched = 1 + (tick - 1) / 20;
        assert_eq!(w.projectiles().len(), launched);
        assert!(
            w.projectiles()
                .dense_slice()
                .iter()
                .all(|p| p.age_ticks() > 0 && p.altitude >= Fixed::ZERO)
        );
        let unit = w.unit(ship).unwrap();
        assert_eq!(unit.turrets.len(), 4);
        assert_eq!(unit.energy_balance().to_bits(), energy.to_bits());
        assert_eq!(unit.energy_recharging, tick == 61);
    }
    assert_eq!(releases, [1, 21, 41, 61]);
    w.step_ticks(500);
    let mut next = Vec::new();
    for _ in 0..100 {
        let ev = w.step(&[]);
        next.extend(ev.shots.iter().map(|_| w.tick().0));
    }
    assert_eq!(next, [573, 593, 613, 633]);
    assert!(next.windows(2).all(|pair| pair[1] - pair[0] == 20));
}

#[test]
fn f12_broadside_launches_stay_on_the_hull() {
    let (mut w, ship, target) = ship_duel(Vec2Fx::from_ints(30, 14));
    let mut bays = Vec::new();
    for tick in 1..=70 {
        let ev = if tick == 1 {
            w.step(&[attack(ship, target)])
        } else {
            w.step(&[])
        };
        for shot in ev.shots {
            let hull = w.unit(ship).unwrap();
            let (forward, lateral) = [(18, 10), (18, -10), (7, -10), (7, 10)][bays.len()];
            let local = Vec2Fx::new(
                Fixed::from_ratio(forward, 20),
                Fixed::from_ratio(lateral, 20),
            );
            let axis = Vec2Fx::from_angle(hull.heading);
            let right = Vec2Fx::new(-axis.y, axis.x);
            let barrel = Vec2Fx::from_angle(hull.turrets[bays.len()].world_angle)
                .scale(Fixed::from_ratio(1, 20));
            let expected = hull.pos + axis.scale(local.x) + right.scale(local.y) + barrel;
            // Rotations sample the midpoint of a 1/8192 turn.
            assert!(shot.origin.distance(expected) < Fixed::from_ratio(1, 1000));
            assert_eq!(
                w.projectiles()
                    .get(shot.projectile.unwrap())
                    .unwrap()
                    .origin_pos,
                shot.origin
            );
            bays.push(tick);
        }
    }
    assert_eq!(bays, [3, 23, 43, 63]);
}

#[test]
fn f12_hold_fire_cancels_outstanding_releases_and_stop_preserves_linked_warmup() {
    // HoldFire cancels all subsequent linked bay releases and holds fire indefinitely.
    {
        let (mut w, ship, target) = ship_duel(Vec2Fx::from_ints(46, 30));
        assert_eq!(w.step(&[attack(ship, target)]).shots.len(), 1);
        w.step_ticks(8);
        assert_eq!(w.unit(ship).unwrap().turrets[1].warmup_progress, 9);
        assert_eq!(w.step(&[stance(ship, Stance::HoldFire)]).shots, []);
        for _ in 0..100 {
            assert_eq!(w.step(&[]).shots, []);
        }
        // G26: Tick 1 debits 1.0 before refilling +0.007, yielding 110 total refills.
        let expected = (0..110).fold(3.0_f32, |e, _| e + 0.007);
        assert_eq!(
            w.unit(ship).unwrap().energy_balance().to_bits(),
            expected.to_bits()
        );
        // The missile already in flight still deals its direct and splash damage.
        assert_eq!(w.unit(target).unwrap().hp, 988);
    }
    // FW008: Stop clears explicit orders/targets without rewriting linked child reload to 9000.
    {
        let (mut w, ship, target) = ship_duel(Vec2Fx::from_ints(46, 30));
        assert_eq!(w.step(&[attack(ship, target)]).shots.len(), 1);
        w.step_ticks(8);
        assert_eq!(w.unit(ship).unwrap().turrets[1].warmup_progress, 9);
        let _ = w.step(&[order(PlayerCommand::Stop { units: vec![ship] })]);
        assert!(
            w.unit(ship).unwrap().turrets[1].reload_remaining < 9_000,
            "FW008: Stop must not synthetically re-lock linked child bays to 9000"
        );
    }
}

#[test]
fn f12_warming_bays_retarget_when_first_target_dies() {
    let (mut w, ship, first) = ship_duel(Vec2Fx::from_ints(46, 30));
    let other = spawn(&mut w, 1, "land_factory_t1", Vec2Fx::from_ints(46, 34));
    assert_eq!(
        w.step(&[attack(ship, first)]).shots[0].target_unit,
        Some(first)
    );
    w.step_ticks(8);
    w.step(&[SimCommand::SandboxDestroyUnit { unit: first }]);
    // Under G20's unit-level scan clock (S=10 during active AttackTarget) and P2CM-003's
    // default `warmup_calldown_pct = 400` (`4.0/t`), losing `first` on tick 10 cools
    // the 9-tick bay warmups cleanly to 0 before S expires on tick 18, so the three armed linked
    // bays retarget to `other` and fire on ticks 38, 58, and 78.
    let mut releases = Vec::new();
    for _ in 0..70 {
        let ev = w.step(&[]);
        for shot in ev.shots {
            assert_eq!(shot.target_unit, Some(other));
            releases.push(w.tick().0);
        }
    }
    assert_eq!(releases, [38, 58, 78]);
}

#[test]
fn f34_unit_scatter_golden_vectors() {
    for (seed, tick, id, x, y, counter, min, max, expected) in [
        (
            0,
            0,
            0,
            0.0,
            0.0,
            0,
            -3000,
            3000,
            [1328, -358, -2044, -2788],
        ),
        (
            2011,
            9,
            121,
            400.25,
            600.75,
            123,
            -500,
            500,
            [-250, -498, 254, 262],
        ),
        (
            -199_999_999,
            2200,
            33,
            11.5,
            999.125,
            -1456,
            -100,
            100,
            [-9, -56, 97, -91],
        ),
        (
            i32::MAX,
            i32::MAX,
            4_294_967_299,
            31_141.875,
            -109.5,
            i32::MIN,
            -90,
            2773,
            [475, 1604, 2310, 254],
        ),
        (
            16_777_217,
            -11,
            9_999_999_999,
            3.75,
            9.5,
            1_212_121_212,
            37,
            22_222,
            [17_102, 39, 819, 8289],
        ),
    ] {
        let values = [1, 2, 3, 7]
            .map(|salt| unit_scatter_rand(seed, tick, id, x, y, counter, min, max, salt));
        assert_eq!(values, expected);
    }
    assert_eq!(unit_scatter_rand(1, 2, 3, 0.0, 0.0, 1, 6, 6, 0), 6);
    assert_eq!(unit_scatter_rand(1, 2, 3, 0.0, 0.0, 1, 6, -5, 0), 6);
}

fn offset(dx: i64, dy: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(dx, 2000), Fixed::from_ratio(dy, 2000))
}

#[test]
fn f34_artillery_unit_target_uses_salts_2_and_7_without_coordinate_feedback() {
    let mut w = world();
    let dest = Vec2Fx::from_ints(32, 30);
    let victim = spawn(&mut w, 1, "land_factory_t1", dest);
    let gun = spawn(&mut w, 0, "artillery", Vec2Fx::from_ints(20, 30));
    assert_eq!(gun.index, 1);
    let ev = w.step(&[attack(gun, victim)]);
    assert_eq!(ev.shots[0].target_unit, Some(victim));
    assert_eq!(w.unit(gun).unwrap().pos, Vec2Fx::from_ints(20, 30));
    assert_eq!(ev.shots[0].target_pos, dest + offset(478, -1377));
    assert_eq!(w.unit(gun).unwrap().rng_counter, 4);
    w.step_ticks(240);
    assert_eq!(w.unit(gun).unwrap().rng_counter, 8);
}

#[test]
fn f34_ground_target_split_pods_feed_each_scattered_coordinate_into_next_draw() {
    let mut w = world();
    let naut = spawn(&mut w, 0, "nautilus", Vec2Fx::from_ints(20, 30));
    let target = Vec2Fx::from_ints(35, 30);
    let ability = core().ability_by_code_name("launch_scout_bot").unwrap().id;
    w.step(&[order(PlayerCommand::UseAbility {
        units: vec![naut],
        ability,
        target_point: Some(target),
        target_unit: None,
    })]);
    w.step_ticks(103);
    assert_eq!(w.unit(naut).unwrap().rng_counter, 0);
    w.step_tick();
    let pods = w.projectiles().dense_slice();
    assert_eq!(pods.len(), 2);
    assert!(pods[0].target_pos.distance(target + offset(-461, -66)) <= Fixed::from_raw(2));
    assert!(pods[1].target_pos.distance(target + offset(454, -18)) <= Fixed::from_raw(2));
    assert!(pods[0].spawn_seq < pods[1].spawn_seq);
    assert_eq!(w.unit(naut).unwrap().rng_counter, 2602);
}

#[test]
fn f34_flame_speed_spread_is_applied_before_first_flight_step() {
    for name in ["flame_mech", "flame_turret"] {
        let mut w = world();
        let shooter = spawn(&mut w, 0, name, Vec2Fx::from_ints(20, 30));
        let target = spawn(&mut w, 1, "land_factory_t1", Vec2Fx::from_ints(26, 30));
        let mut counter = 0;
        let mut observed = Vec::new();
        for tick in 0..30 {
            let ev = if tick == 0 {
                w.step(&[attack(shooter, target)])
            } else {
                w.step(&[])
            };
            for shot in ev.shots {
                let p = w.projectiles().get(shot.projectile.unwrap()).unwrap();
                counter += 3;
                let variation =
                    unit_scatter_rand(4034, tick + 1, 1, 400.0, 600.0, counter, -100, 100, 1);
                let launch_speed =
                    Fixed::from_int(21) + Fixed::from_ratio(i64::from(variation) * 3, 100);
                assert_eq!(p.speed, launch_speed - Fixed::from_ratio(9, 10));
                observed.push(p.speed);
            }
            assert_eq!(w.unit(shooter).unwrap().rng_counter, counter);
        }
        assert!(observed.windows(2).any(|pair| pair[1] != pair[0]));
    }
}
