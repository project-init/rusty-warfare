//! Combat state must survive checkpoint verification and continued play.
#![expect(
    clippy::expect_used,
    reason = "these fixtures require intact combat assets and valid checkpoints"
)]

use std::{path::Path, sync::Arc};

use rw_modding::ModLoader;
use rw_net::replay::{MatchSave, ReplayCommand, ReplayRecorder, verify_replay_with_assets};
use rw_sim::{MapData, SimCommand, SimWorld, TickEvents, combat::unit_scatter_rand};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerId, ProjectileKind, TeamId,
    UnitId, Vec2Fx, WeaponBattery, registry::ProjectileFlightProto,
};

fn registry() -> BakedRegistry {
    ModLoader::new()
        .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
        .expect("load core content")
        .registry
}

fn spawn(reg: &BakedRegistry, team: u8, name: &str, x: i16, y: i16) -> SimCommand {
    SimCommand::SandboxSpawnUnit {
        team: TeamId(team),
        owner: None,
        unit_type: reg.unit_by_code_name(name).expect("requested unit").id,
        pos: Vec2Fx::from_ints(x, y),
        count: 1,
    }
}

fn order(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command,
    }
}

fn attack(unit: UnitId, target: UnitId) -> SimCommand {
    order(PlayerCommand::AttackTarget {
        units: vec![unit],
        target,
        queued: false,
    })
}

struct Recording {
    world: SimWorld,
    map: MapData,
    reg: Arc<BakedRegistry>,
    recorder: ReplayRecorder,
}

impl Recording {
    fn new(r: BakedRegistry) -> Self {
        Self::with_size(r, 100)
    }

    fn with_size(r: BakedRegistry, size: u16) -> Self {
        Self::with_mode(r, size, false)
    }

    fn with_mode(r: BakedRegistry, size: u16, sandbox: bool) -> Self {
        let reg = Arc::new(
            BakedRegistry::bake(r.mods, r.units, r.weapons, r.abilities)
                .expect("bake edited registry"),
        );
        let mut cfg = MatchConfig::default_skirmish(123, "combat_replay");
        cfg.set_fog_mode(FogMode::None);
        cfg.nukes_enabled = true;
        if sandbox {
            cfg.mode_rules = Some(rw_types::ModeRules {
                is_sandbox: true,
                ..Default::default()
            });
            cfg.starting_credits = 500_000;
        }
        let map = MapData::flat_industrial(size, size)
            .with_name(cfg.map_id.clone())
            .with_biome(cfg.biome);
        let recorder =
            ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), reg.content_hash);
        let world = SimWorld::with_world(map.clone(), reg.clone(), cfg.seed, 2, cfg);
        Self {
            world,
            map,
            reg,
            recorder,
        }
    }

    fn step(&mut self, commands: &[SimCommand]) -> TickEvents {
        let tick = self.world.tick();
        let orders: Vec<_> = commands
            .iter()
            .zip(0..)
            .map(|(cmd, seq)| ReplayCommand::from_sim_command(tick, PlayerId(0), seq, cmd))
            .collect();
        let events = self.world.step(commands);
        self.recorder.record_tick(tick, &orders, None);
        events
    }

    fn advance(&mut self, ticks: u64) {
        let checksum = self.world.step_ticks(ticks);
        self.recorder.record_checkpoint(checksum);
    }

    fn resume(&mut self) {
        let save = MatchSave::capture("combat", &self.recorder, &self.world);
        let saved = MatchSave::from_bytes(&save.to_bytes().expect("serialize checkpoint"))
            .expect("decode checkpoint");
        let restored = saved
            .restore_world(Some(self.map.clone()), Some(self.reg.clone()))
            .expect("restore checkpoint");
        assert_eq!(self.world.snapshot(), restored.snapshot());
        self.recorder = saved
            .resume_recorder(&restored)
            .expect("resume verified checkpoint");
        self.world = restored;
    }

    fn verify(&self) {
        let replay = self.recorder.snapshot_replay(self.world.checksums());
        let report =
            verify_replay_with_assets(&replay, Some(self.map.clone()), Some(self.reg.clone()))
                .expect("verify replay");
        assert!(report.passed, "{report:?}");
        assert_eq!(report.checkpoints_verified, replay.checkpoints.len());
        assert_eq!(report.final_checksum, self.world.checksums());
    }
}

fn cannon(reg: &mut BakedRegistry) -> &mut rw_types::WeaponProto {
    // Strip stock built-in RNG overrides on the fixture's command center so synthetic replay
    // tests exercise the default per-discharge and per-projectile RNG stream advancement.
    if let Some(cc) = reg
        .units
        .iter_mut()
        .find(|u| u.code_name == "core:command_center")
    {
        cc.traits.advance_rng_on_discharge = None;
        cc.traits.advance_rng_on_projectile = None;
    }
    let id = reg
        .weapon_by_code_name("command_center_cannon")
        .expect("command center weapon")
        .id;
    let w = reg
        .weapons
        .iter_mut()
        .find(|w| w.id == id)
        .expect("weapon in registry");
    // Strip stock binary32 timing/flight overrides so synthetic replay tests control reload & flight directly.
    w.traits.reload_delay_ticks_f32 = None;
    w.traits.copy_aim_offset = None;
    w.traits.origin = None;
    w.traits.flight = None;
    w
}

fn duel(reg: BakedRegistry) -> (Recording, UnitId, UnitId) {
    let commands = [
        spawn(&reg, 0, "command_center", 31, 47),
        spawn(&reg, 1, "land_factory_t1", 37, 55),
    ];
    let mut game = Recording::new(reg);
    let events = game.step(&commands);
    assert_eq!(events.shots, []);
    (game, events.spawned[0].unit, events.spawned[1].unit)
}

#[test]
fn full_range_stagger_is_not_projectile_age_and_survives_mid_volley_save() {
    let mut reg = registry();
    let gun = cannon(&mut reg);
    let delays = [0_u16, 1, 32766, 32767, 65534, 65535];
    gun.reload_ticks = 100_000;
    gun.traits.salvo_count = Some(6);
    gun.traits.salvo_stagger_ticks = Some(delays.to_vec());
    gun.traits.flight = Some(ProjectileFlightProto {
        life_ticks: Some(2),
        ..Default::default()
    });
    let (mut game, shooter, target) = duel(reg);
    let mut orders = vec![attack(shooter, target)];
    let mut launches = Vec::new();
    for elapsed in 0..=u16::MAX {
        let ev = game.step(&orders);
        orders.clear();
        let expected = delays.contains(&elapsed);
        assert_eq!(ev.shots.len(), usize::from(expected), "elapsed {elapsed}");
        assert_eq!(game.world.projectiles().len(), usize::from(expected));
        if expected {
            let p = game
                .world
                .projectiles()
                .get(ev.shots[0].projectile.unwrap())
                .unwrap();
            assert_eq!(
                (p.age_ticks(), p.remaining_ticks, p.altitude),
                (1, 1, Fixed::ZERO)
            );
            launches.push(p.spawn_seq);
        }
        if elapsed == 32765 {
            game.resume();
            let mount = &game.world.unit(shooter).unwrap().turrets[0];
            assert_eq!(
                mount
                    .pending_releases
                    .iter()
                    .map(|p| p.remaining_ticks)
                    .collect::<Vec<_>>(),
                [1, 2, 32769, 32770]
            );
        }
    }
    assert_eq!(launches, [3, 4, 5, 6, 7, 8]);
    assert_eq!(game.world.unit(target).unwrap().hp, 1200);
    game.verify();
}

#[test]
fn elapsed_flight_time_covers_the_full_declared_lifetime() {
    let mut reg = registry();
    let gun = cannon(&mut reg);
    gun.reload_ticks = 100_000;
    gun.traits.flight = Some(ProjectileFlightProto {
        initial_speed: Some(0.0),
        max_speed: Some(0.0),
        life_ticks: Some(65_537),
        ..Default::default()
    });
    let (mut game, shooter, target) = duel(reg);
    let shot = game.step(&[attack(shooter, target)]).shots[0]
        .projectile
        .unwrap();
    game.advance(65_535);
    game.resume();
    let p = game.world.projectiles().get(shot).unwrap();
    assert_eq!((p.age_ticks(), p.remaining_ticks), (65_536, 1));
    assert_eq!(game.step(&[]).damages, []);
    assert!(game.world.projectiles().is_empty());
    game.verify();
}

#[test]
fn preparation_and_one_update_life_are_independent_of_ground_and_linked_flight() {
    for (prep, ground, linked) in [
        (0, false, false),
        (9, false, false),
        (9, true, false),
        (9, false, true),
    ] {
        let mut reg = registry();
        let gun = cannon(&mut reg);
        if ground {
            gun.kind = ProjectileKind::Ballistic;
        }
        if linked {
            gun.traits.battery = Some(WeaponBattery::Twin {
                pivot_px: 1,
                barrel_px: 2,
                lateral_px: 3,
            });
        }
        gun.traits.salvo_count = Some(2);
        gun.traits.salvo_stagger_ticks = Some(vec![0, 13]);
        gun.traits.flight = Some(ProjectileFlightProto {
            launch_delay_ticks: Some(prep),
            life_ticks: Some(1),
            vertical_speed_px: ground.then_some(1.0),
            ..Default::default()
        });
        let (mut game, shooter, target) = duel(reg);
        let mut orders = vec![attack(shooter, target)];
        for elapsed in 0..=prep + 13 {
            let ev = game.step(&orders);
            orders.clear();
            assert_eq!(
                ev.shots.len(),
                usize::from(elapsed == prep || elapsed == prep + 13)
            );
            assert!(game.world.projectiles().is_empty());
            assert_eq!(ev.damages, []);
            if elapsed < prep {
                assert_eq!(game.world.unit(shooter).unwrap().rng_counter, 0);
            }
            if elapsed == 5 || elapsed == 11 {
                game.resume();
            }
        }
        assert_eq!(game.world.unit(shooter).unwrap().rng_counter, 6);
        game.verify();
    }
}

#[test]
fn descending_rounds_do_not_restart_climb_after_restoration() {
    for battery in [
        WeaponBattery::Standard,
        WeaponBattery::Twin {
            pivot_px: 0,
            barrel_px: 1,
            lateral_px: 1,
        },
    ] {
        let mut reg = registry();
        let gun = cannon(&mut reg);
        gun.traits.battery = Some(battery);
        gun.traits.flight = Some(ProjectileFlightProto {
            initial_speed: Some(1.),
            max_speed: Some(2.),
            acceleration: Some(1.),
            ballistic_apex_tiles: Some(1.),
            ballistic_descent_radius_tiles: Some(20.),
            delay_move_height_tiles: Some(0.5),
            life_ticks: Some(800),
            ..Default::default()
        });
        let (mut game, shooter, target) = duel(reg);
        let ev = game.step(&[attack(shooter, target)]);
        let id = ev.shots[0].projectile.unwrap();
        let mut expected = Fixed::ZERO;
        let mut expected_px = 0.0_f32;
        for age in 1..=65 {
            let p = game.world.projectiles().get(id).unwrap();
            let step = Fixed::from_ratio(if age == 1 { 1 } else { 2 }, 60);
            let step_px = if age == 1 {
                20.0_f32 / 60.0_f32
            } else {
                40.0_f32 / 60.0_f32
            };
            if age <= 31 {
                expected = (expected + step).min(Fixed::ONE);
                expected_px = (expected_px + step_px).min(20.0_f32);
            } else {
                expected = (expected - step).max(Fixed::ZERO);
                expected_px = (expected_px - step_px).max(0.0_f32);
            }
            let target_alt = if battery == WeaponBattery::Standard {
                #[expect(clippy::cast_possible_truncation, reason = "bounded test altitude")]
                Fixed::from_raw((expected_px / 20.0_f32 * 65_536.0_f32).round() as i32)
            } else {
                expected
            };
            assert_eq!((p.age_ticks(), p.apex_reached), (age, age >= 31));
            assert!(
                (p.altitude - target_alt).saturating_abs().to_raw() <= 1,
                "age {age}: altitude {:?} vs expected {:?}",
                p.altitude,
                target_alt
            );
            assert_eq!(p.vel == Vec2Fx::ZERO, age <= 16);
            if battery == WeaponBattery::Standard {
                assert_eq!(p.pos == p.origin_pos, age <= 16);
            }
            if age == 33 {
                game.resume();
            }
            game.step(&[]);
        }
        game.verify();
    }
}

fn stock(unit: UnitId) -> SimCommand {
    SimCommand::SandboxStockpileOrdnance { unit, count: 1 }
}

fn launch(silo: UnitId, x: i16) -> SimCommand {
    order(PlayerCommand::LaunchNuke {
        silo,
        target: Vec2Fx::from_ints(x, 32),
    })
}

#[test]
fn same_tick_launcher_priority_survives_both_free_list_orders_and_replay() {
    for reverse in [false, true] {
        let mut game = Recording::new(registry());
        let start = game.step(&[
            spawn(&game.reg, 0, "nuke_launcher", 12, 32),
            spawn(&game.reg, 1, "land_factory_t1", 11, 72),
            spawn(&game.reg, 1, "land_factory_t1", 21, 72),
        ]);
        let silo = start.spawned[0].unit;
        let mut fillers = [start.spawned[1].unit, start.spawned[2].unit];
        if reverse {
            fillers.reverse();
        }
        game.step(&fillers.map(|unit| SimCommand::SandboxDestroyUnit { unit }));
        let defenses =
            game.step(&[42, 55].map(|x| spawn(&game.reg, 1, "anti_nuke_defense", x, 40)));
        let [first, second] = [defenses.spawned[0].unit, defenses.spawned[1].unit];
        assert_eq!(
            [first.index, second.index],
            [fillers[1].index, fillers[0].index]
        );
        assert!(
            game.world.unit(first).unwrap().creation_seq
                < game.world.unit(second).unwrap().creation_seq
        );
        game.step(&[silo, first, second].map(stock));
        game.step(&[launch(silo, 47)]);
        game.advance(260);
        game.resume();
        game.advance(25);
        assert_eq!(
            [first, second].map(|id| game.world.unit(id).unwrap().stored_anti_nukes),
            [0, 1]
        );
        assert_eq!(game.world.projectiles().dense_slice()[1].source, first);
        game.verify();
    }
}

#[test]
fn same_tick_silos_release_in_creation_order_and_newest_warhead_is_claimed() {
    let mut game = Recording::new(registry());
    let start = game.step(&[
        spawn(&game.reg, 1, "anti_nuke_defense", 42, 40),
        spawn(&game.reg, 0, "land_factory_t1", 11, 72),
        spawn(&game.reg, 0, "land_factory_t1", 21, 72),
    ]);
    let launcher = start.spawned[0].unit;
    game.step(&[1, 2].map(|i| SimCommand::SandboxDestroyUnit {
        unit: start.spawned[i].unit,
    }));
    let silos = game.step(&[12, 20].map(|x| spawn(&game.reg, 0, "nuke_launcher", x, 32)));
    let [first, second] = [silos.spawned[0].unit, silos.spawned[1].unit];
    assert!(first.index > second.index);
    game.step(&[launcher, first, second].map(stock));
    game.step(&[launch(second, 52), launch(first, 47)]);
    game.advance(208);
    game.resume();
    let releases = game.step(&[]);
    assert_eq!(
        releases.shots.iter().map(|s| s.shooter).collect::<Vec<_>>(),
        [first, second]
    );
    game.advance(67);
    let p = game.world.projectiles().dense_slice();
    assert!(p[0].spawn_seq < p[1].spawn_seq);
    assert_eq!(p[2].target_nuke, Some(p[1].id));
    game.verify();
}

fn expected_aim(
    game: &Recording,
    target: UnitId,
    frame: i32,
    object: i64,
    counter: i32,
    emitter: i32,
) -> Vec2Fx {
    let victim = game.world.unit(target).expect("live target");
    let bound = (victim.radius * Fixed::from_int(12)).to_int_floor();
    let axis = |salt| {
        Fixed::from_ratio(
            i64::from(unit_scatter_rand(
                123, frame, object, 620., 940., counter, -bound, bound, salt,
            )),
            20,
        )
    };
    victim.pos + Vec2Fx::new(axis(2 + emitter), axis(3 + emitter))
}

#[test]
fn weapon_locks_use_creation_history_and_the_counter_at_each_acquisition() {
    for shooter_first in [false, true] {
        let mut reg = registry();
        let gun = cannon(&mut reg);
        gun.reload_ticks = 30;
        gun.traits.battery = Some(WeaponBattery::Twin {
            pivot_px: 0,
            barrel_px: 1,
            lateral_px: 1,
        });
        gun.traits.salvo_count = Some(2);
        gun.traits.salvo_stagger_ticks = Some(vec![0, 13]);
        gun.traits.flight = Some(ProjectileFlightProto {
            life_ticks: Some(1),
            ..Default::default()
        });
        let mut game = Recording::new(reg);
        let start = game.step(&[
            spawn(&game.reg, 0, "command_center", 10, 10),
            spawn(&game.reg, 1, "land_factory_t1", 20, 10),
        ]);
        let old = start.spawned[0].unit;
        assert_eq!(
            game.step(&[attack(old, start.spawned[1].unit)]).shots.len(),
            1
        );
        assert!(game.world.projectiles().is_empty());
        game.step(&[SimCommand::SandboxDestroyUnit { unit: old }]);
        let mut next = 4
            + i64::try_from(game.world.explosion_emitters().len()).unwrap()
            + i64::try_from(game.world.ground_mark_count()).unwrap();
        let mut commands = [
            spawn(&game.reg, 0, "command_center", 31, 47),
            spawn(&game.reg, 1, "modular_spider", 76, 10),
            spawn(&game.reg, 1, "modular_spider", 76, 80),
        ];
        if !shooter_first {
            commands.rotate_left(1);
        }
        let units = game.step(&commands);
        let mut shooter = None;
        for event in units.spawned {
            let unit = game.world.unit(event.unit).unwrap();
            assert_eq!(unit.creation_seq, next.cast_unsigned());
            next += 1;
            if unit.team == TeamId(0) {
                shooter = Some(unit.id);
            } else {
                assert_eq!(unit.attachments.len(), 6);
                for child in &unit.attachments {
                    assert_eq!(child.creation_seq, next.cast_unsigned());
                    next += 1;
                }
            }
        }
        let shooter = shooter.unwrap();
        if shooter_first {
            assert_eq!(shooter.index, old.index);
            assert_ne!(shooter.generation, old.generation);
        }
        let object = game.world.unit(shooter).unwrap().creation_seq.cast_signed();
        let targets = game.step(&[37, 41].map(|x| spawn(&game.reg, 1, "land_factory_t1", x, 47)));
        let [a, b] = [targets.spawned[0].unit, targets.spawned[1].unit];
        let first_frame = i32::try_from(game.world.tick().0).unwrap() + 1;
        let first = game.step(&[attack(shooter, a)]);
        assert_eq!(
            first.shots[0].target_pos,
            expected_aim(&game, a, first_frame, object, 0, 0)
        );
        game.advance(12);
        let second = game.step(&[]);
        assert_eq!(
            second.shots[0].target_pos,
            expected_aim(&game, a, first_frame, object, 0, 1)
        );
        let draws = 2 * (i32::try_from(object).unwrap() + 2);
        assert_eq!(game.world.unit(shooter).unwrap().rng_counter, draws);
        let frame = i32::try_from(game.world.tick().0).unwrap() + 1;
        assert_eq!(game.step(&[attack(shooter, b)]).shots, []);
        game.advance(7);
        game.resume();
        game.advance(8);
        let third = game.step(&[]);
        assert_eq!(
            third.shots[0].target_pos,
            expected_aim(&game, b, frame, object, draws, 0)
        );
        game.resume();
        game.advance(12);
        let fourth = game.step(&[]);
        assert_eq!(
            fourth.shots[0].target_pos,
            expected_aim(&game, b, frame, object, draws, 1)
        );
        assert_eq!(game.world.unit(shooter).unwrap().rng_counter, 2 * draws);
        game.verify();
    }
}

#[test]
fn preparation_and_stagger_add_without_narrowing_and_stop_cancels_the_mount() {
    let mut reg = registry();
    let gun = cannon(&mut reg);
    gun.traits.salvo_count = Some(2);
    gun.traits.salvo_stagger_ticks = Some(vec![0, u16::MAX]);
    gun.traits.flight = Some(ProjectileFlightProto {
        launch_delay_ticks: Some(u16::MAX),
        life_ticks: Some(1),
        ..Default::default()
    });
    let (mut game, shooter, target) = duel(reg);
    let ev = game.step(&[attack(shooter, target)]);
    assert_eq!(ev.shots, []);
    game.advance(256);
    game.resume();
    let turret = &game.world.unit(shooter).unwrap().turrets[0];
    assert_eq!(
        turret
            .pending_releases
            .iter()
            .map(|r| r.remaining_ticks)
            .collect::<Vec<_>>(),
        [65_279, 130_814]
    );
    game.step(&[order(PlayerCommand::Stop {
        units: vec![shooter],
    })]);
    assert_eq!(
        game.world.unit(shooter).unwrap().turrets[0].pending_releases,
        []
    );
    assert!(game.world.projectiles().is_empty());
    game.verify();
}

#[test]
fn strategic_launch_speed_changes_motion_by_update_380_and_cruise_speed_is_capped() {
    let cap = Fixed::from_int(16);
    let acceleration = Fixed::from_ratio(1, 32);
    let [slow, fast] = [Fixed::from_ratio(19, 4), Fixed::from_int(12)].map(|initial| {
        let mut reg = registry();
        let id = reg.unit_by_code_name("nuke_launcher").unwrap().id;
        let spec = reg
            .units
            .iter_mut()
            .find(|u| u.id == id)
            .unwrap()
            .traits
            .nuke_spec
            .as_mut()
            .unwrap();
        spec.launch_speed = initial;
        spec.acceleration = Some(acceleration);
        spec.max_speed = Some(cap);
        spec.move_height = Some(Fixed::from_int(2));
        spec.apex = Some(Fixed::from_int(4));
        let mut game = Recording::new(reg);
        let silo = game
            .step(&[spawn(&game.reg, 0, "nuke_launcher", 10, 32)])
            .spawned[0]
            .unit;
        game.step(&[stock(silo)]);
        game.step(&[launch(silo, 90)]);
        game.advance(209);
        let missile = &game.world.projectiles().dense_slice()[0];
        assert_eq!(missile.age_ticks(), 1);
        assert_eq!(missile.speed, initial + acceleration);
        assert_eq!(missile.pos, missile.origin_pos);
        assert!(!missile.apex_reached);
        game.advance(170);
        game.resume();
        let missile = &game.world.projectiles().dense_slice()[0];
        assert_eq!(missile.age_ticks(), 171);
        let expected_speed = (initial + acceleration * Fixed::from_int(171)).min(cap);
        assert!(
            (missile.speed - expected_speed).saturating_abs().to_raw() <= 2,
            "missile speed {:?} vs expected {:?}",
            missile.speed,
            expected_speed
        );
        assert_eq!(missile.altitude, Fixed::from_int(4));
        assert!(missile.apex_reached);
        assert_eq!(missile.deflection_hp_centi, 0);
        game.verify();
        (missile.speed, missile.pos.x)
    });
    assert!(fast.0 > slow.0);
    assert!(fast.1 > slow.1);
}

#[test]
fn interceptor_uses_its_own_acceleration_cap_and_height_gates() {
    let mut reg = registry();
    let id = reg.unit_by_code_name("anti_nuke_defense").unwrap().id;
    let spec = reg
        .units
        .iter_mut()
        .find(|u| u.id == id)
        .unwrap()
        .traits
        .anti_nuke_spec
        .as_mut()
        .unwrap();
    spec.launch_speed = Some(Fixed::from_ratio(1, 2));
    spec.acceleration = Some(Fixed::from_ratio(1, 8));
    spec.interceptor_speed = Fixed::from_ratio(7, 2);
    spec.min_height = Some(Fixed::ONE);
    spec.move_height = Some(Fixed::from_ratio(1, 2));
    spec.apex = Some(Fixed::from_ratio(5, 4));
    let mut game = Recording::new(reg);
    let start = game.step(&[
        spawn(&game.reg, 0, "nuke_launcher", 10, 32),
        spawn(&game.reg, 1, "anti_nuke_defense", 62, 32),
    ]);
    let [silo, defense] = [start.spawned[0].unit, start.spawned[1].unit];
    game.step(&[stock(silo), stock(defense)]);
    game.step(&[launch(silo, 90)]);
    game.advance(209);
    while game.world.projectiles().dense_slice()[0].altitude <= Fixed::ONE {
        assert_eq!(game.world.unit(defense).unwrap().stored_anti_nukes, 1);
        game.step(&[]);
    }
    assert_eq!(game.world.projectiles().len(), 1);
    let mut height = Fixed::ZERO;
    let mut speed = Fixed::from_ratio(1, 2);
    for age in 1..=50 {
        game.step(&[]);
        let p = &game.world.projectiles().dense_slice()[1];
        assert_eq!(p.kind, ProjectileKind::AntiNuke);
        assert_eq!(p.splash_radius, Fixed::from_int(3));
        assert_eq!((p.damage, p.splash_damage), (600, Some(100)));
        assert_eq!(p.deflection_hp_centi, 0);
        assert_eq!(p.age_ticks(), age);
        assert_eq!(p.vel == Vec2Fx::ZERO, height <= Fixed::from_ratio(1, 2));
        height =
            (height + Fixed::from_raw((speed.to_raw() + 30) / 60)).min(Fixed::from_ratio(5, 4));
        speed = (speed + Fixed::from_ratio(1, 8)).min(Fixed::from_ratio(7, 2));
        assert!(
            (p.speed - speed).saturating_abs().to_raw() <= 2,
            "interceptor speed {:?} vs expected {:?}",
            p.speed,
            speed
        );
        assert!(
            (p.altitude - height).saturating_abs().to_raw() <= 2,
            "interceptor altitude {:?} vs expected {:?}",
            p.altitude,
            height
        );
        assert_eq!(p.apex_reached, height == Fixed::from_ratio(5, 4));
        if age == 30 {
            game.resume();
        }
    }
    game.verify();
}

#[test]
fn victory_clock_survives_save_at_the_binary32_precision_boundary() {
    let reg = registry();
    let first = spawn(&reg, 0, "land_factory_t1", 4, 4);
    let second = spawn(&reg, 1, "land_factory_t1", 12, 12);
    let mut game = Recording::with_size(reg, 16);
    let initial = game.world.snapshot();
    assert_eq!(
        (initial.sim_clock_ms, initial.last_victory_check_ms),
        (0, -1_000)
    );
    game.step(&[first, second.clone()]);
    for (update, last) in [
        (1, 16),
        (63, 16),
        (64, 1024),
        (126, 1024),
        (127, 2032),
        (524_287, 8_388_592),
    ] {
        game.advance(update - game.world.tick().0);
        let snap = game.world.snapshot();
        assert_eq!(snap.last_victory_check_ms, last);
        assert_eq!(
            i64::from(snap.sim_clock_ms),
            i64::try_from(update * 16).unwrap()
        );
    }
    game.resume();
    for ms in [8_388_609, 8_388_626] {
        game.step(&[]);
        assert_eq!(game.world.snapshot().sim_clock_ms, ms);
    }
    game.advance(524_344 - game.world.tick().0);
    game.step(&[SimCommand::SandboxDeleteAt {
        pos: Vec2Fx::from_ints(12, 12),
        radius: Fixed::ONE,
    }]);
    assert_eq!(game.world.tick().0, 524_345);
    assert_eq!(game.world.units().len(), 1);
    assert_eq!(game.world.winner_team(), None);
    assert_eq!(game.world.snapshot().last_victory_check_ms, 8_388_592);
    game.step(&[]);
    let snap = game.world.snapshot();
    assert_eq!(snap.tick.0, 524_346);
    assert_eq!(
        (snap.sim_clock_ms, snap.last_victory_check_ms),
        (8_389_595, 8_389_595)
    );
    assert_eq!(game.world.winner_team(), Some(TeamId(0)));
    game.step(&[second]);
    assert_eq!(game.world.units().len(), 2);
    game.advance(3);
    assert_eq!(game.world.tick().0, 524_350);
    assert_eq!(game.world.winner_team(), Some(TeamId(0)));
    game.verify();
}

#[test]
fn damage_on_the_opening_update_survives_sale_checkpoint() {
    let mut r = registry();
    let factory = r.unit_by_code_name("land_factory_t1").unwrap().id;
    r.units.iter_mut().find(|u| u.id == factory).unwrap().max_hp = 300;
    let mut game = Recording::new(r);
    let mut bee = spawn(&game.reg, 0, "bug_bee", 24, 23);
    if let SimCommand::SandboxSpawnUnit { pos, .. } = &mut bee {
        pos.x -= Fixed::from_ratio(5, 20);
    }
    let target = UnitId::new(0, 1);
    game.step(&[
        spawn(&game.reg, 1, "land_factory_t1", 24, 23),
        bee,
        attack(UnitId::new(1, 1), target),
    ]);
    let hit = game.world.unit(target).unwrap();
    assert_eq!((hit.hp, hit.last_damaged_tick), (100, Some(0)));
    game.resume();
    game.advance(98);
    assert_eq!(
        game.world.sale_quote(game.world.unit(target).unwrap()),
        (0, true)
    );
    game.step(&[]);
    assert_eq!(
        game.world.sale_quote(game.world.unit(target).unwrap()),
        (350, false)
    );
    game.verify();
}

#[test]
fn factory_timer_and_accelerating_mover_resume_mid_order() {
    let mut game = Recording::new(registry());
    let units = game.step(&[
        spawn(&game.reg, 0, "land_factory_t1", 20, 20),
        spawn(&game.reg, 0, "tank", 23, 47),
    ]);
    let factory = units.spawned[0].unit;
    let tank = units.spawned[1].unit;
    game.step(&[order(PlayerCommand::QueueProduction {
        factory,
        unit_type: game.reg.unit_by_code_name("tank").unwrap().id,
        count: 1,
    })]);
    game.advance(499);
    let done = game.step(&[]);
    let launched = done.production_completed[0].unit;
    assert_eq!(game.world.unit(launched).unwrap().exit_grace_ticks, 29);
    game.step(&[order(PlayerCommand::Move {
        units: vec![tank],
        order_id: rw_types::OrderId(54),
        destination: Vec2Fx::from_ints(65, 79),
        policy: rw_types::RoutePolicy::Direct,
        queued: false,
    })]);
    game.advance(9);
    game.resume();
    assert_eq!(game.world.unit(launched).unwrap().exit_grace_ticks, 19);
    game.advance(19);
    assert_eq!(game.world.unit(launched).unwrap().exit_grace_ticks, 0);
    game.advance(120);
    game.verify();
}

#[test]
fn uba_socket_commands_brush_and_player_alliance_survive_save_and_replay() {
    let mut g = Recording::with_mode(registry(), 100, true);
    let ev = g.step(&[
        spawn(&g.reg, 0, "tank", 10, 30),
        spawn(&g.reg, 1, "modular_spider", 30, 30),
    ]);
    let (tank, spider) = (ev.spawned[0].unit, ev.spawned[1].unit);
    g.step(&[SimCommand::ModularSlotAction {
        team: TeamId(1),
        spider,
        slot_index: 3,
        action: rw_types::ModularSlotAction::Install(rw_types::ModularSlotKind::Blink),
    }]);
    let generation = g.world.unit(spider).expect("spider").attachments[3].generation;
    g.step(&[order(PlayerCommand::AttackAttachment {
        units: vec![tank],
        target: spider,
        slot: 3,
        generation,
        queued: false,
    })]);
    assert!(matches!(
        g.world.unit(tank).expect("tank").order,
        rw_sim::UnitOrder::AttackAttachment { slot: 3, .. }
    ));
    g.resume();
    g.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::BlinkFromSlot {
            spider,
            slot: 3,
            destination: Vec2Fx::from_ints(42, 30),
        },
    }]);
    assert!(g.world.modular_slot_has_queued_blink(spider, 3));
    g.step(&[SimCommand::SandboxCycleAlliance {
        player: PlayerId(0),
    }]);
    assert_eq!(g.world.unit(tank).expect("tank").team, TeamId(1));
    g.step(&[SimCommand::SandboxBrush {
        pos: Vec2Fx::from_ints(10, 30),
        tool: rw_types::SandboxBrush::Delete,
    }]);
    assert!(g.world.unit(tank).is_none());
    g.resume();
    g.verify();
}
