//! Determinism and state transitions across work, movement, cargo and death.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::{
    path::Path,
    sync::{Arc, LazyLock},
};

use rw_modding::ModLoader;
use rw_sim::{
    ActionWorkKind, MapData, SimCommand, SimWorld, VisualEffectKind, world::GroundMarkCategory,
};
use rw_types::{
    BakedRegistry, CargoMovement, CargoPolicyProto, Fixed, MatchConfig, ModeRules, OrderId,
    PlayerCommand, PlayerId, RoutePolicy, TeamId, TerrainKind, TilePos, UnitId, UnitTypeId, Vec2Fx,
    WinCondition,
};

static CORE: LazyLock<Arc<BakedRegistry>> = LazyLock::new(|| {
    Arc::new(
        ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .unwrap()
            .registry,
    )
});

fn ty(name: &str) -> UnitTypeId {
    CORE.unit_by_code_name(name).unwrap().id
}

fn config() -> MatchConfig {
    MatchConfig {
        fog_mode: Some(rw_types::FogMode::None),
        starting_credits: 100_000,
        mode_rules: Some(ModeRules {
            is_sandbox: true,
            ..ModeRules::default()
        }),
        ..MatchConfig::default()
    }
}

fn world_with(reg: Arc<BakedRegistry>) -> SimWorld {
    SimWorld::with_world(MapData::flat_industrial(96, 64), reg, 1, 2, config())
}

fn world() -> SimWorld {
    world_with(Arc::clone(&CORE))
}

fn pos(x: i16) -> Vec2Fx {
    Vec2Fx::from_ints(x, 20)
}

fn spawn(w: &mut SimWorld, name: &str, x: i16) -> UnitId {
    w.spawn_unit(TeamId(0), ty(name), pos(x)).unwrap()
}

fn order(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command,
    }
}

fn drive(unit: UnitId, x: i16) -> SimCommand {
    order(PlayerCommand::Move {
        order_id: OrderId(1),
        units: vec![unit],
        destination: pos(x),
        policy: RoutePolicy::Direct,
        queued: false,
    })
}

fn load(tr: UnitId, p: UnitId) -> SimCommand {
    order(PlayerCommand::LoadTransport {
        transport: tr,
        passengers: vec![p],
    })
}

fn launch(reg: Arc<BakedRegistry>, x: i16) -> (SimWorld, UnitId) {
    let mut w = world_with(reg);
    let id = spawn(&mut w, "nautilus", 20);
    let ability = w
        .unit_abilities(ty("nautilus"))
        .find(|a| a.code_name.ends_with("launch_scout_bot"))
        .unwrap()
        .id;
    w.step(&[order(PlayerCommand::UseAbility {
        units: vec![id],
        ability,
        target_point: Some(pos(x)),
        target_unit: None,
    })]);
    assert_eq!(w.unit(id).unwrap().work_queue.len(), 1);
    (w, id)
}

#[test]
fn tick_one_queued_scout_targets_and_each_work_field_affect_verification() {
    let (mut w, id) = launch(Arc::clone(&CORE), 32);
    let expected = w.checksums();
    assert_eq!(w.tick().0, 1);
    assert_ne!(expected, launch(Arc::clone(&CORE), 35).0.checksums());
    let initial = w.unit(id).unwrap().work_queue[0];
    let mut item = initial;
    for i in 0..6 {
        match i {
            0 => item.kind = ActionWorkKind::InstallBlink,
            1 => item.payer = PlayerId(1),
            2 => item.rate_bits += 1,
            3 => item.high_priority = !item.high_priority,
            4 => item.cancelable = !item.cancelable,
            _ => item.cannot_move = !item.cannot_move,
        }
        w.unit_mut(id).unwrap().work_queue[0] = item;
        assert_ne!(expected, w.checksums());
        item = initial;
    }
    w.unit_mut(id).unwrap().work_queue[0] = initial;
    assert_eq!(expected, w.checksums());
    w.unit_mut(id).unwrap().ability_cooldown_until_ms = vec![1, 0];
    let first = w.checksums();
    w.unit_mut(id).unwrap().ability_cooldown_until_ms.swap(0, 1);
    assert_ne!(first, w.checksums());
}

#[test]
fn movement_and_modular_clocks_are_verified_by_checksums() {
    let mut w = world();
    let id = spawn(&mut w, "modular_spider", 22);
    let before = w.checksums();
    w.unit_mut(id).unwrap().turn_rate_per_tick += 1;
    assert_ne!(before, w.checksums());
    let before = w.checksums();
    w.unit_mut(id).unwrap().modular_slot_work[0].just_started = true;
    assert_ne!(before, w.checksums());
}

#[test]
fn free_list_order_is_verified_before_the_next_spawn() {
    let retire = |xs: [i16; 2]| {
        let mut w = world();
        for x in [20, 25] {
            spawn(&mut w, "tank", x);
        }
        w.step(&xs.map(|x| SimCommand::SandboxDeleteAt {
            pos: pos(x),
            radius: Fixed::ONE,
        }));
        assert!(w.units().is_empty());
        w
    };
    let mut a = retire([20, 25]);
    let mut b = retire([25, 20]);
    assert_ne!(a.checksums(), b.checksums());
    assert_ne!(spawn(&mut a, "tank", 20), spawn(&mut b, "tank", 20));
}

#[test]
fn scout_siblings_retain_the_last_source_after_removal_and_slot_reuse() {
    let branch = |destroy| {
        let (mut w, id) = launch(Arc::clone(&CORE), 41);
        w.step_ticks(104);
        let seq = w.unit(id).unwrap().creation_seq;
        assert_eq!(w.projectiles().len(), 2);
        if destroy {
            w.step(&[SimCommand::SandboxDestroyUnit { unit: id }]);
            let replacement = spawn(&mut w, "builder", 10);
            assert_eq!(replacement.index, id.index);
        } else {
            w.step_tick();
        }
        w.step_ticks(89);
        assert_eq!(w.tick().0, 195);
        let shots: Vec<_> = w
            .projectiles()
            .dense_slice()
            .iter()
            .map(|p| {
                assert_eq!(u64::from(p.source_creation_seq), seq);
                (p.target_pos, p.vel, p.source_pos, p.source_rng_counter)
            })
            .collect();
        assert_eq!(shots.len(), 2);
        assert_ne!(shots[0].3, shots[1].3);
        shots
    };
    assert_eq!(branch(false), branch(true));
}

#[test]
fn zero_spread_is_distinct_from_the_default() {
    let mut reg = (**CORE).clone();
    let mut changed = 0;
    for weapon in &mut reg.weapons {
        if weapon.traits.split_target_ground_spread_px.is_some() {
            weapon.traits.split_target_ground_spread_px = Some(0.0);
            changed += 1;
        }
    }
    assert!(changed > 0);
    let (mut w, _) = launch(Arc::new(reg), 41);
    w.step_ticks(104);
    for dt in [0, 90] {
        w.step_ticks(dt);
        assert_eq!(w.projectiles().len(), 2);
        assert!(
            w.projectiles()
                .dense_slice()
                .iter()
                .all(|p| p.target_pos == pos(41))
        );
    }
}

#[test]
fn edited_motion_and_nearby_production_durations_take_precedence() {
    let run = |reg| {
        let mut w = world_with(reg);
        let id = spawn(&mut w, "tank", 20);
        w.set_unit_signed_heading_deg(id, 0.0);
        w.step(&[drive(id, 49)]);
        w.step_ticks(119);
        w.unit(id).unwrap().pos.x
    };
    let mut reg = (**CORE).clone();
    let tank = reg.units.iter_mut().find(|p| p.id == ty("tank")).unwrap();
    tank.move_speed = Fixed::from_ratio(22, 10);
    let stock = run(Arc::clone(&CORE));
    assert!((stock.to_f32() - 26.17926).abs() < 0.01);
    let mut reloaded = world();
    let id = spawn(&mut reloaded, "tank", 20);
    let edited = Arc::new(reg);
    reloaded.swap_registry(Arc::clone(&edited));
    reloaded.set_unit_signed_heading_deg(id, 0.);
    reloaded.step(&[drive(id, 49)]);
    reloaded.step_ticks(119);
    let changed = run(edited);
    assert!(changed > stock + Fixed::from_int(4));
    assert_eq!(reloaded.unit(id).unwrap().pos.x, changed);
    for ticks in [683, 684, 713, 714, 715, 744, 745] {
        let mut reg = (**CORE).clone();
        let product = ty("artillery");
        reg.units
            .iter_mut()
            .find(|p| p.id == product)
            .unwrap()
            .build_time_ticks = ticks;
        let mut w = world_with(Arc::new(reg));
        assert_eq!(w.work_rules(product).build_rate.is_some(), ticks == 714);
        let factory = spawn(&mut w, "land_factory_t1", 20);
        w.step(&[order(PlayerCommand::QueueProduction {
            factory,
            unit_type: product,
            count: 1,
        })]);
        while !w.unit(factory).unwrap().production_queue.is_empty() && w.tick().0 < 800 {
            w.step_tick();
        }
        let done = w.tick().0;
        assert!(
            (u64::from(ticks)..=u64::from(ticks) + 1).contains(&done),
            "{ticks} completed at {done}"
        );
        if ticks == 714 {
            assert_eq!(done, 715);
        }
    }
}

#[test]
fn resolved_play_rules_survive_config_round_trip_and_change_digest() {
    let mut w = world();
    let stock = w.checksums();
    w.set_max_tech_level(1);
    w.set_reveal_on_fire(true);
    w.set_passive_requires_sight(true);
    assert_ne!(stock, w.checksums());
    let encoded = postcard::to_stdvec(w.config()).unwrap();
    let restored = SimWorld::with_world(
        w.map().clone(),
        Arc::clone(&CORE),
        1,
        2,
        postcard::from_bytes(&encoded).unwrap(),
    );
    assert_eq!(restored.max_tech_level(), 1);
    assert!(restored.reveal_on_fire() && restored.passive_requires_sight());
    assert_eq!(w.checksums(), restored.checksums());
}

#[test]
fn fractional_health_survives_reload_and_permits_boarding() {
    let mut w = world();
    let tr = spawn(&mut w, "support_hovertank", 20);
    let p = spawn(&mut w, "tank", 21);
    for hp in [0.0_f32, 0.5, 1.0, 0.5] {
        w.unit_mut(p).unwrap().set_hp_f32_bits(hp.to_bits());
        w.swap_registry(Arc::clone(&CORE));
        assert_eq!(w.unit(p).unwrap().hp_f32_bits(), hp.to_bits());
        assert_eq!(w.can_transport_unit(tr, p, false), hp > 0.0);
    }
    w.step(&[load(tr, p)]);
    assert!(w.unit(p).unwrap().is_embarked());
}

#[test]
fn moving_unload_survives_replacement_and_cancel_is_immediate() {
    for cancel in [false, true] {
        let mut w = world();
        let tr = spawn(&mut w, "support_hovertank", 20);
        let p = spawn(&mut w, "tank", 21);
        w.step(&[load(tr, p)]);
        for tick in 1..=30 {
            let cmds = match tick {
                1 => vec![
                    order(PlayerCommand::UnloadTransportNow {
                        transports: vec![tr],
                    }),
                    drive(tr, 50),
                ],
                5 => vec![drive(tr, 70)],
                29 if cancel => vec![order(PlayerCommand::CancelUnloadTransport {
                    transports: vec![tr],
                })],
                _ => vec![],
            };
            w.step(&cmds);
            assert_eq!(w.unit(p).unwrap().is_embarked(), cancel || tick < 30);
        }
        assert!(!w.unit(tr).unwrap().unloading_active);
        assert!(w.unit(tr).unwrap().pos.x > pos(20).x);
        if !cancel {
            let u = w.unit(p).unwrap();
            assert_eq!(u.vel, Vec2Fx::ZERO);
            assert!((u.pending_sep_disp.x.to_f32() * 20.0 - 0.1).abs() < 0.0002);
            assert_eq!(u.pending_sep_disp.y, Fixed::ZERO);
        }
    }
}

#[test]
fn opt_out_transport_death_releases_raw_aft_even_on_blocked_ground() {
    let mut reg = (**CORE).clone();
    reg.units
        .iter_mut()
        .find(|p| p.id == ty("support_hovertank"))
        .unwrap()
        .traits
        .kill_passengers_on_death = Some(false);
    let mut map = MapData::flat_industrial(96, 64);
    map.set_tile(TilePos::new(24, 20), TerrainKind::DeepWater);
    let mut w = SimWorld::with_world(map, Arc::new(reg), 1, 2, config());
    let tr = spawn(&mut w, "support_hovertank", 25);
    let p = spawn(&mut w, "tank", 26);
    w.step(&[load(tr, p)]);
    assert!(w.unit(p).unwrap().is_embarked());
    w.set_unit_signed_heading_deg(tr, 0.0);
    let start = w.unit(tr).unwrap().pos;
    let hp = w.unit(p).unwrap().hp_f32_bits();
    w.step(&[SimCommand::SandboxDestroyUnit { unit: tr }]);
    let u = w.unit(p).unwrap();
    assert!(!u.is_embarked());
    assert_eq!(u.hp_f32_bits(), hp);
    let delta = u.pos - start;
    assert!(
        (delta.x.to_f32() * 20.0 + 9.0).abs() < 0.01 && delta.y.to_f32().abs() < 0.001,
        "{delta:?}"
    );
}

#[test]
fn exact_movement_and_tag_filters_allow_nested_manifests_only_by_opt_in() {
    let mut reg = (**CORE).clone();
    let outer = ty("support_hovertank");
    let inner = ty("landing_craft");
    for p in &mut reg.units {
        if p.id == outer {
            p.traits.cargo_policy = Some(CargoPolicyProto {
                required_tags: vec!["cargo".into()],
                movements: vec![CargoMovement::Hover],
                block_carriers: Some(false),
                capacity: Some(2),
                ..CargoPolicyProto::default()
            });
        }
        if p.id == inner {
            p.traits.cargo_tags = vec!["other".into(), "cargo".into()];
            p.traits.transport_slot_cost = Some(2);
        }
    }
    let mut w = world_with(Arc::new(reg));
    let a = spawn(&mut w, "support_hovertank", 20);
    let b = spawn(&mut w, "landing_craft", 21);
    let p = spawn(&mut w, "tank", 22);
    assert!(!w.can_transport_unit(a, p, false));
    assert_eq!(w.boarding_cost(a, b, false, 1), None);
    assert_eq!(w.boarding_cost(a, b, false, 0), Some(2));
    assert!(!w.can_transport_unit(b, a, false));
    w.step(&[load(b, p)]);
    assert_eq!(w.unit(p).unwrap().transported_by, Some(b));
    w.step(&[load(a, b)]);
    assert_eq!(w.unit(b).unwrap().transported_by, Some(a));
    assert_eq!(w.unit(p).unwrap().transported_by, Some(b));
    assert!(!w.can_transport_unit(b, a, false));
    assert!(w.set_unit_team(a, TeamId(1)));
    w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::Move {
            order_id: OrderId(2),
            units: vec![a],
            destination: pos(60),
            queued: false,
            policy: RoutePolicy::Direct,
        },
    }]);
    w.step_ticks(25);
    assert_eq!(w.unit(p).unwrap().pos, w.unit(a).unwrap().pos);
    assert_eq!(w.unit(p).unwrap().owner, PlayerId(1));
    w.step(&[SimCommand::SandboxDeleteAt {
        pos: w.unit(a).unwrap().pos,
        radius: Fixed::ONE,
    }]);
    assert!(w.units().is_empty());
}

#[test]
fn incomplete_self_builders_do_not_extend_victory_or_production() {
    for name in ["bug_nest", "bug_generator", "land_factory_t1"] {
        for condition in [
            WinCondition::Annihilation,
            WinCondition::AllFactoriesAndBuilders,
        ] {
            let cfg = MatchConfig {
                win_condition: condition,
                ..MatchConfig::default()
            };
            let mut w = SimWorld::with_world(
                MapData::flat_industrial(64, 64),
                Arc::clone(&CORE),
                105,
                3,
                cfg,
            );
            let id = spawn(&mut w, name, 12);
            let u = w.unit_mut(id).unwrap();
            u.under_construction = true;
            u.build_progress = 0;
            u.build_progress_bits = 0;
            for (team, x) in [(1, 40), (2, 55)] {
                w.spawn_unit(TeamId(team), ty("command_center"), pos(x))
                    .unwrap();
            }
            w.step_ticks(2);
            assert!(w.unit(id).unwrap().under_construction);
            assert!(w.is_team_eliminated(TeamId(0)) && w.owner_wiped_out(PlayerId(0)));
            w.step(&[SimCommand::SandboxCompleteConstruction { unit: id }]);
            w.step_ticks(65);
            assert!(w.is_team_eliminated(TeamId(0)));
        }
    }
}

#[test]
fn recovery_changes_live_production_but_only_the_first_loss_warns() {
    let cfg = MatchConfig {
        win_condition: WinCondition::Annihilation,
        ..MatchConfig::default()
    };
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&CORE),
        1,
        2,
        cfg,
    );
    spawn(&mut w, "tank", 10);
    w.spawn_unit(TeamId(1), ty("command_center"), pos(50))
        .unwrap();
    for expected in [1, 0] {
        let builder = spawn(&mut w, "builder", 20);
        w.step_tick();
        assert!(!w.is_team_out_of_production(TeamId(0)));
        let events = w.step(&[SimCommand::SandboxDestroyUnit { unit: builder }]);
        assert!(w.is_team_out_of_production(TeamId(0)));
        assert_eq!(
            events
                .notifications
                .iter()
                .filter(|e| e.title == "PRODUCTION LOST")
                .count(),
            expected
        );
    }
}

#[test]
fn submarine_command_only_requests_a_wake_on_crossing() {
    let mut w = SimWorld::with_world(
        MapData::new(64, 64, TerrainKind::DeepWater),
        Arc::clone(&CORE),
        1,
        2,
        config(),
    );
    let sub = spawn(&mut w, "attack_submarine", 20);
    w.step_ticks(500);
    let cmd = order(PlayerCommand::SetSubmerged {
        units: vec![sub],
        submerged: false,
    });
    let mut wakes = vec![];
    for t in 1..=120 {
        let events = w.step(if t == 1 {
            std::slice::from_ref(&cmd)
        } else {
            &[]
        });
        if events
            .visual_effects
            .iter()
            .any(|fx| matches!(fx.kind, VisualEffectKind::WaterWake { is_dive: true, .. }))
        {
            wakes.push(t);
        }
    }
    assert_eq!(wakes, [95]);
}

#[test]
fn cliff_predicate_ignores_buildings_and_truncates_before_testing_bounds() {
    let mut map = MapData::flat_industrial(64, 64);
    for (x, elevation) in [(10, 2), (20, 4), (30, 5)] {
        let tile = TilePos::new(x, 20);
        map.set_tile(tile, TerrainKind::MegastructureCliff);
        map.set_elevation(tile, elevation);
    }
    let mut w = SimWorld::with_world(map, Arc::clone(&CORE), 1, 2, config());
    spawn(&mut w, "land_factory_t1", 20);
    w.step_tick();
    assert!(!w.is_cliff_at(pos(10)));
    assert!(w.is_cliff_at(pos(20)));
    assert!(!w.is_cliff_at(pos(30)));
    assert!(w.is_cliff_at(pos(-1)));
    assert!(!w.is_cliff_at(Vec2Fx::new(-Fixed::EPSILON, Fixed::ONE)));
}

#[test]
fn tree_center_moves_once_and_its_trunk_bucket_stays_fixed() {
    for family in 0..=2 {
        let mut w = world();
        let anchor = pos(20) + Vec2Fx::new(Fixed::HALF, Fixed::ZERO);
        let idx = w.spawn_destructible_tree(anchor, family, None) as usize;
        assert!(w.damage_destructible_tree(idx, 100, Vec2Fx::UNIT_X));
        let center = w.trees()[idx].pos;
        assert_eq!(w.tree_snapshots()[idx].pos, center);
        assert_eq!(w.trees()[idx].anchor, anchor);
        assert!(w.tree_indices_in_tile(20, 20).contains(&idx));
        if family == 0 {
            assert_eq!(center, anchor);
        } else {
            assert!((center.x.to_f32() - 21.1).abs() < 0.001);
        }
        assert!(!w.damage_destructible_tree(idx, 100, Vec2Fx::UNIT_Y));
        assert_eq!(w.trees()[idx].pos, center);
    }
}

#[test]
fn ordinary_marks_obey_explosion_and_scorch_policy() {
    let mut w = world();
    for (name, x) in [("extractor_t1", 10), ("light_gunship", 20), ("tank", 30)] {
        let id = spawn(&mut w, name, x);
        w.step(&[SimCommand::SandboxDestroyUnit { unit: id }]);
        assert_eq!(w.ground_mark_count(), usize::from(name == "tank"));
    }
    let mark = w.ground_marks()[0];
    assert_eq!((mark.width_px, mark.height_px), (50, 40));
    assert!(mark.variation < 4);
}

#[test]
fn nuclear_marks_are_once_per_detonation_only_on_dry_ground() {
    for terrain in [
        TerrainKind::IndustrialFloor,
        TerrainKind::DeepWater,
        TerrainKind::MoltenSlag,
    ] {
        let mut w = SimWorld::with_world(
            MapData::new(72, 72, terrain),
            Arc::clone(&CORE),
            1,
            2,
            config(),
        );
        for _ in 0..2 {
            w.step(&[SimCommand::SandboxDropNuke {
                team: TeamId(0),
                pos: pos(30),
            }]);
            let mut hits = 0;
            for _ in 0..300 {
                hits += w.step(&[]).nuke_detonations.len();
            }
            assert_eq!(hits, 1);
            if terrain == TerrainKind::IndustrialFloor {
                assert_eq!(w.ground_mark_count(), 1);
                let m = w.ground_marks()[0];
                assert_eq!(
                    (m.category, m.width_px, m.height_px),
                    (GroundMarkCategory::Nuclear, 180, 160)
                );
            } else {
                assert_eq!(w.ground_mark_count(), 0);
            }
        }
    }
}

#[test]
fn sandbox_completion_removes_finished_work_and_prevents_second_payout() {
    for area in [false, true] {
        let mut w = world();
        let silo = spawn(&mut w, "nuke_launcher", 10);
        let launcher = spawn(&mut w, "anti_nuke_defense", 30);
        let structure = spawn(&mut w, "land_factory_t1", 50);
        let target_type = ty("land_factory_t2");
        w.step(&[
            order(PlayerCommand::QueueNukeMissile { silo, count: 1 }),
            order(PlayerCommand::QueueAntiNuke { launcher, count: 1 }),
            order(PlayerCommand::UpgradeStructure {
                structure,
                target_type,
            }),
        ]);
        for unit in [silo, launcher, structure] {
            assert_eq!(w.unit(unit).unwrap().work_queue.len(), 1);
        }
        let cmds = if area {
            vec![SimCommand::SandboxFinishQueueAt {
                pos: pos(30),
                radius: Fixed::from_int(25),
            }]
        } else {
            [silo, launcher, structure]
                .map(|unit| SimCommand::SandboxCompleteConstruction { unit })
                .to_vec()
        };
        w.step(&cmds);
        for unit in [silo, launcher, structure] {
            assert_eq!(w.unit(unit).unwrap().work_queue, []);
        }
        assert_eq!(w.unit(structure).unwrap().unit_type, target_type);
        w.step_ticks(100);
        assert_eq!(w.unit(silo).unwrap().stored_nukes, 1);
        assert_eq!(w.unit(launcher).unwrap().stored_anti_nukes, 1);
    }
}

#[test]
fn small_signed_directions_normalize_to_unit_length() {
    for raw in [1, 2, 3, 5, 19, 256, 65535, i32::MAX, i32::MIN] {
        let a = Fixed::from_raw(raw);
        let v = Vec2Fx::new(a, a).normalized_or_zero();
        assert!((v.length().to_f32() - 1.0).abs() < 0.00004);
        assert_eq!(v.x, v.y);
        assert_eq!(v.x.to_raw().signum(), raw.signum());
    }
}

#[test]
fn deleting_an_attacker_clears_its_approach_path_before_slot_reuse() {
    let mut w = world();
    let mut control = world();
    let mut targets = Vec::new();
    for x in [60, 70] {
        let target = w
            .spawn_unit(TeamId(1), ty("command_center"), pos(x))
            .unwrap();
        assert_eq!(
            target,
            control
                .spawn_unit(TeamId(1), ty("command_center"), pos(x))
                .unwrap()
        );
        targets.push(target);
    }
    for _ in 0..12 {
        let attacker = spawn(&mut w, "tank", 20);
        assert_eq!(attacker, spawn(&mut control, "tank", 20));
        for (world, target) in [&mut w, &mut control]
            .into_iter()
            .zip(targets.iter().copied())
        {
            world.step(&[order(PlayerCommand::AttackTarget {
                units: vec![attacker],
                target,
                queued: false,
            })]);
        }
        assert_ne!(w.checksums(), control.checksums());
        let delete = SimCommand::SandboxDeleteAt {
            pos: pos(20),
            radius: Fixed::ONE,
        };
        w.step(std::slice::from_ref(&delete));
        control.step(&[delete]);
        assert_eq!(w.checksums(), control.checksums());
    }
}

fn rig(src: &str) -> rw_sim::limbs::Rig {
    toml::from_str::<rw_sim::limbs::RigDefinition>(src)
        .unwrap()
        .bake()
        .unwrap()
}

#[test]
fn death_refresh_preserves_planted_positions_and_skips_hidden_and_inert_limbs() {
    let mut w = world();
    w.set_limb_rig(
        ty("basic_mech"),
        rig(r"
        limbs.leg1={y=14.0}
        limbs.leg3={y=31.0,hidden=true}
        limbs.arm1={y=-20.0}
    "),
    );
    let tank = spawn(&mut w, "tank", 10);
    let mech = spawn(&mut w, "basic_mech", 20);
    w.set_unit_signed_heading_deg(mech, 0.);
    w.step_tick();
    assert!(w.unit(tank).unwrap().limbs.is_none());
    let original = w.checksums();
    let f = &mut w.unit_mut(mech).unwrap().limbs.as_mut().unwrap().feet[0];
    f.spin = 3.;
    assert_ne!(original, w.checksums());
    w.unit_mut(mech).unwrap().pos.x += Fixed::from_ratio(3, 20);
    w.step(&[SimCommand::SandboxDestroyUnit { unit: mech }]);
    assert_eq!(w.ground_mark_count(), 2);
    assert!((f32::from_bits(w.ground_marks()[0].x_bits) - 414.).abs() < 0.01);
}

#[test]
fn animation_priorities_drive_only_the_addressed_limb() {
    use rw_sim::limbs::Trigger;
    let mut w = world();
    w.set_limb_rig(
        ty("tank"),
        rig(r#"
        limbs.leg1={}
        limbs.leg4={copy_from=1}
        clips=[
          {trigger="idle",duration=2.0,tracks=[]},
          {trigger="move",duration=2.0,tracks=[{target="leg4",axis="x",from=0.0,to=4.0}]},
          {trigger="attack",duration=8.0,tracks=[]},
          {trigger="queued",duration=8.0,threshold=0.5,tracks=[]},
        ]
    "#),
    );
    let t = spawn(&mut w, "tank", 20);
    w.set_unit_signed_heading_deg(t, 0.);
    w.step_tick();
    let active = |w: &SimWorld| w.unit(t).unwrap().limbs.as_ref().unwrap().active;
    assert_eq!(active(&w), Some(Trigger::Idle));
    w.step(&[drive(t, 40)]);
    for _ in 0..8 {
        if active(&w) == Some(Trigger::Move) {
            break;
        }
        w.step_tick();
    }
    assert_eq!(active(&w), Some(Trigger::Move));
    let feet = &w.unit(t).unwrap().limbs.as_ref().unwrap().feet;
    assert_eq!(feet[0].animation[0].to_bits(), 0);
    assert_eq!(feet[1].animation[0].to_bits(), 2_f32.to_bits());
    let mut item = rw_sim::ActionWorkItem::new(
        10,
        ActionWorkKind::InstallBlink,
        0,
        PlayerId(0),
        0.,
        false,
        true,
        false,
    );
    item.progress_bits = 0.5_f32.to_bits();
    w.unit_mut(t).unwrap().work_queue.push(item);
    w.step(&[order(PlayerCommand::Stop { units: vec![t] })]);
    assert_eq!(active(&w), Some(Trigger::Queued));
    w.unit_mut(t).unwrap().work_queue.clear();
    let target = w
        .spawn_unit(TeamId(1), ty("land_factory_t1"), pos(26))
        .unwrap();
    w.set_turret_local_angle(t, 0, rw_types::AngleFx::ZERO);
    w.step(&[order(PlayerCommand::AttackTarget {
        units: vec![t],
        target,
        queued: false,
    })]);
    for _ in 0..100 {
        if active(&w) == Some(Trigger::Attack) {
            break;
        }
        w.step_tick();
    }
    assert_eq!(active(&w), Some(Trigger::Attack));
    w.step(&[order(PlayerCommand::Stop { units: vec![t] })]);
    assert_eq!(active(&w), Some(Trigger::Attack));
}

#[test]
fn landing_samples_each_foot_individually_and_only_once() {
    let mut map = MapData::flat_industrial(96, 64);
    map.set_tile(TilePos::new(21, 20), TerrainKind::DeepWater);
    let mut w = SimWorld::with_world(map, Arc::clone(&CORE), 1, 2, config());
    w.set_limb_rig(
        ty("basic_mech"),
        rig("limbs.leg1={x=2.0,y=24.0}\nlimbs.leg2={x=2.0,y=-24.0}"),
    );
    let mech = spawn(&mut w, "basic_mech", 20);
    w.set_unit_signed_heading_deg(mech, 0.);
    w.step_tick();
    for f in &mut w.unit_mut(mech).unwrap().limbs.as_mut().unwrap().feet {
        f.height = 0.2;
    }
    let e = w.step(&[]);
    assert_eq!(
        e.landings.iter().map(|l| l.water).collect::<Vec<_>>(),
        [true, false]
    );
    assert_eq!(w.step(&[]).landings, []);
}

#[test]
fn fractional_repeat_and_exit_displacement_apply_per_passenger() {
    for name in ["landing_craft", "support_hovertank"] {
        let mut w = world();
        let mut rules = w.work_rules(ty(name));
        let exit = rules.cargo_exit.as_mut().unwrap();
        exit.move_distance = 0.;
        exit.repeat_delay = Some(2.5);
        w.set_work_rules(ty(name), rules);
        let tr = spawn(&mut w, name, 20);
        let first = spawn(&mut w, "tank", 19);
        let second = spawn(&mut w, "tank", 21);
        w.step(&[load(tr, first), load(tr, second)]);
        assert_eq!(w.unit(tr).unwrap().passengers.len(), 2);
        let prior = Vec2Fx::new(Fixed::from_ratio(1, 100), -Fixed::from_ratio(3, 200));
        w.unit_mut(second).unwrap().pending_sep_disp = prior;
        w.set_unit_signed_heading_deg(tr, 90.);
        w.step(&[order(PlayerCommand::UnloadTransportNow {
            transports: vec![tr],
        })]);
        w.step_ticks(29);
        let u = w.unit(second).unwrap();
        assert!(!u.is_embarked());
        let extra = if name == "landing_craft" {
            prior
        } else {
            Vec2Fx::ZERO
        };
        assert_eq!(u.pending_sep_disp.y, extra.y);
        assert!(((u.pending_sep_disp.x - extra.x).to_f32() * 20. - 0.1).abs() < 0.0002);
        w.step_ticks(2);
        assert!(w.unit(first).unwrap().is_embarked());
        w.step_tick();
        assert!(!w.unit(first).unwrap().is_embarked());
        assert!(!w.unit(tr).unwrap().unloading_active);
    }
}

#[test]
fn ordnance_rate_tracks_edited_duration_and_producer_speed() {
    for (name, speed) in [
        ("nuke_launcher", 1.),
        ("anti_nuke_defense", 1.),
        ("nautilus", 2.),
    ] {
        let mut reg = (**CORE).clone();
        let id = ty(name);
        let traits = &mut reg.units.iter_mut().find(|u| u.id == id).unwrap().traits;
        let ticks = if let Some(nuke) = &mut traits.nuke_spec {
            &mut nuke.build_ticks
        } else {
            &mut traits.anti_nuke_spec.as_mut().unwrap().build_ticks
        };
        *ticks += 1;
        let expected = 1.0_f32 / (f32::from(u16::try_from(*ticks).unwrap()) * speed);
        let mut w = world_with(Arc::new(reg));
        let unit = spawn(&mut w, name, 20);
        let command = if name == "nuke_launcher" {
            PlayerCommand::QueueNukeMissile {
                silo: unit,
                count: 1,
            }
        } else {
            PlayerCommand::QueueAntiNuke {
                launcher: unit,
                count: 1,
            }
        };
        w.step(&[order(command)]);
        let head = &w.unit(unit).unwrap().work_queue[0];
        assert_eq!(head.rate_bits, expected.to_bits(), "{name}");
    }
}

#[test]
fn carrier_movement_mask_and_air_water_switch_are_independent() {
    use rw_types::MoveDomain;
    let cases = [
        (vec![], None, false),
        (vec![], Some(false), true),
        (vec![CargoMovement::Water], None, true),
        (vec![CargoMovement::Water], Some(true), false),
        (vec![CargoMovement::Amphibious], Some(false), false),
    ];
    for (movements, block_air_water, allowed) in cases {
        let mut reg = (**CORE).clone();
        let t = reg
            .units
            .iter_mut()
            .find(|p| p.id == ty("support_hovertank"))
            .unwrap();
        t.traits.cargo_policy = Some(CargoPolicyProto {
            movements,
            block_air_water,
            ..CargoPolicyProto::default()
        });
        let mut w = world_with(Arc::new(reg));
        let tr = spawn(&mut w, "support_hovertank", 20);
        let p = spawn(&mut w, "tank", 21);
        w.unit_mut(p).unwrap().move_domain = MoveDomain::Naval;
        assert_eq!(w.can_transport_unit(tr, p, false), allowed);
    }
}
