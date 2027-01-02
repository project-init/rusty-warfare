//! Purchase thresholds, builder ownership, live reclaim, repair and sensor coverage.

#![expect(
    clippy::expect_used,
    reason = "fixture setup requires the core registry and its units"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_modding::ModLoader;
use rw_sim::{MapData, ReclaimTarget, SimCommand, SimWorld, UnitOrder, UnitVisibility};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    TeamId, TilePos, UnitId, UnitTypeId, Vec2Fx,
};

const OWNER: PlayerId = PlayerId(0);
const TEAM: TeamId = TeamId(0);

// Difficulty percentage, starting balance, updates to the purchase boundary,
// and the exact amount credited at each HQ payout.
const CASES: [(u16, i32, u64, f64); 6] = [
    (40, 341, 50, 1.799_999_952_316_284_2),
    (70, 287, 200, 3.149_999_856_948_852_5),
    (100, 341, 20, 4.5),
    (140, 287, 100, 6.299_999_713_897_705),
    (180, 269, 100, 8.099_999_427_795_41),
    (370, 17, 200, 16.649_999_618_530_273),
];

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

fn kind(name: &str) -> UnitTypeId {
    core().unit_by_code_name(name).expect("core unit").id
}

fn config(credits: i32) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(123, "economy");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = credits;
    cfg
}

fn world(cfg: MatchConfig) -> SimWorld {
    let mut map = MapData::flat_industrial(80, 80);
    map.resource_nodes.push(TilePos::new(23, 23));
    SimWorld::with_world(map, Arc::clone(core()), cfg.seed, 2, cfg)
}

fn spawn(sim: &mut SimWorld, name: &str, x: i16, y: i16) -> UnitId {
    sim.spawn_unit(TEAM, kind(name), Vec2Fx::from_ints(x, y))
        .expect("spawn fixture unit")
}

fn command(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: OWNER,
        command,
    }
}

#[test]
fn tank_purchases_at_all_six_difficulty_boundaries_and_controls() {
    for (percent, start, ticks, payout) in CASES {
        for adjustment in [-1, 0, 1] {
            let mut cfg = config(start + adjustment);
            cfg.player_income_multiplier_pct.insert(0, percent);
            let mut sim = world(cfg);
            spawn(&mut sim, "command_center", 32, 30);
            let factory = spawn(&mut sim, "land_factory_t1", 20, 31);
            sim.step_ticks(ticks);
            let earned = payout * f64::from(u32::try_from(ticks / 10).unwrap());
            let balance = f64::from(start + adjustment) + earned;
            assert_eq!(
                sim.player_credit_bits(OWNER),
                balance.to_bits(),
                "{percent}%"
            );
            sim.step(&[command(PlayerCommand::QueueProduction {
                factory,
                unit_type: kind("tank"),
                count: 1,
            })]);
            let accepted = adjustment == 1 || (adjustment == 0 && percent == 100);
            assert_eq!(
                sim.unit(factory).unwrap().production_queue.len(),
                usize::from(accepted)
            );
            let after = if accepted { balance - 350.0 } else { balance };
            assert_eq!(sim.player_credit_bits(OWNER), after.to_bits());
            if accepted {
                sim.step(&[command(PlayerCommand::CancelProduction {
                    factory,
                    slot_index: 0,
                })]);
                assert_eq!(sim.player_credit_bits(OWNER), balance.to_bits());
            }
        }
    }
}

#[test]
fn every_hq_payout_through_update_3000_is_exact() {
    for (percent, _, _, amount) in CASES {
        let mut cfg = config(0);
        cfg.player_income_multiplier_pct.insert(0, percent);
        let mut sim = world(cfg);
        spawn(&mut sim, "command_center", 32, 30);
        for cycle in 1..=300 {
            sim.step_ticks(10);
            let expected = amount * f64::from(cycle);
            assert_eq!(
                sim.player_credit_bits(OWNER),
                expected.to_bits(),
                "{percent}% cycle {cycle}"
            );
            assert_eq!(sim.team_credits(TEAM), sim.player_credits(OWNER));
        }
    }
}

#[test]
fn extractor_and_hq_keep_independent_cycles_and_wallet_fraction() {
    let mut sim = world(config(0));
    spawn(&mut sim, "command_center", 32, 30);
    spawn(&mut sim, "extractor_t1", 23, 23);
    for (tick, expected) in [(9, 0.0_f64), (10, 4.5), (39, 13.5), (40, 26.0), (120, 78.0)] {
        sim.step_ticks(tick - sim.tick().0);
        assert_eq!(sim.player_credit_bits(OWNER), expected.to_bits());
    }
    sim.step_ticks(10);
    let before = sim.checksums();
    sim.set_player_credits(OWNER, 82);
    assert_ne!(before.economy, sim.checksums().economy);
    assert_eq!(sim.player_credit_bits(OWNER), 82.0_f64.to_bits());
}

#[test]
fn live_reclaim_pays_once_on_update_5140_and_preserves_extractor_income() {
    let mut sim = world(config(0));
    sim.spawn_unit(TeamId(1), kind("command_center"), Vec2Fx::from_ints(5, 74))
        .unwrap();
    let builder = spawn(&mut sim, "builder", 20, 23);
    let extractor = spawn(&mut sim, "extractor_reinforced", 23, 23);
    sim.step(&[command(PlayerCommand::Reclaim {
        builders: vec![builder],
        point: Vec2Fx::from_ints(23, 23),
    })]);
    for tick in 1..=5_139 {
        let target = sim.unit(extractor).unwrap();
        assert_eq!(sim.player_credits(OWNER), (tick / 40) * 20, "update {tick}");
        if tick == 100 {
            assert_eq!(sim.player_credits(OWNER), 40);
            assert_eq!(target.hp_f32_bits(), 4_636.525_4_f32.to_bits());
        }
        if tick == 5_139 {
            assert_eq!(target.hp_f32_bits(), 0.796_829_46_f32.to_bits());
        }
        sim.step_tick();
    }
    assert_eq!(sim.tick().0, 5_140);
    assert!(sim.unit(extractor).is_none());
    assert_eq!(sim.unit(builder).unwrap().order, UnitOrder::Idle);
    assert!(sim.wrecks().is_empty());
    assert_eq!(sim.team_credits(TEAM) - 2_560, 8_080);
    assert_eq!(
        sim.player_credit_bits(OWNER),
        10_640.000_120_401_382_f64.to_bits()
    );
}

#[test]
fn damaged_structure_waits_then_pays_the_full_reclaim_share() {
    let mut sim = world(config(0));
    let builder = spawn(&mut sim, "builder", 20, 23);
    let factory = spawn(&mut sim, "land_factory_t1", 23, 23);
    sim.step(&[
        SimCommand::SandboxSetHealth {
            unit: factory,
            hp: 2,
            shield: None,
        },
        command(PlayerCommand::Reclaim {
            builders: vec![builder],
            point: Vec2Fx::from_ints(23, 23),
        }),
    ]);
    sim.step_ticks(98);
    assert_eq!(sim.unit(factory).unwrap().hp_f32_bits(), 2.0_f32.to_bits());
    sim.step_tick();
    let remaining = 2.0_f32 - (0.2_f32 * 5.1_f32);
    assert_eq!(
        sim.unit(factory).unwrap().hp_f32_bits(),
        remaining.to_bits()
    );
    assert_eq!(sim.player_credit_bits(OWNER), 0);
    sim.step_tick();
    assert!(sim.unit(factory).is_none());
    assert_eq!(sim.player_credits(OWNER), 560);
}

#[test]
fn repair_bay_clamps_and_releases_on_the_exact_update() {
    for (hp, tick, penultimate) in [
        (100, 592, 209.998_32_f32),
        (167, 257, 209.999_34),
        (180, 192, 209.999_54),
        (195, 117, 209.999_77),
        (200, 92, 209.999_85),
        (207, 57, 209.999_95),
        (208, 52, 209.999_97),
        (209, 47, 209.999_98),
    ] {
        let mut sim = world(config(0));
        let bay = spawn(&mut sim, "repair_bay", 21, 39);
        let tank = spawn(&mut sim, "tank", 26, 39);
        sim.step(&[SimCommand::SandboxSetHealth {
            unit: tank,
            hp,
            shield: None,
        }]);
        sim.step_ticks(39);
        assert_eq!(sim.unit(bay).unwrap().sticky_repair_target, None);
        sim.step_tick();
        assert_eq!(sim.unit(bay).unwrap().sticky_repair_target, Some(tank));
        let start = f32::from(i16::try_from(hp).unwrap());
        assert_eq!(sim.unit(tank).unwrap().hp_f32_bits(), start.to_bits());
        let mut expected = start;
        for update in 42..tick {
            sim.step_tick();
            expected += 0.2;
            assert_eq!(
                sim.unit(tank).unwrap().hp_f32_bits(),
                expected.to_bits(),
                "{hp} HP at update {update}"
            );
        }
        assert_eq!(
            sim.unit(tank).unwrap().hp_f32_bits(),
            penultimate.to_bits(),
            "{hp} HP"
        );
        assert_eq!(sim.unit(tank).unwrap().hp, 209);
        assert_eq!(sim.unit(bay).unwrap().sticky_repair_target, Some(tank));
        sim.step_tick();
        assert_eq!(sim.tick().0, tick);
        assert_eq!(sim.unit(tank).unwrap().hp_f32_bits(), 210.0_f32.to_bits());
        assert_eq!(sim.unit(tank).unwrap().hp, 210);
        assert_eq!(sim.unit(bay).unwrap().sticky_repair_target, None);
    }
}

#[test]
fn watch_tower_radar_and_stealth_detection_require_tactics() {
    use UnitVisibility::{Hidden, RadarBlip, Visible};
    for enabled in [false, true] {
        for (tower, distances) in [
            ("watch_tower_t1", [30, 38, 45]),
            ("watch_tower_t2", [40, 48, 55]),
        ] {
            let mut cfg = config(0);
            cfg.set_fog_mode(FogMode::Los);
            cfg.elevation_tactics = enabled;
            let mut sim = world(cfg);
            spawn(&mut sim, tower, 3, 40);
            let targets = distances.map(|d| {
                sim.spawn_unit(TeamId(1), kind("tank"), Vec2Fx::from_ints(3 + d, 40))
                    .unwrap()
            });
            sim.step_ticks(60);
            assert_eq!(
                targets.map(|id| sim.unit_visibility(TEAM, id)),
                [Visible, if enabled { RadarBlip } else { Hidden }, Hidden]
            );
            assert_eq!(
                sim.fog()
                    .is_tile_stealth_detected(TEAM, TilePos::new(10, 40)),
                enabled
            );
        }
    }
}

#[test]
fn allied_builder_ownership_and_wallets_at_placement_and_after_income() {
    for seed in [123, 7349, 9943] {
        let mut cfg = config(9_000);
        cfg.seed = seed;
        cfg.shared_control = true;
        cfg.players = (0..3)
            .map(|index| PlayerSlot {
                id: PlayerId(index),
                name: index.to_string(),
                control: PlayerControl::Human,
                team: if index == 2 { TeamId(2) } else { TEAM },
                color_index: index,
            })
            .collect();
        for actor in [OWNER, PlayerId(1)] {
            for shared in [false, true] {
                for funds in [1_200, 8_000] {
                    for (name, cost) in [("turret_t2", 1_500), ("mech_factory_t2", 5_000)] {
                        let mut sim = world(cfg.clone());
                        let owner = PlayerId(1);
                        sim.set_player_share_opt_out(owner, !shared);
                        for (index, x, y) in [(0, 5, 5), (1, 5, 74), (2, 36, 25)] {
                            sim.spawn_unit_for_player(
                                PlayerId(index),
                                kind("command_center"),
                                Vec2Fx::from_ints(x, y),
                            )
                            .unwrap();
                        }
                        sim.set_player_credits(owner, funds);
                        let builder = sim
                            .spawn_unit_for_player(
                                owner,
                                kind("combat_engineer"),
                                Vec2Fx::new(Fixed::from_ratio(39, 2), Fixed::from_int(30)),
                            )
                            .unwrap();
                        let structure_type = kind(name);
                        sim.step(&[SimCommand::Player {
                            player: actor,
                            command: PlayerCommand::BuildStructure {
                                builders: vec![builder],
                                structure_type,
                                tile: TilePos::new(22, 29),
                                queued: false,
                            },
                        }]);
                        let built = (actor == owner || shared) && funds >= cost;
                        let spent = if built { cost } else { 0 };
                        for (tick, extra) in [(1, 0.0_f64), (15, 4.5)] {
                            sim.step_ticks(tick - sim.tick().0);
                            let site = sim
                                .units()
                                .dense_slice()
                                .iter()
                                .find(|u| u.unit_type == structure_type);
                            assert_eq!(site.map(|u| u.owner), built.then_some(owner));
                            assert_eq!(sim.player_credit_bits(OWNER), (9_000.0 + extra).to_bits());
                            assert_eq!(
                                sim.player_credit_bits(owner),
                                (f64::from(funds - spent) + extra).to_bits()
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn shared_salvage_exhausts_only_the_wreck_and_pays_once() {
    for count in 1..=7 {
        let mut sim = world(config(0));
        let pos = sim.map().tile_to_world_center(TilePos::new(40, 40));
        let builders: Vec<_> = [0, -26, 26, -60, 60, -90, 90]
            .into_iter()
            .take(count)
            .map(|dy: i64| {
                let offset = Vec2Fx::new(
                    Fixed::from_int(if dy.abs() <= 26 { -4 } else { -2 }),
                    Fixed::from_ratio(dy, 20),
                );
                sim.spawn_unit(TEAM, kind("builder"), pos + offset).unwrap()
            })
            .collect();
        let factory = sim.spawn_unit(TEAM, kind("land_factory_t1"), pos).unwrap();
        let ship = sim.spawn_unit(TEAM, kind("gunship"), pos).unwrap();
        sim.step(&[SimCommand::SandboxDestroyUnit { unit: ship }]);
        sim.step_tick();
        assert_eq!(sim.wrecks().dense_slice()[0].remaining_credits, 280);
        sim.step(&[command(PlayerCommand::Reclaim {
            builders: builders.clone(),
            point: pos,
        })]);
        sim.step_ticks(99);
        assert_eq!(
            sim.unit(factory).unwrap().hp_f32_bits(),
            1200.0_f32.to_bits(),
            "{count} workers"
        );
        sim.step_ticks(1400);
        assert!(sim.wrecks().is_empty());
        assert_eq!(
            sim.unit(factory).unwrap().hp_f32_bits(),
            1200.0_f32.to_bits()
        );
        assert_eq!(sim.player_credit_bits(OWNER), 280.0_f64.to_bits());
        assert!(
            builders
                .iter()
                .all(|id| sim.unit(*id).unwrap().order == UnitOrder::Idle)
        );
    }
}

fn reclaim(builder: UnitId, point: Vec2Fx) -> SimCommand {
    command(PlayerCommand::Reclaim {
        builders: vec![builder],
        point,
    })
}

#[test]
fn a_second_nearby_wreck_requires_its_own_order() {
    for queue_second in [false, true] {
        let mut sim = world(config(0));
        let a = spawn(&mut sim, "builder", 36, 40);
        let b = spawn(&mut sim, "builder", 36, 42);
        let factory = spawn(&mut sim, "land_factory_t1", 40, 40);
        let first = spawn(&mut sim, "gunship", 40, 40);
        let second = spawn(&mut sim, "gunship", 40, 42);
        sim.step(&[first, second].map(|unit| SimCommand::SandboxDestroyUnit { unit }));
        let mut orders = vec![command(PlayerCommand::Reclaim {
            builders: vec![a, b],
            point: Vec2Fx::from_ints(40, 40),
        })];
        if queue_second {
            orders.push(command(PlayerCommand::ReclaimQueued {
                builders: vec![a, b],
                point: Vec2Fx::from_ints(40, 42),
                queued: true,
            }));
        }
        sim.step(&orders);
        sim.step_ticks(1500);
        assert_eq!(sim.wrecks().len(), usize::from(!queue_second));
        assert_eq!(
            sim.player_credits(OWNER),
            if queue_second { 560 } else { 280 }
        );
        assert_eq!(
            sim.unit(factory).unwrap().hp_f32_bits(),
            1200.0_f32.to_bits()
        );
        for id in [a, b] {
            let worker = sim.unit(id).unwrap();
            assert_eq!(worker.order, UnitOrder::Idle);
            assert_eq!(worker.order_queue.len(), 0);
        }
    }
}

#[test]
fn queued_salvage_cannot_inherit_a_reused_wreck_or_building_slot() {
    for wreck in [true, false] {
        let mut sim = world(config(0));
        let pos = Vec2Fx::from_ints(40, 40);
        let early = spawn(&mut sim, "builder", 36, 40);
        let late = spawn(&mut sim, "builder", 36, 44);
        let damaged = spawn(&mut sim, "land_factory_t1", 38, 44);
        let factory = spawn(&mut sim, "land_factory_t1", 40, 40);
        let target = if wreck {
            let ship = spawn(&mut sim, "gunship", 40, 40);
            sim.step(&[SimCommand::SandboxDestroyUnit { unit: ship }]);
            ReclaimTarget::Wreck(sim.wrecks().dense_slice()[0].id)
        } else {
            ReclaimTarget::Structure(factory)
        };
        sim.step(&[
            SimCommand::SandboxSetHealth {
                unit: damaged,
                hp: 1,
                shield: None,
            },
            command(PlayerCommand::Repair {
                builders: vec![late],
                target: damaged,
            }),
            SimCommand::ReclaimQueued {
                team: TEAM,
                builders: vec![late],
                point: pos,
                queued: true,
            },
        ]);
        let bytes = postcard::to_stdvec(sim.unit(late).unwrap()).unwrap();
        let restored: rw_sim::UnitState = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(
            restored.order_queue,
            [UnitOrder::Reclaim {
                point: pos,
                target: Some(target)
            }]
        );
        let survivor = if let ReclaimTarget::Wreck(old) = target {
            sim.step(&[reclaim(early, pos)]);
            sim.step_ticks(100);
            assert!(sim.wrecks().is_empty());
            let ship = spawn(&mut sim, "gunship", 40, 40);
            sim.step(&[SimCommand::SandboxDestroyUnit { unit: ship }]);
            let new = sim.wrecks().dense_slice()[0].id;
            assert_eq!(old.index, new.index);
            assert_ne!(old.generation, new.generation);
            factory
        } else {
            sim.step(&[SimCommand::SandboxDeleteAt {
                pos,
                radius: Fixed::ZERO,
            }]);
            let new = spawn(&mut sim, "land_factory_t1", 40, 40);
            assert_eq!(factory.index, new.index);
            assert_ne!(factory.generation, new.generation);
            new
        };
        sim.step(&[SimCommand::SandboxSetHealth {
            unit: damaged,
            hp: 1200,
            shield: None,
        }]);
        sim.step_ticks(1500);
        assert_eq!(sim.unit(late).unwrap().order, UnitOrder::Idle);
        assert_eq!(
            sim.unit(survivor).unwrap().hp_f32_bits(),
            1200.0_f32.to_bits()
        );
        assert_eq!(sim.player_credits(OWNER), if wreck { 280 } else { 0 });
        if wreck {
            assert_eq!(sim.wrecks().dense_slice()[0].remaining_credits, 280);
        }
    }
}

#[test]
fn picking_range_does_not_extend_beam_reach_or_grant_future_demolition() {
    let mut sim = world(config(0));
    let worker = spawn(&mut sim, "builder", 32, 40);
    let pos = Vec2Fx::from_ints(40, 40);
    let ship = spawn(&mut sim, "gunship", 40, 40);
    sim.step(&[SimCommand::SandboxDestroyUnit { unit: ship }]);
    let id = sim.wrecks().dense_slice()[0].id;
    let hint = Vec2Fx::from_ints(36, 40);
    sim.step(&[reclaim(worker, hint)]);
    assert_eq!(
        sim.unit(worker).unwrap().order,
        UnitOrder::Reclaim {
            point: hint,
            target: Some(ReclaimTarget::Wreck(id)),
        }
    );
    sim.step_ticks(39);
    assert!(
        sim.unit(worker).unwrap().pos.distance(pos) > sim.unit_profile(kind("builder")).build_range
    );
    assert_eq!(sim.wrecks().get(id).unwrap().remaining_credits, 280);
    assert_eq!(sim.player_credits(OWNER), 0);
    sim.step_ticks(300);
    assert_eq!(sim.player_credits(OWNER), 280);
    let empty = Vec2Fx::from_ints(54, 40);
    sim.step(&[reclaim(worker, empty)]);
    let factory = spawn(&mut sim, "land_factory_t1", 54, 40);
    sim.step_ticks(600);
    assert_eq!(
        sim.unit(factory).unwrap().hp_f32_bits(),
        1200.0_f32.to_bits()
    );
    assert_eq!(sim.unit(worker).unwrap().order, UnitOrder::Idle);
}

#[test]
fn salvage_stops_on_natural_decay_and_loss_of_sight() {
    let mut cfg = config(0);
    cfg.set_fog_mode(FogMode::Los);
    let mut sim = world(cfg);
    let worker = spawn(&mut sim, "builder", 5, 40);
    let ship = spawn(&mut sim, "gunship", 52, 40);
    let pos = Vec2Fx::from_ints(52, 40);
    sim.step(&[SimCommand::SandboxDestroyUnit { unit: ship }]);
    let id = sim.wrecks().dense_slice()[0].id;
    sim.step(&[
        SimCommand::SandboxRevealFog {
            team: TEAM,
            enabled: true,
        },
        reclaim(worker, pos),
    ]);
    assert_eq!(
        sim.unit(worker).unwrap().order,
        UnitOrder::Reclaim {
            point: pos,
            target: Some(ReclaimTarget::Wreck(id))
        }
    );
    sim.step(&[SimCommand::SandboxRevealFog {
        team: TEAM,
        enabled: false,
    }]);
    assert_eq!(sim.unit(worker).unwrap().order, UnitOrder::Idle);
    let factory = spawn(&mut sim, "land_factory_t1", 52, 40);
    let late = spawn(&mut sim, "builder", 48, 40);
    let decay = sim.wrecks().get(id).unwrap().decay_ticks;
    sim.step_ticks(u64::from(decay) - 2);
    sim.step(&[reclaim(late, pos)]);
    assert_eq!(sim.wrecks().get(id).unwrap().decay_ticks, 1);
    sim.step_ticks(1500);
    assert!(sim.wrecks().is_empty());
    assert_eq!(sim.unit(late).unwrap().order, UnitOrder::Idle);
    assert_eq!(
        sim.unit(factory).unwrap().hp_f32_bits(),
        1200.0_f32.to_bits()
    );
    assert_eq!(sim.player_credits(OWNER), 0);
}

#[test]
fn renamed_workers_share_salvage_but_demolition_requires_continued_control() {
    let mut cfg = config(0);
    cfg.shared_control = true;
    cfg.players = (0..2)
        .map(|index| PlayerSlot {
            id: PlayerId(index),
            name: index.to_string(),
            control: PlayerControl::Human,
            team: TEAM,
            color_index: index,
        })
        .collect();
    let mut sim = world(cfg);
    let mut renamed = Arc::clone(core());
    for u in &mut Arc::make_mut(&mut renamed).units {
        if [kind("gunship"), kind("builder"), kind("land_factory_t1")].contains(&u.id) {
            u.code_name = format!("custom:unit_{}", u.id.0);
        }
    }
    sim.swap_registry(renamed);
    let pos = Vec2Fx::from_ints(40, 40);
    let ally = PlayerId(1);
    let a = spawn(&mut sim, "builder", 36, 40);
    let b = sim
        .spawn_unit_for_player(ally, kind("builder"), Vec2Fx::from_ints(36, 41))
        .unwrap();
    let building = sim
        .spawn_unit_for_player(ally, kind("land_factory_t1"), pos)
        .unwrap();
    let ship = spawn(&mut sim, "gunship", 40, 40);
    sim.step(&[SimCommand::SandboxDestroyUnit { unit: ship }]);
    sim.step(&[command(PlayerCommand::Reclaim {
        builders: vec![b, a],
        point: pos,
    })]);
    sim.step_ticks(120);
    assert!(sim.player_credits(OWNER) > 0 && sim.player_credits(ally) > 0);
    assert_eq!(sim.team_credits(TEAM), 280);
    assert_eq!(
        sim.unit(building).unwrap().hp_f32_bits(),
        1200.0_f32.to_bits()
    );
    sim.step(&[reclaim(a, pos)]);
    assert_eq!(
        sim.unit(a).unwrap().order,
        UnitOrder::Reclaim {
            point: pos,
            target: Some(ReclaimTarget::Structure(building))
        }
    );
    sim.step_ticks(60);
    let before = sim.unit(building).unwrap().hp_f32_bits();
    assert!(before < 1200.0_f32.to_bits());
    sim.set_player_share_opt_out(ally, true);
    sim.step_ticks(100);
    assert_eq!(sim.unit(a).unwrap().order, UnitOrder::Idle);
    assert_eq!(sim.unit(building).unwrap().hp_f32_bits(), before);
    assert_eq!(sim.team_credits(TEAM), 280);
}
