//! Wave 2B Simulation Core, Movement, Economy, Fog, World & Map regression tests.
//!
//! Covers non-pathing `SC-*` defects, combat checksum extensions (`CB-001`/`CB-002`/
//! `CB-017`/`CB-041`), and Wave 1 sim-core handoffs (`DA-001`/`DA-002`/`DA-004`/`DA-014`).

#![forbid(unsafe_code)]
#![expect(
    clippy::expect_used,
    reason = "integration regression fixtures expect valid core prototypes and spawned handles"
)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{
    FogOfWar, FogState, MapData, MapScenario, SimCommand, SimWorld, UnitOrder,
    map::MapTreePlacement, tmx::parse_tmx_str,
};
use rw_types::{
    AbilityId, BakedRegistry, Fixed, FogMode, Formation, MatchConfig, ModularSlotAction,
    ModularSlotKind, MoveDomain, OrderId, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    RallyMode, RoutePolicy, TeamId, TerrainKind, Tick, TilePos, UnitId, UnitTypeId, Vec2Fx,
};

fn core_registry() -> &'static Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    REG.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("load core mod")
                .registry,
        )
    })
}

fn core_type(slug: &str) -> UnitTypeId {
    core_registry()
        .unit_by_code_name(slug)
        .expect("core unit must exist")
        .id
}

fn core_ability(slug: &str) -> AbilityId {
    core_registry()
        .ability_by_code_name(slug)
        .expect("core ability must exist")
        .id
}

fn open_core_world(seed: u64, w: u16, h: u16, terrain: TerrainKind) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "wave2b_test");
    cfg.set_fog_mode(FogMode::None);
    SimWorld::with_world(
        MapData::new(w, h, terrain),
        Arc::clone(core_registry()),
        seed,
        2,
        cfg,
    )
}

fn px(x: i64, y: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20))
}

fn human_slot(id: u8, team: u8) -> PlayerSlot {
    PlayerSlot {
        id: PlayerId(id),
        team: TeamId(team),
        name: format!("P{id}"),
        control: PlayerControl::Human,
        color_index: id,
    }
}

// ============================================================================
// SC-001 + CB-001 + CB-002 + CB-017 + CB-041: SimChecksums completeness
// ============================================================================

#[test]
fn sc001_cb001_cb002_cb017_checksums_cover_all_previously_omitted_fields() {
    let make_pair = || {
        let mut w = open_core_world(1001, 32, 32, TerrainKind::IndustrialFloor);
        let spider = w
            .spawn_unit(
                TeamId(0),
                core_type("modular_spider"),
                Vec2Fx::from_ints(12, 12),
            )
            .unwrap();
        let tank = w
            .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(16, 16))
            .unwrap();
        (w, spider, tank)
    };
    let (base_world, _, _) = make_pair();
    let base_cur = base_world.checksums();

    // 1. Turret recoil_offset / recoil_pct + unit prev_pos (`CB-001` / `CB-017`)
    {
        let (mut w, _, tank) = make_pair();
        w.unit_mut(tank).unwrap().turrets[0].recoil_offset = Fixed::HALF;
        assert_ne!(w.checksums().units, base_cur.units);

        let (mut w2, _, tank2) = make_pair();
        w2.unit_mut(tank2).unwrap().turrets[0].recoil_pct = 50;
        assert_ne!(w2.checksums().units, base_cur.units);

        let (mut w3, _, tank3) = make_pair();
        w3.unit_mut(tank3).unwrap().prev_pos = Vec2Fx::from_ints(15, 16);
        assert_ne!(w3.checksums().units, base_cur.units);
    }

    // 2. ModularSlotChild.{took_damage_kind, laser_active_ticks} & CB-002 laser_active_ticks sync
    {
        let make_laser_spider = || {
            let (mut w, spider, _) = make_pair();
            w.set_player_credits(PlayerId(0), 50_000);
            w.step(&[SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::ModularSlotAction {
                    unit: spider,
                    slot_index: 0,
                    action: ModularSlotAction::Install(ModularSlotKind::LaserDefense),
                },
            }]);
            w.step_ticks(300);
            (w, spider)
        };
        let (w0, _) = make_laser_spider();
        let c0 = w0.checksums();

        let (mut w_dmg, spider_dmg) = make_laser_spider();
        w_dmg.unit_mut(spider_dmg).unwrap().modular_slot_children[0].took_damage_kind =
            Some(ModularSlotKind::LaserDefense);
        assert_ne!(w_dmg.checksums().units, c0.units);

        let (mut w_lat, spider_lat) = make_laser_spider();
        w_lat.unit_mut(spider_lat).unwrap().modular_slot_children[0].laser_active_ticks = 9;
        assert_ne!(w_lat.checksums().units, c0.units);

        // CB-002: Modular Spider's aggregate `u.laser_active_ticks` decays back to 0 when child decays.
        w_lat.step_ticks(20);
        assert_eq!(w_lat.unit(spider_lat).unwrap().laser_active_ticks, 0);
    }

    // 3. SurvivalState roster overrides affect world checksum (`SC-001`)
    {
        let mut cfg = MatchConfig::default_skirmish(1002, "survival_hash");
        cfg.game_mode = "core:survival".into();
        let map = MapData::flat_industrial(32, 32);
        let mut w1 = SimWorld::with_world(
            map.clone(),
            Arc::clone(core_registry()),
            1002,
            2,
            cfg.clone(),
        );
        let mut w2 = SimWorld::with_world(map, Arc::clone(core_registry()), 1002, 2, cfg);
        w2.configure_survival_rosters(Some("core:tank:1.0"), None);
        assert_ne!(w1.checksums().overall, w2.checksums().overall);
        let _ = w1.step(&[]);
    }
}

// ============================================================================
// SC-002: transfer_unit_team cleans orders, targets, pending shots, rallies & casts
// ============================================================================

#[test]
fn sc002_transfer_unit_team_clears_stale_orders_targets_rallies_and_nuke_launch() {
    let mut cfg = MatchConfig::default_skirmish(1003, "transfer_clean");
    cfg.set_fog_mode(FogMode::Regular);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::clone(core_registry()),
        1003,
        2,
        cfg,
    );
    world.set_player_credits(PlayerId(0), 50_000);
    world.set_player_credits(PlayerId(1), 50_000);

    let builder = world
        .spawn_unit(TeamId(0), core_type("builder"), Vec2Fx::from_ints(8, 8))
        .unwrap();
    let factory = world
        .spawn_unit(
            TeamId(0),
            core_type("land_factory_t1"),
            Vec2Fx::from_ints(12, 12),
        )
        .unwrap();
    let silo = world
        .spawn_unit(
            TeamId(0),
            core_type("nuke_launcher"),
            Vec2Fx::from_ints(16, 12),
        )
        .unwrap();
    let enemy = world
        .spawn_unit(TeamId(1), core_type("tank"), Vec2Fx::from_ints(36, 36))
        .unwrap();

    world.step_tick();
    world.unit_mut(silo).unwrap().stored_nukes = 1;
    world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder],
                structure_type: core_type("turret_t1"),
                tile: TilePos::new(10, 8),
                queued: false,
            },
        },
        SimCommand::SetRallyTarget {
            team: TeamId(0),
            factory,
            target: enemy,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: Vec2Fx::from_ints(36, 36),
            },
        },
    ]);
    assert!(world.unit(silo).unwrap().pending_nuke_launch.is_some());

    world.step(&[
        SimCommand::SandboxSetTeam {
            unit: builder,
            new_team: TeamId(1),
        },
        SimCommand::SandboxSetTeam {
            unit: factory,
            new_team: TeamId(1),
        },
        SimCommand::SandboxSetTeam {
            unit: silo,
            new_team: TeamId(1),
        },
    ]);

    assert_eq!(world.unit(builder).unwrap().order, UnitOrder::Idle);
    assert_eq!(world.unit(builder).unwrap().order_queue.len(), 0);
    assert_eq!(world.unit(factory).unwrap().rally_target, None);
    assert_eq!(world.unit(silo).unwrap().pending_nuke_launch, None);
}

// ============================================================================
// SC-003: Deployed mobile units count toward cap & snapshot includes embarked cargo
// ============================================================================

#[test]
fn sc003_deployed_mobile_units_and_embarked_passengers_count_consistently() {
    let mut cfg = MatchConfig::default_skirmish(1004, "cap_parity");
    cfg.set_fog_mode(FogMode::None);
    cfg.unit_cap_per_team = 2;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(core_registry()),
        1004,
        2,
        cfg,
    );
    world.set_player_credits(PlayerId(0), 50_000);

    let fac = world
        .spawn_unit(
            TeamId(0),
            core_type("land_factory_t1"),
            Vec2Fx::from_ints(8, 8),
        )
        .unwrap();
    let mt1 = world
        .spawn_unit(
            TeamId(0),
            core_type("mobile_turret"),
            Vec2Fx::from_ints(14, 8),
        )
        .unwrap();
    let mt2 = world
        .spawn_unit(
            TeamId(0),
            core_type("mobile_turret"),
            Vec2Fx::from_ints(16, 8),
        )
        .unwrap();
    assert_eq!(world.team_unit_count(TeamId(0)), 2);

    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![mt1, mt2],
            ability: core_ability("deploy_fortify"),
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(260);
    assert!(world.unit(mt1).unwrap().is_deployed);
    assert!(world.unit(mt2).unwrap().is_deployed);
    assert_eq!(world.team_unit_count(TeamId(0)), 2);
    assert_eq!(world.snapshot().teams[0].unit_count, 2);

    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: core_type("tank"),
            count: 1,
        },
    }]);
    world.step_ticks(400);
    assert_eq!(world.team_unit_count(TeamId(0)), 2);

    let mut w2 = open_core_world(1005, 32, 32, TerrainKind::IndustrialFloor);
    let lc = w2
        .spawn_unit(
            TeamId(0),
            core_type("landing_craft"),
            Vec2Fx::from_ints(10, 10),
        )
        .unwrap();
    let t = w2
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(10, 10))
        .unwrap();
    w2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: lc,
            passengers: vec![t],
        },
    }]);
    w2.step_ticks(5);
    assert!(w2.unit(t).unwrap().is_embarked());
    assert_eq!(w2.team_unit_count(TeamId(0)), 2);
    assert_eq!(w2.snapshot().teams[0].unit_count, 2);
}

// ============================================================================
// SC-004 & SC-028: Heading round-trip quantization & normalized disembark heading
// ============================================================================

#[test]
fn sc004_sc028_signed_heading_round_trips_and_disembark_stays_normalized() {
    let mut world = open_core_world(1006, 32, 32, TerrainKind::IndustrialFloor);
    let tank = world
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(10, 10))
        .unwrap();

    for deg in [
        0.0_f32, 15.0, -15.0, 45.0, 60.0, -120.0, 179.9, -179.9, 180.0, -180.0, 270.0, -270.0,
        450.0, -450.0,
    ] {
        let u = world.unit_mut(tank).unwrap();
        u.set_signed_heading_deg(deg);
        let got = u.signed_heading_deg();
        let mut expected = deg.rem_euclid(360.0);
        if expected > 180.0 {
            expected -= 360.0;
        }
        let diff = (got - expected).rem_euclid(360.0);
        let min_diff = diff.min(360.0 - diff);
        assert!(
            min_diff < 1e-4,
            "heading round-trip failed for deg={deg}: got={got}, expected={expected}"
        );
    }

    let lc = world
        .spawn_unit(
            TeamId(0),
            core_type("landing_craft"),
            Vec2Fx::from_ints(14, 14),
        )
        .unwrap();
    world.unit_mut(lc).unwrap().set_signed_heading_deg(-120.0);
    let p = world
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(14, 14))
        .unwrap();
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: lc,
            passengers: vec![p],
        },
    }]);
    world.step_ticks(5);
    assert!(world.unit(p).unwrap().is_embarked());
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: lc,
            destination: Vec2Fx::from_ints(14, 14),
        },
    }]);
    world.step_ticks(45);
    let p_after = world.unit(p).unwrap();
    assert!(!p_after.is_embarked());
    let h = p_after.signed_heading_deg();
    assert!(
        (-180.0..=180.0).contains(&h),
        "disembarked passenger heading must stay normalized in [-180, 180], got {h}"
    );
}

// ============================================================================
// SC-006 + DA-014 + SC-047: AmphibiousJet switches on is_submerged & honors traits
// ============================================================================

#[test]
fn sc006_da014_amphibious_jet_switches_on_is_submerged_and_honors_patched_traits() {
    let mut reg = (**core_registry()).clone();
    let jet_id = reg.unit_by_code_name("amphibious_jet").unwrap().id;
    let jet_proto = reg.units.iter_mut().find(|u| u.id == jet_id).unwrap();
    jet_proto.traits.submerged_move_speed = Some(Fixed::from_int(6));

    let mut cfg = MatchConfig::default_skirmish(1007, "amphib_jet_dive");
    cfg.set_fog_mode(FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::new(64, 64, TerrainKind::DeepWater),
        Arc::new(reg),
        1007,
        2,
        cfg,
    );
    let jet = world
        .spawn_unit(TeamId(0), jet_id, Vec2Fx::from_ints(10, 32))
        .unwrap();
    // Ensure jet starts at cruise altitude so dive takes the full ~70-tick descent.
    world.step_ticks(80);
    assert!(!world.unit(jet).unwrap().is_submerged);
    assert!(world.unit(jet).unwrap().altitude > Fixed::HALF);

    world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![jet],
                submerged: true,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![jet],
                destination: Vec2Fx::from_ints(58, 32),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);
    world.step_ticks(20);
    let mid = world.unit(jet).unwrap();
    assert!(!mid.is_submerged, "jet must still be diving above water");
    assert!(
        mid.vel.x.to_f32() < 4.5,
        "diving jet must not prematurely adopt patched submerged speed before is_submerged (vx={})",
        mid.vel.x.to_f32()
    );

    world.step_ticks(140);
    let sub = world.unit(jet).unwrap();
    assert!(sub.is_submerged, "jet must finish diving into water");
    assert!(
        sub.vel.x.to_f32() > 4.0,
        "submerged amphibious_jet must honor patched submerged_move_speed (vx={})",
        sub.vel.x.to_f32()
    );
}

// ============================================================================
// SC-007: Structure transport boarding and unloading work end-to-end
// ============================================================================

#[test]
fn sc007_structure_transport_boards_and_unloads_end_to_end() {
    let mut reg = (**core_registry()).clone();
    let bunker_id = UnitTypeId(240);
    let mut bunker = reg.unit_by_code_name("turret_t1").unwrap().clone();
    bunker.id = bunker_id;
    bunker.code_name = "test:bunker_transport".into();
    bunker.traits.transport_capacity = Some(4);
    bunker.traits.transport_allowed_domains = vec![MoveDomain::Land];
    reg.units.push(bunker);

    let mut cfg = MatchConfig::default_skirmish(1008, "bunker_transport");
    cfg.set_fog_mode(FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        1008,
        2,
        cfg,
    );
    let bunker_u = world
        .spawn_unit(TeamId(0), bunker_id, Vec2Fx::from_ints(14, 14))
        .unwrap();
    let tank = world
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(18, 14))
        .unwrap();

    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: bunker_u,
            passengers: vec![tank],
        },
    }]);
    world.step_ticks(240);
    assert!(
        world.unit(tank).unwrap().is_embarked(),
        "land unit must successfully board an admitted structure transport"
    );
    assert_eq!(world.unit(bunker_u).unwrap().passengers, vec![tank]);

    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: bunker_u,
            destination: Vec2Fx::from_ints(17, 14),
        },
    }]);
    world.step_ticks(60);
    assert!(
        !world.unit(tank).unwrap().is_embarked(),
        "structure transport must cleanly disembark its passengers"
    );
    assert_eq!(world.unit(bunker_u).unwrap().passengers.len(), 0);
}

// ============================================================================
// SC-011: Shift-queued orders survive embark_passenger & non-lethal carrier death
// ============================================================================

#[test]
fn sc011_embark_preserves_shift_queued_orders_across_non_lethal_release() {
    let mut reg = (**core_registry()).clone();
    let lc_id = reg.unit_by_code_name("landing_craft").unwrap().id;
    let lc_proto = reg.units.iter_mut().find(|u| u.id == lc_id).unwrap();
    lc_proto.traits.kill_passengers_on_death = Some(false);

    let mut cfg = MatchConfig::default_skirmish(1009, "keep_queue");
    cfg.set_fog_mode(FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(40, 40),
        Arc::new(reg),
        1009,
        2,
        cfg,
    );
    let lc = world
        .spawn_unit(TeamId(0), lc_id, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let tank = world
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(10, 10))
        .unwrap();
    let final_dest = Vec2Fx::from_ints(30, 10);

    world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: lc,
                passengers: vec![tank],
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackMove {
                order_id: OrderId(99),
                units: vec![tank],
                destination: final_dest,
                policy: RoutePolicy::Direct,
                queued: true,
            },
        },
    ]);
    world.step_ticks(5);
    assert!(world.unit(tank).unwrap().is_embarked());
    assert!(
        matches!(
            world.unit(tank).unwrap().order,
            UnitOrder::AttackMove { .. }
        ),
        "embarking must advance only BoardTransport and preserve the Shift-queued AttackMove"
    );

    world.step(&[SimCommand::SandboxDestroyUnit { unit: lc }]);
    world.step_ticks(20);
    let t_after = world.unit(tank).unwrap();
    assert!(!t_after.is_embarked());
    assert!(
        matches!(t_after.order, UnitOrder::AttackMove { .. }),
        "non-lethal carrier release must preserve passenger's queued AttackMove"
    );
}

// ============================================================================
// SC-010: Same-group arrival cascade & follower settling in tight clearing
// ============================================================================

#[test]
fn sc010_squad_arrival_cascade_settles_outer_tanks_in_tight_clearing() {
    let mut map = MapData::new(32, 32, TerrainKind::DeepWater);
    for y in 12..18 {
        for x in 12..18 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor));
        }
    }
    for y in 13..17 {
        for x in 4..12 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(1010, "tight_clearing");
    cfg.set_fog_mode(FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::clone(core_registry()), 1010, 2, cfg);

    let mut squad = Vec::new();
    for i in 0..12_i16 {
        let x = 5 + (i % 4);
        let y = 13 + (i / 4);
        squad.push(
            world
                .spawn_unit(TeamId(0), core_type("heavy_tank"), Vec2Fx::from_ints(x, y))
                .unwrap(),
        );
    }
    world.step(&[SimCommand::MoveSquad {
        team: TeamId(0),
        order_id: OrderId(500),
        squad_id: None,
        units: squad.clone(),
        destination: Vec2Fx::from_ints(15, 15),
        policy: RoutePolicy::Direct,
        formation: Formation::Default,
        queued: false,
    }]);
    world.step_ticks(750);
    let settled = squad
        .iter()
        .filter(|&&id| matches!(world.unit(id).unwrap().order, UnitOrder::Idle))
        .count();
    assert_eq!(
        settled, 12,
        "all 12 heavy tanks must settle cleanly in the tight 6x6 clearing without endless grinding (settled={settled}/12)"
    );
}

// ============================================================================
// SC-017: Explicit reclaim_price pays 1.0x (completed and under-construction)
// ============================================================================

#[test]
fn sc017_explicit_reclaim_price_pays_exact_1x_on_complete_and_incomplete_sites() {
    let mut reg = (**core_registry()).clone();
    let custom_id = UnitTypeId(241);
    let mut custom = reg.unit_by_code_name("turret_t1").unwrap().clone();
    custom.id = custom_id;
    custom.code_name = "test:reclaim_500".into();
    custom.cost_credits = 1_000;
    custom.traits.reclaim_price = Some(500);
    reg.units.push(custom);

    let mut cfg = MatchConfig::default_skirmish(1011, "reclaim_1x");
    cfg.set_fog_mode(FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        1011,
        2,
        cfg,
    );
    world.set_player_credits(PlayerId(0), 10_000);
    let builder = world
        .spawn_unit(TeamId(0), core_type("builder"), Vec2Fx::from_ints(10, 10))
        .unwrap();

    let site_done = world
        .spawn_unit(TeamId(0), custom_id, Vec2Fx::from_ints(12, 10))
        .unwrap();
    let before = world.player_credits(PlayerId(0));
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ReclaimTarget {
            builders: vec![builder],
            target_wreck: None,
            target_unit: Some(site_done),
            queued: false,
        },
    }]);
    world.step_ticks(1_000);
    assert!(world.unit(site_done).is_none());
    assert_eq!(
        world.player_credits(PlayerId(0)) - before,
        500,
        "completed unit with explicit reclaim_price=500 must pay 1.0x (500)"
    );

    let site_inc = world
        .spawn_unit(TeamId(0), custom_id, Vec2Fx::from_ints(12, 10))
        .unwrap();
    {
        let u = world.unit_mut(site_inc).unwrap();
        u.under_construction = true;
        u.build_progress = 500;
        u.build_progress_bits = 0.5_f32.to_bits();
        u.paid_cost = 1_000;
    }
    let before2 = world.player_credits(PlayerId(0));
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ReclaimTarget {
            builders: vec![builder],
            target_wreck: None,
            target_unit: Some(site_inc),
            queued: false,
        },
    }]);
    world.step_ticks(1_000);
    assert!(world.unit(site_inc).is_none());
    assert_eq!(
        world.player_credits(PlayerId(0)) - before2,
        500,
        "under-construction site with explicit reclaim_price=500 must pay 1.0x (500)"
    );
}

// ============================================================================
// SC-018: Laser Defense upgrade preserves capacitor energy & recharge lockout
// ============================================================================

#[test]
fn sc018_laser_defense_upgrade_preserves_capacitor_and_lockout() {
    let mut world = open_core_world(1012, 32, 32, TerrainKind::IndustrialFloor);
    world.set_player_credits(PlayerId(0), 50_000);
    let ld = world
        .spawn_unit(
            TeamId(0),
            core_type("laser_defense_t1"),
            Vec2Fx::from_ints(12, 12),
        )
        .unwrap();
    {
        let u = world.unit_mut(ld).unwrap();
        u.laser_energy_micros = 0;
        u.laser_charges = 0;
        u.laser_recharging_to_full = true;
    }
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UpgradeStructure {
            structure: ld,
            target_type: core_type("laser_defense_t2"),
        },
    }]);
    world.step_ticks(1);
    world.step(&[SimCommand::SandboxCompleteConstruction { unit: ld }]);
    let after = world.unit(ld).unwrap();
    assert_eq!(after.unit_type, core_type("laser_defense_t2"));
    assert!(
        after.laser_recharging_to_full,
        "T1->T2 Laser Defense upgrade must preserve recharge lockout"
    );
    assert!(
        after.laser_energy_micros < 50_000,
        "T1->T2 Laser Defense upgrade must not refill depleted capacitor to 100% (micros={})",
        after.laser_energy_micros
    );
}

// ============================================================================
// SC-019: place_structure_site fells overlapping destructible trees
// ============================================================================

#[test]
fn sc019_place_structure_site_fells_overlapping_destructible_trees() {
    let mut map = MapData::flat_industrial(32, 32);
    map.trees.push(MapTreePlacement {
        pos: Vec2Fx::new(Fixed::from_ratio(25, 2), Fixed::from_ratio(25, 2)),
        tree_type: 1,
        sub_type: Some(0),
    });
    let mut cfg = MatchConfig::default_skirmish(1013, "tree_fell");
    cfg.set_fog_mode(FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::clone(core_registry()), 1013, 2, cfg);
    world.set_player_credits(PlayerId(0), 50_000);
    assert_eq!(world.trees().iter().filter(|t| !t.felled).count(), 1);

    let builder = world
        .spawn_unit(TeamId(0), core_type("builder"), Vec2Fx::from_ints(10, 12))
        .unwrap();
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: core_type("turret_t1"),
            tile: TilePos::new(12, 12),
            queued: false,
        },
    }]);
    world.step_ticks(80);
    assert_eq!(
        world.trees().iter().filter(|t| !t.felled).count(),
        0,
        "placing a structure site must fell overlapping destructible trees"
    );
}

// ============================================================================
// SC-020: remove_without_wreck emits UnitDeathEvent for lethal passengers
// ============================================================================

#[test]
fn sc020_sandbox_destroy_emits_death_events_for_lethal_embarked_passengers() {
    let mut world = open_core_world(1014, 32, 32, TerrainKind::IndustrialFloor);
    let dropship = world
        .spawn_unit(TeamId(0), core_type("dropship"), Vec2Fx::from_ints(12, 12))
        .unwrap();
    let tank = world
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(12, 12))
        .unwrap();
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: vec![tank],
        },
    }]);
    world.step_ticks(120);
    assert!(world.unit(tank).unwrap().is_embarked());

    let ev = world.step(&[SimCommand::SandboxDestroyUnit { unit: dropship }]);
    let dead_ids: Vec<_> = ev.deaths.iter().map(|d| d.unit).collect();
    assert!(dead_ids.contains(&dropship));
    assert!(
        dead_ids.contains(&tank),
        "remove_without_wreck must emit UnitDeathEvent for killed passengers"
    );
}

// ============================================================================
// SC-021: swap_registry resizes ability_cooldown_until_ms
// ============================================================================

#[test]
fn sc021_swap_registry_resizes_ability_cooldown_until_ms() {
    let mut world = open_core_world(1015, 32, 32, TerrainKind::IndustrialFloor);
    let tank = world
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(10, 10))
        .unwrap();
    assert_eq!(world.unit(tank).unwrap().ability_cooldown_until_ms.len(), 0);

    let mut reg2 = (**core_registry()).clone();
    let blink_id = core_ability("gunship_blink");
    let tank_id = core_type("tank");
    reg2.units
        .iter_mut()
        .find(|u| u.id == tank_id)
        .unwrap()
        .abilities
        .push(blink_id);
    world.swap_registry(Arc::new(reg2));

    let u = world.unit(tank).unwrap();
    assert_eq!(u.ability_cooldowns.len(), 1);
    assert_eq!(
        u.ability_cooldown_until_ms.len(),
        1,
        "swap_registry must resize ability_cooldown_until_ms alongside ability_cooldowns"
    );
}

// ============================================================================
// SC-023: Surrender at 0 units marks surrendered_players & shared_control parity
// ============================================================================

#[test]
fn sc023_surrender_at_zero_units_marks_player_and_blocks_shared_control_commands() {
    let mut cfg = MatchConfig::default_skirmish(1016, "shared_surrender");
    cfg.set_fog_mode(FogMode::None);
    cfg.shared_control = true;
    cfg.players = vec![human_slot(0, 0), human_slot(1, 0), human_slot(2, 1)];
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(core_registry()),
        1016,
        2,
        cfg,
    );
    let _ally_hq = world
        .spawn_unit_for_player(
            PlayerId(1),
            core_type("command_center"),
            Vec2Fx::from_ints(6, 6),
        )
        .unwrap();
    let ally_tank = world
        .spawn_unit_for_player(PlayerId(1), core_type("tank"), Vec2Fx::from_ints(8, 8))
        .unwrap();
    let _enemy_hq = world
        .spawn_unit_for_player(
            PlayerId(2),
            core_type("command_center"),
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();

    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Surrender,
    }]);
    assert!(
        world.has_surrendered(PlayerId(0)),
        "registered non-observer player at 0 units must be marked surrendered"
    );
    assert_eq!(world.winner_team(), None);

    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(7),
            units: vec![ally_tank],
            destination: Vec2Fx::from_ints(16, 16),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    assert_eq!(world.unit(ally_tank).unwrap().order, UnitOrder::Idle);
}

// ============================================================================
// SC-024: Non-Move orders (Patrol) do not reverse solo
// ============================================================================

#[test]
fn sc024_patrol_does_not_reverse_solo_tank() {
    let mut world = open_core_world(1017, 32, 32, TerrainKind::IndustrialFloor);
    let tank = world
        .spawn_unit(TeamId(0), core_type("tank"), px(300, 300))
        .unwrap();
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Patrol {
            units: vec![tank],
            destination: px(220, 300),
            queued: false,
        },
    }]);
    world.step_ticks(12);
    let after = world.unit(tank).unwrap();
    assert!(
        after.signed_heading_deg().abs() > 15.0,
        "solo Patrol must rotate hull forward instead of reversing at heading ~0 (hdg={})",
        after.signed_heading_deg()
    );
    assert!(
        after.pos.x >= px(299, 300).x,
        "solo Patrol must not reverse West before turning around (x={})",
        after.pos.x.to_f32()
    );
}

// ============================================================================
// SC-036 + SC-038 + SC-039 + SC-040 + SC-041 + SC-042
// ============================================================================

#[test]
fn sc036_can_place_structure_tile_matches_extra_move_cost_and_deposit() {
    let mut map = MapData::flat_industrial(24, 24);
    let blocked_tile = TilePos::new(10, 10);
    let idx = usize::try_from(blocked_tile.y).unwrap() * map.width_usize()
        + usize::try_from(blocked_tile.x).unwrap();
    map.extra_move_cost[idx] = -1;

    let mut cfg = MatchConfig::default_skirmish(1018, "place_tile");
    cfg.set_fog_mode(FogMode::None);
    let world = SimWorld::with_world(map, Arc::clone(core_registry()), 1018, 2, cfg);

    assert!(
        !world.can_place_structure_tile(TeamId(0), core_type("turret_t1"), blocked_tile),
        "can_place_structure_tile must reject negative extra_move_cost tiles"
    );
    assert!(
        !world.can_place_structure_tile(TeamId(0), core_type("credits_crates"), TilePos::new(6, 6)),
        "can_place_structure_tile must reject UnitBehavior::Deposit"
    );
}

#[test]
fn sc038_negative_upkeep_is_unscaled_by_income_multiplier() {
    let mut reg = (**core_registry()).clone();
    let upkeep_id = UnitTypeId(242);
    let mut upkeep = reg.unit_by_code_name("extractor_t1").unwrap().clone();
    upkeep.id = upkeep_id;
    upkeep.code_name = "test:upkeep_drain".into();
    upkeep.traits.income_per_sec = Some(-10);
    reg.units.push(upkeep);

    let mut cfg = MatchConfig::default_skirmish(1019, "upkeep_unscaled");
    cfg.set_fog_mode(FogMode::None);
    cfg.income_multiplier_pct = 300;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(24, 24),
        Arc::new(reg),
        1019,
        2,
        cfg,
    );
    world.set_player_credits(PlayerId(0), 1_000);
    world
        .spawn_unit(TeamId(0), upkeep_id, Vec2Fx::from_ints(10, 10))
        .unwrap();

    assert_eq!(
        world.player_income_per_cycle(PlayerId(0)),
        -10,
        "negative upkeep per 40-tick cycle must remain unscaled (-10) even at 300% income multiplier"
    );
    assert_eq!(
        world.player_income_per_sec(PlayerId(0)),
        -15,
        "negative upkeep per 60-tick second (1.5x cycle) must remain unscaled (-15) even at 300% income multiplier"
    );
    world.step_ticks(40);
    assert_eq!(
        world.player_credits(PlayerId(0)),
        990,
        "40-tick cycle of -10 upkeep at 300% income multiplier must deduct exactly 10 credits (not 30)"
    );
}

#[test]
fn sc039_fog_regular_temp_area_reveal_does_not_leak_shooter_reveal_into_retained() {
    let map = MapData::flat_industrial(48, 48);
    let mut fog = FogOfWar::with_mode(&map, 2, FogMode::Regular);

    // Record a temporary shooter reveal at (40, 40) that should NOT become permanently retained.
    fog.record_shooter_reveal(
        TeamId(0),
        UnitId::new(1, 1),
        Vec2Fx::from_ints(40, 40),
        Tick(1),
    );
    assert!(fog.is_tile_visible(TeamId(0), TilePos::new(40, 40)));

    // Add a separate TempAreaReveal at (10, 10). Before SC-039, this called `retain_visible()`,
    // permanently baking the active shooter-reveal bubble at (40, 40) into `retained_visible`!
    fog.add_temp_area_reveal(TeamId(0), Vec2Fx::from_ints(10, 10), 2, 5, Tick(1));

    // Expire both reveals and refresh fog.
    let _ = fog.prune_expired_temp_area_reveals(Tick(500));
    fog.begin_refresh();
    assert_eq!(
        fog.tile_state(TeamId(0), TilePos::new(10, 10)),
        FogState::Visible,
        "FogMode::Regular retains the explicitly revealed TempAreaReveal area"
    );
    assert_ne!(
        fog.tile_state(TeamId(0), TilePos::new(40, 40)),
        FogState::Visible,
        "active shooter-reveal bubble at (40, 40) must not leak into retained_visible via TempAreaReveal"
    );
}

#[test]
fn sc040_command_center_uniqueness_is_player_scoped_for_allies() {
    let mut cfg = MatchConfig::default_skirmish(1021, "hq_player_scope");
    cfg.set_fog_mode(FogMode::None);
    cfg.players = vec![human_slot(0, 0), human_slot(1, 0), human_slot(2, 1)];
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(core_registry()),
        1021,
        2,
        cfg,
    );
    let _p0_hq = world
        .spawn_unit_for_player(
            PlayerId(0),
            core_type("command_center"),
            Vec2Fx::from_ints(8, 8),
        )
        .unwrap();

    assert!(
        !world.can_place_structure_tile_for_player(
            Some(PlayerId(0)),
            TeamId(0),
            core_type("command_center"),
            TilePos::new(16, 16),
        ),
        "player who already owns a Command Center cannot build a second one"
    );
    assert!(
        world.can_place_structure_tile_for_player(
            Some(PlayerId(1)),
            TeamId(0),
            core_type("command_center"),
            TilePos::new(16, 16),
        ),
        "allied teammate who lost their HQ must be allowed to rebuild their own Command Center"
    );
}

#[test]
fn sc041_cancel_upgrade_refunds_original_payer_and_clears_progress() {
    let mut cfg = MatchConfig::default_skirmish(1022, "cancel_upgrade");
    cfg.set_fog_mode(FogMode::None);
    cfg.shared_control = true;
    cfg.players = vec![human_slot(0, 0), human_slot(1, 0), human_slot(2, 1)];
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(core_registry()),
        1022,
        2,
        cfg,
    );
    world.set_player_credits(PlayerId(0), 10_000);
    world.set_player_credits(PlayerId(1), 10_000);

    let fac = world
        .spawn_unit_for_player(
            PlayerId(0),
            core_type("land_factory_t1"),
            Vec2Fx::from_ints(10, 10),
        )
        .unwrap();

    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UpgradeStructure {
            structure: fac,
            target_type: core_type("land_factory_t2"),
        },
    }]);
    assert!(world.player_credits(PlayerId(0)) < 10_000);
    world.step_ticks(30);
    assert!(world.unit(fac).unwrap().upgrade.is_some());

    // Transfer structure ownership to allied Player 1 (owner != original payer Player 0), then cancel.
    world.unit_mut(fac).unwrap().owner = PlayerId(1);
    world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::CancelUpgrade { structure: fac },
    }]);
    assert_eq!(
        world.player_credits(PlayerId(0)),
        10_000,
        "CancelUpgrade must refund original payer (Player 0), not current structure owner (Player 1)"
    );
    assert_eq!(world.player_credits(PlayerId(1)), 10_000);
    assert!(world.unit(fac).unwrap().upgrade.is_none());
    assert_eq!(world.unit(fac).unwrap().production_progress_rem, 0);
}

#[test]
fn sc042_share_fog_with_allies_false_isolates_allied_player_fog() {
    let mut map = MapData::flat_industrial(48, 48);
    map.scenario = Some(MapScenario {
        share_fog_with_allies: false,
        ..MapScenario::default()
    });
    let mut cfg = MatchConfig::default_skirmish(1023, "isolated_fog");
    cfg.set_fog_mode(FogMode::Regular);
    cfg.players = vec![human_slot(0, 0), human_slot(1, 0), human_slot(2, 1)];
    let mut world = SimWorld::with_world(map, Arc::clone(core_registry()), 1023, 2, cfg);
    let _p0_u = world
        .spawn_unit_for_player(PlayerId(0), core_type("tank"), Vec2Fx::from_ints(6, 6))
        .unwrap();
    let _p1_u = world
        .spawn_unit_for_player(PlayerId(1), core_type("tank"), Vec2Fx::from_ints(40, 40))
        .unwrap();
    world.step_tick();

    assert!(!world.shares_fog_with_allies());
    assert_eq!(
        world.player_fog_tile_state(PlayerId(0), TilePos::new(6, 6)),
        FogState::Visible
    );
    assert_ne!(
        world.player_fog_tile_state(PlayerId(0), TilePos::new(40, 40)),
        FogState::Visible,
        "Player 0 must not see around allied Player 1's tank when share_fog_with_allies == false"
    );
    assert_eq!(
        world.player_fog_tile_state(PlayerId(1), TilePos::new(40, 40)),
        FogState::Visible
    );
}

// ============================================================================
// SC-045 + SC-046 + SC-056: SetRallyMode producer guard, SandboxCompleteConstruction,
// strict custom survival wave parsing, TMX units objectgroup & width/height
// ============================================================================

#[test]
fn sc045_sc046_rally_producer_guard_sandbox_complete_and_strict_survival_parse() {
    let mut world = open_core_world(1024, 32, 32, TerrainKind::IndustrialFloor);
    let tank = world
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(10, 10))
        .unwrap();
    world.step(&[SimCommand::SetRallyMode {
        team: TeamId(0),
        factory: tank,
        destination: Vec2Fx::from_ints(20, 20),
        mode: RallyMode::AttackMove,
    }]);
    assert_eq!(world.unit(tank).unwrap().rally_point, None);

    let turret = world
        .spawn_unit(TeamId(0), core_type("turret_t1"), Vec2Fx::from_ints(14, 14))
        .unwrap();
    {
        let u = world.unit_mut(turret).unwrap();
        u.under_construction = true;
        u.build_progress = 500;
        u.build_progress_bits = 0.5_f32.to_bits();
    }
    let ev = world.step(&[SimCommand::SandboxCompleteConstruction { unit: turret }]);
    let t_after = world.unit(turret).unwrap();
    assert!(!t_after.under_construction);
    assert_eq!(t_after.build_progress_bits, 1.0_f32.to_bits());
    assert!(
        ev.production_completed.iter().any(|p| p.unit == turret),
        "SandboxCompleteConstruction must emit ProductionCompletedEvent"
    );

    let mut map = MapData::flat_industrial(32, 32);
    map.scenario = Some(MapScenario {
        survival_waves: Some("+0:30 - 3 totally_nonexistent_unit, 2 airship".into()),
        ..MapScenario::default()
    });
    let mut cfg = MatchConfig::default_skirmish(1025, "survival_parse");
    cfg.game_mode = "core:survival".into();
    let sw = SimWorld::with_world(map, Arc::clone(core_registry()), 1025, 2, cfg);
    let custom_waves = &sw.survival_state().unwrap().custom_waves;
    assert_eq!(custom_waves.len(), 1);
    assert_eq!(custom_waves[0].groups.len(), 1);
    assert_eq!(
        custom_waves[0].groups[0].unit_type,
        core_type("interceptor"),
        "`airship` alias must resolve to `core:interceptor` and unknown units must be dropped rather than falling back to tank"
    );
}

#[test]
fn sc056_tmx_units_objectgroup_parses_non_tree_units_with_centered_dimensions() {
    let tmx = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.2" orientation="orthogonal" renderorder="right-down" width="16" height="16" tilewidth="20" tileheight="20">
  <tileset firstgid="1" name="ground" tilewidth="20" tileheight="20" tilecount="1" columns="1">
    <tile id="0"><properties><property name="terrain" value="land"/></properties></tile>
  </tileset>
  <layer name="terrain" width="16" height="16">
    <data encoding="csv">
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
    </data>
  </layer>
  <objectgroup name="units">
    <object id="1" name="turret" type="turret" x="100" y="100" width="40" height="40">
      <properties>
        <property name="team" value="0"/>
        <property name="unit" value="turret"/>
      </properties>
    </object>
  </objectgroup>
</map>"#;
    let loaded = parse_tmx_str(tmx, "sc056_units.tmx").expect("parse TMX map");
    assert_eq!(
        loaded.map.authored_starting_units.len(),
        1,
        "<objectgroup name=\"units\"> must parse non-tree unit objects"
    );
    // x=100, w=40 -> center x=120 px = tile 6; y=100, h=40 -> center y=120 px = tile 6.
    assert_eq!(
        loaded.map.authored_starting_units[0].tile,
        TilePos::new(6, 6)
    );
}

// ============================================================================
// DA-001 + DA-002 + DA-004: Wreck salvage blocking, flying_mech air form & mod patches
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies DA-001 wreck block, DA-002 flying_mech air form, and DA-004 mod patches together"
)]
fn da001_da002_da004_wreck_block_flying_mech_air_form_and_mod_work_overrides() {
    // 1. DA-001: Support Hovertank (`can_reclaim = false`, `build_power = 4`) must NOT salvage wrecks.
    {
        let mut world = open_core_world(1026, 32, 32, TerrainKind::IndustrialFloor);
        let sh = world
            .spawn_unit(
                TeamId(0),
                core_type("support_hovertank"),
                Vec2Fx::from_ints(10, 10),
            )
            .unwrap();
        let doomed = world
            .spawn_unit(
                TeamId(1),
                core_type("heavy_tank"),
                Vec2Fx::from_ints(13, 10),
            )
            .unwrap();
        world.step(&[SimCommand::SandboxSetHealth {
            unit: doomed,
            hp: 1,
            shield: None,
        }]);
        let killer = world
            .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(15, 10))
            .unwrap();
        world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![killer],
                target: doomed,
                queued: false,
            },
        }]);
        for _ in 0..80 {
            world.step_tick();
            if !world.wrecks().is_empty() {
                break;
            }
        }
        let wid = world.wrecks().dense_slice()[0].id;
        let wreck_credits_before = world.wrecks().dense_slice()[0].remaining_credits;
        world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::ReclaimTarget {
                builders: vec![sh],
                target_wreck: Some(wid),
                target_unit: None,
                queued: false,
            },
        }]);
        world.step_ticks(60);
        assert_eq!(
            world.wrecks().dense_slice()[0].remaining_credits,
            wreck_credits_before,
            "support_hovertank must not salvage wrecks when can_reclaim = false"
        );
    }

    // 2. DA-002: Airborne `flying_mech` must turn toward target rather than flying backward/gliding.
    {
        let mut world = open_core_world(1027, 48, 48, TerrainKind::IndustrialFloor);
        let fm = world
            .spawn_unit(
                TeamId(0),
                core_type("flying_mech"),
                Vec2Fx::from_ints(24, 24),
            )
            .unwrap();
        world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![fm],
                ability: core_ability("flying_mech_transform"),
                target_point: None,
                target_unit: None,
            },
        }]);
        world.step_ticks(120);
        assert_eq!(world.unit(fm).unwrap().move_domain, MoveDomain::Air);
        world.unit_mut(fm).unwrap().set_signed_heading_deg(0.0);

        world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(44),
                units: vec![fm],
                destination: Vec2Fx::from_ints(12, 24),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        world.step_ticks(10);
        let after = world.unit(fm).unwrap();
        assert!(
            after.signed_heading_deg().abs() > 10.0,
            "airborne flying_mech must rotate its hull toward destination (hdg={})",
            after.signed_heading_deg()
        );
    }

    // 3. DA-004: Mod patches to turn_rate, production_speed_mult_pct, and deploy_ticks
    //    must cleanly override bundled `work.toml` stock values.
    {
        let mut reg = (**core_registry()).clone();
        let tank_id = core_type("tank");
        let fac2_id = core_type("land_factory_t2");
        let mt_id = core_type("mobile_turret");

        let t_proto = reg.units.iter_mut().find(|u| u.id == tank_id).unwrap();
        t_proto.turn_rate_per_tick = 2_184; // 12 deg/tick (vs stock 4.1 deg/tick)
        t_proto.traits.turn_rate_deg_per_tick = Some(12.0);

        let f_proto = reg.units.iter_mut().find(|u| u.id == fac2_id).unwrap();
        f_proto.traits.production_speed_mult_pct = Some(600); // 6x (vs stock 2x)

        let mt_proto = reg.units.iter_mut().find(|u| u.id == mt_id).unwrap();
        mt_proto.traits.deploy_ticks = Some(20); // 20t (vs stock ~167t)

        let mut cfg = MatchConfig::default_skirmish(1028, "da004_mod_patches");
        cfg.set_fog_mode(FogMode::None);
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::new(reg),
            1028,
            2,
            cfg,
        );
        world.set_player_credits(PlayerId(0), 50_000);

        let mt = world
            .spawn_unit(TeamId(0), mt_id, Vec2Fx::from_ints(10, 10))
            .unwrap();
        world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![mt],
                ability: core_ability("deploy_fortify"),
                target_point: None,
                target_unit: None,
            },
        }]);
        world.step_ticks(30);
        assert!(
            world.unit(mt).unwrap().is_deployed,
            "mod-patched deploy_ticks=20 must override bundled work.toml deploy_rate"
        );

        let fac = world
            .spawn_unit(TeamId(0), fac2_id, Vec2Fx::from_ints(16, 16))
            .unwrap();
        world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: fac,
                unit_type: tank_id,
                count: 1,
            },
        }]);
        // Stock T2 factory produces a tank in ~250 ticks (2x); patched 6x finishes in ~84 ticks.
        world.step_ticks(100);
        assert!(
            world.unit(fac).unwrap().production_queue.is_empty(),
            "mod-patched production_speed_mult_pct=600 must override bundled work.toml factory_speed"
        );

        let tank = world
            .spawn_unit(TeamId(0), tank_id, Vec2Fx::from_ints(24, 24))
            .unwrap();
        // Order a 180-degree turn (West): with stock turn_rate=4.1 deg/t and turn_accel=0.25,
        // 30 ticks can turn at most ~91.4 deg; patched 12.0 deg/t turns > 110 deg in 30 ticks.
        world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(55),
                units: vec![tank],
                destination: Vec2Fx::from_ints(4, 24),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        world.step_ticks(30);
        assert!(
            world.unit(tank).unwrap().signed_heading_deg().abs() > 110.0,
            "mod-patched turn_rate_deg_per_tick=12.0 must override bundled work.toml turn rate (got {})",
            world.unit(tank).unwrap().signed_heading_deg()
        );
    }
}

// ============================================================================
// FR-005 (SC-009): Wall-blocked replanning (`W > 80 && wall_block_ticks > 30`)
// runs on the final steering leg (`waypoint_idx == 1`), not only `>= 2`.
// ============================================================================

#[test]
fn sc009_wall_block_replan_triggers_on_final_steering_leg() {
    let mut world = open_core_world(1099, 32, 32, TerrainKind::IndustrialFloor);
    let tank = world
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(10, 14))
        .unwrap();
    // Drop a fresh building wall directly across the active final leg (`waypoint_idx == 1`).
    let _blocker = world
        .spawn_unit(
            TeamId(0),
            core_type("land_factory_t1"),
            Vec2Fx::from_ints(13, 14),
        )
        .unwrap();
    // Assign a single remaining steering leg (`waypoint_idx == 1`) heading straight through the
    // newly placed building so `leg_ticks` and `wall_block_ticks` climb organically while pinned.
    world.unit_mut(tank).unwrap().order = UnitOrder::Move {
        order_id: Some(OrderId(909)),
        waypoints: rw_sim::WaypointQueue::pair(
            Vec2Fx::from_ints(18, 14),
            Vec2Fx::from_ints(18, 14),
        ),
        waypoint_idx: 1,
        formation_offset: Vec2Fx::ZERO,
        leader: None,
        policy: RoutePolicy::Direct,
    };
    // With `W > 80 && wall_block_ticks > 30` active on `waypoint_idx == 1`, the tank clears the
    // stale final leg, replans around the blocking building, and reaches the destination.
    world.step_ticks(420);
    let after = world.unit(tank).unwrap();
    assert!(
        after.pos.x > Fixed::from_int(15),
        "SC-009: tank pinned on final leg (waypoint_idx == 1) by new building must replan around it and reach destination (pos={:?}, order={:?})",
        after.pos,
        after.order
    );
}
