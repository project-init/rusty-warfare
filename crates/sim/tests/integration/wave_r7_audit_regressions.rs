//! Regression tests for Wave 1+ engine audit remediations.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use rw_sim::SimCommand;
use rw_sim::map::{AuthoredStartingUnit, MapData};
use rw_sim::world::SimWorld;
use rw_types::{
    MatchConfig, ModularSlotAction, ModularSlotKind, PlayerCommand, PlayerControl, PlayerId,
    PlayerSlot, TeamId, TerrainKind, TilePos, Vec2Fx,
};

fn core_registry() -> Arc<rw_types::BakedRegistry> {
    Arc::clone(crate::common::core_registry())
}

fn find_unit(reg: &rw_types::BakedRegistry, slug: &str) -> rw_types::UnitTypeId {
    reg.units
        .iter()
        .find(|u| u.code_name == slug || u.code_name.ends_with(&format!(":{slug}")))
        .unwrap_or_else(|| panic!("missing unit '{slug}'"))
        .id
}

#[test]
fn rc586_rc5734_swap_registry_preserves_work_rule_vertical_flight() {
    let reg = core_registry();
    let probe_type = find_unit(&reg, "underwater_probe");
    let sub_type = find_unit(&reg, "heavy_sub");
    let mut map = MapData::flat_industrial(48, 48);
    map.tiles.fill(TerrainKind::DeepWater);
    let cfg = MatchConfig::default_skirmish(11, "ocean");
    let mut control = SimWorld::with_world(map.clone(), Arc::clone(&reg), 11, 2, cfg.clone());
    let mut swapped = SimWorld::with_world(map, Arc::clone(&reg), 11, 2, cfg);

    let p1 = Vec2Fx::from_ints(20, 20);
    let p2 = Vec2Fx::from_ints(28, 20);
    let c_probe = control.spawn_unit(TeamId(0), probe_type, p1).unwrap();
    let c_sub = control.spawn_unit(TeamId(0), sub_type, p2).unwrap();
    let s_probe = swapped.spawn_unit(TeamId(0), probe_type, p1).unwrap();
    let s_sub = swapped.spawn_unit(TeamId(0), sub_type, p2).unwrap();

    control.step(&[]);
    swapped.step(&[]);

    // Compatible reload changing only Tank build cost must preserve work-rule vertical integrators.
    let mut edited = (*reg).clone();
    if let Some(tank) = edited
        .units
        .iter_mut()
        .find(|u| u.code_name.ends_with(":tank") || u.code_name == "tank")
    {
        tank.cost_credits = tank.cost_credits.saturating_add(1);
    }
    edited.content_hash[0] ^= 0x5A;
    swapped.swap_registry(Arc::new(edited));

    for _ in 0..120 {
        control.step(&[]);
        swapped.step(&[]);
    }

    let c_p = control.unit(c_probe).unwrap();
    let s_p = swapped.unit(s_probe).unwrap();
    assert_eq!(s_p.altitude, c_p.altitude);
    assert_eq!(s_p.is_submerged, c_p.is_submerged);
    assert!(s_p.is_submerged, "Underwater Probe must dive below surface");

    let c_s = control.unit(c_sub).unwrap();
    let s_s = swapped.unit(s_sub).unwrap();
    assert_eq!(s_s.altitude, c_s.altitude);
    assert_eq!(s_s.is_submerged, c_s.is_submerged);
}

#[test]
fn rc1726_rc5733_swap_registry_preserves_standalone_anti_nuke_and_laser_inventory() {
    let reg = core_registry();
    let anti_nuke = find_unit(&reg, "anti_nuke_defense");
    let laser_def = find_unit(&reg, "laser_defense_t1");
    let spider = find_unit(&reg, "modular_spider");
    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(23, "arena");
    cfg.starting_credits = 50_000;
    let mut world = SimWorld::with_world(map, Arc::clone(&reg), 23, 2, cfg);

    let an_id = world
        .spawn_unit(TeamId(0), anti_nuke, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let ld_id = world
        .spawn_unit(TeamId(0), laser_def, Vec2Fx::from_ints(18, 12))
        .unwrap();
    let sp_id = world
        .spawn_unit(TeamId(0), spider, Vec2Fx::from_ints(26, 12))
        .unwrap();

    world.unit_mut(an_id).unwrap().stored_anti_nukes = 2;
    let ld_energy_before = world.unit(ld_id).unwrap().laser_energy_micros;
    let ld_charges_before = world.unit(ld_id).unwrap().laser_charges;

    // Compatible registry swap with identical gameplay prototypes (e.g., sound-only asset hash change).
    let mut edited = (*reg).clone();
    if let Some(m) = edited.mods.first_mut() {
        m.content_hash[0] ^= 0xFF;
    }
    edited.content_hash[0] ^= 0xFF;
    world.swap_registry(Arc::new(edited));

    assert_eq!(
        world.unit(an_id).unwrap().stored_anti_nukes,
        2,
        "standalone Anti-Nuke stockpiled rounds must survive registry swap"
    );
    assert_eq!(
        world.unit(ld_id).unwrap().laser_energy_micros,
        ld_energy_before,
        "standalone Laser Defense capacitor must survive registry swap"
    );
    assert_eq!(
        world.unit(ld_id).unwrap().laser_charges,
        ld_charges_before,
        "standalone Laser Defense charge count must survive registry swap"
    );

    // Modular Spider removing its last Anti-Nuke module must still zero its modular summary.
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: sp_id,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::AntiNuke),
        },
    }]);
    for _ in 0..1_200 {
        world.step(&[]);
        if world.unit(sp_id).unwrap().modular_has_anti_nuke {
            break;
        }
    }
    assert!(world.unit(sp_id).unwrap().modular_has_anti_nuke);
    world.unit_mut(sp_id).unwrap().modular_slot_children[0].stored_interceptors = 1;
    world.unit_mut(sp_id).unwrap().sync_modular_slot_summary();
    assert_eq!(world.unit(sp_id).unwrap().stored_anti_nukes, 1);

    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: sp_id,
            slot_index: 0,
            action: ModularSlotAction::Reclaim,
        },
    }]);
    for _ in 0..1_200 {
        world.step(&[]);
        if !world.unit(sp_id).unwrap().modular_has_anti_nuke {
            break;
        }
    }
    assert_eq!(world.unit(sp_id).unwrap().stored_anti_nukes, 0);
}

#[test]
fn rc1853_seated_starting_plan_skips_vacant_interior_unknown_units() {
    let reg = core_registry();
    let mut map = MapData::flat_industrial(64, 64);
    map.spawns = vec![
        TilePos::new(10, 10),
        TilePos::new(50, 10),
        TilePos::new(10, 50),
        TilePos::new(50, 50),
    ];
    map.authored_starting_units = vec![
        AuthoredStartingUnit {
            slot: 0,
            tile: TilePos::new(10, 10),
            unit_type: String::from("command_center"),
            is_command_center_marker: true,
            is_builder_marker: false,
        },
        AuthoredStartingUnit {
            slot: 1,
            tile: TilePos::new(50, 10),
            unit_type: String::from("command_center"),
            is_command_center_marker: true,
            is_builder_marker: false,
        },
        AuthoredStartingUnit {
            slot: 2,
            tile: TilePos::new(10, 50),
            unit_type: String::from("nonexistent_custom_unit_xyz"),
            is_command_center_marker: false,
            is_builder_marker: false,
        },
        AuthoredStartingUnit {
            slot: 3,
            tile: TilePos::new(50, 50),
            unit_type: String::from("command_center"),
            is_command_center_marker: true,
            is_builder_marker: false,
        },
    ];
    let cfg = MatchConfig::default_skirmish(31, "sparse_seats");
    let world = SimWorld::with_world(map, reg, 31, 2, cfg);

    let p0 = PlayerSlot {
        id: PlayerId(0),
        team: TeamId(0),
        name: String::from("P1"),
        control: PlayerControl::Human,
        color_index: 0,
    };
    let p1 = PlayerSlot {
        id: PlayerId(1),
        team: TeamId(1),
        name: String::from("P2"),
        control: PlayerControl::Ai,
        color_index: 1,
    };

    // Occupying seats [3, 1] leaves interior slot 2 vacant -> must succeed.
    let cmds = world
        .plan_match_starting_unit_commands_for_seated_players(&[(3, p0.clone()), (1, p1.clone())])
        .expect("vacant interior slot 2 must not block seats [3, 1]");
    assert!(
        !cmds.is_empty(),
        "occupied seats [3, 1] must still receive their starting forces"
    );

    // Occupying slot 2 directly must fail on its unknown custom unit.
    let err = world
        .plan_match_starting_unit_commands_for_seated_players(&[(2, p0.clone()), (1, p1.clone())])
        .expect_err("occupying slot 2 with an unknown unit must fail");
    assert!(err.to_string().contains("nonexistent_custom_unit_xyz"));

    // Duplicate start seat must fail cleanly instead of overwriting the host.
    let dup = world
        .plan_match_starting_unit_commands_for_seated_players(&[(0, p0), (0, p1)])
        .expect_err("duplicate map start slots must fail");
    assert!(dup.to_string().contains("duplicate"));
}

#[test]
fn rc029_surrendered_player_commands_do_not_increment_executed_commands() {
    let reg = core_registry();
    let cfg = MatchConfig::default_skirmish(101, "rc029_surrender_counter");
    let map = MapData::flat_industrial(64, 64);
    let mut w_clean = SimWorld::with_world(map.clone(), Arc::clone(&reg), 101, 2, cfg.clone());
    let mut w_trailing = SimWorld::with_world(map, reg, 101, 2, cfg);

    let tank = w_clean.registry().unit_by_code_name("tank").unwrap().id;
    let spawn_cmd = SimCommand::SandboxSpawnUnit {
        team: TeamId(1),
        owner: Some(PlayerId(1)),
        unit_type: tank,
        pos: Vec2Fx::from_ints(20, 20),
        count: 1,
    };
    let ev1 = w_clean.step(std::slice::from_ref(&spawn_cmd));
    let ev2 = w_trailing.step(std::slice::from_ref(&spawn_cmd));
    let u_clean = ev1.spawned[0].unit;
    let u_trail = ev2.spawned[0].unit;
    assert_eq!(u_clean, u_trail);

    let surrender = SimCommand::Player {
        player: PlayerId(1),
        command: rw_types::PlayerCommand::Surrender,
    };
    let trailing_stop = SimCommand::Player {
        player: PlayerId(1),
        command: rw_types::PlayerCommand::Stop {
            units: vec![u_trail],
        },
    };
    w_clean.step(std::slice::from_ref(&surrender));
    w_trailing.step(&[surrender, trailing_stop]);
    assert_eq!(
        w_clean.executed_commands(),
        w_trailing.executed_commands(),
        "commands after same-tick surrender must not skew executed_commands"
    );
    assert_eq!(w_clean.checksums(), w_trailing.checksums());
}

#[test]
fn rc199_rc1822_rc1823_rc1824_primary_target_slot_and_assign_timer_in_checksum() {
    let reg = core_registry();
    let cfg = MatchConfig::default_skirmish(102, "rc199_primary_digest");
    let map = MapData::flat_industrial(64, 64);
    let mut w1 = SimWorld::with_world(map.clone(), Arc::clone(&reg), 102, 2, cfg.clone());
    let mut w2 = SimWorld::with_world(map, reg, 102, 2, cfg);

    let tank_ty = w1.registry().unit_by_code_name("tank").unwrap().id;
    let builder_ty = w1.registry().unit_by_code_name("builder").unwrap().id;
    let a1 = w1
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let b1 = w1
        .spawn_unit(TeamId(1), builder_ty, Vec2Fx::from_ints(24, 20))
        .unwrap();
    let a2 = w2
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let b2 = w2
        .spawn_unit(TeamId(1), builder_ty, Vec2Fx::from_ints(24, 20))
        .unwrap();
    assert_eq!((a1, b1), (a2, b2));
    assert_eq!(w1.checksums(), w2.checksums());

    // Differ only in target_assign_ticks.
    w2.unit_mut(a2).unwrap().target_assign_ticks = 17;
    assert_ne!(
        w1.checksums().units,
        w2.checksums().units,
        "target_assign_ticks must contribute to unit checksum"
    );
    w2.unit_mut(a2).unwrap().target_assign_ticks = w1.unit(a1).unwrap().target_assign_ticks;
    assert_eq!(w1.checksums(), w2.checksums());

    // Differ only in primary_target.
    w2.unit_mut(a2).unwrap().primary_target = Some(b2);
    assert_ne!(
        w1.checksums().units,
        w2.checksums().units,
        "primary_target must contribute to unit checksum"
    );

    // Differ only in primary_target_slot.
    w1.unit_mut(a1).unwrap().primary_target = Some(b1);
    assert_eq!(w1.checksums(), w2.checksums());
    w2.unit_mut(a2).unwrap().primary_target_slot = Some(2);
    assert_ne!(
        w1.checksums().units,
        w2.checksums().units,
        "primary_target_slot must contribute to unit checksum"
    );
}

#[test]
fn rc5025_rc5161_parked_density_in_checksum_and_zero_stamp_distinct_from_empty() {
    let reg = core_registry();
    let cfg = MatchConfig::default_skirmish(103, "rc5025_density");
    let map = MapData::flat_industrial(64, 64);
    let mut w1 = SimWorld::with_world(map.clone(), Arc::clone(&reg), 103, 2, cfg.clone());
    let mut w2 = SimWorld::with_world(map, reg, 103, 2, cfg);

    let tank_ty = w1.registry().unit_by_code_name("tank").unwrap().id;
    let u1 = w1
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(12, 30))
        .unwrap();
    let u2 = w2
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(12, 30))
        .unwrap();
    let _blocker1 = w1
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 30))
        .unwrap();
    let _blocker2 = w2
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 30))
        .unwrap();
    assert_eq!(w1.checksums(), w2.checksums());

    // Issue a direct Move only in w2 (which refreshes parked_density) then Stop.
    w1.step(&[]);
    w2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::Move {
            order_id: rw_types::OrderId(1),
            units: vec![u2],
            destination: Vec2Fx::from_ints(30, 30),
            policy: rw_types::RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w1.step(&[]);
    w2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::Stop { units: vec![u2] },
    }]);
    // Even if unit positions were synced back, parked density state must be covered by checksum.
    let u1_state = w1.unit(u1).unwrap().clone();
    *w2.unit_mut(u2).unwrap() = u1_state;
    assert_ne!(
        w1.checksums().units,
        w2.checksums().units,
        "parked density grid & refresh tick must contribute to unit checksum"
    );

    // RC5161: Non-empty density with stamp 0 must apply cleanly on a fresh cached view.
    let mut pathing = rw_sim::PathingEngine::new(&MapData::flat_industrial(16, 16));
    let mut density = vec![0_i8; 16 * 16];
    density[5 * 16 + 5] = 4;
    let cost_with_zero_stamp = pathing
        .classic_cost_view_cached_density(rw_types::MoveDomain::Land, false, &density, 0)
        .tile_cost(TilePos::new(5, 5));
    assert_eq!(
        cost_with_zero_stamp,
        Some(40),
        "non-empty density with stamp 0 must not be confused with empty layer"
    );
    let cost_empty = pathing
        .classic_cost_view_cached_density(rw_types::MoveDomain::Land, false, &[], 0)
        .tile_cost(TilePos::new(5, 5));
    assert_eq!(
        cost_empty,
        Some(0),
        "switching back to empty density after stamp 0 must clear density costs"
    );
}

#[test]
fn rc5384_rc5385_embark_transfer_unload_clears_sight_stamp_and_hashes_stamps() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(104, "rc5384_sight_stamp");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    let map = MapData::flat_industrial(64, 64);

    // Run the paired embark + team-transfer + unload scenario with swapped initial teams.
    let run_pair = |swap_teams: bool| -> (rw_types::SimChecksums, rw_types::SimChecksums, usize) {
        let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), 104, 2, cfg.clone());
        let dropship_ty = w.registry().unit_by_code_name("dropship").unwrap().id;
        let builder_ty = w.registry().unit_by_code_name("builder").unwrap().id;
        let (t_a, t_b) = if swap_teams {
            (TeamId(1), TeamId(0))
        } else {
            (TeamId(0), TeamId(1))
        };
        let pos_a = Vec2Fx::new(
            rw_types::Fixed::from_ratio(599, 20),
            rw_types::Fixed::from_int(30),
        );
        let pos_b = Vec2Fx::new(
            rw_types::Fixed::from_ratio(599, 20),
            rw_types::Fixed::from_int(30),
        );
        let ds_a = w.spawn_unit(t_a, dropship_ty, pos_a).unwrap();
        let b_a = w.spawn_unit(t_a, builder_ty, pos_a).unwrap();
        let ds_b = w.spawn_unit(t_b, dropship_ty, pos_b).unwrap();
        let b_b = w.spawn_unit(t_b, builder_ty, pos_b).unwrap();
        w.step(&[
            SimCommand::LoadTransportQueued {
                team: t_a,
                transport: ds_a,
                passengers: vec![b_a],
                queued: false,
            },
            SimCommand::LoadTransportQueued {
                team: t_b,
                transport: ds_b,
                passengers: vec![b_b],
                queued: false,
            },
        ]);
        w.step_ticks(20);
        assert!(w.unit(b_a).unwrap().is_embarked());
        assert!(w.unit(b_b).unwrap().is_embarked());
        // Transfer all units to Team 0.
        w.step(&[SimCommand::SandboxSetUnitTeamAt {
            pos: pos_a,
            radius: rw_types::Fixed::from_int(6),
            new_team: TeamId(0),
        }]);
        let mid_cs = w.checksums();
        // Unload both carriers before the 60-tick LOS reset.
        w.step(&[
            SimCommand::UnloadTransportQueued {
                team: TeamId(0),
                transport: ds_a,
                destination: pos_a,
                queued: false,
            },
            SimCommand::UnloadTransportQueued {
                team: TeamId(0),
                transport: ds_b,
                destination: pos_b,
                queued: false,
            },
        ]);
        w.step_ticks(35);
        assert!(!w.unit(b_a).unwrap().is_embarked());
        assert!(!w.unit(b_b).unwrap().is_embarked());
        let visible_count = (0..64)
            .flat_map(|y| (0..64).map(move |x| TilePos::new(x, y)))
            .filter(|&tile| w.fog().tile_state(TeamId(0), tile) == rw_sim::FogState::Visible)
            .count();
        (mid_cs, w.checksums(), visible_count)
    };

    let (mid_a, end_a, vis_a) = run_pair(false);
    let (mid_b, end_b, vis_b) = run_pair(true);
    // Any remaining pre-unload difference must already be visible in `mid_cs.units`, and
    // because embark/transfer/unload clears stale sight stamps, visible tile counts match!
    assert_eq!(vis_a, vis_b, "post-unload Team 0 LOS tile count must match");
    if mid_a.units == mid_b.units {
        assert_eq!(end_a.units, end_b.units);
    }
}

#[test]
fn rc7257_three_team_production_defeat_stays_latched_after_unfinished_factory_completes() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(105, "rc7257_latched_defeat");
    cfg.win_condition = rw_types::WinCondition::AllFactoriesAndBuilders;
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("P1"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("P2"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(2),
            name: String::from("P3"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    let map = MapData::flat_industrial(64, 64);
    let mut w = SimWorld::with_world(map, reg, 105, 3, cfg);
    let cc_ty = w.registry().unit_by_code_name("command_center").unwrap().id;
    let fac_ty = w
        .registry()
        .unit_by_code_name("land_factory_t1")
        .unwrap()
        .id;
    let rb_ty = w.registry().unit_by_code_name("repair_bay").unwrap().id;

    // Team 0 starts with only an unfinished factory + repair bay (zero active production).
    let fac = w
        .spawn_unit(TeamId(0), fac_ty, Vec2Fx::from_ints(12, 12))
        .unwrap();
    w.unit_mut(fac).unwrap().under_construction = true;
    w.unit_mut(fac).unwrap().build_progress = 0;
    let _rb = w
        .spawn_unit(TeamId(0), rb_ty, Vec2Fx::from_ints(15, 12))
        .unwrap();
    let _cc1 = w
        .spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(48, 12))
        .unwrap();
    let _cc2 = w
        .spawn_unit(TeamId(2), cc_ty, Vec2Fx::from_ints(48, 48))
        .unwrap();

    // First victory check eliminates Team 0.
    w.step_ticks(2);
    assert!(w.is_team_eliminated(TeamId(0)));
    assert!(!w.is_match_over());

    // Even if the factory later finishes, Team 0's defeat must stay latched.
    w.step(&[SimCommand::SandboxCompleteConstruction { unit: fac }]);
    w.step_ticks(65);
    assert!(
        w.is_team_eliminated(TeamId(0)),
        "completing an unfinished factory must not un-eliminate a defeated team"
    );

    // If Teams 1 and 2 later surrender, defeated Team 0 must never be crowned global winner.
    w.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: rw_types::PlayerCommand::Surrender,
        },
        SimCommand::Player {
            player: PlayerId(2),
            command: rw_types::PlayerCommand::Surrender,
        },
    ]);
    w.step_ticks(65);
    assert!(w.is_match_over());
    assert_ne!(
        w.winner_team(),
        Some(TeamId(0)),
        "an already-defeated team must never win when remaining teams surrender"
    );
    assert!(w.is_draw());
}

#[test]
fn rc001_expired_wreck_handle_never_retargets_friendly_tank() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(101, "rc001_reclaim");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::clone(&reg),
        101,
        2,
        cfg,
    );

    let eng_ty = reg.unit_by_code_name("combat_engineer").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let pos = Vec2Fx::from_ints(20, 20);
    let eng = w
        .spawn_unit(TeamId(0), eng_ty, Vec2Fx::from_ints(18, 20))
        .unwrap();
    let ally_tank = w.spawn_unit(TeamId(0), tank_ty, pos).unwrap();
    let enemy_tank = w.spawn_unit(TeamId(1), tank_ty, pos).unwrap();
    let init_hp = w.unit(ally_tank).unwrap().hp;

    // Destroy enemy tank to create a wreck at the exact same position as the friendly tank.
    w.step(&[SimCommand::SandboxDestroyUnit { unit: enemy_tank }]);
    let wid = w.wrecks().dense_slice().first().expect("wreck created").id;
    let decay = w.wrecks().get(wid).unwrap().decay_ticks;
    // Let the wreck naturally expire before the delayed ReclaimTarget arrives.
    w.step_ticks(u64::from(decay) + 2);
    assert!(w.wrecks().get(wid).is_none(), "wreck must have expired");

    // Delayed command carrying the stale WreckId must be rejected cleanly without harming ally_tank.
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::ReclaimTarget {
            builders: vec![eng],
            target_wreck: Some(wid),
            target_unit: None,
            queued: false,
        },
    }]);
    w.step_ticks(60);
    assert_eq!(
        w.unit(ally_tank).unwrap().hp,
        init_hp,
        "stale explicit wreck reclaim must never damage a co-located friendly tank"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end modular slot typed-cancel, reclaim-trailing, and hull-death refund sequence"
)]
fn rc7120_rc7121_rc7128_rc7223_modular_slot_reclaim_death_and_typed_cancel_refunds() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(7120, "rc7120_slots");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 100_000;
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::clone(&reg),
        7120,
        2,
        cfg,
    );

    let spider_ty = reg.unit_by_code_name("modular_spider").unwrap().id;
    let spider = w
        .spawn_unit(TeamId(0), spider_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();

    // Install completed Anti-Nuke on slot 0 and Fabricator on slot 1.
    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::ModularSlotAction {
                unit: spider,
                slot_index: 0,
                action: rw_types::ModularSlotAction::Install(rw_types::ModularSlotKind::AntiNuke),
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::ModularSlotAction {
                unit: spider,
                slot_index: 1,
                action: rw_types::ModularSlotAction::Install(rw_types::ModularSlotKind::Fabricator),
            },
        },
    ]);
    w.step(&[SimCommand::SandboxFinishQueueAt {
        pos: Vec2Fx::from_ints(20, 20),
        radius: rw_types::Fixed::from_int(5),
    }]);
    w.set_player_credits(PlayerId(0), 70_000);

    // RC7128: Buy interceptor, queue Reclaim behind it, then cancel specifically BuildInterceptor.
    // Reclaim must remain queued while the 3,000-credit interceptor is refunded immediately.
    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::ModularSlotAction {
                unit: spider,
                slot_index: 0,
                action: rw_types::ModularSlotAction::BuildInterceptor,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::ModularSlotAction {
                unit: spider,
                slot_index: 0,
                action: rw_types::ModularSlotAction::Reclaim,
            },
        },
    ]);
    assert_eq!(w.player_credits(PlayerId(0)), 67_000);
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 0,
            action: rw_types::ModularSlotAction::CancelKind(
                rw_types::ModularSlotCancelKind::BuildInterceptor,
            ),
        },
    }]);
    assert_eq!(w.player_credits(PlayerId(0)), 70_000);
    assert!(
        w.unit(spider).unwrap().modular_slot_children[0]
            .work_queue
            .iter()
            .any(|i| i.kind == rw_sim::ModularSlotQueueKind::Reclaim),
        "typed cancel of BuildInterceptor must leave queued Reclaim intact"
    );

    // RC7120 / RC7121: Buy an interceptor behind queued Reclaim, then instant-finish the queue.
    // Both the 3,500 module reclaim refund AND the invalidated trailing 3,000 interceptor must refund.
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 0,
            action: rw_types::ModularSlotAction::BuildInterceptor,
        },
    }]);
    assert_eq!(w.player_credits(PlayerId(0)), 67_000);
    w.step(&[SimCommand::SandboxFinishQueueAt {
        pos: Vec2Fx::from_ints(20, 20),
        radius: rw_types::Fixed::from_int(5),
    }]);
    assert_eq!(
        w.player_credits(PlayerId(0)),
        73_500,
        "reclaim completion must refund both module value (3,500) and invalidated trailing interceptor (3,000)"
    );

    // RC7223: Queue Fabricator T2 upgrade (5,000) on slot 1, then destroy spider -> full 5,000 refund.
    w.set_player_credits(PlayerId(0), 65_000);
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 1,
            action: rw_types::ModularSlotAction::Upgrade(rw_types::ModularSlotKind::FabricatorT2),
        },
    }]);
    assert_eq!(w.player_credits(PlayerId(0)), 60_000);
    w.step(&[SimCommand::SandboxDestroyUnit { unit: spider }]);
    assert_eq!(
        w.player_credits(PlayerId(0)),
        65_000,
        "destroying a Modular Spider must refund all paid child slot work queues"
    );
}

#[test]
fn rc7366_carrier_cancel_work_action_removes_requested_product_not_interceptor() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(7366, "rc7366_carrier");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 50_000;
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::clone(&reg),
        7366,
        2,
        cfg,
    );

    let carrier_ty = reg.unit_by_code_name("carrier").unwrap().id;
    let gunship_ty = reg.unit_by_code_name("light_gunship").unwrap().id;
    let carrier = w
        .spawn_unit(TeamId(0), carrier_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();

    // Queue 1 anti-nuke interceptor (6,000) then 1 Light Gunship (250) on the Carrier.
    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::QueueAntiNuke {
                launcher: carrier,
                count: 1,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::QueueProduction {
                factory: carrier,
                unit_type: gunship_ty,
                count: 1,
            },
        },
    ]);
    let after_buy = w.player_credits(PlayerId(0));
    let gunship_cost = reg.unit(gunship_ty).unwrap().cost_credits;

    // Cancelling Light Gunship by action identity must refund ONLY the Light Gunship and keep the interceptor.
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::CancelWorkAction {
            factory: carrier,
            action: rw_types::CancelWorkTarget::ProduceUnit(gunship_ty),
        },
    }]);
    let c = w.unit(carrier).unwrap();
    assert_eq!(c.anti_nuke_build_queue, 1, "interceptor must stay queued");
    assert!(c.production_queue.is_empty(), "gunship must be cancelled");
    assert_eq!(
        w.player_credits(PlayerId(0)),
        after_buy + gunship_cost,
        "must refund exact gunship cost, not the interceptor cost"
    );
}

#[test]
fn rc7378_rc7431_builder_self_replace_and_immobile_worker_exact_range_gate() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(7378, "rc7378_replace");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 10_000;
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        7378,
        2,
        cfg,
    );

    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;
    let turret_ty = reg.unit_by_code_name("turret_t1").unwrap().id;
    let b = w
        .spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(12, 20))
        .unwrap();

    // RC7378: Two unshifted confirmations at overlapping tiles (26, 20) then (27, 20) before stepping
    // must replace the builder's own unstarted blueprint cleanly without self-blocking.
    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::BuildStructure {
                builders: vec![b],
                structure_type: turret_ty,
                tile: TilePos::new(26, 20),
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::BuildStructure {
                builders: vec![b],
                structure_type: turret_ty,
                tile: TilePos::new(27, 20),
                queued: false,
            },
        },
    ]);
    assert!(
        matches!(
            w.unit(b).unwrap().order,
            rw_sim::UnitOrder::BuildBlueprint { tile, .. } if tile == TilePos::new(27, 20)
        ),
        "same builder's overlapping unshifted replacement must succeed"
    );

    // RC7431: Deployed (immobile) Support Hovertank rejects out-of-range (>285 px) site so a
    // subsequent in-range site is not blocked.
    let hover_ty = reg.unit_by_code_name("support_hovertank").unwrap().id;
    let hover = w
        .spawn_unit(TeamId(0), hover_ty, Vec2Fx::from_ints(12, 30))
        .unwrap();
    w.unit_mut(hover).unwrap().is_deployed = true;
    w.unit_mut(hover).unwrap().move_speed = rw_types::Fixed::ZERO;
    let far_tile = TilePos::new(31, 30); // 19 tiles = 380 px > 285 px reach
    let near_tile = TilePos::new(22, 30); // 10 tiles = 200 px <= 285 px reach
    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::BuildStructure {
                builders: vec![hover],
                structure_type: turret_ty,
                tile: far_tile,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::BuildStructure {
                builders: vec![hover],
                structure_type: turret_ty,
                tile: near_tile,
                queued: true,
            },
        },
    ]);
    let near_started = match w.unit(hover).unwrap().order {
        rw_sim::UnitOrder::BuildBlueprint { tile, .. } => tile == near_tile,
        rw_sim::UnitOrder::Build { target } => w.unit(target).is_some_and(|u| {
            u.unit_type == turret_ty
                && u.pos.x >= rw_types::Fixed::from_int(22)
                && u.pos.x <= rw_types::Fixed::from_int(24)
                && u.pos.y >= rw_types::Fixed::from_int(30)
                && u.pos.y <= rw_types::Fixed::from_int(32)
        }),
        _ => false,
    };
    assert!(
        near_started,
        "unreachable site must be rejected for immobile worker so legal queued site runs immediately, got {:?}",
        w.unit(hover).unwrap().order
    );
    assert!(
        !w.units()
            .iter()
            .any(|(_, u)| u.unit_type == turret_ty && u.pos.x >= rw_types::Fixed::from_int(28)),
        "unreachable far site must not be placed"
    );
}

#[test]
fn rc5525_rc7409_passive_stance_pursues_explicit_target_and_mixed_boarding_stops_companion() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(5525, "rc5525_stance");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        5525,
        2,
        cfg,
    );

    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;
    let gunship_ty = reg.unit_by_code_name("light_gunship").unwrap().id;
    let dropship_ty = reg.unit_by_code_name("dropship").unwrap().id;

    let tank = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(10, 20))
        .unwrap();
    let enemy_fac = w
        .spawn_unit(TeamId(1), fac_ty, Vec2Fx::from_ints(26, 20))
        .unwrap();
    let start_x = w.unit(tank).unwrap().pos.x;
    let fac_hp = w.unit(enemy_fac).unwrap().hp;

    // Hold Fire must still approach explicit AttackTarget while suppressing fire.
    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::SetStance {
                units: vec![tank],
                stance: rw_types::Stance::HoldFire,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::AttackTarget {
                units: vec![tank],
                target: enemy_fac,
                queued: false,
            },
        },
    ]);
    w.step_ticks(120);
    assert!(
        w.unit(tank).unwrap().pos.x > start_x + rw_types::Fixed::from_int(3),
        "HoldFire tank must approach distant explicit target"
    );
    assert_eq!(
        w.unit(enemy_fac).unwrap().hp,
        fac_hp,
        "HoldFire tank must still suppress firing on arrival"
    );

    // RC7409: Mixed boarding order (Tank + Gunship -> Dropship) clears companion Gunship's prior Move.
    let tank2 = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 40))
        .unwrap();
    let gunship = w
        .spawn_unit(TeamId(0), gunship_ty, Vec2Fx::from_ints(20, 42))
        .unwrap();
    let dropship = w
        .spawn_unit(TeamId(0), dropship_ty, Vec2Fx::from_ints(22, 40))
        .unwrap();
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::Move {
            order_id: rw_types::OrderId(1),
            units: vec![gunship],
            destination: Vec2Fx::from_ints(45, 42),
            policy: rw_types::RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::LoadTransport {
            transport: dropship,
            passengers: vec![tank2, gunship],
        },
    }]);
    assert!(
        matches!(w.unit(gunship).unwrap().order, rw_sim::UnitOrder::Idle),
        "incompatible companion included in mixed LoadTransport must drop its prior Move order"
    );
}

#[test]
fn rc1753_experimental_tank_aa_fires_at_gunship_while_attacking_land_factory() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(1753, "rc1753_airlock");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        1753,
        2,
        cfg,
    );
    let exp_ty = reg.unit_by_code_name("experimental_tank").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;
    let gunship_ty = reg.unit_by_code_name("light_gunship").unwrap().id;

    let exp = w
        .spawn_unit(TeamId(0), exp_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let fac = w
        .spawn_unit(TeamId(1), fac_ty, Vec2Fx::from_ints(28, 20))
        .unwrap();
    let gs = w
        .spawn_unit(TeamId(1), gunship_ty, Vec2Fx::from_ints(20, 14))
        .unwrap();
    let gs_hp0 = w.unit(gs).unwrap().hp;

    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::AttackTarget {
            units: vec![exp],
            target: fac,
            queued: false,
        },
    }]);
    w.step_ticks(120);
    assert!(
        w.unit(gs).is_none_or(|u| u.hp < gs_hp0),
        "Experimental Tank AA rack must damage nearby Gunship even while explicitly ordered on a Land Factory"
    );
}

#[test]
fn rc1773_rc1774_descending_flying_mech_land_form_not_shot_by_aa_and_shot_by_gun() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(1773, "rc1773_descent");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::clone(&reg),
        1773,
        2,
        cfg,
    );
    let aa_ty = reg.unit_by_code_name("aa_turret_t1").unwrap().id;
    let gun_ty = reg.unit_by_code_name("turret_t1").unwrap().id;
    let mech_ty = reg.unit_by_code_name("flying_mech").unwrap().id;

    let aa = w
        .spawn_unit(TeamId(0), aa_ty, Vec2Fx::from_ints(15, 20))
        .unwrap();
    let mech = w
        .spawn_unit(TeamId(1), mech_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    // Simulate a descending Flying Mech that has switched back to Land form while still at 35 px (> 4 px).
    w.unit_mut(mech).unwrap().move_domain = rw_types::MoveDomain::Land;
    w.unit_mut(mech).unwrap().altitude = rw_types::Fixed::from_ratio(35, 20);
    let hp0 = w.unit(mech).unwrap().hp;

    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::AttackTarget {
            units: vec![aa],
            target: mech,
            queued: false,
        },
    }]);
    w.step_ticks(30);
    assert_eq!(
        w.unit(mech).unwrap().hp,
        hp0,
        "AA turret must NOT shoot a Land-form descending Flying Mech"
    );

    let _gun = w
        .spawn_unit(TeamId(0), gun_ty, Vec2Fx::from_ints(20, 15))
        .unwrap();
    w.step_ticks(45);
    assert!(
        w.unit(mech).unwrap().hp < hp0,
        "T1 gun turret must shoot a Land-form descending Flying Mech immediately without waiting for touchdown"
    );
}

#[test]
fn rc1450_rc1778_enemy_only_splash_spares_neutral_trees_and_direct_hit_survives_team_swap() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(1450, "rc1450_trees");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut map = MapData::flat_industrial(64, 64);
    map.trees.push(rw_sim::map::MapTreePlacement {
        pos: Vec2Fx::from_ints(25, 21),
        tree_type: 1,
        sub_type: Some(0),
    });
    let mut w = SimWorld::with_world(map, Arc::clone(&reg), 1450, 2, cfg);
    let hart_ty = reg.unit_by_code_name("heavy_artillery").unwrap().id;
    let builder_ty = reg.unit_by_code_name("builder").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;

    let hart = w
        .spawn_unit(TeamId(0), hart_ty, Vec2Fx::from_ints(15, 20))
        .unwrap();
    let victim = w
        .spawn_unit(TeamId(1), builder_ty, Vec2Fx::from_ints(25, 20))
        .unwrap();
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::AttackTarget {
            units: vec![hart],
            target: victim,
            queued: false,
        },
    }]);
    w.step_ticks(120);
    assert_eq!(
        w.trees()[0].hp,
        100,
        "RC1450: enemy-only Heavy Artillery splash must not damage neutral map trees"
    );

    // RC1778: In-flight direct round still damages victim after victim changes to shooter's team.
    let tank = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(10, 40))
        .unwrap();
    let b2 = w
        .spawn_unit(TeamId(1), builder_ty, Vec2Fx::from_ints(15, 40))
        .unwrap();
    let b2_hp0 = w.unit(b2).unwrap().hp;
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::AttackTarget {
            units: vec![tank],
            target: b2,
            queued: false,
        },
    }]);
    let mut launched = false;
    for _ in 0..80 {
        w.step(&[]);
        if w.projectiles().iter().any(|(_, p)| p.source == tank) {
            launched = true;
            break;
        }
    }
    assert!(launched, "Tank must launch projectile at Builder");
    // Swap victim onto Team 0 mid-flight; direct hit must still land!
    w.unit_mut(b2).unwrap().team = TeamId(0);
    w.step_ticks(40);
    assert!(
        w.unit(b2).unwrap().hp < b2_hp0,
        "RC1778: in-flight direct shot must still damage live victim after team transfer"
    );
}

#[test]
fn rc1642_rc1688_rc1529_deployed_turret_cap_bee_ability_65535_and_valuation_cap_refunds() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(1642, "rc1642_cap");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::clone(&reg),
        1642,
        2,
        cfg,
    );
    let mt_ty = reg.unit_by_code_name("mobile_turret").unwrap().id;
    let mt = w
        .spawn_unit(TeamId(0), mt_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    assert_eq!(w.player_unit_count(PlayerId(0)), 1);
    w.unit_mut(mt).unwrap().is_deployed = true;
    w.unit_mut(mt).unwrap().is_structure = true;
    assert_eq!(
        w.player_unit_count(PlayerId(0)),
        1,
        "RC1642: deployed Mobile Turret must still count toward player unit cap"
    );

    // RC1529: Valuation cap applies across prices near 2000/8000 without price-equality shortcuts.
    for paid in [1_999, 2_000, 2_001] {
        assert_eq!(
            rw_types::ModularSlotKind::AaTurret.cancel_refund_for_paid(paid),
            1_000
        );
        assert_eq!(
            rw_types::ModularSlotKind::AaTurret.reclaim_refund(paid),
            500
        );
    }
    for paid in [7_999, 8_000, 8_001] {
        assert_eq!(
            rw_types::ModularSlotKind::FabricatorT2.reclaim_refund(paid),
            3_500
        );
    }

    // RC1688: Unrelated mod ability occupying AbilityId(65535) must not suppress Bee Explode.
    let mut custom_reg = (*reg).clone();
    let mut dummy_ab = custom_reg.abilities[0].clone();
    dummy_ab.id = rw_types::AbilityId(u16::MAX);
    dummy_ab.code_name = String::from("mod:occupy_65535");
    custom_reg.abilities.push(dummy_ab);
    w.swap_registry(Arc::new(custom_reg));
    let bee_ty = w.registry().unit_by_code_name("bug_bee").unwrap().id;
    let explode_id = w.detonate_ability_id();
    assert_ne!(explode_id, rw_types::AbilityId(u16::MAX));
    assert!(
        w.unit_abilities(bee_ty).any(|a| a.id == explode_id),
        "Bee Explode must remain listed on a free ID when a mod claims AbilityId(65535)"
    );
}

#[test]
fn rc5097_rc5224_rc5229_rc5405_rc5417_interceptor_speed_formation_and_fog_pursuit() {
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(5097, "rc5097_air");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(80, 64),
        Arc::clone(&reg),
        5097,
        2,
        cfg,
    );
    let int_ty = reg.unit_by_code_name("interceptor").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;

    // RC5097: Ordinary solo air Move for Interceptor must not be throttled to 96/255 dogfight speed.
    let interceptor = w
        .spawn_unit(TeamId(0), int_ty, Vec2Fx::from_ints(10, 20))
        .unwrap();
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::Move {
            order_id: rw_types::OrderId(1),
            units: vec![interceptor],
            destination: Vec2Fx::from_ints(45, 20),
            policy: rw_types::RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w.step_ticks(350);
    assert!(
        matches!(w.unit(interceptor).unwrap().order, rw_sim::UnitOrder::Idle),
        "RC5097: Interceptor must finish unobstructed 700 px Move well before 350 ticks (pos={:?})",
        w.unit(interceptor).unwrap().pos
    );

    // RC5224: Queued group Move with 1 busy Tank + 1 idle Tank must NOT bind the idle Tank to the busy Tank.
    let busy = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(10, 35))
        .unwrap();
    let idle = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(12, 35))
        .unwrap();
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::Move {
            order_id: rw_types::OrderId(2),
            units: vec![busy],
            destination: Vec2Fx::from_ints(20, 35),
            policy: rw_types::RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::Move {
            order_id: rw_types::OrderId(3),
            units: vec![busy, idle],
            destination: Vec2Fx::from_ints(40, 35),
            policy: rw_types::RoutePolicy::Direct,
            queued: true,
        },
    }]);
    assert!(
        matches!(
            w.unit(idle).unwrap().order,
            rw_sim::UnitOrder::Move { leader: None, .. }
        ),
        "RC5224: idle Tank receiving new head order must not bind to busy Tank's queued group"
    );

    // RC5229: 26 nearby Tanks bind 25 followers to the first leader (not 24).
    let mut swarm = Vec::new();
    for i in 0..26_i16 {
        let x = 20 + (i % 6);
        let y = 45 + (i / 6);
        swarm.push(
            w.spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(x, y))
                .unwrap(),
        );
    }
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::Move {
            order_id: rw_types::OrderId(4),
            units: swarm.clone(),
            destination: Vec2Fx::from_ints(60, 48),
            policy: rw_types::RoutePolicy::Direct,
            queued: false,
        },
    }]);
    let leaders: std::collections::BTreeSet<_> = swarm
        .iter()
        .filter_map(|&id| w.unit(id)?.order.leader())
        .collect();
    assert_eq!(
        leaders.len(),
        1,
        "RC5229: all 26 nearby Tanks (1 leader + 25 followers) must share a single formation leader"
    );
}

#[test]
fn rc5405_explicit_attack_target_keeps_pursuing_after_ordinary_fog_loss() {
    let reg = core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let mut cfg_fog = MatchConfig::default_skirmish(5405, "rc5405_fog");
    cfg_fog.set_fog_mode(rw_types::FogMode::Regular);
    let mut wf = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        5405,
        2,
        cfg_fog,
    );
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;
    let b_ty = reg.unit_by_code_name("builder").unwrap().id;
    let atk = wf
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(10, 20))
        .unwrap();
    let spotter = wf
        .spawn_unit(TeamId(0), b_ty, Vec2Fx::from_ints(34, 20))
        .unwrap();
    let target_fac = wf
        .spawn_unit(TeamId(1), fac_ty, Vec2Fx::from_ints(38, 20))
        .unwrap();
    wf.step_ticks(2);
    wf.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::AttackTarget {
            units: vec![atk],
            target: target_fac,
            queued: false,
        },
    }]);
    // Remove spotter so factory slips back into fog; Tank must keep pursuing!
    wf.step(&[SimCommand::SandboxDestroyUnit { unit: spotter }]);
    wf.step_ticks(40);
    assert!(
        matches!(
            wf.unit(atk).unwrap().order,
            rw_sim::UnitOrder::AttackTarget { target } if target == target_fac
        ),
        "RC5405: explicit AttackTarget must keep pursuing after losing ordinary fog sight"
    );
}

#[test]
fn a0003_neutral_armed_unit_never_adds_danger_map_threat() {
    let reg = core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let mut cfg = MatchConfig::default_skirmish(3, "a0003_neutral");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::clone(&reg),
        3,
        2,
        cfg,
    );
    let _ = w
        .spawn_unit(
            rw_sim::world::NEUTRAL_TEAM,
            tank_ty,
            Vec2Fx::from_ints(24, 24),
        )
        .unwrap();
    w.step_ticks(2);
    assert!(
        !w.pathing_mut().has_threat_on_direct_path_ext(
            rw_types::MoveDomain::Hover,
            TeamId(0),
            TilePos::new(10, 24),
            TilePos::new(38, 24),
            false,
        ),
        "A0003: neutral armed Tank must not add danger-map threat to Team 0"
    );
    let _ = w
        .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(24, 24))
        .unwrap();
    w.step_ticks(30);
    assert!(
        w.pathing_mut().has_threat_on_direct_path_ext(
            rw_types::MoveDomain::Hover,
            TeamId(0),
            TilePos::new(10, 24),
            TilePos::new(38, 24),
            false,
        ),
        "A0003 control: hostile Team 1 Tank must still add danger-map threat"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "overlapping and outside-contact tree fall arrival controls"
)]
fn a0005_remembered_felled_tree_shifts_center_for_families_1_and_2_only() {
    let reg = core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let exp_ty = reg.unit_by_code_name("experimental_tank").unwrap().id;

    let run_case = |tree_type: u8, outside_contact: bool| -> (u64, Vec<(u64, bool, f32, bool)>) {
        let mut cfg = MatchConfig::default_skirmish(127, "a0005_tree");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let map = MapData::flat_industrial(128, 72);
        let mut w = SimWorld::with_world(map, Arc::clone(&reg), 127, 2, cfg);
        w.step_ticks(3);
        let center = Vec2Fx::new(
            rw_types::Fixed::from_ratio(1010, 20),
            rw_types::Fixed::from_ratio(730, 20),
        );
        w.spawn_destructible_tree(center, tree_type, Some(0));
        let tank_pos = if outside_contact {
            Vec2Fx::new(
                rw_types::Fixed::from_ratio(99590, 2000),
                rw_types::Fixed::from_ratio(730, 20),
            )
        } else {
            Vec2Fx::new(
                rw_types::Fixed::from_ratio(997, 20),
                rw_types::Fixed::from_ratio(730, 20),
            )
        };
        let crusher_pos = if outside_contact {
            Vec2Fx::new(
                rw_types::Fixed::from_ratio(105_001, 2000),
                rw_types::Fixed::from_ratio(730, 20),
            )
        } else {
            Vec2Fx::new(
                rw_types::Fixed::from_ratio(1049, 20),
                rw_types::Fixed::from_ratio(730, 20),
            )
        };
        let t = w.spawn_unit(TeamId(0), tank_ty, tank_pos).unwrap();
        w.unit_mut(t).unwrap().set_signed_heading_deg(0.0);
        let crusher = w.spawn_unit(TeamId(0), exp_ty, crusher_pos).unwrap();
        if outside_contact {
            w.unit_mut(crusher).unwrap().set_signed_heading_deg(180.0);
        } else {
            w.unit_mut(crusher).unwrap().set_signed_heading_deg(0.0);
        }
        w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: rw_types::PlayerCommand::Move {
                    order_id: rw_types::OrderId(1),
                    units: vec![t],
                    destination: center,
                    policy: rw_types::RoutePolicy::Direct,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: rw_types::PlayerCommand::Move {
                    order_id: rw_types::OrderId(2),
                    units: vec![crusher],
                    destination: center,
                    policy: rw_types::RoutePolicy::Direct,
                    queued: false,
                },
            },
        ]);
        let mut trace = Vec::new();
        for step in 2..=30_u64 {
            w.step_ticks(1);
            let u = w.unit(t).unwrap();
            let tr = w.trees()[0];
            trace.push((
                step,
                tr.felled,
                u.pos.x.to_f32() * 20.0,
                matches!(u.order, rw_sim::UnitOrder::Idle),
            ));
            if matches!(u.order, rw_sim::UnitOrder::Idle) {
                return (step, trace);
            }
        }
        (99, trace)
    };

    // Initially overlapping start: family 0 finishes at 2, shifted families 1 & 2 finish at 13.
    let (o0, _) = run_case(0, false);
    let (o1, _) = run_case(1, false);
    let (o2, _) = run_case(2, false);
    assert_eq!(
        o0, 2,
        "A0005 overlapping control: family 0 must finish on update 2"
    );
    assert_eq!(
        o1, 13,
        "A0005 overlapping: family 1 must shift 12 px and finish on update 13"
    );
    assert_eq!(
        o2, 13,
        "A0005 overlapping: family 2 must shift 12 px and finish on update 13"
    );

    // Outside-contact start: family 0 finishes at 4; shifted families 1 & 2 do NOT stop early at 4
    // and advance cleanly across the felled tree site (matching ~1001.78 px at step 13).
    let (t0, _) = run_case(0, true);
    let (t1, tr1) = run_case(1, true);
    let (t2, tr2) = run_case(2, true);
    assert_eq!(
        t0, 4,
        "A0005 control: family 0 tree must remain unshifted and finish on update 4"
    );
    assert!(
        t1 >= 16 && t2 >= 16,
        "A0005: felled family 1 ({t1}) and 2 ({t2}) trees shift center 12 px away and must not stop early at 4"
    );
    let x13_f1 = tr1.iter().find(|r| r.0 == 13).unwrap().2;
    let x13_f2 = tr2.iter().find(|r| r.0 == 13).unwrap().2;
    assert!(
        (x13_f1 - 1001.7807).abs() < 0.05 && (x13_f2 - 1001.7807).abs() < 0.05,
        "A0005: shifted families 1 ({x13_f1}) and 2 ({x13_f2}) must continue advancing past the felled center through step 13"
    );
}

fn factory_hit_ticks(w: &mut SimWorld, tank: rw_types::UnitId) -> Vec<u64> {
    let target = w
        .spawn_unit(
            TeamId(1),
            find_unit(w.registry(), "land_factory_t1"),
            Vec2Fx::from_ints(21, 30),
        )
        .unwrap();
    w.unit_mut(tank).unwrap().set_signed_heading_deg(0.0);
    assert!(w.set_turret_local_angle(tank, 0, rw_types::AngleFx::ZERO));
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![tank],
            target,
            queued: false,
        },
    }]);
    let mut hp = w.unit(target).unwrap().hp;
    let mut actual = Vec::new();
    while w.tick().0 < 182 {
        w.step_tick();
        let next = w.unit(target).unwrap().hp;
        if next != hp {
            actual.push(w.tick().0);
            hp = next;
        }
    }
    actual
}

#[test]
fn a0051_a0047_a0048_limb_death_marks_and_occupancy_advance_object_sequence() {
    let reg = core_registry();
    let mech_ty = reg.unit_by_code_name("basic_mech").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;

    let tank_seq_for = |spacing_px: i32, angle_deg: f32| -> u64 {
        let mut cfg = MatchConfig::default_skirmish(127, "a0051_limbs");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.mode_rules = Some(rw_types::ModeRules {
            is_sandbox: true,
            ..Default::default()
        });
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(80, 80),
            Arc::clone(&reg),
            127,
            2,
            cfg,
        );
        for (x_px, deg) in [(760, 0.0_f32), (760 + spacing_px, angle_deg)] {
            let id = w
                .spawn_unit(
                    TeamId(0),
                    mech_ty,
                    Vec2Fx::new(
                        rw_types::Fixed::from_ratio(i64::from(x_px), 20),
                        rw_types::Fixed::from_ratio(620, 20),
                    ),
                )
                .unwrap();
            w.unit_mut(id).unwrap().set_signed_heading_deg(deg);
            let identity = w.unit(id).unwrap().creation_seq;
            let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: id }]);
            if identity == 1 {
                assert_eq!(
                    w.ground_marks()
                        .iter()
                        .map(|m| m.creation_seq)
                        .collect::<Vec<_>>(),
                    [2, 3, 6]
                );
                assert_eq!(
                    w.explosion_emitters()
                        .iter()
                        .map(|e| e.creation_seq)
                        .collect::<Vec<_>>(),
                    [4, 5]
                );
                assert_eq!(w.wrecks().dense_slice()[0].creation_seq, identity);
            }
        }
        let tank = w
            .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(15, 30))
            .unwrap();
        let identity = w.unit(tank).unwrap().creation_seq;
        if spacing_px == 24 {
            let (expected, hits) = if angle_deg == 0.0 {
                (10, [19, 96, 171])
            } else {
                (11, [15, 92, 167])
            };
            assert_eq!(identity, expected);
            assert_eq!(factory_hit_ticks(&mut w, tank), hits);
        }
        identity
    };

    let east_seq = tank_seq_for(24, 0.0);
    let south_seq = tank_seq_for(24, 90.0);
    assert_eq!(
        south_seq,
        east_seq + 1,
        "A0051: rotating second Basic Mech 24 px away from 0 deg to 90 deg must admit 1 more ground mark and advance next Tank creation_seq by +1 ({east_seq} vs {south_seq})"
    );
    assert_eq!(
        tank_seq_for(0, 0.0),
        tank_seq_for(0, 90.0),
        "A0048 control: coincident deaths at d=0 must be blocked identically at both headings"
    );
    assert!(
        tank_seq_for(26, 0.0) > tank_seq_for(24, 0.0),
        "A0048 boundary: d=26 (> 25 px outer bound) must admit marks that d=24 rejects"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "moving unload positive and negative carrier controls"
)]
fn a0059_a0062_a0063_a0067_moving_untargeted_unload_and_repeat_controls() {
    let reg = core_registry();
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let hover_ty = reg.unit_by_code_name("hovertank").unwrap().id;

    let run_moving_unload = |carrier_code: &str, sea: bool| -> (u32, f32, f32) {
        let map = MapData::new(
            128,
            72,
            if sea {
                rw_types::TerrainKind::DeepWater
            } else {
                rw_types::TerrainKind::IndustrialFloor
            },
        );
        let mut cfg = MatchConfig::default_skirmish(127, "a0063_unload");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(&reg), 127, 2, cfg);
        let tr_ty = reg.unit_by_code_name(carrier_code).unwrap().id;
        let a = w
            .spawn_unit(
                TeamId(0),
                tr_ty,
                Vec2Fx::new(
                    rw_types::Fixed::from_ratio(500, 20),
                    rw_types::Fixed::from_ratio(600, 20),
                ),
            )
            .unwrap();
        w.unit_mut(a).unwrap().set_signed_heading_deg(0.0);
        w.step_ticks(180);
        let b = w
            .spawn_unit(
                TeamId(0),
                if sea { hover_ty } else { tank_ty },
                Vec2Fx::new(
                    rw_types::Fixed::from_ratio(515, 20),
                    rw_types::Fixed::from_ratio(600, 20),
                ),
            )
            .unwrap();
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::LoadTransport {
                transport: a,
                passengers: vec![b],
            },
        }]);
        assert!(w.unit(b).unwrap().is_embarked());
        w.step_ticks(1);
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: rw_types::PlayerCommand::Move {
                order_id: rw_types::OrderId(1),
                units: vec![a],
                destination: Vec2Fx::new(
                    rw_types::Fixed::from_ratio(1180, 20),
                    rw_types::Fixed::from_ratio(600, 20),
                ),
                policy: rw_types::RoutePolicy::Direct,
                queued: false,
            },
        }]);
        w.step_ticks(74);
        let start_x = w.unit(a).unwrap().pos.x.to_f32() * 20.0;
        let at = w.unit(a).unwrap().pos;
        let mut release_tick = 0_u32;
        for t in 1..=240_u32 {
            let cmds = if t == 1 {
                vec![SimCommand::Player {
                    player: PlayerId(0),
                    command: rw_types::PlayerCommand::UnloadTransport {
                        transport: a,
                        destination: at,
                    },
                }]
            } else {
                Vec::new()
            };
            w.step(&cmds);
            if release_tick == 0 && !w.unit(b).unwrap().is_embarked() {
                release_tick = t;
            }
        }
        let end_x = w.unit(a).unwrap().pos.x.to_f32() * 20.0;
        (release_tick, start_x, end_x)
    };

    let (sup_t, sup_x0, sup_x1) = run_moving_unload("support_hovertank", false);
    assert_eq!(
        sup_t, 30,
        "A0063: Support Hovertank must unload at update 30 while moving"
    );
    assert!(
        sup_x1 > sup_x0 + 40.0,
        "A0063: Support Hovertank must continue travelling"
    );

    let (naut_t, naut_x0, naut_x1) = run_moving_unload("nautilus", true);
    assert_eq!(
        naut_t, 30,
        "A0063: surfaced Nautilus must unload at update 30 while moving"
    );
    assert!(
        naut_x1 > naut_x0 + 40.0,
        "A0063: surfaced Nautilus must continue travelling"
    );

    for stationary_only in ["landing_craft", "dropship", "flying_fortress"] {
        let (rel, _, _) = run_moving_unload(stationary_only, false);
        assert_eq!(
            rel, 0,
            "A0063 control: {stationary_only} must retain passenger while moving through 240"
        );
    }
}

#[test]
fn a0100_a0102_repair_bay_busy_timer_and_shielded_hovertank_bob() {
    let reg = core_registry();
    let bay_ty = reg.unit_by_code_name("repair_bay").unwrap().id;
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let sht_ty = reg.unit_by_code_name("shielded_hovertank").unwrap().id;
    let mut cfg = MatchConfig::default_skirmish(100, "a0100_a0102");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::clone(&reg),
        100,
        2,
        cfg,
    );
    let bay = w
        .spawn_unit(TeamId(0), bay_ty, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let hurt_a = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(22, 20))
        .unwrap();
    let hurt_b = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 22))
        .unwrap();
    let sht = w
        .spawn_unit(TeamId(0), sht_ty, Vec2Fx::from_ints(30, 30))
        .unwrap();

    // Give hurt_a enough damage that explicit Repair lasts > 40 ticks, and damage hurt_b too.
    w.unit_mut(hurt_a)
        .unwrap()
        .set_hp_f32_bits(160.0_f32.to_bits());
    w.unit_mut(hurt_b)
        .unwrap()
        .set_hp_f32_bits(100.0_f32.to_bits());
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::Repair {
            builders: vec![bay],
            target: hurt_a,
        },
    }]);
    // Run until hurt_a finishes repairing (> 40 ticks).
    let mut finished_tick = 0_u64;
    for _ in 0..400 {
        w.step_ticks(1);
        if matches!(w.unit(bay).unwrap().order, rw_sim::UnitOrder::Idle) {
            finished_tick = w.tick().0;
            break;
        }
    }
    assert!(
        finished_tick > 40,
        "explicit repair must run past 40 ticks, got {finished_tick}"
    );
    // A0100: On the very next idle tick, Repair Bay must immediately acquire hurt_b because its
    // scan timer accumulated > 40 while busy!
    w.step_ticks(1);
    assert_eq!(
        w.unit(bay).unwrap().sticky_repair_target,
        Some(hurt_b),
        "A0100: Repair Bay must scan immediately on first free update after a >40t explicit repair"
    );

    // A0102: Shielded Hovertank oscillates smoothly around 4 px +/- 2 px (0.1..0.3 tiles).
    let alt_px = w.unit(sht).unwrap().altitude.to_f32() * 20.0;
    assert!(
        (1.5..=6.5).contains(&alt_px),
        "A0102: Shielded Hovertank must hover with sinusoidal bob around 4 +/- 2 px, got {alt_px}"
    );
}

#[test]
fn a0087_custom_melee_pursues_idle_targets_while_native_ladybug_holds_ground() {
    let reg = core_registry();
    let melee_ty = reg.unit_by_code_name("bug_melee").unwrap().id;
    let ladybug_ty = reg.unit_by_code_name("ladybug").unwrap().id;
    let target_ty = reg.unit_by_code_name("tank").unwrap().id;

    let run = |attacker_ty| -> f32 {
        let mut cfg = MatchConfig::default_skirmish(87, "a0087_melee");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&reg),
            87,
            2,
            cfg,
        );
        let a = w
            .spawn_unit(
                TeamId(0),
                attacker_ty,
                Vec2Fx::new(
                    rw_types::Fixed::from_ratio(400, 20),
                    rw_types::Fixed::from_ratio(400, 20),
                ),
            )
            .unwrap();
        let _target = w
            .spawn_unit(
                TeamId(1),
                target_ty,
                Vec2Fx::new(
                    rw_types::Fixed::from_ratio(580, 20),
                    rw_types::Fixed::from_ratio(400, 20),
                ),
            )
            .unwrap();
        w.step_ticks(60);
        w.unit(a).unwrap().pos.x.to_f32() * 20.0
    };

    let melee_x = run(melee_ty);
    let ladybug_x = run(ladybug_ty);
    assert!(
        melee_x > 430.0,
        "A0087: custom is_melee bug_melee must pursue idle enemy within 250 px under default stance, got x={melee_x}"
    );
    assert!(
        (ladybug_x - 400.0).abs() < 1.0,
        "A0087 control: native ladybug without is_melee must stay at x=400 under default stance, got x={ladybug_x}"
    );
}
