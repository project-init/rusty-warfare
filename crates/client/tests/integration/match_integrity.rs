//! Desktop command, viewer and persistence regressions.
use super::common;
use common::{isolated_client_app, step_to};
use rw_client::{ClientApp, SIM_STEP_SECS, SlotKind};
use rw_render::RenderQuality::High;
use rw_sim::{SimCommand, UnitOrder};
use rw_types::{FogMode, OrderId, PingKind, PlayerCommand, PlayerId, RoutePolicy, TeamId, Vec2Fx};

fn start(app: &mut ClientApp) -> Result<(), &'static str> {
    app.skirmish.selected_map_idx = app
        .maps
        .entries
        .iter()
        .position(|m| m.id == "depth_charges")
        .ok_or("four-player test map missing")?;
    app.skirmish.shared_control = true;
    app.skirmish.resize_slots(4);
    for (i, slot) in app.skirmish.slots.iter_mut().enumerate() {
        slot.kind = SlotKind::Human;
        slot.team = u8::from(i >= 2);
    }
    app.launch_skirmish(false);
    step_to(app, 3);
    Ok(())
}

fn actor(id: u8, command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(id),
        command,
    }
}

fn ping(id: u8) -> SimCommand {
    SimCommand::TeamPing {
        player: PlayerId(id),
        team: TeamId(id / 2),
        point: Vec2Fx::from_ints(15, 21),
        kind: PingKind::Defend,
    }
}

#[test]
fn catch_up_keeps_friendly_ping_and_filters_enemies() {
    let (mut app, _dir) = isolated_client_app("late_ping");
    start(&mut app).unwrap();
    app.runner.enqueue_commands([ping(1), ping(2)]);
    // planned_steps == 3 forces tick 3 through Presentation::SkipSnapshot; the 14 ms
    // wall-clock catch-up cap may legitimately yield after 1..=3 ticks in debug builds.
    app.update_simulation(3.01 * SIM_STEP_SECS);
    assert!((4..=6).contains(&app.runner.world.tick().0));
    assert_eq!(app.runner.input.pings.len(), 1);
    assert_eq!(app.runner.tactical_pings.len(), 1);
    assert_eq!(app.runner.war_log.len(), 1);
    assert_eq!(app.runner.input.last_event_world_pos, Some([15., 21.]));
    step_to(&mut app, 6);
    assert_eq!(app.runner.input.pings.len(), 1);
    assert_eq!(app.runner.tactical_pings.len(), 1);
    assert_eq!(app.runner.war_log.len(), 1);
}

#[test]
fn airborne_launch_warnings_use_each_shots_target() {
    let (mut app, _dir) = isolated_client_app("two_silos");
    app.skirmish.fog_mode = FogMode::None;
    start(&mut app).unwrap();
    let ty = app
        .runner
        .world
        .registry()
        .unit_by_code_name("nuke_launcher")
        .unwrap()
        .id;
    for pos in [Vec2Fx::from_ints(85, 80), Vec2Fx::from_ints(82, 60)] {
        app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
            team: TeamId(1),
            owner: Some(PlayerId(2)),
            unit_type: ty,
            pos,
            count: 1,
        });
    }
    step_to(&mut app, 4);
    let silos: Vec<_> = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.unit_type == ty)
        .map(|u| u.id)
        .collect();
    assert_eq!(silos.len(), 2);
    for (&unit, x) in silos.iter().zip([24, 59]) {
        app.runner
            .enqueue_command(SimCommand::SandboxStockpileOrdnance { unit, count: 1 });
        app.runner.enqueue_command(actor(
            2,
            PlayerCommand::LaunchNuke {
                silo: unit,
                target: Vec2Fx::from_ints(x, 26),
            },
        ));
        app.runner.step_single_tick(High);
    }
    step_to(&mut app, 215);
    assert_eq!(
        app.runner
            .world
            .projectiles()
            .dense_slice()
            .iter()
            .filter(|p| p.kind == rw_types::ProjectileKind::Nuke)
            .count(),
        2
    );
    assert_eq!(
        app.runner
            .tactical_pings
            .iter()
            .filter(|p| p.label == "NUCLEAR LAUNCH")
            .count(),
        2
    );
    assert_eq!(
        app.runner
            .war_log
            .iter()
            .filter(|p| p.base_text == "Nuclear launch detected!")
            .count(),
        2
    );
    for x in [24., 59.] {
        assert!(
            app.runner
                .tactical_pings
                .iter()
                .any(|p| p.world_pos.map(f32::to_bits) == [x, 26.0_f32].map(f32::to_bits))
        );
        assert!(
            app.runner
                .war_log
                .iter()
                .any(|p| p.world_pos == Some([x, 26.]))
        );
    }
}

#[test]
fn relay_opt_out_applies_now_and_after_restart() {
    let (mut app, _dir) = isolated_client_app("relay_opt_out");
    let map = app.maps.entries[0].clone();
    app.net
        .set_nostr_relays(vec!["wss://unused.invalid".into()]);
    app.net.set_nostr_relays(Vec::new());
    assert_eq!(app.net.transport_config.nostr_relays, Vec::<String>::new());
    let bridge = rw_client::adapters::NetBridge::new(Vec::new(), &map, app.mods.registry_hash());
    assert_eq!(bridge.transport_config.nostr_relays, Vec::<String>::new());
}

#[test]
fn saved_view_restores_ten_groups_and_camera() {
    let (mut app, dir) = isolated_client_app("saved_view");
    start(&mut app).unwrap();
    let ids: Vec<_> = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0))
        .map(|u| u.id)
        .collect();
    assert!(ids.len() >= 2);
    let groups = std::array::from_fn(|i| ids.iter().cycle().skip(i).take(2).copied().collect());
    app.runner.input.control_groups = groups.clone();
    app.runner.input.camera.center = [52., 61.];
    app.runner.input.camera.zoom = 33.;
    let path = dir.path().join("view.rws");
    let cs = app.runner.world.checksums();
    app.runner.save_match_save_to_path(&path, "view").unwrap();
    app.launch_match_save_from_path(&path).unwrap();
    assert_eq!(app.runner.world.checksums(), cs);
    assert_eq!(app.runner.input.control_groups, groups);
    assert_eq!(app.runner.input.camera.center, [52., 61.]);
    assert_eq!(app.runner.input.camera.zoom, 33.);
    for (slot, members) in groups.iter().enumerate() {
        let recalled = app
            .runner
            .input
            .recall_control_group(slot, &app.runner.world, false);
        assert_eq!(recalled, members.len());
        assert!(
            members
                .iter()
                .all(|id| app.runner.input.selected.contains(id))
        );
    }
    let mut save = app.runner.capture_match_save("second").unwrap();
    let view = save.view.as_mut().unwrap();
    view.center = [-100., 100_000.];
    view.zoom = 100_000.;
    save.save_to_path(&path).unwrap();
    app.launch_match_save_from_path(&path).unwrap();
    let max_y = app.runner.world.map().world_height().to_f32();
    assert_eq!(app.runner.input.camera.center, [0., max_y]);
    assert_eq!(
        app.runner.input.camera.zoom,
        rw_client::input::MAX_CAMERA_ZOOM
    );
    assert_eq!(app.runner.input.control_groups, groups);
}

#[test]
fn sparse_copy_cannot_edit_an_unoccupied_team() {
    let (mut app, dir) = isolated_client_app("sparse_copy");
    start(&mut app).unwrap();
    let path = dir.path().join("source.rws");
    app.runner.save_match_save_to_path(&path, "source").unwrap();
    app.edit_sandbox_copy(&path).unwrap();
    app.runner.set_sandbox_team(TeamId(1));
    let credits = app.runner.world.player_credits(PlayerId(2));
    app.runner.set_sandbox_team(TeamId(2));
    let tank = app
        .runner
        .world
        .registry()
        .unit_by_code_name("tank")
        .unwrap()
        .id;
    let before = app.runner.world.units().dense_slice().len();
    for owner in [None, Some(PlayerId(2))] {
        app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
            team: TeamId(2),
            owner,
            unit_type: tank,
            pos: Vec2Fx::from_ints(20, 20),
            count: 1,
        });
    }
    app.runner.enqueue_command(SimCommand::SandboxGrantCredits {
        team: TeamId(2),
        delta: 10000,
    });
    app.runner.step_single_tick(High);
    assert_eq!(app.runner.world.player_credits(PlayerId(2)), credits);
    assert_eq!(app.runner.world.units().dense_slice().len(), before);
    assert_eq!(app.runner.input.local_team, TeamId(1));
}

#[test]
fn replay_seek_and_switch_clear_private_alerts_and_rebind_input() {
    let (mut app, _dir) = isolated_client_app("viewer");
    start(&mut app).unwrap();
    app.runner.enqueue_command(ping(1));
    step_to(&mut app, 10);
    app.launch_replay_archive(app.runner.export_replay_archive());
    app.runner.set_replay_perspective(Some(TeamId(0)), High);
    step_to(&mut app, 5);
    assert_eq!(app.runner.input.pings.len(), 1);
    app.runner.set_replay_perspective(Some(TeamId(1)), High);
    assert!(app.runner.tactical_pings.is_empty() && app.runner.war_log.is_empty());
    assert!(app.runner.input.pings.is_empty() && app.runner.notification_jump_history.is_empty());
    assert!(app.runner.input.last_event_world_pos.is_none());
    for t in [9, 2, 8] {
        app.runner.scrub_replay_to_tick(t, High);
        assert_eq!(
            (app.runner.input.local_team, app.runner.input.local_player),
            (TeamId(1), PlayerId(2))
        );
        assert!(app.runner.input.pings.is_empty() && app.runner.war_log.is_empty());
        assert!(app.runner.input.last_event_world_pos.is_none());
    }
}

#[test]
fn personal_loss_preserves_alliance_and_survives_load() {
    let (mut app, dir) = isolated_client_app("personal_loss");
    start(&mut app).unwrap();
    app.runner.trigger_surrender();
    assert!(!app.runner.world.is_team_eliminated(TeamId(0)));
    assert!(
        !app.runner
            .result_summary
            .as_ref()
            .unwrap()
            .defeated
            .contains(&TeamId(0))
    );
    let path = dir.path().join("loss.rws");
    app.runner.save_match_save_to_path(&path, "loss").unwrap();
    app.launch_match_save_from_path(&path).unwrap();
    assert!(matches!(
        app.runner.match_outcome,
        Some(rw_client::match_runner::MatchOutcome::Defeat { .. })
    ));
    let tick = app.runner.world.tick();
    app.runner.trigger_surrender();
    assert_eq!(app.runner.world.tick(), tick);
    assert!(!app.runner.is_observer_reveal_all());
    app.runner.outcome_dismissed = true;
    app.runner
        .save_match_save_to_path(&path, "continued")
        .unwrap();
    app.launch_match_save_from_path(&path).unwrap();
    assert!(app.runner.outcome_dismissed);
    assert!(!app.runner.is_observer_reveal_all());
    assert!(
        !app.runner
            .result_summary
            .as_ref()
            .unwrap()
            .defeated
            .contains(&TeamId(0))
    );
}

#[test]
fn concession_revokes_shared_commands_for_surviving_allies() {
    let (mut app, _dir) = isolated_client_app("authority");
    start(&mut app).unwrap();
    app.runner.trigger_surrender();
    app.runner
        .enqueue_command(actor(0, PlayerCommand::SetShareOptOut { opt_out: true }));
    app.runner.step_single_tick(High);
    assert!(!app.runner.world.is_player_share_opt_out(PlayerId(0)));
}

#[test]
fn order_wide_refinement_cannot_override_opt_out() {
    let (mut app, _dir) = isolated_client_app("refine");
    start(&mut app).unwrap();
    let ty = app
        .runner
        .world
        .registry()
        .unit_by_code_name("tank")
        .unwrap()
        .id;
    let unit = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(1), ty, Vec2Fx::from_ints(25, 25))
        .unwrap();
    app.runner.enqueue_command(actor(
        1,
        PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![unit],
            destination: Vec2Fx::from_ints(57, 25),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    ));
    app.runner.step_single_tick(High);
    let path = Vec2Fx::from_ints(10, 55);
    app.runner.enqueue_commands([
        actor(1, PlayerCommand::SetShareOptOut { opt_out: true }),
        actor(
            0,
            PlayerCommand::RefineRoute {
                order_id: OrderId(1),
                units: vec![],
                waypoints: vec![path],
                policy: RoutePolicy::SafeFlank,
            },
        ),
    ]);
    app.runner.step_single_tick(High);
    assert!(
        matches!(&app.runner.world.unit(unit).unwrap().order,UnitOrder::Move{waypoints,..} if waypoints.last()!=Some(&path))
    );
}

#[test]
fn restrictive_mode_overrides_preference_through_ai_resume() {
    let (mut app, dir) = isolated_client_app("nuclear_policy");
    for (mode, allowed) in [("no_nukes_tactical", false), ("standard_skirmish", true)] {
        for enabled in [true, false] {
            app.skirmish.game_mode = mode.to_owned();
            app.skirmish.nukes_enabled = enabled;
            app.launch_skirmish(false);
            let path = dir.path().join("policy.rws");
            app.runner.save_match_save_to_path(&path, "policy").unwrap();
            assert_eq!(
                app.runner.ai_commanders[0].nukes_enabled(),
                allowed && enabled
            );
            app.launch_match_save_from_path(&path).unwrap();
            assert_eq!(
                app.runner.ai_commanders[0].nukes_enabled(),
                allowed && enabled
            );
            assert_eq!(app.runner.nukes_enabled, allowed && enabled);
        }
    }
}

#[test]
fn racing_save_and_replay_writers_never_replace_successful_files() {
    let dir = common::TempDataDir::new("paired_saves");
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                let paths = rw_client::ClientPaths::with_data_dir(dir.path().to_owned());
                let mut a = ClientApp::initialize_with_paths(paths, false);
                start(&mut a).unwrap();
                for _ in 0..5 {
                    barrier.wait();
                    a.save_active_match_state();
                    assert!(!a.replay_status_is_error);
                    barrier.wait();
                    a.save_active_match_replay();
                    assert!(!a.replay_status_is_error);
                }
            });
        }
    });
    for name in ["saves", "replays"] {
        let paths = std::fs::read_dir(dir.path().join(name))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect::<Vec<_>>();
        assert_eq!(paths.len(), 10);
        for path in paths {
            if name == "saves" {
                rw_net::MatchSave::load_from_path(&path).unwrap();
            } else {
                rw_net::ReplayFile::load_from_path(&path).unwrap();
            }
        }
    }
}

#[test]
fn allied_replacements_follow_player_then_sequence_in_both_arrival_orders() {
    use rw_types::{LockstepTurn, StampedCommand};
    let (mut app, _dir) = isolated_client_app("same_turn");
    for owner in [0, 1] {
        for reverse in [false, true] {
            start(&mut app).unwrap();
            let u = app
                .runner
                .world
                .units()
                .dense_slice()
                .iter()
                .find(|u| u.owner == PlayerId(owner) && !u.is_structure)
                .unwrap()
                .id;
            let tick = app.runner.world.tick();
            let mut batch =
                rw_net::LockstepBuffer::new_at_tick([PlayerId(0), PlayerId(1)], 6, tick);
            for id in if reverse { [1, 0] } else { [0, 1] } {
                let player = PlayerId(id);
                let commands = [2, 1]
                    .into_iter()
                    .map(|sequence| StampedCommand {
                        tick,
                        player,
                        sequence,
                        command: PlayerCommand::Move {
                            order_id: OrderId(10 * u64::from(id) + u64::from(sequence)),
                            units: vec![u],
                            destination: Vec2Fx::from_ints(40 + i16::from(id), 30),
                            policy: RoutePolicy::Direct,
                            queued: false,
                        },
                    })
                    .collect();
                batch.insert_turn(LockstepTurn {
                    tick,
                    input_delay_ticks: 6,
                    player,
                    commands,
                    checksum: None,
                });
            }
            let commands = batch.pop_ready_turn(tick).unwrap().unwrap();
            assert_eq!(
                commands
                    .iter()
                    .map(|c| (c.player.0, c.sequence))
                    .collect::<Vec<_>>(),
                [(0, 1), (0, 2), (1, 1), (1, 2)]
            );
            app.runner
                .enqueue_commands(commands.into_iter().map(SimCommand::from));
            app.runner.step_single_tick(High);
            assert_eq!(
                app.runner.world.unit(u).unwrap().active_order_id,
                Some(OrderId(12))
            );
            let expected = app.runner.world.checksums();
            app.launch_replay_archive(app.runner.export_replay_archive());
            step_to(&mut app, expected.tick.0);
            assert_eq!(app.runner.world.checksums(), expected);
        }
    }
}

#[test]
fn deferred_orders_cannot_restore_a_conceded_players_authority() {
    use rw_types::{StampedCommand, Tick};
    let (mut app, dir) = isolated_client_app("conceded_orders");
    start(&mut app).unwrap();
    let ally = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(1) && !u.is_structure)
        .unwrap()
        .id;
    let before = app.runner.world.unit(ally).unwrap().active_order_id;
    let order = PlayerCommand::Move {
        order_id: OrderId(243),
        units: vec![ally],
        destination: Vec2Fx::from_ints(50, 45),
        policy: RoutePolicy::Direct,
        queued: false,
    };
    let path = dir.path().join("scheduled.rws");
    let due = rw_net::ReplayCommand::Stamped(StampedCommand {
        tick: Tick(6),
        player: PlayerId(0),
        sequence: 42,
        command: order.clone(),
    });
    app.runner
        .capture_match_save("scheduled")
        .unwrap()
        .with_pending_commands(vec![(Tick(6), vec![due])])
        .save_to_path(&path)
        .unwrap();
    app.launch_match_save_from_path(&path).unwrap();
    app.runner.trigger_surrender();
    app.runner.save_match_save_to_path(&path, "loss").unwrap();
    app.launch_match_save_from_path(&path).unwrap();
    app.runner.enqueue_command(actor(0, order));
    step_to(&mut app, 9);
    assert_eq!(app.runner.world.unit(ally).unwrap().active_order_id, before);
    let expected = app.runner.world.checksums();
    app.launch_replay_archive(app.runner.export_replay_archive());
    step_to(&mut app, 9);
    assert_eq!(app.runner.world.checksums(), expected);
}

#[test]
fn queued_worker_commands_keep_the_actual_local_issuer() {
    let (mut app, _dir) = isolated_client_app("worker_issuer");
    start(&mut app).unwrap();
    let builders = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && !u.is_structure)
        .map(|u| u.id)
        .rev()
        .collect::<Vec<_>>();
    assert_eq!(
        app.runner.world.unit(builders[0]).unwrap().owner,
        PlayerId(1)
    );
    app.runner.enqueue_command(SimCommand::ReclaimQueued {
        team: TeamId(0),
        builders,
        point: Vec2Fx::from_ints(10, 10),
        queued: true,
    });
    let save = app.runner.capture_match_save("queued").unwrap();
    assert!(
        matches!(&save.pending_commands[0].1[0],rw_net::ReplayCommand::Stamped(c) if c.player==PlayerId(0))
    );
}

#[test]
fn later_area_jobs_survive_the_current_job() {
    use rw_client::input::PendingAreaOrder;
    let (mut app, dir) = isolated_client_app("area_plan");
    start(&mut app).unwrap();
    let builder = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(0) && !u.is_structure)
        .unwrap()
        .id;
    let hq = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(0) && u.is_structure)
        .unwrap()
        .id;
    let max_hp = app.runner.world.unit(hq).unwrap().max_hp;
    let pos = app.runner.world.unit(builder).unwrap().pos;
    app.runner.enqueue_commands([
        SimCommand::SandboxSetHealth {
            unit: hq,
            hp: max_hp - 5,
            shield: None,
        },
        actor(
            0,
            PlayerCommand::Move {
                order_id: OrderId(105),
                units: vec![builder],
                destination: pos + Vec2Fx::from_ints(2, 1),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        ),
    ]);
    app.runner.step_single_tick(High);
    assert!(matches!(
        app.runner.world.unit(builder).unwrap().order,
        UnitOrder::Move { .. }
    ));
    app.runner
        .input
        .pending_area_orders
        .insert(builder, vec![PendingAreaOrder::Repair(hq)]);
    let path = dir.path().join("plan.rws");
    app.runner.save_match_save_to_path(&path, "plan").unwrap();
    step_to(&mut app, 360);
    let continuous = app.runner.world.checksums();
    assert_eq!(app.runner.world.unit(hq).unwrap().hp, max_hp);
    app.launch_match_save_from_path(&path).unwrap();
    assert_eq!(
        app.runner.input.pending_area_orders.get(&builder),
        Some(&vec![PendingAreaOrder::Repair(hq)])
    );
    step_to(&mut app, 360);
    assert_eq!(app.runner.world.checksums(), continuous);
    assert_eq!(app.runner.world.unit(hq).unwrap().hp, max_hp);
}

#[test]
fn an_in_flight_payload_cannot_reinstate_command_rights() {
    use rw_types::{TerrainKind, TilePos};
    let (mut app, _dir) = isolated_client_app("payload_permissions");
    start(&mut app).unwrap();
    let reg = app.mods.active_registry();
    let mut map = rw_sim::MapData::flat_industrial(48, 48);
    for y in 0..48 {
        for x in 0..24 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    // Cover launch, the stage transition, terminal flight and the last impact update.
    for wait in [105, 193, 195, 204] {
        let mut rights = rw_net::replay::CommandAuthority::default();
        let mut w = rw_sim::SimWorld::with_world(
            map.clone(),
            reg.clone(),
            103,
            2,
            app.runner.world.config().clone(),
        );
        for (id, x) in [(0, 28), (2, 40)] {
            w.spawn_unit_for_player(
                PlayerId(id),
                reg.unit_by_code_name("command_center").unwrap().id,
                Vec2Fx::from_ints(x, 6),
            )
            .unwrap();
        }
        let naut = w
            .spawn_unit_for_player(
                PlayerId(1),
                reg.unit_by_code_name("nautilus").unwrap().id,
                Vec2Fx::from_ints(18, 24),
            )
            .unwrap();
        let ev = w.step(&[actor(
            1,
            PlayerCommand::UseAbility {
                units: vec![naut],
                ability: reg.ability_by_code_name("launch_scout_bot").unwrap().id,
                target_point: Some(Vec2Fx::from_ints(28, 24)),
                target_unit: None,
            },
        )]);
        assert_eq!(ev.abilities.len(), 1);

        w.step_ticks(wait);

        assert!(
            w.projectiles()
                .dense_slice()
                .iter()
                .any(|p| p.spawn_unit_on_impact.is_some())
        );
        let mut concession = actor(1, PlayerCommand::Surrender);
        assert!(rights.admit(&w, &mut concession));
        w.step(&[concession]);
        w.step_ticks(260);
        assert!(!w.is_team_eliminated(TeamId(0)));
        assert!(!rights.admit(
            &w,
            &mut actor(1, PlayerCommand::SetShareOptOut { opt_out: true })
        ));
        assert!(!rights.admit(&w, &mut ping(1)));
        assert!(rights.admit(&w, &mut ping(0)));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn rc664_tick0_desktop_and_empty_headless_saves_preserve_exact_opening_across_frontends() {
    use rw_client::MatchRunner;
    use rw_net::replay::{MatchSave, ReplayRecorder};
    use rw_sim::SimWorld;
    use rw_types::Tick;
    use std::sync::Arc;

    let (mut app, _dir) = isolated_client_app("rc664_opening");
    app.launch_skirmish(false);
    let map_entry = app.maps.entries[app.skirmish.selected_map_idx].clone();
    let reg = Arc::new(app.runner.world.registry().clone());
    let turrets = app.mods.sim_unit_turrets();

    // 1. Desktop tick-0 save carries its exact pending opening; desktop restore & direct replay
    // both spawn the exact same units once without doubling.
    assert_eq!(app.runner.world.tick(), Tick::ZERO);
    assert!(app.runner.world.units().is_empty());
    let tick0_save = app.runner.capture_match_save("desktop_t0").unwrap();
    let decoded = MatchSave::from_bytes(&tick0_save.to_bytes().unwrap()).unwrap();
    assert!(
        decoded
            .pending_commands
            .iter()
            .any(|(t, cmds)| *t == Tick::ZERO && !cmds.is_empty()),
        "desktop tick-0 save must persist pending opening commands"
    );

    let sink_desktop = app.mods.build_match_mod_sink_for_mode(
        decoded.replay.header.seed,
        &decoded.replay.header.config.game_mode,
    );
    let mut resumed_desktop = MatchRunner::from_match_save(
        &decoded,
        &map_entry,
        Arc::clone(&reg),
        sink_desktop,
        &turrets,
        High,
    )
    .unwrap();
    step_to(&mut app, 1);
    resumed_desktop.step_single_tick(High);
    assert_eq!(resumed_desktop.world.tick(), Tick(1));
    assert!(!app.runner.world.units().is_empty());
    assert_eq!(
        app.runner.world.units().len(),
        resumed_desktop.world.units().len()
    );
    assert_eq!(
        app.runner.world.checksums(),
        resumed_desktop.world.checksums()
    );

    // Headless loading the same desktop tick-0 save executes the persisted Tick(0) commands once.
    let mut sink_headless = app.mods.build_match_mod_sink_for_mode(
        decoded.replay.header.seed,
        &decoded.replay.header.config.game_mode,
    );
    let mut headless_world = decoded
        .restore_world(Some(map_entry.map.clone()), Some(Arc::clone(&reg)))
        .unwrap();
    let (mut pending, _) = decoded.resume_commands();
    let t0_cmds: Vec<_> = pending
        .remove(&Tick::ZERO)
        .unwrap_or_default()
        .iter()
        .map(rw_net::replay::ReplayCommand::to_sim_command)
        .collect();
    headless_world.step_with_hooks(
        &t0_cmds,
        sink_headless
            .as_mut()
            .map(|s| s as &mut dyn rw_sim::ModEventSink),
    );
    assert_eq!(headless_world.units().len(), app.runner.world.units().len());
    assert_eq!(
        headless_world.checksums().units,
        app.runner.world.checksums().units
    );
    assert_eq!(
        headless_world.checksums().economy,
        app.runner.world.checksums().economy
    );

    // 2. Deliberately empty headless tick-0 save loaded on desktop must NOT invent starting units.
    let cfg = app.runner.world.config().clone();
    let empty_world = SimWorld::with_world(
        map_entry.map.clone(),
        Arc::clone(&reg),
        cfg.seed,
        2,
        cfg.clone(),
    );
    let mut empty_rec =
        ReplayRecorder::with_defaults(cfg, map_entry.map.content_hash(), reg.content_hash);
    empty_rec.record_checkpoint(empty_world.checksums());
    let empty_save = MatchSave::capture("empty_t0", &empty_rec, &empty_world);
    let empty_decoded = MatchSave::from_bytes(&empty_save.to_bytes().unwrap()).unwrap();
    let mut desktop_from_empty = MatchRunner::from_match_save(
        &empty_decoded,
        &map_entry,
        Arc::clone(&reg),
        None,
        &turrets,
        High,
    )
    .unwrap();
    desktop_from_empty.step_single_tick(High);
    assert_eq!(desktop_from_empty.world.tick(), Tick(1));
    assert!(
        desktop_from_empty.world.units().is_empty(),
        "desktop loading an intentionally empty tick-0 save must not invent starting forces"
    );
}

#[test]
fn rc688_sandbox_instant_build_persists_across_save_and_resume() {
    use rw_client::MatchRunner;
    use rw_net::replay::MatchSave;
    use std::sync::Arc;

    let (mut app, _dir) = isolated_client_app("rc688_sandbox");
    app.launch_skirmish(true);
    let map_entry = app.maps.entries[app.skirmish.selected_map_idx].clone();
    let reg = Arc::new(app.runner.world.registry().clone());
    let turrets = app.mods.sim_unit_turrets();

    app.runner.sandbox.instant_build = true;
    step_to(&mut app, 2);
    let ext_t1 = reg.unit_by_code_name("extractor_t1").unwrap().id;
    let ext_t2 = reg.unit_by_code_name("extractor_t2").unwrap().id;
    let ext_pos = app
        .runner
        .world
        .map()
        .resource_nodes
        .first()
        .copied()
        .map_or_else(
            || Vec2Fx::from_ints(14, 10),
            |t| app.runner.world.map().tile_to_world_center(t),
        );
    app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: Some(PlayerId(0)),
        unit_type: ext_t1,
        pos: ext_pos,
        count: 1,
    });
    step_to(&mut app, 3);
    let ext = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.unit_type == ext_t1 && u.team == TeamId(0))
        .unwrap()
        .id;
    app.runner.enqueue_command(actor(
        0,
        PlayerCommand::UpgradeStructure {
            structure: ext,
            target_type: ext_t2,
        },
    ));
    step_to(&mut app, 4);

    let save = app.runner.capture_match_save("sb_ib").unwrap();
    assert!(save.sandbox_instant_build);
    let decoded = MatchSave::from_bytes(&save.to_bytes().unwrap()).unwrap();
    assert!(decoded.sandbox_instant_build);

    let sink = app.mods.build_match_mod_sink_for_mode(
        decoded.replay.header.seed,
        &decoded.replay.header.config.game_mode,
    );
    let mut resumed =
        MatchRunner::from_match_save(&decoded, &map_entry, Arc::clone(&reg), sink, &turrets, High)
            .unwrap();
    assert!(
        resumed.sandbox.instant_build,
        "resumed Sandbox match must restore instant_build = true"
    );
    step_to(&mut app, 6);
    resumed.step_single_tick(High);
    resumed.step_single_tick(High);
    assert_eq!(app.runner.world.checksums(), resumed.world.checksums());
    assert_eq!(resumed.world.unit(ext).unwrap().unit_type, ext_t2);
}

#[test]
fn rc7258_rc7259_locally_defeated_team_keeps_fog_and_blocks_control_across_reload() {
    use rw_client::MatchRunner;
    use rw_client::match_runner::MatchOutcome;
    use rw_net::replay::MatchSave;
    use rw_types::WinCondition;
    use std::sync::Arc;

    let (mut app, _dir) = isolated_client_app("rc7258_fog_control");
    app.skirmish.selected_map_idx = app
        .maps
        .entries
        .iter()
        .position(|m| m.id == "depth_charges")
        .unwrap();
    app.skirmish.fog_mode = FogMode::Los;
    app.skirmish.resize_slots(3);
    for (idx, kind) in [SlotKind::Human, SlotKind::Ai, SlotKind::Ai]
        .into_iter()
        .enumerate()
    {
        app.skirmish.slots[idx].kind = kind;
        app.skirmish.slots[idx].team = u8::try_from(idx).unwrap();
    }
    app.launch_skirmish(false);
    assert_eq!(
        app.runner.world.config().win_condition,
        WinCondition::AllFactoriesAndBuilders
    );
    let map_entry = app.maps.entries[app.skirmish.selected_map_idx].clone();
    let reg = Arc::new(app.runner.world.registry().clone());
    let turrets = app.mods.sim_unit_turrets();

    step_to(&mut app, 1);
    let units = app.runner.world.units().dense_slice();
    let t0_units: Vec<_> = units
        .iter()
        .filter(|u| u.team == TeamId(0))
        .map(|u| u.id)
        .collect();
    let t0_pos = app.runner.world.unit(t0_units[0]).unwrap().pos;
    let hidden_enemy = units.iter().find(|u| u.team == TeamId(1)).unwrap().id;
    for uid in t0_units {
        app.runner
            .enqueue_command(SimCommand::SandboxDestroyUnit { unit: uid });
    }
    let rb_ty = reg.unit_by_code_name("repair_bay").unwrap().id;
    app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: Some(PlayerId(0)),
        unit_type: rb_ty,
        pos: t0_pos,
        count: 1,
    });
    step_to(&mut app, 65);
    assert!(app.runner.world.is_team_eliminated(TeamId(0)) && !app.runner.world.is_match_over());
    assert!(matches!(
        app.runner.match_outcome,
        Some(MatchOutcome::Defeat { winner_team: None })
    ));
    assert!(!app.runner.is_observer_reveal_all());
    assert_eq!(
        app.runner.effective_unit_visibility(hidden_enemy),
        rw_sim::UnitVisibility::Hidden
    );
    app.runner.outcome_dismissed = true;
    let rb = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.unit_type == rb_ty)
        .unwrap();
    assert!(!app.runner.input.can_control_unit(&app.runner.world, rb));

    // Save and reload must preserve both local defeat and hidden fog cleanly.
    let save = app.runner.capture_match_save("rc7259_reentry").unwrap();
    let decoded = MatchSave::from_bytes(&save.to_bytes().unwrap()).unwrap();
    let sink = app.mods.build_match_mod_sink_for_mode(
        decoded.replay.header.seed,
        &decoded.replay.header.config.game_mode,
    );
    let reloaded =
        MatchRunner::from_match_save(&decoded, &map_entry, Arc::clone(&reg), sink, &turrets, High)
            .unwrap();
    assert!(!reloaded.is_observer_reveal_all());
    assert_eq!(
        reloaded.effective_unit_visibility(hidden_enemy),
        rw_sim::UnitVisibility::Hidden
    );
}
