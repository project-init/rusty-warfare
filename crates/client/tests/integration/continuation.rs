//! Replay, save and resync must agree on the same timeline and checksums.
use super::common;

use common::step_to;
use rw_client::ReplayArchive;
use rw_render::RenderQuality;
use rw_types::TeamId;

#[test]
#[allow(clippy::too_many_lines)]
fn paused_load_copy_and_resync_preserve_due_orders_and_sequences() {
    use rw_net::ReplayCommand;
    use rw_types::{PlayerCommand, PlayerId, StampedCommand, Tick};
    let (mut app, dir) = common::isolated_client_app("pending_ticks");
    app.skirmish.slots[1].kind = rw_client::SlotKind::Human;
    app.launch_skirmish(false);
    step_to(&mut app, 59);
    let registry = app.mods.active_registry();
    let builder = registry.unit_by_code_name("core:builder").unwrap().id;
    let hq = registry
        .unit_by_code_name("core:command_center")
        .unwrap()
        .id;
    let factory = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(0) && u.unit_type == hq)
        .unwrap()
        .id;
    let order = |tick: u64, sequence| {
        ReplayCommand::Stamped(StampedCommand {
            tick: Tick(tick),
            sequence,
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory,
                unit_type: builder,
                count: 1,
            },
        })
    };
    let pending = vec![
        (Tick(59), vec![order(59, 301)]),
        (Tick(60), vec![order(60, 401), order(60, 404)]),
        (Tick(61), vec![order(61, 302)]),
    ];
    let save = app
        .runner
        .capture_match_save("orders")
        .unwrap()
        .with_pending_commands(pending.clone())
        .with_next_sequence(405);
    let path = dir.path().join("pending.rws");
    save.save_to_path(&path).unwrap();
    let map = app.maps.entries[app.skirmish.selected_map_idx].clone();
    for pass in 0..3 {
        match pass {
            0 => {
                app.launch_match_save_from_path(&path).unwrap();
            }
            1 => {
                app.edit_sandbox_copy(&path).unwrap();
            }
            _ => {
                let config = &save.replay.header.config;
                let hooks = app
                    .mods
                    .build_match_mod_sink_for_mode(config.seed, &config.game_mode);
                app.runner
                    .apply_state_resync(&save, &map, &registry, hooks, RenderQuality::High)
                    .unwrap();
            }
        }
        app.runner.paused = true;
        let copy = app.runner.capture_match_save("paused").unwrap();
        assert_eq!(copy.pending_commands, pending);
        assert_eq!(copy.next_sequence, 405);
        if pass == 0 {
            copy.save_to_path(&path).unwrap();
            app.launch_match_save_from_path(&path).unwrap();
        }
        for (i, (at, commands)) in pending.iter().enumerate() {
            assert_eq!(app.runner.world.tick(), *at);
            assert_eq!(
                app.runner
                    .capture_match_save("pending")
                    .unwrap()
                    .pending_commands,
                pending[i..]
            );
            app.runner.step_single_tick(RenderQuality::High);
            let recorded = app.runner.capture_match_save("recorded").unwrap();
            let frame = recorded.replay.frames.last().unwrap();
            assert_eq!(frame.tick, *at);
            assert_eq!(frame.commands, *commands);
            assert_eq!(
                app.runner
                    .world
                    .unit(factory)
                    .unwrap()
                    .production_queue
                    .len(),
                [1, 3, 4][i]
            );
        }
        assert_eq!(
            app.runner
                .capture_match_save("done")
                .unwrap()
                .pending_commands,
            []
        );
    }
}

#[test]
fn playback_applies_allied_income_and_tree_edits() {
    use rw_net::ReplayFile;
    use rw_types::{PlayerId, Tick, Vec2Fx};
    let (mut app, dir) = common::isolated_client_app("recorded_events");
    app.skirmish.selected_map_idx = app
        .maps
        .entries
        .iter()
        .position(|m| m.max_players >= 4)
        .unwrap();
    app.skirmish.resize_slots(4);
    for (i, slot) in app.skirmish.slots.iter_mut().enumerate() {
        slot.team = u8::from(i > 1);
        slot.kind = if i == 0 {
            rw_client::SlotKind::Human
        } else {
            rw_client::SlotKind::Ai
        };
    }
    app.launch_skirmish(false);
    step_to(&mut app, 3);
    let path = dir.path().join("event.rws");
    let mut save = app.runner.capture_match_save("cadence").unwrap();
    save.replay.header.checkpoint_interval = 13;
    save.save_to_path(&path).unwrap();
    app.launch_match_save_from_path(&path).unwrap();
    step_to(&mut app, 26);
    app.runner.world.set_team_income_multiplier(TeamId(1), 70);
    app.runner
        .recorder
        .as_mut()
        .unwrap()
        .record_income_multiplier_transition(Tick(26), TeamId(1), 70);
    step_to(&mut app, 33);
    app.runner
        .world
        .set_player_income_multiplier(PlayerId(2), 370);
    app.runner
        .recorder
        .as_mut()
        .unwrap()
        .record_player_income_multiplier_transition(Tick(33), PlayerId(2), 370);
    app.runner
        .world
        .spawn_destructible_tree(Vec2Fx::from_ints(15, 16), 1, None);
    step_to(&mut app, 81);
    let expected = app.runner.world.checksums();
    let save = app.runner.capture_match_save("events").unwrap();
    assert_eq!(save.replay.tree_edits.len(), 1);
    assert!(save.replay.checkpoints.iter().any(|cp| cp.tick == Tick(39)));
    save.save_to_path(&path).unwrap();
    app.launch_match_save_from_path(&path).unwrap();
    assert_eq!(app.runner.world.checksums(), expected);
    let replay = dir.path().join("event.rwr");
    app.runner.save_replay_to_path(&replay).unwrap();
    assert_eq!(ReplayFile::load_from_path(&replay).unwrap(), save.replay);
    app.launch_replay_archive(ReplayArchive::load_from_path(&replay).unwrap());
    step_to(&mut app, 26);
    app.runner.step_single_tick(RenderQuality::High);
    // Risk 1200: `set_team_income_multiplier` updates `team_income_multiplier_pct` without
    // clobbering explicit per-player overrides in `player_income_multiplier_pct`.
    assert_eq!(app.runner.world.config().team_income_multiplier_pct[&1], 70);
    step_to(&mut app, 34);
    let multipliers = &app.runner.world.config().player_income_multiplier_pct;
    assert_eq!(multipliers[&2], 370);
    assert_eq!(app.runner.world.config().team_income_multiplier_pct[&1], 70);
    step_to(&mut app, 81);
    assert_eq!(app.runner.world.checksums(), expected);
    app.runner.scrub_replay_to_tick(25, RenderQuality::High);
    app.runner.scrub_replay_to_tick(81, RenderQuality::High);
    assert_eq!(app.runner.replay.error, None);
    assert_eq!(app.runner.world.checksums(), expected);
    assert_eq!(
        app.runner.export_replay_archive().to_net_replay_file(),
        save.replay
    );
}

#[test]
fn damaged_opening_and_midstream_checkpoints_stop_playback() {
    use rw_types::Tick;
    let (mut app, dir) = common::isolated_client_app("bad_checkpoint");
    app.launch_skirmish(false);
    step_to(&mut app, 81);
    let save = app.runner.capture_match_save("damage").unwrap();
    let path = &dir.path().join("broken.rws");
    let expected = save.expected_checksum;
    let mut broken = save.clone();
    broken.replay.checkpoints[0].units[0] ^= 1;
    broken.save_to_path(path).unwrap();
    assert!(
        app.launch_match_save_from_path(path)
            .unwrap_err()
            .contains("Tick(0)")
    );
    app.launch_replay_archive(ReplayArchive::from_net_replay_file(&broken.replay));
    assert!(app.replay_status_is_error && app.replay_status.contains("Tick(0)"));
    assert_eq!(app.runner.world.checksums(), expected);
    let mut damaged = save.replay;
    damaged
        .checkpoints
        .iter_mut()
        .find(|cp| cp.tick == Tick(60))
        .unwrap()
        .economy[0] ^= 1;
    app.launch_replay_archive(ReplayArchive::from_net_replay_file(&damaged));
    app.runner.scrub_replay_to_tick(81, RenderQuality::High);
    assert_eq!(app.runner.world.tick(), Tick(60));
    assert!(app.runner.replay.paused);
    app.update_simulation(0.0);
    assert!(
        app.replay_status_is_error
            && app.replay_status.contains("60")
            && app.replay_status.contains("economy")
    );
}

#[test]
fn current_continuation_keeps_checkpoints_and_resync_through_resaves() {
    use rw_client::MatchRunner;
    use rw_net::{MatchSave, ReplayFile};
    use rw_types::{PlayerId, Tick};
    use std::sync::Arc;

    let (mut app, _dir) = common::isolated_client_app("current_continuation");
    app.launch_skirmish(false);
    step_to(&mut app, 60);
    let original = app.runner.capture_match_save("gen0").unwrap();
    let map = app.maps.entries[app.skirmish.selected_map_idx].clone();
    let registry = app.mods.active_registry();
    let open = |mods: &rw_client::ModBridge, save: &MatchSave| {
        let cfg = &save.replay.header.config;
        let hooks = mods.build_match_mod_sink_for_mode(cfg.seed, &cfg.game_mode);
        MatchRunner::from_match_save(
            save,
            &map,
            Arc::clone(&registry),
            hooks,
            &std::collections::BTreeMap::new(),
            RenderQuality::High,
        )
    };
    let resync_hooks = |mods: &rw_client::ModBridge, save: &MatchSave| {
        let cfg = &save.replay.header.config;
        mods.build_match_mod_sink_for_mode(cfg.seed, &cfg.game_mode)
    };
    let boundary = original.expected_checksum.tick;
    let archive = ReplayArchive::from_net_replay_file(&original.replay);
    let raw = archive.to_net_replay_file().to_bytes().unwrap();
    assert_eq!(ReplayFile::from_bytes(&raw).unwrap(), original.replay);
    for change in [false, true] {
        let mut live = open(&app.mods, &original).unwrap();
        let mut control = open(&app.mods, &original).unwrap();
        if change {
            for r in [&mut live, &mut control] {
                r.world.set_player_income_multiplier(PlayerId(1), 180);
                r.recorder
                    .as_mut()
                    .unwrap()
                    .record_player_income_multiplier_transition(boundary, PlayerId(1), 180);
            }
        }
        for steps in [0, 1, 60, 61] {
            for _ in 0..steps {
                live.step_single_tick(RenderQuality::High);
                control.step_single_tick(RenderQuality::High);
            }
            let expected = control.world.checksums();
            assert_eq!(live.world.checksums(), expected);
            let save = live.capture_match_save("continued").unwrap();
            assert_eq!(save.replay.checkpoints[0], original.replay.checkpoints[0]);
            assert_eq!(
                save.replay.player_income_multiplier_transitions.len(),
                usize::from(change)
            );
            let decoded = MatchSave::from_bytes(&save.to_bytes().unwrap()).unwrap();
            let mut resumed = open(&app.mods, &decoded).unwrap();
            assert_eq!(resumed.world.checksums(), expected);
            resumed
                .apply_state_resync(
                    &decoded,
                    &map,
                    &registry,
                    resync_hooks(&app.mods, &decoded),
                    RenderQuality::High,
                )
                .unwrap();
            assert_eq!(
                resumed.capture_match_save("sync").unwrap().replay,
                decoded.replay
            );
            app.launch_replay_archive(live.export_replay_archive());
            app.runner
                .scrub_replay_to_tick(expected.tick.0, RenderQuality::High);
            assert_eq!(app.runner.replay.error, None);
            assert_eq!(app.runner.world.checksums(), expected);
            let mut damaged = decoded;
            damaged.replay.checkpoints[0].economy[0] ^= 1;
            assert!(open(&app.mods, &damaged).unwrap_err().contains("Tick(0)"));
            assert!(
                resumed
                    .apply_state_resync(
                        &damaged,
                        &map,
                        &registry,
                        resync_hooks(&app.mods, &damaged),
                        RenderQuality::High
                    )
                    .unwrap_err()
                    .contains("Tick(0)")
            );
            assert_eq!(resumed.world.checksums(), expected);
            live = resumed;
        }
        assert_eq!(live.world.tick(), Tick(boundary.0 + 122));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn three_generation_current_continuation() {
    use rw_ai::AiDifficulty;
    use rw_net::MatchSave;
    use rw_types::{PlayerId, Tick, Vec2Fx};

    let (mut control, _ctrl_dir) = common::isolated_client_app("three_gen_control");
    let (mut live, live_dir) = common::isolated_client_app("three_gen_live");

    let map_idx = control
        .maps
        .entries
        .iter()
        .position(|m| m.max_players >= 4)
        .unwrap_or(0);
    for app in [&mut control, &mut live] {
        app.skirmish.selected_map_idx = map_idx;
        app.skirmish.seed = 0x36E4_0001;
        app.skirmish.resize_slots(4);
        app.skirmish.slots[0].kind = rw_client::SlotKind::Human;
        app.skirmish.slots[0].team = 0;
        app.skirmish.slots[1].kind = rw_client::SlotKind::Ai;
        app.skirmish.slots[1].team = 1;
        app.skirmish.slots[1].difficulty = AiDifficulty::Hard;
        app.skirmish.slots[2].kind = rw_client::SlotKind::Ai;
        app.skirmish.slots[2].team = 1;
        app.skirmish.slots[2].difficulty = AiDifficulty::VeryHard;
        app.skirmish.slots[3].kind = rw_client::SlotKind::Ai;
        app.skirmish.slots[3].team = 2;
        app.skirmish.slots[3].difficulty = AiDifficulty::Easy;
        app.launch_skirmish(false);
    }

    let map = live.maps.entries[map_idx].clone();
    let registry = live.mods.active_registry();

    // Generation 0 (ticks 0..60): tree edit + team income transition + camera + next_sequence.
    step_to(&mut control, 20);
    step_to(&mut live, 20);
    for app in [&mut control, &mut live] {
        app.runner
            .world
            .spawn_destructible_tree(Vec2Fx::from_ints(14, 15), 1, None);
        app.runner.world.set_team_income_multiplier(TeamId(1), 130);
        app.runner
            .recorder
            .as_mut()
            .unwrap()
            .record_income_multiplier_transition(Tick(20), TeamId(1), 130);
    }
    step_to(&mut control, 60);
    step_to(&mut live, 60);
    live.runner.input.camera.center = [19.5, 27.25];
    live.runner.input.camera.zoom = 32.0;
    let gen1_path = live_dir.path().join("gen1.rws");
    live.runner
        .save_match_save_to_path(&gen1_path, "gen1")
        .unwrap();
    let gen1_save = MatchSave::load_from_path(&gen1_path).unwrap();
    assert_eq!(
        live.runner.world.checksums(),
        control.runner.world.checksums()
    );

    // Generation 1 (ticks 60..120): load -> resync -> player income transition + 2nd tree edit -> save.
    live.launch_match_save_from_path(&gen1_path).unwrap();
    assert_eq!(live.runner.input.camera.center, [19.5, 27.25]);
    assert!((live.runner.input.camera.zoom - 32.0).abs() < 1e-5);
    let hooks1 = live.mods.build_match_mod_sink_for_mode(
        gen1_save.replay.header.config.seed,
        &gen1_save.replay.header.config.game_mode,
    );
    live.runner
        .apply_state_resync(&gen1_save, &map, &registry, hooks1, RenderQuality::High)
        .unwrap();
    assert_eq!(
        live.runner.world.checksums(),
        control.runner.world.checksums()
    );

    step_to(&mut control, 90);
    step_to(&mut live, 90);
    for app in [&mut control, &mut live] {
        app.runner
            .world
            .set_player_income_multiplier(PlayerId(2), 210);
        app.runner
            .recorder
            .as_mut()
            .unwrap()
            .record_player_income_multiplier_transition(Tick(90), PlayerId(2), 210);
        app.runner
            .world
            .spawn_destructible_tree(Vec2Fx::from_ints(18, 19), 2, Some(1));
    }
    step_to(&mut control, 120);
    step_to(&mut live, 120);
    live.runner.input.camera.center = [33.0, 41.5];
    live.runner.input.camera.zoom = 28.5;
    let gen2_path = live_dir.path().join("gen2.rws");
    live.runner
        .save_match_save_to_path(&gen2_path, "gen2")
        .unwrap();
    let gen2_save = MatchSave::load_from_path(&gen2_path).unwrap();
    assert_eq!(
        live.runner.world.checksums(),
        control.runner.world.checksums()
    );

    // Generation 2 (ticks 120..180): load -> resync -> run to 180 -> save.
    live.launch_match_save_from_path(&gen2_path).unwrap();
    assert_eq!(live.runner.input.camera.center, [33.0, 41.5]);
    assert!((live.runner.input.camera.zoom - 28.5).abs() < 1e-5);
    let hooks2 = live.mods.build_match_mod_sink_for_mode(
        gen2_save.replay.header.config.seed,
        &gen2_save.replay.header.config.game_mode,
    );
    live.runner
        .apply_state_resync(&gen2_save, &map, &registry, hooks2, RenderQuality::High)
        .unwrap();
    step_to(&mut control, 180);
    step_to(&mut live, 180);

    let gen3_path = live_dir.path().join("gen3.rws");
    live.runner
        .save_match_save_to_path(&gen3_path, "gen3")
        .unwrap();
    let gen3_save = MatchSave::load_from_path(&gen3_path).unwrap();
    let ctrl_save = control.runner.capture_match_save("control").unwrap();

    // Verify first (Tick 0), boundary (Tick 60, 120), and final (Tick 180) checkpoints match control.
    assert_eq!(
        live.runner.world.checksums(),
        control.runner.world.checksums()
    );
    assert_eq!(
        gen3_save.replay.checkpoints[0],
        ctrl_save.replay.checkpoints[0]
    );
    for &cp_tick in &[Tick(60), Tick(120), Tick(180)] {
        let live_cp = gen3_save
            .replay
            .checkpoints
            .iter()
            .find(|c| c.tick == cp_tick)
            .expect("live checkpoint");
        let ctrl_cp = ctrl_save
            .replay
            .checkpoints
            .iter()
            .find(|c| c.tick == cp_tick)
            .expect("ctrl checkpoint");
        assert_eq!(live_cp, ctrl_cp, "checkpoint mismatch at {cp_tick:?}");
    }
    assert_eq!(live.runner.world.trees(), control.runner.world.trees());
    assert_eq!(
        live.runner.world.config().team_income_multiplier_pct,
        control.runner.world.config().team_income_multiplier_pct
    );
    assert_eq!(
        live.runner.world.config().player_income_multiplier_pct,
        control.runner.world.config().player_income_multiplier_pct
    );
    assert_eq!(
        live.runner.ai_difficulties(),
        control.runner.ai_difficulties()
    );
    assert_eq!(gen3_save.next_sequence, ctrl_save.next_sequence);
    assert_eq!(
        gen3_save.view.as_ref().map(|v| (v.center, v.zoom)),
        Some(([33.0, 41.5], 28.5))
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn world_queue_replayed_exactly_once() {
    use rw_client::MatchRunner;
    use rw_net::{MatchSave, ReplayCommand, ReplayRecorder};
    use rw_sim::{MapData, SimWorld, default_cyberpunk_registry};
    use rw_types::{MatchConfig, PlayerCommand, PlayerId, StampedCommand, Tick};
    use std::sync::Arc;

    // 1. Direct net + client queue provenance: due command at tick 0, one spanning a checkpoint,
    //    and one on the terminal tick.
    let (mut app, dir) = common::isolated_client_app("world_queue_exact");
    app.skirmish.slots[1].kind = rw_client::SlotKind::Human;
    app.launch_skirmish(false);

    let reg = app.mods.active_registry();
    let map = app.maps.entries[app.skirmish.selected_map_idx].clone();

    // Enqueue a due command at Tick(0) before stepping Tick(0) (which spawns starting units & drains it).
    let cmd_t0 = StampedCommand {
        player: PlayerId(0),
        sequence: 10,
        tick: Tick(0),
        command: PlayerCommand::Stop { units: Vec::new() },
    };
    app.runner.world.queue_command(cmd_t0).unwrap();
    app.runner.step_single_tick(RenderQuality::High);
    assert_eq!(app.runner.world.tick(), Tick(1));

    let hq = reg.unit_by_code_name("core:command_center").unwrap().id;
    let builder = reg.unit_by_code_name("core:builder").unwrap().id;
    let factory = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(0) && u.unit_type == hq)
        .unwrap()
        .id;

    let queue_order = |due_tick: u64, seq: u32| StampedCommand {
        player: PlayerId(0),
        sequence: seq,
        tick: Tick(due_tick),
        command: PlayerCommand::QueueProduction {
            factory,
            unit_type: builder,
            count: 1,
        },
    };

    // Enqueue a command at Tick(1) spanning the Tick(60) checkpoint (due Tick(62)).
    let cmd_span = queue_order(62, 11);
    app.runner.world.queue_command(cmd_span).unwrap();

    // Step across checkpoint Tick(60) to Tick(61), where cmd_span is still pending in world queue,
    // and enqueue a terminal-tick command due at Tick(61) (the save tick itself!).
    step_to(&mut app, 61);
    let cmd_terminal = queue_order(61, 12);
    app.runner.world.queue_command(cmd_terminal).unwrap();
    let save = app.runner.capture_match_save("world_queue_save").unwrap();
    assert_eq!(save.world_pending_commands.len(), 2);
    let save_path = dir.path().join("world_queue.rws");
    save.save_to_path(&save_path).unwrap();

    // Advance control through Tick(61) and Tick(62) to capture ground truth.
    app.runner.step_single_tick(RenderQuality::High); // executes cmd_terminal at Tick(61)
    let ctrl_t62_cs = app.runner.world.checksums();
    app.runner.step_single_tick(RenderQuality::High); // executes cmd_span at Tick(62)
    let ctrl_t63_cs = app.runner.world.checksums();
    let ctrl_q_len = app
        .runner
        .world
        .unit(factory)
        .unwrap()
        .production_queue
        .len();
    assert_eq!(ctrl_q_len, 2);

    // Verify paused load, sandbox copy, resume, and resync all execute each command EXACTLY ONCE!
    for pass in 0..3 {
        match pass {
            0 => {
                app.launch_match_save_from_path(&save_path).unwrap();
            }
            1 => {
                app.edit_sandbox_copy(&save_path).unwrap();
            }
            _ => {
                let decoded = MatchSave::load_from_path(&save_path).unwrap();
                let hooks = app.mods.build_match_mod_sink_for_mode(
                    decoded.replay.header.config.seed,
                    &decoded.replay.header.config.game_mode,
                );
                app.runner
                    .apply_state_resync(&decoded, &map, &reg, hooks, RenderQuality::High)
                    .unwrap();
            }
        }
        assert_eq!(app.runner.world.tick(), Tick(61));
        assert_eq!(app.runner.world.pending_commands().len(), 2);
        app.runner.step_single_tick(RenderQuality::High);
        if pass != 1 {
            assert_eq!(app.runner.world.checksums(), ctrl_t62_cs);
        }
        app.runner.step_single_tick(RenderQuality::High);
        if pass != 1 {
            assert_eq!(app.runner.world.checksums(), ctrl_t63_cs);
        }
        assert_eq!(
            app.runner
                .world
                .unit(factory)
                .unwrap()
                .production_queue
                .len(),
            ctrl_q_len,
            "pass {pass}: queued world commands must execute exactly once"
        );
    }

    // 2. Reject removed, duplicated, and contradictory world_pending_commands provenance on BOTH
    //    `MatchSave::restore_world` and `MatchRunner::from_match_save`!
    let base_reg = Arc::new(default_cyberpunk_registry());
    let flat_map = MapData::flat_industrial(32, 32).with_name("queue_tamper");
    let cfg = MatchConfig::default_skirmish(113, "queue_tamper");
    let mut w = SimWorld::with_world(
        flat_map.clone(),
        Arc::clone(&base_reg),
        cfg.seed,
        2,
        cfg.clone(),
    );
    let mut rec =
        ReplayRecorder::with_defaults(cfg, flat_map.content_hash(), base_reg.content_hash);
    rec.record_checkpoint(w.checksums());
    let qcmd = StampedCommand {
        player: PlayerId(0),
        sequence: 1,
        tick: Tick(2),
        command: PlayerCommand::Stop { units: Vec::new() },
    };
    w.queue_command(qcmd.clone()).unwrap();
    let _ = w.step(&[]);
    let valid = MatchSave::capture("q_valid", &rec, &w);
    assert_eq!(valid.world_pending_commands.len(), 1);
    valid
        .restore_world(Some(flat_map.clone()), Some(Arc::clone(&base_reg)))
        .expect("valid world_pending_commands restore");

    let flat_entry = rw_client::MapCatalogEntry {
        id: String::from("queue_tamper"),
        name: String::from("Queue Tamper"),
        category: rw_sim::MapCategory::Skirmish,
        biome: flat_map.biome,
        max_players: 2,
        team_layout: String::from("1v1"),
        naval_capable: false,
        source_path: None,
        map: flat_map.clone(),
        content_hash: flat_map.content_hash(),
    };

    // Removed world_pending_commands while timeline still has EnqueuePending.
    let mut removed = valid.clone();
    removed.world_pending_commands.clear();
    assert!(
        removed
            .restore_world(Some(flat_map.clone()), Some(Arc::clone(&base_reg)))
            .is_err()
    );
    assert!(
        MatchRunner::from_match_save(
            &removed,
            &flat_entry,
            Arc::clone(&base_reg),
            None,
            &std::collections::BTreeMap::new(),
            RenderQuality::High,
        )
        .is_err()
    );

    // Duplicated world_pending_commands.
    let mut duplicated = valid.clone();
    duplicated.world_pending_commands.push(qcmd);
    assert!(
        duplicated
            .restore_world(Some(flat_map.clone()), Some(Arc::clone(&base_reg)))
            .is_err()
    );
    assert!(
        MatchRunner::from_match_save(
            &duplicated,
            &flat_entry,
            Arc::clone(&base_reg),
            None,
            &std::collections::BTreeMap::new(),
            RenderQuality::High,
        )
        .is_err()
    );

    // Contradictory provenance: EnqueuePending stripped from timeline while world_pending_commands still claims it.
    let mut contradictory = valid;
    for frame in &mut contradictory.replay.frames {
        frame
            .commands
            .retain(|c| !matches!(c, ReplayCommand::EnqueuePending(_)));
    }
    contradictory
        .replay
        .frames
        .retain(|frame| !frame.commands.is_empty());
    assert!(
        contradictory
            .restore_world(Some(flat_map), Some(Arc::clone(&base_reg)))
            .is_err()
    );
    assert!(
        MatchRunner::from_match_save(
            &contradictory,
            &flat_entry,
            base_reg,
            None,
            &std::collections::BTreeMap::new(),
            RenderQuality::High,
        )
        .is_err()
    );
}

#[test]
fn p3cu_008_suspended_local_runner_cleared_on_launch_and_save_load_and_modals_cleaned() {
    let (mut app, tmp_dir) = crate::common::isolated_client_app("p3cu008_suspend_lifecycle");
    app.launch_skirmish(false);
    for _ in 0..5 {
        app.runner.step_single_tick(RenderQuality::High);
    }

    // Capture Save B from a live match before testing suspension cleanup
    let save_b_path = tmp_dir.path().join("save_b.rws");
    app.runner
        .save_match_save_to_path(&save_b_path, "save_b")
        .expect("save match B");

    // 1. Open lifecycle modals + simulate suspended Match A
    app.confirm_leave_live_match = Some(rw_client::screens::LeaveLiveMatchIntent::ReturnToMenu);
    app.in_match_load_modal_open = true;
    app.suspend_local_match_to_menu();
    assert!(
        app.suspended_local_runner.is_some(),
        "suspend_local_match_to_menu must store Match A"
    );
    assert!(
        app.confirm_leave_live_match.is_none(),
        "suspend_local_match_to_menu must clear confirm_leave_live_match"
    );
    assert!(
        !app.in_match_load_modal_open,
        "suspend_local_match_to_menu must clear in_match_load_modal_open"
    );

    // 2. Loading Save B via `launch_match_save_from_path` (`open_saved_match`) clears stale Match A
    app.launch_match_save_from_path(&save_b_path)
        .expect("load save B");
    assert!(
        app.suspended_local_runner.is_none(),
        "open_saved_match must clear stale suspended_local_runner"
    );

    // 3. Re-suspend and call `launch_skirmish` programmatically -> clears stale suspended runner
    app.suspend_local_match_to_menu();
    assert!(app.suspended_local_runner.is_some());
    app.launch_skirmish(false);
    assert!(
        app.suspended_local_runner.is_none(),
        "programmatic launch_skirmish must clear stale suspended_local_runner"
    );

    // 4. Re-suspend and call `edit_sandbox_copy` -> clears stale suspended runner
    app.suspend_local_match_to_menu();
    assert!(app.suspended_local_runner.is_some());
    app.edit_sandbox_copy(&save_b_path)
        .expect("edit sandbox copy");
    assert!(
        app.suspended_local_runner.is_none(),
        "edit_sandbox_copy must clear stale suspended_local_runner"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_high1_mcp_desktop_mcp_roundtrip_and_desktop_fog_enforcement() {
    use rw_client::{MapCatalogEntry, MatchRunner, ModBridge};
    use rw_headless::McpServer;
    use rw_net::replay::{MatchSave, ReplayCommand};
    use rw_sim::SimCommand;
    use rw_types::{PlayerCommand, PlayerId, Tick, UnitId};
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    fn call_mcp(server: &mut McpServer, tool: &str, args: &Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": tool, "arguments": args }
        });
        let input = format!("{req}\n");
        let mut out = Vec::new();
        server
            .serve_stdio(Cursor::new(input.as_bytes()), &mut out)
            .expect("mcp stdio");
        let text = String::from_utf8(out).expect("utf8");
        let resp: Value = serde_json::from_str(text.trim()).expect("json response");
        assert!(resp.get("error").is_none(), "mcp error: {resp}");
        let body = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool text");
        serde_json::from_str(body).expect("tool json")
    }

    let (_app, tmp_dir) = crate::common::isolated_client_app("phase3_high1_fog");
    let mcp_orig_path = tmp_dir.path().join("mcp_orig.rws");
    let desktop_resaved_path = tmp_dir.path().join("desktop_resaved.rws");
    let mods_dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("mods");
    let mods_dir_str = mods_dir.display().to_string();

    // 1. Create the exact MCP fog fixture (`[true, false, true]` on tick_a, `[false, true]` on tick_b).
    let mut mcp = McpServer::new();
    let created = call_mcp(
        &mut mcp,
        "create_match",
        &json!({
            "seed": 4242,
            "map_id": "phase3_fog_cross",
            "test_flat_map": true,
            "game_mode": "sandbox",
            "fog_mode": "los",
            "mods_dir": mods_dir_str,
            "team_count": 2,
            "human_teams": [0, 1],
            "enable_ai_opponents": false,
            "spawn_starting_units": false
        }),
    );
    let mid = created["match_id"].as_str().unwrap().to_owned();
    let _ = call_mcp(
        &mut mcp,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 55.0, "y": 55.0 }
            ]
        }),
    );
    let _ = call_mcp(
        &mut mcp,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    );
    let st = call_mcp(&mut mcp, "inspect_state", &json!({ "match_id": mid }));
    let find_tank = |team: u64| -> Value {
        st["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["team"].as_u64() == Some(team))
            .unwrap()["id"]
            .clone()
    };
    let t0 = find_tank(0);
    let t1 = find_tank(1);
    let tick_a = st["tick"].as_u64().unwrap() + 4;
    let tick_b = tick_a + 2;

    for (tick, respect_fog) in [
        (tick_a, true),
        (tick_a, false),
        (tick_a, true),
        (tick_b, false),
        (tick_b, true),
    ] {
        let res = call_mcp(
            &mut mcp,
            "issue_commands",
            &json!({
                "match_id": mid,
                "respect_fog": respect_fog,
                "commands": [{
                    "type": "attack_target",
                    "tick": tick,
                    "player": 0,
                    "units": [t0],
                    "target": t1
                }]
            }),
        );
        assert_eq!(res["accepted_count"], 1, "{res}");
    }
    let _ = call_mcp(
        &mut mcp,
        "save_match",
        &json!({ "match_id": mid, "path": mcp_orig_path.display().to_string() }),
    );
    let orig_save = MatchSave::load_from_path(&mcp_orig_path).expect("load orig mcp save");
    assert_eq!(
        orig_save.pending_respect_fog,
        vec![
            (Tick(tick_a), vec![true, false, true]),
            (Tick(tick_b), vec![false, true]),
        ]
    );

    // 2. Load into desktop `MatchRunner`, re-save while paused, and verify exact fog flags survive.
    let mod_bridge = ModBridge::load_from_dir(&mods_dir);
    let reg = mod_bridge.active_registry();
    let flat_map = rw_net::replay::build_synthetic_flat_map(
        &orig_save.replay.header.config.map_id,
        orig_save.replay.header.config.biome,
        2,
    );
    let flat_entry = MapCatalogEntry {
        id: orig_save.replay.header.config.map_id.clone(),
        name: orig_save.replay.header.config.map_id.clone(),
        category: rw_sim::MapCategory::Skirmish,
        biome: flat_map.biome,
        max_players: 2,
        team_layout: String::from("1v1"),
        naval_capable: false,
        source_path: None,
        content_hash: flat_map.content_hash(),
        map: flat_map,
    };
    let desktop_sink = mod_bridge.build_match_mod_sink_for_mode(
        orig_save.replay.header.seed,
        &orig_save.replay.header.config.game_mode,
    );
    let mut desktop_runner = MatchRunner::from_match_save(
        &orig_save,
        &flat_entry,
        std::sync::Arc::clone(&reg),
        desktop_sink,
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("desktop load MCP save");
    desktop_runner
        .save_match_save_to_path(&desktop_resaved_path, "desktop_resaved")
        .expect("desktop paused re-save");
    let resaved = MatchSave::load_from_path(&desktop_resaved_path).expect("load desktop resaved");
    assert_eq!(
        resaved.pending_commands, orig_save.pending_commands,
        "desktop paused re-save must preserve pending commands"
    );
    assert_eq!(
        resaved.pending_respect_fog,
        vec![
            (Tick(tick_a), vec![true, false, true]),
            (Tick(tick_b), vec![false, true]),
        ],
        "desktop paused re-save must preserve exact per-command respect_fog flags"
    );

    // 3. Reload desktop's paused re-save back in fresh MCP and verify the exact 3 fog rejections!
    let mut mcp_verify = McpServer::new();
    let loaded = call_mcp(
        &mut mcp_verify,
        "load_match",
        &json!({
            "path": desktop_resaved_path.display().to_string(),
            "mods_dir": mods_dir_str
        }),
    );
    let loaded_mid = loaded["match_id"].as_str().unwrap().to_owned();
    let stepped = call_mcp(
        &mut mcp_verify,
        "step_ticks",
        &json!({ "match_id": loaded_mid, "ticks": 8, "respect_fog": false }),
    );
    let rejected = stepped["events"]["commands_rejected"].as_array().unwrap();
    assert_eq!(
        rejected.len(),
        3,
        "reloading desktop paused re-save in MCP must produce the exact 3 fog rejections: {stepped}"
    );
    assert_eq!(rejected[0]["tick"], tick_a);
    assert_eq!(rejected[1]["tick"], tick_a);
    assert_eq!(rejected[2]["tick"], tick_b);

    // 4. Desktop stepping directly through ticks 1..9 MUST also enforce `respect_fog: true`!
    //    Only the 2 `respect_fog: false` AttackTarget orders (1 at tick_a, 1 at tick_b) may be
    //    admitted/recorded; all 3 `respect_fog: true` orders targeting the hidden tank must drop.
    for _ in 0..8 {
        desktop_runner.step_single_tick(RenderQuality::High);
    }
    let archive = desktop_runner.export_replay_archive();
    let count_attacks_at = |tick: u64| -> usize {
        archive
            .tick_frames
            .iter()
            .filter(|f| f.tick == Tick(tick))
            .flat_map(|f| &f.commands)
            .filter(|cmd| {
                matches!(
                    cmd,
                    ReplayCommand::Stamped(sc)
                        if matches!(sc.command, PlayerCommand::AttackTarget { .. })
                )
            })
            .count()
    };
    assert_eq!(
        count_attacks_at(tick_a),
        1,
        "desktop must reject both respect_fog=true orders on tick_a and admit only the 1 false order"
    );
    assert_eq!(
        count_attacks_at(tick_b),
        1,
        "desktop must reject the respect_fog=true order on tick_b and admit only the 1 false order"
    );

    // 5. Desktop ordinary new commands default to `respect_fog: false`, while a scheduled
    //    `SandboxGrantCredits` with `respect_fog: true` is retained on paused save and rejected on step!
    let sink2 = mod_bridge.build_match_mod_sink_for_mode(
        orig_save.replay.header.seed,
        &orig_save.replay.header.config.game_mode,
    );
    let mut runner_grant = MatchRunner::from_match_save(
        &orig_save.clone().with_pending_commands_and_fog(
            vec![(
                Tick(2),
                vec![ReplayCommand::SandboxGrantCredits {
                    team: TeamId(0),
                    delta: 777,
                }],
            )],
            vec![(Tick(2), vec![true])],
        ),
        &flat_entry,
        std::sync::Arc::clone(&reg),
        sink2,
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("load grant save");
    let t0_uid = UnitId::new(
        u32::try_from(t0["index"].as_u64().unwrap()).unwrap(),
        u32::try_from(t0["generation"].as_u64().unwrap()).unwrap(),
    );
    runner_grant.enqueue_commands(vec![SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Stop {
            units: vec![t0_uid],
        },
    }]);
    let mixed_save = runner_grant
        .capture_match_save("mixed_desktop_and_fog")
        .expect("capture mixed save");
    assert_eq!(
        mixed_save.pending_respect_fog,
        vec![(Tick(1), vec![false]), (Tick(2), vec![true])],
        "new desktop command at tick 1 must default to false while saved tick-2 grant keeps true"
    );
    let credits_before = runner_grant.world.player_credits(PlayerId(0));
    runner_grant.step_single_tick(RenderQuality::High); // tick 1
    runner_grant.step_single_tick(RenderQuality::High); // tick 2 (grant must be rejected!)
    let credits_after = runner_grant.world.player_credits(PlayerId(0));
    assert!(
        credits_after < credits_before + 700,
        "desktop must reject SandboxGrantCredits with respect_fog=true (before={credits_before}, after={credits_after})"
    );
    let grant_archive = runner_grant.export_replay_archive();
    assert!(
        !grant_archive
            .tick_frames
            .iter()
            .filter(|f| f.tick == Tick(2))
            .flat_map(|f| &f.commands)
            .any(|c| matches!(c, ReplayCommand::SandboxGrantCredits { delta: 777, .. })),
        "rejected respect_fog=true SandboxGrantCredits must not be recorded in replay"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_medium4_desktop_rejects_duplicate_unassigned_and_malformed_ai_blobs_while_preserving_scenario_ai()
 {
    use rw_ai::{AiCommander, AiDifficulty};
    use rw_client::{MatchRunner, SkirmishSetupState, resolve_save_ai_difficulties};
    use rw_net::replay::MatchSave;
    use rw_types::{PlayerId, TeamId};
    use std::collections::BTreeMap;

    let (mut app, _dir) = common::isolated_client_app("phase3_medium4_island");
    let c_idx = app
        .maps
        .entries
        .iter()
        .position(|e| e.id == "challenge_1v3_island")
        .expect("challenge_1v3_island in catalog");
    let c_entry = app.maps.entries[c_idx].clone();
    app.skirmish = SkirmishSetupState::default();
    app.skirmish.selected_map_idx = c_idx;
    app.skirmish.resize_slots(usize::from(c_entry.max_players));
    app.launch_skirmish(false);
    assert_eq!(app.launch_error, None);

    for _ in 0..30 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    let valid_save = app
        .runner
        .capture_match_save("island_valid")
        .expect("capture island save");
    let p4_entry = valid_save
        .ai_commander_states
        .iter()
        .find(|(pid, _)| *pid == PlayerId(4))
        .expect("P4 authored AI blob")
        .clone();

    // 1. Valid authored scenario AI save restores bit-identically across 30 more ticks.
    let reg = app.mods.active_registry();
    let mut restored_ok = MatchRunner::from_match_save(
        &valid_save,
        &c_entry,
        std::sync::Arc::clone(&reg),
        app.mods.build_match_mod_sink_for_mode(
            valid_save.replay.header.seed,
            &valid_save.replay.header.config.game_mode,
        ),
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("valid island save loads");
    let diffs = resolve_save_ai_difficulties(&valid_save);
    restored_ok.attach_ai_with_difficulties(&diffs);
    restored_ok
        .restore_saved_ai_commander_states(&valid_save.ai_commander_states)
        .expect("valid island AI states restore");
    for _ in 0..30 {
        app.runner.step_single_tick(RenderQuality::High);
        restored_ok.step_single_tick(RenderQuality::High);
        assert_eq!(
            restored_ok.world.checksums(),
            app.runner.world.checksums(),
            "authored Island scenario AI must continue bit-identically after restore"
        );
    }

    let make_sink = || {
        app.mods.build_match_mod_sink_for_mode(
            valid_save.replay.header.seed,
            &valid_save.replay.header.config.game_mode,
        )
    };

    // 2. Duplicate PlayerId(4) blob (valid or corrupt) fails before installing any state.
    let mut dup_save = valid_save.clone();
    dup_save
        .ai_commander_states
        .push((PlayerId(4), b"{corrupt".to_vec()));
    let dup_err = MatchRunner::from_match_save(
        &dup_save,
        &c_entry,
        std::sync::Arc::clone(&reg),
        make_sink(),
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect_err("from_match_save must reject duplicate P4 blob");
    assert!(
        dup_err.contains("duplicate") || dup_err.contains("Duplicate"),
        "expected duplicate AI error, got: {dup_err}"
    );

    // 3. Extra unassigned PlayerId(111) blob (both valid JSON and malformed) fails before installing any state.
    let ghost_blob = AiCommander::new(TeamId(1), PlayerId(111))
        .with_difficulty(AiDifficulty::Hard)
        .to_state_bytes()
        .unwrap();
    for bad_blob in [ghost_blob, b"{corrupt".to_vec()] {
        let mut unassigned_save = valid_save.clone();
        unassigned_save
            .ai_commander_states
            .push((PlayerId(111), bad_blob));
        let load_err = MatchRunner::from_match_save(
            &unassigned_save,
            &c_entry,
            std::sync::Arc::clone(&reg),
            make_sink(),
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect_err("from_match_save must reject unassigned PlayerId(111) blob");
        assert!(
            load_err.contains("unassigned or non-AI player 111"),
            "expected unassigned player 111 error, got: {load_err}"
        );
        let before_tick = restored_ok.world.tick();
        let resync_err = restored_ok
            .apply_state_resync(
                &unassigned_save,
                &c_entry,
                &reg,
                make_sink(),
                RenderQuality::High,
            )
            .expect_err("apply_state_resync must reject unassigned PlayerId(111) blob");
        assert!(
            resync_err.contains("unassigned or non-AI player 111"),
            "expected unassigned player 111 resync error, got: {resync_err}"
        );
        assert_eq!(
            restored_ok.world.tick(),
            before_tick,
            "failed apply_state_resync must leave live runner untouched"
        );
    }

    // 4. Atomic rejection in `restore_saved_ai_commander_states`: corrupt P4 prevents P1/P2 install.
    let mut fresh_runner = MatchRunner::from_match_save(
        &MatchSave {
            ai_commander_states: Vec::new(),
            ..valid_save.clone()
        },
        &c_entry,
        std::sync::Arc::clone(&reg),
        make_sink(),
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("fresh runner");
    let mut mixed_corrupt = valid_save.ai_commander_states.clone();
    if let Some((_, blob)) = mixed_corrupt.iter_mut().find(|(pid, _)| *pid == p4_entry.0) {
        *blob = b"{malformed".to_vec();
    }
    let corrupt_err = fresh_runner
        .restore_saved_ai_commander_states(&mixed_corrupt)
        .expect_err("corrupt P4 blob must fail");
    assert!(
        corrupt_err.contains("Failed to restore saved AI state for player 4"),
        "expected player 4 decode error, got: {corrupt_err}"
    );
    assert!(
        fresh_runner.ai_commander_players().is_empty(),
        "failed restore_saved_ai_commander_states must abort before auto-attaching or installing any AI state"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_recheck_high_a_same_tick_transfer_and_removal_match_mcp_and_desktop() {
    use rw_client::{MapCatalogEntry, MatchRunner, ModBridge};
    use rw_headless::McpServer;
    use rw_net::replay::{MatchSave, ReplayCommand};
    use rw_types::{PlayerCommand, Tick};
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    fn call_mcp(server: &mut McpServer, tool: &str, args: &Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": tool, "arguments": args }
        });
        let input = format!("{req}\n");
        let mut out = Vec::new();
        server
            .serve_stdio(Cursor::new(input.as_bytes()), &mut out)
            .expect("mcp stdio");
        let text = String::from_utf8(out).expect("utf8");
        let resp: Value = serde_json::from_str(text.trim()).expect("json response");
        assert!(resp.get("error").is_none(), "mcp error: {resp}");
        let body = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool text");
        serde_json::from_str(body).expect("tool json")
    }

    let (_app, tmp_dir) = crate::common::isolated_client_app("phase3_recheck_high_a");
    let mods_dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("mods");
    let mods_dir_str = mods_dir.display().to_string();
    let mod_bridge = ModBridge::load_from_dir(&mods_dir);
    let reg = mod_bridge.active_registry();

    let make_flat_entry = |save: &MatchSave| -> MapCatalogEntry {
        let flat_map = rw_net::replay::build_synthetic_flat_map(
            &save.replay.header.config.map_id,
            save.replay.header.config.biome,
            2,
        );
        MapCatalogEntry {
            id: save.replay.header.config.map_id.clone(),
            name: save.replay.header.config.map_id.clone(),
            category: rw_sim::MapCategory::Skirmish,
            biome: flat_map.biome,
            max_players: 2,
            team_layout: String::from("1v1"),
            naval_capable: false,
            source_path: None,
            content_hash: flat_map.content_hash(),
            map: flat_map,
        }
    };

    // 1. Exact transfer scenario: flat LOS sandbox map, seed 4242, tanks at (10,10) and (55,55),
    //    step once, then queue tick-5 `sandbox_set_team` (team 1 tank -> team 0, respect_fog=false)
    //    followed by `move` to (40,40) as player 0 (respect_fog=true), save at tick 1, step to tick 9.
    let transfer_in = tmp_dir.path().join("transfer_input.rws");
    let transfer_uninterrupted_out = tmp_dir.path().join("transfer_uninterrupted.rws");
    let transfer_mcp_out = tmp_dir.path().join("transfer_mcp.rws");
    let mut mcp = McpServer::new();
    let created = call_mcp(
        &mut mcp,
        "create_match",
        &json!({
            "seed": 4242,
            "map_id": "phase3_recheck_transfer",
            "test_flat_map": true,
            "game_mode": "sandbox",
            "fog_mode": "los",
            "mods_dir": mods_dir_str,
            "team_count": 2,
            "human_teams": [0, 1],
            "enable_ai_opponents": false,
            "spawn_starting_units": false
        }),
    );
    let mid = created["match_id"].as_str().unwrap().to_owned();
    let _ = call_mcp(
        &mut mcp,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 55.0, "y": 55.0 }
            ]
        }),
    );
    let _ = call_mcp(
        &mut mcp,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    );
    let st = call_mcp(&mut mcp, "inspect_state", &json!({ "match_id": mid }));
    assert_eq!(st["tick"], 1);
    let find_tank = |team: u64| -> Value {
        st["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["team"].as_u64() == Some(team))
            .unwrap()["id"]
            .clone()
    };
    let t0 = find_tank(0);
    let t1 = find_tank(1);

    let r1 = call_mcp(
        &mut mcp,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [{
                "type": "sandbox_set_team",
                "tick": 5,
                "unit": t1,
                "new_team": 0
            }]
        }),
    );
    assert_eq!(r1["accepted_count"], 1, "{r1}");
    let r2 = call_mcp(
        &mut mcp,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [{
                "type": "move",
                "tick": 5,
                "player": 0,
                "units": [t1],
                "x": 40.0,
                "y": 40.0
            }]
        }),
    );
    assert_eq!(r2["accepted_count"], 1, "{r2}");
    let _ = call_mcp(
        &mut mcp,
        "save_match",
        &json!({ "match_id": mid, "path": transfer_in.display().to_string() }),
    );

    // Uninterrupted MCP steps ticks 1..9.
    let unint_step = call_mcp(
        &mut mcp,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 8, "respect_fog": false }),
    );
    assert!(
        unint_step["events"]["commands_rejected"]
            .as_array()
            .unwrap()
            .is_empty(),
        "uninterrupted MCP must reject 0 commands: {unint_step}"
    );
    let _ = call_mcp(
        &mut mcp,
        "save_match",
        &json!({ "match_id": mid, "path": transfer_uninterrupted_out.display().to_string() }),
    );
    let unint_save =
        MatchSave::load_from_path(&transfer_uninterrupted_out).expect("uninterrupted save");

    // Reload in fresh MCP and step ticks 1..9.
    let mut mcp_reload = McpServer::new();
    let loaded = call_mcp(
        &mut mcp_reload,
        "load_match",
        &json!({ "path": transfer_in.display().to_string(), "mods_dir": mods_dir_str }),
    );
    let reload_mid = loaded["match_id"].as_str().unwrap().to_owned();
    let reload_step = call_mcp(
        &mut mcp_reload,
        "step_ticks",
        &json!({ "match_id": reload_mid, "ticks": 8, "respect_fog": false }),
    );
    assert!(
        reload_step["events"]["commands_rejected"]
            .as_array()
            .unwrap()
            .is_empty(),
        "MCP reload must reject 0 commands: {reload_step}"
    );
    let _ = call_mcp(
        &mut mcp_reload,
        "save_match",
        &json!({ "match_id": reload_mid, "path": transfer_mcp_out.display().to_string() }),
    );
    let mcp_reload_save = MatchSave::load_from_path(&transfer_mcp_out).expect("mcp reload save");

    // Load in desktop MatchRunner and step ticks 1..9.
    let input_save = MatchSave::load_from_path(&transfer_in).expect("load transfer input save");
    let flat_entry = make_flat_entry(&input_save);
    let desktop_sink = mod_bridge.build_match_mod_sink_for_mode(
        input_save.replay.header.seed,
        &input_save.replay.header.config.game_mode,
    );
    let mut desktop_runner = MatchRunner::from_match_save(
        &input_save,
        &flat_entry,
        std::sync::Arc::clone(&reg),
        desktop_sink,
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("desktop load transfer save");
    for _ in 0..8 {
        desktop_runner.step_single_tick(RenderQuality::High);
    }
    let desktop_save = desktop_runner
        .capture_match_save("transfer_desktop")
        .expect("capture desktop save");

    let tick5_cmds = |save: &MatchSave| -> Vec<ReplayCommand> {
        save.replay
            .frames
            .iter()
            .filter(|f| f.tick == Tick(5))
            .flat_map(|f| f.commands.clone())
            .collect()
    };
    let desktop_t5 = tick5_cmds(&desktop_save);
    let mcp_t5 = tick5_cmds(&mcp_reload_save);
    let unint_t5 = tick5_cmds(&unint_save);
    assert_eq!(
        desktop_t5.len(),
        2,
        "desktop tick-5 must record both SandboxSetTeam and Move, got: {desktop_t5:?}"
    );
    assert!(matches!(
        desktop_t5[0],
        ReplayCommand::SandboxSetTeam { .. }
    ));
    assert!(matches!(
        desktop_t5[1],
        ReplayCommand::Stamped(ref sc) if matches!(sc.command, PlayerCommand::Move { .. })
    ));
    assert_eq!(
        desktop_t5, unint_t5,
        "desktop recorded tick-5 commands must equal uninterrupted MCP"
    );
    assert_eq!(
        desktop_t5, mcp_t5,
        "desktop recorded tick-5 commands must equal MCP reload"
    );
    assert_eq!(
        desktop_save.expected_checksum.overall, unint_save.expected_checksum.overall,
        "desktop tick-9 overall checksum must equal uninterrupted MCP"
    );
    assert_eq!(
        desktop_save.expected_checksum.overall, mcp_reload_save.expected_checksum.overall,
        "desktop tick-9 overall checksum must equal MCP reload"
    );

    // 2. Same-tick removal (`sandbox_destroy_unit` with respect_fog=false followed by `move` with
    //    respect_fog=true) and same-tick transfer-away (`sandbox_set_team` team 0 -> team 1 with
    //    respect_fog=false followed by `move` with respect_fog=true): BOTH desktop and MCP must
    //    reject the subsequent `respect_fog: true` Move and match on recorded commands & checksums!
    for (case_name, first_cmd) in [
        (
            "destroy_then_move",
            json!({ "type": "sandbox_destroy_unit", "tick": 5, "unit": t0 }),
        ),
        (
            "transfer_away_then_move",
            json!({ "type": "sandbox_set_team", "tick": 5, "unit": t0, "new_team": 1 }),
        ),
    ] {
        let case_in = tmp_dir.path().join(format!("{case_name}_in.rws"));
        let case_mcp_out = tmp_dir.path().join(format!("{case_name}_mcp.rws"));
        let mut srv = McpServer::new();
        let c = call_mcp(
            &mut srv,
            "create_match",
            &json!({
                "seed": 4242,
                "map_id": format!("phase3_recheck_{case_name}"),
                "test_flat_map": true,
                "game_mode": "sandbox",
                "fog_mode": "los",
                "mods_dir": mods_dir_str,
                "team_count": 2,
                "human_teams": [0, 1],
                "enable_ai_opponents": false,
                "spawn_starting_units": false
            }),
        );
        let cmid = c["match_id"].as_str().unwrap().to_owned();
        let _ = call_mcp(
            &mut srv,
            "issue_commands",
            &json!({
                "match_id": cmid,
                "commands": [
                    { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                    { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 55.0, "y": 55.0 }
                ]
            }),
        );
        let _ = call_mcp(
            &mut srv,
            "step_ticks",
            &json!({ "match_id": cmid, "ticks": 1 }),
        );
        let a1 = call_mcp(
            &mut srv,
            "issue_commands",
            &json!({ "match_id": cmid, "respect_fog": false, "commands": [first_cmd] }),
        );
        assert_eq!(a1["accepted_count"], 1, "{case_name}: {a1}");
        let a2 = call_mcp(
            &mut srv,
            "issue_commands",
            &json!({
                "match_id": cmid,
                "respect_fog": true,
                "commands": [{
                    "type": "move",
                    "tick": 5,
                    "player": 0,
                    "units": [t0],
                    "x": 20.0,
                    "y": 20.0
                }]
            }),
        );
        assert_eq!(a2["accepted_count"], 1, "{case_name}: {a2}");
        let _ = call_mcp(
            &mut srv,
            "save_match",
            &json!({ "match_id": cmid, "path": case_in.display().to_string() }),
        );
        let mcp_step = call_mcp(
            &mut srv,
            "step_ticks",
            &json!({ "match_id": cmid, "ticks": 8, "respect_fog": false }),
        );
        assert_eq!(
            mcp_step["events"]["commands_rejected"]
                .as_array()
                .unwrap()
                .len(),
            1,
            "{case_name}: MCP must reject the stale respect_fog=true Move: {mcp_step}"
        );
        let _ = call_mcp(
            &mut srv,
            "save_match",
            &json!({ "match_id": cmid, "path": case_mcp_out.display().to_string() }),
        );
        let expected_save = MatchSave::load_from_path(&case_mcp_out).expect("mcp case save");

        let save_in = MatchSave::load_from_path(&case_in).expect("case input save");
        let entry = make_flat_entry(&save_in);
        let sink = mod_bridge.build_match_mod_sink_for_mode(
            save_in.replay.header.seed,
            &save_in.replay.header.config.game_mode,
        );
        let mut runner = MatchRunner::from_match_save(
            &save_in,
            &entry,
            std::sync::Arc::clone(&reg),
            sink,
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("desktop load case save");
        for _ in 0..8 {
            runner.step_single_tick(RenderQuality::High);
        }
        let actual_save = runner
            .capture_match_save(case_name)
            .expect("desktop capture case save");
        assert_eq!(
            tick5_cmds(&actual_save),
            tick5_cmds(&expected_save),
            "{case_name}: desktop and MCP must record identical tick-5 commands (Move rejected)"
        );
        assert_eq!(
            tick5_cmds(&actual_save).len(),
            1,
            "{case_name}: only the first command may be recorded at tick 5"
        );
        assert_eq!(
            actual_save.expected_checksum.overall, expected_save.expected_checksum.overall,
            "{case_name}: desktop and MCP must match tick-9 overall checksum"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_recheck_high_b_tick_zero_resync_preserves_fog_policy_without_duplication() {
    use rw_client::{GameModeKind, MatchRunner};
    use rw_net::replay::{MatchSave, ReplayCommand};
    use rw_types::{MatchConfig, PlayerControl, PlayerId, PlayerSlot, TeamId, Tick};
    use std::collections::BTreeMap;

    let (app, _dir) = common::isolated_client_app("phase3_recheck_high_b");
    let map_entry = app.maps.entries[0].clone();
    let reg = app.mods.active_registry();

    let mut cfg = MatchConfig::default_skirmish(5151, &map_entry.id);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("HumanA"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("HumanB"),
            control: PlayerControl::Human,
            color_index: 1,
        },
    ];

    let base_runner = MatchRunner::start_match(
        &map_entry,
        std::sync::Arc::clone(&reg),
        cfg.clone(),
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let base_t0_save = base_runner
        .capture_match_save("two_human_t0_base")
        .expect("capture base tick-0 save");
    assert_eq!(base_t0_save.expected_checksum.tick, Tick::ZERO);

    let grant = ReplayCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 1_000,
    };
    let count_tick0_grants = |runner: &MatchRunner| -> usize {
        runner
            .export_replay_archive()
            .tick_frames
            .iter()
            .filter(|f| f.tick == Tick::ZERO)
            .flat_map(|f| &f.commands)
            .filter(|c| {
                matches!(
                    c,
                    ReplayCommand::SandboxGrantCredits {
                        team: TeamId(0),
                        delta: 1_000
                    }
                )
            })
            .count()
    };

    for (respect_fog, expected_delta, expected_grants) in
        [(true, 0_i32, 0_usize), (false, 1_000, 1)]
    {
        let raw_bytes = base_t0_save
            .clone()
            .with_pending_commands_and_fog(
                vec![(Tick::ZERO, vec![grant.clone()])],
                vec![(Tick::ZERO, vec![respect_fog])],
            )
            .to_bytes()
            .expect("encode tick-0 grant save");
        let save = MatchSave::from_bytes(&raw_bytes).expect("decode tick-0 grant save");

        // 1. Ordinary load via `from_match_save`.
        let mut loaded = MatchRunner::from_match_save(
            &save,
            &map_entry,
            std::sync::Arc::clone(&reg),
            None,
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("ordinary tick-0 load");
        let paused_loaded = loaded
            .capture_match_save("paused_loaded")
            .expect("paused capture after ordinary load");
        assert_eq!(
            paused_loaded.pending_respect_fog,
            vec![(Tick::ZERO, vec![respect_fog])],
            "ordinary load must preserve exact tick-0 fog policy [{respect_fog}]"
        );
        let credits_before = loaded.world.player_credits(PlayerId(0));
        loaded.step_single_tick(RenderQuality::High);
        let credits_after = loaded.world.player_credits(PlayerId(0));
        assert_eq!(
            credits_after - credits_before,
            expected_delta,
            "ordinary load credit delta mismatch for respect_fog={respect_fog}"
        );
        assert_eq!(
            count_tick0_grants(&loaded),
            expected_grants,
            "ordinary load recorded grant count mismatch for respect_fog={respect_fog}"
        );

        // 2. Local `apply_state_resync_with_mode` onto a live Skirmish runner at Tick 0.
        let mut resynced = MatchRunner::start_match(
            &map_entry,
            std::sync::Arc::clone(&reg),
            cfg.clone(),
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        resynced
            .apply_state_resync_with_mode(&save, &map_entry, &reg, None, RenderQuality::High, None)
            .expect("apply_state_resync_with_mode at tick 0");
        let paused_resynced = resynced
            .capture_match_save("paused_resynced")
            .expect("paused capture after tick-0 resync");
        assert_eq!(
            paused_resynced.pending_respect_fog,
            vec![(Tick::ZERO, vec![respect_fog])],
            "tick-0 resync must preserve exact single-queue policy [{respect_fog}] without duplication"
        );
        assert_eq!(
            paused_resynced.pending_commands,
            vec![(Tick::ZERO, vec![grant.clone()])],
            "tick-0 resync must keep the grant in one queue with no duplicate copy"
        );
        let r_before = resynced.world.player_credits(PlayerId(0));
        resynced.step_single_tick(RenderQuality::High);
        let r_after = resynced.world.player_credits(PlayerId(0));
        assert_eq!(
            r_after - r_before,
            expected_delta,
            "tick-0 resync credit delta mismatch for respect_fog={respect_fog}"
        );
        assert_eq!(
            count_tick0_grants(&resynced),
            expected_grants,
            "tick-0 resync recorded grant count mismatch for respect_fog={respect_fog}"
        );
        assert_eq!(
            resynced.world.checksums(),
            loaded.world.checksums(),
            "tick-0 resync must match ordinary load checksum for respect_fog={respect_fog}"
        );

        // 3. Multiplayer tick-0 resync must NOT convert arbitrary grants into opening forces!
        let mut mp_runner = MatchRunner::start_match(
            &map_entry,
            std::sync::Arc::clone(&reg),
            cfg.clone(),
            GameModeKind::Multiplayer,
            RenderQuality::High,
            true,
            false,
        );
        mp_runner
            .apply_state_resync_with_mode(&save, &map_entry, &reg, None, RenderQuality::High, None)
            .expect("MP tick-0 resync");
        let mp_before = mp_runner.world.player_credits(PlayerId(0));
        mp_runner.step_single_tick(RenderQuality::High);
        assert_eq!(
            mp_runner.world.player_credits(PlayerId(0)) - mp_before,
            0,
            "MP tick-0 resync must never promote arbitrary grants (respect_fog={respect_fog}) into opening forces"
        );
        assert_eq!(count_tick0_grants(&mp_runner), 0);
    }

    // 4. Genuine Multiplayer tick-0 opening-force spawns (respect_fog=false) remain 100% intact!
    let mut mp_opening = MatchRunner::start_match(
        &map_entry,
        std::sync::Arc::clone(&reg),
        cfg,
        GameModeKind::Multiplayer,
        RenderQuality::High,
        true,
        false,
    );
    mp_opening
        .apply_state_resync_with_mode(
            &base_t0_save,
            &map_entry,
            &reg,
            None,
            RenderQuality::High,
            None,
        )
        .expect("MP tick-0 opening-force resync");
    mp_opening.step_single_tick(RenderQuality::High);
    assert!(
        mp_opening.world.units().dense_slice().len() >= 4,
        "MP tick-0 resync must still spawn genuine opening forces, got {} units",
        mp_opening.world.units().dense_slice().len()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_recheck_medium_c_desktop_rejects_scenario_disabled_human_seat_commander() {
    use rw_ai::{AiCommander, AiDifficulty};
    use rw_client::{GameModeKind, MatchRunner};
    use rw_net::replay::MatchSave;
    use rw_types::{MatchConfig, PlayerControl, PlayerId, PlayerSlot, TeamId};
    use std::collections::BTreeMap;

    let (app, _dir) = common::isolated_client_app("phase3_recheck_medium_c_desktop");
    let map_entry = app
        .maps
        .entries
        .iter()
        .find(|e| e.id == "campaign_m01_dividing_river")
        .expect("campaign_m01_dividing_river in catalog")
        .clone();
    let reg = app.mods.active_registry();

    let mut cfg = MatchConfig::default_skirmish(222, &map_entry.id);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Human0"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("AI1"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(2),
            name: String::from("AI2"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
        PlayerSlot {
            id: PlayerId(3),
            team: TeamId(3),
            name: String::from("Human3Disabled"),
            control: PlayerControl::Human,
            color_index: 3,
        },
    ];

    let make_sink = || {
        app.mods
            .build_match_mod_sink_for_mode(cfg.seed, &cfg.game_mode)
    };
    let mut runner = MatchRunner::start_match(
        &map_entry,
        std::sync::Arc::clone(&reg),
        cfg.clone(),
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    runner.attach_mod_sink(make_sink());
    runner.attach_ai();
    assert!(
        runner.world.scenario_ai_disabled_for(PlayerId(3)),
        "Dividing River must mark P3 as scenario AI-disabled"
    );
    assert!(
        !runner.world.scenario_ai_disabled_for(PlayerId(0)),
        "Dividing River must leave P0 eligible"
    );
    let active_ids: Vec<PlayerId> = runner
        .world
        .active_ai_actors()
        .into_iter()
        .map(|a| a.player)
        .collect();
    assert_eq!(active_ids, vec![PlayerId(1), PlayerId(2)]);

    for _ in 0..3 {
        runner.step_single_tick(RenderQuality::High);
    }
    let valid_save = runner
        .capture_match_save("river_tick3_valid")
        .expect("capture tick-3 Dividing River save");

    let p3_blob = AiCommander::new(TeamId(3), PlayerId(3))
        .with_difficulty(AiDifficulty::Medium)
        .to_state_bytes()
        .expect("serialize P3 commander blob");
    let mut bad_save = valid_save.clone();
    bad_save.ai_commander_states.push((PlayerId(3), p3_blob));

    // 1. Direct load must reject before installing any commander state.
    let load_err = MatchRunner::from_match_save(
        &bad_save,
        &map_entry,
        std::sync::Arc::clone(&reg),
        make_sink(),
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect_err("desktop from_match_save must reject scenario-disabled P3 commander blob");
    assert!(
        load_err.contains("scenario-disabled player 3"),
        "expected scenario-disabled player 3 error, got: {load_err}"
    );

    // 2. Resync must reject and leave live runner untouched.
    let before_checksum = runner.world.checksums();
    let before_players = runner.ai_commander_players().to_vec();
    let resync_err = runner
        .apply_state_resync(
            &bad_save,
            &map_entry,
            &reg,
            make_sink(),
            RenderQuality::High,
        )
        .expect_err("desktop apply_state_resync must reject scenario-disabled P3 commander blob");
    assert!(
        resync_err.contains("scenario-disabled player 3"),
        "expected scenario-disabled player 3 resync error, got: {resync_err}"
    );
    assert_eq!(runner.world.checksums(), before_checksum);
    assert_eq!(runner.ai_commander_players(), before_players.as_slice());

    // 3. Direct restore_saved_ai_commander_states on a fresh runner must abort before installing any state.
    let mut fresh = MatchRunner::from_match_save(
        &MatchSave {
            ai_commander_states: Vec::new(),
            ..valid_save.clone()
        },
        &map_entry,
        std::sync::Arc::clone(&reg),
        make_sink(),
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("fresh runner without AI blobs");
    let restore_err = fresh
        .restore_saved_ai_commander_states(&bad_save.ai_commander_states)
        .expect_err("restore_saved_ai_commander_states must reject scenario-disabled P3 blob");
    assert!(restore_err.contains("scenario-disabled player 3"));
    assert!(
        fresh.ai_commander_players().is_empty(),
        "failed restore must install zero commanders"
    );

    // 4. Control: eligible non-disabled human takeover (P0) still loads and restores cleanly.
    let p0_blob = AiCommander::new(TeamId(0), PlayerId(0))
        .with_difficulty(AiDifficulty::Hard)
        .to_state_bytes()
        .expect("serialize P0 takeover blob");
    let mut takeover_save = valid_save;
    takeover_save
        .ai_commander_states
        .push((PlayerId(0), p0_blob));
    let mut takeover_runner = MatchRunner::from_match_save(
        &takeover_save,
        &map_entry,
        std::sync::Arc::clone(&reg),
        make_sink(),
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("eligible non-disabled human takeover P0 must load cleanly");
    takeover_runner
        .restore_saved_ai_commander_states(&takeover_save.ai_commander_states)
        .expect("eligible non-disabled human takeover P0 must restore cleanly");
    assert!(
        takeover_runner
            .ai_commander_players()
            .contains(&PlayerId(0)),
        "eligible human takeover P0 must attach cleanly"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_recheck_medium_d_desktop_enforces_split_pending_per_tick_limit() {
    use rw_client::MatchRunner;
    use rw_net::replay::{MAX_REPLAY_COMMANDS_PER_FRAME, MatchSave, ReplayCommand, SAVE_MAGIC};
    use rw_types::{TeamId, Tick};
    use std::collections::BTreeMap;

    let (mut app, _dir) = common::isolated_client_app("phase3_recheck_medium_d_desktop");
    app.launch_skirmish(false);
    let map_entry = app.maps.entries[app.skirmish.selected_map_idx].clone();
    let reg = app.mods.active_registry();
    for _ in 0..4 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    let base_save = app
        .runner
        .capture_match_save("tick4_base")
        .expect("capture tick-4 base save");
    let make_sink = || {
        app.mods.build_match_mod_sink_for_mode(
            base_save.replay.header.seed,
            &base_save.replay.header.config.game_mode,
        )
    };
    let cmd = ReplayCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 1,
    };

    // 1. Two aligned tick-4 entries of 16,384 + 1 must fail to_bytes, sealed from_bytes, and desktop load.
    let over_save = base_save.clone().with_pending_commands_and_fog(
        vec![
            (Tick(4), vec![cmd.clone(); MAX_REPLAY_COMMANDS_PER_FRAME]),
            (Tick(4), vec![cmd.clone()]),
        ],
        vec![
            (Tick(4), vec![false; MAX_REPLAY_COMMANDS_PER_FRAME]),
            (Tick(4), vec![true]),
        ],
    );
    assert!(over_save.to_bytes().is_err());
    let payload = postcard::to_stdvec(&over_save).expect("raw postcard payload");
    let mut raw = Vec::from(SAVE_MAGIC);
    raw.extend_from_slice(&payload);
    raw.extend_from_slice(blake3::hash(&raw).as_bytes());
    assert!(
        MatchSave::from_bytes(&raw).is_err(),
        "sealed 16,384 + 1 save must fail from_bytes"
    );
    assert!(
        MatchRunner::from_match_save(
            &over_save,
            &map_entry,
            std::sync::Arc::clone(&reg),
            make_sink(),
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .is_err(),
        "desktop from_match_save must reject 16,384 + 1 split tick-4 save"
    );

    // 2. Control: 16,383 + 1 (= 16,384) passes to_bytes, from_bytes, desktop load, and paused re-save!
    let exact_save = base_save.clone().with_pending_commands_and_fog(
        vec![
            (
                Tick(4),
                vec![cmd.clone(); MAX_REPLAY_COMMANDS_PER_FRAME - 1],
            ),
            (Tick(4), vec![cmd]),
        ],
        vec![
            (Tick(4), vec![false; MAX_REPLAY_COMMANDS_PER_FRAME - 1]),
            (Tick(4), vec![true]),
        ],
    );
    let bytes = exact_save
        .to_bytes()
        .expect("16,383 + 1 control save must encode");
    let decoded = MatchSave::from_bytes(&bytes).expect("16,383 + 1 control save must decode");
    let loaded = MatchRunner::from_match_save(
        &decoded,
        &map_entry,
        std::sync::Arc::clone(&reg),
        make_sink(),
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("desktop must load 16,383 + 1 control save");
    let resaved = loaded
        .capture_match_save("tick4_resaved_16384")
        .expect("desktop paused re-save of merged 16,384 commands must succeed");
    assert_eq!(resaved.pending_commands.len(), 1);
    assert_eq!(resaved.pending_commands[0].0, Tick(4));
    assert_eq!(
        resaved.pending_commands[0].1.len(),
        MAX_REPLAY_COMMANDS_PER_FRAME
    );
    assert_eq!(
        resaved.pending_respect_fog[0].1.len(),
        MAX_REPLAY_COMMANDS_PER_FRAME
    );
    assert!(resaved.pending_respect_fog[0].1[MAX_REPLAY_COMMANDS_PER_FRAME - 1]);
    let resaved_bytes = resaved
        .to_bytes()
        .expect("re-saved merged 16,384 save must encode");
    let _ = MatchSave::from_bytes(&resaved_bytes)
        .expect("re-saved merged 16,384 save must decode cleanly");
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_final_high1_queued_command_ordering_and_world_queue_dispatch_parity() {
    use rw_client::{MapCatalogEntry, MatchRunner, ModBridge};
    use rw_headless::McpServer;
    use rw_net::replay::{MatchSave, ReplayCommand};
    use rw_types::{PlayerCommand, Tick};
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    fn call_mcp(server: &mut McpServer, tool: &str, args: &Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": tool, "arguments": args }
        });
        let input = format!("{req}\n");
        let mut out = Vec::new();
        server
            .serve_stdio(Cursor::new(input.as_bytes()), &mut out)
            .expect("mcp stdio");
        let text = String::from_utf8(out).expect("utf8");
        let resp: Value = serde_json::from_str(text.trim()).expect("json response");
        assert!(resp.get("error").is_none(), "mcp error: {resp}");
        let body = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool text");
        serde_json::from_str(body).expect("tool json")
    }

    let (_app, tmp_dir) = crate::common::isolated_client_app("phase3_final_high1");
    let mods_dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("mods");
    let mods_dir_str = mods_dir.display().to_string();
    let mod_bridge = ModBridge::load_from_dir(&mods_dir);
    let reg = mod_bridge.active_registry();

    let make_flat_entry = |save: &MatchSave| -> MapCatalogEntry {
        let flat_map = rw_net::replay::build_synthetic_flat_map(
            &save.replay.header.config.map_id,
            save.replay.header.config.biome,
            2,
        );
        MapCatalogEntry {
            id: save.replay.header.config.map_id.clone(),
            name: save.replay.header.config.map_id.clone(),
            category: rw_sim::MapCategory::Skirmish,
            biome: flat_map.biome,
            max_players: 2,
            team_layout: String::from("1v1"),
            naval_capable: false,
            source_path: None,
            content_hash: flat_map.content_hash(),
            map: flat_map,
        }
    };
    let tick5_cmds = |save: &MatchSave| -> Vec<ReplayCommand> {
        save.replay
            .frames
            .iter()
            .filter(|f| f.tick == Tick(5))
            .flat_map(|f| f.commands.clone())
            .collect()
    };

    // Case 1 (exact sign-off scenario): tick-5 transfer of hidden P1 tank to P0 (respect_fog=false)
    // followed by P0 move of that same tank to (40,40) wrapped in `EnqueuePending` (respect_fog=true).
    // `EnqueuePending` executes BEFORE direct commands, so BOTH MCP and desktop must reject the
    // queued move, record ONLY the transfer at tick 5, match tick-9 checksums, and reload cleanly.
    //
    // Case 2 (admitted `EnqueuePending` control): tick-5 transfer of hidden P1 tank to P0
    // (respect_fog=false) followed by P0 move of its OWN visible tank wrapped in `EnqueuePending`
    // (respect_fog=true). BOTH MCP and desktop must admit the queued move FIRST via
    // `world.queue_command`, record `[EnqueuePending(Move), SandboxSetTeam]`, match tick-9
    // checksums, and reload cleanly via a second `MatchRunner::from_match_save`.
    for (case_name, target_team_of_move, expect_queued_admitted) in [
        ("queued_move_hidden_after_transfer", 1_u64, false),
        ("queued_move_visible_before_transfer", 0_u64, true),
    ] {
        let in_path = tmp_dir.path().join(format!("{case_name}_in.rws"));
        let unint_path = tmp_dir.path().join(format!("{case_name}_unint.rws"));
        let mcp_path = tmp_dir.path().join(format!("{case_name}_mcp.rws"));

        let mut mcp = McpServer::new();
        let created = call_mcp(
            &mut mcp,
            "create_match",
            &json!({
                "seed": 4242,
                "map_id": format!("phase3_final_{case_name}"),
                "test_flat_map": true,
                "game_mode": "sandbox",
                "fog_mode": "los",
                "mods_dir": mods_dir_str,
                "team_count": 2,
                "human_teams": [0, 1],
                "enable_ai_opponents": false,
                "spawn_starting_units": false
            }),
        );
        let mid = created["match_id"].as_str().unwrap().to_owned();
        let _ = call_mcp(
            &mut mcp,
            "issue_commands",
            &json!({
                "match_id": mid,
                "commands": [
                    { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                    { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 55.0, "y": 55.0 }
                ]
            }),
        );
        let _ = call_mcp(
            &mut mcp,
            "step_ticks",
            &json!({ "match_id": mid, "ticks": 1 }),
        );
        let st = call_mcp(&mut mcp, "inspect_state", &json!({ "match_id": mid }));
        let find_tank = |team: u64| -> Value {
            st["units"]
                .as_array()
                .unwrap()
                .iter()
                .find(|u| u["team"].as_u64() == Some(team))
                .unwrap()["id"]
                .clone()
        };
        let t1 = find_tank(1);
        let moved_tank = find_tank(target_team_of_move);

        let r1 = call_mcp(
            &mut mcp,
            "issue_commands",
            &json!({
                "match_id": mid,
                "respect_fog": false,
                "commands": [{
                    "type": "sandbox_set_team",
                    "tick": 5,
                    "unit": t1,
                    "new_team": 0
                }]
            }),
        );
        assert_eq!(r1["accepted_count"], 1, "{case_name}: {r1}");
        let r2 = call_mcp(
            &mut mcp,
            "issue_commands",
            &json!({
                "match_id": mid,
                "respect_fog": true,
                "commands": [{
                    "EnqueuePending": {
                        "tick": 5,
                        "player": 0,
                        "sequence": 1,
                        "command": {
                            "Move": {
                                "order_id": 1,
                                "units": [moved_tank],
                                "destination": { "x": 2_621_440, "y": 2_621_440 },
                                "policy": "Direct",
                                "queued": false
                            }
                        }
                    }
                }]
            }),
        );
        assert_eq!(r2["accepted_count"], 1, "{case_name}: {r2}");
        let _ = call_mcp(
            &mut mcp,
            "save_match",
            &json!({ "match_id": mid, "path": in_path.display().to_string() }),
        );

        // 1. Uninterrupted MCP ticks 1..9.
        let unint_step = call_mcp(
            &mut mcp,
            "step_ticks",
            &json!({ "match_id": mid, "ticks": 8, "stop_on_winner": false }),
        );
        let expected_rejections = usize::from(!expect_queued_admitted);
        assert_eq!(
            unint_step["events"]["commands_rejected"]
                .as_array()
                .unwrap()
                .len(),
            expected_rejections,
            "{case_name}: uninterrupted MCP rejection count mismatch: {unint_step}"
        );
        let _ = call_mcp(
            &mut mcp,
            "save_match",
            &json!({ "match_id": mid, "path": unint_path.display().to_string() }),
        );
        let unint_save = MatchSave::load_from_path(&unint_path).expect("uninterrupted save");

        // 2. Reloaded MCP ticks 1..9.
        let mut mcp_reload = McpServer::new();
        let loaded = call_mcp(
            &mut mcp_reload,
            "load_match",
            &json!({ "path": in_path.display().to_string(), "mods_dir": mods_dir_str }),
        );
        let reload_mid = loaded["match_id"].as_str().unwrap().to_owned();
        let reload_step = call_mcp(
            &mut mcp_reload,
            "step_ticks",
            &json!({ "match_id": reload_mid, "ticks": 8, "stop_on_winner": false }),
        );
        assert_eq!(
            reload_step["events"]["commands_rejected"]
                .as_array()
                .unwrap()
                .len(),
            expected_rejections,
            "{case_name}: reloaded MCP rejection count mismatch: {reload_step}"
        );
        let _ = call_mcp(
            &mut mcp_reload,
            "save_match",
            &json!({ "match_id": reload_mid, "path": mcp_path.display().to_string() }),
        );
        let mcp_save = MatchSave::load_from_path(&mcp_path).expect("reloaded mcp save");

        // 3. Desktop reload ticks 1..9.
        let input_save = MatchSave::load_from_path(&in_path).expect("load input save");
        let flat_entry = make_flat_entry(&input_save);
        let desktop_sink = mod_bridge.build_match_mod_sink_for_mode(
            input_save.replay.header.seed,
            &input_save.replay.header.config.game_mode,
        );
        let mut desktop_runner = MatchRunner::from_match_save(
            &input_save,
            &flat_entry,
            std::sync::Arc::clone(&reg),
            desktop_sink,
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("desktop load input save");
        for _ in 0..8 {
            desktop_runner.step_single_tick(RenderQuality::High);
        }
        let desktop_save = desktop_runner
            .capture_match_save(case_name)
            .expect("capture desktop tick-9 save");

        let d_t5 = tick5_cmds(&desktop_save);
        let m_t5 = tick5_cmds(&mcp_save);
        let u_t5 = tick5_cmds(&unint_save);
        assert_eq!(
            d_t5, u_t5,
            "{case_name}: desktop tick-5 commands must match uninterrupted MCP"
        );
        assert_eq!(
            d_t5, m_t5,
            "{case_name}: desktop tick-5 commands must match MCP reload"
        );
        if expect_queued_admitted {
            assert_eq!(
                d_t5.len(),
                2,
                "{case_name}: expected queued move + transfer"
            );
            assert!(matches!(
                d_t5[0],
                ReplayCommand::EnqueuePending(ref sc) if matches!(sc.command, PlayerCommand::Move { .. })
            ));
            assert!(matches!(d_t5[1], ReplayCommand::SandboxSetTeam { .. }));
        } else {
            assert_eq!(d_t5.len(), 1, "{case_name}: expected transfer only");
            assert!(matches!(d_t5[0], ReplayCommand::SandboxSetTeam { .. }));
        }
        assert_eq!(
            desktop_save.expected_checksum.overall, unint_save.expected_checksum.overall,
            "{case_name}: desktop tick-9 checksum must match uninterrupted MCP"
        );
        assert_eq!(
            desktop_save.expected_checksum.overall, mcp_save.expected_checksum.overall,
            "{case_name}: desktop tick-9 checksum must match MCP reload"
        );

        // 4. Reload recaptured desktop `.rws` via a SECOND `MatchRunner::from_match_save`!
        let desktop_bytes = desktop_save
            .to_bytes()
            .expect("encode recaptured desktop save");
        let desktop_decoded =
            MatchSave::from_bytes(&desktop_bytes).expect("decode recaptured desktop save");
        let second_sink = mod_bridge.build_match_mod_sink_for_mode(
            desktop_decoded.replay.header.seed,
            &desktop_decoded.replay.header.config.game_mode,
        );
        let second_runner = MatchRunner::from_match_save(
            &desktop_decoded,
            &flat_entry,
            std::sync::Arc::clone(&reg),
            second_sink,
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("second MatchRunner::from_match_save on recaptured desktop .rws must succeed");
        assert_eq!(
            second_runner.world.checksums(),
            desktop_save.expected_checksum,
            "{case_name}: second desktop reload checksum must match recaptured tick-9 checksum"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_final_high2_surrender_eligibility_parity_across_desktop_and_mcp() {
    use rw_client::{MapCatalogEntry, MatchRunner, ModBridge};
    use rw_headless::McpServer;
    use rw_net::replay::{MatchSave, ReplayCommand};
    use rw_types::{PlayerCommand, PlayerId, Tick};
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    fn call_mcp(server: &mut McpServer, tool: &str, args: &Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": tool, "arguments": args }
        });
        let input = format!("{req}\n");
        let mut out = Vec::new();
        server
            .serve_stdio(Cursor::new(input.as_bytes()), &mut out)
            .expect("mcp stdio");
        let text = String::from_utf8(out).expect("utf8");
        let resp: Value = serde_json::from_str(text.trim()).expect("json response");
        assert!(resp.get("error").is_none(), "mcp error: {resp}");
        let body = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool text");
        serde_json::from_str(body).expect("tool json")
    }

    #[derive(Clone, Copy)]
    enum RemovalKind {
        Transfer,
        Destroy,
    }

    struct SurrenderCase {
        name: &'static str,
        p1_opening_units: usize,
        removal: RemovalKind,
        spawn_p1_same_tick: bool,
        surrender_respect_fog: bool,
        expect_accepted: bool,
    }

    let (_app, tmp_dir) = crate::common::isolated_client_app("phase3_final_high2");
    let mods_dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("mods");
    let mods_dir_str = mods_dir.display().to_string();
    let mod_bridge = ModBridge::load_from_dir(&mods_dir);
    let reg = mod_bridge.active_registry();

    let make_flat_entry = |save: &MatchSave| -> MapCatalogEntry {
        let flat_map = rw_net::replay::build_synthetic_flat_map(
            &save.replay.header.config.map_id,
            save.replay.header.config.biome,
            2,
        );
        MapCatalogEntry {
            id: save.replay.header.config.map_id.clone(),
            name: save.replay.header.config.map_id.clone(),
            category: rw_sim::MapCategory::Skirmish,
            biome: flat_map.biome,
            max_players: 2,
            team_layout: String::from("1v1"),
            naval_capable: false,
            source_path: None,
            content_hash: flat_map.content_hash(),
            map: flat_map,
        }
    };
    let tick5_cmds = |save: &MatchSave| -> Vec<ReplayCommand> {
        save.replay
            .frames
            .iter()
            .filter(|f| f.tick == Tick(5))
            .flat_map(|f| f.commands.clone())
            .collect()
    };

    let cases = [
        SurrenderCase {
            name: "transfer_last_unit_fog_true",
            p1_opening_units: 1,
            removal: RemovalKind::Transfer,
            spawn_p1_same_tick: false,
            surrender_respect_fog: true,
            expect_accepted: false,
        },
        SurrenderCase {
            name: "transfer_last_unit_fog_false",
            p1_opening_units: 1,
            removal: RemovalKind::Transfer,
            spawn_p1_same_tick: false,
            surrender_respect_fog: false,
            expect_accepted: false,
        },
        SurrenderCase {
            name: "destroy_last_unit_fog_true",
            p1_opening_units: 1,
            removal: RemovalKind::Destroy,
            spawn_p1_same_tick: false,
            surrender_respect_fog: true,
            expect_accepted: false,
        },
        SurrenderCase {
            name: "transfer_one_with_remaining_unit",
            p1_opening_units: 2,
            removal: RemovalKind::Transfer,
            spawn_p1_same_tick: false,
            surrender_respect_fog: true,
            expect_accepted: true,
        },
        SurrenderCase {
            name: "transfer_last_unit_plus_same_tick_spawn",
            p1_opening_units: 1,
            removal: RemovalKind::Transfer,
            spawn_p1_same_tick: true,
            surrender_respect_fog: true,
            expect_accepted: true,
        },
    ];

    for case in cases {
        let in_path = tmp_dir.path().join(format!("{}_in.rws", case.name));
        let unint_path = tmp_dir.path().join(format!("{}_unint.rws", case.name));
        let mcp_path = tmp_dir.path().join(format!("{}_mcp.rws", case.name));

        let mut mcp = McpServer::new();
        let created = call_mcp(
            &mut mcp,
            "create_match",
            &json!({
                "seed": 4242,
                "map_id": format!("phase3_final_{}", case.name),
                "test_flat_map": true,
                "game_mode": "sandbox",
                "fog_mode": "los",
                "mods_dir": mods_dir_str,
                "team_count": 2,
                "human_teams": [0, 1],
                "enable_ai_opponents": false,
                "spawn_starting_units": false
            }),
        );
        let mid = created["match_id"].as_str().unwrap().to_owned();
        let mut opening_spawns = vec![
            json!({ "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 }),
            json!({ "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 55.0, "y": 55.0 }),
        ];
        if case.p1_opening_units > 1 {
            opening_spawns.push(
                json!({ "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 55.0, "y": 50.0 }),
            );
        }
        let _ = call_mcp(
            &mut mcp,
            "issue_commands",
            &json!({ "match_id": mid, "commands": opening_spawns }),
        );
        let _ = call_mcp(
            &mut mcp,
            "step_ticks",
            &json!({ "match_id": mid, "ticks": 1 }),
        );
        let st = call_mcp(&mut mcp, "inspect_state", &json!({ "match_id": mid }));
        let t1 = st["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["team"].as_u64() == Some(1))
            .unwrap()["id"]
            .clone();

        let first_cmd = match case.removal {
            RemovalKind::Destroy => {
                json!({ "type": "sandbox_destroy_unit", "tick": 5, "unit": t1 })
            }
            RemovalKind::Transfer => {
                json!({ "type": "sandbox_set_team", "tick": 5, "unit": t1, "new_team": 0 })
            }
        };
        let mut batch_unfogged = vec![first_cmd];
        if case.spawn_p1_same_tick {
            batch_unfogged.push(json!({
                "type": "sandbox_spawn_unit",
                "tick": 5,
                "team": 1,
                "unit_type": "tank",
                "x": 50.0,
                "y": 55.0
            }));
        }
        let r1 = call_mcp(
            &mut mcp,
            "issue_commands",
            &json!({
                "match_id": mid,
                "respect_fog": false,
                "commands": batch_unfogged
            }),
        );
        assert_eq!(
            r1["accepted_count"],
            batch_unfogged.len(),
            "{}: {r1}",
            case.name
        );

        let r2 = call_mcp(
            &mut mcp,
            "issue_commands",
            &json!({
                "match_id": mid,
                "respect_fog": case.surrender_respect_fog,
                "commands": [{ "type": "surrender", "tick": 5, "player": 1 }]
            }),
        );
        assert_eq!(r2["accepted_count"], 1, "{}: {r2}", case.name);
        let _ = call_mcp(
            &mut mcp,
            "save_match",
            &json!({ "match_id": mid, "path": in_path.display().to_string() }),
        );

        // 1. Uninterrupted MCP.
        let unint_step = call_mcp(
            &mut mcp,
            "step_ticks",
            &json!({ "match_id": mid, "ticks": 8, "stop_on_winner": false }),
        );
        let unint_rej = unint_step["events"]["commands_rejected"]
            .as_array()
            .unwrap();
        if case.expect_accepted {
            assert!(
                unint_rej.is_empty(),
                "{}: uninterrupted MCP must accept surrender: {unint_step}",
                case.name
            );
        } else {
            assert_eq!(unint_rej.len(), 1, "{}: {unint_step}", case.name);
            assert_eq!(unint_rej[0]["code"], "ineligible_surrender");
        }
        let _ = call_mcp(
            &mut mcp,
            "save_match",
            &json!({ "match_id": mid, "path": unint_path.display().to_string() }),
        );
        let unint_save = MatchSave::load_from_path(&unint_path).expect("unint save");

        // 2. Reloaded MCP.
        let mut mcp_reload = McpServer::new();
        let loaded = call_mcp(
            &mut mcp_reload,
            "load_match",
            &json!({ "path": in_path.display().to_string(), "mods_dir": mods_dir_str }),
        );
        let reload_mid = loaded["match_id"].as_str().unwrap().to_owned();
        let reload_step = call_mcp(
            &mut mcp_reload,
            "step_ticks",
            &json!({ "match_id": reload_mid, "ticks": 8, "stop_on_winner": false }),
        );
        assert_eq!(
            reload_step["events"]["commands_rejected"]
                .as_array()
                .unwrap()
                .len(),
            usize::from(!case.expect_accepted),
            "{}: reloaded MCP rejection mismatch: {reload_step}",
            case.name
        );
        let _ = call_mcp(
            &mut mcp_reload,
            "save_match",
            &json!({ "match_id": reload_mid, "path": mcp_path.display().to_string() }),
        );
        let mcp_save = MatchSave::load_from_path(&mcp_path).expect("mcp save");

        // 3. Desktop reload.
        let input_save = MatchSave::load_from_path(&in_path).expect("input save");
        let flat_entry = make_flat_entry(&input_save);
        let desktop_sink = mod_bridge.build_match_mod_sink_for_mode(
            input_save.replay.header.seed,
            &input_save.replay.header.config.game_mode,
        );
        let mut desktop_runner = MatchRunner::from_match_save(
            &input_save,
            &flat_entry,
            std::sync::Arc::clone(&reg),
            desktop_sink,
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("desktop load save");
        for _ in 0..8 {
            desktop_runner.step_single_tick(RenderQuality::High);
        }
        assert_eq!(
            desktop_runner.world.has_surrendered(PlayerId(1)),
            case.expect_accepted,
            "{}: desktop P1 surrender state mismatch",
            case.name
        );
        let desktop_save = desktop_runner
            .capture_match_save(case.name)
            .expect("capture desktop save");

        let d_t5 = tick5_cmds(&desktop_save);
        let u_t5 = tick5_cmds(&unint_save);
        let m_t5 = tick5_cmds(&mcp_save);
        assert_eq!(
            d_t5, u_t5,
            "{}: desktop tick-5 commands must equal uninterrupted MCP",
            case.name
        );
        assert_eq!(
            d_t5, m_t5,
            "{}: desktop tick-5 commands must equal reloaded MCP",
            case.name
        );
        let has_surrender = d_t5.iter().any(|cmd| {
            matches!(
                cmd,
                ReplayCommand::Stamped(sc)
                    if sc.player == PlayerId(1) && matches!(sc.command, PlayerCommand::Surrender)
            )
        });
        assert_eq!(
            has_surrender, case.expect_accepted,
            "{}: recorded tick-5 surrender mismatch: {d_t5:?}",
            case.name
        );
        assert_eq!(
            desktop_save.expected_checksum.overall, unint_save.expected_checksum.overall,
            "{}: desktop tick-9 checksum must equal uninterrupted MCP",
            case.name
        );
        assert_eq!(
            desktop_save.expected_checksum.overall, mcp_save.expected_checksum.overall,
            "{}: desktop tick-9 checksum must equal reloaded MCP",
            case.name
        );

        // 4. Recaptured desktop save reloads cleanly.
        let second_sink = mod_bridge.build_match_mod_sink_for_mode(
            desktop_save.replay.header.seed,
            &desktop_save.replay.header.config.game_mode,
        );
        let second_runner = MatchRunner::from_match_save(
            &desktop_save,
            &flat_entry,
            std::sync::Arc::clone(&reg),
            second_sink,
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("second desktop reload must succeed");
        assert_eq!(
            second_runner.world.checksums(),
            desktop_save.expected_checksum
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_r2_high1_world_queued_and_scheduled_sale_surrender_parity() {
    use rw_client::{MapCatalogEntry, MatchRunner, ModBridge};
    use rw_headless::McpServer;
    use rw_net::replay::{MatchSave, ReplayCommand, verify_replay_with_assets_mode_and_hooks};
    use rw_types::{PlayerCommand, PlayerId, StampedCommand, Tick, UnitId};
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    fn call_mcp(server: &mut McpServer, tool: &str, args: &Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": tool, "arguments": args }
        });
        let input = format!("{req}\n");
        let mut out = Vec::new();
        server
            .serve_stdio(Cursor::new(input.as_bytes()), &mut out)
            .expect("mcp stdio");
        let text = String::from_utf8(out).expect("utf8");
        let resp: Value = serde_json::from_str(text.trim()).expect("json response");
        assert!(resp.get("error").is_none(), "mcp error: {resp}");
        let body = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool text");
        serde_json::from_str(body).expect("tool json")
    }

    let (_app, tmp_dir) = crate::common::isolated_client_app("phase3_r2_high1");
    let mods_dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("mods");
    let mods_dir_str = mods_dir.display().to_string();
    let mod_bridge = ModBridge::load_from_dir(&mods_dir);
    let reg = mod_bridge.active_registry();

    let make_flat_entry = |save: &MatchSave| -> MapCatalogEntry {
        let flat_map = rw_net::replay::build_synthetic_flat_map(
            &save.replay.header.config.map_id,
            save.replay.header.config.biome,
            2,
        );
        MapCatalogEntry {
            id: save.replay.header.config.map_id.clone(),
            name: save.replay.header.config.map_id.clone(),
            category: rw_sim::MapCategory::Skirmish,
            biome: flat_map.biome,
            max_players: 2,
            team_layout: String::from("1v1"),
            naval_capable: false,
            source_path: None,
            content_hash: flat_map.content_hash(),
            map: flat_map,
        }
    };
    let tick5_cmds = |save: &MatchSave| -> Vec<ReplayCommand> {
        save.replay
            .frames
            .iter()
            .filter(|f| f.tick == Tick(5))
            .flat_map(|f| f.commands.clone())
            .collect()
    };

    // Variant A: World-queued sale (`SimWorld::queue_command` at tick 1 for tick 5 seq 0) +
    // MCP-scheduled fog-checked P1 surrender for tick 5, stepped to tick 2 and saved, then
    // continued through tick 9 across uninterrupted desktop, desktop reload, and MCP reload.
    let base_t1_path = tmp_dir.path().join("world_sell_base_t1.rws");
    let world_sell_in_path = tmp_dir.path().join("world_sell_input_t2.rws");
    let world_sell_mcp_path = tmp_dir.path().join("world_sell_mcp_t9.rws");

    let mut mcp_setup = McpServer::new();
    let created = call_mcp(
        &mut mcp_setup,
        "create_match",
        &json!({
            "seed": 4242,
            "map_id": "phase3_r2_world_sell",
            "test_flat_map": true,
            "game_mode": "sandbox",
            "fog_mode": "los",
            "mods_dir": mods_dir_str,
            "team_count": 2,
            "human_teams": [0, 1],
            "enable_ai_opponents": false,
            "spawn_starting_units": false
        }),
    );
    let mid = created["match_id"].as_str().unwrap().to_owned();
    let _ = call_mcp(
        &mut mcp_setup,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "land_factory", "x": 55.0, "y": 55.0 }
            ]
        }),
    );
    let _ = call_mcp(
        &mut mcp_setup,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    );
    let st = call_mcp(&mut mcp_setup, "inspect_state", &json!({ "match_id": mid }));
    assert_eq!(st["tick"], 1);
    let fac_json = st["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["team"].as_u64() == Some(1))
        .unwrap()["id"]
        .clone();
    let fac_uid = UnitId::new(
        u32::try_from(fac_json["index"].as_u64().unwrap()).unwrap(),
        u32::try_from(fac_json["generation"].as_u64().unwrap()).unwrap(),
    );

    let surr_res = call_mcp(
        &mut mcp_setup,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [{ "type": "surrender", "tick": 5, "player": 1 }]
        }),
    );
    assert_eq!(surr_res["accepted_count"], 1, "{surr_res}");
    let _ = call_mcp(
        &mut mcp_setup,
        "save_match",
        &json!({ "match_id": mid, "path": base_t1_path.display().to_string() }),
    );

    let base_t1_save = MatchSave::load_from_path(&base_t1_path).expect("load t1 base save");
    let flat_entry = make_flat_entry(&base_t1_save);
    let make_sink = |save: &MatchSave| {
        mod_bridge.build_match_mod_sink_for_mode(
            save.replay.header.seed,
            &save.replay.header.config.game_mode,
        )
    };

    let mut unint_desktop = MatchRunner::from_match_save(
        &base_t1_save,
        &flat_entry,
        std::sync::Arc::clone(&reg),
        make_sink(&base_t1_save),
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("load t1 save into desktop");
    unint_desktop
        .world
        .queue_command(StampedCommand {
            tick: Tick(5),
            player: PlayerId(1),
            sequence: 0,
            command: PlayerCommand::SellStructure { structure: fac_uid },
        })
        .expect("queue tick-5 sell at tick 1");
    unint_desktop.step_single_tick(RenderQuality::High); // tick 1 -> tick 2
    assert_eq!(unint_desktop.world.tick(), Tick(2));
    unint_desktop
        .save_match_save_to_path(&world_sell_in_path, "world_sell_t2")
        .expect("save tick-2 world_sell input");

    // 1. Uninterrupted desktop: tick 2 -> tick 9.
    for _ in 0..7 {
        unint_desktop.step_single_tick(RenderQuality::High);
    }
    assert_eq!(unint_desktop.world.tick(), Tick(9));
    assert!(!unint_desktop.world.has_surrendered(PlayerId(1)));
    let unint_desktop_save = unint_desktop
        .capture_match_save("world_sell_unint_desktop")
        .expect("capture uninterrupted desktop save");

    // 2. Desktop reload of tick-2 save: tick 2 -> tick 9.
    let t2_input_save =
        MatchSave::load_from_path(&world_sell_in_path).expect("load tick-2 input save");
    let mut reload_desktop = MatchRunner::from_match_save(
        &t2_input_save,
        &flat_entry,
        std::sync::Arc::clone(&reg),
        make_sink(&t2_input_save),
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("desktop reload tick-2 input");
    for _ in 0..7 {
        reload_desktop.step_single_tick(RenderQuality::High);
    }
    assert!(!reload_desktop.world.has_surrendered(PlayerId(1)));
    let reload_desktop_save = reload_desktop
        .capture_match_save("world_sell_reload_desktop")
        .expect("capture desktop reload save");

    // 3. MCP reload of tick-2 save: tick 2 -> tick 9.
    let mut mcp_reload = McpServer::new();
    let loaded = call_mcp(
        &mut mcp_reload,
        "load_match",
        &json!({ "path": world_sell_in_path.display().to_string(), "mods_dir": mods_dir_str }),
    );
    let reload_mid = loaded["match_id"].as_str().unwrap().to_owned();
    let step_res = call_mcp(
        &mut mcp_reload,
        "step_ticks",
        &json!({ "match_id": reload_mid, "ticks": 7, "stop_on_winner": false }),
    );
    let rej = step_res["events"]["commands_rejected"].as_array().unwrap();
    assert_eq!(
        rej.len(),
        1,
        "MCP reload must reject surrender after world-queued sale: {step_res}"
    );
    assert_eq!(rej[0]["tick"], 5);
    assert_eq!(rej[0]["code"], "ineligible_surrender");
    let _ = call_mcp(
        &mut mcp_reload,
        "save_match",
        &json!({ "match_id": reload_mid, "path": world_sell_mcp_path.display().to_string() }),
    );
    let reload_mcp_save = MatchSave::load_from_path(&world_sell_mcp_path).expect("load mcp save");

    assert!(
        tick5_cmds(&unint_desktop_save).is_empty(),
        "uninterrupted desktop must have empty tick-5 frame (no surrender)"
    );
    assert_eq!(
        tick5_cmds(&reload_desktop_save),
        tick5_cmds(&unint_desktop_save),
        "desktop reload tick-5 frame must match uninterrupted desktop"
    );
    assert_eq!(
        tick5_cmds(&reload_mcp_save),
        tick5_cmds(&unint_desktop_save),
        "MCP reload tick-5 frame must match uninterrupted desktop (no surrender)"
    );
    assert_eq!(
        reload_desktop_save.expected_checksum.overall, unint_desktop_save.expected_checksum.overall,
        "desktop reload tick-9 overall checksum must match uninterrupted desktop"
    );
    assert_eq!(
        reload_mcp_save.expected_checksum.overall, unint_desktop_save.expected_checksum.overall,
        "MCP reload tick-9 overall checksum must match uninterrupted desktop"
    );

    // Both recaptured desktop and MCP tick-9 saves reload and verify cleanly.
    for (label, save) in [
        ("desktop_t9", &reload_desktop_save),
        ("mcp_t9", &reload_mcp_save),
    ] {
        let mut sink = make_sink(save);
        let rep = verify_replay_with_assets_mode_and_hooks(
            &save.replay,
            Some(flat_entry.map.clone()),
            Some(std::sync::Arc::clone(&reg)),
            None,
            sink.as_mut().map(|s| s as &mut dyn rw_sim::ModEventSink),
        )
        .expect("verify tick-9 replay");
        assert!(rep.passed, "{label}: verify_replay failed: {rep:?}");
        let second = MatchRunner::from_match_save(
            save,
            &flat_entry,
            std::sync::Arc::clone(&reg),
            make_sink(save),
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("second desktop reload of tick-9 save");
        assert_eq!(second.world.checksums(), save.expected_checksum);
    }

    // Variant B: Scheduled `EnqueuePending(SellStructure)` delivery at tick 5 + fog-checked
    // surrender at tick 5 — desktop and MCP must BOTH reject surrender (`ineligible_surrender`),
    // record ONLY `[EnqueuePending(SellStructure)]` at tick 5, and reach the exact same tick-9
    // overall checksum as Variant A!
    let sched_in_path = tmp_dir.path().join("scheduled_sell_input.rws");
    let sched_mcp_path = tmp_dir.path().join("scheduled_sell_mcp.rws");
    let mut mcp_sched = McpServer::new();
    let c2 = call_mcp(
        &mut mcp_sched,
        "create_match",
        &json!({
            "seed": 4242,
            "map_id": "phase3_r2_world_sell",
            "test_flat_map": true,
            "game_mode": "sandbox",
            "fog_mode": "los",
            "mods_dir": mods_dir_str,
            "team_count": 2,
            "human_teams": [0, 1],
            "enable_ai_opponents": false,
            "spawn_starting_units": false
        }),
    );
    let mid2 = c2["match_id"].as_str().unwrap().to_owned();
    let _ = call_mcp(
        &mut mcp_sched,
        "issue_commands",
        &json!({
            "match_id": mid2,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "land_factory", "x": 55.0, "y": 55.0 }
            ]
        }),
    );
    let _ = call_mcp(
        &mut mcp_sched,
        "step_ticks",
        &json!({ "match_id": mid2, "ticks": 1 }),
    );
    let st2 = call_mcp(
        &mut mcp_sched,
        "inspect_state",
        &json!({ "match_id": mid2 }),
    );
    let scheduled_factory_id = st2["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["team"].as_u64() == Some(1))
        .unwrap()["id"]
        .clone();
    // Issue surrender BEFORE EnqueuePending(SellStructure) to also prove canonical ordering.
    let s1 = call_mcp(
        &mut mcp_sched,
        "issue_commands",
        &json!({
            "match_id": mid2,
            "respect_fog": true,
            "commands": [{ "type": "surrender", "tick": 5, "player": 1 }]
        }),
    );
    assert_eq!(s1["accepted_count"], 1, "{s1}");
    let s2 = call_mcp(
        &mut mcp_sched,
        "issue_commands",
        &json!({
            "match_id": mid2,
            "respect_fog": false,
            "commands": [{
                "EnqueuePending": {
                    "tick": 5,
                    "player": 1,
                    "sequence": 0,
                    "command": { "SellStructure": { "structure": scheduled_factory_id } }
                }
            }]
        }),
    );
    assert_eq!(s2["accepted_count"], 1, "{s2}");
    let _ = call_mcp(
        &mut mcp_sched,
        "save_match",
        &json!({ "match_id": mid2, "path": sched_in_path.display().to_string() }),
    );

    let sched_step = call_mcp(
        &mut mcp_sched,
        "step_ticks",
        &json!({ "match_id": mid2, "ticks": 8, "stop_on_winner": false }),
    );
    let sched_rej = sched_step["events"]["commands_rejected"]
        .as_array()
        .unwrap();
    assert_eq!(
        sched_rej.len(),
        1,
        "scheduled EnqueuePending sale must reject surrender in MCP: {sched_step}"
    );
    assert_eq!(sched_rej[0]["code"], "ineligible_surrender");
    let _ = call_mcp(
        &mut mcp_sched,
        "save_match",
        &json!({ "match_id": mid2, "path": sched_mcp_path.display().to_string() }),
    );
    let sched_mcp_save = MatchSave::load_from_path(&sched_mcp_path).expect("load sched mcp save");

    let sched_in_save = MatchSave::load_from_path(&sched_in_path).expect("load sched input");
    let mut sched_desktop = MatchRunner::from_match_save(
        &sched_in_save,
        &flat_entry,
        std::sync::Arc::clone(&reg),
        make_sink(&sched_in_save),
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("desktop load scheduled sale input");
    for _ in 0..8 {
        sched_desktop.step_single_tick(RenderQuality::High);
    }
    assert!(!sched_desktop.world.has_surrendered(PlayerId(1)));
    let sched_desktop_save = sched_desktop
        .capture_match_save("scheduled_sell_desktop")
        .expect("capture scheduled desktop save");

    let d5 = tick5_cmds(&sched_desktop_save);
    let m5 = tick5_cmds(&sched_mcp_save);
    assert_eq!(
        d5.len(),
        1,
        "expected only EnqueuePending(SellStructure): {d5:?}"
    );
    assert!(matches!(
        d5[0],
        ReplayCommand::EnqueuePending(ref sc)
            if matches!(sc.command, PlayerCommand::SellStructure { .. })
    ));
    assert_eq!(
        d5, m5,
        "scheduled sale tick-5 frames must match between desktop and MCP"
    );
    assert_eq!(
        sched_desktop_save.expected_checksum.overall, sched_mcp_save.expected_checksum.overall,
        "scheduled sale tick-9 overall checksum must match between desktop and MCP"
    );
    assert_eq!(
        sched_desktop_save.expected_checksum.overall, unint_desktop_save.expected_checksum.overall,
        "scheduled EnqueuePending sale and world-queued sale must produce identical tick-9 checksums"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_r2_medium2_clone_then_delete_and_clone_survives_surrender_parity() {
    use rw_client::{MapCatalogEntry, MatchRunner, ModBridge};
    use rw_headless::McpServer;
    use rw_net::replay::{MatchSave, ReplayCommand};
    use rw_types::{PlayerCommand, PlayerId, Tick};
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    fn call_mcp(server: &mut McpServer, tool: &str, args: &Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": tool, "arguments": args }
        });
        let input = format!("{req}\n");
        let mut out = Vec::new();
        server
            .serve_stdio(Cursor::new(input.as_bytes()), &mut out)
            .expect("mcp stdio");
        let text = String::from_utf8(out).expect("utf8");
        let resp: Value = serde_json::from_str(text.trim()).expect("json response");
        assert!(resp.get("error").is_none(), "mcp error: {resp}");
        let body = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool text");
        serde_json::from_str(body).expect("tool json")
    }

    let (_app, tmp_dir) = crate::common::isolated_client_app("phase3_r2_medium2");
    let mods_dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("mods");
    let mods_dir_str = mods_dir.display().to_string();
    let mod_bridge = ModBridge::load_from_dir(&mods_dir);
    let reg = mod_bridge.active_registry();

    let make_flat_entry = |save: &MatchSave| -> MapCatalogEntry {
        let flat_map = rw_net::replay::build_synthetic_flat_map(
            &save.replay.header.config.map_id,
            save.replay.header.config.biome,
            2,
        );
        MapCatalogEntry {
            id: save.replay.header.config.map_id.clone(),
            name: save.replay.header.config.map_id.clone(),
            category: rw_sim::MapCategory::Skirmish,
            biome: flat_map.biome,
            max_players: 2,
            team_layout: String::from("1v1"),
            naval_capable: false,
            source_path: None,
            content_hash: flat_map.content_hash(),
            map: flat_map,
        }
    };
    let tick5_has_surrender = |save: &MatchSave| -> bool {
        save.replay
            .frames
            .iter()
            .filter(|f| f.tick == Tick(5))
            .flat_map(|f| &f.commands)
            .any(|c| {
                matches!(
                    c,
                    ReplayCommand::Stamped(sc)
                        if sc.player == PlayerId(1) && matches!(sc.command, PlayerCommand::Surrender)
                )
            })
    };

    let run_case = |case_name: &str,
                    include_clone: bool,
                    delete_area: bool,
                    transfer_orig: bool,
                    issue_surrender: bool,
                    expect_surrender: bool|
     -> [u8; 32] {
        let in_path = tmp_dir.path().join(format!("{case_name}_in.rws"));
        let mcp_path = tmp_dir.path().join(format!("{case_name}_mcp.rws"));
        let mut mcp = McpServer::new();
        let created = call_mcp(
            &mut mcp,
            "create_match",
            &json!({
                "seed": 4242,
                "map_id": "phase3_r2_clone_delete",
                "test_flat_map": true,
                "game_mode": "sandbox",
                "fog_mode": "los",
                "mods_dir": mods_dir_str,
                "team_count": 2,
                "human_teams": [0, 1],
                "enable_ai_opponents": false,
                "spawn_starting_units": false
            }),
        );
        let mid = created["match_id"].as_str().unwrap().to_owned();
        let _ = call_mcp(
            &mut mcp,
            "issue_commands",
            &json!({
                "match_id": mid,
                "commands": [
                    { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                    { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 55.0, "y": 55.0 }
                ]
            }),
        );
        let _ = call_mcp(
            &mut mcp,
            "step_ticks",
            &json!({ "match_id": mid, "ticks": 1 }),
        );
        let st = call_mcp(&mut mcp, "inspect_state", &json!({ "match_id": mid }));
        let t1 = st["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["team"].as_u64() == Some(1))
            .unwrap()["id"]
            .clone();

        let mut unfogged = Vec::new();
        if include_clone {
            unfogged.push(json!({
                "type": "sandbox_clone_at",
                "tick": 5,
                "x": 55.0,
                "y": 55.0,
                "count": 1
            }));
        }
        if delete_area {
            unfogged.push(json!({
                "type": "sandbox_delete_at",
                "tick": 5,
                "x": 55.0,
                "y": 55.0,
                "radius": 6.0
            }));
        }
        if transfer_orig {
            unfogged.push(json!({
                "type": "sandbox_set_team",
                "tick": 5,
                "unit": t1,
                "new_team": 0
            }));
        }
        let r1 = call_mcp(
            &mut mcp,
            "issue_commands",
            &json!({ "match_id": mid, "respect_fog": false, "commands": unfogged }),
        );
        assert_eq!(r1["accepted_count"], unfogged.len(), "{case_name}: {r1}");

        if issue_surrender {
            let r2 = call_mcp(
                &mut mcp,
                "issue_commands",
                &json!({
                    "match_id": mid,
                    "respect_fog": true,
                    "commands": [{ "type": "surrender", "tick": 5, "player": 1 }]
                }),
            );
            assert_eq!(r2["accepted_count"], 1, "{case_name}: {r2}");
        }
        let _ = call_mcp(
            &mut mcp,
            "save_match",
            &json!({ "match_id": mid, "path": in_path.display().to_string() }),
        );

        // 1. MCP reload ticks 1..9.
        let mut mcp_reload = McpServer::new();
        let loaded = call_mcp(
            &mut mcp_reload,
            "load_match",
            &json!({ "path": in_path.display().to_string(), "mods_dir": mods_dir_str }),
        );
        let rmid = loaded["match_id"].as_str().unwrap().to_owned();
        let step_res = call_mcp(
            &mut mcp_reload,
            "step_ticks",
            &json!({ "match_id": rmid, "ticks": 8, "stop_on_winner": false }),
        );
        let rej = step_res["events"]["commands_rejected"].as_array().unwrap();
        if !issue_surrender || expect_surrender {
            assert!(
                rej.is_empty(),
                "{case_name}: MCP must not reject commands: {step_res}"
            );
        } else {
            assert_eq!(
                rej.len(),
                1,
                "{case_name}: MCP must reject surrender: {step_res}"
            );
            assert_eq!(rej[0]["code"], "ineligible_surrender");
        }
        let _ = call_mcp(
            &mut mcp_reload,
            "save_match",
            &json!({ "match_id": rmid, "path": mcp_path.display().to_string() }),
        );
        let mcp_save = MatchSave::load_from_path(&mcp_path).expect("load mcp save");

        // 2. Desktop reload ticks 1..9.
        let input_save = MatchSave::load_from_path(&in_path).expect("load input save");
        let flat_entry = make_flat_entry(&input_save);
        let sink = mod_bridge.build_match_mod_sink_for_mode(
            input_save.replay.header.seed,
            &input_save.replay.header.config.game_mode,
        );
        let mut desktop = MatchRunner::from_match_save(
            &input_save,
            &flat_entry,
            std::sync::Arc::clone(&reg),
            sink,
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("desktop load");
        for _ in 0..8 {
            desktop.step_single_tick(RenderQuality::High);
        }
        assert_eq!(
            desktop.world.has_surrendered(PlayerId(1)),
            expect_surrender,
            "{case_name}: desktop P1 surrender mismatch"
        );
        let desktop_save = desktop
            .capture_match_save(case_name)
            .expect("capture desktop save");
        assert_eq!(tick5_has_surrender(&desktop_save), expect_surrender);
        assert_eq!(tick5_has_surrender(&mcp_save), expect_surrender);
        assert_eq!(
            desktop_save.expected_checksum.overall, mcp_save.expected_checksum.overall,
            "{case_name}: desktop and MCP tick-9 checksums must match"
        );
        desktop_save.expected_checksum.overall
    };

    // Clone then delete radius 6 -> both original and clone removed -> surrender rejected!
    let clone_delete_cs = run_case("clone_then_delete", true, true, false, true, false);
    // Clone + delete without surrender control -> identical tick-9 checksum!
    let clone_delete_no_surr_cs = run_case(
        "clone_then_delete_no_surrender",
        true,
        true,
        false,
        false,
        false,
    );
    assert_eq!(
        clone_delete_cs, clone_delete_no_surr_cs,
        "clone-then-delete with rejected surrender must match clone-then-delete without surrender"
    );
    // Delete-only with surrender also rejected identically on desktop & MCP.
    let _delete_only_cs = run_case(
        "delete_only_with_surrender",
        false,
        true,
        false,
        true,
        false,
    );
    // Positive control: clone then transfer ONLY the original tank -> clone survives -> surrender accepted!
    let _clone_survives_cs = run_case("clone_then_transfer_orig", true, false, true, true, true);
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_r2_high3_two_generation_reload_on_enqueue_tick_and_next_tick() {
    use rw_client::{MapCatalogEntry, MatchRunner, ModBridge};
    use rw_headless::McpServer;
    use rw_net::replay::{MatchSave, verify_replay_with_assets_mode_and_hooks};
    use rw_types::{PlayerCommand, PlayerId, StampedCommand, Tick, UnitId};
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    fn call_mcp(server: &mut McpServer, tool: &str, args: &Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": tool, "arguments": args }
        });
        let input = format!("{req}\n");
        let mut out = Vec::new();
        server
            .serve_stdio(Cursor::new(input.as_bytes()), &mut out)
            .expect("mcp stdio");
        let text = String::from_utf8(out).expect("utf8");
        let resp: Value = serde_json::from_str(text.trim()).expect("json response");
        assert!(resp.get("error").is_none(), "mcp error: {resp}");
        let body = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool text");
        serde_json::from_str(body).expect("tool json")
    }

    let (_app, tmp_dir) = crate::common::isolated_client_app("phase3_r2_high3");
    let mods_dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("mods");
    let mods_dir_str = mods_dir.display().to_string();
    let mod_bridge = ModBridge::load_from_dir(&mods_dir);
    let reg = mod_bridge.active_registry();

    let make_flat_entry = |save: &MatchSave| -> MapCatalogEntry {
        let flat_map = rw_net::replay::build_synthetic_flat_map(
            &save.replay.header.config.map_id,
            save.replay.header.config.biome,
            2,
        );
        MapCatalogEntry {
            id: save.replay.header.config.map_id.clone(),
            name: save.replay.header.config.map_id.clone(),
            category: rw_sim::MapCategory::Skirmish,
            biome: flat_map.biome,
            max_players: 2,
            team_layout: String::from("1v1"),
            naval_capable: false,
            source_path: None,
            content_hash: flat_map.content_hash(),
            map: flat_map,
        }
    };
    let make_sink = |save: &MatchSave| {
        mod_bridge.build_match_mod_sink_for_mode(
            save.replay.header.seed,
            &save.replay.header.config.game_mode,
        )
    };

    // Test BOTH save timings: saving at tick 1 immediately after queueing tick-5 SellStructure,
    // AND saving at tick 2 (after stepping tick 1 -> tick 2). Both must reload in desktop and MCP,
    // step to tick 9, capture second-generation saves to disk, and pass second-generation
    // `MatchRunner::from_match_save`, `MatchSave::restore_world`, AND `verify_replay`!
    for save_at_tick in [1_u64, 2_u64] {
        let tag = format!("save_t{save_at_tick}");
        let base_t1_path = tmp_dir.path().join(format!("{tag}_base_t1.rws"));
        let gen1_path = tmp_dir.path().join(format!("{tag}_gen1.rws"));
        let gen2_desktop_path = tmp_dir.path().join(format!("{tag}_gen2_desktop.rws"));
        let gen2_mcp_path = tmp_dir.path().join(format!("{tag}_gen2_mcp.rws"));

        let mut mcp_init = McpServer::new();
        let created = call_mcp(
            &mut mcp_init,
            "create_match",
            &json!({
                "seed": 4242,
                "map_id": "phase3_r2_terminal_sale",
                "test_flat_map": true,
                "game_mode": "sandbox",
                "fog_mode": "los",
                "mods_dir": mods_dir_str,
                "team_count": 2,
                "human_teams": [0, 1],
                "enable_ai_opponents": false,
                "spawn_starting_units": false
            }),
        );
        let mid = created["match_id"].as_str().unwrap().to_owned();
        let _ = call_mcp(
            &mut mcp_init,
            "issue_commands",
            &json!({
                "match_id": mid,
                "commands": [
                    { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                    { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "land_factory", "x": 55.0, "y": 55.0 }
                ]
            }),
        );
        let _ = call_mcp(
            &mut mcp_init,
            "step_ticks",
            &json!({ "match_id": mid, "ticks": 1 }),
        );
        let st = call_mcp(&mut mcp_init, "inspect_state", &json!({ "match_id": mid }));
        let fac_json = st["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["team"].as_u64() == Some(1))
            .unwrap()["id"]
            .clone();
        let fac_uid = UnitId::new(
            u32::try_from(fac_json["index"].as_u64().unwrap()).unwrap(),
            u32::try_from(fac_json["generation"].as_u64().unwrap()).unwrap(),
        );
        let _ = call_mcp(
            &mut mcp_init,
            "save_match",
            &json!({ "match_id": mid, "path": base_t1_path.display().to_string() }),
        );

        let base_save = MatchSave::load_from_path(&base_t1_path).expect("load base t1 save");
        let flat_entry = make_flat_entry(&base_save);
        let mut unint = MatchRunner::from_match_save(
            &base_save,
            &flat_entry,
            std::sync::Arc::clone(&reg),
            make_sink(&base_save),
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("load base t1 into desktop");
        unint
            .world
            .queue_command(StampedCommand {
                tick: Tick(5),
                player: PlayerId(1),
                sequence: 0,
                command: PlayerCommand::SellStructure { structure: fac_uid },
            })
            .expect("queue tick-5 sell at tick 1");

        if save_at_tick == 2 {
            unint.step_single_tick(RenderQuality::High);
        }
        assert_eq!(unint.world.tick(), Tick(save_at_tick));
        unint
            .save_match_save_to_path(&gen1_path, &tag)
            .expect("save gen1");

        let remaining_ticks = 9_u64 - save_at_tick;
        for _ in 0..remaining_ticks {
            unint.step_single_tick(RenderQuality::High);
        }
        assert_eq!(unint.world.tick(), Tick(9));
        let expected_t9 = unint.world.checksums();

        // Gen 1 -> Gen 2 via Desktop.
        let gen1 = MatchSave::load_from_path(&gen1_path).expect("load gen1 from disk");
        let mut desktop_gen1 = MatchRunner::from_match_save(
            &gen1,
            &flat_entry,
            std::sync::Arc::clone(&reg),
            make_sink(&gen1),
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("desktop load gen1");
        for _ in 0..remaining_ticks {
            desktop_gen1.step_single_tick(RenderQuality::High);
        }
        assert_eq!(desktop_gen1.world.checksums(), expected_t9);
        desktop_gen1
            .save_match_save_to_path(&gen2_desktop_path, "gen2_desktop")
            .expect("save gen2 desktop");

        // Gen 1 -> Gen 2 via MCP.
        let mut mcp_gen1 = McpServer::new();
        let loaded = call_mcp(
            &mut mcp_gen1,
            "load_match",
            &json!({ "path": gen1_path.display().to_string(), "mods_dir": mods_dir_str }),
        );
        let rmid = loaded["match_id"].as_str().unwrap().to_owned();
        let _ = call_mcp(
            &mut mcp_gen1,
            "step_ticks",
            &json!({ "match_id": rmid, "ticks": remaining_ticks, "stop_on_winner": false }),
        );
        let _ = call_mcp(
            &mut mcp_gen1,
            "save_match",
            &json!({ "match_id": rmid, "path": gen2_mcp_path.display().to_string() }),
        );

        // Gen 2 reload from disk through BOTH `MatchRunner::from_match_save` AND `verify_replay`!
        for (consumer, path) in [("desktop", &gen2_desktop_path), ("mcp", &gen2_mcp_path)] {
            let gen2 = MatchSave::load_from_path(path).expect("load gen2 from disk");
            assert_eq!(
                gen2.expected_checksum, expected_t9,
                "{tag}/{consumer}: tick-9 checksum mismatch"
            );

            let mut verify_sink = make_sink(&gen2);
            let report = verify_replay_with_assets_mode_and_hooks(
                &gen2.replay,
                Some(flat_entry.map.clone()),
                Some(std::sync::Arc::clone(&reg)),
                None,
                verify_sink
                    .as_mut()
                    .map(|s| s as &mut dyn rw_sim::ModEventSink),
            )
            .expect("verify gen2 replay");
            assert!(
                report.passed,
                "{tag}/{consumer}: gen2 verify_replay failed: {report:?}"
            );
            assert_eq!(
                report.checkpoints_verified,
                gen2.replay.checkpoints.len(),
                "{tag}/{consumer}: every checkpoint must verify"
            );
            assert_eq!(report.final_checksum, expected_t9);

            let mut restore_sink = make_sink(&gen2);
            let restored = gen2
                .restore_world_with_hooks(
                    Some(flat_entry.map.clone()),
                    Some(std::sync::Arc::clone(&reg)),
                    restore_sink
                        .as_mut()
                        .map(|s| s as &mut dyn rw_sim::ModEventSink),
                )
                .expect("restore_world on gen2");
            assert_eq!(restored.checksums(), expected_t9);

            let runner2 = MatchRunner::from_match_save(
                &gen2,
                &flat_entry,
                std::sync::Arc::clone(&reg),
                make_sink(&gen2),
                &BTreeMap::new(),
                RenderQuality::High,
            )
            .unwrap_or_else(|err| {
                panic!("{tag}/{consumer}: MatchRunner::from_match_save on gen2 failed: {err}")
            });
            assert_eq!(runner2.world.checksums(), expected_t9);

            // Strict integrity check: corrupting the interior checkpoint at tick 1 MUST fail!
            if save_at_tick == 1 {
                let mut tampered = gen2.clone();
                let cp1 = tampered
                    .replay
                    .checkpoints
                    .iter_mut()
                    .find(|cp| cp.tick == Tick(1))
                    .expect("tick-1 checkpoint must be retained and verified");
                cp1.units[0] ^= 0x01;
                assert!(
                    MatchRunner::from_match_save(
                        &tampered,
                        &flat_entry,
                        std::sync::Arc::clone(&reg),
                        make_sink(&tampered),
                        &BTreeMap::new(),
                        RenderQuality::High,
                    )
                    .is_err(),
                    "{tag}/{consumer}: tampered interior tick-1 checkpoint must be rejected"
                );
                let mut bad_sink = make_sink(&tampered);
                let bad_rep = verify_replay_with_assets_mode_and_hooks(
                    &tampered.replay,
                    Some(flat_entry.map.clone()),
                    Some(std::sync::Arc::clone(&reg)),
                    None,
                    bad_sink
                        .as_mut()
                        .map(|s| s as &mut dyn rw_sim::ModEventSink),
                )
                .expect("verify tampered replay");
                assert!(!bad_rep.passed);
                assert_eq!(bad_rep.desync.expect("desync report").tick, Tick(1));
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_r3_high1_mixed_tied_enqueues_two_generation_reload_and_verify() {
    use rw_client::{MapCatalogEntry, MatchRunner, ModBridge};
    use rw_headless::McpServer;
    use rw_net::replay::{MatchSave, ReplayCommand, verify_replay_with_assets_mode_and_hooks};
    use rw_types::{PlayerCommand, PlayerId, StampedCommand, Tick};
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    fn call_mcp(server: &mut McpServer, tool: &str, args: &Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": tool, "arguments": args }
        });
        let input = format!("{req}\n");
        let mut out = Vec::new();
        server
            .serve_stdio(Cursor::new(input.as_bytes()), &mut out)
            .expect("mcp stdio");
        let text = String::from_utf8(out).expect("utf8");
        let resp: Value = serde_json::from_str(text.trim()).expect("json response");
        assert!(resp.get("error").is_none(), "mcp error: {resp}");
        let body = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool text");
        serde_json::from_str(body).expect("tool json")
    }

    let (_app, tmp_dir) = crate::common::isolated_client_app("phase3_r3_high1");
    let mods_dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("mods");
    let mods_dir_str = mods_dir.display().to_string();
    let mod_bridge = ModBridge::load_from_dir(&mods_dir);
    let reg = mod_bridge.active_registry();

    let make_flat_entry = |save: &MatchSave| -> MapCatalogEntry {
        let flat_map = rw_net::replay::build_synthetic_flat_map(
            &save.replay.header.config.map_id,
            save.replay.header.config.biome,
            2,
        );
        MapCatalogEntry {
            id: save.replay.header.config.map_id.clone(),
            name: save.replay.header.config.map_id.clone(),
            category: rw_sim::MapCategory::Skirmish,
            biome: flat_map.biome,
            max_players: 2,
            team_layout: String::from("1v1"),
            naval_capable: false,
            source_path: None,
            content_hash: flat_map.content_hash(),
            map: flat_map,
        }
    };
    let make_sink = |save: &MatchSave| {
        mod_bridge.build_match_mod_sink_for_mode(
            save.replay.header.seed,
            &save.replay.header.config.game_mode,
        )
    };

    // Exercise all three ordering regimes:
    // - "tie": world pre-queued SetShareOptOut(true) @ (t=1,p=0,seq=0) + scheduled MCP
    //   EnqueuePending SetShareOptOut(false) @ (t=1,p=0,seq=0) -> exact tied sort key!
    // - "distinct": world @ seq 0 + scheduled MCP @ seq 1.
    // - "two_world": two tied world-queued enqueues separated by a paused disk round trip.
    for case in ["tie", "distinct", "two_world"] {
        let mcp_orig_path = tmp_dir.path().join(format!("{case}_mcp_orig.rws"));
        let paused_input_path = tmp_dir.path().join(format!("{case}_input.rws"));
        let gen2_mcp_path = tmp_dir.path().join(format!("{case}_gen2_mcp.rws"));
        let gen2_desktop_path = tmp_dir.path().join(format!("{case}_gen2_desktop.rws"));
        let gen2_unint_path = tmp_dir
            .path()
            .join(format!("{case}_gen2_uninterrupted.rws"));

        let mut mcp = McpServer::new();
        let created = call_mcp(
            &mut mcp,
            "create_match",
            &json!({
                "seed": 4242,
                "map_id": "phase3_r3_tied_enqueue",
                "test_flat_map": true,
                "game_mode": "sandbox",
                "fog_mode": "los",
                "mods_dir": mods_dir_str,
                "team_count": 2,
                "human_teams": [0, 1],
                "enable_ai_opponents": false,
                "spawn_starting_units": false
            }),
        );
        let mid = created["match_id"].as_str().unwrap().to_owned();
        let _ = call_mcp(
            &mut mcp,
            "issue_commands",
            &json!({
                "match_id": mid,
                "commands": [
                    { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                    { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "land_factory_t1", "x": 55.0, "y": 55.0 }
                ]
            }),
        );
        let _ = call_mcp(
            &mut mcp,
            "step_ticks",
            &json!({ "match_id": mid, "ticks": 1 }),
        );
        if case != "two_world" {
            let sched_cmd = json!({
                "EnqueuePending": {
                    "tick": 1,
                    "player": 0,
                    "sequence": u32::from(case != "tie"),
                    "command": { "SetShareOptOut": { "opt_out": false } }
                }
            });
            let res = call_mcp(
                &mut mcp,
                "issue_commands",
                &json!({ "match_id": mid, "respect_fog": false, "commands": [sched_cmd] }),
            );
            assert_eq!(res["accepted_count"], 1, "{case}: {res}");
        }
        let _ = call_mcp(
            &mut mcp,
            "save_match",
            &json!({ "match_id": mid, "path": mcp_orig_path.display().to_string() }),
        );
        let orig_save = MatchSave::load_from_path(&mcp_orig_path).expect("load orig save");
        let flat_entry = make_flat_entry(&orig_save);

        let load_runner = |save: &MatchSave| {
            MatchRunner::from_match_save(
                save,
                &flat_entry,
                std::sync::Arc::clone(&reg),
                make_sink(save),
                &BTreeMap::new(),
                RenderQuality::High,
            )
        };

        let mut desktop_unint = load_runner(&orig_save).expect("desktop load orig");
        let make_share = |opt_out: bool| StampedCommand {
            player: PlayerId(0),
            tick: Tick(1),
            sequence: 0,
            command: PlayerCommand::SetShareOptOut { opt_out },
        };
        desktop_unint
            .world
            .queue_command(make_share(true))
            .expect("queue pre-queued true");
        desktop_unint
            .save_match_save_to_path(&paused_input_path, case)
            .expect("save paused gen1");

        let paused = MatchSave::load_from_path(&paused_input_path).expect("load paused gen1");
        let mut desktop_reload = load_runner(&paused).expect("desktop reload paused gen1");
        if case == "two_world" {
            desktop_reload
                .world
                .queue_command(make_share(false))
                .expect("queue second world false on reload");
            desktop_unint
                .world
                .queue_command(make_share(false))
                .expect("queue second world false on unint");
            desktop_reload
                .save_match_save_to_path(&paused_input_path, "two_world_paused2")
                .expect("save paused gen1b");
            let paused2 = MatchSave::load_from_path(&paused_input_path).expect("load paused gen1b");
            let extra = load_runner(&paused2).expect("reload paused gen1b");
            assert_eq!(
                extra.world.queued_command_log(),
                desktop_reload.world.queued_command_log(),
                "two_world paused round trip must preserve exact queued_command_log"
            );
        }

        let remaining_ticks = 9_u64 - paused.expected_checksum.tick.0;

        // 1. MCP reload -> advance to tick 9 -> Gen-2 save.
        let mut mcp_reload = McpServer::new();
        let loaded = call_mcp(
            &mut mcp_reload,
            "load_match",
            &json!({ "path": paused_input_path.display().to_string(), "mods_dir": mods_dir_str }),
        );
        let rmid = loaded["match_id"].as_str().unwrap().to_owned();
        let step_res = call_mcp(
            &mut mcp_reload,
            "step_ticks",
            &json!({ "match_id": rmid, "ticks": remaining_ticks, "stop_on_winner": false }),
        );
        assert!(
            step_res["events"]["commands_rejected"]
                .as_array()
                .unwrap()
                .is_empty(),
            "{case}: MCP reload must reject 0 commands: {step_res}"
        );
        let _ = call_mcp(
            &mut mcp_reload,
            "save_match",
            &json!({ "match_id": rmid, "path": gen2_mcp_path.display().to_string() }),
        );

        // 2. Uninterrupted desktop & Desktop reload -> advance to tick 9 -> Gen-2 saves.
        for _ in 0..remaining_ticks {
            desktop_unint.step_single_tick(RenderQuality::High);
            desktop_reload.step_single_tick(RenderQuality::High);
        }
        assert!(
            !desktop_unint.world.is_player_share_opt_out(PlayerId(0)),
            "{case}: live uninterrupted desktop must end with opt_out=false"
        );
        assert!(
            !desktop_reload.world.is_player_share_opt_out(PlayerId(0)),
            "{case}: live reloaded desktop must end with opt_out=false"
        );
        desktop_reload
            .save_match_save_to_path(&gen2_desktop_path, "gen2_desktop")
            .expect("save gen2 desktop");
        desktop_unint
            .save_match_save_to_path(&gen2_unint_path, "gen2_uninterrupted")
            .expect("save gen2 uninterrupted");

        let gen2_mcp = MatchSave::load_from_path(&gen2_mcp_path).expect("load gen2 mcp");
        let gen2_desktop =
            MatchSave::load_from_path(&gen2_desktop_path).expect("load gen2 desktop");
        let gen2_unint = MatchSave::load_from_path(&gen2_unint_path).expect("load gen2 unint");

        assert_eq!(gen2_desktop.replay.frames, gen2_unint.replay.frames);
        assert_eq!(gen2_desktop.replay.frames, gen2_mcp.replay.frames);
        assert_eq!(gen2_desktop.expected_checksum, gen2_unint.expected_checksum);
        assert_eq!(gen2_desktop.expected_checksum, gen2_mcp.expected_checksum);

        // Verify ALL THREE Gen-2 saves preserve exact tick-1 enqueue order `[true, false]`,
        // reload via `MatchRunner::from_match_save`, AND pass `verify_replay_with_assets_mode_and_hooks`!
        let expected_t1 = vec![
            ReplayCommand::EnqueuePending(make_share(true)),
            ReplayCommand::EnqueuePending(StampedCommand {
                player: PlayerId(0),
                tick: Tick(1),
                sequence: u32::from(case == "distinct"),
                command: PlayerCommand::SetShareOptOut { opt_out: false },
            }),
        ];
        for (label, save) in [
            ("mcp", &gen2_mcp),
            ("desktop", &gen2_desktop),
            ("uninterrupted", &gen2_unint),
        ] {
            let t1_cmds = &save
                .replay
                .frames
                .iter()
                .find(|f| f.tick == Tick(1))
                .expect("tick-1 frame")
                .commands;
            assert_eq!(
                t1_cmds, &expected_t1,
                "{case}/{label}: tick-1 enqueue order must preserve world insertion order"
            );

            let reloaded = load_runner(save).unwrap_or_else(|err| {
                panic!("{case}/{label}: gen2 MatchRunner::from_match_save failed: {err}")
            });
            assert_eq!(
                reloaded.world.checksums(),
                save.expected_checksum,
                "{case}/{label}: gen2 reloaded tick-9 checksum mismatch"
            );
            assert_eq!(
                reloaded.world.checksums().economy,
                gen2_unint.expected_checksum.economy,
                "{case}/{label}: gen2 economy checksum mismatch"
            );
            assert!(!reloaded.world.is_player_share_opt_out(PlayerId(0)));

            let mut verify_sink = make_sink(save);
            let report = verify_replay_with_assets_mode_and_hooks(
                &save.replay,
                Some(flat_entry.map.clone()),
                Some(std::sync::Arc::clone(&reg)),
                None,
                verify_sink
                    .as_mut()
                    .map(|s| s as &mut dyn rw_sim::ModEventSink),
            )
            .expect("verify gen2 replay");
            assert!(
                report.passed,
                "{case}/{label}: gen2 verify_replay failed: {report:?}"
            );
            assert_eq!(report.final_checksum, save.expected_checksum);
            assert_eq!(
                report.final_checksum.economy,
                gen2_unint.expected_checksum.economy
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_r3_medium2_projected_clone_handles_and_slot_reuse_tie_breaker_parity() {
    use rw_client::{MapCatalogEntry, MatchRunner, ModBridge};
    use rw_headless::McpServer;
    use rw_net::replay::{FogAdmissionState, MatchSave, ReplayCommand};
    use rw_types::{PlayerCommand, PlayerId, Tick};
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    fn call_mcp(server: &mut McpServer, tool: &str, args: &Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": tool, "arguments": args }
        });
        let input = format!("{req}\n");
        let mut out = Vec::new();
        server
            .serve_stdio(Cursor::new(input.as_bytes()), &mut out)
            .expect("mcp stdio");
        let text = String::from_utf8(out).expect("utf8");
        let resp: Value = serde_json::from_str(text.trim()).expect("json response");
        assert!(resp.get("error").is_none(), "mcp error: {resp}");
        let body = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool text");
        serde_json::from_str(body).expect("tool json")
    }

    let (_app, tmp_dir) = crate::common::isolated_client_app("phase3_r3_medium2");
    let mods_dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("mods");
    let mods_dir_str = mods_dir.display().to_string();
    let mod_bridge = ModBridge::load_from_dir(&mods_dir);
    let reg = mod_bridge.active_registry();

    let make_flat_entry = |save: &MatchSave| -> MapCatalogEntry {
        let flat_map = rw_net::replay::build_synthetic_flat_map(
            &save.replay.header.config.map_id,
            save.replay.header.config.biome,
            2,
        );
        MapCatalogEntry {
            id: save.replay.header.config.map_id.clone(),
            name: save.replay.header.config.map_id.clone(),
            category: rw_sim::MapCategory::Skirmish,
            biome: flat_map.biome,
            max_players: 2,
            team_layout: String::from("1v1"),
            naval_capable: false,
            source_path: None,
            content_hash: flat_map.content_hash(),
            map: flat_map,
        }
    };
    let make_sink = |save: &MatchSave| {
        mod_bridge.build_match_mod_sink_for_mode(
            save.replay.header.seed,
            &save.replay.header.config.game_mode,
        )
    };
    let tick5_has_surrender = |save: &MatchSave| -> bool {
        save.replay
            .frames
            .iter()
            .filter(|f| f.tick == Tick(5))
            .flat_map(|f| &f.commands)
            .any(|c| {
                matches!(
                    c,
                    ReplayCommand::Stamped(sc)
                        if sc.player == PlayerId(1) && matches!(sc.command, PlayerCommand::Surrender)
                )
            })
    };

    // Cover all 3 Round 3 edge cases + area-transfer & clone-survives controls:
    // 1. handle_transfer: clone P1 tank, transfer (1,1) to P0, transfer clone (2,1) to P0 -> rejected!
    // 2. handle_destroy: clone P1 tank, transfer (1,1) to P0, destroy clone (2,1) -> rejected!
    // 3. slot_order: delete P0 at (10,10), spawn P0 on top of P1 at (55,55) (reuses slot 0!),
    //    clone once at (55,55), delete radius 0.5 at (55,55) -> only P0 clone survives -> rejected!
    // 4. area_transfer: clone P1 tank, area transfer radius 6 at (55,55) to P0 -> rejected!
    // 5. clone_survives: clone P1 tank, transfer ONLY original (1,1) to P0 -> accepted!
    for (case, expect_surrender, expect_zero_p1_without_surrender) in [
        ("handle_transfer", false, true),
        ("handle_destroy", false, true),
        ("slot_order", false, true),
        ("area_transfer", false, true),
        ("clone_survives", true, false),
    ] {
        let input_path = tmp_dir.path().join(format!("{case}_input.rws"));
        let mcp_out_path = tmp_dir.path().join(format!("{case}_mcp.rws"));
        let desktop_out_path = tmp_dir.path().join(format!("{case}_desktop.rws"));

        let mut mcp = McpServer::new();
        let created = call_mcp(
            &mut mcp,
            "create_match",
            &json!({
                "seed": 4242,
                "map_id": "phase3_r3_projected_handles",
                "test_flat_map": true,
                "game_mode": "sandbox",
                "fog_mode": "los",
                "mods_dir": mods_dir_str,
                "team_count": 2,
                "human_teams": [0, 1],
                "enable_ai_opponents": false,
                "spawn_starting_units": false
            }),
        );
        let mid = created["match_id"].as_str().unwrap().to_owned();
        let _ = call_mcp(
            &mut mcp,
            "issue_commands",
            &json!({
                "match_id": mid,
                "commands": [
                    { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                    { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 55.0, "y": 55.0 }
                ]
            }),
        );
        let _ = call_mcp(
            &mut mcp,
            "step_ticks",
            &json!({ "match_id": mid, "ticks": 1 }),
        );
        let st = call_mcp(&mut mcp, "inspect_state", &json!({ "match_id": mid }));
        let t1 = st["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["team"].as_u64() == Some(1))
            .unwrap()["id"]
            .clone();

        let clone =
            json!({ "type": "sandbox_clone_at", "tick": 5, "x": 55.0, "y": 55.0, "count": 1 });
        let transfer = json!({ "type": "sandbox_set_team", "tick": 5, "unit": t1, "new_team": 0 });
        let take_clone = json!({ "type": "sandbox_set_team", "tick": 5, "unit": { "index": 2, "generation": 1 }, "new_team": 0 });
        let kill_clone = json!({ "type": "sandbox_destroy_unit", "tick": 5, "unit": { "index": 2, "generation": 1 } });
        let del0 =
            json!({ "type": "sandbox_delete_at", "tick": 5, "x": 10.0, "y": 10.0, "radius": 2.0 });
        let overlap = json!({ "type": "sandbox_spawn_unit", "tick": 5, "team": 0, "unit_type": "tank", "x": 55.0, "y": 55.0 });
        let small_del =
            json!({ "type": "sandbox_delete_at", "tick": 5, "x": 55.0, "y": 55.0, "radius": 0.5 });
        let area = json!({ "type": "sandbox_set_unit_team_at", "tick": 5, "x": 55.0, "y": 55.0, "radius": 6.0, "new_team": 0 });
        let surrender = json!({ "type": "surrender", "tick": 5, "player": 1 });

        let mut cmds: Vec<(bool, Value)> = match case {
            "handle_transfer" => vec![(false, clone), (false, transfer), (false, take_clone)],
            "handle_destroy" => vec![(false, clone), (false, transfer), (false, kill_clone)],
            "slot_order" => vec![
                (false, del0),
                (false, overlap),
                (false, clone),
                (false, small_del),
            ],
            "area_transfer" => vec![(false, clone), (false, area)],
            "clone_survives" => vec![(false, clone), (false, transfer)],
            _ => unreachable!(),
        };
        cmds.push((true, surrender));

        for (respect_fog, cmd) in cmds {
            let res = call_mcp(
                &mut mcp,
                "issue_commands",
                &json!({ "match_id": mid, "respect_fog": respect_fog, "commands": [cmd] }),
            );
            assert_eq!(res["accepted_count"], 1, "{case}: {res}");
        }
        let _ = call_mcp(
            &mut mcp,
            "save_match",
            &json!({ "match_id": mid, "path": input_path.display().to_string() }),
        );
        let paused = MatchSave::load_from_path(&input_path).expect("load paused input");
        let flat_entry = make_flat_entry(&paused);
        let load_runner = |save: &MatchSave| {
            MatchRunner::from_match_save(
                save,
                &flat_entry,
                std::sync::Arc::clone(&reg),
                make_sink(save),
                &BTreeMap::new(),
                RenderQuality::High,
            )
        };

        // Build no-surrender control and verify direct simulation + projection agreement!
        let mut ctrl_save = paused.clone();
        ctrl_save.pending_commands[0].1.pop();
        ctrl_save.pending_respect_fog[0].1.pop();
        let mut control = load_runner(&ctrl_save).expect("load control");
        while control.world.tick() < Tick(5) {
            control.step_single_tick(RenderQuality::High);
        }
        let mut proj = FogAdmissionState::new();
        for cmd in &ctrl_save.pending_commands[0].1 {
            proj.record_admitted_command(&control.world, cmd);
        }
        assert_eq!(
            proj.player_can_surrender(&control.world, PlayerId(1)),
            expect_surrender,
            "{case}: FogAdmissionState surrender eligibility mismatch"
        );
        let mut raw = load_runner(&ctrl_save).expect("load raw witness");
        while raw.world.tick() < Tick(5) {
            raw.step_single_tick(RenderQuality::High);
        }
        let raw_sim_cmds: Vec<_> = ctrl_save.pending_commands[0]
            .1
            .iter()
            .map(ReplayCommand::to_sim_command)
            .collect();
        let _ = raw.world.step(&raw_sim_cmds);
        let raw_p1_units = raw
            .world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.owner == PlayerId(1))
            .count();
        assert_eq!(
            raw_p1_units == 0,
            expect_zero_p1_without_surrender,
            "{case}: direct simulation P1 unit count mismatch (actual={raw_p1_units})"
        );
        while control.world.tick() < Tick(9) {
            control.step_single_tick(RenderQuality::High);
        }
        let control_t9 = control
            .capture_match_save("control")
            .expect("capture control save");

        // Run BOTH MCP reload and Desktop reload through ticks 1..9!
        let remaining_ticks = 9_u64 - paused.expected_checksum.tick.0;
        let mut mcp_reload = McpServer::new();
        let loaded = call_mcp(
            &mut mcp_reload,
            "load_match",
            &json!({ "path": input_path.display().to_string(), "mods_dir": mods_dir_str }),
        );
        let rmid = loaded["match_id"].as_str().unwrap().to_owned();
        let step_res = call_mcp(
            &mut mcp_reload,
            "step_ticks",
            &json!({ "match_id": rmid, "ticks": remaining_ticks, "stop_on_winner": false }),
        );
        let rej = step_res["events"]["commands_rejected"].as_array().unwrap();
        if expect_surrender {
            assert!(
                rej.is_empty(),
                "{case}: MCP must accept surrender: {step_res}"
            );
        } else {
            assert_eq!(
                rej.len(),
                1,
                "{case}: MCP must reject surrender: {step_res}"
            );
            assert_eq!(rej[0]["code"], "ineligible_surrender");
        }
        let _ = call_mcp(
            &mut mcp_reload,
            "save_match",
            &json!({ "match_id": rmid, "path": mcp_out_path.display().to_string() }),
        );

        let mut desktop = load_runner(&paused).expect("desktop load paused");
        for _ in 0..remaining_ticks {
            desktop.step_single_tick(RenderQuality::High);
        }
        assert_eq!(
            desktop.world.has_surrendered(PlayerId(1)),
            expect_surrender,
            "{case}: desktop P1 surrendered mismatch"
        );
        desktop
            .save_match_save_to_path(&desktop_out_path, case)
            .expect("save desktop out");

        let mcp_save = MatchSave::load_from_path(&mcp_out_path).expect("load mcp out");
        let desktop_save = MatchSave::load_from_path(&desktop_out_path).expect("load desktop out");

        assert_eq!(desktop_save.replay.frames, mcp_save.replay.frames);
        assert_eq!(desktop_save.expected_checksum, mcp_save.expected_checksum);
        assert_eq!(tick5_has_surrender(&desktop_save), expect_surrender);
        assert_eq!(tick5_has_surrender(&mcp_save), expect_surrender);
        if expect_surrender {
            assert_ne!(
                desktop_save.expected_checksum, control_t9.expected_checksum,
                "{case}: accepted surrender must diverge from no-surrender control!"
            );
        } else {
            assert_eq!(
                desktop_save.expected_checksum, control_t9.expected_checksum,
                "{case}: rejected surrender must match no-surrender control tick-9 checksum!"
            );
        }

        // Gen-2 reload check on BOTH MCP and desktop outputs!
        for (label, save) in [("mcp", &mcp_save), ("desktop", &desktop_save)] {
            let reloaded = load_runner(save)
                .unwrap_or_else(|err| panic!("{case}/{label}: gen2 reload failed: {err}"));
            assert_eq!(reloaded.world.checksums(), save.expected_checksum);
            assert_eq!(
                reloaded.world.has_surrendered(PlayerId(1)),
                expect_surrender
            );
        }
    }
}
