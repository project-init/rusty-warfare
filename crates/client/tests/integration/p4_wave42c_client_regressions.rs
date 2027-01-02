//! Pass 4 Wave 4.2C desktop client regression tests covering `P4CU-001` through `P4CU-008`
//! and `P4CU-011`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::common;

use rw_client::adapters::{ModBridge, SmartPathBridge, build_tactical_arena, parse_bundled_hills};
use rw_client::app::should_capture_cursor;
use rw_client::audio::{SfxCue, SynthAudioEngine};
use rw_client::hud::{draw_in_game_hud, outcome_row_color32};
use rw_client::match_runner::{MatchOutcome, MatchRunner, WarLogKind};
use rw_client::offscreen::convert_packed_pixels_to_rgba8;
use rw_client::snapshot_bridge::{ClientOverlayData, build_render_snapshot};
use rw_client::state::{ClientScreen, GameModeKind, SlotKind};
use rw_client::theme::team_color32;
use rw_render::RenderQuality;
use rw_sim::commands::SimCommand;
use rw_sim::fog::FogState;
use rw_types::{
    BiomeKind, FogMode, MatchConfig, P2pMode, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    TeamId, TilePos, Vec2Fx,
};

fn core_mods_and_reg() -> (ModBridge, Arc<rw_types::BakedRegistry>) {
    let mods = ModBridge::load_from_dir(common::workspace_root().join("mods"));
    let reg = mods.active_registry();
    (mods, reg)
}

fn shape_contains_text(shape: &egui::epaint::Shape, needle: &str) -> bool {
    match shape {
        egui::epaint::Shape::Text(text_shape) => text_shape.galley.text().contains(needle),
        egui::epaint::Shape::Vec(children) => {
            children.iter().any(|s| shape_contains_text(s, needle))
        }
        _ => false,
    }
}

/// `P4CU-001`: Cursor capture MUST release immediately on unpaused external lifecycle modals
/// (`external_modal_blocking`) and un-dismissed post-match outcome overlays, then resume once
/// dismissed.
#[test]
fn p4cu_001_cursor_capture_releases_on_external_modals_and_outcome_overlay() {
    let (mut app, _tmp) = common::isolated_client_app("p4cu001_cursor_capture");
    app.launch_skirmish(false);
    assert_eq!(app.screen, ClientScreen::InGame);

    app.settings.capture_cursor = true;
    app.runner.paused = false;
    app.runner.input.show_pause_menu = false;
    app.runner.input.show_keybinds_overlay = false;
    app.runner.input.show_in_game_settings = false;
    app.runner.input.show_help_modal = false;
    app.runner.input.chat_open = false;
    app.runner.input.external_modal_blocking = false;
    app.runner.match_outcome = None;
    app.runner.outcome_dismissed = false;

    assert!(
        should_capture_cursor(&app, true),
        "active focused unpaused InGame without modals must capture cursor"
    );
    assert!(
        !should_capture_cursor(&app, false),
        "unfocused window must release cursor capture"
    );

    // Unpaused external lifecycle modals (Save/Load/Leave) must release cursor immediately.
    app.runner.input.external_modal_blocking = true;
    assert!(
        !should_capture_cursor(&app, true),
        "external_modal_blocking must release cursor capture even while unpaused"
    );
    app.runner.input.external_modal_blocking = false;
    assert!(should_capture_cursor(&app, true));

    // Un-dismissed post-match outcome overlay must release cursor even while runner is unpaused.
    app.runner.force_match_outcome(MatchOutcome::Victory {
        winner_team: TeamId(0),
    });
    assert!(!app.runner.outcome_dismissed);
    assert!(
        !should_capture_cursor(&app, true),
        "visible post-match outcome overlay must release cursor capture"
    );

    // Dismissing outcome (Continue Watching) restores cursor capture when unpaused.
    app.runner.outcome_dismissed = true;
    assert!(
        should_capture_cursor(&app, true),
        "dismissed post-match outcome overlay must allow cursor capture again"
    );
}

/// `P4CU-002`: Under isolated per-player fog (`!world.shares_fog_with_allies()`), an ally's
/// fogged `production_completed` MUST NOT leak War Log entries, `Ctrl+Space` tactical event
/// jumps, or `SfxCue::BuildConfirm` audio to the viewer, while the viewer's own production DOES.
#[test]
#[allow(clippy::too_many_lines)]
fn p4cu_002_isolated_player_fog_gates_ally_production_completed() {
    let (_mods, reg) = core_mods_and_reg();
    let mut map_entry = build_tactical_arena(
        "p4cu002_iso_prod",
        "P4CU-002 Isolated Production",
        BiomeKind::NeonRidge,
        80,
        80,
        4,
    );
    map_entry.map.scenario = Some(rw_sim::map::MapScenario {
        map_type: Some(String::from("mission")),
        share_fog_with_allies: false,
        ..Default::default()
    });
    let mut cfg = MatchConfig::default_skirmish(4202, &map_entry.id);
    cfg.set_fog_mode(FogMode::Los);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("ViewerP0"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AllyP1"),
            control: PlayerControl::Human,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("EnemyP2"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    let mut runner = MatchRunner::start_match(
        &map_entry,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    assert!(
        !runner.world.shares_fog_with_allies(),
        "mission map with share_fog_with_allies=false must isolate per-player fog"
    );

    // Capture initial spawn unit IDs BEFORE spawning replacement units so neither team ever
    // drops to 0 units (which would end the match and reveal fog).
    let destroy_cmds: Vec<_> = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .map(|u| SimCommand::SandboxDestroyUnit { unit: u.id })
        .collect();

    let factory_ty = common::require_unit_type(&reg, &["land_factory_t1", "land_factory"]);
    let tank_ty = common::require_unit_type(&reg, &["tank"]);
    let cc_ty = common::require_unit_type(&reg, &["command_center"]);

    let p0_factory = runner
        .world
        .spawn_unit_for_player(PlayerId(0), factory_ty, Vec2Fx::from_ints(10, 10))
        .expect("spawn P0 factory");
    let p1_factory = runner
        .world
        .spawn_unit_for_player(PlayerId(1), factory_ty, Vec2Fx::from_ints(68, 68))
        .expect("spawn fogged ally P1 factory");
    let _p2_cc = runner
        .world
        .spawn_unit_for_player(PlayerId(2), cc_ty, Vec2Fx::from_ints(68, 10))
        .expect("spawn enemy CC");
    let _ = runner.world.step(&destroy_cmds);
    runner.world.add_player_credits(PlayerId(0), 20_000);
    runner.world.add_player_credits(PlayerId(1), 20_000);

    let mut path_bridge = SmartPathBridge::new(false, false);
    let mut audio = SynthAudioEngine::default();
    runner.paused = false;

    // Step once to establish clean per-player fog grids, then clear initial war log / event pos / audio.
    runner.advance_with_net(
        rw_client::SIM_STEP_SECS,
        RenderQuality::High,
        &mut path_bridge,
        &mut audio,
        None,
    );
    assert_ne!(
        runner
            .world
            .player_fog_tile_state(PlayerId(0), TilePos::new(68, 68)),
        FogState::Visible,
        "ally factory at (68, 68) must be outside Player 0's isolated vision"
    );
    runner.war_log.clear();
    runner.input.last_event_world_pos = None;
    runner.notification_jump_history.clear();
    audio.last_cue = None;
    let pre_ally_cues = audio.played_cues;

    // Queue a unit at fogged Ally P1's factory directly and verify it entered the production queue.
    let _ = runner.world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::QueueProduction {
            factory: p1_factory,
            unit_type: tank_ty,
            count: 1,
        },
    }]);
    assert!(
        !runner
            .world
            .unit(p1_factory)
            .expect("p1 factory alive")
            .production_queue
            .is_empty(),
        "ally factory must accept QueueProduction order"
    );
    let initial_p1_units = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.owner == PlayerId(1))
        .count();
    let mut ally_completed = false;
    for _ in 0..900 {
        runner.advance_with_net(
            rw_client::SIM_STEP_SECS * 1.01,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
            None,
        );
        let cur_p1_units = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.owner == PlayerId(1))
            .count();
        if cur_p1_units > initial_p1_units {
            ally_completed = true;
            break;
        }
    }
    assert!(
        ally_completed,
        "ally factory must finish producing unit (tick={}, outcome={:?}, paused={}, p1_fac={:?})",
        runner.world.tick().0,
        runner.match_outcome,
        runner.paused,
        runner.world.unit(p1_factory).map(|u| (
            u.production_queue.len(),
            u.production_progress_rem,
            u.pos
        ))
    );
    assert!(
        runner
            .war_log
            .iter()
            .all(|e| e.kind != WarLogKind::UnitCreated),
        "fogged ally production_completed must NOT emit a War Log entry under isolated fog: {:?}",
        runner.war_log
    );
    assert!(
        runner.input.last_event_world_pos.is_none(),
        "fogged ally production_completed must NOT record a tactical event jump position: {:?}",
        runner.input.last_event_world_pos
    );
    assert_eq!(
        audio.played_cues, pre_ally_cues,
        "fogged ally production_completed must NOT trigger BuildConfirm audio (last_cue={:?})",
        audio.last_cue
    );

    // Now verify Player 0's OWN factory production DOES trigger War Log, jump pos, and BuildConfirm!
    let _ = runner.world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: p0_factory,
            unit_type: tank_ty,
            count: 1,
        },
    }]);
    assert!(
        !runner
            .world
            .unit(p0_factory)
            .expect("p0 factory alive")
            .production_queue
            .is_empty(),
        "viewer factory must accept QueueProduction order"
    );
    let initial_p0_units = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.owner == PlayerId(0))
        .count();
    let mut own_completed = false;
    for _ in 0..900 {
        runner.advance_with_net(
            rw_client::SIM_STEP_SECS * 1.01,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
            None,
        );
        let cur_p0_units = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.owner == PlayerId(0))
            .count();
        if cur_p0_units > initial_p0_units {
            own_completed = true;
            break;
        }
    }
    assert!(
        own_completed,
        "viewer's own factory must finish producing unit"
    );
    assert!(
        runner
            .war_log
            .iter()
            .any(|e| e.kind == WarLogKind::UnitCreated),
        "viewer's own production_completed must emit WarLogKind::UnitCreated"
    );
    assert!(
        runner.input.last_event_world_pos.is_some(),
        "viewer's own production_completed must record tactical event jump position"
    );
    assert!(
        audio.played_cues > pre_ally_cues && audio.last_cue == Some(SfxCue::BuildConfirm),
        "viewer's own production_completed must trigger BuildConfirm audio (played={}, last={:?})",
        audio.played_cues,
        audio.last_cue
    );
}

/// `P4CU-003`: Active-match chat goes strictly through typed `NetMessage::InGameChat` — legacy
/// `LobbyChat` received while `match_active == true` is NOT delivered into in-game `chat_messages`
/// nor relayed by Host, and `draw_in_game_hud` has no `use_legacy` `input.chat_log` fallback.
#[test]
#[allow(clippy::too_many_lines)]
fn p4cu_003_lobby_chat_during_match_ignored_and_legacy_hud_chat_log_removed() {
    let (mut host, _tmp_h) = common::isolated_client_app("p4cu003_host");
    let (mut guest, _tmp_g) = common::isolated_client_app("p4cu003_guest");

    host.net.stun_enabled = false;
    guest.net.stun_enabled = false;
    host.net.set_callsign("HostP0");
    guest.net.set_callsign("GuestP1");
    let map = host.maps.entries[host.skirmish.selected_map_idx].clone();
    let mod_hash = host.mods.active_registry().content_hash;

    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host room");
    guest
        .net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("guest connect");

    let deadline = Instant::now() + Duration::from_secs(6);
    while !guest.net.is_p2p_connected() || host.net.roster.len() < 2 {
        host.net.poll_network_events();
        guest.net.poll_network_events();
        assert!(Instant::now() < deadline, "timeout waiting for lobby join");
        std::thread::sleep(Duration::from_millis(5));
    }

    host.screen = ClientScreen::MultiplayerLobby;
    guest.screen = ClientScreen::MultiplayerLobby;
    if !host
        .net
        .roster
        .iter()
        .any(|r| r.player == host.net.local_player_slot && r.ready)
    {
        let _ = host.net.toggle_local_ready();
    }
    if !guest
        .net
        .roster
        .iter()
        .any(|r| r.player == guest.net.local_player_slot && r.ready)
    {
        let _ = guest.net.toggle_local_ready();
    }
    let deadline = Instant::now() + Duration::from_secs(6);
    while !host.net.all_peers_ready() {
        host.update_simulation(0.0);
        guest.update_simulation(0.0);
        assert!(Instant::now() < deadline, "timeout waiting for peers ready");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(host.try_host_start_multiplayer_match(&map.id, 0x4203));
    let deadline = Instant::now() + Duration::from_secs(6);
    while host.screen != ClientScreen::InGame || guest.screen != ClientScreen::InGame {
        host.update_simulation(0.0);
        guest.update_simulation(0.0);
        assert!(Instant::now() < deadline, "timeout launching MP match");
        std::thread::sleep(Duration::from_millis(5));
    }

    common::advance_to_tick(&mut [&mut host, &mut guest], 6);

    // 1. Sending legacy LobbyChat while match_active == true must NOT enter in-game chat_messages!
    guest.net.send_lobby_chat("FORBIDDEN_LEGACY_LOBBY_CHAT");
    host.net.send_lobby_chat("FORBIDDEN_HOST_LOBBY_CHAT");
    for _ in 0..40 {
        host.update_simulation(0.0);
        guest.update_simulation(0.0);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        !host
            .runner
            .chat_messages
            .iter()
            .any(|m| m.text.contains("FORBIDDEN_LEGACY_LOBBY_CHAT")),
        "Host must NOT deliver LobbyChat into in-game chat_messages while match_active"
    );
    assert!(
        !guest
            .runner
            .chat_messages
            .iter()
            .any(|m| m.text.contains("FORBIDDEN_HOST_LOBBY_CHAT")),
        "Guest must NOT deliver LobbyChat into in-game chat_messages while match_active"
    );

    // 2. Typed InGameChat via queue_outgoing_chat DOES deliver across peers!
    guest
        .runner
        .queue_outgoing_chat(false, "TYPED_IN_GAME_CHAT_OK");
    let deadline = Instant::now() + Duration::from_secs(6);
    while !host
        .runner
        .chat_messages
        .iter()
        .any(|m| m.text == "TYPED_IN_GAME_CHAT_OK" && m.sender == "GuestP1")
    {
        host.update_simulation(0.0);
        guest.update_simulation(0.0);
        assert!(
            Instant::now() < deadline,
            "Host must receive typed InGameChat from GuestP1"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    // 3. HUD chat overlay must NOT render `input.chat_log` when `chat_messages` is empty!
    host.runner.chat_messages.clear();
    host.runner.input.chat_log.clear();
    host.runner.input.chat_open = false;
    host.runner.input.show_player_chat = true;
    host.runner
        .input
        .push_chat_message("LegacyBot", "ONLY_IN_LEGACY_CHAT_LOG");
    let ctx = egui::Context::default();
    let mut path_bridge = SmartPathBridge::new(false, false);
    let mut audio = SynthAudioEngine::default();
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1280.0, 720.0),
            )),
            ..Default::default()
        },
        |ui| {
            let _ = draw_in_game_hud(
                ui,
                &mut host.runner,
                &mut path_bridge,
                &host.mods,
                &mut audio,
                false,
                RenderQuality::High,
            );
        },
    );
    out.textures_delta.clear();
    let rendered_legacy = out
        .shapes
        .iter()
        .any(|cs| shape_contains_text(&cs.shape, "ONLY_IN_LEGACY_CHAT_LOG"));
    assert!(
        !rendered_legacy,
        "HUD must not fall back to rendering legacy runner.input.chat_log when chat_messages is empty"
    );

    guest.net.disconnect_p2p();
    host.net.disconnect_p2p();
}

/// `P4CU-004`: Desktop `snapshot_bridge` must NOT leak live felled tree updates on tiles that
/// are currently `FogState::Explored` (shroud, not `Visible`), while remembering felled trees
/// that were genuinely observed while `Visible`.
#[test]
#[allow(clippy::too_many_lines)]
fn p4cu_004_felled_tree_shroud_parity_in_desktop_snapshot_bridge() {
    let (_mods, reg) = core_mods_and_reg();
    let map = build_tactical_arena(
        "p4cu004_tree_shroud",
        "P4CU-004 Tree Shroud",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(4204, &map.id);
    cfg.set_fog_mode(FogMode::Los);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );

    // Capture initial spawn IDs BEFORE replacing units so neither team ever drops to 0 units.
    let destroy_cmds: Vec<_> = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .map(|u| SimCommand::SandboxDestroyUnit { unit: u.id })
        .collect();

    let tree_pos = Vec2Fx::from_ints(32, 32);
    let tree_id = runner.world.spawn_destructible_tree(tree_pos, 0, None);
    let tree_idx = tree_id as usize;

    let scout_ty = common::require_unit_type(&reg, &["scout", "tank"]);
    let cc_ty = common::require_unit_type(&reg, &["command_center"]);
    let _home_cc = runner
        .world
        .spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(6, 6))
        .expect("spawn P0 CC");
    let _enemy_cc = runner
        .world
        .spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(58, 58))
        .expect("spawn P1 CC");
    let scout = runner
        .world
        .spawn_unit(TeamId(0), scout_ty, tree_pos)
        .expect("spawn P0 scout at tree");
    let _ = runner.world.step(&destroy_cmds);

    // Step so Team 0 explores and sees (32, 32) while tree is intact.
    for _ in 0..10 {
        runner.step_single_tick(RenderQuality::High);
    }
    assert_eq!(
        runner
            .world
            .fog()
            .tile_state(TeamId(0), TilePos::new(32, 32)),
        FogState::Visible
    );

    // Remove the scout so (32, 32) drops into Explored shroud (not Visible) on the next LoS sweep.
    let _ = runner
        .world
        .step(&[SimCommand::SandboxDestroyUnit { unit: scout }]);
    for _ in 0..200 {
        runner.step_single_tick(RenderQuality::High);
        if runner
            .world
            .fog()
            .tile_state(TeamId(0), TilePos::new(32, 32))
            == FogState::Explored
        {
            break;
        }
    }
    assert_eq!(
        runner
            .world
            .fog()
            .tile_state(TeamId(0), TilePos::new(32, 32)),
        FogState::Explored,
        "tree tile must be Explored shroud after scout leaves"
    );

    // Now fell the tree while it is hidden under Explored shroud!
    let felled_now = runner
        .world
        .damage_destructible_tree(tree_idx, 500, Vec2Fx::from_ints(1, 0));
    assert!(felled_now, "tree must be felled in authoritative SimWorld");

    // 1. Direct stateless build_render_snapshot must NOT leak felled state under Explored shroud!
    let direct_snap = build_render_snapshot(
        &runner.world,
        TeamId(0),
        runner.input.camera,
        RenderQuality::High,
        0.0,
        &ClientOverlayData::default(),
    );
    let direct_tree = direct_snap
        .trees
        .iter()
        .find(|t| (t.pos[0] - 32.0).abs() < 2.0 && (t.pos[1] - 32.0).abs() < 2.0)
        .expect("explored tree must still be present under shroud");
    assert!(
        !direct_tree.felled && direct_tree.fall_angle_rad == 0.0,
        "direct snapshot_bridge must render intact tree under Explored shroud, got {direct_tree:?}"
    );

    // 2. MatchRunner snapshot must also keep the shrouded tree intact!
    runner.refresh_snapshot_now(RenderQuality::High);
    let runner_tree = runner
        .curr_snapshot
        .trees
        .iter()
        .find(|t| (t.pos[0] - 32.0).abs() < 2.0 && (t.pos[1] - 32.0).abs() < 2.0)
        .expect("explored tree must be present in runner snapshot");
    assert!(
        !runner_tree.felled && runner_tree.fall_angle_rad == 0.0,
        "MatchRunner must NOT leak newly felled tree under Explored shroud: {runner_tree:?}"
    );

    // 3. Once a friendly scout re-enters vision of (32, 32), the felled state becomes visible
    //    AND is remembered when the scout leaves again!
    let scout2 = runner
        .world
        .spawn_unit(TeamId(0), scout_ty, tree_pos)
        .expect("spawn scout2 to observe felled tree");
    for _ in 0..10 {
        runner.step_single_tick(RenderQuality::High);
    }
    let seen_tree = runner
        .curr_snapshot
        .trees
        .iter()
        .find(|t| (t.pos[0] - 32.0).abs() < 2.0 && (t.pos[1] - 32.0).abs() < 2.0)
        .expect("visible tree must be present");
    assert!(
        seen_tree.felled,
        "felled tree must appear felled once observed on a Visible tile"
    );

    let _ = runner
        .world
        .step(&[SimCommand::SandboxDestroyUnit { unit: scout2 }]);
    for _ in 0..360 {
        runner.step_single_tick(RenderQuality::High);
        if runner
            .world
            .fog()
            .tile_state(TeamId(0), TilePos::new(32, 32))
            == FogState::Explored
        {
            break;
        }
    }
    assert_eq!(
        runner
            .world
            .fog()
            .tile_state(TeamId(0), TilePos::new(32, 32)),
        FogState::Explored
    );
    let remembered_tree = runner
        .curr_snapshot
        .trees
        .iter()
        .find(|t| (t.pos[0] - 32.0).abs() < 2.0 && (t.pos[1] - 32.0).abs() < 2.0)
        .expect("re-shrouded tree must remain present");
    assert!(
        remembered_tree.felled,
        "previously observed felled tree must remain remembered as felled under Explored shroud"
    );
}

/// `P4CU-005`: Outcome screen color lookup MUST resolve by `PlayerId` so allied players sharing
/// both team and display name receive distinct slot colors instead of colliding.
#[test]
fn p4cu_005_outcome_screen_color_lookup_by_player_id() {
    let (_mods, reg) = core_mods_and_reg();
    let map = build_tactical_arena(
        "p4cu005_outcome_colors",
        "P4CU-005 Outcome Colors",
        BiomeKind::NeonRidge,
        48,
        48,
        4,
    );
    let mut cfg = MatchConfig::default_skirmish(4205, &map.id);
    cfg.set_fog_mode(FogMode::None);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Commander"),
            control: PlayerControl::Human,
            color_index: 2,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("Commander"),
            control: PlayerControl::Ai,
            color_index: 7,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("Opponent"),
            control: PlayerControl::Ai,
            color_index: 4,
        },
    ];
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    runner.force_match_outcome(MatchOutcome::Victory {
        winner_team: TeamId(0),
    });

    let rows = runner.visible_outcome_rows_with_players();
    let p0_row = rows
        .iter()
        .find(|(pid, _)| *pid == Some(PlayerId(0)))
        .expect("PlayerId(0) row must be present");
    let p1_row = rows
        .iter()
        .find(|(pid, _)| *pid == Some(PlayerId(1)))
        .expect("PlayerId(1) row must be present");
    assert_eq!(p0_row.1.team, p1_row.1.team);
    assert_eq!(p0_row.1.name, p1_row.1.name);

    let c0 = outcome_row_color32(runner.world.config(), p0_row.0, p0_row.1.team);
    let c1 = outcome_row_color32(runner.world.config(), p1_row.0, p1_row.1.team);
    assert_eq!(
        c0,
        team_color32(2),
        "PlayerId(0) must resolve color_index 2"
    );
    assert_eq!(
        c1,
        team_color32(7),
        "PlayerId(1) must resolve color_index 7"
    );
    assert_ne!(
        c0, c1,
        "allies sharing (team, name) must NOT collide on outcome screen badge color"
    );
}

/// `P4CU-006`: Rematch MUST map AI `stock_tactics` by `PlayerId` (not positional zip) AND clear
/// in-game lifecycle modals (`clear_in_game_lifecycle_modals`).
#[test]
fn p4cu_006_rematch_maps_ai_stock_tactics_by_player_id_and_clears_modals() {
    let (mut app, _tmp) = common::isolated_client_app("p4cu006_rematch_ai_modals");
    // Select a 4+ player skirmish map so 3 slots (1 Human + 2 AI) launch cleanly.
    let four_player_idx = app
        .maps
        .entries
        .iter()
        .position(|m| m.max_players >= 4 && m.map.scenario.is_none())
        .expect("at least one 4+ player skirmish map must exist");
    app.skirmish.selected_map_idx = four_player_idx;
    // Ensure a 3-slot skirmish with 2 AI slots (`PlayerId(1)` and `PlayerId(2)`).
    app.skirmish.slots.truncate(3);
    while app.skirmish.slots.len() < 3 {
        let idx = app.skirmish.slots.len();
        app.skirmish.slots.push(rw_client::SkirmishSlotConfig {
            name: format!("AI {idx}"),
            kind: SlotKind::Ai,
            team: u8::try_from(idx % 2).unwrap_or(1),
            color_index: u8::try_from(idx).unwrap_or(1),
            difficulty: rw_ai::AiDifficulty::Hard,
            starting_units: None,
        });
    }
    app.skirmish.slots[0].kind = SlotKind::Human;
    app.skirmish.slots[0].team = 0;
    app.skirmish.slots[1].kind = SlotKind::Ai;
    app.skirmish.slots[1].team = 0;
    app.skirmish.slots[2].kind = SlotKind::Ai;
    app.skirmish.slots[2].team = 1;

    app.launch_skirmish(false);
    assert_eq!(app.screen, ClientScreen::InGame);
    assert!(
        app.runner.ai_commander_players().len() >= 2,
        "expected at least 2 AI commanders in 3-slot skirmish"
    );

    // Assign distinct stock_tactics by PlayerId (first AI = true, second AI = false).
    let pid_a = app.runner.ai_commander_players()[0];
    let pid_b = app.runner.ai_commander_players()[1];
    let mut expected = BTreeMap::new();
    expected.insert(pid_a, true);
    expected.insert(pid_b, false);
    app.runner.apply_ai_stock_tactics_by_player(&expected);
    assert!(app.runner.ai_stock_tactics_by_player()[&pid_a]);
    assert!(!app.runner.ai_stock_tactics_by_player()[&pid_b]);

    // Open an in-game lifecycle modal before rematching.
    app.in_match_load_modal_open = true;
    app.runner.input.external_modal_blocking = true;

    app.launch_rematch_from_active_runner();

    assert!(
        !app.in_match_load_modal_open,
        "rematch must clear in_match_load_modal_open via clear_in_game_lifecycle_modals()"
    );
    assert!(
        !app.runner.input.external_modal_blocking,
        "rematch must clear external_modal_blocking immediately"
    );
    let after = app.runner.ai_stock_tactics_by_player();
    assert_eq!(
        after.get(&pid_a),
        Some(&true),
        "rematch must preserve stock_tactics for {pid_a:?}"
    );
    assert_eq!(
        after.get(&pid_b),
        Some(&false),
        "rematch must preserve stock_tactics for {pid_b:?}"
    );

    // Directly test out-of-order PlayerId map application.
    let mut swap_map = BTreeMap::new();
    swap_map.insert(pid_b, true);
    swap_map.insert(pid_a, false);
    app.runner.apply_ai_stock_tactics_by_player(&swap_map);
    let swapped = app.runner.ai_stock_tactics_by_player();
    assert_eq!(swapped.get(&pid_a), Some(&false));
    assert_eq!(swapped.get(&pid_b), Some(&true));
}

/// `P4CU-007`: In-game kick handling uses the single authoritative `ClientApp::update_simulation`
/// path returning the kicked player to `MultiplayerLobby` without a shadowed in-game banner.
#[test]
fn p4cu_007_kick_handling_uses_single_authoritative_lobby_return_path() {
    let (mut host, _tmp_h) = common::isolated_client_app("p4cu007_host");
    let (mut guest, _tmp_g) = common::isolated_client_app("p4cu007_guest");

    host.net.stun_enabled = false;
    guest.net.stun_enabled = false;
    let map = host.maps.entries[host.skirmish.selected_map_idx].clone();
    let mod_hash = host.mods.active_registry().content_hash;

    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host room");
    guest
        .net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("guest connect");

    let deadline = Instant::now() + Duration::from_secs(6);
    while !guest.net.is_p2p_connected() || host.net.roster.len() < 2 {
        host.net.poll_network_events();
        guest.net.poll_network_events();
        assert!(Instant::now() < deadline, "timeout waiting for lobby join");
        std::thread::sleep(Duration::from_millis(5));
    }

    host.screen = ClientScreen::MultiplayerLobby;
    guest.screen = ClientScreen::MultiplayerLobby;
    if !host
        .net
        .roster
        .iter()
        .any(|r| r.player == host.net.local_player_slot && r.ready)
    {
        let _ = host.net.toggle_local_ready();
    }
    if !guest
        .net
        .roster
        .iter()
        .any(|r| r.player == guest.net.local_player_slot && r.ready)
    {
        let _ = guest.net.toggle_local_ready();
    }
    let deadline = Instant::now() + Duration::from_secs(6);
    while !host.net.all_peers_ready() {
        host.update_simulation(0.0);
        guest.update_simulation(0.0);
        assert!(Instant::now() < deadline, "timeout waiting for peers ready");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(host.try_host_start_multiplayer_match(&map.id, 0x4207));
    let deadline = Instant::now() + Duration::from_secs(6);
    while host.screen != ClientScreen::InGame || guest.screen != ClientScreen::InGame {
        host.update_simulation(0.0);
        guest.update_simulation(0.0);
        assert!(Instant::now() < deadline, "timeout launching MP match");
        std::thread::sleep(Duration::from_millis(5));
    }

    let guest_pid = guest.net.local_player_slot;
    host.net.kick_player(guest_pid, "Rule violation");
    let deadline = Instant::now() + Duration::from_secs(6);
    while guest.screen != ClientScreen::MultiplayerLobby {
        host.update_simulation(0.0);
        guest.update_simulation(0.0);
        assert!(
            Instant::now() < deadline,
            "kicked guest must return cleanly to MultiplayerLobby"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        guest.net.status_message.contains("Rule violation"),
        "kicked guest lobby status must report kick reason: {}",
        guest.net.status_message
    );
    assert!(
        guest.runner.mp_disconnect_banner.is_none(),
        "no shadowed in-game mp_disconnect_banner should be left behind"
    );

    guest.net.disconnect_p2p();
    host.net.disconnect_p2p();
}

/// `P4CU-008`: `Rgba16Float` screenshot readback applies IEC 61966-2-1 linear-to-sRGB transfer
/// on RGB channels while keeping the alpha channel linear.
#[test]
fn p4cu_008_rgba16float_screenshot_readback_applies_srgb_transfer_preserving_linear_alpha() {
    // IEEE-754 binary16 encodings:
    // 0x3C00 = 1.0, 0x3800 = 0.5, 0x3400 = 0.25, 0x0000 = 0.0,
    // 0x1820 ≈ 0.002_014 (inside linear toe <= 0.0031308 -> 12.92 * 0.002014 * 255 ≈ 6.6 -> 7)
    // 0x3E00 = 1.5 (clamped to 255), 0xBC00 = -1.0 (0), 0x7E00 = NaN (0)
    let mut raw = Vec::new();
    for bits in [
        // Pixel 0: R=0.5 (sRGB 188), G=0.25 (sRGB 137), B=0.002014 (sRGB 7), A=0.5 (linear 128!)
        0x3800_u16, 0x3400, 0x1820, 0x3800,
        // Pixel 1: R=1.5 (255), G=-1.0 (0), B=NaN (0), A=1.0 (255)
        0x3E00, 0xBC00, 0x7E00, 0x3C00,
    ] {
        raw.extend_from_slice(&bits.to_le_bytes());
    }
    let rgba = convert_packed_pixels_to_rgba8(raw, wgpu::TextureFormat::Rgba16Float)
        .expect("Rgba16Float conversion succeeds");
    assert_eq!(
        rgba,
        vec![188, 137, 7, 128, 255, 0, 0, 255],
        "Rgba16Float readback must apply sRGB transfer to RGB and keep alpha linear"
    );
}

/// `P4CU-011`: Embedded `dual_ridge.tmx` parses cleanly with `Ok(...)` (and `bundled_hills`
/// requires zero production `.expect()` calls).
#[test]
fn p4cu_011_bundled_hills_parses_cleanly_without_panic() {
    let loaded = parse_bundled_hills().expect("embedded dual_ridge.tmx must parse with Ok");
    assert!(loaded.map.width > 0 && loaded.map.height > 0);
    assert!(
        loaded.map.spawns.len() >= 2,
        "embedded dual_ridge.tmx must contain at least 2 spawn points"
    );
}
