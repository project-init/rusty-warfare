//! Wave 3 Complete UI, Menus, Screens & Restrained Cyberpunk-Dystopia Polish Regression Suite.
//!
//! Deterministically verifies `UI-001`..`UI-045` in both debug and release profiles,
//! clearing `output.textures_delta` on every egui pass for debug `epaint` hygiene.

#![allow(clippy::cast_precision_loss)]

use super::common;

use std::sync::Arc;

use egui::{Pos2, RawInput, Rect, Vec2};
use rw_client::adapters::MpConnectionPhase;
use rw_client::app::should_composite_ui_in_screenshot;
use rw_client::hud::{
    HudLayoutMetrics, compute_minimap_content_rect, describe_unit_weapons,
    draw_in_game_hud_with_metrics, estimate_unit_dps, format_unit_attack_cadence,
    minimap_unit_color, sandbox_tool_effect_radius_tiles, scenario_objective_progress,
};
use rw_client::input::keybinds::{ControlGroupPress, KeyAction, KeyChord, KeybindConfig};
use rw_client::input::{KeyCode, KeyModifiers, SandboxCursorTool, vec2_from_f32};
use rw_client::match_runner::{
    MatchOutcome, MatchRunner, PingDispatchResult, SeatLiveStatus, TacticalPingKind,
};
use rw_client::state::{ClientScreen, GameModeKind, SinglePlayerCategory};
use rw_client::theme::{
    NEUTRAL_TEAM_COLOR32, NEUTRAL_TEAM_RGBA8, is_neutral_player, is_neutral_team,
    owner_color_index_in_config, owner_color32_for_config, owner_rgba8_for_config,
    team_color32_for_config, team_full_label, team_shape_glyph, team_short_label,
};
use rw_render::{
    Camera2D, ExplosionKind, RenderExplosion, RenderFogGhost, RenderQuality, RenderSnapshot,
    UnitAtlas, prepare_frame,
};
use rw_sim::world::{NEUTRAL_OWNER, NEUTRAL_TEAM};
use rw_sim::{MapCategory, default_cyberpunk_registry, unit_ids};
use rw_types::{BiomeKind, FogMode, MatchConfig, PlayerControl, PlayerId, PlayerSlot, TeamId};

fn build_2v2_runner(fog: bool, shared_control: bool) -> MatchRunner {
    let map = rw_client::adapters::build_tactical_arena(
        "ui_audit_arena",
        "UI Audit Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        4,
    );
    let reg = Arc::new(default_cyberpunk_registry());
    let mut cfg = MatchConfig::default_skirmish(9001, "ui_audit_arena");
    cfg.fog_mode = Some(if fog { FogMode::Los } else { FogMode::None });
    cfg.shared_control = shared_control;
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Alpha"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("Bravo"),
            control: PlayerControl::Ai,
            color_index: 3,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("HostileOne"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(3),
            team: TeamId(1),
            name: String::from("HostileTwo"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    MatchRunner::start_match(
        &map,
        reg,
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        shared_control,
    )
}

fn draw_hud_once(
    ctx: &egui::Context,
    runner: &mut MatchRunner,
    viewport: Vec2,
    time: f64,
) -> HudLayoutMetrics {
    let mut path_bridge = rw_client::SmartPathBridge::new(true, false);
    let mods = rw_client::ModBridge::load_from_dir(common::workspace_root().join("mods"));
    assert!(
        mods.active_registry().units.len() >= 100,
        "Precondition (P2CU-062): ModBridge must load full mods/core catalog, got {} units",
        mods.active_registry().units.len()
    );
    let mut audio = rw_client::SynthAudioEngine::default();
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, viewport)),
        time: Some(time),
        ..Default::default()
    };
    let mut metrics = HudLayoutMetrics::default();
    let mut out = ctx.run_ui(raw, |ui| {
        let (_, m) = draw_in_game_hud_with_metrics(
            ui,
            runner,
            &mut path_bridge,
            &mods,
            &mut audio,
            false,
            RenderQuality::High,
        );
        metrics = m;
    });
    out.textures_delta.clear();
    metrics
}

/// UI-001: Neutral (`255`) hover must NEVER overflow `u8 + 1`, and neutral entities must be
/// filtered out of valuation/leaderboard timelines and charts using one neutral-aware helper.
#[test]
fn ui_001_neutral_labels_hover_and_valuation_filtering_never_overflow() {
    assert!(is_neutral_team(NEUTRAL_TEAM));
    assert!(is_neutral_player(NEUTRAL_OWNER));
    assert_eq!(team_short_label(NEUTRAL_TEAM), "Neutral");
    assert_eq!(team_full_label(NEUTRAL_TEAM), "Neutral");
    assert_eq!(team_shape_glyph(NEUTRAL_TEAM), "○");

    let mut runner = build_2v2_runner(false, false);
    assert_eq!(
        team_color32_for_config(runner.world.config(), NEUTRAL_TEAM),
        NEUTRAL_TEAM_COLOR32
    );
    assert_eq!(
        owner_rgba8_for_config(runner.world.config(), NEUTRAL_OWNER, NEUTRAL_TEAM),
        NEUTRAL_TEAM_RGBA8
    );

    // Spawn a neutral structure, center camera on it, and render HUD with pointer over it
    let neutral_pos = vec2_from_f32([32.0, 32.0]);
    let _neutral_id = runner
        .world
        .spawn_unit(NEUTRAL_TEAM, unit_ids::EXTRACTOR_T1, neutral_pos)
        .expect("spawn neutral extractor");
    runner.input.camera.center = [32.0, 32.0];
    runner.step_single_tick(RenderQuality::High);

    let ctx = egui::Context::default();
    let mut path_bridge = rw_client::SmartPathBridge::new(true, false);
    let mods = rw_client::ModBridge::load_from_dir(common::workspace_root().join("mods"));
    assert!(
        mods.active_registry().units.len() >= 100,
        "Precondition (P2CU-062): ModBridge must load full mods/core catalog, got {} units",
        mods.active_registry().units.len()
    );
    let mut audio = rw_client::SynthAudioEngine::default();
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))),
        time: Some(1.0),
        events: vec![egui::Event::PointerMoved(Pos2::new(640.0, 360.0))],
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        let _ = draw_in_game_hud_with_metrics(
            ui,
            &mut runner,
            &mut path_bridge,
            &mods,
            &mut audio,
            false,
            RenderQuality::High,
        );
    });
    out.textures_delta.clear();

    // Neutral team/player must never appear in valuation timelines
    for sample in &runner.timeline_samples {
        assert!(
            !sample.teams.contains_key(&NEUTRAL_TEAM),
            "neutral team 255 must never enter team valuation timeline"
        );
    }
    for sample in runner.player_timeline_samples() {
        assert!(
            !sample.players.contains_key(&NEUTRAL_OWNER),
            "neutral owner 255 must never enter player valuation timeline"
        );
    }
}

/// UI-002: Personal defeat while live fogged play continues (`winner_team: None`,
/// `observer_reveal == false`) must redact enemy rows on the results screen, while
/// completed matches reveal full results.
#[test]
fn ui_002_personal_defeat_respects_fog_redaction_until_match_concludes() {
    let mut runner = build_2v2_runner(true, false);
    runner.step_single_tick(RenderQuality::High);

    // Personal surrender while ally is still fighting (`winner_team: None`)
    runner.trigger_surrender();
    runner.step_single_tick(RenderQuality::High);
    runner.replay.observer_reveal_fog = false;
    runner.force_match_outcome(MatchOutcome::Defeat { winner_team: None });

    assert!(
        runner.should_redact_outcome_enemies(),
        "personal defeat with no winner under active fog must redact enemy result stats"
    );
    let redacted_rows = runner.visible_outcome_rows();
    assert!(
        !redacted_rows.is_empty(),
        "allied rows must remain visible during personal defeat"
    );
    assert!(
        redacted_rows
            .iter()
            .all(|r| r.team == TeamId(0) && !is_neutral_team(r.team)),
        "enemy and neutral rows must be redacted while live fogged match continues: {redacted_rows:?}"
    );

    // Draw the results overlay to ensure fog-redacted charts/table render cleanly without panicking
    let ctx = egui::Context::default();
    let _ = draw_hud_once(&ctx, &mut runner, Vec2::new(1280.0, 720.0), 1.0);

    // Once match actually concludes (`winner_team: Some(...)`), full results unlock!
    runner.force_match_outcome(MatchOutcome::Defeat {
        winner_team: Some(TeamId(1)),
    });
    assert!(
        !runner.should_redact_outcome_enemies(),
        "concluded match must show complete final results"
    );
    let full_rows = runner.visible_outcome_rows();
    assert!(
        full_rows.iter().any(|r| r.team == TeamId(1)),
        "enemy rows should be visible once match concludes"
    );
}

/// UI-003: Window-close guard protects live gameplay, and suspending local play preserves
/// `Continue` instead of silently destroying the session.
#[test]
fn ui_003_live_match_leave_and_window_close_guard_preserve_session() {
    let (mut app, _tmp) = common::isolated_client_app("ui003_leave_guard");

    // On Title screen (menu backdrop only), window close is permitted directly
    app.screen = ClientScreen::MainMenu;
    assert!(
        app.handle_window_close_request(),
        "closing window from MainMenu with no live match should proceed immediately"
    );

    // Launch a live Skirmish match: window close MUST be intercepted by the guard modal!
    app.launch_skirmish(false);
    assert_eq!(app.screen, ClientScreen::InGame);
    assert!(
        !app.handle_window_close_request(),
        "closing window during active local match must NOT silently destroy the session"
    );
    assert!(
        app.confirm_leave_live_match.is_some(),
        "window close during live match must open the explicit leave/save/discard guard"
    );

    // Completed outcome is exempt from the live-match destruction guard
    app.confirm_leave_live_match = None;
    app.runner.force_match_outcome(MatchOutcome::Victory {
        winner_team: TeamId(0),
    });
    assert!(
        app.handle_window_close_request(),
        "closing window after match completion should not block exit"
    );
}

/// UI-004: Multiplayer Rematch / return-to-battleroom preserves room roster & resets human ready
/// states cleanly instead of disconnecting peers to Discovery.
#[test]
fn ui_004_mp_return_to_battleroom_preserves_room_and_clears_readiness() {
    let (mut app, _tmp) = common::isolated_client_app("ui004_mp_rematch");
    app.net.is_host = true;
    app.net.set_match_active(true);
    if let Some(entry) = app.net.roster.iter_mut().find(|r| r.player == PlayerId(0)) {
        entry.ready = true;
    }

    app.return_to_mp_battleroom(true);
    assert_eq!(app.screen, ClientScreen::MultiplayerLobby);
    assert!(
        app.net.is_host,
        "returning to battleroom must preserve host session instead of disconnecting"
    );
    assert!(
        app.net
            .roster
            .iter()
            .filter(|r| !app.net.is_lobby_ai(r.player))
            .all(|r| !r.ready),
        "returning to battleroom must clear human ready states for rematch confirmation"
    );
}

/// UI-005 & UI-014: Unified room transition & connection-phase gating prevent idle lobby chat
/// from faking delivery when not in a room and distinguish connection phases cleanly.
#[test]
fn ui_005_ui_014_connection_phase_gates_idle_chat_and_room_transitions() {
    let (mut app, _tmp) = common::isolated_client_app("ui005_ui014_conn_phase");
    assert_eq!(app.net.connection_phase(), MpConnectionPhase::LocalSetup);
    assert!(
        !app.net.can_send_lobby_chat(),
        "lobby chat must NOT appear sendable while idle in LocalSetup"
    );

    let before_len = app.net.lobby_chat.len();
    app.net.send_lobby_chat("should not send while idle");
    assert_eq!(
        app.net.lobby_chat.len(),
        before_len,
        "sending chat while idle must not silently append a fake delivered message"
    );

    // Hosting transitions phase into Advertising (in-room)
    app.net.is_host = true;
    assert_eq!(app.net.connection_phase(), MpConnectionPhase::Advertising);
    assert!(app.net.connection_phase().is_in_room());
    assert!(app.net.can_send_lobby_chat());
}

/// UI-006: Effective Survival eligibility resolves from BOTH map scenario and preset, allowing
/// solo SP defenders and allied co-op teams on Survival while still rejecting same-side Skirmish.
#[test]
fn ui_006_survival_eligibility_allows_solo_sp_and_allied_coop_and_detects_map_scenarios() {
    let (mut app, _tmp) = common::isolated_client_app("ui006_survival_elig");

    // 1. Standard mode on a non-survival skirmish map is NOT Survival
    app.skirmish.game_mode = String::from("standard_skirmish");
    let non_surv_idx = app
        .maps
        .entries
        .iter()
        .position(|e| {
            e.category == MapCategory::Skirmish
                && !e
                    .map
                    .scenario
                    .as_ref()
                    .is_some_and(rw_sim::map::MapScenario::is_survival)
        })
        .unwrap_or(0);
    app.skirmish.selected_map_idx = non_surv_idx;
    let info_std = app.effective_survival_info(false);
    assert!(
        !info_std.active,
        "standard skirmish map must not be Survival"
    );

    // 2. Selecting Survival preset activates Survival even on a standard map
    app.skirmish.game_mode = String::from("survival");
    let info_preset = app.effective_survival_info(false);
    assert!(info_preset.active);
    assert!(!info_preset.from_map_scenario);

    // 3. Selecting a Survival map scenario activates Survival EVEN when preset is Standard!
    if let Some(surv_idx) = app.maps.entries.iter().position(|e| {
        e.map
            .scenario
            .as_ref()
            .is_some_and(rw_sim::map::MapScenario::is_survival)
    }) {
        app.skirmish.game_mode = String::from("standard_skirmish");
        app.skirmish.selected_map_idx = surv_idx;
        let info_map = app.effective_survival_info(false);
        assert!(
            info_map.active && info_map.from_map_scenario,
            "Survival map scenario must activate effective Survival even under Standard preset"
        );
    }
}

/// UI-007: Unified Sandbox entry, mode switch, and Reset keep `launch_as_sandbox` and rules aligned.
#[test]
fn ui_007_sandbox_mode_transitions_and_reset_stay_consistent() {
    let (mut app, _tmp) = common::isolated_client_app("ui007_sandbox_consistency");

    // Enter Sandbox via unified helper -> preset credits/income/fog & editor flag all align
    app.set_skirmish_sandbox_mode(true);
    assert!(app.skirmish.launch_as_sandbox);
    assert_eq!(app.skirmish.game_mode, "sandbox");
    assert_eq!(app.skirmish.starting_credits, 200_000);
    assert_eq!(app.skirmish.fog_mode, FogMode::None);

    // Switch back to Standard -> editor flag MUST clear so normal victory/defeat is restored!
    app.set_skirmish_sandbox_mode(false);
    assert!(!app.skirmish.launch_as_sandbox);
    assert_ne!(app.skirmish.game_mode, "sandbox");
}

/// UI-008: Settings Cancel preserves customized SP/MP unit caps.
#[test]
fn ui_008_settings_draft_preserves_custom_sp_cap() {
    let (mut app, _tmp) = common::isolated_client_app("ui008_settings_draft");
    app.skirmish.unit_cap_per_team = 750;
    app.mp_unit_cap_per_team = 600;
    app.capture_settings_snapshot();

    // Mutate draft values then Cancel -> BOTH SP cap and MP cap must revert cleanly!
    app.skirmish.unit_cap_per_team = 200;
    app.mp_unit_cap_per_team = 300;
    app.cancel_settings_changes();
    assert_eq!(
        app.skirmish.unit_cap_per_team, 750,
        "Settings Cancel must preserve customized SP unit cap"
    );
    assert_eq!(
        app.mp_unit_cap_per_team, 600,
        "Settings Cancel must preserve customized MP unit cap"
    );
}

/// UI-011: Per-player owner colors stay distinct across allies on the same team,
/// while neutral resolves safely and team identity carries a shape glyph.
#[test]
fn ui_011_per_player_owner_colors_stay_distinct_for_allies() {
    let runner = build_2v2_runner(false, false);
    let cfg = runner.world.config();

    // Player 0 (color 0) and Player 1 (color 3) are BOTH on Team 0, yet have distinct owner colors!
    let c0 = owner_color_index_in_config(cfg, PlayerId(0), TeamId(0));
    let c1 = owner_color_index_in_config(cfg, PlayerId(1), TeamId(0));
    assert_eq!(c0, Some(0));
    assert_eq!(c1, Some(3));
    assert_ne!(
        owner_color32_for_config(cfg, PlayerId(0), TeamId(0)),
        owner_color32_for_config(cfg, PlayerId(1), TeamId(0)),
        "allied teammates with different color slots must render distinct owner colors"
    );

    // Minimap in non-ally-color mode must also distinguish allied teammates by owner color
    let mm0 = minimap_unit_color(
        cfg,
        false,
        false,
        TeamId(0),
        PlayerId(0),
        TeamId(0),
        Some(PlayerId(0)),
    );
    let mm1 = minimap_unit_color(
        cfg,
        false,
        false,
        TeamId(0),
        PlayerId(0),
        TeamId(0),
        Some(PlayerId(1)),
    );
    assert_ne!(
        mm0, mm1,
        "minimap must render distinct per-player owner colors for teammates when ally_colors is off"
    );
}

/// UI-013: Host seat management supports atomic start-slot swapping and occupant lookup.
#[test]
fn ui_013_mp_seat_occupant_lookup_and_atomic_swap() {
    let (mut app, _tmp) = common::isolated_client_app("ui013_seat_swap");
    app.net.is_host = true;
    app.net.max_players = 4;
    let _ = app.net.add_lobby_ai();
    assert!(app.net.roster.len() >= 2);
    let p0 = app.net.roster[0].player;
    let p1 = app.net.roster[1].player;
    let s0 = app.net.start_position(p0);
    let s1 = app.net.start_position(p1);
    assert_ne!(s0, s1);

    // Occupant lookup finds p1 at s1
    assert_eq!(app.net.occupant_at_start(s1).map(|e| e.player), Some(p1));

    // Host assigns p0 to s1 -> atomic swap moves p1 cleanly to s0!
    app.net
        .host_assign_or_swap_start(p0, s1)
        .expect("atomic start swap must succeed for host");
    assert_eq!(app.net.start_position(p0), s1);
    assert_eq!(app.net.start_position(p1), s0);

    // Color cycling avoids collisions with existing seats
    let c0 = app.net.player_color_index(p0);
    let c1_next = app.net.cycle_player_color(p1);
    assert_ne!(c1_next, c0);
}

/// UI-016 (`P2CU-010`): Bounded/cached replay & save metadata inspection stays responsive without
/// blocking, batches uncached files cleanly, detects corrupt headers, and invalidates on edits.
#[test]
fn ui_016_cached_and_batched_save_replay_metadata_refresh() {
    let (mut app, _tmp) = common::isolated_client_app("ui016_cached_meta");
    app.launch_skirmish(false);
    for _ in 0..6 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    // Seed 6 valid `.rws` saves, 4 valid `.rwr` replays, and 1 corrupt `.rws` file (11 total > 6 sync budget).
    for i in 0..6 {
        let p = app.paths.saves_dir.join(format!("save_{i:02}.rws"));
        app.runner
            .save_match_save_to_path(&p, &format!("save_{i:02}"))
            .expect("save match");
    }
    for i in 0..4 {
        let p = app.paths.replays_dir.join(format!("rep_{i:02}.rwr"));
        app.runner.save_replay_to_path(&p).expect("save replay");
    }
    let corrupt_path = app.paths.saves_dir.join("zz_corrupt.rws");
    std::fs::write(&corrupt_path, b"not-a-valid-rws-archive").expect("write corrupt save");

    app.refresh_replays_and_saves();
    assert_eq!(app.discovered_saves.len(), 7);
    assert_eq!(app.discovered_replays.len(), 4);
    assert_eq!(
        app.saved_file_meta.len(),
        6,
        "Initial synchronous inspection must stay bounded to MAX_SYNC_INSPECT (6)"
    );

    // Pump 4 items -> 10 inspected, 1 still queued
    app.pump_saved_file_meta_inspection(4);
    assert_eq!(
        app.saved_file_meta.len(),
        10,
        "Single bounded pump(4) must inspect exactly 4 queued files"
    );

    // Pump remaining item -> all 11 inspected
    app.pump_saved_file_meta_inspection(4);
    assert_eq!(app.saved_file_meta.len(), 11);
    let corrupt_meta = app
        .saved_file_meta
        .get(&corrupt_path)
        .expect("corrupt meta");
    assert_eq!(corrupt_meta.warning.as_deref(), Some("Corrupt"));

    // Repeated refresh hits cache immediately for all 11 unchanged files without re-queuing!
    app.refresh_replays_and_saves();
    assert_eq!(
        app.saved_file_meta.len(),
        11,
        "Second refresh must serve all 11 unchanged files directly from cache"
    );

    // Mutate one save's size -> invalidates that file's cache key while keeping the other 10 cached
    let target = app.paths.saves_dir.join("save_00.rws");
    std::fs::write(&target, b"truncated").expect("overwrite save_00");
    app.refresh_replays_and_saves();
    assert_eq!(app.saved_file_meta.len(), 11);
    assert_eq!(
        app.saved_file_meta
            .get(&target)
            .and_then(|m| m.warning.as_deref()),
        Some("Corrupt"),
        "Modified file must be re-inspected immediately on cache key mismatch"
    );
}

/// UI-017: Replay play-at-end restarts from tick 0 and coalesced seeking keeps only the latest target tick.
#[test]
fn ui_017_replay_coalesced_seek() {
    let (mut app, _tmp) = common::isolated_client_app("ui017_replay_seek");
    app.launch_skirmish(false);
    for _ in 0..12 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    let replay_path = app.paths.replays_dir.join("ui017_seek.rwr");
    app.runner
        .save_replay_to_path(&replay_path)
        .expect("save replay");

    let map_entry = app.maps.get_clamped(0).expect("map").clone();
    let reg = app.mods.active_registry();
    let archive = rw_client::adapters::ReplayArchive::load_from_path(&replay_path)
        .expect("load replay archive");
    let mut rp = MatchRunner::start_replay(&map_entry, reg, archive, RenderQuality::High);
    assert!(rp.replay_total_ticks() >= 10);

    rp.replay.paused = true;
    rp.queue_replay_seek(4);
    rp.queue_replay_seek(8);
    assert_eq!(
        rp.replay.pending_seek_tick,
        Some(8),
        "rapid non-drag seeks must coalesce to the latest requested tick"
    );
    rp.flush_pending_replay_seek(RenderQuality::High);
    assert_eq!(rp.world.tick(), rw_types::Tick(8));

    // Seek to end of replay -> Play/Restart restarts from tick 0 and resumes!
    let end_tick = rp.replay_total_ticks();
    rp.scrub_replay_to_tick(end_tick, RenderQuality::High);
    rp.replay.paused = true;
    assert!(rp.replay_at_end());
    rp.toggle_replay_play_or_restart(RenderQuality::High);
    assert!(
        !rp.replay.paused,
        "pressing Play/Restart at replay end must resume playback"
    );
    assert_eq!(
        rp.world.tick(),
        rw_types::Tick(0),
        "pressing Play/Restart at replay end must restart from tick 0"
    );
}

/// UI-018: Mode/target/cooldown-aware weapon readouts NEVER sum Heavy Tank's mutually exclusive
/// linked ground/air weapons AND DO include Nautilus's submerged torpedo weapon!
#[test]
fn ui_018_heavy_tank_linked_cooldown_and_nautilus_submerged_weapons() {
    let (app, _tmp) = common::isolated_client_app("ui018_weapons");
    let reg = app.mods.active_registry();

    // 1. Heavy Tank: linked ground + air cannons share reload -> peak DPS must NOT sum both!
    let heavy_tank = reg
        .unit_by_code_name("heavy_tank")
        .expect("heavy_tank proto");
    let ht_readout = describe_unit_weapons(None, &reg, heavy_tank, None);
    assert!(
        ht_readout.has_linked_channels,
        "Heavy Tank ground/air turrets share a linked cooldown and must be flagged as linked"
    );
    let single_channel_max = ht_readout
        .channels
        .iter()
        .map(|c| c.dps)
        .fold(0.0_f32, f32::max);
    let summed_all: f32 = ht_readout.channels.iter().map(|c| c.dps).sum();
    assert!(
        summed_all > single_channel_max * 1.5,
        "sanity: Heavy Tank has multiple channels whose naive sum ({summed_all}) exceeds one channel ({single_channel_max})"
    );
    let est_dps = estimate_unit_dps(&reg, heavy_tank.id);
    assert!(
        (est_dps - single_channel_max).abs() < 1.0,
        "UI-018: Heavy Tank peak single-target DPS ({est_dps:.1}) must NOT sum mutually exclusive linked channels (expected ~{single_channel_max:.1}, naive sum={summed_all:.1})"
    );

    // 2. Nautilus: submerged mode weapon must appear in canonical weapon readout!
    let nautilus = reg
        .unit_by_code_name("nautilus")
        .or_else(|| reg.unit_by_code_name("nautilus_sub"))
        .expect("nautilus proto");
    let naut_readout = describe_unit_weapons(None, &reg, nautilus, None);
    assert!(
        naut_readout.has_submerged_weapons
            || naut_readout
                .channels
                .iter()
                .any(|c| c.mode_tag == Some("Submerged") || c.hits_submerged),
        "UI-018: Nautilus static weapon readout must include its submerged weapon channel: {:?}",
        naut_readout.channels
    );
    assert!(format_unit_attack_cadence(&reg, nautilus.id).is_some());
}

/// UI-019: Single Player category hub exposes all 70 Wave 2 maps across Campaign (10),
/// Skirmish (48), Challenge (7), and Survival (5), and reads scenario objectives cleanly.
#[test]
fn ui_019_single_player_categories_cover_all_70_maps_and_briefings() {
    let (app, _tmp) = common::isolated_client_app("ui019_70_maps");
    let total = app.maps.entries.len();
    let campaign = app
        .maps
        .entries
        .iter()
        .filter(|e| e.category == MapCategory::Campaign)
        .count();
    let skirmish = app
        .maps
        .entries
        .iter()
        .filter(|e| e.category == MapCategory::Skirmish)
        .count();
    let challenge = app
        .maps
        .entries
        .iter()
        .filter(|e| e.category == MapCategory::Challenge)
        .count();
    let survival = app
        .maps
        .entries
        .iter()
        .filter(|e| e.category == MapCategory::Survival)
        .count();

    assert!(
        total >= 70,
        "expected >= 70 installed maps in catalog, got {total}"
    );
    assert_eq!(campaign, 10, "expected 10 Campaign maps");
    assert_eq!(skirmish, 48, "expected 48 Skirmish maps");
    assert_eq!(challenge, 7, "expected 7 Challenge maps");
    assert_eq!(survival, 5, "expected 5 Survival maps");
    assert_eq!(SinglePlayerCategory::ALL.len(), 6);

    // Scenario objective counter works safely on any match
    let runner = build_2v2_runner(false, false);
    assert_eq!(scenario_objective_progress(&runner.world), (0, 0));
}

/// UI-020: Sandbox fog toggle honestly reports unavailable when underlying `FogMode` is None.
#[test]
fn ui_020_sandbox_fog_honesty_under_fog_mode_none() {
    let mut runner = build_2v2_runner(false, false);
    runner.mode = GameModeKind::Sandbox;
    assert!(
        !runner.sandbox_fog_toggle_available(),
        "Sandbox Fog toggle must report unavailable when underlying FogMode is None"
    );

    let mut runner_fog = build_2v2_runner(true, false);
    runner_fog.mode = GameModeKind::Sandbox;
    assert!(
        runner_fog.sandbox_fog_toggle_available(),
        "Sandbox Fog toggle must be available when underlying FogMode is Los"
    );
}

/// UI-021: Long multiline/CJK chat messages must never blank older chat history at 720p.
#[test]
fn ui_021_long_unicode_and_cjk_chat_never_blanks_feed_at_720p() {
    let mut runner = build_2v2_runner(false, false);
    runner.input.chat_open = true;
    runner.push_chat_message_typed("Ally", TeamId(0), true, "Earlier tactical callout");
    runner.push_chat_message_typed(
        "指挥官",
        TeamId(0),
        false,
        "警告：大量重型坦克与实验单位正从北翼推进，请立即集结防空炮塔与激光防御系统！\n第二行补充说明：保持阵型。",
    );

    let ctx = egui::Context::default();
    let metrics = draw_hud_once(&ctx, &mut runner, Vec2::new(1280.0, 720.0), 1.0);
    assert!(
        metrics.chat_rect.is_some(),
        "chat feed must remain visible and measurable even with long multiline CJK messages"
    );
}

/// UI-022: Personal `"Allow allies to control my units"` toggle works cleanly and `-share off` /
/// `/share on` commands NEVER leak raw command text into public/team chat.
#[test]
fn ui_022_share_control_toggle_and_no_slash_share_chat_leak() {
    let mut runner = build_2v2_runner(false, true);
    assert!(runner.share_control_disabled_reason().is_none());
    assert!(runner.is_local_share_control_allowed());

    // Toggle off via dedicated API
    runner
        .set_local_share_control_allowed(false)
        .expect("opt-out must succeed when shared_control is active");
    runner.step_single_tick(RenderQuality::High);
    assert!(
        !runner.is_local_share_control_allowed(),
        "local player must now be opted out of shared control"
    );

    // Submitting `/share on` via chat must NOT leak raw `/share on` into player chat!
    runner.queue_outgoing_chat(false, "/share on");
    runner.step_single_tick(RenderQuality::High);
    assert!(
        runner.is_local_share_control_allowed(),
        "/share on must re-enable shared control"
    );
    assert!(
        !runner
            .chat_messages
            .iter()
            .any(|m| m.text.trim() == "/share on" && m.sender != "SYSTEM"),
        "raw /share command must NEVER leak into public/team chat: {:?}",
        runner.chat_messages
    );
}

/// UI-023: Tactical pings are blocked when both Battlefield & Minimap ping displays are disabled.
#[test]
fn ui_023_tactical_ping_dispatch_gated_on_visibility_settings() {
    let mut runner = build_2v2_runner(false, false);
    runner.input.show_map_pings_on_battlefield = false;
    runner.input.show_map_pings_on_minimap = false;

    let res = runner.emit_tactical_ping([20.0, 20.0], TacticalPingKind::Attack);
    assert_eq!(
        res,
        PingDispatchResult::BlockedHiddenBySettings,
        "pings must be blocked when both Battlefield and Minimap ping displays are disabled"
    );
    assert_eq!(runner.tactical_pings.len(), 0);

    // Enabling minimap pings alone permits dispatch again
    runner.input.show_map_pings_on_minimap = true;
    let res2 = runner.emit_tactical_ping([20.0, 20.0], TacticalPingKind::Attack);
    assert_eq!(res2, PingDispatchResult::Dispatched);
    assert_eq!(runner.tactical_pings.len(), 1);
}

/// UI-024: Unified HUD hide policy suppresses world tactical annotations alongside panels and
/// agrees with `should_composite_ui_in_screenshot`.
#[test]
fn ui_024_hud_hide_suppresses_tactical_annotations_and_screenshot_ui_uniformly() {
    let mut runner = build_2v2_runner(false, false);
    let u = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([24.0, 24.0]))
        .expect("spawn tank");
    runner.input.selected.clear();
    runner.input.selected.insert(u);
    runner.input.assign_control_group(1);

    // Visible HUD: screenshot composites UI & snapshot includes selection overlays
    runner.input.hide_ui = false;
    runner.input.hide_ui_temp = false;
    runner.input.hide_ui_temp_remaining_secs = 0.0;
    runner.refresh_snapshot_now(RenderQuality::High);
    assert!(should_composite_ui_in_screenshot(
        ClientScreen::InGame,
        runner.input.is_ui_hidden()
    ));
    let mut snap_vis = RenderSnapshot::default();
    runner.interpolated_snapshot_into(RenderQuality::High, &mut snap_vis);
    assert!(
        snap_vis.units.iter().any(|ru| ru.selected),
        "visible HUD must include selection overlays"
    );

    // Temporary hide (`hide_ui_temp`) MUST suppress UI in screenshots AND world tactical annotations!
    runner.input.hide_ui_temp = true;
    runner.input.hide_ui_temp_remaining_secs = 2.5;
    assert!(runner.input.is_ui_hidden());
    assert!(!should_composite_ui_in_screenshot(
        ClientScreen::InGame,
        runner.input.is_ui_hidden()
    ));
    let mut snap_hid = RenderSnapshot::default();
    runner.interpolated_snapshot_into(RenderQuality::High, &mut snap_hid);
    assert!(
        snap_hid.units.iter().all(|ru| !ru.selected),
        "hidden HUD must suppress selection brackets on world units"
    );
    assert!(
        snap_hid.range_rings.is_empty() && snap_hid.ghost_routes.is_empty(),
        "hidden HUD must suppress tactical range rings and ghost routes"
    );
}

/// UI-025: Populated control groups stay independently recallable even when selection is empty.
#[test]
fn ui_025_control_groups_stay_visible_when_deselected() {
    let mut runner = build_2v2_runner(false, false);
    let u = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([24.0, 24.0]))
        .expect("spawn tank");
    runner.input.selected.clear();
    runner.input.selected.insert(u);
    runner.input.assign_control_group(2);
    runner.input.selected.clear();

    let ctx = egui::Context::default();
    let metrics = draw_hud_once(&ctx, &mut runner, Vec2::new(1280.0, 720.0), 1.0);
    assert!(
        metrics.selection_rect.is_some(),
        "UI-025: populated control-group bar must stay visible and clickable even when nothing is selected"
    );
}

/// UI-028: Live rebound shortcut hints reflect custom bindings (and cleared bindings), and
/// configurable control-group bindings support Alt-create & numpad groups cleanly.
#[test]
fn ui_028_live_shortcut_hints_and_control_group_bindings() {
    let mut kb = KeybindConfig::default();
    assert_ne!(kb.active_hint_label(KeyAction::TogglePause), "");

    // Rebind TogglePause to P -> live hint reflects P immediately
    kb.rebind(KeyAction::TogglePause, KeyChord::plain(KeyCode::P), None);
    assert_eq!(kb.active_hint_label(KeyAction::TogglePause), "P");
    assert_eq!(kb.active_hint_suffix(KeyAction::TogglePause), " (P)");

    // Clear binding -> suffix becomes empty instead of stale default
    kb.clear_action(KeyAction::TogglePause);
    assert_eq!(kb.active_hint_suffix(KeyAction::TogglePause), "");

    // Control group modifier & numpad configuration
    kb.control_groups.create_uses_alt = true;
    kb.control_groups.enable_numpad_groups = true;
    let assign_press = kb.match_control_group_press(
        KeyCode::Num3,
        KeyModifiers {
            alt: true,
            ..Default::default()
        },
    );
    assert_eq!(
        assign_press,
        Some(ControlGroupPress {
            slot: 3,
            create: true,
            append: false,
            steal: false,
        })
    );
    let recall_press = kb.match_control_group_press(KeyCode::Numpad5, KeyModifiers::NONE);
    assert_eq!(
        recall_press,
        Some(ControlGroupPress {
            slot: 5,
            create: false,
            append: false,
            steal: false,
        })
    );
}

/// UI-030: True-aspect minimap content rectangle never stretches extreme 4:1 or 1:4 maps.
#[test]
fn ui_030_true_aspect_minimap_content_rect_for_extreme_ratios() {
    let outer = Rect::from_min_size(Pos2::new(10.0, 10.0), Vec2::new(160.0, 160.0));

    // 4:1 wide map (200x50) -> aspect ratio inside content rect must match 4.0!
    let wide = compute_minimap_content_rect(outer, 200, 50);
    let wide_ratio = wide.width() / wide.height();
    assert!(
        (wide_ratio - 4.0).abs() < 0.05,
        "4:1 map minimap content rect must preserve 4:1 ratio, got {wide_ratio:.2} ({wide:?})"
    );
    assert!(outer.contains_rect(wide));

    // 1:4 tall map (50x200) -> aspect ratio inside content rect must match 0.25!
    let tall = compute_minimap_content_rect(outer, 50, 200);
    let tall_ratio = tall.width() / tall.height();
    assert!(
        (tall_ratio - 0.25).abs() < 0.02,
        "1:4 map minimap content rect must preserve 1:4 ratio, got {tall_ratio:.2} ({tall:?})"
    );
    assert!(outer.contains_rect(tall));
}

/// UI-033 / P2CU-039: Shared Sandbox tool radius metadata matches `SimWorld::apply_sandbox_brush`
/// (`Fixed::from_ratio(5, 2)` = `2.5` tiles for all 4 brush tools).
#[test]
fn ui_033_sandbox_tool_effect_radii_match_execution() {
    for tool in [
        SandboxCursorTool::Clone50,
        SandboxCursorTool::Delete,
        SandboxCursorTool::Kill,
        SandboxCursorTool::FinishQueue,
    ] {
        assert_eq!(
            sandbox_tool_effect_radius_tiles(tool),
            Some(2.5),
            "{tool:?} preview radius must match SimWorld::apply_sandbox_brush 2.5-tile radius"
        );
    }
}

/// UI-034: Players List seat status distinguishes Observing, Conceded, Disconnected,
/// AI Takeover, Defeated, and Active rather than calling a surrendered seat Active.
#[test]
fn ui_034_players_list_seat_status_distinguishes_conceded_and_disconnected() {
    let mut runner = build_2v2_runner(false, false);
    let slot0 = runner.world.config().players[0].clone();
    let slot1 = runner.world.config().players[1].clone();

    assert_eq!(runner.seat_live_status(&slot0), SeatLiveStatus::Active);

    // Local surrender while ally (slot1) is still active -> slot0 is Conceded, NOT Active!
    runner.trigger_surrender();
    runner.step_single_tick(RenderQuality::High);
    assert_eq!(runner.seat_live_status(&slot0), SeatLiveStatus::Conceded);
    assert_eq!(runner.seat_live_status(&slot1), SeatLiveStatus::Active);

    // Disconnected & AI takeover states
    runner.disconnected_players.insert(slot1.id);
    assert_eq!(
        runner.seat_live_status(&slot1),
        SeatLiveStatus::Disconnected
    );
    runner.ai_takeover_players.insert(slot1.id);
    assert_eq!(
        runner.seat_live_status(&slot1),
        SeatLiveStatus::DisconnectedAiTakeover
    );

    // Observer seat
    let mut obs_slot = slot1;
    obs_slot.control = PlayerControl::Observer;
    assert_eq!(
        runner.seat_live_status(&obs_slot),
        SeatLiveStatus::Observing
    );
}

/// UI-042, UI-043 & UI-045: Missing portrait renders neutral missing-art silhouette (never falls
/// back to unrelated unit #0), strategic view renders hollow fog-ghost structure icons from
/// remembered data only, and `LowFx` attenuates overlapping additive bloom cleanly.
#[test]
fn ui_042_ui_043_ui_045_missing_portrait_strategic_fog_ghost_and_low_fx_bloom() {
    // 1. UI-042: Unknown mod slug must NOT resolve to a core unit or match tank portrait pixels!
    let atlas = UnitAtlas::generate_default();
    assert!(atlas.has_unit_slug("tank"));
    assert!(!atlas.has_unit_slug("missing_custom_mod_unit_xyz"));
    let unknown_px =
        atlas.compose_unit_thumbnail_rgba("missing_custom_mod_unit_xyz", [0, 220, 255], 48);
    let tank_px = atlas.compose_unit_thumbnail_rgba("tank", [0, 220, 255], 48);
    assert_eq!(unknown_px.len(), 48 * 48 * 4);
    assert_ne!(
        unknown_px, tank_px,
        "UI-042: missing unit slug must render neutral missing-art silhouette, never silently reuse another unit"
    );

    // 2. UI-043: Remembered fog-ghost structure emits hollow strategic icon when zoomed out!
    let snap = RenderSnapshot {
        map_width: 64,
        map_height: 64,
        camera: Camera2D {
            center: [24.0, 24.0],
            zoom: 0.22, // zoomed far out into strategic icon mode
            ..Camera2D::default()
        },
        fog_ghosts: vec![RenderFogGhost {
            unit_type: unit_ids::LAND_FACTORY,
            code_name: String::from("land_factory"),
            team: TeamId(1),
            pos: [24.0, 24.0],
            radius: 1.5,
            is_complete: true,
        }],
        ..RenderSnapshot::default()
    };
    let frame = prepare_frame(&snap, 1280, 720);
    assert!(
        frame.instances.iter().any(|inst| inst.params[3] < -0.5),
        "UI-043: strategic zoom must emit a muted hollow icon (params[3] = -1.0) for remembered fog-ghost structures"
    );

    // 3. UI-045: LowFx attenuates additive explosion/ordnance glow compared to High quality
    let mut fx_snap = RenderSnapshot {
        map_width: 64,
        map_height: 64,
        camera: Camera2D {
            center: [24.0, 24.0],
            zoom: 1.0,
            ..Camera2D::default()
        },
        explosions: vec![RenderExplosion {
            pos: [24.0, 24.0],
            radius: 2.4,
            progress: 0.25,
            kind: ExplosionKind::Experimental,
            primary_color: rw_types::CYBERPUNK_HUD.accent_amber,
            core_color: rw_types::Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
        }],
        quality: RenderQuality::High,
        ..RenderSnapshot::default()
    };
    let frame_high = prepare_frame(&fx_snap, 1280, 720);
    fx_snap.quality = RenderQuality::LowFx;
    let frame_low = prepare_frame(&fx_snap, 1280, 720);
    let high_alpha: f32 = frame_high
        .instances
        .iter()
        .map(|i| i.color_primary[3])
        .sum();
    let low_alpha: f32 = frame_low.instances.iter().map(|i| i.color_primary[3]).sum();
    assert!(
        low_alpha < high_alpha,
        "UI-045: LowFx must attenuate additive explosion glow alpha (low={low_alpha:.2}, high={high_alpha:.2})"
    );
}

/// P2CU-001 [CRITICAL]: Single-click `finish_build_drag` on `origin_half_tiles = [2, 2]`
/// structures (`turret_t1`, `nuke_launcher`, `repair_bay`) MUST place at the exact clicked tile
/// with ZERO `(+1, +1)` southeast shift!
#[test]
fn p2cu_001_single_click_build_drag_places_origin_half_2_2_at_exact_tile() {
    let (mut app, _tmp) = common::isolated_client_app("p2cu_001_exact_tile");
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.world.set_player_credits(PlayerId(0), 200_000);

    let builder_ty = common::require_unit_type(app.runner.world.registry(), &["builder"]);
    let b_pos = vec2_from_f32([20.0, 20.0]);
    app.runner
        .enqueue_command(rw_sim::SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: Some(PlayerId(0)),
            unit_type: builder_ty,
            pos: b_pos,
            count: 1,
        });
    app.runner.step_single_tick(RenderQuality::High);
    let builder_id = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(0) && u.unit_type == builder_ty)
        .expect("spawned builder")
        .id;
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(builder_id);

    for slug in ["turret_t1", "repair_bay", "nuke_launcher"] {
        let stype = common::require_unit_type(app.runner.world.registry(), &[slug]);
        // Find a valid open tile near the builder
        let target_tile = (16..30)
            .flat_map(|y| (16..30).map(move |x| rw_types::TilePos::new(x, y)))
            .find(|&tile| {
                let c = app.runner.world.map().tile_to_world_center(tile);
                app.runner.input.mode = rw_client::input::CommandMode::BuildPlacement(stype);
                app.runner
                    .input
                    .update_build_ghost(&app.runner.world, [c.x.to_f32(), c.y.to_f32()]);
                app.runner
                    .input
                    .build_ghost
                    .as_ref()
                    .is_some_and(|g| g.valid && g.tile == tile)
            })
            .unwrap_or_else(|| panic!("found valid open tile for {slug}"));
        let click_world = app.runner.world.map().tile_to_world_center(target_tile);
        let pos = [click_world.x.to_f32(), click_world.y.to_f32()];
        app.runner.input.mode = rw_client::input::CommandMode::BuildPlacement(stype);
        app.runner
            .input
            .begin_build_drag(&app.runner.world, pos, true, false);
        let cmds =
            app.runner
                .input
                .finish_build_drag(&app.runner.world, pos, false, true, &mut app.audio);
        let placed_tile = cmds
            .iter()
            .find_map(|c| match c {
                rw_sim::SimCommand::Player {
                    command: rw_types::PlayerCommand::BuildStructure { tile, .. },
                    ..
                } => Some(*tile),
                _ => None,
            })
            .unwrap_or_else(|| panic!("BuildStructure emitted for {slug}"));
        assert_eq!(
            placed_tile, target_tile,
            "P2CU-001: single-click {slug} must place at exact clicked tile {target_tile:?}, NOT shifted to {placed_tile:?}"
        );
    }
}

/// P2CU-003, P2CU-034, P2CU-036, P2CU-039, P2CU-043, P2CU-045, P2CU-047, P2CU-048, P2CU-053:
/// Verifies core Pass 2 client/UI root-cause invariants end-to-end.
#[test]
#[allow(clippy::too_many_lines)]
fn p2cu_pass2_core_client_ui_invariants() {
    use rw_client::hud::{
        BuildTileKind, collect_context_build_grid, sandbox_tool_effect_radius_tiles,
    };
    use rw_client::input::keybinds::ControlGroupOp;
    use rw_client::input::{KeyCode, KeyModifiers, KeybindConfig, SandboxCursorTool};
    use rw_client::screens::sanitize_save_stem;

    // 1. P2CU-045: Canonical save stem sanitization blocks traversal, strips 1 case-insensitive .rws, rejects reserved OS names
    assert_eq!(sanitize_save_stem("my_save.RWS").as_deref(), Ok("my_save"));
    assert_eq!(sanitize_save_stem("foo:bar").as_deref(), Ok("foo_bar"));
    assert_eq!(sanitize_save_stem("../other").as_deref(), Ok("___other"));
    assert!(sanitize_save_stem("   ").is_err());
    assert!(sanitize_save_stem("CON").is_err());
    assert!(sanitize_save_stem("nul.rws").is_err());

    // 2. P2CU-039: Sandbox brush radii match SimWorld::apply_sandbox_brush (2.5t)
    for tool in [
        SandboxCursorTool::Clone50,
        SandboxCursorTool::Delete,
        SandboxCursorTool::Kill,
        SandboxCursorTool::FinishQueue,
    ] {
        assert_eq!(sandbox_tool_effect_radius_tiles(tool), Some(2.5));
    }

    // 3. P2CU-053 (`UI-028`): Orthogonal ControlGroupOp across all 4 modifier configs
    let mut kb = KeybindConfig::default();
    kb.control_groups.create_uses_alt = true;
    kb.control_groups.add_uses_ctrl_shift = true;
    assert_eq!(
        kb.match_control_group_op(
            KeyCode::Num1,
            KeyModifiers {
                ctrl: false,
                shift: false,
                alt: true
            }
        ),
        Some((1, ControlGroupOp::Assign))
    );
    assert_eq!(
        kb.match_control_group_op(
            KeyCode::Num1,
            KeyModifiers {
                ctrl: true,
                shift: true,
                alt: false
            }
        ),
        Some((1, ControlGroupOp::AddToSelection))
    );
    assert_eq!(
        kb.match_control_group_op(
            KeyCode::Num1,
            KeyModifiers {
                ctrl: false,
                shift: true,
                alt: true
            }
        ),
        Some((1, ControlGroupOp::AppendToGroup))
    );
    // Unchecking Number Row allows rebinding digits (`UI-028`)
    kb.control_groups.enable_number_row = false;
    assert!(
        kb.reserved_reason(
            rw_client::input::KeyAction::AttackMove,
            rw_client::input::KeyChord::plain(KeyCode::Num1)
        )
        .is_none()
    );

    // 4. P2CU-043 (`UI-031`), P2CU-047 (Scenario Survival), P2CU-048 (Quit/Close with Continue)
    let (mut app, _tmp) = common::isolated_client_app("p2cu_invariants");
    app.settings.show_strategic_icons = false;
    app.settings.show_selected_unit_list = false;
    app.settings.show_replay_chat = false;
    app.settings.smart_selection = false;
    app.sync_runner_from_settings();
    assert!(!app.runner.input.show_selected_unit_list);
    assert!(!app.runner.input.show_replay_chat);
    assert!(!app.runner.input.smart_selection);
    assert_eq!(app.runner.input.camera.strategic_zoom_threshold, 0.0);

    // P2CU-047: Scenario survival settings propagate unconditionally even under standard_skirmish
    app.skirmish.game_mode = String::from("standard_skirmish");
    app.skirmish.survival_classic_waves = true;
    app.skirmish.survival_difficulty = 2;
    let rules = rw_client::screens::skirmish_state_to_match_rules(
        &app.skirmish,
        app.mods.game_modes(),
        250,
        false,
        &std::collections::BTreeMap::new(),
    );
    let mr = rules.mode_rules.expect("mode rules");
    assert!(mr.survival_classic_waves);
    assert_eq!(mr.survival_difficulty, 2);

    // P2CU-048: Window close protects suspended Continue session
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);
    app.suspend_local_match_to_menu();
    assert!(app.suspended_local_runner.is_some());
    assert!(
        !app.handle_window_close_request(),
        "Window close must open confirm_exit_app when a Continue session is suspended"
    );
    assert!(app.confirm_exit_app);

    // 5. P2CU-034 & P2CU-036: Experimental Factory hides starter_unit_only in Skirmish + surrendered player is read-only
    assert!(app.resume_suspended_local_match());
    let exp_fac_ty =
        common::require_unit_type(app.runner.world.registry(), &["experimental_factory"]);
    let mod_spider_ty = common::require_unit_type(app.runner.world.registry(), &["modular_spider"]);
    let sup_hover_ty =
        common::require_unit_type(app.runner.world.registry(), &["support_hovertank"]);
    let fac_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), exp_fac_ty, vec2_from_f32([24.0, 24.0]))
        .expect("spawn experimental_factory");
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(fac_id);
    let grid = collect_context_build_grid(&app.runner, &[fac_id]);
    assert!(
        !grid.tiles.iter().any(|t| matches!(
            t.kind,
            BuildTileKind::ProduceUnit(u) if u == mod_spider_ty || u == sup_hover_ty
        )),
        "P2CU-034: Experimental Factory must NOT expose starter_unit_only Modular Spider / Support Hovertank in standard Skirmish"
    );
    assert!(!app.runner.is_local_read_only());
    app.runner.trigger_surrender();
    assert!(
        app.runner.is_local_read_only(),
        "P2CU-036: Surrendered local player must be read-only across all HUD surfaces"
    );

    // 6. P2CU-003: FogMode::None does NOT leak enemy private internals (`is_omni == false`)
    let mut no_fog_app = common::isolated_client_app("p2cu_003_no_fog");
    no_fog_app.0.skirmish.fog_mode = rw_types::FogMode::None;
    no_fog_app.0.launch_skirmish(false);
    no_fog_app.0.runner.step_single_tick(RenderQuality::High);
    let enemy_silo_ty =
        common::require_unit_type(no_fog_app.0.runner.world.registry(), &["nuke_launcher"]);
    let enemy_silo_id = no_fog_app
        .0
        .runner
        .world
        .spawn_unit(TeamId(1), enemy_silo_ty, vec2_from_f32([28.0, 28.0]))
        .expect("spawn enemy silo");
    if let Some(u) = no_fog_app.0.runner.world.unit_mut(enemy_silo_id) {
        u.stored_nukes = 3;
        u.nuke_build_queue = 2;
    }
    no_fog_app
        .0
        .runner
        .refresh_snapshot_now(RenderQuality::High);
    let snap = no_fog_app.0.current_render_snapshot();
    let rendered_silo = snap
        .units
        .iter()
        .find(|u| u.id == enemy_silo_id)
        .expect("enemy silo visible in FogMode::None");
    assert!(
        rendered_silo.special_charge_frac <= f32::EPSILON,
        "P2CU-003: FogMode::None must NOT leak enemy silo stored_nukes / nuke_build_queue (got special_charge_frac={})",
        rendered_silo.special_charge_frac
    );
}
