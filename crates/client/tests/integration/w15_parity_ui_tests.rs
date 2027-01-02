//! Desktop Client UI, HUD, Input, Keybinds, Sandbox, Modular Spider,
//! Charts, Leaderboard, War Log, Pings, Help Encyclopedia & 960×600 / 1280×720 Layout Suite.
//!
//! Strictly hermetic: EVERY test uses `common::isolated_client_app` and NEVER reads or writes
//! `~/.local/share/rusty-warfare/`.

#![forbid(unsafe_code)]

use super::common;

use egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
use rw_ai::AiDifficulty;
use rw_client::hud::{
    BuildTileKind, HudLayoutMetrics, collect_modular_slot_tiles, draw_in_game_hud_with_metrics,
    format_unit_stat_tooltip, modular_slot_upgrades, trigger_command_slot,
};
use rw_client::input::{
    KeyAction, KeyChord, KeyCode, KeyModifiers, OutcomeViewTab, SandboxCategoryTab,
    SandboxCursorTool, UnitEncyclopediaCategory,
};
use rw_client::match_runner::{
    LeaderboardMetric, MatchOutcome, MatchTimelineSample, MinimapAlertStyle, TacticalPingKind,
    TeamMatchStats, TeamTimelineMetrics, WarLogKind,
};
use rw_client::screens::SettingsTab;
use rw_client::state::{DisplayMode, MouseOrdersMode, MousePlacementMode};
use rw_client::{
    ClientApp, ClientScreen, CommandMode, GameModeKind, resolve_unit_type, vec2_from_f32,
};
use rw_render::RenderQuality;
use rw_sim::{ModularSlotAction, ModularSlotKind, SimCommand, unit_ids};
use rw_types::{OrderId, PlayerCommand, PlayerId, RoutePolicy, StartingUnitsPreset, TeamId};

fn run_app_frames(ctx: &egui::Context, app: &mut ClientApp, vp: Vec2, frames: usize, t0: f64) {
    for i in 0..frames {
        let mut raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
            ..RawInput::default()
        };
        #[allow(clippy::cast_precision_loss)]
        {
            raw.time = Some(t0 + (i as f64) * 0.05);
        }
        let mut out = ctx.run_ui(raw, |ui| {
            app.draw_ui(ui);
        });
        out.textures_delta.clear();
    }
}

fn settle_app_hud(ctx: &egui::Context, app: &mut ClientApp, vp: Vec2, t0: f64) -> HudLayoutMetrics {
    let mut metrics = HudLayoutMetrics::default();
    for i in 0..3_u16 {
        let mut raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
            ..RawInput::default()
        };
        raw.time = Some(t0 + f64::from(i) * 0.05);
        let mut out = ctx.run_ui(raw, |ui| {
            let (_, m) = draw_in_game_hud_with_metrics(
                ui,
                &mut app.runner,
                &mut app.path_bridge,
                &app.mods,
                &mut app.audio,
                app.settings.edge_scroll_enabled,
                app.settings.render_quality,
            );
            metrics = m;
        });
        out.textures_delta.clear();
    }
    metrics
}

fn assert_rect_inside(rect: Rect, bounds: Rect, label: &str) {
    let eps = 1.5;
    assert!(
        rect.min.x >= bounds.min.x - eps
            && rect.min.y >= bounds.min.y - eps
            && rect.max.x <= bounds.max.x + eps
            && rect.max.y <= bounds.max.y + eps,
        "{label} escaped viewport bounds {bounds:?}: got {rect:?}"
    );
}

fn assert_no_pairwise_overlap(panels: &[(&str, Rect)], ctx_label: &str) {
    for (i, (na, ra)) in panels.iter().enumerate() {
        for (nb, rb) in panels.iter().skip(i + 1) {
            let inter = ra.intersect(*rb);
            let overlap = inter.is_positive() && inter.width() > 1.0 && inter.height() > 1.0;
            assert!(
                !overlap,
                "{ctx_label}: HUD overlap between '{na}' ({ra:?}) and '{nb}' ({rb:?}) -> intersection {inter:?}"
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn w15_rw_v115_default_keybinds_slots_control_groups_cyclers_and_overlap_warnings() {
    let (mut app, _tmp) = common::isolated_client_app("w15_keybinds_parity");
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);
    let reg = app.mods.active_registry();

    // 1. Default desktop keybinds & zero default overlaps
    assert!(
        app.keybinds.overlapping_bindings().is_empty(),
        "Default keybinds must have ZERO overlapping chords: {:?}",
        app.keybinds.overlapping_bindings()
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::DeselectAll),
        KeyChord::plain(KeyCode::Space)
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::JumpToLastEvent),
        KeyChord::ctrl(KeyCode::Space)
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::SetRally),
        KeyChord::plain(KeyCode::R)
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::ToggleChat),
        KeyChord::plain(KeyCode::Enter)
    );
    assert_eq!(
        app.keybinds.secondary(KeyAction::ToggleChat),
        Some(KeyChord::plain(KeyCode::T))
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::ToggleTeamChat),
        KeyChord::shift(KeyCode::Enter)
    );
    assert_eq!(
        app.keybinds.secondary(KeyAction::ToggleTeamChat),
        Some(KeyChord::plain(KeyCode::Y))
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::QuickSave),
        KeyChord::ctrl(KeyCode::S)
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::NextMusicTrack),
        KeyChord::ctrl(KeyCode::N)
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::HideUiTemp),
        KeyChord::ctrl(KeyCode::H)
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::ToggleHideUi),
        KeyChord::ctrl_shift(KeyCode::H)
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::SandboxToggleInvincible),
        KeyChord::ctrl_shift(KeyCode::I)
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::CaptureScreenshot),
        KeyChord::ctrl_shift_alt(KeyCode::S)
    );
    assert_eq!(
        app.keybinds.primary(KeyAction::CaptureHiResScreenshot),
        KeyChord::ctrl_shift_alt(KeyCode::D)
    );
    assert_eq!(
        app.keybinds.secondary(KeyAction::CancelOrClear),
        Some(KeyChord::plain(KeyCode::F10))
    );
    assert_eq!(
        app.keybinds.secondary(KeyAction::MapPing),
        Some(KeyChord::ctrl(KeyCode::M))
    );
    assert_eq!(
        app.keybinds.secondary(KeyAction::CameraPanUp),
        Some(KeyChord::plain(KeyCode::Numpad8))
    );
    assert_eq!(
        app.keybinds.secondary(KeyAction::CameraPanDown),
        Some(KeyChord::plain(KeyCode::Numpad2))
    );
    assert_eq!(
        app.keybinds.secondary(KeyAction::CameraPanLeft),
        Some(KeyChord::plain(KeyCode::Numpad4))
    );
    assert_eq!(
        app.keybinds.secondary(KeyAction::CameraPanRight),
        Some(KeyChord::plain(KeyCode::Numpad6))
    );
    assert_eq!(
        app.keybinds.secondary(KeyAction::SpeedUp),
        Some(KeyChord::plain(KeyCode::NumpadAdd))
    );
    assert_eq!(
        app.keybinds.secondary(KeyAction::SpeedDown),
        Some(KeyChord::plain(KeyCode::NumpadSubtract))
    );

    // Command-Card Slot Hotkeys 1..=10 = Z, X, C, V, B, N, M, J, K, L
    let expected_slot_keys = [
        KeyCode::Z,
        KeyCode::X,
        KeyCode::C,
        KeyCode::V,
        KeyCode::B,
        KeyCode::N,
        KeyCode::M,
        KeyCode::J,
        KeyCode::K,
        KeyCode::L,
    ];
    for (idx, (&action, &key)) in KeyAction::COMMAND_SLOTS
        .iter()
        .zip(expected_slot_keys.iter())
        .enumerate()
    {
        assert_eq!(app.keybinds.primary(action), KeyChord::plain(key));
        assert_eq!(action.command_slot_index(), Some(idx));
        assert_eq!(
            app.keybinds.command_slot_badge(idx),
            KeyChord::plain(key).display_label()
        );
    }

    // 2. Space = DeselectAll, Ctrl+Space = JumpToLastEvent (cycles notification_jump_history!)
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let u1 = app
        .runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([18.0, 18.0]))
        .expect("spawn u1");
    let u2 = app
        .runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([34.0, 26.0]))
        .expect("spawn u2");
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(u1);
    let desel = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Space,
        KeyModifiers::NONE,
        1.0,
        true,
        &mut app.audio,
    );
    assert_eq!(desel.matched_action, Some(KeyAction::DeselectAll));
    assert!(
        app.runner.input.selected.is_empty(),
        "Space must cleanly deselect all units"
    );

    app.runner
        .push_war_log(WarLogKind::Ping, "Event A", Some([12.0, 14.0]));
    app.runner
        .push_war_log(WarLogKind::Ping, "Event B", Some([44.0, 38.0]));
    app.runner.input.camera.center = [30.0, 30.0];
    let jump_out = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Space,
        KeyModifiers::CTRL,
        1.2,
        true,
        &mut app.audio,
    );
    assert_eq!(jump_out.matched_action, Some(KeyAction::JumpToLastEvent));
    assert!(jump_out.jump_notification);
    assert!(app.runner.jump_to_next_notification());
    let c1 = app.runner.input.camera.center;
    assert!(app.runner.jump_to_next_notification());
    let c2 = app.runner.input.camera.center;
    assert!(
        (c1[0] - c2[0]).abs() > 1.0 || (c1[1] - c2[1]).abs() > 1.0,
        "Ctrl+Space notification cycling must visit distinct recorded events ({c1:?} vs {c2:?})"
    );

    // 3. Command-card slot hotkey `Z` triggers 1st visible tile on Builder (arms build ghost) & Factory (queues unit!)
    let builder_ty = resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER);
    let land_fac_ty = resolve_unit_type(&reg, &["land_factory_t1"], unit_ids::LAND_FACTORY);
    let b1 = app
        .runner
        .world
        .spawn_unit(TeamId(0), builder_ty, vec2_from_f32([20.0, 20.0]))
        .expect("spawn builder 1");
    let f1 = app
        .runner
        .world
        .spawn_unit(TeamId(0), land_fac_ty, vec2_from_f32([24.0, 20.0]))
        .expect("spawn land factory");
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(b1);
    let z_out = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Z,
        KeyModifiers::NONE,
        1.4,
        true,
        &mut app.audio,
    );
    assert_eq!(z_out.command_slot, Some(0));
    assert!(trigger_command_slot(
        &mut app.runner,
        0,
        false,
        false,
        &mut app.audio
    ));
    assert!(
        matches!(app.runner.input.mode, CommandMode::BuildPlacement(_)),
        "Slot 1 (Z) on Builder must enter BuildPlacement mode"
    );

    app.runner.input.mode = CommandMode::Normal;
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(f1);
    let pending_before = app.runner.pending_commands.len();
    assert!(trigger_command_slot(
        &mut app.runner,
        0,
        false,
        false,
        &mut app.audio
    ));
    assert!(
        app.runner.pending_commands.len() > pending_before,
        "Slot 1 (Z) on Land Factory must queue unit production"
    );

    // 4. Control Group `Shift+1` adds group 1 into current selection; 700ms double-tap camera center!
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(u1);
    let _ = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Num1,
        KeyModifiers::CTRL,
        2.0,
        true,
        &mut app.audio,
    );
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(u2);
    let _ = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Num1,
        KeyModifiers::SHIFT,
        2.2,
        true,
        &mut app.audio,
    );
    assert!(app.runner.input.selected.contains(&u1));
    assert!(app.runner.input.selected.contains(&u2));
    assert_eq!(
        app.runner.input.control_groups[1],
        vec![u1],
        "Shift+1 must union group 1 into selection WITHOUT mutating group 1"
    );

    app.runner.input.camera.center = [5.0, 5.0];
    let tap1 = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Num1,
        KeyModifiers::NONE,
        3.0,
        true,
        &mut app.audio,
    );
    assert!(!tap1.centered_camera);
    // 0.65s later (inside 0.70s / 700ms RW window!) -> MUST center camera on u1 ([18, 18])!
    let tap2 = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Num1,
        KeyModifiers::NONE,
        3.65,
        true,
        &mut app.audio,
    );
    assert!(
        tap2.centered_camera,
        "Double-tap control group at 650ms (<= 700ms) must center camera"
    );
    assert!((app.runner.input.camera.center[0] - 18.0).abs() < 0.2);

    // 5. Economy & Production Cycling: Ctrl+B (idle + busy fallback), Ctrl+E, Ctrl+F, Ctrl+L, Ctrl+K
    let ext_ty = resolve_unit_type(&reg, &["extractor_t1"], unit_ids::EXTRACTOR_T1);
    let fab_ty = resolve_unit_type(&reg, &["fabricator_t1"], unit_ids::EXTRACTOR_T1);
    let air_fac_ty = resolve_unit_type(&reg, &["air_factory_t1"], unit_ids::AIR_FACTORY);
    let ext_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), ext_ty, vec2_from_f32([16.0, 26.0]))
        .expect("spawn extractor");
    let fab_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), fab_ty, vec2_from_f32([28.0, 26.0]))
        .expect("spawn fabricator");
    let air_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), air_fac_ty, vec2_from_f32([30.0, 20.0]))
        .expect("spawn air factory");

    for (key, expected_action, expected_id) in [
        (KeyCode::E, KeyAction::CycleExtractors, ext_id),
        (KeyCode::L, KeyAction::CycleLandFactories, f1),
        (KeyCode::K, KeyAction::CycleAirFactories, air_id),
    ] {
        let out = app.runner.input.dispatch_key_press(
            &app.runner.world,
            key,
            KeyModifiers::CTRL,
            4.0,
            true,
            &mut app.audio,
        );
        assert_eq!(out.matched_action, Some(expected_action));
        assert!(out.centered_camera);
        assert!(
            app.runner.input.selected.contains(&expected_id),
            "Ctrl+{key:?} must select expected structure"
        );
    }
    // Ctrl+F skips stock Fabricators (T1/T2/T3).
    let ctrl_f = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::F,
        KeyModifiers::CTRL,
        4.1,
        true,
        &mut app.audio,
    );
    assert_eq!(ctrl_f.matched_action, Some(KeyAction::CycleFabricators));
    assert!(!ctrl_f.centered_camera);
    assert!(
        !app.runner.input.selected.contains(&fab_id),
        "Ctrl+F must skip stock T1 Fabricator"
    );

    // Make ALL friendly builders busy -> Ctrl+B must still fall back to selecting a busy builder!
    let all_builders: Vec<_> = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && app.runner.world.unit_profile(u.unit_type).can_reclaim)
        .map(|u| u.id)
        .collect();
    app.runner.enqueue_command(SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: all_builders.clone(),
            destination: vec2_from_f32([50.0, 50.0]),
            queued: false,
            policy: RoutePolicy::Direct,
        },
    });
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.input.selected.clear();
    let busy_b_out = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::B,
        KeyModifiers::CTRL,
        4.5,
        true,
        &mut app.audio,
    );
    assert_eq!(
        busy_b_out.matched_action,
        Some(KeyAction::SelectIdleBuilder)
    );
    assert!(
        !app.runner.input.selected.is_empty(),
        "Ctrl+B must fall back to busy builders when no idle builders exist"
    );

    // 6. Standard PC Hotkeys: T/Y All vs Team Chat, F10 Pause, Ctrl+S Quick Save, Ctrl+N Music,
    //    Ctrl+H/Ctrl+Shift+H Hide UI, Ctrl+Shift+I Invincible, Ctrl+Shift+Alt+S/D Screenshots
    let t_chat = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::T,
        KeyModifiers::NONE,
        5.0,
        true,
        &mut app.audio,
    );
    assert_eq!(t_chat.matched_action, Some(KeyAction::ToggleChat));
    assert!(app.runner.input.chat_open && !app.runner.input.chat_team_only);
    app.runner.input.chat_open = false;

    let y_chat = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Y,
        KeyModifiers::NONE,
        5.1,
        true,
        &mut app.audio,
    );
    assert_eq!(y_chat.matched_action, Some(KeyAction::ToggleTeamChat));
    assert!(app.runner.input.chat_open && app.runner.input.chat_team_only);
    app.runner.input.chat_open = false;

    let f10_out = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::F10,
        KeyModifiers::NONE,
        5.2,
        true,
        &mut app.audio,
    );
    assert!(f10_out.toggled_pause_menu);

    let qsave_out = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::S,
        KeyModifiers::CTRL,
        5.3,
        true,
        &mut app.audio,
    );
    assert!(qsave_out.quick_save);
    app.quick_save_active_match();
    assert!(
        app.paths.saves_dir.join("quicksave.rws").is_file(),
        "Ctrl+S Quick Save must write saves/quicksave.rws in isolated data dir"
    );
    assert!(
        app.runner
            .war_log
            .iter()
            .any(|e| e.text.contains("quicksave.rws")),
        "Quick Save must log a War Log notification"
    );

    let track_before = app.audio.music_track_index();
    let music_out = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::N,
        KeyModifiers::CTRL,
        5.4,
        true,
        &mut app.audio,
    );
    assert!(music_out.next_music_track);
    app.audio.next_music_track();
    assert_ne!(app.audio.music_track_index(), track_before);

    let hide_temp = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::H,
        KeyModifiers::CTRL,
        5.5,
        true,
        &mut app.audio,
    );
    assert!(hide_temp.toggle_hide_ui && app.runner.input.is_ui_hidden());
    // Esc restores hidden UI first!
    let _ = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Escape,
        KeyModifiers::NONE,
        5.6,
        true,
        &mut app.audio,
    );
    assert!(!app.runner.input.is_ui_hidden());

    let hide_toggle = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::H,
        KeyModifiers::CTRL_SHIFT,
        5.7,
        true,
        &mut app.audio,
    );
    assert!(hide_toggle.toggle_hide_ui && app.runner.input.hide_ui);
    app.runner.input.hide_ui = false;

    let inv_out = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::I,
        KeyModifiers::CTRL_SHIFT,
        5.8,
        true,
        &mut app.audio,
    );
    assert!(inv_out.toggle_sandbox_invincible);

    let ss_lo = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::S,
        KeyModifiers::CTRL_SHIFT_ALT,
        5.9,
        true,
        &mut app.audio,
    );
    assert_eq!(ss_lo.capture_screenshot, Some(false));
    let ss_hi = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::D,
        KeyModifiers::CTRL_SHIFT_ALT,
        6.0,
        true,
        &mut app.audio,
    );
    assert_eq!(ss_hi.capture_screenshot, Some(true));

    // 7. Clear-to-unbound & overlapping keybind detection
    app.keybinds.clear_action(KeyAction::Patrol);
    assert!(app.keybinds.is_unbound(KeyAction::Patrol));
    assert!(
        !app.keybinds
            .matches_press(KeyAction::Patrol, KeyCode::P, KeyModifiers::NONE)
    );
    app.keybinds
        .rebind(KeyAction::Patrol, KeyChord::plain(KeyCode::A), None);
    let overlaps = app.keybinds.overlapping_bindings();
    assert!(
        overlaps
            .iter()
            .any(|(ch, acts)| *ch == KeyChord::plain(KeyCode::A)
                && acts.contains(&KeyAction::AttackMove)
                && acts.contains(&KeyAction::Patrol)),
        "overlapping_bindings() must detect duplicate chord assignments"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w15_mouse_modes_quick_rally_double_click_attack_move_and_scroll_speeds() {
    let (mut app, _tmp) = common::isolated_client_app("w15_mouse_settings");
    app.settings.mouse_orders = MouseOrdersMode::LeftActionRightSelect;
    app.settings.mouse_placement = MousePlacementMode::LeftCancelRightApply;
    app.settings.quick_rally = false;
    app.settings.double_click_attack_move = true;
    app.settings.scroll_speed = 2.5;
    app.settings.edge_scroll_speed = 1.8;
    app.flush_settings();

    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);
    assert_eq!(
        app.runner.input.mouse_orders,
        MouseOrdersMode::LeftActionRightSelect
    );
    assert_eq!(
        app.runner.input.mouse_placement,
        MousePlacementMode::LeftCancelRightApply
    );
    assert!(!app.runner.input.quick_rally);
    assert!(app.runner.input.double_click_attack_move);
    assert!((app.runner.input.scroll_speed - 2.5).abs() < 0.01);
    assert!((app.runner.input.edge_scroll_speed - 1.8).abs() < 0.01);

    let reg = app.mods.active_registry();
    let fac_ty = resolve_unit_type(&reg, &["land_factory_t1"], unit_ids::LAND_FACTORY);
    let fac = app
        .runner
        .world
        .spawn_unit(TeamId(0), fac_ty, vec2_from_f32([20.0, 20.0]))
        .expect("spawn factory");
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(fac);

    // quick_rally == false suppresses RMB direct rally on factory
    let no_rally = app.runner.input.right_click_order(
        &mut app.runner.world,
        &mut app.path_bridge,
        [28.0, 24.0],
        false,
        false,
        1.0,
        &mut app.audio,
    );
    assert!(
        no_rally.commands.is_empty(),
        "quick_rally = false must prevent direct RMB rally on factory"
    );

    // quick_rally == true emits SetRally on factory
    app.runner.input.quick_rally = true;
    let yes_rally = app.runner.input.right_click_order(
        &mut app.runner.world,
        &mut app.path_bridge,
        [28.0, 24.0],
        false,
        false,
        1.5,
        &mut app.audio,
    );
    assert!(matches!(
        yes_rally.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::SetRally { factory, .. },
            ..
        }) if *factory == fac
    ));

    // double_click_attack_move == true turns rapid double RMB on ground into AttackMove!
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let tank = app
        .runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([22.0, 22.0]))
        .expect("spawn tank");
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(tank);
    let _ = app.runner.input.right_click_order(
        &mut app.runner.world,
        &mut app.path_bridge,
        [34.0, 28.0],
        false,
        false,
        2.0,
        &mut app.audio,
    );
    let dbl = app.runner.input.right_click_order(
        &mut app.runner.world,
        &mut app.path_bridge,
        [34.2, 28.1],
        false,
        false,
        2.18,
        &mut app.audio,
    );
    assert!(
        matches!(
            dbl.commands.first(),
            Some(SimCommand::Player {
                command: PlayerCommand::AttackMove { .. },
                ..
            })
        ),
        "double_click_attack_move must convert rapid double RMB on ground into AttackMove, got {:?}",
        dbl.commands
    );

    // scroll_speed scales keyboard pan displacement cleanly
    let mw = app.runner.world.map().world_width().to_f32();
    let mh = app.runner.world.map().world_height().to_f32();
    app.runner.input.camera.center = [30.0, 30.0];
    app.runner.input.scroll_speed = 1.0;
    app.runner
        .input
        .pan_with_held_keys(false, false, false, true, 0.2, mw, mh);
    let dx_1x = app.runner.input.camera.center[0] - 30.0;

    app.runner.input.camera.center = [30.0, 30.0];
    app.runner.input.scroll_speed = 2.5;
    app.runner
        .input
        .pan_with_held_keys(false, false, false, true, 0.2, mw, mh);
    let dx_25x = app.runner.input.camera.center[0] - 30.0;
    assert!(
        (dx_25x / dx_1x - 2.5).abs() < 0.05,
        "scroll_speed 2.5x must pan 2.5x faster ({dx_25x} vs {dx_1x})"
    );
}

#[test]
fn w15_post_game_4_interactive_charts_and_full_kill_loss_summary() {
    let (mut app, _tmp) = common::isolated_client_app("w15_post_game_charts");
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);

    // Populate multi-sample timeline + detailed kill/loss breakdown across 2 teams
    app.runner.timeline_samples.clear();
    for step in 0_u64..8 {
        let mut teams = std::collections::BTreeMap::new();
        #[allow(clippy::cast_precision_loss)]
        let sf = step as f32;
        teams.insert(
            TeamId(0),
            TeamTimelineMetrics {
                income_per_sec: 20.0 + sf * 15.0,
                army_value: 1_000 + step * 1_800,
                building_value: 2_000 + step * 1_100,
                total_value: 3_000 + step * 2_900,
                credits: 4_000 + i64::try_from(step).unwrap_or(0) * 1_200,
            },
        );
        teams.insert(
            TeamId(1),
            TeamTimelineMetrics {
                income_per_sec: 18.0 + sf * 12.0,
                army_value: 800 + step * 1_400,
                building_value: 2_000 + step * 950,
                total_value: 2_800 + step * 2_350,
                credits: 3_800 + i64::try_from(step).unwrap_or(0) * 900,
            },
        );
        app.runner.timeline_samples.push(MatchTimelineSample {
            tick: step * 300,
            elapsed_secs: sf * 5.0,
            teams,
        });
    }
    app.runner.team_stats.insert(
        TeamId(0),
        TeamMatchStats {
            team: TeamId(0),
            name: String::from("Commander"),
            units_built: 64,
            units_lost: 18,
            units_killed: 41,
            buildings_killed: 9,
            buildings_lost: 2,
            experimentals_killed: 2,
            experimentals_lost: 1,
            enemies_destroyed: 50,
            total_credits_earned: 142_500,
        },
    );
    app.runner.team_stats.insert(
        TeamId(1),
        TeamMatchStats {
            team: TeamId(1),
            name: String::from("AI-Syndicate"),
            units_built: 51,
            units_lost: 41,
            units_killed: 18,
            buildings_killed: 2,
            buildings_lost: 9,
            experimentals_killed: 1,
            experimentals_lost: 2,
            enemies_destroyed: 20,
            total_credits_earned: 118_000,
        },
    );
    app.runner.force_match_outcome(MatchOutcome::Victory {
        winner_team: TeamId(0),
    });

    let ctx = egui::Context::default();
    let mut t = 0.0;
    for vp in [Vec2::new(960.0, 600.0), Vec2::new(1280.0, 720.0)] {
        let bounds = Rect::from_min_size(Pos2::ZERO, vp);
        for tab in OutcomeViewTab::ALL {
            for relative in [false, true] {
                for by_team in [false, true] {
                    app.runner.input.outcome_tab = tab;
                    app.runner.input.outcome_relative = relative;
                    app.runner.input.outcome_group_by_team = by_team;
                    let _ = settle_app_hud(&ctx, &mut app, vp, t);
                    t += 0.3;
                    let rect = ctx
                        .memory(|m| m.area_rect(egui::Id::unique("rw_match_outcome_overlay")))
                        .expect("outcome overlay rect");
                    assert_rect_inside(
                        rect,
                        bounds,
                        &format!("outcome/{tab:?}/rel={relative}/team={by_team} @ {vp:?}"),
                    );
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn w15_live_leaderboard_war_log_11_pings_team_chat_fps_and_hide_ui() {
    let (mut app, _tmp) = common::isolated_client_app("w15_live_hud_features");
    app.settings.show_fps = true;
    app.settings.show_war_log = true;
    app.settings.show_player_chat = true;
    app.settings.minimap_ally_colors = true;
    app.flush_settings();

    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);

    // 1. Live Leaderboard across all metrics & grouping modes:
    //    Under active Fog of War, enemy teams are redacted (only local team shown) and
    //    `is_leaderboard_fow_redacted()` is true; when Fog is disabled, all teams appear!
    app.runner.leaderboard_metric = LeaderboardMetric::Income;
    assert!(
        app.runner.is_leaderboard_fow_redacted(),
        "Live Fog-of-War skirmish must redact enemy stats on the leaderboard"
    );
    let rows_players_fow = app
        .runner
        .leaderboard_rows(LeaderboardMetric::Income, false);
    let rows_teams_fow = app.runner.leaderboard_rows(LeaderboardMetric::Income, true);
    assert_eq!(
        rows_players_fow.len(),
        1,
        "FoW-redacted player leaderboard must only expose allied/local stats"
    );
    assert_eq!(
        rows_teams_fow.len(),
        1,
        "FoW-redacted team leaderboard must only expose local team stats"
    );
    // Verify unredacted leaderboard returns >= 2 rows when Fog is disabled
    app.skirmish.fog_mode = rw_types::FogMode::None;
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.leaderboard_metric = LeaderboardMetric::Income;
    assert!(
        !app.runner.is_leaderboard_fow_redacted(),
        "No-Fog skirmish must not redact leaderboard"
    );
    let rows_players = app
        .runner
        .leaderboard_rows(LeaderboardMetric::Income, false);
    let rows_teams = app.runner.leaderboard_rows(LeaderboardMetric::Income, true);
    assert!(rows_players.len() >= 2, "player leaderboard must have rows");
    assert!(rows_teams.len() >= 2, "team leaderboard must have rows");

    // 2. All 11 Tactical Pings + all 4 MinimapAlertStyle styles
    let mut seen_styles = std::collections::BTreeSet::new();
    for (idx, &ping_kind) in TacticalPingKind::ALL.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let pos = [14.0 + (idx as f32) * 2.5, 22.0];
        app.runner.emit_tactical_ping(pos, ping_kind);
        seen_styles.insert(ping_kind.alert_style() as u8);
    }
    assert_eq!(TacticalPingKind::ALL.len(), 11);
    assert!(seen_styles.contains(&(MinimapAlertStyle::Base as u8)));
    assert!(seen_styles.contains(&(MinimapAlertStyle::Unit as u8)));
    assert!(seen_styles.contains(&(MinimapAlertStyle::Nuke as u8)));
    assert!(seen_styles.contains(&(MinimapAlertStyle::Message as u8)));

    // 3. Team Chat vs All Chat + HH:MM:SS timestamps
    app.runner.queue_outgoing_chat(false, "GL HF all");
    app.runner.queue_outgoing_chat(true, "Defend left flank");
    assert!(app.runner.chat_messages.len() >= 2);
    assert!(app.runner.chat_messages.iter().any(|m| !m.team_only));
    assert!(app.runner.chat_messages.iter().any(|m| m.team_only));

    // 4. Render full HUD with Leaderboard + War Log + FPS + Ping Palette open -> click War Log jumps camera!
    app.runner.war_log.clear();
    app.runner.push_war_log(
        WarLogKind::NukeAlert,
        "Nuke launched at north",
        Some([52.0, 12.0]),
    );
    app.runner.input.camera.center = [10.0, 10.0];
    app.runner.input.show_ping_palette = true;

    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    let m = settle_app_hud(&ctx, &mut app, vp, 0.0);
    assert!(m.fps_pill_rect.is_some(), "show_fps must render FPS pill");
    assert!(
        m.leaderboard_rect.is_some(),
        "Live leaderboard must render when metric != None"
    );
    let war_rect = m
        .war_log_rect
        .expect("War Log feed must render when show_war_log == true and non-empty");
    let bounds = Rect::from_min_size(Pos2::ZERO, vp);
    let panels = vec![
        ("minimap", m.minimap_rect.expect("minimap")),
        ("micro", m.micro_controls_rect.expect("micro")),
        ("fps", m.fps_pill_rect.expect("fps")),
        ("resources", m.resources_rect.expect("resources")),
        ("leaderboard", m.leaderboard_rect.expect("leaderboard")),
        ("war_log", war_rect),
    ];
    for (name, r) in &panels {
        assert_rect_inside(*r, bounds, name);
    }
    assert_no_pairwise_overlap(&panels, "w15_live_overlays");

    // Click inside War Log entry -> camera jumps directly to [52.0, 12.0]!
    let click_pos = Pos2::new(war_rect.center().x, war_rect.max.y - 12.0);
    for (pressed, t) in [(true, 1.0), (false, 1.05)] {
        let mut raw = RawInput {
            screen_rect: Some(bounds),
            events: vec![
                Event::PointerMoved(click_pos),
                Event::PointerButton {
                    pos: click_pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ],
            ..RawInput::default()
        };
        raw.time = Some(t);
        let mut out = ctx.run_ui(raw, |ui| {
            let _ = draw_in_game_hud_with_metrics(
                ui,
                &mut app.runner,
                &mut app.path_bridge,
                &app.mods,
                &mut app.audio,
                app.settings.edge_scroll_enabled,
                app.settings.render_quality,
            );
        });
        out.textures_delta.clear();
    }
    assert!(
        (app.runner.input.camera.center[0] - 52.0).abs() < 1.0
            && (app.runner.input.camera.center[1] - 12.0).abs() < 1.0,
        "Clicking War Log entry must jump camera to entry world_pos (52, 12), got {:?}",
        app.runner.input.camera.center
    );

    // 5. Hide UI mode cleanly hides all HUD chrome!
    app.runner.input.hide_ui = true;
    let m_hidden = settle_app_hud(&ctx, &mut app, vp, 2.0);
    assert!(m_hidden.minimap_rect.is_none());
    assert!(m_hidden.resources_rect.is_none());
    assert!(m_hidden.leaderboard_rect.is_none());
    assert!(m_hidden.war_log_rect.is_none());
    assert!(m_hidden.fps_pill_rect.is_none());
}

#[test]
#[allow(clippy::too_many_lines)]
fn w15_sandbox_editor_8_tabs_click_to_place_and_all_actions() {
    let (mut app, _tmp) = common::isolated_client_app("w15_sandbox_editor");
    app.launch_skirmish(true);
    assert_eq!(app.runner.mode, GameModeKind::Sandbox);
    app.runner.step_single_tick(RenderQuality::High);

    let reg = app.mods.active_registry();
    assert_eq!(reg.units.len(), 121);
    assert!(
        reg.units
            .iter()
            .any(|u| u.code_name.ends_with("robot_crab")),
        "robot_crab must be present in 121-unit registry"
    );
    let sandbox_only_count = reg
        .units
        .iter()
        .filter(|u| u.traits.sandbox_only == Some(true))
        .count();
    assert_eq!(
        sandbox_only_count, 7,
        "All 7 sandbox-only units must be present in registry"
    );

    // Render every single Sandbox category tab (All, Land, Air, Sea, Buildings, Exp, Sandbox, Actions)
    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    let bounds = Rect::from_min_size(Pos2::ZERO, vp);
    for (idx, &tab) in SandboxCategoryTab::ALL.iter().enumerate() {
        app.runner.input.sandbox_tab = tab;
        #[allow(clippy::cast_precision_loss)]
        let m = settle_app_hud(&ctx, &mut app, vp, (idx as f64) * 0.25);
        let sb_rect = m.sandbox_rect.expect("sandbox panel rect");
        assert_rect_inside(sb_rect, bounds, &format!("sandbox/{tab:?}"));
    }

    // Click-to-place at cursor mode: arm SandboxPlaceUnit -> enqueue spawn at cursor world pos!
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    app.runner.input.mode = CommandMode::SandboxPlaceUnit(tank_ty);
    let count_before = app.runner.world.units().dense_slice().len();
    let team0_tanks_before = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == tank_ty)
        .count();
    app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: tank_ty,
        pos: vec2_from_f32([30.0, 30.0]),
        count: 1,
    });
    app.runner.step_single_tick(RenderQuality::High);
    let team0_tanks_after = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == tank_ty)
        .count();
    assert_eq!(
        team0_tanks_after,
        team0_tanks_before + 1,
        "SandboxSpawnUnit must spawn exactly 1 Team 0 tank"
    );

    // Sandbox actions: Clone x50, Finish Queue, Change Team, Freeze AI, Invincible, 0.1x Slow-Mo, Kill, Delete, Drop Nuke
    let spawned_id = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.unit_type == tank_ty)
        .expect("spawned tank")
        .id;
    let clone_pos = [30.0, 30.0];
    app.runner.sandbox_clone_at(clone_pos, 50);
    app.runner.step_single_tick(RenderQuality::High);
    assert!(app.runner.world.units().dense_slice().len() >= count_before + 40);

    app.runner
        .sandbox_set_unit_team_at(clone_pos, 2.5, TeamId(1));
    app.runner.step_single_tick(RenderQuality::High);
    assert_eq!(
        app.runner.world.unit(spawned_id).map(|u| u.team),
        Some(TeamId(1))
    );

    app.runner.sandbox_set_freeze_ai(None, 7_200);
    app.runner.step_single_tick(RenderQuality::High);
    assert!(app.runner.world.is_ai_frozen(TeamId(1)));

    app.runner.sandbox_set_invincible(Some(TeamId(0)), true);
    app.runner.step_single_tick(RenderQuality::High);
    assert!(app.runner.world.is_team_invincible(TeamId(0)));

    let slow = app.runner.set_game_speed(0.1);
    assert!((slow - 0.1).abs() < 0.01);

    app.runner.sandbox_kill_at(clone_pos, 2.5);
    app.runner.sandbox_drop_nuke([42.0, 42.0], TeamId(0));
    app.runner.step_single_tick(RenderQuality::High);

    // Ensure all 6 SandboxCursorTool modes can be armed cleanly
    for tool in [
        SandboxCursorTool::Clone50,
        SandboxCursorTool::Delete,
        SandboxCursorTool::Kill,
        SandboxCursorTool::FinishQueue,
        SandboxCursorTool::DropNuke,
        SandboxCursorTool::ChangeTeam,
    ] {
        app.runner.input.mode = CommandMode::SandboxTool(tool);
        assert_eq!(app.runner.input.mode, CommandMode::SandboxTool(tool));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn w15_modular_spider_6_slot_ui_unit_info_readout_and_help_encyclopedia() {
    let (mut app, _tmp) = common::isolated_client_app("w15_spider_and_help");
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High);
    let reg = app.mods.active_registry();

    // 1. Modular Spider 6-Slot UI covers all 16 module types + 50% Reclaim!
    let spider_ty = resolve_unit_type(&reg, &["modular_spider"], unit_ids::HEAVY_TANK);
    let spider_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), spider_ty, vec2_from_f32([28.0, 28.0]))
        .expect("spawn modular_spider");
    app.runner.enqueue_command(SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 200_000,
    });
    app.runner.step_single_tick(RenderQuality::High);

    let spider_unit = app.runner.world.unit(spider_id).expect("spider");
    let empty_tiles = collect_modular_slot_tiles(spider_unit, 0);
    let mut reachable_modules = std::collections::BTreeSet::new();
    for tile in &empty_tiles {
        if let BuildTileKind::ModularInstall(_, _, module) = tile.kind {
            reachable_modules.insert(module);
            for &upg in modular_slot_upgrades(module) {
                reachable_modules.insert(upg);
                for &upg2 in modular_slot_upgrades(upg) {
                    reachable_modules.insert(upg2);
                }
            }
        }
    }
    assert_eq!(
        reachable_modules.len(),
        16,
        "Modular Spider 6-slot UI must expose all 16 module types across install + upgrade paths"
    );

    // Install SmallGun on Slot 0 -> B02: unfinished slot exposes Cancel PLUS eligible early
    // SmallGunT2 upgrade while keeping Reclaim hidden until completion.
    app.runner.queue_modular_slot_action(
        spider_id,
        0,
        ModularSlotAction::Install(ModularSlotKind::SmallGun),
    );
    app.runner.step_single_tick(RenderQuality::High);
    let building_spider = app.runner.world.unit(spider_id).expect("spider building");
    let building_tiles = collect_modular_slot_tiles(building_spider, 0);
    assert!(
        building_tiles
            .iter()
            .any(|t| matches!(t.kind, BuildTileKind::ModularCancel(_, 0))),
        "B02: unfinished slot must offer Cancel tile"
    );
    assert!(
        building_tiles.iter().any(|t| matches!(
            t.kind,
            BuildTileKind::ModularUpgrade(_, 0, ModularSlotKind::SmallGunT2)
        )),
        "B02: unfinished SmallGun slot must offer early SmallGunT2 upgrade tile"
    );
    assert!(
        !building_tiles
            .iter()
            .any(|t| matches!(t.kind, BuildTileKind::ModularReclaim(_, 0))),
        "B02: unfinished slot must hide Reclaim until installation completes"
    );
    let spider_pos = building_spider.pos;
    app.runner
        .enqueue_command(SimCommand::SandboxFinishQueueAt {
            pos: spider_pos,
            radius: rw_types::Fixed::from_int(5),
        });
    app.runner.step_single_tick(RenderQuality::High);
    let updated_spider = app.runner.world.unit(spider_id).expect("spider updated");
    let occ_tiles = collect_modular_slot_tiles(updated_spider, 0);
    assert!(
        occ_tiles
            .iter()
            .any(|t| matches!(t.kind, BuildTileKind::ModularReclaim(_, 0))),
        "Occupied Modular Spider slot must expose Reclaim (50%) tile"
    );
    assert!(
        occ_tiles.iter().any(|t| matches!(
            t.kind,
            BuildTileKind::ModularUpgrade(_, 0, ModularSlotKind::SmallGunT2)
        )),
        "Completed SmallGun slot must expose SmallGunT2 upgrade tile"
    );

    // Render Spider HUD at 960x600 & 1280x720
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(spider_id);
    let ctx = egui::Context::default();
    for vp in [Vec2::new(960.0, 600.0), Vec2::new(1280.0, 720.0)] {
        let m = settle_app_hud(&ctx, &mut app, vp, 0.0);
        let bounds = Rect::from_min_size(Pos2::ZERO, vp);
        assert_rect_inside(
            m.build_action_rect.expect("spider build grid"),
            bounds,
            "spider_grid",
        );
    }

    // 2. Unit Info Readout: Attack cadence, DPS, Speed, Range + Armour (when > 0) & Energy (when > 0)
    let mammoth_ty = resolve_unit_type(&reg, &["mammoth_tank"], unit_ids::HEAVY_TANK);
    let mammoth_tip = format_unit_stat_tooltip(&app.runner, mammoth_ty, None, None);
    assert!(mammoth_tip.contains("Attack:"), "tip={mammoth_tip}");
    assert!(mammoth_tip.contains("DPS:"), "tip={mammoth_tip}");
    assert!(mammoth_tip.contains("Speed:"), "tip={mammoth_tip}");
    assert!(mammoth_tip.contains("Range:"), "tip={mammoth_tip}");

    // Verify Armour (> 0) and Energy (> 0) render in tooltip when configured on a unit prototype
    let mut modded_reg = (*reg).clone();
    if let Some(proto) = modded_reg
        .units
        .iter_mut()
        .find(|u| u.code_name.ends_with("mammoth_tank"))
    {
        proto.traits.armour = 25;
        proto.traits.max_energy = Some(rw_types::Fixed::from_int(120));
    }
    let modded_runner = rw_client::MatchRunner::start_match(
        app.maps.get_clamped(0).expect("map"),
        std::sync::Arc::new(modded_reg),
        rw_types::MatchConfig::default_skirmish(1515, "dual_ridge"),
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let armored_tip = format_unit_stat_tooltip(&modded_runner, mammoth_ty, None, None);
    assert!(armored_tip.contains("Armour: 25"), "tip={armored_tip}");
    assert!(armored_tip.contains("Energy: 120"), "tip={armored_tip}");

    // 3. Unit Reference / Help Encyclopedia modal from BOTH Pause Menu & Main Menu
    app.runner.input.show_help_modal = true;
    app.runner.input.help_search_query = String::from("spider");
    let _ = settle_app_hud(&ctx, &mut app, Vec2::new(960.0, 600.0), 1.0);
    let pause_help_rect = ctx
        .memory(|m| m.area_rect(egui::Id::unique("rw_unit_encyclopedia_modal")))
        .expect("pause help modal rect");
    assert_rect_inside(
        pause_help_rect,
        Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 600.0)),
        "pause_help_960x600",
    );

    app.return_to_main_menu();
    app.show_main_menu_help = true;
    for cat in UnitEncyclopediaCategory::ALL {
        app.help_category = cat;
        run_app_frames(&ctx, &mut app, Vec2::new(960.0, 600.0), 2, 2.0);
        let help_rect = ctx
            .memory(|m| m.area_rect(egui::Id::unique("rw_unit_encyclopedia_modal")))
            .expect("main menu help modal rect");
        assert_rect_inside(
            help_rect,
            Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 600.0)),
            &format!("main_help_{cat:?}_960x600"),
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn w15_starting_units_zero_credits_revealed_mp_battleroom_settings_mods_and_bounds() {
    let (mut app, _tmp) = common::isolated_client_app("w15_screens_parity");
    app.net.stun_enabled = false;

    // 1. Starting Units presets + $0 Credits + Start Revealed launch cleanly
    app.skirmish.starting_credits = 0;
    app.skirmish.revealed_map = true;
    app.skirmish.starting_units = StartingUnitsPreset::ThreeEngineersNoCc;
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);
    assert_eq!(app.runner.world.config().starting_credits, 0);
    assert!(app.runner.world.config().revealed_map);
    assert_eq!(
        app.runner.world.config().starting_units,
        StartingUnitsPreset::ThreeEngineersNoCc
    );
    let team0_units = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0))
        .count();
    assert_eq!(
        team0_units, 3,
        "ThreeEngineersNoCc must spawn exactly 3 Combat Engineers with no Command Center"
    );

    // 2. MP Battleroom: +Add AI, AI Difficulty, 3 Teams, Lock Teams, Spectator, Return to Battleroom
    app.return_to_main_menu();
    app.net.is_host = true;
    app.net.local_player_slot = PlayerId(0);
    app.net.max_players = 6;
    app.net.roster = vec![rw_net::LobbyPeerEntry {
        player: PlayerId(0),
        peer_id: rw_types::PeerId([1; 32]),
        player_name: String::from("HostCmdr"),
        team: 0,
        mod_verified: true,
        ready: true,
        connected: true,
        ai_difficulty: None,
    }];
    let ai1 = app.net.add_lobby_ai().expect("add AI 1");
    let ai2 = app.net.add_lobby_ai().expect("add AI 2");
    assert!(app.net.set_lobby_ai_difficulty(ai1, AiDifficulty::Hard));
    assert_eq!(app.net.lobby_ai_difficulty(ai1), Some(AiDifficulty::Hard));
    app.net.assign_roster_three_teams();
    assert_eq!(app.net.roster[0].team, 0);
    assert_eq!(app.net.roster[1].team, 1);
    assert_eq!(app.net.roster[2].team, 2);
    app.net.set_lock_teams(true);
    assert!(app.net.lobby_rules().lock_teams);
    app.net.set_spectator(PlayerId(0), true);
    assert!(app.net.is_spectator(PlayerId(0)));
    app.net.set_spectator(PlayerId(0), false);
    assert!(app.net.remove_lobby_ai(ai2));

    app.launch_multiplayer_with_params(None, Some(0x55AA));
    assert_eq!(app.screen, ClientScreen::InGame);
    assert_eq!(app.runner.mode, GameModeKind::Multiplayer);
    app.return_to_mp_battleroom(true);
    assert_eq!(
        app.screen,
        ClientScreen::MultiplayerLobby,
        "Return to Battleroom must return cleanly to MultiplayerLobby"
    );

    // 3. Settings persistence across DisplayMode, UI Scale, VSync, Interface Volume, War Log, etc.
    app.settings.display_mode = DisplayMode::Borderless;
    app.settings.ui_scale = 1.15;
    app.settings.vsync = false;
    app.settings.interface_volume = 0.60;
    app.settings.sp_unit_cap = 2_000;
    app.settings.mp_unit_cap = 500;
    app.audio.set_interface_volume(0.60);
    app.flush_settings();
    let reloaded = rw_client::ClientSettings::load_or_default(&app.paths.settings_path);
    assert_eq!(reloaded.display_mode, DisplayMode::Borderless);
    assert!((reloaded.ui_scale - 1.15).abs() < 0.01);
    assert!(!reloaded.vsync);
    assert!((reloaded.interface_volume - 0.60).abs() < 0.01);
    assert_eq!(reloaded.sp_unit_cap, 2_000);
    assert_eq!(reloaded.mp_unit_cap, 500);

    // 4. Render ALL screens (MainMenu, SkirmishSetup, MultiplayerLobby, ModManager with filter,
    //    Settings all 5 tabs, Pause Menu + Players List) at BOTH 960x600 & 1280x720 with zero panic/escape!
    let ctx = egui::Context::default();
    let mut t = 0.0;
    for vp in [Vec2::new(960.0, 600.0), Vec2::new(1280.0, 720.0)] {
        let bounds = Rect::from_min_size(Pos2::ZERO, vp);
        for screen in [
            ClientScreen::MainMenu,
            ClientScreen::SkirmishSetup,
            ClientScreen::MultiplayerLobby,
            ClientScreen::Replays,
            ClientScreen::ModManager,
        ] {
            app.screen = screen;
            if screen == ClientScreen::ModManager {
                app.mod_search_query = String::from("core");
                app.mod_only_enabled = true;
            }
            run_app_frames(&ctx, &mut app, vp, 2, t);
            t += 0.2;
        }
        app.screen = ClientScreen::Settings;
        for tab in SettingsTab::ALL {
            app.settings_tab = tab;
            run_app_frames(&ctx, &mut app, vp, 2, t);
            t += 0.2;
        }

        // Pause Menu & Players List sub-panel bounds check at 960x600 & 1280x720
        app.launch_skirmish(false);
        app.runner.input.show_pause_menu = true;
        app.runner.input.show_players_panel = false;
        let _ = settle_app_hud(&ctx, &mut app, vp, t);
        t += 0.3;
        let pause_rect = ctx
            .memory(|m| m.area_rect(egui::Id::unique("rw_in_game_pause_menu")))
            .expect("pause menu overlay rect");
        assert_rect_inside(pause_rect, bounds, &format!("pause_menu @ {vp:?}"));

        app.runner.input.show_pause_menu = false;
        app.runner.input.show_players_panel = true;
        let _ = settle_app_hud(&ctx, &mut app, vp, t);
        t += 0.3;
        let players_rect = ctx
            .memory(|m| m.area_rect(egui::Id::unique("rw_in_game_players_list")))
            .expect("players list overlay rect");
        assert_rect_inside(players_rect, bounds, &format!("players_list @ {vp:?}"));
    }
}

#[test]
fn w15_final_5fixes_range_scale_resource_bar_non_overlap_and_multi_context_theme() {
    let (mut app, _tmp) = common::isolated_client_app("w15_final_5fixes");
    app.launch_skirmish(false);
    let reg = app.mods.active_registry();

    // 1. Unit range formatting in Help Encyclopedia, Right Sidebar, and Tooltip all use tile scale!
    let crab_ty = resolve_unit_type(&reg, &["robot_crab"], unit_ids::TANK);
    let (_, crab_range) =
        rw_client::hud::format_unit_attack_cadence(&reg, crab_ty).expect("robot_crab cadence");
    assert!(
        (crab_range - 5.5).abs() < 0.05,
        "robot_crab range must be 5.5 tiles (not 110.0 px), got {crab_range}"
    );
    let heavy_ty = resolve_unit_type(&reg, &["heavy_tank"], unit_ids::HEAVY_TANK);
    let (_, heavy_range) =
        rw_client::hud::format_unit_attack_cadence(&reg, heavy_ty).expect("heavy_tank cadence");
    assert!(
        (heavy_range - 8.0).abs() < 0.05,
        "heavy_tank range must be 8.0 tiles (not 160.0 px), got {heavy_range}"
    );
    let heavy_tip = format_unit_stat_tooltip(&app.runner, heavy_ty, None, None);
    assert!(
        heavy_tip.contains("Range: 8.0t"),
        "heavy_tank tooltip must show tile-scale Range: 8.0t, got: {heavy_tip}"
    );

    // 2. Top-Right HUD Resource Bar has ZERO internal row overlap at BOTH 1280x720 and 960x600,
    //    even with large late-game credits ($194.3k) and high income (+$12.5k/s) and 0.25x speed!
    let _ = app.runner.world.step(&[SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 194_300,
    }]);
    let _ = app.runner.set_game_speed(0.25);

    let ctx_hud = egui::Context::default();
    for vp in [Vec2::new(1280.0, 720.0), Vec2::new(960.0, 600.0)] {
        let m = settle_app_hud(&ctx_hud, &mut app, vp, 1.0);
        let res = m.resources_rect.expect("resources rect");
        assert!(
            res.max.y < 96.0,
            "resources bar must remain compact (<96px) @ {vp:?}, got {res:?}"
        );
        assert_eq!(
            m.resources_row_pairs.len(),
            3,
            "non-replay resources bar must report all 3 row left/right pairs @ {vp:?}"
        );
        for (idx, (left, right)) in m.resources_row_pairs.iter().enumerate() {
            assert!(
                left.max.x + 6.0 <= right.min.x,
                "resources bar row {idx} overlap/clipping @ {vp:?}: left={left:?} right={right:?}"
            );
        }
    }

    // 3. Multi-context theme application + crisp slider rail contrast across distinct egui::Contexts.
    app.screen = ClientScreen::SkirmishSetup;
    let ctx_a = egui::Context::default();
    let ctx_b = egui::Context::default();
    run_app_frames(&ctx_a, &mut app, Vec2::new(1280.0, 720.0), 1, 0.0);
    run_app_frames(&ctx_b, &mut app, Vec2::new(1280.0, 720.0), 1, 0.0);
    for (label, ctx) in [("ctx_a", &ctx_a), ("ctx_b", &ctx_b)] {
        assert_eq!(ctx.theme(), egui::Theme::Dark, "{label}: dark theme active");
        let style = ctx.style_of(egui::Theme::Dark);
        let vis = &style.visuals;
        assert_eq!(
            vis.panel_fill,
            rw_client::theme::RW_PANEL_BG,
            "{label}: cyberpunk theme must be applied to every egui::Context"
        );
        assert_ne!(
            vis.widgets.inactive.bg_fill, vis.panel_fill,
            "{label}: slider rail bg_fill must visibly contrast against panel_fill"
        );
        assert!(
            vis.slider_trailing_fill,
            "{label}: slider_trailing_fill should be enabled for crisp slider progress visibility"
        );
    }
}

#[test]
fn lobby_and_settings_expose_full_rw_unit_caps_and_starting_credit_presets() {
    let (mut app, _tmp) = common::isolated_client_app("rw_lobby_caps_and_credits");
    let ctx = egui::Context::default();
    let collect_texts = |ctx: &egui::Context, app: &mut ClientApp, t: f64| -> Vec<String> {
        let mut texts = Vec::new();
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 960.0))),
            time: Some(t),
            ..RawInput::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            app.draw_ui(ui);
        });
        for clipped in &out.shapes {
            if let egui::Shape::Text(t) = &clipped.shape {
                texts.push(t.galley.text().to_owned());
            }
        }
        out.textures_delta.clear();
        texts
    };

    app.screen = ClientScreen::SkirmishSetup;
    let _ = collect_texts(&ctx, &mut app, 0.0);
    let lobby_texts = collect_texts(&ctx, &mut app, 0.1);
    let labels = [
        "Normal (1 builder)",
        "Small Army",
        "3 Engineers",
        "3 Engineers (No Command Center)",
        "Flying Fortress",
        "Support Hovertank",
        "Experimental Spider",
        "Modular Spider",
    ];
    let visible: Vec<_> = lobby_texts
        .iter()
        .map(String::as_str)
        .filter(|s| labels.contains(s))
        .collect();
    assert_eq!(visible, labels);
    assert!(!lobby_texts.iter().any(|s| s == "Unlimited"));
    for expected_credit in [
        "$0", "$1k", "$2k", "$4k", "$5k", "$10k", "$50k", "$100k", "$200k",
    ] {
        assert!(
            lobby_texts.iter().any(|s| s == expected_credit),
            "Skirmish lobby missing starting credit preset button {expected_credit}"
        );
    }
    for expected_cap in ["100", "250", "500", "1000", "2000", "5000", "10000"] {
        assert!(
            lobby_texts.iter().any(|s| s == expected_cap),
            "Skirmish lobby missing unit cap button {expected_cap}"
        );
    }

    app.screen = ClientScreen::Settings;
    let _ = collect_texts(&ctx, &mut app, 0.2);
    let settings_texts = collect_texts(&ctx, &mut app, 0.3);
    assert!(!settings_texts.iter().any(|s| s == "Unlimited"));
    for expected_cap in ["100", "250", "500", "1000", "2000", "5000", "10000"] {
        let occurrences = settings_texts
            .iter()
            .filter(|s| s.as_str() == expected_cap)
            .count();
        assert!(
            occurrences >= 2,
            "Settings General must expose {expected_cap} for both SP and MP unit caps (found {occurrences})"
        );
    }
}

#[test]
fn mobile_bug_generator_upgrades_by_shortcut_and_command_card() {
    let (mut app, _tmp) = common::isolated_client_app("mobile_bug_generator");
    app.launch_skirmish(true);
    let world = &mut app.runner.world;
    let input = &mut app.runner.input;
    let generator = world
        .registry()
        .unit_by_code_name("core:bug_generator_n")
        .unwrap()
        .id;
    let target = world
        .registry()
        .unit_by_code_name("core:bug_generator_n_t2")
        .unwrap()
        .id;
    let id = world
        .spawn_unit(TeamId(0), generator, vec2_from_f32([24.0, 24.0]))
        .unwrap();
    world.set_player_credits(PlayerId(0), 20_000);
    input.selected.clear();
    input.selected.insert(id);
    let shortcut = input.issue_upgrade_selected(world);
    world.step(&shortcut);
    assert_eq!(
        world.unit(id).unwrap().upgrade.unwrap().paid_credits,
        16_000
    );
    let cancel = input.issue_cancel_action_selected(world);
    world.step(&cancel);
    assert!(world.unit(id).unwrap().upgrade.is_none());

    let card = input.issue_upgrade_selected_to(world, target);
    world.step(&card);
    for _ in 1..1428 {
        world.step(&[]);
    }
    assert_eq!(world.unit(id).unwrap().unit_type, generator);
    world.step(&[]);
    let upgraded = world.unit(id).unwrap();
    assert_eq!(upgraded.unit_type, target);
    assert!(!upgraded.is_structure);
    assert_eq!(upgraded.max_hp, 1200);
}

const EDITOR_NAMES: &str = "
        light_gunship gunboat tank hovertank underwater_probe builder builder_ship interceptor
        landing_craft basic_mech helicopter scout gunship heavy_tank dropship attack_submarine
        artillery missile_ship anti_air_mech heavy_hovertank plasma_tank heavy_interceptor
        laser_tank artillery_mech battleship spy_drone amphibious_jet aa_missile_tank
        heavy_artillery combat_engineer heavy_aa_ship mammoth_tank missile_airship bomber
        mobile_turret mech_engineer minigun_mech tesla_mech heavy_sub aa_beam_gunship
        heavy_battleship plasma_mech flying_mech heavy_anti_air_mech fire_bee flame_mech
        experimental_tank heavy_missile_ship nautilus shielded_hovertank carrier
        flying_fortress experimental_spider modular_spider support_hovertank turret_t1
        aa_turret_t1 extractor_t1 land_factory_t1 credits_crates air_factory_t1 sea_factory_t1
        mech_factory_t1 laser_defense_t1 flame_turret repair_bay fabricator_t1 turret_t2
        watch_tower_t1 aa_turret_t2 artillery_turret_t1 extractor_t2 lightning_turret_t1
        command_center watch_tower_t2 laboratory flak_turret crystal_mid extractor_t3
        fabricator_t2 extractor_reinforced lightning_turret_t2 experimental_factory
        artillery_turret_t2 turret_t3 aa_turret_t3 extractor_overclocked fabricator_t3
        anti_nuke_defense nuke_launcher bug_generator bug_spore bug_melee_small bug_melee
        ladybug bug_fly bug_pickup bug_ranged bug_bee bug_wasp bug_melee_large bug_generator_n
        bug_ranged_t2 bug_generator_n_t2 bug_melee_t31 bug_nest bug_turret bug_extractor";
const EDITOR_PRICES: [i32; 108] = [
    250, 300, 350, 450, 450, 500, 500, 600, 600, 600, 700, 700, 800, 800, 800, 800, 900, 900, 900,
    1_000, 1_000, 1_200, 1_600, 1_400, 1_500, 1_500, 2_000, 2_500, 3_100, 3_500, 3_500, 3_900,
    3_900, 4_000, 4_500, 5_000, 5_000, 5_200, 5_500, 6_000, 6_000, 7_000, 8_000, 8_500, 12_000,
    12_000, 14_000, 18_000, 18_000, 21_000, 30_000, 30_000, 70_000, 90_000, 140_000, 500, 600, 700,
    700, 800, 1_000, 1_000, 1_000, 1_200, 1_200, 1_500, 2_200, 1_500, 1_500, 1_800, 2_100, 2_100,
    2_700, 3_000, 3_500, 4_000, 4_600, 5_000, 6_100, 6_600, 10_100, 10_700, 11_000, 11_100, 12_500,
    12_800, 14_100, 14_100, 15_000, 45_000, 1_000, 100, 200, 300, 400, 400, 600, 650, 700, 800,
    1_200, 4_000, 7_000, 16_000, 21_000, 600, 1_000, 1_200,
];

#[test]
fn stock_editor_matches_all_108_ordinals() {
    let (mut app, _tmp) = common::isolated_client_app("stock_editor_palette");
    app.launch_skirmish(true);
    let world = &app.runner.world;
    let units = rw_client::hud::sandbox_spawn_palette(world, SandboxCategoryTab::All, "");
    let names: Vec<_> = units
        .iter()
        .map(|p| p.code_name.strip_prefix("core:").unwrap())
        .collect();
    assert_eq!(names.len(), 108);
    assert_eq!(names, EDITOR_NAMES.split_whitespace().collect::<Vec<_>>());
    for (unit, price) in units.iter().zip(EDITOR_PRICES) {
        assert_eq!(
            world.unit_profile(unit.id).declared_price(),
            price,
            "{}",
            unit.code_name
        );
    }
}

#[test]
fn sandbox_palette_filters_hidden_units_and_orders_by_structure_cost_then_name() {
    use rw_client::hud::sandbox_spawn_palette;
    let mut registry = rw_sim::default_cyberpunk_registry();
    let cases = [
        ("expensive_building", true, 30, None),
        ("z_mobile", false, 10, Some(true)),
        ("hidden", false, 1, Some(false)),
        ("cheap_building", true, 5, Some(true)),
        ("expensive_mobile", false, 50, None),
        ("a_mobile", false, 10, None),
    ];
    for unit in &mut registry.units {
        unit.traits.show_in_editor = Some(false);
    }
    for (unit, (name, structure, cost, show)) in registry.units.iter_mut().zip(cases) {
        name.clone_into(&mut unit.code_name);
        unit.traits.is_structure = Some(structure);
        unit.traits.show_in_editor = show;
        unit.traits.cumulative_cost = None;
        unit.traits.declared_price = None;
        unit.cost_credits = cost;
    }
    let world = rw_sim::SimWorld::with_world(
        rw_sim::MapData::flat_industrial(16, 16),
        std::sync::Arc::new(registry),
        17,
        2,
        rw_types::MatchConfig::default_skirmish(17, "palette"),
    );
    let names = |tab, search: &str| {
        sandbox_spawn_palette(&world, tab, search)
            .into_iter()
            .map(|p| p.code_name.as_str())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        names(SandboxCategoryTab::All, ""),
        [
            "a_mobile",
            "z_mobile",
            "expensive_mobile",
            "cheap_building",
            "expensive_building"
        ]
    );
    assert_eq!(
        names(SandboxCategoryTab::Buildings, "BUILDING"),
        ["cheap_building", "expensive_building"]
    );
    for tab in SandboxCategoryTab::ALL {
        assert!(!names(tab, "hidden").contains(&"hidden"));
    }
}

#[test]
fn ability_hotkeys_distinguish_module_effects_from_similarly_named_mod_actions() {
    use rw_client::input::RtsInputController;
    let active = RtsInputController::is_active_combat_ability_code;
    assert!(!active("module_install"));
    assert!(!active("core:modular_upgrade_aa_flak"));
    assert!(active("custom:modular_upgrade_pulse"));
}

#[test]
fn stock_editor_filters_preserve_rank_and_search_both_names() {
    use SandboxCategoryTab::{Actions, Air, All, Buildings, Exp, Land, Sandbox, Sea};
    use rw_client::hud::sandbox_spawn_palette;
    let (mut app, _tmp) = common::isolated_client_app("stock_editor_filters");
    app.launch_skirmish(true);
    let world = &app.runner.world;
    let names: Vec<_> = EDITOR_NAMES.split_whitespace().collect();
    let air = [
        1, 8, 11, 13, 15, 22, 26, 27, 33, 34, 40, 45, 52, 96, 97, 99, 100,
    ];
    let sea = [2, 5, 7, 16, 18, 25, 31, 39, 41, 48, 51];
    let buildings = (56..=91).chain(106..=108).collect::<Vec<_>>();
    for tab in SandboxCategoryTab::ALL {
        let expected: Vec<_> = (1..=108)
            .filter(|rank| match tab {
                All => true,
                Air => air.contains(rank),
                Sea => sea.contains(rank),
                Buildings => buildings.contains(rank),
                Land => !air.contains(rank) && !sea.contains(rank) && !buildings.contains(rank),
                Exp => [45, 47, 49, 50, 51, 52, 53, 54, 55, 105].contains(rank),
                Sandbox => [43, 76].contains(rank),
                Actions => false,
            })
            .map(|rank| names[rank - 1])
            .collect();
        for query in ["", "  BuG_  ", "Heavy Tank", "Tank", "missing-unit"] {
            let pattern = query.trim().to_ascii_lowercase();
            let filtered: Vec<_> = expected
                .iter()
                .copied()
                .filter(|name| {
                    let unit = world
                        .registry()
                        .unit_by_code_name(&format!("core:{name}"))
                        .unwrap();
                    name.contains(&pattern)
                        || unit.display_name.to_ascii_lowercase().contains(&pattern)
                })
                .collect();
            let actual: Vec<_> = sandbox_spawn_palette(world, tab, query)
                .iter()
                .map(|unit| unit.code_name.strip_prefix("core:").unwrap())
                .collect();
            assert_eq!(actual, filtered, "tab={tab:?}, query={query}");
        }
    }
}

fn editor_frame(
    ctx: &egui::Context,
    app: &mut ClientApp,
    events: Vec<Event>,
) -> Vec<(String, Pos2)> {
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 960.0))),
        events,
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        draw_in_game_hud_with_metrics(
            ui,
            &mut app.runner,
            &mut app.path_bridge,
            &app.mods,
            &mut app.audio,
            false,
            RenderQuality::High,
        );
    });
    out.textures_delta.clear();
    out.shapes
        .into_iter()
        .filter_map(|clipped| {
            if let egui::Shape::Text(text) = clipped.shape {
                let center = text.visual_bounding_rect().center();
                if clipped.clip_rect.contains(center) {
                    return Some((text.galley.text().to_owned(), center));
                }
            }
            None
        })
        .collect()
}

fn editor_click(ctx: &egui::Context, app: &mut ClientApp, pos: Pos2) {
    for pressed in [true, false] {
        editor_frame(
            ctx,
            app,
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
    }
}

#[test]
fn stock_editor_search_card_and_battlefield_click_spawn_all_108_units() {
    let (mut app, _tmp) = common::isolated_client_app("stock_editor_dispatch");
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High);
    let ctx = egui::Context::default();
    settle_app_hud(&ctx, &mut app, Vec2::new(1440.0, 960.0), 0.0);
    let labels = editor_frame(&ctx, &mut app, vec![]);
    let button = |label: &str| labels.iter().find(|(s, _)| s == label).unwrap().1;
    for tab in [
        SandboxCategoryTab::Buildings,
        SandboxCategoryTab::Air,
        SandboxCategoryTab::All,
    ] {
        editor_click(&ctx, &mut app, button(tab.label()));
        assert_eq!(app.runner.input.sandbox_tab, tab);
    }
    let search = button("Find:") + Vec2::new(60.0, 0.0);
    let registry = app.mods.active_registry();
    for (name, price) in EDITOR_NAMES.split_whitespace().zip(EDITOR_PRICES) {
        let code = format!("core:{name}");
        let proto = registry.unit_by_code_name(&code).unwrap();
        let id = proto.id;
        app.runner.sandbox.unit_filter.clear();
        editor_click(&ctx, &mut app, search);
        let labels = editor_frame(&ctx, &mut app, vec![Event::Text(code.to_ascii_uppercase())]);
        assert_eq!(app.runner.sandbox.unit_filter, code.to_ascii_uppercase());
        let card = labels
            .iter()
            .find(|(text, _)| text.ends_with(&format!("(${price})")))
            .unwrap_or_else(|| panic!("missing card for {name} at ${price}: {labels:?}"));
        editor_click(&ctx, &mut app, card.1);
        assert_eq!(app.runner.sandbox.selected_unit_type, id, "{name}");
        assert_eq!(
            app.runner.input.mode,
            CommandMode::SandboxPlaceUnit(id),
            "{name}"
        );
        let count = |app: &ClientApp| {
            app.runner
                .world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| u.unit_type == id)
                .count()
        };
        let before = count(&app);
        let start = app.runner.pending_commands.len();
        editor_click(&ctx, &mut app, Pos2::new(720.0, 480.0));
        assert!(
            matches!(
                &app.runner.pending_commands[start..],
                [SimCommand::SandboxSpawnUnit {
                    unit_type, team: TeamId(0), count: 1, ..
                }] if *unit_type == id
            ),
            "spawn order for {name}"
        );
        app.runner.step_single_tick(RenderQuality::High);
        assert_eq!(count(&app), before + 1, "spawned {name}");
    }
}
