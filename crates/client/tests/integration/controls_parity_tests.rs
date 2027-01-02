//! Exhaustive PC Controls & Keyboard Shortcuts parity test suite for `rw-client`.
//!
//! Verifies every desktop PC keyboard shortcut, mouse interaction,
//! context-sensitive right-click branch, Shift-queue-5x factory production,
//! double-click on-screen & triple-click map-wide selection, `Ctrl+0..9` / `Shift+0..9` /
//! double-tap control group centering, `WASD` + Arrow camera pan, keyboard & wheel zoom,
//! `Alt+RightClick` & double-right-click direct override, Pause, `+`/`-` speed,
//! `Ctrl+P` map ping, `Enter` chat, `F3` profiler, and the `F1` Cyberpunk Keybinds Overlay.

#![forbid(unsafe_code)]
#![allow(clippy::cast_precision_loss)]

use std::sync::Arc;

use rw_render::RenderQuality;
use rw_sim::{SimCommand, ThreatSource, default_cyberpunk_registry, unit_ids};
use rw_types::{BiomeKind, MatchConfig, PlayerCommand, Stance, TeamId, TilePos};

use super::common;

use rw_client::input::{
    AREA_ORDER_RADIUS_TILES, CTRL_QUEUE_BATCH_COUNT, FORMATION_DRAG_MIN_TILES, KeyAction, KeyChord,
    KeyCode, KeyModifiers, KeybindConfig, SHIFT_QUEUE_BATCH_COUNT, WaypointKind,
    compute_line_formation_slots,
};
use rw_client::match_runner::MatchOutcome;
use rw_client::{
    ClientScreen, CommandMode, GameModeKind, MatchRunner, SfxCue, SmartPathBridge,
    SynthAudioEngine, vec2_from_f32,
};

fn make_test_runner(seed: u64) -> MatchRunner {
    let map = rw_client::adapters::build_tactical_arena(
        "controls_arena",
        "Controls Parity Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let reg = Arc::new(default_cyberpunk_registry());
    let cfg = MatchConfig::default_skirmish(seed, "controls_arena");
    let mut runner = MatchRunner::start_match(
        &map,
        reg,
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    // Execute Tick(0) canonical `SandboxSpawnUnit` starting forces
    runner.step_single_tick(RenderQuality::High);
    runner
}

#[test]
#[allow(clippy::too_many_lines)]
fn keybind_config_defaults_rebind_tooltips_and_serialization() {
    let mut cfg = KeybindConfig::rusted_warfare_defaults();
    assert_eq!(cfg.bindings.len(), KeyAction::ALL.len());
    assert!(!cfg.space_toggles_pause);

    // Verify canonical desktop PC defaults
    assert_eq!(
        cfg.primary(KeyAction::AttackMove),
        KeyChord::plain(KeyCode::A)
    );
    assert_eq!(cfg.primary(KeyAction::Stop), KeyChord::plain(KeyCode::S));
    assert_eq!(cfg.primary(KeyAction::Patrol), KeyChord::plain(KeyCode::P));
    assert_eq!(cfg.primary(KeyAction::Guard), KeyChord::plain(KeyCode::G));
    assert_eq!(
        cfg.primary(KeyAction::SetRally),
        KeyChord::plain(KeyCode::R)
    );
    assert_eq!(cfg.primary(KeyAction::Repair), KeyChord::alt(KeyCode::R));
    assert_eq!(cfg.primary(KeyAction::Reclaim), KeyChord::plain(KeyCode::E));
    assert_eq!(cfg.primary(KeyAction::Upgrade), KeyChord::plain(KeyCode::U));
    assert_eq!(
        cfg.primary(KeyAction::UnloadTransport),
        KeyChord::ctrl(KeyCode::U)
    );
    assert_eq!(
        cfg.primary(KeyAction::DeselectAll),
        KeyChord::plain(KeyCode::Space)
    );
    assert_eq!(
        cfg.primary(KeyAction::JumpToLastEvent),
        KeyChord::ctrl(KeyCode::Space)
    );
    assert_eq!(
        cfg.primary(KeyAction::SelectCommandCenter),
        KeyChord::ctrl(KeyCode::C)
    );
    assert_eq!(
        cfg.primary(KeyAction::SelectIdleBuilder),
        KeyChord::ctrl(KeyCode::B)
    );
    assert_eq!(
        cfg.primary(KeyAction::SelectAllCombatUnits),
        KeyChord::ctrl(KeyCode::A)
    );
    assert_eq!(cfg.primary(KeyAction::MapPing), KeyChord::ctrl(KeyCode::P));
    assert_eq!(
        cfg.secondary(KeyAction::MapPing),
        Some(KeyChord::ctrl(KeyCode::M))
    );
    assert_eq!(
        cfg.primary(KeyAction::TogglePause),
        KeyChord::plain(KeyCode::Pause)
    );
    assert_eq!(
        cfg.secondary(KeyAction::TogglePause),
        Some(KeyChord::plain(KeyCode::Backspace))
    );
    assert_eq!(
        cfg.primary(KeyAction::SpeedUp),
        KeyChord::plain(KeyCode::Plus)
    );
    assert_eq!(
        cfg.secondary(KeyAction::SpeedUp),
        Some(KeyChord::plain(KeyCode::NumpadAdd))
    );
    assert_eq!(
        cfg.primary(KeyAction::SpeedDown),
        KeyChord::plain(KeyCode::Minus)
    );
    assert_eq!(
        cfg.secondary(KeyAction::SpeedDown),
        Some(KeyChord::plain(KeyCode::NumpadSubtract))
    );
    assert_eq!(
        cfg.primary(KeyAction::ToggleChat),
        KeyChord::plain(KeyCode::Enter)
    );
    assert_eq!(
        cfg.secondary(KeyAction::ToggleChat),
        Some(KeyChord::plain(KeyCode::T))
    );
    assert_eq!(
        cfg.primary(KeyAction::ToggleTeamChat),
        KeyChord::shift(KeyCode::Enter)
    );
    assert_eq!(
        cfg.secondary(KeyAction::ToggleTeamChat),
        Some(KeyChord::plain(KeyCode::Y))
    );
    assert_eq!(
        cfg.primary(KeyAction::ToggleKeybindsOverlay),
        KeyChord::plain(KeyCode::F1)
    );
    assert_eq!(
        cfg.primary(KeyAction::ToggleProfilerOverlay),
        KeyChord::plain(KeyCode::F3)
    );

    // Custom rebind reflects live in badges, tooltips, matching, and F1 doc rows
    cfg.rebind(
        KeyAction::AttackMove,
        KeyChord::plain(KeyCode::Q),
        Some(KeyChord::ctrl(KeyCode::Q)),
    );
    assert_eq!(cfg.badge_text(KeyAction::AttackMove), "[Q]");
    assert!(
        cfg.tooltip_for(KeyAction::AttackMove)
            .contains("[Q / Ctrl+Q]")
    );
    assert!(cfg.matches_press(KeyAction::AttackMove, KeyCode::Q, KeyModifiers::NONE));
    assert!(cfg.matches_press(KeyAction::AttackMove, KeyCode::Q, KeyModifiers::CTRL));
    assert!(!cfg.matches_press(KeyAction::AttackMove, KeyCode::A, KeyModifiers::NONE));

    // Space pause profile toggle
    assert!(!cfg.matches_press(KeyAction::TogglePause, KeyCode::Space, KeyModifiers::NONE));
    cfg.space_toggles_pause = true;
    assert!(cfg.matches_press(KeyAction::TogglePause, KeyCode::Space, KeyModifiers::NONE));

    // Serde roundtrip & reset_defaults
    let json = serde_json::to_string(&cfg).expect("serialize KeybindConfig");
    let decoded: KeybindConfig = serde_json::from_str(&json).expect("deserialize KeybindConfig");
    assert_eq!(decoded, cfg);

    cfg.reset_defaults();
    assert_eq!(
        cfg.primary(KeyAction::AttackMove),
        KeyChord::plain(KeyCode::A)
    );
    assert!(!cfg.space_toggles_pause);
    assert!(
        !KeybindConfig::mouse_bindings().is_empty() && KeybindConfig::mouse_bindings().len() >= 10
    );
    assert_eq!(cfg.all_doc_rows().len(), KeyAction::ALL.len());
}

#[test]
#[allow(clippy::too_many_lines)]
fn camera_pan_wasd_arrows_zoom_and_jump_shortcuts() {
    let mut runner = make_test_runner(1001);
    let mut audio = SynthAudioEngine::default();
    let mw = runner.world.map().world_width().to_f32();
    let mh = runner.world.map().world_height().to_f32();

    // Start in center
    runner.input.camera.center = [32.0, 32.0];
    runner.input.camera.zoom = 20.0;

    // Verify default RW Arrows preset binds Arrow keys cleanly without conflicting with A/S orders
    assert!(runner.input.keybinds.matches_press(
        KeyAction::CameraPanUp,
        KeyCode::ArrowUp,
        KeyModifiers::NONE
    ));
    assert!(!runner.input.keybinds.matches_press(
        KeyAction::CameraPanUp,
        KeyCode::W,
        KeyModifiers::NONE
    ));
    assert!(runner.input.keybinds.matches_press(
        KeyAction::CameraPanDown,
        KeyCode::ArrowDown,
        KeyModifiers::NONE
    ));
    assert!(!runner.input.keybinds.matches_press(
        KeyAction::CameraPanDown,
        KeyCode::S,
        KeyModifiers::NONE
    ));
    assert!(runner.input.keybinds.matches_press(
        KeyAction::CameraPanLeft,
        KeyCode::ArrowLeft,
        KeyModifiers::NONE
    ));
    assert!(!runner.input.keybinds.matches_press(
        KeyAction::CameraPanLeft,
        KeyCode::A,
        KeyModifiers::NONE
    ));
    assert!(runner.input.keybinds.matches_press(
        KeyAction::CameraPanRight,
        KeyCode::ArrowRight,
        KeyModifiers::NONE
    ));
    assert!(!runner.input.keybinds.matches_press(
        KeyAction::CameraPanRight,
        KeyCode::D,
        KeyModifiers::NONE
    ));
    // Optional WASD Camera preset adds WASD + Arrow keys cleanly
    runner
        .input
        .keybinds
        .apply_camera_preset(rw_client::input::ControlsPreset::WasdCamera);
    assert!(runner.input.keybinds.matches_press(
        KeyAction::CameraPanUp,
        KeyCode::W,
        KeyModifiers::NONE
    ));
    assert!(runner.input.keybinds.matches_press(
        KeyAction::CameraPanDown,
        KeyCode::S,
        KeyModifiers::NONE
    ));
    assert!(runner.input.keybinds.matches_press(
        KeyAction::CameraPanLeft,
        KeyCode::A,
        KeyModifiers::NONE
    ));
    assert!(runner.input.keybinds.matches_press(
        KeyAction::CameraPanRight,
        KeyCode::D,
        KeyModifiers::NONE
    ));
    runner
        .input
        .keybinds
        .apply_camera_preset(rw_client::input::ControlsPreset::RwArrows);

    // Pan North (W / ArrowUp), then East (D / ArrowRight), then South (S / ArrowDown), then West (A / ArrowLeft)
    let start = runner.input.camera.center;
    runner
        .input
        .pan_with_held_keys(true, false, false, false, 0.05, mw, mh);
    assert!(runner.input.camera.center[1] < start[1]);

    let after_up = runner.input.camera.center;
    runner
        .input
        .pan_with_held_keys(false, false, false, true, 0.05, mw, mh);
    assert!(runner.input.camera.center[0] > after_up[0]);

    let after_right = runner.input.camera.center;
    runner
        .input
        .pan_with_held_keys(false, true, false, false, 0.05, mw, mh);
    assert!(runner.input.camera.center[1] > after_right[1]);

    let after_down = runner.input.camera.center;
    runner
        .input
        .pan_with_held_keys(false, false, true, false, 0.05, mw, mh);
    assert!(runner.input.camera.center[0] < after_down[0]);

    // Clamps to map bounds
    runner.input.pan_camera([9999.0, 9999.0], mw, mh);
    assert!((runner.input.camera.center[0] - mw).abs() < 0.01);
    assert!((runner.input.camera.center[1] - mh).abs() < 0.01);

    // Keyboard zoom (PageUp / PageDown) & mouse wheel zoom
    let z0 = runner.input.camera.zoom;
    runner.input.zoom_with_keys(true, false, 0.05);
    assert!(runner.input.camera.zoom > z0);
    let z1 = runner.input.camera.zoom;
    runner.input.zoom_with_keys(false, true, 0.05);
    assert!(runner.input.camera.zoom < z1);
    runner.input.zoom_camera(-40.0);
    assert!((runner.input.camera.zoom - rw_client::MIN_CAMERA_ZOOM).abs() < 0.01);
    runner.input.zoom_camera(40.0);
    assert!((runner.input.camera.zoom - rw_client::MAX_CAMERA_ZOOM).abs() < 0.01);

    // H -> Center on Command Center
    runner.input.camera.center = [55.0, 55.0];
    let h_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::H,
        KeyModifiers::NONE,
        1.0,
        true,
        &mut audio,
    );
    assert_eq!(h_out.matched_action, Some(KeyAction::CenterCommandCenter));
    assert!(h_out.centered_camera);
    assert!(runner.input.camera.center[0] < 40.0);

    // Ctrl+Space -> Jump to last tactical event (ping); Space -> DeselectAll!
    runner.input.add_team_ping([48.0, 14.0], "PING", &mut audio);
    runner.input.camera.center = [10.0, 10.0];
    let sp_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Space,
        KeyModifiers::CTRL,
        2.0,
        true,
        &mut audio,
    );
    assert_eq!(sp_out.matched_action, Some(KeyAction::JumpToLastEvent));
    assert!(sp_out.centered_camera);
    assert!((runner.input.camera.center[0] - 48.0).abs() < 0.05);
    assert!((runner.input.camera.center[1] - 14.0).abs() < 0.05);

    // Alt+C -> Center on selected unit
    let scout = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([22.0, 46.0]))
        .expect("spawn scout");
    runner.input.selected.clear();
    runner.input.selected.insert(scout);
    let c_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::C,
        KeyModifiers::ALT,
        3.0,
        true,
        &mut audio,
    );
    assert_eq!(c_out.matched_action, Some(KeyAction::CenterOnSelected));
    assert!(c_out.centered_camera);
    assert!((runner.input.camera.center[0] - 22.0).abs() < 0.05);
    assert!((runner.input.camera.center[1] - 46.0).abs() < 0.05);
}

#[test]
#[allow(clippy::too_many_lines)]
fn selection_double_triple_click_shift_toggle_and_army_hotkeys() {
    let mut runner = make_test_runner(1002);
    let mut audio = SynthAudioEngine::default();
    let viewport = [1280.0, 720.0];
    runner.input.camera.center = [32.0, 32.0];
    runner.input.camera.zoom = 24.0;

    // Spawn 2 tanks on-screen, 1 tank far off-screen, 1 heavy tank, 1 gunship, 1 naval destroyer, 2 builders
    let t1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([30.0, 32.0]))
        .expect("spawn t1");
    let t2 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([34.0, 32.0]))
        .expect("spawn t2");
    let t_far = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([62.0, 62.0]))
        .expect("spawn far tank");
    let h1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([32.0, 35.0]))
        .expect("spawn heavy");
    let air1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, vec2_from_f32([36.0, 28.0]))
        .expect("spawn gunship");
    let sea1 = runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::NAVAL_DESTROYER,
            vec2_from_f32([42.0, 42.0]),
        )
        .expect("spawn naval");
    let b_extra = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([26.0, 26.0]))
        .expect("spawn builder");

    // 1. Single click -> t1
    runner.input.left_click_select(
        &runner.world,
        [30.0, 32.0],
        viewport,
        false,
        1.0,
        &mut audio,
    );
    assert_eq!(runner.input.selected.len(), 1);
    assert!(runner.input.selected.contains(&t1));

    // 2. Shift+Click on h1 -> adds h1; Shift+Click on t1 -> REMOVES t1 (exact RW toggle!)
    runner
        .input
        .left_click_select(&runner.world, [32.0, 35.0], viewport, true, 2.0, &mut audio);
    assert!(runner.input.selected.contains(&t1));
    assert!(runner.input.selected.contains(&h1));
    runner
        .input
        .left_click_select(&runner.world, [30.0, 32.0], viewport, true, 3.0, &mut audio);
    assert!(!runner.input.selected.contains(&t1));
    assert!(runner.input.selected.contains(&h1));

    // 3. Double-click on t1 -> selects ALL friendly TANKs visible on screen (t1, t2; NOT t_far, NOT h1)
    runner.input.left_click_select(
        &runner.world,
        [30.0, 32.0],
        viewport,
        false,
        5.0,
        &mut audio,
    );
    runner.input.left_click_select(
        &runner.world,
        [30.0, 32.0],
        viewport,
        false,
        5.18,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&t1));
    assert!(runner.input.selected.contains(&t2));
    assert!(!runner.input.selected.contains(&t_far));
    assert!(!runner.input.selected.contains(&h1));

    // 4. Triple-click on t1 (within 0.40s of click 2) -> selects ALL friendly TANKs across ENTIRE MAP!
    runner.input.left_click_select(
        &runner.world,
        [30.0, 32.0],
        viewport,
        false,
        5.36,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&t1));
    assert!(runner.input.selected.contains(&t2));
    assert!(runner.input.selected.contains(&t_far));
    assert!(!runner.input.selected.contains(&h1));

    // 5. Ctrl+Shift+Z -> selects all same-type units across entire map from single selected tank
    runner.input.selected.clear();
    runner.input.selected.insert(t1);
    runner.input.active_subgroup_type = Some(unit_ids::TANK);
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Z,
        KeyModifiers::CTRL_SHIFT,
        6.0,
        true,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&t1));
    assert!(runner.input.selected.contains(&t2));
    assert!(runner.input.selected.contains(&t_far));

    // 6. Ctrl+C -> selects Command Center & centers camera
    let cc_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::C,
        KeyModifiers::CTRL,
        7.0,
        true,
        &mut audio,
    );
    assert_eq!(cc_out.matched_action, Some(KeyAction::SelectCommandCenter));
    assert!(cc_out.centered_camera);
    assert_eq!(runner.input.selected.len(), 1);

    // 7. Ctrl+B -> cycles idle builders and centers camera on each one
    let b_out_1 = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::B,
        KeyModifiers::CTRL,
        8.0,
        true,
        &mut audio,
    );
    assert_eq!(b_out_1.matched_action, Some(KeyAction::SelectIdleBuilder));
    assert!(b_out_1.centered_camera);
    let first_b = *runner.input.selected.iter().next().expect("idle builder 1");

    let b_out_2 = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::B,
        KeyModifiers::CTRL,
        8.5,
        true,
        &mut audio,
    );
    assert!(b_out_2.centered_camera);
    let second_b = *runner.input.selected.iter().next().expect("idle builder 2");
    assert_ne!(first_b, second_b, "Ctrl+B must cycle between idle builders");

    // 8. Ctrl+A -> selects ALL combat units (excludes pure builders & Command Center)
    let all_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::A,
        KeyModifiers::CTRL,
        9.0,
        true,
        &mut audio,
    );
    assert_eq!(
        all_out.matched_action,
        Some(KeyAction::SelectAllCombatUnits)
    );
    assert!(runner.input.selected.contains(&t1));
    assert!(runner.input.selected.contains(&h1));
    assert!(runner.input.selected.contains(&air1));
    assert!(runner.input.selected.contains(&sea1));
    assert!(!runner.input.selected.contains(&b_extra));

    // 9. Tab -> cycles active_subgroup_type across distinct unit types in mixed selection
    let first_sub = runner.input.active_subgroup_type;
    let tab_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Tab,
        KeyModifiers::NONE,
        9.5,
        true,
        &mut audio,
    );
    assert_eq!(
        tab_out.matched_action,
        Some(KeyAction::CycleSelectionSubgroup)
    );
    assert_ne!(runner.input.active_subgroup_type, first_sub);

    // 10. Domain filters: Land (Ctrl+Shift+L), Air (Ctrl+Shift+F), Naval (Ctrl+Shift+N)
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::L,
        KeyModifiers::CTRL_SHIFT,
        10.0,
        true,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&t1));
    assert!(!runner.input.selected.contains(&air1));
    assert!(!runner.input.selected.contains(&sea1));

    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::F,
        KeyModifiers::CTRL_SHIFT,
        10.5,
        true,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&air1));
    assert!(!runner.input.selected.contains(&t1));

    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::N,
        KeyModifiers::CTRL_SHIFT,
        11.0,
        true,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&sea1));
    assert!(!runner.input.selected.contains(&t1));
}

#[test]
fn control_groups_assign_append_recall_and_double_tap_center() {
    let mut runner = make_test_runner(1003);
    let mut audio = SynthAudioEngine::default();

    let u1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([44.0, 50.0]))
        .expect("spawn u1");
    let u2 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([48.0, 50.0]))
        .expect("spawn u2");

    // Ctrl+2 assigns u1 to group 2
    runner.input.selected.clear();
    runner.input.selected.insert(u1);
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Num2,
        KeyModifiers::CTRL,
        1.0,
        true,
        &mut audio,
    );
    assert_eq!(runner.input.control_groups[2], vec![u1]);

    // Shift+2 unions group 2 into current selection without overwriting group 2!
    runner.input.selected.clear();
    runner.input.selected.insert(u2);
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Num2,
        KeyModifiers::SHIFT,
        1.2,
        true,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&u1));
    assert!(runner.input.selected.contains(&u2));
    assert_eq!(runner.input.control_groups[2], vec![u1]);

    // Ctrl+Shift+2 appends u2 into group 2 without losing u1
    runner.input.selected.clear();
    runner.input.selected.insert(u2);
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Num2,
        KeyModifiers::CTRL_SHIFT,
        1.5,
        true,
        &mut audio,
    );
    assert_eq!(runner.input.control_groups[2], vec![u1, u2]);

    // Move camera far away; single-tap 2 recalls group 2 WITHOUT moving camera
    runner.input.camera.center = [5.0, 5.0];
    runner.input.selected.clear();
    let tap1 = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Num2,
        KeyModifiers::NONE,
        2.0,
        true,
        &mut audio,
    );
    assert_eq!(tap1.control_group_slot, Some(2));
    assert!(!tap1.centered_camera);
    assert!(runner.input.selected.contains(&u1));
    assert!(runner.input.selected.contains(&u2));
    assert!((runner.input.camera.center[0] - 5.0).abs() < 0.05);

    // Double-tap 2 (strictly within < 0.70s) centers camera on the last qualifying member (`u2` at [48.0, 50.0])!
    let tap2 = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Num2,
        KeyModifiers::NONE,
        2.2,
        true,
        &mut audio,
    );
    assert_eq!(tap2.control_group_slot, Some(2));
    assert!(tap2.centered_camera);
    assert!((runner.input.camera.center[0] - 48.0).abs() < 0.1);
    assert!((runner.input.camera.center[1] - 50.0).abs() < 0.1);

    // Verify all 10 control group digits 0..=9 bind via dispatch_key_press
    for slot in 0..10 {
        let code = KeyCode::from_digit_slot(slot).expect("digit code");
        let out = runner.input.dispatch_key_press(
            &runner.world,
            code,
            KeyModifiers::CTRL,
            5.0 + slot as f64,
            true,
            &mut audio,
        );
        assert_eq!(out.control_group_slot, Some(slot));
        assert_eq!(runner.input.control_groups[slot].len(), 2);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn context_sensitive_right_click_all_six_branches() {
    let mut runner = make_test_runner(1004);
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();

    let tank = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([18.0, 20.0]))
        .expect("spawn tank");
    let builder = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([20.0, 20.0]))
        .expect("spawn builder");
    let damaged_ally = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([24.0, 20.0]))
        .expect("spawn damaged ally");
    let dropship = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, vec2_from_f32([28.0, 20.0]))
        .expect("spawn dropship");
    let factory = runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::LAND_FACTORY,
            vec2_from_f32([16.0, 28.0]),
        )
        .expect("spawn factory");
    let enemy = runner
        .world
        .spawn_unit(TeamId(1), unit_ids::TANK, vec2_from_f32([36.0, 20.0]))
        .expect("spawn enemy");
    let doomed_unit = runner
        .world
        .spawn_unit(TeamId(1), unit_ids::HEAVY_TANK, vec2_from_f32([26.0, 24.0]))
        .expect("spawn unit to turn into wreck");

    // Damage friendly tank and destroy doomed_unit to produce a real reclaimable WreckState
    let _ = runner.world.step(&[
        SimCommand::SandboxSetHealth {
            unit: damaged_ally,
            hp: 100,
            shield: None,
        },
        SimCommand::SandboxDestroyUnit { unit: doomed_unit },
    ]);
    assert!(
        !runner.world.wrecks().dense_slice().is_empty(),
        "destroying unit should spawn a reclaimable wreck"
    );
    let wreck_pos = runner.world.wrecks().dense_slice()[0].pos;
    let wreck_f32 = [wreck_pos.x.to_f32(), wreck_pos.y.to_f32()];

    // Branch 1: Right-click ground -> MoveSquad (Shift+RMB sets queued = true!)
    runner.input.selected.clear();
    runner.input.selected.insert(tank);
    let mv_rep = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [22.0, 32.0],
        false,
        false,
        1.0,
        &mut audio,
    );
    assert!(matches!(
        mv_rep.commands.first(),
        Some(SimCommand::MoveSquad { queued: false, .. })
    ));
    let mv_q = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [25.0, 36.0],
        true,
        false,
        2.0,
        &mut audio,
    );
    assert!(matches!(
        mv_q.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::DesktopMove {
                queued: true,
                replace_near_tail: true,
                ..
            },
            ..
        })
    ));

    // Branch 2: Right-click enemy -> AttackTarget
    let atk_rep = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [36.0, 20.0],
        false,
        false,
        3.0,
        &mut audio,
    );
    assert!(matches!(
        atk_rep.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::AttackTarget { target, .. },
            ..
        }) if *target == enemy
    ));

    // Branch 3a: Right-click damaged ally with builder -> Repair
    runner.input.selected.clear();
    runner.input.selected.insert(builder);
    let rpr_rep = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [24.0, 20.0],
        false,
        false,
        4.0,
        &mut audio,
    );
    assert!(matches!(
        rpr_rep.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::Repair { builders, target },
            ..
        }) if *target == damaged_ally && builders == &vec![builder]
    ));

    // Branch 3b: Right-click incomplete friendly building with builder -> Repair (assist build)
    let _ = runner.world.step(&[SimCommand::Player {
        player: runner.input.local_player,
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: unit_ids::LAND_FACTORY,
            tile: TilePos::new(12, 12),
            queued: false,
        },
    }]);
    let incomplete_id = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.under_construction)
        .map(|u| (u.id, [u.pos.x.to_f32(), u.pos.y.to_f32()]));
    if let Some((site_id, site_pos)) = incomplete_id {
        let assist_rep = runner.input.right_click_order(
            &mut runner.world,
            &mut path_bridge,
            site_pos,
            false,
            false,
            4.5,
            &mut audio,
        );
        assert!(matches!(
            assist_rep.commands.first(),
            Some(SimCommand::Player {
                command: PlayerCommand::Repair { target, .. },
                ..
            }) if *target == site_id
        ));
    }

    // Branch 4: Right-click wreck with builder -> Reclaim
    let rclm_rep = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        wreck_f32,
        false,
        false,
        5.0,
        &mut audio,
    );
    assert!(matches!(
        rclm_rep.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::ReclaimTarget {
                builders,
                target_wreck: Some(_),
                target_unit: None,
                queued: false,
            },
            ..
        }) if builders == &vec![builder]
    ));

    // Branch 5: Right-click friendly transport with mobile units -> LoadTransport
    runner.input.selected.clear();
    runner.input.selected.insert(tank);
    runner.input.selected.insert(dropship); // even if transport is also selected, excluded from passengers!
    let load_rep = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [28.0, 20.0],
        false,
        false,
        6.0,
        &mut audio,
    );
    assert!(matches!(
        load_rep.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::LoadTransport { transport, passengers },
            ..
        }) if *transport == dropship && passengers == &vec![tank]
    ));

    // Branch 6: Right-click with factory selected -> SetRally (Move) & SetRallyMode (AttackMove)
    runner.input.selected.clear();
    runner.input.selected.insert(factory);
    let r1 = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [30.0, 30.0],
        false,
        false,
        7.0,
        &mut audio,
    );
    assert!(matches!(
        r1.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::SetRally { factory: f, .. },
            ..
        }) if *f == factory
    ));

    let next_mode = runner.input.cycle_rally_mode();
    assert_eq!(next_mode, rw_types::RallyMode::AttackMove);
    let r2 = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [40.0, 34.0],
        false,
        false,
        7.5,
        &mut audio,
    );
    assert!(matches!(
        r2.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::SetRallyMode {
                factory: f,
                mode: rw_types::RallyMode::AttackMove,
                ..
            },
            ..
        }) if *f == factory
    ));
}

#[test]
fn alt_right_click_and_double_right_click_force_direct_override() {
    let mut runner = make_test_runner(1005);
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();

    let gunship = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, vec2_from_f32([14.0, 32.0]))
        .expect("spawn gunship");
    runner.world.pathing_mut().update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(32, 32),
            radius_tiles: 8,
            ground_dps: 40,
            naval_dps: 0,
            air_dps: 220,
        }],
        &[],
    );
    runner.input.selected.clear();
    runner.input.selected.insert(gunship);

    // 1. Alt+RightClick -> force_direct = true (bypasses smart flank)
    let alt_rep = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [50.0, 32.0],
        false,
        true,
        1.0,
        &mut audio,
    );
    assert!(alt_rep.forced_direct);
    assert!(!alt_rep.route_refined);
    assert_eq!(alt_rep.commands.len(), 1);
    assert_eq!(audio.last_cue, Some(SfxCue::DirectOverride));

    // 2. Normal single right-click (later timestamp) -> 0ms MoveSquad + Loop 4 flank refinement!
    let smart_rep = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [50.0, 32.0],
        false,
        false,
        3.0,
        &mut audio,
    );
    assert!(!smart_rep.forced_direct);
    assert!(matches!(
        smart_rep.commands.first(),
        Some(SimCommand::MoveSquad { .. })
    ));
    runner.enqueue_commands(smart_rep.commands);
    for _ in 0..40 {
        if !runner.input.active_ghost_routes.is_empty() {
            break;
        }
        runner.advance(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
        );
    }
    assert_ne!(
        runner.input.active_ghost_routes.len(),
        0,
        "expected Loop 4 flank refinement + ghost route across AA killzone"
    );

    // 3. When double_click_attack_move is disabled, a double right-click forces a direct move.
    runner.input.double_click_attack_move = false;
    let dbl_rep = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [50.25, 32.0],
        false,
        false,
        3.2,
        &mut audio,
    );
    assert!(dbl_rep.forced_direct);
    assert!(!dbl_rep.route_refined);
    assert_eq!(dbl_rep.commands.len(), 1);
    assert_eq!(audio.last_cue, Some(SfxCue::DirectOverride));
}

#[test]
#[allow(clippy::too_many_lines)]
fn factory_shift_queue_5x_and_ctrl_queue_10x() {
    let mut runner = make_test_runner(1006);
    let mut factory = runner.world.unit_profile(unit_ids::LAND_FACTORY).clone();
    factory.can_produce = vec![unit_ids::TANK];
    runner
        .world
        .set_unit_profile(unit_ids::LAND_FACTORY, factory);
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();
    // Grant plenty of credits so 5x and 10x queues succeed cleanly
    let _ = runner.world.step(&[SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 50_000,
    }]);

    let fac1 = runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::LAND_FACTORY,
            vec2_from_f32([18.0, 22.0]),
        )
        .expect("spawn fac1");
    let fac2 = runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::LAND_FACTORY,
            vec2_from_f32([22.0, 22.0]),
        )
        .expect("spawn fac2");

    runner.input.selected.clear();
    runner.input.selected.insert(fac1);
    runner.input.selected.insert(fac2);

    // Normal click -> load-balanced 1 unit to shortest queue (fac1)
    let cmds_1 = runner
        .input
        .queue_factory_production(&runner.world, unit_ids::TANK, false, false);
    assert_eq!(cmds_1.len(), 1);
    assert!(matches!(
        cmds_1[0],
        SimCommand::Player {
            command: PlayerCommand::QueueProduction { factory, count: 1, .. },
            ..
        } if factory == fac1
    ));

    // Shift+Click -> 5 units load-balanced across both empty factories (3 + 2 = 5!)
    let cmds_5 = runner
        .input
        .queue_factory_production(&runner.world, unit_ids::TANK, true, false);
    assert_eq!(cmds_5.len(), 2);
    let total_5: u16 = cmds_5
        .iter()
        .map(|c| match c {
            SimCommand::Player {
                command: PlayerCommand::QueueProduction { count, .. },
                ..
            } => *count,
            _ => 0,
        })
        .sum();
    assert_eq!(total_5, SHIFT_QUEUE_BATCH_COUNT);

    // Step Shift+Click 5x into SimWorld: fac1 has 3, fac2 has 2!
    let _ = runner.world.step(&cmds_5);
    assert_eq!(
        runner
            .world
            .unit(fac1)
            .expect("fac1")
            .production_queue
            .len(),
        3
    );
    assert_eq!(
        runner
            .world
            .unit(fac2)
            .expect("fac2")
            .production_queue
            .len(),
        2
    );

    // Next normal click goes to fac2 (shortest queue: 2 < 3) -> brings both to 3!
    let cmds_balance =
        runner
            .input
            .queue_factory_production(&runner.world, unit_ids::TANK, false, false);
    assert_eq!(cmds_balance.len(), 1);
    assert!(matches!(
        cmds_balance[0],
        SimCommand::Player {
            command: PlayerCommand::QueueProduction { factory, count: 1, .. },
            ..
        } if factory == fac2
    ));
    let _ = runner.world.step(&cmds_balance);
    assert_eq!(
        runner
            .world
            .unit(fac1)
            .expect("fac1")
            .production_queue
            .len(),
        3
    );
    assert_eq!(
        runner
            .world
            .unit(fac2)
            .expect("fac2")
            .production_queue
            .len(),
        3
    );

    // Ctrl+Click -> 10 units load-balanced across both (5 + 5 = 10 -> 8 each!)
    let cmds_10 = runner
        .input
        .queue_factory_production(&runner.world, unit_ids::TANK, false, true);
    let total_10: u16 = cmds_10
        .iter()
        .map(|c| match c {
            SimCommand::Player {
                command: PlayerCommand::QueueProduction { count, .. },
                ..
            } => *count,
            _ => 0,
        })
        .sum();
    assert_eq!(total_10, CTRL_QUEUE_BATCH_COUNT);
    let _ = runner.world.step(&cmds_10);
    assert_eq!(
        runner
            .world
            .unit(fac1)
            .expect("fac1")
            .production_queue
            .len(),
        8
    );
    assert_eq!(
        runner
            .world
            .unit(fac2)
            .expect("fac2")
            .production_queue
            .len(),
        8
    );

    // Shift+RMB batch cancel -> cancels 5 cleanly across both queues (8+8 -> 11 total remaining!)
    let cancel_5 =
        runner
            .input
            .cancel_factory_production(&runner.world, unit_ids::TANK, true, false);
    assert_eq!(cancel_5.len(), 5);
    let _ = runner.world.step(&cancel_5);
    let remaining = runner
        .world
        .unit(fac1)
        .expect("fac1")
        .production_queue
        .len()
        + runner
            .world
            .unit(fac2)
            .expect("fac2")
            .production_queue
            .len();
    assert_eq!(remaining, 11);

    // Batch rally: RMB ground sets rally for ALL selected factories simultaneously!
    let rally_rep = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [36.0, 36.0],
        false,
        false,
        4.0,
        &mut audio,
    );
    assert_eq!(rally_rep.commands.len(), 2);
    let _ = runner.world.step(&rally_rep.commands);
    assert!(runner.world.unit(fac1).expect("fac1").rally_point.is_some());
    assert!(runner.world.unit(fac2).expect("fac2").rally_point.is_some());
}

#[test]
#[allow(clippy::too_many_lines)]
fn tactical_command_hotkeys_and_system_controls() {
    let mut runner = make_test_runner(1007);
    let mut audio = SynthAudioEngine::default();

    let tank = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([20.0, 20.0]))
        .expect("spawn tank");
    let silo = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, vec2_from_f32([16.0, 16.0]))
        .expect("spawn silo");
    let extr = runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::EXTRACTOR_T1,
            vec2_from_f32([12.0, 12.0]),
        )
        .expect("spawn extractor");
    let _ = runner.world.step(&[SimCommand::SandboxStockpileOrdnance {
        unit: silo,
        count: 1,
    }]);

    runner.input.selected.clear();
    runner.input.selected.insert(tank);

    // A -> AttackMove + confirm modal
    let out_a = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::A,
        KeyModifiers::NONE,
        1.0,
        true,
        &mut audio,
    );
    assert_eq!(out_a.matched_action, Some(KeyAction::AttackMove));
    assert_eq!(runner.input.mode, CommandMode::AttackMove);
    let am_cmds = runner
        .input
        .confirm_modal_command(&runner.world, [40.0, 40.0], true, &mut audio);
    assert!(matches!(
        am_cmds.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::DesktopMove {
                attack_move: true,
                queued: true,
                replace_near_tail: true,
                ..
            },
            ..
        })
    ));

    // Esc cancels modal mode first, then clears selection when pressed again in Normal mode
    let esc1 = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Escape,
        KeyModifiers::NONE,
        1.5,
        true,
        &mut audio,
    );
    assert_eq!(esc1.matched_action, Some(KeyAction::CancelOrClear));
    assert_eq!(runner.input.mode, CommandMode::Normal);
    assert!(runner.input.selected.contains(&tank));

    // S -> Stop
    let out_s = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::S,
        KeyModifiers::NONE,
        2.0,
        true,
        &mut audio,
    );
    assert_eq!(out_s.matched_action, Some(KeyAction::Stop));
    assert!(matches!(
        out_s.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::Stop { .. },
            ..
        })
    ));

    // P -> Patrol, G -> Guard, Alt+L -> Load on a combat tank;
    // Alt+R -> Repair, E -> Reclaim, Alt+B -> Build require a builder; U -> Unload requires a transport!
    for (code, mods, expected_mode) in [
        (KeyCode::P, KeyModifiers::NONE, CommandMode::Patrol),
        (KeyCode::G, KeyModifiers::NONE, CommandMode::Guard),
        (KeyCode::L, KeyModifiers::ALT, CommandMode::LoadTransport),
    ] {
        let _ = runner
            .input
            .dispatch_key_press(&runner.world, code, mods, 3.0, true, &mut audio);
        assert_eq!(runner.input.mode, expected_mode);
    }

    // Incapable unit (tank only) must NOT enter Repair / Reclaim / Unload / BuildPlacement!
    runner.input.mode = CommandMode::Normal;
    for (code, mods) in [
        (KeyCode::R, KeyModifiers::ALT),
        (KeyCode::E, KeyModifiers::NONE),
        (KeyCode::U, KeyModifiers::CTRL),
        (KeyCode::B, KeyModifiers::ALT),
    ] {
        let _ = runner
            .input
            .dispatch_key_press(&runner.world, code, mods, 3.1, true, &mut audio);
        assert_eq!(
            runner.input.mode,
            CommandMode::Normal,
            "Tank-only selection must not enter mode for {code:?}"
        );
    }

    // Add a builder and a transport to selection so Alt+R / E / Alt+B / Ctrl+U all activate cleanly
    let builder = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([18.0, 22.0]))
        .expect("spawn builder");
    let dropship = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, vec2_from_f32([20.0, 22.0]))
        .expect("spawn dropship");
    runner.input.selected.insert(builder);
    runner.input.selected.insert(dropship);
    for (code, mods, expected_mode) in [
        (KeyCode::R, KeyModifiers::ALT, CommandMode::Repair),
        (KeyCode::E, KeyModifiers::NONE, CommandMode::Reclaim),
        (KeyCode::U, KeyModifiers::CTRL, CommandMode::UnloadTransport),
    ] {
        let _ = runner
            .input
            .dispatch_key_press(&runner.world, code, mods, 3.2, true, &mut audio);
        assert_eq!(runner.input.mode, expected_mode);
    }

    // Alt+B -> BuildPlacement mode (select builder as active subgroup)
    runner.input.active_subgroup_type = Some(unit_ids::BUILDER);
    runner.input.mode = CommandMode::Normal;
    let out_b = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::B,
        KeyModifiers::ALT,
        3.5,
        true,
        &mut audio,
    );
    assert_eq!(out_b.matched_action, Some(KeyAction::OpenBuildMenu));
    assert!(matches!(runner.input.mode, CommandMode::BuildPlacement(_)));

    // Stock controls leave O inactive even with a mobile selection.
    let out_o = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::O,
        KeyModifiers::NONE,
        4.0,
        true,
        &mut audio,
    );
    assert_eq!(out_o.matched_action, None);
    assert_eq!(out_o.commands, []);

    // U -> Upgrade selected Extractor T1 -> T2
    runner.input.selected.clear();
    runner.input.selected.insert(extr);
    let out_u = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::U,
        KeyModifiers::NONE,
        4.5,
        true,
        &mut audio,
    );
    assert!(matches!(
        out_u.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::UpgradeStructure { structure, .. },
            ..
        }) if *structure == extr
    ));

    // Alt+N -> Launch Nuke from Silo
    runner.input.selected.clear();
    runner.input.selected.insert(silo);
    let out_n = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::N,
        KeyModifiers::ALT,
        5.0,
        true,
        &mut audio,
    );
    assert_eq!(out_n.matched_action, Some(KeyAction::LaunchNuke));
    assert_eq!(runner.input.mode, CommandMode::NukeTarget);
    let nuke_cmds =
        runner
            .input
            .confirm_modal_command(&runner.world, [45.0, 45.0], false, &mut audio);
    assert!(matches!(
        nuke_cmds.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::LaunchNuke { silo: s, .. },
            ..
        }) if *s == silo
    ));

    // Pause & Backspace -> toggle_pause
    let pause_1 = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Pause,
        KeyModifiers::NONE,
        6.0,
        true,
        &mut audio,
    );
    assert!(pause_1.toggle_pause);
    let pause_2 = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Backspace,
        KeyModifiers::NONE,
        6.2,
        true,
        &mut audio,
    );
    assert!(pause_2.toggle_pause);

    // + / = and - -> game speed adjustments
    let spd_up = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Plus,
        KeyModifiers::NONE,
        6.4,
        true,
        &mut audio,
    );
    assert_eq!(spd_up.speed_delta, 1);
    assert!((runner.input.step_game_speed(spd_up.speed_delta) - 1.5).abs() < 0.01);

    let spd_eq = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Equals,
        KeyModifiers::NONE,
        6.5,
        true,
        &mut audio,
    );
    assert_eq!(spd_eq.speed_delta, 1);
    assert!((runner.input.step_game_speed(spd_eq.speed_delta) - 2.0).abs() < 0.01);

    let spd_dn = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Minus,
        KeyModifiers::NONE,
        6.6,
        true,
        &mut audio,
    );
    assert_eq!(spd_dn.speed_delta, -1);
    assert!((runner.input.step_game_speed(spd_dn.speed_delta) - 1.5).abs() < 0.01);

    // Ctrl+P -> Map Ping
    let ping_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::P,
        KeyModifiers::CTRL,
        7.0,
        true,
        &mut audio,
    );
    assert!(ping_out.ping_requested);
    assert_eq!(runner.input.mode, CommandMode::TeamPing);
    let _ = runner
        .input
        .confirm_modal_command(&runner.world, [30.0, 30.0], false, &mut audio);
    assert_eq!(runner.input.pings.len(), 1);

    // Enter -> Tactical Chat open, draft submit, log record
    let chat_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Enter,
        KeyModifiers::NONE,
        8.0,
        true,
        &mut audio,
    );
    assert_eq!(chat_out.matched_action, Some(KeyAction::ToggleChat));
    assert!(runner.input.chat_open);
    runner.input.chat_draft = String::from("Push mid ridge!");
    let entry = runner
        .input
        .submit_chat_draft("Commander")
        .expect("chat entry");
    assert_eq!(entry.text, "Push mid ridge!");
    assert!(!runner.input.chat_open);
    assert_eq!(runner.input.chat_log.len(), 1);

    // F1 -> Cyberpunk Keybinds Overlay; F3 -> Profiler Overlay
    assert!(!runner.input.show_keybinds_overlay);
    let f1_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::F1,
        KeyModifiers::NONE,
        9.0,
        true,
        &mut audio,
    );
    assert_eq!(
        f1_out.matched_action,
        Some(KeyAction::ToggleKeybindsOverlay)
    );
    assert!(runner.input.show_keybinds_overlay);

    let f3_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::F3,
        KeyModifiers::NONE,
        9.2,
        true,
        &mut audio,
    );
    assert_eq!(
        f3_out.matched_action,
        Some(KeyAction::ToggleProfilerOverlay)
    );
    assert!(runner.input.show_profiler_overlay);

    // Verify Esc closes F1 overlay cleanly
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Escape,
        KeyModifiers::NONE,
        9.4,
        true,
        &mut audio,
    );
    assert!(!runner.input.show_keybinds_overlay);

    // Verify ClientApp renders both InGame with F1 Keybinds Overlay and Settings screen without error
    let (mut app, _tmp_data) = common::isolated_client_app("controls_f1_settings");
    app.launch_skirmish(false);
    app.runner.input.show_keybinds_overlay = true;
    let ctx = egui::Context::default();
    let mut out1 = ctx.run_ui(egui::RawInput::default(), |ui| {
        app.draw_ui(ui);
    });
    out1.textures_delta.clear();
    app.screen = ClientScreen::Settings;
    let mut out2 = ctx.run_ui(egui::RawInput::default(), |ui| {
        app.draw_ui(ui);
    });
    out2.textures_delta.clear();
}

#[test]
fn control_groups_steal_ungroup_and_clear() {
    let mut runner = make_test_runner(1008);
    let mut audio = SynthAudioEngine::default();

    let u1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([20.0, 20.0]))
        .expect("spawn u1");
    let u2 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([22.0, 20.0]))
        .expect("spawn u2");
    let u3 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([24.0, 20.0]))
        .expect("spawn u3");

    // Assign [u1, u2] -> Group 1 and [u2, u3] -> Group 2
    runner.input.selected.clear();
    runner.input.selected.insert(u1);
    runner.input.selected.insert(u2);
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Num1,
        KeyModifiers::CTRL,
        1.0,
        true,
        &mut audio,
    );
    runner.input.selected.clear();
    runner.input.selected.insert(u2);
    runner.input.selected.insert(u3);
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Num2,
        KeyModifiers::CTRL,
        1.5,
        true,
        &mut audio,
    );
    assert_eq!(runner.input.control_groups[1], vec![u1, u2]);
    assert_eq!(runner.input.control_groups[2], vec![u2, u3]);

    // Alt+3 -> STEAL [u2] into Group 3 (automatically removes u2 from Groups 1 and 2!)
    runner.input.selected.clear();
    runner.input.selected.insert(u2);
    let steal_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Num3,
        KeyModifiers::ALT,
        2.0,
        true,
        &mut audio,
    );
    assert_eq!(steal_out.control_group_slot, Some(3));
    assert_eq!(runner.input.control_groups[3], vec![u2]);
    assert_eq!(runner.input.control_groups[1], vec![u1]);
    assert_eq!(runner.input.control_groups[2], vec![u3]);
    assert_eq!(runner.input.unit_primary_control_group(u2), Some(3));

    // Alt+U -> UNGROUP selected [u1, u2] from ALL control groups!
    runner.input.selected.clear();
    runner.input.selected.insert(u1);
    runner.input.selected.insert(u2);
    let ungroup_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::U,
        KeyModifiers::ALT,
        2.5,
        true,
        &mut audio,
    );
    assert_eq!(ungroup_out.matched_action, Some(KeyAction::UngroupSelected));
    assert_eq!(runner.input.control_groups[1].len(), 0);
    assert_eq!(runner.input.control_groups[3].len(), 0);
    assert_eq!(runner.input.control_groups[2], vec![u3]);

    // Ctrl+Alt+2 -> CLEAR Group 2 completely!
    let clear_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Num2,
        KeyModifiers::CTRL_ALT,
        3.0,
        true,
        &mut audio,
    );
    assert_eq!(clear_out.control_group_slot, Some(2));
    assert_eq!(runner.input.control_groups[2].len(), 0);
}

#[test]
fn box_select_smart_priority_and_ctrl_drag_structures() {
    let mut runner = make_test_runner(1009);
    let mut audio = SynthAudioEngine::default();

    let tank = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([40.0, 40.0]))
        .expect("spawn tank");
    let fac = runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::LAND_FACTORY,
            vec2_from_f32([42.0, 40.0]),
        )
        .expect("spawn factory");

    // Normal box drag over tank + factory -> prioritizes mobile unit only
    let picked_normal = runner.input.finish_box_select_with_mods(
        &runner.world,
        [38.0, 38.0, 44.0, 42.0],
        false,
        false,
        &mut audio,
    );
    assert_eq!(picked_normal, 1);
    assert!(runner.input.selected.contains(&tank));
    assert!(!runner.input.selected.contains(&fac));

    // Ctrl+Drag over same box -> includes structures too!
    let picked_ctrl = runner.input.finish_box_select_with_mods(
        &runner.world,
        [38.0, 38.0, 44.0, 42.0],
        false,
        true,
        &mut audio,
    );
    assert_eq!(picked_ctrl, 2);
    assert!(runner.input.selected.contains(&tank));
    assert!(runner.input.selected.contains(&fac));
}

#[test]
fn subgroup_cycling_tab_shift_tab_and_click_filtering() {
    let mut runner = make_test_runner(1010);
    let mut audio = SynthAudioEngine::default();

    let bld = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([20.0, 20.0]))
        .expect("spawn builder");
    let t1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([22.0, 20.0]))
        .expect("spawn t1");
    let t2 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([23.0, 20.0]))
        .expect("spawn t2");
    let fac = runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::LAND_FACTORY,
            vec2_from_f32([25.0, 20.0]),
        )
        .expect("spawn fac");

    runner.input.selected.clear();
    runner.input.selected.insert(bld);
    runner.input.selected.insert(t1);
    runner.input.selected.insert(t2);
    runner.input.selected.insert(fac);

    let groups = runner.input.selection_subgroups(&runner.world);
    assert_eq!(groups.len(), 3);
    runner.input.active_subgroup_type = Some(groups[0].0);

    // Tab cycles forward: 0 -> 1 -> 2
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Tab,
        KeyModifiers::NONE,
        1.0,
        true,
        &mut audio,
    );
    assert_eq!(runner.input.active_subgroup_type, Some(groups[1].0));

    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Tab,
        KeyModifiers::NONE,
        1.2,
        true,
        &mut audio,
    );
    assert_eq!(runner.input.active_subgroup_type, Some(groups[2].0));

    // Shift+Tab cycles backward: 2 -> 1
    let rev = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Tab,
        KeyModifiers::SHIFT,
        1.4,
        true,
        &mut audio,
    );
    assert_eq!(
        rev.matched_action,
        Some(KeyAction::CycleSelectionSubgroupReverse)
    );
    assert_eq!(runner.input.active_subgroup_type, Some(groups[1].0));

    // Shift+Click subgroup chip removes all units of that type (remove TANK -> bld & fac remain)
    let rem = runner.input.remove_subgroup(&runner.world, unit_ids::TANK);
    assert_eq!(rem, 2);
    assert!(!runner.input.selected.contains(&t1));
    assert!(!runner.input.selected.contains(&t2));
    assert!(runner.input.selected.contains(&bld));
    assert!(runner.input.selected.contains(&fac));

    // Click subgroup chip isolates that unit type (isolate BUILDER -> only bld remains)
    let iso = runner
        .input
        .isolate_subgroup(&runner.world, unit_ids::BUILDER);
    assert_eq!(iso, 1);
    assert!(runner.input.selected.contains(&bld));
    assert!(!runner.input.selected.contains(&fac));
}

#[test]
fn rmb_drag_line_formation_spread_and_short_click_fallback() {
    let mut runner = make_test_runner(1011);
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();

    let mut tanks = Vec::new();
    for i in 0..4 {
        let t = runner
            .world
            .spawn_unit(
                TeamId(0),
                unit_ids::TANK,
                vec2_from_f32([20.0 + i as f32 * 2.0, 30.0]),
            )
            .expect("spawn tank");
        tanks.push(t);
    }
    runner.input.selected.clear();
    for &t in &tanks {
        runner.input.selected.insert(t);
    }

    // Direct slot math check: 4 units across [10, 20] -> [22, 20]
    let (slots, facing) = compute_line_formation_slots([10.0, 20.0], [22.0, 20.0], 4);
    assert_eq!(slots.len(), 4);
    assert!((slots[0].x.to_f32() - 10.0).abs() < 0.05);
    assert!((slots[1].x.to_f32() - 14.0).abs() < 0.05);
    assert!((slots[2].x.to_f32() - 18.0).abs() < 0.05);
    assert!((slots[3].x.to_f32() - 22.0).abs() < 0.05);
    // Left-to-right drag faces North (-Y => -PI/2)
    assert!((facing + std::f32::consts::FRAC_PI_2).abs() < 0.05);

    // Short RMB drag (< 1.5 tiles) -> no formation preview, falls back to normal single MoveSquad
    runner.input.begin_rmb_drag([30.0, 30.0]);
    runner
        .input
        .update_rmb_drag(&runner.world, [30.0 + FORMATION_DRAG_MIN_TILES * 0.5, 30.0]);
    assert!(runner.formation_drag_preview().is_none());
    let short_rep = runner.input.finish_rmb_drag(
        &mut runner.world,
        &mut path_bridge,
        [30.5, 30.0],
        false,
        true,
        1.0,
        &mut audio,
    );
    assert!(short_rep.forced_direct);
    assert_eq!(short_rep.commands.len(), 1);

    // Long RMB drag (>= 1.5 tiles) -> populates live formation_drag_preview & dispatches 4 Line moves
    runner.input.begin_rmb_drag([20.0, 42.0]);
    runner.input.update_rmb_drag(&runner.world, [32.0, 42.0]);
    let preview = runner
        .formation_drag_preview()
        .expect("expected live formation_drag_preview");
    assert_eq!(preview.len(), 4);
    assert!(runner.input.formation_drag_facing_rad.is_some());

    let spread_rep = runner.input.finish_rmb_drag(
        &mut runner.world,
        &mut path_bridge,
        [32.0, 42.0],
        false,
        false,
        2.0,
        &mut audio,
    );
    assert_eq!(spread_rep.commands.len(), 4);
    assert!(runner.formation_drag_preview().is_none());
    runner.enqueue_commands(spread_rep.commands);
    for &t in &tanks {
        assert_eq!(runner.active_waypoints.get(&t).map(Vec::len), Some(1));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn shift_waypoint_chaining_and_area_repair_reclaim() {
    let mut runner = make_test_runner(1012);
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();

    let tank = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([18.0, 20.0]))
        .expect("spawn tank");
    runner.input.selected.clear();
    runner.input.selected.insert(tank);

    // 1. Shift waypoint chaining across Move -> Shift+Move -> Shift+AttackMove -> Shift+Patrol
    let m1 = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [24.0, 20.0],
        false,
        false,
        1.0,
        &mut audio,
    );
    runner.enqueue_commands(m1.commands);
    let m2 = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [30.0, 24.0],
        true,
        false,
        2.0,
        &mut audio,
    );
    runner.enqueue_commands(m2.commands);
    runner.input.mode = CommandMode::AttackMove;
    let am = runner
        .input
        .confirm_modal_command(&runner.world, [36.0, 28.0], true, &mut audio);
    runner.enqueue_commands(am);
    runner.input.mode = CommandMode::Patrol;
    let pt = runner
        .input
        .confirm_modal_command(&runner.world, [40.0, 32.0], true, &mut audio);
    runner.enqueue_commands(pt);

    let chain = runner
        .active_waypoints
        .get(&tank)
        .expect("chained waypoints for tank");
    assert_eq!(chain.len(), 4);
    assert_eq!(chain[0].kind, WaypointKind::Move);
    assert_eq!(chain[1].kind, WaypointKind::Move);
    assert_eq!(chain[2].kind, WaypointKind::AttackMove);
    assert_eq!(chain[3].kind, WaypointKind::Patrol);

    // Stop clears waypoint chain cleanly
    let stop_cmd = runner.input.issue_stop().expect("stop cmd");
    runner.enqueue_command(stop_cmd);
    assert!(!runner.active_waypoints.contains_key(&tank));

    // 2. Area Repair (R): 3 damaged allies inside radius + 1 far outside
    let b1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([28.0, 28.0]))
        .expect("spawn b1");
    let a1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([30.0, 30.0]))
        .expect("spawn a1");
    let a2 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([32.0, 30.0]))
        .expect("spawn a2");
    let a3 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([31.0, 32.0]))
        .expect("spawn a3");
    let a_far = runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::HEAVY_TANK,
            vec2_from_f32([30.0 + AREA_ORDER_RADIUS_TILES * 2.5, 30.0]),
        )
        .expect("spawn a_far");
    let _ = runner.world.step(&[
        SimCommand::SandboxSetHealth {
            unit: a1,
            hp: 100,
            shield: None,
        },
        SimCommand::SandboxSetHealth {
            unit: a2,
            hp: 100,
            shield: None,
        },
        SimCommand::SandboxSetHealth {
            unit: a3,
            hp: 100,
            shield: None,
        },
        SimCommand::SandboxSetHealth {
            unit: a_far,
            hp: 100,
            shield: None,
        },
    ]);

    runner.input.selected.clear();
    runner.input.selected.insert(b1);
    runner.input.mode = CommandMode::Repair;
    let rpr_cmds =
        runner
            .input
            .confirm_modal_command(&runner.world, [31.0, 30.5], false, &mut audio);
    runner.enqueue_commands(rpr_cmds.clone());
    assert_eq!(
        rpr_cmds.len(),
        3,
        "O10: explicit area repair must enqueue all 3 targets atomically into the sim queue"
    );
    assert!(matches!(
        rpr_cmds.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::Repair { .. },
            ..
        })
    ));
    assert!(
        rpr_cmds[1..].iter().all(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::RepairQueued { queued: true, .. },
                ..
            }
        )),
        "subsequent area repair targets must be queued atomically"
    );
    assert_eq!(runner.active_waypoints.get(&b1).map(Vec::len), Some(3));

    // 3. Area Reclaim (E): 3 wrecks inside radius -> grabs all 3 into immediate + queued area reclaim
    // Keep the whole group inside direct sight, including the far edge of the area.
    runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([40.0, 42.0]))
        .expect("spawn spotter");
    let mut doomed = Vec::new();
    for offset in [[44.0, 44.0], [46.0, 44.0], [45.0, 46.0]] {
        let u = runner
            .world
            .spawn_unit(TeamId(1), unit_ids::HEAVY_TANK, vec2_from_f32(offset))
            .expect("spawn doomed unit");
        doomed.push(SimCommand::SandboxDestroyUnit { unit: u });
    }
    let _ = runner.world.step(&doomed);
    assert!(runner.world.wrecks().dense_slice().len() >= 3);
    for wreck in runner.world.wrecks().dense_slice() {
        let tile = runner.world.map().world_to_tile(wreck.pos);
        assert!(runner.world.fog().is_tile_visible(TeamId(0), tile));
    }

    runner.input.mode = CommandMode::Reclaim;
    let rclm_cmds =
        runner
            .input
            .confirm_modal_command(&runner.world, [45.0, 44.5], false, &mut audio);
    runner.enqueue_commands(rclm_cmds.clone());
    assert_eq!(
        rclm_cmds.len(),
        3,
        "O10: explicit area reclaim must enqueue all 3 wrecks atomically into the sim queue"
    );
    assert!(matches!(
        rclm_cmds.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::ReclaimTarget {
                target_wreck: Some(_),
                queued: false,
                ..
            },
            ..
        })
    ));
    assert!(
        rclm_cmds[1..].iter().all(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::ReclaimTarget {
                    target_wreck: Some(_),
                    queued: true,
                    ..
                },
                ..
            }
        )),
        "subsequent area reclaim wrecks must be queued atomically"
    );
}

#[test]
fn esc_pause_menu_and_victory_defeat_stats_lifecycle() {
    let (mut app, _tmp_data) = common::isolated_client_app("controls_esc_lifecycle");
    app.launch_skirmish(false);
    let mut audio = SynthAudioEngine::default();

    // 1. Esc hierarchy: with empty selection in Normal mode, Esc opens Pause Menu; Esc again closes it!
    app.runner.input.selected.clear();
    app.runner.input.mode = CommandMode::Normal;
    assert!(!app.runner.input.show_pause_menu);
    let esc_open = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Escape,
        KeyModifiers::NONE,
        1.0,
        true,
        &mut audio,
    );
    assert!(esc_open.toggled_pause_menu);
    assert!(app.runner.input.show_pause_menu);

    // Render Pause Menu + In-Game Settings Modal via ClientApp::draw_ui
    let ctx = egui::Context::default();
    let mut out1 = ctx.run_ui(egui::RawInput::default(), |ui| {
        app.draw_ui(ui);
    });
    out1.textures_delta.clear();

    app.runner.input.show_in_game_settings = true;
    let mut out2 = ctx.run_ui(egui::RawInput::default(), |ui| {
        app.draw_ui(ui);
    });
    out2.textures_delta.clear();

    // Esc closes Settings -> then Esc closes Pause Menu
    let _ = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Escape,
        KeyModifiers::NONE,
        1.5,
        true,
        &mut audio,
    );
    assert!(!app.runner.input.show_in_game_settings);
    assert!(app.runner.input.show_pause_menu);

    let esc_close = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Escape,
        KeyModifiers::NONE,
        2.0,
        true,
        &mut audio,
    );
    assert!(esc_close.toggled_pause_menu);
    assert!(!app.runner.input.show_pause_menu);

    // 2. Step ticks & eliminate all enemy units -> automatic Victory + accurate team stats!
    app.runner.step_single_tick(RenderQuality::High);
    let enemy_ids: Vec<_> = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team != app.runner.input.local_team)
        .map(|u| SimCommand::SandboxDestroyUnit { unit: u.id })
        .collect();
    assert_ne!(enemy_ids.len(), 0);
    app.runner.enqueue_commands(enemy_ids);
    // The opening check has passed. The next elimination check is on tick 64.
    for tick in 2..64 {
        app.runner.step_single_tick(RenderQuality::High);
        assert_eq!(
            app.runner.match_outcome, None,
            "early outcome on tick {tick}"
        );
    }
    app.runner.step_single_tick(RenderQuality::High);
    assert_eq!(app.runner.world.tick().0, 64);
    assert_eq!(
        app.runner.match_outcome,
        Some(MatchOutcome::Victory {
            winner_team: app.runner.input.local_team
        })
    );
    let stats = app.runner.ordered_team_stats();
    assert!(stats.len() >= 2);
    assert!(stats.iter().any(|s| s.units_lost > 0));
    assert!(stats.iter().all(|s| s.total_credits_earned > 0));

    // Render Victory Stats Screen cleanly
    let mut out_v = ctx.run_ui(egui::RawInput::default(), |ui| {
        app.draw_ui(ui);
    });
    out_v.textures_delta.clear();

    // 3. Surrender triggers Defeat stats screen and renders cleanly
    app.launch_skirmish(false);
    app.runner.trigger_surrender();
    assert!(matches!(
        app.runner.match_outcome,
        Some(MatchOutcome::Defeat { .. })
    ));
    let mut out_d = ctx.run_ui(egui::RawInput::default(), |ui| {
        app.draw_ui(ui);
    });
    out_d.textures_delta.clear();
}

#[test]
fn controls_doc_matches_keybinds_and_f1_overlay_one_to_one() {
    let doc_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root")
        .join("docs/CONTROLS.md");
    let doc = std::fs::read_to_string(&doc_path).expect("read docs/CONTROLS.md");

    let cfg = KeybindConfig::rusted_warfare_defaults();
    let rows = cfg.all_doc_rows();
    assert_eq!(rows.len(), KeyAction::ALL.len());

    // Every KeyAction's primary shortcut or canonical feature label must be documented in docs/CONTROLS.md!
    for row in &rows {
        let needle = match row.action {
            KeyAction::SetRally => "Set Rally",
            KeyAction::ToggleSubmerge => "Submerge",
            KeyAction::UseAbility1 | KeyAction::UseAbility2 => "UseAbility",
            _ => match row.primary_label.as_str() {
                "PgUp" => "PageUp",
                "PgDn" => "PageDown",
                "Del" => "Delete",
                other => other,
            },
        };
        assert!(
            doc.contains(needle),
            "docs/CONTROLS.md missing keybind '{}' for action {:?}",
            row.primary_label,
            row.action
        );
    }

    // Verify new Wave 7 batch/control-group/lifecycle shortcuts are documented
    for required in [
        "Alt+0..9",
        "Alt+U",
        "Ctrl+Alt+0..9",
        "Shift+Tab",
        "Ctrl + Drag",
        "RMB Drag",
        "Area Repair",
        "Area Reclaim",
        "Pause Menu",
    ] {
        assert!(
            doc.contains(required),
            "docs/CONTROLS.md missing required Wave 7 control documentation: '{required}'"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn rw_v115_control_groups_cycling_speed_steps_and_desktop_defaults() {
    let mut runner = make_test_runner(2026);
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();

    // 1. Desktop preference defaults match expected defaults
    let default_settings = rw_client::ClientSettings::default();
    assert!(default_settings.double_click_attack_move);
    assert!(default_settings.minimap_ally_colors);
    assert!(default_settings.always_show_hp);
    assert!(runner.input.double_click_attack_move);
    assert!(runner.input.minimap_ally_colors);
    assert!(runner.always_show_hp_bars);

    // Double right-click open ground 180 ms apart dispatches AttackMove by default
    let tank = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([20.0, 20.0]))
        .expect("spawn tank");
    runner.input.selected.clear();
    runner.input.selected.insert(tank);
    let first_click = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [36.0, 20.0],
        false,
        false,
        10.0,
        &mut audio,
    );
    assert!(matches!(
        first_click.commands.first(),
        Some(SimCommand::MoveSquad { .. })
    ));
    let second_click = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [36.0, 20.0],
        false,
        false,
        10.18,
        &mut audio,
    );
    assert!(
        matches!(
            second_click.commands.first(),
            Some(SimCommand::Player {
                command: PlayerCommand::AttackMove { .. },
                ..
            })
        ),
        "Default double-click must dispatch AttackMove, got {:?}",
        second_click.commands
    );

    // 2. Control groups: empty recall clears selection, last-member double-tap, strict < 700 ms per group
    let u_left = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([18.0, 32.0]))
        .expect("spawn u_left");
    let u_right = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([50.0, 32.0]))
        .expect("spawn u_right");
    let u_other = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([30.0, 48.0]))
        .expect("spawn u_other");

    // Empty group 9 recall clears existing selection
    runner.input.selected.clear();
    runner.input.selected.insert(u_left);
    let empty_recall = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Num9,
        KeyModifiers::NONE,
        20.0,
        true,
        &mut audio,
    );
    assert_eq!(empty_recall.control_group_slot, Some(9));
    assert!(
        runner.input.selected.is_empty(),
        "Recalling empty control group must clear selection"
    );

    // Group 1 holds [u_left, u_right] in insertion order; Group 2 holds [u_other]
    runner.input.selected.clear();
    runner.input.selected.insert(u_left);
    let _ = runner
        .input
        .press_control_group_key(1, &runner.world, true, false, false, 21.0);
    runner.input.selected.clear();
    runner.input.selected.insert(u_right);
    let _ = runner
        .input
        .press_control_group_key(1, &runner.world, true, true, false, 21.1);
    runner.input.selected.clear();
    runner.input.selected.insert(u_other);
    let _ = runner
        .input
        .press_control_group_key(2, &runner.world, true, false, false, 21.2);

    // Exact 0.700s boundary must NOT center camera (strict `< 700 ms`)
    runner.input.camera.center = [5.0, 5.0];
    let (c1, centered1) =
        runner
            .input
            .press_control_group_key(1, &runner.world, false, false, false, 30.0);
    assert_eq!(c1, 2);
    assert!(!centered1);
    let (c2, centered2) =
        runner
            .input
            .press_control_group_key(1, &runner.world, false, false, false, 30.70);
    assert_eq!(c2, 2);
    assert!(
        !centered2,
        "Exact 700 ms interval must not trigger double-tap centering"
    );

    // Per-group timing: tap 1 (at 30.70) -> tap 2 (at 30.90) -> tap 1 (at 31.20, delta 0.50 < 0.70)
    // MUST center on group 1's LAST qualifying member (`u_right` at [50.0, 32.0]), NOT midpoint [34.0, 32.0]!
    let _ = runner
        .input
        .press_control_group_key(2, &runner.world, false, false, false, 30.90);
    let (c3, centered3) =
        runner
            .input
            .press_control_group_key(1, &runner.world, false, false, false, 31.20);
    assert_eq!(c3, 2);
    assert!(
        centered3,
        "Per-group timing must preserve group 1 window across group 2 tap"
    );
    assert!((runner.input.camera.center[0] - 50.0).abs() < 0.1);
    assert!((runner.input.camera.center[1] - 32.0).abs() < 0.1);

    // 3. Ctrl+L / Ctrl+F strict cycling filters (no Mech Factory on Ctrl+L; Ctrl+F skips all stock T1/T2/T3 Fabricators)
    let reg = runner.world.registry().clone();
    let mech_fac_ty = reg.unit_by_code_name("mech_factory_t1").map(|u| u.id);
    if let Some(mf_ty) = mech_fac_ty {
        let _mf = runner
            .world
            .spawn_unit(TeamId(0), mf_ty, vec2_from_f32([26.0, 26.0]))
            .expect("spawn mech factory");
        assert!(
            runner
                .input
                .select_next_land_factory(&runner.world, false)
                .is_none(),
            "Ctrl+L must not select Mech Factory when no Land Factory exists"
        );
    }
    for (idx, code_name) in ["fabricator_t1", "fabricator_t2", "fabricator_t3"]
        .iter()
        .enumerate()
    {
        if let Some(fab_ty) = reg.unit_by_code_name(code_name).map(|u| u.id) {
            let x = 30.0 + (idx as f32) * 3.0;
            let _fab = runner
                .world
                .spawn_unit(TeamId(0), fab_ty, vec2_from_f32([x, 26.0]))
                .expect("spawn fabricator");
        }
    }
    runner.input.selected.clear();
    runner.input.selected.insert(u_left);
    let cam_before = runner.input.camera.center;
    assert!(
        runner
            .input
            .select_next_upgradable_fabricator(&runner.world, true)
            .is_none(),
        "Ctrl+F must skip stock T1, T2, and T3 Fabricators"
    );
    let ctrl_f_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::F,
        KeyModifiers::CTRL,
        32.0,
        true,
        &mut audio,
    );
    assert_eq!(ctrl_f_out.matched_action, Some(KeyAction::CycleFabricators));
    assert!(
        !ctrl_f_out.centered_camera,
        "Ctrl+F must not move camera when skipping stock Fabricators"
    );
    assert_eq!(
        runner.input.camera.center, cam_before,
        "Ctrl+F must leave camera unchanged"
    );
    assert!(
        runner.input.selected.contains(&u_left) && runner.input.selected.len() == 1,
        "Ctrl+F must leave existing selection unchanged"
    );

    // 4. Adaptive speed-down strict thresholds: 2.0 -> 1.5, 6.0 -> 4.0, 16.0 -> 12.0
    assert!((rw_client::match_runner::rw_step_speed_slower(2.0, 0.25) - 1.5).abs() < 1e-4);
    assert!((rw_client::match_runner::rw_step_speed_slower(6.0, 0.25) - 4.0).abs() < 1e-4);
    assert!((rw_client::match_runner::rw_step_speed_slower(16.0, 0.25) - 12.0).abs() < 1e-4);
}

#[test]
fn keyboard_stance_cycle_applies_all_six_states_to_the_selection() {
    let mut runner = make_test_runner(458);
    runner.input.selected.clear();
    assert!(runner.input.cycle_stance(&runner.world).is_none());
    for x in [22.0, 25.0] {
        let id = runner
            .world
            .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([x, 46.0]))
            .expect("spawn tank");
        runner.input.selected.insert(id);
    }
    let mut audio = SynthAudioEngine::default();
    let mut settings = rw_client::ClientSettings::default();
    runner.input.sync_from_settings(&settings);
    let stock = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::O,
        KeyModifiers::NONE,
        1.0,
        true,
        &mut audio,
    );
    assert_eq!(stock.matched_action, None);
    assert_eq!(stock.commands, []);
    settings.enable_stance_cycle_hotkey = true;
    runner.input.sync_from_settings(&settings);
    for expected in [
        Stance::HoldFire,
        Stance::Scout,
        Stance::ReturnFire,
        Stance::Aggressive,
        Stance::Defensive,
        Stance::HoldPosition,
    ] {
        let out = runner.input.dispatch_key_press(
            &runner.world,
            KeyCode::O,
            KeyModifiers::NONE,
            2.0,
            true,
            &mut audio,
        );
        assert_eq!(out.matched_action, Some(KeyAction::CycleStance));
        assert!(matches!(
            out.commands.as_slice(),
            [SimCommand::Player {
                command: PlayerCommand::SetStance { .. },
                ..
            }]
        ));
        runner.world.step(&out.commands);
        for &id in &runner.input.selected {
            assert_eq!(
                runner.world.unit(id).expect("selected tank").stance,
                expected
            );
        }
    }

    runner
        .input
        .keybinds
        .rebind(KeyAction::CycleStance, KeyChord::alt(KeyCode::O), None);
    settings.enable_stance_cycle_hotkey = false;
    runner.input.sync_from_settings(&settings);
    let disabled = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::O,
        KeyModifiers::ALT,
        3.0,
        true,
        &mut audio,
    );
    assert_eq!(disabled.matched_action, None);
    assert_eq!(disabled.commands, []);
}

#[test]
fn ground_double_click_has_strict_half_second_window_with_both_preferences() {
    let mut runner = make_test_runner(3801);
    let mut bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();
    let tank = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([20.0, 20.0]))
        .unwrap();
    runner.input.selected.clear();
    runner.input.selected.insert(tank);
    for enabled in [true, false] {
        runner.input.sync_from_settings(&rw_client::ClientSettings {
            double_click_attack_move: enabled,
            ..Default::default()
        });
        for delta in [0.18, 0.34, 0.36, 0.40, 0.499, 0.500] {
            runner.input.on_focus_lost();
            let mut click = |time| {
                runner.input.right_click_order(
                    &mut runner.world,
                    &mut bridge,
                    [36.0, 20.0],
                    false,
                    false,
                    time,
                    &mut audio,
                )
            };
            let first = click(2.0);
            assert!(matches!(
                first.commands.first(),
                Some(SimCommand::MoveSquad { .. })
            ));
            assert!(!first.forced_direct);
            let second = click(2.0 + delta);
            assert_eq!(
                second.forced_direct,
                !enabled && delta < 0.5,
                "delta={delta}"
            );
            if enabled && delta < 0.5 {
                assert!(
                    matches!(
                        second.commands.first(),
                        Some(SimCommand::Player {
                            command: PlayerCommand::AttackMove { .. },
                            ..
                        })
                    ),
                    "delta={delta}"
                );
            } else {
                assert!(
                    matches!(second.commands.first(), Some(SimCommand::MoveSquad { .. })),
                    "delta={delta}"
                );
            }
        }
    }
}

#[test]
fn ground_double_click_requires_an_armed_mobile_unit_in_the_selection() {
    let mut runner = make_test_runner(3803);
    let mut bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();
    let builder = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([18.0, 20.0]))
        .unwrap();
    let tank = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([20.0, 20.0]))
        .unwrap();
    runner.input.selected.clear();
    runner.input.selected.insert(builder);
    for armed in [false, true] {
        if armed {
            runner.input.selected.insert(tank);
        }
        runner.input.on_focus_lost();
        let mut click = |time| {
            runner.input.right_click_order(
                &mut runner.world,
                &mut bridge,
                [36.0, 20.0],
                false,
                false,
                time,
                &mut audio,
            )
        };
        let _ = click(1.0);
        let second = click(1.4);
        if armed {
            assert!(matches!(
                second.commands.first(),
                Some(SimCommand::Player {
                    command: PlayerCommand::AttackMove { .. },
                    ..
                })
            ));
        } else {
            assert!(matches!(
                second.commands.first(),
                Some(SimCommand::MoveSquad { .. })
            ));
        }
    }
}

#[test]
fn ground_double_click_uses_screen_distance_at_each_press_and_current_ui_scale() {
    let mut runner = make_test_runner(3802);
    let mut bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();
    let tank = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([20.0, 20.0]))
        .unwrap();
    runner.input.selected.clear();
    runner.input.selected.insert(tank);
    for zoom in [1.0, 8.0, 32.0] {
        for (scale, pixels, double) in [
            (1.0, [9.0, 0.0], true),
            (1.0, [6.0, 8.0], false),
            (1.0, [10.0, 0.0], false),
            (1.0, [12.0, 0.0], false),
            (1.5, [12.0, 0.0], true),
            (1.5, [15.0, 0.0], false),
            (0.75, [8.0, 0.0], false),
        ] {
            let input = &mut runner.input;
            input.on_focus_lost();
            input.sync_from_settings(&rw_client::ClientSettings {
                ui_scale: scale,
                ..Default::default()
            });
            input.camera.center = [32.0, 20.0];
            input.camera.zoom = 16.0;
            let _ = input.right_click_order(
                &mut runner.world,
                &mut bridge,
                [32.0, 20.0],
                false,
                false,
                2.0,
                &mut audio,
            );
            input.camera.center = [38.0, 20.0];
            input.camera.zoom = zoom;
            let position = [38.0 + pixels[0] / zoom, 20.0 + pixels[1] / zoom];
            let second = input.right_click_order(
                &mut runner.world,
                &mut bridge,
                position,
                false,
                false,
                2.4,
                &mut audio,
            );
            assert_eq!(
                matches!(
                    second.commands.first(),
                    Some(SimCommand::Player {
                        command: PlayerCommand::AttackMove { .. },
                        ..
                    })
                ),
                double,
                "zoom={zoom}, scale={scale}, offset={pixels:?}"
            );
        }
    }
}
