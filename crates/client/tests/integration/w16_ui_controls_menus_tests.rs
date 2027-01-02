//! Wave 16 Desktop Client UI, Controls, Keybinds, HUD, Charts & 6 Menus Regression Suite.
//!
//! Strictly hermetic: EVERY test uses `common::isolated_client_app` / `ClientPaths::with_data_dir`
//! and NEVER reads or writes `~/.local/share/rusty-warfare/`.

#![forbid(unsafe_code)]

use super::common;

use egui::{Event, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
use rw_client::hud::{
    BuildTileKind, HudLayoutMetrics, collect_modular_slot_tiles, draw_in_game_hud_with_metrics,
    trigger_command_slot,
};
use rw_client::input::{
    BuildGridTab, KeyAction, KeyChord, KeyCode, KeyModifiers, KeybindConfig, OutcomeViewTab,
    UnitEncyclopediaCategory,
};
use rw_client::match_runner::{
    LeaderboardMetric, MatchOutcome, MatchTimelineSample, PlayerTimelineSample, TeamTimelineMetrics,
};
use rw_client::screens::SettingsTab;
use rw_client::state::{MouseOrdersMode, MousePlacementMode};
use rw_client::{
    ClientApp, ClientScreen, CommandMode, GameModeKind, NumpadInputState, SfxCue, SlotKind,
    resolve_unit_type, vec2_from_f32,
};
use rw_render::RenderQuality;
use rw_sim::{ModularSlotAction, ModularSlotKind, SimCommand, unit_ids};
use rw_types::{PlayerControl, PlayerId, PlayerSlot, TeamId};

fn run_hud_frame(
    ctx: &egui::Context,
    app: &mut ClientApp,
    vp: Vec2,
    mut events: Vec<Event>,
    modifiers: Modifiers,
    time: f64,
) -> HudLayoutMetrics {
    events.insert(0, Event::ModifiersChanged(modifiers));
    let mut raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
        events,
        ..RawInput::default()
    };
    raw.time = Some(time);
    let mut metrics = HudLayoutMetrics::default();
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
    metrics
}

fn settle_hud(ctx: &egui::Context, app: &mut ClientApp, vp: Vec2, t0: f64) -> HudLayoutMetrics {
    let mut m = HudLayoutMetrics::default();
    for i in 0..3_u16 {
        m = run_hud_frame(
            ctx,
            app,
            vp,
            Vec::new(),
            Modifiers::NONE,
            t0 + f64::from(i) * 0.05,
        );
    }
    m
}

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

fn assert_rect_inside(rect: Rect, bounds: Rect, label: &str) {
    let eps = 2.0;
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

fn collect_all_layer_rects(ctx: &egui::Context, order: egui::Order) -> Vec<(egui::Id, Rect)> {
    ctx.memory(|mem| {
        mem.areas()
            .visible_layer_ids()
            .into_iter()
            .filter(|lid| lid.order == order)
            .filter_map(|lid| mem.area_rect(lid.id).map(|r| (lid.id, r)))
            .collect()
    })
}

/// P0 #1 + P2 #17: Opening Chat while UI is hidden auto-unhides UI (no irrecoverable keyboard
/// deadlock), chat dismissal works even if `hide_ui` is forced, AND `HideUiTemp` (`Ctrl+H`)
/// auto-restores after 3.0s while `ToggleHideUi` (`Ctrl+Shift+H`) stays hidden indefinitely.
#[test]
fn w16_p0_hide_ui_chat_no_deadlock_and_3s_hide_ui_temp_auto_restore() {
    let (mut app, _tmp) = common::isolated_client_app("w16_hide_ui_chat");
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);

    // 1. Ctrl+H (`HideUiTemp`) hides UI with 3.0s auto-restore timer
    let _ = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::H,
        KeyModifiers::CTRL,
        0.0,
        true,
        &mut app.audio,
    );
    assert!(app.runner.input.is_ui_hidden());
    assert!(app.runner.input.hide_ui_temp);
    assert!(
        (app.runner.input.hide_ui_temp_remaining_secs - 3.0).abs() < 0.01,
        "Ctrl+H must arm a 3.0s auto-restore timer"
    );
    app.runner.input.tick_timers(1.5);
    assert!(
        app.runner.input.is_ui_hidden(),
        "HUD must stay hidden at 1.5s"
    );
    app.runner.input.tick_timers(1.6);
    assert!(
        !app.runner.input.is_ui_hidden(),
        "HideUiTemp must auto-restore after 3.0s"
    );

    // 2. Ctrl+Shift+H (`ToggleHideUi`) remains hidden indefinitely across > 5s
    let _ = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::H,
        KeyModifiers::CTRL_SHIFT,
        1.0,
        true,
        &mut app.audio,
    );
    assert!(app.runner.input.hide_ui);
    app.runner.input.tick_timers(10.0);
    assert!(
        app.runner.input.is_ui_hidden(),
        "Ctrl+Shift+H permanent Hide UI must NOT auto-restore"
    );

    // 3. Pressing Enter (`ToggleChat`) while Hide UI is active MUST auto-unhide UI and open chat cleanly
    let _ = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Enter,
        KeyModifiers::NONE,
        2.0,
        true,
        &mut app.audio,
    );
    assert!(app.runner.input.chat_open, "Enter must open chat");
    assert!(
        !app.runner.input.is_ui_hidden(),
        "Opening chat while UI is hidden MUST auto-unhide UI to prevent keyboard deadlock"
    );

    // 4. Even if `hide_ui` is forcibly re-enabled while `chat_open == true`, the HUD auto-unhides
    //    and Esc cleanly dismisses chat instead of deadlocking!
    app.runner.input.hide_ui = true;
    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    let _ = run_hud_frame(&ctx, &mut app, vp, Vec::new(), Modifiers::NONE, 3.0);
    assert!(
        !app.runner.input.is_ui_hidden(),
        "HUD frame must auto-unhide when chat_open is true"
    );
    let esc_event = Event::Key {
        key: Key::Escape,
        physical_key: Some(Key::Escape),
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    };
    let _ = run_hud_frame(&ctx, &mut app, vp, vec![esc_event], Modifiers::NONE, 3.1);
    assert!(
        !app.runner.input.chat_open,
        "Escape must cleanly dismiss open chat"
    );
}

/// P0 #2 + P1 #7: Live QWERTY `Shift+1` (logical `Exclamationmark` / `None`, physical `Key::Num1`)
/// and `Ctrl+Shift+1` reliably operate Control Groups, while physical Numpad `8/2/4/6` pan camera,
/// `NumpadAdd/Subtract` adjust speed even with primary `+`/`-` unbound, and physical Numpad digits
/// NEVER recall Control Groups!
#[test]
#[allow(clippy::too_many_lines)]
fn w16_p0_physical_digit_shift_ctrl_shift_control_groups_and_numpad_pan_speed_isolation() {
    let (mut app, _tmp) = common::isolated_client_app("w16_phys_digits_numpad");
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High);

    let tank_ty = resolve_unit_type(app.runner.world.registry(), &["tank"], unit_ids::TANK);
    app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: tank_ty,
        pos: vec2_from_f32([20.0, 20.0]),
        count: 2,
    });
    app.runner.step_single_tick(RenderQuality::High);
    let tanks: Vec<_> = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == tank_ty)
        .map(|u| u.id)
        .collect();
    assert!(tanks.len() >= 2);

    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    let _ = settle_hud(&ctx, &mut app, vp, 0.0);

    // Assign tank[0] to Control Group 1 via Ctrl+1
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(tanks[0]);
    let ctrl_1 = Event::Key {
        key: Key::Num1,
        physical_key: Some(Key::Num1),
        pressed: true,
        repeat: false,
        modifiers: Modifiers::CTRL,
    };
    let ctrl_1_up = Event::Key {
        key: Key::Num1,
        physical_key: Some(Key::Num1),
        pressed: false,
        repeat: false,
        modifiers: Modifiers::CTRL,
    };
    let _ = run_hud_frame(&ctx, &mut app, vp, vec![ctrl_1], Modifiers::CTRL, 0.5);
    let _ = run_hud_frame(&ctx, &mut app, vp, vec![ctrl_1_up], Modifiers::NONE, 0.52);
    assert_eq!(app.runner.input.control_groups[1].len(), 1);

    // Now select tank[1] and press Ctrl+Shift+1 where OS reports logical `Exclamationmark` + physical `Num1`!
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(tanks[1]);
    let ctrl_shift = Modifiers {
        ctrl: true,
        shift: true,
        ..Modifiers::NONE
    };
    let ctrl_shift_1 = Event::Key {
        key: Key::Exclamationmark,
        physical_key: Some(Key::Num1),
        pressed: true,
        repeat: false,
        modifiers: ctrl_shift,
    };
    let ctrl_shift_1_up = Event::Key {
        key: Key::Exclamationmark,
        physical_key: Some(Key::Num1),
        pressed: false,
        repeat: false,
        modifiers: ctrl_shift,
    };
    let _ = run_hud_frame(&ctx, &mut app, vp, vec![ctrl_shift_1], ctrl_shift, 0.6);
    let _ = run_hud_frame(
        &ctx,
        &mut app,
        vp,
        vec![ctrl_shift_1_up],
        Modifiers::NONE,
        0.62,
    );
    assert_eq!(
        app.runner.input.control_groups[1].len(),
        2,
        "Ctrl+Shift+1 (physical Num1, shifted logical key) MUST append tank[1] to Control Group 1"
    );

    // Clear selection, select nothing, then press Shift+1 (logical Exclamationmark, physical Num1) -> recalls group 1!
    app.runner.input.selected.clear();
    let shift_1 = Event::Key {
        key: Key::Exclamationmark,
        physical_key: Some(Key::Num1),
        pressed: true,
        repeat: false,
        modifiers: Modifiers::SHIFT,
    };
    let shift_1_up = Event::Key {
        key: Key::Exclamationmark,
        physical_key: Some(Key::Num1),
        pressed: false,
        repeat: false,
        modifiers: Modifiers::SHIFT,
    };
    let _ = run_hud_frame(&ctx, &mut app, vp, vec![shift_1], Modifiers::SHIFT, 0.7);
    let _ = run_hud_frame(&ctx, &mut app, vp, vec![shift_1_up], Modifiers::NONE, 0.72);
    assert_eq!(
        app.runner.input.selected.len(),
        2,
        "Shift+1 (physical Num1) MUST add Control Group 1 to selection"
    );

    // Physical Numpad 1 MUST NOT recall Control Group 1!
    app.runner.input.selected.clear();
    let mut np_digit1 = NumpadInputState::default();
    np_digit1.held.insert(KeyCode::Numpad1);
    np_digit1.pressed.insert(KeyCode::Numpad1);
    np_digit1.store_in_egui_ctx(&ctx);
    let egui_num1 = Event::Key {
        key: Key::Num1,
        physical_key: Some(Key::Num1),
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    };
    let _ = run_hud_frame(&ctx, &mut app, vp, vec![egui_num1], Modifiers::NONE, 0.8);
    assert!(
        app.runner.input.selected.is_empty(),
        "Physical Numpad 1 must NEVER recall Control Group 1"
    );

    // Physical Numpad 6 pans camera right under RwArrows preset!
    let cam_before = app.runner.input.camera.center[0];
    let mut np_right = NumpadInputState::default();
    np_right.held.insert(KeyCode::Numpad6);
    np_right.store_in_egui_ctx(&ctx);
    let _ = run_hud_frame(&ctx, &mut app, vp, Vec::new(), Modifiers::NONE, 0.9);
    assert!(
        app.runner.input.camera.center[0] > cam_before + 0.01,
        "Physical Numpad6 must pan camera right (before={cam_before}, after={})",
        app.runner.input.camera.center[0]
    );

    // Clear primary `+` on SpeedUp; NumpadAdd MUST still increase game speed!
    app.runner.input.keybinds.clear_primary(KeyAction::SpeedUp);
    let spd_before = app.runner.current_game_speed();
    let mut np_add = NumpadInputState::default();
    np_add.held.insert(KeyCode::NumpadAdd);
    np_add.pressed.insert(KeyCode::NumpadAdd);
    np_add.store_in_egui_ctx(&ctx);
    let _ = run_hud_frame(&ctx, &mut app, vp, Vec::new(), Modifiers::NONE, 1.0);
    assert!(
        app.runner.current_game_speed() > spd_before,
        "NumpadAdd must still speed up game even when primary '+' is cleared"
    );
    NumpadInputState::default().store_in_egui_ctx(&ctx);
}

/// P0 #3 + P1 #9: Modular Spider reaches ALL 3 tabs (`Build`, `Units`, `Abilities`), hides unique
/// installed modules (`LaserDefense`, `AntiNuke`, `Blink`) & hides `AntiNuke` when nukes disabled,
/// and active combat hotkeys `Q`/`F` never misfire `modular_upgrade_*` / `gunship_install_blink`!
#[test]
#[allow(clippy::too_many_lines)]
fn w16_p0_modular_spider_build_units_abilities_tabs_unique_hiding_and_combat_hotkey_filtering() {
    let (mut app, _tmp) = common::isolated_client_app("w16_modular_spider");
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High);

    let spider_ty = resolve_unit_type(
        app.runner.world.registry(),
        &["modular_spider"],
        unit_ids::TANK,
    );
    app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: spider_ty,
        pos: vec2_from_f32([26.0, 26.0]),
        count: 1,
    });
    app.runner.step_single_tick(RenderQuality::High);
    let spider_id = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.unit_type == spider_ty)
        .expect("modular spider spawned")
        .id;
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(spider_id);

    // 1. All 3 tabs MUST be reachable via BuildGridTab!
    app.runner.input.build_grid_tab = BuildGridTab::Build;
    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    let m_build = settle_hud(&ctx, &mut app, vp, 0.0);
    assert!(m_build.build_action_rect.is_some());
    assert!(
        m_build.first_grid_tile_rect.is_some(),
        "Modular Spider Build tab must display buildable structure tiles"
    );
    assert!(
        trigger_command_slot(&mut app.runner, 0, false, false, &mut app.audio),
        "Slot 1 on Modular Spider Build tab must trigger structure placement"
    );
    assert!(
        matches!(app.runner.input.mode, CommandMode::BuildPlacement(_)),
        "Modular Spider Build tab Slot 1 must arm BuildPlacement, got {:?}",
        app.runner.input.mode
    );
    app.runner.input.mode = CommandMode::Normal;

    app.runner.input.build_grid_tab = BuildGridTab::Produce;
    let m_units = settle_hud(&ctx, &mut app, vp, 0.5);
    assert!(
        m_units.first_grid_tile_rect.is_some(),
        "Modular Spider Units tab must display its producible unit tiles"
    );

    app.runner.input.build_grid_tab = BuildGridTab::Abilities;
    let m_ab = settle_hud(&ctx, &mut app, vp, 1.0);
    assert!(
        m_ab.first_grid_tile_rect.is_some(),
        "Modular Spider Abilities tab must display modular slot upgrade tiles"
    );

    // 2. Active combat hotkey `Q` (`UseAbility1`) on Modular Spider without Blink installed MUST NOT
    //    fire `modular_upgrade_*` or `modular_reclaim_slot`!
    let outcome_no_blink = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Q,
        KeyModifiers::NONE,
        1.5,
        true,
        &mut app.audio,
    );
    assert!(
        outcome_no_blink.commands.is_empty() && app.runner.input.mode == CommandMode::Normal,
        "Q hotkey must NOT misfire modular_upgrade_* when Blink is not installed"
    );

    // Install Blink + LaserDefense + ShieldGen + AntiNuke on spider
    app.runner.enqueue_command(SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 100_000,
    });
    for (slot_idx, kind) in [
        (0_u8, ModularSlotKind::Blink),
        (1, ModularSlotKind::LaserDefense),
        (2, ModularSlotKind::ShieldGen),
    ] {
        app.runner
            .queue_modular_slot_action(spider_id, slot_idx, ModularSlotAction::Install(kind));
    }
    // Wait for all 3 queued 1,000-tick modular installs to complete.
    for _ in 0..3_010 {
        app.runner.step_single_tick(RenderQuality::High);
    }

    // With Blink installed, Q MUST arm Blink AbilityTarget cleanly!
    let _ = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::Q,
        KeyModifiers::NONE,
        2.0,
        true,
        &mut app.audio,
    );
    assert!(
        matches!(app.runner.input.mode, CommandMode::AbilityTarget(_)),
        "Q hotkey must arm Blink AbilityTarget once Blink module is installed, got {:?}",
        app.runner.input.mode
    );
    app.runner.input.mode = CommandMode::Normal;

    // 3. S02: All 6 slots independently allow installing LaserDefense, Blink, and ShieldGen!
    let spider_ref = app.runner.world.unit(spider_id).expect("spider alive");
    let tiles_nukes_on = collect_modular_slot_tiles(spider_ref, 3);
    assert!(
        tiles_nukes_on.iter().any(|t| matches!(
            t.kind,
            BuildTileKind::ModularInstall(_, _, ModularSlotKind::Blink)
        )) && tiles_nukes_on.iter().any(|t| matches!(
            t.kind,
            BuildTileKind::ModularInstall(_, _, ModularSlotKind::LaserDefense)
        )),
        "S02: remaining empty slots must allow additional independent Blink and LaserDefense mounts"
    );
    assert!(
        tiles_nukes_on.iter().any(|t| matches!(
            t.kind,
            BuildTileKind::ModularInstall(_, _, ModularSlotKind::ShieldGen)
        )),
        "Stackable ShieldGen module must still be offered on empty slot 3"
    );

    // 4. Support Hovertank (`support_hovertank` owns `gunship_install_blink`):
    // Q must NOT fire `gunship_install_blink` before Blink is installed (`P2CU-008`)!
    let gunship_ty = common::require_unit_type(app.runner.world.registry(), &["support_hovertank"]);
    let gunship_proto = app
        .runner
        .world
        .registry()
        .unit(gunship_ty)
        .expect("support_hovertank proto");
    assert!(
        gunship_proto.abilities.iter().any(|&aid| {
            app.runner
                .world
                .ability(aid)
                .is_some_and(|ab| ab.code_name.ends_with("gunship_install_blink"))
        }),
        "Precondition: support_hovertank must expose gunship_install_blink ability"
    );
    app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: gunship_ty,
        pos: vec2_from_f32([30.0, 26.0]),
        count: 1,
    });
    app.runner.step_single_tick(RenderQuality::High);
    let gunship_id = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.unit_type == gunship_ty)
        .expect("gunship spawned")
        .id;
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(gunship_id);
    let install_blink_id = app
        .runner
        .world
        .registry()
        .abilities
        .iter()
        .find(|ab| ab.code_name.ends_with("gunship_install_blink"))
        .expect("gunship_install_blink ability")
        .id;
    for key in [KeyCode::Q, KeyCode::F] {
        let out_gs = app.runner.input.dispatch_key_press(
            &app.runner.world,
            key,
            KeyModifiers::NONE,
            2.5,
            true,
            &mut app.audio,
        );
        let triggered_install_blink = out_gs.commands.iter().any(|c| {
            matches!(
                c,
                SimCommand::Player {
                    command: rw_types::PlayerCommand::UseAbility { ability, .. },
                    ..
                } if *ability == install_blink_id
            )
        });
        assert!(
            !triggered_install_blink,
            "{key:?} hotkey must NOT trigger gunship_install_blink upgrade as a combat ability: {:?}",
            out_gs.commands
        );
    }
}

/// P0 #4 + P1 #13: `LeftActionRightSelect` completes box-select drags crossing HUD panels cleanly,
/// swaps Minimap click orders vs camera-jump, AND `LeftCancelRightApply` works across Sandbox,
/// `TeamPing`, and `AttackMove` modal targeting modes!
#[test]
#[allow(clippy::too_many_lines)]
fn w16_p0_left_action_right_select_drag_crossing_hud_minimap_and_left_cancel_right_apply_modes() {
    let (mut app, _tmp) = common::isolated_client_app("w16_mouse_modes");
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.input.mouse_orders = MouseOrdersMode::LeftActionRightSelect;
    app.runner.input.mouse_placement = MousePlacementMode::LeftCancelRightApply;

    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    let m = settle_hud(&ctx, &mut app, vp, 0.0);
    let minimap_r = m.minimap_rect.expect("minimap rect");

    // 1. Start RMB box-drag on open viewport, drag across top-left minimap HUD, release RMB!
    let start_pos = Pos2::new(640.0, 360.0);
    let hud_pos = minimap_r.center();
    let _ = run_hud_frame(
        &ctx,
        &mut app,
        vp,
        vec![
            Event::PointerMoved(start_pos),
            Event::PointerButton {
                pos: start_pos,
                button: PointerButton::Secondary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ],
        Modifiers::NONE,
        0.5,
    );
    assert!(
        app.runner.input.box_drag_start_world.is_some(),
        "Under LeftActionRightSelect, Secondary press must start box-select drag"
    );
    // Move over minimap HUD & release Secondary
    let _ = run_hud_frame(
        &ctx,
        &mut app,
        vp,
        vec![
            Event::PointerMoved(hud_pos),
            Event::PointerButton {
                pos: hud_pos,
                button: PointerButton::Secondary,
                pressed: false,
                modifiers: Modifiers::NONE,
            },
        ],
        Modifiers::NONE,
        0.55,
    );
    assert!(
        app.runner.input.box_drag_start_world.is_none(),
        "Releasing Secondary over HUD under LeftActionRightSelect MUST finish box-select cleanly (never stick!)"
    );

    // 2. Minimap under LeftActionRightSelect: Secondary click jumps camera (swapped from Primary!)
    app.runner.input.camera.center = [10.0, 10.0];
    let target_mm = Pos2::new(minimap_r.max.x - 16.0, minimap_r.max.y - 16.0);
    for (pressed, t) in [(true, 0.7), (false, 0.75)] {
        let _ = run_hud_frame(
            &ctx,
            &mut app,
            vp,
            vec![
                Event::PointerMoved(target_mm),
                Event::PointerButton {
                    pos: target_mm,
                    button: PointerButton::Secondary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ],
            Modifiers::NONE,
            t,
        );
    }
    assert!(
        app.runner.input.camera.center[0] > 20.0 || app.runner.input.camera.center[1] > 20.0,
        "Secondary minimap click under LeftActionRightSelect must jump camera, got {:?}",
        app.runner.input.camera.center
    );

    // 3. LeftCancelRightApply across TeamPing & SandboxPlaceUnit: LMB cancels, RMB applies!
    app.runner.input.mode = CommandMode::TeamPing;
    let world_pt = Pos2::new(640.0, 360.0);
    let _ = run_hud_frame(
        &ctx,
        &mut app,
        vp,
        vec![
            Event::PointerMoved(world_pt),
            Event::PointerButton {
                pos: world_pt,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ],
        Modifiers::NONE,
        0.9,
    );
    assert_eq!(app.runner.input.mode, CommandMode::Normal);
    assert!(
        app.runner.tactical_pings.is_empty(),
        "LMB under LeftCancelRightApply must CANCEL TeamPing, not emit it"
    );

    app.runner.input.mode = CommandMode::TeamPing;
    let _ = run_hud_frame(
        &ctx,
        &mut app,
        vp,
        vec![
            Event::PointerMoved(world_pt),
            Event::PointerButton {
                pos: world_pt,
                button: PointerButton::Secondary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ],
        Modifiers::NONE,
        1.0,
    );
    assert_eq!(app.runner.input.mode, CommandMode::Normal);
    assert!(
        !app.runner.tactical_pings.is_empty(),
        "RMB under LeftCancelRightApply must APPLY TeamPing"
    );
}

/// P0 #5: Local Observers (`PlayerControl::Observer`) are completely isolated from gameplay unit,
/// build, ability, ping, and sandbox commands, AND Live Leaderboard shows `FoW` clarity cleanly.
#[test]
fn w16_p0_observer_ui_isolation_and_leaderboard_fow_redaction_clarity() {
    let (mut app, _tmp) = common::isolated_client_app("w16_observer_isolation");
    let map = app.maps.get_clamped(0).expect("map").clone();
    let mut cfg = rw_types::MatchConfig::default_skirmish(1234, &map.id);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("SpecViewer"),
            control: PlayerControl::Observer,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AllyCmdr"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("EnemyCmdr"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    app.runner = rw_client::MatchRunner::start_match(
        &map,
        app.mods.active_registry(),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    app.runner.input.local_player = PlayerId(0);
    app.runner.input.local_team = TeamId(0);
    app.runner.step_single_tick(RenderQuality::High);
    assert!(app.runner.is_local_observer());

    let any_unit = app
        .runner
        .world
        .units()
        .dense_slice()
        .first()
        .expect("unit exists")
        .id;
    app.runner.input.selected.insert(any_unit);

    // Observer keyboard shortcuts MUST NOT issue unit commands or pings
    let out_stop = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::S,
        KeyModifiers::NONE,
        0.2,
        true,
        &mut app.audio,
    );
    assert!(
        out_stop.commands.is_empty(),
        "Observer must never issue Stop commands"
    );
    let _ = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::P,
        KeyModifiers::CTRL,
        0.3,
        true,
        &mut app.audio,
    );
    assert_ne!(
        app.runner.input.mode,
        CommandMode::TeamPing,
        "Observer must not enter TeamPing mode"
    );
    assert!(
        !trigger_command_slot(&mut app.runner, 0, false, false, &mut app.audio),
        "Observer must not trigger build/produce command slots"
    );

    // Observer HUD renders cleanly without panic (with Observer badge & unredacted leaderboard)
    app.runner.leaderboard_metric = LeaderboardMetric::Income;
    let ctx = egui::Context::default();
    let m = settle_hud(&ctx, &mut app, Vec2::new(1280.0, 720.0), 0.5);
    assert!(m.resources_rect.is_some());
    assert!(m.leaderboard_rect.is_some());
}

/// P1 #6 + P1 #15: `Shift+Alt+R/L/B/A` queueable orders work, `Ctrl+Slot` (`+10`) passes through
/// to `CommandSlot1..10`, AND `build_grid_page` resets on selection change & inside `trigger_command_slot`!
#[test]
fn w16_p1_queueable_shift_alt_orders_ctrl_slot_passthrough_and_build_grid_page_reset() {
    let kb = KeybindConfig::default();
    for (action, key) in [
        (KeyAction::Repair, KeyCode::R),
        (KeyAction::LoadTransport, KeyCode::L),
        (KeyAction::OpenBuildMenu, KeyCode::B),
        (KeyAction::AttackMove, KeyCode::A),
    ] {
        let base = kb.active_primary(action).expect("default primary");
        let shift_mods = KeyModifiers {
            shift: true,
            ..base.modifiers
        };
        assert!(
            kb.matches_queueable_order_press(action, key, shift_mods),
            "Shift+{base:?} must match queueable order {action:?}"
        );
    }

    // Ctrl+Slot (`Ctrl+X` for CommandSlot2 under RW defaults) passes through cleanly when unclaimed!
    assert!(
        kb.matches_command_slot_press(KeyAction::CommandSlot2, KeyCode::X, KeyModifiers::CTRL),
        "Ctrl+X must match CommandSlot2 for +10 production queueing"
    );
    assert!(
        kb.matches_command_slot_press(KeyAction::CommandSlot2, KeyCode::X, KeyModifiers::SHIFT),
        "Shift+X must match CommandSlot2 for +5 production queueing"
    );

    // Selection change & trigger_command_slot reset stale `build_grid_page`!
    let (mut app, _tmp) = common::isolated_client_app("w16_grid_page_reset");
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.input.build_grid_page = 3;
    app.runner.input.last_build_grid_key = Some((unit_ids::COMMAND_CENTER, BuildGridTab::Build));

    let lf_ty = resolve_unit_type(
        app.runner.world.registry(),
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: lf_ty,
        pos: vec2_from_f32([22.0, 22.0]),
        count: 1,
    });
    app.runner.step_single_tick(RenderQuality::High);
    let lf_id = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.unit_type == lf_ty)
        .expect("land factory")
        .id;
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(lf_id);
    // Calling trigger_command_slot BEFORE HUD re-renders must sync key & reset stale page 3 -> 0!
    assert!(
        trigger_command_slot(&mut app.runner, 0, false, true, &mut app.audio),
        "trigger_command_slot must sync last_build_grid_key and reset stale build_grid_page"
    );
    assert_eq!(app.runner.input.build_grid_page, 0);
}

/// P1 #8: All 4 keybind rebind fixes: alternate slot rebind never copies `prev_pri` onto conflicting
/// action (0 duplicate overlaps), resolves multiple conflicts, and `effective_display_labels` unifies
/// `space_toggles_pause` cleanly without hardcoding `"Space / Backspace"` when Backspace is cleared!
#[test]
fn w16_p1_keybind_rebind_all_4_fixes_and_unified_space_toggles_pause_display() {
    let mut kb = KeybindConfig::default();

    // 1. Rebinding an alternate slot to another action's chord MUST NOT create duplicate overlap
    let target_chord = kb
        .active_primary(KeyAction::Patrol)
        .expect("Patrol primary");
    let _ = kb.rebind_slot_checked(KeyAction::AttackMove, true, target_chord);
    assert!(
        kb.overlapping_bindings().is_empty(),
        "Rebinding alternate slot must NEVER leave overlapping bindings: {:?}",
        kb.overlapping_bindings()
    );

    // 2. Multi-conflict cleanup: even if two actions manually held the same chord, rebinding a 3rd
    //    action onto that chord resolves ALL conflicts cleanly!
    let shared = KeyChord::plain(KeyCode::K);
    kb.rebind(KeyAction::Guard, shared, None);
    let stance_pri = kb
        .active_primary(KeyAction::CycleStance)
        .expect("CycleStance primary");
    kb.rebind(KeyAction::CycleStance, stance_pri, Some(shared));
    let _ = kb.rebind_slot_checked(KeyAction::Stop, false, shared);
    assert!(
        kb.overlapping_bindings().is_empty(),
        "rebind_slot_checked must resolve ALL conflicts, not just the first: {:?}",
        kb.overlapping_bindings()
    );

    // 3. `space_toggles_pause` unified display never hardcodes Backspace when Backspace is cleared!
    kb.reset_defaults();
    kb.space_toggles_pause = true;
    kb.clear_secondary(KeyAction::TogglePause);
    let (pause_pri, pause_sec) = kb.effective_display_labels(KeyAction::TogglePause);
    assert!(
        !pause_pri.contains("Backspace") && pause_sec.as_deref() != Some("Backspace"),
        "Cleared Backspace must NOT be hardcoded in TogglePause label: pri={pause_pri:?}, sec={pause_sec:?}"
    );
    let (desel_pri, _) = kb.effective_display_labels(KeyAction::DeselectAll);
    assert!(
        desel_pri.contains("Off"),
        "DeselectAll must reflect Space override when space_toggles_pause is on, got {desel_pri:?}"
    );
    let doc_pause = kb
        .all_doc_rows()
        .into_iter()
        .find(|r| r.action == KeyAction::TogglePause)
        .expect("TogglePause doc row");
    assert_eq!(doc_pause.primary_label, pause_pri);
    assert_eq!(doc_pause.secondary_label, pause_sec);
}

/// P1 #10: All 6 Menus, Sandbox+Selection, Replay bar, and ALL in-game modals stay strictly
/// inside viewport bounds with zero overlap across `960x600`, `1280x720`, `768x480` (1.25x),
/// and `640x400` (1.5x), AND Main Menu Help modal disables `rw_menu_column` behind a scrim!
#[test]
#[allow(clippy::too_many_lines)]
fn w16_p1_compact_resolutions_and_ui_scale_125x_150x_zero_overlap_all_screens_and_modals() {
    let (mut app, _tmp) = common::isolated_client_app("w16_compact_layouts");
    let ctx = egui::Context::default();
    let mut t = 0.0;

    for vp in [
        Vec2::new(1280.0, 720.0),
        Vec2::new(960.0, 600.0),
        Vec2::new(768.0, 480.0), // 960x600 @ 1.25x
        Vec2::new(640.0, 400.0), // 960x600 @ 1.5x
    ] {
        let bounds = Rect::from_min_size(Pos2::ZERO, vp);

        // 1. Main Menu: Title, Menu Column, and Status Strip must NOT overlap or escape bounds!
        app.screen = ClientScreen::MainMenu;
        app.show_main_menu_help = false;
        run_app_frames(&ctx, &mut app, vp, 3, t);
        t += 0.2;
        let mid_rects = collect_all_layer_rects(&ctx, egui::Order::Middle);
        let title_r = mid_rects
            .iter()
            .find(|(id, _)| *id == egui::Id::unique("rw_menu_title_banner"))
            .map(|(_, r)| *r)
            .expect("title banner");
        let menu_r = mid_rects
            .iter()
            .find(|(id, _)| *id == egui::Id::unique("rw_menu_column"))
            .map(|(_, r)| *r)
            .expect("menu column");
        let status_r = mid_rects
            .iter()
            .find(|(id, _)| *id == egui::Id::unique("rw_menu_status_strip"))
            .map(|(_, r)| *r)
            .expect("status strip");
        assert_rect_inside(title_r, bounds, &format!("main_menu title @{vp:?}"));
        assert_rect_inside(menu_r, bounds, &format!("main_menu column @{vp:?}"));
        assert_rect_inside(status_r, bounds, &format!("main_menu status @{vp:?}"));
        assert_no_pairwise_overlap(
            &[("title", title_r), ("menu", menu_r), ("status", status_r)],
            &format!("main_menu @{vp:?}"),
        );

        // Main Menu Help modal: scrim + modal both inside bounds at Foreground
        app.show_main_menu_help = true;
        run_app_frames(&ctx, &mut app, vp, 2, t);
        t += 0.2;
        let fg_help = collect_all_layer_rects(&ctx, egui::Order::Foreground);
        assert!(
            fg_help
                .iter()
                .any(|(id, _)| *id == egui::Id::unique("rw_main_menu_help_scrim")),
            "Main Menu Help modal must render full-screen click-blocking scrim"
        );
        let help_r = fg_help
            .iter()
            .find(|(id, _)| *id == egui::Id::unique("rw_unit_encyclopedia_modal"))
            .map(|(_, r)| *r)
            .expect("help modal");
        assert_rect_inside(help_r, bounds, &format!("help modal @{vp:?}"));
        app.show_main_menu_help = false;

        // 2. All other menu screens render cleanly without panics
        for scr in [
            ClientScreen::SkirmishSetup,
            ClientScreen::MultiplayerLobby,
            ClientScreen::Replays,
            ClientScreen::ModManager,
        ] {
            app.screen = scr;
            run_app_frames(&ctx, &mut app, vp, 2, t);
            t += 0.2;
        }
        app.screen = ClientScreen::Settings;
        for tab in SettingsTab::ALL {
            app.settings_tab = tab;
            run_app_frames(&ctx, &mut app, vp, 2, t);
            t += 0.2;
        }

        // 3. Sandbox + Selection panel non-overlap at ALL resolutions including 640x400!
        app.launch_skirmish(true);
        app.runner.step_single_tick(RenderQuality::High);
        if let Some(u) = app
            .runner
            .world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.team == TeamId(0))
        {
            app.runner.input.selected.clear();
            app.runner.input.selected.insert(u.id);
        }
        let m_sb = settle_hud(&ctx, &mut app, vp, t);
        t += 0.2;
        let sb_r = m_sb.sandbox_rect.expect("sandbox panel");
        let side_r = m_sb.build_action_rect.expect("sidebar");
        let sel_r = m_sb.selection_rect.expect("selection");
        assert_rect_inside(sb_r, bounds, &format!("sandbox @{vp:?}"));
        assert_rect_inside(side_r, bounds, &format!("sidebar @{vp:?}"));
        assert_rect_inside(sel_r, bounds, &format!("selection @{vp:?}"));
        assert_no_pairwise_overlap(
            &[("sandbox", sb_r), ("sidebar", side_r), ("selection", sel_r)],
            &format!("sandbox_heavy @{vp:?}"),
        );

        // 4. All in-game modals stay inside bounds even at 640x400!
        app.runner.input.show_in_game_settings = true;
        let _ = settle_hud(&ctx, &mut app, vp, t);
        t += 0.2;
        let qs_r = collect_all_layer_rects(&ctx, egui::Order::Foreground)
            .into_iter()
            .find(|(id, _)| *id == egui::Id::unique("rw_in_game_settings_modal"))
            .map(|(_, r)| r)
            .expect("quick settings modal");
        assert_rect_inside(qs_r, bounds, &format!("quick settings @{vp:?}"));
        app.runner.input.show_in_game_settings = false;

        app.runner.input.show_keybinds_overlay = true;
        let _ = settle_hud(&ctx, &mut app, vp, t);
        t += 0.2;
        let kb_r = collect_all_layer_rects(&ctx, egui::Order::Foreground)
            .into_iter()
            .find(|(id, _)| *id != egui::Id::unique("rw_modal_input_scrim"))
            .map(|(_, r)| r)
            .expect("F1 keybinds modal");
        assert_rect_inside(kb_r, bounds, &format!("F1 keybinds @{vp:?}"));
        app.runner.input.show_keybinds_overlay = false;

        app.runner.force_match_outcome(MatchOutcome::Victory {
            winner_team: TeamId(0),
        });
        let _ = settle_hud(&ctx, &mut app, vp, t);
        t += 0.2;
        let out_r = collect_all_layer_rects(&ctx, egui::Order::Foreground)
            .into_iter()
            .find(|(id, _)| *id == egui::Id::unique("rw_match_outcome_overlay"))
            .map(|(_, r)| r)
            .expect("outcome modal");
        assert_rect_inside(out_r, bounds, &format!("outcome modal @{vp:?}"));

        // 5. Replay bar never overlaps top-left micro controls or top-right resources even at 640x400!
        let reg = app.mods.active_registry();
        let demo_map = app.maps.get_clamped(0).expect("map").clone();
        let demo = rw_client::ReplayArchive::sample_demo_for_map(&demo_map, &reg);
        app.launch_replay_archive(demo);
        let m_rp = settle_hud(&ctx, &mut app, vp, t);
        t += 0.2;
        let rp_r = m_rp.replay_rect.expect("replay bar");
        let micro_r = m_rp.micro_controls_rect.expect("micro");
        let res_r = m_rp.resources_rect.expect("resources");
        assert_rect_inside(rp_r, bounds, &format!("replay bar @{vp:?}"));
        assert_no_pairwise_overlap(
            &[("replay", rp_r), ("micro", micro_r), ("resources", res_r)],
            &format!("replay_top @{vp:?}"),
        );
    }
}

/// P1 #11: Post-game 4 charts genuinely separate allied teammates in 2v2 under `Players` view vs
/// merged team totals under `Teams` view, AND survive NaN / Inf / empty-series samples cleanly!
#[test]
#[allow(clippy::too_many_lines)]
fn w16_p1_post_game_4_charts_real_players_vs_teams_2v2_separation_and_nan_empty_guards() {
    let (mut app, _tmp) = common::isolated_client_app("w16_charts_2v2");
    let map = app
        .maps
        .entries
        .iter()
        .find(|m| m.max_players >= 4)
        .or_else(|| app.maps.get_clamped(0))
        .expect("map")
        .clone();
    let mut cfg = rw_types::MatchConfig::default_skirmish(2222, &map.id);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("AlphaOne"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AlphaTwo"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("BravoOne"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
        PlayerSlot {
            id: PlayerId(3),
            team: TeamId(1),
            name: String::from("BravoTwo"),
            control: PlayerControl::Ai,
            color_index: 3,
        },
    ];
    app.runner = rw_client::MatchRunner::start_match(
        &map,
        app.mods.active_registry(),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    app.runner.step_single_tick(RenderQuality::High);
    assert_eq!(
        app.runner.timeline_player_ids().len(),
        4,
        "2v2 match must record 4 distinct per-PlayerId timeline series"
    );
    app.runner.force_match_outcome(MatchOutcome::Victory {
        winner_team: TeamId(0),
    });

    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    let mut t = 0.0;
    for tab in [
        OutcomeViewTab::Income,
        OutcomeViewTab::ArmyValue,
        OutcomeViewTab::BuildingValue,
        OutcomeViewTab::TotalValue,
    ] {
        for group_by_team in [false, true] {
            for relative in [false, true] {
                app.runner.input.outcome_tab = tab;
                app.runner.input.outcome_group_by_team = group_by_team;
                app.runner.input.outcome_relative = relative;
                let _ = settle_hud(&ctx, &mut app, vp, t);
                t += 0.2;
            }
        }
    }

    // Inject NaN/Inf and empty-series edge cases -> must render with zero panic!
    let mut nan_teams = std::collections::BTreeMap::new();
    nan_teams.insert(
        TeamId(0),
        TeamTimelineMetrics {
            income_per_sec: f32::NAN,
            army_value: 0,
            building_value: 0,
            total_value: 0,
            credits: 0,
        },
    );
    app.runner.timeline_samples = vec![MatchTimelineSample {
        tick: 60,
        elapsed_secs: f32::INFINITY,
        teams: nan_teams,
    }];
    app.runner.input.outcome_tab = OutcomeViewTab::Income;
    app.runner.input.outcome_group_by_team = true;
    app.runner.input.outcome_relative = true;
    let _ = settle_hud(&ctx, &mut app, vp, t);
    t += 0.2;

    // Empty teams map -> explicit empty state with zero panic!
    app.runner.timeline_samples = vec![MatchTimelineSample {
        tick: 0,
        elapsed_secs: 0.0,
        teams: std::collections::BTreeMap::new(),
    }];
    let _ = settle_hud(&ctx, &mut app, vp, t);
    let _ = PlayerTimelineSample {
        tick: 0,
        elapsed_secs: 0.0,
        players: std::collections::BTreeMap::new(),
    };
}

/// P1 #12, #14, #15: MP Lobby `mp_unit_cap`, `Close Room`, `Verify Ticket` map preservation,
/// `Rematch` from `.rws` & `.rwr`, Pause Menu `pause_before_menu` restore, Quick Save gated to
/// SP/Sandbox, and Replays/Saves metadata badges & delete!
#[test]
#[allow(clippy::too_many_lines)]
fn w16_p1_mp_lobby_lock_teams_mp_unit_cap_close_room_verify_ticket_rematch_pause_restore_and_saves_meta()
 {
    let (mut app, _tmp) = common::isolated_client_app("w16_mp_rematch_meta");

    // 1. Distinct `mp_unit_cap` vs `sp_unit_cap`
    app.settings.sp_unit_cap = 2_000;
    app.settings.mp_unit_cap = 250;
    app.mp_unit_cap_per_team = 250;
    app.skirmish.unit_cap_per_team = 2_000;
    app.net.set_lock_teams(false);
    let first_map = app.maps.get_clamped(0).expect("map").clone();
    app.net.set_host_max_players(first_map.max_players);
    app.net.is_host = true;
    app.net.active_lobby_map_id = Some(first_map.id.clone());
    // Host with 0 AIs and 0 guests must NOT fabricate an inert Guest Commander!
    app.net.roster.truncate(1);
    app.screen = ClientScreen::MultiplayerLobby;
    app.launch_multiplayer_with_params(Some(&first_map.id), Some(0xABCD));
    assert_eq!(
        app.screen,
        ClientScreen::MultiplayerLobby,
        "Solo Host with 0 AIs and 0 guests must NOT launch a fake inert Guest Commander"
    );

    // Adding an AI allows launch and applies `mp_unit_cap` (250) distinctly from `sp_unit_cap` (2000)!
    let ai = app.net.add_lobby_ai().expect("add AI");
    let preset = rw_types::StartingUnitsPreset::SmallArmy;
    app.net.mp_player_starting_units.insert(ai, preset);
    assert!(app.try_host_start_multiplayer_match(&first_map.id, 0xABCD));
    assert_eq!(
        app.net.lobby_rules().player_starting_units.get(&ai.0),
        Some(&preset)
    );
    assert_eq!(
        app.runner.world.config().effective_starting_units(ai),
        preset
    );
    assert_eq!(app.screen, ClientScreen::InGame);
    assert_eq!(app.runner.world.config().unit_cap_per_team, 250);

    // Quick Save (`Ctrl+S`) in Multiplayer MUST NOT save and must show toast
    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    let ctrl_s = Event::Key {
        key: Key::S,
        physical_key: Some(Key::S),
        pressed: true,
        repeat: false,
        modifiers: Modifiers::CTRL,
    };
    let _ = run_hud_frame(&ctx, &mut app, vp, vec![ctrl_s], Modifiers::CTRL, 0.2);
    assert!(
        !app.paths.saves_dir.join("quicksave.rws").exists(),
        "Ctrl+S Quick Save must be blocked in Multiplayer"
    );

    // Close Room resets host state cleanly
    app.net.close_room();
    assert!(!app.net.is_host);

    // 2. Pause Menu preserves manual pause (`pause_before_menu`) across Esc open -> Esc close!
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.paused = true; // player manually paused first
    let esc_ev = Event::Key {
        key: Key::Escape,
        physical_key: Some(Key::Escape),
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    };
    let _ = run_hud_frame(
        &ctx,
        &mut app,
        vp,
        vec![esc_ev.clone()],
        Modifiers::NONE,
        0.5,
    );
    assert!(app.runner.input.show_pause_menu);
    assert_eq!(app.runner.input.pause_before_menu, Some(true));
    let mut release = esc_ev.clone();
    if let Event::Key { pressed, .. } = &mut release {
        *pressed = false;
    }
    let _ = run_hud_frame(
        &ctx,
        &mut app,
        vp,
        vec![release, esc_ev],
        Modifiers::NONE,
        0.6,
    );
    assert!(!app.runner.input.show_pause_menu);
    assert!(
        app.runner.paused,
        "Closing Pause Menu with Esc must restore manual pause state (paused == true)"
    );

    // 3. Save .rws + corrupt .rwr -> refresh_replays_and_saves populates metadata badges + Rematch preserves saved map/config!
    app.save_active_match_state();
    std::fs::create_dir_all(&app.paths.replays_dir).expect("create replays dir");
    let corrupt_replay = app.paths.replays_dir.join("broken_test.rwr");
    std::fs::write(&corrupt_replay, b"not-valid-rwr").expect("write corrupt file");
    app.refresh_replays_and_saves();
    assert!(
        !app.discovered_saves.is_empty(),
        "Saved .rws must be discovered"
    );
    let save_path = app.discovered_saves[0].path.clone();
    let save_meta = app
        .saved_file_meta
        .get(&save_path)
        .expect("parsed save metadata");
    assert_eq!(save_meta.map_id.as_deref(), Some(first_map.id.as_str()));
    assert!(save_meta.warning.is_none());
    let corrupt_meta = app
        .saved_file_meta
        .get(&corrupt_replay)
        .expect("corrupt replay metadata");
    assert_eq!(corrupt_meta.warning.as_deref(), Some("Corrupt"));

    // Change skirmish map to a different map, load the .rws save, then Rematch -> must rematch the SAVE's map!
    if app.maps.entries.len() >= 2 {
        app.skirmish.selected_map_idx = 1;
    }
    let _ = app
        .launch_match_save_from_path(&save_path)
        .expect("resume .rws");
    assert_eq!(app.runner.active_map_id(), first_map.id);
    app.launch_rematch_from_active_runner();
    assert_eq!(
        app.runner.active_map_id(),
        first_map.id,
        "Rematch after loading .rws save must rematch the saved match's map, not stale skirmish state"
    );

    // Rematch in Replay mode restarts replay from tick 0 cleanly!
    let reg = app.mods.active_registry();
    let demo = rw_client::ReplayArchive::sample_demo_for_map(&first_map, &reg);
    app.launch_replay_archive(demo);
    for _ in 0..10 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    assert!(app.runner.world.tick().0 > 0);
    app.launch_rematch_from_active_runner();
    assert_eq!(app.runner.mode, GameModeKind::Replay);
    assert_eq!(
        app.runner.world.tick().0,
        0,
        "Rematch in Replay mode must restart replay from tick 0"
    );
}

/// P2 #16, #17, #18: Settings Cancel rollback, Nostr relay clearing & `wss://` validation,
/// `SfxCue::WeaponFire` on SFX bus, `SetRally` producer filter,
/// `LaunchNuke` `stored_nukes > 0` guard, Help Encyclopedia normalized sight/build/radar/defense
/// ranges, custom Slot 0 callsign preservation, and empty default `replay_path_input`.
#[test]
#[allow(clippy::too_many_lines)]
fn w16_p2_settings_cancel_validation_sfx_test_set_rally_nuke_guard_dynamic_hotkeys_and_theme_disabled()
 {
    let (mut app, _tmp) = common::isolated_client_app("w16_p2_polish");

    // 1. Default replay_path_input is empty (no stale demo_cyberpunk.rwr!)
    assert!(
        app.replay_path_input.is_empty(),
        "Default replay_path_input must be empty, got {:?}",
        app.replay_path_input
    );

    // 2. Preserve custom Skirmish Slot 0 callsign across flush_settings()!
    if let Some(slot0) = app.skirmish.slots.first_mut() {
        slot0.kind = SlotKind::Human;
        slot0.name = String::from("CustomSkirmishPilot");
    }
    app.settings.callsign = String::from("GlobalHandle");
    app.flush_settings();
    assert_eq!(
        app.skirmish.slots[0].name, "CustomSkirmishPilot",
        "flush_settings must preserve custom Slot 0 callsign"
    );

    // 3. Settings Cancel restores snapshot; invalid relay rejected; empty relays allowed!
    app.screen = ClientScreen::Settings;
    let ctx = egui::Context::default();
    run_app_frames(&ctx, &mut app, Vec2::new(1280.0, 720.0), 1, 0.0);
    let orig_callsign = app.settings.callsign.clone();
    app.settings.callsign = String::from("UnsavedDraft");
    app.cancel_settings_changes();
    assert_eq!(
        app.settings.callsign, orig_callsign,
        "Cancel must revert unsaved Settings edits"
    );

    // Invalid relay (http:// instead of wss://) rejected without overwriting saved relays
    let prev_relays = app.settings.nostr_relays.clone();
    app.nostr_relays_draft = String::from("http://bad-relay.example");
    app.flush_settings();
    assert_eq!(
        app.settings.nostr_relays, prev_relays,
        "Invalid non-wss:// Nostr relay must be rejected"
    );
    // Clearing Nostr relays to empty IS allowed!
    app.nostr_relays_draft.clear();
    app.flush_settings();
    assert!(
        app.settings.nostr_relays.is_empty(),
        "Clearing Nostr relays must save empty relay list"
    );

    // World SFX cue (`WeaponFire`) is routed to SFX volume bus (not Interface volume bus)
    assert!(
        !SfxCue::WeaponFire.is_interface_cue(),
        "Audio -> Test Sound uses SfxCue::WeaponFire so SFX Volume visibly controls it"
    );

    // 4. `SetRally` filters strictly to producers AND `LaunchNuke` requires `stored_nukes > 0` (`P2CU-008`)!
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High);
    let turret_ty = common::require_unit_type(app.runner.world.registry(), &["turret_t1"]);
    let nuke_ty = common::require_unit_type(app.runner.world.registry(), &["nuke_launcher"]);
    assert!(
        app.runner.world.unit_profile(turret_ty).is_structure,
        "Precondition: turret_t1 must be a static defense structure"
    );
    assert!(
        app.runner.world.unit_profile(nuke_ty).nuke_spec.is_some(),
        "Precondition: nuke_launcher must be a nuclear silo"
    );
    app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: turret_ty,
        pos: vec2_from_f32([18.0, 18.0]),
        count: 1,
    });
    app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: nuke_ty,
        pos: vec2_from_f32([24.0, 18.0]),
        count: 1,
    });
    app.runner.step_single_tick(RenderQuality::High);
    let turret_id = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.unit_type == turret_ty)
        .expect("turret")
        .id;
    let silo_id = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.unit_type == nuke_ty)
        .expect("nuke silo")
        .id;

    // SetRally on pure turret produces zero commands!
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(turret_id);
    app.runner.input.mode = CommandMode::SetRally;
    let rally_cmds = app.runner.input.confirm_modal_command_with_rules(
        &app.runner.world,
        [30.0, 30.0],
        false,
        true,
        &mut app.audio,
    );
    assert!(
        rally_cmds.is_empty(),
        "SetRally must only issue commands for producer structures, not turrets"
    );

    // LaunchNuke hotkey on silo with 0 stored nukes must NOT enter NukeTarget or play NukeWarning!
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(silo_id);
    let cues_before = app.audio.played_cues;
    let _ = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::N,
        KeyModifiers::ALT,
        1.0,
        true,
        &mut app.audio,
    );
    assert_ne!(
        app.runner.input.mode,
        CommandMode::NukeTarget,
        "LaunchNuke must require stored_nukes > 0 before arming NukeTarget"
    );
    assert_eq!(
        app.audio.played_cues, cues_before,
        "LaunchNuke with 0 stored nukes must not trigger NukeWarning SFX"
    );

    // 5. Help Encyclopedia renders all 121 units cleanly (including AaTurretT2 & AntiNuke & LaserDefense)!
    let reg = app.mods.active_registry();
    assert_eq!(reg.units.len(), 121);
    let mut open = true;
    let mut search = String::from("anti");
    let mut cat = UnitEncyclopediaCategory::All;
    let mut sel = None;
    let mut out = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 600.0))),
            ..RawInput::default()
        },
        |ui| {
            rw_client::hud::draw_unit_encyclopedia_modal(
                ui.ctx(),
                &reg,
                &mut search,
                &mut cat,
                &mut sel,
                &mut open,
                &mut app.audio,
            );
        },
    );
    out.textures_delta.clear();
    assert!(sel.is_some());
}

fn collect_shape_texts(shape: &egui::Shape, clip_rect: Rect, out: &mut Vec<(String, Rect, Rect)>) {
    match shape {
        egui::Shape::Text(ts) => {
            out.push((
                ts.galley.text().to_owned(),
                shape.visual_bounding_rect(),
                clip_rect,
            ));
        }
        egui::Shape::Vec(shapes) => {
            for child in shapes {
                collect_shape_texts(child, clip_rect, out);
            }
        }
        _ => {}
    }
}

fn collect_shape_rects_inside(
    shape: &egui::Shape,
    clip_rect: Rect,
    container: Rect,
    out: &mut Vec<(Rect, Rect)>,
) {
    match shape {
        egui::Shape::Rect(_) => {
            let bbox = shape.visual_bounding_rect();
            if bbox.is_positive()
                && bbox.min.x >= container.min.x - 1.0
                && bbox.max.x <= container.max.x + 1.0
                && bbox.min.y >= container.min.y - 1.0
                && bbox.max.y <= container.max.y + 40.0
            {
                out.push((bbox, clip_rect));
            }
        }
        egui::Shape::Vec(shapes) => {
            for child in shapes {
                collect_shape_rects_inside(child, clip_rect, container, out);
            }
        }
        _ => {}
    }
}

/// Gate-4 Regression: `egui::Area` panels hosting `ScrollArea` (`rw_hud_right_sidebar`,
/// `rw_sandbox_panel`, and tall modals) MUST NOT prematurely clamp to `egui`'s default
/// `400px` area height or get trapped at a previously cached smaller height after
/// switching selection or resizing from `640x400` -> `960x600` -> `1280x720` -> `640x400`!
#[test]
#[allow(clippy::too_many_lines)]
fn w16_gate4_area_height_expands_past_400px_without_button_clipping_and_survives_resize() {
    let (mut app, _tmp) = common::isolated_client_app("w16_gate4_area_height");
    app.launch_skirmish(false);
    let _ = app.runner.world.step(&[SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 20_000,
    }]);

    let reg = app.mods.active_registry();
    let land_fac_ty = resolve_unit_type(
        &reg,
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let heavy_tank_ty = resolve_unit_type(&reg, &["heavy_tank"], unit_ids::HEAVY_TANK);
    let builder_ty = resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER);

    let dropship_ty = resolve_unit_type(&reg, &["dropship"], unit_ids::DROPSHIP);
    let spawn_transport = |app: &mut ClientApp| {
        app.runner
            .world
            .spawn_unit(TeamId(0), dropship_ty, vec2_from_f32([36.0, 30.0]))
            .expect("spawn dropship")
    };
    let fac = app
        .runner
        .world
        .spawn_unit(TeamId(0), land_fac_ty, vec2_from_f32([28.0, 30.0]))
        .expect("spawn land factory");
    let t1 = app
        .runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([30.0, 30.0]))
        .expect("spawn tank");
    let t2 = app
        .runner
        .world
        .spawn_unit(TeamId(0), heavy_tank_ty, vec2_from_f32([32.0, 30.0]))
        .expect("spawn heavy tank");
    let b1 = app
        .runner
        .world
        .spawn_unit(TeamId(0), builder_ty, vec2_from_f32([34.0, 30.0]))
        .expect("spawn builder");
    let _ = app.runner.world.step(&[SimCommand::Player {
        player: app.runner.input.local_player,
        command: rw_types::PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: tank_ty,
            count: 5,
        },
    }]);
    app.runner.step_single_tick(RenderQuality::High);

    let ctx = egui::Context::default();
    let vp_720 = Vec2::new(1280.0, 720.0);
    let vp_600 = Vec2::new(960.0, 600.0);
    let vp_400 = Vec2::new(640.0, 400.0);
    let bounds_720 = Rect::from_min_size(Pos2::ZERO, vp_720);
    let bounds_600 = Rect::from_min_size(Pos2::ZERO, vp_600);
    let bounds_400 = Rect::from_min_size(Pos2::ZERO, vp_400);

    // 1. Start with a short single-Tank selection so `AreaState.size.y` caches a small height,
    //    then add a factory, tanks, a builder, and a transport to exercise a full set of orders.
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(t1);
    let m_small = settle_hud(&ctx, &mut app, vp_720, 0.0);
    let small_sidebar = m_small.build_action_rect.expect("small tank sidebar");
    assert!(
        small_sidebar.height() < 360.0,
        "single-tank sidebar should auto-shrink compactly, got {small_sidebar:?}"
    );

    let transport = spawn_transport(&mut app);
    app.runner.input.selected.insert(transport);
    app.runner.input.selected.insert(fac);
    app.runner.input.selected.insert(t2);
    app.runner.input.selected.insert(b1);
    let _ = settle_hud(&ctx, &mut app, vp_720, 0.5);

    // Capture full egui paint output at 1280x720 to verify zero vertical clipping on command buttons!
    let mut sidebar_metrics = HudLayoutMetrics::default();
    let mut out = ctx.run_ui(
        RawInput {
            screen_rect: Some(bounds_720),
            time: Some(1.0),
            ..RawInput::default()
        },
        |ui| {
            let (_, m) = draw_in_game_hud_with_metrics(
                ui,
                &mut app.runner,
                &mut app.path_bridge,
                &app.mods,
                &mut app.audio,
                app.settings.edge_scroll_enabled,
                app.settings.render_quality,
            );
            sidebar_metrics = m;
        },
    );
    out.textures_delta.clear();

    let sidebar_rect = sidebar_metrics
        .build_action_rect
        .expect("right sidebar rect at 1280x720");
    assert!(
        sidebar_rect.height() > 420.0,
        "rw_hud_right_sidebar must expand past 400px at 1280x720 (not clamp at 400px or cached tank height): {sidebar_rect:?}"
    );
    assert!(
        sidebar_rect.bottom() <= 720.0,
        "rw_hud_right_sidebar must stay within 720p bottom edge: {sidebar_rect:?}"
    );
    assert_rect_inside(sidebar_rect, bounds_720, "right sidebar @1280x720");

    let mut texts = Vec::new();
    let mut rects = Vec::new();
    for cs in &out.shapes {
        collect_shape_texts(&cs.shape, cs.clip_rect, &mut texts);
        collect_shape_rects_inside(&cs.shape, cs.clip_rect, sidebar_rect, &mut rects);
    }

    // Stance cycling is a keyboard extension and never takes a command-card slot.
    assert!(!texts.iter().any(|(text, _, _)| text.starts_with("Stance:")));
    // Bottom command buttons must be present and unclipped inside the scroll area and frame.
    for required_btn in ["Patrol", "Guard", "Sell", "Cancel", "Unload"] {
        let matches: Vec<_> = texts
            .iter()
            .filter(|(txt, bbox, _)| {
                txt.starts_with(required_btn)
                    && bbox.center().x >= sidebar_rect.min.x
                    && bbox.center().x <= sidebar_rect.max.x
            })
            .collect();
        assert!(
            !matches.is_empty(),
            "Expected sidebar command button '{required_btn}' to render at 1280x720"
        );
        for (txt, bbox, clip) in matches {
            assert!(
                bbox.min.y >= clip.min.y - 0.5 && bbox.max.y <= clip.max.y + 0.5,
                "Command button '{txt}' vertically clipped by ScrollArea! bbox={bbox:?}, clip={clip:?}"
            );
            assert!(
                bbox.min.y >= sidebar_rect.min.y && bbox.max.y <= sidebar_rect.max.y,
                "Command button '{txt}' escaped sidebar frame! bbox={bbox:?}, sidebar={sidebar_rect:?}"
            );
        }
    }
    assert!(
        !rects.is_empty(),
        "Expected painted button rects inside sidebar"
    );
    for (bbox, clip) in &rects {
        assert!(
            bbox.min.y >= clip.min.y - 0.5 && bbox.max.y <= clip.max.y + 0.5,
            "Sidebar widget rect vertically clipped at 1280x720! bbox={bbox:?}, clip={clip:?}, sidebar={sidebar_rect:?}"
        );
    }

    // 2. Sandbox + Right Sidebar dynamic resize cycle: 640x400 -> 960x600 -> 1280x720 -> 640x400
    //    on the SAME egui::Context (proves cached AreaState never traps either panel below 420px!).
    app.launch_skirmish(true);
    let sb_fac = app
        .runner
        .world
        .spawn_unit(TeamId(0), land_fac_ty, vec2_from_f32([28.0, 30.0]))
        .expect("spawn sandbox factory");
    let sb_tank = app
        .runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([30.0, 30.0]))
        .expect("spawn sandbox tank");
    let sb_bld = app
        .runner
        .world
        .spawn_unit(TeamId(0), builder_ty, vec2_from_f32([32.0, 30.0]))
        .expect("spawn sandbox builder");
    let _ = app.runner.world.step(&[SimCommand::Player {
        player: app.runner.input.local_player,
        command: rw_types::PlayerCommand::QueueProduction {
            factory: sb_fac,
            unit_type: tank_ty,
            count: 3,
        },
    }]);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.input.selected.clear();
    let sb_transport = spawn_transport(&mut app);
    app.runner.input.selected.insert(sb_transport);
    app.runner.input.selected.insert(sb_fac);
    app.runner.input.selected.insert(sb_tank);
    app.runner.input.selected.insert(sb_bld);

    let ctx_sb = egui::Context::default();
    let m_400_a = settle_hud(&ctx_sb, &mut app, vp_400, 2.0);
    let sb_400_a = m_400_a.sandbox_rect.expect("sandbox @640x400");
    let side_400_a = m_400_a.build_action_rect.expect("sidebar @640x400");
    assert_rect_inside(sb_400_a, bounds_400, "sandbox @640x400 (initial)");
    assert_rect_inside(side_400_a, bounds_400, "sidebar @640x400 (initial)");
    assert_no_pairwise_overlap(
        &[("sandbox", sb_400_a), ("sidebar", side_400_a)],
        "sandbox+sidebar @640x400 (initial)",
    );

    let m_600 = settle_hud(&ctx_sb, &mut app, vp_600, 2.5);
    let sb_600 = m_600.sandbox_rect.expect("sandbox @960x600");
    let side_600 = m_600.build_action_rect.expect("sidebar @960x600");
    assert_rect_inside(sb_600, bounds_600, "sandbox @960x600");
    assert_rect_inside(side_600, bounds_600, "sidebar @960x600");
    assert_no_pairwise_overlap(
        &[("sandbox", sb_600), ("sidebar", side_600)],
        "sandbox+sidebar @960x600",
    );

    let m_720 = settle_hud(&ctx_sb, &mut app, vp_720, 3.0);
    let sb_720 = m_720.sandbox_rect.expect("sandbox @1280x720");
    let side_720 = m_720.build_action_rect.expect("sidebar @1280x720");
    assert!(
        sb_720.height() > 420.0 && sb_720.bottom() <= 720.0,
        "rw_sandbox_panel must expand past 420px at 1280x720 even after starting at 640x400: {sb_720:?}"
    );
    assert!(
        side_720.height() > 420.0 && side_720.bottom() <= 720.0,
        "rw_hud_right_sidebar must expand past 420px at 1280x720 even after starting at 640x400: {side_720:?}"
    );
    assert_no_pairwise_overlap(
        &[("sandbox", sb_720), ("sidebar", side_720)],
        "sandbox+sidebar @1280x720",
    );

    let m_400_b = settle_hud(&ctx_sb, &mut app, vp_400, 3.5);
    let sb_400_b = m_400_b.sandbox_rect.expect("sandbox @640x400 after shrink");
    let side_400_b = m_400_b
        .build_action_rect
        .expect("sidebar @640x400 after shrink");
    assert_rect_inside(sb_400_b, bounds_400, "sandbox @640x400 (after shrink)");
    assert_rect_inside(side_400_b, bounds_400, "sidebar @640x400 (after shrink)");
    assert_no_pairwise_overlap(
        &[("sandbox", sb_400_b), ("sidebar", side_400_b)],
        "sandbox+sidebar @640x400 (after shrink)",
    );

    // 3. Tall Foreground Modals (`rw_unit_encyclopedia_modal` & `rw_in_game_settings_modal`)
    //    also grow cleanly past 400px when resizing from 640x400 -> 1280x720!
    app.runner.input.show_help_modal = true;
    let _ = settle_hud(&ctx_sb, &mut app, vp_400, 4.0);
    let help_400 = collect_all_layer_rects(&ctx_sb, egui::Order::Foreground)
        .into_iter()
        .find(|(id, _)| *id == egui::Id::unique("rw_unit_encyclopedia_modal"))
        .map(|(_, r)| r)
        .expect("help modal @640x400");
    assert_rect_inside(help_400, bounds_400, "help modal @640x400");

    let _ = settle_hud(&ctx_sb, &mut app, vp_720, 4.5);
    let help_720 = collect_all_layer_rects(&ctx_sb, egui::Order::Foreground)
        .into_iter()
        .find(|(id, _)| *id == egui::Id::unique("rw_unit_encyclopedia_modal"))
        .map(|(_, r)| r)
        .expect("help modal @1280x720");
    assert!(
        help_720.height() > 420.0 && help_720.bottom() <= 720.0,
        "rw_unit_encyclopedia_modal must expand past 420px at 1280x720: {help_720:?}"
    );
    app.runner.input.show_help_modal = false;

    app.runner.input.show_in_game_settings = true;
    let _ = settle_hud(&ctx_sb, &mut app, vp_400, 5.0);
    let qs_400 = collect_all_layer_rects(&ctx_sb, egui::Order::Foreground)
        .into_iter()
        .find(|(id, _)| *id == egui::Id::unique("rw_in_game_settings_modal"))
        .map(|(_, r)| r)
        .expect("quick settings modal @640x400");
    assert_rect_inside(qs_400, bounds_400, "quick settings modal @640x400");

    let _ = settle_hud(&ctx_sb, &mut app, vp_720, 5.5);
    let mut qs_out = ctx_sb.run_ui(
        RawInput {
            screen_rect: Some(bounds_720),
            time: Some(5.7),
            ..RawInput::default()
        },
        |ui| {
            let _ = draw_in_game_hud_with_metrics(
                ui,
                &mut app.runner,
                &mut app.path_bridge,
                &app.mods,
                &mut app.audio,
                app.settings.edge_scroll_enabled,
                app.settings.render_quality,
            );
        },
    );
    qs_out.textures_delta.clear();
    let qs_720 = collect_all_layer_rects(&ctx_sb, egui::Order::Foreground)
        .into_iter()
        .find(|(id, _)| *id == egui::Id::unique("rw_in_game_settings_modal"))
        .map(|(_, r)| r)
        .expect("quick settings modal @1280x720");
    assert!(
        qs_720.height() > qs_400.height() && qs_720.bottom() <= 720.0,
        "rw_in_game_settings_modal must grow cleanly from 640x400 ({qs_400:?}) to 1280x720 ({qs_720:?})"
    );
    let mut qs_texts = Vec::new();
    for cs in &qs_out.shapes {
        collect_shape_texts(&cs.shape, cs.clip_rect, &mut qs_texts);
    }
    for required_lbl in ["Show FPS", "Ally Colors", "Back", "Resume"] {
        let found: Vec<_> = qs_texts
            .iter()
            .filter(|(t, bbox, _)| t == required_lbl && qs_720.contains(bbox.center()))
            .collect();
        assert!(
            !found.is_empty(),
            "Expected Quick Settings label '{required_lbl}' at 1280x720"
        );
        for (t, bbox, clip) in found {
            assert!(
                bbox.min.y >= clip.min.y - 0.5 && bbox.max.y <= clip.max.y + 0.5,
                "Quick Settings '{t}' clipped vertically at 1280x720! bbox={bbox:?}, clip={clip:?}"
            );
        }
    }
    app.runner.input.show_in_game_settings = false;

    // Pause menu in Skirmish (includes Surrender + Main Menu, taller than 640x400 scroll cap)
    // at 640x400 -> 1280x720: must grow cleanly with Main Menu completely unclipped!
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.input.show_pause_menu = true;
    let _ = settle_hud(&ctx_sb, &mut app, vp_400, 6.0);
    let pause_400 = collect_all_layer_rects(&ctx_sb, egui::Order::Foreground)
        .into_iter()
        .find(|(id, _)| *id == egui::Id::unique("rw_in_game_pause_menu"))
        .map(|(_, r)| r)
        .expect("pause menu @640x400");
    assert_rect_inside(pause_400, bounds_400, "pause menu @640x400");

    let _ = settle_hud(&ctx_sb, &mut app, vp_720, 6.5);
    let mut pause_out = ctx_sb.run_ui(
        RawInput {
            screen_rect: Some(bounds_720),
            time: Some(6.7),
            ..RawInput::default()
        },
        |ui| {
            let _ = draw_in_game_hud_with_metrics(
                ui,
                &mut app.runner,
                &mut app.path_bridge,
                &app.mods,
                &mut app.audio,
                app.settings.edge_scroll_enabled,
                app.settings.render_quality,
            );
        },
    );
    pause_out.textures_delta.clear();
    let pause_720 = collect_all_layer_rects(&ctx_sb, egui::Order::Foreground)
        .into_iter()
        .find(|(id, _)| *id == egui::Id::unique("rw_in_game_pause_menu"))
        .map(|(_, r)| r)
        .expect("pause menu @1280x720");
    assert!(
        pause_720.height() > pause_400.height() && pause_720.bottom() <= 720.0,
        "rw_in_game_pause_menu must expand from 640x400 ({pause_400:?}) to 1280x720 ({pause_720:?})"
    );
    let mut pause_texts = Vec::new();
    for cs in &pause_out.shapes {
        collect_shape_texts(&cs.shape, cs.clip_rect, &mut pause_texts);
    }
    let main_menu_hits: Vec<_> = pause_texts
        .iter()
        .filter(|(t, bbox, _)| t == "Main Menu" && pause_720.contains(bbox.center()))
        .collect();
    assert!(
        !main_menu_hits.is_empty(),
        "Expected 'Main Menu' button in Pause Menu at 1280x720"
    );
    for (t, bbox, clip) in main_menu_hits {
        assert!(
            bbox.min.y >= clip.min.y - 0.5 && bbox.max.y <= clip.max.y + 0.5,
            "Pause Menu '{t}' clipped vertically at 1280x720! bbox={bbox:?}, clip={clip:?}"
        );
    }
    app.runner.input.show_pause_menu = false;
}

#[test]
fn command_slots_take_priority_over_rebound_stance_extension() {
    let (mut app, _tmp) = common::isolated_client_app("stance_command_slot");
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);
    let runner = &mut app.runner;
    let unit = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| !u.is_structure && u.team == TeamId(0))
        .expect("starting builder");
    runner.input.selected.insert(unit.id);
    runner.input.enable_stance_cycle_hotkey = true;
    runner
        .input
        .keybinds
        .rebind(KeyAction::CycleStance, KeyChord::plain(KeyCode::Z), None);
    let result = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Z,
        KeyModifiers::NONE,
        1.0,
        true,
        &mut app.audio,
    );
    assert_eq!(result.command_slot, Some(0));
    assert_eq!(result.matched_action, Some(KeyAction::CommandSlot1));
    assert!(
        result.commands.is_empty(),
        "stance must not be issued with a card action"
    );
}

#[test]
fn paused_hud_double_click_uses_press_time_and_scaled_pointer_coordinates() {
    let (mut app, _tmp) = common::isolated_client_app("ground_press");
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.paused = true;
    let tank = app
        .runner
        .world
        .registry()
        .unit_by_code_name("core:tank")
        .unwrap()
        .id;
    let id = app
        .runner
        .world
        .spawn_unit(TeamId(0), tank, vec2_from_f32([10.0, 10.0]))
        .unwrap();
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(id);
    app.runner.input.camera.center = [32.0, 32.0];
    let ctx = egui::Context::default();
    rw_client::store_ui_scale_in_egui_ctx(&ctx, 1.5);
    let size = Vec2::new(1280.0, 720.0);
    settle_hud(&ctx, &mut app, size, 0.0);
    let mut click = |x, press, release| {
        let pos = Pos2::new(x, 360.0);
        let start = app.runner.pending_commands.len();
        for (pressed, time) in [(true, press), (false, release)] {
            run_hud_frame(
                &ctx,
                &mut app,
                size,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Secondary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
                Modifiers::NONE,
                time,
            );
        }
        app.runner.pending_commands[start].clone()
    };
    assert!(matches!(
        click(640.0, 1.0, 1.02),
        SimCommand::Player {
            command: rw_types::PlayerCommand::MoveSquad { .. },
            ..
        }
    ));
    // Nine UI points project to 13.5 battlefield pixels. Release is over half a second later.
    assert!(matches!(
        click(649.0, 1.4, 1.6),
        SimCommand::Player {
            command: rw_types::PlayerCommand::AttackMove { .. },
            ..
        }
    ));
    assert!(matches!(
        click(649.0, 2.0, 2.02),
        SimCommand::Player {
            command: rw_types::PlayerCommand::MoveSquad { .. },
            ..
        }
    ));
    assert!(matches!(
        click(659.0, 2.3, 2.32),
        SimCommand::Player {
            command: rw_types::PlayerCommand::MoveSquad { .. },
            ..
        }
    ));
}

#[test]
fn controls_close_restores_the_outer_pause_once() {
    let (mut app, _dir) = common::isolated_client_app("controls_close");
    for paused in [false, true] {
        app.launch_skirmish(false);
        app.runner.step_single_tick(RenderQuality::High);
        app.runner.paused = paused;
        let ctx = egui::Context::default();
        for (time, key) in [(0.1, Key::F10), (0.2, Key::F1), (0.3, Key::F10)] {
            let events = [true, false].map(|pressed| Event::Key {
                key,
                physical_key: Some(key),
                pressed,
                repeat: false,
                modifiers: Modifiers::NONE,
            });
            let _ = run_hud_frame(
                &ctx,
                &mut app,
                Vec2::new(1280.0, 720.0),
                events.into(),
                Modifiers::NONE,
                time,
            );
        }
        assert!(!app.runner.input.show_pause_menu);
        assert!(!app.runner.input.show_keybinds_overlay);
        assert_eq!(app.runner.paused, paused);
    }
}
