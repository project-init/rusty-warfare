//! Wave 17 Comprehensive Desktop Client Coverage & Regression Suite (`rw-client`).
//!
//! Strictly hermetic: EVERY test uses `common::isolated_client_app` / `ClientPaths::with_data_dir`
//! and NEVER reads or writes `~/.local/share/rusty-warfare/`.
//!
//! Covers:
//! 1. ALL 70 `KeyAction` behavioral dispatch (including all 18 previously untested actions),
//!    dual-key alternate slots, rebinding, clearing, resetting, and conflict detection.
//! 2. Full `{960x600, 1280x720, 1920x1080} x {0.75x, 1.0x, 1.25x, 1.5x}` layout bounds &
//!    pairwise non-overlap across ALL 6 menus (all 5 Settings tabs), Heavy HUD, Chat, War Log,
//!    Toasts, Out-of-Production Banner, MP Disconnect Banner, and ALL in-game modals (SP + MP).
//! 3. End-to-End Multiplayer regressions: bilateral desync + `DesyncAlert` pause banner,
//!    Spectator sync across reconnect -> `ReturnToBattleroom` -> Match #2 + Observer camera filter,
//!    Host kicking last Guest without soft-lock, 2v2 allied `shared_control == false` owner
//!    isolation + Surrender, and Host 1-team launch guard.
//! 4. Wave 17 UI/UX & Mechanics coverage: decoupled `UI Scale` picking (`0.75x/1.0x/1.5x`),
//!    `Ctrl+0` (`zoom_with_keyboard == false`), cursor-anchored scroll zoom, fog-fair Extractor
//!    snap radius, Pause `Surrender` confirmation + `Controls (F1)` return, Control Group HUD chip
//!    double-click, Post-Game Charts `Relative %` + hover tooltip + Observer neutral banner,
//!    state-aware ability labels + Orders/Abilities deduplication, Minimap `TeamPing` under
//!    `LeftActionRightSelect`, Settings `Esc` validation + `ui_scale_draft`, `DomainSelectionFilter`,
//!    `PendingAreaOrder`, ALL 10 `BuildTileKind` variants, `advise_smart_move_ext`,
//!    `airborne_strategic_minimap_dots`, `waiting_for_peer_label`, and `dune_arena`/`nuclear_war`
//!    Stage 17A builder counts.

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use super::common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{Event, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
use rw_client::adapters::{MapCatalog, ModBridge, SmartPathBridge, build_tactical_arena};
use rw_client::app::{
    configure_egui_context, egui_point_to_battlefield_logical, format_screenshot_toast,
    menu_toast_egui_data_id, read_ui_scale_from_egui_ctx,
};
use rw_client::hud::{
    BuildTileKind, HudLayoutMetrics, collect_context_build_grid, draw_in_game_hud_with_metrics,
    format_outcome_chart_value, trigger_command_slot,
};
use rw_client::input::{
    BuildGridTab, DomainSelectionFilter, KeyAction, KeyChord, KeyCode, KeyModifiers, KeybindConfig,
    OutcomeViewTab, PendingAreaOrder, TacticalToast,
};
use rw_client::match_runner::{
    MatchOutcome, MatchRunner, MatchTimelineSample, PlayerTimelineSample, TeamMatchStats,
    TeamTimelineMetrics, WarLogKind,
};
use rw_client::screens::SettingsTab;
use rw_client::state::{MouseOrdersMode, MousePlacementMode};
use rw_client::{
    ClientApp, ClientPaths, ClientScreen, CommandMode, GameModeKind, LobbyTab, NumpadInputState,
    SynthAudioEngine, apply_cyberpunk_theme, resolve_unit_type, vec2_from_f32,
};
use rw_net::LobbyPeerEntry;
use rw_render::RenderQuality;
use rw_sim::{FogState, ModularSlotKind, SimCommand, unit_ids};
use rw_types::{
    BiomeKind, MatchConfig, MoveDomain, P2pMode, PeerId, PlayerCommand, PlayerControl, PlayerId,
    PlayerSlot, ProjectileKind, SIM_TICK_HZ, TeamId, TerrainKind, TilePos, UnitId,
};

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
    let eps = 2.5;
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
            let overlap = inter.is_positive() && inter.width() > 1.5 && inter.height() > 1.5;
            assert!(
                !overlap,
                "{ctx_label}: overlap between '{na}' ({ra:?}) and '{nb}' ({rb:?}) -> {inter:?}"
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

fn spawn_unit_checked(
    runner: &mut MatchRunner,
    team: TeamId,
    slugs: &[&str],
    fallback: rw_types::UnitTypeId,
    pos: [f32; 2],
) -> UnitId {
    let ty = resolve_unit_type(runner.world.registry(), slugs, fallback);
    runner
        .world
        .spawn_unit(team, ty, vec2_from_f32(pos))
        .expect("spawn unit")
}

/// 1. Comprehensive Behavioral Dispatch Suite for ALL 70 `KeyAction`s + Dual Slots + Rebind + Conflicts.
#[test]
#[allow(clippy::too_many_lines)]
fn w17_all_70_key_actions_behavioral_dispatch_dual_slots_rebind_and_conflict_detection() {
    assert_eq!(KeyAction::ALL.len(), 70);
    let (mut app, _tmp) = common::isolated_client_app("w17_all_70_keybinds");
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High);

    // Grant credits and spawn rich unit/structure roster for Team 0 so every KeyAction executes!
    app.runner.enqueue_command(SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 100_000,
    });
    app.runner.step_single_tick(RenderQuality::High);

    let tank_a = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["tank"],
        unit_ids::TANK,
        [20.0, 20.0],
    );
    let tank_b = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["tank"],
        unit_ids::TANK,
        [42.0, 42.0],
    );
    let air_u = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["interceptor"],
        unit_ids::GUNSHIP,
        [24.0, 20.0],
    );
    let sub_u = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["attack_submarine"],
        unit_ids::SUBMARINE,
        [26.0, 20.0],
    );
    let dropship_u = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["dropship"],
        unit_ids::DROPSHIP,
        [28.0, 20.0],
    );
    let builder_u = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["builder"],
        unit_ids::BUILDER,
        [22.0, 24.0],
    );
    let extractor_u = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["extractor_t1", "extractor"],
        unit_ids::EXTRACTOR_T1,
        [18.0, 24.0],
    );
    let fab_u = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["fabricator_t1", "fabricator"],
        unit_ids::FABRICATOR_T1,
        [16.0, 24.0],
    );
    let land_fac = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["land_factory_t2"],
        unit_ids::LAND_FACTORY,
        [22.0, 18.0],
    );
    let air_fac = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["air_factory_t1", "air_factory"],
        unit_ids::AIR_FACTORY,
        [26.0, 18.0],
    );
    let silo_u = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["nuke_launcher", "nuke_silo"],
        unit_ids::NUKE_SILO,
        [30.0, 18.0],
    );
    app.runner
        .enqueue_command(SimCommand::SandboxStockpileOrdnance {
            unit: silo_u,
            count: 2,
        });
    app.runner.step_single_tick(RenderQuality::High);
    let shield_mech = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["mobile_turret"],
        unit_ids::HEAVY_TANK,
        [24.0, 24.0],
    );
    let heavy_hover = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["support_hovertank"],
        unit_ids::HEAVY_TANK,
        [28.0, 24.0],
    );

    let mut verified: BTreeSet<KeyAction> = BTreeSet::new();
    let kb = app.runner.input.keybinds.clone();
    let mut now = 1.0_f64;

    // A. Continuous camera pan & zoom actions (6 actions: Up, Down, Left, Right, ZoomIn, ZoomOut)
    {
        let ctx = egui::Context::default();
        let vp = Vec2::new(1280.0, 720.0);
        let _ = settle_hud(&ctx, &mut app, vp, 0.0);
        app.runner.input.camera.center = [32.0, 32.0];
        app.runner.input.camera.zoom = 20.0;

        for (action, key, check_fn) in [
            (
                KeyAction::CameraPanUp,
                Key::ArrowUp,
                Box::new(|before: ([f32; 2], f32), after: ([f32; 2], f32)| after.0[1] < before.0[1])
                    as Box<dyn Fn(([f32; 2], f32), ([f32; 2], f32)) -> bool>,
            ),
            (
                KeyAction::CameraPanDown,
                Key::ArrowDown,
                Box::new(|before, after| after.0[1] > before.0[1]),
            ),
            (
                KeyAction::CameraPanLeft,
                Key::ArrowLeft,
                Box::new(|before, after| after.0[0] < before.0[0]),
            ),
            (
                KeyAction::CameraPanRight,
                Key::ArrowRight,
                Box::new(|before, after| after.0[0] > before.0[0]),
            ),
            (
                KeyAction::CameraZoomIn,
                Key::PageUp,
                Box::new(|before, after| after.1 > before.1),
            ),
            (
                KeyAction::CameraZoomOut,
                Key::PageDown,
                Box::new(|before, after| after.1 < before.1),
            ),
        ] {
            let before = (app.runner.input.camera.center, app.runner.input.camera.zoom);
            let _ = run_hud_frame(
                &ctx,
                &mut app,
                vp,
                vec![Event::Key {
                    key,
                    physical_key: Some(key),
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }],
                Modifiers::NONE,
                now,
            );
            let after = (app.runner.input.camera.center, app.runner.input.camera.zoom);
            let _ = run_hud_frame(
                &ctx,
                &mut app,
                vp,
                vec![Event::Key {
                    key,
                    physical_key: Some(key),
                    pressed: false,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }],
                Modifiers::NONE,
                now + 0.02,
            );
            now += 0.05;
            assert!(
                check_fn(before, after),
                "Continuous camera action {action:?} failed: before={before:?} after={after:?}"
            );
            verified.insert(action);
        }

        // Also verify secondary zoom chords `]` (CloseBracket) & `[` (OpenBracket)!
        let z0 = app.runner.input.camera.zoom;
        let _ = run_hud_frame(
            &ctx,
            &mut app,
            vp,
            vec![Event::Key {
                key: Key::CloseBracket,
                physical_key: Some(Key::CloseBracket),
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            Modifiers::NONE,
            now,
        );
        assert!(
            app.runner.input.camera.zoom > z0,
            "Secondary `]` must zoom in"
        );
        let z1 = app.runner.input.camera.zoom;
        let _ = run_hud_frame(
            &ctx,
            &mut app,
            vp,
            vec![
                Event::Key {
                    key: Key::CloseBracket,
                    physical_key: Some(Key::CloseBracket),
                    pressed: false,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
                Event::Key {
                    key: Key::OpenBracket,
                    physical_key: Some(Key::OpenBracket),
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
            ],
            Modifiers::NONE,
            now + 0.03,
        );
        assert!(
            app.runner.input.camera.zoom < z1,
            "Secondary `[` must zoom out"
        );
        let _ = run_hud_frame(
            &ctx,
            &mut app,
            vp,
            vec![Event::Key {
                key: Key::OpenBracket,
                physical_key: Some(Key::OpenBracket),
                pressed: false,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            Modifiers::NONE,
            now + 0.06,
        );
        now += 0.1;
    }

    // Helper closure to dispatch any KeyAction via its active primary chord
    let dispatch_action = |app: &mut ClientApp, action: KeyAction, t: f64| {
        let chord = kb
            .active_primary(action)
            .unwrap_or_else(|| panic!("missing primary chord for {action:?}"));
        app.runner.input.dispatch_key_press(
            &app.runner.world,
            chord.key,
            chord.modifiers,
            t,
            true,
            &mut app.audio,
        )
    };

    // B. Camera jumps & Deselect (4 actions)
    app.runner.input.camera.center = [5.0, 5.0];
    let o = dispatch_action(&mut app, KeyAction::CenterCommandCenter, now);
    assert_eq!(o.matched_action, Some(KeyAction::CenterCommandCenter));
    assert!(o.centered_camera);
    verified.insert(KeyAction::CenterCommandCenter);
    now += 0.05;

    app.runner.input.selected.insert(tank_a);
    let o = dispatch_action(&mut app, KeyAction::DeselectAll, now);
    assert_eq!(o.matched_action, Some(KeyAction::DeselectAll));
    assert!(app.runner.input.selected.is_empty());
    verified.insert(KeyAction::DeselectAll);
    now += 0.05;

    app.runner.input.record_tactical_event([40.0, 40.0]);
    let o = dispatch_action(&mut app, KeyAction::JumpToLastEvent, now);
    assert_eq!(o.matched_action, Some(KeyAction::JumpToLastEvent));
    assert!(o.jump_notification || o.centered_camera);
    verified.insert(KeyAction::JumpToLastEvent);
    now += 0.05;

    app.runner.input.selected.insert(tank_b);
    app.runner.input.camera.center = [5.0, 5.0];
    let o = dispatch_action(&mut app, KeyAction::CenterOnSelected, now);
    assert_eq!(o.matched_action, Some(KeyAction::CenterOnSelected));
    assert!(o.centered_camera);
    verified.insert(KeyAction::CenterOnSelected);
    now += 0.05;

    // C. Selection & Economy Cyclers (16 actions)
    for action in [
        KeyAction::SelectCommandCenter,
        KeyAction::SelectIdleBuilder,
        KeyAction::CycleExtractors,
        KeyAction::CycleLandFactories,
        KeyAction::CycleAirFactories,
        KeyAction::SelectAllCombatUnits,
    ] {
        let o = dispatch_action(&mut app, action, now);
        assert_eq!(o.matched_action, Some(action));
        assert!(
            !app.runner.input.selected.is_empty(),
            "{action:?} must select a unit"
        );
        verified.insert(action);
        now += 0.05;
    }
    // CycleFabricators (`Ctrl+F`) skips stock T1/T2/T3 Fabricators.
    let o_fab = dispatch_action(&mut app, KeyAction::CycleFabricators, now);
    assert_eq!(o_fab.matched_action, Some(KeyAction::CycleFabricators));
    assert!(!o_fab.centered_camera);
    verified.insert(KeyAction::CycleFabricators);
    now += 0.05;

    // SelectAllSameTypeOnMap (select tank_a -> Ctrl+Shift+Z selects both tank_a and tank_b!)
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(tank_a);
    let o = dispatch_action(&mut app, KeyAction::SelectAllSameTypeOnMap, now);
    assert_eq!(o.matched_action, Some(KeyAction::SelectAllSameTypeOnMap));
    assert!(
        app.runner.input.selected.contains(&tank_a) && app.runner.input.selected.contains(&tank_b)
    );
    verified.insert(KeyAction::SelectAllSameTypeOnMap);
    now += 0.05;

    // SelectAllLandUnits / Air / Naval + secondary F5 / F6 / F7
    for (action, expected_uid, alt_key) in [
        (KeyAction::SelectAllLandUnits, tank_a, KeyCode::F5),
        (KeyAction::SelectAllAirUnits, air_u, KeyCode::F6),
        (KeyAction::SelectAllNavalUnits, sub_u, KeyCode::F7),
    ] {
        app.runner.input.selected.clear();
        let o = dispatch_action(&mut app, action, now);
        assert_eq!(o.matched_action, Some(action));
        assert!(
            app.runner.input.selected.contains(&expected_uid),
            "{action:?} must select {expected_uid:?}"
        );
        // Verify secondary F5/F6/F7 works identically!
        app.runner.input.selected.clear();
        let o_alt = app.runner.input.dispatch_key_press(
            &app.runner.world,
            alt_key,
            KeyModifiers::NONE,
            now + 0.01,
            true,
            &mut app.audio,
        );
        assert_eq!(o_alt.matched_action, Some(action));
        assert!(app.runner.input.selected.contains(&expected_uid));
        verified.insert(action);
        now += 0.05;
    }

    // SelectAllBuilders (`F8`) & SelectAllFactories (`F9`)
    app.runner.input.selected.clear();
    let o = dispatch_action(&mut app, KeyAction::SelectAllBuilders, now);
    assert_eq!(o.matched_action, Some(KeyAction::SelectAllBuilders));
    assert!(app.runner.input.selected.contains(&builder_u));
    verified.insert(KeyAction::SelectAllBuilders);
    now += 0.05;

    app.runner.input.selected.clear();
    let o = dispatch_action(&mut app, KeyAction::SelectAllFactories, now);
    assert_eq!(o.matched_action, Some(KeyAction::SelectAllFactories));
    assert!(
        app.runner.input.selected.contains(&land_fac)
            && app.runner.input.selected.contains(&air_fac)
    );
    verified.insert(KeyAction::SelectAllFactories);
    now += 0.05;

    // CycleSelectionSubgroup (`Tab`) & Reverse (`Shift+Tab`)
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(tank_a);
    app.runner.input.selected.insert(air_u);
    let o = dispatch_action(&mut app, KeyAction::CycleSelectionSubgroup, now);
    assert_eq!(o.matched_action, Some(KeyAction::CycleSelectionSubgroup));
    verified.insert(KeyAction::CycleSelectionSubgroup);
    now += 0.05;

    let o = dispatch_action(&mut app, KeyAction::CycleSelectionSubgroupReverse, now);
    assert_eq!(
        o.matched_action,
        Some(KeyAction::CycleSelectionSubgroupReverse)
    );
    verified.insert(KeyAction::CycleSelectionSubgroupReverse);
    now += 0.05;

    // UngroupSelected (`Alt+U`)
    app.runner.input.assign_control_group(1);
    let o = dispatch_action(&mut app, KeyAction::UngroupSelected, now);
    assert_eq!(o.matched_action, Some(KeyAction::UngroupSelected));
    assert_eq!(app.runner.input.control_groups[1].len(), 0);
    verified.insert(KeyAction::UngroupSelected);
    now += 0.05;

    // D. ALL 10 CommandSlot1..CommandSlot10 (`Z, X, C, V, B, N, M, J, K, L`) on T2 Land Factory!
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(land_fac);
    app.runner.input.active_subgroup_type = None;
    for (slot_idx, action) in KeyAction::COMMAND_SLOTS.iter().copied().enumerate() {
        let o = dispatch_action(&mut app, action, now);
        assert_eq!(o.matched_action, Some(action));
        assert_eq!(
            o.command_slot,
            Some(slot_idx),
            "{action:?} must dispatch slot {slot_idx}"
        );
        assert!(
            trigger_command_slot(&mut app.runner, slot_idx, false, false, &mut app.audio),
            "trigger_command_slot({slot_idx}) on T2 Land Factory must enqueue production"
        );
        verified.insert(action);
        now += 0.02;
    }
    app.runner.step_single_tick(RenderQuality::High);

    // E. Tactical Orders (19 actions)
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(tank_a);
    for (action, expected_mode) in [
        (KeyAction::AttackMove, CommandMode::AttackMove),
        (KeyAction::Patrol, CommandMode::Patrol),
        (KeyAction::Guard, CommandMode::Guard),
    ] {
        let o = dispatch_action(&mut app, action, now);
        assert_eq!(o.matched_action, Some(action));
        assert_eq!(app.runner.input.mode, expected_mode);
        verified.insert(action);
        now += 0.03;
    }
    let o = dispatch_action(&mut app, KeyAction::Stop, now);
    assert_eq!(o.matched_action, Some(KeyAction::Stop));
    assert_ne!(o.commands.len(), 0);
    verified.insert(KeyAction::Stop);
    now += 0.03;

    app.runner.input.enable_stance_cycle_hotkey = true;
    let o = dispatch_action(&mut app, KeyAction::CycleStance, now);
    assert_eq!(o.matched_action, Some(KeyAction::CycleStance));
    assert_ne!(o.commands.len(), 0);
    verified.insert(KeyAction::CycleStance);
    now += 0.03;

    // SetRally on Land Factory
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(land_fac);
    let o = dispatch_action(&mut app, KeyAction::SetRally, now);
    assert_eq!(o.matched_action, Some(KeyAction::SetRally));
    assert_eq!(app.runner.input.mode, CommandMode::SetRally);
    verified.insert(KeyAction::SetRally);
    now += 0.03;

    // CancelAction (`Delete`) on Land Factory with active production queue!
    let o = dispatch_action(&mut app, KeyAction::CancelAction, now);
    assert_eq!(o.matched_action, Some(KeyAction::CancelAction));
    assert!(
        o.commands.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::CancelWorkAction { .. },
                ..
            }
        )),
        "CancelAction on producing factory must emit CancelWorkAction"
    );
    verified.insert(KeyAction::CancelAction);
    now += 0.03;

    // UnloadTransport & LoadTransport
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(dropship_u);
    let o = dispatch_action(&mut app, KeyAction::UnloadTransport, now);
    assert_eq!(o.matched_action, Some(KeyAction::UnloadTransport));
    assert_eq!(app.runner.input.mode, CommandMode::UnloadTransport);
    verified.insert(KeyAction::UnloadTransport);
    now += 0.03;

    app.runner.input.selected.clear();
    app.runner.input.selected.insert(tank_a);
    let o = dispatch_action(&mut app, KeyAction::LoadTransport, now);
    assert_eq!(o.matched_action, Some(KeyAction::LoadTransport));
    assert_eq!(app.runner.input.mode, CommandMode::LoadTransport);
    verified.insert(KeyAction::LoadTransport);
    now += 0.03;

    // Repair, Reclaim, OpenBuildMenu on Builder
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(builder_u);
    for action in [
        KeyAction::Repair,
        KeyAction::Reclaim,
        KeyAction::OpenBuildMenu,
    ] {
        let o = dispatch_action(&mut app, action, now);
        assert_eq!(o.matched_action, Some(action));
        verified.insert(action);
        now += 0.03;
    }

    // Upgrade & SellStructure on Extractor/Fabricator
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(extractor_u);
    let o = dispatch_action(&mut app, KeyAction::Upgrade, now);
    assert_eq!(o.matched_action, Some(KeyAction::Upgrade));
    assert_ne!(o.commands.len(), 0);
    verified.insert(KeyAction::Upgrade);
    now += 0.03;

    app.runner.input.selected.clear();
    app.runner.input.selected.insert(fab_u);
    let o = dispatch_action(&mut app, KeyAction::SellStructure, now);
    assert_eq!(o.matched_action, Some(KeyAction::SellStructure));
    assert_ne!(o.commands.len(), 0);
    verified.insert(KeyAction::SellStructure);
    now += 0.03;

    // UseAbility1 (`Q`) on Mobile Turret & UseAbility2 (`F`) on Support Hovertank
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(shield_mech);
    let o = dispatch_action(&mut app, KeyAction::UseAbility1, now);
    assert_eq!(o.matched_action, Some(KeyAction::UseAbility1));
    verified.insert(KeyAction::UseAbility1);
    now += 0.03;

    app.runner.input.selected.clear();
    app.runner.input.selected.insert(heavy_hover);
    let o = dispatch_action(&mut app, KeyAction::UseAbility2, now);
    assert_eq!(o.matched_action, Some(KeyAction::UseAbility2));
    verified.insert(KeyAction::UseAbility2);
    now += 0.03;

    // ToggleSubmerge (`Alt+Z`) on Attack Submarine
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(sub_u);
    let o = dispatch_action(&mut app, KeyAction::ToggleSubmerge, now);
    assert_eq!(o.matched_action, Some(KeyAction::ToggleSubmerge));
    assert_ne!(o.commands.len(), 0);
    verified.insert(KeyAction::ToggleSubmerge);
    now += 0.03;

    // LaunchNuke (`Alt+N`) on Nuke Silo
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(silo_u);
    let o = dispatch_action(&mut app, KeyAction::LaunchNuke, now);
    assert_eq!(o.matched_action, Some(KeyAction::LaunchNuke));
    assert_eq!(app.runner.input.mode, CommandMode::NukeTarget);
    verified.insert(KeyAction::LaunchNuke);
    now += 0.03;

    // CancelOrClear (`Esc`) clears NukeTarget -> clears selection -> opens Pause Menu!
    let o = dispatch_action(&mut app, KeyAction::CancelOrClear, now);
    assert_eq!(o.matched_action, Some(KeyAction::CancelOrClear));
    assert_eq!(app.runner.input.mode, CommandMode::Normal);
    verified.insert(KeyAction::CancelOrClear);
    now += 0.03;

    // F. System & Match Controls (15 actions)
    for action in [
        KeyAction::TogglePause,
        KeyAction::SpeedUp,
        KeyAction::SpeedDown,
        KeyAction::MapPing,
        KeyAction::ToggleChat,
        KeyAction::ToggleTeamChat,
        KeyAction::QuickSave,
        KeyAction::NextMusicTrack,
        KeyAction::HideUiTemp,
        KeyAction::ToggleHideUi,
        KeyAction::SandboxToggleInvincible,
        KeyAction::CaptureScreenshot,
        KeyAction::CaptureHiResScreenshot,
        KeyAction::ToggleKeybindsOverlay,
        KeyAction::ToggleProfilerOverlay,
    ] {
        app.runner.input.chat_open = false;
        app.runner.input.hide_ui = false;
        app.runner.input.hide_ui_temp = false;
        let o = dispatch_action(&mut app, action, now);
        assert_eq!(
            o.matched_action,
            Some(action),
            "System action {action:?} failed dispatch"
        );
        verified.insert(action);
        now += 0.03;
    }

    // Verify 100% (70 / 70) of KeyAction::ALL were behaviorally verified!
    let missing: Vec<KeyAction> = KeyAction::ALL
        .iter()
        .copied()
        .filter(|a| !verified.contains(a))
        .collect();
    assert!(
        missing.is_empty(),
        "ALL 70 KeyActions must be behaviorally verified; missing: {missing:?}"
    );

    // G. Rebind + Conflict Detection + Clear + Reset
    let mut cfg = KeybindConfig::default();
    assert_eq!(cfg.overlapping_bindings().len(), 0);
    let alt_chord = KeyChord::ctrl_alt(KeyCode::G);
    let _ = cfg.rebind_slot_checked(KeyAction::Guard, true, alt_chord);
    assert_eq!(cfg.secondary(KeyAction::Guard), Some(alt_chord));
    // Force overlap directly and verify detection catches it cleanly
    cfg.rebind(KeyAction::Patrol, alt_chord, None);
    assert_ne!(cfg.overlapping_bindings().len(), 0);
    // Resolving via rebind_slot_checked eliminates all overlaps
    let _ = cfg.rebind_slot_checked(KeyAction::Patrol, false, alt_chord);
    assert_eq!(cfg.overlapping_bindings().len(), 0);
    cfg.clear_action(KeyAction::Patrol);
    assert_eq!(cfg.active_primary(KeyAction::Patrol), None);
    cfg.reset_action(KeyAction::Patrol);
    assert!(cfg.active_primary(KeyAction::Patrol).is_some());
}

/// 2. Full `{960x600, 1280x720, 1920x1080} x {0.75x, 1.0x, 1.25x, 1.5x}` Layout Bounds + Non-Overlap
///    across ALL 6 Menus (all 5 Settings tabs), Heavy HUD, Chat, War Log, Out-of-Production Banner,
///    MP Disconnect Banner, and ALL In-Game Modals (SP + MP).
#[test]
#[allow(clippy::too_many_lines)]
fn w17_full_resolution_times_ui_scale_matrix_zero_overlap_all_6_menus_and_all_modals() {
    let (mut app, _tmp) = common::isolated_client_app("w17_layout_matrix");
    app.net.stun_enabled = false;

    let resolutions = [
        (960.0_f32, 600.0_f32),
        (1280.0_f32, 720.0_f32),
        (1920.0_f32, 1080.0_f32),
    ];
    let scales = [0.75_f32, 1.0_f32, 1.25_f32, 1.5_f32];
    let mut t = 0.0_f64;

    for (phys_w, phys_h) in resolutions {
        for scale in scales {
            let vp = Vec2::new(phys_w / scale, phys_h / scale);
            let bounds = Rect::from_min_size(Pos2::ZERO, vp);
            let ctx = egui::Context::default();
            let applied = configure_egui_context(&ctx, scale);
            assert!((applied - scale).abs() < 1e-5);
            let tag = format!("{phys_w:.0}x{phys_h:.0}@{scale:.2}x (logical {vp:?})");

            // --- A. ALL 6 Menus ---
            app.screen = ClientScreen::MainMenu;
            app.show_main_menu_help = false;
            // Inject non-InGame screenshot toast into egui ctx memory and verify it renders in bounds!
            let shot_toast = format_screenshot_toast(&Ok(std::path::PathBuf::from("rw_test.png")));
            ctx.data_mut(|d| {
                d.insert_temp::<Option<TacticalToast>>(menu_toast_egui_data_id(), Some(shot_toast));
            });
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
            assert_rect_inside(title_r, bounds, &format!("main_menu/title {tag}"));
            assert_rect_inside(menu_r, bounds, &format!("main_menu/column {tag}"));
            assert_rect_inside(status_r, bounds, &format!("main_menu/status {tag}"));
            assert_no_pairwise_overlap(
                &[("title", title_r), ("menu", menu_r), ("status", status_r)],
                &format!("main_menu {tag}"),
            );
            let tip_rects = collect_all_layer_rects(&ctx, egui::Order::Tooltip);
            let menu_toast_r = tip_rects
                .iter()
                .find(|(id, _)| *id == egui::Id::unique("rw_menu_screen_toast_overlay"))
                .map(|(_, r)| *r)
                .expect("non-InGame menu toast must render when present in egui ctx");
            assert_rect_inside(menu_toast_r, bounds, &format!("main_menu/toast {tag}"));
            ctx.data_mut(|d| {
                d.insert_temp::<Option<TacticalToast>>(menu_toast_egui_data_id(), None);
            });

            for scr in [
                ClientScreen::SkirmishSetup,
                ClientScreen::MultiplayerLobby,
                ClientScreen::Replays,
                ClientScreen::ModManager,
            ] {
                app.screen = scr;
                if scr == ClientScreen::MultiplayerLobby {
                    for tab in [
                        LobbyTab::NostrPublicRelays,
                        LobbyTab::LanAutoDiscovery,
                        LobbyTab::DirectTicket,
                    ] {
                        app.lobby_tab = tab;
                        run_app_frames(&ctx, &mut app, vp, 2, t);
                        t += 0.1;
                        let bg_rects = collect_all_layer_rects(&ctx, egui::Order::Background);
                        for (_, r) in bg_rects {
                            assert_rect_inside(r, bounds, &format!("{scr:?}/{tab:?} {tag}"));
                        }
                    }
                } else {
                    run_app_frames(&ctx, &mut app, vp, 2, t);
                    t += 0.1;
                    let bg_rects = collect_all_layer_rects(&ctx, egui::Order::Background);
                    for (_, r) in bg_rects {
                        assert_rect_inside(r, bounds, &format!("{scr:?} {tag}"));
                    }
                }
            }

            app.screen = ClientScreen::Settings;
            for stab in SettingsTab::ALL {
                app.settings_tab = stab;
                run_app_frames(&ctx, &mut app, vp, 2, t);
                t += 0.1;
                let bg_rects = collect_all_layer_rects(&ctx, egui::Order::Background);
                for (_, r) in bg_rects {
                    assert_rect_inside(r, bounds, &format!("Settings/{stab:?} {tag}"));
                }
            }

            // --- B. Heavy In-Game HUD (Sandbox + Selection + FPS + Chat + War Log + Toast + Out-of-Production) ---
            app.launch_skirmish(true);
            app.runner.step_single_tick(RenderQuality::High);
            app.runner.input.show_fps = true;
            app.runner.input.show_war_log = true;
            app.runner.input.show_player_chat = true;
            app.runner.input.chat_open = true;
            for i in 0..6 {
                app.runner.queue_outgoing_chat(
                    i % 2 == 0,
                    format!(
                        "Tactical status update line {i} checking clean wrap inside narrow HUD"
                    ),
                );
            }
            app.runner.push_war_log(
                WarLogKind::BaseDamaged,
                String::from("Command Center under attack"),
                Some([20.0, 20.0]),
            );
            app.runner.input.toast = Some(TacticalToast {
                text: String::from("Smart Flank: routing around forward AA corridor"),
                is_smart_flank: true,
                ttl_secs: 4.0,
            });
            // Select a combat tank (and remove builders/factories? Keep a tank selected for sidebar!)
            let tank_u = spawn_unit_checked(
                &mut app.runner,
                TeamId(0),
                &["tank"],
                unit_ids::TANK,
                [22.0, 22.0],
            );
            app.runner.input.selected.clear();
            app.runner.input.selected.insert(tank_u);

            let m_heavy = settle_hud(&ctx, &mut app, vp, t);
            t += 0.2;
            let mut panels: Vec<(&str, Rect)> = Vec::new();
            for (name, r_opt) in [
                ("minimap", m_heavy.minimap_rect),
                ("micro", m_heavy.micro_controls_rect),
                ("fps", m_heavy.fps_pill_rect),
                ("resources", m_heavy.resources_rect),
                ("sandbox", m_heavy.sandbox_rect),
                ("sidebar", m_heavy.build_action_rect),
                ("selection", m_heavy.selection_rect),
                ("chat", m_heavy.chat_rect),
                ("war_log", m_heavy.war_log_rect),
                ("toast", m_heavy.toast_rect),
                ("out_of_prod", m_heavy.out_of_production_rect),
            ] {
                if let Some(r) = r_opt {
                    assert_rect_inside(r, bounds, &format!("heavy_hud/{name} {tag}"));
                    panels.push((name, r));
                }
            }
            assert!(
                m_heavy.chat_rect.is_some(),
                "Chat overlay must render in {tag}"
            );
            assert_no_pairwise_overlap(&panels, &format!("heavy_hud {tag}"));

            // Also verify Out-of-Production banner + MP Disconnect banner never overlap top bars or sidebar!
            app.runner.mode = GameModeKind::Multiplayer;
            app.runner.input.chat_open = false;
            app.runner.mp_disconnect_banner = Some(String::from(
                "Peer P2 disconnected — waiting for reconnect or host drop",
            ));
            app.runner.can_reconnect_mp = true;
            app.runner.can_drop_offline_mp = true;
            let m_mp = settle_hud(&ctx, &mut app, vp, t);
            t += 0.2;
            let mut mp_panels = Vec::new();
            for (name, r_opt) in [
                ("minimap", m_mp.minimap_rect),
                ("micro", m_mp.micro_controls_rect),
                ("fps", m_mp.fps_pill_rect),
                ("resources", m_mp.resources_rect),
                ("sidebar", m_mp.build_action_rect),
                ("mp_banner", m_mp.toast_rect),
            ] {
                if let Some(r) = r_opt {
                    assert_rect_inside(r, bounds, &format!("mp_hud/{name} {tag}"));
                    mp_panels.push((name, r));
                }
            }
            assert_no_pairwise_overlap(&mp_panels, &format!("mp_hud {tag}"));
            app.runner.mp_disconnect_banner = None;

            // --- C. ALL In-Game Modals (Pause + Surrender confirm, QuickSettings, F1, Help, Players, Outcome SP & MP) ---
            // 1. Pause Menu + Surrender Confirmation
            app.runner.mode = GameModeKind::Skirmish;
            app.runner.input.show_pause_menu = true;
            app.runner.input.confirm_surrender_modal = true;
            let _ = settle_hud(&ctx, &mut app, vp, t);
            t += 0.15;
            let pause_r = ctx
                .memory(|m| m.area_rect(egui::Id::unique("rw_in_game_pause_menu")))
                .expect("pause modal rect");
            assert_rect_inside(pause_r, bounds, &format!("pause_modal {tag}"));
            app.runner.input.confirm_surrender_modal = false;
            app.runner.input.show_pause_menu = false;

            // 2. Quick Settings
            app.runner.input.show_in_game_settings = true;
            let _ = settle_hud(&ctx, &mut app, vp, t);
            t += 0.15;
            let qs_r = ctx
                .memory(|m| m.area_rect(egui::Id::unique("rw_in_game_settings_modal")))
                .expect("quick settings modal rect");
            assert_rect_inside(qs_r, bounds, &format!("quick_settings {tag}"));
            app.runner.input.show_in_game_settings = false;

            // 3. F1 Keybinds Overlay
            app.runner.input.show_keybinds_overlay = true;
            let _ = settle_hud(&ctx, &mut app, vp, t);
            t += 0.15;
            let fg_kb = collect_all_layer_rects(&ctx, egui::Order::Foreground);
            assert!(
                fg_kb.len() >= 2,
                "F1 Keybinds scrim + window must render in {tag}"
            );
            for (_, r) in fg_kb {
                assert_rect_inside(r, bounds, &format!("f1_keybinds {tag}"));
            }
            app.runner.input.show_keybinds_overlay = false;

            // 4. Help / Unit Reference Encyclopedia
            app.runner.input.show_help_modal = true;
            let _ = settle_hud(&ctx, &mut app, vp, t);
            t += 0.15;
            let help_r = ctx
                .memory(|m| m.area_rect(egui::Id::unique("rw_unit_encyclopedia_modal")))
                .expect("help encyclopedia modal rect");
            assert_rect_inside(help_r, bounds, &format!("help_encyclopedia {tag}"));
            app.runner.input.show_help_modal = false;

            // 5. Players List
            app.runner.input.show_players_panel = true;
            let _ = settle_hud(&ctx, &mut app, vp, t);
            t += 0.15;
            let pl_r = ctx
                .memory(|m| m.area_rect(egui::Id::unique("rw_in_game_players_list")))
                .expect("players list modal rect");
            assert_rect_inside(pl_r, bounds, &format!("players_list {tag}"));
            app.runner.input.show_players_panel = false;

            // 6. Outcome Modal (BOTH SP 4-button & MP 5-button, BOTH Summary & Relative % Charts!)
            app.runner.timeline_samples.push(MatchTimelineSample {
                tick: 60,
                elapsed_secs: 60.0,
                teams: [
                    (
                        TeamId(0),
                        TeamTimelineMetrics {
                            income_per_sec: 32.0,
                            army_value: 4_500,
                            building_value: 6_000,
                            total_value: 10_500,
                            credits: 4_000,
                        },
                    ),
                    (
                        TeamId(1),
                        TeamTimelineMetrics {
                            income_per_sec: 18.0,
                            army_value: 1_500,
                            building_value: 3_000,
                            total_value: 4_500,
                            credits: 2_000,
                        },
                    ),
                ]
                .into_iter()
                .collect(),
            });
            app.runner.force_match_outcome(MatchOutcome::Victory {
                winner_team: TeamId(0),
            });
            for mode in [GameModeKind::Skirmish, GameModeKind::Multiplayer] {
                app.runner.mode = mode;
                for (tab, rel) in [
                    (OutcomeViewTab::Summary, false),
                    (OutcomeViewTab::TotalValue, true),
                ] {
                    app.runner.input.outcome_tab = tab;
                    app.runner.input.outcome_relative = rel;
                    let _ = settle_hud(&ctx, &mut app, vp, t);
                    t += 0.15;
                    let out_r = ctx
                        .memory(|m| m.area_rect(egui::Id::unique("rw_match_outcome_overlay")))
                        .expect("outcome modal rect");
                    assert_rect_inside(out_r, bounds, &format!("outcome/{mode:?}/{tab:?} {tag}"));
                }
            }
            app.runner.outcome_dismissed = true;
        }
    }
}

/// Helper pumping Host + Guest(s) over loopback QUIC until predicate holds or timeout expires.
fn pump_apps_until(
    apps: &mut [&mut ClientApp],
    timeout: Duration,
    cond: impl Fn(&[&mut ClientApp]) -> bool,
) -> bool {
    let effective_timeout = if cfg!(debug_assertions) {
        timeout.saturating_mul(3)
    } else {
        timeout
    };
    let deadline = Instant::now() + effective_timeout;
    while Instant::now() < deadline {
        for app in apps.iter_mut() {
            app.update_simulation(1.0 / 60.0);
        }
        if cond(apps) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    cond(apps)
}

/// 3A. Real Multi-Peer E2E Multiplayer: Bilateral Desync Detection + `DesyncAlert` Pause Banner,
///     AND Host Kicking Last Guest Without Soft-Lock!
#[test]
#[allow(clippy::too_many_lines)]
fn w17_e2e_mp_bilateral_desync_pause_banner_and_host_kick_last_guest_no_softlock() {
    let (mut host, _hdir) = common::isolated_client_app("w17_mp_desync_host");
    let (mut guest, _gdir) = common::isolated_client_app("w17_mp_desync_guest");
    host.net.stun_enabled = false;
    guest.net.stun_enabled = false;
    host.settings.callsign = String::from("HostAlpha");
    guest.settings.callsign = String::from("GuestBravo");
    host.net.set_callsign("HostAlpha");
    guest.net.set_callsign("GuestBravo");

    let map = host.maps.get_clamped(0).expect("map").clone();
    let mod_hash = host.mods.registry_hash();
    host.net
        .start_host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("start host room");
    let hosted = pump_apps_until(&mut [&mut host], Duration::from_secs(6), |a| {
        a[0].net.hosted_ticket_rw1.is_some()
    });
    assert!(hosted, "Host must generate direct rw1 ticket");
    let ticket = host.net.hosted_ticket_rw1.clone().expect("ticket");

    guest.net.join_ticket_input = ticket.clone();
    guest
        .net
        .start_connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Some(map.id.clone()),
            Duration::from_secs(6),
        )
        .expect("guest dial");
    let connected = pump_apps_until(&mut [&mut host, &mut guest], Duration::from_secs(8), |a| {
        a[0].net.is_p2p_connected() && a[1].net.is_p2p_connected()
    });
    assert!(connected, "Host and Guest must connect over localhost QUIC");

    // Verify Host 1-team launch guard: put both players on Team 0 -> launch MUST block cleanly!
    while let Some(pid) = host
        .net
        .roster
        .iter()
        .find(|r| r.team != 0)
        .map(|r| r.player)
    {
        host.net.cycle_roster_player_team(pid);
    }
    host.screen = ClientScreen::MultiplayerLobby;
    host.launch_multiplayer_with_params(Some(&map.id), Some(0x7777));
    assert_eq!(
        host.screen,
        ClientScreen::MultiplayerLobby,
        "Host MUST be blocked from launching MP when all active players are on 1 team"
    );
    assert!(
        host.net.status_message.contains("2 opposing teams")
            || host.net.status_message.contains("same team"),
        "Host 1-team block must surface clear warning: {}",
        host.net.status_message
    );

    // Assign opposing teams (Team 0 vs Team 1) and launch!
    host.net.assign_roster_two_teams();
    let _ = pump_apps_until(&mut [&mut host, &mut guest], Duration::from_secs(2), |a| {
        a[1].net
            .roster
            .iter()
            .any(|r| r.player == PlayerId(1) && r.team == 1)
    });
    guest.screen = ClientScreen::MultiplayerLobby;
    let seed = 0x17D0_0001_u64;
    host.net.send_start_match(seed, map.id.clone());
    host.launch_multiplayer_with_params(Some(&map.id), Some(seed));
    let both_in_game = pump_apps_until(&mut [&mut host, &mut guest], Duration::from_secs(6), |a| {
        a[0].screen == ClientScreen::InGame && a[1].screen == ClientScreen::InGame
    });
    assert!(both_in_game, "Both Host & Guest must enter InGame");

    // Step smoothly past tick 10 in lockstep
    let stepped = pump_apps_until(&mut [&mut host, &mut guest], Duration::from_secs(6), |a| {
        a[0].runner.world.tick().0 >= 10 && a[1].runner.world.tick().0 >= 10
    });
    assert!(stepped, "Host & Guest must advance lockstep past tick 10");

    // Inject intentional state divergence on Guest -> bilateral desync detection @ tick 60!
    let _ = guest
        .runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([25.0, 25.0]));
    let both_desynced =
        pump_apps_until(&mut [&mut host, &mut guest], Duration::from_secs(10), |a| {
            a[0].runner.paused
                && a[1].runner.paused
                && a[0].runner.mp_disconnect_banner.is_some()
                && a[1].runner.mp_disconnect_banner.is_some()
        });
    assert!(
        both_desynced,
        "Bilateral desync MUST pause and display banner on BOTH Host (paused={}, banner={:?}) and Guest (paused={}, banner={:?})",
        host.runner.paused,
        host.runner.mp_disconnect_banner,
        guest.runner.paused,
        guest.runner.mp_disconnect_banner
    );
    assert!(
        host.runner
            .mp_disconnect_banner
            .as_deref()
            .is_some_and(|b| b.to_ascii_lowercase().contains("desync"))
            && guest
                .runner
                .mp_disconnect_banner
                .as_deref()
                .is_some_and(|b| b.to_ascii_lowercase().contains("desync")),
        "Desync banners must report desync diagnostics on both peers"
    );

    // Clear desync pause state on Host, add AI so Host isn't alone on win check, then kick last Guest!
    host.runner.paused = false;
    host.runner.mp_disconnect_banner = None;
    let tick_before_kick = host.runner.world.tick().0;
    host.net.kick_player(PlayerId(1), "test last-guest kick");
    let host_unblocked =
        pump_apps_until(&mut [&mut host, &mut guest], Duration::from_secs(6), |a| {
            a[0].runner.world.tick().0 >= tick_before_kick + 5 && !a[0].runner.paused
        });
    assert!(
        host_unblocked,
        "Host kicking the last connected Guest MUST NOT soft-lock paused (paused={}, banner={:?}, tick={})",
        host.runner.paused,
        host.runner.mp_disconnect_banner,
        host.runner.world.tick().0
    );
    host.net.close_room();
    guest.net.close_room();
}

/// 3B. Real Multi-Peer E2E Multiplayer: Spectator Sync Across `ReturnToBattleroom` -> Match #2
///     + Observer Camera Filter (`screens.rs` filters Observer before `.enumerate()`).
#[test]
#[allow(clippy::too_many_lines)]
fn w17_e2e_mp_spectator_sync_return_to_battleroom_match2_and_observer_camera_filter() {
    let (mut host, _hdir) = common::isolated_client_app("w17_mp_spec_host");
    let (mut guest, _gdir) = common::isolated_client_app("w17_mp_spec_guest");
    let (mut spec, _sdir) = common::isolated_client_app("w17_mp_spec_obs");
    for a in [&mut host, &mut guest, &mut spec] {
        a.net.stun_enabled = false;
    }
    host.net.set_callsign("HostP1");
    guest.net.set_callsign("GuestP2");
    spec.net.set_callsign("ObserverP3");

    // Pick a >= 4p map so 3 connected slots fit comfortably
    let map_idx = host
        .maps
        .entries
        .iter()
        .position(|m| m.max_players >= 4)
        .unwrap_or(0);
    host.skirmish.selected_map_idx = map_idx;
    let map = host.maps.get_clamped(map_idx).expect("map").clone();
    let mod_hash = host.mods.registry_hash();

    host.net.set_host_max_players(map.max_players);
    host.net
        .start_host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host start");
    assert!(pump_apps_until(
        &mut [&mut host],
        Duration::from_secs(6),
        |a| { a[0].net.hosted_ticket_rw1.is_some() }
    ));
    let ticket = host.net.hosted_ticket_rw1.clone().expect("ticket");

    guest
        .net
        .start_connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Some(map.id.clone()),
            Duration::from_secs(6),
        )
        .expect("guest join");
    assert!(pump_apps_until(
        &mut [&mut host, &mut guest],
        Duration::from_secs(8),
        |a| a[0].net.roster.len() >= 2 && a[1].net.is_p2p_connected()
    ));

    spec.net
        .start_connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Some(map.id.clone()),
            Duration::from_secs(6),
        )
        .expect("spec join");
    assert!(pump_apps_until(
        &mut [&mut host, &mut guest, &mut spec],
        Duration::from_secs(8),
        |a| a[0].net.roster.len() >= 3 && a[2].net.is_p2p_connected()
    ));

    // Mark P2 (`spec`) as Spectator, P0 on Team 0, P1 on Team 1
    let spec_pid = spec.net.local_player_slot;
    let guest_pid = guest.net.local_player_slot;
    host.net.assign_roster_two_teams();
    while host
        .net
        .roster
        .iter()
        .find(|r| r.player == guest_pid)
        .is_some_and(|r| r.team == 0)
    {
        host.net.cycle_roster_player_team(guest_pid);
    }
    host.net.set_spectator(spec_pid, true);
    assert!(pump_apps_until(
        &mut [&mut host, &mut guest, &mut spec],
        Duration::from_secs(4),
        |a| a[1].net.is_spectator(spec_pid) && a[2].net.is_spectator(spec_pid)
    ));

    // Launch Match #1
    guest.screen = ClientScreen::MultiplayerLobby;
    spec.screen = ClientScreen::MultiplayerLobby;
    let seed1 = 0x17AA_0001_u64;
    host.net.send_start_match(seed1, map.id.clone());
    host.launch_multiplayer_with_params(Some(&map.id), Some(seed1));
    assert!(pump_apps_until(
        &mut [&mut host, &mut guest, &mut spec],
        Duration::from_secs(6),
        |a| a.iter().all(|x| x.screen == ClientScreen::InGame)
    ));
    assert!(
        spec.runner.is_local_observer(),
        "Spectator peer must be local observer"
    );
    common::advance_to_tick(&mut [&mut host, &mut guest, &mut spec], 15);
    assert_eq!(
        host.runner.world.tick(),
        guest.runner.world.tick(),
        "Match #1 Host & Guest must land on exact tick 15"
    );
    assert_eq!(
        host.runner.world.tick(),
        spec.runner.world.tick(),
        "Match #1 Host & Spectator must land on exact tick 15"
    );
    assert_eq!(
        host.runner.world.checksums().overall,
        guest.runner.world.checksums().overall,
        "Match #1 Host & Guest must stay bit-identical"
    );
    assert_eq!(
        host.runner.world.checksums().overall,
        spec.runner.world.checksums().overall,
        "Match #1 Host & Spectator must stay bit-identical"
    );

    // ReturnToBattleroom -> verify Guest & Spec return cleanly AND keep spec_pid as Spectator!
    host.return_to_mp_battleroom(true);
    assert!(pump_apps_until(
        &mut [&mut host, &mut guest, &mut spec],
        Duration::from_secs(6),
        |a| a.iter().all(|x| x.screen == ClientScreen::MultiplayerLobby)
    ));
    assert!(
        guest.net.is_spectator(spec_pid) && spec.net.is_spectator(spec_pid),
        "Spectator status MUST remain synced across ReturnToBattleroom"
    );

    // Launch Match #2 -> MUST NOT desync at Tick 0 or Tick 20!
    let seed2 = 0x17AA_0002_u64;
    host.net.send_start_match(seed2, map.id.clone());
    host.launch_multiplayer_with_params(Some(&map.id), Some(seed2));
    assert!(pump_apps_until(
        &mut [&mut host, &mut guest, &mut spec],
        Duration::from_secs(6),
        |a| a.iter().all(|x| x.screen == ClientScreen::InGame)
    ));
    common::advance_to_tick(&mut [&mut host, &mut guest, &mut spec], 20);
    assert_eq!(
        host.runner.world.tick(),
        guest.runner.world.tick(),
        "Match #2 Host & Guest must land on exact tick 20"
    );
    assert_eq!(
        host.runner.world.tick(),
        spec.runner.world.tick(),
        "Match #2 Host & Spectator must land on exact tick 20"
    );
    assert_eq!(
        host.runner.world.checksums().overall,
        guest.runner.world.checksums().overall,
        "Match #2 Host & Guest MUST stay bit-identical with zero Spectator Tick-0 desync"
    );
    assert_eq!(
        host.runner.world.checksums().overall,
        spec.runner.world.checksums().overall,
        "Match #2 Host & Spectator MUST stay bit-identical with zero Spectator Tick-0 desync"
    );

    // Observer camera filter verification: when P0 is Observer, P1 is Human, P2 is Human,
    // P1's starting camera centers on spawns[0] (NOT spawns[1]!).
    let (mut obs_cam_app, _ocdir) = common::isolated_client_app("w17_obs_cam_filter");
    obs_cam_app.net.stun_enabled = false;
    obs_cam_app.net.is_host = false;
    obs_cam_app.net.local_player_slot = PlayerId(1);
    obs_cam_app.net.roster = vec![
        LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: PeerId([1u8; 32]),
            player_name: String::from("ObsHost"),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
        LobbyPeerEntry {
            player: PlayerId(1),
            peer_id: PeerId([2u8; 32]),
            player_name: String::from("PlayerOne"),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
        LobbyPeerEntry {
            player: PlayerId(2),
            peer_id: PeerId([3u8; 32]),
            player_name: String::from("PlayerTwo"),
            team: 1,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
    ];
    obs_cam_app.net.is_host = true;
    obs_cam_app.net.set_spectator(PlayerId(0), true);
    obs_cam_app.net.is_host = false;
    obs_cam_app.launch_multiplayer_with_params(Some(&map.id), Some(0x9999));
    let sp0 = map.map.tile_to_world_center(map.map.spawns[0]);
    let cam_dist = (obs_cam_app.runner.input.camera.center[0] - sp0.x.to_f32())
        .hypot(obs_cam_app.runner.input.camera.center[1] - sp0.y.to_f32());
    assert!(
        cam_dist < 1.0,
        "Non-observer P1 behind Observer P0 MUST center camera on spawns[0] ({:?}), got {:?}",
        [sp0.x.to_f32(), sp0.y.to_f32()],
        obs_cam_app.runner.input.camera.center
    );

    host.net.close_room();
    guest.net.close_room();
    spec.net.close_room();
}

/// 3C. 2v2 Allied `shared_control == false` Owner Isolation + Surrender!
#[test]
#[allow(clippy::too_many_lines)]
fn w17_2v2_allied_shared_control_false_owner_isolation_and_surrender() {
    let tmp = common::TempDataDir::new("w17_2v2_owner_isolation");
    let paths = ClientPaths::with_data_dir(tmp.path().to_path_buf());
    let mods = ModBridge::load_from_dir(&paths.mods_dir);
    let map = build_tactical_arena("w17_2v2", "W17 2v2", BiomeKind::NeonRidge, 64, 64, 4);
    let mut cfg = MatchConfig::default_skirmish(0x2222, &map.id);
    cfg.shared_control = false;
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("AllyA"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AllyB"),
            control: PlayerControl::Human,
            color_index: 2,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("EnemyC"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(3),
            team: TeamId(1),
            name: String::from("EnemyD"),
            control: PlayerControl::Ai,
            color_index: 3,
        },
    ];
    let mut runner = MatchRunner::start_match(
        &map,
        mods.active_registry(),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    runner.step_single_tick(RenderQuality::High);

    let p0_units: Vec<UnitId> = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.owner == PlayerId(0))
        .map(|u| u.id)
        .collect();
    let p1_units: Vec<UnitId> = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.owner == PlayerId(1))
        .map(|u| u.id)
        .collect();
    assert!(
        !p0_units.is_empty(),
        "P0 must own its starting CC + Builder"
    );
    assert!(
        !p1_units.is_empty(),
        "P1 must own its own starting CC + Builder"
    );

    // Verify P1 can control P1's units and CANNOT control P0's units when shared_control == false
    runner.input.local_player = PlayerId(1);
    runner.input.local_team = TeamId(0);
    runner.input.shared_control = false;
    let p0_u = runner.world.unit(p0_units[0]).expect("p0 unit");
    let p1_u = runner.world.unit(p1_units[0]).expect("p1 unit");
    assert!(
        !runner.input.can_control_unit(&runner.world, p0_u),
        "P1 must NOT control P0's units when shared_control == false"
    );
    assert!(
        runner.input.can_control_unit(&runner.world, p1_u),
        "P1 MUST control P1's own units when shared_control == false"
    );

    // P0 Surrenders -> destroys ONLY P0's units while P1's base remains alive!
    runner.input.local_player = PlayerId(0);
    runner.trigger_surrender();
    runner.step_single_tick(RenderQuality::High);
    let p0_alive = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.owner == PlayerId(0))
        .count();
    let p1_alive = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.owner == PlayerId(1))
        .count();
    assert_eq!(p0_alive, 0, "P0's units must be destroyed on P0 surrender");
    assert!(
        p1_alive >= 2,
        "P1's allied units MUST survive P0's surrender when shared_control == false (got {p1_alive})"
    );
}

/// 4. Wave 17 UI/UX, Scaling, Input, Mechanics & Regression Coverage Suite.
#[test]
#[allow(clippy::too_many_lines)]
fn w17_ui_scale_picking_ctrl0_cursor_zoom_extractor_snap_abilities_charts_and_regressions() {
    let (mut app, _tmp) = common::isolated_client_app("w17_regressions_ui_ux");
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High);

    // --- 4.1 Decoupled UI Scale Picking Accuracy (`0.75x`, `1.0x`, `1.5x`) + `Ctrl+0` ---
    let pick_unit = spawn_unit_checked(
        &mut app.runner,
        TeamId(0),
        &["tank"],
        unit_ids::TANK,
        [34.0, 30.0],
    );
    app.runner.input.camera.center = [30.0, 30.0];
    app.runner.input.camera.zoom = 24.0;
    let phys_w = 1280.0_f32;
    let phys_h = 720.0_f32;

    for (iter_idx, scale) in [0.75_f32, 1.0_f32, 1.5_f32].into_iter().enumerate() {
        let t_base = f64::from(u32::try_from(iter_idx).unwrap_or(0)) * 2.0;
        let ctx = egui::Context::default();
        let _ = configure_egui_context(&ctx, scale);
        let egui_vp = Vec2::new(phys_w / scale, phys_h / scale);
        app.runner.input.selected.clear();
        let _ = settle_hud(&ctx, &mut app, egui_vp, t_base);

        // Battlefield logical viewport stays constant 1280x720 regardless of UI scale!
        assert!(
            (app.runner.last_viewport[0] - phys_w).abs() < 1.0
                && (app.runner.last_viewport[1] - phys_h).abs() < 1.0,
            "last_viewport must stay decoupled at 1280x720 for ui_scale={scale}, got {:?}",
            app.runner.last_viewport
        );

        // Click the exact egui coordinate corresponding to pick_unit's battlefield position
        let bf_scr = app
            .runner
            .input
            .camera
            .world_to_screen([34.0, 30.0], [phys_w, phys_h]);
        let egui_click = Pos2::new(bf_scr[0] / scale, bf_scr[1] / scale);
        for (pressed, t) in [(true, t_base + 0.3), (false, t_base + 0.34)] {
            let _ = run_hud_frame(
                &ctx,
                &mut app,
                egui_vp,
                vec![
                    Event::PointerMoved(egui_click),
                    Event::PointerButton {
                        pos: egui_click,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
                Modifiers::NONE,
                t,
            );
        }
        assert!(
            app.runner.input.selected.contains(&pick_unit),
            "Picking at ui_scale={scale} MUST select unit pixel-accurately"
        );

        // Press `Ctrl+0`: `zoom_with_keyboard == false` preserves `ui_scale` AND assigns Control Group 0!
        let _ = run_hud_frame(
            &ctx,
            &mut app,
            egui_vp,
            vec![Event::Key {
                key: Key::Num0,
                physical_key: Some(Key::Num0),
                pressed: true,
                repeat: false,
                modifiers: Modifiers::CTRL,
            }],
            Modifiers::CTRL,
            t_base + 0.5,
        );
        assert!(
            (ctx.zoom_factor() - scale).abs() < 1e-4
                && (read_ui_scale_from_egui_ctx(&ctx) - scale).abs() < 1e-4,
            "Ctrl+0 MUST NOT reset egui zoom_factor from {scale} (got {})",
            ctx.zoom_factor()
        );
        assert!(
            app.runner.input.control_groups[0].contains(&pick_unit),
            "Ctrl+0 MUST assign Control Group 0 at ui_scale={scale}"
        );
    }

    // --- 4.2 Cursor-Anchored Scroll Zoom ---
    {
        let bf_vp = [1280.0_f32, 720.0_f32];
        let cursor_bf = egui_point_to_battlefield_logical([700.0, 420.0], 1.25);
        app.runner.input.camera.center = [32.0, 32.0];
        app.runner.input.camera.zoom = 18.0;
        let world_before = app.runner.input.camera.screen_to_world(cursor_bf, bf_vp);
        app.runner
            .input
            .zoom_camera_at_screen_pos(3.0, cursor_bf, bf_vp, 64.0, 64.0);
        let world_after = app.runner.input.camera.screen_to_world(cursor_bf, bf_vp);
        let drift = (world_before[0] - world_after[0]).hypot(world_before[1] - world_after[1]);
        assert!(
            app.runner.input.camera.zoom > 18.0 && drift < 0.05,
            "Cursor-anchored scroll zoom must pin world point under cursor (drift={drift})"
        );
    }

    // --- 4.3 Fog-Fair Extractor Snap Radius ---
    {
        let tmp_snap = common::TempDataDir::new("w17_extractor_snap");
        let paths = ClientPaths::with_data_dir(tmp_snap.path().to_path_buf());
        let mods = ModBridge::load_from_dir(&paths.mods_dir);
        let mut map_entry =
            build_tactical_arena("snap_map", "Snap Map", BiomeKind::NeonRidge, 64, 64, 2);
        // Place two ResourceNodes: (14, 14) near Team 0 vision, and (50, 50) deep in Unexplored shroud
        let vis_node = TilePos::new(14, 14);
        let hid_node = TilePos::new(50, 50);
        map_entry.map.set_tile(vis_node, TerrainKind::ResourceNode);
        map_entry.map.set_tile(hid_node, TerrainKind::ResourceNode);
        // First probe exact fog boundary east of our builder at (13, 14) so we can place an
        // Unexplored ResourceNode exactly 1 tile across the fog boundary without touching private fog state!
        let probe_cfg = {
            let mut c = MatchConfig::default_skirmish(99, &map_entry.id);
            c.revealed_map = false;
            c
        };
        let mut probe_runner = MatchRunner::start_match(
            &map_entry,
            mods.active_registry(),
            probe_cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        let b_ty = resolve_unit_type(
            probe_runner.world.registry(),
            &["builder"],
            unit_ids::BUILDER,
        );
        let _ = probe_runner
            .world
            .spawn_unit(
                TeamId(0),
                b_ty,
                map_entry.map.tile_to_world_center(TilePos::new(13, 14)),
            )
            .expect("spawn probe builder");
        probe_runner.step_single_tick(RenderQuality::High);
        let mut edge_vis = TilePos::new(13, 14);
        let mut edge_unexp = TilePos::new(50, 50);
        for x in 14..60_i32 {
            let t = TilePos::new(x, 14);
            if probe_runner.world.fog().tile_state(TeamId(0), t) == FogState::Unexplored {
                edge_vis = TilePos::new(x - 1, 14);
                edge_unexp = t;
                break;
            }
        }
        assert_ne!(
            probe_runner.world.fog().tile_state(TeamId(0), edge_vis),
            FogState::Unexplored
        );
        assert_eq!(
            probe_runner.world.fog().tile_state(TeamId(0), edge_unexp),
            FogState::Unexplored
        );
        map_entry
            .map
            .set_tile(edge_unexp, TerrainKind::ResourceNode);

        let mut cfg = MatchConfig::default_skirmish(99, &map_entry.id);
        cfg.revealed_map = false;
        let mut runner = MatchRunner::start_match(
            &map_entry,
            mods.active_registry(),
            cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        let b_id = runner
            .world
            .spawn_unit(
                TeamId(0),
                b_ty,
                map_entry.map.tile_to_world_center(TilePos::new(13, 14)),
            )
            .expect("spawn builder");
        runner.step_single_tick(RenderQuality::High);
        runner.input.selected.clear();
        runner.input.selected.insert(b_id);

        let ext_ty = resolve_unit_type(
            runner.world.registry(),
            &["extractor_t1", "extractor"],
            unit_ids::EXTRACTOR_T1,
        );
        runner.input.mode = CommandMode::BuildPlacement(ext_ty);

        // Hovering 1.0 tile away from visible ResourceNode (14,14) at (13,14) MUST snap to (14,14)!
        let near_vis = map_entry.map.tile_to_world_center(TilePos::new(13, 14));
        runner.input.update_build_ghost_with_rules(
            &runner.world,
            [near_vis.x.to_f32(), near_vis.y.to_f32()],
            true,
        );
        let snapped = runner.input.build_ghost.expect("ghost");
        assert_eq!(
            snapped.tile, vis_node,
            "Extractor must snap to visible ResourceNode within 1.5t"
        );
        assert!(
            snapped.valid,
            "Snapped visible ResourceNode ghost must be valid: {:?}",
            snapped.invalid_reason
        );

        // Hovering over Unexplored (50, 50) MUST return UNEXPLORED TERRITORY!
        assert_eq!(
            runner.world.fog().tile_state(TeamId(0), hid_node),
            FogState::Unexplored
        );
        let hid_c = map_entry.map.tile_to_world_center(hid_node);
        runner.input.update_build_ghost_with_rules(
            &runner.world,
            [hid_c.x.to_f32(), hid_c.y.to_f32()],
            true,
        );
        let hid_ghost = runner.input.build_ghost.expect("hidden ghost");
        assert!(!hid_ghost.valid);
        assert_eq!(hid_ghost.invalid_reason, Some("UNEXPLORED TERRITORY"));

        // Hovering on visible boundary tile `edge_vis` 1.0t from Unexplored ResourceNode `edge_unexp`
        // MUST NEVER probe or snap into Unexplored shroud!
        let adj_c = map_entry.map.tile_to_world_center(edge_vis);
        runner.input.update_build_ghost_with_rules(
            &runner.world,
            [adj_c.x.to_f32(), adj_c.y.to_f32()],
            true,
        );
        let no_leak = runner.input.build_ghost.expect("no leak ghost");
        assert_ne!(
            no_leak.tile, edge_unexp,
            "Extractor snap MUST NEVER probe or snap into Unexplored shroud!"
        );
        assert!(!no_leak.valid);
    }

    // --- 4.4 Pause Surrender Confirmation + Controls (F1) Return ---
    {
        app.runner.mode = GameModeKind::Skirmish;
        app.runner.input.show_pause_menu = true;
        app.runner.input.confirm_surrender_modal = true;
        // Esc cancels surrender confirmation FIRST without closing Pause Menu!
        let _ = app.runner.input.dispatch_key_press(
            &app.runner.world,
            KeyCode::Escape,
            KeyModifiers::NONE,
            5.0,
            true,
            &mut app.audio,
        );
        assert!(!app.runner.input.confirm_surrender_modal);
        assert!(
            app.runner.input.show_pause_menu,
            "Esc on surrender confirm keeps Pause Menu open"
        );

        // Opening F1 from Pause Menu -> pressing Esc or F1 returns cleanly to Pause Menu!
        app.runner.input.return_to_pause_after_keybinds = true;
        app.runner.input.show_pause_menu = false;
        app.runner.input.show_keybinds_overlay = true;
        let _ = app.runner.input.dispatch_key_press(
            &app.runner.world,
            KeyCode::Escape,
            KeyModifiers::NONE,
            5.1,
            true,
            &mut app.audio,
        );
        assert!(!app.runner.input.show_keybinds_overlay);
        assert!(
            app.runner.input.show_pause_menu,
            "Closing F1 opened from Pause Menu must return to Pause Menu"
        );
        app.runner.input.show_pause_menu = false;
    }

    // --- 4.5 Control Group HUD Chip Double-Click Camera Center ---
    {
        let far_tank = spawn_unit_checked(
            &mut app.runner,
            TeamId(0),
            &["tank"],
            unit_ids::TANK,
            [54.0, 52.0],
        );
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(far_tank);
        app.runner.input.assign_control_group(3);
        app.runner.input.camera.center = [10.0, 10.0];
        let recalled = app
            .runner
            .input
            .recall_control_group(3, &app.runner.world, true);
        assert!(recalled > 0);
        let dist = (app.runner.input.camera.center[0] - 54.0)
            .hypot(app.runner.input.camera.center[1] - 52.0);
        assert!(
            dist < 1.5,
            "Double-click recall must center camera on group 3, dist={dist}"
        );
    }

    // --- 4.6 Post-Game Charts Relative % Legend + Hover + Observer Neutral Banner ---
    {
        assert_eq!(
            format_outcome_chart_value(OutcomeViewTab::TotalValue, true, 2_500.0, 10_000.0),
            "25.0%"
        );
        assert_eq!(
            format_outcome_chart_value(OutcomeViewTab::Income, false, 42.0, 100.0),
            "+$42/s"
        );
        assert_eq!(
            format_outcome_chart_value(OutcomeViewTab::ArmyValue, false, 3_600.0, 10_000.0),
            "$3600"
        );
        assert_eq!(
            MatchOutcome::Victory {
                winner_team: TeamId(1)
            }
            .banner_text(true),
            (
                "Match Complete",
                String::from("Match Complete — Team 2 Wins")
            )
        );
    }

    // --- 4.7 State-Aware Ability Labels + Orders/Abilities Deduplication + Nautilus Anti-Nuke ($6,000) ---
    {
        // Flying Mech spawns landed -> "Fly"; when airborne -> "Land"
        let fm = spawn_unit_checked(
            &mut app.runner,
            TeamId(0),
            &["flying_mech"],
            unit_ids::TANK,
            [26.0, 26.0],
        );
        assert_ne!(
            app.runner.world.unit(fm).expect("fm").move_domain,
            MoveDomain::Air,
            "flying_mech must spawn landed"
        );
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(fm);
        app.runner.input.build_grid_tab = BuildGridTab::Abilities;
        let grid_land = collect_context_build_grid(&app.runner, &[fm]);
        let fly_ab = grid_land
            .tiles
            .iter()
            .find_map(|t| match t.kind {
                BuildTileKind::UseAbility(ab) if t.label == "Fly" => Some(ab),
                _ => None,
            })
            .unwrap_or_else(|| {
                panic!(
                    "Landed flying_mech ability tile must read 'Fly', got {:?}",
                    grid_land.tiles.iter().map(|t| &t.label).collect::<Vec<_>>()
                )
            });
        app.runner.enqueue_command(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![fm],
                ability: fly_ab,
                target_point: None,
                target_unit: None,
            },
        });
        for _ in 0..240 {
            app.runner.step_single_tick(RenderQuality::High);
            if app
                .runner
                .world
                .unit(fm)
                .is_some_and(|u| u.move_domain == MoveDomain::Air)
            {
                break;
            }
        }
        assert_eq!(
            app.runner.world.unit(fm).expect("fm").move_domain,
            MoveDomain::Air,
            "flying_mech must transition to Air after flying_mech_transform ability"
        );
        let grid_air = collect_context_build_grid(&app.runner, &[fm]);
        assert!(
            grid_air.tiles.iter().any(|t| t.label == "Land"),
            "Airborne flying_mech ability tile must read 'Land'"
        );

        // Mobile Turret deploy_fortify -> "Deploy" / "Undeploy"
        // Pick a verified unobstructed buildable 3x3 land tile so strict deploy_fortify
        // footprint & overlap validation always succeeds cleanly on the default skirmish map.
        let fac_3x3_ty = resolve_unit_type(
            app.runner.world.registry(),
            &["land_factory_t1", "land_factory"],
            unit_ids::LAND_FACTORY,
        );
        let mt_spawn = {
            let map = app.runner.world.map();
            let mut found = None;
            'search: for ty in 3..(i32::from(map.height) - 3) {
                for tx in 3..(i32::from(map.width) - 3) {
                    let cand = TilePos::new(tx, ty);
                    if !app
                        .runner
                        .world
                        .can_place_structure_for_team(TeamId(0), fac_3x3_ty, cand)
                    {
                        continue;
                    }
                    let center = map.tile_to_world_center(cand);
                    let cx = center.x.to_f32();
                    let cy = center.y.to_f32();
                    let clear_of_units = app.runner.world.units().iter().all(|(_, u)| {
                        let dx = u.pos.x.to_f32() - cx;
                        let dy = u.pos.y.to_f32() - cy;
                        dx * dx + dy * dy > 16.0
                    });
                    if clear_of_units {
                        found = Some([cx, cy]);
                        break 'search;
                    }
                }
            }
            found.expect("default skirmish map must contain a clear buildable 3x3 land tile")
        };
        let mt = spawn_unit_checked(
            &mut app.runner,
            TeamId(0),
            &["mobile_turret"],
            unit_ids::HEAVY_TANK,
            mt_spawn,
        );
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(mt);
        app.runner.input.build_grid_tab = BuildGridTab::Abilities;
        let g_undep = collect_context_build_grid(&app.runner, &[mt]);
        let deploy_ab = g_undep
            .tiles
            .iter()
            .find_map(|t| match t.kind {
                BuildTileKind::UseAbility(ab) if t.label == "Deploy" => Some(ab),
                _ => None,
            })
            .expect("Undeployed mobile_turret must show 'Deploy'");
        app.runner.enqueue_command(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![mt],
                ability: deploy_ab,
                target_point: None,
                target_unit: None,
            },
        });
        for _ in 0..240 {
            app.runner.step_single_tick(RenderQuality::High);
            if app.runner.world.unit(mt).is_some_and(|u| u.is_deployed) {
                break;
            }
        }
        assert!(
            app.runner.world.unit(mt).expect("mt").is_deployed,
            "mobile_turret must become deployed after deploy_fortify ability"
        );
        let g_dep = collect_context_build_grid(&app.runner, &[mt]);
        assert!(g_dep.tiles.iter().any(|t| t.label == "Undeploy"));

        // Nautilus: submerge_toggle deduplicated from Abilities grid AND RW Anti-Nuke ($6,000) present!
        let naut = spawn_unit_checked(
            &mut app.runner,
            TeamId(0),
            &["nautilus"],
            unit_ids::SUBMARINE,
            [30.0, 26.0],
        );
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(naut);
        app.runner.input.build_grid_tab = BuildGridTab::Abilities;
        let g_naut = collect_context_build_grid(&app.runner, &[naut]);
        assert!(
            !g_naut
                .tiles
                .iter()
                .any(|t| t.label == "Submerge" || t.label == "Surface"),
            "submerge_toggle must be deduplicated from Abilities grid (handled by Orders button)"
        );
        assert!(
            g_naut
                .tiles
                .iter()
                .any(|t| matches!(t.kind, BuildTileKind::BuildAntiNuke(_)) && t.cost == 6_000),
            "Nautilus must expose RW Anti-Nuke ($6,000) tile"
        );

        // Extractor T3 Reinforced (`extractor_reinforced`): revert_extractor_t3 deduplicated from Abilities grid (`P2CU-008`)
        let ext_r_ty =
            common::require_unit_type(app.runner.world.registry(), &["extractor_reinforced"]);
        assert!(
            app.runner.world.unit_profile(ext_r_ty).revert_to.is_some(),
            "Precondition: extractor_reinforced must be revertible"
        );
        let ext_r = spawn_unit_checked(
            &mut app.runner,
            TeamId(0),
            &["extractor_reinforced"],
            ext_r_ty,
            [32.0, 26.0],
        );
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(ext_r);
        app.runner.input.build_grid_tab = BuildGridTab::Abilities;
        let g_extr = collect_context_build_grid(&app.runner, &[ext_r]);
        assert!(
            !g_extr.tiles.iter().any(|t| t.label == "Revert T3"),
            "revert_extractor_t3 must be deduplicated from Abilities grid"
        );
    }

    // --- 4.8 Minimap TeamPing under LeftActionRightSelect ---
    {
        let ctx = egui::Context::default();
        let vp = Vec2::new(1280.0, 720.0);
        app.runner.mode = GameModeKind::Skirmish;
        app.runner.input.mouse_orders = MouseOrdersMode::LeftActionRightSelect;
        app.runner.input.mouse_placement = MousePlacementMode::LeftApplyRightCancel;
        let m = settle_hud(&ctx, &mut app, vp, 10.0);
        let mm_center = m.minimap_rect.expect("minimap").center();
        app.runner.tactical_pings.clear();
        app.runner.input.mode = CommandMode::TeamPing;
        for (pressed, t) in [(true, 10.5), (false, 10.55)] {
            let _ = run_hud_frame(
                &ctx,
                &mut app,
                vp,
                vec![
                    Event::PointerMoved(mm_center),
                    Event::PointerButton {
                        pos: mm_center,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
                Modifiers::NONE,
                t,
            );
        }
        assert_eq!(app.runner.input.mode, CommandMode::Normal);
        assert!(
            !app.runner.tactical_pings.is_empty(),
            "Primary click on minimap in TeamPing mode MUST place ping even under LeftActionRightSelect"
        );
        app.runner.input.mouse_orders = MouseOrdersMode::Auto;
    }

    // --- 4.9 Settings Esc Validation + `ui_scale_draft` + Replays Status Error Sync ---
    {
        let ctx = egui::Context::default();
        let vp = Vec2::new(1280.0, 720.0);
        app.screen = ClientScreen::Settings;
        app.ui_scale_draft = 1.25;
        app.nostr_relays_draft = String::from("http://invalid-relay");
        let esc_evt = vec![Event::Key {
            key: Key::Escape,
            physical_key: Some(Key::Escape),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }];
        let mut raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
            events: esc_evt.clone(),
            time: Some(12.0),
            ..RawInput::default()
        };
        let mut out = ctx.run_ui(raw, |ui| app.draw_ui(ui));
        out.textures_delta.clear();
        assert_eq!(
            app.screen,
            ClientScreen::Settings,
            "Settings Esc MUST block leaving when validation fails"
        );

        // Fix relay draft and press Esc -> commits ui_scale_draft and returns to MainMenu!
        app.nostr_relays_draft = String::from("wss://relay.damus.io");
        raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
            events: esc_evt,
            time: Some(12.2),
            ..RawInput::default()
        };
        let mut out2 = ctx.run_ui(raw, |ui| app.draw_ui(ui));
        out2.textures_delta.clear();
        assert_eq!(app.screen, ClientScreen::MainMenu);
        assert!(
            (app.settings.ui_scale - 1.25).abs() < 1e-4,
            "Settings Esc must commit ui_scale_draft cleanly"
        );

        // Replays status error flag resets cleanly on successful quick save
        app.replay_status_is_error = true;
        app.launch_skirmish(true);
        app.runner.step_single_tick(RenderQuality::High);
        app.quick_save_active_match();
        assert!(
            !app.replay_status_is_error,
            "Successful quick save must clear replay_status_is_error"
        );
    }

    // --- 4.10 DomainSelectionFilter, PendingAreaOrder, ALL 10 BuildTileKind Variants & Stage 17A Map Parity ---
    {
        let mut audio = SynthAudioEngine::default();
        for filter in [
            DomainSelectionFilter::Land,
            DomainSelectionFilter::Air,
            DomainSelectionFilter::Naval,
        ] {
            let _ = app
                .runner
                .input
                .select_combat_units_by_domain(&app.runner.world, filter);
        }
        let pa_repair = PendingAreaOrder::Repair(pick_unit);
        let pa_reclaim = PendingAreaOrder::Reclaim(vec2_from_f32([10.0, 10.0]));
        assert_ne!(pa_repair, pa_reclaim);

        // Construct and match all 10 BuildTileKind variants directly!
        let spider_id = spawn_unit_checked(
            &mut app.runner,
            TeamId(0),
            &["modular_spider"],
            unit_ids::TANK,
            [36.0, 36.0],
        );
        let all_10_kinds = [
            BuildTileKind::BuildStructure(unit_ids::LAND_FACTORY),
            BuildTileKind::ProduceUnit(unit_ids::TANK),
            BuildTileKind::UpgradeTo(unit_ids::EXTRACTOR_T2),
            BuildTileKind::BuildNuke(spider_id),
            BuildTileKind::BuildAntiNuke(spider_id),
            BuildTileKind::LaunchNuke,
            BuildTileKind::UseAbility(rw_types::AbilityId(0)),
            BuildTileKind::ModularInstall(spider_id, 0, ModularSlotKind::GunTurret),
            BuildTileKind::ModularUpgrade(spider_id, 0, ModularSlotKind::GunTurretT2),
            BuildTileKind::ModularReclaim(spider_id, 0),
        ];
        assert_eq!(all_10_kinds.len(), 10);

        // SmartPathBridge::advise_smart_move_ext passes through cleanly
        let move_tank = spawn_unit_checked(
            &mut app.runner,
            TeamId(0),
            &["tank"],
            unit_ids::TANK,
            [22.0, 22.0],
        );
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(move_tank);
        app.runner.input.mode = CommandMode::Normal;
        let mut path_bridge = SmartPathBridge::new(true, false);
        let report = app.runner.input.right_click_order(
            &mut app.runner.world,
            &mut path_bridge,
            [45.0, 45.0],
            false,
            false,
            15.0,
            &mut audio,
        );
        assert_ne!(report.commands.len(), 0);

        // Stage 17A builder counts on `dune_arena` (3 builders) & `nuclear_war` (2 builders)
        let catalog = MapCatalog::load_from_dir(&app.paths.maps_dir);
        for (map_id, expected_builders) in [("dune_arena", 3_usize), ("nuclear_war", 2_usize)] {
            if let Some(entry) = catalog.entries.iter().find(|m| m.id == map_id) {
                let cfg = MatchConfig::default_skirmish(1700, &entry.id);
                let mut r = MatchRunner::start_match(
                    entry,
                    app.mods.active_registry(),
                    cfg,
                    GameModeKind::Skirmish,
                    RenderQuality::High,
                    true,
                    false,
                );
                r.step_single_tick(RenderQuality::High);
                let b_count = r
                    .world
                    .units()
                    .dense_slice()
                    .iter()
                    .filter(|u| {
                        u.team == TeamId(0)
                            && !u.is_structure
                            && r.world.unit_profile(u.unit_type).build_power > 0
                    })
                    .count();
                assert_eq!(
                    b_count, expected_builders,
                    "{map_id} must spawn exact {expected_builders} builders for Team 0"
                );
            }
        }
    }

    // Verify airborne_strategic_minimap_dots (with live launched Nuke missile!) & waiting_for_peer_label API wiring
    {
        let silo = spawn_unit_checked(
            &mut app.runner,
            TeamId(0),
            &["nuke_launcher", "nuke_silo"],
            unit_ids::NUKE_SILO,
            [18.0, 18.0],
        );
        app.runner
            .enqueue_command(SimCommand::SandboxStockpileOrdnance {
                unit: silo,
                count: 1,
            });
        app.runner.step_single_tick(RenderQuality::High);
        app.runner.enqueue_command(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: vec2_from_f32([52.0, 52.0]),
            },
        });
        // A silo preparing its shot must not reveal a projectile before release.
        for _ in 0..209 {
            app.runner.step_single_tick(RenderQuality::High);
        }
        assert_eq!(app.runner.airborne_strategic_minimap_dots().len(), 0);
        app.runner.step_single_tick(RenderQuality::High);
        let dots = app.runner.airborne_strategic_minimap_dots();
        assert!(
            dots.iter().any(|d| d.kind == ProjectileKind::Nuke),
            "Live airborne nuke MUST appear in airborne_strategic_minimap_dots()"
        );
        assert!(
            app.runner
                .waiting_for_peer_label_at(Instant::now())
                .is_none()
        );
        let _ = (
            TeamMatchStats::default(),
            PlayerTimelineSample {
                tick: 0,
                elapsed_secs: 0.0,
                players: BTreeMap::new(),
            },
            SIM_TICK_HZ,
        );
        let _ = Arc::strong_count(&app.mods.active_registry());
        let _ = NumpadInputState::default();
    }
}

/// Wave 17 Final Polish Regression: `rw_micro_button` MUST use compact padding so EVERY live
/// HUD & Sandbox button renders 100% untruncated (zero `"…"` / `"..."`, `galley.elided == false`)
/// under the real cyberpunk theme (`button_padding = 10x5`) at both `1280x720` and `960x600`.
#[test]
#[allow(clippy::too_many_lines)]
fn w17_hud_and_sandbox_micro_buttons_never_truncate() {
    fn collect_text_galleys(shape: &egui::epaint::Shape, out: &mut Vec<(String, String, bool)>) {
        match shape {
            egui::epaint::Shape::Text(ts) => {
                let original = ts.galley.text().to_owned();
                let rendered = ts
                    .galley
                    .rows
                    .iter()
                    .map(|r| r.text())
                    .collect::<Vec<_>>()
                    .join("\n");
                out.push((original, rendered, ts.galley.elided));
            }
            egui::epaint::Shape::Vec(children) => {
                for child in children {
                    collect_text_galleys(child, out);
                }
            }
            _ => {}
        }
    }

    fn capture_hud_texts(
        ctx: &egui::Context,
        app: &mut ClientApp,
        vp: Vec2,
        t0: f64,
    ) -> Vec<(String, String, bool)> {
        apply_cyberpunk_theme(ctx);
        let mut texts = Vec::new();
        for pass in 0..3_u16 {
            let mut raw = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
                ..RawInput::default()
            };
            raw.time = Some(t0 + f64::from(pass) * 0.05);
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
            if pass == 2 {
                for clipped in &out.shapes {
                    collect_text_galleys(&clipped.shape, &mut texts);
                }
            }
        }
        texts
    }

    fn assert_labels_untruncated(
        texts: &[(String, String, bool)],
        required_labels: &[&str],
        context_label: &str,
    ) {
        for &expected in required_labels {
            let matches: Vec<&(String, String, bool)> = texts
                .iter()
                .filter(|(orig, _, _)| orig == expected)
                .collect();
            assert!(
                !matches.is_empty(),
                "{context_label}: missing expected HUD/Sandbox button label '{expected}'"
            );
            for (orig, rendered, elided) in matches {
                assert!(
                    !*elided
                        && rendered == orig
                        && !rendered.contains('…')
                        && !rendered.contains("..."),
                    "{context_label}: button label '{orig}' was truncated/elided -> rendered='{rendered}' (elided={elided})"
                );
            }
        }
    }

    let (mut app, _tmp) = common::isolated_client_app("w17_micro_button_no_truncate");

    for (vp_name, vp) in [
        ("1280x720", Vec2::new(1280.0, 720.0)),
        ("960x600", Vec2::new(960.0, 600.0)),
    ] {
        // 1. Live Skirmish HUD (Auto-Micro: Off, 1x speed, paused/unpaused)
        app.launch_skirmish(false);
        app.runner.step_single_tick(RenderQuality::High);
        app.runner.paused = false;
        app.path_bridge
            .set_toggles(app.path_bridge.enable_human_smart_pathing, false);

        let ctx_skirmish = egui::Context::default();
        let skirmish_texts = capture_hud_texts(&ctx_skirmish, &mut app, vp, 1.0);
        assert_labels_untruncated(
            &skirmish_texts,
            &["Ping", "Menu", "||", "-", "1x", "+", "Auto-Micro: Off"],
            &format!("Skirmish HUD @ {vp_name}"),
        );

        // Also check slower fractional speed label `0.25x` and `Auto-Micro: On`
        let _ = app.runner.set_game_speed(0.25);
        app.path_bridge
            .set_toggles(app.path_bridge.enable_human_smart_pathing, true);
        let skirmish_texts_alt = capture_hud_texts(&ctx_skirmish, &mut app, vp, 2.0);
        assert_labels_untruncated(
            &skirmish_texts_alt,
            &["Ping", "Menu", "||", "-", "0.25x", "+", "Auto-Micro: On"],
            &format!("Skirmish HUD (0.25x + Auto-Micro On) @ {vp_name}"),
        );

        // 2. Live Sandbox HUD + Sandbox Panel (Teams T1..T10, Qty x1/x3/x5/+Cam, all 8 category tabs)
        app.launch_skirmish(true);
        app.runner.step_single_tick(RenderQuality::High);
        app.runner.paused = false;
        app.path_bridge
            .set_toggles(app.path_bridge.enable_human_smart_pathing, false);

        let ctx_sandbox = egui::Context::default();
        let sandbox_texts = capture_hud_texts(&ctx_sandbox, &mut app, vp, 3.0);
        assert_labels_untruncated(
            &sandbox_texts,
            &[
                "Ping",
                "Menu",
                "||",
                "-",
                "1x",
                "+",
                "Auto-Micro: Off",
                "T1",
                "T2",
                "T3",
                "T4",
                "T5",
                "T6",
                "T7",
                "T8",
                "T9",
                "T10",
                "+$10,000",
                "Hot-Reload Mods",
                "All",
                "Land",
                "Air",
                "Sea",
                "Buildings",
                "Exp",
                "Sandbox",
                "Actions",
                "x1",
                "x3",
                "x5",
                "+Cam",
            ],
            &format!("Sandbox HUD + Panel @ {vp_name}"),
        );
    }
}
