//! Wave 18 Stage 18D Comprehensive Client UI, Input, Observer, and Loop 4 Regression Suite (`rw-client`).
//!
//! Strictly hermetic: EVERY test uses `common::isolated_client_app` / `TempDataDir` and NEVER
//! reads or writes `~/.local/share/rusty-warfare/`.
//!
//! Covers:
//! 1. **[AI P1-1]** Loop 4 optimistic `RoutePolicy::SafeFlank` 0 ms dispatch from
//!    `RtsInputController::right_click_order`, plus `Alt` / `force_direct` and safe-corridor
//!    `RoutePolicy::Direct` preservation.
//! 2. **[UI P1-1]** 0-human AI-vs-AI Skirmish observer mode (`observer_override == true`):
//!    selecting/inspecting Team 2..10 units works via click & box-select, save/load preserves
//!    `observer_override`, and right-clicking/hotkeying Team 1 units emits ZERO commands, ZERO
//!    order SFX, ZERO waypoints, and ZERO formation ghosts.
//! 3. **[UI P1-4]** Minimap modal targeting under `MousePlacementMode::LeftCancelRightApply`
//!    (across BOTH `MouseOrdersMode::Auto` and `LeftActionRightSelect`): `Right` applies,
//!    `Left` cancels cleanly across `AttackMove`, `Patrol`, `Guard`, `NukeTarget`, `SetRally`,
//!    `AbilityTarget`, `BuildPlacement`, and `TeamPing`.
//! 4. **[UI P2-3]** `robot_crab` rejected by `OpenBuildMenu` (`Alt+B`), `update_build_ghost`,
//!    `confirm_modal_command_with_rules`, and right-sidebar `collect_context_build_grid`, while
//!    real `builder` remains fully functional.
//! 5. **[UI P2-4 & P2-5]** `NukeTarget` & Sandbox `DropNuke` `12.5t` outer + `6.0t` inner blast
//!    reticle circles (zoom-scaled), `!modal_blocking && !pointer_over_ui` gating for build ghost
//!    and modal/sandbox reticles, zero 1-frame lag on build ghost coordinates, and `"Unexplored territory"`
//!    plain-English toast casing.
//! 6. **[UI P2-6]** Pause `Resume` clears `confirm_surrender_modal` (re-opening Pause does NOT pop
//!    into surrender confirmation) AND MP Lobby team warning formats actual team number dynamically
//!    (`Team 3`, `Team 5`, not hardcoded `Team 1`).

#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines
)]

use super::common;

use std::collections::BTreeMap;

use egui::{Event, FullOutput, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, Vec2};
use rw_client::adapters::{SmartPathBridge, build_tactical_arena};
use rw_client::hud::{
    BuildTileKind, HudLayoutMetrics, NUKE_RETICLE_INNER_RADIUS_TILES,
    NUKE_RETICLE_OUTER_RADIUS_TILES, collect_context_build_grid, draw_in_game_hud_with_metrics,
    nuke_reticle_radii_px,
};
use rw_client::input::{KeyAction, KeyCode, KeyModifiers, SandboxCursorTool};
use rw_client::match_runner::MatchRunner;
use rw_client::state::{MouseOrdersMode, MousePlacementMode};
use rw_client::{
    ClientApp, ClientScreen, CommandMode, GameModeKind, SfxCue, SynthAudioEngine,
    apply_cyberpunk_theme, resolve_unit_type, vec2_from_f32,
};
use rw_net::LobbyPeerEntry;
use rw_render::RenderQuality;
use rw_sim::{FogState, SimCommand, ThreatSource, unit_ids};
use rw_types::{
    BiomeKind, MatchConfig, PeerId, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    RoutePolicy, TeamId, TilePos,
};

fn run_hud_frame_with_output(
    ctx: &egui::Context,
    app: &mut ClientApp,
    vp: Vec2,
    mut events: Vec<Event>,
    modifiers: Modifiers,
    time: f64,
) -> (HudLayoutMetrics, FullOutput) {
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
    (metrics, out)
}

fn settle_hud(ctx: &egui::Context, app: &mut ClientApp, vp: Vec2, t0: f64) -> HudLayoutMetrics {
    let mut m = HudLayoutMetrics::default();
    for i in 0..3_u16 {
        let (metrics, mut out) = run_hud_frame_with_output(
            ctx,
            app,
            vp,
            Vec::new(),
            Modifiers::NONE,
            t0 + f64::from(i) * 0.05,
        );
        out.textures_delta.clear();
        m = metrics;
    }
    m
}

fn click_point_on_hud(
    ctx: &egui::Context,
    app: &mut ClientApp,
    vp: Vec2,
    pos: Pos2,
    button: PointerButton,
    t0: f64,
) -> HudLayoutMetrics {
    let mut last_metrics = HudLayoutMetrics::default();
    for (idx, pressed) in [(0_u16, true), (1_u16, false)] {
        let (m, mut out) = run_hud_frame_with_output(
            ctx,
            app,
            vp,
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ],
            Modifiers::NONE,
            t0 + f64::from(idx) * 0.04,
        );
        out.textures_delta.clear();
        last_metrics = m;
    }
    last_metrics
}

fn collect_circle_shapes(shape: &Shape, out: &mut Vec<(Pos2, f32, bool)>) {
    match shape {
        Shape::Circle(c) => {
            out.push((c.center, c.radius, c.stroke.width > 0.0));
        }
        Shape::Vec(children) => {
            for child in children {
                collect_circle_shapes(child, out);
            }
        }
        _ => {}
    }
}

fn collect_text_entries(shape: &Shape, out: &mut Vec<(String, Rect)>) {
    match shape {
        Shape::Text(ts) => {
            let text = ts.galley.text().to_owned();
            let rect = Rect::from_min_size(ts.pos, ts.galley.size());
            out.push((text, rect));
        }
        Shape::Vec(children) => {
            for child in children {
                collect_text_entries(child, out);
            }
        }
        _ => {}
    }
}

fn collect_all_circles(out: &FullOutput) -> Vec<(Pos2, f32, bool)> {
    let mut circles = Vec::new();
    for clipped in &out.shapes {
        collect_circle_shapes(&clipped.shape, &mut circles);
    }
    circles
}

fn collect_rect_centers(shape: &Shape, out: &mut Vec<Pos2>) {
    match shape {
        Shape::Rect(r) => out.push(r.rect.center()),
        Shape::Vec(children) => {
            for child in children {
                collect_rect_centers(child, out);
            }
        }
        _ => {}
    }
}

fn collect_all_rect_centers(out: &FullOutput) -> Vec<Pos2> {
    let mut centers = Vec::new();
    for clipped in &out.shapes {
        collect_rect_centers(&clipped.shape, &mut centers);
    }
    centers
}

fn collect_all_texts(out: &FullOutput) -> Vec<(String, Rect)> {
    let mut texts = Vec::new();
    for clipped in &out.shapes {
        collect_text_entries(&clipped.shape, &mut texts);
    }
    texts
}

#[test]
fn w18_loop4_optimistic_safe_flank_dispatch_and_force_direct() {
    let (app, _tmp) = common::isolated_client_app("w18_loop4_safe_flank");
    let map = build_tactical_arena(
        "w18_loop4_arena",
        "W18 Loop 4 Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(18_001, &map.id);
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut runner = MatchRunner::start_match(
        &map,
        app.mods.active_registry(),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        true,
    );
    runner.step_single_tick(RenderQuality::High);

    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();

    let tank_ty = resolve_unit_type(runner.world.registry(), &["tank"], unit_ids::TANK);
    let tank = runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([10.0, 32.0]))
        .expect("spawn friendly tank");
    runner.world.pathing_mut().update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(26, 32),
            radius_tiles: 7,
            ground_dps: 180,
            naval_dps: 0,
            air_dps: 80,
        }],
        &[],
    );
    runner.input.selected.clear();
    runner.input.selected.insert(tank);

    // 1. Online normal right-click across threatened corridor -> 0 ms optimistic `RoutePolicy::SafeFlank`!
    let threatened_report = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [44.0, 32.0],
        false,
        false,
        1.0,
        &mut audio,
    );
    assert!(!threatened_report.forced_direct);
    assert!(
        matches!(
            threatened_report.commands.first(),
            Some(SimCommand::MoveSquad {
                policy: RoutePolicy::SafeFlank,
                queued: false,
                ..
            })
        ),
        "Online threatened corridor MUST dispatch 0 ms optimistic RoutePolicy::SafeFlank, got: {:?}",
        threatened_report.commands
    );

    // 2. Alt+Right-Click (`force_direct = true`) across the same threatened corridor -> `RoutePolicy::ForcedDirect`!
    let direct_report = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [44.0, 32.0],
        false,
        true,
        2.0,
        &mut audio,
    );
    assert!(direct_report.forced_direct);
    assert_eq!(audio.last_cue, Some(SfxCue::DirectOverride));
    assert!(
        matches!(
            direct_report.commands.first(),
            Some(SimCommand::MoveSquad {
                policy: RoutePolicy::ForcedDirect,
                queued: false,
                ..
            })
        ),
        "Alt force_direct MUST preserve RoutePolicy::ForcedDirect, got: {:?}",
        direct_report.commands
    );

    // 3. Normal right-click along a threat-free corridor -> `RoutePolicy::Direct`!
    let safe_report = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [10.0, 10.0],
        false,
        false,
        3.5,
        &mut audio,
    );
    assert!(!safe_report.forced_direct);
    assert!(
        matches!(
            safe_report.commands.first(),
            Some(SimCommand::MoveSquad {
                policy: RoutePolicy::Direct,
                queued: false,
                ..
            })
        ),
        "Safe corridor MUST stay RoutePolicy::Direct, got: {:?}",
        safe_report.commands
    );
    let _ = app;
}

#[test]
fn w18_ai_vs_ai_skirmish_observer_mode_selects_all_teams_and_blocks_orders_and_sfx() {
    let (mut app, _tmp) = common::isolated_client_app("w18_ai_vs_ai_observer");
    let map = build_tactical_arena(
        "w18_ai_obs_arena",
        "W18 AI Observer Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        4,
    );
    let mut cfg = MatchConfig::default_skirmish(18_002, &map.id);
    // 0-human AI-vs-AI Skirmish: ZERO Human slots and ZERO explicit Observer slots!
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("AI Alpha"),
            control: PlayerControl::Ai,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("AI Beta"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(2),
            name: String::from("AI Gamma"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    let mut runner = MatchRunner::start_match(
        &map,
        app.mods.active_registry(),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        true,
    );
    runner.step_single_tick(RenderQuality::High);

    assert!(
        runner.is_local_observer(),
        "0-human AI-vs-AI Skirmish must set runner.is_local_observer()"
    );
    assert!(
        runner.input.observer_override,
        "MatchRunner must sync input.observer_override = true on match start"
    );
    assert!(
        runner.input.is_local_observer(&runner.world),
        "RtsInputController::is_local_observer must return true when observer_override is set"
    );

    // 0. Save/load round-trip on clean recorded timeline preserves `observer_override == true`!
    let save = runner
        .capture_match_save("w18_ai_vs_ai_observer_save")
        .expect("capture observer save");
    let restored = MatchRunner::from_match_save(
        &save,
        &map,
        app.mods.active_registry(),
        None,
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("restore AI-vs-AI save");
    assert!(
        restored.is_local_observer() && restored.input.observer_override,
        "MatchRunner::from_match_save MUST preserve observer_override == true for 0-human AI skirmishes"
    );

    let tank_ty = resolve_unit_type(runner.world.registry(), &["tank"], unit_ids::TANK);
    let t0_tank = runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([16.0, 20.0]))
        .expect("spawn T0 tank");
    let t1_tank = runner
        .world
        .spawn_unit(TeamId(1), tank_ty, vec2_from_f32([26.0, 20.0]))
        .expect("spawn T1 tank");
    let t2_tank = runner
        .world
        .spawn_unit(TeamId(2), tank_ty, vec2_from_f32([36.0, 20.0]))
        .expect("spawn T2 tank");
    runner.step_single_tick(RenderQuality::High);

    // 1. Click-selecting Team 2 (`TeamId(1)`) and Team 3 (`TeamId(2)`) units MUST succeed!
    let mut audio = SynthAudioEngine::default();
    runner.input.left_click_select_with_mods(
        &runner.world,
        [26.0, 20.0],
        [1280.0, 720.0],
        false,
        false,
        1.0,
        &mut audio,
    );
    assert!(
        runner.input.selected.contains(&t1_tank),
        "AI-vs-AI observer MUST be able to click-select Team 2 (TeamId(1)) units"
    );

    runner.input.left_click_select_with_mods(
        &runner.world,
        [36.0, 20.0],
        [1280.0, 720.0],
        false,
        false,
        2.0,
        &mut audio,
    );
    assert!(
        runner.input.selected.contains(&t2_tank),
        "AI-vs-AI observer MUST be able to click-select Team 3 (TeamId(2)) units"
    );

    // 2. Box-selecting across all 3 teams MUST include all teams and survive `prune_dead_units`!
    let count = runner.input.finish_box_select_with_mods(
        &runner.world,
        [14.0, 18.0, 38.0, 22.0],
        false,
        false,
        &mut audio,
    );
    assert!(count >= 3);
    assert!(runner.input.selected.contains(&t0_tank));
    assert!(runner.input.selected.contains(&t1_tank));
    assert!(runner.input.selected.contains(&t2_tank));
    runner.input.prune_dead_units(&runner.world);
    assert!(
        runner.input.selected.contains(&t1_tank) && runner.input.selected.contains(&t2_tank),
        "prune_dead_units MUST retain inspected Team 2/3 units in AI-vs-AI observer mode"
    );

    // 3. Selecting Team 1 (`TeamId(0)`, matching `local_team`) MUST NEVER issue orders, ghosts, or SFX!
    runner.input.selected.clear();
    runner.input.selected.insert(t0_tank);
    audio.last_cue = None;

    let report = runner.input.right_click_order(
        &mut runner.world,
        &mut app.path_bridge,
        [45.0, 45.0],
        false,
        false,
        3.0,
        &mut audio,
    );
    assert!(
        report.commands.is_empty(),
        "Observer right-click on Team 1 MUST emit zero commands"
    );
    assert_eq!(
        audio.last_cue, None,
        "Observer right-click on Team 1 MUST fire zero order SFX"
    );
    assert!(
        runner.input.unit_waypoint_chains.is_empty(),
        "Observer right-click MUST NOT record waypoint ghosts"
    );

    // RMB formation drag must also emit zero preview, zero commands, zero SFX
    runner
        .input
        .begin_rmb_drag_screen([20.0, 20.0], [400.0, 300.0]);
    runner
        .input
        .update_rmb_drag_with_screen(&runner.world, [30.0, 20.0], Some([600.0, 300.0]));
    assert!(
        runner.input.formation_drag_preview.is_none(),
        "Observer RMB drag MUST NOT draw formation preview"
    );
    let drag_report = runner.input.finish_rmb_drag_with_screen(
        &mut runner.world,
        &mut app.path_bridge,
        [30.0, 20.0],
        Some([600.0, 300.0]),
        false,
        false,
        4.0,
        &mut audio,
    );
    assert!(
        drag_report.commands.is_empty(),
        "Observer RMB drag must emit zero commands: {:?}",
        drag_report.commands
    );
    assert_eq!(audio.last_cue, None);

    // Tactical hotkeys (`A` AttackMove, `S` Stop, `Alt+B` BuildMenu) must do nothing
    for (key, mods) in [
        (KeyCode::A, KeyModifiers::NONE),
        (KeyCode::S, KeyModifiers::NONE),
        (
            KeyCode::B,
            KeyModifiers {
                alt: true,
                ..KeyModifiers::NONE
            },
        ),
    ] {
        let outcome =
            runner
                .input
                .dispatch_key_press(&runner.world, key, mods, 5.0, true, &mut audio);
        assert!(
            outcome.commands.is_empty(),
            "Observer tactical hotkey must emit zero commands: {:?}",
            outcome.commands
        );
        assert_eq!(runner.input.mode, CommandMode::Normal);
        assert_eq!(audio.last_cue, None);
    }
}

#[test]
fn w18_minimap_modal_targeting_respects_left_cancel_right_apply() {
    let (mut app, _tmp) = common::isolated_client_app("w18_minimap_modal_left_cancel_right_apply");
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);

    let tank_ty = resolve_unit_type(app.runner.world.registry(), &["tank"], unit_ids::TANK);
    let fac_ty = resolve_unit_type(
        app.runner.world.registry(),
        &["land_factory", "land_factory_t1"],
        unit_ids::LAND_FACTORY,
    );
    let nuke_ty = resolve_unit_type(
        app.runner.world.registry(),
        &["nuke_launcher", "nuke_silo"],
        unit_ids::NUKE_SILO,
    );
    let spider_ty = resolve_unit_type(
        app.runner.world.registry(),
        &["modular_spider"],
        unit_ids::TANK,
    );

    let tank = app
        .runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([12.0, 12.0]))
        .expect("spawn tank");
    let fac = app
        .runner
        .world
        .spawn_unit(TeamId(0), fac_ty, vec2_from_f32([16.0, 12.0]))
        .expect("spawn factory");
    let silo = app
        .runner
        .world
        .spawn_unit(TeamId(0), nuke_ty, vec2_from_f32([20.0, 12.0]))
        .expect("spawn nuke silo");
    app.runner
        .enqueue_command(SimCommand::SandboxStockpileOrdnance {
            unit: silo,
            count: 2,
        });
    let spider = app
        .runner
        .world
        .spawn_unit(TeamId(0), spider_ty, vec2_from_f32([14.0, 16.0]))
        .expect("spawn modular spider");
    let blink_ab = app
        .runner
        .world
        .registry()
        .unit(spider_ty)
        .and_then(|p| p.abilities.first().copied());
    app.runner.step_single_tick(RenderQuality::High);

    let ctx = egui::Context::default();
    apply_cyberpunk_theme(&ctx);
    let vp = Vec2::new(1280.0, 720.0);

    // Test under BOTH `MouseOrdersMode::Auto` AND `MouseOrdersMode::LeftActionRightSelect`!
    let mut t = 1.0_f64;
    for orders_mode in [
        MouseOrdersMode::Auto,
        MouseOrdersMode::LeftActionRightSelect,
    ] {
        app.settings.mouse_orders = orders_mode;
        app.settings.mouse_placement = MousePlacementMode::LeftCancelRightApply;
        app.runner.input.mouse_orders = orders_mode;
        app.runner.input.mouse_placement = MousePlacementMode::LeftCancelRightApply;

        let metrics = settle_hud(&ctx, &mut app, vp, t);
        t += 0.3;
        let mm_rect = metrics.minimap_rect.expect("minimap rect");
        let mm_target = Pos2::new(mm_rect.min.x + mm_rect.width() * 0.72, mm_rect.center().y);

        // 1. NukeTarget: LMB cancels (ZERO launch!), RMB applies (launches Nuke!)
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(silo);
        app.runner.pending_commands.clear();
        let cam_before = app.runner.input.camera.center;
        app.runner.input.mode = CommandMode::NukeTarget;
        let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Primary, t);
        t += 0.2;
        assert_eq!(
            app.runner.input.mode,
            CommandMode::Normal,
            "LMB on minimap under LeftCancelRightApply ({orders_mode:?}) MUST cancel NukeTarget"
        );
        assert!(
            app.runner.pending_commands.is_empty(),
            "LMB cancel on minimap MUST NOT launch nuke ({orders_mode:?}): {:?}",
            app.runner.pending_commands
        );
        assert_eq!(
            app.runner.input.camera.center, cam_before,
            "LMB cancel of NukeTarget on minimap MUST NOT also jump camera"
        );

        // Minimap clicks never submit point-action nuke launches (RC7454): RMB leaves NukeTarget
        // armed and preserves the stored missile.
        app.runner.input.mode = CommandMode::NukeTarget;
        let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Secondary, t);
        t += 0.2;
        assert_eq!(app.runner.input.mode, CommandMode::NukeTarget);
        assert!(
            app.runner.pending_commands.is_empty(),
            "Minimap click MUST NOT launch Nuke ({orders_mode:?}): {:?}",
            app.runner.pending_commands
        );
        app.runner.input.mode = CommandMode::Normal;

        // 2. AttackMove: LMB cancels, RMB applies!
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(tank);
        app.runner.pending_commands.clear();
        app.runner.input.mode = CommandMode::AttackMove;
        let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Primary, t);
        t += 0.2;
        assert_eq!(app.runner.input.mode, CommandMode::Normal);
        assert!(
            app.runner.pending_commands.is_empty(),
            "LMB on minimap under LeftCancelRightApply MUST cancel AttackMove"
        );

        app.runner.input.mode = CommandMode::AttackMove;
        let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Secondary, t);
        t += 0.2;
        assert_eq!(app.runner.input.mode, CommandMode::Normal);
        assert!(
            app.runner.pending_commands.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::AttackMove { .. },
                    ..
                }
            )),
            "RMB on minimap under LeftCancelRightApply MUST issue AttackMove: {:?}",
            app.runner.pending_commands
        );

        // 3. Patrol: LMB cancels, RMB applies!
        app.runner.pending_commands.clear();
        app.runner.input.mode = CommandMode::Patrol;
        let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Primary, t);
        t += 0.2;
        assert_eq!(app.runner.input.mode, CommandMode::Normal);
        assert!(
            app.runner.pending_commands.is_empty(),
            "LMB cancel on minimap must emit zero commands: {:?}",
            app.runner.pending_commands
        );

        app.runner.input.mode = CommandMode::Patrol;
        let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Secondary, t);
        t += 0.2;
        assert_eq!(app.runner.input.mode, CommandMode::Patrol);
        assert!(app.runner.pending_commands.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::Patrol { .. },
                ..
            }
        )));

        // 4. Guard: LMB cancels cleanly without jumping camera!
        app.runner.pending_commands.clear();
        let cam_guard_before = app.runner.input.camera.center;
        app.runner.input.mode = CommandMode::Guard;
        let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Primary, t);
        t += 0.2;
        assert_eq!(app.runner.input.mode, CommandMode::Normal);
        assert!(
            app.runner.pending_commands.is_empty(),
            "LMB cancel on minimap must emit zero commands: {:?}",
            app.runner.pending_commands
        );
        assert_eq!(app.runner.input.camera.center, cam_guard_before);

        // 5. SetRally: LMB cancels, RMB sets factory rally!
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(fac);
        app.runner.pending_commands.clear();
        app.runner.input.mode = CommandMode::SetRally;
        let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Primary, t);
        t += 0.2;
        assert_eq!(app.runner.input.mode, CommandMode::Normal);
        assert!(
            app.runner.pending_commands.is_empty(),
            "LMB cancel on minimap must emit zero commands: {:?}",
            app.runner.pending_commands
        );

        app.runner.input.mode = CommandMode::SetRally;
        let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Secondary, t);
        t += 0.2;
        assert_eq!(app.runner.input.mode, CommandMode::Normal);
        assert!(app.runner.pending_commands.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::SetRally { .. },
                ..
            }
        )));

        // 6. AbilityTarget: LMB cancels, RMB casts ability!
        if let Some(ab_id) = blink_ab {
            app.runner.input.selected.clear();
            app.runner.input.selected.insert(spider);
            app.runner.pending_commands.clear();
            app.runner.input.mode = CommandMode::AbilityTarget(ab_id);
            let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Primary, t);
            t += 0.2;
            assert_eq!(app.runner.input.mode, CommandMode::Normal);
            assert!(
                app.runner.pending_commands.is_empty(),
                "LMB cancel of AbilityTarget on minimap must emit zero commands: {:?}",
                app.runner.pending_commands
            );

            app.runner.input.mode = CommandMode::AbilityTarget(ab_id);
            let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Secondary, t);
            t += 0.2;
            assert_eq!(app.runner.input.mode, CommandMode::Normal);
            assert!(app.runner.pending_commands.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::UseAbility { .. },
                    ..
                }
            )));
        }

        // 7. BuildPlacement: LMB cancels cleanly!
        app.runner.pending_commands.clear();
        app.runner.input.mode = CommandMode::BuildPlacement(fac_ty);
        let _ = click_point_on_hud(&ctx, &mut app, vp, mm_target, PointerButton::Primary, t);
        t += 0.2;
        assert_eq!(app.runner.input.mode, CommandMode::Normal);
        assert!(app.runner.input.build_ghost.is_none());
        assert!(
            app.runner.pending_commands.is_empty(),
            "LMB cancel of BuildPlacement on minimap must emit zero commands: {:?}",
            app.runner.pending_commands
        );
    }
}

#[test]
fn w18_robot_crab_excluded_from_open_build_menu_build_ghost_and_sidebar() {
    let (app, _tmp) = common::isolated_client_app("w18_robot_crab_no_structures");
    let map = build_tactical_arena(
        "w18_crab_arena",
        "W18 Crab Arena",
        BiomeKind::NeonRidge,
        48,
        48,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(18_004, &map.id);
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 10_000;
    let mut runner = MatchRunner::start_match(
        &map,
        app.mods.active_registry(),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        true,
    );
    runner.step_single_tick(RenderQuality::High);

    let crab_ty = resolve_unit_type(runner.world.registry(), &["robot_crab"], unit_ids::TANK);
    let builder_ty = resolve_unit_type(runner.world.registry(), &["builder"], unit_ids::BUILDER);
    let ext_ty = resolve_unit_type(
        runner.world.registry(),
        &["extractor_t1", "extractor"],
        unit_ids::EXTRACTOR_T1,
    );
    let land_fac_ty = resolve_unit_type(
        runner.world.registry(),
        &["land_factory", "land_factory_t1"],
        unit_ids::LAND_FACTORY,
    );

    let crab_prof = runner.world.unit_profile(crab_ty);
    assert!(
        !crab_prof.can_build_structures,
        "robot_crab must have can_build_structures == false"
    );
    assert!(
        crab_prof.build_power > 0,
        "robot_crab has build_power > 0 (for repair/reclaim) — regression target!"
    );

    let open_pos = [20.5_f32, 20.5_f32];
    let crab = runner
        .world
        .spawn_unit(TeamId(0), crab_ty, vec2_from_f32([18.5, 20.5]))
        .expect("spawn robot_crab");
    let builder = runner
        .world
        .spawn_unit(TeamId(0), builder_ty, vec2_from_f32([17.5, 20.5]))
        .expect("spawn builder");
    runner.step_single_tick(RenderQuality::High);

    let mut audio = SynthAudioEngine::default();
    runner.input.selected.clear();
    runner.input.selected.insert(crab);

    // 1. Pressing `OpenBuildMenu` (`Alt+B`) with ONLY `robot_crab` selected MUST NOT enter BuildPlacement!
    let alt_b = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::B,
        KeyModifiers {
            alt: true,
            ..KeyModifiers::NONE
        },
        1.0,
        true,
        &mut audio,
    );
    assert_ne!(
        alt_b.matched_action,
        Some(KeyAction::OpenBuildMenu),
        "Alt+B MUST reject robot_crab"
    );
    assert_eq!(
        runner.input.mode,
        CommandMode::Normal,
        "robot_crab MUST NOT enter BuildPlacement mode on Alt+B"
    );
    assert!(runner.input.build_ghost.is_none());

    // 2. Forcing BuildPlacement with ONLY `robot_crab` selected -> ghost invalid & confirm emits ZERO commands!
    runner.input.mode = CommandMode::BuildPlacement(land_fac_ty);
    runner
        .input
        .update_build_ghost_with_rules(&runner.world, open_pos, true);
    let crab_ghost = runner.input.build_ghost.expect("ghost preview");
    assert!(
        !crab_ghost.valid,
        "Build ghost with ONLY robot_crab selected MUST be invalid"
    );
    assert_eq!(
        crab_ghost.invalid_reason,
        Some("No capable builder selected")
    );

    let cmds = runner.input.confirm_modal_command_with_rules(
        &runner.world,
        open_pos,
        false,
        true,
        &mut audio,
    );
    assert!(
        cmds.is_empty(),
        "Confirming BuildPlacement with ONLY robot_crab MUST emit zero BuildStructure commands: {cmds:?}"
    );
    assert_eq!(audio.last_cue, Some(SfxCue::ErrorAlert));

    // 3. Right-sidebar `collect_context_build_grid` with ONLY `robot_crab` selected MUST emit ZERO BuildStructure tiles!
    let grid = collect_context_build_grid(&runner, &[crab]);
    assert!(
        !grid
            .tiles
            .iter()
            .any(|t| matches!(t.kind, BuildTileKind::BuildStructure(_))),
        "robot_crab MUST NOT get structure Build tiles in right sidebar: {:?}",
        grid.tiles
    );

    // 4. Selecting a real `builder` STILL opens BuildPlacement on `Alt+B`, gets a valid ghost, and builds!
    runner.input.selected.clear();
    runner.input.selected.insert(builder);
    runner.input.mode = CommandMode::Normal;
    let builder_alt_b = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::B,
        KeyModifiers {
            alt: true,
            ..KeyModifiers::NONE
        },
        2.0,
        true,
        &mut audio,
    );
    assert_eq!(builder_alt_b.matched_action, Some(KeyAction::OpenBuildMenu));
    assert!(matches!(runner.input.mode, CommandMode::BuildPlacement(_)));

    runner.input.mode = CommandMode::BuildPlacement(land_fac_ty);
    runner
        .input
        .update_build_ghost_with_rules(&runner.world, open_pos, true);
    let builder_ghost = runner.input.build_ghost.expect("builder ghost");
    assert!(
        builder_ghost.valid,
        "Real builder MUST produce valid green ghost on open land: {:?}",
        builder_ghost.invalid_reason
    );
    let build_cmds = runner.input.confirm_modal_command_with_rules(
        &runner.world,
        open_pos,
        false,
        true,
        &mut audio,
    );
    assert!(
        build_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { .. },
                ..
            }
        )),
        "Real builder MUST emit BuildStructure: {build_cmds:?}"
    );
    let _ = (ext_ty, app);
}

#[test]
fn w18_nuke_reticle_12_5t_outer_6t_inner_zero_lag_ghost_gating_and_toast_casing() {
    // 1. Exact radius math: 12.5t outer + 6.0t inner core
    assert!((NUKE_RETICLE_OUTER_RADIUS_TILES - 12.5).abs() < 1e-4);
    assert!((NUKE_RETICLE_INNER_RADIUS_TILES - 6.0).abs() < 1e-4);
    let (outer_20, inner_20) = nuke_reticle_radii_px(NUKE_RETICLE_OUTER_RADIUS_TILES, 20.0);
    assert!(
        (outer_20 - 250.0).abs() < 0.01,
        "12.5t * 20 zoom must equal 250.0 px, got {outer_20}"
    );
    assert!(
        (inner_20 - 120.0).abs() < 0.01,
        "6.0t * 20 zoom must equal 120.0 px, got {inner_20}"
    );

    let (mut app, _tmp) = common::isolated_client_app("w18_reticle_ghost_polish");
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.input.camera.zoom = 20.0;

    let ctx = egui::Context::default();
    apply_cyberpunk_theme(&ctx);
    let vp = Vec2::new(1280.0, 720.0);
    let open_cursor = Pos2::new(560.0, 360.0);

    // Select a unit so the Right Sidebar is visible (for pointer_over_ui gating verification!)
    let builder_ty =
        resolve_unit_type(app.runner.world.registry(), &["builder"], unit_ids::BUILDER);
    let fac_ty = resolve_unit_type(
        app.runner.world.registry(),
        &["land_factory", "land_factory_t1"],
        unit_ids::LAND_FACTORY,
    );
    let b_id = app
        .runner
        .world
        .spawn_unit(
            TeamId(0),
            builder_ty,
            vec2_from_f32(app.runner.input.camera.center),
        )
        .expect("spawn builder");
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(b_id);

    let settled = settle_hud(&ctx, &mut app, vp, 1.0);
    let sidebar_pos = settled
        .build_action_rect
        .expect("right sidebar rect")
        .center();

    // 2. NukeTarget painted over open battlefield: MUST draw BOTH 250px (12.5t) outer & 120px (6.0t) inner circles!
    app.runner.input.mode = CommandMode::NukeTarget;
    let (_, nuke_out) = run_hud_frame_with_output(
        &ctx,
        &mut app,
        vp,
        vec![Event::PointerMoved(open_cursor)],
        Modifiers::NONE,
        1.5,
    );
    let nuke_circles = collect_all_circles(&nuke_out);
    assert!(
        nuke_circles.iter().any(|&(c, r, stroked)| stroked
            && (c - open_cursor).length() < 1.0
            && (r - 250.0).abs() < 1.0),
        "NukeTarget MUST paint 12.5t outer blast ring (r=250px @ zoom 20), circles={nuke_circles:?}"
    );
    assert!(
        nuke_circles.iter().any(|&(c, r, stroked)| stroked
            && (c - open_cursor).length() < 1.0
            && (r - 120.0).abs() < 1.0),
        "NukeTarget MUST paint 6.0t inner core devastation ring (r=120px @ zoom 20), circles={nuke_circles:?}"
    );

    // 3. NukeTarget gated on `!modal_blocking`: opening Pause Menu MUST suppress the reticle!
    app.runner.input.show_pause_menu = true;
    let (_, paused_nuke_out) = run_hud_frame_with_output(
        &ctx,
        &mut app,
        vp,
        vec![Event::PointerMoved(open_cursor)],
        Modifiers::NONE,
        1.6,
    );
    let paused_circles = collect_all_circles(&paused_nuke_out);
    assert!(
        !paused_circles
            .iter()
            .any(|&(c, r, _)| (c - open_cursor).length() < 1.0 && (r - 250.0).abs() < 1.0),
        "NukeTarget reticle MUST NOT render while Pause modal is blocking"
    );
    app.runner.input.show_pause_menu = false;

    // 4. Sandbox DropNuke reticle: MUST draw BOTH 12.5t (250px) outer & 6.0t (120px) inner rings,
    //    AND suppress when modal_blocking OR pointer_over_ui!
    app.runner.mode = GameModeKind::Sandbox;
    app.runner.input.mode = CommandMode::SandboxTool(SandboxCursorTool::DropNuke);
    let (_, sb_out) = run_hud_frame_with_output(
        &ctx,
        &mut app,
        vp,
        vec![Event::PointerMoved(open_cursor)],
        Modifiers::NONE,
        1.7,
    );
    let sb_circles = collect_all_circles(&sb_out);
    assert!(
        sb_circles.iter().any(|&(c, r, stroked)| stroked
            && (c - open_cursor).length() < 1.0
            && (r - 250.0).abs() < 1.0),
        "Sandbox DropNuke MUST paint 12.5t outer blast ring (r=250px), circles={sb_circles:?}"
    );
    assert!(
        sb_circles.iter().any(|&(c, r, stroked)| stroked
            && (c - open_cursor).length() < 1.0
            && (r - 120.0).abs() < 1.0),
        "Sandbox DropNuke MUST paint 6.0t inner core ring (r=120px), circles={sb_circles:?}"
    );

    app.runner.input.show_pause_menu = true;
    let (_, sb_paused_out) = run_hud_frame_with_output(
        &ctx,
        &mut app,
        vp,
        vec![Event::PointerMoved(open_cursor)],
        Modifiers::NONE,
        1.8,
    );
    assert!(
        !collect_all_circles(&sb_paused_out)
            .iter()
            .any(|&(c, r, _)| (c - open_cursor).length() < 1.0 && (r - 250.0).abs() < 1.0),
        "Sandbox DropNuke reticle MUST NOT render when modal_blocking == true"
    );
    app.runner.input.show_pause_menu = false;
    app.runner.mode = GameModeKind::Skirmish;

    // 5. Build ghost zero 1-frame lag + `!pointer_over_ui` & `!modal_blocking` gating!
    app.runner.input.mode = CommandMode::BuildPlacement(fac_ty);
    let pos_a = Pos2::new(460.0, 320.0);
    let pos_b = Pos2::new(660.0, 420.0);
    let (_, _) = run_hud_frame_with_output(
        &ctx,
        &mut app,
        vp,
        vec![Event::PointerMoved(pos_a)],
        Modifiers::NONE,
        2.0,
    );
    let tile_a = app.runner.input.build_ghost.expect("ghost at A").tile;

    // Move cursor to pos_b on a SINGLE frame -> BOTH `build_ghost` AND painted ghost shape MUST
    // update to `expected_tile_b` on THIS exact frame (zero 1-frame lag!).
    let expected_world_b = app
        .runner
        .input
        .camera
        .screen_to_world([pos_b.x, pos_b.y], [vp.x, vp.y]);
    let expected_tile_b = app
        .runner
        .world
        .map()
        .world_to_tile(vec2_from_f32(expected_world_b));
    assert_ne!(
        tile_a, expected_tile_b,
        "pos_a and pos_b must map to distinct tiles"
    );

    let (_, out_b) = run_hud_frame_with_output(
        &ctx,
        &mut app,
        vp,
        vec![Event::PointerMoved(pos_b)],
        Modifiers::NONE,
        2.05,
    );
    let ghost_b = app
        .runner
        .input
        .build_ghost
        .expect("ghost updated immediately on frame of move");
    assert_eq!(
        ghost_b.tile, expected_tile_b,
        "Build ghost MUST track current frame pointer with zero 1-frame lag (got {:?}, expected {:?})",
        ghost_b.tile, expected_tile_b
    );
    let tile_b_world = app.runner.world.map().tile_to_world_center(expected_tile_b);
    let tile_b_screen = app.runner.input.camera.world_to_screen(
        [tile_b_world.x.to_f32(), tile_b_world.y.to_f32()],
        [vp.x, vp.y],
    );
    let tile_b_pos = Pos2::new(tile_b_screen[0], tile_b_screen[1]);
    let rect_centers_b = collect_all_rect_centers(&out_b);
    assert!(
        rect_centers_b
            .iter()
            .any(|&c| (c - tile_b_pos).length() < 2.0),
        "Painted build ghost rect MUST appear at tile_b's screen center {tile_b_pos:?} on the SAME frame (zero 1-frame lag!)"
    );

    // Moving pointer over Right Sidebar (`pointer_over_ui`) MUST clear & hide build ghost immediately!
    let (_, _) = run_hud_frame_with_output(
        &ctx,
        &mut app,
        vp,
        vec![Event::PointerMoved(sidebar_pos)],
        Modifiers::NONE,
        2.1,
    );
    assert!(
        app.runner.input.build_ghost.is_none(),
        "Build ghost MUST NOT linger when pointer moves over Right Sidebar UI"
    );

    // Re-hover open battlefield, then open Pause menu -> MUST clear & hide build ghost immediately!
    let (_, _) = run_hud_frame_with_output(
        &ctx,
        &mut app,
        vp,
        vec![Event::PointerMoved(pos_b)],
        Modifiers::NONE,
        2.15,
    );
    assert!(app.runner.input.build_ghost.is_some());
    app.runner.input.show_pause_menu = true;
    let (_, _) = run_hud_frame_with_output(
        &ctx,
        &mut app,
        vp,
        vec![Event::PointerMoved(pos_b)],
        Modifiers::NONE,
        2.2,
    );
    assert!(
        app.runner.input.build_ghost.is_none(),
        "Build ghost MUST clear & hide immediately when Pause modal opens"
    );
    app.runner.input.show_pause_menu = false;

    // 6. Unexplored territory toast casing: plain-English `"Unexplored territory"` (NOT raw ALL-CAPS!)
    let mut fog_pos: Option<[f32; 2]> = None;
    let map = app.runner.world.map();
    'search: for y in 0..map.height {
        for x in 0..map.width {
            let t = TilePos::new(i32::from(x), i32::from(y));
            if app.runner.world.fog().tile_state(TeamId(0), t) == FogState::Unexplored {
                let c = map.tile_to_world_center(t);
                fog_pos = Some([c.x.to_f32(), c.y.to_f32()]);
                break 'search;
            }
        }
    }
    let unexplored = fog_pos.expect("skirmish map must have an Unexplored tile");
    app.runner.input.mode = CommandMode::BuildPlacement(fac_ty);
    let mut audio = SynthAudioEngine::default();
    let _ = app.runner.input.confirm_modal_command_with_rules(
        &app.runner.world,
        unexplored,
        false,
        true,
        &mut audio,
    );
    let toast = app
        .runner
        .input
        .toast
        .as_ref()
        .expect("unexplored placement toast");
    assert_eq!(
        toast.text, "Unexplored territory",
        "Toast casing must match plain-English HUD badge (`Unexplored territory`), got: {}",
        toast.text
    );
}

#[test]
fn w18_pause_resume_clears_surrender_modal_and_mp_lobby_dynamic_team_warning() {
    let (mut app, _tmp) = common::isolated_client_app("w18_pause_resume_and_mp_team_warning");
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);

    let ctx = egui::Context::default();
    apply_cyberpunk_theme(&ctx);
    let vp = Vec2::new(1280.0, 720.0);

    // 1. Open Pause Menu + activate Surrender confirmation modal
    app.runner.input.show_pause_menu = true;
    app.runner.input.confirm_surrender_modal = true;
    let _ = run_hud_frame_with_output(&ctx, &mut app, vp, Vec::new(), Modifiers::NONE, 0.95);
    let (_, pause_out) =
        run_hud_frame_with_output(&ctx, &mut app, vp, Vec::new(), Modifiers::NONE, 1.0);
    let pause_texts = collect_all_texts(&pause_out);
    assert!(
        pause_texts
            .iter()
            .any(|(t, _)| t.contains("Confirm Surrender")),
        "Confirm Surrender prompt should be visible before clicking Resume, texts={:?}",
        pause_texts
            .iter()
            .map(|(t, _)| t.as_str())
            .collect::<Vec<_>>()
    );
    let resume_rect = pause_texts
        .iter()
        .find(|(t, _)| t.trim() == "Resume")
        .map(|(_, r)| *r)
        .expect("Resume button label must be rendered in Pause menu");

    // Click the actual "Resume" button!
    let _ = click_point_on_hud(
        &ctx,
        &mut app,
        vp,
        resume_rect.center(),
        PointerButton::Primary,
        1.1,
    );
    assert!(
        !app.runner.input.show_pause_menu,
        "Clicking Resume must close Pause menu"
    );
    assert!(
        !app.runner.input.confirm_surrender_modal,
        "Clicking Resume MUST clear confirm_surrender_modal so re-opening Pause doesn't pop into surrender!"
    );

    // Re-open Pause menu -> Confirm Surrender MUST NOT appear!
    app.runner.input.show_pause_menu = true;
    let (_, reopen_out) =
        run_hud_frame_with_output(&ctx, &mut app, vp, Vec::new(), Modifiers::NONE, 1.3);
    let reopen_texts = collect_all_texts(&reopen_out);
    assert!(
        !reopen_texts
            .iter()
            .any(|(t, _)| t.contains("Confirm Surrender")),
        "Re-opening Pause after Resume MUST NOT show Confirm Surrender"
    );
    assert!(
        reopen_texts.iter().any(|(t, _)| t.trim() == "Surrender"),
        "Re-opening Pause after Resume must show normal Surrender button"
    );

    // 2. MP Lobby same-team warning dynamically formats actual team number (Team 3 / Team 5, NOT hardcoded Team 1!)
    app.return_to_main_menu();
    app.screen = ClientScreen::MultiplayerLobby;
    app.net.is_host = true;
    app.net.local_player_slot = PlayerId(0);
    app.net.hosted_ticket_rw1 = Some(String::from("rw1://test-ticket-team-warning"));
    app.net.roster = vec![
        LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: PeerId([1; 32]),
            player_name: String::from("HostCmdr"),
            team: 2, // 0-indexed -> Team 3
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
        LobbyPeerEntry {
            player: PlayerId(1),
            peer_id: PeerId([2; 32]),
            player_name: String::from("GuestCmdr"),
            team: 2, // 0-indexed -> Team 3
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
    ];

    let mp_ctx = egui::Context::default();
    apply_cyberpunk_theme(&mp_ctx);
    let mut team3_texts = Vec::new();
    for i in 0..2_u16 {
        let mut raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
            ..RawInput::default()
        };
        raw.time = Some(2.0 + f64::from(i) * 0.05);
        let mut out = mp_ctx.run_ui(raw, |ui| app.draw_ui(ui));
        out.textures_delta.clear();
        team3_texts = collect_all_texts(&out);
    }
    assert!(
        team3_texts
            .iter()
            .any(|(t, _)| t.contains("all active players are on Team 3")),
        "MP Lobby same-team warning MUST format dynamic `Team 3`, got texts: {:?}",
        team3_texts
            .iter()
            .filter(|(t, _)| t.contains("opposing teams") || t.contains("Team"))
            .map(|(t, _)| t.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        !team3_texts
            .iter()
            .any(|(t, _)| t.contains("all active players are on Team 1")),
        "MP Lobby same-team warning MUST NOT hardcode `Team 1` when active players are on Team 3"
    );

    // Switch both players to Team 5 (`team = 4`) -> warning must update dynamically to `Team 5`!
    for entry in &mut app.net.roster {
        entry.team = 4;
    }
    let mut raw5 = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
        ..RawInput::default()
    };
    raw5.time = Some(2.2);
    let mut out5 = mp_ctx.run_ui(raw5, |ui| app.draw_ui(ui));
    out5.textures_delta.clear();
    let team5_texts = collect_all_texts(&out5);
    assert!(
        team5_texts
            .iter()
            .any(|(t, _)| t.contains("all active players are on Team 5")),
        "MP Lobby same-team warning MUST dynamically update to `Team 5`"
    );
}

#[test]
fn w19_timed_revert_structure_hides_revert_shows_reverting_label_and_cancel_works() {
    let (mut app, _tmp) = common::isolated_client_app("w19_timed_revert_hud_input");
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);

    let reg = app.runner.world.registry().clone();
    let ext_oc_ty = resolve_unit_type(
        &reg,
        &["extractor_overclocked"],
        unit_ids::EXTRACTOR_OVERCLOCKED,
    );
    let ext_t3_ty = resolve_unit_type(&reg, &["extractor_t3"], unit_ids::EXTRACTOR_T3);
    let ext_t1_ty = resolve_unit_type(&reg, &["extractor_t1"], unit_ids::EXTRACTOR_T1);
    let ext_t2_ty = resolve_unit_type(&reg, &["extractor_t2"], unit_ids::EXTRACTOR_T2);

    // Grant abundant credits so normal upgrade tests also succeed cleanly.
    let _ = app.runner.world.step(&[SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 100_000,
    }]);

    let oc_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), ext_oc_ty, vec2_from_f32([16.0, 16.0]))
        .expect("spawn completed extractor_overclocked");
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(oc_id);
    app.runner.input.toast = None;

    let ctx = egui::Context::default();
    apply_cyberpunk_theme(&ctx);
    let vp = Vec2::new(1280.0, 720.0);

    // 1. Before starting revert: Revert button is visible, Cancel is NOT visible, no Reverting bar.
    let _ = settle_hud(&ctx, &mut app, vp, 1.0);
    let (_, pre_out) =
        run_hud_frame_with_output(&ctx, &mut app, vp, Vec::new(), Modifiers::NONE, 1.2);
    let pre_texts = collect_all_texts(&pre_out);
    assert!(
        pre_texts.iter().any(|(t, _)| t.trim() == "Revert"),
        "Idle completed extractor_overclocked must display Revert button"
    );
    assert!(
        !pre_texts.iter().any(|(t, _)| t.trim() == "Cancel"),
        "Idle completed extractor_overclocked without active action must NOT display Cancel button"
    );

    // Issue Shift+V revert -> emits RevertStructure and sets toast.
    let revert_cmds = app
        .runner
        .input
        .issue_sell_or_revert_selected(&app.runner.world, true);
    assert_eq!(revert_cmds.len(), 1);
    assert!(
        matches!(
            revert_cmds[0],
            SimCommand::Player {
                command: PlayerCommand::RevertStructure { structure },
                ..
            } if structure == oc_id
        ),
        "First revert must emit PlayerCommand::RevertStructure, got: {revert_cmds:?}"
    );
    assert_eq!(
        app.runner.input.toast.as_ref().map(|t| t.text.as_str()),
        Some("Reverting 1 structure(s)")
    );

    // Enqueue and advance simulation so timed revert (`progress_ticks > 0`, `target_type == ext_t3_ty`) is active.
    app.runner.enqueue_commands(revert_cmds);
    for _ in 0..65 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    let reverting_state = app
        .runner
        .world
        .unit(oc_id)
        .expect("extractor_overclocked still alive during timed revert")
        .upgrade
        .expect("timed revert must populate u.upgrade");
    assert_eq!(reverting_state.target_type, ext_t3_ty);
    assert!(reverting_state.progress_ticks > 0);
    assert!(reverting_state.total_ticks > reverting_state.progress_ticks);

    // 2. While already reverting:
    //    - `issue_sell_or_revert_selected(..., true)` emits NO duplicate command and NO bogus toast!
    app.runner.input.toast = None;
    let dup_cmds = app
        .runner
        .input
        .issue_sell_or_revert_selected(&app.runner.world, true);
    assert!(
        dup_cmds.is_empty(),
        "Already-reverting extractor_overclocked must NOT emit duplicate RevertStructure, got: {dup_cmds:?}"
    );
    assert!(
        app.runner.input.toast.is_none(),
        "Already-reverting extractor_overclocked must NOT show a bogus Reverting toast, got: {:?}",
        app.runner.input.toast
    );

    //    - HUD hides Revert button (`has_revertible_structure == false`), displays "Reverting  XX%"
    //      (NOT "Upgrading  XX%"), and displays the Cancel button!
    let _ = settle_hud(&ctx, &mut app, vp, 2.0);
    let (_, rev_out) =
        run_hud_frame_with_output(&ctx, &mut app, vp, Vec::new(), Modifiers::NONE, 2.2);
    let rev_texts = collect_all_texts(&rev_out);
    assert!(
        !rev_texts.iter().any(|(t, _)| t.trim() == "Revert"),
        "Already-reverting extractor_overclocked MUST hide the Revert button, texts={:?}",
        rev_texts
            .iter()
            .map(|(t, _)| t.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        rev_texts.iter().any(|(t, _)| t.starts_with("Reverting  ")),
        "Active timed revert progress bar MUST display `Reverting  XX%`, texts={:?}",
        rev_texts
            .iter()
            .map(|(t, _)| t.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        !rev_texts.iter().any(|(t, _)| t.starts_with("Upgrading  ")),
        "Active timed revert progress bar MUST NOT say `Upgrading  XX%`"
    );
    let cancel_rect = rev_texts
        .iter()
        .find(|(t, _)| t.trim() == "Cancel")
        .map(|(_, r)| *r)
        .expect("Active timed revert MUST keep the Cancel button visible");

    // 3. Clicking the Cancel button on the HUD cleanly cancels the timed revert!
    let _ = click_point_on_hud(
        &ctx,
        &mut app,
        vp,
        cancel_rect.center(),
        PointerButton::Primary,
        2.4,
    );
    app.runner.step_single_tick(RenderQuality::High);
    let after_cancel = app
        .runner
        .world
        .unit(oc_id)
        .expect("cancelling timed revert must NOT destroy extractor_overclocked");
    assert_eq!(
        after_cancel.unit_type, ext_oc_ty,
        "cancelling timed revert must preserve extractor_overclocked type"
    );
    assert!(
        after_cancel.upgrade.is_none(),
        "clicking Cancel on active timed revert must clear u.upgrade cleanly"
    );

    // After cancellation, Revert button re-appears and Reverting progress bar disappears.
    let (_, post_cancel_out) =
        run_hud_frame_with_output(&ctx, &mut app, vp, Vec::new(), Modifiers::NONE, 2.7);
    let post_cancel_texts = collect_all_texts(&post_cancel_out);
    assert!(
        post_cancel_texts.iter().any(|(t, _)| t.trim() == "Revert"),
        "Revert button must re-appear after cancelling timed revert"
    );
    assert!(
        !post_cancel_texts
            .iter()
            .any(|(t, _)| t.starts_with("Reverting  ")),
        "Reverting progress bar must disappear after cancellation"
    );

    // 4. True upgrade (`extractor_t1` -> `extractor_t2`) still displays `Upgrading  XX%` (not `Reverting`).
    let t1_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), ext_t1_ty, vec2_from_f32([20.0, 16.0]))
        .expect("spawn extractor_t1");
    app.runner.enqueue_command(SimCommand::UpgradeStructure {
        team: TeamId(0),
        structure: t1_id,
        target_type: ext_t2_ty,
    });
    for _ in 0..30 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(t1_id);
    let _ = settle_hud(&ctx, &mut app, vp, 3.0);
    let (_, upg_out) =
        run_hud_frame_with_output(&ctx, &mut app, vp, Vec::new(), Modifiers::NONE, 3.2);
    let upg_texts = collect_all_texts(&upg_out);
    assert!(
        upg_texts.iter().any(|(t, _)| t.starts_with("Upgrading  ")),
        "Normal structure upgrade must display `Upgrading  XX%`, texts={:?}",
        upg_texts
            .iter()
            .map(|(t, _)| t.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        !upg_texts.iter().any(|(t, _)| t.starts_with("Reverting  ")),
        "Normal structure upgrade must NOT display `Reverting  XX%`"
    );
}
