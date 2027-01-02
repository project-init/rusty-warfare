//! Verification suite for the desktop PC in-game HUD layout (with cyberpunk colors).
//!
//! Verifies:
//! - Wide-open unobstructed battlefield area (`>= 88%` with nothing selected; `>= 75%` with selection)
//! - Exact corner placement (top-left minimap + micro-controls, top-right credits/income pill,
//!   context-sensitive bottom-left selection card, context-sensitive bottom-right build & action grid)
//! - Zero HUD panel overlaps across normal, selection, Sandbox, and Replay modes
//! - Interactive HUD actions (minimap pan/ping, pause/speed/F1/F3/Micro/Menu, factory 1x/5x/10x &
//!   RMB cancel, builder placement mode)
//! - Crisp `1280x720` verification PNG (`hud_01_rw_layout_in_game.png`)

#![allow(clippy::cast_precision_loss)]

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::common;

use egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
use rw_client::hud::{HudFrameAction, HudLayoutMetrics, draw_in_game_hud_with_metrics};
use rw_client::{
    CommandMode, GameModeKind, MapCatalog, MatchRunner, ModBridge, SfxCue, SmartPathBridge,
    SynthAudioEngine, TacticalToast, TimedGhostRoute, apply_cyberpunk_theme,
    render_client_frame_to_png, resolve_unit_type, vec2_from_f32,
};
use rw_render::{
    ExplosionKind, RenderBeam, RenderExplosion, RenderGhostRoute, RenderQuality, RenderThreatZone,
};
use rw_sim::{SimCommand, default_cyberpunk_registry, unit_ids};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, MatchConfig, OrderId, PERF_BUDGETS, PlayerCommand, Rgba8, TeamId,
    WeaponVisualStyle,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

fn build_test_match(
    mode: GameModeKind,
) -> (MatchRunner, SmartPathBridge, ModBridge, SynthAudioEngine) {
    let map = rw_client::adapters::build_tactical_arena(
        "hud_layout_arena",
        "HUD Layout Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let reg = Arc::new(default_cyberpunk_registry());
    let mut cfg = MatchConfig::default_skirmish(707, "hud_layout_arena");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let runner = MatchRunner::start_match(&map, reg, cfg, mode, RenderQuality::High, true, false);
    let path_bridge = SmartPathBridge::new(true, false);
    let mod_bridge = ModBridge::load_from_dir(workspace_root().join("mods"));
    let audio = SynthAudioEngine::default();
    (runner, path_bridge, mod_bridge, audio)
}

#[allow(clippy::too_many_arguments)]
fn run_hud_pass(
    ctx: &egui::Context,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    mods: &ModBridge,
    audio: &mut SynthAudioEngine,
    mut events: Vec<Event>,
    modifiers: Modifiers,
    time: f64,
) -> (HudFrameAction, HudLayoutMetrics) {
    apply_cyberpunk_theme(ctx);
    events.insert(0, Event::ModifiersChanged(modifiers));
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))),
        time: Some(time),
        events,
        ..Default::default()
    };
    let mut out_action = HudFrameAction::default();
    let mut out_metrics = HudLayoutMetrics::default();
    let mut out = ctx.run_ui(raw, |ui| {
        let (act, met) = draw_in_game_hud_with_metrics(
            ui,
            runner,
            path_bridge,
            mods,
            audio,
            false,
            RenderQuality::High,
        );
        out_action = act;
        out_metrics = met;
    });
    out.textures_delta.clear();
    (out_action, out_metrics)
}

fn settle_hud(
    ctx: &egui::Context,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    mods: &ModBridge,
    audio: &mut SynthAudioEngine,
    start_time: f64,
) -> HudLayoutMetrics {
    let mut metrics = HudLayoutMetrics::default();
    for pass in 0..3 {
        let (_, m) = run_hud_pass(
            ctx,
            runner,
            path_bridge,
            mods,
            audio,
            Vec::new(),
            Modifiers::NONE,
            start_time + f64::from(pass) * 0.1,
        );
        metrics = m;
    }
    metrics
}

#[allow(clippy::too_many_arguments)]
fn click_at(
    ctx: &egui::Context,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    mods: &ModBridge,
    audio: &mut SynthAudioEngine,
    pos: Pos2,
    button: PointerButton,
    modifiers: Modifiers,
    base_time: f64,
) -> (HudFrameAction, HudLayoutMetrics) {
    let _ = run_hud_pass(
        ctx,
        runner,
        path_bridge,
        mods,
        audio,
        vec![
            Event::PointerMoved(pos),
            Event::PointerButton {
                pos,
                button,
                pressed: true,
                modifiers,
            },
        ],
        modifiers,
        base_time,
    );
    run_hud_pass(
        ctx,
        runner,
        path_bridge,
        mods,
        audio,
        vec![
            Event::PointerMoved(pos),
            Event::PointerButton {
                pos,
                button,
                pressed: false,
                modifiers,
            },
        ],
        modifiers,
        base_time + 0.05,
    )
}

fn assert_no_panel_overlaps(rects: &[Rect]) {
    for (i, a) in rects.iter().enumerate() {
        for (j, b) in rects.iter().enumerate().skip(i + 1) {
            let inter = a.intersect(*b);
            let overlap_area = if inter.is_positive() {
                inter.width() * inter.height()
            } else {
                0.0
            };
            assert!(
                overlap_area <= 1.0,
                "HUD panels {i} ({a:?}) and {j} ({b:?}) overlap by {overlap_area:.1} px^2"
            );
        }
    }
}

#[test]
fn empty_selection_keeps_over_88_percent_battlefield_open_with_exact_rw_corners() {
    let (mut runner, mut path_bridge, mods, mut audio) = build_test_match(GameModeKind::Skirmish);
    runner.input.selected.clear();
    runner.input.toast = None;
    runner.input.show_profiler_overlay = false;
    runner.input.show_keybinds_overlay = false;

    let ctx = egui::Context::default();
    let metrics = settle_hud(&ctx, &mut runner, &mut path_bridge, &mods, &mut audio, 1.0);

    // Context-sensitive bottom panels must stay completely hidden when nothing is selected!
    assert!(
        metrics.selection_rect.is_none(),
        "selection card must be hidden when nothing is selected"
    );
    assert!(
        metrics.build_action_rect.is_none(),
        "build & action grid must be hidden when nothing is selected"
    );

    // Verify Top-Left minimap is compact & square
    let mm = metrics.minimap_rect.expect("minimap must render");
    assert!(
        mm.min.x <= 16.0 && mm.min.y <= 16.0,
        "minimap top-left: {mm:?}"
    );
    assert!(
        (mm.width() - mm.height()).abs() <= 4.0,
        "minimap should be square: {mm:?}"
    );
    assert!(
        mm.max.x < 210.0 && mm.max.y < 210.0,
        "minimap compact: {mm:?}"
    );

    // Verify micro-controls tucked right alongside the minimap
    let micro = metrics
        .micro_controls_rect
        .expect("micro controls must render");
    assert!(
        micro.min.x >= mm.max.x - 1.0,
        "micro controls right of minimap: mm={mm:?} micro={micro:?}"
    );
    assert!(
        micro.max.y <= 56.0,
        "micro controls tight at top: {micro:?}"
    );

    // Verify Top-Right credits + compact status pill
    let res = metrics.resources_rect.expect("resources must render");
    assert!(res.min.x > 860.0, "resources top-right: {res:?}");
    assert!(res.max.y < 96.0, "resources compact height: {res:?}");

    // Wide-open unobstructed viewport >= 88%
    let open_frac = metrics.unobstructed_viewport_fraction();
    assert!(
        open_frac >= 0.88,
        "expected >= 88% unobstructed viewport with nothing selected, got {:.1}%",
        open_frac * 100.0
    );
    assert_no_panel_overlaps(&metrics.active_rects());
}

#[test]
fn selection_and_build_grid_stay_compact_over_75_percent_open_without_overlap() {
    let (mut runner, mut path_bridge, mods, mut audio) = build_test_match(GameModeKind::Skirmish);

    let fac = runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::LAND_FACTORY,
            vec2_from_f32([28.0, 30.0]),
        )
        .expect("spawn land factory");
    let t1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([30.0, 30.0]))
        .expect("spawn tank 1");
    let t2 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([32.0, 30.0]))
        .expect("spawn heavy tank");
    let b1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([34.0, 30.0]))
        .expect("spawn builder");

    // Queue 5x tanks so queue badges & progress bar are active
    let _ = runner.world.step(&[SimCommand::Player {
        player: runner.input.local_player,
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: unit_ids::TANK,
            count: 5,
        },
    }]);
    for _ in 0..20 {
        runner.step_single_tick(RenderQuality::High);
    }

    runner.input.selected.clear();
    runner.input.selected.insert(fac);
    runner.input.selected.insert(t1);
    runner.input.selected.insert(t2);
    runner.input.selected.insert(b1);

    let ctx = egui::Context::default();
    let metrics = settle_hud(&ctx, &mut runner, &mut path_bridge, &mods, &mut audio, 1.0);

    let res = metrics.resources_rect.expect("top-right credits header");
    let sel = metrics
        .selection_rect
        .expect("bottom-left selection & groups strip must appear when units are selected");
    let sidebar = metrics
        .build_action_rect
        .expect("right-hand unit & build sidebar must appear when units are selected");

    // Verify desktop PC HUD positions:
    // - Bottom-left compact selection/groups strip
    // - Right-hand unit/build/orders sidebar docked directly beneath top-right credits
    assert!(
        sel.min.x <= 16.0 && sel.max.y >= 700.0,
        "selection/groups strip bottom-left: {sel:?}"
    );
    assert!(
        sidebar.max.x >= 1264.0 && sidebar.min.y >= res.max.y,
        "RW right sidebar docked below top-right credits: res={res:?} sidebar={sidebar:?}"
    );
    assert!(
        (sidebar.width() - res.width()).abs() <= 4.0,
        "RW right sidebar width ({:.1}) should align seamlessly with top-right credits bar ({:.1})",
        sidebar.width(),
        res.width()
    );
    assert!(
        sel.max.x + 120.0 < sidebar.min.x,
        "wide open bottom-center gap between selection ({sel:?}) and right sidebar ({sidebar:?})"
    );

    let open_frac = metrics.unobstructed_viewport_fraction();
    assert!(
        open_frac >= 0.75,
        "expected >= 75% unobstructed viewport even with selection + build grid open, got {:.1}%",
        open_frac * 100.0
    );
    assert_no_panel_overlaps(&metrics.active_rects());
}

#[test]
#[allow(clippy::too_many_lines)]
fn interactive_minimap_controls_and_factory_batch_queueing_work() {
    let (mut runner, mut path_bridge, mods, mut audio) = build_test_match(GameModeKind::Skirmish);
    let mut factory = runner.world.unit_profile(unit_ids::LAND_FACTORY).clone();
    factory.can_produce = vec![unit_ids::TANK];
    runner
        .world
        .set_unit_profile(unit_ids::LAND_FACTORY, factory);
    let _ = runner.world.step(&[SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 20_000,
    }]);
    let fac = runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::LAND_FACTORY,
            vec2_from_f32([28.0, 28.0]),
        )
        .expect("spawn factory");
    runner.input.selected.clear();
    runner.input.selected.insert(fac);
    runner.input.camera.center = [12.0, 12.0];

    let ctx = egui::Context::default();
    let metrics = settle_hud(&ctx, &mut runner, &mut path_bridge, &mods, &mut audio, 1.0);
    let mm = metrics.minimap_rect.expect("minimap rect");
    let first_tile = metrics
        .first_grid_tile_rect
        .expect("first production tile rect in RW right sidebar");

    // 1. Click near bottom-right of minimap -> camera pans toward high world coordinates!
    let click_mm = Pos2::new(mm.min.x + mm.width() * 0.8, mm.min.y + mm.height() * 0.8);
    let _ = click_at(
        &ctx,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        click_mm,
        PointerButton::Primary,
        Modifiers::NONE,
        2.0,
    );
    assert!(
        runner.input.camera.center[0] > 35.0 && runner.input.camera.center[1] > 35.0,
        "minimap click must pan camera, got {:?}",
        runner.input.camera.center
    );

    // 2a. Right-click minimap -> issues contextual Move / Factory Rally order directly (#250 #6)!
    let pending_before = runner.pending_commands.len();
    let _ = click_at(
        &ctx,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        mm.center(),
        PointerButton::Secondary,
        Modifiers::NONE,
        2.2,
    );
    assert!(
        runner.pending_commands.len() > pending_before,
        "minimap RMB must emit a contextual move/rally command"
    );

    // 2b. Alt+Left-Click minimap -> drops a synced TeamPing (#250 #6)!
    let pings_before = runner.input.pings.len();
    let _ = click_at(
        &ctx,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        mm.center(),
        PointerButton::Primary,
        Modifiers::ALT,
        2.3,
    );
    assert_eq!(runner.input.pings.len(), pings_before + 1);
    assert!(
        runner.pending_commands.iter().any(|c| matches!(
            c,
            rw_sim::SimCommand::TeamPing { .. }
                | rw_sim::SimCommand::Player {
                    command: rw_types::PlayerCommand::TeamPing { .. },
                    ..
                }
        )),
        "Alt+LMB on minimap must emit synced TeamPing"
    );

    // 3. Shift+Click first production tile in RW right sidebar -> queues 5x units!
    let first_tile_pos = first_tile.center();
    let _ = click_at(
        &ctx,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        first_tile_pos,
        PointerButton::Primary,
        Modifiers::SHIFT,
        2.5,
    );
    runner.step_single_tick(RenderQuality::High);
    let q_len_after_shift = runner.world.unit(fac).expect("fac").production_queue.len();
    assert_eq!(
        q_len_after_shift, 5,
        "Shift+Click on factory grid tile must queue 5x units"
    );

    // 4. Ctrl+Click same production tile -> queues 10x more units!
    let _ = click_at(
        &ctx,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        first_tile_pos,
        PointerButton::Primary,
        Modifiers::CTRL,
        2.8,
    );
    runner.step_single_tick(RenderQuality::High);
    let q_len_after_ctrl = runner.world.unit(fac).expect("fac").production_queue.len();
    assert_eq!(
        q_len_after_ctrl, 15,
        "Ctrl+Click on factory grid tile must queue 10x units"
    );

    // 5. Right-click same tile -> cancels 1 queued unit!
    let _ = click_at(
        &ctx,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        first_tile_pos,
        PointerButton::Secondary,
        Modifiers::NONE,
        3.1,
    );
    runner.step_single_tick(RenderQuality::High);
    let q_len_after_cancel = runner.world.unit(fac).expect("fac").production_queue.len();
    assert_eq!(
        q_len_after_cancel, 14,
        "RMB on factory grid tile must cancel 1 queued unit"
    );

    // 6. Select a Builder and click first build tile -> enters BuildPlacement mode!
    let builder = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([26.0, 26.0]))
        .expect("spawn builder");
    runner.input.selected.clear();
    runner.input.selected.insert(builder);
    let metrics_b = settle_hud(&ctx, &mut runner, &mut path_bridge, &mods, &mut audio, 4.0);
    let first_tile_b = metrics_b
        .first_grid_tile_rect
        .expect("first builder tile rect in RW right sidebar");
    let _ = click_at(
        &ctx,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        first_tile_b.center(),
        PointerButton::Primary,
        Modifiers::NONE,
        4.5,
    );
    assert!(
        matches!(runner.input.mode, CommandMode::BuildPlacement(_)),
        "clicking builder tile must activate BuildPlacement mode, got {:?}",
        runner.input.mode
    );
}

#[test]
fn sandbox_and_replay_modes_layout_cleanly_without_collisions() {
    // Sandbox mode with selection active: bottom-right grid shifts left of sandbox panel
    let (mut sb_runner, mut sb_path_bridge, mods, mut audio) =
        build_test_match(GameModeKind::Sandbox);
    let builder = sb_runner
        .world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([24.0, 24.0]))
        .expect("spawn builder");
    sb_runner.input.selected.clear();
    sb_runner.input.selected.insert(builder);

    let ctx_sb = egui::Context::default();
    let m_sb = settle_hud(
        &ctx_sb,
        &mut sb_runner,
        &mut sb_path_bridge,
        &mods,
        &mut audio,
        1.0,
    );
    assert!(m_sb.sandbox_rect.is_some());
    assert!(m_sb.build_action_rect.is_some());
    assert_no_panel_overlaps(&m_sb.active_rects());

    // Replay mode: top-center replay bar sits cleanly between micro-controls and top-right credits
    let (mut rp_runner, mut rp_path_bridge, mods2, mut audio2) =
        build_test_match(GameModeKind::Replay);
    rp_runner.input.selected.clear();
    let ctx_rp = egui::Context::default();
    let m_rp = settle_hud(
        &ctx_rp,
        &mut rp_runner,
        &mut rp_path_bridge,
        &mods2,
        &mut audio2,
        1.0,
    );
    assert!(m_rp.replay_rect.is_some());
    assert_no_panel_overlaps(&m_rp.active_rects());
}

#[test]
fn interactive_subgroup_chips_group_pips_pause_menu_and_victory_screen() {
    let (mut runner, mut path_bridge, mods, mut audio) = build_test_match(GameModeKind::Skirmish);
    let fac = runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::LAND_FACTORY,
            vec2_from_f32([26.0, 28.0]),
        )
        .expect("spawn fac");
    let bld = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([28.0, 28.0]))
        .expect("spawn builder");
    let tank = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([30.0, 28.0]))
        .expect("spawn tank");

    runner.input.selected.clear();
    runner.input.selected.insert(fac);
    runner.input.selected.insert(bld);
    runner.input.selected.insert(tank);
    runner.input.assign_control_group(1);

    let ctx = egui::Context::default();
    let metrics = settle_hud(&ctx, &mut runner, &mut path_bridge, &mods, &mut audio, 1.0);
    assert!(metrics.selection_rect.is_some());
    assert!(metrics.build_action_rect.is_some());
    assert!(
        metrics.unobstructed_viewport_fraction() >= 0.75,
        "selection card with group pips & subgroup chips must stay compact (>= 75% open), got {:.1}%",
        metrics.unobstructed_viewport_fraction() * 100.0
    );
    assert_no_panel_overlaps(&metrics.active_rects());

    // Tab switches active_subgroup_type cleanly and re-renders bottom-right grid without overlap
    let _ = runner.input.cycle_selection_subgroup(&runner.world);
    let m2 = settle_hud(&ctx, &mut runner, &mut path_bridge, &mods, &mut audio, 2.0);
    assert_no_panel_overlaps(&m2.active_rects());

    // Open Esc Pause Menu & render cleanly
    runner.input.show_pause_menu = true;
    let _ = run_hud_pass(
        &ctx,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        Vec::new(),
        Modifiers::NONE,
        3.0,
    );
    runner.input.show_pause_menu = false;

    // Trigger Victory Outcome Screen & render cleanly
    runner.force_match_outcome(rw_client::match_runner::MatchOutcome::Victory {
        winner_team: TeamId(0),
    });
    let _ = run_hud_pass(
        &ctx,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        Vec::new(),
        Modifiers::NONE,
        4.0,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn render_hud_01_rw_layout_in_game_png() {
    let root = workspace_root();
    let out_dir = std::env::var("RW_HUD_SCREENSHOT_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .map_or_else(std::env::temp_dir, PathBuf::from);
    let _ = fs::create_dir_all(&out_dir);

    let maps = MapCatalog::load_from_dir(root.join("maps"));
    let mods = ModBridge::load_from_dir(root.join("mods"));
    let reg = mods.active_registry();

    let (mut app, _tmp_data) = common::isolated_client_app("hud_layout_screenshot");
    app.maps = maps;
    app.mods = mods;

    // Pick a grassland river + bridges map
    let map_idx = app
        .maps
        .entries
        .iter()
        .position(|m| m.id == "twin_bridges" || m.id == "two_sides_remake")
        .unwrap_or(0);
    app.skirmish.selected_map_idx = map_idx;
    app.skirmish.fog_mode = rw_client::FogMode::None;
    app.launch_skirmish(false);

    let cx = f32::from(app.runner.world.map().width) * 0.5;
    let cy = f32::from(app.runner.world.map().height) * 0.5;
    app.runner.input.camera.center = [cx, cy];
    app.runner.input.camera.zoom = 17.5;
    app.runner.input.show_profiler_overlay = false;
    app.runner.input.show_keybinds_overlay = false;

    let land_fac = resolve_unit_type(
        &reg,
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    let tank = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let heavy_tank = resolve_unit_type(&reg, &["heavy_tank"], unit_ids::HEAVY_TANK);
    let arty = resolve_unit_type(&reg, &["artillery"], unit_ids::ARTILLERY);
    let gunship = resolve_unit_type(&reg, &["gunship", "heavy_interceptor"], unit_ids::GUNSHIP);
    let spider = resolve_unit_type(
        &reg,
        &["experimental_spider", "basic_mech"],
        unit_ids::AMPHIBIOUS_MECH,
    );
    let builder = resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER);

    // Spawn Team 0 (player) forward base & cyberpunk combat squad
    let fac_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), land_fac, vec2_from_f32([cx - 11.0, cy + 1.5]))
        .expect("spawn player factory");
    let t0_a = app
        .runner
        .world
        .spawn_unit(TeamId(0), heavy_tank, vec2_from_f32([cx - 6.0, cy - 2.0]))
        .expect("spawn heavy tank");
    let t0_b = app
        .runner
        .world
        .spawn_unit(TeamId(0), tank, vec2_from_f32([cx - 5.2, cy + 0.5]))
        .expect("spawn tank");
    let t0_c = app
        .runner
        .world
        .spawn_unit(TeamId(0), arty, vec2_from_f32([cx - 7.8, cy + 3.0]))
        .expect("spawn artillery");
    let t0_d = app
        .runner
        .world
        .spawn_unit(TeamId(0), builder, vec2_from_f32([cx - 9.2, cy - 2.6]))
        .expect("spawn builder");
    let _ = app
        .runner
        .world
        .spawn_unit(TeamId(0), gunship, vec2_from_f32([cx - 3.0, cy - 5.2]));

    // Spawn Team 1 (enemy) force across the battlefield
    let _ = app
        .runner
        .world
        .spawn_unit(TeamId(1), heavy_tank, vec2_from_f32([cx + 7.2, cy - 1.5]));
    let _ = app
        .runner
        .world
        .spawn_unit(TeamId(1), spider, vec2_from_f32([cx + 9.0, cy + 1.8]));
    let _ = app
        .runner
        .world
        .spawn_unit(TeamId(1), tank, vec2_from_f32([cx + 5.8, cy + 3.2]));
    let _ = app
        .runner
        .world
        .spawn_unit(TeamId(1), gunship, vec2_from_f32([cx + 4.5, cy - 4.0]));

    // Grant realistic mid-game credits & queue 3 tanks at the selected factory so x3 & progress show
    let _ = app.runner.world.step(&[
        SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 2_500,
        },
        SimCommand::Player {
            player: app.runner.input.local_player,
            command: PlayerCommand::QueueProduction {
                factory: fac_id,
                unit_type: tank,
                count: 3,
            },
        },
    ]);
    for _ in 0..25 {
        app.runner.step_single_tick(RenderQuality::High);
    }

    // Select factory + squad so both bottom-left selection card and bottom-right build/action grid show!
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(fac_id);
    app.runner.input.selected.insert(t0_a);
    app.runner.input.selected.insert(t0_b);
    app.runner.input.selected.insert(t0_c);
    app.runner.input.selected.insert(t0_d);

    // Add live cyberpunk attack VFX + subtle smart flank preview across the classic RW map
    app.runner.input.active_ghost_routes.push(TimedGhostRoute {
        order_id: OrderId(1),
        route: RenderGhostRoute {
            waypoints: vec![
                [cx - 3.0, cy - 5.2],
                [cx + 1.0, cy - 7.8],
                [cx + 8.5, cy - 4.8],
            ],
            is_flank: true,
            confidence: 0.92,
            color: CYBERPUNK_HUD.accent_cyan,
            threat_rings: vec![RenderThreatZone {
                center: [cx + 4.5, cy - 4.0],
                radius: 3.8,
                severity: 0.85,
                is_anti_air: true,
                color: CYBERPUNK_HUD.accent_magenta,
            }],
        },
        ttl_secs: 6.0,
    });
    app.runner.input.toast = Some(TacticalToast {
        text: String::from("SMART FLANK: avoiding AA zone (conf 0.92)"),
        is_smart_flank: true,
        ttl_secs: 5.0,
    });
    app.runner.refresh_snapshot_now(RenderQuality::High);
    app.runner.curr_snapshot.beams.push(RenderBeam {
        start: [cx - 6.0, cy - 2.0],
        end: [cx + 7.2, cy - 1.5],
        width: 0.26,
        style: WeaponVisualStyle::RailgunSlug,
        neon_glow: CYBERPUNK_HUD.accent_cyan,
        core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
        intensity: 1.0,
        is_laser_defense: false,
    });
    app.runner.curr_snapshot.beams.push(RenderBeam {
        start: [cx + 9.0, cy + 1.8],
        end: [cx - 5.2, cy + 0.5],
        width: 0.22,
        style: WeaponVisualStyle::IonArc,
        neon_glow: CYBERPUNK_HUD.accent_magenta,
        core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
        intensity: 0.95,
        is_laser_defense: false,
    });
    app.runner.curr_snapshot.explosions.push(RenderExplosion {
        pos: [cx + 7.2, cy - 1.5],
        radius: 2.2,
        progress: 0.35,
        kind: ExplosionKind::Standard,
        primary_color: CYBERPUNK_HUD.accent_amber,
        core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
    });
    app.audio.trigger(SfxCue::BuildConfirm);
    app.runner.refresh_snapshot_now(RenderQuality::High);

    let png_path = out_dir.join("hud_01_rw_layout_in_game.png");
    let stats = render_client_frame_to_png(&mut app, 1280, 720, &png_path)
        .expect("render hud_01_rw_layout_in_game.png");
    assert!(stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);

    // Verify valid 1280x720 RGBA PNG with rich contrast
    let file = File::open(&png_path).expect("open rendered HUD PNG");
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info().expect("read PNG header");
    let mut buf = vec![0_u8; reader.output_buffer_size().expect("PNG buffer size")];
    let info = reader.next_frame(&mut buf).expect("decode PNG frame");
    assert_eq!(info.width, 1280);
    assert_eq!(info.height, 720);

    let pixels = &buf[..info.buffer_size()];
    let mut sum_luma = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let count = f64::from(1280 * 720);
    for px in pixels.as_chunks::<4>().0 {
        let luma =
            0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
        sum_luma += luma;
        sum_sq += luma * luma;
    }
    let mean = sum_luma / count;
    let stddev = (sum_sq / count - mean * mean).max(0.0).sqrt();
    assert!(
        stddev > 14.0,
        "HUD screenshot contrast too low: {stddev:.2}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w12_f1_f3_foreground_z_order_pause_to_keybinds_and_esc_f1_ignored_under_outcome_modal() {
    let (mut runner, mut path_bridge, mods, mut audio) = build_test_match(GameModeKind::Skirmish);
    let ctx = egui::Context::default();

    // 1. Open F1 Keybinds & F3 Profiler -> both windows MUST render on Order::Foreground
    //    (above Order::Middle Pause backdrop and above corner HUD panels!).
    runner.input.show_profiler_overlay = true;
    runner.input.show_keybinds_overlay = true;
    let _ = settle_hud(&ctx, &mut runner, &mut path_bridge, &mods, &mut audio, 1.0);

    let foreground_layers: Vec<egui::LayerId> = ctx.memory(|mem| {
        mem.areas()
            .visible_layer_ids()
            .into_iter()
            .filter(|lid| lid.order == egui::Order::Foreground)
            .collect()
    });
    let middle_layers: Vec<egui::LayerId> = ctx.memory(|mem| {
        mem.areas()
            .visible_layer_ids()
            .into_iter()
            .filter(|lid| lid.order == egui::Order::Middle)
            .collect()
    });
    let f1_id = egui::Id::unique(Some("Controls & Keybinds (F1)"));
    let f3_id = egui::Id::unique(Some("Performance & Mod Profiler (F3)"));
    assert!(
        foreground_layers.iter().any(|l| l.id == f1_id),
        "F1 Keybinds window must render at Order::Foreground; foreground layers={foreground_layers:?}"
    );
    assert!(
        middle_layers.iter().any(|l| l.id == f3_id),
        "F3 Profiler window must render at Order::Middle (below blocking modal scrim); middle layers={middle_layers:?}"
    );

    // 2. Open Pause Menu -> click "04 // KEYBINDS [F1]" -> MUST close show_pause_menu and open F1!
    runner.input.show_profiler_overlay = false;
    runner.input.show_keybinds_overlay = false;
    runner.input.show_pause_menu = true;
    let _ = settle_hud(&ctx, &mut runner, &mut path_bridge, &mods, &mut audio, 2.0);
    let pause_rect = ctx
        .memory(|mem| {
            mem.areas()
                .visible_layer_ids()
                .into_iter()
                .find(|l| {
                    l.order == egui::Order::Foreground
                        && l.id == egui::Id::unique("rw_in_game_pause_menu")
                })
                .and_then(|l| mem.area_rect(l.id))
        })
        .expect("pause menu area rect");
    // Locate and click the "04 // KEYBINDS [F1]" button row inside the centered Pause Menu card
    let mut opened_f1_from_pause = false;
    for step in 0..24 {
        let probe_y = pause_rect.min.y + 40.0 + (step as f32) * 12.0;
        if probe_y > pause_rect.max.y - 10.0 {
            break;
        }
        runner.input.show_pause_menu = true;
        runner.input.show_keybinds_overlay = false;
        runner.input.show_in_game_settings = false;
        let _ = click_at(
            &ctx,
            &mut runner,
            &mut path_bridge,
            &mods,
            &mut audio,
            Pos2::new(pause_rect.center().x, probe_y),
            PointerButton::Primary,
            Modifiers::NONE,
            3.0 + f64::from(step) * 0.2,
        );
        if runner.input.show_keybinds_overlay {
            opened_f1_from_pause = true;
            assert!(
                !runner.input.show_pause_menu,
                "Clicking '04 // KEYBINDS [F1]' must close show_pause_menu so Pause Menu cannot steal clicks!"
            );
            break;
        }
    }
    assert!(
        opened_f1_from_pause,
        "Clicking '04 // KEYBINDS [F1]' inside Pause Menu must open Keybinds overlay cleanly"
    );

    // 3. When Victory/Defeat outcome modal is active (`match_outcome.is_some() && !outcome_dismissed`),
    //    pressing Esc or F1 MUST be ignored (NEVER latching hidden show_pause_menu / show_keybinds_overlay / paused!).
    runner.input.selected.clear();
    runner.input.show_pause_menu = false;
    runner.input.show_keybinds_overlay = false;
    runner.input.show_in_game_settings = false;
    runner.paused = false;
    runner.force_match_outcome(rw_client::match_runner::MatchOutcome::Victory {
        winner_team: TeamId(0),
    });

    let _ = run_hud_pass(
        &ctx,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        vec![
            Event::Key {
                key: egui::Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            },
            Event::Key {
                key: egui::Key::F1,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            },
        ],
        Modifiers::NONE,
        10.0,
    );
    assert!(
        !runner.input.show_pause_menu,
        "Esc under Victory/Defeat modal must NOT latch hidden show_pause_menu"
    );
    assert!(
        !runner.input.show_keybinds_overlay,
        "F1 under Victory/Defeat modal must NOT open keybinds underneath outcome modal"
    );
    assert!(
        !runner.paused,
        "Esc under Victory/Defeat modal must NOT pause Skirmish behind the modal"
    );
}

#[allow(clippy::too_many_arguments)]
fn run_hud_pass_at_resolution(
    ctx: &egui::Context,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    mods: &ModBridge,
    audio: &mut SynthAudioEngine,
    viewport: Vec2,
    time: f64,
) -> (HudFrameAction, HudLayoutMetrics) {
    apply_cyberpunk_theme(ctx);
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, viewport)),
        time: Some(time),
        ..Default::default()
    };
    let mut out_action = HudFrameAction::default();
    let mut out_metrics = HudLayoutMetrics::default();
    let mut out = ctx.run_ui(raw, |ui| {
        let (act, met) = draw_in_game_hud_with_metrics(
            ui,
            runner,
            path_bridge,
            mods,
            audio,
            false,
            RenderQuality::High,
        );
        out_action = act;
        out_metrics = met;
    });
    out.textures_delta.clear();
    (out_action, out_metrics)
}

fn assert_layout_within_viewport_and_non_overlapping(
    metrics: &HudLayoutMetrics,
    viewport: Vec2,
    label: &str,
) {
    let rects = metrics.active_rects();
    assert!(
        !rects.is_empty(),
        "{label}: expected at least one active HUD panel rect"
    );
    for (idx, r) in rects.iter().enumerate() {
        assert!(
            r.width() >= 16.0 && r.height() >= 14.0,
            "{label}: panel {idx} ({r:?}) has collapsed hit/text area"
        );
        assert!(
            r.min.x >= -1.0
                && r.min.y >= -1.0
                && r.max.x <= viewport.x + 1.0
                && r.max.y <= viewport.y + 1.0,
            "{label}: panel {idx} ({r:?}) extends offscreen outside {viewport:?}"
        );
    }
    assert_no_panel_overlaps(&rects);
    if let Some(tile) = metrics.first_grid_tile_rect {
        assert!(
            tile.width() >= 52.0 && tile.height() >= 52.0,
            "{label}: command tile hit area too small: {tile:?}"
        );
        assert!(
            tile.min.x >= 0.0
                && tile.min.y >= 0.0
                && tile.max.x <= viewport.x + 1.0
                && tile.max.y <= viewport.y + 1.0,
            "{label}: command tile extends offscreen: {tile:?}"
        );
    }
}

/// UI-026: Full layout budget verification at BOTH `1280×720` AND `1920×1080` across
/// first-frame AND settled-frame passes with active transient overlays (profiler, ping palette,
/// live leaderboard, chat feed, selection, control groups, replay bar, and sandbox panel).
#[test]
#[allow(clippy::too_many_lines)]
fn ui_026_full_hud_layout_budget_at_720p_and_1080p_first_and_settled_frames() {
    for viewport in [Vec2::new(1280.0, 720.0), Vec2::new(1920.0, 1080.0)] {
        // 1. Skirmish with selection + populated control group + leaderboard + chat + profiler (F3)
        let (mut runner, mut path_bridge, mods, mut audio) =
            build_test_match(GameModeKind::Skirmish);
        let fac = runner
            .world
            .spawn_unit(
                TeamId(0),
                unit_ids::LAND_FACTORY,
                vec2_from_f32([26.0, 26.0]),
            )
            .expect("spawn factory");
        let bld = runner
            .world
            .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([28.0, 26.0]))
            .expect("spawn builder");
        let tank = runner
            .world
            .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([30.0, 26.0]))
            .expect("spawn tank");
        runner.input.selected.clear();
        runner.input.selected.insert(fac);
        runner.input.selected.insert(bld);
        runner.input.selected.insert(tank);
        runner.input.assign_control_group(1);
        runner.leaderboard_metric = rw_client::match_runner::LeaderboardMetric::TotalValue;
        runner.input.show_profiler_overlay = true;
        runner.input.chat_open = true;
        runner.push_chat_message_typed(
            "Commander",
            TeamId(0),
            false,
            "Testing 720p/1080p unified layout budget with profiler + leaderboard + chat open",
        );

        let ctx = egui::Context::default();
        let (_, first_m) = run_hud_pass_at_resolution(
            &ctx,
            &mut runner,
            &mut path_bridge,
            &mods,
            &mut audio,
            viewport,
            1.0,
        );
        assert!(
            first_m.profiler_rect.is_some(),
            "UI-026 ({viewport:?}): profiler_rect must be tracked in HudLayoutMetrics"
        );
        assert_layout_within_viewport_and_non_overlapping(
            &first_m,
            viewport,
            &format!("skirmish-profiler-first-{viewport:?}"),
        );

        let mut settled_m = first_m;
        for pass in 1..=3 {
            let (_, m) = run_hud_pass_at_resolution(
                &ctx,
                &mut runner,
                &mut path_bridge,
                &mods,
                &mut audio,
                viewport,
                1.0 + f64::from(pass) * 0.1,
            );
            settled_m = m;
        }
        assert_layout_within_viewport_and_non_overlapping(
            &settled_m,
            viewport,
            &format!("skirmish-profiler-settled-{viewport:?}"),
        );

        // 2. Ping palette open (with profiler off) must be tracked in active_rects & non-overlapping
        runner.input.show_profiler_overlay = false;
        runner.input.show_ping_palette = true;
        let ctx_ping = egui::Context::default();
        let (_, ping_first) = run_hud_pass_at_resolution(
            &ctx_ping,
            &mut runner,
            &mut path_bridge,
            &mods,
            &mut audio,
            viewport,
            2.0,
        );
        assert!(
            ping_first.ping_palette_rect.is_some(),
            "UI-026 ({viewport:?}): ping_palette_rect must be tracked in HudLayoutMetrics"
        );
        assert_layout_within_viewport_and_non_overlapping(
            &ping_first,
            viewport,
            &format!("skirmish-ping-first-{viewport:?}"),
        );
        let (_, ping_settled) = run_hud_pass_at_resolution(
            &ctx_ping,
            &mut runner,
            &mut path_bridge,
            &mods,
            &mut audio,
            viewport,
            2.2,
        );
        assert_layout_within_viewport_and_non_overlapping(
            &ping_settled,
            viewport,
            &format!("skirmish-ping-settled-{viewport:?}"),
        );

        // 3. Replay mode 2-row wide scrubber bar at both 720p and 1080p
        let (mut rp_runner, mut rp_path, rp_mods, mut rp_audio) =
            build_test_match(GameModeKind::Replay);
        rp_runner.input.selected.clear();
        let ctx_rp = egui::Context::default();
        let (_, rp_first) = run_hud_pass_at_resolution(
            &ctx_rp,
            &mut rp_runner,
            &mut rp_path,
            &rp_mods,
            &mut rp_audio,
            viewport,
            3.0,
        );
        assert!(rp_first.replay_rect.is_some());
        assert_layout_within_viewport_and_non_overlapping(
            &rp_first,
            viewport,
            &format!("replay-first-{viewport:?}"),
        );
        let (_, rp_settled) = run_hud_pass_at_resolution(
            &ctx_rp,
            &mut rp_runner,
            &mut rp_path,
            &rp_mods,
            &mut rp_audio,
            viewport,
            3.2,
        );
        assert_layout_within_viewport_and_non_overlapping(
            &rp_settled,
            viewport,
            &format!("replay-settled-{viewport:?}"),
        );

        // 4. Sandbox mode with selection + sandbox panel at both 720p and 1080p
        let (mut sb_runner, mut sb_path, sb_mods, mut sb_audio) =
            build_test_match(GameModeKind::Sandbox);
        let sb_bld = sb_runner
            .world
            .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([24.0, 24.0]))
            .expect("spawn sandbox builder");
        sb_runner.input.selected.clear();
        sb_runner.input.selected.insert(sb_bld);
        let ctx_sb = egui::Context::default();
        let (_, sb_first) = run_hud_pass_at_resolution(
            &ctx_sb,
            &mut sb_runner,
            &mut sb_path,
            &sb_mods,
            &mut sb_audio,
            viewport,
            4.0,
        );
        assert!(sb_first.sandbox_rect.is_some());
        assert_layout_within_viewport_and_non_overlapping(
            &sb_first,
            viewport,
            &format!("sandbox-first-{viewport:?}"),
        );
        let (_, sb_settled) = run_hud_pass_at_resolution(
            &ctx_sb,
            &mut sb_runner,
            &mut sb_path,
            &sb_mods,
            &mut sb_audio,
            viewport,
            4.2,
        );
        assert_layout_within_viewport_and_non_overlapping(
            &sb_settled,
            viewport,
            &format!("sandbox-settled-{viewport:?}"),
        );
    }
}
