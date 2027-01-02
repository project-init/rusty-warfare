//! Client regression tests covering `P3CU-001`, `P3CU-005`, `P3CU-009`,
//! static map identity resync, and render snapshot refresh.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use super::common;

use rw_client::adapters::{ModBridge, SmartPathBridge, build_tactical_arena};
use rw_client::audio::SynthAudioEngine;
use rw_client::hud::{draw_in_game_hud, effective_unit_income_per_sec, format_unit_stat_tooltip};
use rw_client::input::{RtsInputController, TeamPing, unit_visual_y_offset};
use rw_client::match_runner::{MatchRunner, MinimapAlertStyle, TacticalPing, TacticalPingKind};
use rw_client::state::GameModeKind;
use rw_render::RenderQuality;
use rw_types::{BiomeKind, FogMode, MatchConfig, PlayerId, TeamId, TerrainKind, TilePos, Vec2Fx};

fn core_mods_and_reg() -> (ModBridge, Arc<rw_types::BakedRegistry>) {
    let mods = ModBridge::load_from_dir(common::workspace_root().join("mods"));
    let reg = mods.active_registry();
    (mods, reg)
}

fn find_text_y(shape: &egui::epaint::Shape, needle: &str) -> Option<f32> {
    match shape {
        egui::epaint::Shape::Text(text_shape) if text_shape.galley.text().contains(needle) => {
            Some(text_shape.pos.y)
        }
        egui::epaint::Shape::Vec(children) => children.iter().find_map(|s| find_text_y(s, needle)),
        _ => None,
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn p3cu_001_air_unit_visual_picking_box_select_and_hover_badge_parity() {
    let (mods, reg) = core_mods_and_reg();
    let map = build_tactical_arena(
        "p3cu001_air_pick",
        "P3CU-001 Air Pick",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(3001, &map.id);
    cfg.set_fog_mode(FogMode::None);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Sandbox,
        RenderQuality::High,
        true,
        false,
    );
    let mut audio = SynthAudioEngine::default();
    let tank_ty = common::require_unit_type(&reg, &["tank"]);

    // Test every aircraft type called out in P3CU-001: interceptor, bomber, spy_drone, bug_wasp
    for (idx, code) in ["interceptor", "bomber", "spy_drone", "bug_wasp"]
        .iter()
        .enumerate()
    {
        let air_ty = common::require_unit_type(&reg, &[code]);
        let cruise = runner.world.unit_profile(air_ty).cruise_altitude;
        let x_i16 = i16::try_from(12 + idx * 12).expect("coord fits i16");
        let base_pos = Vec2Fx::from_ints(x_i16, 24);
        let air_id = runner
            .world
            .spawn_airborne_unit(TeamId(0), air_ty, base_pos, cruise)
            .expect("spawn aircraft");
        // Spawn a ground tank directly under the aircraft's ground shadow
        let ground_id = runner
            .world
            .spawn_unit(TeamId(0), tank_ty, base_pos)
            .expect("spawn ground tank beneath aircraft");
        runner.step_single_tick(RenderQuality::High);

        let u = runner.world.unit(air_id).expect("air alive").clone();
        let expected_y_off = runner
            .world
            .unit_profile(u.unit_type)
            .rendered_altitude(u.altitude)
            .to_f32()
            * 0.35;
        assert!(
            (unit_visual_y_offset(&runner.world, &u) - expected_y_off).abs() < 1e-4,
            "{code}: unit_visual_y_offset must equal rendered_altitude * 0.35"
        );
        let rendered_center = [u.pos.x.to_f32(), u.pos.y.to_f32() - expected_y_off];

        // 1. Clicking directly on the rendered sprite center selects the aircraft at zoomed-in camera (zoom = 32)
        let mut input = RtsInputController::new(PlayerId(0), TeamId(0), rendered_center);
        input.camera.zoom = 32.0;
        input.left_click_select(
            &runner.world,
            rendered_center,
            [1280.0, 720.0],
            false,
            1.0,
            &mut audio,
        );
        assert!(
            input.selected.contains(&air_id) && !input.selected.contains(&ground_id),
            "{code}: clicking exact rendered center {:?} must select aircraft (got {:?})",
            rendered_center,
            input.selected
        );

        // 2. Tight drag-box framing the rendered aircraft center selects the aircraft cleanly
        input.selected.clear();
        let tight_rect = [
            rendered_center[0] - 0.35,
            rendered_center[1] - 0.35,
            rendered_center[0] + 0.35,
            rendered_center[1] + 0.35,
        ];
        input.finish_box_select_with_mods(&runner.world, tight_rect, false, false, &mut audio);
        assert!(
            input.selected.contains(&air_id),
            "{code}: tight box-select around rendered center must select aircraft"
        );
    }

    // 3. Top-border aircraft must NOT jump downward in box-select (`if vis_py <= 0.0` hack removed)
    let interceptor_ty = common::require_unit_type(&reg, &["interceptor"]);
    let cruise = runner.world.unit_profile(interceptor_ty).cruise_altitude;
    let top_air = runner
        .world
        .spawn_airborne_unit(TeamId(0), interceptor_ty, Vec2Fx::from_ints(30, 1), cruise)
        .expect("spawn top-border interceptor");
    runner.step_single_tick(RenderQuality::High);
    let top_u = runner.world.unit(top_air).unwrap().clone();
    let top_vis_y = top_u.pos.y.to_f32() - unit_visual_y_offset(&runner.world, &top_u);
    assert!(
        top_vis_y < 0.0,
        "high-flying interceptor at y=1 has negative visual Y ({top_vis_y})"
    );
    let mut top_input = RtsInputController::new(PlayerId(0), TeamId(0), [30.0, 1.0]);
    top_input.finish_box_select_with_mods(
        &runner.world,
        [29.0, top_vis_y - 0.5, 31.0, top_vis_y + 0.5],
        false,
        false,
        &mut audio,
    );
    assert!(
        top_input.selected.contains(&top_air),
        "P3CU-001: box-select near top border must select aircraft at its true negative visual Y"
    );

    // 4. Hover badge in `paint_world_overlays` anchors above the lifted visual center, NOT ground Y!
    runner.mode = GameModeKind::Skirmish;
    let bomber_ty = common::require_unit_type(&reg, &["bomber"]);
    let bomber_cruise = runner.world.unit_profile(bomber_ty).cruise_altitude;
    let bomber_id = runner
        .world
        .spawn_airborne_unit(
            TeamId(0),
            bomber_ty,
            Vec2Fx::from_ints(32, 32),
            bomber_cruise,
        )
        .expect("spawn bomber");
    runner.step_single_tick(RenderQuality::High);
    let bomber = runner.world.unit(bomber_id).unwrap().clone();
    let bomber_lift = unit_visual_y_offset(&runner.world, &bomber);
    assert!(bomber_lift >= 2.0, "bomber lift must be >= 2 tiles");
    runner.input.camera.center = [bomber.pos.x.to_f32(), bomber.pos.y.to_f32()];
    runner.input.camera.zoom = 24.0;
    let ground_screen_y = 360.0_f32;
    let lifted_screen_y = ground_screen_y - bomber_lift * 24.0;

    let egui_ctx = egui::Context::default();
    let mut path_bridge = SmartPathBridge::new(true, false);
    let make_raw = |t: f64, with_ptr: bool| egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::Vec2::new(1280.0, 720.0),
        )),
        time: Some(t),
        events: if with_ptr {
            vec![egui::Event::PointerMoved(egui::Pos2::new(
                640.0,
                lifted_screen_y,
            ))]
        } else {
            Vec::new()
        },
        ..Default::default()
    };
    // Warmup frame: settle HUD panel rects in egui before hovering open battlefield
    let mut warmup_out = egui_ctx.run_ui(make_raw(0.0, false), |ui| {
        let _ = draw_in_game_hud(
            ui,
            &mut runner,
            &mut path_bridge,
            &mods,
            &mut audio,
            false,
            RenderQuality::High,
        );
    });
    warmup_out.textures_delta.clear();
    // Frame 1: `handle_viewport_pointer` resolves hover onto the lifted bomber sprite
    let mut hover_out = egui_ctx.run_ui(make_raw(0.1, true), |ui| {
        let _ = draw_in_game_hud(
            ui,
            &mut runner,
            &mut path_bridge,
            &mods,
            &mut audio,
            false,
            RenderQuality::High,
        );
    });
    hover_out.textures_delta.clear();
    assert_eq!(
        runner.input.hovered,
        Some(bomber_id),
        "P3CU-001: pointer hovering lifted bomber sprite must set runner.input.hovered"
    );
    // Frame 2: `paint_world_overlays` draws the hovered bomber status pill lifted above the sprite
    let mut out = egui_ctx.run_ui(make_raw(0.2, true), |ui| {
        let _ = draw_in_game_hud(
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
    let hp_needle = format!("{}/{} HP", bomber.hp, bomber.max_hp);
    let mut badge_y: Option<f32> = None;
    for clipped in &out.shapes {
        if let Some(y) = find_text_y(&clipped.shape, &hp_needle) {
            badge_y = Some(y);
            break;
        }
    }
    let badge_y = badge_y.expect("hovered bomber status pill must be painted");
    // Screen center is y = 360.0 (ground pos of bomber); lifted sprite is at 360 - bomber_lift*24 (~297)
    // and badge sits above the lifted sprite (~260), well above where a ground-anchored badge (~330) would sit!
    assert!(
        badge_y < lifted_screen_y,
        "P3CU-001: hovered bomber badge y={badge_y:.1} must sit above lifted visual sprite y={lifted_screen_y:.1} (ground y={ground_screen_y:.1})"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn p3cu_005_effective_unit_income_matches_sim_across_sidebar_tooltip_spider_and_encyclopedia() {
    let (_mods, reg) = core_mods_and_reg();
    let map = build_tactical_arena(
        "p3cu005_income",
        "P3CU-005 Income",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let ext_ty = common::require_unit_type(&reg, &["extractor_t1", "extractor"]);
    let ext_prof_base = reg.unit(ext_ty).unwrap().traits.income_per_sec.unwrap_or(0);
    assert!(
        ext_prof_base > 0,
        "extractor must have positive base income"
    );

    // 1. Default 1.0x income: extractor (base 12) -> +$18/s matching SimWorld::player_income_per_sec
    let cfg_1x = MatchConfig::default_skirmish(3005, &map.id);
    let mut r_1x = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg_1x,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let before_1x = r_1x.world.player_income_per_sec(PlayerId(0));
    let _ext_1x = r_1x
        .world
        .spawn_unit(TeamId(0), ext_ty, Vec2Fx::from_ints(16, 16))
        .expect("spawn extractor");
    let after_1x = r_1x.world.player_income_per_sec(PlayerId(0));
    let sim_delta_1x = after_1x - before_1x;
    let prof_1x = r_1x.world.unit_profile(ext_ty);
    let hud_1x = effective_unit_income_per_sec(
        Some(&r_1x.world),
        Some(PlayerId(0)),
        TeamId(0),
        prof_1x.income_per_sec,
        prof_1x.generation_delay_ticks,
    );
    assert_eq!(hud_1x, sim_delta_1x);
    let tip_1x = format_unit_stat_tooltip(&r_1x, ext_ty, None, None);
    assert!(
        tip_1x.contains(&format!("Income: +${sim_delta_1x}/s")),
        "1.0x tooltip must report +${sim_delta_1x}/s, got: {tip_1x}"
    );

    // 2. 2.0x global + 150% team multiplier: tooltip and helper must include `team_income_multiplier_pct`!
    let mut cfg_mult = MatchConfig::default_skirmish(30051, &map.id);
    cfg_mult.income_multiplier_pct = 200;
    cfg_mult.team_income_multiplier_pct.insert(0, 150);
    let mut r_mult = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg_mult,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let before_mult = r_mult.world.player_income_per_sec(PlayerId(0));
    let _ext_mult = r_mult
        .world
        .spawn_unit(TeamId(0), ext_ty, Vec2Fx::from_ints(16, 16))
        .expect("spawn extractor");
    let after_mult = r_mult.world.player_income_per_sec(PlayerId(0));
    let sim_delta_mult = after_mult - before_mult;
    let prof_mult = r_mult.world.unit_profile(ext_ty);
    let hud_mult = effective_unit_income_per_sec(
        Some(&r_mult.world),
        Some(PlayerId(0)),
        TeamId(0),
        prof_mult.income_per_sec,
        prof_mult.generation_delay_ticks,
    );
    assert_eq!(
        hud_mult, sim_delta_mult,
        "P3CU-005: effective_unit_income_per_sec must honor global + team multipliers identically to SimWorld"
    );
    let tip_mult = format_unit_stat_tooltip(&r_mult, ext_ty, None, None);
    assert!(
        tip_mult.contains(&format!("Income: +${sim_delta_mult}/s")),
        "P3CU-005: tooltip must include team_income_multiplier_pct (+${sim_delta_mult}/s), got: {tip_mult}"
    );

    // 3. Negative upkeep is scaled by 3/2 unmultiplied (even when global/team income is 300%)
    let upkeep =
        effective_unit_income_per_sec(Some(&r_mult.world), Some(PlayerId(0)), TeamId(0), -10, 0);
    assert_eq!(
        upkeep, -15,
        "negative upkeep must scale by 3/2 without multipliers"
    );

    // 4. Modular Spider fabricator bonus income matches live player_income_per_sec delta
    let spider_ty = common::require_unit_type(&reg, &["modular_spider"]);
    let before_sp = r_mult.world.player_income_per_sec(PlayerId(0));
    let spider_id = r_mult
        .world
        .spawn_unit(TeamId(0), spider_ty, Vec2Fx::from_ints(22, 22))
        .expect("spawn spider");
    r_mult
        .world
        .unit_mut(spider_id)
        .unwrap()
        .modular_bonus_income = 8;
    let after_sp = r_mult.world.player_income_per_sec(PlayerId(0));
    let spider_prof = r_mult.world.unit_profile(spider_ty);
    let base_sp_inc = effective_unit_income_per_sec(
        Some(&r_mult.world),
        Some(PlayerId(0)),
        TeamId(0),
        spider_prof.income_per_sec,
        spider_prof.generation_delay_ticks,
    );
    let mod_sp_inc =
        effective_unit_income_per_sec(Some(&r_mult.world), Some(PlayerId(0)), TeamId(0), 8, 0);
    assert_eq!(after_sp - before_sp, base_sp_inc + mod_sp_inc);
}

#[test]
#[allow(clippy::too_many_lines)]
fn p3cu_009_world_overlay_tactical_pings_honor_viewer_team_filter() {
    let (mods, reg) = core_mods_and_reg();
    let map = build_tactical_arena(
        "p3cu009_world_pings",
        "P3CU-009 World Pings",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(3009, &map.id);
    cfg.set_fog_mode(FogMode::Los);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Sandbox,
        RenderQuality::High,
        true,
        false,
    );
    runner.set_sandbox_fog_disabled(false, RenderQuality::High);
    runner.step_single_tick(RenderQuality::High);
    runner.input.camera.center = [32.0, 32.0];
    runner.input.camera.zoom = 24.0;
    runner.input.show_map_pings_on_battlefield = true;

    // Emit Team 0 ping, Team 1 ping, and a Team 0 Nuke alert, then switch active team to Team 1
    runner.tactical_pings.push(TacticalPing {
        world_pos: [30.0, 32.0],
        team: TeamId(0),
        ttl_secs: 5.0,
        label: String::from("T0_SECRET_PING"),
        ping_kind: TacticalPingKind::Attack,
        alert_style: MinimapAlertStyle::Message,
    });
    runner.tactical_pings.push(TacticalPing {
        world_pos: [34.0, 32.0],
        team: TeamId(1),
        ttl_secs: 5.0,
        label: String::from("T1_VISIBLE_PING"),
        ping_kind: TacticalPingKind::Defend,
        alert_style: MinimapAlertStyle::Message,
    });
    runner.tactical_pings.push(TacticalPing {
        world_pos: [32.0, 30.0],
        team: TeamId(0),
        ttl_secs: 5.0,
        label: String::from("NUKE_GLOBAL_PING"),
        ping_kind: TacticalPingKind::Nuke,
        alert_style: MinimapAlertStyle::Nuke,
    });
    runner.set_sandbox_team(TeamId(1));

    let egui_ctx = egui::Context::default();
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::Vec2::new(1280.0, 720.0),
        )),
        ..Default::default()
    };
    let mut out = egui_ctx.run_ui(raw.clone(), |ui| {
        let _ = draw_in_game_hud(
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
    let texts: Vec<String> = out
        .shapes
        .iter()
        .filter_map(|c| match &c.shape {
            egui::epaint::Shape::Text(t) => Some(t.galley.text().to_owned()),
            _ => None,
        })
        .collect();
    assert!(
        !texts.iter().any(|t| t.contains("T0_SECRET_PING")),
        "P3CU-009: Team 0 non-nuke tactical ping must NOT paint on Team 1's battlefield"
    );
    assert!(
        texts.iter().any(|t| t.contains("T1_VISIBLE_PING")),
        "Team 1 tactical ping must paint on Team 1's battlefield"
    );
    assert!(
        texts.iter().any(|t| t.contains("NUKE_GLOBAL_PING")),
        "Nuke alert ping must remain visible on battlefield matching minimap"
    );

    // Also test legacy `input.pings` fallback branch when `tactical_pings` is empty
    runner.tactical_pings.clear();
    runner.input.pings.push(TeamPing {
        world_pos: [30.0, 32.0],
        team: TeamId(0),
        ttl_secs: 5.0,
        label: String::from("T0_LEGACY_SECRET"),
    });
    runner.input.pings.push(TeamPing {
        world_pos: [34.0, 32.0],
        team: TeamId(1),
        ttl_secs: 5.0,
        label: String::from("T1_LEGACY_VISIBLE"),
    });
    let mut out2 = egui_ctx.run_ui(raw, |ui| {
        let _ = draw_in_game_hud(
            ui,
            &mut runner,
            &mut path_bridge,
            &mods,
            &mut audio,
            false,
            RenderQuality::High,
        );
    });
    out2.textures_delta.clear();
    let texts2: Vec<String> = out2
        .shapes
        .iter()
        .filter_map(|c| match &c.shape {
            egui::epaint::Shape::Text(t) => Some(t.galley.text().to_owned()),
            _ => None,
        })
        .collect();
    assert!(
        !texts2.iter().any(|t| t.contains("T0_LEGACY_SECRET")),
        "P3CU-009: Team 0 legacy input ping must NOT paint on Team 1's battlefield"
    );
    assert!(
        texts2.iter().any(|t| t.contains("T1_LEGACY_VISIBLE")),
        "Team 1 legacy input ping must paint on Team 1's battlefield"
    );

    let _ = TilePos::new(0, 0);
}

#[test]
#[allow(clippy::too_many_lines)]
fn same_size_map_resync_replaces_both_render_snapshots_and_shared_map() {
    let reg = Arc::new(rw_sim::default_cyberpunk_registry());
    let map_a = build_tactical_arena(
        "resync_map_alpha",
        "Resync Map Alpha",
        BiomeKind::SlagCaldera,
        64,
        64,
        2,
    );
    let mut map_b = map_a.clone();
    map_b.id = "resync_map_beta".into();
    map_b.name = "Resync Map Beta".into();
    let tile_idx = 137_usize;
    let target_tile = if map_a.map.tiles[tile_idx] == TerrainKind::DeepWater {
        TerrainKind::IndustrialFloor
    } else {
        TerrainKind::DeepWater
    };
    map_b.map.tiles[tile_idx] = target_tile;
    map_b.map.elevation[tile_idx] = 4;
    map_b.content_hash = map_b.map.content_hash();
    assert_ne!(map_a.content_hash, map_b.content_hash);
    assert_eq!(map_a.map.tiles.len(), map_b.map.tiles.len());
    assert_eq!(map_a.map.elevation.len(), map_b.map.elevation.len());
    assert_eq!(map_a.map.road_mask.len(), map_b.map.road_mask.len());
    assert_eq!(
        map_a.map.visual_material.len(),
        map_b.map.visual_material.len()
    );
    assert_eq!(map_a.map.props.len(), map_b.map.props.len());

    let quality = RenderQuality::High;
    let start = |map: &rw_client::adapters::MapCatalogEntry| {
        MatchRunner::start_match(
            map,
            Arc::clone(&reg),
            MatchConfig::default_skirmish(998, &map.id),
            GameModeKind::Skirmish,
            quality,
            true,
            false,
        )
    };
    let mut runner = start(&map_a);
    let mut next = start(&map_b);
    next.step_single_tick(quality);
    let save = next
        .capture_match_save("beta")
        .expect("capture tick-1 save");

    let resync_tick = runner
        .apply_state_resync(&save, &map_b, &reg, None, quality)
        .expect("same-size map resync must succeed");
    assert_eq!(resync_tick.0, 1);

    let post_resync_curr_ptr = runner.curr_snapshot.terrain.as_ptr();
    let post_resync_prev_ptr = runner.prev_snapshot.terrain.as_ptr();
    assert_ne!(post_resync_curr_ptr, post_resync_prev_ptr);

    // Check tick 1 (immediately after resync), tick 2 (first swap), and tick 3 (second swap)
    // across BOTH `prepare_render_frame` (shared map) and `rw_render::prepare_frame` (direct).
    for expected_tick in 1_u64..=3 {
        assert_eq!(runner.world.tick().0, expected_tick);
        assert_eq!(runner.world.map().tiles[tile_idx], target_tile);
        assert_eq!(runner.world.map().elevation[tile_idx], 4);
        assert_eq!(
            runner.prev_snapshot.terrain[tile_idx], target_tile,
            "prev_snapshot terrain stale on tick {expected_tick}"
        );
        assert_eq!(
            runner.prev_snapshot.elevation[tile_idx], 4,
            "prev_snapshot elevation stale on tick {expected_tick}"
        );
        assert_eq!(
            runner.curr_snapshot.terrain[tile_idx], target_tile,
            "curr_snapshot terrain stale on tick {expected_tick}"
        );
        assert_eq!(
            runner.curr_snapshot.elevation[tile_idx], 4,
            "curr_snapshot elevation stale on tick {expected_tick}"
        );

        let interp = runner.interpolated_snapshot(quality);
        let shared = runner.prepare_render_frame(&interp, 640, 360);
        let direct = rw_render::prepare_frame(&interp, 640, 360);
        assert_eq!(
            shared.terrain_elevation[tile_idx], 4,
            "shared frame elevation mismatch on tick {expected_tick}"
        );
        assert_eq!(
            direct.terrain_elevation[tile_idx], 4,
            "direct frame elevation mismatch on tick {expected_tick}"
        );
        assert_eq!(
            shared.terrain_fingerprint, direct.terrain_fingerprint,
            "shared vs direct terrain fingerprints diverged on tick {expected_tick}"
        );

        if expected_tick < 3 {
            runner.step_single_tick(quality);
            // Ordinary same-map ticks after resync must keep P3CU-007 zero-realloc pointer reuse.
            if expected_tick == 1 {
                assert_eq!(runner.prev_snapshot.terrain.as_ptr(), post_resync_curr_ptr);
                assert_eq!(runner.curr_snapshot.terrain.as_ptr(), post_resync_prev_ptr);
            } else {
                assert_eq!(runner.curr_snapshot.terrain.as_ptr(), post_resync_curr_ptr);
                assert_eq!(runner.prev_snapshot.terrain.as_ptr(), post_resync_prev_ptr);
            }
        }
    }

    // Verify replay seek 1 -> 0 -> 1 on arena B keeps both snapshots and shared/direct paths synced.
    let mut replay = MatchRunner::start_replay(
        &map_b,
        Arc::clone(&reg),
        next.export_replay_archive(),
        quality,
    );
    for seek_tick in [1_u64, 0, 1] {
        replay.scrub_replay_to_tick(seek_tick, quality);
        assert_eq!(replay.world.tick().0, seek_tick);
        assert_eq!(replay.prev_snapshot.terrain[tile_idx], target_tile);
        assert_eq!(replay.prev_snapshot.elevation[tile_idx], 4);
        assert_eq!(replay.curr_snapshot.terrain[tile_idx], target_tile);
        assert_eq!(replay.curr_snapshot.elevation[tile_idx], 4);
        let snap = replay.interpolated_snapshot(quality);
        let shared = replay.prepare_render_frame(&snap, 640, 360);
        let direct = rw_render::prepare_frame(&snap, 640, 360);
        assert_eq!(shared.terrain_fingerprint, direct.terrain_fingerprint);
    }
}
