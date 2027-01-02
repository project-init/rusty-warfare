//! Desktop-only cyberpunk `wgpu` + `winit` + `egui` client library for **Rusty Warfare**.
//!
//! Wires together the real deterministic `60 Hz` `rw-sim` kernel, `rw-modding` TOML/Luau
//! hot-reload pipeline, `rw-render` instanced cyberpunk GPU renderer, `rw-ai` native
//! AI & Smart-Pathing advisor, and `rw-net` serverless P2P lockstep stack.

#![forbid(unsafe_code)]

pub mod adapters;
pub mod app;
pub mod audio;
pub mod hud;
pub mod input;
pub mod match_runner;
pub mod mod_sink;
pub mod offscreen;
pub mod paths;
pub mod screens;
pub mod snapshot_bridge;
pub mod state;
mod stock;
pub mod theme;

pub use adapters::{
    DEFAULT_CONNECT_TIMEOUT, DiscoveredLobby, DiscoveredModEntry, IncomingStateResync, MapCatalog,
    MapCatalogEntry, ModBridge, ModStatusBanner, NetBridge, ReplayArchive, SPECTATOR_CHAT_TEAM,
    SmartMoveRefinement, SmartPathBridge, resolve_unit_type, short_hex, terrain_preview_rgba,
    terrain_visual_preview_rgba, validate_build_tile, validate_build_tile_for_domain,
};
pub use app::{
    DesktopError, NumpadInputState, battlefield_logical_to_egui, compute_screenshot_dimensions,
    configure_egui_context, egui_point_to_battlefield_logical,
    egui_viewport_to_battlefield_logical, format_screenshot_toast, map_winit_key_code,
    map_winit_numpad_key, menu_toast_from_egui_ctx, read_ui_scale_from_egui_ctx,
    resolve_battlefield_dpi_scale, run_desktop_client, select_best_video_mode_index,
    should_capture_cursor, store_ui_scale_in_egui_ctx,
};
pub use audio::{
    DecodedAudioClip, MAX_CUSTOM_SFX_DURATION_SECS, MAX_MIXER_VOICES, MAX_WAV_FILE_BYTES,
    MIXER_SAMPLE_RATE_HZ, PolyphonicMixer, SfxCue, SynthAudioEngine, constant_power_pan,
    decode_wav_pcm_bytes, decode_wav_pcm_file, resample_decoded_clip, soft_limit,
    spatial_pan_and_attenuation,
};
pub use hud::{
    HudFrameAction, draw_in_game_hud, outcome_row_color32, sample_minimap_block,
    sample_minimap_block_visual,
};
pub use input::{
    BuildCellState, BuildFootprintCell, BuildGhostPreview, BuildGridTab, CommandMode,
    ControlsPreset, MAX_BUILD_DRAG_STRUCTURES, MAX_CAMERA_ZOOM, MIN_CAMERA_ZOOM,
    MoveDispatchReport, RtsInputController, TacticalToast, TeamPing, TimedGhostRoute,
    collect_friendly_queued_blueprints, evaluate_build_ghost_cells, vec2_from_f32,
};
pub use match_runner::{
    AirborneStrategicDot, MatchRunner, PerfMetrics, PlayerTimelineSample, ReplayPlaybackState,
    SIM_STEP_SECS, SandboxPanelState, ai_difficulty_from_code, ai_difficulty_to_code,
    resolve_save_ai_difficulties,
};
pub use offscreen::{
    GpuSmokeReport, render_client_frame_to_png, render_snapshot_with_ui_to_png, run_gpu_smoke_test,
};
pub use paths::{
    BoundedLogFile, BoundedLogWriter, ClientPaths, MAX_RUNTIME_LOG_BYTES, RUNTIME_LOG_FILE_NAME,
    RUNTIME_PREV_LOG_FILE_NAME, install_crash_handler, resolve_maps_dir, resolve_mods_dir,
    user_data_dir,
};
pub use rw_ai::AiDifficulty;
pub use rw_types::FogMode;
pub use screens::ClientApp;
pub use snapshot_bridge::{
    ClientOverlayData, FogTemporalSmoother, build_render_snapshot,
    build_render_snapshot_with_presentation,
};
pub use state::{
    ClientScreen, ClientSettings, FpsCap, GameModeKind, LobbyTab, SkirmishSetupState,
    SkirmishSlotConfig, SlotKind, resolve_win_condition, short_game_mode_slug,
};
pub use theme::{
    apply_cyberpunk_theme, biome_accent_color, biome_label, draw_outlined_text, rgba8_to_color32,
    team_color_index_in_config, team_color32_for_config, team_rgb,
};
