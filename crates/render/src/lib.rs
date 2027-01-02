//! Cyberpunk dystopian `wgpu` 2D instanced renderer and desktop frame-budget enforcement.
//!
//! Designed natively around desktop "okay-machine" budgets:
//! - `< 150 MB` GPU VRAM
//! - `<= 20` instanced draw calls per frame (10 max batches even at 5,000+ units)
//! - Smooth `60 Hz` → `144 Hz+` visual interpolation via [`interpolate_snapshots`]
//! - Unified [`rw_types::CYBERPUNK_HUD`] and [`BiomePalette`] color tokens from `rw-types`
//! - Both live [`wgpu::Surface`] rendering (`CyberpunkRenderer::render_to_view`) and
//!   headless offscreen PNG export ([`render_snapshot_to_png`]) with automatic CPU fallback.

#![forbid(unsafe_code)]

mod atlas;
pub mod batch;
pub mod gpu;
pub mod prop_atlas;
pub mod snapshot;
pub mod software;
mod unit_art;
pub mod unit_atlas;
mod unit_sprites_air_sea;
mod unit_sprites_bugs;
mod unit_sprites_buildings;
mod unit_sprites_land;
mod unit_sprites_turrets;

pub use batch::{
    BatchRanges, FRAME_UNIFORMS_BYTES, FrameUniforms, GPU_INSTANCE_BYTES, GpuInstance,
    KIND_FOG_GHOST, KIND_MAP_PROP, PreparedFrame, compute_terrain_fingerprint,
    effective_unit_team_color, estimate_vram_bytes, flame_cone_from_weapon_visual,
    impact_ring_from_weapon_visual, muzzle_flash_from_weapon_visual,
    muzzle_style_from_weapon_visual, prepare_frame, prepare_frame_with_atlas,
    prepare_frame_with_presentation, prepare_frame_with_presentation_and_shared_map,
    prepare_frame_with_shared_map, prepare_frame_with_unit_names, render_team_color,
    strategic_icon_code, terrain_kind_code, terrain_pack_cache_hits, weapon_style_code,
    weapon_visual_muzzle_palette,
};
pub use gpu::{
    CyberpunkRenderer, GpuAdapterInfo, RenderError, render_snapshot_to_png,
    render_snapshot_to_png_with_atlas, render_snapshot_to_png_with_unit_names,
    render_snapshot_to_rgba, render_snapshot_to_rgba_with_atlas,
    render_snapshot_to_rgba_with_unit_names, validate_offscreen_dimensions,
    validate_prepared_budgets, with_shared_headless_renderer, write_rgba_png,
};
pub use prop_atlas::{
    PROP_ATLAS_DIM, PROP_ATLAS_VRAM_BYTES, PROP_TILE_LAVA_PILING_0, PROP_TILE_LAVA_PILING_1,
    PROP_TILE_MOUNTAIN_ALPINE_SNOW, PROP_TILE_MOUNTAIN_TROPICAL, PROP_TILE_SIZE,
    PROP_TILES_PER_ROW, PROP_VARIANTS, PropAtlas, global_prop_atlas, prop_tile_index,
    prop_tile_index_for_biome,
};
pub use snapshot::{
    Camera2D, ChassisShape, DEFAULT_STRATEGIC_ZOOM_THRESHOLD, ExplosionKind, FogVisibility,
    FrameStats, MuzzleFlashStyle, RangeRingKind, RenderBeam, RenderExplosion, RenderFlameStream,
    RenderFogGhost, RenderFogGrid, RenderFormationPreview, RenderGhostRoute, RenderMapProp,
    RenderMuzzleFlash, RenderOrderRipple, RenderProjectile, RenderPropKind, RenderQuality,
    RenderRadarBlip, RenderRallyLine, RenderRangeRing, RenderShield, RenderSnapshot, RenderSocket,
    RenderThreatZone, RenderTree, RenderTurret, RenderUnit, RenderWaterWake, RenderWaypointChain,
    RenderWorkBeam, RenderWreck, SharedMapStatic, TransportOccupancy, ViewerPresentation,
    WorkBeamKind, interpolate_snapshots, interpolate_snapshots_into, lerp_angle_shortest, lerp_f32,
    lerp_vec2, wrap_angle_pi,
};
pub use software::{
    render_prepared_to_rgba, render_prepared_to_rgba_with_atlas, render_snapshot_software,
    render_snapshot_software_with_atlas, render_snapshot_software_with_unit_names,
};
pub use unit_atlas::{
    ATLAS_DIM, ATLAS_VRAM_BYTES, MAX_ATLAS_TILES, MAX_MOD_PNG_DECODED_BYTES, MAX_MOD_PNG_DIM,
    MAX_MOD_PNG_FILE_BYTES, TILE_SIZE, TILES_PER_ROW, TurretArchetype, UnitAtlas, UnitSpriteEntry,
    UnitVisualId, VANILLA_CORE_UNIT_SLUGS, active_unit_atlas, active_unit_atlas_generation,
    build_unit_atlas_from_registry, decode_png_to_rgba, global_unit_atlas, load_png_file_to_rgba,
    reload_unit_atlas_from_named_sprites, reload_unit_atlas_from_registry,
    reload_unit_atlas_with_mods, reset_active_unit_atlas,
};

use rw_types::BiomePalette;
use thiserror::Error;

/// GPU uniform block derived from [`BiomePalette`] for terrain and atmospheric shading.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BiomeGpuUniforms {
    /// Dark obsidian/slate base terrain RGBA.
    pub surface_base: [f32; 4],
    /// Secondary deck relief RGBA.
    pub surface_alt: [f32; 4],
    /// Tactical neon grid overlay RGBA.
    pub grid_line: [f32; 4],
    /// Hazard beacon accent RGBA.
    pub hazard_accent: [f32; 4],
    /// Ambient neon glow RGBA.
    pub ambient_glow: [f32; 4],
    /// Fog-of-war shroud tint RGBA.
    pub fog_tint: [f32; 4],
    /// Water, acid, or molten slag RGBA.
    pub liquid_tint: [f32; 4],
}

impl From<BiomePalette> for BiomeGpuUniforms {
    fn from(p: BiomePalette) -> Self {
        Self {
            surface_base: p.surface_base.to_f32_array(),
            surface_alt: p.surface_alt.to_f32_array(),
            grid_line: p.grid_line.to_f32_array(),
            hazard_accent: p.hazard_accent.to_f32_array(),
            ambient_glow: p.ambient_glow.to_f32_array(),
            fog_tint: p.fog_tint.to_f32_array(),
            liquid_tint: p.liquid_tint.to_f32_array(),
        }
    }
}

/// Render frame budget violation error.
#[derive(Debug, Error, Eq, PartialEq)]
pub enum RenderBudgetError {
    /// Planned draw calls exceeded [`rw_types::PERF_BUDGETS`]`.max_draw_calls_per_frame`.
    #[error("draw call budget exceeded: {planned} > max {limit}")]
    DrawCallBudgetExceeded {
        /// Submitted draw call count.
        planned: u32,
        /// Configured hard ceiling (`20`).
        limit: u32,
    },
    /// Estimated VRAM footprint exceeded [`rw_types::PERF_BUDGETS`]`.max_vram_mb`.
    #[error("VRAM budget exceeded: {estimated_mb} MB > max {limit_mb} MB")]
    VramBudgetExceeded {
        /// Estimated GPU memory in MB.
        estimated_mb: u32,
        /// Configured hard ceiling (`150 MB`).
        limit_mb: u32,
    },
    /// Render target or texture dimension exceeded GPU `max_texture_dimension_2d`.
    #[error(
        "texture dimensions {width}x{height} exceed GPU max_texture_dimension_2d ({max_dimension})"
    )]
    TextureDimensionExceeded {
        /// Requested texture width in texels.
        width: u32,
        /// Requested texture height in texels.
        height: u32,
        /// Active device `max_texture_dimension_2d` limit.
        max_dimension: u32,
    },
}

#[cfg(test)]
mod tests {
    use rw_types::BiomeKind;

    use super::*;

    #[test]
    fn biome_uniforms_convert_palette_cleanly() {
        let uniforms = BiomeGpuUniforms::from(BiomeKind::NeonRidge.palette());
        assert!(uniforms.surface_base[0] < 0.25);
        assert!(uniforms.ambient_glow[3] >= 0.0);
    }
}
