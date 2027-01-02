//! Instanced GPU frame batching, uniform packing, and VRAM/draw-call budget accounting.
//!
//! Converts any [`RenderSnapshot`] into at most `10` GPU draw calls (strictly `<= 20` per
//! [`PERF_BUDGETS`]) packed into a single contiguous [`GpuInstance`] buffer (`80 bytes` per
//! instance) shared by both the `wgpu` backend and the CPU software fallback rasterizer.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::hash::BuildHasher;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use rw_types::{
    CYBERPUNK_HUD, MoveDomain, PERF_BUDGETS, Rgba8, StrategicIcon, TeamId, TerrainKind, TrailStyle,
    UnitId, WeaponVisualProto, WeaponVisualStyle,
};

use crate::atlas::resident_bytes;
use crate::prop_atlas::{PROP_ATLAS_VRAM_BYTES, prop_tile_index_for_biome};
use crate::snapshot::{
    ChassisShape, ExplosionKind, MuzzleFlashStyle, RenderBeam, RenderExplosion, RenderFlameStream,
    RenderFogGhost, RenderFormationPreview, RenderGhostRoute, RenderMapProp, RenderMuzzleFlash,
    RenderOrderRipple, RenderProjectile, RenderPropKind, RenderQuality, RenderRangeRing,
    RenderShield, RenderSnapshot, RenderThreatZone, RenderTree, RenderUnit, RenderWaterWake,
    RenderWaypointChain, RenderWorkBeam, RenderWreck, SharedMapStatic, WorkBeamKind,
};
use crate::unit_atlas::{
    ATLAS_VRAM_BYTES, UnitAtlas, UnitSpriteEntry, active_unit_atlas, pack_rgb_f32,
};
use crate::{BiomeGpuUniforms, TransportOccupancy, ViewerPresentation};

/// Instance shader kind: procedural unit chassis hull (`subkind = atlas tile`).
pub const KIND_UNIT_HULL: u8 = 1;
/// Instance shader kind: rotating multi-barrel turret (`subkind = atlas tile`).
pub const KIND_TURRET: u8 = 2;
/// Instance shader kind: drop shadow, hover glow, scorch decal, wake, walker legs, or pulse ring.
pub const KIND_SHADOW_GLOW: u8 = 3;
/// Instance shader kind: charred unit wreck (`subkind = atlas tile`).
pub const KIND_WRECK: u8 = 4;
/// Instance shader kind: ordnance bolt, missile plume, energy beam, flame stream, work beam, or muzzle flash.
pub const KIND_ORDNANCE: u8 = 5;
/// Instance shader kind: hex energy shield or explosion shockwave.
pub const KIND_SHIELD_SHOCKWAVE: u8 = 6;
/// Instance shader kind: tactical HUD/world overlay (flank line, threat ring, bars, brackets, ripples).
pub const KIND_OVERLAY: u8 = 7;
/// Instance shader kind: zoomed-out strategic tactical icon (`subkind = StrategicIcon`).
pub const KIND_STRATEGIC_ICON: u8 = 8;
/// Instance shader kind: animated spinning helicopter/gunship/dropship rotor disc & neon-tipped blades.
pub const KIND_ROTOR: u8 = 9;
/// Instance shader kind: natural top-down map landmark prop (`subkind = prop atlas tile 0..60`).
pub const KIND_MAP_PROP: u8 = 10;
/// Instance shader kind: last-seen dimmed enemy structure ghost ("fog memory", `subkind = atlas tile`).
pub const KIND_FOG_GHOST: u8 = 11;

/// Subkinds for [`KIND_SHADOW_GLOW`].
pub const SUB_DROP_SHADOW: u8 = 0;
/// Subkind: pulsing hovercraft / glowing core underlay ring.
pub const SUB_HOVER_RING: u8 = 1;
/// Subkind: burnt ground scorch mark.
pub const SUB_SCORCH_DECAL: u8 = 2;
/// Subkind: oriented engine exhaust / contrail / afterburner streak.
pub const SUB_TRAIL_PLUME: u8 = 3;
/// Subkind: V-shaped white/cyan water foam wake behind moving naval/hover/amphibious units.
pub const SUB_WATER_WAKE: u8 = 5;
/// Subkind: expanding circular water dive ripples for submerged submarines & Nautilus.
pub const SUB_DIVE_RIPPLE: u8 = 6;
/// Subkind: articulated alternating mechanical walker/spider stride legs + glowing footpads.
pub const SUB_WALKER_LEGS: u8 = 7;
/// Subkind: deployed stabilizer legs & fortified lock ring (Mobile Turret / Support Hovertank).
pub const SUB_DEPLOY_RING: u8 = 8;
/// Subkind: drifting translucent wreck smoke + smoldering orange embers.
pub const SUB_WRECK_SMOKE: u8 = 9;
/// Subkind: pulsing structure energy core / ring (Extractor, Fabricator, Nuke Silo).
pub const SUB_STRUCTURE_PULSE: u8 = 10;
/// Subkind: grounded concrete/armored foundation skirt + tight SE ambient shadow under structures.
pub const SUB_FOUNDATION_PAD: u8 = 11;
/// Subkind: subtle warm dust puffs trailing heavy tracked tanks on dry terrain.
pub const SUB_DUST_PUFF: u8 = 12;

/// Extended subkinds for [`KIND_ORDNANCE`] beyond `WeaponVisualStyle` (`0..=8`).
/// Subkind: underwater torpedo warhead + expanding circular bubble trail.
pub const SUB_TORPEDO_TRAIL: u8 = 9;
/// Subkind: expanding multi-puff orange/yellow/white flamethrower fire stream.
pub const SUB_FLAME_STREAM: u8 = 10;
/// Subkind: animated nano-lathe construction / repair / reclaim beam + welding spark flicker.
pub const SUB_WORK_BEAM: u8 = 11;
/// Subkind: per-weapon multi-layered muzzle flash star/cone/smoke ring at barrel tip.
pub const SUB_MUZZLE_FLASH: u8 = 12;
/// Subkind: mid-air cyan spark/fizzle intercept ring for Laser Defense point-defense zaps.
pub const SUB_INTERCEPT_RING: u8 = 13;

/// Subkinds for [`KIND_SHIELD_SHOCKWAVE`].
pub const SUB_HEX_SHIELD: u8 = 0;
/// Subkind: expanding multi-stage cyberpunk thermonuclear detonation & mushroom plume.
pub const SUB_NUKE_SHOCKWAVE: u8 = 1;
/// Subkind: anti-nuke mid-air EMP intercept star flash.
pub const SUB_ANTINUKE_INTERCEPT: u8 = 2;
/// Subkind: scaled multi-stage plasma / HE blast ring (`params.w` = scale tier `0..=3`).
pub const SUB_STANDARD_EXPLOSION: u8 = 3;
/// Subkind: airburst anti-air flak burst.
pub const SUB_FLAK_BURST: u8 = 4;
/// Subkind: point-defense Laser Defense mid-air deflection spark/fizzle ring.
pub const SUB_LASER_DEFLECT: u8 = 5;

/// Subkinds for [`KIND_OVERLAY`].
pub const SUB_FLANK_GHOST_SEGMENT: u8 = 0;
/// Subkind: enemy AA / threat danger-zone ring.
pub const SUB_THREAT_RING: u8 = 1;
/// Subkind: cyberpunk corner selection brackets.
pub const SUB_SELECTION_BRACKET: u8 = 2;
/// Subkind: segmented HP / shield / build progress bar.
pub const SUB_STATUS_BAR: u8 = 3;
/// Subkind: factory or squad rally line segment.
pub const SUB_RALLY_LINE: u8 = 4;
/// Subkind: pulsing radar contact blip.
pub const SUB_RADAR_BLIP: u8 = 5;
/// Subkind: translucent cyan selection drag box.
pub const SUB_SELECTION_BOX: u8 = 6;
/// Subkind: glowing diamond waypoint node along a tactical flank path.
pub const SUB_WAYPOINT_NODE: u8 = 7;
/// Subkind: expanding ground click/order confirmation ripple ring.
pub const SUB_ORDER_RIPPLE: u8 = 8;
/// Subkind: connected `Shift` waypoint chain dashed glowing line segment.
pub const SUB_WAYPOINT_CHAIN_SEGMENT: u8 = 9;
/// Subkind: RMB-drag formation line preview glowing cyan slot marker.
pub const SUB_FORMATION_SLOT: u8 = 10;
/// Subkind: RMB-drag formation directional facing arrow indicator.
pub const SUB_FORMATION_ARROW: u8 = 11;
/// Subkind: compact cyberpunk control-group badge pip (`0..=9`) on selected grouped units.
pub const SUB_GROUP_BADGE: u8 = 12;
/// Subkind: live world-space unit / build-ghost tactical range ring.
pub const SUB_RANGE_RING: u8 = 13;
/// Outlined slots with a solid fill for each occupied transport slot.
pub const SUB_CARGO_SLOTS: u8 = 14;
/// Procedural modular hardware glyph and condition indicator.
pub const SUB_SOCKET: u8 = 15;

/// Byte size of one packed [`GpuInstance`] (`5 * vec4<f32>`).
pub const GPU_INSTANCE_BYTES: usize = 80;
/// Byte size of packed [`FrameUniforms`] (`12 * vec4<f32>`).
pub const FRAME_UNIFORMS_BYTES: usize = 192;

/// Maximum underlay trail/glow instances in `High` quality mode.
const MAX_TRAILS_HIGH: usize = 4_096;
/// Maximum underlay trail/glow instances in `LowFx` quality mode.
const MAX_TRAILS_LOW_FX: usize = 256;
/// Maximum ground-FX instances (water wakes, dive ripples, tank dust, deploy rings, walker legs)
/// in `High` quality mode.
const MAX_GROUND_FX_HIGH: usize = 4_096;
/// Maximum ground-FX instances in `LowFx` quality mode.
const MAX_GROUND_FX_LOW_FX: usize = 256;

/// Packed `terrain_rgba.a` flag bits for `TerrainKind::Bridge` (`code == 7`) tiles.
pub(crate) const BRIDGE_FLAG_LAVA: u8 = 1 << 0;
pub(crate) const BRIDGE_FLAG_WATER: u8 = 1 << 1;
pub(crate) const BRIDGE_FLAG_VERTICAL: u8 = 1 << 2;
pub(crate) const BRIDGE_FLAG_CENTER_MID: u8 = 1 << 3;
pub(crate) const BRIDGE_FLAG_CENTER_BOT_EDGE: u8 = 1 << 4;
pub(crate) const BRIDGE_FLAG_CENTER_TOP_EDGE: u8 = 1 << 5;
pub(crate) const BRIDGE_FLAG_TOP_RAIL: u8 = 1 << 6;
pub(crate) const BRIDGE_FLAG_BOT_RAIL: u8 = 1 << 7;

/// Canonical muted steel tint for neutral world entities (`TeamId(255)`).
pub const NEUTRAL_TEAM_COLOR: Rgba8 = Rgba8::from_rgb(0x8E, 0xA0, 0xB4);

/// Resolves the canonical cyberpunk neon team color for any team (`0..=9`, zero `% 8` wrap),
/// returning a muted neutral steel tint for `TeamId(255)`.
#[must_use]
pub const fn render_team_color(team: TeamId) -> Rgba8 {
    if team.0 == u8::MAX {
        NEUTRAL_TEAM_COLOR
    } else {
        CYBERPUNK_HUD.team_color(team.0)
    }
}

/// Resolves the unit's effective neon team color, falling back to `render_team_color`
/// across all 10 team slots (and neutral `255`) whenever `unit.accent_color` is unset (`Rgba8(0)`).
#[must_use]
pub const fn effective_unit_team_color(unit: &RenderUnit) -> Rgba8 {
    if unit.accent_color.0 == 0 {
        render_team_color(unit.team)
    } else {
        unit.accent_color
    }
}

/// Maps a [`WeaponVisualProto`] into its matching [`MuzzleFlashStyle`].
#[must_use]
pub fn muzzle_style_from_weapon_visual(
    visual: &WeaponVisualProto,
    code_name: &str,
) -> MuzzleFlashStyle {
    let lower = code_name.to_ascii_lowercase();
    if lower.contains("minigun") || lower.contains("gatling") {
        return MuzzleFlashStyle::Minigun;
    }
    if lower.contains("flame") {
        return MuzzleFlashStyle::Flame;
    }
    match visual.style {
        WeaponVisualStyle::RailgunSlug => MuzzleFlashStyle::Railgun,
        WeaponVisualStyle::ArtilleryShell => MuzzleFlashStyle::Artillery,
        WeaponVisualStyle::MissilePlume | WeaponVisualStyle::ThermonuclearWarhead => {
            MuzzleFlashStyle::Missile
        }
        WeaponVisualStyle::LaserBeam => MuzzleFlashStyle::Laser,
        WeaponVisualStyle::IonArc => MuzzleFlashStyle::Tesla,
        WeaponVisualStyle::KineticTracer
        | WeaponVisualStyle::FlakBurst
        | WeaponVisualStyle::PlasmaBolt => MuzzleFlashStyle::Cannon,
    }
}

/// Resolves the muzzle flash `(primary_rgba, core_rgba, scale)` directly from a
/// [`WeaponVisualProto`], honoring `visual.muzzle_flash`, `visual.core_color`, and
/// `visual.emissive_intensity`.
#[must_use]
pub fn weapon_visual_muzzle_palette(visual: &WeaponVisualProto) -> ([f32; 4], [f32; 4], f32) {
    let primary = if visual.muzzle_flash.0 == 0 {
        visual.neon_glow.to_f32_array()
    } else {
        visual.muzzle_flash.to_f32_array()
    };
    let core = if visual.core_color.0 == 0 {
        [1.0, 0.98, 0.92, 1.0]
    } else {
        visual.core_color.to_f32_array()
    };
    let base_scale = match visual.style {
        WeaponVisualStyle::RailgunSlug => 1.35,
        WeaponVisualStyle::ArtilleryShell | WeaponVisualStyle::ThermonuclearWarhead => 1.28,
        WeaponVisualStyle::MissilePlume | WeaponVisualStyle::IonArc => 1.24,
        WeaponVisualStyle::LaserBeam => 1.08,
        WeaponVisualStyle::KineticTracer
        | WeaponVisualStyle::PlasmaBolt
        | WeaponVisualStyle::FlakBurst => 1.15,
    };
    let boost = visual.emissive_intensity.to_f32().clamp(0.75, 1.65);
    (
        primary,
        core,
        (base_scale * (0.75 + boost * 0.25)).clamp(0.85, 1.85),
    )
}

/// Constructs a [`RenderMuzzleFlash`] styled directly from a [`WeaponVisualProto`].
#[must_use]
pub fn muzzle_flash_from_weapon_visual(
    pos: [f32; 2],
    angle: f32,
    visual: &WeaponVisualProto,
    code_name: &str,
    intensity: f32,
    scale: f32,
) -> RenderMuzzleFlash {
    let (_, _, proto_scale) = weapon_visual_muzzle_palette(visual);
    RenderMuzzleFlash {
        pos,
        angle,
        style: muzzle_style_from_weapon_visual(visual, code_name),
        intensity: intensity.clamp(0.0, 1.0),
        scale: (scale.max(0.25) * proto_scale).clamp(0.4, 3.0),
    }
}

/// Constructs a [`RenderExplosion`] impact shockwave ring directly from a [`WeaponVisualProto`],
/// honoring `visual.impact_ring` and `visual.core_color`.
#[must_use]
pub fn impact_ring_from_weapon_visual(
    pos: [f32; 2],
    radius: f32,
    progress: f32,
    kind: ExplosionKind,
    visual: &WeaponVisualProto,
) -> RenderExplosion {
    let primary_color = if visual.impact_ring.0 == 0 {
        visual.neon_glow
    } else {
        visual.impact_ring
    };
    let core_color = if visual.core_color.0 == 0 {
        Rgba8::from_rgb(0xFF, 0xFF, 0xFF)
    } else {
        visual.core_color
    };
    RenderExplosion {
        pos,
        radius: radius.max(0.35),
        progress: progress.clamp(0.0, 1.0),
        kind,
        primary_color,
        core_color,
    }
}

/// Constructs a penetrating [`RenderFlameStream`] fire cone from `start` to `end` scaled by a
/// [`WeaponVisualProto`].
#[must_use]
pub fn flame_cone_from_weapon_visual(
    start: [f32; 2],
    end: [f32; 2],
    intensity: f32,
    seed: f32,
    visual: &WeaponVisualProto,
) -> RenderFlameStream {
    let len = (end[0] - start[0]).hypot(end[1] - start[1]);
    let width_hint = visual.trail_width.to_f32().clamp(0.15, 1.2);
    let spread = (len * 0.20 + width_hint * 1.4).clamp(0.65, 2.25);
    RenderFlameStream {
        start,
        end,
        spread,
        intensity: intensity.clamp(0.0, 1.2),
        seed,
    }
}

/// Maps [`TerrainKind`] to its compact shader integer code (`0..=8`).
#[must_use]
pub const fn terrain_kind_code(kind: TerrainKind) -> u8 {
    match kind {
        TerrainKind::IndustrialFloor => 0,
        TerrainKind::AshSand => 1,
        TerrainKind::DeepWater => 2,
        TerrainKind::ShallowWater => 3,
        TerrainKind::MegastructureCliff => 4,
        TerrainKind::MoltenSlag => 5,
        TerrainKind::AcidSwamp => 6,
        TerrainKind::Bridge => 7,
        TerrainKind::ResourceNode => 8,
    }
}

/// Maps [`WeaponVisualStyle`] to its compact shader integer code (`0..=8`).
#[must_use]
pub const fn weapon_style_code(style: WeaponVisualStyle) -> u8 {
    match style {
        WeaponVisualStyle::KineticTracer => 0,
        WeaponVisualStyle::RailgunSlug => 1,
        WeaponVisualStyle::PlasmaBolt => 2,
        WeaponVisualStyle::LaserBeam => 3,
        WeaponVisualStyle::IonArc => 4,
        WeaponVisualStyle::MissilePlume => 5,
        WeaponVisualStyle::ArtilleryShell => 6,
        WeaponVisualStyle::ThermonuclearWarhead => 7,
        WeaponVisualStyle::FlakBurst => 8,
    }
}

/// Maps [`StrategicIcon`] to its compact shader integer code (`0..=13`).
#[must_use]
pub const fn strategic_icon_code(icon: StrategicIcon) -> u8 {
    match icon {
        StrategicIcon::Infantry => 0,
        StrategicIcon::Tank => 1,
        StrategicIcon::Artillery => 2,
        StrategicIcon::AntiAir => 3,
        StrategicIcon::AirFighter => 4,
        StrategicIcon::AirBomber => 5,
        StrategicIcon::NavalSurface => 6,
        StrategicIcon::Submarine => 7,
        StrategicIcon::Builder => 8,
        StrategicIcon::Factory => 9,
        StrategicIcon::Resource => 10,
        StrategicIcon::Defense => 11,
        StrategicIcon::Nuclear => 12,
        StrategicIcon::Experimental => 13,
    }
}

/// Maps [`MoveDomain`] to a numeric code for shaders (`0..=4`).
#[must_use]
pub const fn move_domain_code(domain: MoveDomain) -> u8 {
    match domain {
        MoveDomain::Land => 0,
        MoveDomain::Naval => 1,
        MoveDomain::Hover => 2,
        MoveDomain::Amphibious => 3,
        MoveDomain::Air => 4,
    }
}

/// GPU frame-wide uniform block (`192` bytes, `16`-byte aligned for WGSL `uniform`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FrameUniforms {
    /// `[camera_center_x, camera_center_y, camera_zoom, strategic_blend]`.
    pub camera: [f32; 4],
    /// `[viewport_w, viewport_h, time_secs, fx_intensity]`.
    pub viewport_time: [f32; 4],
    /// `[map_width, map_height, tile_size, biome_id]`.
    pub map_info: [f32; 4],
    /// `[fog_width, fog_height, fog_cell_size, fog_enabled]`.
    pub fog_info: [f32; 4],
    /// Active biome palette colors (`7 * vec4<f32>`).
    pub biome: BiomeGpuUniforms,
    /// `[accent_cyan_r, accent_cyan_g, accent_cyan_b, low_fx_flag]`.
    pub hud_accent: [f32; 4],
}

impl FrameUniforms {
    /// Serializes this uniform block into an exact `192`-byte little-endian array (zero `unsafe`).
    #[must_use]
    pub fn to_bytes(&self) -> [u8; FRAME_UNIFORMS_BYTES] {
        let mut out = [0_u8; FRAME_UNIFORMS_BYTES];
        let vecs: [[f32; 4]; 12] = [
            self.camera,
            self.viewport_time,
            self.map_info,
            self.fog_info,
            self.biome.surface_base,
            self.biome.surface_alt,
            self.biome.grid_line,
            self.biome.hazard_accent,
            self.biome.ambient_glow,
            self.biome.fog_tint,
            self.biome.liquid_tint,
            self.hud_accent,
        ];
        for (vi, v) in vecs.iter().enumerate() {
            for (ci, &val) in v.iter().enumerate() {
                let offset = (vi * 4 + ci) * 4;
                out[offset..offset + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        out
    }
}

/// Single `80`-byte instanced quad primitive consumed by `instanced.wgsl` and `software.rs`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GpuInstance {
    /// `[world_x, world_y, half_width, half_height]`.
    pub transform: [f32; 4],
    /// `[cos_angle, sin_angle, kind as f32, subkind as f32]`.
    pub rot_kind: [f32; 4],
    /// Primary RGBA color (gunmetal hull, glow tint, bar fill, or icon backing).
    pub color_primary: [f32; 4],
    /// Accent RGBA. Hulls use the fourth component for the packed motion word.
    pub color_accent: [f32; 4],
    /// General per-kind shader parameters.
    pub params: [f32; 4],
}

impl GpuInstance {
    /// Appends this `80`-byte little-endian instance record into `dst` (zero `unsafe`).
    pub fn push_bytes(&self, dst: &mut Vec<u8>) {
        for v in [
            self.transform,
            self.rot_kind,
            self.color_primary,
            self.color_accent,
            self.params,
        ] {
            for val in v {
                dst.extend_from_slice(&val.to_le_bytes());
            }
        }
    }

    /// Returns the numeric `InstanceKind`.
    #[must_use]
    pub fn kind(&self) -> u8 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            self.rot_kind[2].clamp(0.0, 255.0).round() as u8
        }
    }

    /// Returns the numeric subkind.
    #[must_use]
    pub fn subkind(&self) -> u8 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            self.rot_kind[3].clamp(0.0, 255.0).round() as u8
        }
    }
}

/// Contiguous instance ranges representing every draw batch in a prepared frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchRanges {
    /// Flat ground-level landmark decals/props (`Crater`, `SnowDrift`, `MarshReeds`,
    /// `BridgePiling`) rendered strictly beneath wrecks, shadows, wakes, and walker legs (alpha).
    pub ground_props_alpha: Range<u32>,
    /// Wrecks, ground scorch decals, wakes, foundation pads, walker legs, and drop shadows (alpha).
    pub ground_alpha: Range<u32>,
    /// Elevated/tall map landmark props: boulders, ruins, bunkers, vents, trees, mountain peaks (alpha).
    pub map_props_alpha: Range<u32>,
    /// Hover glow rings, exhaust trails, and engine blooms (additive blended).
    pub underlay_additive: Range<u32>,
    /// Unified domain/altitude-sorted fog ghosts + unit hulls + attached turrets & rotors (alpha).
    pub unit_hulls: Range<u32>,
    /// Structure pulse cores, muzzle flashes, ordnance bolts, beams, flames, work beams (additive).
    pub ordnance_additive: Range<u32>,
    /// Pulsing hex energy shields, nuke shockwaves, anti-nuke intercepts (additive blended).
    pub shields_shockwaves: Range<u32>,
    /// Previously sighted ordinary shells, composited above fog without their shadows.
    pub seen_shells: Range<u32>,
    /// Tactical flank ghost routes, AA threat rings, brackets, bars, rally lines, radar blips (alpha).
    pub overlays_alpha: Range<u32>,
    /// Zoomed-out strategic neon tactical icons (alpha blended).
    pub strategic_icons: Range<u32>,
}

impl BatchRanges {
    /// Returns whether `ground_props_alpha`, `ground_alpha`, and `map_props_alpha` form a single
    /// contiguous range in `PreparedFrame::instances` that submits as one instanced alpha draw call.
    #[must_use]
    pub const fn ground_and_props_contiguous(&self) -> bool {
        self.ground_props_alpha.end == self.ground_alpha.start
            && self.ground_alpha.end == self.map_props_alpha.start
    }

    /// Returns the coalesced range spanning `ground_props_alpha`, `ground_alpha`, and
    /// `map_props_alpha` in exact Z-order (`ground_props -> ground_alpha -> elevated_props`).
    #[must_use]
    pub const fn ground_and_props_range(&self) -> Range<u32> {
        self.ground_props_alpha.start..self.map_props_alpha.end
    }

    /// Counts how many instanced draw calls are non-empty.
    #[must_use]
    pub fn non_empty_count(&self) -> u32 {
        let mut count = 0_u32;
        if self.ground_and_props_contiguous() {
            let combined = self.ground_and_props_range();
            if combined.end > combined.start {
                count += 1;
            }
        } else {
            for r in [
                &self.ground_props_alpha,
                &self.ground_alpha,
                &self.map_props_alpha,
            ] {
                if r.end > r.start {
                    count += 1;
                }
            }
        }
        let ranges = [
            &self.underlay_additive,
            &self.unit_hulls,
            &self.ordnance_additive,
            &self.shields_shockwaves,
            &self.seen_shells,
            &self.overlays_alpha,
            &self.strategic_icons,
        ];
        for r in ranges {
            if r.end > r.start {
                count += 1;
            }
        }
        count
    }
}

/// Complete CPU-prepared instanced frame ready for submission to `wgpu` or software fallback.
#[derive(Clone, Debug)]
pub struct PreparedFrame {
    /// Viewport width in pixels.
    pub viewport_width: u32,
    /// Viewport height in pixels.
    pub viewport_height: u32,
    /// Frame uniforms block.
    pub uniforms: FrameUniforms,
    /// Terrain tile texture width (at least 1).
    pub terrain_width: u32,
    /// Terrain tile texture height (at least 1).
    pub terrain_height: u32,
    /// Row-major terrain codes (`0..=8`), shared zero-copy from the static terrain pack cache.
    pub terrain_codes: Arc<[u8]>,
    /// Row-major visual elevation tiers (`0..=5`), shared zero-copy from the static terrain pack cache.
    pub terrain_elevation: Arc<[u8]>,
    /// Row-major visual road/pad mask (`0..=2`), shared zero-copy from the static terrain pack cache.
    pub terrain_roads: Arc<[u8]>,
    /// Packed `Rgba8Uint` GPU terrain texels (`4` bytes per tile: `[code, elev, road, meta]`),
    /// shared zero-copy from the static terrain pack cache.
    pub terrain_rgba: Arc<[u8]>,
    /// Deterministic `128`-bit fingerprint of the static terrain grid (`(h1, h2)`),
    /// used by [`crate::CyberpunkRenderer`] to skip redundant per-frame `queue.write_texture` uploads.
    pub terrain_fingerprint: (u64, u64),
    /// Fog visibility texture width (at least 1).
    pub fog_width: u32,
    /// Fog visibility texture height (at least 1).
    pub fog_height: u32,
    /// Row-major `R8Unorm` fog values (`0` = shroud, `128` = explored, `255` = visible).
    pub fog_texels: Vec<u8>,
    /// Whether the fog-of-war pass should execute.
    pub has_fog: bool,
    /// Single unified array of all GPU instances for this frame.
    pub instances: Vec<GpuInstance>,
    /// Contiguous draw batch ranges into `instances`.
    pub ranges: BatchRanges,
    /// Total draw calls required to render this frame (Terrain + instanced batches + Fog).
    pub draw_calls: u32,
    /// Estimated total resident GPU VRAM in bytes.
    pub vram_estimate_bytes: u64,
}

impl PreparedFrame {
    /// Serializes all [`GpuInstance`] entries into `out` (clearing `out` first while preserving
    /// its heap capacity to avoid per-frame staging reallocations at `144 Hz+`).
    pub fn write_instance_bytes_into(&self, out: &mut Vec<u8>) {
        out.clear();
        let needed = self.instances.len() * GPU_INSTANCE_BYTES;
        if out.capacity() < needed {
            out.reserve(needed - out.len());
        }
        for inst in &self.instances {
            inst.push_bytes(out);
        }
    }

    /// Serializes all [`GpuInstance`] entries into a tightly packed little-endian byte buffer.
    #[must_use]
    pub fn instance_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.instances.len() * GPU_INSTANCE_BYTES);
        self.write_instance_bytes_into(&mut bytes);
        bytes
    }

    /// Validates that this prepared frame respects [`PERF_BUDGETS`].
    #[must_use]
    pub fn within_budgets(&self) -> bool {
        let max_vram_bytes = u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024;
        self.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame
            && self.vram_estimate_bytes < max_vram_bytes
    }
}

/// Prepares a [`PreparedFrame`] from a [`RenderSnapshot`] for the target viewport dimensions,
/// using the currently active bespoke cyberpunk [`UnitAtlas`].
#[must_use]
pub fn prepare_frame(
    snapshot: &RenderSnapshot,
    viewport_width: u32,
    viewport_height: u32,
) -> PreparedFrame {
    let atlas = active_unit_atlas();
    prepare_frame_with_atlas::<std::collections::hash_map::RandomState>(
        snapshot,
        None,
        &atlas,
        viewport_width,
        viewport_height,
    )
}

/// Prepares a [`PreparedFrame`] using explicit per-unit `code_name` slugs resolved against
/// the currently active bespoke cyberpunk [`UnitAtlas`].
#[must_use]
pub fn prepare_frame_with_unit_names<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    unit_code_names: &HashMap<UnitId, String, S>,
    viewport_width: u32,
    viewport_height: u32,
) -> PreparedFrame {
    let atlas = active_unit_atlas();
    prepare_frame_with_atlas(
        snapshot,
        Some(unit_code_names),
        &atlas,
        viewport_width,
        viewport_height,
    )
}

/// Prepares a [`PreparedFrame`] against an explicit [`UnitAtlas`] (e.g. one with custom
/// community-modded units registered via [`UnitAtlas::register_custom_unit`]).
#[must_use]
pub fn prepare_frame_with_atlas<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    atlas: &UnitAtlas,
    viewport_width: u32,
    viewport_height: u32,
) -> PreparedFrame {
    prepare_frame_with_wreck_hulls(
        snapshot,
        unit_code_names,
        &[],
        atlas,
        viewport_width,
        viewport_height,
    )
}

/// Optional override for a wreck's snapshot identity. Prefer names across atlas reloads.
#[derive(Clone, Copy, Debug)]
pub enum WreckHull<'a> {
    CodeName(&'a str),
    Tile(u8),
}

impl RenderWreck {
    /// Resolve only registered hulls. Turret masks and stale mod IDs must never
    /// be interpreted as chassis.
    #[must_use]
    pub fn resolve_hull<'a>(
        &self,
        atlas: &'a UnitAtlas,
        source: Option<WreckHull<'_>>,
    ) -> Option<&'a UnitSpriteEntry> {
        match source {
            Some(WreckHull::CodeName(name)) => atlas.entry_by_slug(name),
            Some(WreckHull::Tile(tile)) => atlas
                .entries
                .iter()
                .find(|entry| entry.chassis_tile == tile),
            None => None,
        }
        .or_else(|| {
            self.code_name
                .as_deref()
                .and_then(|name| atlas.entry_by_slug(name))
        })
        .or_else(|| atlas.chassis_entry(self.chassis_shape))
    }
}

/// Apply optional overrides in snapshot wreck order, *before* culling. Unresolved
/// overrides fall back to the snapshot name, then the original chassis shape.
/// No position-based or previous-frame matching across players or replays.
#[must_use]
pub fn prepare_frame_with_wreck_hulls<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    wreck_hulls: &[Option<WreckHull<'_>>],
    atlas: &UnitAtlas,
    viewport_width: u32,
    viewport_height: u32,
) -> PreparedFrame {
    prepare_frame_internal(
        snapshot,
        None,
        unit_code_names,
        wreck_hulls,
        atlas,
        viewport_width,
        viewport_height,
        None,
    )
}

/// Prepares a [`PreparedFrame`] reusing an `Arc`-shared [`SharedMapStatic`] and its precomputed
/// terrain fingerprint (zero per-frame terrain re-hashing and zero static map cloning).
#[must_use]
pub fn prepare_frame_with_shared_map(
    snapshot: &RenderSnapshot,
    shared_map: &SharedMapStatic,
    atlas: &UnitAtlas,
    viewport_width: u32,
    viewport_height: u32,
) -> PreparedFrame {
    prepare_frame_internal::<std::collections::hash_map::RandomState>(
        snapshot,
        Some(shared_map),
        None,
        &[],
        atlas,
        viewport_width,
        viewport_height,
        None,
    )
}

/// Prepares a frame with a viewer's transport slots and projectile draw history.
/// The caller supplies the same viewer-filtered snapshot used to update the history.
#[must_use]
pub fn prepare_frame_with_presentation(
    snapshot: &RenderSnapshot,
    atlas: &UnitAtlas,
    width: u32,
    height: u32,
    viewer: TeamId,
    presentation: &ViewerPresentation,
) -> PreparedFrame {
    prepare_frame_internal::<std::collections::hash_map::RandomState>(
        snapshot,
        None,
        None,
        &[],
        atlas,
        width,
        height,
        Some((viewer, presentation)),
    )
}

/// Prepares a viewer-filtered frame while reusing an immutable [`SharedMapStatic`] cache so
/// `144 Hz` live presentation skips per-frame full-map terrain re-hashing (`RND-006`).
#[must_use]
pub fn prepare_frame_with_presentation_and_shared_map(
    snapshot: &RenderSnapshot,
    shared_map: &SharedMapStatic,
    atlas: &UnitAtlas,
    width: u32,
    height: u32,
    viewer: TeamId,
    presentation: &ViewerPresentation,
) -> PreparedFrame {
    prepare_frame_internal::<std::collections::hash_map::RandomState>(
        snapshot,
        Some(shared_map),
        None,
        &[],
        atlas,
        width,
        height,
        Some((viewer, presentation)),
    )
}

type Presentation<'a> = Option<(TeamId, &'a ViewerPresentation)>;

/// Zero-allocation borrowed view over static map geometry, populated from [`SharedMapStatic`]
/// when supplied or from [`RenderSnapshot`] otherwise so `prepare_frame_with_shared_map`
/// produces bit-identical output even on stripped per-frame snapshots.
struct StaticMapView<'a> {
    map_width: u32,
    map_height: u32,
    tile_size: f32,
    biome: rw_types::BiomeKind,
    terrain: &'a [TerrainKind],
    visual_material: &'a [u8],
    props: &'a [RenderMapProp],
}

impl<'a> StaticMapView<'a> {
    fn from_snapshot(snapshot: &'a RenderSnapshot) -> Self {
        Self {
            map_width: snapshot.map_width,
            map_height: snapshot.map_height,
            tile_size: snapshot.tile_size,
            biome: snapshot.biome,
            terrain: &snapshot.terrain,
            visual_material: &snapshot.visual_material,
            props: &snapshot.props,
        }
    }

    fn from_shared(shared: &'a SharedMapStatic) -> Self {
        Self {
            map_width: shared.map_width,
            map_height: shared.map_height,
            tile_size: shared.tile_size,
            biome: shared.biome,
            terrain: &shared.terrain,
            visual_material: &shared.visual_material,
            props: &shared.props,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_frame_internal<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    shared_map: Option<&SharedMapStatic>,
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    wreck_hulls: &[Option<WreckHull<'_>>],
    atlas: &UnitAtlas,
    viewport_width: u32,
    viewport_height: u32,
    presentation: Presentation<'_>,
) -> PreparedFrame {
    let vp_w = viewport_width.max(1);
    let vp_h = viewport_height.max(1);
    let dpi_scale = snapshot.safe_dpi_scale();
    #[allow(clippy::cast_precision_loss)]
    let physical_viewport = [vp_w as f32, vp_h as f32];
    let logical_viewport = [
        physical_viewport[0] / dpi_scale,
        physical_viewport[1] / dpi_scale,
    ];
    let logical_zoom = snapshot.camera.safe_zoom();
    let strategic_blend = snapshot.camera.strategic_blend();
    let low_fx = snapshot.quality == RenderQuality::LowFx;

    let bounds = snapshot.camera.visible_world_bounds(logical_viewport);
    let cull_margin = (48.0 / logical_zoom).max(6.0);

    let static_map = shared_map.map_or_else(
        || StaticMapView::from_snapshot(snapshot),
        StaticMapView::from_shared,
    );
    let terrain_pack = if let Some(shared) = shared_map {
        pack_terrain_shared(shared)
    } else {
        pack_terrain_cached(snapshot)
    };
    let terrain_width = terrain_pack.width;
    let terrain_height = terrain_pack.height;
    let terrain_fingerprint = terrain_pack.fingerprint;
    let (fog_width, fog_height, fog_texels, has_fog) = pack_fog(snapshot);
    let uniforms = build_uniforms(
        snapshot,
        &static_map,
        physical_viewport,
        dpi_scale,
        (terrain_width, terrain_height),
        (fog_width, fog_height, has_fog),
    );

    let (instances, ranges) = build_instance_batches(
        snapshot,
        &static_map,
        presentation,
        unit_code_names,
        wreck_hulls,
        atlas,
        bounds,
        cull_margin,
        logical_zoom,
        strategic_blend,
        low_fx,
    );

    let draw_calls = 1 + u32::from(has_fog) + ranges.non_empty_count();
    let vram_estimate_bytes = estimate_vram_bytes(
        vp_w,
        vp_h,
        terrain_pack.rgba.len(),
        fog_texels.len(),
        instances.len(),
    );

    PreparedFrame {
        viewport_width: vp_w,
        viewport_height: vp_h,
        uniforms,
        terrain_width,
        terrain_height,
        terrain_codes: Arc::clone(&terrain_pack.codes),
        terrain_elevation: Arc::clone(&terrain_pack.elevation),
        terrain_roads: Arc::clone(&terrain_pack.roads),
        terrain_rgba: Arc::clone(&terrain_pack.rgba),
        terrain_fingerprint,
        fog_width,
        fog_height,
        fog_texels,
        has_fog,
        instances,
        ranges,
        draw_calls,
        vram_estimate_bytes,
    }
}

#[inline]
const fn finite_time(t: f32) -> f32 {
    if t.is_finite() { t } else { 0.0 }
}

#[inline]
const fn finite_tile_size(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v.max(0.25)
    } else {
        1.0
    }
}

#[inline]
const fn finite_nonneg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
const fn finite_clamp(v: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        fallback
    }
}

fn build_uniforms(
    snapshot: &RenderSnapshot,
    static_map: &StaticMapView<'_>,
    physical_viewport: [f32; 2],
    dpi_scale: f32,
    terrain_dims: (u32, u32),
    fog_dims: (u32, u32, bool),
) -> FrameUniforms {
    let low_fx = snapshot.quality == RenderQuality::LowFx;
    let fx_intensity = if low_fx { 0.55 } else { 1.0 };
    let accent_cyan = CYBERPUNK_HUD.accent_cyan.to_f32_array();
    let physical_zoom = snapshot.camera.safe_zoom() * dpi_scale;
    let cam_x = if snapshot.camera.center[0].is_finite() {
        snapshot.camera.center[0]
    } else {
        0.0
    };
    let cam_y = if snapshot.camera.center[1].is_finite() {
        snapshot.camera.center[1]
    } else {
        0.0
    };
    let safe_time = finite_time(snapshot.time_secs);
    let safe_tile_size = finite_tile_size(static_map.tile_size);
    let safe_fog_cell_size = snapshot
        .fog
        .as_ref()
        .map_or(safe_tile_size, |f| finite_tile_size(f.cell_size));
    #[allow(clippy::cast_precision_loss)]
    FrameUniforms {
        camera: [
            cam_x,
            cam_y,
            physical_zoom,
            snapshot.camera.strategic_blend(),
        ],
        viewport_time: [
            physical_viewport[0],
            physical_viewport[1],
            safe_time,
            fx_intensity,
        ],
        map_info: [
            terrain_dims.0 as f32,
            terrain_dims.1 as f32,
            safe_tile_size,
            f32::from(biome_code(static_map.biome)),
        ],
        fog_info: [
            fog_dims.0 as f32,
            fog_dims.1 as f32,
            safe_fog_cell_size,
            if fog_dims.2 { 1.0 } else { 0.0 },
        ],
        biome: BiomeGpuUniforms::from(static_map.biome.palette()),
        hud_accent: [
            accent_cyan[0],
            accent_cyan[1],
            accent_cyan[2],
            if low_fx { 1.0 } else { 0.0 },
        ],
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_instance_batches<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    static_map: &StaticMapView<'_>,
    presentation: Presentation<'_>,
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    wreck_hulls: &[Option<WreckHull<'_>>],
    atlas: &UnitAtlas,
    bounds: [f32; 4],
    cull_margin: f32,
    zoom: f32,
    strategic_blend: f32,
    low_fx: bool,
) -> (Vec<GpuInstance>, BatchRanges) {
    let estimated_cap = snapshot.units.len() * 3
        + snapshot.fog_ghosts.len()
        + static_map.props.len()
        + snapshot.trees.len()
        + snapshot.projectiles.len() * 2
        + snapshot.beams.len()
        + snapshot.shields.len()
        + snapshot.wrecks.len()
        + snapshot.explosions.len()
        + snapshot.range_rings.len()
        + 128;
    let mut instances = Vec::with_capacity(estimated_cap);
    let mut ranges = BatchRanges::default();

    ranges.ground_props_alpha.start = next_index(&instances);
    push_map_props_filtered(
        snapshot,
        static_map,
        bounds,
        cull_margin,
        strategic_blend,
        true,
        &mut instances,
    );
    push_destructible_trees(
        snapshot,
        static_map,
        bounds,
        cull_margin,
        strategic_blend,
        true,
        &mut instances,
    );
    ranges.ground_props_alpha.end = next_index(&instances);

    ranges.ground_alpha.start = next_index(&instances);
    push_ground_alpha(
        snapshot,
        static_map,
        unit_code_names,
        wreck_hulls,
        atlas,
        bounds,
        cull_margin,
        strategic_blend,
        low_fx,
        &mut instances,
    );
    ranges.ground_alpha.end = next_index(&instances);

    ranges.map_props_alpha.start = next_index(&instances);
    push_map_props_filtered(
        snapshot,
        static_map,
        bounds,
        cull_margin,
        strategic_blend,
        false,
        &mut instances,
    );
    push_destructible_trees(
        snapshot,
        static_map,
        bounds,
        cull_margin,
        strategic_blend,
        false,
        &mut instances,
    );
    ranges.map_props_alpha.end = next_index(&instances);

    ranges.underlay_additive.start = next_index(&instances);
    push_underlay_additive(
        snapshot,
        bounds,
        cull_margin,
        strategic_blend,
        low_fx,
        &mut instances,
    );
    ranges.underlay_additive.end = next_index(&instances);

    ranges.unit_hulls.start = next_index(&instances);
    if strategic_blend < 0.99 {
        push_fog_ghosts(
            snapshot,
            static_map,
            atlas,
            bounds,
            cull_margin,
            1.0 - strategic_blend,
            &mut instances,
        );
        push_units_sorted(
            snapshot,
            static_map,
            unit_code_names,
            atlas,
            bounds,
            cull_margin,
            1.0 - strategic_blend,
            &mut instances,
        );
    }
    ranges.unit_hulls.end = next_index(&instances);

    ranges.ordnance_additive.start = next_index(&instances);
    push_ordnance_and_beams(
        snapshot,
        static_map,
        presentation,
        unit_code_names,
        atlas,
        bounds,
        cull_margin,
        zoom,
        strategic_blend,
        low_fx,
        &mut instances,
    );
    ranges.ordnance_additive.end = next_index(&instances);

    ranges.shields_shockwaves.start = next_index(&instances);
    push_shields_and_explosions(snapshot, bounds, cull_margin, low_fx, &mut instances);
    ranges.shields_shockwaves.end = next_index(&instances);

    ranges.seen_shells.start = next_index(&instances);
    let safe_time = finite_time(snapshot.time_secs);
    if let Some((viewer, state)) = presentation.filter(|_| snapshot.fog.is_some()) {
        for shot in &snapshot.projectiles {
            if state.above_fog(viewer, shot)
                && in_bounds(shot.pos, shot.radius + 2.5, bounds, cull_margin)
            {
                push_projectile_instance(shot, 1.6 / zoom, safe_time, &mut instances);
            }
        }
    }
    ranges.seen_shells.end = next_index(&instances);

    ranges.overlays_alpha.start = next_index(&instances);
    push_tactical_overlays(
        snapshot,
        static_map,
        presentation,
        unit_code_names,
        atlas,
        bounds,
        cull_margin,
        zoom,
        strategic_blend,
        &mut instances,
    );
    ranges.overlays_alpha.end = next_index(&instances);

    ranges.strategic_icons.start = next_index(&instances);
    if strategic_blend > 0.01 {
        push_strategic_icons(
            snapshot,
            bounds,
            cull_margin,
            zoom,
            strategic_blend,
            &mut instances,
        );
    }
    ranges.strategic_icons.end = next_index(&instances);

    (instances, ranges)
}

/// Grow the instance buffer in 640 KiB chunks to leave room for the mip chains.
/// Use the same allocation granularity for small offscreen frames and budget checks.
pub(crate) fn instance_capacity(count: usize) -> usize {
    count
        .max(1)
        .checked_next_multiple_of(8192)
        .unwrap_or(usize::MAX)
}

/// Estimates GPU memory for both render targets, terrain, fog, all five levels of
/// both sprite atlases, instance buffers and pipelines.
#[must_use]
pub fn estimate_vram_bytes(
    viewport_width: u32,
    viewport_height: u32,
    terrain_bytes: usize,
    fog_bytes: usize,
    instance_count: usize,
) -> u64 {
    estimate_resident_bytes(
        viewport_width,
        viewport_height,
        terrain_bytes as u64,
        fog_bytes as u64,
        (instance_capacity(instance_count) as u64).saturating_mul(GPU_INSTANCE_BYTES as u64),
        true,
    )
}

pub(crate) fn estimate_resident_bytes(
    viewport_width: u32,
    viewport_height: u32,
    terrain_bytes: u64,
    fog_bytes: u64,
    instance_buf_bytes: u64,
    scene_loaded: bool,
) -> u64 {
    let framebuffer_bytes = u64::from(viewport_width)
        .saturating_mul(u64::from(viewport_height))
        .saturating_mul(4)
        .saturating_mul(2);
    let mut texture_bytes = terrain_bytes.saturating_add(fog_bytes);
    if scene_loaded {
        texture_bytes = texture_bytes
            .saturating_add(resident_bytes(ATLAS_VRAM_BYTES))
            .saturating_add(resident_bytes(PROP_ATLAS_VRAM_BYTES));
    }
    let static_pipeline_bytes: u64 = 4_500_000;
    framebuffer_bytes
        .saturating_add(texture_bytes)
        .saturating_add(instance_buf_bytes)
        .saturating_add(static_pipeline_bytes)
}

fn next_index(instances: &[GpuInstance]) -> u32 {
    u32::try_from(instances.len()).unwrap_or(u32::MAX)
}

const fn biome_code(biome: rw_types::BiomeKind) -> u8 {
    match biome {
        rw_types::BiomeKind::NeonRidge => 0,
        rw_types::BiomeKind::AshDesert => 1,
        rw_types::BiomeKind::SlagCaldera => 2,
        rw_types::BiomeKind::AcidWetlands => 3,
        rw_types::BiomeKind::DarkArchipelago => 4,
        rw_types::BiomeKind::ToxicHighlands => 5,
    }
}

#[derive(Clone, Debug)]
struct CachedTerrainPack {
    fingerprint: (u64, u64),
    width: u32,
    height: u32,
    codes: Arc<[u8]>,
    elevation: Arc<[u8]>,
    roads: Arc<[u8]>,
    rgba: Arc<[u8]>,
}

const MAX_TERRAIN_CACHE_ENTRIES: usize = 16;

static TERRAIN_PACK_CACHE: OnceLock<RwLock<Vec<Arc<CachedTerrainPack>>>> = OnceLock::new();
static TERRAIN_CACHE_HITS: AtomicU64 = AtomicU64::new(0);

/// Returns the total number of static terrain pack cache hits since process start.
#[must_use]
pub fn terrain_pack_cache_hits() -> u64 {
    TERRAIN_CACHE_HITS.load(Ordering::Relaxed)
}

#[inline]
fn mix_u64_128(h1: &mut u64, h2: &mut u64, v: u64) {
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    const ALT_PRIME: u64 = 0xbf58_476d_1ce4_e5b9;
    *h1 = (*h1 ^ v).wrapping_mul(FNV_PRIME);
    *h2 = (h2.rotate_left(13) ^ v.wrapping_mul(ALT_PRIME)).wrapping_mul(FNV_PRIME);
}

fn hash_bytes_chunked_128(h1: &mut u64, h2: &mut u64, bytes: &[u8]) {
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        mix_u64_128(h1, h2, u64::from_le_bytes(chunk));
    }
    if !rem.is_empty() {
        let mut tail = [0_u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        let word = u64::from_le_bytes(tail) ^ ((rem.len() as u64) << 56);
        mix_u64_128(h1, h2, word);
    }
}

/// Computes a fast, exact, deterministic `128`-bit fingerprint `(h1, h2)` over the static terrain
/// grid dimensions, biome, tile kinds, elevation, and road mask using 8-tile word chunking.
#[must_use]
pub fn compute_terrain_fingerprint(snapshot: &RenderSnapshot) -> (u64, u64) {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const ALT_OFFSET: u64 = 0x9e37_79b9_7f4a_7c15;
    const SEP_ELEVATION: u64 = 0x517c_c1b7_2722_0a95;
    const SEP_ROADS: u64 = 0x94d0_49bb_1331_11eb;

    let mut h1 = FNV_OFFSET;
    let mut h2 = ALT_OFFSET;

    let map_w = snapshot.map_width.max(1);
    let map_h = snapshot.map_height.max(1);
    let total = (map_w as usize).saturating_mul(map_h as usize);
    let t_len = snapshot.terrain.len().min(total);
    let e_len = snapshot.elevation.len().min(total);
    let r_len = snapshot.road_mask.len().min(total);

    mix_u64_128(
        &mut h1,
        &mut h2,
        (u64::from(map_w) << 32) | u64::from(map_h),
    );
    mix_u64_128(&mut h1, &mut h2, u64::from(biome_code(snapshot.biome)));
    mix_u64_128(&mut h1, &mut h2, t_len as u64);
    mix_u64_128(&mut h1, &mut h2, e_len as u64);
    mix_u64_128(&mut h1, &mut h2, r_len as u64);

    let (t_chunks, t_rem) = snapshot.terrain[..t_len].as_chunks::<8>();
    for chunk in t_chunks {
        let word = u64::from_le_bytes([
            terrain_kind_code(chunk[0]),
            terrain_kind_code(chunk[1]),
            terrain_kind_code(chunk[2]),
            terrain_kind_code(chunk[3]),
            terrain_kind_code(chunk[4]),
            terrain_kind_code(chunk[5]),
            terrain_kind_code(chunk[6]),
            terrain_kind_code(chunk[7]),
        ]);
        mix_u64_128(&mut h1, &mut h2, word);
    }
    if !t_rem.is_empty() {
        let mut tail = [0_u8; 8];
        for (dst, &src) in tail.iter_mut().zip(t_rem.iter()) {
            *dst = terrain_kind_code(src);
        }
        let word = u64::from_le_bytes(tail) ^ ((t_rem.len() as u64) << 56);
        mix_u64_128(&mut h1, &mut h2, word);
    }

    mix_u64_128(&mut h1, &mut h2, SEP_ELEVATION);
    hash_bytes_chunked_128(&mut h1, &mut h2, &snapshot.elevation[..e_len]);

    mix_u64_128(&mut h1, &mut h2, SEP_ROADS);
    hash_bytes_chunked_128(&mut h1, &mut h2, &snapshot.road_mask[..r_len]);

    let sep_visual_mat: u64 = 0x564D_4154_3030_3037;
    let vm_len = snapshot.visual_material.len().min(total);
    mix_u64_128(&mut h1, &mut h2, sep_visual_mat);
    mix_u64_128(&mut h1, &mut h2, vm_len as u64);
    hash_bytes_chunked_128(&mut h1, &mut h2, &snapshot.visual_material[..vm_len]);

    (h1, h2)
}

fn pack_terrain_shared(shared: &SharedMapStatic) -> Arc<CachedTerrainPack> {
    pack_terrain_cached_with_fingerprint(
        shared.map_width,
        shared.map_height,
        shared.biome,
        &shared.terrain,
        &shared.elevation,
        &shared.road_mask,
        &shared.visual_material,
        shared.fingerprint,
    )
}

fn pack_terrain_cached(snapshot: &RenderSnapshot) -> Arc<CachedTerrainPack> {
    let fingerprint = compute_terrain_fingerprint(snapshot);
    pack_terrain_cached_with_fingerprint(
        snapshot.map_width,
        snapshot.map_height,
        snapshot.biome,
        &snapshot.terrain,
        &snapshot.elevation,
        &snapshot.road_mask,
        &snapshot.visual_material,
        fingerprint,
    )
}

#[allow(clippy::too_many_arguments)]
fn pack_terrain_cached_with_fingerprint(
    map_width: u32,
    map_height: u32,
    biome: rw_types::BiomeKind,
    terrain: &[TerrainKind],
    elevation_in: &[u8],
    road_mask_in: &[u8],
    visual_material_in: &[u8],
    fingerprint: (u64, u64),
) -> Arc<CachedTerrainPack> {
    let map_w = map_width.max(1);
    let map_h = map_height.max(1);
    let cache_lock = TERRAIN_PACK_CACHE.get_or_init(|| RwLock::new(Vec::new()));

    let lookup = |entries: &[Arc<CachedTerrainPack>]| {
        entries.iter().rev().find_map(|entry| {
            if entry.fingerprint == fingerprint && entry.width == map_w && entry.height == map_h {
                Some(Arc::clone(entry))
            } else {
                None
            }
        })
    };
    let cached_hit = match cache_lock.read() {
        Ok(guard) => lookup(&guard),
        Err(poisoned) => lookup(&poisoned.into_inner()),
    };

    if let Some(hit) = cached_hit {
        TERRAIN_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
        return hit;
    }

    let (w, h, codes, elevation, roads, rgba) = pack_terrain_slices(
        map_w,
        map_h,
        biome,
        terrain,
        elevation_in,
        road_mask_in,
        visual_material_in,
    );
    let packed = Arc::new(CachedTerrainPack {
        fingerprint,
        width: w,
        height: h,
        codes: Arc::from(codes),
        elevation: Arc::from(elevation),
        roads: Arc::from(roads),
        rgba: Arc::from(rgba),
    });
    let insert = |entries: &mut Vec<Arc<CachedTerrainPack>>| {
        if let Some(pos) = entries.iter().position(|entry| {
            entry.fingerprint == fingerprint && entry.width == w && entry.height == h
        }) {
            entries.remove(pos);
        } else if entries.len() >= MAX_TERRAIN_CACHE_ENTRIES {
            entries.remove(0);
        }
        entries.push(Arc::clone(&packed));
    };
    match cache_lock.write() {
        Ok(mut guard) => insert(&mut guard),
        Err(poisoned) => insert(&mut poisoned.into_inner()),
    }

    packed
}

#[allow(clippy::too_many_lines)]
fn pack_terrain_slices(
    map_width: u32,
    map_height: u32,
    biome: rw_types::BiomeKind,
    terrain_in: &[TerrainKind],
    elevation_in: &[u8],
    road_mask_in: &[u8],
    visual_material_in: &[u8],
) -> (u32, u32, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let map_w = map_width.max(1);
    let map_h = map_height.max(1);
    let wu = map_w as usize;
    let hu = map_h as usize;
    let total = wu.saturating_mul(hu);
    let mut codes = Vec::with_capacity(total);
    if terrain_in.len() >= total {
        for &t in &terrain_in[..total] {
            codes.push(terrain_kind_code(t));
        }
    } else {
        for &t in terrain_in {
            codes.push(terrain_kind_code(t));
        }
        codes.resize(total, terrain_kind_code(TerrainKind::IndustrialFloor));
    }

    let elevation: Vec<u8> = if elevation_in.len() >= total {
        elevation_in[..total].iter().map(|&e| e.min(5)).collect()
    } else {
        let mut derived = vec![3_u8; total];
        for y in 0..hu {
            for x in 0..wu {
                let idx = y * wu + x;
                let code = codes[idx];
                let mut elev = match code {
                    2 | 5 => 0,
                    3 | 6 => 1,
                    1 => 2,
                    4 => 4,
                    _ => 3,
                };
                if code == 4 {
                    let left = x > 0 && codes[idx - 1] == 4;
                    let right = x + 1 < wu && codes[idx + 1] == 4;
                    let up = y > 0 && codes[idx - wu] == 4;
                    let down = y + 1 < hu && codes[idx + wu] == 4;
                    if left && right && up && down {
                        elev = 5;
                    }
                }
                derived[idx] = elev;
            }
        }
        derived
    };

    let roads: Vec<u8> = if road_mask_in.len() >= total {
        road_mask_in[..total].iter().map(|&r| r.min(2)).collect()
    } else {
        vec![0_u8; total]
    };

    let mut meta = vec![0_u8; total];

    // 1. Precompute 3×3 Gaussian-smoothed cliff density strictly from `MegastructureCliff` (`code == 4`)
    //    for all non-bridge tiles so walkable high-ground plateaus NEVER render as rock cliff walls
    //    and diagonal cliffs smooth organically without 1-tile square staircases.
    let cliff_at = |ix: isize, iy: isize| -> f32 {
        let cx = ix
            .clamp(0, wu.saturating_sub(1).cast_signed())
            .cast_unsigned();
        let cy = iy
            .clamp(0, hu.saturating_sub(1).cast_signed())
            .cast_unsigned();
        if codes[cy * wu + cx] == 4 { 1.0 } else { 0.0 }
    };
    for y in 0..hu {
        let yi = y.cast_signed();
        for x in 0..wu {
            let idx = y * wu + x;
            if codes[idx] == 7 {
                continue;
            }
            let xi = x.cast_signed();
            let gauss = cliff_at(xi - 1, yi - 1)
                + 2.0 * cliff_at(xi, yi - 1)
                + cliff_at(xi + 1, yi - 1)
                + 2.0 * cliff_at(xi - 1, yi)
                + 4.0 * cliff_at(xi, yi)
                + 2.0 * cliff_at(xi + 1, yi)
                + cliff_at(xi - 1, yi + 1)
                + 2.0 * cliff_at(xi, yi + 1)
                + cliff_at(xi + 1, yi + 1);
            let self_c = if codes[idx] == 4 { 1.0_f32 } else { 0.0 };
            let density = (self_c * 0.42 + (gauss / 16.0) * 0.58).clamp(0.0, 1.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                meta[idx] = (density * 255.0).round() as u8;
            }
        }
    }

    // 2. Precompute connected-component Lava vs Water bridge classification + true bridge traffic
    //    axis + single true centerline & outer guardrails for every `Bridge` (`code == 7`) tile.
    let vmat_at = |idx: usize| -> u8 { visual_material_in.get(idx).copied().unwrap_or(0) & 0x3F };
    let mut bridge_ice_vmat = vec![false; total];
    let mut visited = vec![false; total];
    let mut component = Vec::new();
    let mut queue = VecDeque::new();
    for start_y in 0..hu {
        for start_x in 0..wu {
            let start_idx = start_y * wu + start_x;
            if codes[start_idx] != 7 || visited[start_idx] {
                continue;
            }
            component.clear();
            queue.clear();
            visited[start_idx] = true;
            queue.push_back((start_x, start_y));
            let mut lava_adj = 0_u32;
            let mut water_adj = 0_u32;
            let mut ice_adj = 0_u32;

            while let Some((cx, cy)) = queue.pop_front() {
                component.push((cx, cy));
                for (dx, dy) in [(-1_isize, 0_isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx.cast_signed() + dx;
                    let ny = cy.cast_signed() + dy;
                    if nx < 0 || ny < 0 || nx >= wu.cast_signed() || ny >= hu.cast_signed() {
                        continue;
                    }
                    let ux = nx.cast_unsigned();
                    let uy = ny.cast_unsigned();
                    let nidx = uy * wu + ux;
                    match codes[nidx] {
                        7 if !visited[nidx] => {
                            visited[nidx] = true;
                            queue.push_back((ux, uy));
                        }
                        5 if vmat_at(nidx) == 1 => ice_adj = ice_adj.saturating_add(1),
                        5 => lava_adj = lava_adj.saturating_add(1),
                        2 | 3 => water_adj = water_adj.saturating_add(1),
                        _ if vmat_at(nidx) == 1 => ice_adj = ice_adj.saturating_add(1),
                        _ => {}
                    }
                }
            }

            let is_ice_bridge = lava_adj == 0 && water_adj == 0 && ice_adj > 0;
            let medium_flag = if lava_adj > 0 && lava_adj >= water_adj {
                BRIDGE_FLAG_LAVA
            } else if water_adj > 0 {
                BRIDGE_FLAG_WATER
            } else if is_ice_bridge {
                0
            } else if biome == rw_types::BiomeKind::SlagCaldera {
                BRIDGE_FLAG_LAVA
            } else {
                0
            };

            let tile_at_clamped = |ix: isize, iy: isize| -> (u8, u8) {
                if ix < 0 || iy < 0 || ix >= wu.cast_signed() || iy >= hu.cast_signed() {
                    return (0, 0);
                }
                let idx = iy.cast_unsigned() * wu + ix.cast_unsigned();
                (codes[idx], vmat_at(idx))
            };
            let is_hazard = |(c, vm): (u8, u8)| -> bool {
                if vm == 1 {
                    return true;
                }
                if c == 6 && vm == 3 {
                    return false;
                }
                matches!(c, 2 | 3 | 5 | 6)
            };
            let is_land = |tile: (u8, u8)| !is_hazard(tile) && tile.0 != 7;

            for &(bx, by) in &component {
                let bxi = bx.cast_signed();
                let byi = by.cast_signed();

                // Measure contiguous horizontal & vertical bridge spans through (bx, by).
                let mut x0 = bxi;
                while x0 > 0 && tile_at_clamped(x0 - 1, byi).0 == 7 {
                    x0 -= 1;
                }
                let mut x1 = bxi;
                while x1 + 1 < wu.cast_signed() && tile_at_clamped(x1 + 1, byi).0 == 7 {
                    x1 += 1;
                }
                let mut y0 = byi;
                while y0 > 0 && tile_at_clamped(bxi, y0 - 1).0 == 7 {
                    y0 -= 1;
                }
                let mut y1 = byi;
                while y1 + 1 < hu.cast_signed() && tile_at_clamped(bxi, y1 + 1).0 == 7 {
                    y1 += 1;
                }

                let left_end = tile_at_clamped(x0 - 1, byi);
                let right_end = tile_at_clamped(x1 + 1, byi);
                let top_end = tile_at_clamped(bxi, y0 - 1);
                let bot_end = tile_at_clamped(bxi, y1 + 1);

                let horiz_score = i32::from(is_hazard(top_end)) * 2
                    + i32::from(is_hazard(bot_end)) * 2
                    + i32::from(is_land(left_end)) * 2
                    + i32::from(is_land(right_end)) * 2;
                let vert_score = i32::from(is_hazard(left_end)) * 2
                    + i32::from(is_hazard(right_end)) * 2
                    + i32::from(is_land(top_end)) * 2
                    + i32::from(is_land(bot_end)) * 2;

                let h_len = x1 - x0 + 1;
                let v_len = y1 - y0 + 1;
                let is_vertical = if vert_score == horiz_score {
                    v_len > h_len
                } else {
                    vert_score > horiz_score
                };

                let mut flags = medium_flag;
                if is_vertical {
                    flags |= BRIDGE_FLAG_VERTICAL;
                }

                // True single centerline along the geometric middle of the bridge cross-section.
                let (width, pos_in_width, top_nbr, bot_nbr) = if is_vertical {
                    (
                        h_len,
                        bxi - x0,
                        tile_at_clamped(bxi - 1, byi),
                        tile_at_clamped(bxi + 1, byi),
                    )
                } else {
                    (
                        v_len,
                        byi - y0,
                        tile_at_clamped(bxi, byi - 1),
                        tile_at_clamped(bxi, byi + 1),
                    )
                };

                if width <= 8 {
                    if width % 2 == 1 {
                        if pos_in_width == width / 2 {
                            flags |= BRIDGE_FLAG_CENTER_MID;
                        }
                    } else if pos_in_width == width / 2 - 1 {
                        flags |= BRIDGE_FLAG_CENTER_BOT_EDGE;
                    } else if pos_in_width == width / 2 {
                        flags |= BRIDGE_FLAG_CENTER_TOP_EDGE;
                    }
                }

                if is_hazard(top_nbr) {
                    flags |= BRIDGE_FLAG_TOP_RAIL;
                }
                if is_hazard(bot_nbr) {
                    flags |= BRIDGE_FLAG_BOT_RAIL;
                }

                let idx = by * wu + bx;
                meta[idx] = flags;
                if is_ice_bridge {
                    bridge_ice_vmat[idx] = true;
                }
            }
        }
    }

    let mut rgba = Vec::with_capacity(total.saturating_mul(4));
    for idx in 0..total {
        let road_bits = roads[idx] & 0x03;
        let vmat_bits = if bridge_ice_vmat[idx] {
            1
        } else {
            vmat_at(idx)
        };
        rgba.push(codes[idx]);
        rgba.push(elevation[idx]);
        rgba.push(road_bits | (vmat_bits << 2));
        rgba.push(meta[idx]);
    }

    (map_w, map_h, codes, elevation, roads, rgba)
}

fn prop_base_half_extent(kind: RenderPropKind) -> f32 {
    match kind {
        RenderPropKind::MountainPeak => 1.35,
        RenderPropKind::RockOutcrop | RenderPropKind::ConcreteBunker => 0.92,
        RenderPropKind::BroadleafTree
        | RenderPropKind::PalmTree
        | RenderPropKind::RuinWall
        | RenderPropKind::SnowDrift => 0.88,
        RenderPropKind::PineTree
        | RenderPropKind::DeadTree
        | RenderPropKind::Crater
        | RenderPropKind::IceSpire
        | RenderPropKind::LavaVent => 0.82,
        RenderPropKind::Boulder | RenderPropKind::MarshReeds | RenderPropKind::BridgePiling => 0.68,
    }
}

const fn prop_sort_layer(kind: RenderPropKind) -> u8 {
    match kind {
        RenderPropKind::Crater
        | RenderPropKind::SnowDrift
        | RenderPropKind::MarshReeds
        | RenderPropKind::BridgePiling => 0,
        RenderPropKind::Boulder
        | RenderPropKind::RockOutcrop
        | RenderPropKind::RuinWall
        | RenderPropKind::ConcreteBunker
        | RenderPropKind::LavaVent
        | RenderPropKind::IceSpire => 1,
        RenderPropKind::MountainPeak
        | RenderPropKind::PineTree
        | RenderPropKind::BroadleafTree
        | RenderPropKind::PalmTree
        | RenderPropKind::DeadTree => 2,
    }
}

fn prop_biome_tint(kind: RenderPropKind, biome: rw_types::BiomeKind) -> [f32; 3] {
    use rw_types::BiomeKind;
    // Note: MountainPeak uses dedicated per-biome sculpted tiles in `PropAtlas`, so it falls through
    // to `[1.0, 1.0, 1.0]` without muddy double-tinting.
    match (kind, biome) {
        (RenderPropKind::PineTree, BiomeKind::ToxicHighlands) => [0.84, 0.96, 1.00],
        (RenderPropKind::BroadleafTree, BiomeKind::DarkArchipelago) => [0.92, 1.04, 0.88],
        (RenderPropKind::BroadleafTree, BiomeKind::AcidWetlands) => [0.84, 0.88, 0.72],
        (RenderPropKind::Boulder | RenderPropKind::RockOutcrop, BiomeKind::AshDesert) => {
            [1.14, 0.92, 0.68]
        }
        (RenderPropKind::Boulder | RenderPropKind::RockOutcrop, BiomeKind::SlagCaldera) => {
            [0.58, 0.50, 0.48]
        }
        (RenderPropKind::Boulder | RenderPropKind::RockOutcrop, BiomeKind::ToxicHighlands) => {
            [0.92, 1.02, 1.12]
        }
        (RenderPropKind::Boulder | RenderPropKind::RockOutcrop, BiomeKind::AcidWetlands) => {
            [0.82, 0.90, 0.76]
        }
        (RenderPropKind::Crater, BiomeKind::AshDesert) => [1.16, 0.98, 0.76],
        (RenderPropKind::Crater, BiomeKind::ToxicHighlands) => [0.88, 0.96, 1.06],
        _ => [1.0, 1.0, 1.0],
    }
}

fn is_prop_near_lava(static_map: &StaticMapView<'_>, pos: [f32; 2]) -> bool {
    if static_map.terrain.is_empty() || static_map.map_width == 0 || static_map.map_height == 0 {
        return static_map.biome == rw_types::BiomeKind::SlagCaldera;
    }
    let tile_size = finite_tile_size(static_map.tile_size);
    #[allow(clippy::cast_possible_truncation)]
    let tx = (pos[0] / tile_size).floor() as i32;
    #[allow(clippy::cast_possible_truncation)]
    let ty = (pos[1] / tile_size).floor() as i32;
    let mut found_lava = false;
    let mut found_water = false;
    for dy in -2_i32..=2 {
        for dx in -2_i32..=2 {
            let nx = tx + dx;
            let ny = ty + dy;
            if nx < 0 || ny < 0 {
                continue;
            }
            let ux = u32::try_from(nx).unwrap_or(u32::MAX);
            let uy = u32::try_from(ny).unwrap_or(u32::MAX);
            if ux >= static_map.map_width || uy >= static_map.map_height {
                continue;
            }
            let idx = (uy as usize)
                .saturating_mul(static_map.map_width as usize)
                .saturating_add(ux as usize);
            let vmat = static_map.visual_material.get(idx).copied().unwrap_or(0);
            match static_map.terrain.get(idx).copied() {
                Some(TerrainKind::MoltenSlag) if vmat != 1 => found_lava = true,
                Some(TerrainKind::DeepWater | TerrainKind::ShallowWater) => found_water = true,
                Some(TerrainKind::AcidSwamp) if vmat != 3 => found_water = true,
                _ => {}
            }
        }
    }
    found_lava || (static_map.biome == rw_types::BiomeKind::SlagCaldera && !found_water)
}

const fn is_flat_ground_prop(kind: RenderPropKind) -> bool {
    prop_sort_layer(kind) == 0
}

fn push_map_props_filtered(
    snapshot: &RenderSnapshot,
    static_map: &StaticMapView<'_>,
    bounds: [f32; 4],
    margin: f32,
    strategic_blend: f32,
    flat_ground_only: bool,
    out: &mut Vec<GpuInstance>,
) {
    if static_map.props.is_empty() {
        return;
    }
    // Smoothly fade props out in Strategic Zoom when units are on the battlefield so tactical
    // icons stay razor-sharp; keep props crisp on pure map overview / contact-sheet renders.
    let prop_alpha = if snapshot.units.is_empty() {
        0.92
    } else {
        (1.0 - strategic_blend).clamp(0.0, 1.0)
    };
    if prop_alpha <= 0.02 {
        return;
    }

    let tile_size = finite_tile_size(static_map.tile_size);
    let safe_time = finite_time(snapshot.time_secs);
    let mut visible: Vec<&RenderMapProp> = Vec::new();
    for prop in static_map.props {
        if is_flat_ground_prop(prop.kind) != flat_ground_only {
            continue;
        }
        let half =
            prop_base_half_extent(prop.kind) * finite_clamp(prop.scale, 0.4, 2.5, 1.0) * tile_size;
        if in_bounds(prop.pos, half, bounds, margin) {
            visible.push(prop);
        }
    }
    // Sort by layer tier (ground decals -> rocks/structures -> canopies/peaks), then top-to-bottom Y.
    visible.sort_by(|a, b| {
        prop_sort_layer(a.kind)
            .cmp(&prop_sort_layer(b.kind))
            .then_with(|| a.pos[1].total_cmp(&b.pos[1]))
            .then_with(|| a.pos[0].total_cmp(&b.pos[0]))
    });

    for prop in visible {
        let half =
            prop_base_half_extent(prop.kind) * finite_clamp(prop.scale, 0.4, 2.5, 1.0) * tile_size;
        let near_lava =
            prop.kind == RenderPropKind::BridgePiling && is_prop_near_lava(static_map, prop.pos);
        let tile_idx =
            prop_tile_index_for_biome(prop.kind, prop.variant, static_map.biome, near_lava);
        let mut tint = prop_biome_tint(prop.kind, static_map.biome);
        if prop.kind == RenderPropKind::MountainPeak {
            let v_shift = 0.94 + f32::from(prop.variant % 4) * 0.04;
            tint = [
                (tint[0] * v_shift).clamp(0.0, 1.15),
                (tint[1] * v_shift).clamp(0.0, 1.15),
                (tint[2] * v_shift).clamp(0.0, 1.15),
            ];
        }
        // Subtle deterministic angle jitter ONLY on non-shadow-sensitive ground decals;
        // keep elevated props upright (1, 0) so NW lighting & SE drop-shadows stay 100% consistent!
        let (cos_a, sin_a) = if matches!(
            prop.kind,
            RenderPropKind::Crater | RenderPropKind::MarshReeds
        ) {
            let ang = f32::from(prop.variant) * 1.17;
            let (s, c) = ang.sin_cos();
            (c, s)
        } else {
            (1.0, 0.0)
        };
        out.push(GpuInstance {
            transform: [prop.pos[0], prop.pos[1], half, half],
            rot_kind: [cos_a, sin_a, f32::from(KIND_MAP_PROP), f32::from(tile_idx)],
            color_primary: [tint[0], tint[1], tint[2], prop_alpha],
            color_accent: [0.0, 0.0, 0.0, 0.0],
            params: [f32::from(prop.kind.as_u8()), safe_time, 0.0, 0.0],
        });
    }
}

/// Emits live destructible simulation trees (`MAP-005`) into either the flat ground layer
/// (felled logs rotated along `fall_angle_rad` so units drive over them) or the elevated
/// canopy layer (standing trunks with family & variant art).
fn push_destructible_trees(
    snapshot: &RenderSnapshot,
    static_map: &StaticMapView<'_>,
    bounds: [f32; 4],
    margin: f32,
    strategic_blend: f32,
    felled_only: bool,
    out: &mut Vec<GpuInstance>,
) {
    if snapshot.trees.is_empty() {
        return;
    }
    let tree_alpha = if snapshot.units.is_empty() {
        0.95
    } else {
        (1.0 - strategic_blend).clamp(0.0, 1.0)
    };
    if tree_alpha <= 0.02 {
        return;
    }

    let tile_size = finite_tile_size(static_map.tile_size);
    let safe_time = finite_time(snapshot.time_secs);
    let mut visible: Vec<&RenderTree> = Vec::new();
    for tree in &snapshot.trees {
        if tree.felled != felled_only {
            continue;
        }
        let half = 0.92 * tile_size;
        if in_bounds(tree.pos, half, bounds, margin) {
            visible.push(tree);
        }
    }
    visible.sort_by(|a, b| {
        a.pos[1]
            .total_cmp(&b.pos[1])
            .then_with(|| a.pos[0].total_cmp(&b.pos[0]))
    });

    for tree in visible {
        let kind = match tree.tree_type {
            0 => RenderPropKind::PalmTree,
            2 => RenderPropKind::PineTree,
            _ => RenderPropKind::BroadleafTree,
        };
        let variant = tree.sub_type % 4;
        let tile_idx = prop_tile_index_for_biome(kind, variant, static_map.biome, false);
        let mut tint = match tree.tree_type {
            2 => [0.84, 0.96, 1.00],
            0 => [0.98, 1.02, 0.92],
            _ => prop_biome_tint(kind, static_map.biome),
        };
        let scale = 0.88 + f32::from(tree.sub_type % 5) * 0.04;
        if tree.felled {
            // Felled log: flattened silhouette rotated along the push/fall vector on the ground pass.
            tint = [tint[0] * 0.56, tint[1] * 0.50, tint[2] * 0.42];
            let (sin_a, cos_a) = finite_sin_cos(tree.fall_angle_rad);
            let half_x = 0.78 * scale * tile_size;
            let half_y = 0.34 * scale * tile_size;
            out.push(GpuInstance {
                transform: [tree.pos[0], tree.pos[1], half_x, half_y],
                rot_kind: [cos_a, sin_a, f32::from(KIND_MAP_PROP), f32::from(tile_idx)],
                color_primary: [tint[0], tint[1], tint[2], tree_alpha * 0.82],
                color_accent: [0.0, 0.0, 0.0, 0.0],
                params: [f32::from(kind.as_u8()), safe_time, 1.0, 0.0],
            });
        } else {
            let half = prop_base_half_extent(kind) * scale * tile_size;
            out.push(GpuInstance {
                transform: [tree.pos[0], tree.pos[1], half, half],
                rot_kind: [1.0, 0.0, f32::from(KIND_MAP_PROP), f32::from(tile_idx)],
                color_primary: [tint[0], tint[1], tint[2], tree_alpha],
                color_accent: [0.0, 0.0, 0.0, 0.0],
                params: [f32::from(kind.as_u8()), safe_time, 0.0, 0.0],
            });
        }
    }
}

fn pack_fog(snapshot: &RenderSnapshot) -> (u32, u32, Vec<u8>, bool) {
    let Some(fog) = &snapshot.fog else {
        return (1, 1, vec![255], false);
    };
    let w = fog.width.max(1);
    let h = fog.height.max(1);
    let wu = w as usize;
    let hu = h as usize;
    let total = wu.saturating_mul(hu);

    // Accept client-side temporally interpolated `fog_smooth` directly when its dimensions match;
    // otherwise quantize discrete `FogVisibility` cells (`0` = shroud, `128` = explored, `255` = visible).
    let raw: Cow<'_, [u8]> = if let Some(smooth) = snapshot
        .fog_smooth
        .as_ref()
        .filter(|cells| cells.len() == total)
    {
        Cow::Borrowed(smooth.as_slice())
    } else {
        let mut buf = Vec::with_capacity(total);
        for idx in 0..total {
            let v = fog.cells.get(idx).copied().unwrap_or(2);
            buf.push(match v {
                0 => 0,
                1 => 128,
                _ => 255,
            });
        }
        Cow::Owned(buf)
    };

    // Apply a 3×3 tent blur kernel (`[1,2,1; 2,4,2; 1,2,1] / 16`) across explored/visible borders
    // so circular sight edges are silky-smooth without stair-stepped blocks, while strictly keeping
    // pure unexplored cells (`center == 0`) at `0` so zero light bleeds into unexplored shroud.
    let mut texels = Vec::with_capacity(total);
    let max_x = wu.saturating_sub(1);
    let max_y = hu.saturating_sub(1);
    let read = |row_off: usize, col: usize| -> u32 {
        u32::from(raw.get(row_off + col).copied().unwrap_or(0))
    };
    for y in 0..hu {
        let ym = y.saturating_sub(1) * wu;
        let y0 = y * wu;
        let yp = (y + 1).min(max_y) * wu;
        for x in 0..wu {
            let c = read(y0, x);
            if c == 0 {
                texels.push(0);
                continue;
            }
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(max_x);
            let sum = c * 4
                + (read(y0, xm) + read(y0, xp) + read(ym, x) + read(yp, x)) * 2
                + read(ym, xm)
                + read(ym, xp)
                + read(yp, xm)
                + read(yp, xp);
            #[allow(clippy::cast_possible_truncation)]
            let blurred = ((sum + 8) >> 4).min(255) as u8;
            texels.push(blurred);
        }
    }
    (w, h, texels, true)
}

fn in_bounds(pos: [f32; 2], radius: f32, bounds: [f32; 4], margin: f32) -> bool {
    if !pos[0].is_finite()
        || !pos[1].is_finite()
        || !radius.is_finite()
        || radius < 0.0
        || !margin.is_finite()
    {
        return false;
    }
    let pad = radius + margin;
    pos[0] >= bounds[0] - pad
        && pos[0] <= bounds[2] + pad
        && pos[1] >= bounds[1] - pad
        && pos[1] <= bounds[3] + pad
}

fn is_water_tile_at(static_map: &StaticMapView<'_>, pos: [f32; 2]) -> bool {
    if static_map.terrain.is_empty() || static_map.map_width == 0 || static_map.map_height == 0 {
        return false;
    }
    let tile_size = finite_tile_size(static_map.tile_size);
    #[allow(clippy::cast_possible_truncation)]
    let tx = (pos[0] / tile_size).floor() as i32;
    #[allow(clippy::cast_possible_truncation)]
    let ty = (pos[1] / tile_size).floor() as i32;
    if tx < 0 || ty < 0 {
        return false;
    }
    let ux = u32::try_from(tx).unwrap_or(u32::MAX);
    let uy = u32::try_from(ty).unwrap_or(u32::MAX);
    if ux >= static_map.map_width || uy >= static_map.map_height {
        return false;
    }
    let idx = (uy as usize)
        .saturating_mul(static_map.map_width as usize)
        .saturating_add(ux as usize);
    matches!(
        static_map.terrain.get(idx).copied(),
        Some(TerrainKind::DeepWater | TerrainKind::ShallowWater | TerrainKind::AcidSwamp)
    )
}

fn unit_in_water(static_map: &StaticMapView<'_>, unit: &RenderUnit) -> bool {
    if unit.in_water {
        return true;
    }
    match unit.domain {
        MoveDomain::Naval => true,
        MoveDomain::Hover | MoveDomain::Amphibious => is_water_tile_at(static_map, unit.pos),
        MoveDomain::Land | MoveDomain::Air => false,
    }
}

#[inline]
fn finite_sin_cos(angle: f32) -> (f32, f32) {
    if angle.is_finite() {
        angle.sin_cos()
    } else {
        (0.0, 1.0)
    }
}

fn multi_legged(unit: &RenderUnit) -> bool {
    unit.chassis_shape == ChassisShape::Spider
}

fn unit_walker_motion(unit: &RenderUnit) -> (bool, f32) {
    let walker = unit.is_walker || multi_legged(unit);
    let altitude = if unit.altitude.is_finite() {
        unit.altitude
    } else {
        0.0
    };
    if !walker
        || unit.domain == MoveDomain::Air
        || altitude >= 0.25
        || unit.is_submerged
        || unit.is_deployed
    {
        return (false, 0.0);
    }
    let moving = if unit.speed > 0.05 || unit.walk_phase_rad.abs() > 1e-4 {
        1.0
    } else {
        0.0
    };
    (true, moving)
}

fn unit_visual_pose(unit: &RenderUnit) -> ([f32; 2], f32) {
    let (is_walker, stride_amp) = unit_walker_motion(unit);
    let walk_phase = if unit.walk_phase_rad.is_finite() {
        unit.walk_phase_rad
    } else {
        0.0
    };
    let bob_y = if is_walker && stride_amp > 0.0 {
        (walk_phase * 2.0).sin().abs() * unit.radius * 0.08 * stride_amp
    } else {
        0.0
    };
    let sway = if is_walker && stride_amp > 0.0 {
        walk_phase.sin() * 0.065 * stride_amp
    } else {
        0.0
    };
    let heading = if unit.heading.is_finite() {
        unit.heading
    } else {
        0.0
    };
    let altitude = finite_nonneg(unit.altitude);
    (
        [unit.pos[0], unit.pos[1] - altitude * 0.35 - bob_y],
        heading + sway,
    )
}

/// Buildings are grid-aligned even when the simulation supplies a firing heading.
/// Apply half-tile corrections in world axes, never in the turret's local frame.
fn building_transform(pos: [f32; 2], entry: &UnitSpriteEntry, tile_size: f32) -> Option<[f32; 4]> {
    let ([width, height], [dx, dy]) = entry.resolved_building_rect()?;
    let tile = finite_tile_size(tile_size);
    Some([
        pos[0] + dx * tile,
        pos[1] + dy * tile,
        width * tile * 0.5,
        height * tile * 0.5,
    ])
}

/// World size is already baked into the occupied rectangle or prototype radius.
/// Reapplying `visual.scale` here would separate a hull from its foundations or mounts.
fn hull_pose(unit: &RenderUnit, entry: &UnitSpriteEntry, tile_size: f32) -> ([f32; 4], f32) {
    if let Some(rect) = building_transform(unit.pos, entry, tile_size) {
        return (rect, 0.);
    }
    let (pos, heading) = unit_visual_pose(unit);
    let radius = unit.radius * 1.28;
    ([pos[0], pos[1], radius, radius], heading)
}

fn is_ground_structure(unit: &RenderUnit) -> bool {
    if !unit.is_structure && short_unit_code(unit.code_name.trim()) == "mobile_turret" {
        return false;
    }
    unit.is_structure
        || matches!(
            unit.chassis_shape,
            ChassisShape::Factory
                | ChassisShape::Extractor
                | ChassisShape::Turret
                | ChassisShape::NukeSilo
        )
}

fn effective_air_altitude(unit: &RenderUnit) -> f32 {
    let altitude = finite_nonneg(unit.altitude);
    if unit.domain != MoveDomain::Air {
        return altitude;
    }
    if altitude > 0.15 {
        return altitude.clamp(0.65, 3.6);
    }
    match unit.chassis_shape {
        ChassisShape::Bomber | ChassisShape::Experimental => 2.35,
        ChassisShape::Fighter => 2.05,
        ChassisShape::Transport => 1.65,
        _ => 1.30,
    }
}

fn is_dry_dust_terrain(static_map: &StaticMapView<'_>, pos: [f32; 2]) -> bool {
    if !matches!(
        static_map.biome,
        rw_types::BiomeKind::NeonRidge | rw_types::BiomeKind::AshDesert
    ) {
        return false;
    }
    if static_map.terrain.is_empty() || static_map.map_width == 0 || static_map.map_height == 0 {
        return true;
    }
    let tile_size = finite_tile_size(static_map.tile_size);
    #[allow(clippy::cast_possible_truncation)]
    let tx = (pos[0] / tile_size).floor() as i32;
    #[allow(clippy::cast_possible_truncation)]
    let ty = (pos[1] / tile_size).floor() as i32;
    if tx < 0 || ty < 0 {
        return false;
    }
    let ux = u32::try_from(tx).unwrap_or(u32::MAX);
    let uy = u32::try_from(ty).unwrap_or(u32::MAX);
    if ux >= static_map.map_width || uy >= static_map.map_height {
        return false;
    }
    let idx = (uy as usize)
        .saturating_mul(static_map.map_width as usize)
        .saturating_add(ux as usize);
    matches!(
        static_map.terrain.get(idx).copied(),
        Some(TerrainKind::IndustrialFloor | TerrainKind::AshSand)
    )
}

fn push_building_shadow(
    unit: &RenderUnit,
    entry: &UnitSpriteEntry,
    tile_size: f32,
    footprint: Option<[f32; 4]>,
    on_water: bool,
    detail_alpha: f32,
    out: &mut Vec<GpuInstance>,
) {
    let extent = unit.radius * 1.28;
    let [x, y, w, h] = footprint.unwrap_or([unit.pos[0], unit.pos[1], extent, extent]);
    // NW light. Towers stand well above a low wall or floating quay.
    let tile = finite_tile_size(tile_size);
    let height = match entry.code_name.as_str() {
        "wall_v" => 0.18,
        "sea_factory_t1" | "sea_factory_t2" => 0.32,
        "watch_tower_t1" | "watch_tower_t2" => 1.65,
        "laboratory" | "experimental_factory" | "command_center" => 1.35,
        "nuke_launcher" | "anti_nuke_defense" => 1.12,
        _ => 0.55 * w.min(h) / tile,
    };
    let build = if unit.build_frac.is_finite() {
        unit.build_frac.clamp(0., 1.)
    } else {
        1.
    };
    let height = height * tile * (0.28 + 0.72 * build);
    let (sin, cos) = if footprint.is_some() {
        (0., 1.)
    } else {
        finite_sin_cos(unit.heading)
    };
    out.push(GpuInstance {
        transform: [x + height * 0.46, y + height * 0.58, w, h],
        rot_kind: [
            cos,
            sin,
            f32::from(KIND_SHADOW_GLOW),
            f32::from(SUB_DROP_SHADOW),
        ],
        color_primary: [0.01, 0.02, 0.04, 0.47 * detail_alpha],
        color_accent: [0.; 4],
        params: [
            height,
            f32::from(entry.chassis_tile),
            0.032 + height * 0.018,
            0.,
        ],
    });
    if !on_water && !entry.code_name.starts_with("sea_factory_") {
        let shape_mode = match unit.chassis_shape {
            ChassisShape::Turret => 1.0_f32,
            ChassisShape::Extractor => 2.0_f32,
            ChassisShape::NukeSilo => 3.0_f32,
            _ => 0.0_f32,
        };
        let pad_extent = unit.radius * 1.46;
        let accent = effective_unit_team_color(unit).to_f32_array();
        let pad = footprint.map_or([x, y, pad_extent, pad_extent], |[x, y, w, h]| {
            let max_pad = tile * 0.5;
            if entry.code_name.starts_with("extractor_") {
                [x, y, max_pad, max_pad]
            } else {
                [x, y, w, h]
            }
        });
        out.push(GpuInstance {
            transform: pad,
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_SHADOW_GLOW),
                f32::from(SUB_FOUNDATION_PAD),
            ],
            color_primary: [0.34, 0.37, 0.40, 0.94 * detail_alpha],
            color_accent: [accent[0], accent[1], accent[2], 0.30 * detail_alpha],
            params: [shape_mode, unit.radius, detail_alpha, 0.0],
        });
    }
}

fn air_bank(unit: &RenderUnit) -> f32 {
    if unit.domain == MoveDomain::Air && unit.bank_angle.is_finite() {
        unit.bank_angle.clamp(-1.0, 1.0)
    } else {
        0.
    }
}

fn push_air_shadow(
    unit: &RenderUnit,
    entry: &UnitSpriteEntry,
    detail_alpha: f32,
    out: &mut Vec<GpuInstance>,
) {
    let (sin_a, cos_a) = finite_sin_cos(unit.heading);
    let air_h = effective_air_altitude(unit);
    let bank = air_bank(unit);
    let bank_y_scale = 1.0 - bank.abs() * 0.34;
    let off_x = 0.72 * air_h + 0.24 * unit.radius;
    let off_y = 0.88 * air_h + 0.28 * unit.radius;
    let scale_mul = (1.06 - air_h * 0.055).clamp(0.84, 1.04);
    let extent = unit.radius * 1.28 * scale_mul;
    let shadow_alpha = (0.44 - air_h * 0.032).clamp(0.30, 0.44) * detail_alpha;
    let softness = (0.038 + air_h * 0.016).clamp(0.035, 0.095);
    out.push(GpuInstance {
        transform: [
            unit.pos[0] + off_x,
            unit.pos[1] + off_y,
            extent,
            extent * bank_y_scale,
        ],
        rot_kind: [
            cos_a,
            sin_a,
            f32::from(KIND_SHADOW_GLOW),
            f32::from(SUB_DROP_SHADOW),
        ],
        color_primary: [0.02, 0.03, 0.05, shadow_alpha],
        color_accent: [0.0, 0.0, 0.0, 0.0],
        params: [air_h, f32::from(entry.chassis_tile), softness, 1.0],
    });
    let center = [unit.pos[0] + off_x, unit.pos[1] + off_y];
    let short = short_unit_code(&entry.code_name);
    let deck_layout = use_deck_layout(unit, entry);
    for (i, turret) in unit.turrets.iter().enumerate() {
        let Some(turret_tile) = resolve_turret_tile(short, i, turret, entry) else {
            continue;
        };
        let pose = resolve_turret_pose(
            short,
            unit,
            entry,
            [0.; 2],
            cos_a,
            sin_a,
            false,
            deck_layout,
            i,
            turret,
        );
        let r = pose.extent * scale_mul;
        out.push(GpuInstance {
            transform: [
                center[0] + pose.mount_pos[0] * scale_mul,
                center[1] + pose.mount_pos[1] * scale_mul,
                r,
                r,
            ],
            rot_kind: [
                pose.t_cos,
                pose.t_sin,
                f32::from(KIND_SHADOW_GLOW),
                f32::from(SUB_DROP_SHADOW),
            ],
            color_primary: [0.02, 0.03, 0.05, shadow_alpha * 0.72],
            color_accent: [0.; 4],
            params: [air_h, f32::from(turret_tile), softness, 1.],
        });
    }
    for_each_rotor(unit, entry, |[dx, dy, r], cos, sin| {
        // Two crossing pairs of soft blade shadows, locked to the live shaft angle.
        for (c, s) in [(cos, sin), (-sin, cos)] {
            out.push(GpuInstance {
                transform: [
                    center[0] + dx * scale_mul,
                    center[1] + dy * scale_mul,
                    r * scale_mul,
                    r * scale_mul * 0.14,
                ],
                rot_kind: [
                    c,
                    s,
                    f32::from(KIND_SHADOW_GLOW),
                    f32::from(SUB_DROP_SHADOW),
                ],
                color_primary: [0.02, 0.03, 0.05, shadow_alpha * 0.68],
                color_accent: [0.; 4],
                params: [air_h, -1., 0., 0.],
            });
        }
    });
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn push_ground_alpha<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    static_map: &StaticMapView<'_>,
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    wreck_hulls: &[Option<WreckHull<'_>>],
    atlas: &UnitAtlas,
    bounds: [f32; 4],
    margin: f32,
    strategic_blend: f32,
    low_fx: bool,
    out: &mut Vec<GpuInstance>,
) {
    let detail_alpha = 1.0 - strategic_blend;
    if detail_alpha <= 0.02 {
        return;
    }
    let safe_time = finite_time(snapshot.time_secs);

    for (idx, wreck) in snapshot.wrecks.iter().enumerate() {
        if !in_bounds(wreck.pos, wreck.radius * 1.8, bounds, margin) {
            continue;
        }
        let smoke = finite_clamp(wreck.smoke_intensity, 0.0, 2.0, 0.0);
        let entry = wreck.resolve_hull(atlas, wreck_hulls.get(idx).copied().flatten());
        let wreck_tile = entry.map_or(0, |e| e.chassis_tile);
        let rect = entry.and_then(|e| building_transform(wreck.pos, e, static_map.tile_size));
        let (sin_a, cos_a) = if rect.is_some() {
            (0., 1.)
        } else {
            finite_sin_cos(wreck.heading)
        };
        let [x, y, w, h] = rect.unwrap_or([
            wreck.pos[0],
            wreck.pos[1],
            wreck.radius * 1.24,
            wreck.radius * 1.24,
        ]);
        out.push(GpuInstance {
            transform: [x, y, w * 1.17, h * 1.17],
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_SHADOW_GLOW),
                f32::from(SUB_SCORCH_DECAL),
            ],
            color_primary: [0.03, 0.03, 0.04, 0.72 * detail_alpha],
            color_accent: [1.0, 0.36, 0.08, smoke * detail_alpha],
            params: [smoke, 0.0, 0.0, 0.0],
        });
        out.push(GpuInstance {
            transform: [x, y, w, h],
            rot_kind: [cos_a, sin_a, f32::from(KIND_WRECK), f32::from(wreck_tile)],
            color_primary: [0.09, 0.09, 0.11, 0.94 * detail_alpha],
            color_accent: [1.0, 0.34, 0.06, smoke * detail_alpha],
            params: [smoke, safe_time, 0.0, 0.0],
        });
        if !low_fx && smoke > 0.08 {
            out.push(GpuInstance {
                transform: [x + 0.12 * w, y - 0.31 * h, w * 1.09, h * 1.09],
                rot_kind: [
                    1.0,
                    0.0,
                    f32::from(KIND_SHADOW_GLOW),
                    f32::from(SUB_WRECK_SMOKE),
                ],
                color_primary: [0.07, 0.08, 0.10, 0.62 * smoke * detail_alpha],
                color_accent: [1.0, 0.44, 0.08, smoke * detail_alpha],
                params: [
                    smoke,
                    safe_time,
                    wreck.pos[0] * 0.37 + wreck.pos[1] * 0.71,
                    0.0,
                ],
            });
        }
    }

    // Parabolic artillery shell ground shadows so arcing trajectories read immediately.
    for proj in &snapshot.projectiles {
        let arc_h = finite_nonneg(proj.arc_height);
        if arc_h > 0.06 && in_bounds(proj.pos, proj.radius * 2.0, bounds, margin) {
            let shadow_r = (proj.radius * 1.8).clamp(0.18, 0.65);
            out.push(GpuInstance {
                transform: [proj.pos[0], proj.pos[1], shadow_r, shadow_r * 0.72],
                rot_kind: [
                    1.0,
                    0.0,
                    f32::from(KIND_SHADOW_GLOW),
                    f32::from(SUB_DROP_SHADOW),
                ],
                color_primary: [0.01, 0.02, 0.04, 0.46 * detail_alpha],
                color_accent: [0.0, 0.0, 0.0, 0.0],
                params: [arc_h, -1.0, 0.0, 0.0],
            });
        }
    }

    let mut ground_fx_emitted = 0_usize;
    let mut structural_fx_emitted = 0_usize;
    let max_ground_fx = if low_fx {
        MAX_GROUND_FX_LOW_FX
    } else {
        MAX_GROUND_FX_HIGH
    };

    // Standalone simulation-emitted water wakes and submarine dive/surface ripples.
    for wake in &snapshot.water_wakes {
        if ground_fx_emitted >= max_ground_fx
            || !wake.progress.is_finite()
            || wake.progress >= 1.0
            || !in_bounds(wake.pos, wake.radius * 2.4, bounds, margin)
        {
            continue;
        }
        push_water_wake_instance(wake, safe_time, detail_alpha, out);
        ground_fx_emitted += 1;
    }

    for unit in &snapshot.units {
        if !in_bounds(unit.pos, unit.radius * 2.6, bounds, margin) {
            continue;
        }
        let speed = finite_nonneg(unit.speed);
        let altitude = finite_nonneg(unit.altitude);
        let (sin_a, cos_a) = finite_sin_cos(unit.heading);

        // Water V-wakes for moving naval, hovercraft, and amphibious units over water.
        if ground_fx_emitted < max_ground_fx
            && !unit.is_submerged
            && unit_in_water(static_map, unit)
            && (speed > 0.12 || unit.trail_style == TrailStyle::IonWake)
        {
            let wake_len =
                (unit.radius * 2.6 + speed * 0.25).clamp(unit.radius * 2.0, unit.radius * 4.2);
            let wake_w = unit.radius * 1.75;
            let rear = [
                unit.pos[0] - cos_a * (unit.radius * 0.45 + wake_len * 0.40),
                unit.pos[1] - sin_a * (unit.radius * 0.45 + wake_len * 0.40),
            ];
            let intensity = (speed / 3.0).clamp(0.45, 1.0) * detail_alpha;
            out.push(GpuInstance {
                transform: [rear[0], rear[1], wake_len * 0.55, wake_w],
                rot_kind: [
                    cos_a,
                    sin_a,
                    f32::from(KIND_SHADOW_GLOW),
                    f32::from(SUB_WATER_WAKE),
                ],
                color_primary: [0.90, 0.98, 1.0, 0.86 * intensity],
                color_accent: [0.28, 0.88, 0.98, 0.72 * intensity],
                params: [safe_time, speed.max(1.0), unit.radius, 0.0],
            });
            ground_fx_emitted += 1;
        }

        // Expanding circular dive ripples for submerged submarines & Nautilus.
        if ground_fx_emitted < max_ground_fx && unit.is_submerged {
            let ripple_r = unit.radius * 2.15;
            out.push(GpuInstance {
                transform: [unit.pos[0], unit.pos[1], ripple_r, ripple_r],
                rot_kind: [
                    1.0,
                    0.0,
                    f32::from(KIND_SHADOW_GLOW),
                    f32::from(SUB_DIVE_RIPPLE),
                ],
                color_primary: [0.46, 0.92, 1.0, 0.78 * detail_alpha],
                color_accent: [0.88, 0.98, 1.0, 0.85 * detail_alpha],
                params: [
                    safe_time,
                    f32::from(u16::try_from(unit.id.index & 0xFF).unwrap_or(0)) * 0.17,
                    speed,
                    0.0,
                ],
            });
            ground_fx_emitted += 1;
        }

        // Grounded foundation skirt + tight SE ambient shadow under static land structures,
        // and silhouette-accurate directional SE drop shadows under all mobile/air/naval units!
        let slug = resolve_unit_slug(unit_code_names, unit);
        if !unit.is_submerged {
            let entry = atlas.resolve_unit(slug, unit);
            let on_water = unit_in_water(static_map, unit);

            let footprint = building_transform(unit.pos, entry, static_map.tile_size);
            if footprint.is_some()
                || (is_ground_structure(unit)
                    && !on_water
                    && unit.domain != MoveDomain::Air
                    && (unit.is_structure || short_unit_code(&entry.code_name) != "mobile_turret"))
            {
                push_building_shadow(
                    unit,
                    entry,
                    static_map.tile_size,
                    footprint,
                    on_water,
                    detail_alpha,
                    out,
                );
            } else if unit.domain == MoveDomain::Air {
                push_air_shadow(unit, entry, detail_alpha, out);
            } else {
                // Ground, hover, amphibious, and naval contact drop shadow (NW sun -> SE offset).
                let hover_h = if unit.domain == MoveDomain::Hover {
                    altitude.max(0.32)
                } else {
                    altitude
                };
                let off_x = 0.16 * unit.radius + hover_h * 0.35;
                let off_y = 0.20 * unit.radius + hover_h * 0.42;
                let extent = unit.radius * 1.32;
                let shadow_alpha = if on_water { 0.42 } else { 0.54 } * detail_alpha;
                out.push(GpuInstance {
                    transform: [unit.pos[0] + off_x, unit.pos[1] + off_y, extent, extent],
                    rot_kind: [
                        cos_a,
                        sin_a,
                        f32::from(KIND_SHADOW_GLOW),
                        f32::from(SUB_DROP_SHADOW),
                    ],
                    color_primary: [0.01, 0.02, 0.04, shadow_alpha],
                    color_accent: [0.0, 0.0, 0.0, 0.0],
                    params: [hover_h, f32::from(entry.chassis_tile), 0.030, 0.0],
                });
            }
        }

        // Subtle warm dust puffs trailing heavy tracked tanks moving across dry terrain!
        if !low_fx
            && ground_fx_emitted < max_ground_fx
            && unit.domain == MoveDomain::Land
            && !unit.is_walker
            && !is_ground_structure(unit)
            && speed > 0.35
            && matches!(
                unit.chassis_shape,
                ChassisShape::Tank
                    | ChassisShape::HeavyTank
                    | ChassisShape::Artillery
                    | ChassisShape::Experimental
            )
            && is_dry_dust_terrain(static_map, unit.pos)
        {
            let dust_len = (unit.radius * 1.65 + speed * 0.14).clamp(1.1, 2.8);
            let dust_w = unit.radius * 1.12;
            let rear = [
                unit.pos[0] - cos_a * (unit.radius * 0.65 + dust_len * 0.36),
                unit.pos[1] - sin_a * (unit.radius * 0.65 + dust_len * 0.36),
            ];
            let dust_col = if static_map.biome == rw_types::BiomeKind::AshDesert {
                [0.78, 0.64, 0.44]
            } else {
                [0.64, 0.56, 0.42]
            };
            let intensity = (speed / 3.2).clamp(0.35, 1.0) * detail_alpha;
            out.push(GpuInstance {
                transform: [rear[0], rear[1], dust_len * 0.58, dust_w],
                rot_kind: [
                    cos_a,
                    sin_a,
                    f32::from(KIND_SHADOW_GLOW),
                    f32::from(SUB_DUST_PUFF),
                ],
                color_primary: [dust_col[0], dust_col[1], dust_col[2], 0.48 * intensity],
                color_accent: [
                    (dust_col[0] + 0.12).min(1.0),
                    (dust_col[1] + 0.10).min(1.0),
                    (dust_col[2] + 0.08).min(1.0),
                    0.36 * intensity,
                ],
                params: [
                    safe_time,
                    f32::from(u16::try_from(unit.id.index & 0xFF).unwrap_or(0)) * 0.31,
                    speed,
                    0.0,
                ],
            });
            ground_fx_emitted += 1;
        }

        // Deployed stabilizer legs & tactical anchor ring (Mobile Turret, Support Hovertank).
        // Budgeted independently of transient wakes so `LowFx` naval fights never strip attachments.
        if structural_fx_emitted < MAX_GROUND_FX_HIGH && unit.is_deployed {
            let accent = effective_unit_team_color(unit).to_f32_array();
            let deploy_r = unit.radius * 1.65;
            out.push(GpuInstance {
                transform: [unit.pos[0], unit.pos[1], deploy_r, deploy_r],
                rot_kind: [
                    cos_a,
                    sin_a,
                    f32::from(KIND_SHADOW_GLOW),
                    f32::from(SUB_DEPLOY_RING),
                ],
                color_primary: [accent[0], accent[1], accent[2], 0.88 * detail_alpha],
                color_accent: [0.95, 0.82, 0.28, 0.92 * detail_alpha],
                params: [safe_time, unit.radius, 0.0, 0.0],
            });
            structural_fx_emitted += 1;
        }

        // Articulated alternating mechanical legs & footstep glow for grounded, undeployed
        // Mechs and Spiders (never animated while airborne, submerged, or deployed as bunker!).
        let walker_slug = slug.unwrap_or_default();
        let (is_walker, stride_amp) = unit_walker_motion(unit);
        if structural_fx_emitted < MAX_GROUND_FX_HIGH && is_walker {
            let accent = effective_unit_team_color(unit).to_f32_array();
            let leg_pairs =
                if multi_legged(unit) || unit.chassis_shape == ChassisShape::Experimental {
                    3.0_f32
                } else {
                    1.0_f32
                };
            // Keep adjacent articulated knees clear throughout the staggered gait.
            let (span, reach, stride) = match short_unit_code(walker_slug) {
                "robot_crab" => (1.39, 1.56, 0.58),
                "modular_spider" => (1.84, 1.72, 0.64),
                "experimental_spider" => (1.91, 1.86, 0.68),
                _ => (1.48, 1.48, 1.0),
            };
            let primary = unit.primary_color.to_f32_array();
            out.push(GpuInstance {
                transform: [
                    unit.pos[0],
                    unit.pos[1],
                    unit.radius * span,
                    unit.radius * reach,
                ],
                rot_kind: [
                    cos_a,
                    sin_a,
                    f32::from(KIND_SHADOW_GLOW),
                    f32::from(SUB_WALKER_LEGS),
                ],
                color_primary: [
                    (primary[0] * 1.25 + 0.08).min(1.0),
                    (primary[1] * 1.25 + 0.09).min(1.0),
                    (primary[2] * 1.25 + 0.11).min(1.0),
                    0.95 * detail_alpha,
                ],
                color_accent: [accent[0], accent[1], accent[2], 0.92 * detail_alpha],
                params: [
                    finite_time(unit.walk_phase_rad),
                    leg_pairs,
                    stride_amp.max(0.36) * stride,
                    0.0,
                ],
            });
            structural_fx_emitted += 1;
        }
    }
}

#[allow(clippy::too_many_lines)]
fn push_underlay_additive(
    snapshot: &RenderSnapshot,
    bounds: [f32; 4],
    margin: f32,
    strategic_blend: f32,
    low_fx: bool,
    out: &mut Vec<GpuInstance>,
) {
    let detail_alpha = 1.0 - strategic_blend;
    if detail_alpha <= 0.05 {
        return;
    }
    let safe_time = finite_time(snapshot.time_secs);
    let max_trails = if low_fx {
        MAX_TRAILS_LOW_FX
    } else {
        MAX_TRAILS_HIGH
    };
    let mut emitted = 0_usize;

    for unit in &snapshot.units {
        if emitted >= max_trails {
            break;
        }
        if !in_bounds(unit.pos, unit.radius * 2.8, bounds, margin) {
            continue;
        }

        let accent = effective_unit_team_color(unit).to_f32_array();
        let (visual_pos, visual_heading) = unit_visual_pose(unit);
        let (sin_a, cos_a) = finite_sin_cos(visual_heading);

        // Twin blazing afterburner thruster cones (e.g. AA Beam Gunship / boosting jets).
        if unit.afterburner_active && emitted + 2 <= max_trails {
            let perp = [-sin_a, cos_a];
            let wing_off = unit.radius * 0.42;
            let cone_len = unit.radius * 2.35;
            for side in [-1.0_f32, 1.0_f32] {
                let rear = [
                    visual_pos[0] - cos_a * (unit.radius * 0.72 + cone_len * 0.42)
                        + perp[0] * wing_off * side,
                    visual_pos[1] - sin_a * (unit.radius * 0.72 + cone_len * 0.42)
                        + perp[1] * wing_off * side,
                ];
                out.push(GpuInstance {
                    transform: [rear[0], rear[1], cone_len * 0.62, unit.radius * 0.40],
                    rot_kind: [
                        cos_a,
                        sin_a,
                        f32::from(KIND_SHADOW_GLOW),
                        f32::from(SUB_TRAIL_PLUME),
                    ],
                    color_primary: [0.05, 0.88, 1.0, 0.92 * detail_alpha],
                    color_accent: [1.0, 0.96, 1.0, 0.98 * detail_alpha],
                    params: [safe_time, 1.0, 0.0, 0.0],
                });
                emitted += 1;
            }
            continue;
        }

        if unit.trail_style == TrailStyle::None {
            continue;
        }

        match unit.trail_style {
            TrailStyle::HoverPulse => {
                out.push(GpuInstance {
                    transform: [
                        visual_pos[0],
                        visual_pos[1],
                        unit.radius * 1.48,
                        unit.radius * 1.48,
                    ],
                    rot_kind: [
                        cos_a,
                        sin_a,
                        f32::from(KIND_SHADOW_GLOW),
                        f32::from(SUB_HOVER_RING),
                    ],
                    color_primary: [accent[0], accent[1], accent[2], 0.55 * detail_alpha],
                    color_accent: [0.6, 0.96, 1.0, 0.45 * detail_alpha],
                    params: [safe_time, unit.radius, 0.0, 0.0],
                });
                emitted += 1;
            }
            TrailStyle::PlasmaExhaust
            | TrailStyle::ContrailCyan
            | TrailStyle::ContrailAmber
            | TrailStyle::SlagSpark => {
                let trail_len = match unit.trail_style {
                    TrailStyle::ContrailCyan | TrailStyle::ContrailAmber => unit.radius * 1.85,
                    TrailStyle::PlasmaExhaust => unit.radius * 1.25,
                    _ => unit.radius * 0.85,
                };
                let trail_color = match unit.trail_style {
                    TrailStyle::ContrailAmber | TrailStyle::SlagSpark => [1.0, 0.62, 0.14, 0.55],
                    TrailStyle::ContrailCyan => [0.05, 0.90, 1.0, 0.60],
                    _ => [accent[0], accent[1], accent[2], 0.55],
                };
                let rear = [
                    visual_pos[0] - cos_a * (unit.radius * 0.72 + trail_len * 0.45),
                    visual_pos[1] - sin_a * (unit.radius * 0.72 + trail_len * 0.45),
                ];
                out.push(GpuInstance {
                    transform: [rear[0], rear[1], trail_len * 0.65, unit.radius * 0.42],
                    rot_kind: [
                        cos_a,
                        sin_a,
                        f32::from(KIND_SHADOW_GLOW),
                        f32::from(SUB_TRAIL_PLUME),
                    ],
                    color_primary: [
                        trail_color[0],
                        trail_color[1],
                        trail_color[2],
                        trail_color[3] * detail_alpha,
                    ],
                    color_accent: [1.0, 0.98, 0.92, 0.75 * detail_alpha],
                    params: [safe_time, 0.0, 0.0, 0.0],
                });
                emitted += 1;
            }
            TrailStyle::IonWake | TrailStyle::None => {}
        }
    }
}

fn resolve_fog_ghost_entry<'a>(
    atlas: &'a UnitAtlas,
    ghost: &RenderFogGhost,
) -> Option<&'a UnitSpriteEntry> {
    let trimmed = ghost.code_name.trim();
    if !trimmed.is_empty() {
        if let Some(entry) = atlas.entry_by_slug(trimmed) {
            return Some(entry);
        }
        let lower = trimmed.to_ascii_lowercase();
        let short = lower
            .rsplit_once(':')
            .map_or(lower.as_str(), |(_, tail)| tail);
        let fallback_slug = if short.contains("extractor") {
            "extractor_t1"
        } else if short.contains("fabricator") {
            "fabricator_t1"
        } else if short.contains("command") {
            "command_center"
        } else if short.contains("nuke") {
            "nuke_launcher"
        } else if short.contains("repair") {
            "repair_bay"
        } else if short.contains("watch_tower") || short.contains("radar") {
            "watch_tower_t1"
        } else if short.contains("laser_defense") {
            "laser_defense_t1"
        } else if short.contains("turret") {
            "turret_t1"
        } else if short.contains("air_factory") {
            "air_factory_t1"
        } else if short.contains("sea_factory") {
            "sea_factory_t1"
        } else if short.contains("mech_factory") {
            "mech_factory_t1"
        } else if short.contains("laboratory") {
            "laboratory"
        } else if short.contains("supply_depot") {
            "supply_depot"
        } else if short == "wall_v" || short.contains("wall") {
            "wall_v"
        } else if short.contains("experimental") {
            "experimental_factory"
        } else {
            "land_factory_t1"
        };
        if let Some(entry) = atlas.entry_by_slug(fallback_slug) {
            return Some(entry);
        }
    }
    atlas.chassis_entry(ChassisShape::Factory)
}

fn push_fog_ghosts(
    snapshot: &RenderSnapshot,
    static_map: &StaticMapView<'_>,
    atlas: &UnitAtlas,
    bounds: [f32; 4],
    margin: f32,
    detail_alpha: f32,
    out: &mut Vec<GpuInstance>,
) {
    for ghost in &snapshot.fog_ghosts {
        let radius = if ghost.radius.is_finite() {
            ghost.radius.clamp(0.35, 12.0)
        } else {
            1.0
        };
        if !in_bounds(ghost.pos, radius * 1.5, bounds, margin) {
            continue;
        }
        let entry = resolve_fog_ghost_entry(atlas, ghost);
        let tile_idx = entry.map_or_else(
            || atlas.resolve_chassis_tile(ChassisShape::Factory),
            |e| e.chassis_tile,
        );
        let accent = render_team_color(ghost.team).to_f32_array();
        let ghost_alpha = if ghost.is_complete { 0.46 } else { 0.38 } * detail_alpha;
        let extent = radius * 1.28;
        out.push(GpuInstance {
            transform: entry
                .and_then(|e| building_transform(ghost.pos, e, static_map.tile_size))
                .unwrap_or([ghost.pos[0], ghost.pos[1], extent, extent]),
            rot_kind: [1.0, 0.0, f32::from(KIND_FOG_GHOST), f32::from(tile_idx)],
            color_primary: [0.34, 0.62, 0.76, ghost_alpha],
            color_accent: [accent[0], accent[1], accent[2], ghost_alpha],
            params: [if ghost.is_complete { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
        });
    }
}

const fn unit_z_tier(unit: &RenderUnit) -> u8 {
    if unit.is_submerged {
        0
    } else if matches!(unit.domain, MoveDomain::Air) {
        2
    } else {
        1
    }
}

fn compare_unit_draw_order(a: &RenderUnit, b: &RenderUnit) -> std::cmp::Ordering {
    let tier_a = unit_z_tier(a);
    let tier_b = unit_z_tier(b);
    tier_a
        .cmp(&tier_b)
        .then_with(|| {
            if tier_a == 2 {
                effective_air_altitude(a).total_cmp(&effective_air_altitude(b))
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .then_with(|| {
            let ay = if a.pos[1].is_finite() { a.pos[1] } else { 0.0 };
            let by = if b.pos[1].is_finite() { b.pos[1] } else { 0.0 };
            ay.total_cmp(&by)
        })
        .then_with(|| a.id.index.cmp(&b.id.index))
        .then_with(|| a.id.generation.cmp(&b.id.generation))
}

// Hull alpha lives in color_primary. Use the spare accent component for an exact
// 16-bit animation word, leaving the instance stride, tile capacity and batches unchanged.
// Bits 0..2 drive, 3..6 throttle, 7..10 wear, 11..15 production.
// Only consume values already disclosed to this viewer in RenderUnit.
fn hull_motion(unit: &RenderUnit, slug: &str) -> f32 {
    let drive = match short_unit_code(slug) {
        "extractor_t1"
        | "extractor_t2"
        | "extractor_t3"
        | "extractor_reinforced"
        | "extractor_overclocked" => 5,
        "watch_tower_t1" | "watch_tower_t2" => 6,
        _ if unit.is_structure || unit.is_deployed => 0,
        _ if unit.is_submerged => 4,
        _ if unit.domain == MoveDomain::Air => 2,
        _ if unit.is_walker || multi_legged(unit) => 7,
        _ => match unit.domain {
            MoveDomain::Land => 1,
            MoveDomain::Naval => 4,
            MoveDomain::Hover | MoveDomain::Amphibious => 3,
            MoveDomain::Air => 2,
        },
    };
    let throttle = if unit.afterburner_active {
        1.
    } else if unit.speed.is_finite() {
        (unit.speed * 0.18).clamp(0.0, 0.8)
    } else {
        0.0
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let quantize = |value: f32, max: f32| (value.clamp(0., 1.) * max).round() as u16;
    f32::from(
        drive
            | quantize(throttle, 15.) << 3
            | quantize(1. - unit.hp_frac, 15.) << 7
            | quantize(unit.production_progress, 31.) << 11,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn push_units_sorted<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    static_map: &StaticMapView<'_>,
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    atlas: &UnitAtlas,
    bounds: [f32; 4],
    margin: f32,
    detail_alpha: f32,
    out: &mut Vec<GpuInstance>,
) {
    let mut visible_units: Vec<&RenderUnit> = snapshot
        .units
        .iter()
        .filter(|unit| in_bounds(unit.pos, unit.radius * 2.2, bounds, margin))
        .collect();
    visible_units.sort_by(|a, b| compare_unit_draw_order(a, b));

    for unit in visible_units {
        let slug = resolve_unit_slug(unit_code_names, unit);
        let entry = atlas.resolve_unit(slug, unit);
        let ([x, y, extent, height], visual_heading) = hull_pose(unit, entry, static_map.tile_size);
        let visual_pos = [x, y];
        let (u_sin, u_cos) = finite_sin_cos(visual_heading);
        let cloak_mul = if unit.is_submerged {
            0.66
        } else if unit.cloaked {
            0.42
        } else {
            1.0
        };

        // 1. Unit hull (if within hull cull margin).
        if in_bounds(unit.pos, unit.radius * 1.5, bounds, margin) {
            let mut primary = unit.primary_color.to_f32_array();
            let accent = effective_unit_team_color(unit).to_f32_array();
            let build_frac = if unit.build_frac.is_finite() {
                unit.build_frac.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let build_mul = if build_frac < 0.99 { 0.72 } else { 1.0 };
            primary[3] = detail_alpha * cloak_mul * build_mul;

            let bank = air_bank(unit);
            let extent_y = height * (1.0 - bank.abs() * 0.34);
            // Negative emissive_intensity flags underwater depth-tint shading in `shade_unit_hull`.
            let emissive_param = if unit.is_submerged {
                -entry.emissive_intensity
            } else {
                entry.emissive_intensity
            };

            out.push(GpuInstance {
                transform: [visual_pos[0], visual_pos[1], extent, extent_y],
                rot_kind: [
                    u_cos,
                    u_sin,
                    f32::from(KIND_UNIT_HULL),
                    f32::from(entry.chassis_tile),
                ],
                color_primary: primary,
                color_accent: [
                    accent[0],
                    accent[1],
                    accent[2],
                    hull_motion(unit, &entry.code_name),
                ],
                params: [
                    pack_rgb_f32(entry.signature_color),
                    build_frac,
                    emissive_param,
                    bank,
                ],
            });
        }

        // 2. Attached rotating turrets for this unit immediately above its hull.
        let secondary_primary = unit.secondary_color.to_f32_array();
        let short_code = short_unit_code(&entry.code_name);
        let modular_slots_need_hex_fan = modular_spider_slots_need_hex_fan(short_code, unit);
        let deck_layout = use_deck_layout(unit, entry);
        for (t_idx, turret) in unit.turrets.iter().enumerate() {
            let Some(turret_tile) = resolve_turret_tile(short_code, t_idx, turret, entry) else {
                continue;
            };
            let pose = resolve_turret_pose(
                short_code,
                unit,
                entry,
                visual_pos,
                u_cos,
                u_sin,
                modular_slots_need_hex_fan,
                deck_layout,
                t_idx,
                turret,
            );
            let flash =
                if !is_underwater_launch(unit, entry, t_idx) && turret.muzzle_flash.is_finite() {
                    turret.muzzle_flash.clamp(0.0, 1.0)
                } else {
                    0.0
                };
            let accent = if turret.accent_color.0 == 0 {
                effective_unit_team_color(unit).to_f32_array()
            } else {
                turret.accent_color.to_f32_array()
            };

            out.push(GpuInstance {
                transform: [
                    pose.mount_pos[0],
                    pose.mount_pos[1],
                    pose.extent,
                    pose.extent,
                ],
                rot_kind: [
                    pose.t_cos,
                    pose.t_sin,
                    f32::from(KIND_TURRET),
                    f32::from(turret_tile),
                ],
                color_primary: [
                    secondary_primary[0],
                    secondary_primary[1],
                    secondary_primary[2],
                    detail_alpha * cloak_mul,
                ],
                color_accent: [accent[0], accent[1], accent[2], detail_alpha * cloak_mul],
                params: [
                    pack_rgb_f32(entry.signature_color),
                    entry.turret_tip_x,
                    pose.recoil * 0.55,
                    flash,
                ],
            });
        }

        let tile_scale = finite_tile_size(static_map.tile_size);
        let safe_time = finite_time(snapshot.time_secs);
        let socket_half = 0.48 * tile_scale;
        for socket in &unit.sockets {
            use rw_types::ModularSlotKind as K;
            let [off_x, off_y] = socket.offset;
            if !(off_x.is_finite() && off_y.is_finite()) {
                continue;
            }
            let dx = off_x * tile_scale;
            let dy = off_y * tile_scale;
            let bearing = if socket.bearing.is_finite() {
                socket.bearing
            } else {
                0.0
            };
            let (sin, cos) = finite_sin_cos(visual_heading + bearing);
            let completion = if socket.completion.is_finite() {
                socket.completion.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let condition = if socket.condition.is_finite() {
                socket.condition.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let glyph = match socket.kind {
                K::Empty => 0.0,
                K::Fabricator | K::FabricatorT2 => 1.0,
                K::ShieldGen => 2.0,
                K::LaserDefense => 3.0,
                K::AntiNuke => 4.0,
                K::Speed => 5.0,
                K::Blink => 6.0,
                _ => 7.0,
            };
            let tier_two = matches!(
                socket.kind,
                K::FabricatorT2 | K::SmallGunT2 | K::GunTurretT2 | K::AaTurretT2 | K::AaFlak
            );
            let flags = u8::from(socket.selected) + 2 * u8::from(tier_two);
            out.push(GpuInstance {
                transform: [
                    visual_pos[0] + dx * u_cos - dy * u_sin,
                    visual_pos[1] + dx * u_sin + dy * u_cos,
                    socket_half,
                    socket_half,
                ],
                rot_kind: [cos, sin, f32::from(KIND_OVERLAY), f32::from(SUB_SOCKET)],
                color_primary: [0.06, 0.09, 0.14, detail_alpha * cloak_mul],
                color_accent: effective_unit_team_color(unit).to_f32_array(),
                params: [glyph, completion, condition, f32::from(flags)],
            });
        }

        // 3. Counter-rotating blades above the nacelles.
        let accent = effective_unit_team_color(unit).to_f32_array();
        let alpha = detail_alpha * cloak_mul;
        for_each_rotor(unit, entry, |[dx, dy, r], cos, sin| {
            out.push(GpuInstance {
                transform: [visual_pos[0] + dx, visual_pos[1] + dy, r, r],
                rot_kind: [cos, sin, f32::from(KIND_ROTOR), 4.0],
                color_primary: [0.10, 0.13, 0.18, 0.88 * alpha],
                color_accent: [accent[0], accent[1], accent[2], 0.95 * alpha],
                params: [safe_time, 1.0, 0.0, 0.0],
            });
        });
    }
}

// Socket coordinates in the 128 px mask, relative to the hub. Both the
// projected shadow and visible blades follow the same banked airframe.
fn for_each_rotor(
    unit: &RenderUnit,
    entry: &UnitSpriteEntry,
    mut emit: impl FnMut([f32; 3], f32, f32),
) {
    let sockets: &[[f32; 3]] = match entry.code_name.as_str() {
        "flying_fortress" => &[
            [-31., -41., 28.],
            [-31., 41., 28.],
            [28., 41., 28.],
            [28., -41., 28.],
        ],
        "missile_airship" => &[[-19., -42., 32.], [-19., 42., 32.]],
        _ => match infer_rotor_count(unit) {
            0 => return,
            1 => &[[0., 0., 74.]],
            _ => &[[0., -32., 46.], [0., 32., 46.]],
        },
    };
    let base = if unit.rotor_angle_rad.is_finite() {
        unit.rotor_angle_rad
    } else {
        0.0
    };
    let (sin, cos) = finite_sin_cos(unit.heading);
    let scale = unit.radius * 1.28 / 64.;
    let bank = 1. - air_bank(unit).abs() * 0.34;
    for (index, &[x, y, r]) in sockets.iter().enumerate() {
        let y = y * bank;
        let angle = if index % 2 == 0 { base } else { -base + 0.78 };
        let (rs, rc) = finite_sin_cos(angle);
        emit(
            [
                (x * cos - y * sin) * scale,
                (x * sin + y * cos) * scale,
                r * scale,
            ],
            rc,
            rs,
        );
    }
}

fn resolve_unit_slug<'a, S: BuildHasher>(
    unit_code_names: Option<&'a HashMap<UnitId, String, S>>,
    unit: &'a RenderUnit,
) -> Option<&'a str> {
    unit_code_names
        .and_then(|m| m.get(&unit.id).map(String::as_str))
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            let embedded = unit.code_name.trim();
            (!embedded.is_empty()).then_some(embedded)
        })
}

const fn infer_rotor_count(unit: &RenderUnit) -> u8 {
    if !matches!(unit.domain, MoveDomain::Air) {
        return 0;
    }
    if unit.rotor_blades > 2 {
        2
    } else {
        unit.rotor_blades
    }
}

fn is_anti_nuke_unit<S: BuildHasher>(
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    atlas: &UnitAtlas,
    unit: &RenderUnit,
) -> bool {
    let slug = resolve_unit_slug(unit_code_names, unit);
    if let Some(s) = slug {
        let lower = s.to_ascii_lowercase();
        if lower.contains("anti_nuke") || lower.contains("antinuke") {
            return true;
        }
        if lower.contains("nuke") {
            return false;
        }
    }
    short_unit_code(&atlas.resolve_unit(slug, unit).code_name) == "anti_nuke_defense"
}

#[allow(clippy::too_many_arguments)]
fn push_structure_pulses<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    static_map: &StaticMapView<'_>,
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    atlas: &UnitAtlas,
    bounds: [f32; 4],
    margin: f32,
    strategic_blend: f32,
    low_fx: bool,
    out: &mut Vec<GpuInstance>,
) {
    let detail_alpha = 1.0 - strategic_blend;
    if detail_alpha <= 0.05 {
        return;
    }
    let max_pulses = if low_fx {
        MAX_TRAILS_LOW_FX
    } else {
        MAX_TRAILS_HIGH
    };
    let mut emitted = 0_usize;

    for unit in &snapshot.units {
        if emitted >= max_pulses {
            break;
        }
        let special_charge = if unit.special_charge_frac.is_finite() {
            unit.special_charge_frac.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let slug = resolve_unit_slug(unit_code_names, unit);
        let is_resource_structure = is_resource_pulse_structure(unit, slug);
        let is_silo = unit.chassis_shape == ChassisShape::NukeSilo;
        if !(is_resource_structure || is_silo)
            || (special_charge <= 0.02
                && !matches!(
                    unit.chassis_shape,
                    ChassisShape::Extractor | ChassisShape::NukeSilo
                ))
        {
            continue;
        }
        if !in_bounds(unit.pos, unit.radius * 2.0, bounds, margin) {
            continue;
        }
        let entry = atlas.resolve_unit(slug, unit);
        let ([x, y, w, h], _) = hull_pose(unit, entry, static_map.tile_size);
        let fx_scale = if low_fx { 0.56 } else { 0.90 };
        let (pulse_mode, primary_col, core_col) = match unit.chassis_shape {
            ChassisShape::Extractor => (
                0.0_f32,
                [0.18, 0.96, 0.46, 0.72 * fx_scale * detail_alpha],
                [0.72, 1.0, 0.85, 0.84 * fx_scale * detail_alpha],
            ),
            ChassisShape::NukeSilo if is_anti_nuke_unit(unit_code_names, atlas, unit) => (
                2.0_f32,
                [0.20, 0.80, 1.0, 0.78 * fx_scale * detail_alpha],
                [0.55, 0.94, 1.0, 0.88 * fx_scale * detail_alpha],
            ),
            ChassisShape::NukeSilo => (
                2.0_f32,
                [1.0, 0.14, 0.42, 0.78 * fx_scale * detail_alpha],
                [1.0, 0.78, 0.22, 0.88 * fx_scale * detail_alpha],
            ),
            _ => (
                1.0_f32,
                [1.0, 0.76, 0.14, 0.70 * fx_scale * detail_alpha],
                [1.0, 0.96, 0.70, 0.82 * fx_scale * detail_alpha],
            ),
        };
        let charge = special_charge.clamp(0.35, 1.0);
        let ring_r = if entry.resolved_building_rect().is_some() {
            w.min(h) * 0.94
        } else {
            unit.radius * 1.52
        };
        out.push(GpuInstance {
            transform: [x, y, ring_r, ring_r],
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_SHADOW_GLOW),
                f32::from(SUB_STRUCTURE_PULSE),
            ],
            color_primary: primary_col,
            color_accent: core_col,
            params: [finite_time(snapshot.time_secs), charge, pulse_mode, 0.0],
        });
        emitted += 1;
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn push_ordnance_and_beams<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    static_map: &StaticMapView<'_>,
    presentation: Presentation<'_>,
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    atlas: &UnitAtlas,
    bounds: [f32; 4],
    margin: f32,
    zoom: f32,
    strategic_blend: f32,
    low_fx: bool,
    out: &mut Vec<GpuInstance>,
) {
    let min_px_world = 1.6 / zoom;
    let safe_time = finite_time(snapshot.time_secs);

    // 0. Pulsing Extractor, Fabricator, Anti-Nuke, and Nuke Silo energy cores rendered additively
    //    ON TOP of opaque building hulls so central animated cores are never occluded!
    push_structure_pulses(
        snapshot,
        static_map,
        unit_code_names,
        atlas,
        bounds,
        margin,
        strategic_blend,
        low_fx,
        out,
    );

    // 1. Per-weapon multi-layered additive muzzle flash bursts right at firing barrel tips!
    let flash_intensity_scale = if low_fx { 0.55 } else { 0.86 };
    if strategic_blend < 0.90 {
        let detail_alpha = (1.0 - strategic_blend) * flash_intensity_scale;
        for mf in &snapshot.muzzle_flashes {
            if !mf.intensity.is_finite()
                || mf.intensity <= 0.02
                || !in_bounds(mf.pos, mf.scale * 2.5, bounds, margin)
            {
                continue;
            }
            push_standalone_muzzle_flash(mf, min_px_world, safe_time, detail_alpha, out);
        }
        for unit in &snapshot.units {
            if unit.turrets.is_empty() || !in_bounds(unit.pos, unit.radius * 2.5, bounds, margin) {
                continue;
            }
            let slug = resolve_unit_slug(unit_code_names, unit);
            let entry = atlas.resolve_unit(slug, unit);
            let short_code = short_unit_code(&entry.code_name);
            let modular_slots_need_hex_fan = modular_spider_slots_need_hex_fan(short_code, unit);
            let deck_layout = use_deck_layout(unit, entry);
            let ([x, y, _, _], visual_heading) = hull_pose(unit, entry, static_map.tile_size);
            let visual_pos = [x, y];
            let (u_sin, u_cos) = finite_sin_cos(visual_heading);

            for (t_idx, turret) in unit.turrets.iter().enumerate() {
                if is_underwater_launch(unit, entry, t_idx) {
                    continue;
                }
                if entry.has_explicit_slot_layout()
                    && resolve_turret_tile(short_code, t_idx, turret, entry).is_none()
                {
                    continue;
                }
                let flash = if turret.muzzle_flash.is_finite() {
                    turret.muzzle_flash.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if flash <= 0.02 {
                    continue;
                }
                let pose = resolve_turret_pose(
                    short_code,
                    unit,
                    entry,
                    visual_pos,
                    u_cos,
                    u_sin,
                    modular_slots_need_hex_fan,
                    deck_layout,
                    t_idx,
                    turret,
                );

                let (flash_primary, flash_core, flash_scale) =
                    muzzle_flash_palette(turret.muzzle_style, turret.accent_color);
                let barrel_len = if turret.barrel_length.is_finite() {
                    turret.barrel_length
                } else {
                    0.9
                };
                let has_mount_scale = entry
                    .core_slots()
                    .and_then(|s| s.get(t_idx))
                    .is_some_and(|slot| slot.archetype.is_some());
                let half_len = if short_code == "modular_spider"
                    || has_mount_scale
                    || short_code == "flame_mech"
                    || (short_code == "heavy_tank" && t_idx > 0)
                {
                    (pose.extent * 1.05 * flash_scale).max(min_px_world * 4.0)
                } else {
                    (barrel_len.max(0.75) * 0.95 * flash_scale).max(min_px_world * 5.0)
                };
                let half_w = half_len * 0.72;
                let center = [
                    pose.tip_pos[0] + pose.t_cos * (half_len * 0.34),
                    pose.tip_pos[1] + pose.t_sin * (half_len * 0.34),
                ];

                out.push(GpuInstance {
                    transform: [center[0], center[1], half_len, half_w],
                    rot_kind: [
                        pose.t_cos,
                        pose.t_sin,
                        f32::from(KIND_ORDNANCE),
                        f32::from(SUB_MUZZLE_FLASH),
                    ],
                    color_primary: flash_primary,
                    color_accent: flash_core,
                    params: [
                        flash * detail_alpha,
                        f32::from(turret.muzzle_style.as_u8()),
                        safe_time,
                        f32::from(u16::try_from(unit.id.index & 0xFF).unwrap_or(0)),
                    ],
                });
            }
        }
    }

    // 2. Active projectiles (ballistic tracers, homing missiles, parabolic artillery, torpedoes, nukes).
    for proj in &snapshot.projectiles {
        if !in_bounds(proj.pos, proj.radius + 2.5, bounds, margin)
            || (snapshot.fog.is_some()
                && presentation.is_some_and(|(viewer, state)| state.above_fog(viewer, proj)))
        {
            continue;
        }
        push_projectile_instance(proj, min_px_world, safe_time, out);
    }

    // 3. Energy beams (continuous lasers, railgun streaks, jagged Tesla/lightning arcs, Laser Defense zaps).
    for beam in &snapshot.beams {
        let mid = [
            f32::midpoint(beam.start[0], beam.end[0]),
            f32::midpoint(beam.start[1], beam.end[1]),
        ];
        let dx = beam.end[0] - beam.start[0];
        let dy = beam.end[1] - beam.start[1];
        let len = dx.hypot(dy);
        if len < 1e-4 || !in_bounds(mid, len * 0.5 + beam.width + 1.5, bounds, margin) {
            continue;
        }
        push_beam_instance(beam, mid, dx, dy, len, min_px_world, safe_time, out);
        // Laser Defense point-defense mid-air intercept spark/fizzle ring at `beam.end`!
        if beam.is_laser_defense {
            let ring_r = (beam.width * 4.2).clamp(0.75, 2.0);
            out.push(GpuInstance {
                transform: [beam.end[0], beam.end[1], ring_r, ring_r],
                rot_kind: [
                    1.0,
                    0.0,
                    f32::from(KIND_ORDNANCE),
                    f32::from(SUB_INTERCEPT_RING),
                ],
                color_primary: beam.neon_glow.to_f32_array(),
                color_accent: beam.core_color.to_f32_array(),
                params: [
                    finite_clamp(beam.intensity, 0.2, 1.5, 1.0),
                    beam.end[0] * 1.7 + beam.end[1] * 2.3,
                    safe_time,
                    0.0,
                ],
            });
        }
    }

    // 4. Expanding multi-puff flamethrower fire streams!
    for flame in &snapshot.flame_streams {
        push_flame_stream_instance(flame, bounds, margin, min_px_world, safe_time, out);
    }

    // 5. Animated nano-lathe construction (cyan), repair (emerald), and reclaim (amber) beams!
    for work in &snapshot.work_beams {
        push_work_beam_instance(work, bounds, margin, min_px_world, safe_time, out);
    }
}

fn push_water_wake_instance(
    wake: &RenderWaterWake,
    time_secs: f32,
    detail_alpha: f32,
    out: &mut Vec<GpuInstance>,
) {
    let fade = (1.0 - wake.progress).clamp(0.0, 1.0) * detail_alpha;
    if wake.is_dive {
        let r = (wake.radius * (1.2 + wake.progress * 1.4)).max(0.8);
        out.push(GpuInstance {
            transform: [wake.pos[0], wake.pos[1], r, r],
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_SHADOW_GLOW),
                f32::from(SUB_DIVE_RIPPLE),
            ],
            color_primary: [0.46, 0.92, 1.0, 0.82 * fade],
            color_accent: [0.90, 0.99, 1.0, 0.90 * fade],
            params: [time_secs, wake.progress, 0.0, 0.0],
        });
    } else {
        let (sin_a, cos_a) = finite_sin_cos(wake.angle);
        let len = (wake.radius * 2.4).max(1.2);
        let width = (wake.radius * 1.5).max(0.8);
        let rear = [
            wake.pos[0] - cos_a * (len * 0.38),
            wake.pos[1] - sin_a * (len * 0.38),
        ];
        out.push(GpuInstance {
            transform: [rear[0], rear[1], len * 0.55, width],
            rot_kind: [
                cos_a,
                sin_a,
                f32::from(KIND_SHADOW_GLOW),
                f32::from(SUB_WATER_WAKE),
            ],
            color_primary: [0.82, 0.96, 1.0, 0.78 * fade],
            color_accent: [0.22, 0.84, 0.96, 0.65 * fade],
            params: [time_secs, 2.0, wake.radius, 0.0],
        });
    }
}

fn push_standalone_muzzle_flash(
    mf: &RenderMuzzleFlash,
    min_px_world: f32,
    time_secs: f32,
    detail_alpha: f32,
    out: &mut Vec<GpuInstance>,
) {
    let (t_sin, t_cos) = finite_sin_cos(mf.angle);
    let (flash_primary, flash_core, style_scale) =
        muzzle_flash_palette(mf.style, CYBERPUNK_HUD.accent_cyan);
    let half_len = (mf.scale.max(0.6) * 0.95 * style_scale).max(min_px_world * 5.0);
    let half_w = half_len * 0.72;
    let center = [
        mf.pos[0] + t_cos * (half_len * 0.34),
        mf.pos[1] + t_sin * (half_len * 0.34),
    ];
    out.push(GpuInstance {
        transform: [center[0], center[1], half_len, half_w],
        rot_kind: [
            t_cos,
            t_sin,
            f32::from(KIND_ORDNANCE),
            f32::from(SUB_MUZZLE_FLASH),
        ],
        color_primary: flash_primary,
        color_accent: flash_core,
        params: [
            mf.intensity.clamp(0.0, 1.0) * detail_alpha,
            f32::from(mf.style.as_u8()),
            time_secs,
            (mf.pos[0] * 1.3 + mf.pos[1] * 2.1).abs(),
        ],
    });
}

fn muzzle_flash_palette(style: MuzzleFlashStyle, accent: Rgba8) -> ([f32; 4], [f32; 4], f32) {
    let custom = accent.to_f32_array();
    let has_custom = accent.0 != 0;
    let blend = |base: [f32; 4], weight: f32| -> [f32; 4] {
        if !has_custom {
            return base;
        }
        [
            base[0] * (1.0 - weight) + custom[0] * weight,
            base[1] * (1.0 - weight) + custom[1] * weight,
            base[2] * (1.0 - weight) + custom[2] * weight,
            1.0,
        ]
    };
    match style {
        MuzzleFlashStyle::Cannon => (
            blend([1.0, 0.62, 0.12, 1.0], 0.30),
            [1.0, 0.98, 0.85, 1.0],
            1.15,
        ),
        MuzzleFlashStyle::Railgun => (
            blend([0.05, 0.92, 1.0, 1.0], 0.45),
            [0.92, 0.99, 1.0, 1.0],
            1.35,
        ),
        MuzzleFlashStyle::Minigun => (
            blend([1.0, 0.80, 0.22, 1.0], 0.25),
            [1.0, 1.0, 0.88, 1.0],
            0.95,
        ),
        MuzzleFlashStyle::Artillery => (
            blend([1.0, 0.48, 0.08, 1.0], 0.30),
            [1.0, 0.96, 0.78, 1.0],
            1.22,
        ),
        MuzzleFlashStyle::Missile => (
            blend([1.0, 0.56, 0.14, 1.0], 0.32),
            [1.0, 0.95, 0.76, 1.0],
            1.25,
        ),
        MuzzleFlashStyle::Laser => (
            if has_custom {
                custom
            } else {
                [0.0, 0.92, 1.0, 1.0]
            },
            [1.0, 1.0, 1.0, 1.0],
            1.08,
        ),
        MuzzleFlashStyle::Flame => (
            blend([1.0, 0.36, 0.04, 1.0], 0.25),
            [1.0, 0.92, 0.55, 1.0],
            1.20,
        ),
        MuzzleFlashStyle::Tesla => (
            blend([0.22, 0.86, 1.0, 1.0], 0.45),
            [0.90, 0.92, 1.0, 1.0],
            1.25,
        ),
    }
}

fn push_flame_stream_instance(
    flame: &RenderFlameStream,
    bounds: [f32; 4],
    margin: f32,
    min_px_world: f32,
    time_secs: f32,
    out: &mut Vec<GpuInstance>,
) {
    let dx = flame.end[0] - flame.start[0];
    let dy = flame.end[1] - flame.start[1];
    let len = dx.hypot(dy);
    if len < 0.05 || flame.intensity <= 0.02 {
        return;
    }
    let mid = [
        f32::midpoint(flame.start[0], flame.end[0]),
        f32::midpoint(flame.start[1], flame.end[1]),
    ];
    let spread = flame.spread.max(0.55);
    if !in_bounds(mid, len * 0.5 + spread, bounds, margin) {
        return;
    }
    let inv = 1.0 / len;
    let cos_a = dx * inv;
    let sin_a = dy * inv;
    // Several ticks of the same continuous jet coexist in the additive pass.
    // Fade the older samples quadratically so the target stays legible.
    let energy = 0.44 * flame.intensity.clamp(0.0, 1.0).powi(2);
    let half_w = (spread * 1.04).max(min_px_world * 4.0);
    // Nozzle pilot ignition flare at flame origin so penetrating cones read crisply at barrel tip.
    let pilot_len = (spread * 0.58).clamp(0.45, 1.15).max(min_px_world * 3.5);
    out.push(GpuInstance {
        transform: [
            flame.start[0] + cos_a * (pilot_len * 0.30),
            flame.start[1] + sin_a * (pilot_len * 0.30),
            pilot_len,
            pilot_len * 0.72,
        ],
        rot_kind: [
            cos_a,
            sin_a,
            f32::from(KIND_ORDNANCE),
            f32::from(SUB_MUZZLE_FLASH),
        ],
        color_primary: [1.0, 0.42, 0.06, 1.0],
        color_accent: [1.0, 0.68, 0.25, 1.0],
        params: [
            energy,
            f32::from(MuzzleFlashStyle::Flame.as_u8()),
            time_secs,
            flame.seed,
        ],
    });
    // Full penetrating volumetric flame cone along start -> end!
    out.push(GpuInstance {
        transform: [mid[0], mid[1], len * 0.54, half_w],
        rot_kind: [
            cos_a,
            sin_a,
            f32::from(KIND_ORDNANCE),
            f32::from(SUB_FLAME_STREAM),
        ],
        color_primary: [1.0, 0.36, 0.04, 1.0],
        color_accent: [1.0, 0.68, 0.25, 1.0],
        params: [energy, (len * 0.5 / half_w).max(0.8), time_secs, flame.seed],
    });
}

fn push_work_beam_instance(
    work: &RenderWorkBeam,
    bounds: [f32; 4],
    margin: f32,
    min_px_world: f32,
    time_secs: f32,
    out: &mut Vec<GpuInstance>,
) {
    let dx = work.end[0] - work.start[0];
    let dy = work.end[1] - work.start[1];
    let len = dx.hypot(dy);
    if len < 0.05 || work.intensity <= 0.02 {
        return;
    }
    let mid = [
        f32::midpoint(work.start[0], work.end[0]),
        f32::midpoint(work.start[1], work.end[1]),
    ];
    if !in_bounds(mid, len * 0.5 + 1.2, bounds, margin) {
        return;
    }
    let inv = 1.0 / len;
    let (primary, core, dir_sign) = match work.kind {
        WorkBeamKind::Build => ([0.04, 0.90, 1.0, 1.0], [0.90, 1.0, 1.0, 1.0], 1.0_f32),
        WorkBeamKind::Repair => ([0.14, 0.96, 0.48, 1.0], [0.90, 1.0, 0.92, 1.0], 1.0_f32),
        WorkBeamKind::Reclaim => ([1.0, 0.72, 0.10, 1.0], [1.0, 0.96, 0.78, 1.0], -1.0_f32),
    };
    let half_w = (0.48_f32).max(min_px_world * 4.5);
    out.push(GpuInstance {
        transform: [mid[0], mid[1], len * 0.5 + half_w * 0.45, half_w],
        rot_kind: [
            dx * inv,
            dy * inv,
            f32::from(KIND_ORDNANCE),
            f32::from(SUB_WORK_BEAM),
        ],
        color_primary: primary,
        color_accent: core,
        params: [
            work.intensity.clamp(0.0, 1.4),
            dir_sign,
            time_secs,
            f32::from(work.kind.as_u8()),
        ],
    });
}

fn push_projectile_instance(
    proj: &RenderProjectile,
    min_px_world: f32,
    time_secs: f32,
    out: &mut Vec<GpuInstance>,
) {
    let arc_h = finite_nonneg(proj.arc_height);
    let visual_pos = proj.visual_position();
    let visual_prev = [proj.prev_pos[0], proj.prev_pos[1] - arc_h * 0.42];
    let dx = visual_pos[0] - visual_prev[0];
    let dy = visual_pos[1] - visual_prev[1];
    let seg_len = dx.hypot(dy);
    let arc_scale = 1.0 + (arc_h * 0.16).clamp(0.0, 0.65);

    let subkind = if proj.is_torpedo {
        SUB_TORPEDO_TRAIL
    } else {
        weapon_style_code(proj.style)
    };
    let streak_mul = match proj.style {
        WeaponVisualStyle::MissilePlume => 2.8,
        WeaponVisualStyle::ArtilleryShell => 2.1,
        WeaponVisualStyle::KineticTracer => 2.4,
        _ => 1.7,
    };

    let (cos_a, sin_a, center, half_len) = if seg_len > 0.05 {
        let inv = 1.0 / seg_len;
        let streak_len = (seg_len * streak_mul).max(proj.radius * 4.2 * arc_scale);
        let c = [
            visual_pos[0] - dx * inv * (streak_len * 0.36),
            visual_pos[1] - dy * inv * (streak_len * 0.36),
        ];
        (dx * inv, dy * inv, c, streak_len * 0.56)
    } else {
        let (s, c) = finite_sin_cos(proj.angle);
        let len = (proj.radius * 3.8 * arc_scale).max(min_px_world * 3.5);
        (c, s, visual_pos, len * 0.5)
    };

    let width_mul = if proj.is_torpedo || proj.style == WeaponVisualStyle::MissilePlume {
        2.35
    } else {
        1.75
    };
    let trail_w = finite_nonneg(proj.trail_width);
    let half_w = (trail_w.max(proj.radius * 1.45) * width_mul * arc_scale).max(min_px_world * 2.2);
    out.push(GpuInstance {
        transform: [center[0], center[1], half_len.max(half_w), half_w],
        rot_kind: [cos_a, sin_a, f32::from(KIND_ORDNANCE), f32::from(subkind)],
        color_primary: proj.neon_glow.to_f32_array(),
        color_accent: proj.core_color.to_f32_array(),
        params: [
            1.0,
            if proj.is_torpedo { 1.0 } else { 0.0 },
            time_secs + finite_nonneg(proj.age_secs),
            (half_len / half_w).max(1.0),
        ],
    });
}

#[allow(clippy::too_many_arguments)]
fn push_beam_instance(
    beam: &RenderBeam,
    mid: [f32; 2],
    dx: f32,
    dy: f32,
    len: f32,
    min_px_world: f32,
    time_secs: f32,
    out: &mut Vec<GpuInstance>,
) {
    let inv = 1.0 / len;
    let cos_a = dx * inv;
    let sin_a = dy * inv;
    let width_scale = match beam.style {
        WeaponVisualStyle::IonArc => 3.8,
        WeaponVisualStyle::LaserBeam => 2.6,
        _ => 2.2,
    };
    let half_w = (beam.width * width_scale).max(min_px_world * 2.6);
    let seed = (beam.start[0] * 0.73 + beam.start[1] * 1.19 + beam.end[0] * 0.41).abs();
    out.push(GpuInstance {
        transform: [mid[0], mid[1], len * 0.5 + half_w * 0.35, half_w],
        rot_kind: [
            cos_a,
            sin_a,
            f32::from(KIND_ORDNANCE),
            f32::from(weapon_style_code(beam.style)),
        ],
        color_primary: beam.neon_glow.to_f32_array(),
        color_accent: beam.core_color.to_f32_array(),
        params: [
            finite_clamp(beam.intensity, 0.0, 1.5, 1.0),
            if beam.is_laser_defense { 1.0 } else { 0.0 },
            time_secs,
            seed,
        ],
    });
}

fn push_shields_and_explosions(
    snapshot: &RenderSnapshot,
    bounds: [f32; 4],
    margin: f32,
    low_fx: bool,
    out: &mut Vec<GpuInstance>,
) {
    let glow_scale = if low_fx { 0.58 } else { 0.88 };
    let safe_time = finite_time(snapshot.time_secs);
    for shield in &snapshot.shields {
        if !shield.strength_frac.is_finite()
            || shield.strength_frac <= 0.01
            || !in_bounds(shield.pos, shield.radius * 1.2, bounds, margin)
        {
            continue;
        }
        push_shield_instance(shield, safe_time, glow_scale, out);
    }

    for exp in &snapshot.explosions {
        if !in_bounds(exp.pos, exp.radius * 1.25, bounds, margin) {
            continue;
        }
        push_explosion_instance(exp, safe_time, glow_scale, out);
    }
}

fn push_shield_instance(
    shield: &RenderShield,
    time_secs: f32,
    glow_scale: f32,
    out: &mut Vec<GpuInstance>,
) {
    let mut color = shield.color.to_f32_array();
    color[3] *= glow_scale;
    // Rotate shield local +X toward `hit_angle` for directional hex-shield impact ripple flash!
    let (sin_h, cos_h) = finite_sin_cos(shield.hit_angle);
    out.push(GpuInstance {
        transform: [
            shield.pos[0],
            shield.pos[1],
            shield.radius * 1.12,
            shield.radius * 1.12,
        ],
        rot_kind: [
            cos_h,
            sin_h,
            f32::from(KIND_SHIELD_SHOCKWAVE),
            f32::from(SUB_HEX_SHIELD),
        ],
        color_primary: color,
        color_accent: [0.90, 0.99, 1.0, glow_scale],
        params: [
            finite_clamp(shield.strength_frac, 0.0, 1.0, 0.0),
            finite_clamp(shield.hit_flash, 0.0, 1.0, 0.0) * glow_scale,
            time_secs,
            shield.radius,
        ],
    });
}

fn push_explosion_instance(
    exp: &RenderExplosion,
    time_secs: f32,
    glow_scale: f32,
    out: &mut Vec<GpuInstance>,
) {
    let (subkind, scale_tier) = match exp.kind {
        ExplosionKind::Small => (SUB_STANDARD_EXPLOSION, 0.0_f32),
        ExplosionKind::Standard | ExplosionKind::Medium => (SUB_STANDARD_EXPLOSION, 1.0_f32),
        ExplosionKind::Large => (SUB_STANDARD_EXPLOSION, 2.0_f32),
        ExplosionKind::Experimental => (SUB_STANDARD_EXPLOSION, 3.0_f32),
        ExplosionKind::NukeShockwave => (SUB_NUKE_SHOCKWAVE, 3.0_f32),
        ExplosionKind::AntiNukeIntercept => (SUB_ANTINUKE_INTERCEPT, 2.0_f32),
        ExplosionKind::LaserDeflect => (SUB_LASER_DEFLECT, 0.0_f32),
        ExplosionKind::FlakBurst => (SUB_FLAK_BURST, 0.0_f32),
    };
    let mut primary = exp.primary_color.to_f32_array();
    let mut core = exp.core_color.to_f32_array();
    primary[3] *= glow_scale;
    core[3] *= glow_scale;
    out.push(GpuInstance {
        transform: [exp.pos[0], exp.pos[1], exp.radius * 1.18, exp.radius * 1.18],
        rot_kind: [
            1.0,
            0.0,
            f32::from(KIND_SHIELD_SHOCKWAVE),
            f32::from(subkind),
        ],
        color_primary: primary,
        color_accent: core,
        params: [
            finite_clamp(exp.progress, 0.0, 1.0, 0.0),
            time_secs,
            exp.radius,
            scale_tier,
        ],
    });
}

fn push_rally_lines(
    snapshot: &RenderSnapshot,
    bounds: [f32; 4],
    margin: f32,
    zoom: f32,
    out: &mut Vec<GpuInstance>,
) {
    let rally_half_w = (2.4 / zoom).max(0.08);
    let safe_time = finite_time(snapshot.time_secs);
    for rally in &snapshot.rally_lines {
        let mid = [
            f32::midpoint(rally.from[0], rally.to[0]),
            f32::midpoint(rally.from[1], rally.to[1]),
        ];
        let dx = rally.to[0] - rally.from[0];
        let dy = rally.to[1] - rally.from[1];
        let len = dx.hypot(dy);
        if len < 1e-3 || !in_bounds(mid, len * 0.5, bounds, margin) {
            continue;
        }
        let inv = 1.0 / len;
        let col = rally.color.to_f32_array();
        out.push(GpuInstance {
            transform: [mid[0], mid[1], len * 0.5, rally_half_w],
            rot_kind: [
                dx * inv,
                dy * inv,
                f32::from(KIND_OVERLAY),
                f32::from(SUB_RALLY_LINE),
            ],
            color_primary: col,
            color_accent: [0.9, 1.0, 1.0, 0.95],
            params: [len, safe_time, 0.0, 0.0],
        });
    }
}

fn push_radar_blips(
    snapshot: &RenderSnapshot,
    bounds: [f32; 4],
    margin: f32,
    zoom: f32,
    out: &mut Vec<GpuInstance>,
) {
    let blip_radius = (11.0 / zoom).clamp(0.45, 5.0);
    let safe_time = finite_time(snapshot.time_secs);
    for blip in &snapshot.radar_blips {
        if !in_bounds(blip.pos, blip_radius * 1.5, bounds, margin) {
            continue;
        }
        let col = blip.color.to_f32_array();
        let raw_phase = blip.pulse_phase + safe_time * 0.85;
        let pulse_phase = if raw_phase.is_finite() {
            raw_phase.rem_euclid(1.0)
        } else {
            0.0
        };
        out.push(GpuInstance {
            transform: [blip.pos[0], blip.pos[1], blip_radius, blip_radius],
            rot_kind: [1.0, 0.0, f32::from(KIND_OVERLAY), f32::from(SUB_RADAR_BLIP)],
            color_primary: col,
            color_accent: [1.0, 1.0, 1.0, 0.95],
            params: [
                pulse_phase,
                f32::from(move_domain_code(blip.domain)),
                0.0,
                0.0,
            ],
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn push_tactical_overlays<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    static_map: &StaticMapView<'_>,
    presentation: Presentation<'_>,
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    atlas: &UnitAtlas,
    bounds: [f32; 4],
    margin: f32,
    zoom: f32,
    strategic_blend: f32,
    out: &mut Vec<GpuInstance>,
) {
    let safe_time = finite_time(snapshot.time_secs);
    let safe_tile_size = finite_tile_size(static_map.tile_size);
    for zone in &snapshot.threat_zones {
        push_threat_ring(zone, bounds, margin, safe_time, out);
    }
    for route in &snapshot.ghost_routes {
        for zone in &route.threat_rings {
            push_threat_ring(zone, bounds, margin, safe_time, out);
        }
    }

    // Live world-space attack, AA, build/repair, laser-defense, and anti-nuke range rings
    // rendered in the same single `overlays_alpha` draw call (zero extra draw calls!).
    // Count valid visible rings so overlapping multi-select interiors attenuate cleanly and never
    // wash out the battlefield while keeping outer perimeter outlines crisp.
    let visible_ring_count = snapshot
        .range_rings
        .iter()
        .filter(|ring| is_visible_range_ring(ring, safe_tile_size, bounds, margin, zoom))
        .count();
    let ring_fill_weight = range_ring_fill_weight(visible_ring_count);
    let ring_alpha_scale = range_ring_alpha_scale(visible_ring_count);
    for ring in &snapshot.range_rings {
        push_range_ring(
            ring,
            safe_tile_size,
            bounds,
            margin,
            zoom,
            safe_time,
            ring_alpha_scale,
            ring_fill_weight,
            out,
        );
    }

    for route in &snapshot.ghost_routes {
        push_ghost_route(route, bounds, margin, zoom, safe_time, out);
    }

    // Connected `Shift` waypoint chain lines + node diamonds for selected units.
    if snapshot.show_unit_waypoints {
        for chain in &snapshot.waypoint_chains {
            push_waypoint_chain(chain, bounds, margin, zoom, safe_time, out);
        }
    }

    // Active RMB-drag line formation preview: glowing cyan slot dots + directional facing arrow!
    if let Some(preview) = &snapshot.formation_preview {
        push_formation_preview(preview, bounds, margin, zoom, safe_time, out);
    }

    push_rally_lines(snapshot, bounds, margin, zoom, out);

    if strategic_blend < 0.85 {
        let overlay_alpha = 1.0 - strategic_blend * 0.85;
        for unit in &snapshot.units {
            if !unit.radius.is_finite() || unit.radius < 0.0 {
                continue;
            }
            let slug = resolve_unit_slug(unit_code_names, unit);
            let entry = atlas.resolve_unit(slug, unit);
            let building_box = building_transform(unit.pos, entry, safe_tile_size);
            let cull_pos = building_box.map_or(unit.pos, |[x, y, _, _]| [x, y]);
            let cull_r = building_box.map_or(unit.radius * 1.8, |[_, _, hw, hh]| hw.max(hh) * 1.8);
            if !in_bounds(cull_pos, cull_r, bounds, margin) {
                continue;
            }
            push_unit_overlays(
                unit,
                slug,
                building_box,
                zoom,
                overlay_alpha,
                snapshot,
                presentation.and_then(|(_, state)| state.transports.get(&unit.id).copied()),
                out,
            );
        }
    }

    push_radar_blips(snapshot, bounds, margin, zoom, out);

    for ripple in &snapshot.order_ripples {
        push_order_ripple(ripple, bounds, margin, out);
    }

    if let Some(rect) = snapshot.selection_box
        && rect.iter().all(|v| v.is_finite())
    {
        let min_x = rect[0].min(rect[2]);
        let max_x = rect[0].max(rect[2]);
        let min_y = rect[1].min(rect[3]);
        let max_y = rect[1].max(rect[3]);
        let hw = ((max_x - min_x) * 0.5).max(0.05);
        let hh = ((max_y - min_y) * 0.5).max(0.05);
        out.push(GpuInstance {
            transform: [
                f32::midpoint(min_x, max_x),
                f32::midpoint(min_y, max_y),
                hw,
                hh,
            ],
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_OVERLAY),
                f32::from(SUB_SELECTION_BOX),
            ],
            color_primary: CYBERPUNK_HUD.selection_box_fill.to_f32_array(),
            color_accent: CYBERPUNK_HUD.selection_box_stroke.to_f32_array(),
            params: [hw * zoom, hh * zoom, 0.0, 0.0],
        });
    }
}

fn push_order_ripple(
    ripple: &RenderOrderRipple,
    bounds: [f32; 4],
    margin: f32,
    out: &mut Vec<GpuInstance>,
) {
    if ripple.progress >= 1.0 || !in_bounds(ripple.pos, ripple.radius * 1.2, bounds, margin) {
        return;
    }
    let col = ripple.color.to_f32_array();
    out.push(GpuInstance {
        transform: [
            ripple.pos[0],
            ripple.pos[1],
            ripple.radius * 1.08,
            ripple.radius * 1.08,
        ],
        rot_kind: [
            1.0,
            0.0,
            f32::from(KIND_OVERLAY),
            f32::from(SUB_ORDER_RIPPLE),
        ],
        color_primary: col,
        color_accent: [0.95, 1.0, 1.0, 1.0],
        params: [ripple.progress.clamp(0.0, 1.0), ripple.radius, 0.0, 0.0],
    });
}

struct ResolvedTurretPose {
    mount_pos: [f32; 2],
    tip_pos: [f32; 2],
    extent: f32,
    t_cos: f32,
    t_sin: f32,
    recoil: f32,
}

fn short_unit_code(code_name: &str) -> &str {
    code_name.strip_prefix("core:").unwrap_or(code_name)
}

fn is_underwater_launch(unit: &RenderUnit, entry: &UnitSpriteEntry, t_idx: usize) -> bool {
    if let Some(slots) = entry.core_slots() {
        return slots.get(t_idx).is_some_and(|slot| {
            slot.underwater || (slot.underwater_when_submerged && unit.is_submerged)
        });
    }
    unit.is_submerged
}

fn resolve_turret_tile(
    short_code: &str,
    t_idx: usize,
    turret: &crate::snapshot::RenderTurret,
    entry: &crate::unit_atlas::UnitSpriteEntry,
) -> Option<u8> {
    if entry.named_mounts {
        return entry.turret_at(t_idx);
    }
    if short_code == "modular_spider" {
        return Some(modular_spider_slot_turret_tile(turret.muzzle_style, entry));
    }
    if entry.has_explicit_slot_layout() {
        return entry.turret_at(t_idx);
    }
    let primary = entry.turret_tile?;
    // Repeated guns on single-mount hulls and custom units share the last configured mask.
    entry
        .turret_at(t_idx)
        .or(entry.secondary_turret_tile)
        .or(Some(primary))
}

fn modular_spider_slots_need_hex_fan(short_code: &str, unit: &RenderUnit) -> bool {
    short_code == "modular_spider"
        && unit.turrets.len() > 1
        && unit.turrets.iter().skip(1).all(|t| {
            let first = unit.turrets[0].offset;
            (t.offset[0] - first[0]).hypot(t.offset[1] - first[1]) < 0.05 * unit.radius.max(0.5)
        })
}

// Keep distinct authored simulation offsets. A coincident pair of visible mounts would bury one
// bearing under the other, so in that case seat the visible group on the deck sockets.
fn use_deck_layout(unit: &RenderUnit, entry: &UnitSpriteEntry) -> bool {
    let Some(slots) = entry.core_slots() else {
        return false;
    };
    let mut visible_count = 0_usize;
    for (i, t) in unit.turrets.iter().enumerate() {
        let Some(slot_i) = slots.get(i) else {
            continue;
        };
        if entry.turret_at(i).is_none() {
            continue;
        }
        visible_count += 1;
        if visible_count >= 2 {
            for (j, other) in unit.turrets[..i].iter().enumerate() {
                let Some(slot_j) = slots.get(j) else {
                    continue;
                };
                if entry.turret_at(j).is_none() {
                    continue;
                }
                let d = (t.offset[0] - other.offset[0]).hypot(t.offset[1] - other.offset[1]);
                if !d.is_finite() || d < 0.46 * (slot_i.extent + slot_j.extent) * unit.radius {
                    return true;
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn resolve_turret_pose(
    short_code: &str,
    unit: &RenderUnit,
    entry: &crate::unit_atlas::UnitSpriteEntry,
    visual_pos: [f32; 2],
    u_cos: f32,
    u_sin: f32,
    modular_slots_need_hex_fan: bool,
    deck_layout: bool,
    t_idx: usize,
    turret: &crate::snapshot::RenderTurret,
) -> ResolvedTurretPose {
    let raw_offset = [
        if turret.offset[0].is_finite() {
            turret.offset[0]
        } else {
            0.0
        },
        if turret.offset[1].is_finite() {
            turret.offset[1]
        } else {
            0.0
        },
    ];
    let is_flame_mech = short_code == "flame_mech";
    let socket = entry
        .core_slots()
        .and_then(|slots| slots.get(t_idx))
        .filter(|slot| slot.archetype.is_some());
    let local_offset = if let Some(mount) = socket
        && deck_layout
    {
        mount.offset.map(|v| v * unit.radius)
    } else if modular_slots_need_hex_fan {
        let slot_count = unit.turrets.len().clamp(1, 6);
        #[allow(clippy::cast_precision_loss)]
        let angle = std::f32::consts::FRAC_PI_6
            + (t_idx % slot_count) as f32 * (std::f32::consts::TAU / 6.0);
        let ring_r = unit.radius * 0.50;
        [angle.cos() * ring_r, angle.sin() * ring_r]
    } else if is_flame_mech {
        // Seat each independent flamer arm cleanly on the left/right shoulder sockets of the
        // single centered upper torso so the twin gauntlets never overlap across the chest.
        let sign = if raw_offset[1] < -1e-3 || (raw_offset[1].abs() <= 1e-3 && t_idx == 2) {
            -1.0_f32
        } else {
            1.0_f32
        };
        let shoulder_y = raw_offset[1].abs().max(unit.radius * 0.38);
        let shoulder_x = if raw_offset[0].abs() <= 1e-3 {
            unit.radius * 0.18
        } else {
            raw_offset[0]
        };
        [shoulder_x, sign * shoulder_y]
    } else {
        raw_offset
    };
    let world_offset = [
        local_offset[0] * u_cos - local_offset[1] * u_sin,
        local_offset[0] * u_sin + local_offset[1] * u_cos,
    ];
    let angle = if turret.angle.is_finite() {
        turret.angle
    } else {
        0.0
    };
    let (t_sin, t_cos) = angle.sin_cos();
    let barrel_length = if turret.barrel_length.is_finite() {
        turret.barrel_length
    } else {
        0.9
    };
    let is_modular_spider = short_code == "modular_spider";
    let is_heavy_tank_aa = short_code == "heavy_tank" && t_idx > 0;
    let extent = if is_modular_spider {
        // Scale down modular_spider slot turrets so up to 6 installed weapons sit cleanly
        // around the hex sovereign chassis without overlapping into a solid blob.
        (unit.radius * 0.42).max(0.28)
    } else if let Some(mount) = socket {
        (unit.radius * mount.extent).max(0.28)
    } else if is_flame_mech {
        // Keep each independent arm flamer gauntlet proportional to the centered upper torso.
        (unit.radius * 0.62).max(0.36)
    } else if is_heavy_tank_aa {
        // Keep heavy_tank's roof-mounted coaxial AA pod compact over the main twin-cannon turret.
        (unit.radius * 0.52).max(0.28)
    } else {
        (barrel_length.max(0.42) * 0.92).max(unit.radius * 0.88)
    };
    let recoil = if turret.recoil.is_finite() {
        turret.recoil.clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Physically kick the turret sprite backwards along its firing vector by `recoil`!
    let kick_world = if is_modular_spider || socket.is_some() || is_flame_mech || is_heavy_tank_aa {
        recoil * (extent * 0.24)
    } else {
        recoil * (barrel_length.max(0.55) * 0.28)
    };
    let mount_pos = [
        visual_pos[0] + world_offset[0] - t_cos * kick_world,
        visual_pos[1] + world_offset[1] - t_sin * kick_world,
    ];
    let tip_dist = entry.turret_tip_x.clamp(0.35, 0.94) * extent;
    let tip_pos = [
        mount_pos[0] + t_cos * tip_dist,
        mount_pos[1] + t_sin * tip_dist,
    ];
    ResolvedTurretPose {
        mount_pos,
        tip_pos,
        extent,
        t_cos,
        t_sin,
        recoil,
    }
}

fn modular_spider_slot_turret_tile(
    muzzle_style: MuzzleFlashStyle,
    entry: &crate::unit_atlas::UnitSpriteEntry,
) -> u8 {
    use crate::unit_atlas::TurretArchetype;
    match muzzle_style {
        MuzzleFlashStyle::Artillery => TurretArchetype::ArtyTurretT1.tile_index(),
        MuzzleFlashStyle::Tesla => TurretArchetype::LightningT1.tile_index(),
        MuzzleFlashStyle::Missile => TurretArchetype::AaSamT2.tile_index(),
        MuzzleFlashStyle::Laser => TurretArchetype::LaserPdT2.tile_index(),
        MuzzleFlashStyle::Flame => TurretArchetype::FlameBunker.tile_index(),
        MuzzleFlashStyle::Minigun => TurretArchetype::SentryT1.tile_index(),
        MuzzleFlashStyle::Railgun => TurretArchetype::PlasmaTank.tile_index(),
        MuzzleFlashStyle::Cannon => entry
            .secondary_turret_tile
            .or(entry.turret_tile)
            .unwrap_or(TurretArchetype::SpiderSlot.tile_index()),
    }
}

fn is_visible_range_ring(
    ring: &RenderRangeRing,
    tile_size: f32,
    bounds: [f32; 4],
    margin: f32,
    zoom: f32,
) -> bool {
    if !ring.radius_tiles.is_finite()
        || ring.radius_tiles <= 0.05
        || !ring.alpha.is_finite()
        || ring.alpha <= 0.01
        || !ring.pos[0].is_finite()
        || !ring.pos[1].is_finite()
    {
        return false;
    }
    let world_r = (ring.radius_tiles * finite_tile_size(tile_size)).max(0.25);
    let stroke_world = (1.6 / zoom.max(0.25)).clamp(0.03, world_r * 0.12);
    let quad_half = (world_r * 1.03).max(world_r + stroke_world * 3.0);
    in_bounds(ring.pos, quad_half, bounds, margin)
}

fn range_ring_fill_weight(active_ring_count: usize) -> f32 {
    if active_ring_count <= 1 {
        1.0
    } else if active_ring_count <= 6 {
        #[allow(clippy::cast_precision_loss)]
        let inv_sqrt = 1.0 / (active_ring_count as f32).sqrt();
        inv_sqrt
    } else {
        0.0
    }
}

fn range_ring_alpha_scale(active_ring_count: usize) -> f32 {
    if active_ring_count <= 6 {
        1.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        let scale = (6.0 / active_ring_count as f32).sqrt();
        scale.clamp(0.45, 1.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn push_range_ring(
    ring: &RenderRangeRing,
    tile_size: f32,
    bounds: [f32; 4],
    margin: f32,
    zoom: f32,
    time_secs: f32,
    alpha_scale: f32,
    fill_weight: f32,
    out: &mut Vec<GpuInstance>,
) {
    if !ring.radius_tiles.is_finite()
        || ring.radius_tiles <= 0.05
        || !ring.alpha.is_finite()
        || ring.alpha <= 0.01
        || !ring.pos[0].is_finite()
        || !ring.pos[1].is_finite()
    {
        return;
    }
    let world_r = (ring.radius_tiles * finite_tile_size(tile_size)).max(0.25);
    let stroke_world = (1.6 / zoom.max(0.25)).clamp(0.03, world_r * 0.12);
    let quad_half = (world_r * 1.03).max(world_r + stroke_world * 3.0);
    if !in_bounds(ring.pos, quad_half, bounds, margin) {
        return;
    }
    let ring_r_local = (world_r / quad_half).clamp(0.5, 0.975);
    let line_w = (stroke_world / quad_half).clamp(0.0012, 0.09);
    let dash_count = if ring.dashed {
        (world_r * 2.4).clamp(16.0, 96.0).round()
    } else {
        0.0
    };
    let col = ring.kind.default_color().to_f32_array();
    let alpha = (ring.alpha.clamp(0.0, 1.0) * alpha_scale.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let accent = [
        col[0] + (1.0 - col[0]) * 0.58,
        col[1] + (1.0 - col[1]) * 0.58,
        col[2] + (1.0 - col[2]) * 0.58,
        fill_weight.clamp(0.0, 1.0),
    ];
    out.push(GpuInstance {
        transform: [ring.pos[0], ring.pos[1], quad_half, quad_half],
        rot_kind: [1.0, 0.0, f32::from(KIND_OVERLAY), f32::from(SUB_RANGE_RING)],
        color_primary: [col[0], col[1], col[2], alpha],
        color_accent: accent,
        params: [line_w, dash_count, time_secs, ring_r_local],
    });
}

fn push_threat_ring(
    zone: &RenderThreatZone,
    bounds: [f32; 4],
    margin: f32,
    time_secs: f32,
    out: &mut Vec<GpuInstance>,
) {
    if !in_bounds(zone.center, zone.radius * 1.15, bounds, margin) {
        return;
    }
    let col = zone.color.to_f32_array();
    out.push(GpuInstance {
        transform: [
            zone.center[0],
            zone.center[1],
            zone.radius * 1.04,
            zone.radius * 1.04,
        ],
        rot_kind: [
            1.0,
            0.0,
            f32::from(KIND_OVERLAY),
            f32::from(SUB_THREAT_RING),
        ],
        color_primary: col,
        color_accent: CYBERPUNK_HUD.alert_danger.to_f32_array(),
        params: [
            finite_clamp(zone.severity, 0.15, 1.0, 0.5),
            if zone.is_anti_air { 1.0 } else { 0.0 },
            time_secs,
            zone.radius,
        ],
    });
}

fn push_ghost_route(
    route: &RenderGhostRoute,
    bounds: [f32; 4],
    margin: f32,
    zoom: f32,
    time_secs: f32,
    out: &mut Vec<GpuInstance>,
) {
    if route.waypoints.len() < 2 {
        return;
    }
    let half_w = (7.2 / zoom).clamp(0.20, 2.1);
    let col = route.color.to_f32_array();
    let accent = if route.is_flank {
        [0.82, 0.99, 1.0, 1.0]
    } else {
        [1.0, 0.90, 0.55, 1.0]
    };
    let mut cumulative_dist = 0.0_f32;

    for pair in route.waypoints.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len < 1e-4 {
            continue;
        }
        let mid = [f32::midpoint(a[0], b[0]), f32::midpoint(a[1], b[1])];
        if in_bounds(mid, len * 0.5 + half_w, bounds, margin) {
            let inv = 1.0 / len;
            out.push(GpuInstance {
                transform: [mid[0], mid[1], len * 0.5 + half_w * 0.25, half_w],
                rot_kind: [
                    dx * inv,
                    dy * inv,
                    f32::from(KIND_OVERLAY),
                    f32::from(SUB_FLANK_GHOST_SEGMENT),
                ],
                color_primary: col,
                color_accent: accent,
                params: [
                    len,
                    cumulative_dist,
                    time_secs,
                    finite_clamp(route.confidence, 0.35, 1.0, 0.7),
                ],
            });
        }
        cumulative_dist += len;
    }

    let node_r = (6.5 / zoom).clamp(0.22, 2.2);
    for (idx, &wp) in route.waypoints.iter().enumerate().skip(1) {
        if !in_bounds(wp, node_r * 1.5, bounds, margin) {
            continue;
        }
        let is_end = idx + 1 == route.waypoints.len();
        let r = if is_end { node_r * 1.45 } else { node_r * 0.9 };
        out.push(GpuInstance {
            transform: [wp[0], wp[1], r, r],
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_OVERLAY),
                f32::from(SUB_WAYPOINT_NODE),
            ],
            color_primary: col,
            color_accent: accent,
            params: [if is_end { 1.0 } else { 0.0 }, time_secs, 0.0, 0.0],
        });
    }
}

fn push_waypoint_chain(
    chain: &RenderWaypointChain,
    bounds: [f32; 4],
    margin: f32,
    zoom: f32,
    time_secs: f32,
    out: &mut Vec<GpuInstance>,
) {
    if chain.points.len() < 2 {
        return;
    }
    let half_w = (4.2 / zoom).clamp(0.11, 1.35);
    let col = chain.color.to_f32_array();
    let accent = if chain.is_attack {
        [1.0, 0.86, 0.82, 1.0]
    } else if chain.is_patrol {
        [0.80, 1.0, 0.88, 1.0]
    } else {
        [0.86, 0.99, 1.0, 1.0]
    };
    let mut cumulative_dist = 0.0_f32;

    for pair in chain.points.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len < 1e-4 {
            continue;
        }
        let mid = [f32::midpoint(a[0], b[0]), f32::midpoint(a[1], b[1])];
        if in_bounds(mid, len * 0.5 + half_w, bounds, margin) {
            let inv = 1.0 / len;
            out.push(GpuInstance {
                transform: [mid[0], mid[1], len * 0.5 + half_w * 0.2, half_w],
                rot_kind: [
                    dx * inv,
                    dy * inv,
                    f32::from(KIND_OVERLAY),
                    f32::from(SUB_WAYPOINT_CHAIN_SEGMENT),
                ],
                color_primary: col,
                color_accent: accent,
                params: [
                    len,
                    cumulative_dist,
                    time_secs,
                    if chain.is_attack { 1.0 } else { 0.0 },
                ],
            });
        }
        cumulative_dist += len;
    }

    let node_r = (5.8 / zoom).clamp(0.20, 1.8);
    for (idx, &wp) in chain.points.iter().enumerate().skip(1) {
        if !in_bounds(wp, node_r * 1.6, bounds, margin) {
            continue;
        }
        let is_end = idx + 1 == chain.points.len();
        let r = if is_end { node_r * 1.42 } else { node_r * 0.92 };
        out.push(GpuInstance {
            transform: [wp[0], wp[1], r, r],
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_OVERLAY),
                f32::from(SUB_WAYPOINT_NODE),
            ],
            color_primary: col,
            color_accent: accent,
            params: [if is_end { 1.0 } else { 0.0 }, time_secs, 0.0, 0.0],
        });
    }
}

fn push_formation_preview(
    preview: &RenderFormationPreview,
    bounds: [f32; 4],
    margin: f32,
    zoom: f32,
    time_secs: f32,
    out: &mut Vec<GpuInstance>,
) {
    if preview.slots.is_empty() {
        return;
    }
    let col = preview.color.to_f32_array();
    let accent = [0.90, 1.0, 1.0, 1.0];

    // Subtle connecting spine line along the RMB-dragged formation axis.
    if let (Some(&first), Some(&last)) = (preview.slots.first(), preview.slots.last()) {
        let dx = last[0] - first[0];
        let dy = last[1] - first[1];
        let len = dx.hypot(dy);
        if len > 0.05 {
            let mid = [
                f32::midpoint(first[0], last[0]),
                f32::midpoint(first[1], last[1]),
            ];
            let half_w = (3.4 / zoom).clamp(0.09, 0.95);
            if in_bounds(mid, len * 0.5 + half_w, bounds, margin) {
                let inv = 1.0 / len;
                out.push(GpuInstance {
                    transform: [mid[0], mid[1], len * 0.5, half_w],
                    rot_kind: [
                        dx * inv,
                        dy * inv,
                        f32::from(KIND_OVERLAY),
                        f32::from(SUB_WAYPOINT_CHAIN_SEGMENT),
                    ],
                    color_primary: [col[0], col[1], col[2], 0.72],
                    color_accent: accent,
                    params: [len, 0.0, time_secs, 0.0],
                });
            }
        }
    }

    // Glowing cyan landing slot dots at every exact unit formation coordinate.
    let slot_r = (8.5 / zoom).clamp(0.32, 1.45);
    for (idx, &slot) in preview.slots.iter().enumerate() {
        if !in_bounds(slot, slot_r * 1.5, bounds, margin) {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let phase = idx as f32 * 0.35;
        out.push(GpuInstance {
            transform: [slot[0], slot[1], slot_r, slot_r],
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_OVERLAY),
                f32::from(SUB_FORMATION_SLOT),
            ],
            color_primary: col,
            color_accent: accent,
            params: [time_secs, phase, 0.0, 0.0],
        });
    }

    // Directional facing chevron/arrow perpendicular to the formation line!
    let (f_sin, f_cos) = finite_sin_cos(preview.facing_angle);
    let mid_idx = preview.slots.len() / 2;
    let center = if preview.slots.len() >= 2 {
        let first = preview.slots[0];
        let last = preview.slots[preview.slots.len() - 1];
        [
            f32::midpoint(first[0], last[0]),
            f32::midpoint(first[1], last[1]),
        ]
    } else {
        preview.slots[mid_idx]
    };
    let arrow_half_len = (18.0 / zoom).clamp(0.68, 2.4);
    let arrow_half_w = arrow_half_len * 0.72;
    let arrow_pos = [
        center[0] + f_cos * (slot_r * 1.15 + arrow_half_len * 0.75),
        center[1] + f_sin * (slot_r * 1.15 + arrow_half_len * 0.75),
    ];
    if in_bounds(arrow_pos, arrow_half_len * 1.5, bounds, margin) {
        out.push(GpuInstance {
            transform: [arrow_pos[0], arrow_pos[1], arrow_half_len, arrow_half_w],
            rot_kind: [
                f_cos,
                f_sin,
                f32::from(KIND_OVERLAY),
                f32::from(SUB_FORMATION_ARROW),
            ],
            color_primary: col,
            color_accent: accent,
            params: [time_secs, 0.0, 0.0, 0.0],
        });
    }
}

fn is_resource_pulse_structure(unit: &RenderUnit, slug: Option<&str>) -> bool {
    if unit.chassis_shape == ChassisShape::Extractor {
        return true;
    }
    if unit.chassis_shape == ChassisShape::Factory {
        if unit.strategic_icon == StrategicIcon::Resource {
            return true;
        }
        if let Some(s) = slug {
            let lower = s.to_ascii_lowercase();
            if lower.contains("fabricator") || lower.contains("extractor") {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn push_unit_overlays(
    unit: &RenderUnit,
    slug: Option<&str>,
    building_box: Option<[f32; 4]>,
    zoom: f32,
    alpha: f32,
    snapshot: &RenderSnapshot,
    cargo: Option<TransportOccupancy>,
    out: &mut Vec<GpuInstance>,
) {
    let time_secs = finite_time(snapshot.time_secs);
    let always_show_hp_bars = snapshot.always_show_hp_bars;
    let visual_pos = if let Some([x, y, _, _]) = building_box {
        [x, y]
    } else {
        [
            unit.pos[0],
            unit.pos[1] - finite_nonneg(unit.altitude) * 0.35,
        ]
    };

    if unit.selected || unit.hovered {
        let col = if unit.selected {
            CYBERPUNK_HUD.accent_cyan.to_f32_array()
        } else {
            CYBERPUNK_HUD.text_primary.to_f32_array()
        };
        let (bracket_x, bracket_y) = if let Some([_, _, hw, hh]) = building_box {
            let scale = if unit.selected { 1.10 } else { 1.05 };
            (hw * scale, hh * scale)
        } else {
            let r = unit.radius * if unit.selected { 1.40 } else { 1.34 };
            (r, r)
        };
        out.push(GpuInstance {
            transform: [visual_pos[0], visual_pos[1], bracket_x, bracket_y],
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_OVERLAY),
                f32::from(SUB_SELECTION_BRACKET),
            ],
            color_primary: [
                col[0],
                col[1],
                col[2],
                alpha * if unit.selected { 0.96 } else { 0.72 },
            ],
            color_accent: [0.92, 1.0, 1.0, alpha],
            params: [if unit.selected { 1.0 } else { 0.0 }, time_secs, 0.0, 0.0],
        });

        // Crisp control-group badge pip (`0..=9`) at top-right corner of selected grouped units!
        if unit.selected
            && let Some(group_digit) = unit.control_group
            && group_digit <= 9
        {
            let badge_r = (6.8 / zoom).clamp(0.24, 0.52);
            let badge_pos = [
                visual_pos[0] + bracket_x * 0.88,
                visual_pos[1] - bracket_y * 0.88,
            ];
            out.push(GpuInstance {
                transform: [badge_pos[0], badge_pos[1], badge_r, badge_r],
                rot_kind: [
                    1.0,
                    0.0,
                    f32::from(KIND_OVERLAY),
                    f32::from(SUB_GROUP_BADGE),
                ],
                color_primary: [0.05, 0.08, 0.14, 0.94 * alpha],
                color_accent: [col[0], col[1], col[2], alpha],
                params: [f32::from(group_digit), time_secs, 0.0, 0.0],
            });
        }
    }

    let hp_clamped = if unit.hp_frac.is_finite() {
        unit.hp_frac.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let shield_clamped = if unit.shield_frac.is_finite() {
        unit.shield_frac.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let build_clamped = if unit.build_frac.is_finite() {
        unit.build_frac.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let special_clamped = if unit.special_charge_frac.is_finite() {
        unit.special_charge_frac.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let prod_clamped = if unit.production_progress.is_finite() {
        unit.production_progress.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let trail_hp = unit
        .trailing_hp_frac
        .filter(|v| v.is_finite())
        .map_or(0.0, |v| v.clamp(0.0, 1.0));
    let has_trailing_damage = trail_hp > hp_clamped + 0.005;
    let is_resource_structure = is_resource_pulse_structure(unit, slug);
    let is_production_factory =
        unit.chassis_shape == ChassisShape::Factory && !is_resource_structure;
    let legacy_factory_queue_frac =
        if is_production_factory && build_clamped >= 0.99 && special_clamped > 0.01 {
            special_clamped
        } else {
            0.0
        };
    let effective_production_frac = if prod_clamped > 0.0 {
        prod_clamped
    } else {
        legacy_factory_queue_frac
    };
    let has_production_bar = effective_production_frac > 0.0;
    let has_energy_charge_bar = !is_resource_structure
        && !is_production_factory
        && special_clamped > 0.01
        && (unit.selected || special_clamped < 0.99);
    let is_damaged = hp_clamped < 1.0 || has_trailing_damage;
    let show_hp_bar = is_damaged && (unit.selected || always_show_hp_bars);
    let show_cargo_bar =
        (unit.selected || always_show_hp_bars) && cargo.is_some_and(|hold| hold.capacity > 0);
    let show_shield_bar = shield_clamped > 0.01;
    let show_build_bar = build_clamped < 0.99;
    let show_bars = show_hp_bar
        || show_cargo_bar
        || show_shield_bar
        || show_build_bar
        || has_production_bar
        || has_energy_charge_bar;
    if !show_bars {
        return;
    }

    let bar_half_w = if let Some([_, _, hw, _]) = building_box {
        (hw * 0.85).max(12.0 / zoom)
    } else {
        (unit.radius * 0.95).max(12.0 / zoom)
    };
    let bar_half_h = (2.4 / zoom).clamp(0.06, 0.22);
    let top_extent = if let Some([_, _, _, hh]) = building_box {
        hh * 1.08
    } else {
        unit.radius * 1.38
    };
    let mut bar_y = visual_pos[1] - top_extent - bar_half_h * 1.5;

    if show_hp_bar {
        let hp_color = health_bar_color(hp_clamped).to_f32_array();
        out.push(GpuInstance {
            transform: [visual_pos[0], bar_y, bar_half_w, bar_half_h],
            rot_kind: [1.0, 0.0, f32::from(KIND_OVERLAY), f32::from(SUB_STATUS_BAR)],
            color_primary: [hp_color[0], hp_color[1], hp_color[2], alpha],
            color_accent: [0.04, 0.06, 0.10, 0.85 * alpha],
            params: [hp_clamped, 4.0, trail_hp, 0.0],
        });
        bar_y -= bar_half_h * 2.5;
    }

    if (unit.selected || always_show_hp_bars)
        && let Some(cargo) = cargo.filter(|hold| hold.capacity > 0)
    {
        let slots = f32::from(cargo.capacity);
        let width_px = (bar_half_w * 2.0 * zoom + if cargo.capacity > 10 { 20.0 } else { 0.0 })
            .max((slots * 5.0).min(120.0));
        let half_height = 2.0 / zoom;
        out.push(GpuInstance {
            transform: [
                visual_pos[0],
                bar_y - half_height,
                width_px * 0.5 / zoom,
                half_height,
            ],
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_OVERLAY),
                f32::from(SUB_CARGO_SLOTS),
            ],
            color_primary: [0.09, 0.42, 1.0, 0.96 * alpha],
            color_accent: [0.45, 0.76, 1.0, 0.85 * alpha],
            params: [
                f32::from(cargo.used.min(cargo.capacity)),
                slots,
                width_px / slots,
                0.0,
            ],
        });
        bar_y -= 2.0 * half_height + 1.5 * bar_half_h;
    }

    if shield_clamped > 0.01 {
        let sh_color = CYBERPUNK_HUD.shield_cyan.to_f32_array();
        out.push(GpuInstance {
            transform: [visual_pos[0], bar_y, bar_half_w, bar_half_h * 0.85],
            rot_kind: [1.0, 0.0, f32::from(KIND_OVERLAY), f32::from(SUB_STATUS_BAR)],
            color_primary: [sh_color[0], sh_color[1], sh_color[2], alpha],
            color_accent: [0.04, 0.07, 0.12, 0.82 * alpha],
            params: [shield_clamped, 4.0, 0.0, 0.0],
        });
        bar_y -= bar_half_h * 2.3;
    }

    // Crisp cyan world-space production / upgrade / revert progress bar for ANY producer or
    // upgrading/reverting structure (factories, command_center, carrier, flying_fortress,
    // nautilus, heavy_missile_ship, extractors, fabricators, turrets, depots, etc.).
    if has_production_bar {
        let queue_color = CYBERPUNK_HUD.accent_cyan.to_f32_array();
        out.push(GpuInstance {
            transform: [visual_pos[0], bar_y, bar_half_w, bar_half_h * 0.85],
            rot_kind: [1.0, 0.0, f32::from(KIND_OVERLAY), f32::from(SUB_STATUS_BAR)],
            color_primary: [queue_color[0], queue_color[1], queue_color[2], alpha],
            color_accent: [0.03, 0.08, 0.12, 0.86 * alpha],
            params: [effective_production_frac, 5.0, 0.0, 0.0],
        });
        bar_y -= bar_half_h * 2.25;
    }

    // Energy / ammo / silo warhead recharge bar when present on unit snapshot.
    if has_energy_charge_bar {
        let energy_color = CYBERPUNK_HUD.energy_amber.to_f32_array();
        out.push(GpuInstance {
            transform: [visual_pos[0], bar_y, bar_half_w, bar_half_h * 0.78],
            rot_kind: [1.0, 0.0, f32::from(KIND_OVERLAY), f32::from(SUB_STATUS_BAR)],
            color_primary: [energy_color[0], energy_color[1], energy_color[2], alpha],
            color_accent: [0.09, 0.06, 0.03, 0.82 * alpha],
            params: [special_clamped, 4.0, 0.0, 0.0],
        });
        bar_y -= bar_half_h * 2.15;
    }

    if build_clamped < 0.99 {
        let build_color = CYBERPUNK_HUD.energy_amber.to_f32_array();
        out.push(GpuInstance {
            transform: [visual_pos[0], bar_y, bar_half_w, bar_half_h * 0.85],
            rot_kind: [1.0, 0.0, f32::from(KIND_OVERLAY), f32::from(SUB_STATUS_BAR)],
            color_primary: [build_color[0], build_color[1], build_color[2], alpha],
            color_accent: [0.08, 0.06, 0.03, 0.82 * alpha],
            params: [build_clamped, 5.0, 0.0, 0.0],
        });
    }
}

fn health_bar_color(hp_frac: f32) -> Rgba8 {
    if hp_frac > 0.60 {
        CYBERPUNK_HUD.health_high
    } else if hp_frac >= 0.25 {
        CYBERPUNK_HUD.health_mid
    } else {
        CYBERPUNK_HUD.health_low
    }
}

fn fog_ghost_strategic_icon(code_name: &str) -> StrategicIcon {
    let short = short_unit_code(code_name);
    if short.contains("nuke") {
        StrategicIcon::Nuclear
    } else if short.contains("extractor")
        || short.contains("fabricator")
        || short.contains("deposit")
    {
        StrategicIcon::Resource
    } else if short.contains("turret")
        || short.contains("defense")
        || short.contains("wall")
        || short.contains("sam")
        || short.contains("radar")
    {
        StrategicIcon::Defense
    } else if short.contains("experimental") {
        StrategicIcon::Experimental
    } else {
        StrategicIcon::Factory
    }
}

fn push_strategic_icons(
    snapshot: &RenderSnapshot,
    bounds: [f32; 4],
    margin: f32,
    zoom: f32,
    strategic_blend: f32,
    out: &mut Vec<GpuInstance>,
) {
    let base_screen_half_px = 9.5;
    // Last-seen remembered structures remain visible in strategic view as muted hollow icons
    // derived exclusively from `snapshot.fog_ghosts` (never refreshing through fog).
    for ghost in &snapshot.fog_ghosts {
        let radius = if ghost.radius.is_finite() {
            ghost.radius.clamp(0.35, 12.0)
        } else {
            1.0
        };
        let icon_half = (base_screen_half_px * 1.04 / zoom).max(radius * 0.92);
        if !in_bounds(ghost.pos, icon_half * 1.4, bounds, margin) {
            continue;
        }
        let team_col = render_team_color(ghost.team).to_f32_array();
        let muted_accent = [
            team_col[0] * 0.58 + 0.24,
            team_col[1] * 0.58 + 0.30,
            team_col[2] * 0.58 + 0.36,
            (if ghost.is_complete { 0.62 } else { 0.46 }) * strategic_blend,
        ];
        out.push(GpuInstance {
            transform: [ghost.pos[0], ghost.pos[1], icon_half, icon_half],
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_STRATEGIC_ICON),
                f32::from(strategic_icon_code(fog_ghost_strategic_icon(
                    &ghost.code_name,
                ))),
            ],
            color_primary: [0.08, 0.14, 0.20, 0.20 * strategic_blend],
            color_accent: muted_accent,
            params: [1.0, 0.0, 0.0, -1.0],
        });
    }

    for unit in &snapshot.units {
        if !unit.radius.is_finite() || unit.radius < 0.0 {
            continue;
        }
        let tier_scale = match unit.tier {
            4 => 1.55,
            3 => 1.26,
            2 => 1.10,
            _ => 0.94,
        };
        let icon_half = (base_screen_half_px * tier_scale / zoom).max(unit.radius * 0.95);
        if !in_bounds(unit.pos, icon_half * 1.4, bounds, margin) {
            continue;
        }
        let accent = effective_unit_team_color(unit).to_f32_array();
        out.push(GpuInstance {
            transform: [unit.pos[0], unit.pos[1], icon_half, icon_half],
            rot_kind: [
                1.0,
                0.0,
                f32::from(KIND_STRATEGIC_ICON),
                f32::from(strategic_icon_code(unit.strategic_icon)),
            ],
            color_primary: [0.04, 0.06, 0.11, 0.94 * strategic_blend],
            color_accent: [accent[0], accent[1], accent[2], strategic_blend],
            params: [
                f32::from(unit.tier.clamp(1, 4)),
                f32::from(move_domain_code(unit.domain)),
                if unit.selected { 1.0 } else { 0.0 },
                if unit.hp_frac.is_finite() {
                    unit.hp_frac.clamp(0.0, 1.0)
                } else {
                    0.0
                },
            ],
        });
    }
}
