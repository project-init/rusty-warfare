//! Procedural high-fidelity top-down natural landmark prop sprite atlas (`1024×1024` RGBA8 with five mip levels).
//!
//! Generates 60 crisp `128×128` top-down natural sprites (`15` [`RenderPropKind`] archetypes × `4`
//! deterministic visual variants each) with unified north-west sunlight, soft directional south-east
//! drop shadows, organic foliage canopies, rock striations, craters, ruins, bunkers, ice spires,
//! glowing lava vents, and snowdrifts.

use std::sync::OnceLock;

use rw_types::BiomeKind;

use crate::atlas::Atlas;
use crate::snapshot::RenderPropKind;

/// Side length of the square GPU prop atlas texture in pixels (`1024×1024`).
pub const PROP_ATLAS_DIM: u32 = 1_024;
/// Side length of each individual landmark prop tile in pixels (`128×128`).
pub const PROP_TILE_SIZE: u32 = crate::atlas::TILE_SIZE;
/// Number of prop tiles per row and per column (`1024 / 128 = 8`).
pub const PROP_TILES_PER_ROW: u32 = PROP_ATLAS_DIM / PROP_TILE_SIZE;
/// Number of visual variants generated per [`RenderPropKind`] (`4`).
pub const PROP_VARIANTS: u8 = 4;
/// Base-level size of the `1024×1024` `Rgba8Unorm` prop atlas (`4 MB`).
pub const PROP_ATLAS_VRAM_BYTES: u64 = (PROP_ATLAS_DIM as u64) * (PROP_ATLAS_DIM as u64) * 4;

/// Dedicated `PropAtlas` tile index (`60`) for tropical mossy volcanic crag peaks (`DarkArchipelago`).
pub const PROP_TILE_MOUNTAIN_TROPICAL: u8 = 60;
/// Dedicated `PropAtlas` tile index (`61`) for snow-capped alpine mountain peaks (`ToxicHighlands`).
pub const PROP_TILE_MOUNTAIN_ALPINE_SNOW: u8 = 61;
/// Dedicated `PropAtlas` tile indices (`62..=63`) for lava-safe dark basalt bridge piers (zero water foam).
pub const PROP_TILE_LAVA_PILING_0: u8 = 62;
/// Second variant (`63`) of lava-safe dark basalt bridge piers.
pub const PROP_TILE_LAVA_PILING_1: u8 = 63;

/// Resident `1024×1024` `RGBA8` procedural landmark prop atlas shared by GPU & CPU renderers.
#[derive(Clone, Debug)]
pub struct PropAtlas {
    /// Tight row-major `RGBA8` texels (`PROP_ATLAS_DIM * PROP_ATLAS_DIM * 4` bytes).
    pub pixels: Vec<u8>,
    mips: OnceLock<Vec<Vec<u8>>>,
}

impl PropAtlas {
    /// Generates all `15 × 4 = 60` landmark prop sprites deterministically on the CPU.
    #[must_use]
    pub fn generate() -> Self {
        let byte_len = (PROP_ATLAS_DIM as usize)
            .saturating_mul(PROP_ATLAS_DIM as usize)
            .saturating_mul(4);
        let mut pixels = vec![0_u8; byte_len];
        let mut scratch = DilateScratch::new();

        for kind_idx in 0..u8::try_from(RenderPropKind::COUNT).unwrap_or(15) {
            let Some(kind) = RenderPropKind::from_u8(kind_idx) else {
                continue;
            };
            for variant in 0..PROP_VARIANTS {
                let tile_idx = prop_tile_index(kind, variant);
                paint_prop_tile(&mut pixels, &mut scratch, tile_idx, kind, variant);
            }
        }

        // Paint dedicated biome-matched mountain peaks & lava-safe basalt piers into slots 60..=63.
        paint_extra_prop_tile(
            &mut pixels,
            &mut scratch,
            PROP_TILE_MOUNTAIN_TROPICAL,
            |c| {
                paint_mountain_peak_biome(c, 5.17, MountainBiomeStyle::TropicalVolcanicCrag);
            },
        );
        paint_extra_prop_tile(
            &mut pixels,
            &mut scratch,
            PROP_TILE_MOUNTAIN_ALPINE_SNOW,
            |c| {
                paint_mountain_peak_biome(c, 6.43, MountainBiomeStyle::SnowAlpine);
            },
        );
        paint_extra_prop_tile(&mut pixels, &mut scratch, PROP_TILE_LAVA_PILING_0, |c| {
            paint_lava_bridge_piling(c, 1.31);
        });
        paint_extra_prop_tile(&mut pixels, &mut scratch, PROP_TILE_LAVA_PILING_1, |c| {
            paint_lava_bridge_piling(c, 3.89);
        });

        Self {
            pixels,
            mips: OnceLock::new(),
        }
    }

    pub(crate) fn texture(&self) -> Atlas<'_> {
        Atlas {
            dim: PROP_ATLAS_DIM,
            pixels: &self.pixels,
            mips: &self.mips,
        }
    }

    /// Bilinearly sample the original tile at normalized local coordinates in `[-1, 1]`.
    #[must_use]
    pub fn sample_tile_bilinear(&self, tile_idx: u8, local_p: [f32; 2]) -> [f32; 4] {
        self.texture().sampler(128.).sample(tile_idx, local_p)
    }
}

static GLOBAL_PROP_ATLAS: OnceLock<PropAtlas> = OnceLock::new();

/// Returns the lazily initialized global `1024×1024` natural landmark [`PropAtlas`].
#[must_use]
pub fn global_prop_atlas() -> &'static PropAtlas {
    GLOBAL_PROP_ATLAS.get_or_init(PropAtlas::generate)
}

/// Maps a [`RenderPropKind`] and `variant` into its `0..60` atlas tile index.
#[must_use]
pub const fn prop_tile_index(kind: RenderPropKind, variant: u8) -> u8 {
    kind.as_u8() * PROP_VARIANTS + (variant % PROP_VARIANTS)
}

/// Maps a [`RenderPropKind`], `variant`, active [`BiomeKind`], and `near_lava` flag into the
/// exact biome-matched `0..64` atlas tile index:
/// - `MountainPeak` selects one of 6 bespoke biome mountain peaks (snow-capped ONLY in Snow/Arctic!).
/// - `BridgePiling` selects dark basalt lava-safe piers (ZERO water foam) when `near_lava` is true.
#[must_use]
pub const fn prop_tile_index_for_biome(
    kind: RenderPropKind,
    variant: u8,
    biome: BiomeKind,
    near_lava: bool,
) -> u8 {
    match kind {
        RenderPropKind::MountainPeak => match biome {
            BiomeKind::NeonRidge => prop_tile_index(RenderPropKind::MountainPeak, 0),
            BiomeKind::AshDesert => prop_tile_index(RenderPropKind::MountainPeak, 1),
            BiomeKind::SlagCaldera => prop_tile_index(RenderPropKind::MountainPeak, 2),
            BiomeKind::AcidWetlands => prop_tile_index(RenderPropKind::MountainPeak, 3),
            BiomeKind::DarkArchipelago => PROP_TILE_MOUNTAIN_TROPICAL,
            BiomeKind::ToxicHighlands => PROP_TILE_MOUNTAIN_ALPINE_SNOW,
        },
        RenderPropKind::BridgePiling if near_lava => {
            if variant.is_multiple_of(2) {
                PROP_TILE_LAVA_PILING_0
            } else {
                PROP_TILE_LAVA_PILING_1
            }
        }
        _ => prop_tile_index(kind, variant),
    }
}

struct TileCanvas<'a> {
    pixels: &'a mut [u8],
    origin_x: usize,
    origin_y: usize,
}

impl TileCanvas<'_> {
    fn blend_px(&mut self, lx: usize, ly: usize, rgba: [f32; 4]) {
        // Keep 2 px transparent guard border around every 128x128 tile.
        let dim = PROP_TILE_SIZE as usize;
        if lx < 2 || ly < 2 || lx >= dim - 2 || ly >= dim - 2 {
            return;
        }
        let sa = rgba[3].clamp(0.0, 1.0);
        if sa <= 0.002 {
            return;
        }
        let gx = self.origin_x + lx;
        let gy = self.origin_y + ly;
        let off = (gy * (PROP_ATLAS_DIM as usize) + gx) * 4;
        let da = f32::from(self.pixels[off + 3]) / 255.0;
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 1e-5 {
            return;
        }
        for (c, &src_ch) in rgba.iter().enumerate().take(3) {
            let sc = src_ch.clamp(0.0, 1.0);
            let dc = f32::from(self.pixels[off + c]) / 255.0;
            let oc = (sc * sa + dc * da * (1.0 - sa)) / out_a;
            self.pixels[off + c] = f32_to_u8(oc);
        }
        self.pixels[off + 3] = f32_to_u8(out_a);
    }

    fn paint_pixel_fn(&mut self, mut eval: impl FnMut(f32, f32) -> [f32; 4]) {
        let dim = PROP_TILE_SIZE as usize;
        #[allow(clippy::cast_precision_loss)]
        let inv = 2.0 / (dim as f32);
        for ly in 2..(dim - 2) {
            #[allow(clippy::cast_precision_loss)]
            let py = (ly as f32 + 0.5) * inv - 1.0;
            for lx in 2..(dim - 2) {
                #[allow(clippy::cast_precision_loss)]
                let px = (lx as f32 + 0.5) * inv - 1.0;
                let col = eval(px, py);
                if col[3] > 0.002 {
                    self.blend_px(lx, ly, col);
                }
            }
        }
    }
}

struct DilateScratch {
    cur: Vec<[u8; 4]>,
    next: Vec<[u8; 4]>,
    has_cur: Vec<bool>,
    has_next: Vec<bool>,
}

impl DilateScratch {
    fn new() -> Self {
        let len = (PROP_TILE_SIZE as usize) * (PROP_TILE_SIZE as usize);
        Self {
            cur: vec![[0_u8; 4]; len],
            next: vec![[0_u8; 4]; len],
            has_cur: vec![false; len],
            has_next: vec![false; len],
        }
    }
}

fn paint_prop_tile(
    pixels: &mut [u8],
    scratch: &mut DilateScratch,
    tile_idx: u8,
    kind: RenderPropKind,
    variant: u8,
) {
    let col = (u32::from(tile_idx) % PROP_TILES_PER_ROW) as usize;
    let row = (u32::from(tile_idx) / PROP_TILES_PER_ROW) as usize;
    let mut canvas = TileCanvas {
        pixels,
        origin_x: col * (PROP_TILE_SIZE as usize),
        origin_y: row * (PROP_TILE_SIZE as usize),
    };
    let seed = f32::from(variant) * 1.732_05 + f32::from(kind.as_u8()) * 7.31;

    match kind {
        RenderPropKind::PineTree => paint_pine_tree(&mut canvas, seed),
        RenderPropKind::BroadleafTree => paint_broadleaf_tree(&mut canvas, seed),
        RenderPropKind::PalmTree => paint_palm_tree(&mut canvas, seed),
        RenderPropKind::DeadTree => paint_dead_tree(&mut canvas, seed),
        RenderPropKind::Boulder => paint_boulder(&mut canvas, seed),
        RenderPropKind::RockOutcrop => paint_rock_outcrop(&mut canvas, seed),
        RenderPropKind::MountainPeak => {
            let style = match variant % PROP_VARIANTS {
                1 => MountainBiomeStyle::DesertSandstoneMesa,
                2 => MountainBiomeStyle::VolcanicCalderaPeak,
                3 => MountainBiomeStyle::SwampShaleCrag,
                _ => MountainBiomeStyle::TemperateMossyGranite,
            };
            paint_mountain_peak_biome(&mut canvas, seed, style);
        }
        RenderPropKind::Crater => paint_crater(&mut canvas, seed),
        RenderPropKind::RuinWall => paint_ruin_wall(&mut canvas, seed),
        RenderPropKind::ConcreteBunker => paint_concrete_bunker(&mut canvas, seed),
        RenderPropKind::BridgePiling => paint_bridge_piling(&mut canvas, seed),
        RenderPropKind::MarshReeds => paint_marsh_reeds(&mut canvas, seed),
        RenderPropKind::IceSpire => paint_ice_spire(&mut canvas, seed),
        RenderPropKind::LavaVent => paint_lava_vent(&mut canvas, seed),
        RenderPropKind::SnowDrift => paint_snow_drift(&mut canvas, seed),
    }

    // Dilate edge RGB into transparent neighbor texels (alpha remains 0) so GPU/CPU bilinear
    // filtering never pulls black (0,0,0) dark halos around bright snowdrifts, ice, or canopies!
    dilate_transparent_rgb(pixels, scratch, tile_idx);
}

fn paint_extra_prop_tile(
    pixels: &mut [u8],
    scratch: &mut DilateScratch,
    tile_idx: u8,
    paint: impl FnOnce(&mut TileCanvas<'_>),
) {
    let col = (u32::from(tile_idx) % PROP_TILES_PER_ROW) as usize;
    let row = (u32::from(tile_idx) / PROP_TILES_PER_ROW) as usize;
    let mut canvas = TileCanvas {
        pixels,
        origin_x: col * (PROP_TILE_SIZE as usize),
        origin_y: row * (PROP_TILE_SIZE as usize),
    };
    paint(&mut canvas);
    dilate_transparent_rgb(pixels, scratch, tile_idx);
}

fn dilate_transparent_rgb(pixels: &mut [u8], scratch: &mut DilateScratch, tile_idx: u8) {
    let col = (u32::from(tile_idx) % PROP_TILES_PER_ROW) as usize;
    let row = (u32::from(tile_idx) / PROP_TILES_PER_ROW) as usize;
    let ox = col * (PROP_TILE_SIZE as usize);
    let oy = row * (PROP_TILE_SIZE as usize);
    let dim = PROP_TILE_SIZE as usize;
    let stride = PROP_ATLAS_DIM as usize;

    for y in 0..dim {
        for x in 0..dim {
            let off = ((oy + y) * stride + (ox + x)) * 4;
            let px = [
                pixels[off],
                pixels[off + 1],
                pixels[off + 2],
                pixels[off + 3],
            ];
            let idx = y * dim + x;
            scratch.cur[idx] = px;
            scratch.has_cur[idx] = px[3] > 2;
        }
    }

    for _pass in 0..2 {
        scratch.next.copy_from_slice(&scratch.cur);
        scratch.has_next.copy_from_slice(&scratch.has_cur);
        for y in 1..(dim - 1) {
            for x in 1..(dim - 1) {
                let idx = y * dim + x;
                if scratch.has_cur[idx] {
                    continue;
                }
                let mut sr = 0_u32;
                let mut sg = 0_u32;
                let mut sb = 0_u32;
                let mut count = 0_u32;
                for dy in -1_i32..=1_i32 {
                    for dx in -1_i32..=1_i32 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x.saturating_add_signed(dx as isize);
                        let ny = y.saturating_add_signed(dy as isize);
                        let nidx = ny * dim + nx;
                        if scratch.has_cur[nidx] {
                            sr += u32::from(scratch.cur[nidx][0]);
                            sg += u32::from(scratch.cur[nidx][1]);
                            sb += u32::from(scratch.cur[nidx][2]);
                            count += 1;
                        }
                    }
                }
                if let (Some(r), Some(g), Some(b)) = (
                    sr.checked_div(count),
                    sg.checked_div(count),
                    sb.checked_div(count),
                ) {
                    scratch.next[idx][0] = u8::try_from(r).unwrap_or(0);
                    scratch.next[idx][1] = u8::try_from(g).unwrap_or(0);
                    scratch.next[idx][2] = u8::try_from(b).unwrap_or(0);
                    scratch.has_next[idx] = true;
                }
            }
        }
        std::mem::swap(&mut scratch.cur, &mut scratch.next);
        std::mem::swap(&mut scratch.has_cur, &mut scratch.has_next);
    }

    for y in 0..dim {
        for x in 0..dim {
            let off = ((oy + y) * stride + (ox + x)) * 4;
            let px = scratch.cur[y * dim + x];
            pixels[off] = px[0];
            pixels[off + 1] = px[1];
            pixels[off + 2] = px[2];
            pixels[off + 3] = px[3];
        }
    }
}

fn paint_pine_tree(canvas: &mut TileCanvas<'_>, seed: f32) {
    struct PineTier {
        rad: f32,
        spokes: f32,
        depth: f32,
        dark_col: [f32; 3],
        hi_col: [f32; 3],
    }

    // 1. Soft directional south-east drop shadow.
    canvas.paint_pixel_fn(|x, y| {
        let sx = x - 0.14;
        let sy = y - 0.16;
        let d = (sx * 1.05).hypot(sy * 0.96);
        let ang = sy.atan2(sx);
        let jag = 0.06 * (ang * 7.0 + seed).sin();
        let a = sstep(0.76 + jag, 0.28, d) * 0.42;
        [0.03, 0.05, 0.04, a]
    });

    // 2. Three stacked jagged conifer needle tiers stepping upward to bright NW sunlit tip.
    let tiers = [
        PineTier {
            rad: 0.74,
            spokes: 8.0,
            depth: 0.15,
            dark_col: [0.09, 0.21, 0.11],
            hi_col: [0.18, 0.36, 0.17],
        },
        PineTier {
            rad: 0.54,
            spokes: 7.0,
            depth: 0.14,
            dark_col: [0.13, 0.29, 0.13],
            hi_col: [0.27, 0.48, 0.21],
        },
        PineTier {
            rad: 0.32,
            spokes: 6.0,
            depth: 0.12,
            dark_col: [0.20, 0.39, 0.17],
            hi_col: [0.39, 0.60, 0.27],
        },
    ];
    for (ti, tier) in tiers.iter().enumerate() {
        let PineTier {
            rad,
            spokes,
            depth,
            dark_col,
            hi_col,
        } = *tier;
        #[allow(clippy::cast_precision_loss)]
        let shift = -0.025 * (ti as f32);
        #[allow(clippy::cast_precision_loss)]
        let phase = seed * 1.7 + (ti as f32) * 0.85;
        canvas.paint_pixel_fn(|x, y| {
            let px = x - shift;
            let py = y - shift;
            let r = px.hypot(py);
            let ang = py.atan2(px);
            let bough = (ang * spokes + phase).cos() * 0.5 + 0.5;
            let needle = (ang * (spokes * 3.0) - phase * 1.3).sin() * 0.035;
            let rim = rad * (1.0 - depth + depth * bough.powf(0.72)) + needle;
            let mask = sstep(rim + 0.03, rim - 0.03, r);
            if mask <= 0.002 {
                return [0.0; 4];
            }
            let nw_light = ((-px - py) * 0.72 + 0.42).clamp(0.0, 1.0);
            let grain = noise2(px * 9.0 + seed, py * 9.0 - seed) * 0.16;
            let t = (nw_light * 0.72 + bough * 0.28 + grain - 0.12).clamp(0.0, 1.0);
            let col = mix3(dark_col, hi_col, t);
            [col[0], col[1], col[2], mask]
        });
    }

    // 3. Crisp sunlit spire apex dot.
    canvas.paint_pixel_fn(|x, y| {
        let d = (x + 0.06).hypot(y + 0.06);
        let a = sstep(0.11, 0.02, d) * 0.85;
        [0.45, 0.66, 0.31, a]
    });
}

fn paint_broadleaf_tree(canvas: &mut TileCanvas<'_>, seed: f32) {
    // 1. Soft south-east canopy drop shadow.
    canvas.paint_pixel_fn(|x, y| {
        let sx = x - 0.16;
        let sy = y - 0.18;
        let d = (sx * 1.02).hypot(sy * 1.02);
        let wobble = 0.06 * (sy.atan2(sx) * 5.0 + seed).sin();
        let a = sstep(0.76 + wobble, 0.26, d) * 0.42;
        [0.03, 0.05, 0.03, a]
    });

    // 2. Base deep foliage mass + 6 overlapping leafy crown puffs with NW sunlight.
    let lobes: [(f32, f32, f32); 7] = [
        (0.00, 0.00, 0.56),
        (-0.30, -0.22, 0.38),
        (0.28, -0.24, 0.36),
        (-0.32, 0.22, 0.35),
        (0.26, 0.26, 0.34),
        (0.02, -0.34, 0.34),
        (-0.08, -0.06, 0.36),
    ];
    let rot = (seed * 0.73).sin() * 0.65;
    let (sr, cr) = rot.sin_cos();

    for (idx, &(ox, oy, rad)) in lobes.iter().enumerate() {
        let cx = ox * cr - oy * sr;
        let cy = ox * sr + oy * cr;
        #[allow(clippy::cast_precision_loss)]
        let lift = (idx as f32) * 0.055;
        canvas.paint_pixel_fn(|x, y| {
            let dx = x - cx;
            let dy = y - cy;
            let r = dx.hypot(dy);
            let leaf_edge = noise2(x * 7.5 + seed + cx * 4.0, y * 7.5 - seed + cy * 4.0) * 0.11;
            let mask = sstep(rad + 0.03 + leaf_edge, rad - 0.04 + leaf_edge, r);
            if mask <= 0.002 {
                return [0.0; 4];
            }
            let local_lit = ((-dx - dy) / rad.max(0.1) * 0.48 + 0.48).clamp(0.0, 1.0);
            let global_lit = ((-x - y) * 0.55 + 0.45).clamp(0.0, 1.0);
            let dapple = noise2(x * 13.0 + seed, y * 13.0 + seed);
            let shade = (local_lit * 0.50 + global_lit * 0.38 + lift + (dapple - 0.5) * 0.24)
                .clamp(0.0, 1.0);
            let dark = [0.11, 0.23, 0.09];
            let mid = [0.22, 0.41, 0.15];
            let hi = [0.40, 0.59, 0.23];
            let col = if shade < 0.5 {
                mix3(dark, mid, shade * 2.0)
            } else {
                mix3(mid, hi, (shade - 0.5) * 2.0)
            };
            [col[0], col[1], col[2], mask]
        });
    }
}

fn paint_palm_tree(canvas: &mut TileCanvas<'_>, seed: f32) {
    // 1. Soft SE drop shadow of fronds.
    canvas.paint_pixel_fn(|x, y| {
        let sx = x - 0.16;
        let sy = y - 0.18;
        let r = sx.hypot(sy);
        let ang = sy.atan2(sx);
        let frond = (ang * 7.0 + seed).cos().max(0.0).powf(1.6);
        let a = sstep(0.24 + frond * 0.54, 0.08, r) * 0.38;
        [0.04, 0.05, 0.03, a]
    });

    // 2. Curved sandy-brown trunk stem peeking out slightly to SE.
    canvas.paint_pixel_fn(|x, y| {
        let d = sd_segment([x, y], [-0.04, -0.04], [0.20, 0.22]) - 0.075;
        let m = sstep(0.025, -0.015, d);
        if m <= 0.002 {
            return [0.0; 4];
        }
        let ring = 0.5 + 0.5 * ((x + y) * 32.0).sin();
        let col = mix3([0.36, 0.26, 0.16], [0.54, 0.41, 0.26], ring * 0.6 + 0.2);
        [col[0], col[1], col[2], m]
    });

    // 3. Seven arched feathery palm fronds radiating from crown.
    let frond_count = 7_usize;
    for fi in 0..frond_count {
        #[allow(clippy::cast_precision_loss)]
        let fi_f = fi as f32;
        #[allow(clippy::cast_precision_loss)]
        let ang = fi_f * (std::f32::consts::TAU / frond_count as f32) + seed * 0.9;
        let (sa, ca) = ang.sin_cos();
        let len = 0.72 + 0.08 * (fi_f * 2.1 + seed).sin();
        canvas.paint_pixel_fn(|x, y| {
            let rx = x * ca + y * sa;
            let ry = -x * sa + y * ca;
            if rx < -0.06 || rx > len + 0.06 {
                return [0.0; 4];
            }
            let t = (rx / len).clamp(0.0, 1.0);
            let arch_y = ry - (t * t * 0.09);
            let width = (t.powf(0.45) * (1.0 - t).powf(0.62) * 0.36).max(0.015);
            let leaflet = 0.78 + 0.22 * (rx * 38.0).sin().abs();
            let d = arch_y.abs() - width * leaflet;
            let mask = sstep(0.022, -0.014, d) * sstep(1.02, 0.92, t) * sstep(-0.02, 0.06, t);
            if mask <= 0.002 {
                return [0.0; 4];
            }
            let rib = sstep(0.028, 0.004, arch_y.abs());
            let nw = ((-x - y) * 0.48 + 0.52).clamp(0.0, 1.0);
            let base = mix3([0.15, 0.34, 0.12], [0.36, 0.58, 0.20], nw * 0.75 + t * 0.25);
            let col = mix3(base, [0.54, 0.70, 0.30], rib * 0.55);
            [col[0], col[1], col[2], mask]
        });
    }

    // 4. Central coconut cluster.
    canvas.paint_pixel_fn(|x, y| {
        let d = x.hypot(y);
        let a = sstep(0.11, 0.05, d);
        [0.34, 0.24, 0.13, a]
    });
}

fn paint_dead_tree(canvas: &mut TileCanvas<'_>, seed: f32) {
    // 1. Soft directional SE shadow.
    canvas.paint_pixel_fn(|x, y| {
        let sx = x - 0.13;
        let sy = y - 0.15;
        let d = sx.hypot(sy);
        let a = sstep(0.62, 0.14, d) * 0.30;
        [0.03, 0.03, 0.03, a]
    });

    // 2. Gnarled skeletal branches radiating from charred trunk.
    let branches: [([f32; 2], [f32; 2], f32); 9] = [
        ([0.0, 0.0], [-0.52, -0.42], 0.065),
        ([-0.26, -0.22], [-0.62, -0.10], 0.038),
        ([-0.34, -0.28], [-0.28, -0.66], 0.035),
        ([0.0, 0.0], [0.56, -0.34], 0.058),
        ([0.28, -0.18], [0.64, 0.02], 0.034),
        ([0.0, 0.0], [0.42, 0.52], 0.055),
        ([0.22, 0.26], [0.06, 0.66], 0.032),
        ([0.0, 0.0], [-0.46, 0.46], 0.055),
        ([-0.22, 0.22], [-0.64, 0.24], 0.032),
    ];
    let rot = seed * 1.1;
    let (sr, cr) = rot.sin_cos();

    canvas.paint_pixel_fn(|x, y| {
        let rx = x * cr + y * sr;
        let ry = -x * sr + y * cr;
        let mut best_d = 10.0_f32;
        for &(a, b, w) in &branches {
            let seg = sd_segment([rx, ry], a, b) - w;
            best_d = best_d.min(seg);
        }
        best_d = best_d.min(rx.hypot(ry) - 0.15);
        let mask = sstep(0.022, -0.014, best_d);
        if mask <= 0.002 {
            return [0.0; 4];
        }
        let lit = ((-x - y) * 0.55 + 0.48).clamp(0.0, 1.0);
        let bark = noise2(x * 16.0 + seed, y * 16.0 - seed);
        let col = mix3(
            [0.14, 0.12, 0.11],
            [0.36, 0.31, 0.27],
            (lit * 0.65 + bark * 0.35).clamp(0.0, 1.0),
        );
        [col[0], col[1], col[2], mask]
    });
}

fn paint_boulder(canvas: &mut TileCanvas<'_>, seed: f32) {
    // 1. Crisp SE drop shadow.
    canvas.paint_pixel_fn(|x, y| {
        let sx = x - 0.14;
        let sy = y - 0.16;
        let d = (sx * 1.06).hypot(sy * 1.12);
        let a = sstep(0.68, 0.28, d) * 0.44;
        [0.03, 0.04, 0.04, a]
    });

    // 2. Faceted weathered rock body with NW highlight, dark cracks, and moss speck.
    canvas.paint_pixel_fn(|x, y| {
        let ang = y.atan2(x);
        let shape = 0.58
            + 0.07 * (ang * 3.0 + seed).cos()
            + 0.045 * (ang * 5.0 - seed * 1.7).sin()
            + (noise2(x * 5.0 + seed, y * 5.0) - 0.5) * 0.08;
        let r = (x * 1.04).hypot(y * 1.10);
        let mask = sstep(shape + 0.03, shape - 0.03, r);
        if mask <= 0.002 {
            return [0.0; 4];
        }
        let facet = (noise2(x * 6.5 + seed, y * 6.5 - seed) - 0.5) * 0.34;
        let nw = ((-x - y) * 0.72 + 0.52 + facet).clamp(0.0, 1.0);
        let crack = sstep(
            0.06,
            0.0,
            (noise2(x * 9.0 + seed, y * 9.0 + seed) - 0.5).abs(),
        ) * 0.28;
        let dark = [0.24, 0.24, 0.23];
        let mid = [0.47, 0.46, 0.44];
        let hi = [0.71, 0.70, 0.66];
        let mut col = if nw < 0.5 {
            mix3(dark, mid, nw * 2.0)
        } else {
            mix3(mid, hi, (nw - 0.5) * 2.0)
        };
        col = scale3(col, 1.0 - crack);
        let moss =
            sstep(0.68, 0.85, noise2(x * 7.0 - seed, y * 7.0 + seed)) * sstep(0.1, -0.35, x + y);
        col = mix3(col, [0.26, 0.40, 0.20], moss * 0.42);
        [col[0], col[1], col[2], mask]
    });
}

fn paint_rock_outcrop(canvas: &mut TileCanvas<'_>, seed: f32) {
    // 1. Jagged SE shadow.
    canvas.paint_pixel_fn(|x, y| {
        let sx = x - 0.16;
        let sy = y - 0.18;
        let d = (sx * 0.92).hypot(sy * 1.10);
        let a = sstep(0.76, 0.30, d) * 0.46;
        [0.03, 0.04, 0.05, a]
    });

    // 2. Three overlapping jagged angular rock crags.
    let crags: [(f32, f32, f32, f32); 3] = [
        (-0.22, 0.10, 0.46, 0.3),
        (0.24, 0.14, 0.42, 1.4),
        (0.00, -0.14, 0.54, 2.5),
    ];
    for &(cx, cy, rad, phase) in &crags {
        canvas.paint_pixel_fn(|x, y| {
            let dx = x - cx;
            let dy = y - cy;
            let ang = dy.atan2(dx);
            let poly = 1.0 + 0.14 * (ang * 4.0 + phase + seed).cos().abs();
            let r = dx.hypot(dy) * poly;
            let mask = sstep(rad + 0.03, rad - 0.025, r);
            if mask <= 0.002 {
                return [0.0; 4];
            }
            let ridge = ((-dx - dy) / rad.max(0.1) * 0.62 + 0.48).clamp(0.0, 1.0);
            let strata = 0.5 + 0.5 * ((dy * 18.0 + dx * 6.0 + seed).sin());
            let dark = [0.105, 0.105, 0.13];
            let mid = [0.38, 0.36, 0.34];
            let hi = [0.74, 0.72, 0.68];
            let t = (ridge * 0.78 + strata * 0.16).clamp(0.0, 1.0);
            let col = if t < 0.5 {
                mix3(dark, mid, t * 2.0)
            } else {
                mix3(mid, hi, (t - 0.5) * 2.0)
            };
            // Broken ridgeline and inset seam keep the crags readable over dark cliff faces.
            let lip = sstep(0.078, 0.01, (rad - r - 0.05).abs()) * ridge;
            let fault = sstep(0.052, 0.01, (dx + dy * 0.37 + strata * 0.10).abs());
            let col = mix3(mix3(col, hi, lip), dark, fault * 0.85);
            [col[0], col[1], col[2], mask]
        });
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum MountainBiomeStyle {
    /// Temperate (`NeonRidge`): mossy grey granite peak (ZERO white snow!).
    TemperateMossyGranite,
    /// Desert (`AshDesert`): stratified ochre sandstone mesa / flat-top butte (ZERO white snow!).
    DesertSandstoneMesa,
    /// Volcanic (`SlagCaldera`): dark obsidian & charred basalt caldera crag with warm ember cracks.
    VolcanicCalderaPeak,
    /// Wetlands (`AcidWetlands`): dark wet shale crag with olive moss streaks.
    SwampShaleCrag,
    /// Oceanic (`DarkArchipelago`): tropical lush mossy volcanic crag (ZERO white snow!).
    TropicalVolcanicCrag,
    /// Snow / Arctic (`ToxicHighlands`): crisp snow-capped alpine granite peak!
    SnowAlpine,
}

#[allow(clippy::too_many_lines)]
fn paint_mountain_peak_biome(canvas: &mut TileCanvas<'_>, seed: f32, style: MountainBiomeStyle) {
    // 1. Deep directional SE mountain cast shadow.
    canvas.paint_pixel_fn(|x, y| {
        let sx = x - 0.18;
        let sy = y - 0.20;
        let n = (noise2(sx * 3.6 + seed, sy * 3.6 - seed) - 0.5) * 0.20;
        let d = (sx * 0.94).hypot(sy * 1.06) + n;
        let a = sstep(0.84, 0.26, d) * 0.50;
        [0.02, 0.03, 0.05, a]
    });

    // 2. Sculpted asymmetric 3-facet ridge (flat-topped terraced mesa for Desert, caldera rim for Volcanic).
    let apex_x = -0.06 + (seed * 1.1).sin() * 0.06;
    let apex_y = -0.08 + (seed * 0.7).cos() * 0.06;
    let west_spur = [-0.78, 0.16 + (seed * 0.9).sin() * 0.14];
    let north_spur = [
        0.58 + (seed * 0.6).cos() * 0.12,
        -0.56 + (seed * 1.3).sin() * 0.10,
    ];
    let south_spur = [0.26 + (seed * 1.5).sin() * 0.14, 0.74];

    let eval_height = |x: f32, y: f32| -> f32 {
        let dx = x - apex_x;
        let dy = y - apex_y;
        let base_r = (dx * 0.96).hypot(dy * 1.04);
        let s1 = sd_segment([x, y], [apex_x, apex_y], west_spur);
        let s2 = sd_segment([x, y], [apex_x, apex_y], north_spur);
        let s3 = sd_segment([x, y], [apex_x, apex_y], south_spur);
        let spur = (1.0 - (s1.min(s2).min(s3) / 0.44).clamp(0.0, 1.0)) * 0.30;
        let crag = (noise2(x * 5.2 + seed, y * 5.2 - seed) - 0.5) * 0.16
            + (noise2(x * 11.0 - seed, y * 11.0 + seed) - 0.5) * 0.07;
        let raw_h = (1.0 - base_r / 0.84 + spur + crag).clamp(0.0, 1.3);
        match style {
            // Flat-topped terraced sandstone mesa / butte!
            MountainBiomeStyle::DesertSandstoneMesa => {
                let stepped = if raw_h > 0.72 {
                    0.72 + (raw_h - 0.72) * 0.24
                } else {
                    raw_h
                };
                stepped + ((raw_h * 14.0).sin() * 0.025)
            }
            // Volcanic caldera bowl dipping gently right at summit center.
            MountainBiomeStyle::VolcanicCalderaPeak => {
                let rim_dist = dx.hypot(dy);
                let bowl = sstep(0.26, 0.06, rim_dist) * 0.28;
                (raw_h - bowl).clamp(0.0, 1.3)
            }
            _ => raw_h,
        }
    };

    canvas.paint_pixel_fn(|x, y| {
        let h_c = eval_height(x, y);
        let mask = sstep(0.18, 0.29, h_c);
        if mask <= 0.002 {
            return [0.0; 4];
        }
        let eps = 0.045;
        let hx = eval_height(x + eps, y) - eval_height(x - eps, y);
        let hy = eval_height(x, y + eps) - eval_height(x, y - eps);
        let nx = -hx * 3.8;
        let ny = -hy * 3.8;
        let nz = 1.0_f32;
        let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
        let ndotl = ((nx * -0.68 + ny * -0.64 + nz * 0.36) * inv_len * 0.72 + 0.42).clamp(0.0, 1.0);
        let strata = (noise2(x * 16.0 + seed, y * 7.5 - seed) - 0.5) * 0.14;
        let lit = (ndotl + strata).clamp(0.0, 1.0);
        let patch_n = noise2(x * 8.5 - seed, y * 8.5 + seed);

        let col = match style {
            MountainBiomeStyle::TemperateMossyGranite => {
                // Weathered grey granite ridge + mossy alpine grass hugging lower slopes (ZERO snow!).
                let base = tri_ramp(
                    [0.20, 0.22, 0.21],
                    [0.43, 0.43, 0.40],
                    [0.64, 0.63, 0.58],
                    lit,
                );
                let moss_mask = sstep(0.68, 0.30, h_c) * sstep(0.38, 0.78, patch_n);
                let moss_col = mix3([0.17, 0.31, 0.14], [0.33, 0.49, 0.22], lit);
                mix3(base, moss_col, moss_mask * 0.72)
            }
            MountainBiomeStyle::DesertSandstoneMesa => {
                // Warm layered terracotta / ochre sandstone cliffs + flat sunlit sandstone cap!
                let strata_band = 0.5 + 0.5 * (h_c * 24.0 + patch_n * 2.2).sin();
                let base = tri_ramp(
                    [0.33, 0.18, 0.10],
                    [0.64, 0.42, 0.23],
                    [0.85, 0.66, 0.42],
                    lit,
                );
                let banded = mix3(base, [0.54, 0.31, 0.16], strata_band * 0.22);
                let cap_mask = sstep(0.66, 0.76, h_c);
                mix3(
                    banded,
                    mix3([0.70, 0.53, 0.33], [0.88, 0.72, 0.48], lit),
                    cap_mask * 0.68,
                )
            }
            MountainBiomeStyle::VolcanicCalderaPeak => {
                // Dark jagged obsidian & basalt cone with glowing magma fissures + caldera throat!
                let base = tri_ramp(
                    [0.08, 0.07, 0.08],
                    [0.20, 0.18, 0.18],
                    [0.38, 0.33, 0.31],
                    lit,
                );
                let rim_d = (x - apex_x).hypot(y - apex_y);
                let caldera_glow = sstep(0.24, 0.05, rim_d);
                let fissure = sstep(0.08, 0.0, (patch_n - 0.5).abs()) * sstep(0.65, 0.24, rim_d);
                let ember = (caldera_glow * 0.85 + fissure * 0.55).clamp(0.0, 1.0);
                let magma = mix3([0.85, 0.22, 0.03], [1.0, 0.68, 0.14], caldera_glow);
                mix3(base, magma, ember * 0.78)
            }
            MountainBiomeStyle::SwampShaleCrag => {
                // Dark damp wetland shale rock + mossy olive lichen clinging to shelves.
                let base = tri_ramp(
                    [0.13, 0.16, 0.13],
                    [0.30, 0.34, 0.27],
                    [0.49, 0.52, 0.42],
                    lit,
                );
                let lichen = sstep(0.42, 0.80, patch_n) * sstep(0.84, 0.28, h_c);
                let moss = mix3([0.18, 0.28, 0.13], [0.35, 0.46, 0.22], lit);
                mix3(base, moss, lichen * 0.62)
            }
            MountainBiomeStyle::TropicalVolcanicCrag => {
                // Lush tropical island mossy volcanic crag (vibrant emerald jungle ridges + dark basalt!).
                let base = tri_ramp(
                    [0.16, 0.19, 0.18],
                    [0.35, 0.38, 0.35],
                    [0.54, 0.56, 0.50],
                    lit,
                );
                let foliage = sstep(0.86, 0.26, h_c + (patch_n - 0.5) * 0.24);
                let jungle = mix3([0.12, 0.33, 0.12], [0.32, 0.58, 0.20], lit);
                mix3(base, jungle, foliage * 0.76)
            }
            MountainBiomeStyle::SnowAlpine => {
                // Crisp snow-capped alpine granite peak — ONLY used in Snow / Arctic (`ToxicHighlands`)!
                let base = tri_ramp(
                    [0.18, 0.22, 0.28],
                    [0.43, 0.49, 0.56],
                    [0.72, 0.77, 0.84],
                    lit,
                );
                let snow_noise = (patch_n - 0.5) * 0.22;
                let snow_mask = sstep(0.60, 0.90, h_c + snow_noise) * sstep(0.28, 0.70, lit);
                let snow_col = mix3([0.78, 0.85, 0.93], [0.96, 0.99, 1.00], lit);
                mix3(base, snow_col, snow_mask * 0.88)
            }
        };

        [col[0], col[1], col[2], mask]
    });
}

fn tri_ramp(dark: [f32; 3], mid: [f32; 3], hi: [f32; 3], t: f32) -> [f32; 3] {
    if t < 0.5 {
        mix3(dark, mid, t * 2.0)
    } else {
        mix3(mid, hi, (t - 0.5) * 2.0)
    }
}

fn paint_crater(canvas: &mut TileCanvas<'_>, seed: f32) {
    canvas.paint_pixel_fn(|x, y| {
        let ang = y.atan2(x);
        let rim_wobble = 0.06 * (ang * 5.0 + seed).sin() + 0.04 * (ang * 9.0 - seed).cos();
        let d = x.hypot(y) + rim_wobble;
        let outer = sstep(0.84, 0.62, d);
        if outer <= 0.002 {
            return [0.0; 4];
        }
        let rim_band = sstep(0.80, 0.58, d) * sstep(0.36, 0.56, d);
        let pit = sstep(0.52, 0.18, d);
        let ray = (ang * 13.0 + seed * 2.0).sin().abs().powf(3.0) * sstep(0.86, 0.45, d) * 0.22;
        let nw = ((-x - y) * 0.65).clamp(-1.0, 1.0);
        let grain = (noise2(x * 12.0 + seed, y * 12.0) - 0.5) * 0.14;

        let mut col = [0.32 + grain, 0.28 + grain, 0.22 + grain];
        // Rim is lit on SE inner wall and NW outer lip (recessed lighting!).
        let rim_lit = (nw * 0.45 + 0.5).clamp(0.0, 1.0);
        col = mix3(
            col,
            mix3([0.20, 0.17, 0.14], [0.54, 0.48, 0.39], rim_lit),
            rim_band * 0.85,
        );
        // Dark scorched center pit.
        let inner_lit = ((-nw) * 0.38 + 0.35).clamp(0.0, 1.0);
        col = mix3(
            col,
            mix3([0.08, 0.07, 0.06], [0.22, 0.19, 0.16], inner_lit),
            pit * 0.92,
        );
        let alpha = (outer * 0.72 + rim_band * 0.25 + pit * 0.28 + ray).clamp(0.0, 0.92);
        [col[0], col[1], col[2], alpha]
    });
}

fn paint_ruin_wall(canvas: &mut TileCanvas<'_>, seed: f32) {
    let rot = (seed * 1.37).rem_euclid(std::f32::consts::TAU);
    let (sr, cr) = rot.sin_cos();

    // 1. Cast shadow SE.
    canvas.paint_pixel_fn(|x, y| {
        let sx = (x - 0.11) * cr + (y - 0.12) * sr;
        let sy = -(x - 0.11) * sr + (y - 0.12) * cr;
        let d1 = sd_box([sx, sy + 0.22], [0.62, 0.14]);
        let d2 = sd_box([sx + 0.46, sy - 0.10], [0.14, 0.44]);
        let a = sstep(0.06, -0.02, d1.min(d2)) * 0.44;
        [0.03, 0.03, 0.04, a]
    });

    // 2. Broken concrete L-wall with chipped weathered edge & scattered rubble.
    canvas.paint_pixel_fn(|x, y| {
        let rx = x * cr + y * sr;
        let ry = -x * sr + y * cr;
        let chip = (noise2(rx * 11.0 + seed, ry * 11.0) - 0.5) * 0.07;
        let w1 = sd_box([rx, ry + 0.22], [0.60, 0.13]) + chip;
        let w2 = sd_box([rx + 0.46, ry - 0.10], [0.13, 0.42]) + chip;
        let wall = w1.min(w2);
        let mask = sstep(0.02, -0.015, wall);
        if mask > 0.002 {
            let nw = ((-x - y) * 0.55 + 0.52).clamp(0.0, 1.0);
            let grain = (noise2(x * 16.0, y * 16.0 + seed) - 0.5) * 0.14;
            let edge_hi = sstep(-0.08, -0.01, wall) * 0.22;
            let base = mix3([0.32, 0.33, 0.32], [0.62, 0.62, 0.59], nw);
            let col = [
                (base[0] + grain + edge_hi).clamp(0.0, 1.0),
                (base[1] + grain + edge_hi).clamp(0.0, 1.0),
                (base[2] + grain + edge_hi).clamp(0.0, 1.0),
            ];
            return [col[0], col[1], col[2], mask];
        }
        // Small rubble pebbles scattered beside wall.
        let r1 = (rx - 0.12).hypot(ry - 0.18) - 0.08;
        let r2 = (rx + 0.14).hypot(ry - 0.34) - 0.06;
        let r3 = (rx - 0.38).hypot(ry - 0.08) - 0.055;
        let rm = sstep(0.02, -0.01, r1.min(r2).min(r3));
        if rm > 0.002 {
            return [0.46, 0.45, 0.42, rm * 0.85];
        }
        [0.0; 4]
    });
}

fn paint_concrete_bunker(canvas: &mut TileCanvas<'_>, seed: f32) {
    // 1. Directional SE bunker shadow.
    canvas.paint_pixel_fn(|x, y| {
        let sx = x - 0.12;
        let sy = y - 0.14;
        let d = sd_oct([sx, sy], 0.62);
        let a = sstep(0.08, -0.02, d) * 0.48;
        [0.02, 0.03, 0.04, a]
    });

    // 2. Octagonal fortified concrete pillbox with recessed roof hatch & dark firing slit.
    canvas.paint_pixel_fn(|x, y| {
        let outer = sd_oct([x, y], 0.60);
        let mask = sstep(0.025, -0.018, outer);
        if mask <= 0.002 {
            return [0.0; 4];
        }
        let roof = sd_oct([x, y], 0.42);
        let bevel = sstep(-0.02, -0.16, outer) * sstep(-0.02, 0.08, roof);
        let nw = ((-x - y) * 0.65 + 0.50).clamp(0.0, 1.0);
        let wear = (noise2(x * 14.0 + seed, y * 14.0 - seed) - 0.5) * 0.12;
        let mut col = mix3([0.30, 0.32, 0.34], [0.58, 0.60, 0.60], nw);
        col = mix3(
            col,
            mix3([0.22, 0.24, 0.26], [0.68, 0.70, 0.69], nw),
            bevel * 0.65,
        );

        // Dark recessed embrasure slit on front face + roof hatch ring.
        let slit = sstep(0.02, -0.01, sd_box([x, y - 0.46], [0.22, 0.05]));
        let hatch = sstep(0.04, 0.008, (x.hypot(y) - 0.18).abs());
        col = mix3(col, [0.07, 0.08, 0.10], slit * 0.92);
        col = mix3(col, [0.22, 0.24, 0.26], hatch * 0.75);
        [
            (col[0] + wear).clamp(0.0, 1.0),
            (col[1] + wear).clamp(0.0, 1.0),
            (col[2] + wear).clamp(0.0, 1.0),
            mask,
        ]
    });
}

fn paint_bridge_piling(canvas: &mut TileCanvas<'_>, seed: f32) {
    // 1. White foam water eddy ring around piling base (used ONLY over water bridges!).
    canvas.paint_pixel_fn(|x, y| {
        let d = x.hypot(y);
        let ripple =
            sstep(0.11, 0.02, (d - 0.58).abs()) * (0.55 + 0.35 * (y.atan2(x) * 6.0 + seed).sin());
        [0.84, 0.93, 0.97, ripple * 0.58]
    });

    // 2. Heavy concrete & steel cylindrical bridge pier with SE shadow.
    canvas.paint_pixel_fn(|x, y| {
        let sd = (x - 0.10).hypot(y - 0.11) - 0.44;
        let sa = sstep(0.08, -0.02, sd) * 0.42;
        let d = x.hypot(y);
        let mask = sstep(0.44, 0.38, d);
        if mask <= 0.002 {
            return [0.03, 0.05, 0.07, sa];
        }
        let nw = ((-x - y) * 0.75 + 0.52).clamp(0.0, 1.0);
        let steel_ring = sstep(0.05, 0.01, (d - 0.34).abs());
        let cap = sstep(0.28, 0.22, d);
        let mut col = mix3([0.25, 0.28, 0.31], [0.58, 0.61, 0.63], nw);
        col = mix3(col, [0.22, 0.25, 0.28], steel_ring * 0.65);
        col = mix3(col, [0.46, 0.49, 0.52], cap * 0.35);
        [col[0], col[1], col[2], mask]
    });
}

fn paint_lava_bridge_piling(canvas: &mut TileCanvas<'_>, seed: f32) {
    // Heavy volcanic dark basalt octagonal stone pier with subtle warm magma reflection
    // and ZERO blue/white water foam rings!
    canvas.paint_pixel_fn(|x, y| {
        let sd = sd_oct([x - 0.10, y - 0.12], 0.48);
        let sa = sstep(0.09, -0.02, sd) * 0.52;
        let pier_d = sd_oct([x, y], 0.46);
        let mask = sstep(0.03, -0.025, pier_d);
        if mask <= 0.002 {
            // Faint warm charred crust ring where basalt meets molten slag (strictly orange-red, zero blue!).
            let heat_ring = sstep(0.14, 0.02, (pier_d - 0.07).abs())
                * (0.55 + 0.35 * (y.atan2(x) * 5.0 + seed).sin());
            if heat_ring > 0.04 {
                return [0.58, 0.18, 0.04, (heat_ring * 0.45).max(sa)];
            }
            return [0.04, 0.02, 0.02, sa];
        }
        let nw = ((-x - y) * 0.72 + 0.48).clamp(0.0, 1.0);
        let grain = (noise2(x * 14.0 + seed, y * 14.0 - seed) - 0.5) * 0.10;
        let rim = sstep(-0.01, -0.10, pier_d);
        let cap = sstep(0.24, 0.18, x.hypot(y));
        let mut col = mix3([0.12, 0.10, 0.10], [0.32, 0.27, 0.25], nw);
        // Subtle warm magma reflection on lower/outer basalt stone bevel.
        col = mix3(col, [0.46, 0.19, 0.08], (1.0 - rim) * 0.38);
        col = mix3(col, [0.22, 0.19, 0.18], cap * 0.35);
        [
            (col[0] + grain).clamp(0.0, 1.0),
            (col[1] + grain * 0.85).clamp(0.0, 1.0),
            (col[2] + grain * 0.75).clamp(0.0, 1.0),
            mask,
        ]
    });
}

fn paint_marsh_reeds(canvas: &mut TileCanvas<'_>, seed: f32) {
    // 1. Two floating green lily pads at base.
    let pads: [(f32, f32, f32, f32); 2] = [(-0.28, 0.24, 0.22, 0.4), (0.30, -0.20, 0.19, 2.2)];
    for &(px, py, rad, notch_ang) in &pads {
        canvas.paint_pixel_fn(|x, y| {
            let dx = x - px;
            let dy = y - py;
            let r = dx.hypot(dy);
            let ang = dy.atan2(dx);
            let notch =
                ((ang - notch_ang).sin().abs() + (ang - notch_ang).cos().max(0.0) * 0.4) < 0.28;
            if notch {
                return [0.0; 4];
            }
            let m = sstep(rad + 0.02, rad - 0.02, r);
            if m <= 0.002 {
                return [0.0; 4];
            }
            let lit = ((-dx - dy) / rad * 0.4 + 0.55).clamp(0.0, 1.0);
            let col = mix3([0.16, 0.31, 0.14], [0.33, 0.50, 0.22], lit);
            [col[0], col[1], col[2], m * 0.88]
        });
    }

    // 2. Curved wetland reed blades & brown cattail heads.
    for i in 0..9_usize {
        #[allow(clippy::cast_precision_loss)]
        let fi = i as f32;
        let bx = ((fi * 2.13 + seed).sin()) * 0.34;
        let by = ((fi * 1.47 - seed).cos()) * 0.32;
        let tip_x = bx + ((fi * 3.1 + seed).cos()) * 0.36;
        let tip_y = by + ((fi * 2.7 - seed).sin()) * 0.36;
        canvas.paint_pixel_fn(|x, y| {
            let blade = sd_segment([x, y], [bx, by], [tip_x, tip_y]) - 0.026;
            let m = sstep(0.016, -0.01, blade);
            let head = (x - tip_x).hypot(y - tip_y) - 0.045;
            let hm = sstep(0.018, -0.01, head);
            if hm > 0.01 && i % 3 == 0 {
                return [0.34, 0.22, 0.12, hm * 0.95];
            }
            if m > 0.01 {
                let col = mix3([0.24, 0.36, 0.16], [0.46, 0.52, 0.24], fi / 9.0);
                return [col[0], col[1], col[2], m * 0.92];
            }
            [0.0; 4]
        });
    }
}

fn paint_ice_spire(canvas: &mut TileCanvas<'_>, seed: f32) {
    // 1. Cool blue glacial drop shadow SE.
    canvas.paint_pixel_fn(|x, y| {
        let sx = x - 0.16;
        let sy = y - 0.18;
        let d = (sx * 1.05).hypot(sy * 0.95);
        let a = sstep(0.68, 0.20, d) * 0.38;
        [0.08, 0.16, 0.26, a]
    });

    // 2. Clustered crystalline translucent arctic ice shards.
    let shards: [(f32, f32, f32, f32); 4] = [
        (-0.22, 0.14, 0.34, 0.5),
        (0.24, 0.08, 0.32, 1.9),
        (-0.08, -0.22, 0.36, 3.2),
        (0.02, 0.02, 0.52, 0.15),
    ];
    for &(cx, cy, rad, ang_off) in &shards {
        let (sa, ca) = (ang_off + seed * 0.6).sin_cos();
        canvas.paint_pixel_fn(|x, y| {
            let dx = x - cx;
            let dy = y - cy;
            let rx = dx * ca + dy * sa;
            let ry = -dx * sa + dy * ca;
            let d = (rx.abs() * 1.35 + ry.abs() * 0.85) - rad * 0.92;
            let mask = sstep(0.025, -0.018, d);
            if mask <= 0.002 {
                return [0.0; 4];
            }
            let facet = if rx < 0.0 && ry < 0.0 {
                0.96
            } else if rx < 0.0 || ry < 0.0 {
                0.62
            } else {
                0.28
            };
            let core = sstep(rad * 0.55, 0.0, rx.hypot(ry));
            let deep = [0.24, 0.56, 0.78];
            let bright = [0.84, 0.96, 1.00];
            let mut col = mix3(deep, bright, facet * 0.78 + core * 0.22);
            let spec = sstep(0.03, 0.0, (rx - ry * 0.4).abs()) * 0.55;
            col = mix3(col, [1.0, 1.0, 1.0], spec);
            [col[0], col[1], col[2], mask * 0.92]
        });
    }
}

fn paint_lava_vent(canvas: &mut TileCanvas<'_>, seed: f32) {
    // 1. Warm outer magma rim glow + jagged dark basalt cone.
    canvas.paint_pixel_fn(|x, y| {
        let ang = y.atan2(x);
        let jag = 0.08 * (ang * 5.0 + seed).sin() + 0.05 * (ang * 8.0 - seed).cos();
        let d = x.hypot(y) + jag;
        let cone = sstep(0.76, 0.56, d);
        let warm_halo = sstep(0.92, 0.36, d) * 0.34;
        if cone <= 0.002 && warm_halo <= 0.005 {
            return [0.0; 4];
        }
        let crater = sstep(0.40, 0.16, d);
        let throat = sstep(0.24, 0.04, d);
        let fissure =
            (ang * 6.0 + seed * 1.4).cos().max(0.0).powf(6.0) * sstep(0.68, 0.24, d) * 0.85;
        let nw = ((-x - y) * 0.6 + 0.45).clamp(0.0, 1.0);
        let rock = mix3([0.13, 0.11, 0.11], [0.31, 0.26, 0.24], nw);
        let magma = mix3([0.96, 0.28, 0.03], [1.0, 0.88, 0.28], throat);
        let heat = (crater + fissure * 0.72).clamp(0.0, 1.0);
        let col = mix3(rock, magma, heat);
        if cone > 0.002 {
            [col[0], col[1], col[2], cone.max(warm_halo)]
        } else {
            [0.95, 0.32, 0.04, warm_halo]
        }
    });
}

fn paint_snow_drift(canvas: &mut TileCanvas<'_>, seed: f32) {
    let rot = (seed * 0.8).sin() * 0.45;
    let (sr, cr) = rot.sin_cos();
    canvas.paint_pixel_fn(|x, y| {
        let rx = x * cr + y * sr;
        let ry = -x * sr + y * cr;
        let curve = ry - (rx * rx * 0.32 - 0.10);
        let d = (rx * 0.82).hypot(curve * 1.75);
        let mask = sstep(0.72, 0.26, d);
        if mask <= 0.002 {
            return [0.0; 4];
        }
        let ridge = sstep(0.18, -0.14, curve);
        let col = mix3([0.66, 0.77, 0.88], [0.95, 0.98, 1.00], ridge);
        [col[0], col[1], col[2], mask * 0.82]
    });
}

fn sstep(a: f32, b: f32, x: f32) -> f32 {
    let denom = if (b - a).abs() < 1e-6 { 1e-6 } else { b - a };
    let t = ((x - a) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let u = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * u,
        a[1] + (b[1] - a[1]) * u,
        a[2] + (b[2] - a[2]) * u,
    ]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn sd_box(p: [f32; 2], b: [f32; 2]) -> f32 {
    let qx = p[0].abs() - b[0];
    let qy = p[1].abs() - b[1];
    qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0)
}

fn sd_oct(p: [f32; 2], r: f32) -> f32 {
    let ax = p[0].abs();
    let ay = p[1].abs();
    let m = (ax + ay - r) * 0.707_106_77;
    let b = ax.max(ay) - r * 0.78;
    m.max(b)
}

fn sd_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let pax = p[0] - a[0];
    let pay = p[1] - a[1];
    let bax = b[0] - a[0];
    let bay = b[1] - a[1];
    let h = ((pax * bax + pay * bay) / (bax * bax + bay * bay).max(1e-5)).clamp(0.0, 1.0);
    (pax - bax * h).hypot(pay - bay * h)
}

fn hash2(x: f32, y: f32) -> f32 {
    let mut qx = (x * 123.34).fract();
    let mut qy = (y * 456.21).fract();
    if qx < 0.0 {
        qx += 1.0;
    }
    if qy < 0.0 {
        qy += 1.0;
    }
    let dot = qx * (qx + 45.32) + qy * (qy + 45.32);
    let r = (qx + dot) * (qy + dot);
    let f = r.fract();
    if f < 0.0 { f + 1.0 } else { f }
}

fn noise2(px: f32, py: f32) -> f32 {
    let ix = px.floor();
    let iy = py.floor();
    let fx = px - ix;
    let fy = py - iy;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let v00 = hash2(ix, iy);
    let v10 = hash2(ix + 1.0, iy);
    let v01 = hash2(ix, iy + 1.0);
    let v11 = hash2(ix + 1.0, iy + 1.0);
    let top = v00 + (v10 - v00) * sx;
    let bot = v01 + (v11 - v01) * sx;
    top + (bot - top) * sy
}

fn f32_to_u8(v: f32) -> u8 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (v.clamp(0.0, 1.0) * 255.0).round() as u8
    }
}
