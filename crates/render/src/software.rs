//! Pure-Rust CPU software fallback rasterizer sharing the exact [`PreparedFrame`]
//! instanced batch representation, biome palette, SDF silhouettes, and strategic zoom icons
//! as the `wgpu` shader backend.
//!
//! Used automatically when running in headless CI environments without a Vulkan/GL GPU adapter.

use std::collections::HashMap;
use std::hash::BuildHasher;
use std::ops::Range;

use rw_types::UnitId;

use crate::atlas::TileSampler;
use crate::batch::{
    BRIDGE_FLAG_BOT_RAIL, BRIDGE_FLAG_CENTER_BOT_EDGE, BRIDGE_FLAG_CENTER_MID,
    BRIDGE_FLAG_CENTER_TOP_EDGE, BRIDGE_FLAG_LAVA, BRIDGE_FLAG_TOP_RAIL, BRIDGE_FLAG_VERTICAL,
    BRIDGE_FLAG_WATER, GpuInstance, KIND_FOG_GHOST, KIND_MAP_PROP, KIND_ORDNANCE, KIND_OVERLAY,
    KIND_ROTOR, KIND_SHADOW_GLOW, KIND_SHIELD_SHOCKWAVE, KIND_STRATEGIC_ICON, KIND_TURRET,
    KIND_UNIT_HULL, KIND_WRECK, PreparedFrame, SUB_ANTINUKE_INTERCEPT, SUB_DEPLOY_RING,
    SUB_DIVE_RIPPLE, SUB_DROP_SHADOW, SUB_DUST_PUFF, SUB_FLAK_BURST, SUB_FLAME_STREAM,
    SUB_FLANK_GHOST_SEGMENT, SUB_FORMATION_ARROW, SUB_FORMATION_SLOT, SUB_FOUNDATION_PAD,
    SUB_GROUP_BADGE, SUB_HEX_SHIELD, SUB_HOVER_RING, SUB_INTERCEPT_RING, SUB_LASER_DEFLECT,
    SUB_MUZZLE_FLASH, SUB_NUKE_SHOCKWAVE, SUB_ORDER_RIPPLE, SUB_RADAR_BLIP, SUB_RALLY_LINE,
    SUB_RANGE_RING, SUB_SCORCH_DECAL, SUB_SELECTION_BOX, SUB_SELECTION_BRACKET, SUB_STATUS_BAR,
    SUB_STRUCTURE_PULSE, SUB_THREAT_RING, SUB_TORPEDO_TRAIL, SUB_TRAIL_PLUME, SUB_WALKER_LEGS,
    SUB_WATER_WAKE, SUB_WAYPOINT_CHAIN_SEGMENT, SUB_WAYPOINT_NODE, SUB_WORK_BEAM, SUB_WRECK_SMOKE,
    prepare_frame_with_atlas,
};
use crate::prop_atlas::global_prop_atlas;
use crate::snapshot::{FrameStats, RenderSnapshot};
use crate::unit_atlas::{UnitAtlas, active_unit_atlas, unpack_rgb_f32};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum BlendMode {
    Alpha,
    Additive,
}

/// Renders a [`RenderSnapshot`] directly through the pure-Rust CPU software rasterizer.
#[must_use]
pub fn render_snapshot_software(
    snapshot: &RenderSnapshot,
    width: u32,
    height: u32,
) -> (Vec<u8>, FrameStats) {
    let atlas = active_unit_atlas();
    render_snapshot_software_with_atlas(snapshot, &atlas, width, height)
}

/// Prepares and samples the same match-local atlas without changing global state.
#[must_use]
pub fn render_snapshot_software_with_atlas(
    snapshot: &RenderSnapshot,
    atlas: &UnitAtlas,
    width: u32,
    height: u32,
) -> (Vec<u8>, FrameStats) {
    let prepared = prepare_frame_with_atlas::<std::collections::hash_map::RandomState>(
        snapshot, None, atlas, width, height,
    );
    render_prepared_to_rgba_with_atlas(&prepared, atlas)
}

/// Renders a [`RenderSnapshot`] with explicit unit `code_name` slugs via CPU software fallback.
#[must_use]
pub fn render_snapshot_software_with_unit_names<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    unit_code_names: &HashMap<UnitId, String, S>,
    width: u32,
    height: u32,
) -> (Vec<u8>, FrameStats) {
    let atlas = active_unit_atlas();
    let prepared = prepare_frame_with_atlas(snapshot, Some(unit_code_names), &atlas, width, height);
    render_prepared_to_rgba_with_atlas(&prepared, &atlas)
}

/// Rasterizes a [`PreparedFrame`] into tight `RGBA8` pixels on the CPU using the active atlas.
#[must_use]
pub fn render_prepared_to_rgba(prepared: &PreparedFrame) -> (Vec<u8>, FrameStats) {
    let atlas = active_unit_atlas();
    render_prepared_to_rgba_with_atlas(prepared, &atlas)
}

/// Rasterizes a [`PreparedFrame`] into tight `RGBA8` pixels on the CPU using an explicit [`UnitAtlas`].
#[must_use]
pub fn render_prepared_to_rgba_with_atlas(
    prepared: &PreparedFrame,
    atlas: &UnitAtlas,
) -> (Vec<u8>, FrameStats) {
    let w = prepared.viewport_width as usize;
    let h = prepared.viewport_height as usize;
    let stats = FrameStats {
        draw_calls: prepared.draw_calls,
        instance_count: u32::try_from(prepared.instances.len()).unwrap_or(u32::MAX),
        vram_estimate_bytes: prepared.vram_estimate_bytes,
        used_gpu: false,
        strategic_blend: prepared.uniforms.camera[3],
    };
    if w == 0 || h == 0 {
        return (Vec::new(), stats);
    }
    let mut out = vec![0; w.saturating_mul(h).saturating_mul(4)];
    let mut scratch = vec![[0.0; 4]; w * h.min(BAND_ROWS)];
    render_rows(prepared, atlas, 0, &mut out, &mut scratch);

    (out, stats)
}

/// Stream independent horizontal strips directly to the presentation texture.
/// Each worker owns a small floating-point blending region and a packed strip.
pub(crate) fn stream_frame(
    frame: &PreparedFrame,
    atlas: &UnitAtlas,
    upload: impl Fn(u32, u32, &[u8]) + Sync,
) {
    let h = frame.viewport_height;
    let w = frame.viewport_width as usize;
    if w == 0 || h == 0 {
        return;
    }
    let rows = 32;
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);
    let next = std::sync::atomic::AtomicU32::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut rgba = vec![0; w * 4 * rows as usize];
                let mut scratch = vec![[0.0; 4]; w * BAND_ROWS];
                loop {
                    let y = next.fetch_add(rows, std::sync::atomic::Ordering::Relaxed);
                    if y >= h {
                        break;
                    }
                    let height = rows.min(h - y);
                    let strip = &mut rgba[..height as usize * w * 4];
                    render_rows(frame, atlas, y as usize, strip, &mut scratch);
                    upload(y, height, strip);
                }
            });
        }
    });
}

const BAND_ROWS: usize = 8;

fn render_rows(
    prepared: &PreparedFrame,
    atlas: &UnitAtlas,
    first: usize,
    out: &mut [u8],
    scratch: &mut [[f32; 4]],
) {
    let w = prepared.viewport_width as usize;
    if w == 0 || out.is_empty() {
        return;
    }
    let rows = BAND_ROWS;
    for (index, chunk) in out.chunks_mut(w * rows * 4).enumerate() {
        let fb = &mut scratch[..chunk.len() / 4];
        render_band(prepared, atlas, first + index * rows, fb);
        for (pixel, src) in chunk.as_chunks_mut::<4>().0.iter_mut().zip(fb) {
            *pixel = [f32_to_u8(src[0]), f32_to_u8(src[1]), f32_to_u8(src[2]), 255];
        }
    }
}

fn render_band(prepared: &PreparedFrame, atlas: &UnitAtlas, first: usize, fb: &mut [[f32; 4]]) {
    render_terrain_pass(prepared, first, fb);
    let r = &prepared.ranges;
    let mut batch = |range, mode| rasterize_batch(prepared, atlas, range, mode, first, fb);
    batch(&r.ground_props_alpha, BlendMode::Alpha);
    batch(&r.ground_alpha, BlendMode::Alpha);
    batch(&r.map_props_alpha, BlendMode::Alpha);
    batch(&r.underlay_additive, BlendMode::Additive);
    batch(&r.unit_hulls, BlendMode::Alpha);
    batch(&r.ordnance_additive, BlendMode::Additive);
    batch(&r.shields_shockwaves, BlendMode::Additive);
    if prepared.has_fog {
        render_fog_pass(prepared, first, fb);
    }
    rasterize_batch(
        prepared,
        atlas,
        &r.seen_shells,
        BlendMode::Additive,
        first,
        fb,
    );
    rasterize_batch(
        prepared,
        atlas,
        &r.overlays_alpha,
        BlendMode::Alpha,
        first,
        fb,
    );
    rasterize_batch(
        prepared,
        atlas,
        &r.strategic_icons,
        BlendMode::Alpha,
        first,
        fb,
    );
}

fn sample_tile_cpu(prepared: &PreparedFrame, tx: i32, ty: i32) -> (u8, u8, u8, u8) {
    let max_x = i32::try_from(prepared.terrain_width.saturating_sub(1)).unwrap_or(0);
    let max_y = i32::try_from(prepared.terrain_height.saturating_sub(1)).unwrap_or(0);
    let cx = u32::try_from(tx.clamp(0, max_x)).unwrap_or(0) as usize;
    let cy = u32::try_from(ty.clamp(0, max_y)).unwrap_or(0) as usize;
    let idx = cy * (prepared.terrain_width as usize) + cx;
    let base = idx.saturating_mul(4);
    if base + 3 < prepared.terrain_rgba.len() {
        (
            prepared.terrain_rgba[base],
            prepared.terrain_rgba[base + 1],
            prepared.terrain_rgba[base + 2],
            prepared.terrain_rgba[base + 3],
        )
    } else {
        let code = prepared.terrain_codes.get(idx).copied().unwrap_or(0);
        let elev = prepared.terrain_elevation.get(idx).copied().unwrap_or(3);
        let road = prepared.terrain_roads.get(idx).copied().unwrap_or(0);
        (code, elev, road, 0)
    }
}

#[inline]
fn tile_cliff_density_cpu(t: (u8, u8, u8, u8)) -> f32 {
    if t.0 == 7 {
        0.0
    } else {
        f32::from(t.3) / 255.0
    }
}

#[inline]
const fn tile_road_code_cpu(t: (u8, u8, u8, u8)) -> u8 {
    t.2 & 3
}

#[inline]
const fn tile_visual_mat_cpu(t: (u8, u8, u8, u8)) -> u8 {
    t.2 >> 2
}

#[inline]
fn tile_is_swamp_surface_cpu(t: (u8, u8, u8, u8)) -> f32 {
    let vmat = tile_visual_mat_cpu(t);
    if vmat == 1 || vmat == 3 {
        return 0.0;
    }
    if t.0 == 6
        || (t.0 == 7
            && (t.3 & (BRIDGE_FLAG_LAVA | BRIDGE_FLAG_WATER)) == 0
            && (t.3 & (BRIDGE_FLAG_TOP_RAIL | BRIDGE_FLAG_BOT_RAIL)) != 0)
    {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn tile_is_water_surface_cpu(t: (u8, u8, u8, u8)) -> f32 {
    if matches!(t.0, 2 | 3) || (t.0 == 7 && (t.3 & BRIDGE_FLAG_WATER) != 0) {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn tile_is_lava_surface_cpu(t: (u8, u8, u8, u8)) -> f32 {
    if tile_visual_mat_cpu(t) == 1 {
        return 0.0;
    }
    if t.0 == 5 || (t.0 == 7 && (t.3 & BRIDGE_FLAG_LAVA) != 0) {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn tile_is_frozen_barrier_cpu(t: (u8, u8, u8, u8)) -> f32 {
    if tile_visual_mat_cpu(t) == 1 {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn tile_is_bridge_hazard_cpu(t: (u8, u8, u8, u8)) -> bool {
    if t.0 == 7 {
        return false;
    }
    tile_is_water_surface_cpu(t) > 0.5
        || tile_is_lava_surface_cpu(t) > 0.5
        || tile_is_swamp_surface_cpu(t) > 0.5
        || tile_is_frozen_barrier_cpu(t) > 0.5
}

fn bilerp4(v00: f32, v10: f32, v01: f32, v11: f32, sx: f32, sy: f32) -> f32 {
    let top = v00 + (v10 - v00) * sx;
    let bot = v01 + (v11 - v01) * sx;
    top + (bot - top) * sy
}

fn sample_smooth_cliff_cpu(prepared: &PreparedFrame, tc_x: f32, tc_y: f32) -> f32 {
    let gx = tc_x - 0.5;
    let gy = tc_y - 0.5;
    #[allow(clippy::cast_possible_truncation)]
    let ix = gx.floor() as i32;
    #[allow(clippy::cast_possible_truncation)]
    let iy = gy.floor() as i32;
    #[allow(clippy::cast_precision_loss)]
    let fx = (gx - ix as f32).clamp(0.0, 1.0);
    #[allow(clippy::cast_precision_loss)]
    let fy = (gy - iy as f32).clamp(0.0, 1.0);
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let c00 = tile_cliff_density_cpu(sample_tile_cpu(prepared, ix, iy));
    let c10 = tile_cliff_density_cpu(sample_tile_cpu(prepared, ix + 1, iy));
    let c01 = tile_cliff_density_cpu(sample_tile_cpu(prepared, ix, iy + 1));
    let c11 = tile_cliff_density_cpu(sample_tile_cpu(prepared, ix + 1, iy + 1));
    bilerp4(c00, c10, c01, c11, sx, sy)
}

#[allow(clippy::too_many_lines)]
fn render_terrain_pass(prepared: &PreparedFrame, first: usize, fb: &mut [[f32; 4]]) {
    let w = prepared.viewport_width as usize;
    if w == 0 || fb.is_empty() {
        return;
    }
    let h = first + fb.len() / w;
    let u = &prepared.uniforms;
    let vp_x = u.viewport_time[0];
    let vp_y = u.viewport_time[1];
    let time = if u.viewport_time[2].is_finite() {
        u.viewport_time[2]
    } else {
        0.0
    };
    let fx_int = if u.viewport_time[3].is_finite() {
        u.viewport_time[3]
    } else {
        1.0
    };
    let cam = [u.camera[0], u.camera[1]];
    let zoom = if u.camera[2].is_finite() {
        u.camera[2].max(0.25)
    } else {
        1.0
    };
    let tile_size = if u.map_info[2].is_finite() && u.map_info[2] > 0.0 {
        u.map_info[2].max(0.25)
    } else {
        1.0
    };
    let map_w = u.map_info[0];
    let map_h = u.map_info[1];
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let biome_id = u.map_info[3].clamp(0.0, 5.0).round() as u8;
    let pal = natural_biome_cpu(biome_id);
    let zoom_detail = sstep(4.0, 14.0, zoom);
    let detail = sstep(13.0, 34.0, zoom);

    for py in first..h {
        #[allow(clippy::cast_precision_loss)]
        let wy = ((py as f32 + 0.5) - vp_y * 0.5) / zoom + cam[1];
        let tc_y = wy / tile_size;
        let row_off = (py - first) * w;
        if !(0.0..map_h).contains(&tc_y) {
            for px in 0..w {
                fb[row_off + px] = [0.04, 0.06, 0.08, 1.0];
            }
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        let row_tile = tc_y.floor() as i32;
        let ly = tc_y.fract();
        let gy = tc_y - 0.5;
        #[allow(clippy::cast_possible_truncation)]
        let i0y = gy.floor() as i32;
        #[allow(clippy::cast_precision_loss)]
        let fy = (gy - i0y as f32).clamp(0.0, 1.0);
        let sy = fy * fy * (3.0 - 2.0 * fy);

        for px in 0..w {
            #[allow(clippy::cast_precision_loss)]
            let wx = ((px as f32 + 0.5) - vp_x * 0.5) / zoom + cam[0];
            let tc_x = wx / tile_size;
            if !(0.0..map_w).contains(&tc_x) {
                fb[row_off + px] = [0.04, 0.06, 0.08, 1.0];
                continue;
            }
            #[allow(clippy::cast_possible_truncation)]
            let col_tile = tc_x.floor() as i32;
            let lx = tc_x.fract();
            let gx = tc_x - 0.5;
            #[allow(clippy::cast_possible_truncation)]
            let i0x = gx.floor() as i32;
            #[allow(clippy::cast_precision_loss)]
            let fx = (gx - i0x as f32).clamp(0.0, 1.0);
            let sx = fx * fx * (3.0 - 2.0 * fx);

            let t00 = sample_tile_cpu(prepared, i0x, i0y);
            let t10 = sample_tile_cpu(prepared, i0x + 1, i0y);
            let t01 = sample_tile_cpu(prepared, i0x, i0y + 1);
            let t11 = sample_tile_cpu(prepared, i0x + 1, i0y + 1);
            let center_t = sample_tile_cpu(prepared, col_tile, row_tile);
            let code = center_t.0;

            let n_broad = fbm2([wx * 0.20, wy * 0.20]);
            let n_med = fbm2([wx * 0.78, wy * 0.78]);
            let n_fine = if zoom_detail > 0.02 {
                0.5 + (value_noise([wx * 3.8, wy * 3.8]) - 0.5) * zoom_detail
            } else {
                0.5
            };
            let n_micro = if zoom_detail > 0.15 {
                0.5 + (value_noise([wx * 9.5, wy * 9.5]) - 0.5) * zoom_detail
            } else {
                0.5
            };
            let coast_wobble = (fbm2([wx * 0.68, wy * 0.68]) - 0.5) * 0.20 + (n_fine - 0.5) * 0.05;

            // 1. Primary ground surface.
            let mut ground_col = mix3(pal.ground_a, pal.ground_b, n_broad * 0.60 + n_med * 0.40);
            let blade = (n_fine - 0.5) * 0.075 + (n_micro - 0.5) * 0.045;
            ground_col = mix3(
                ground_col,
                pal.ground_tuft,
                sstep(0.62, 0.90, n_fine) * 0.22,
            );
            ground_col = add3(ground_col, [blade, blade * 1.05, blade * 0.80]);
            if biome_id == 0 || biome_id == 3 || biome_id == 4 {
                let soil_patch = sstep(0.68, 0.88, fbm2([wx * 0.15 + 11.3, wy * 0.15 + 4.7]));
                ground_col = mix3(ground_col, scale3(pal.sand_a, 0.74), soil_patch * 0.22);
            } else if biome_id == 1 {
                let dune_rip = (wx * 3.1 + wy * 1.2 + n_broad * 5.0).sin() * 0.028;
                ground_col = add3(ground_col, [dune_rip, dune_rip * 0.85, dune_rip * 0.55]);
            } else if biome_id == 2 {
                let crack = sstep(0.08, 0.0, (n_med - 0.5).abs()) * 0.14;
                ground_col = scale3(ground_col, 1.0 - crack);
            } else if biome_id == 5 {
                let drift = (wx * 1.8 - wy * 0.9 + n_broad * 3.5).sin() * 0.025;
                ground_col = add3(ground_col, [drift * 0.7, drift * 0.9, drift * 1.1]);
            }

            // Match the map-space tuft pattern and distance fade in terrain.wgsl.
            let mut fleck = 0.0;
            if detail > 0.0 {
                let q = [wx * 4.2 + wy * 1.9, wy * 3.4];
                let cell = [q[0].floor(), q[1].floor()];
                let seed = hash21(cell);
                let vx = q[0] - cell[0] - (0.24 + 0.46 * seed);
                let vy = q[1] - cell[1] - 0.53;
                let tuft = sstep(0.20, 0.02, (vx + vy * (seed - 0.45)).abs())
                    * sstep(0.44, 0.07, vy.abs());
                fleck = tuft * detail * (0.40 + n_broad) * (seed - 0.52);
                ground_col = scale3(ground_col, 1.0 + 0.37 * fleck);
            }

            // 1.5 Per-cell TemperateGrass override (`vmat == 2`, `MAP-007`).
            let grass_ov_w = bilerp4(
                if tile_visual_mat_cpu(t00) == 2 {
                    1.0
                } else {
                    0.0
                },
                if tile_visual_mat_cpu(t10) == 2 {
                    1.0
                } else {
                    0.0
                },
                if tile_visual_mat_cpu(t01) == 2 {
                    1.0
                } else {
                    0.0
                },
                if tile_visual_mat_cpu(t11) == 2 {
                    1.0
                } else {
                    0.0
                },
                sx,
                sy,
            );
            if grass_ov_w > 0.02 {
                let gpal = natural_biome_cpu(0);
                let mut g_col = mix3(gpal.ground_a, gpal.ground_b, n_broad * 0.60 + n_med * 0.40);
                g_col = mix3(g_col, gpal.ground_tuft, sstep(0.62, 0.90, n_fine) * 0.22);
                g_col = add3(g_col, [blade, blade * 1.05, blade * 0.80]);
                g_col = scale3(g_col, 1.0 + 0.37 * fleck);
                ground_col = mix3(
                    ground_col,
                    g_col,
                    sstep(0.20, 0.72, grass_ov_w + coast_wobble * 0.55),
                );
            }

            // 2. Smooth sandy beach / sandstone flats transition (incl. CoastalSandTransition `vmat == 3`).
            let sand_w = bilerp4(
                if t00.0 == 1 || tile_visual_mat_cpu(t00) == 3 {
                    1.0
                } else {
                    0.0
                },
                if t10.0 == 1 || tile_visual_mat_cpu(t10) == 3 {
                    1.0
                } else {
                    0.0
                },
                if t01.0 == 1 || tile_visual_mat_cpu(t01) == 3 {
                    1.0
                } else {
                    0.0
                },
                if t11.0 == 1 || tile_visual_mat_cpu(t11) == 3 {
                    1.0
                } else {
                    0.0
                },
                sx,
                sy,
            );
            let sand_mask = sstep(0.36, 0.64, sand_w + coast_wobble * 0.85);
            let mut sand_col = mix3(pal.sand_a, pal.sand_b, n_med * 0.62 + n_fine * 0.38);
            let sand_rip = (wx * 2.6 + wy * 0.9 + n_broad * 4.2).sin() * 0.022;
            sand_col = add3(sand_col, [sand_rip, sand_rip * 0.9, sand_rip * 0.65]);
            sand_col = scale3(sand_col, 1.0 + 0.23 * fleck);
            let mut col = mix3(ground_col, sand_col, sand_mask);

            // 3. Smooth swamp / marsh bog transition (code == 6, plus swamp-spanning bridges).
            let swamp_w = bilerp4(
                tile_is_swamp_surface_cpu(t00),
                tile_is_swamp_surface_cpu(t10),
                tile_is_swamp_surface_cpu(t01),
                tile_is_swamp_surface_cpu(t11),
                sx,
                sy,
            );
            let swamp_field = swamp_w + coast_wobble * 0.95;
            if swamp_field > 0.22 {
                let bog_bank = sstep(0.24, 0.50, swamp_field);
                let bog_inner = sstep(0.45, 0.62, swamp_field);
                let mud = [0.24, 0.27, 0.17];
                let pool_n = fbm2([wx * 0.72 + time * 0.05, wy * 0.72 - time * 0.04]);
                let bog_water = mix3([0.16, 0.29, 0.21], [0.25, 0.38, 0.23], pool_n);
                let moss = [0.34, 0.45, 0.21];
                let mut bog_col = mix3(mud, bog_water, sstep(0.34, 0.72, pool_n));
                bog_col = mix3(bog_col, moss, sstep(0.64, 0.88, n_fine) * 0.38);
                col = mix3(col, scale3(mud, 0.92), bog_bank * 0.45);
                col = mix3(col, bog_col, bog_inner);
            }

            // 4. Smooth rounded coastlines, wet sand, surf foam, and 3.5:1 anisotropic wind-swelled water!
            // Only Water-Bridges carry water underneath; Lava-Bridges NEVER bleed water/wet-sand!
            let water_w = bilerp4(
                tile_is_water_surface_cpu(t00),
                tile_is_water_surface_cpu(t10),
                tile_is_water_surface_cpu(t01),
                tile_is_water_surface_cpu(t11),
                sx,
                sy,
            );
            let water_field = water_w + coast_wobble;
            if water_field > 0.20 {
                let beach_rim =
                    sstep(0.22, 0.46, water_field) * (1.0 - sstep(0.46, 0.56, water_field));
                col = mix3(col, pal.sand_a, beach_rim * 0.55);
                let wet_rim =
                    sstep(0.37, 0.50, water_field) * (1.0 - sstep(0.50, 0.58, water_field));
                col = mix3(col, pal.wet_sand, wet_rim * 0.62);

                let water_mask = sstep(0.46, 0.54, water_field);
                if water_mask > 0.002 {
                    let deep_w = bilerp4(
                        if t00.0 == 2 && tile_visual_mat_cpu(t00) != 4 {
                            1.0
                        } else {
                            0.0
                        },
                        if t10.0 == 2 && tile_visual_mat_cpu(t10) != 4 {
                            1.0
                        } else {
                            0.0
                        },
                        if t01.0 == 2 && tile_visual_mat_cpu(t01) != 4 {
                            1.0
                        } else {
                            0.0
                        },
                        if t11.0 == 2 && tile_visual_mat_cpu(t11) != 4 {
                            1.0
                        } else {
                            0.0
                        },
                        sx,
                        sy,
                    );
                    let depth = deep_w / water_w.max(0.001);
                    let shelf = depth * 0.82
                        + if code == 2 && tile_visual_mat_cpu(center_t) != 4 {
                            0.18
                        } else {
                            0.
                        };
                    let shallows = add3(
                        mix3(pal.shallow_water, pal.mid_water, 0.12 + n_broad * 0.12),
                        [0.015, 0.068, 0.052],
                    );
                    let trench = [
                        pal.deep_water[0] * 0.67,
                        pal.deep_water[1] * 0.74,
                        pal.deep_water[2] * 0.89 + 0.035,
                    ];
                    let mut water_col = mix3(shallows, trench, sstep(0.34, 0.66, shelf));
                    let lip = sstep(0.12, 0.01, (depth - 0.38).abs()) * sstep(0.7, 0.96, water_w);
                    water_col = add3(water_col, scale3([0.07, 0.13, 0.11], lip));

                    let cos_w = 0.8829_f32;
                    let sin_w = -0.4695_f32;
                    let u_along = wx * cos_w - wy * sin_w;
                    let v_across = wx * sin_w + wy * cos_w;
                    let swell = fbm2([u_along * 0.35, v_across * 1.25 + time * 0.22]);
                    let ripple = fbm2([u_along * 0.85, v_across * 2.85 - time * 0.31]);
                    let crest_phase = v_across * 2.45 + swell * 2.8 + time * 0.95;
                    let crest = sstep(0.78, 0.98, 0.5 + 0.5 * crest_phase.sin())
                        * sstep(0.36, 0.78, ripple);
                    let sub_crest = (swell - 0.5) * 0.14 + (ripple - 0.5) * 0.07;

                    let glint = sstep(
                        0.93,
                        1.0,
                        (v_across * 14.0 + ripple * 7.0 + time * 1.6).sin(),
                    ) * sstep(0.53, 0.82, n_fine);
                    water_col = add3(
                        scale3(water_col, 0.95 + sub_crest),
                        scale3([0.089, 0.14, 0.17], glint * detail * fx_int),
                    );
                    water_col = mix3(
                        water_col,
                        add3(scale3(water_col, 1.24), [0.12, 0.20, 0.24]),
                        crest * 0.36 * fx_int * zoom_detail,
                    );

                    let shore_glow = (1.0 - sstep(0.50, 0.70, water_field)) * (1.0 - deep_w);
                    water_col = mix3(
                        water_col,
                        add3(scale3(pal.shallow_water, 1.12), [0.04, 0.06, 0.02]),
                        shore_glow * 0.35,
                    );

                    let surf_pulse = (time * 2.1 - water_field * 14.0 + n_med * 4.5).sin();
                    let foam_outer =
                        sstep(0.068, 0.008, (water_field - 0.525).abs()) * (0.68 + 0.32 * n_fine);
                    let foam_inner = sstep(
                        0.045,
                        0.006,
                        (water_field - (0.61 + surf_pulse * 0.022)).abs(),
                    ) * sstep(0.32, 0.78, n_fine)
                        * 0.52;
                    let surf_glint = sstep(0.70, 0.96, n_micro)
                        * (0.5 + 0.5 * (time * 3.4 + wx * 4.2 - wy * 3.1).sin())
                        * (foam_outer * 0.85 + crest * 0.45)
                        * fx_int
                        * zoom_detail;
                    let foam = (foam_outer + foam_inner).clamp(0.0, 0.92);
                    water_col = mix3(water_col, pal.foam, foam * 0.86);
                    water_col = add3(water_col, scale3([0.16, 0.20, 0.22], surf_glint));

                    col = mix3(col, water_col, water_mask);
                }
            }

            // 5. Smooth volcanic lava rivers & calderas (incl. Lava-Bridges) with animated bubbles & heat glow!
            let lava_w = bilerp4(
                tile_is_lava_surface_cpu(t00),
                tile_is_lava_surface_cpu(t10),
                tile_is_lava_surface_cpu(t01),
                tile_is_lava_surface_cpu(t11),
                sx,
                sy,
            );
            let lava_field = lava_w + coast_wobble * 0.95;
            if lava_field > 0.16 {
                let heat_pulse = 0.88 + 0.12 * (time * 2.6 + wx * 0.7 - wy * 0.5).sin();
                let bank_glow =
                    sstep(0.18, 0.50, lava_field) * (1.0 - sstep(0.48, 0.58, lava_field));
                col = mix3(col, [0.24, 0.14, 0.10], bank_glow * 0.55);
                col = add3(
                    col,
                    scale3([0.46, 0.15, 0.02], bank_glow * 0.62 * heat_pulse),
                );

                let lava_mask = sstep(0.45, 0.55, lava_field);
                if lava_mask > 0.002 {
                    let flow_x = wx * 0.62 + time * 0.11;
                    let flow_y = wy * 0.62 - time * 0.08;
                    let warp_x = fbm2([flow_x, flow_y]);
                    let warp_y = fbm2([flow_x + 5.2, flow_y + 1.3]);
                    let f_magma = fbm2([
                        wx * 0.85 + warp_x * 1.45 - time * 0.09,
                        wy * 0.85 + warp_y * 1.45 - time * 0.06,
                    ]);
                    let vein = sstep(0.26, 0.60, f_magma);
                    let hot_core = sstep(0.56, 0.84, f_magma);
                    let crust_col = add3([0.14, 0.10, 0.09], scale3([0.06, 0.03, 0.02], n_fine));
                    let mut magma_col = mix3([0.88, 0.20, 0.02], [1.00, 0.72, 0.12], hot_core);
                    magma_col = mix3(
                        magma_col,
                        [1.00, 0.95, 0.62],
                        sstep(0.78, 0.96, f_magma) * 0.85,
                    );
                    let bubble_grid_x = wx * 1.35;
                    let bubble_grid_y = wy * 1.35;
                    let b_cell = [bubble_grid_x.floor(), bubble_grid_y.floor()];
                    let b_seed = hash21(b_cell);
                    if b_seed > 0.58 && zoom_detail > 0.08 {
                        let b_phase = (time * 0.36 + b_seed * 7.13).rem_euclid(1.0);
                        let center_x = hash21([b_cell[0] + 3.1, b_cell[1] + 1.7]) * 0.56 + 0.22;
                        let center_y = hash21([b_cell[0] + 8.4, b_cell[1] + 5.2]) * 0.56 + 0.22;
                        let b_dist = (bubble_grid_x.rem_euclid(1.0) - center_x)
                            .hypot(bubble_grid_y.rem_euclid(1.0) - center_y);
                        let b_rad = 0.03 + 0.17 * b_phase;
                        let b_life = (b_phase * std::f32::consts::PI).sin();
                        let b_ring = sstep(0.055, 0.012, (b_dist - b_rad).abs()) * b_life;
                        let b_core = sstep(b_rad * 0.9, 0.0, b_dist) * (1.0 - b_phase) * 0.55;
                        let bubble_glow =
                            (b_ring * 0.85 + b_core).clamp(0.0, 1.0) * vein * fx_int * zoom_detail;
                        magma_col = mix3(magma_col, [1.00, 0.96, 0.68], bubble_glow * 0.78);
                    }
                    let shore_heat = (1.0 - sstep(0.50, 0.72, lava_field)) * 0.35;
                    let lava_col = mix3(
                        crust_col,
                        magma_col,
                        (0.28 + vein * 0.72 + shore_heat).clamp(0.0, 1.0),
                    );
                    col = mix3(col, lava_col, lava_mask);
                }
            }

            // 5.5 Crystalline Frozen Ice Barrier (`vmat == 1`, `MAP-007`).
            let ice_w = bilerp4(
                tile_is_frozen_barrier_cpu(t00),
                tile_is_frozen_barrier_cpu(t10),
                tile_is_frozen_barrier_cpu(t01),
                tile_is_frozen_barrier_cpu(t11),
                sx,
                sy,
            );
            let ice_field = ice_w + coast_wobble * 0.85;
            if ice_field > 0.18 {
                let frost_rim = sstep(0.20, 0.50, ice_field) * (1.0 - sstep(0.48, 0.58, ice_field));
                col = mix3(col, [0.76, 0.89, 0.96], frost_rim * 0.65);
                let ice_mask = sstep(0.45, 0.55, ice_field);
                if ice_mask > 0.002 {
                    let facet = fbm2([wx * 1.15 + 3.4, wy * 1.15 - 2.1]);
                    let crack =
                        sstep(0.06, 0.01, (fbm2([wx * 2.2, wy * 2.2]) - 0.5).abs()) * zoom_detail;
                    let mut ice_col = mix3(
                        [0.34, 0.68, 0.88],
                        [0.68, 0.90, 0.98],
                        facet * 0.75 + n_fine * 0.25,
                    );
                    ice_col = mix3(ice_col, [0.90, 0.97, 1.00], crack * 0.55);
                    let edge_frost = (1.0 - sstep(0.50, 0.74, ice_field)) * 0.35;
                    ice_col = mix3(ice_col, [0.88, 0.95, 1.00], edge_frost);
                    col = mix3(col, ice_col, ice_mask);
                }
            }

            // 6. Organic Dirt/Gravel Trails & Weathered Tactical Roads (suppressed over ResourceNodes).
            let near_res_socket = bilerp4(
                if t00.0 == 8 { 1.0 } else { 0.0 },
                if t10.0 == 8 { 1.0 } else { 0.0 },
                if t01.0 == 8 { 1.0 } else { 0.0 },
                if t11.0 == 8 { 1.0 } else { 0.0 },
                sx,
                sy,
            );
            let road_suppress = 1.0 - sstep(0.18, 0.52, near_res_socket);

            let d_road_w = bilerp4(
                if tile_road_code_cpu(t00) == 1 {
                    1.0
                } else {
                    0.0
                },
                if tile_road_code_cpu(t10) == 1 {
                    1.0
                } else {
                    0.0
                },
                if tile_road_code_cpu(t01) == 1 {
                    1.0
                } else {
                    0.0
                },
                if tile_road_code_cpu(t11) == 1 {
                    1.0
                } else {
                    0.0
                },
                sx,
                sy,
            ) * road_suppress;
            let p_road_w = bilerp4(
                if tile_road_code_cpu(t00) == 2 {
                    1.0
                } else {
                    0.0
                },
                if tile_road_code_cpu(t10) == 2 {
                    1.0
                } else {
                    0.0
                },
                if tile_road_code_cpu(t01) == 2 {
                    1.0
                } else {
                    0.0
                },
                if tile_road_code_cpu(t11) == 2 {
                    1.0
                } else {
                    0.0
                },
                sx,
                sy,
            ) * road_suppress;
            if d_road_w > 0.16 && water_field < 0.48 && lava_field < 0.48 && ice_field < 0.48 {
                let dirt_wobble =
                    (fbm2([wx * 1.15, wy * 1.15]) - 0.5) * 0.26 + (n_fine - 0.5) * 0.11;
                let dirt_m = sstep(0.38, 0.72, d_road_w + dirt_wobble);
                let rut_outer = sstep(0.13, 0.015, (d_road_w - 0.64).abs()) * 0.18;
                let rut_inner = sstep(0.11, 0.015, (d_road_w - 0.84).abs()) * 0.11;
                let verge_blend = sstep(0.36, 0.56, d_road_w) * (1.0 - sstep(0.56, 0.76, d_road_w));
                let pebble = (n_fine - 0.5) * 0.18 + (n_micro - 0.5) * 0.10;
                let mut dirt_col = scale3(pal.dirt_road, 0.94 + pebble - rut_outer - rut_inner);
                dirt_col = mix3(
                    dirt_col,
                    add3(scale3(pal.ground_a, 0.88), scale3(pal.dirt_road, 0.18)),
                    verge_blend * 0.25,
                );
                col = mix3(col, dirt_col, dirt_m * 0.84);
            }
            if p_road_w > 0.18 && water_field < 0.48 && lava_field < 0.48 && ice_field < 0.48 {
                let road_wear = (fbm2([wx * 1.4, wy * 1.4]) - 0.5) * 0.08;
                let paved_m = sstep(0.42, 0.58, p_road_w + road_wear * 0.65);
                let curb = sstep(0.58, 0.44, p_road_w) * sstep(0.34, 0.45, p_road_w);
                let r_l =
                    tile_road_code_cpu(sample_tile_cpu(prepared, col_tile - 1, row_tile)) == 2;
                let r_r =
                    tile_road_code_cpu(sample_tile_cpu(prepared, col_tile + 1, row_tile)) == 2;
                let r_u =
                    tile_road_code_cpu(sample_tile_cpu(prepared, col_tile, row_tile - 1)) == 2;
                let r_d =
                    tile_road_code_cpu(sample_tile_cpu(prepared, col_tile, row_tile + 1)) == 2;
                let is_pad_interior = r_l && r_r && r_u && r_d;
                let slab_seam = sstep(0.038, 0.0, (tc_x.fract() - 0.5).abs()).max(sstep(
                    0.038,
                    0.0,
                    (tc_y.fract() - 0.5).abs(),
                )) * 0.07
                    * zoom_detail;
                let dust_tint = mix3([0.40, 0.42, 0.44], scale3(pal.dirt_road, 0.78), 0.20);
                let crack = sstep(
                    0.045,
                    0.0,
                    (fbm2([wx * 2.4 + 3.7, wy * 2.4 + 9.1]) - 0.5).abs(),
                ) * 0.08
                    * zoom_detail;
                let mut concrete = add3(
                    scale3(dust_tint, 0.93 + n_fine * 0.11 - crack),
                    [-slab_seam, -slab_seam, -slab_seam],
                );
                if is_pad_interior {
                    let bolt = sstep(
                        0.08,
                        0.025,
                        ((lx - 0.5).abs() - 0.36).hypot((ly - 0.5).abs() - 0.36),
                    ) * zoom_detail;
                    concrete = mix3(concrete, [0.25, 0.27, 0.29], bolt * 0.45);
                } else {
                    let road_vert = (r_u || r_d) && !(r_l && r_r);
                    let road_horiz = (r_l || r_r) && !(r_u && r_d);
                    if road_vert || road_horiz {
                        let axis_u = if road_vert { tc_y } else { tc_x };
                        let axis_v = if road_vert { lx } else { ly };
                        let dash = if (axis_u * 1.4).fract() >= 0.38 {
                            1.0
                        } else {
                            0.0
                        };
                        let center_stripe = sstep(0.048, 0.01, (axis_v - 0.5).abs())
                            * sstep(0.68, 0.88, p_road_w)
                            * dash
                            * zoom_detail;
                        concrete = mix3(concrete, [0.66, 0.62, 0.46], center_stripe * 0.34);
                    }
                }
                col = mix3(
                    col,
                    add3(scale3(pal.dirt_road, 0.58), [0.10, 0.10, 0.11]),
                    curb * 0.58,
                );
                col = mix3(col, concrete, paved_m * 0.88);
            }

            // 7. Strict `MegastructureCliff` (`code == 4`) 3D Rock Cliffs & Walkable High-Ground Plateaus!
            let e00 = f32::from(t00.1);
            let e10 = f32::from(t10.1);
            let e01 = f32::from(t01.1);
            let e11 = f32::from(t11.1);
            let h_raw = bilerp4(e00, e10, e01, e11, sx, sy);

            let cliff_raw = bilerp4(
                tile_cliff_density_cpu(t00),
                tile_cliff_density_cpu(t10),
                tile_cliff_density_cpu(t01),
                tile_cliff_density_cpu(t11),
                sx,
                sy,
            );
            let rock_wobble = ((fbm2([wx * 0.78, wy * 0.78]) - 0.5) * 0.22
                + (fbm2([wx * 1.95 + 7.3, wy * 1.95 + 13.1]) - 0.5) * 0.08)
                .clamp(-0.13, 0.13);
            let cliff_field = cliff_raw + rock_wobble;

            if cliff_raw < 0.42 && water_field < 0.46 && lava_field < 0.46 {
                let plateau_lift = sstep(2.4, 3.8, h_raw) * 0.055;
                col = scale3(col, 1.0 + plateau_lift);
            }

            if cliff_raw < 0.86 {
                let c_nw1 = sample_smooth_cliff_cpu(prepared, tc_x - 0.42, tc_y - 0.48);
                let c_nw2 = sample_smooth_cliff_cpu(prepared, tc_x - 0.82, tc_y - 0.94);
                let drop1 = sstep(0.14, 0.56, c_nw1 - cliff_raw);
                let drop2 = sstep(0.32, 0.78, c_nw2 - cliff_raw) * 0.55;
                let cast_sh = drop1.max(drop2).clamp(0.0, 1.0);
                let cliff_contact_ao =
                    sstep(0.30, 0.46, cliff_raw) * (1.0 - sstep(0.46, 0.60, cliff_raw)) * 0.22;
                col = scale3(
                    col,
                    1.0 - (cast_sh * 0.42 + cliff_contact_ao).clamp(0.0, 0.50),
                );
            }

            let eps = 0.28_f32;
            let c_east = sample_smooth_cliff_cpu(prepared, tc_x + eps, tc_y);
            let c_west = sample_smooth_cliff_cpu(prepared, tc_x - eps, tc_y);
            let c_south = sample_smooth_cliff_cpu(prepared, tc_x, tc_y + eps);
            let c_north = sample_smooth_cliff_cpu(prepared, tc_x, tc_y - eps);
            let grad_x = (c_east - c_west) / (2.0 * eps);
            let grad_y = (c_south - c_north) / (2.0 * eps);
            let slope_mag = grad_x.hypot(grad_y);
            let light_face = (0.50 + (grad_x * 0.72 + grad_y * 0.69) * 0.92).clamp(0.0, 1.0);

            if cliff_field > 0.43 {
                let cliff_mask = sstep(0.45, 0.56, cliff_field);
                let wall_band =
                    sstep(0.45, 0.58, cliff_field) * (1.0 - sstep(0.66, 0.86, cliff_field));
                let striation = fbm2([wx * 4.2 + wy * 0.6, wy * 1.5]);
                let ridged = 1.0 - (fbm2([wx * 1.35, wy * 1.35]) * 2.0 - 1.0).abs();
                let strata = 0.5 + 0.5 * (cliff_field * 26.0 + n_med * 3.2).sin();

                let mut rock_col = mix3(
                    scale3(pal.cliff_top, 0.86),
                    scale3(pal.cliff_top, 1.12),
                    n_med * 0.55 + ridged * 0.45,
                );
                let rf = (n_fine - 0.5) * 0.075;
                rock_col = add3(rock_col, [rf, rf, rf]);
                let fissure =
                    sstep(0.05, 0.006, (striation - 0.44).abs()) * sstep(0.36, 0.72, n_med);
                rock_col = scale3(rock_col, 1.0 - 0.23 * detail * fissure);

                let lit_wall = mix3(
                    scale3(pal.cliff_side, 0.90),
                    pal.cliff_hi,
                    (light_face * 0.92 + striation * 0.22 - 0.10).clamp(0.0, 1.0),
                );
                let banded_wall = scale3(lit_wall, 0.84 + strata * 0.18 + striation * 0.16);
                let rim_bevel = sstep(0.16, 0.68, slope_mag) * sstep(0.55, 0.92, light_face);

                let mut tier4_col = mix3(
                    rock_col,
                    banded_wall,
                    (wall_band * 0.92 + sstep(0.22, 0.72, slope_mag) * 0.52).clamp(0.0, 1.0),
                );
                tier4_col = mix3(tier4_col, pal.cliff_hi, rim_bevel * 0.64);
                let se_wall = sstep(0.18, 0.66, slope_mag) * sstep(0.46, 0.08, light_face);
                tier4_col = mix3(tier4_col, scale3(pal.cliff_side, 0.66), se_wall * 0.82);

                let soft_w = bilerp4(
                    if t00.0 == 4 && t00.1 == 2 { 1. } else { 0. },
                    if t10.0 == 4 && t10.1 == 2 { 1. } else { 0. },
                    if t01.0 == 4 && t01.1 == 2 { 1. } else { 0. },
                    if t11.0 == 4 && t11.1 == 2 { 1. } else { 0. },
                    sx,
                    sy,
                );
                let soft = sstep(0.26, 0.62, soft_w);
                let shelf_col = scale3(mix3(rock_col, pal.sand_a, 0.42), 0.83 + light_face * 0.29);
                let scarp =
                    sstep(0.09, 0.015, (cliff_field - 0.76).abs()) * (0.35 + 0.65 * light_face);
                tier4_col = mix3(scale3(tier4_col, 0.78), pal.cliff_hi, scarp);
                tier4_col = mix3(tier4_col, shelf_col, soft * 0.92);

                let summit_w = bilerp4(
                    if t00.0 == 4 && t00.1 >= 5 { 1.0 } else { 0.0 },
                    if t10.0 == 4 && t10.1 >= 5 { 1.0 } else { 0.0 },
                    if t01.0 == 4 && t01.1 >= 5 { 1.0 } else { 0.0 },
                    if t11.0 == 4 && t11.1 >= 5 { 1.0 } else { 0.0 },
                    sx,
                    sy,
                ) + rock_wobble * 0.75;
                if summit_w > 0.36 {
                    let peak_mask = sstep(0.40, 0.64, summit_w);
                    let peak_ridge =
                        1.0 - (fbm2([wx * 2.1 - wy * 1.2, wy * 2.1 + wx * 1.1]) * 2.0 - 1.0).abs();
                    let facet_lit =
                        (light_face * 0.78 + (peak_ridge - 0.45) * 0.38 + 0.08).clamp(0.0, 1.0);
                    let mut peak_col = mix3(scale3(pal.cliff_side, 0.76), pal.cliff_hi, facet_lit);
                    let crest = sstep(0.62, 0.96, summit_w + (peak_ridge - 0.5) * 0.24);
                    let fault = sstep(0.24, 0.05, peak_ridge);
                    peak_col = mix3(
                        scale3(peak_col, 0.64),
                        pal.peak_crest,
                        crest * (0.55 + 0.42 * facet_lit),
                    );
                    peak_col = scale3(peak_col, 1. - fault * 0.65);
                    tier4_col = mix3(tier4_col, peak_col, peak_mask);
                }

                col = mix3(col, tier4_col, cliff_mask);
            }

            // 8. Bridge cast shadow onto water/lava SE of bridge.
            if code != 7 {
                let br_north = sample_tile_cpu(prepared, col_tile, row_tile - 1).0 == 7;
                let br_west = sample_tile_cpu(prepared, col_tile - 1, row_tile).0 == 7;
                let br_nw = sample_tile_cpu(prepared, col_tile - 1, row_tile - 1).0 == 7;
                let mut br_sh = 0.0_f32;
                if br_north {
                    br_sh = br_sh.max(sstep(0.38, 0.0, ly));
                }
                if br_west {
                    br_sh = br_sh.max(sstep(0.32, 0.0, lx));
                }
                if br_nw {
                    br_sh = br_sh.max(sstep(0.34, 0.0, lx.hypot(ly)));
                }
                if br_sh > 0.01 {
                    col = scale3(col, 1.0 - br_sh * 0.42);
                }
            }

            // 9. Auto-Oriented Steel-Girder & Lava-Safe Basalt Bridges (code == 7).
            if code == 7 {
                let flags = center_t.3;
                let is_lava_bridge = (flags & BRIDGE_FLAG_LAVA) != 0;
                let is_vertical = (flags & BRIDGE_FLAG_VERTICAL) != 0;
                let center_mid = (flags & BRIDGE_FLAG_CENTER_MID) != 0;
                let center_bot_edge = (flags & BRIDGE_FLAG_CENTER_BOT_EDGE) != 0;
                let center_top_edge = (flags & BRIDGE_FLAG_CENTER_TOP_EDGE) != 0;
                let top_open = (flags & BRIDGE_FLAG_TOP_RAIL) != 0;
                let bot_open = (flags & BRIDGE_FLAG_BOT_RAIL) != 0;

                let t_l = sample_tile_cpu(prepared, col_tile - 1, row_tile);
                let t_r = sample_tile_cpu(prepared, col_tile + 1, row_tile);
                let t_u = sample_tile_cpu(prepared, col_tile, row_tile - 1);
                let t_d = sample_tile_cpu(prepared, col_tile, row_tile + 1);
                let n_l = t_l.0;
                let n_r = t_r.0;
                let n_u = t_u.0;
                let n_d = t_d.0;
                let l_haz = tile_is_bridge_hazard_cpu(t_l);
                let r_haz = tile_is_bridge_hazard_cpu(t_r);
                let u_haz = tile_is_bridge_hazard_cpu(t_u);
                let d_haz = tile_is_bridge_hazard_cpu(t_d);

                let is_stone_bridge = is_lava_bridge || biome_id == 1 || biome_id == 2;
                let span_u = if is_vertical { ly } else { lx };
                let span_v = if is_vertical { lx } else { ly };

                let base_deck = if is_stone_bridge {
                    if is_lava_bridge || biome_id == 2 {
                        [0.30, 0.27, 0.26]
                    } else {
                        [0.58, 0.48, 0.35]
                    }
                } else {
                    [0.45, 0.49, 0.53]
                };
                let mut deck = scale3(base_deck, 0.94 + n_fine * 0.10);
                let plank_seam =
                    sstep(0.070, 0.0, ((span_u * 4.0).fract() - 0.5).abs()) * 0.12 * zoom_detail;
                let deck_plate = sstep(0.048, 0.0, (span_v - 0.5).abs()) * 0.045 * zoom_detail;
                let seam = plank_seam + deck_plate;
                deck = add3(deck, [-seam, -seam, -seam]);

                let center_dist = if center_mid {
                    (span_v - 0.5).abs()
                } else if center_bot_edge {
                    1.0 - span_v
                } else if center_top_edge {
                    span_v
                } else {
                    10.0
                };
                let dash = if (span_u * 2.0).fract() >= 0.28 {
                    1.0
                } else {
                    0.0
                };
                let center_line = sstep(0.042, 0.010, center_dist) * dash * zoom_detail;
                let stripe_col = if is_lava_bridge {
                    [0.86, 0.60, 0.24]
                } else {
                    [0.78, 0.69, 0.40]
                };
                deck = mix3(deck, stripe_col, center_line * 0.62);

                let mut rail_d = 1.0_f32;
                let mut nw_rail = 1.0_f32;
                if top_open {
                    rail_d = rail_d.min(span_v);
                    nw_rail = 1.10;
                }
                if bot_open && (1.0 - span_v) < rail_d {
                    rail_d = 1.0 - span_v;
                    nw_rail = 0.72;
                }
                if rail_d < 0.24 {
                    let inner_sh = sstep(0.22, 0.12, rail_d);
                    deck = scale3(deck, 1.0 - inner_sh * 0.26);
                    let rail_outer = sstep(0.14, 0.10, rail_d);
                    if is_stone_bridge {
                        let block_seam = sstep(0.08, 0.0, ((span_u * 3.0).fract() - 0.5).abs());
                        let p_base = if is_lava_bridge || biome_id == 2 {
                            [0.19, 0.17, 0.17]
                        } else {
                            [0.44, 0.35, 0.24]
                        };
                        let p_hi = scale3(p_base, 1.45 * nw_rail);
                        let mut p_col = mix3(p_base, p_hi, sstep(0.08, 0.02, rail_d) * 0.75);
                        p_col = scale3(p_col, 1.0 - block_seam * 0.25);
                        if is_lava_bridge {
                            let magma_pulse =
                                0.85 + 0.15 * (time * 2.8 + wx * 1.1 + wy * 0.9).sin();
                            p_col = add3(
                                p_col,
                                scale3(
                                    [0.54, 0.17, 0.02],
                                    sstep(0.12, 0.0, rail_d) * 0.72 * magma_pulse,
                                ),
                            );
                        }
                        deck = mix3(deck, p_col, rail_outer * 0.96);
                    } else {
                        let truss_u = (span_u * 2.0).fract();
                        let diag_a = (rail_d / 0.13 - truss_u).abs();
                        let diag_b = (rail_d / 0.13 - (1.0 - truss_u)).abs();
                        let cross_brace = sstep(0.17, 0.04, diag_a.min(diag_b)) * rail_outer;
                        let top_chord = sstep(0.038, 0.008, (rail_d - 0.048).abs());
                        let mut girder_col = mix3(
                            [0.24, 0.27, 0.31],
                            scale3([0.68, 0.72, 0.76], nw_rail),
                            (cross_brace * 0.58 + top_chord * 0.85).clamp(0.0, 1.0),
                        );
                        let rivet = sstep(
                            0.12,
                            0.03,
                            ((span_u * 4.0).fract() - 0.5).hypot((rail_d - 0.048) * 6.0),
                        ) * zoom_detail;
                        girder_col = mix3(girder_col, [0.86, 0.89, 0.92], rivet * 0.45);
                        deck = mix3(deck, girder_col, rail_outer * 0.96);
                    }
                }

                let start_land = if is_vertical {
                    !u_haz && n_u != 7
                } else {
                    !l_haz && n_l != 7
                };
                let end_land = if is_vertical {
                    !d_haz && n_d != 7
                } else {
                    !r_haz && n_r != 7
                };
                let mut abut = 0.0_f32;
                let mut land_blend = 0.0_f32;
                if start_land {
                    abut = abut.max(sstep(0.28, 0.04, span_u));
                    land_blend = land_blend.max(sstep(0.14, 0.0, span_u));
                }
                if end_land {
                    abut = abut.max(sstep(0.72, 0.96, span_u));
                    land_blend = land_blend.max(sstep(0.86, 1.0, span_u));
                }
                let abut_col = if is_lava_bridge {
                    [0.36, 0.31, 0.28]
                } else {
                    [0.54, 0.53, 0.50]
                };
                deck = mix3(deck, abut_col, abut * 0.50);
                deck = mix3(deck, ground_col, land_blend * 0.30);
                col = deck;
            }

            // 10. Recessed Metallic/Mineral Resource Pool Socket (code == 8).
            if code == 8 {
                let rpx = lx - 0.5;
                let rpy = ly - 0.5;
                let d = rpx.hypot(rpy);
                let ang = rpy.atan2(rpx);
                let outer_berm = sstep(0.50, 0.39, d);
                let steel_ring = sstep(0.44, 0.37, d) * sstep(0.26, 0.33, d);
                let lugs = sstep(0.46, 0.40, d)
                    * sstep(0.32, 0.37, d)
                    * if (ang * 8.0).cos() >= 0.45 { 1.0 } else { 0.0 };
                let rim_lit = ((-rpx - rpy) * 1.4 + 0.55).clamp(0.0, 1.0);
                let pit = sstep(0.32, 0.21, d);
                let pulse = 0.88 + 0.12 * (time * 2.2 + wx * 0.7 + wy * 0.5).sin();
                let crystal = sstep(0.24, 0.05, d)
                    * (0.68 + 0.32 * (ang * 6.0 + n_fine * 4.0).sin() * 0.5 + 0.16);
                let core_hot = sstep(0.13, 0.02, d);

                col = mix3(col, [0.055, 0.076, 0.10], outer_berm * 0.92);
                let ring_col = mix3([0.14, 0.18, 0.22], [0.84, 0.90, 0.94], rim_lit);
                col = mix3(
                    col,
                    ring_col,
                    (steel_ring * 0.92 + lugs * 0.75).clamp(0.0, 1.0),
                );
                col = mix3(col, [0.018, 0.04, 0.065], pit * 0.98);
                let mineral_col =
                    scale3(mix3([0.04, 0.72, 0.56], [0.62, 1.0, 0.86], core_hot), pulse);
                col = mix3(
                    col,
                    mineral_col,
                    (crystal * 0.98 + core_hot * 0.45).clamp(0.0, 1.0),
                );
                let rim_dist = (d - 0.298).abs();
                let rim = sstep(0.068 - 0.022 * zoom_detail, 0.012, rim_dist);
                let halo = sstep(0.155, 0.02, rim_dist);
                col = mix3(col, [0.10, 1.0, 0.77], rim * pulse);
                col = add3(col, scale3([0.015, 0.20, 0.17], halo * pulse));
            }

            fb[row_off + px] = [
                col[0].clamp(0.0, 1.0),
                col[1].clamp(0.0, 1.0),
                col[2].clamp(0.0, 1.0),
                1.0,
            ];
        }
    }
}

struct NaturalBiomeCpu {
    ground_a: [f32; 3],
    ground_b: [f32; 3],
    ground_tuft: [f32; 3],
    sand_a: [f32; 3],
    sand_b: [f32; 3],
    wet_sand: [f32; 3],
    deep_water: [f32; 3],
    mid_water: [f32; 3],
    shallow_water: [f32; 3],
    foam: [f32; 3],
    cliff_top: [f32; 3],
    cliff_side: [f32; 3],
    cliff_hi: [f32; 3],
    peak_crest: [f32; 3],
    dirt_road: [f32; 3],
}

#[allow(clippy::too_many_lines)]
fn natural_biome_cpu(biome_id: u8) -> NaturalBiomeCpu {
    match biome_id {
        1 => NaturalBiomeCpu {
            ground_a: [0.73, 0.60, 0.39],
            ground_b: [0.82, 0.69, 0.47],
            ground_tuft: [0.62, 0.49, 0.30],
            sand_a: [0.65, 0.50, 0.31],
            sand_b: [0.75, 0.59, 0.38],
            wet_sand: [0.48, 0.37, 0.24],
            deep_water: [0.08, 0.28, 0.47],
            mid_water: [0.14, 0.43, 0.60],
            shallow_water: [0.24, 0.60, 0.71],
            foam: [0.90, 0.94, 0.94],
            cliff_top: [0.60, 0.43, 0.26],
            cliff_side: [0.34, 0.21, 0.12],
            cliff_hi: [0.80, 0.62, 0.42],
            peak_crest: [0.86, 0.70, 0.50],
            dirt_road: [0.55, 0.42, 0.27],
        },
        2 => NaturalBiomeCpu {
            ground_a: [0.21, 0.19, 0.19],
            ground_b: [0.29, 0.26, 0.25],
            ground_tuft: [0.15, 0.14, 0.14],
            sand_a: [0.35, 0.28, 0.24],
            sand_b: [0.44, 0.35, 0.29],
            wet_sand: [0.22, 0.17, 0.15],
            deep_water: [0.09, 0.21, 0.31],
            mid_water: [0.14, 0.31, 0.42],
            shallow_water: [0.21, 0.41, 0.50],
            foam: [0.78, 0.84, 0.86],
            cliff_top: [0.33, 0.29, 0.28],
            cliff_side: [0.13, 0.11, 0.11],
            cliff_hi: [0.48, 0.41, 0.38],
            peak_crest: [0.44, 0.34, 0.30],
            dirt_road: [0.34, 0.29, 0.26],
        },
        3 => NaturalBiomeCpu {
            ground_a: [0.27, 0.38, 0.21],
            ground_b: [0.35, 0.46, 0.26],
            ground_tuft: [0.20, 0.30, 0.16],
            sand_a: [0.46, 0.41, 0.27],
            sand_b: [0.54, 0.48, 0.33],
            wet_sand: [0.31, 0.28, 0.18],
            deep_water: [0.10, 0.25, 0.29],
            mid_water: [0.16, 0.35, 0.35],
            shallow_water: [0.23, 0.45, 0.39],
            foam: [0.76, 0.86, 0.80],
            cliff_top: [0.37, 0.40, 0.32],
            cliff_side: [0.19, 0.22, 0.17],
            cliff_hi: [0.51, 0.54, 0.44],
            peak_crest: [0.49, 0.54, 0.42],
            dirt_road: [0.44, 0.37, 0.24],
        },
        4 => NaturalBiomeCpu {
            ground_a: [0.27, 0.47, 0.20],
            ground_b: [0.36, 0.58, 0.26],
            ground_tuft: [0.20, 0.38, 0.15],
            sand_a: [0.80, 0.72, 0.49],
            sand_b: [0.88, 0.80, 0.58],
            wet_sand: [0.58, 0.51, 0.34],
            deep_water: [0.06, 0.27, 0.51],
            mid_water: [0.11, 0.43, 0.65],
            shallow_water: [0.20, 0.62, 0.76],
            foam: [0.93, 0.97, 0.99],
            cliff_top: [0.45, 0.46, 0.45],
            cliff_side: [0.22, 0.25, 0.27],
            cliff_hi: [0.58, 0.60, 0.54],
            peak_crest: [0.52, 0.58, 0.45],
            dirt_road: [0.62, 0.52, 0.34],
        },
        5 => NaturalBiomeCpu {
            ground_a: [0.78, 0.84, 0.90],
            ground_b: [0.88, 0.93, 0.97],
            ground_tuft: [0.67, 0.75, 0.83],
            sand_a: [0.59, 0.66, 0.72],
            sand_b: [0.70, 0.76, 0.82],
            wet_sand: [0.43, 0.51, 0.59],
            deep_water: [0.07, 0.21, 0.37],
            mid_water: [0.15, 0.35, 0.53],
            shallow_water: [0.27, 0.53, 0.69],
            foam: [0.94, 0.98, 1.00],
            cliff_top: [0.50, 0.58, 0.66],
            cliff_side: [0.25, 0.32, 0.41],
            cliff_hi: [0.86, 0.92, 0.97],
            peak_crest: [0.95, 0.98, 1.00],
            dirt_road: [0.52, 0.56, 0.60],
        },
        _ => NaturalBiomeCpu {
            ground_a: [0.32, 0.48, 0.21],
            ground_b: [0.41, 0.58, 0.27],
            ground_tuft: [0.24, 0.39, 0.16],
            sand_a: [0.74, 0.65, 0.45],
            sand_b: [0.83, 0.74, 0.54],
            wet_sand: [0.52, 0.45, 0.31],
            deep_water: [0.08, 0.31, 0.54],
            mid_water: [0.14, 0.45, 0.66],
            shallow_water: [0.23, 0.60, 0.76],
            foam: [0.92, 0.97, 0.99],
            cliff_top: [0.48, 0.45, 0.39],
            cliff_side: [0.24, 0.22, 0.19],
            cliff_hi: [0.64, 0.61, 0.54],
            peak_crest: [0.68, 0.66, 0.60],
            dirt_road: [0.56, 0.46, 0.31],
        },
    }
}

fn render_fog_pass(prepared: &PreparedFrame, first: usize, fb: &mut [[f32; 4]]) {
    let w = prepared.viewport_width as usize;
    if w == 0 || fb.is_empty() {
        return;
    }
    let h = first + fb.len() / w;
    let u = &prepared.uniforms;
    let vp_x = u.viewport_time[0];
    let vp_y = u.viewport_time[1];
    let cam = [u.camera[0], u.camera[1]];
    let zoom = if u.camera[2].is_finite() {
        u.camera[2].max(0.25)
    } else {
        1.0
    };
    let fog_cell = if u.fog_info[2].is_finite() && u.fog_info[2] > 0.0 {
        u.fog_info[2].max(0.25)
    } else {
        1.0
    };
    let fw = (u.fog_info[0] * fog_cell).max(1.0);
    let fh = (u.fog_info[1] * fog_cell).max(1.0);

    for py in first..h {
        #[allow(clippy::cast_precision_loss)]
        let wy = ((py as f32 + 0.5) - vp_y * 0.5) / zoom + cam[1];
        let row_off = (py - first) * w;
        for px in 0..w {
            #[allow(clippy::cast_precision_loss)]
            let wx = ((px as f32 + 0.5) - vp_x * 0.5) / zoom + cam[0];
            let vis = sample_fog_bilinear(
                prepared,
                (wx / fw).clamp(0.0, 1.0),
                (wy / fh).clamp(0.0, 1.0),
            );
            let explored_alpha = sstep(0.96, 0.51, vis) * 0.55;
            let shroud_t = sstep(0.48, 0.04, vis);
            let alpha = (explored_alpha + (1.0 - explored_alpha) * shroud_t).clamp(0.0, 1.0);
            if alpha <= 0.002 {
                continue;
            }
            let col = mix3([0.02, 0.04, 0.08], [0.0, 0.0, 0.0], shroud_t);
            let src = [col[0], col[1], col[2], alpha];
            blend_pixel(&mut fb[row_off + px], src, BlendMode::Alpha);
        }
    }
}

fn sample_fog_bilinear(prepared: &PreparedFrame, u: f32, v: f32) -> f32 {
    let fw = prepared.fog_width.max(1);
    let fh = prepared.fog_height.max(1);
    #[allow(clippy::cast_precision_loss)]
    let gx = u * fw as f32 - 0.5;
    #[allow(clippy::cast_precision_loss)]
    let gy = v * fh as f32 - 0.5;
    #[allow(clippy::cast_possible_truncation)]
    let x0 = gx.floor() as i32;
    #[allow(clippy::cast_possible_truncation)]
    let y0 = gy.floor() as i32;
    #[allow(clippy::cast_precision_loss)]
    let fx = (gx - x0 as f32).clamp(0.0, 1.0);
    #[allow(clippy::cast_precision_loss)]
    let fy = (gy - y0 as f32).clamp(0.0, 1.0);

    let read = |cx: i32, cy: i32| -> f32 {
        let max_x = i32::try_from(fw.saturating_sub(1)).unwrap_or(0);
        let max_y = i32::try_from(fh.saturating_sub(1)).unwrap_or(0);
        let ux = u32::try_from(cx.clamp(0, max_x)).unwrap_or(0) as usize;
        let uy = u32::try_from(cy.clamp(0, max_y)).unwrap_or(0) as usize;
        let val = prepared
            .fog_texels
            .get(uy * fw as usize + ux)
            .copied()
            .unwrap_or(255);
        f32::from(val) / 255.0
    };

    let c00 = read(x0, y0);
    let c10 = read(x0.saturating_add(1), y0);
    let c01 = read(x0, y0.saturating_add(1));
    let c11 = read(x0.saturating_add(1), y0.saturating_add(1));
    let top = c00 + (c10 - c00) * fx;
    let bot = c01 + (c11 - c01) * fx;
    top + (bot - top) * fy
}

fn rasterize_batch(
    prepared: &PreparedFrame,
    atlas: &UnitAtlas,
    range: &Range<u32>,
    blend: BlendMode,
    first: usize,
    fb: &mut [[f32; 4]],
) {
    if range.end <= range.start || fb.is_empty() {
        return;
    }
    let start = range.start as usize;
    let end = (range.end as usize).min(prepared.instances.len());
    let w = prepared.viewport_width as usize;
    if w == 0 {
        return;
    }
    let h = first + fb.len() / w;
    let vp_x = prepared.uniforms.viewport_time[0];
    let vp_y = prepared.uniforms.viewport_time[1];
    let cam = [prepared.uniforms.camera[0], prepared.uniforms.camera[1]];
    let zoom = prepared.uniforms.camera[2].max(0.25);

    for inst in &prepared.instances[start..end] {
        let cx = inst.transform[0];
        let cy = inst.transform[1];
        let ext_width = inst.transform[2];
        let ext_height = inst.transform[3];
        let cos_a = inst.rot_kind[0];
        let sin_a = inst.rot_kind[1];
        if !(cx.is_finite()
            && cy.is_finite()
            && ext_width.is_finite()
            && ext_height.is_finite()
            && cos_a.is_finite()
            && sin_a.is_finite())
        {
            continue;
        }
        let hw = ext_width.max(1e-4);
        let hh = ext_height.max(1e-4);

        let rx = hw * cos_a.abs() + hh * sin_a.abs();
        let ry = hw * sin_a.abs() + hh * cos_a.abs();

        let min_col = ((cx - rx - cam[0]) * zoom + vp_x * 0.5).floor();
        let max_col = ((cx + rx - cam[0]) * zoom + vp_x * 0.5).ceil();
        let min_row = ((cy - ry - cam[1]) * zoom + vp_y * 0.5).floor();
        let max_row = ((cy + ry - cam[1]) * zoom + vp_y * 0.5).ceil();

        if !(min_col.is_finite()
            && max_col.is_finite()
            && min_row.is_finite()
            && max_row.is_finite())
            || max_col < 0.0
            || max_row < 0.0
            || min_col >= vp_x
            || min_row >= vp_y
        {
            continue;
        }

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let x0 = min_col.max(0.0) as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let x1 = (max_col.min(vp_x) as usize).min(w);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let y0 = min_row.max(0.0) as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let y1 = (max_row.min(vp_y) as usize).min(h);

        if y0 >= h || y1 <= first {
            continue;
        }
        let kind = inst.kind();
        let sub = inst.subkind();
        let texture = if kind == KIND_MAP_PROP {
            global_prop_atlas().texture()
        } else {
            atlas.texture()
        };
        let sampler = texture.sampler(2. * hw.min(hh) * zoom);
        let time_secs = if prepared.uniforms.viewport_time[2].is_finite() {
            prepared.uniforms.viewport_time[2]
        } else {
            0.0
        };
        let fx_intensity = if prepared.uniforms.viewport_time[3].is_finite() {
            prepared.uniforms.viewport_time[3]
        } else {
            1.0
        };
        for py in y0.max(first)..y1 {
            #[allow(clippy::cast_precision_loss)]
            let wy = ((py as f32 + 0.5) - vp_y * 0.5) / zoom + cam[1];
            let dy = wy - cy;
            let row_off = (py - first) * w;
            for px in x0..x1 {
                #[allow(clippy::cast_precision_loss)]
                let wx = ((px as f32 + 0.5) - vp_x * 0.5) / zoom + cam[0];
                let dx = wx - cx;
                let lx = (dx * cos_a + dy * sin_a) / hw;
                let ly = (-dx * sin_a + dy * cos_a) / hh;
                if !(lx.abs() <= 1.0 && ly.abs() <= 1.0) {
                    continue;
                }
                if let Some(rgba) =
                    shade_instance([lx, ly], inst, kind, sub, &sampler, time_secs, fx_intensity)
                {
                    blend_pixel(&mut fb[row_off + px], rgba, blend);
                }
            }
        }
    }
}

fn shade_instance(
    p: [f32; 2],
    inst: &GpuInstance,
    kind: u8,
    sub: u8,
    atlas: &TileSampler<'_>,
    time_secs: f32,
    fx_intensity: f32,
) -> Option<[f32; 4]> {
    match kind {
        KIND_UNIT_HULL => shade_unit_hull_cpu(p, inst, sub, atlas, time_secs),
        KIND_WRECK => shade_wreck_cpu(p, inst, sub, atlas),
        KIND_TURRET => shade_turret_cpu(p, inst, sub, atlas, time_secs),
        KIND_SHADOW_GLOW => shade_shadow_glow_cpu(p, inst, sub, atlas),
        KIND_ORDNANCE => shade_ordnance_cpu(p, inst, sub, fx_intensity),
        KIND_SHIELD_SHOCKWAVE => shade_shield_cpu(p, inst, sub),
        KIND_OVERLAY => shade_overlay_cpu(p, inst, sub),
        KIND_STRATEGIC_ICON => shade_icon_cpu(p, inst, sub),
        KIND_ROTOR => shade_rotor_cpu(p, inst),
        KIND_MAP_PROP => shade_map_prop_cpu(p, inst, sub, atlas),
        KIND_FOG_GHOST => shade_fog_ghost_cpu(p, inst, sub, atlas),
        _ => None,
    }
}

fn shade_map_prop_cpu(
    p: [f32; 2],
    inst: &GpuInstance,
    tile_idx: u8,
    atlas: &TileSampler<'_>,
) -> Option<[f32; 4]> {
    // Dedicated felled-tree log + splintered stump silhouette (`params[2] > 0.5`).
    if inst.params[2] > 0.5 {
        let stump_d = ((p[0] + 0.72) * 1.9).hypot(p[1] * 1.55);
        let log_d = sd_rounded_box([p[0] - 0.10, p[1]], [0.76, 0.42], 0.24);
        let sh_d = sd_rounded_box([p[0] - 0.16, p[1] - 0.14], [0.78, 0.44], 0.26);
        let stump_m = sstep(0.36, 0.24, stump_d);
        let log_m = sstep(0.06, -0.04, log_d);
        let sh_m = sstep(0.14, -0.04, sh_d) * 0.42;
        let body_m = log_m.max(stump_m);
        let alpha = body_m.max(sh_m) * inst.color_primary[3];
        if alpha <= 0.012 {
            return None;
        }
        let bark_grain = 0.84 + 0.16 * (p[0] * 16.0 + (p[1] * 11.0).sin() * 1.4).sin();
        let cyl_lit = (0.62 - p[1] * 0.58).clamp(0.28, 1.05);
        let bark_base = scale3([0.42, 0.30, 0.20], bark_grain * cyl_lit);
        let cut_face = sstep(0.22, 0.06, stump_d);
        let stump_col = mix3([0.36, 0.25, 0.16], [0.74, 0.58, 0.38], cut_face);
        let wood = mix3(bark_base, stump_col, stump_m * (1.0 - log_m * 0.5));
        let wood = mix3([0.02, 0.03, 0.04], wood, body_m);
        return Some([
            wood[0].clamp(0.0, 1.0),
            wood[1].clamp(0.0, 1.0),
            wood[2].clamp(0.0, 1.0),
            alpha,
        ]);
    }
    let texel = atlas.sample(tile_idx, p);
    let alpha = texel[3] * inst.color_primary[3];
    if alpha <= 0.012 {
        return None;
    }
    Some([
        (texel[0] * inst.color_primary[0]).clamp(0.0, 1.0),
        (texel[1] * inst.color_primary[1]).clamp(0.0, 1.0),
        (texel[2] * inst.color_primary[2]).clamp(0.0, 1.0),
        alpha,
    ])
}

pub(crate) fn shade_cyber_metallic_cpu(
    base: [f32; 3],
    team: [f32; 3],
    sig: [f32; 3],
    texel: [f32; 4],
    pulse: f32,
    emissive_boost: f32,
) -> [f32; 3] {
    let metal = texel[0];
    let team_mask = texel[1];
    let sig_mask = texel[2];

    // Blue-black ceramic, worn nickel edges and lacquered team panels.
    let shadow = add3(scale3(base, 0.16), [0.006, 0.009, 0.021]);
    let face = add3(scale3(base, 0.82), [0.17, 0.20, 0.25]);
    let mut col = mix3(shadow, face, sstep(0.08, 0.58, metal));
    col = mix3(col, [0.87, 0.90, 0.92], sstep(0.57, 1.0, metal));
    let lacquer = add3(
        scale3(team, 0.24 + metal * 0.92),
        scale3([0.53, 0.61, 0.71], sstep(0.58, 1.0, metal) * 0.43),
    );
    col = mix3(col, lacquer, team_mask);
    let glass = mix3(
        scale3(sig, 0.44 + 0.55 * pulse * emissive_boost),
        [1.; 3],
        sstep(0.79, 1.0, sig_mask) * 0.42,
    );
    mix3(col, glass, sig_mask).map(|v| v.clamp(0., 1.))
}

// Mirror hull_motion in batch.rs and shade_unit_hull in instanced.wgsl.
fn machinery(
    uv: [f32; 2],
    word: u16,
    time: f32,
    texel: [f32; 4],
    mut col: [f32; 3],
    sig: [f32; 3],
) -> [f32; 3] {
    let [x, y] = uv;
    let drive = word & 7;
    let throttle = f32::from((word >> 3) & 15) / 15.;
    let wear = f32::from((word >> 7) & 15) / 15.;
    let progress = f32::from(word >> 11) / 31.;
    let flank = y.abs();
    match drive {
        1 if throttle > 0. => {
            let track =
                sstep(0.32, 0.5, flank) * (1. - sstep(0.19, 0.43, texel[0])) * (1. - texel[1]);
            let shoe = sstep(
                0.28,
                0.48,
                ((x * 9. + time * 4.).rem_euclid(1.) - 0.5).abs(),
            );
            col = add3(col, scale3([0.22, 0.25, 0.28], track * shoe * throttle));
        }
        2..=4 => {
            let wave =
                0.5 + 0.5 * (x * 13. + flank * 6. + time * if drive == 2 { 18. } else { 8. }).sin();
            let boost = if drive == 3 {
                flank * 0.18
            } else {
                sstep(-0.16, -0.78, x) * 0.42
            };
            col = add3(
                col,
                scale3(
                    sig,
                    boost * wave * (0.28 + throttle) * (texel[1] + texel[2]),
                ),
            );
        }
        5 | 6 => {
            let angle = time * if drive == 5 { 2.6 } else { 1.65 };
            let (sn, cs) = angle.sin_cos();
            let axial = x * cs + y * sn;
            let across = y * cs - x * sn;
            let radius = x.hypot(y);
            if drive == 5 {
                let teeth = sstep(0.12, 0.19, radius)
                    * sstep(0.31, 0.28, radius)
                    * sstep(0.05, 0.018, axial.abs().min(across.abs()));
                col = mix3(col, [0.76, 0.82, 0.89], teeth * 0.85);
            } else {
                let sweep =
                    sstep(0.02, 0.14, axial) * sstep(-0.26, 0., across) * sstep(0.04, 0., across);
                col = add3(col, scale3(sig, sweep * sstep(0.52, 0.36, radius) * 0.78));
            }
        }
        7 => {
            col = add3(
                col,
                scale3(sig, throttle * texel[2] * sstep(0.35, 0.58, flank) * 0.45),
            );
        }
        _ => (),
    }
    if progress > 0. {
        let seam = (x - 1.48 * progress + 0.74).abs();
        let head = sstep(0.07, 0.014, seam);
        col = add3(
            col,
            scale3(
                [0.54, 0.95, 1.],
                head * (0.4 + 0.21 * (time * 16. + y * 14.).sin()),
            ),
        );
    }
    if wear > 0. {
        let burn = sstep(0.12, 0.55, wear);
        let split = sstep(0.40, 0.78, wear);
        let grit = 0.032 * (x * 37. + y * 17.).sin() * (y * 43. - x * 8.).sin();
        let pit = (x + 0.38).hypot(y - 0.18) + grit;
        let flank_hit = (x - 0.26).hypot(y + 0.35) - grit;
        let soot =
            (sstep(0.16 + 0.33 * wear, 0.04, pit) * burn).max(sstep(0.36, 0.05, flank_hit) * split);
        col = scale3(col, (1. - wear * 0.32) * (1. - 0.78 * soot));
        if split > 0. {
            let impact = [-0.38, 0.18];
            let bend = [-0.08, -0.10];
            let fork = [0.16, -0.04];
            let gap = sd_segment(uv, impact, bend)
                .min(sd_segment(uv, bend, fork))
                .min(sd_segment(uv, fork, [0.26, -0.35]))
                .min(sd_segment(uv, impact, [-0.54, 0.53]))
                + grit * 0.48;
            col = scale3(col, 1. - sstep(0.075, 0.01, gap) * split * 0.95);
            let glow = sstep(0.035, 0., gap).max(sstep(0.105, 0.02, pit));
            let heat = sstep(0.68, 0.98, wear) * glow * (0.7 + 0.2 * (time * 12. + x * 28.).sin());
            col = mix3(col, [1., 0.28, 0.045], heat);
        }
    }
    col
}

fn shade_unit_hull_cpu(
    p: [f32; 2],
    inst: &GpuInstance,
    tile_idx: u8,
    atlas: &TileSampler<'_>,
    time_secs: f32,
) -> Option<[f32; 4]> {
    let texel = atlas.sample(tile_idx, p);
    if texel[3] <= 0.015 {
        return None;
    }
    let prim = [
        inst.color_primary[0],
        inst.color_primary[1],
        inst.color_primary[2],
    ];
    let acc = [
        inst.color_accent[0],
        inst.color_accent[1],
        inst.color_accent[2],
    ];
    let sig = unpack_rgb_f32(inst.params[0]);
    let build_frac = inst.params[1];
    let is_submerged = inst.params[2] < 0.0;
    let emissive_boost = inst.params[2].abs().clamp(0.85, 1.55);
    let bank_angle = inst.params[3].clamp(-1.0, 1.0);
    let pulse = 0.90 + 0.10 * (time_secs * 4.0 + f32::from(tile_idx) * 0.7).sin();

    let surface = shade_cyber_metallic_cpu(prim, acc, sig, texel, pulse, emissive_boost);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut col = machinery(
        p,
        inst.color_accent[3].round() as u16,
        time_secs,
        texel,
        surface,
        sig,
    );
    if bank_angle.abs() > 0.02 {
        let wing_tilt = (-p[1] * bank_angle * 0.65).clamp(-0.26, 0.24);
        col = add3(
            scale3(col, 1.0 + wing_tilt),
            scale3([0.05, 0.06, 0.08], wing_tilt.max(0.0)),
        );
    }
    if is_submerged {
        let caustic = 0.5 + 0.5 * (p[0] * 10.0 + p[1] * 8.0 + time_secs * 3.2).sin();
        let deep_teal = [
            0.05 + 0.04 * caustic,
            0.30 + 0.14 * caustic,
            0.44 + 0.18 * caustic,
        ];
        col = mix3(col, deep_teal, 0.52);
    }
    if build_frac < 0.99 {
        let front = p[1] + build_frac * 2. - 1.;
        let grid = sstep(
            0.41,
            0.49,
            ((p[1] * 10. + time_secs).rem_euclid(1.) - 0.5).abs(),
        );
        let blueprint = scale3(acc, 0.29 + grid * 0.41 + texel[0] * 0.32);
        col = mix3(blueprint, col, sstep(-0.015, 0.015, front));
        col = add3(col, scale3([0.63, 0.96, 1.], sstep(0.065, 0., front.abs())));
    }
    Some([
        col[0].clamp(0.0, 1.0),
        col[1].clamp(0.0, 1.0),
        col[2].clamp(0.0, 1.0),
        texel[3] * inst.color_primary[3],
    ])
}

fn shade_fog_ghost_cpu(
    p: [f32; 2],
    inst: &GpuInstance,
    tile_idx: u8,
    atlas: &TileSampler<'_>,
) -> Option<[f32; 4]> {
    let texel = atlas.sample(tile_idx, p);
    if texel[3] <= 0.015 {
        return None;
    }
    let luma = (texel[0] * 0.72 + texel[1] * 0.22 + texel[2] * 0.16).clamp(0.0, 1.0);
    let slate_dark = [0.10, 0.17, 0.24];
    let cyan_holo = [0.42, 0.72, 0.86];
    let mut col = mix3(slate_dark, cyan_holo, sstep(0.08, 0.88, luma));

    let acc = [
        inst.color_accent[0],
        inst.color_accent[1],
        inst.color_accent[2],
    ];
    let muted_team = mix3([0.45, 0.68, 0.80], acc, 0.42);
    col = mix3(col, muted_team, (texel[1] * 0.55).clamp(0.0, 0.55));

    let edge_wire = sstep(0.92, 0.35, texel[3]) * sstep(0.05, 0.28, texel[3]);
    let scan = 0.5 + 0.5 * (p[1] * 28.0).sin();
    let holo_wire = [0.55, 0.88, 0.98];
    col = mix3(
        col,
        holo_wire,
        (edge_wire * 0.65 + scan * 0.08).clamp(0.0, 0.85),
    );

    let mut alpha = texel[3] * inst.color_primary[3];
    if inst.params[0] < 0.5 {
        let construct_band = if (p[1] * 8.0).rem_euclid(1.0) >= 0.42 {
            1.0
        } else {
            0.0
        };
        col = mix3(col, holo_wire, construct_band * 0.28);
        alpha *= 0.68 + 0.32 * construct_band;
    }
    Some([
        col[0].clamp(0.0, 1.0),
        col[1].clamp(0.0, 1.0),
        col[2].clamp(0.0, 1.0),
        alpha.clamp(0.0, 1.0),
    ])
}

fn shade_rotor_cpu(p: [f32; 2], inst: &GpuInstance) -> Option<[f32; 4]> {
    let d = p[0].hypot(p[1]);
    if d > 1.0 {
        return None;
    }
    let disc = sstep(0.96, 0.76, d) * 0.10;
    let tip_ring = sstep(0.038, 0.008, (d - 0.89).abs()) * 0.26;
    let sweep = sstep(0.47, 0.92, d) * 0.12;
    let blade_p = [p[0] - p[1] * sweep, p[1] + p[0] * sweep];
    let blade_h = sstep(0.025, -0.015, sd_box(blade_p, [0.90, 0.042]));
    let blade_v = sstep(0.025, -0.015, sd_box(blade_p, [0.042, 0.90]));
    let blade = blade_h.max(blade_v);
    let ang = p[1].atan2(p[0]);
    let streak = (ang * 4.0 - 0.35).cos().max(0.0).powi(6) * sstep(0.94, 0.16, d) * 0.28;
    let neon_tip = blade * sstep(0.68, 0.78, d);
    let hub = sstep(0.16, 0.10, d);
    let hub_glow = sstep(0.09, 0.03, d);

    let alpha = (blade * 0.88)
        .max((disc + streak).max(tip_ring))
        .max(hub)
        .clamp(0.0, 0.95)
        * inst.color_primary[3];
    if alpha <= 0.01 {
        return None;
    }
    let prim = [
        inst.color_primary[0],
        inst.color_primary[1],
        inst.color_primary[2],
    ];
    let acc = [
        inst.color_accent[0],
        inst.color_accent[1],
        inst.color_accent[2],
    ];
    let mut col = mix3(
        prim,
        [0.34, 0.42, 0.52],
        (hub * 0.65 + blade * 0.22).min(1.0),
    );
    col = mix3(
        col,
        acc,
        (neon_tip + tip_ring * 0.85 + hub_glow * 0.9).clamp(0.0, 1.0),
    );
    col = mix3(
        col,
        [1.0, 1.0, 1.0],
        (neon_tip * 0.35 + hub_glow * 0.5).clamp(0.0, 1.0),
    );
    Some([
        col[0].clamp(0.0, 1.0),
        col[1].clamp(0.0, 1.0),
        col[2].clamp(0.0, 1.0),
        alpha,
    ])
}

fn shade_wreck_cpu(
    p: [f32; 2],
    inst: &GpuInstance,
    tile_idx: u8,
    atlas: &TileSampler<'_>,
) -> Option<[f32; 4]> {
    let texel = atlas.sample(tile_idx, p);
    if texel[3] <= 0.02 {
        return None;
    }
    let crack = sstep(
        0.08,
        0.0,
        ((p[0] * 7.0 + p[1] * 5.0).sin() * 0.18 + p[1] - 0.1).abs(),
    );
    let pulse = 0.65 + 0.35 * (inst.params[1] * 4.5 + p[0] * 6.0).sin();
    let ember = crack.max((texel[1] + texel[2]) * 0.35) * inst.params[0] * pulse;
    let charred = scale3(
        [
            inst.color_primary[0],
            inst.color_primary[1],
            inst.color_primary[2],
        ],
        0.55 + texel[0] * 0.65,
    );
    let col = mix3(
        charred,
        [
            inst.color_accent[0],
            inst.color_accent[1],
            inst.color_accent[2],
        ],
        ember.clamp(0.0, 1.0),
    );
    Some([col[0], col[1], col[2], texel[3] * inst.color_primary[3]])
}

fn shade_turret_cpu(
    p: [f32; 2],
    inst: &GpuInstance,
    tile_idx: u8,
    atlas: &TileSampler<'_>,
    time_secs: f32,
) -> Option<[f32; 4]> {
    let sig = unpack_rgb_f32(inst.params[0]);
    let tip_x = inst.params[1].clamp(0.35, 0.94);
    let recoil = inst.params[2] * 0.14;
    let muzzle = inst.params[3];

    let sp = [p[0] + recoil * sstep(0., 0.34, p[0]), p[1]];
    let texel = if sp[0].abs() <= 1.0 && sp[1].abs() <= 1.0 {
        atlas.sample(tile_idx, sp)
    } else {
        [0.0; 4]
    };

    let flash = if muzzle > 0.01 {
        let mpx = p[0] - (tip_x - recoil + 0.04);
        let mpy = p[1];
        let md = mpx.hypot(mpy);
        let core_f = (-md * 9.5).exp() * muzzle;
        let spike = (-mpy.abs() * 18.0 - (-mpx).max(0.0) * 14.0 - mpx.abs() * 4.5).exp() * muzzle;
        (core_f + spike * 0.85).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let alpha = (texel[3] * inst.color_primary[3]).max(flash * inst.color_accent[3]);
    if alpha <= 0.01 {
        return None;
    }

    let prim = scale3(
        [
            inst.color_primary[0],
            inst.color_primary[1],
            inst.color_primary[2],
        ],
        0.78,
    );
    let acc = [
        inst.color_accent[0],
        inst.color_accent[1],
        inst.color_accent[2],
    ];
    let pulse = 0.92 + 0.08 * (time_secs * 5.0 + f32::from(tile_idx)).sin();
    let mut col = shade_cyber_metallic_cpu(prim, acc, sig, texel, pulse, 1.22);
    col = add3(
        col,
        scale3(
            [1., 0.37, 0.08],
            texel[2]
                * sstep(0.06, 0.42, p[0])
                * (inst.params[2] * 1.6 + muzzle * 0.6).clamp(0., 1.),
        ),
    );
    col = mix3(col, mix3(acc, [1.0, 1.0, 1.0], 0.72), flash);
    Some([
        col[0].clamp(0.0, 1.0),
        col[1].clamp(0.0, 1.0),
        col[2].clamp(0.0, 1.0),
        alpha,
    ])
}

fn hash11_cpu(n: f32) -> f32 {
    ((n * 127.1 + 311.7).sin() * 43_758.547).rem_euclid(1.0)
}

#[allow(clippy::too_many_lines)]
fn shade_shadow_glow_cpu(
    p: [f32; 2],
    inst: &GpuInstance,
    sub: u8,
    atlas: &TileSampler<'_>,
) -> Option<[f32; 4]> {
    let d = p[0].hypot(p[1]);
    let prim = [
        inst.color_primary[0],
        inst.color_primary[1],
        inst.color_primary[2],
    ];
    let acc = [
        inst.color_accent[0],
        inst.color_accent[1],
        inst.color_accent[2],
    ];
    let (col, a) = match sub {
        SUB_DROP_SHADOW => {
            if inst.params[1] >= 0.0 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let tile_idx = inst.params[1].clamp(0.0, 255.0).round() as u8;
                let soft = inst.params[2].clamp(0.018, 0.11);
                let is_air = inst.params[3] > 0.5;
                let a0 = atlas.sample(tile_idx, p)[3];
                let a1 = atlas.sample(tile_idx, [p[0] + soft, p[1] + soft])[3];
                let a2 = atlas.sample(tile_idx, [p[0] - soft, p[1] + soft])[3];
                let a3 = atlas.sample(tile_idx, [p[0] + soft, p[1] - soft])[3];
                let a4 = atlas.sample(tile_idx, [p[0] - soft, p[1] - soft])[3];
                let sil = a0 * 0.36 + (a1 + a2 + a3 + a4) * 0.16;
                let edge_fade = sstep(1.0, 0.86, p[0].abs().max(p[1].abs()));
                let contact = if is_air {
                    0.0
                } else {
                    sstep(0.92, 0.24, d) * 0.32
                };
                let sil_scaled = sil * if is_air { 1.0 } else { 0.92 };
                let a = sil_scaled.max(contact).clamp(0.0, 1.0) * edge_fade * inst.color_primary[3];
                (prim, a)
            } else {
                (prim, sstep(1.0, 0.22, d) * inst.color_primary[3])
            }
        }
        SUB_HOVER_RING => {
            let pulse = 0.5 + 0.5 * (inst.params[0] * 5.0 - d * 8.0).sin();
            let ring = sstep(0.18, 0.02, (d - 0.68).abs()) * (0.65 + 0.35 * pulse);
            let glow = (-d * 2.8).exp() * 0.45;
            (
                mix3(prim, acc, ring * 0.45),
                (ring + glow).clamp(0.0, 1.0) * inst.color_primary[3],
            )
        }
        SUB_SCORCH_DECAL => {
            let a = sstep(1.0, 0.18, d) * inst.color_primary[3];
            let ember = sstep(0.55, 0.15, d) * inst.params[0] * 0.32;
            (mix3(prim, acc, ember), a)
        }
        SUB_TRAIL_PLUME => {
            let along = f32::midpoint(p[0], 1.0).clamp(0.0, 1.0);
            let is_ab = inst.params[1] > 0.5;
            let width_profile = if is_ab {
                0.22 + 0.72 * along
            } else {
                0.22 + 0.63 * along
            };
            let cross = p[1].abs() / width_profile.max(0.05);
            let mut plume = sstep(1.0, 0.0, cross) * along.powf(if is_ab { 1.05 } else { 1.4 });
            let mut core = sstep(0.48, 0.0, cross) * along.powf(if is_ab { 1.8 } else { 3.0 });
            if is_ab {
                let shock_d = ((along * 18.0 - inst.params[0] * 24.0).sin().max(0.0)).powi(4)
                    * sstep(0.55, 0.0, cross);
                core = (core + shock_d * 0.72 * along).clamp(0.0, 1.0);
                plume = (plume + shock_d * 0.35).clamp(0.0, 1.0);
            }
            (mix3(prim, acc, core), plume * inst.color_primary[3])
        }
        SUB_WATER_WAKE => {
            let t = ((1.0 - p[0]) * 0.5).clamp(0.0, 1.0);
            let arm_y = 0.14 + t * 0.76;
            let d_arm = (p[1].abs() - arm_y).abs();
            let ripple = 0.65 + 0.35 * (t * 22.0 - inst.params[0] * 8.5 + p[1].abs() * 7.0).sin();
            let v_foam = sstep(0.22, 0.02, d_arm) * (1.0 - t * 0.85) * ripple;
            let inner_wash = sstep(arm_y, 0.0, p[1].abs())
                * (0.28 + 0.25 * (t * 28.0 - inst.params[0] * 10.0).sin())
                * (1.0 - t);
            let bow_fade = sstep(0.0, 0.10, t);
            let alpha = ((v_foam * 0.92 + inner_wash * 0.52) * bow_fade).clamp(0.0, 0.92)
                * inst.color_primary[3];
            (mix3(acc, prim, (v_foam * 0.85).clamp(0.0, 1.0)), alpha)
        }
        SUB_DIVE_RIPPLE => {
            if d > 1.0 {
                return None;
            }
            let time = inst.params[0];
            let seed = inst.params[1];
            let p1 = (time * 0.62 + seed).rem_euclid(1.0);
            let p2 = (time * 0.62 + seed + 0.5).rem_euclid(1.0);
            let r1 = 0.20 + 0.75 * p1;
            let r2 = 0.20 + 0.75 * p2;
            let ring1 = sstep(0.075, 0.015, (d - r1).abs()) * (1.0 - p1);
            let ring2 = sstep(0.075, 0.015, (d - r2).abs()) * (1.0 - p2);
            let inner_tint = sstep(0.60, 0.12, d) * 0.18;
            let alpha =
                ((ring1 + ring2) * 0.95 + inner_tint).clamp(0.0, 0.92) * inst.color_primary[3];
            (mix3(prim, acc, (ring1 + ring2).clamp(0.0, 1.0)), alpha)
        }
        SUB_WALKER_LEGS => {
            let phase = inst.params[0];
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let leg_pairs = inst.params[1].clamp(1.0, 3.0).round() as usize;
            let amp = inst.params[2];
            let mut leg_mask = 0.0_f32;
            let mut foot_glow = 0.0_f32;
            let mut metal_shade = 0.0_f32;
            for i in 0..leg_pairs {
                #[allow(clippy::cast_precision_loss)]
                let fi = i as f32;
                let anchor_x = if leg_pairs == 1 {
                    0.0
                } else {
                    (fi - 1.0) * 0.42
                };
                let pair_off = fi * 2.094_395_1;
                for s in 0..2 {
                    let side = if s == 1 { 1.0_f32 } else { -1.0_f32 };
                    let leg_ph = phase + pair_off + if s == 1 { std::f32::consts::PI } else { 0.0 };
                    let stride_x = leg_ph.sin() * 0.34 * amp;
                    let stride_y = side * (0.76 + 0.10 * leg_ph.cos() * amp);
                    let hip = [anchor_x * 0.65, side * 0.22];
                    let lift = (-leg_ph.cos()).max(0.) * amp;
                    let knee = [
                        anchor_x + stride_x * 0.55 - 0.085 * lift,
                        side * (0.54 - 0.1 * lift),
                    ];
                    let foot = [anchor_x + stride_x, stride_y];
                    let d1 = sd_segment(p, hip, knee) - 0.068;
                    let d2 = sd_segment(p, knee, foot) - 0.056;
                    let joint = (p[0] - knee[0]).hypot(p[1] - knee[1]) - 0.084;
                    let boot = sd_box([p[0] - foot[0], p[1] - foot[1]], [0.102, 0.058]);
                    let d_leg = d1.min(d2).min(joint).min(boot);
                    leg_mask = leg_mask.max(sstep(0.03, -0.015, d_leg));
                    metal_shade = metal_shade.max(sstep(0.015, -0.045, d_leg));
                    let d_foot = (p[0] - foot[0]).hypot(p[1] - foot[1]);
                    let planted = 0.55 + 0.45 * leg_ph.cos().max(0.0);
                    let pad = sstep(0.08, 0.02, d_foot) * planted;
                    let ring = sstep(0.04, 0.008, (d_foot - 0.15).abs()) * planted * 0.45 * amp;
                    foot_glow = foot_glow.max(pad.max(ring));
                }
            }
            let alpha = (leg_mask * inst.color_primary[3])
                .max(foot_glow * inst.color_accent[3])
                .clamp(0.0, 1.0);
            let mut c = mix3(scale3(prim, 0.55), scale3(prim, 1.45), metal_shade);
            c = mix3(c, acc, (foot_glow * 0.92).clamp(0.0, 1.0));
            c = mix3(c, [1.0, 1.0, 1.0], (foot_glow * 0.38).clamp(0.0, 1.0));
            (c, alpha)
        }
        SUB_DEPLOY_RING => {
            if d > 1.0 {
                return None;
            }
            let time = inst.params[0];
            let ap = [p[0].abs(), p[1].abs()];
            let leg = sstep(
                0.03,
                -0.01,
                sd_segment(ap, [0.36, 0.36], [0.84, 0.84]) - 0.065,
            );
            let pad = sstep(0.13, 0.04, (ap[0] - 0.84).hypot(ap[1] - 0.84));
            let ang = p[1].atan2(p[0]);
            let dashes =
                if (ang / std::f32::consts::TAU * 12.0 + time * 0.25).rem_euclid(1.0) > 0.28 {
                    1.0
                } else {
                    0.0
                };
            let ring = sstep(0.055, 0.012, (d - 0.90).abs()) * (0.45 + 0.55 * dashes);
            let alpha =
                (leg * 0.90).max(pad).max(ring * 0.85).clamp(0.0, 0.95) * inst.color_primary[3];
            let mut c = mix3([0.18, 0.22, 0.28], prim, (ring + pad * 0.4).clamp(0.0, 1.0));
            c = mix3(c, acc, (pad * 0.9).clamp(0.0, 1.0));
            (c, alpha)
        }
        SUB_WRECK_SMOKE => {
            let time = inst.params[1];
            let seed = inst.params[2];
            let mut smoke = 0.0_f32;
            let mut embers = 0.0_f32;
            for i in 0..3 {
                #[allow(clippy::cast_precision_loss)]
                let fi = i as f32;
                let cyc = (time * 0.34 + seed + fi * 0.333).rem_euclid(1.0);
                let cx = (cyc * 5.2 + fi * 2.1).sin() * 0.22;
                let cy = 0.42 - cyc * 1.12;
                let r = 0.26 + 0.32 * cyc;
                smoke = smoke
                    .max(sstep(r, r * 0.25, (p[0] - cx).hypot(p[1] - cy)) * (1.0 - cyc) * 0.72);
                let ex = cx + (time * 4.0 + fi * 3.7).cos() * 0.14;
                let ey = cy + 0.18;
                embers = embers.max((-(p[0] - ex).hypot(p[1] - ey) * 14.0).exp() * (1.0 - cyc));
            }
            let alpha =
                (smoke * inst.color_primary[3] + embers * inst.color_accent[3]).clamp(0.0, 0.90);
            (mix3(prim, acc, (embers * 1.4).clamp(0.0, 1.0)), alpha)
        }
        SUB_STRUCTURE_PULSE => {
            if d > 1.0 {
                return None;
            }
            let time = inst.params[0];
            let charge = inst.params[1];
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let mode = inst.params[2].clamp(0.0, 2.0).round() as u8;
            let ang = p[1].atan2(p[0]);
            match mode {
                0 => {
                    let p1 = (time * 0.75).rem_euclid(1.0);
                    let ring = sstep(0.08, 0.015, (d - (0.25 + 0.67 * p1)).abs()) * (1.0 - p1);
                    let core = (-d * 4.2).exp() * (0.65 + 0.35 * (time * 4.5).sin());
                    let a = ((ring * 0.85 + core * 0.75) * charge).clamp(0.0, 0.92)
                        * inst.color_primary[3];
                    (mix3(prim, acc, core.clamp(0.0, 1.0)), a)
                }
                1 => {
                    let segs = if (ang / std::f32::consts::TAU * 8.0 + time * 0.55).rem_euclid(1.0)
                        > 0.32
                    {
                        1.0
                    } else {
                        0.0
                    };
                    let ring = sstep(0.085, 0.015, (d - 0.82).abs()) * (0.45 + 0.55 * segs);
                    let glow = (-d * 3.8).exp() * 0.45;
                    let a = ((ring + glow) * charge).clamp(0.0, 0.90) * inst.color_primary[3];
                    (mix3(prim, acc, (ring * 0.65).clamp(0.0, 1.0)), a)
                }
                _ => {
                    let pulse = 0.68 + 0.32 * (time * 6.5).sin();
                    let ticks = if (ang / std::f32::consts::TAU * 6.0 - time * 0.45).rem_euclid(1.0)
                        > 0.42
                    {
                        1.0
                    } else {
                        0.0
                    };
                    let ring = sstep(0.07, 0.015, (d - 0.86).abs()) * (0.55 + 0.45 * ticks);
                    let core = (-d * 3.6).exp() * pulse * (0.65 + 0.45 * charge);
                    let a = (ring * 0.90 + core * 0.95).clamp(0.0, 0.96) * inst.color_primary[3];
                    (mix3(prim, acc, (core * 0.85).clamp(0.0, 1.0)), a)
                }
            }
        }
        SUB_FOUNDATION_PAD => {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let mode = inst.params[0].clamp(0.0, 3.0).round() as u8;
            let sh_p = [p[0] - 0.10, p[1] - 0.12];
            let (pad_d, sh_d) = match mode {
                1 => (sd_hex(p, 0.74), sd_hex(sh_p, 0.75)),
                2 => (sd_oct(p, 0.98).max(0.36 - d), sd_oct(sh_p, 1.00)),
                3 => (sd_oct(p, 1.04), sd_oct(sh_p, 1.05)),
                _ => (
                    sd_rounded_box(p, [0.83, 0.83], 0.10),
                    sd_rounded_box(sh_p, [0.84, 0.84], 0.11),
                ),
            };
            let shadow_m = sstep(0.14, -0.04, sh_d) * 0.50;
            let pad_m = sstep(0.035, -0.025, pad_d);
            let outer_ao = sstep(0.10, 0.0, pad_d) * 0.24;
            let total_a =
                (pad_m * 0.94).max(shadow_m).max(outer_ao).clamp(0.0, 0.96) * inst.color_primary[3];
            let nw_lit = ((-p[0] - p[1]) * 0.55 + 0.52).clamp(0.0, 1.0);
            let rim = sstep(-0.11, -0.01, pad_d) * pad_m;
            let seam = sstep(0.022, 0.004, p[0].abs()).max(sstep(0.022, 0.004, p[1].abs())) * 0.14;
            let bolt_d = (p[0].abs() - 0.64).hypot(p[1].abs() - 0.64);
            let bolt = sstep(0.075, 0.028, bolt_d) * pad_m;
            let tex_grain =
                (hash11_cpu((p[0] * 18.0).floor() * 19.3 + (p[1] * 18.0).floor() * 37.1) - 0.5)
                    * 0.06;
            let mut pad_col = add3(
                scale3(prim, 0.84 + nw_lit * 0.28 + tex_grain),
                [-seam, -seam, -seam],
            );
            let rim_col = mix3(scale3(prim, 0.46), scale3(prim, 1.42), nw_lit);
            pad_col = mix3(pad_col, rim_col, rim * 0.72);
            pad_col = mix3(pad_col, [0.16, 0.18, 0.21], bolt * 0.75);
            let corner_pip =
                sstep(0.055, 0.018, (p[0].abs() - 0.73).hypot(p[1].abs() - 0.73)) * pad_m;
            pad_col = mix3(pad_col, acc, corner_pip * 0.55);
            let out_col = mix3([0.02, 0.03, 0.05], pad_col, pad_m);
            (out_col, total_a)
        }
        SUB_DUST_PUFF => {
            let time = inst.params[0];
            let seed = inst.params[1];
            let mut dust = 0.0_f32;
            for i in 0..4_u32 {
                #[allow(clippy::cast_precision_loss)]
                let fi = i as f32;
                let side = if (i & 1) == 1 { 1.0_f32 } else { -1.0_f32 };
                let cyc = (time * 1.25 + seed + fi * 0.25).rem_euclid(1.0);
                let cx = 0.68 - 1.46 * cyc;
                let cy = side * (0.36 + cyc * 0.20) + (cyc * 6.0 + fi * 2.3).sin() * 0.08;
                let pr = 0.18 + 0.26 * cyc;
                let pd = ((p[0] - cx) * 1.15).hypot(p[1] - cy);
                let puff = sstep(pr, pr * 0.22, pd) * (cyc * std::f32::consts::PI).sin();
                dust = dust.max(puff);
            }
            let a = dust * inst.color_primary[3];
            (mix3(prim, acc, (dust * 0.65).clamp(0.0, 1.0)), a)
        }
        _ => return None,
    };
    if a <= 0.002 {
        return None;
    }
    Some([
        col[0].clamp(0.0, 1.0),
        col[1].clamp(0.0, 1.0),
        col[2].clamp(0.0, 1.0),
        a,
    ])
}

#[allow(clippy::too_many_lines)]
fn shade_ordnance_cpu(
    p: [f32; 2],
    inst: &GpuInstance,
    style: u8,
    fx_intensity: f32,
) -> Option<[f32; 4]> {
    let intensity = inst.params[0];
    let is_ld = inst.params[1];
    let time = inst.params[2];
    let param3 = inst.params[3];

    let mut custom_col = [
        inst.color_primary[0],
        inst.color_primary[1],
        inst.color_primary[2],
    ];
    let acc = [
        inst.color_accent[0],
        inst.color_accent[1],
        inst.color_accent[2],
    ];

    let (core, glow) = match style {
        1 => {
            let ef = sstep(1.0, 0.84, p[0].abs());
            let rings = (((p[0] - time * 1.4) * 28.0).sin().max(0.0)).powi(6)
                * (-p[1].abs() * 2.2).exp()
                * ef;
            (
                (-p[1].abs() * 9.5).exp() * ef,
                (-p[1].abs() * 3.0).exp() * ef + rings * 0.55 * fx_intensity,
            )
        }
        2 => {
            let head = ((p[0] - 0.35) * 1.5).hypot(p[1] * 1.55);
            let tail = sstep(1.0, 0.0, p[1].abs() * 1.9)
                * sstep(-1.0, 0.45, p[0])
                * sstep(0.85, 0.3, p[0]);
            (
                (-head * 4.5).exp() + tail * 0.35,
                (-head * 1.9).exp() + tail * 0.68,
            )
        }
        3 => {
            let ef = sstep(1.0, 0.90, p[0].abs());
            let pulse = 0.88 + 0.12 * (p[0] * 24.0 - time * 26.0).sin();
            let tip = ((p[0] - 0.89) * 3.6).hypot(p[1] * 1.35);
            let emitter = ((p[0] + 0.89) * 4.0).hypot(p[1] * 1.6);
            let flare_mul = if is_ld > 0.5 { 1.35 } else { 0.92 };
            let flare = (-tip * 4.4).exp() * flare_mul;
            (
                ((-p[1].abs() * 11.5).exp() * ef * pulse)
                    .max(flare * 1.15)
                    .max((-emitter * 5.2).exp() * 0.72),
                ((-p[1].abs() * 3.1).exp() * ef)
                    .max(flare * 1.1)
                    .max((-emitter * 2.8).exp() * 0.65),
            )
        }
        4 => {
            // Jagged piecewise-linear animated Tesla / Lightning arc + forked violet branch!
            let u_x = f32::midpoint(p[0], 1.0).clamp(0.0, 1.0);
            let scaled = (u_x * 10.0).min(9.999);
            let seg_i = scaled.floor();
            let seg_f = scaled - seg_i;
            let step_t = (time * 16.0).floor() + (param3 * 7.0).floor();
            let v0 = if (0.5..=9.5).contains(&seg_i) {
                (hash11_cpu(seg_i + step_t * 13.7) * 2.0 - 1.0) * 0.56
            } else {
                0.0
            };
            let v1 = if (0.5..=9.5).contains(&(seg_i + 1.0)) {
                (hash11_cpu(seg_i + 1.0 + step_t * 13.7) * 2.0 - 1.0) * 0.56
            } else {
                0.0
            };
            let bolt_y = v0 + (v1 - v0) * seg_f;

            let f0 = if (0.5..=9.5).contains(&seg_i) {
                (hash11_cpu(seg_i + step_t * 29.3 + 41.0) * 2.0 - 1.0) * 0.74
            } else {
                0.0
            };
            let f1 = if (0.5..=9.5).contains(&(seg_i + 1.0)) {
                (hash11_cpu(seg_i + 1.0 + step_t * 29.3 + 41.0) * 2.0 - 1.0) * 0.74
            } else {
                0.0
            };
            let fork_y = f0 + (f1 - f0) * seg_f;

            let dy1 = (p[1] - bolt_y).abs();
            let dy2 = (p[1] - fork_y).abs();
            let ef = sstep(1.0, 0.90, p[0].abs());
            let end_spark = (-(((p[0].abs() - 0.92) * 3.8).hypot(p[1] * 2.0)) * 4.5).exp();
            let fork_dom = ((-dy2 * 5.0).exp() - (-dy1 * 5.0).exp()).clamp(0.0, 1.0);
            custom_col = mix3(custom_col, [0.68, 0.34, 1.0], fork_dom * 0.75);
            (
                ((-dy1 * 17.0).exp().max((-dy2 * 15.0).exp() * 0.45)) * ef + end_spark * 0.85,
                ((-dy1 * 4.5).exp().max((-dy2 * 4.2).exp() * 0.62)) * ef + end_spark * 0.9,
            )
        }
        5 => {
            let head = ((p[0] - 0.72) * 3.0).hypot(p[1] * 2.5);
            let tail_flame =
                (-p[1].abs() * 5.2).exp() * sstep(0.18, 0.68, p[0]) * sstep(0.84, 0.64, p[0]);
            let mut smoke_puffs = 0.0_f32;
            for i in 0..5 {
                #[allow(clippy::cast_precision_loss)]
                let fi = i as f32;
                let px = 0.44 - fi * 0.30;
                let py = (fi * 2.3 - time * 10.0).sin() * 0.14 * (0.4 + fi * 0.16);
                let pr = 0.16 + fi * 0.065;
                let pd = ((p[0] - px) * 1.4).hypot(p[1] - py);
                smoke_puffs = smoke_puffs.max(sstep(pr * 1.6, pr * 0.25, pd) * (1.0 - fi * 0.15));
            }
            custom_col = mix3(
                [0.90, 0.92, 0.96],
                custom_col,
                (tail_flame * 1.2 + (-head * 3.0).exp()).clamp(0.0, 1.0),
            );
            (
                (-head * 5.2).exp() + tail_flame * 0.95,
                (-head * 2.4).exp() + tail_flame * 0.85 + smoke_puffs * 0.78,
            )
        }
        6 => {
            let head = ((p[0] - 0.46) * 2.0).hypot(p[1] * 1.7);
            let tail =
                (-p[1].abs() * 3.4).exp() * sstep(-1.0, 0.52, p[0]) * sstep(0.85, 0.40, p[0]);
            (
                (-head * 4.8).exp() + tail * 0.48,
                (-head * 2.0).exp() + tail * 0.85,
            )
        }
        7 => {
            let d = ((p[0] - 0.25) * 1.4).hypot(p[1] * 1.7);
            let pulse = 0.78 + 0.22 * (time * 12.0).sin();
            let tail =
                (-p[1].abs() * 4.0).exp() * sstep(-1.0, 0.30, p[0]) * sstep(0.55, 0.22, p[0]);
            let ring = sstep(0.08, 0.015, ((p[0] - 0.25).hypot(p[1]) - 0.62).abs()) * pulse;
            (
                (-d * 4.5).exp() + tail * 0.65,
                (-d * 1.7).exp() * pulse + tail * 0.9 + ring * 0.65,
            )
        }
        SUB_TORPEDO_TRAIL => {
            let aspect = param3.max(1.0);
            let nose = ((p[0] - 0.76) * aspect * 0.75).hypot(p[1] * 2.4);
            let mut bubbles = 0.0_f32;
            for i in 0..6 {
                #[allow(clippy::cast_precision_loss)]
                let fi = i as f32;
                let bx = 0.48 - fi * 0.25;
                let by = (fi * 2.7 + time * 8.0).sin() * 0.24;
                let br = 0.14 + fi * 0.06;
                let bd = ((p[0] - bx) * aspect).hypot(p[1] - by);
                let ring = sstep(0.09, 0.02, (bd - br).abs()) * (1.0 - fi * 0.11);
                let fill = sstep(br, 0.0, bd) * 0.24 * (1.0 - fi * 0.12);
                bubbles = bubbles.max(ring + fill);
            }
            custom_col = [0.34, 0.94, 1.0];
            (
                (-nose * 4.8).exp() + bubbles * 0.55,
                (-nose * 2.2).exp() + bubbles * 0.95,
            )
        }
        SUB_FLAME_STREAM => {
            let u_x = f32::midpoint(p[0], 1.0).clamp(0.0, 1.0);
            let cone_w = 0.14 + 0.82 * u_x.powf(0.72);
            let in_cone = sstep(cone_w * 1.15, cone_w * 0.22, p[1].abs());
            let jet_core = (-p[1].abs() / (cone_w * 0.44).max(0.06)).exp()
                * sstep(0.90, 0.04, u_x)
                * sstep(0.0, 0.06, u_x);
            let mut puffs = 0.0_f32;
            let mut embers = 0.0_f32;
            for i in 0..7 {
                #[allow(clippy::cast_precision_loss)]
                let fi = i as f32;
                let cyc = (fi / 7.0 + time * 2.4 + param3 * 0.13).rem_euclid(1.0);
                let px = -0.88 + 1.78 * cyc;
                let py = (cyc * 9.5 + fi * 2.1 + param3).sin() * (0.04 + 0.34 * cyc);
                let pr = 0.18 + 0.32 * cyc;
                let pd = ((p[0] - px) * 1.32).hypot(p[1] - py);
                let puff = sstep(pr, pr * 0.18, pd) * (cyc * std::f32::consts::PI).sin();
                puffs = puffs.max(puff);
                let ex = px + 0.12;
                let ey = py + (cyc * 14.0 + fi * 3.1).cos() * 0.22 * cyc;
                let ed = ((p[0] - ex) * 2.2).hypot(p[1] - ey);
                embers = embers.max((-ed * 11.0).exp() * (1.0 - cyc * 0.6));
            }
            let body = puffs.max(in_cone * 0.56 * sstep(1.0, 0.76, u_x) * sstep(0.0, 0.06, u_x));
            custom_col = mix3([1.0, 0.58, 0.09], [1.0, 0.20, 0.02], u_x * 0.85);
            (
                (jet_core * 1.18 + puffs * (1.0 - u_x * 0.55) * 0.68 + embers * 0.85)
                    .clamp(0.0, 1.25),
                (body * 1.12 + embers * 0.55).clamp(0.0, 1.25),
            )
        }
        SUB_WORK_BEAM => {
            let ef = sstep(1., 0.88, p[0].abs());
            let packet = sstep(
                0.22,
                0.07,
                ((p[0] * 2.7 - is_ld * time * 2.3).rem_euclid(1.) - 0.5).abs(),
            );
            let rail = if param3 > 0.5 {
                (p[0] * 8.5 - time * 6.).sin().abs() * 0.21
            } else {
                0.20 * (1. - p[0].abs())
            };
            let filament = sstep(0.105, 0.012, (p[1].abs() - rail).abs());
            let center = sstep(0.23, 0.06, p[1].abs());
            let (beam_core, beam_glow) = if param3 > 1.5 {
                let fragments = sstep(0.11, 0.03, (p[1].abs() - rail - 0.08).abs());
                (
                    (fragments + center) * packet * ef,
                    (0.24 * center + filament * 0.24 + fragments * packet) * ef,
                )
            } else {
                (
                    (filament * 0.64 + center * packet) * ef,
                    (0.48 * (-p[1].abs() * 3.3).exp() + filament * 0.36 + packet * center * 0.44)
                        * ef,
                )
            };
            let sp = [(p[0] - 0.88) * 3.6, p[1] * 1.45];
            let sd = sp[0].hypot(sp[1]);
            let sa = sp[1].atan2(sp[0]) + time * 5.5;
            let flicker = 0.72 + 0.28 * (time * 34.0 + p[0] * 12.0).sin();
            let rays = (sa * 3.0).cos().abs().powi(8) * (-sd * 2.6).exp() * flicker;
            let weld_dot = (-sd * 5.5).exp() * (0.85 + 0.25 * flicker);
            (
                beam_core.max(weld_dot * 1.25 + rays * 0.75),
                beam_glow.max(weld_dot * 1.05 + rays * 1.05),
            )
        }
        SUB_MUZZLE_FLASH => {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let m_style = is_ld.clamp(0.0, 7.0).round() as u8;
            let q = [p[0] + 0.42, p[1]];
            let dist = q[0].hypot(q[1]);
            let ang = q[1].atan2(q[0]);
            match m_style {
                1 => {
                    let lance = (-q[1].abs() * 9.0).exp()
                        * sstep(-0.15, 0.10, q[0])
                        * sstep(1.35, 0.05, q[0]);
                    let ring =
                        (-((((q[0] - 0.25) * 2.4).hypot(q[1] * 1.15) - 0.55) * 9.0).powi(2)).exp();
                    (
                        (-dist * 5.5).exp() + lance * 0.95,
                        (-dist * 2.4).exp() + lance * 0.85 + ring * 0.95,
                    )
                }
                2 => {
                    let flick = 0.65 + 0.35 * (time * 48.0 + param3 * 5.0).sin();
                    let rays = ((ang * 3.0 + (time * 22.0).sin() * 0.4).cos().max(0.0)).powi(6)
                        * (-dist * 2.6).exp()
                        * flick;
                    (
                        (-dist * 6.0).exp() * flick + rays * 0.75,
                        (-dist * 2.8).exp() + rays,
                    )
                }
                3 => {
                    let cone = (-q[1].abs() * 3.6).exp()
                        * sstep(-0.12, 0.15, q[0])
                        * sstep(1.42, 0.10, q[0]);
                    let star = (ang * 4.0).cos().abs().powi(6) * (-dist * 2.2).exp();
                    let smoke_ring =
                        (-((((q[0] - 0.32) * 1.5).hypot(q[1] * 1.15) - 0.68) * 7.5).powi(2)).exp()
                            * 0.78;
                    (
                        (-dist * 4.2).exp() + cone * 0.85 + star * 0.65,
                        (-dist * 1.9).exp() + cone * 0.90 + star * 0.85 + smoke_ring,
                    )
                }
                5 => {
                    let cross_h = (-q[1].abs() * 16.0 - q[0].abs() * 3.2).exp();
                    let cross_v = (-q[0].abs() * 14.0 - q[1].abs() * 5.0).exp() * 0.72;
                    let lens_ring = (-((dist - 0.38) * 11.0).powi(2)).exp() * 0.82;
                    (
                        (-dist * 6.4).exp() + (cross_h + cross_v) * 0.85,
                        (-dist * 2.6).exp() + cross_h * 0.90 + lens_ring,
                    )
                }
                6 => {
                    let flame_w = 0.16 + 0.48 * ((q[0] + 0.15) * 0.8).clamp(0.0, 1.0);
                    let cone = (-q[1].abs() / flame_w * 2.2).exp()
                        * sstep(-0.15, 0.08, q[0])
                        * sstep(1.32, 0.08, q[0]);
                    let flick = 0.78 + 0.22 * (time * 32.0 + param3 * 4.0).sin();
                    (
                        ((-dist * 4.8).exp() + cone * 0.82) * flick,
                        ((-dist * 2.0).exp() + cone * 1.05) * flick,
                    )
                }
                7 => {
                    let spikes =
                        (ang * 5.0 + time * 14.0).cos().abs().powi(10) * (-dist * 2.2).exp();
                    (
                        (-dist * 5.2).exp() + spikes * 0.95,
                        (-dist * 2.4).exp() + spikes * 1.1,
                    )
                }
                _ => {
                    let cone = (-q[1].abs() * 5.2).exp()
                        * sstep(-0.10, 0.12, q[0])
                        * sstep(1.38, 0.08, q[0]);
                    let star = (ang * 2.0).cos().abs().powi(8) * (-dist * 3.0).exp();
                    (
                        (-dist * 5.2).exp() + cone * 0.92 + star * 0.55,
                        (-dist * 2.2).exp() + cone * 0.90 + star * 0.82,
                    )
                }
            }
        }
        SUB_INTERCEPT_RING => {
            let d = p[0].hypot(p[1]);
            let ang = p[1].atan2(p[0]) + time * 4.0 + is_ld;
            let ring = (-((d - 0.64) * 12.0).powi(2)).exp();
            let sparks = (ang * 3.0).cos().abs().powi(10) * (-d * 2.2).exp();
            let flash = (-d * 5.8).exp();
            (
                flash * 1.2 + sparks * 0.72 + ring * 0.55,
                flash + sparks * 0.95 + ring * 1.05,
            )
        }
        _ => {
            let head = ((p[0] - 0.45) * 2.2).hypot(p[1] * 2.4);
            let streak =
                (-p[1].abs() * 5.5).exp() * sstep(-1.0, 0.55, p[0]) * sstep(0.95, 0.45, p[0]);
            (
                (-head * 5.0).exp() + streak * 0.72,
                (-head * 2.2).exp() + streak * 0.88,
            )
        }
    };
    let alpha = ((glow * 0.88 + core) * intensity).clamp(0.0, 1.0);
    if alpha <= 0.005 {
        return None;
    }
    let col = add3(scale3(custom_col, glow), scale3(acc, core));
    Some([
        col[0].clamp(0.0, 1.0),
        col[1].clamp(0.0, 1.0),
        col[2].clamp(0.0, 1.0),
        alpha,
    ])
}

#[allow(clippy::too_many_lines)]
fn shade_shield_cpu(p: [f32; 2], inst: &GpuInstance, sub: u8) -> Option<[f32; 4]> {
    let d = p[0].hypot(p[1]);
    if d > 1.0 {
        return None;
    }
    let prim = [
        inst.color_primary[0],
        inst.color_primary[1],
        inst.color_primary[2],
    ];
    let acc = [
        inst.color_accent[0],
        inst.color_accent[1],
        inst.color_accent[2],
    ];
    let clamp01 = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let alpha_scale = clamp01(inst.color_primary[3]);
    let (col, raw_a) = match sub {
        SUB_HEX_SHIELD => {
            let strength = clamp01(inst.params[0]);
            let hit_flash = clamp01(inst.params[1]);
            let time = inst.params[2];
            let segment = ((p[1].atan2(p[0]) / std::f32::consts::TAU + 0.5) * 16.).rem_euclid(1.);
            let online = sstep(0.025, 0.12, segment) * sstep(0.98, 0.90, segment);
            let rim = sstep(0.84, 0.96, d) * sstep(1., 0.96, d) * (0.23 + 0.77 * online * strength);
            let fres = d.powi(3) * 0.18;
            let hex = hex_grid_line_cpu(p, 5.5) * (0.16 + 0.36 * d.powf(1.8));
            let wave = 0.85 + 0.15 * (time * 4.5 - d * 9.0).sin();
            let impact_d = (p[0] - 0.90).hypot(p[1]);
            let dir_align = (p[0] / d.max(0.001)).clamp(0.0, 1.0);
            let hit_arc = dir_align.powi(4) * sstep(0.68, 0.96, d) * hit_flash * 1.45;
            let hit_ripple = (-((impact_d - (0.18 + (1.0 - hit_flash) * 0.95)) * 11.0).powi(2))
                .exp()
                * hit_flash
                * 1.25;
            let hit_hex = hex_grid_line_cpu(p, 5.5) * (-impact_d * 2.4).exp() * hit_flash * 1.35;
            let energy = (rim * 1.15 + hex * 0.62 + fres) * (0.55 + 0.45 * strength) * wave
                + hit_arc
                + hit_ripple
                + hit_hex;
            (
                mix3(
                    prim,
                    acc,
                    (rim * 0.55 + (hit_arc + hit_ripple) * 0.72).clamp(0.0, 1.0),
                ),
                (energy * 0.72).clamp(0.0, 0.96),
            )
        }
        SUB_NUKE_SHOCKWAVE => {
            let prog = clamp01(inst.params[0]);
            let time = inst.params[1];
            let fade = 1.0 - prog * prog * 0.88;
            let ang = p[1].atan2(p[0]);
            let turb =
                0.85 + 0.15 * (ang * 7.0 + time * 4.0).sin() * (d * 14.0 - prog * 10.0).cos();
            let flash = (-d * (2.2 + prog * 5.2)).exp() * sstep(0.45, 0.0, prog) * 1.65;
            let fire_r = 0.14 + 0.54 * prog.powf(0.65);
            let fireball = sstep(fire_r * 1.18, fire_r * 0.20, d) * turb * sstep(0.95, 0.12, prog);
            let r1 = 0.14 + 0.82 * prog;
            let r2 = 0.08 + 0.70 * prog;
            let r3 = 0.03 + 0.51 * prog;
            let ring1 = (-((d - r1) * 14.0).powi(2)).exp() * 1.15;
            let ring2 = (-((d - r2) * 18.0).powi(2)).exp() * 0.88;
            let ring3 = (-((d - r3) * 11.0).powi(2)).exp() * 0.62;
            let plume = (-p[0].hypot(p[1] + 0.18 * prog) * 3.2).exp()
                * sstep(0.28, 0.65, prog)
                * (1.0 - prog * 0.65)
                * turb;
            let edge_fade = sstep(1.0, 0.84, d);
            let energy =
                (ring1 + ring2 + ring3 + fireball * 1.05 + flash + plume * 0.85) * fade * edge_fade;
            let mut c = mix3(prim, acc, (fireball * 0.82 + plume * 0.6).clamp(0.0, 1.0));
            c = mix3(c, [0.10, 0.92, 1.0], (ring2 * 0.55).clamp(0.0, 1.0));
            c = mix3(
                c,
                [1.0, 1.0, 1.0],
                (flash * 0.92 + ring1 * 0.25).clamp(0.0, 1.0),
            );
            (c, energy.clamp(0.0, 1.0))
        }
        SUB_ANTINUKE_INTERCEPT => {
            let prog = clamp01(inst.params[0]);
            let fade = 1.0 - prog * 0.92;
            let rays = (p[1].atan2(p[0]) * 4.0).cos().abs().powi(10) * (-d * 2.3).exp();
            let ring_cyan = (-((d - (0.18 + 0.74 * prog)) * 16.0).powi(2)).exp();
            let ring_violet = (-((d - (0.08 + 0.64 * prog)) * 13.0).powi(2)).exp() * 0.85;
            let core = (-d * 4.8).exp();
            let mut c = mix3(
                prim,
                [0.68, 0.30, 1.0],
                (ring_violet * 0.78).clamp(0.0, 1.0),
            );
            c = mix3(c, acc, (core + rays * 0.55).clamp(0.0, 1.0));
            let edge_fade = sstep(1.0, 0.85, d);
            (
                c,
                ((core * 1.4 + rays * 1.05 + ring_cyan + ring_violet) * fade * edge_fade)
                    .clamp(0.0, 1.0),
            )
        }
        SUB_FLAK_BURST => {
            let prog = clamp01(inst.params[0]);
            let fade = 1.0 - prog;
            let shrapnel = (p[1].atan2(p[0]) * 6.0).cos().abs().powi(12) * (-d * 2.8).exp();
            let ring = (-((d - (0.15 + 0.71 * prog)) * 14.0).powi(2)).exp();
            let core = (-d * 4.6).exp() * (1.0 - prog * 0.7);
            (
                mix3(prim, acc, (core + shrapnel * 0.5).clamp(0.0, 1.0)),
                ((ring + core + shrapnel * 0.9) * fade).clamp(0.0, 1.0),
            )
        }
        SUB_LASER_DEFLECT => {
            let prog = clamp01(inst.params[0]);
            let time = inst.params[1];
            let fade = 1.0 - prog * 0.92;
            let ang = p[1].atan2(p[0]) + time * 4.5;
            let ring = (-((d - (0.24 + 0.66 * prog)) * 15.0).powi(2)).exp();
            let sparks = (ang * 3.0).cos().abs().powi(10) * (-d * 2.2).exp();
            let core = (-d * 5.5).exp() * (1.0 - prog * 0.65);
            (
                mix3(prim, acc, (core + sparks * 0.5).clamp(0.0, 1.0)),
                ((ring * 1.15 + sparks * 0.95 + core * 1.3) * fade).clamp(0.0, 1.0),
            )
        }
        _ => {
            let prog = clamp01(inst.params[0]);
            let scale_tier = inst.params[3];
            let fade = 1.0 - prog * 0.92;
            let ang = p[1].atan2(p[0]);
            let flash = (-d * (3.5 + prog * 4.5)).exp() * sstep(0.45, 0.0, prog) * 1.35;
            let fire_r = 0.10 + 0.64 * prog;
            let fire_ring =
                (-((d - fire_r) * 9.5).powi(2)).exp() * (0.85 + 0.15 * (ang * 9.0).sin());
            let shock_r = 0.18 + 0.76 * prog;
            let shock = (-((d - shock_r) * 14.0).powi(2)).exp() * (0.82 + 0.18 * scale_tier);
            let sparks = (ang * (5.0 + scale_tier * 2.0)).cos().abs().powi(10)
                * (-d * 2.4).exp()
                * (0.45 + 0.20 * scale_tier)
                * (1.0 - prog * 0.5);
            let extra_ring = if scale_tier >= 2.5 {
                (-((d - (0.06 + 0.56 * prog)) * 14.0).powi(2)).exp() * 0.82
            } else {
                0.0
            };
            let smoke_halo = sstep(0.85, 0.25, d) * sstep(0.25, 0.65, prog) * (1.0 - prog) * 0.45;
            let edge_fade = sstep(1.0, 0.85, d);
            let streak = (ang * 7. + (ang * 5.).sin()).cos().abs().powi(22);
            let debris = streak * sstep(0.18, 0.02, (d - prog.sqrt() * 0.86).abs()) * (1. - prog);
            let energy = (flash + fire_ring + shock + sparks + extra_ring + smoke_halo + debris)
                * fade
                * edge_fade
                * 0.60;
            let mut c = mix3(
                prim,
                acc,
                (flash * 0.70 + fire_ring * 0.40 + sparks * 0.28).clamp(0.0, 1.0),
            );
            c = mix3(c, prim, (shock * 0.72).clamp(0.0, 0.85));
            c = mix3(c, [0.55, 0.38, 0.28], (smoke_halo * 0.65).clamp(0.0, 0.55));
            (c, energy.clamp(0.0, 1.0))
        }
    };
    let a = raw_a * alpha_scale;
    if a <= 0.005 {
        return None;
    }
    Some([
        col[0].clamp(0.0, 1.0),
        col[1].clamp(0.0, 1.0),
        col[2].clamp(0.0, 1.0),
        a,
    ])
}

#[allow(clippy::too_many_lines)]
fn shade_overlay_cpu(p: [f32; 2], inst: &GpuInstance, sub: u8) -> Option<[f32; 4]> {
    let prim = [
        inst.color_primary[0],
        inst.color_primary[1],
        inst.color_primary[2],
    ];
    let acc = [
        inst.color_accent[0],
        inst.color_accent[1],
        inst.color_accent[2],
    ];
    match sub {
        SUB_FLANK_GHOST_SEGMENT => {
            let world_along = inst.params[1] + f32::midpoint(p[0], 1.0) * inst.params[0].max(0.1);
            let phase = (world_along * 0.72 - inst.params[2] * 1.45).rem_euclid(1.0);
            let dash = sstep(0.06, 0.14, phase) * sstep(0.76, 0.66, phase);
            let chev_x = (phase - 0.42) * 3.0;
            let chev = sstep(0.18, 0.04, (p[1].abs() * 1.2 + chev_x).abs());
            let line = sstep(0.32, 0.06, p[1].abs());
            let halo = (-p[1].abs() * 2.8).exp() * 0.55;
            let end_cap = sstep(1.0, 0.92, p[0].abs());
            let a = (line * dash + halo * (0.35 + 0.65 * dash) + chev * 0.35 * dash)
                * end_cap
                * inst.params[3];
            if a <= 0.01 {
                return None;
            }
            let c = mix3(prim, acc, (line * 0.65 + chev * 0.4).clamp(0.0, 1.0));
            Some([c[0], c[1], c[2], a.clamp(0.0, 0.96)])
        }
        SUB_THREAT_RING => {
            let d = p[0].hypot(p[1]);
            if d > 1.0 {
                return None;
            }
            let severity = inst.params[0];
            let is_aa = inst.params[1] > 0.5;
            let time = inst.params[2];
            let ang = p[1].atan2(p[0]);
            let dash_count = if is_aa { 32.0 } else { 24.0 };
            let ring_dash =
                if (ang / std::f32::consts::TAU * dash_count + time * 0.12).rem_euclid(1.0) >= 0.32
                {
                    1.0
                } else {
                    0.0
                };
            let outer = sstep(0.05, 0.012, (d - 0.94).abs()) * (0.45 + 0.55 * ring_dash);
            let inner = sstep(0.032, 0.008, (d - 0.62).abs()) * 0.42;
            let cross = sstep(0.025, 0.005, p[0].abs().min(p[1].abs()))
                * sstep(0.96, 0.78, d)
                * if d >= 0.76 { 1.0 } else { 0.0 };
            let hatch = sstep(0.45, 0.55, ((p[0] + p[1]) * 26.0).sin()) * 0.08;
            let fill = (0.10 + hatch + d.powi(3) * 0.14) * severity;
            let a = (fill + outer * 0.92 + inner + cross * 0.65).clamp(0.0, 0.95);
            let c = mix3(prim, acc, (outer + cross).clamp(0.0, 1.0));
            Some([c[0], c[1], c[2], a])
        }
        SUB_SELECTION_BRACKET => {
            let is_selected = inst.params[0] > 0.5;
            let time = inst.params[1];
            if !is_selected {
                let d = p[0].hypot(p[1]);
                if d > 1.0 {
                    return None;
                }
                let ang = p[1].atan2(p[0]);
                let seg = sstep(
                    0.18,
                    0.32,
                    (ang / std::f32::consts::TAU * 8.0 + time * 0.22).rem_euclid(1.0),
                );
                let ring = sstep(0.068, 0.014, (d - 0.86).abs()) * (0.35 + 0.65 * seg);
                let glow = (-(d - 0.86).abs() * 12.0).exp() * 0.28;
                let a = (ring + glow).clamp(0.0, 0.92) * inst.color_primary[3];
                if a <= 0.01 {
                    return None;
                }
                let c = mix3(prim, acc, ring * 0.45);
                return Some([c[0], c[1], c[2], a]);
            }
            let ax = p[0].abs();
            let ay = p[1].abs();
            let breathe = 0.91 + 0.025 * (time * 4.2).sin();
            let outer_box = sd_box(p, [breathe, breathe]);
            let keep_corner = if (ax >= 0.48 && ay >= 0.76) || (ay >= 0.48 && ax >= 0.76) {
                1.0
            } else {
                0.0
            };
            let border = sstep(0.078, 0.014, outer_box.abs()) * keep_corner;
            let back = sstep(0.125, 0.055, outer_box.abs()) * keep_corner * 0.55;
            let a = border.max(back).clamp(0.0, 1.0) * inst.color_primary[3];
            if a <= 0.01 {
                return None;
            }
            let neon = mix3(prim, acc, 0.38);
            let c = mix3([0.02, 0.04, 0.08], neon, (border * 1.15).clamp(0.0, 1.0));
            Some([c[0], c[1], c[2], a])
        }
        crate::batch::SUB_SOCKET => {
            let [raw_glyph, progress, health, raw_flags] = inst.params;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let glyph = if raw_glyph.is_finite() {
                raw_glyph.clamp(0.0, 15.0).round() as u32
            } else {
                0
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let flags = if raw_flags.is_finite() {
                raw_flags.clamp(0.0, 15.0).round() as u32
            } else {
                0
            };
            let [x, y] = p.map(f32::abs);
            let r = x.hypot(y);
            if r > 1.0 {
                return None;
            }
            let selected = (flags & 1) != 0;
            let tier = (flags & 2) != 0;
            let mut ink = acc;
            let mark = if r > 0.82 {
                if selected {
                    ink = [1.0, 0.92, 0.46];
                } else if health < 0.99 && p[1] > 0.0 {
                    ink = [
                        1.0 - 0.8 * health,
                        0.16 + 0.79 * health,
                        0.05 + 0.55 * health,
                    ];
                } else if glyph == 0 {
                    ink = ink.map(|v| v * 0.35);
                }
                true
            } else if glyph == 0 {
                return None;
            } else if progress < 0.99 {
                ink = [1.0, 0.65, 0.15];
                p[1] > 0.8 - 1.6 * progress || ((p[0] + p[1]) * 2.5).rem_euclid(1.0) < 0.23
            } else if tier && x < 0.35 && p[1] > 0.46 {
                ink = [1.0, 0.87, 0.29];
                x > 0.06
            } else if glyph == 7 {
                return None;
            } else if glyph == 1 {
                x < 0.47 && y < 0.42 && (y - 0.2).abs() < 0.12
            } else if glyph == 2 {
                (x.max(x * 0.5 + y * 0.86) - 0.43).abs() < 0.11
            } else if glyph == 3 {
                (r - 0.42).abs() < 0.09 || x.min(y) < 0.08
            } else if glyph == 4 {
                (p[0] + y - 0.36).abs() < 0.16 || (y < 0.1 && p[0] < 0.3)
            } else if glyph == 5 {
                ((p[0] + y - 0.2).abs() - 0.24).abs() < 0.11
            } else {
                (x + y - 0.49).abs() < 0.14
            };
            let rgb = if mark { ink } else { prim };
            Some([rgb[0], rgb[1], rgb[2], inst.color_primary[3]])
        }
        crate::batch::SUB_CARGO_SLOTS => {
            let slot = f32::midpoint(p[0], 1.0) * inst.params[1];
            let pitch = inst.params[2];
            let edge = slot.fract().min(1.0 - slot.fract()) * pitch;
            if edge < 0.75_f32.min(pitch * 0.12) {
                None
            } else if edge < 1.75_f32.min(pitch * 0.27) || p[1].abs() > 0.5 {
                Some(inst.color_accent)
            } else if slot < inst.params[0] {
                Some(inst.color_primary)
            } else {
                None
            }
        }
        SUB_STATUS_BAR => {
            let frac = inst.params[0].clamp(0.0, 1.0);
            let segs = inst.params[1].max(1.0);
            let trail_frac = inst.params[2].clamp(0.0, 1.0);
            let ux = f32::midpoint(p[0], 1.0);
            let border = sstep(0.84, 0.96, p[0].abs().max(p[1].abs()));
            let inside = if ux <= frac { 1.0 } else { 0.0 };
            let in_trail = if trail_frac > frac + 0.005 && ux >= frac && ux <= trail_frac {
                1.0
            } else {
                0.0
            };
            let tick = sstep(0.04, 0.01, ((ux * segs).rem_euclid(1.0) - 0.5).abs()) * 0.25;
            let trail_col = scale3([1.0, 0.86, 0.72], 1.0 - tick * 0.45);
            let mut bar_col = mix3(acc, trail_col, in_trail);
            bar_col = mix3(bar_col, scale3(prim, 1.0 - tick), inside);
            let c = mix3(bar_col, [0.02, 0.04, 0.07], border * 0.75);
            Some([c[0], c[1], c[2], inst.color_primary[3]])
        }
        SUB_RALLY_LINE => {
            let seg_len = inst.params[0].max(0.1);
            let dash = if (f32::midpoint(p[0], 1.0) * seg_len * 1.2 - inst.params[1] * 1.1)
                .rem_euclid(1.0)
                >= 0.35
            {
                1.0
            } else {
                0.0
            };
            let line = sstep(0.55, 0.12, p[1].abs()) * dash;
            if line <= 0.01 {
                return None;
            }
            Some([prim[0], prim[1], prim[2], line * 0.85])
        }
        SUB_RADAR_BLIP => {
            let d = p[0].hypot(p[1]);
            let ping = sstep(0.08, 0.015, (d - (0.18 + 0.76 * inst.params[0])).abs())
                * (1.0 - inst.params[0]);
            let core = sstep(0.06, -0.02, sd_diamond(p, 0.34));
            let a = (core + ping * 0.85).clamp(0.0, 1.0);
            if a <= 0.01 {
                return None;
            }
            let c = mix3(prim, acc, core * 0.45);
            Some([c[0], c[1], c[2], a])
        }
        SUB_SELECTION_BOX => {
            let ex = (1.0 - p[0].abs()) * inst.params[0];
            let ey = (1.0 - p[1].abs()) * inst.params[1];
            let border = sstep(2.0, 0.5, ex.min(ey));
            let c = mix3(prim, acc, border);
            let a = inst.color_primary[3] + (inst.color_accent[3] - inst.color_primary[3]) * border;
            Some([c[0], c[1], c[2], a])
        }
        SUB_WAYPOINT_NODE => {
            let is_end = inst.params[0];
            let time = inst.params[1];
            let d = p[0].hypot(p[1]);
            let dia_r = if is_end > 0.5 { 0.54 } else { 0.46 };
            let dia = sstep(0.08, -0.02, sd_diamond(p, dia_r));
            let ring =
                sstep(0.09, 0.015, (d - 0.82).abs()) * (0.65 + 0.35 * (time * 4.0).sin()) * is_end;
            let a = (dia + ring).clamp(0.0, 1.0);
            if a <= 0.01 {
                return None;
            }
            let c = mix3(prim, acc, dia * 0.65);
            Some([c[0], c[1], c[2], a])
        }
        SUB_ORDER_RIPPLE => {
            let d = p[0].hypot(p[1]);
            if d > 1.0 {
                return None;
            }
            let prog = inst.params[0];
            let fade = 1.0 - prog;
            let r1 = 0.14 + 0.80 * prog;
            let r2 = 0.06 + 0.60 * prog;
            let ring1 = sstep(0.075, 0.014, (d - r1).abs());
            let ring2 = sstep(0.060, 0.012, (d - r2).abs()) * 0.65;
            let center_dia =
                sstep(0.06, -0.02, sd_diamond(p, 0.24 - 0.19 * prog)) * (1.0 - prog * 0.8);
            let alpha = ((ring1 + ring2 + center_dia) * fade).clamp(0.0, 0.95);
            if alpha <= 0.01 {
                return None;
            }
            let c = mix3(prim, acc, (center_dia * 0.7 + ring1 * 0.35).clamp(0.0, 1.0));
            Some([c[0], c[1], c[2], alpha])
        }
        SUB_WAYPOINT_CHAIN_SEGMENT => {
            let seg_len = inst.params[0].max(0.1);
            let cum_dist = inst.params[1];
            let time = inst.params[2];
            let world_along = cum_dist + f32::midpoint(p[0], 1.0) * seg_len;
            let dash_phase = (world_along * 0.95 - time * 1.15).rem_euclid(1.0);
            let dash = sstep(0.08, 0.16, dash_phase) * sstep(0.74, 0.64, dash_phase);
            let core_line = sstep(0.36, 0.08, p[1].abs()) * dash;
            let dark_back = sstep(0.70, 0.30, p[1].abs()) * dash * 0.55;
            let halo = (-p[1].abs() * 3.0).exp() * (0.28 + 0.52 * dash);
            let end_cap = sstep(1.0, 0.92, p[0].abs());
            let alpha = core_line.max(dark_back).max(halo * 0.72).clamp(0.0, 0.96)
                * end_cap
                * inst.color_primary[3];
            if alpha <= 0.01 {
                return None;
            }
            let neon = mix3(prim, acc, (core_line * 0.58).clamp(0.0, 1.0));
            let c = mix3(
                [0.02, 0.04, 0.08],
                neon,
                (core_line + halo * 0.85).clamp(0.0, 1.0),
            );
            Some([c[0], c[1], c[2], alpha])
        }
        SUB_FORMATION_SLOT => {
            let d = p[0].hypot(p[1]);
            if d > 1.0 {
                return None;
            }
            let pulse = 0.86 + 0.14 * (inst.params[0] * 5.0 + inst.params[1]).sin();
            let outer_ring = sstep(0.095, 0.02, (d - 0.76).abs()) * pulse;
            let core_dot = sstep(0.36, 0.14, d);
            let glow = (-d * 3.2).exp() * 0.52 * pulse;
            let dark_rim = sstep(0.96, 0.78, d) * sstep(0.54, 0.76, d) * 0.42;
            let alpha = core_dot
                .max(outer_ring)
                .max(glow)
                .max(dark_rim)
                .clamp(0.0, 0.96)
                * inst.color_primary[3];
            if alpha <= 0.01 {
                return None;
            }
            let mut c = mix3(
                [0.02, 0.05, 0.10],
                prim,
                (outer_ring + glow + core_dot).clamp(0.0, 1.0),
            );
            c = mix3(
                c,
                acc,
                (core_dot * 0.85 + outer_ring * 0.35).clamp(0.0, 1.0),
            );
            Some([c[0], c[1], c[2], alpha])
        }
        SUB_FORMATION_ARROW => {
            let pulse = 0.88 + 0.12 * (inst.params[0] * 5.5).sin();
            let shaft = sd_segment(p, [-0.82, 0.0], [0.68, 0.0]) - 0.11;
            let wing_u = sd_segment(p, [0.08, -0.68], [0.84, 0.0]) - 0.12;
            let wing_d = sd_segment(p, [0.08, 0.68], [0.84, 0.0]) - 0.12;
            let arrow_d = shaft.min(wing_u.min(wing_d));
            let fill = sstep(0.06, -0.02, arrow_d);
            let back = sstep(0.18, 0.04, arrow_d) * 0.65;
            let glow = (-arrow_d.max(0.0) * 6.0).exp() * 0.45 * pulse;
            let alpha = fill.max(back).max(glow).clamp(0.0, 0.96) * inst.color_primary[3];
            if alpha <= 0.01 {
                return None;
            }
            let neon = mix3(
                prim,
                acc,
                (sstep(-0.02, -0.09, arrow_d) * 0.72).clamp(0.0, 1.0),
            );
            let c = mix3(
                [0.02, 0.05, 0.10],
                neon,
                (fill + glow * 0.6).clamp(0.0, 1.0),
            );
            Some([c[0], c[1], c[2], alpha])
        }
        SUB_GROUP_BADGE => {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let digit = inst.params[0].clamp(0.0, 9.0).round() as u8;
            let box_d = sd_rounded_box(p, [0.88, 0.88], 0.24);
            let bg = sstep(0.06, -0.03, box_d);
            let rim = sstep(0.09, 0.01, (box_d + 0.03).abs());
            let dig = eval_digit_7seg_cpu(p, digit);
            let alpha = bg.max(rim).clamp(0.0, 1.0) * inst.color_primary[3];
            if alpha <= 0.01 {
                return None;
            }
            let mut c = mix3(prim, acc, (rim * 0.95 + dig * 0.85).clamp(0.0, 1.0));
            c = mix3(c, [1.0, 1.0, 1.0], (dig * 0.72).clamp(0.0, 1.0));
            Some([c[0], c[1], c[2], alpha])
        }
        SUB_RANGE_RING => {
            let d = p[0].hypot(p[1]);
            if d > 1.0 {
                return None;
            }
            let line_w = inst.params[0].max(0.0012);
            let dash_count = inst.params[1];
            let time = inst.params[2];
            let ring_r = inst.params[3].clamp(0.5, 0.975);
            let ring_dist = (d - ring_r).abs();
            let aa = (line_w * 0.55).max(0.0008);
            let dash_mask = if dash_count > 0.5 {
                let angle = p[1].atan2(p[0]);
                let phase =
                    (angle / std::f32::consts::TAU * dash_count + time * 0.18).rem_euclid(1.0);
                sstep(0.14, 0.24, phase) * sstep(0.84, 0.74, phase)
            } else {
                1.0
            };
            let edge_fade = sstep(1.0, (ring_r + line_w * 0.5).min(0.992), d);
            let core_ring = sstep(line_w + aa, (line_w * 0.25).max(0.0003), ring_dist) * dash_mask;
            let halo_w = (line_w * 2.2).max(0.004);
            let halo = (-ring_dist / halo_w).exp() * (0.11 * (0.22 + 0.78 * dash_mask)) * edge_fade;
            let norm_r = (d / ring_r).clamp(0.0, 1.0);
            let inside_mask = sstep(ring_r + aa, ring_r - aa, d);
            let fill_weight = inst.color_accent[3].clamp(0.0, 1.0);
            let inner_fill = inside_mask * (0.015 + 0.032 * norm_r.powi(3)) * fill_weight;
            let alpha =
                (core_ring * 0.52 + halo + inner_fill).clamp(0.0, 0.62) * inst.color_primary[3];
            if alpha <= 0.005 {
                return None;
            }
            let c = mix3(prim, acc, (core_ring * 0.32).clamp(0.0, 1.0));
            Some([c[0], c[1], c[2], alpha])
        }
        _ => None,
    }
}

fn eval_digit_7seg_cpu(p: [f32; 2], digit: u8) -> f32 {
    let mask: u8 = match digit {
        1 => 6,
        2 => 91,
        3 => 79,
        4 => 102,
        5 => 109,
        6 => 125,
        7 => 7,
        8 => 127,
        9 => 111,
        _ => 63,
    };
    let mut d = 10.0_f32;
    if (mask & 1) != 0 {
        d = d.min(sd_segment(p, [-0.28, -0.46], [0.28, -0.46]));
    }
    if (mask & 2) != 0 {
        d = d.min(sd_segment(p, [0.28, -0.46], [0.28, 0.0]));
    }
    if (mask & 4) != 0 {
        d = d.min(sd_segment(p, [0.28, 0.0], [0.28, 0.46]));
    }
    if (mask & 8) != 0 {
        d = d.min(sd_segment(p, [-0.28, 0.46], [0.28, 0.46]));
    }
    if (mask & 16) != 0 {
        d = d.min(sd_segment(p, [-0.28, 0.0], [-0.28, 0.46]));
    }
    if (mask & 32) != 0 {
        d = d.min(sd_segment(p, [-0.28, -0.46], [-0.28, 0.0]));
    }
    if (mask & 64) != 0 {
        d = d.min(sd_segment(p, [-0.28, 0.0], [0.28, 0.0]));
    }
    sstep(0.11, 0.045, d)
}

fn hex_grid_line_cpu(p_in: [f32; 2], scale: f32) -> f32 {
    let px = p_in[0] * scale;
    let py = p_in[1] * scale;
    let rx = 1.0_f32;
    let ry = 1.732_050_8_f32;
    let hx = rx * 0.5;
    let hy = ry * 0.5;
    let ax = px - rx * (px / rx + 0.5).floor();
    let ay = py - ry * (py / ry + 0.5).floor();
    let bx = (px - hx) - rx * ((px - hx) / rx + 0.5).floor();
    let by = (py - hy) - ry * ((py - hy) / ry + 0.5).floor();
    let (gvx, gvy) = if ax * ax + ay * ay < bx * bx + by * by {
        (ax, ay)
    } else {
        (bx, by)
    };
    let nr_inv = 1.0 / rx.hypot(ry);
    let hex_d = (gvx.abs() * rx * nr_inv + gvy.abs() * ry * nr_inv).max(gvx.abs());
    sstep(0.42, 0.49, hex_d)
}

#[allow(clippy::too_many_lines)]
fn shade_icon_cpu(p: [f32; 2], inst: &GpuInstance, icon: u8) -> Option<[f32; 4]> {
    let (d, glyph) = match icon {
        0 => (p[0].hypot(p[1]) - 0.54, sstep(0.24, 0.16, p[0].hypot(p[1]))),
        1 => (
            sd_diamond(p, 0.72),
            sstep(0.06, 0.0, sd_box(p, [0.34, 0.11])),
        ),
        2 => (
            sd_diamond(p, 0.74),
            sstep(0.05, 0.0, sd_box(p, [0.09, 0.38])),
        ),
        3 => {
            let c1 = sd_segment([p[0].abs(), p[1]], [0.0, -0.58], [0.58, 0.18]) - 0.11;
            let c2 = sd_segment([p[0].abs(), p[1]], [0.0, -0.10], [0.54, 0.58]) - 0.10;
            (c1.min(c2), 1.0)
        }
        4 => {
            let wing = sd_segment([p[0].abs(), p[1]], [0.0, -0.68], [0.64, 0.48]) - 0.13;
            let tail = sd_segment([p[0].abs(), p[1]], [0.0, 0.05], [0.52, 0.48]) - 0.10;
            (wing.min(tail), 1.0)
        }
        5 => {
            let wing = sd_segment([p[0].abs(), p[1]], [0.0, -0.64], [0.76, 0.36]) - 0.16;
            let bar = sd_box([p[0], p[1] - 0.36], [0.44, 0.12]);
            (wing.min(bar), 1.0)
        }
        6 => (
            sd_diamond([p[0] * 0.78, p[1] * 1.25], 0.72),
            sstep(0.05, 0.0, sd_box(p, [0.42, 0.08])),
        ),
        7 => {
            let chev = sd_segment([p[0].abs(), p[1]], [0.0, 0.56], [0.62, -0.26]) - 0.12;
            let dot_d = p[0].hypot(p[1] + 0.38) - 0.14;
            (chev.min(dot_d), 1.0)
        }
        8 => (
            sd_rounded_box(p, [0.58, 0.58], 0.08),
            sstep(
                0.05,
                0.0,
                sd_box(p, [0.34, 0.09]).min(sd_box(p, [0.09, 0.34])),
            ),
        ),
        9 => (sd_hex(p, 0.74), sstep(0.05, 0.0, sd_box(p, [0.32, 0.32]))),
        10 => {
            let r = p[0].hypot(p[1]);
            let ring = sstep(0.08, 0.01, (r - 0.42).abs());
            let core = sstep(0.05, -0.02, sd_diamond(p, 0.24));
            (r - 0.66, ring.max(core))
        }
        11 => (
            sd_oct(p, 0.72),
            sstep(
                0.05,
                0.0,
                sd_box(p, [0.42, 0.07]).min(sd_box(p, [0.07, 0.42])),
            ),
        ),
        12 => {
            let r = p[0].hypot(p[1]);
            let ang = p[1].atan2(p[0]);
            let blade: f32 = if (ang * 3.0).cos() >= 0.35 && (0.18..=0.56).contains(&r) {
                1.0
            } else {
                0.0
            };
            (r - 0.76, blade.max(sstep(0.16, 0.10, r)))
        }
        _ => (
            sd_diamond([p[0] * 0.58, p[1] * 1.45], 0.78)
                .min(sd_diamond([p[0] * 1.45, p[1] * 0.58], 0.78)),
            sstep(0.24, 0.08, p[0].hypot(p[1])).max(0.65),
        ),
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let tier = inst.params[0].clamp(1.0, 4.0).round() as u32;
    let selected = inst.params[2];
    let is_ghost = inst.params[3] < -0.5;
    let fill = sstep(0.06, -0.03, d);
    let rim = sstep(0.14, 0.02, (d + 0.05).abs());
    if is_ghost {
        let ghost_alpha = (rim * 0.92).max(fill * 0.16).clamp(0.0, 1.0) * inst.color_accent[3];
        if ghost_alpha <= 0.01 {
            return None;
        }
        let prim = [
            inst.color_primary[0],
            inst.color_primary[1],
            inst.color_primary[2],
        ];
        let acc = [
            inst.color_accent[0],
            inst.color_accent[1],
            inst.color_accent[2],
        ];
        let col = mix3(prim, acc, (rim * 0.95 + glyph * 0.25).clamp(0.0, 1.0));
        return Some([
            col[0].clamp(0.0, 1.0),
            col[1].clamp(0.0, 1.0),
            col[2].clamp(0.0, 1.0),
            ghost_alpha,
        ]);
    }
    let halo = (-d.max(0.0) * 6.5).exp() * 0.52;
    let mut pip = 0.0_f32;
    if tier >= 2 {
        let count = tier.min(4);
        for i in 0..count {
            #[allow(clippy::cast_precision_loss)]
            let offset = (i as f32 - (count - 1) as f32 * 0.5) * 0.34;
            let pd = sd_box([p[0] - offset, p[1] - 0.84], [0.09, 0.06]);
            pip = pip.max(sstep(0.04, -0.02, pd));
        }
    }
    let sel_ring = sstep(0.08, 0.015, (p[0].hypot(p[1]) - 0.92).abs()) * selected;
    let alpha = fill.max(halo).max(pip.max(sel_ring)).clamp(0.0, 1.0) * inst.color_accent[3];
    if alpha <= 0.01 {
        return None;
    }
    let prim = [
        inst.color_primary[0],
        inst.color_primary[1],
        inst.color_primary[2],
    ];
    let acc = [
        inst.color_accent[0],
        inst.color_accent[1],
        inst.color_accent[2],
    ];
    let mut col = mix3(prim, acc, (rim + glyph * 0.82).clamp(0.0, 1.0));
    col = mix3(
        col,
        [1.0, 1.0, 1.0],
        (pip * 0.65 + sel_ring * 0.85).clamp(0.0, 1.0),
    );
    if fill < 0.1 && pip < 0.1 && sel_ring < 0.1 {
        col = acc;
    }
    Some([
        col[0].clamp(0.0, 1.0),
        col[1].clamp(0.0, 1.0),
        col[2].clamp(0.0, 1.0),
        alpha,
    ])
}

fn blend_pixel(dst: &mut [f32; 4], src: [f32; 4], mode: BlendMode) {
    if !(src[0].is_finite() && src[1].is_finite() && src[2].is_finite() && src[3].is_finite()) {
        return;
    }
    let a = src[3].clamp(0.0, 1.0);
    match mode {
        BlendMode::Alpha => {
            let inv = 1.0 - a;
            dst[0] = dst[0] * inv + src[0] * a;
            dst[1] = dst[1] * inv + src[1] * a;
            dst[2] = dst[2] * inv + src[2] * a;
        }
        BlendMode::Additive => {
            dst[0] = (dst[0] + src[0] * a).clamp(0.0, 1.0);
            dst[1] = (dst[1] + src[1] * a).clamp(0.0, 1.0);
            dst[2] = (dst[2] + src[2] * a).clamp(0.0, 1.0);
        }
    }
}

fn sstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let span = edge1 - edge0;
    if span.abs() < 1e-6 {
        return if value >= edge1 { 1.0 } else { 0.0 };
    }
    let frac = ((value - edge0) / span).clamp(0.0, 1.0);
    frac * frac * (3.0 - 2.0 * frac)
}

fn sd_box(p: [f32; 2], b: [f32; 2]) -> f32 {
    let qx = p[0].abs() - b[0];
    let qy = p[1].abs() - b[1];
    qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0)
}

fn sd_rounded_box(p: [f32; 2], b: [f32; 2], r: f32) -> f32 {
    sd_box(p, [b[0] - r, b[1] - r]) - r
}

fn sd_oct(p: [f32; 2], r: f32) -> f32 {
    let ax = p[0].abs();
    let ay = p[1].abs();
    let m = (ax + ay - r) * 0.707_106_77;
    let b = ax.max(ay) - r * 0.78;
    m.max(b)
}

fn sd_diamond(p: [f32; 2], radius: f32) -> f32 {
    (p[0].abs() + p[1].abs() - radius) * 0.707_106_77
}

fn sd_hex(point: [f32; 2], radius: f32) -> f32 {
    let mut px = point[0].abs();
    let mut py = point[1].abs();
    let proj = (-0.866_025_4 * px + 0.5 * py).min(0.0);
    px -= 2.0 * proj * -0.866_025_4;
    py -= 2.0 * proj * 0.5;
    px -= px.clamp(-0.577_350_26 * radius, 0.577_350_26 * radius);
    py -= radius;
    px.hypot(py) * if py < 0.0 { -1.0 } else { 1.0 }
}

fn sd_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let pax = p[0] - a[0];
    let pay = p[1] - a[1];
    let bax = b[0] - a[0];
    let bay = b[1] - a[1];
    let denom = (bax * bax + bay * bay).max(1e-5);
    let h = ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0);
    (pax - bax * h).hypot(pay - bay * h)
}

#[inline]
fn wgsl_fract(x: f32) -> f32 {
    x - x.floor()
}

pub(crate) fn hash21(p: [f32; 2]) -> f32 {
    let qx = wgsl_fract(p[0] * 123.34);
    let qy = wgsl_fract(p[1] * 456.21);
    let dot = qx * (qx + 45.32) + qy * (qy + 45.32);
    wgsl_fract((qx + dot) * (qy + dot))
}

fn value_noise(point: [f32; 2]) -> f32 {
    let ix = point[0].floor();
    let iy = point[1].floor();
    let fx = point[0] - ix;
    let fy = point[1] - iy;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let n00 = hash21([ix, iy]);
    let n10 = hash21([ix + 1.0, iy]);
    let n01 = hash21([ix, iy + 1.0]);
    let n11 = hash21([ix + 1.0, iy + 1.0]);
    let top = n00 + (n10 - n00) * sx;
    let bot = n01 + (n11 - n01) * sx;
    top + (bot - top) * sy
}

fn fbm2(p: [f32; 2]) -> f32 {
    value_noise(p) * 0.65 + value_noise([p[0] * 2.13 + 17.2, p[1] * 2.13 + 9.4]) * 0.35
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn f32_to_u8(v: f32) -> u8 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (v.clamp(0.0, 1.0) * 255.0).round() as u8
    }
}

#[cfg(test)]
mod tests {
    use super::{hash21, wgsl_fract};

    #[test]
    fn streamed_rows_match_single_pass_with_partial_strips_and_fog() {
        let snapshot = crate::RenderSnapshot {
            camera: crate::Camera2D::new([12., 12.], 28.),
            units: vec![crate::RenderUnit {
                pos: [12., 12.],
                selected: true,
                ..crate::RenderUnit::default()
            }],
            fog: Some(crate::RenderFogGrid::filled(
                24,
                24,
                1.,
                crate::FogVisibility::Explored,
            )),
            ..crate::RenderSnapshot::default()
        };
        let atlas = crate::active_unit_atlas();
        let frame = crate::prepare_frame(&snapshot, 109, 101);
        let mut full = vec![[0.; 4]; 109 * 101];
        super::render_band(&frame, &atlas, 0, &mut full);
        let expected: Vec<_> = full
            .into_iter()
            .flat_map(|[r, g, b, _]| {
                [
                    super::f32_to_u8(r),
                    super::f32_to_u8(g),
                    super::f32_to_u8(b),
                    255,
                ]
            })
            .collect();
        let streamed = std::sync::Mutex::new(vec![0; expected.len()]);
        super::stream_frame(&frame, &atlas, |y, h, bytes| {
            let mut pixels = streamed.lock().unwrap();
            pixels[y as usize * 436..(y + h) as usize * 436].copy_from_slice(bytes);
        });
        assert_eq!(expected, streamed.into_inner().unwrap());
        assert_eq!(
            expected,
            super::render_prepared_to_rgba_with_atlas(&frame, &atlas).0
        );
    }

    #[test]
    fn hash21_matches_wgsl_floor_fract_on_negative_inputs() {
        let samples = [
            [-1.0_f32, 2.0_f32],
            [-12.34, -56.78],
            [0.5, -0.3],
            [-0.001, -99.9],
            [17.25, -42.75],
            [0.0, 0.0],
        ];
        for p in samples {
            let actual = hash21(p);
            assert!(
                (0.0..=1.0).contains(&actual),
                "hash21({p:?}) out of [0, 1]: {actual}"
            );
            // Reference WGSL formula: fract(x) = x - floor(x)
            let qx = p[0] * 123.34 - (p[0] * 123.34).floor();
            let qy = p[1] * 456.21 - (p[1] * 456.21).floor();
            let d = qx * (qx + 45.32) + qy * (qy + 45.32);
            let rx = qx + d;
            let ry = qy + d;
            let expected = (rx * ry) - (rx * ry).floor();
            assert!(
                (actual - expected).abs() < 1e-6,
                "hash21({p:?}) diverged from WGSL fract: got {actual}, expected {expected}"
            );
        }

        // Verify negative fract specifically differs from Rust's sign-preserving f32::fract.
        assert!((wgsl_fract(-0.3) - 0.7).abs() < 1e-6);
        let rust_wrong = {
            let p = [-1.0_f32, 2.0_f32];
            let qx = (p[0] * 123.34).fract();
            let qy = (p[1] * 456.21).fract();
            let d = qx * (qx + 45.32) + qy * (qy + 45.32);
            ((qx + d) * (qy + d)).fract().abs()
        };
        assert!(
            (hash21([-1.0, 2.0]) - rust_wrong).abs() > 1e-3,
            "negative input must use WGSL floor-fract, not Rust truncating fract"
        );
    }
}
