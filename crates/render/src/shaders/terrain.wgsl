// High-Fidelity Smooth Auto-Tiled Terrain Shader.
// Renders all 6 natural biomes (Grassland, Desert, Volcanic/Lava, Wetlands/Swamp,
// Islands/Ocean, Snow/Cold) in 1 single draw call with:
// - Smooth bilinear/SDF rounded coastlines, beaches & animated shoreline surf foam (ZERO stair-steps)
// - Natural directional ocean/river wave ripples & thin sunlit sparkles (ZERO polka dots)
// - Multi-tier 3D-shaded cliffs, highland plateaus & mountain ridges with NW sunlight & SE drop shadows
// - Flowing molten lava rivers with cooled basalt crust & warm shore glow
// - Detailed steel-girder bridges with cross-truss rails, deck plates, abutments & water shadows
// - Smooth dirt paths & paved industrial concrete roads/pads
// - Recessed metallic/mineral resource pool sockets

struct FrameUniforms {
    camera: vec4<f32>,        // center.x, center.y, zoom, strategic_blend
    viewport_time: vec4<f32>, // vp_w, vp_h, time_secs, fx_intensity
    map_info: vec4<f32>,      // map_w, map_h, tile_size, biome_id
    fog_info: vec4<f32>,      // fog_w, fog_h, fog_cell_size, fog_enabled
    surface_base: vec4<f32>,
    surface_alt: vec4<f32>,
    grid_line: vec4<f32>,
    hazard_accent: vec4<f32>,
    ambient_glow: vec4<f32>,
    fog_tint: vec4<f32>,
    liquid_tint: vec4<f32>,
    hud_accent: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
// Rgba8Uint terrain map: r = terrain_code (0..8), g = elevation (0..5), b = road_mask (0..2), a = flags
@group(0) @binding(1) var terrain_tex: texture_2d<u32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) v_idx: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(positions[v_idx], 0.0, 1.0);
    return out;
}

fn sstep(a: f32, b: f32, x: f32) -> f32 {
    let denom = select(b - a, 1e-6, abs(b - a) < 1e-6);
    let t = clamp((x - a) / denom, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn safe_atan2(y: f32, x: f32) -> f32 {
    let near_zero = abs(x) < 1e-6 && abs(y) < 1e-6;
    return select(atan2(y, select(x, 1.0, near_zero)), 0.0, near_zero);
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let r = q + dot(q, q + 45.32);
    return fract(r.x * r.y);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    return value_noise(p) * 0.65 + value_noise(p * 2.13 + vec2<f32>(17.2, 9.4)) * 0.35;
}

fn sample_tile(tile: vec2<i32>) -> vec4<u32> {
    let max_x = i32(u.map_info.x) - 1;
    let max_y = i32(u.map_info.y) - 1;
    let cx = clamp(tile.x, 0, max(max_x, 0));
    let cy = clamp(tile.y, 0, max(max_y, 0));
    return textureLoad(terrain_tex, vec2<i32>(cx, cy), 0);
}

fn bilerp4(v00: f32, v10: f32, v01: f32, v11: f32, s: vec2<f32>) -> f32 {
    return mix(mix(v00, v10, s.x), mix(v01, v11, s.x), s.y);
}

fn tile_cliff_density(t: vec4<u32>) -> f32 {
    // Channel `a` stores precomputed 3x3 Gaussian-smoothed `MegastructureCliff` (code==4)
    // density for non-bridge tiles, and bridge topology flags for bridge tiles (`r == 7u`).
    return select(f32(t.a) / 255.0, 0.0, t.r == 7u);
}

fn tile_road_code(t: vec4<u32>) -> u32 {
    return t.b & 3u;
}

fn tile_visual_mat(t: vec4<u32>) -> u32 {
    return t.b >> 2u;
}

fn tile_is_swamp_surface(t: vec4<u32>) -> f32 {
    // AcidSwamp (6) or Swamp-Bridge (`code == 7 && (a & 3u) == 0u && (a & 192u) != 0u`),
    // unless overridden by `FrozenIceBarrier` (`vmat == 1u`) or `CoastalSandTransition` (`vmat == 3u`).
    let vmat = tile_visual_mat(t);
    if (vmat == 1u || vmat == 3u) {
        return 0.0;
    }
    let is_swamp = t.r == 6u;
    let is_swamp_bridge = t.r == 7u && ((t.a & 3u) == 0u) && ((t.a & 192u) != 0u);
    return select(0.0, 1.0, is_swamp || is_swamp_bridge);
}

fn tile_is_water_surface(t: vec4<u32>) -> f32 {
    // DeepWater (2), ShallowWater (3), or Water-Bridge (`code == 7 && (a & 2u) != 0u`).
    let is_water = t.r == 2u || t.r == 3u;
    let is_water_bridge = t.r == 7u && ((t.a & 2u) != 0u);
    return select(0.0, 1.0, is_water || is_water_bridge);
}

fn tile_is_lava_surface(t: vec4<u32>) -> f32 {
    // MoltenSlag (5) or Lava-Bridge (`code == 7 && (a & 1u) != 0u`),
    // unless overridden by `FrozenIceBarrier` (`vmat == 1u`, `MAP-007`).
    if (tile_visual_mat(t) == 1u) {
        return 0.0;
    }
    let is_lava = t.r == 5u;
    let is_lava_bridge = t.r == 7u && ((t.a & 1u) != 0u);
    return select(0.0, 1.0, is_lava || is_lava_bridge);
}

fn tile_is_frozen_barrier(t: vec4<u32>) -> f32 {
    return select(0.0, 1.0, tile_visual_mat(t) == 1u);
}

fn tile_is_bridge_hazard(t: vec4<u32>) -> bool {
    if (t.r == 7u) {
        return false;
    }
    return tile_is_water_surface(t) > 0.5
        || tile_is_lava_surface(t) > 0.5
        || tile_is_swamp_surface(t) > 0.5
        || tile_is_frozen_barrier(t) > 0.5;
}

fn sample_smooth_cliff(tile_coord: vec2<f32>) -> f32 {
    let g = tile_coord - vec2<f32>(0.5, 0.5);
    let i0 = vec2<i32>(floor(g));
    let f = fract(g);
    let s = f * f * (3.0 - 2.0 * f);
    let c00 = tile_cliff_density(sample_tile(i0));
    let c10 = tile_cliff_density(sample_tile(i0 + vec2<i32>(1, 0)));
    let c01 = tile_cliff_density(sample_tile(i0 + vec2<i32>(0, 1)));
    let c11 = tile_cliff_density(sample_tile(i0 + vec2<i32>(1, 1)));
    return bilerp4(c00, c10, c01, c11, s);
}

struct NaturalBiomeColors {
    ground_a: vec3<f32>,
    ground_b: vec3<f32>,
    ground_tuft: vec3<f32>,
    sand_a: vec3<f32>,
    sand_b: vec3<f32>,
    wet_sand: vec3<f32>,
    deep_water: vec3<f32>,
    mid_water: vec3<f32>,
    shallow_water: vec3<f32>,
    foam: vec3<f32>,
    cliff_top: vec3<f32>,
    cliff_side: vec3<f32>,
    cliff_hi: vec3<f32>,
    peak_crest: vec3<f32>,
    dirt_road: vec3<f32>,
};

fn biome_natural_colors(biome_id: u32) -> NaturalBiomeColors {
    var b: NaturalBiomeColors;
    if (biome_id == 1u) {
        // AshDesert -> Desert (golden dunes & red-ochre sandstone mesas)
        b.ground_a = vec3<f32>(0.73, 0.60, 0.39);
        b.ground_b = vec3<f32>(0.82, 0.69, 0.47);
        b.ground_tuft = vec3<f32>(0.62, 0.49, 0.30);
        b.sand_a = vec3<f32>(0.65, 0.50, 0.31);
        b.sand_b = vec3<f32>(0.75, 0.59, 0.38);
        b.wet_sand = vec3<f32>(0.48, 0.37, 0.24);
        b.deep_water = vec3<f32>(0.08, 0.28, 0.47);
        b.mid_water = vec3<f32>(0.14, 0.43, 0.60);
        b.shallow_water = vec3<f32>(0.24, 0.60, 0.71);
        b.foam = vec3<f32>(0.90, 0.94, 0.94);
        b.cliff_top = vec3<f32>(0.60, 0.43, 0.26);
        b.cliff_side = vec3<f32>(0.34, 0.21, 0.12);
        b.cliff_hi = vec3<f32>(0.80, 0.62, 0.42);
        b.peak_crest = vec3<f32>(0.86, 0.70, 0.50);
        b.dirt_road = vec3<f32>(0.55, 0.42, 0.27);
    } else if (biome_id == 2u) {
        // SlagCaldera -> Volcanic/Lava (dark fractured basalt & glowing magma)
        b.ground_a = vec3<f32>(0.21, 0.19, 0.19);
        b.ground_b = vec3<f32>(0.29, 0.26, 0.25);
        b.ground_tuft = vec3<f32>(0.15, 0.14, 0.14);
        b.sand_a = vec3<f32>(0.35, 0.28, 0.24);
        b.sand_b = vec3<f32>(0.44, 0.35, 0.29);
        b.wet_sand = vec3<f32>(0.22, 0.17, 0.15);
        b.deep_water = vec3<f32>(0.09, 0.21, 0.31);
        b.mid_water = vec3<f32>(0.14, 0.31, 0.42);
        b.shallow_water = vec3<f32>(0.21, 0.41, 0.50);
        b.foam = vec3<f32>(0.78, 0.84, 0.86);
        b.cliff_top = vec3<f32>(0.33, 0.29, 0.28);
        b.cliff_side = vec3<f32>(0.13, 0.11, 0.11);
        b.cliff_hi = vec3<f32>(0.48, 0.41, 0.38);
        b.peak_crest = vec3<f32>(0.44, 0.34, 0.30);
        b.dirt_road = vec3<f32>(0.34, 0.29, 0.26);
    } else if (biome_id == 3u) {
        // AcidWetlands -> Wetlands / Swamp (mossy olive meadows & bayous)
        b.ground_a = vec3<f32>(0.27, 0.38, 0.21);
        b.ground_b = vec3<f32>(0.35, 0.46, 0.26);
        b.ground_tuft = vec3<f32>(0.20, 0.30, 0.16);
        b.sand_a = vec3<f32>(0.46, 0.41, 0.27);
        b.sand_b = vec3<f32>(0.54, 0.48, 0.33);
        b.wet_sand = vec3<f32>(0.31, 0.28, 0.18);
        b.deep_water = vec3<f32>(0.10, 0.25, 0.29);
        b.mid_water = vec3<f32>(0.16, 0.35, 0.35);
        b.shallow_water = vec3<f32>(0.23, 0.45, 0.39);
        b.foam = vec3<f32>(0.76, 0.86, 0.80);
        b.cliff_top = vec3<f32>(0.37, 0.40, 0.32);
        b.cliff_side = vec3<f32>(0.19, 0.22, 0.17);
        b.cliff_hi = vec3<f32>(0.51, 0.54, 0.44);
        b.peak_crest = vec3<f32>(0.49, 0.54, 0.42);
        b.dirt_road = vec3<f32>(0.44, 0.37, 0.24);
    } else if (biome_id == 4u) {
        // DarkArchipelago -> Tropical Islands / Ocean
        b.ground_a = vec3<f32>(0.27, 0.47, 0.20);
        b.ground_b = vec3<f32>(0.36, 0.58, 0.26);
        b.ground_tuft = vec3<f32>(0.20, 0.38, 0.15);
        b.sand_a = vec3<f32>(0.80, 0.72, 0.49);
        b.sand_b = vec3<f32>(0.88, 0.80, 0.58);
        b.wet_sand = vec3<f32>(0.58, 0.51, 0.34);
        b.deep_water = vec3<f32>(0.06, 0.27, 0.51);
        b.mid_water = vec3<f32>(0.11, 0.43, 0.65);
        b.shallow_water = vec3<f32>(0.20, 0.62, 0.76);
        b.foam = vec3<f32>(0.93, 0.97, 0.99);
        b.cliff_top = vec3<f32>(0.45, 0.46, 0.45);
        b.cliff_side = vec3<f32>(0.22, 0.25, 0.27);
        b.cliff_hi = vec3<f32>(0.58, 0.60, 0.54);
        b.peak_crest = vec3<f32>(0.52, 0.58, 0.45);
        b.dirt_road = vec3<f32>(0.62, 0.52, 0.34);
    } else if (biome_id == 5u) {
        // ToxicHighlands -> Alpine Snow / Cold
        b.ground_a = vec3<f32>(0.78, 0.84, 0.90);
        b.ground_b = vec3<f32>(0.88, 0.93, 0.97);
        b.ground_tuft = vec3<f32>(0.67, 0.75, 0.83);
        b.sand_a = vec3<f32>(0.59, 0.66, 0.72);
        b.sand_b = vec3<f32>(0.70, 0.76, 0.82);
        b.wet_sand = vec3<f32>(0.43, 0.51, 0.59);
        b.deep_water = vec3<f32>(0.07, 0.21, 0.37);
        b.mid_water = vec3<f32>(0.15, 0.35, 0.53);
        b.shallow_water = vec3<f32>(0.27, 0.53, 0.69);
        b.foam = vec3<f32>(0.94, 0.98, 1.00);
        b.cliff_top = vec3<f32>(0.50, 0.58, 0.66);
        b.cliff_side = vec3<f32>(0.25, 0.32, 0.41);
        b.cliff_hi = vec3<f32>(0.86, 0.92, 0.97);
        b.peak_crest = vec3<f32>(0.95, 0.98, 1.00);
        b.dirt_road = vec3<f32>(0.52, 0.56, 0.60);
    } else {
        // NeonRidge (0) -> Temperate Grassland
        b.ground_a = vec3<f32>(0.32, 0.48, 0.21);
        b.ground_b = vec3<f32>(0.41, 0.58, 0.27);
        b.ground_tuft = vec3<f32>(0.24, 0.39, 0.16);
        b.sand_a = vec3<f32>(0.74, 0.65, 0.45);
        b.sand_b = vec3<f32>(0.83, 0.74, 0.54);
        b.wet_sand = vec3<f32>(0.52, 0.45, 0.31);
        b.deep_water = vec3<f32>(0.08, 0.31, 0.54);
        b.mid_water = vec3<f32>(0.14, 0.45, 0.66);
        b.shallow_water = vec3<f32>(0.23, 0.60, 0.76);
        b.foam = vec3<f32>(0.92, 0.97, 0.99);
        b.cliff_top = vec3<f32>(0.48, 0.45, 0.39);
        b.cliff_side = vec3<f32>(0.24, 0.22, 0.19);
        b.cliff_hi = vec3<f32>(0.64, 0.61, 0.54);
        b.peak_crest = vec3<f32>(0.68, 0.66, 0.60);
        b.dirt_road = vec3<f32>(0.56, 0.46, 0.31);
    }
    return b;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let vp = u.viewport_time.xy;
    let time = u.viewport_time.z;
    let fx = u.viewport_time.w;
    let zoom = max(u.camera.z, 0.25);
    let world = (in.pos.xy - vp * 0.5) / zoom + u.camera.xy;

    let tile_size = max(u.map_info.z, 0.25);
    let tile_coord = world / tile_size;
    let tile_i = vec2<i32>(floor(tile_coord));
    let local = fract(tile_coord);
    let biome_id = u32(round(u.map_info.w));

    let out_of_map = !(tile_coord.x >= 0.0
        && tile_coord.y >= 0.0
        && tile_coord.x < u.map_info.x
        && tile_coord.y < u.map_info.y);

    if (out_of_map) {
        return vec4<f32>(0.04, 0.06, 0.08, 1.0);
    }

    let pal = biome_natural_colors(biome_id);

    // Dual-grid bilinear corner sampling for ZERO blocky stair-steps.
    let g = tile_coord - vec2<f32>(0.5, 0.5);
    let i0 = vec2<i32>(floor(g));
    let f = fract(g);
    let s = f * f * (3.0 - 2.0 * f);

    let t00 = sample_tile(i0);
    let t10 = sample_tile(i0 + vec2<i32>(1, 0));
    let t01 = sample_tile(i0 + vec2<i32>(0, 1));
    let t11 = sample_tile(i0 + vec2<i32>(1, 1));
    let center_t = sample_tile(tile_i);
    let code = center_t.r;

    // Multi-scale organic procedural textures with zoom-aware LOD to prevent zoomed-out sparkle.
    let zoom_detail = sstep(4.0, 14.0, zoom);
    let n_broad = fbm2(world * 0.20);
    let n_med = fbm2(world * 0.78);
    let n_fine = mix(0.5, value_noise(world * 3.8), zoom_detail);
    let n_micro = mix(0.5, value_noise(world * 9.5), zoom_detail);
    let coast_wobble = (fbm2(world * 0.68) - 0.5) * 0.20 + (n_fine - 0.5) * 0.05;

    // 1. Primary ground layer (rich tactile grass / desert / basalt / snowfield).
    var ground_col = mix(pal.ground_a, pal.ground_b, n_broad * 0.60 + n_med * 0.40);
    let blade = (n_fine - 0.5) * 0.075 + (n_micro - 0.5) * 0.045;
    ground_col = mix(ground_col, pal.ground_tuft, sstep(0.62, 0.90, n_fine) * 0.22);
    ground_col = ground_col + vec3<f32>(blade, blade * 1.05, blade * 0.80);
    if (biome_id == 0u || biome_id == 3u || biome_id == 4u) {
        let soil_patch = sstep(0.68, 0.88, fbm2(world * 0.15 + vec2<f32>(11.3, 4.7)));
        ground_col = mix(ground_col, pal.sand_a * 0.74, soil_patch * 0.22);
    } else if (biome_id == 1u) {
        // Wind-sculpted desert sand ripples.
        let dune_rip = sin(world.x * 3.1 + world.y * 1.2 + n_broad * 5.0) * 0.028;
        ground_col = ground_col + vec3<f32>(dune_rip, dune_rip * 0.85, dune_rip * 0.55);
    } else if (biome_id == 2u) {
        // Cracked volcanic basalt plates.
        let crack = sstep(0.08, 0.0, abs(n_med - 0.5)) * 0.14;
        ground_col = ground_col * (1.0 - crack);
    } else if (biome_id == 5u) {
        // Subtle blue-white snow wind ripples.
        let drift = sin(world.x * 1.8 - world.y * 0.9 + n_broad * 3.5) * 0.025;
        ground_col = ground_col + vec3<f32>(drift * 0.7, drift * 0.9, drift * 1.1);
    }

    // Fine relief is anchored to the map. Fade it out before an individual
    // tuft becomes subpixel, so panning at strategic zoom stays stable.
    let detail = sstep(13.0, 34.0, zoom);
    var fleck = 0.0;
    if (detail > 0.0) {
        let q = vec2<f32>(world.x * 4.2 + world.y * 1.9, world.y * 3.4);
        let seed = hash21(floor(q));
        let v = fract(q) - vec2<f32>(0.24 + 0.46 * seed, 0.53);
        let tuft = sstep(0.20, 0.02, abs(v.x + v.y * (seed - 0.45))) * sstep(0.44, 0.07, abs(v.y));
        fleck = tuft * detail * (0.40 + n_broad) * (seed - 0.52);
        ground_col = ground_col * (1.0 + 0.37 * fleck);
    }

    // 1.5 Per-cell TemperateGrass override (`vmat == 2u`, `MAP-007`, e.g. grass meadow inside snow biome).
    let grass_ov_w = bilerp4(
        select(0.0, 1.0, tile_visual_mat(t00) == 2u),
        select(0.0, 1.0, tile_visual_mat(t10) == 2u),
        select(0.0, 1.0, tile_visual_mat(t01) == 2u),
        select(0.0, 1.0, tile_visual_mat(t11) == 2u),
        s,
    );
    if (grass_ov_w > 0.02) {
        let gpal = biome_natural_colors(0u);
        var g_col = mix(gpal.ground_a, gpal.ground_b, n_broad * 0.60 + n_med * 0.40);
        g_col = mix(g_col, gpal.ground_tuft, sstep(0.62, 0.90, n_fine) * 0.22);
        g_col = g_col + vec3<f32>(blade, blade * 1.05, blade * 0.80);
        g_col = g_col * (1.0 + 0.37 * fleck);
        ground_col = mix(ground_col, g_col, sstep(0.20, 0.72, grass_ov_w + coast_wobble * 0.55));
    }

    // 2. Smooth sandy beach / sandstone flats transition (code == 1 or CoastalSandTransition `vmat == 3u`).
    let sand_w = bilerp4(
        select(0.0, 1.0, t00.r == 1u || tile_visual_mat(t00) == 3u),
        select(0.0, 1.0, t10.r == 1u || tile_visual_mat(t10) == 3u),
        select(0.0, 1.0, t01.r == 1u || tile_visual_mat(t01) == 3u),
        select(0.0, 1.0, t11.r == 1u || tile_visual_mat(t11) == 3u),
        s,
    );
    let sand_mask = sstep(0.36, 0.64, sand_w + coast_wobble * 0.85);
    var sand_col = mix(pal.sand_a, pal.sand_b, n_med * 0.62 + n_fine * 0.38);
    let sand_rip = sin(world.x * 2.6 + world.y * 0.9 + n_broad * 4.2) * 0.022;
    sand_col = sand_col + vec3<f32>(sand_rip, sand_rip * 0.9, sand_rip * 0.65);
    sand_col = sand_col * (1.0 + 0.23 * fleck);
    var col = mix(ground_col, sand_col, sand_mask);

    // 3. Smooth swamp / wetland bog transition (code == 6, plus swamp-spanning bridges).
    let swamp_w = bilerp4(
        tile_is_swamp_surface(t00),
        tile_is_swamp_surface(t10),
        tile_is_swamp_surface(t01),
        tile_is_swamp_surface(t11),
        s,
    );
    let swamp_field = swamp_w + coast_wobble * 0.95;
    if (swamp_field > 0.22) {
        let bog_bank = sstep(0.24, 0.50, swamp_field);
        let bog_inner = sstep(0.45, 0.62, swamp_field);
        let mud = vec3<f32>(0.24, 0.27, 0.17);
        let pool_n = fbm2(world * 0.72 + vec2<f32>(time * 0.05, -time * 0.04));
        let bog_water = mix(vec3<f32>(0.16, 0.29, 0.21), vec3<f32>(0.25, 0.38, 0.23), pool_n);
        let moss = vec3<f32>(0.34, 0.45, 0.21);
        var bog_col = mix(mud, bog_water, sstep(0.34, 0.72, pool_n));
        bog_col = mix(bog_col, moss, sstep(0.64, 0.88, n_fine) * 0.38);
        col = mix(col, mud * 0.92, bog_bank * 0.45);
        col = mix(col, bog_col, bog_inner);
    }

    // 4. Smooth rounded coastlines, wet sand rim, surf foam, and natural directional water waves!
    // Only Water-Bridges (`(t.a & 2u) != 0u`) carry water underneath — Lava-Bridges NEVER bleed water/wet-sand!
    let w00 = tile_is_water_surface(t00);
    let w10 = tile_is_water_surface(t10);
    let w01 = tile_is_water_surface(t01);
    let w11 = tile_is_water_surface(t11);
    let water_w = bilerp4(w00, w10, w01, w11, s);
    let water_field = water_w + coast_wobble;

    if (water_field > 0.20) {
        // Warm sandy beach & damp shoreline rim hugging the curved coastline.
        let beach_rim = sstep(0.22, 0.46, water_field) * (1.0 - sstep(0.46, 0.56, water_field));
        col = mix(col, pal.sand_a, beach_rim * 0.55);
        let wet_rim = sstep(0.37, 0.50, water_field) * (1.0 - sstep(0.50, 0.58, water_field));
        col = mix(col, pal.wet_sand, wet_rim * 0.62);

        let water_mask = sstep(0.46, 0.54, water_field);
        if (water_mask > 0.002) {
            let d00 = select(0.0, 1.0, t00.r == 2u && tile_visual_mat(t00) != 4u);
            let d10 = select(0.0, 1.0, t10.r == 2u && tile_visual_mat(t10) != 4u);
            let d01 = select(0.0, 1.0, t01.r == 2u && tile_visual_mat(t01) != 4u);
            let d11 = select(0.0, 1.0, t11.r == 2u && tile_visual_mat(t11) != 4u);
            let deep_w = bilerp4(d00, d10, d01, d11, s);
            // Normalize against water coverage: a deep channel beside land must
            // not inherit a false shallow strip from the coastline interpolation.
            let depth = deep_w / max(water_w, 0.001);
            let shelf = mix(depth, select(0.0, 1.0, code == 2u && tile_visual_mat(center_t) != 4u), 0.18);
            let shallows = mix(pal.shallow_water, pal.mid_water, 0.12 + n_broad * 0.12)
                + vec3<f32>(0.015, 0.068, 0.052);
            let trench = pal.deep_water * vec3<f32>(0.67, 0.74, 0.89) + vec3<f32>(0.0, 0.0, 0.035);
            var water_col = mix(shallows, trench, sstep(0.34, 0.66, shelf));
            let lip = sstep(0.12, 0.01, abs(depth - 0.38)) * sstep(0.7, 0.96, water_w);
            water_col += vec3<f32>(0.07, 0.13, 0.11) * lip;

            // Natural 3.5:1 anisotropic NW->SE directional wind-rippled swells (ZERO polka dots!).
            let cos_w = 0.8829; // cos(-28 deg)
            let sin_w = -0.4695; // sin(-28 deg)
            let u_along = world.x * cos_w - world.y * sin_w;
            let v_across = world.x * sin_w + world.y * cos_w;
            let swell = fbm2(vec2<f32>(u_along * 0.35, v_across * 1.25 + time * 0.22));
            let ripple = fbm2(vec2<f32>(u_along * 0.85, v_across * 2.85 - time * 0.31));
            let crest_phase = v_across * 2.45 + swell * 2.8 + time * 0.95;
            let crest = sstep(0.78, 0.98, 0.5 + 0.5 * sin(crest_phase)) * sstep(0.36, 0.78, ripple);
            let sub_crest = (swell - 0.5) * 0.14 + (ripple - 0.5) * 0.07;

            let glint = sstep(0.93, 1.0, sin(v_across * 14.0 + ripple * 7.0 + time * 1.6)) * sstep(0.53, 0.82, n_fine);
            water_col = water_col * (0.95 + sub_crest) + vec3<f32>(0.089, 0.14, 0.17) * glint * detail * fx;
            water_col = mix(water_col, water_col * 1.24 + vec3<f32>(0.12, 0.20, 0.24), crest * 0.36 * fx * zoom_detail);

            // Subtle translucent seabed glow near very shallow shore.
            let shore_glow = (1.0 - sstep(0.50, 0.70, water_field)) * (1.0 - deep_w);
            water_col = mix(water_col, pal.shallow_water * 1.12 + vec3<f32>(0.04, 0.06, 0.02), shore_glow * 0.35);

            // Animated dual-band crisp white surf foam + sunlit coastal shimmer!
            let surf_pulse = sin(time * 2.1 - water_field * 14.0 + n_med * 4.5);
            let foam_outer = sstep(0.068, 0.008, abs(water_field - 0.525)) * (0.68 + 0.32 * n_fine);
            let foam_inner = sstep(0.045, 0.006, abs(water_field - (0.61 + surf_pulse * 0.022)))
                * sstep(0.32, 0.78, n_fine)
                * 0.52;
            let surf_glint = sstep(0.70, 0.96, n_micro)
                * (0.5 + 0.5 * sin(time * 3.4 + world.x * 4.2 - world.y * 3.1))
                * (foam_outer * 0.85 + crest * 0.45)
                * fx
                * zoom_detail;
            let foam = clamp(foam_outer + foam_inner, 0.0, 0.92);
            water_col = mix(water_col, pal.foam, foam * 0.86);
            water_col = water_col + vec3<f32>(0.16, 0.20, 0.22) * surf_glint;

            col = mix(col, water_col, water_mask);
        }
    }

    // 5. Smooth volcanic lava rivers & calderas (code == 5 + Lava-Bridges) with animated bubbles & warm heat glow!
    let l00 = tile_is_lava_surface(t00);
    let l10 = tile_is_lava_surface(t10);
    let l01 = tile_is_lava_surface(t01);
    let l11 = tile_is_lava_surface(t11);
    let lava_w = bilerp4(l00, l10, l01, l11, s);
    let lava_field = lava_w + coast_wobble * 0.95;

    if (lava_field > 0.16) {
        // Pulsing warm magma heat glow reflecting onto adjacent dark basalt banks.
        let heat_pulse = 0.88 + 0.12 * sin(time * 2.6 + world.x * 0.7 - world.y * 0.5);
        let bank_glow = sstep(0.18, 0.50, lava_field) * (1.0 - sstep(0.48, 0.58, lava_field));
        col = mix(col, vec3<f32>(0.24, 0.14, 0.10), bank_glow * 0.55);
        col = col + vec3<f32>(0.46, 0.15, 0.02) * bank_glow * 0.62 * heat_pulse;

        let lava_mask = sstep(0.45, 0.55, lava_field);
        if (lava_mask > 0.002) {
            let flow_p = world * 0.62 + vec2<f32>(time * 0.11, -time * 0.08);
            let warp = vec2<f32>(fbm2(flow_p), fbm2(flow_p + vec2<f32>(5.2, 1.3)));
            let f_magma = fbm2(world * 0.85 + warp * 1.45 - vec2<f32>(time * 0.09, time * 0.06));
            // Dark jagged cooled basalt crust islands surrounded by glowing molten veins.
            let vein = sstep(0.26, 0.60, f_magma);
            let hot_core = sstep(0.56, 0.84, f_magma);
            let crust_col = vec3<f32>(0.14, 0.10, 0.09) + vec3<f32>(0.06, 0.03, 0.02) * n_fine;
            var magma_col = mix(vec3<f32>(0.88, 0.20, 0.02), vec3<f32>(1.00, 0.72, 0.12), hot_core);
            magma_col = mix(magma_col, vec3<f32>(1.00, 0.95, 0.62), sstep(0.78, 0.96, f_magma) * 0.85);

            // Subtle animated magma blister bubbles & surface heat pops!
            let b_grid = world * 1.35;
            let b_cell = floor(b_grid);
            let b_seed = hash21(b_cell);
            if (b_seed > 0.58 && zoom_detail > 0.08) {
                let b_phase = fract(time * 0.36 + b_seed * 7.13);
                let b_center = vec2<f32>(
                    hash21(b_cell + vec2<f32>(3.1, 1.7)),
                    hash21(b_cell + vec2<f32>(8.4, 5.2)),
                ) * 0.56 + vec2<f32>(0.22, 0.22);
                let b_dist = length(fract(b_grid) - b_center);
                let b_rad = mix(0.03, 0.20, b_phase);
                let b_life = sin(b_phase * 3.14159265);
                let b_ring = sstep(0.055, 0.012, abs(b_dist - b_rad)) * b_life;
                let b_core = sstep(b_rad * 0.9, 0.0, b_dist) * (1.0 - b_phase) * 0.55;
                let bubble_glow = clamp(b_ring * 0.85 + b_core, 0.0, 1.0) * vein * fx * zoom_detail;
                magma_col = mix(magma_col, vec3<f32>(1.00, 0.96, 0.68), bubble_glow * 0.78);
            }

            // Hotter molten edge where lava laps basalt banks.
            let shore_heat = (1.0 - sstep(0.50, 0.72, lava_field)) * 0.35;
            let lava_col = mix(crust_col, magma_col, clamp(0.28 + vein * 0.72 + shore_heat, 0.0, 1.0));
            col = mix(col, lava_col, lava_mask);
        }
    }

    // 5.5 Crystalline Frozen Ice Barrier (`vmat == 1u`, `MAP-007` — impassable glacial ice obstacle, NOT lava).
    let ice_w = bilerp4(
        tile_is_frozen_barrier(t00),
        tile_is_frozen_barrier(t10),
        tile_is_frozen_barrier(t01),
        tile_is_frozen_barrier(t11),
        s,
    );
    let ice_field = ice_w + coast_wobble * 0.85;
    if (ice_field > 0.18) {
        let frost_rim = sstep(0.20, 0.50, ice_field) * (1.0 - sstep(0.48, 0.58, ice_field));
        col = mix(col, vec3<f32>(0.76, 0.89, 0.96), frost_rim * 0.65);
        let ice_mask = sstep(0.45, 0.55, ice_field);
        if (ice_mask > 0.002) {
            let facet = fbm2(world * 1.15 + vec2<f32>(3.4, -2.1));
            let crack = sstep(0.06, 0.01, abs(fbm2(world * 2.2) - 0.5)) * zoom_detail;
            var ice_col = mix(vec3<f32>(0.34, 0.68, 0.88), vec3<f32>(0.68, 0.90, 0.98), facet * 0.75 + n_fine * 0.25);
            ice_col = mix(ice_col, vec3<f32>(0.90, 0.97, 1.00), crack * 0.55);
            let edge_frost = (1.0 - sstep(0.50, 0.74, ice_field)) * 0.35;
            ice_col = mix(ice_col, vec3<f32>(0.88, 0.95, 1.00), edge_frost);
            col = mix(col, ice_col, ice_mask);
        }
    }

    // 6. Organic Dirt/Gravel Trails (road_mask == 1) & Weathered Tactical Roads (road_mask == 2).
    // Suppress road bilinear bleed over ResourceNode sockets (`code == 8`).
    let near_res_socket = bilerp4(
        select(0.0, 1.0, t00.r == 8u),
        select(0.0, 1.0, t10.r == 8u),
        select(0.0, 1.0, t01.r == 8u),
        select(0.0, 1.0, t11.r == 8u),
        s,
    );
    let road_suppress = 1.0 - sstep(0.18, 0.52, near_res_socket);

    let d_road_w = bilerp4(
        select(0.0, 1.0, tile_road_code(t00) == 1u),
        select(0.0, 1.0, tile_road_code(t10) == 1u),
        select(0.0, 1.0, tile_road_code(t01) == 1u),
        select(0.0, 1.0, tile_road_code(t11) == 1u),
        s,
    ) * road_suppress;
    let p_road_w = bilerp4(
        select(0.0, 1.0, tile_road_code(t00) == 2u),
        select(0.0, 1.0, tile_road_code(t10) == 2u),
        select(0.0, 1.0, tile_road_code(t01) == 2u),
        select(0.0, 1.0, tile_road_code(t11) == 2u),
        s,
    ) * road_suppress;
    if (d_road_w > 0.16 && water_field < 0.48 && lava_field < 0.48 && ice_field < 0.48) {
        let dirt_wobble = (fbm2(world * 1.15) - 0.5) * 0.26 + (n_fine - 0.5) * 0.11;
        let dirt_m = sstep(0.38, 0.72, d_road_w + dirt_wobble);
        // Subtle worn twin wheel ruts & scattered gravel shoulder pebbles.
        let rut_outer = sstep(0.13, 0.015, abs(d_road_w - 0.64)) * 0.18;
        let rut_inner = sstep(0.11, 0.015, abs(d_road_w - 0.84)) * 0.11;
        let verge_blend = sstep(0.36, 0.56, d_road_w) * (1.0 - sstep(0.56, 0.76, d_road_w));
        let pebble = (n_fine - 0.5) * 0.18 + (n_micro - 0.5) * 0.10;
        var dirt_col = pal.dirt_road * (0.94 + pebble - rut_outer - rut_inner);
        dirt_col = mix(dirt_col, pal.ground_a * 0.88 + pal.dirt_road * 0.18, verge_blend * 0.25);
        col = mix(col, dirt_col, dirt_m * 0.84);
    }
    if (p_road_w > 0.18 && water_field < 0.48 && lava_field < 0.48 && ice_field < 0.48) {
        let road_wear = (fbm2(world * 1.4) - 0.5) * 0.08;
        let paved_m = sstep(0.42, 0.58, p_road_w + road_wear * 0.65);
        let curb = sstep(0.58, 0.44, p_road_w) * sstep(0.34, 0.45, p_road_w);
        let r_l = tile_road_code(sample_tile(tile_i + vec2<i32>(-1, 0))) == 2u;
        let r_r = tile_road_code(sample_tile(tile_i + vec2<i32>(1, 0))) == 2u;
        let r_u = tile_road_code(sample_tile(tile_i + vec2<i32>(0, -1))) == 2u;
        let r_d = tile_road_code(sample_tile(tile_i + vec2<i32>(0, 1))) == 2u;
        let is_pad_interior = r_l && r_r && r_u && r_d;
        let slab_seam = max(
            sstep(0.038, 0.0, abs(fract(tile_coord.x) - 0.5)),
            sstep(0.038, 0.0, abs(fract(tile_coord.y) - 0.5)),
        ) * 0.07 * zoom_detail;
        // Weathering dust & micro-cracks so paved tactical roads sit naturally in every biome.
        let dust_tint = mix(vec3<f32>(0.40, 0.42, 0.44), pal.dirt_road * 0.78, 0.20);
        let crack = sstep(0.045, 0.0, abs(fbm2(world * 2.4 + vec2<f32>(3.7, 9.1)) - 0.5)) * 0.08 * zoom_detail;
        var concrete = dust_tint * (0.93 + n_fine * 0.11 - crack) - vec3<f32>(slab_seam);
        if (is_pad_interior) {
            // Weathered ferro-concrete base pad: subtle corner anchor rivets.
            let bolt = sstep(0.08, 0.025, length(abs(local - vec2<f32>(0.5)) - vec2<f32>(0.36))) * zoom_detail;
            concrete = mix(concrete, vec3<f32>(0.25, 0.27, 0.29), bolt * 0.45);
        } else {
            // Crisp weathered tactical roadway: muted center dash only along narrow linear road segments.
            let road_vert = (r_u || r_d) && !(r_l && r_r);
            let road_horiz = (r_l || r_r) && !(r_u && r_d);
            if (road_vert || road_horiz) {
                let axis_u = select(tile_coord.x, tile_coord.y, road_vert);
                let axis_v = select(local.y, local.x, road_vert);
                let dash = step(0.38, fract(axis_u * 1.4));
                let center_stripe = sstep(0.048, 0.01, abs(axis_v - 0.5))
                    * sstep(0.68, 0.88, p_road_w)
                    * dash
                    * zoom_detail;
                concrete = mix(concrete, vec3<f32>(0.66, 0.62, 0.46), center_stripe * 0.34);
            }
        }
        col = mix(col, pal.dirt_road * 0.58 + vec3<f32>(0.10, 0.10, 0.11), curb * 0.58);
        col = mix(col, concrete, paved_m * 0.88);
    }

    // 7. Strict `MegastructureCliff` (`code == 4`) 3D Rock Cliffs & Walkable High-Ground Plateaus!
    //    Walkable elevated tiles (`code != 4`, even `elev == 4`) NEVER render as rock walls so units
    //    NEVER drive through solid cliffs; diagonal cliffs smooth organically via 3x3 cliff density!
    let e00 = f32(t00.g);
    let e10 = f32(t10.g);
    let e01 = f32(t01.g);
    let e11 = f32(t11.g);
    let h_raw = bilerp4(e00, e10, e01, e11, s);

    let c00 = tile_cliff_density(t00);
    let c10 = tile_cliff_density(t10);
    let c01 = tile_cliff_density(t01);
    let c11 = tile_cliff_density(t11);
    let cliff_raw = bilerp4(c00, c10, c01, c11, s);
    let rock_wobble = clamp(
        (fbm2(world * 0.78) - 0.5) * 0.22 + (fbm2(world * 1.95 + vec2<f32>(7.3, 13.1)) - 0.5) * 0.08,
        -0.13,
        0.13,
    );
    let cliff_field = cliff_raw + rock_wobble;

    // Subtle sunlit highland lift on walkable elevated plateaus (`code != 4 && elev >= 3`), NEVER rock walls!
    if (cliff_raw < 0.42 && water_field < 0.46 && lava_field < 0.46) {
        let plateau_lift = sstep(2.4, 3.8, h_raw) * 0.055;
        col = col * (1.0 + plateau_lift);
    }

    // Directional SE cast drop-shadow + tight base contact AO strictly from real `MegastructureCliff` ridges!
    if (cliff_raw < 0.86) {
        let c_nw1 = sample_smooth_cliff(tile_coord - vec2<f32>(0.42, 0.48));
        let c_nw2 = sample_smooth_cliff(tile_coord - vec2<f32>(0.82, 0.94));
        let drop1 = sstep(0.14, 0.56, c_nw1 - cliff_raw);
        let drop2 = sstep(0.32, 0.78, c_nw2 - cliff_raw) * 0.55;
        let cast_sh = clamp(max(drop1, drop2), 0.0, 1.0);
        let cliff_contact_ao = sstep(0.30, 0.46, cliff_raw) * (1.0 - sstep(0.46, 0.60, cliff_raw)) * 0.22;
        col = col * (1.0 - clamp(cast_sh * 0.42 + cliff_contact_ao, 0.0, 0.50));
    }

    // Continuous central-difference cliff-density gradient (smooth organic 3D rock walls along diagonals!).
    let eps = 0.28;
    let c_e = sample_smooth_cliff(tile_coord + vec2<f32>(eps, 0.0));
    let c_w = sample_smooth_cliff(tile_coord - vec2<f32>(eps, 0.0));
    let c_s = sample_smooth_cliff(tile_coord + vec2<f32>(0.0, eps));
    let c_n = sample_smooth_cliff(tile_coord - vec2<f32>(0.0, eps));
    let dc_dx = (c_e - c_w) / (2.0 * eps);
    let dc_dy = (c_s - c_n) / (2.0 * eps);
    let slope_mag = length(vec2<f32>(dc_dx, dc_dy));
    // Light from NW (-0.72, -0.69): facing NW => cliff rises toward SE => positive (dc_dx, dc_dy)!
    let light_face = clamp(0.50 + (dc_dx * 0.72 + dc_dy * 0.69) * 0.92, 0.0, 1.0);

    // Rock cliff body & striated 3D wall face driven STRICTLY by `MegastructureCliff` density!
    if (cliff_field > 0.43) {
        let cliff_mask = sstep(0.45, 0.56, cliff_field);
        let wall_band = sstep(0.45, 0.58, cliff_field) * (1.0 - sstep(0.66, 0.86, cliff_field));
        let striation = fbm2(vec2<f32>(world.x * 4.2 + world.y * 0.6, world.y * 1.5));
        let ridged = 1.0 - abs(fbm2(world * 1.35) * 2.0 - 1.0);
        let strata = 0.5 + 0.5 * sin(cliff_field * 26.0 + n_med * 3.2);

        // Plateau rock cap texture.
        var rock_col = mix(pal.cliff_top * 0.86, pal.cliff_top * 1.12, n_med * 0.55 + ridged * 0.45);
        rock_col = rock_col + vec3<f32>((n_fine - 0.5) * 0.075);
        let fissure = sstep(0.05, 0.006, abs(striation - 0.44)) * sstep(0.36, 0.72, n_med);
        rock_col = rock_col * (1.0 - 0.23 * detail * fissure);

        // Continuous 3D cliff wall face with crisp sunlit NW rim bevel and dark striated SE face.
        let lit_wall = mix(
            pal.cliff_side * 0.90,
            pal.cliff_hi,
            clamp(light_face * 0.92 + striation * 0.22 - 0.10, 0.0, 1.0),
        );
        let banded_wall = lit_wall * (0.84 + strata * 0.18 + striation * 0.16);
        let rim_bevel = sstep(0.16, 0.68, slope_mag) * sstep(0.55, 0.92, light_face);

        var tier4_col = mix(
            rock_col,
            banded_wall,
            clamp(wall_band * 0.92 + sstep(0.22, 0.72, slope_mag) * 0.52, 0.0, 1.0),
        );
        tier4_col = mix(tier4_col, pal.cliff_hi, rim_bevel * 0.64);
        let se_wall = sstep(0.18, 0.66, slope_mag) * sstep(0.46, 0.08, light_face);
        tier4_col = mix(tier4_col, pal.cliff_side * 0.66, se_wall * 0.82);

        // Shallow, warm shelves have one low edge. Tall cliffs have a
        // recessed face and a narrow sunlit lip even in the strategic view.
        let soft_w = bilerp4(
            select(0.0, 1.0, t00.r == 4u && t00.g == 2u),
            select(0.0, 1.0, t10.r == 4u && t10.g == 2u),
            select(0.0, 1.0, t01.r == 4u && t01.g == 2u),
            select(0.0, 1.0, t11.r == 4u && t11.g == 2u), s);
        let soft = sstep(0.26, 0.62, soft_w);
        let shelf_col = mix(rock_col, pal.sand_a, 0.42) * (0.83 + light_face * 0.29);
        let scarp = sstep(0.09, 0.015, abs(cliff_field - 0.76)) * (0.35 + 0.65 * light_face);
        tier4_col = mix(tier4_col * 0.78, pal.cliff_hi, scarp);
        tier4_col = mix(tier4_col, shelf_col, soft * 0.92);

        // Tier-5 summit ridge crest strictly inside `code == 4 && elev >= 5` interiors.
        let s00 = select(0.0, 1.0, t00.r == 4u && t00.g >= 5u);
        let s10 = select(0.0, 1.0, t10.r == 4u && t10.g >= 5u);
        let s01 = select(0.0, 1.0, t01.r == 4u && t01.g >= 5u);
        let s11 = select(0.0, 1.0, t11.r == 4u && t11.g >= 5u);
        let summit_w = bilerp4(s00, s10, s01, s11, s) + rock_wobble * 0.75;
        if (summit_w > 0.36) {
            let peak_mask = sstep(0.40, 0.64, summit_w);
            let peak_ridge = 1.0 - abs(fbm2(vec2<f32>(world.x * 2.1 - world.y * 1.2, world.y * 2.1 + world.x * 1.1)) * 2.0 - 1.0);
            let facet_lit = clamp(light_face * 0.78 + (peak_ridge - 0.45) * 0.38 + 0.08, 0.0, 1.0);
            var peak_col = mix(pal.cliff_side * 0.76, pal.cliff_hi, facet_lit);
            let crest = sstep(0.62, 0.96, summit_w + (peak_ridge - 0.5) * 0.24);
            let fault = sstep(0.24, 0.05, peak_ridge);
            peak_col = mix(peak_col * 0.64, pal.peak_crest, crest * (0.55 + 0.42 * facet_lit));
            peak_col *= 1.0 - fault * 0.65;
            tier4_col = mix(tier4_col, peak_col, peak_mask);
        }

        col = mix(col, tier4_col, cliff_mask);
    }

    // 8. Bridge Cast Shadow onto Water / Lava directly SE of a Bridge tile.
    if (code != 7u) {
        let br_up = sample_tile(tile_i + vec2<i32>(0, -1)).r == 7u;
        let br_left = sample_tile(tile_i + vec2<i32>(-1, 0)).r == 7u;
        let br_ul = sample_tile(tile_i + vec2<i32>(-1, -1)).r == 7u;
        var br_sh = 0.0;
        if (br_up) { br_sh = max(br_sh, sstep(0.38, 0.0, local.y)); }
        if (br_left) { br_sh = max(br_sh, sstep(0.32, 0.0, local.x)); }
        if (br_ul) { br_sh = max(br_sh, sstep(0.34, 0.0, length(local))); }
        if (br_sh > 0.01) {
            col = col * (1.0 - br_sh * 0.42);
        }
    }

    // 9. Auto-Oriented Steel-Girder & Lava-Safe Basalt Bridges (code == 7):
    //    Uses precomputed connected-component medium (water vs lava), true span axis,
    //    EXACTLY ONE geometric centerline across wide multi-tile bridges, and outer guardrails!
    if (code == 7u) {
        let flags = center_t.a;
        let is_lava_bridge = (flags & 1u) != 0u;
        let is_vertical = (flags & 4u) != 0u;
        let center_mid = (flags & 8u) != 0u;
        let center_bot_edge = (flags & 16u) != 0u;
        let center_top_edge = (flags & 32u) != 0u;
        let top_edge_open = (flags & 64u) != 0u;
        let bot_edge_open = (flags & 128u) != 0u;

        let t_l = sample_tile(tile_i + vec2<i32>(-1, 0));
        let t_r = sample_tile(tile_i + vec2<i32>(1, 0));
        let t_u = sample_tile(tile_i + vec2<i32>(0, -1));
        let t_d = sample_tile(tile_i + vec2<i32>(0, 1));
        let n_l = t_l.r;
        let n_r = t_r.r;
        let n_u = t_u.r;
        let n_d = t_d.r;
        let l_hazard = tile_is_bridge_hazard(t_l);
        let r_hazard = tile_is_bridge_hazard(t_r);
        let u_hazard = tile_is_bridge_hazard(t_u);
        let d_hazard = tile_is_bridge_hazard(t_d);

        let is_stone_bridge = is_lava_bridge || biome_id == 1u || biome_id == 2u;
        let span_u = select(local.x, local.y, is_vertical); // along traffic direction
        let span_v = select(local.y, local.x, is_vertical); // across bridge width (0..1)

        // Deck surface: dark volcanic basalt viaduct over lava, sandstone in desert, steel over water.
        let deck_base = select(
            vec3<f32>(0.45, 0.49, 0.53),
            select(vec3<f32>(0.58, 0.48, 0.35), vec3<f32>(0.30, 0.27, 0.26), is_lava_bridge || biome_id == 2u),
            is_stone_bridge,
        );
        var deck = deck_base * (0.94 + n_fine * 0.10);
        let plank_seam = sstep(0.070, 0.0, abs(fract(span_u * 4.0) - 0.5)) * 0.12 * zoom_detail;
        let deck_plate = sstep(0.048, 0.0, abs(span_v - 0.5)) * 0.045 * zoom_detail;
        deck = deck - vec3<f32>(plank_seam + deck_plate);

        // Single clean dashed centerline strictly along the true geometric bridge axis!
        var center_dist = 10.0;
        if (center_mid) {
            center_dist = abs(span_v - 0.5);
        } else if (center_bot_edge) {
            center_dist = 1.0 - span_v;
        } else if (center_top_edge) {
            center_dist = span_v;
        }
        let dash = step(0.28, fract(span_u * 2.0));
        let center_line = sstep(0.042, 0.010, center_dist) * dash * zoom_detail;
        let stripe_col = select(vec3<f32>(0.78, 0.69, 0.40), vec3<f32>(0.86, 0.60, 0.24), is_lava_bridge);
        deck = mix(deck, stripe_col, center_line * 0.62);

        // Outer steel-girder truss rails or lava-safe basalt parapets ONLY along outer water/lava edges!
        var rail_d = 1.0;
        var nw_rail = 1.0;
        if (top_edge_open) {
            rail_d = min(rail_d, span_v);
            nw_rail = 1.10;
        }
        if (bot_edge_open) {
            if (1.0 - span_v < rail_d) {
                rail_d = 1.0 - span_v;
                nw_rail = 0.72;
            }
        }
        if (rail_d < 0.24) {
            let inner_sh = sstep(0.22, 0.12, rail_d);
            deck = deck * (1.0 - inner_sh * 0.26);
            let rail_outer = sstep(0.14, 0.10, rail_d);
            if (is_stone_bridge) {
                // Crenellated dark basalt / sandstone stone parapet blocks + pulsing magma under-glow!
                let block_seam = sstep(0.08, 0.0, abs(fract(span_u * 3.0) - 0.5));
                let parapet_base = select(vec3<f32>(0.44, 0.35, 0.24), vec3<f32>(0.19, 0.17, 0.17), is_lava_bridge || biome_id == 2u);
                let parapet_hi = parapet_base * 1.45 * nw_rail;
                var p_col = mix(parapet_base, parapet_hi, sstep(0.08, 0.02, rail_d) * 0.75);
                p_col = p_col * (1.0 - block_seam * 0.25);
                if (is_lava_bridge) {
                    let magma_pulse = 0.85 + 0.15 * sin(time * 2.8 + world.x * 1.1 + world.y * 0.9);
                    p_col = p_col + vec3<f32>(0.54, 0.17, 0.02) * sstep(0.12, 0.0, rail_d) * 0.72 * magma_pulse;
                }
                deck = mix(deck, p_col, rail_outer * 0.96);
            } else {
                // Riveted steel-girder X-truss guardrail + sunlit top flange.
                let truss_u = fract(span_u * 2.0);
                let diag_a = abs((rail_d / 0.13) - truss_u);
                let diag_b = abs((rail_d / 0.13) - (1.0 - truss_u));
                let cross_brace = sstep(0.17, 0.04, min(diag_a, diag_b)) * rail_outer;
                let top_chord = sstep(0.038, 0.008, abs(rail_d - 0.048));
                let girder_base = vec3<f32>(0.24, 0.27, 0.31);
                let girder_hi = vec3<f32>(0.68, 0.72, 0.76);
                var girder_col = mix(
                    girder_base,
                    girder_hi * nw_rail,
                    clamp(cross_brace * 0.58 + top_chord * 0.85, 0.0, 1.0),
                );
                let rivet = sstep(
                    0.12,
                    0.03,
                    length(vec2<f32>(fract(span_u * 4.0) - 0.5, (rail_d - 0.048) * 6.0)),
                ) * zoom_detail;
                girder_col = mix(girder_col, vec3<f32>(0.86, 0.89, 0.92), rivet * 0.45);
                deck = mix(deck, girder_col, rail_outer * 0.96);
            }
        }

        // Smooth tapered concrete / basalt abutment ramp where bridge connects to dry land.
        let start_land = select(!l_hazard && n_l != 7u, !u_hazard && n_u != 7u, is_vertical);
        let end_land = select(!r_hazard && n_r != 7u, !d_hazard && n_d != 7u, is_vertical);
        var abut = 0.0;
        var land_blend = 0.0;
        if (start_land) {
            abut = max(abut, sstep(0.28, 0.04, span_u));
            land_blend = max(land_blend, sstep(0.14, 0.0, span_u));
        }
        if (end_land) {
            abut = max(abut, sstep(0.72, 0.96, span_u));
            land_blend = max(land_blend, sstep(0.86, 1.0, span_u));
        }
        let abut_col = select(vec3<f32>(0.54, 0.53, 0.50), vec3<f32>(0.36, 0.31, 0.28), is_lava_bridge);
        deck = mix(deck, abut_col, abut * 0.50);
        deck = mix(deck, ground_col, land_blend * 0.30);

        col = deck;
    }

    // 10. Recessed Metallic/Mineral Resource Pool Socket (code == 8).
    if (code == 8u) {
        let p = local - vec2<f32>(0.5, 0.5);
        let d = length(p);
        let ang = safe_atan2(p.y, p.x);

        // Outer rocky/concrete berm blending into surrounding terrain.
        let outer_berm = sstep(0.50, 0.39, d);
        // Machined steel extractor mounting ring with 8 bolted anchor lugs.
        let steel_ring = sstep(0.44, 0.37, d) * sstep(0.26, 0.33, d);
        let lugs = sstep(0.46, 0.40, d) * sstep(0.32, 0.37, d) * step(0.45, cos(ang * 8.0));
        let rim_lit = clamp((-p.x - p.y) * 1.4 + 0.55, 0.0, 1.0);
        // Deep recessed circular shaft pit.
        let pit = sstep(0.32, 0.21, d);
        // Glowing mineral crystal/ore core pulsing gently at center.
        let pulse = 0.88 + 0.12 * sin(time * 2.2 + world.x * 0.7 + world.y * 0.5);
        let crystal = sstep(0.24, 0.05, d) * (0.68 + 0.32 * sin(ang * 6.0 + n_fine * 4.0) * 0.5 + 0.16);
        let core_hot = sstep(0.13, 0.02, d);

        col = mix(col, vec3<f32>(0.055, 0.076, 0.10), outer_berm * 0.92);
        let ring_col = mix(vec3<f32>(0.14, 0.18, 0.22), vec3<f32>(0.84, 0.90, 0.94), rim_lit);
        col = mix(col, ring_col, clamp(steel_ring * 0.92 + lugs * 0.75, 0.0, 1.0));
        col = mix(col, vec3<f32>(0.018, 0.04, 0.065), pit * 0.98);
        let mineral_col = mix(vec3<f32>(0.04, 0.72, 0.56), vec3<f32>(0.62, 1.0, 0.86), core_hot) * pulse;
        col = mix(col, mineral_col, clamp(crystal * 0.98 + core_hot * 0.45, 0.0, 1.0));
        let rim_dist = abs(d - 0.298);
        let rim = sstep(0.068 - 0.022 * zoom_detail, 0.012, rim_dist);
        let halo = sstep(0.155, 0.02, rim_dist);
        col = mix(col, vec3<f32>(0.10, 1.0, 0.77), rim * pulse);
        col += vec3<f32>(0.015, 0.20, 0.17) * halo * pulse;
    }

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
