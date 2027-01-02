// Unified instanced cyberpunk 2D SDF renderer shader.
// Renders all 17 procedural ChassisShapes, independent rotating multi-barrels,
// plasma/railgun/laser/ion/missile ordnance, hex energy shields, thermonuclear shockwaves,
// Smart-Path dashed flank ghost lines, AA threat rings, selection brackets, status bars,
// radar blips, and Supreme Commander-style Strategic Zoom tactical icons.

struct FrameUniforms {
    camera: vec4<f32>,        // center.x, center.y, zoom, strategic_blend
    viewport_time: vec4<f32>, // vp_w, vp_h, time_secs, fx_intensity
    map_info: vec4<f32>,
    fog_info: vec4<f32>,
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
@group(0) @binding(1) var unit_atlas_tex: texture_2d<f32>;
@group(0) @binding(2) var unit_atlas_sampler: sampler;
@group(0) @binding(3) var prop_atlas_tex: texture_2d<f32>;

struct InstanceIn {
    @location(0) transform: vec4<f32>,     // world_x, world_y, half_w, half_h
    @location(1) rot_kind: vec4<f32>,      // cos_a, sin_a, kind, subkind
    @location(2) color_primary: vec4<f32>, // rgba
    @location(3) color_accent: vec4<f32>,  // rgba
    @location(4) params: vec4<f32>,        // per-kind params
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) rot_kind: vec4<f32>,
    @location(2) @interpolate(flat) color_primary: vec4<f32>,
    @location(3) @interpolate(flat) color_accent: vec4<f32>,
    @location(4) @interpolate(flat) params: vec4<f32>,
    @location(5) @interpolate(flat) half_extents: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) v_idx: u32, inst: InstanceIn) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let c = corners[v_idx];
    let local_world = c * inst.transform.zw;
    let cos_a = inst.rot_kind.x;
    let sin_a = inst.rot_kind.y;
    let rotated = vec2<f32>(
        local_world.x * cos_a - local_world.y * sin_a,
        local_world.x * sin_a + local_world.y * cos_a,
    );
    let world = inst.transform.xy + rotated;

    let vp = u.viewport_time.xy;
    let zoom = max(u.camera.z, 0.25);
    let ndc_x = (world.x - u.camera.x) * zoom / (vp.x * 0.5);
    let ndc_y = -(world.y - u.camera.y) * zoom / (vp.y * 0.5);

    var out: VsOut;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.local = c;
    out.rot_kind = inst.rot_kind;
    out.color_primary = inst.color_primary;
    out.color_accent = inst.color_accent;
    out.params = inst.params;
    out.half_extents = inst.transform.zw;
    return out;
}

// ---------- Analytic 2D SDF Helpers ----------

fn sstep(a: f32, b: f32, x: f32) -> f32 {
    let denom = select(b - a, 1e-6, abs(b - a) < 1e-6);
    let t = clamp((x - a) / denom, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn sq(x: f32) -> f32 {
    return x * x;
}

fn safe_atan2(y: f32, x: f32) -> f32 {
    let near_zero = abs(x) < 1e-6 && abs(y) < 1e-6;
    return select(atan2(y, select(x, 1.0, near_zero)), 0.0, near_zero);
}

fn sd_box(p: vec2<f32>, b: vec2<f32>) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);
}

fn sd_rounded_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    return sd_box(p, b - vec2<f32>(r)) - r;
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
    return length(pa - ba * h);
}

fn sd_hex(p_in: vec2<f32>, r: f32) -> f32 {
    let k = vec3<f32>(-0.8660254, 0.5, 0.57735027);
    var p = abs(p_in);
    p = p - 2.0 * min(dot(k.xy, p), 0.0) * k.xy;
    p = p - vec2<f32>(clamp(p.x, -k.z * r, k.z * r), r);
    return length(p) * sign(p.y);
}

fn sd_diamond(p: vec2<f32>, r: f32) -> f32 {
    return (abs(p.x) + abs(p.y) - r) * 0.70710678;
}

fn sd_oct(p_in: vec2<f32>, r: f32) -> f32 {
    let p = abs(p_in);
    let m = (p.x + p.y - r) * 0.70710678;
    let b = max(p.x, p.y) - r * 0.78;
    return max(m, b);
}

// ---------- Bespoke 2048x2048 Cyberpunk Unit & Turret Atlas Sampling ----------

// Use analytic gradients in the sprite's own axes. These stay constant during
// rotation and inside divergent material branches, including recoil and shadow taps.
fn sample_tile(tex: texture_2d<f32>, grid: u32, in: VsOut, tile: u32, p: vec2<f32>) -> vec4<f32> {
    let origin = vec2<f32>(f32(tile % grid), f32(tile / grid));
    let delta = 0.5 / (max(in.half_extents, vec2<f32>(0.0001)) * max(u.camera.z, 0.25));
    // One screen pixel spans at least half a texel at the coarser trilinear
    // level. Cap the inset at half a texel of the last (8x8) tile.
    let inset = clamp(max(delta.x, delta.y), 1.0 / 128.0, 0.5 / 8.0);
    let local_uv = clamp(p * 0.5 + 0.5, vec2<f32>(inset), vec2<f32>(1.0 - inset));
    let uv = (origin + local_uv) / f32(grid);
    let grad = delta / f32(grid);
    return textureSampleGrad(tex, unit_atlas_sampler, uv, vec2<f32>(grad.x, 0.0), vec2<f32>(0.0, grad.y));
}

fn sample_atlas_tile(in: VsOut, local_p: vec2<f32>, tile_idx: u32) -> vec4<f32> {
    return sample_tile(unit_atlas_tex, 16u, in, tile_idx, local_p);
}

fn shade_map_prop(in: VsOut) -> vec4<f32> {
    // Dedicated felled-tree log + splintered stump silhouette (`params.z > 0.5`).
    if (in.params.z > 0.5) {
        let p = in.local;
        let stump_d = length(vec2<f32>((p.x + 0.72) * 1.9, p.y * 1.55));
        let log_d = sd_rounded_box(p - vec2<f32>(0.10, 0.0), vec2<f32>(0.76, 0.42), 0.24);
        let sh_d = sd_rounded_box(p - vec2<f32>(0.16, 0.14), vec2<f32>(0.78, 0.44), 0.26);
        let stump_m = sstep(0.36, 0.24, stump_d);
        let log_m = sstep(0.06, -0.04, log_d);
        let sh_m = sstep(0.14, -0.04, sh_d) * 0.42;
        let body_m = max(log_m, stump_m);
        let alpha = max(body_m, sh_m) * in.color_primary.a;
        if (alpha <= 0.012) {
            discard;
        }
        let bark_grain = 0.84 + 0.16 * sin(p.x * 16.0 + sin(p.y * 11.0) * 1.4);
        let cyl_lit = clamp(0.62 - p.y * 0.58, 0.28, 1.05);
        let bark_base = vec3<f32>(0.42, 0.30, 0.20) * bark_grain * cyl_lit;
        let cut_face = sstep(0.22, 0.06, stump_d);
        let stump_col = mix(vec3<f32>(0.36, 0.25, 0.16), vec3<f32>(0.74, 0.58, 0.38), cut_face);
        var wood = mix(bark_base, stump_col, stump_m * (1.0 - log_m * 0.5));
        wood = mix(vec3<f32>(0.02, 0.03, 0.04), wood, body_m);
        return vec4<f32>(clamp(wood, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
    }
    let tile_idx = u32(round(clamp(in.rot_kind.w, 0.0, 63.0)));
    let texel = sample_tile(prop_atlas_tex, 8u, in, tile_idx, in.local);
    let alpha = texel.a * in.color_primary.a;
    if (alpha <= 0.012) {
        discard;
    }
    let col = clamp(texel.rgb * in.color_primary.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(col, alpha);
}

fn unpack_sig_rgb(packed: f32) -> vec3<f32> {
    let p_rgb = u32(round(clamp(packed, 0.0, 16777215.0)));
    return vec3<f32>(
        f32((p_rgb >> 16u) & 255u) / 255.0,
        f32((p_rgb >> 8u) & 255u) / 255.0,
        f32(p_rgb & 255u) / 255.0,
    );
}

fn shade_cyber_metallic(
    base_gunmetal: vec3<f32>,
    team_neon: vec3<f32>,
    sig_neon: vec3<f32>,
    texel: vec4<f32>,
    pulse: f32,
    emissive_boost: f32,
) -> vec3<f32> {
    let metal_luma = texel.r;
    let team_mask = texel.g;
    let sig_mask = texel.b;

    // Keep these transfer curves aligned with shade_cyber_metallic_cpu and HUD thumbnails.
    let shadow = base_gunmetal * 0.16 + vec3<f32>(0.006,0.009,0.021);
    let face = base_gunmetal * 0.82 + vec3<f32>(0.17,0.20,0.25);
    var col = mix(shadow,face,sstep(0.08,0.58,metal_luma));
    col = mix(col,vec3<f32>(0.87,0.90,0.92),sstep(0.57,1.0,metal_luma));
    let lacquer = team_neon * (0.24+metal_luma*0.92) + vec3<f32>(0.53,0.61,0.71)*sstep(0.58,1.0,metal_luma)*0.43;
    col = mix(col,lacquer,team_mask);
    let glass = mix(sig_neon*(0.44+0.55*pulse*emissive_boost),vec3<f32>(1.0),sstep(0.79,1.0,sig_mask)*0.42);
    return clamp(mix(col,glass,sig_mask),vec3<f32>(0.0),vec3<f32>(1.0));
}

fn shade_unit_hull(in: VsOut) -> vec4<f32> {
    let p = in.local;
    let tile_idx = u32(round(clamp(in.rot_kind.w, 0.0, 255.0)));
    let texel = sample_atlas_tile(in, p, tile_idx);
    if (texel.a <= 0.015) {
        discard;
    }

    let sig_rgb = unpack_sig_rgb(in.params.x);
    let build_frac = in.params.y;
    let is_submerged = in.params.z < 0.0;
    let emissive_boost = clamp(abs(in.params.z), 0.85, 1.55);
    let bank_angle = clamp(in.params.w, -1.0, 1.0);
    let time = u.viewport_time.z;
    let pulse = 0.90 + 0.10 * sin(time * 4.0 + f32(tile_idx) * 0.7);

    var col = shade_cyber_metallic(
        in.color_primary.rgb,
        in.color_accent.rgb,
        sig_rgb,
        texel,
        pulse,
        emissive_boost,
    );

    // Packed by hull_motion in batch.rs. The silhouette stays fixed while the mechanisms run.
    let word = u32(round(in.color_accent.a));
    let drive = word & 7u;
    let throttle = f32((word >> 3u) & 15u) / 15.0;
    let wear = f32((word >> 7u) & 15u) / 15.0;
    let progress = f32(word >> 11u) / 31.0;
    let flank = abs(p.y);
    if (drive == 1u && throttle > 0.0) {
        let track = sstep(0.32,0.5,flank)*(1.0-sstep(0.19,0.43,texel.r))*(1.0-texel.g);
        let shoe = sstep(0.28,0.48,abs(fract(p.x*9.0+time*4.0)-0.5));
        col += vec3<f32>(0.22,0.25,0.28)*track*shoe*throttle;
    } else if (drive >= 2u && drive <= 4u) {
        let wave = 0.5 + 0.5*sin(p.x*13.0+flank*6.0+time*select(8.0,18.0,drive==2u));
        let boost = select(sstep(-0.16,-0.78,p.x)*0.42,flank*0.18,drive==3u);
        col += sig_rgb*boost*wave*(0.28+throttle)*(texel.g+texel.b);
    } else if (drive == 5u || drive == 6u) {
        let angle = time*select(1.65,2.6,drive==5u);
        let axis = vec2<f32>(cos(angle),sin(angle));
        let axial = dot(p,axis);
        let across = dot(p,vec2<f32>(-axis.y,axis.x));
        let radius = length(p);
        if (drive == 5u) {
            let teeth = sstep(0.12,0.19,radius)*sstep(0.31,0.28,radius)*sstep(0.05,0.018,min(abs(axial),abs(across)));
            col = mix(col,vec3<f32>(0.76,0.82,0.89),teeth*0.85);
        } else {
            let sweep = sstep(0.02,0.14,axial)*sstep(-0.26,0.0,across)*sstep(0.04,0.0,across);
            col += sig_rgb*sweep*sstep(0.52,0.36,radius)*0.78;
        }
    } else if (drive == 7u) {
        col += sig_rgb*throttle*texel.b*sstep(0.35,0.58,flank)*0.45;
    }
    if (progress > 0.0) {
        let seam = abs(p.x-1.48*progress+0.74);
        let head = sstep(0.07,0.014,seam);
        col += vec3<f32>(0.54,0.95,1.0)*head*(0.4+0.21*sin(time*16.0+p.y*14.0));
    }
    // Abrasion, localized burns, a branching split and finally exposed hot metal.
    // All scars stay in hull space. Only the exposed core flickers.
    if (wear > 0.0) {
        let burn = sstep(0.12, 0.55, wear);
        let split = sstep(0.40, 0.78, wear);
        let grit = 0.032 * sin(p.x * 37.0 + p.y * 17.0) * sin(p.y * 43.0 - p.x * 8.0);
        let pit = length(p - vec2<f32>(-0.38, 0.18)) + grit;
        let flank_hit = length(p - vec2<f32>(0.26, -0.35)) - grit;
        let soot = max(sstep(0.16 + 0.33 * wear, 0.04, pit) * burn,
                       sstep(0.36, 0.05, flank_hit) * split);
        col *= (1.0 - wear * 0.32) * (1.0 - 0.78 * soot);
        if (split > 0.0) {
            let a = vec2<f32>(-0.38, 0.18);
            let b = vec2<f32>(-0.08, -0.10);
            let c = vec2<f32>(0.16, -0.04);
            let gap = min(min(sd_segment(p, a, b), sd_segment(p, b, c)),
                          min(sd_segment(p, c, vec2<f32>(0.26, -0.35)), sd_segment(p, a, vec2<f32>(-0.54, 0.53)))) + grit * 0.48;
            col *= 1.0 - sstep(0.075, 0.01, gap) * split * 0.95;
            let glow = max(sstep(0.035, 0.0, gap), sstep(0.105, 0.02, pit));
            let heat = sstep(0.68, 0.98, wear) * glow * (0.7 + 0.2 * sin(time * 12.0 + p.x * 28.0));
            col = mix(col, vec3<f32>(1.0, 0.28, 0.045), heat);
        }
    }

    // Fixed-wing aircraft 3D roll lighting: raised wing catches NW sun, dipped wing shades darker.
    if (abs(bank_angle) > 0.02) {
        let wing_tilt = clamp(-p.y * bank_angle * 0.65, -0.26, 0.24);
        col = col * (1.0 + wing_tilt) + vec3<f32>(0.05, 0.06, 0.08) * max(wing_tilt, 0.0);
    }

    // Cool underwater depth refraction tint when submerged (Submarine / Heavy Sub / Nautilus).
    if (is_submerged) {
        let caustic = 0.5 + 0.5 * sin(p.x * 10.0 + p.y * 8.0 + time * 3.2);
        let deep_teal = vec3<f32>(0.05, 0.30, 0.44) + vec3<f32>(0.04, 0.14, 0.18) * caustic;
        col = mix(col, deep_teal, 0.52);
    }

    // The active weld passes from foundation to roof as build progress advances.
    if (build_frac < 0.99) {
        let front = p.y + build_frac*2.0 - 1.0;
        let grid = sstep(0.41,0.49,abs(fract(p.y*10.0+time)-0.5));
        let blueprint = in.color_accent.rgb*(0.29+grid*0.41+texel.r*0.32);
        col = mix(blueprint,col,sstep(-0.015,0.015,front));
        col += vec3<f32>(0.63,0.96,1.0)*sstep(0.065,0.0,abs(front));
    }

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), texel.a * in.color_primary.a);
}

fn shade_fog_ghost(in: VsOut) -> vec4<f32> {
    let p = in.local;
    let tile_idx = u32(round(clamp(in.rot_kind.w, 0.0, 255.0)));
    let texel = sample_atlas_tile(in, p, tile_idx);
    if (texel.a <= 0.015) {
        discard;
    }

    // Desaturated monochrome structural luminance from the actual building hull sprite.
    let luma = clamp(texel.r * 0.72 + texel.g * 0.22 + texel.b * 0.16, 0.0, 1.0);
    let slate_dark = vec3<f32>(0.10, 0.17, 0.24);
    let cyan_holo = vec3<f32>(0.42, 0.72, 0.86);
    var col = mix(slate_dark, cyan_holo, sstep(0.08, 0.88, luma));

    // Subtle desaturated owning-team tint along trim channels.
    let muted_team = mix(vec3<f32>(0.45, 0.68, 0.80), in.color_accent.rgb, 0.42);
    col = mix(col, muted_team, clamp(texel.g * 0.55, 0.0, 0.55));

    // Crisp cool cyan hologram wireframe edge highlight + subtle static intel scanlines.
    let edge_wire = sstep(0.92, 0.35, texel.a) * sstep(0.05, 0.28, texel.a);
    let scan = 0.5 + 0.5 * sin(p.y * 28.0);
    let holo_wire = vec3<f32>(0.55, 0.88, 0.98);
    col = mix(col, holo_wire, clamp(edge_wire * 0.65 + scan * 0.08, 0.0, 0.85));

    var alpha = texel.a * in.color_primary.a;
    // Under-construction remembered structures display dashed blueprint wireframe bands.
    if (in.params.x < 0.5) {
        let construct_band = step(0.42, fract(p.y * 8.0));
        col = mix(col, holo_wire, construct_band * 0.28);
        alpha = alpha * (0.68 + 0.32 * construct_band);
    }

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(alpha, 0.0, 1.0));
}

fn shade_rotor(in: VsOut) -> vec4<f32> {
    let p = in.local;
    let d = length(p);
    if (d > 1.0) {
        discard;
    }
    // Subtle motion-blurred swept rotor disc + outer tip ring.
    let disc = sstep(0.96, 0.76, d) * 0.10;
    let tip_ring = sstep(0.038, 0.008, abs(d - 0.89)) * 0.26;

    // Four crisp dark gunmetal rotor blades + trailing motion blur sweep.
    let blade_p = p + vec2<f32>(-p.y,p.x)*sstep(0.47,0.92,d)*0.12;
    let blade_h = sstep(0.025, -0.015, sd_box(blade_p, vec2<f32>(0.90, 0.042)));
    let blade_v = sstep(0.025, -0.015, sd_box(blade_p, vec2<f32>(0.042, 0.90)));
    let blade = max(blade_h, blade_v);
    let ang = safe_atan2(p.y, p.x);
    let streak = pow(max(0.0, cos(ang * 4.0 - 0.35)), 6.0) * sstep(0.94, 0.16, d) * 0.28;

    // Bright neon blade tips & glowing central rotor hub.
    let neon_tip = blade * sstep(0.68, 0.78, d);
    let hub = sstep(0.16, 0.10, d);
    let hub_glow = sstep(0.09, 0.03, d);

    let alpha = clamp(max(max(blade * 0.88, max(disc + streak, tip_ring)), hub), 0.0, 0.95) * in.color_primary.a;
    if (alpha <= 0.01) {
        discard;
    }
    var col = mix(in.color_primary.rgb, vec3<f32>(0.34, 0.42, 0.52), hub * 0.65 + blade * 0.22);
    col = mix(col, in.color_accent.rgb, clamp(neon_tip + tip_ring * 0.85 + hub_glow * 0.9, 0.0, 1.0));
    col = mix(col, vec3<f32>(1.0, 1.0, 1.0), clamp(neon_tip * 0.35 + hub_glow * 0.5, 0.0, 1.0));
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}

fn shade_wreck(in: VsOut) -> vec4<f32> {
    let p = in.local;
    let tile_idx = u32(round(clamp(in.rot_kind.w, 0.0, 255.0)));
    let texel = sample_atlas_tile(in, p, tile_idx);
    if (texel.a <= 0.02) {
        discard;
    }
    let crack = sstep(0.08, 0.0, abs(sin(p.x * 7.0 + p.y * 5.0) * 0.18 + p.y - 0.1));
    let ember = max(crack, (texel.g + texel.b) * 0.35) * in.params.x * (0.65 + 0.35 * sin(in.params.y * 4.5 + p.x * 6.0));
    let charred = in.color_primary.rgb * (0.55 + texel.r * 0.65);
    let col = mix(charred, in.color_accent.rgb, clamp(ember, 0.0, 1.0));
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), texel.a * in.color_primary.a);
}

fn shade_turret(in: VsOut) -> vec4<f32> {
    let p = in.local;
    let tile_idx = u32(round(clamp(in.rot_kind.w, 0.0, 255.0)));
    let sig_rgb = unpack_sig_rgb(in.params.x);
    let tip_x = clamp(in.params.y, 0.35, 0.94);
    let recoil = in.params.z * 0.14;
    let muzzle_flash = in.params.w;

    // Shift sample coordinate along +X to visually kick the turret back during firing recoil.
    let sample_p = vec2<f32>(p.x + recoil * sstep(0.0,0.34,p.x), p.y);
    var texel = vec4<f32>(0.0);
    if (abs(sample_p.x) <= 1.0 && abs(sample_p.y) <= 1.0) {
        texel = sample_atlas_tile(in, sample_p, tile_idx);
    }

    // Optional blazing muzzle flash star at bespoke barrel tip!
    var flash = 0.0;
    if (muzzle_flash > 0.01) {
        let mp = p - vec2<f32>(tip_x - recoil + 0.04, 0.0);
        let m_dist = length(mp);
        let core_f = exp(-m_dist * 9.5) * muzzle_flash;
        let spike = exp(-abs(mp.y) * 18.0 - max(0.0, -mp.x) * 14.0 - abs(mp.x) * 4.5) * muzzle_flash;
        flash = clamp(core_f + spike * 0.85, 0.0, 1.0);
    }

    let alpha = max(texel.a * in.color_primary.a, flash * in.color_accent.a);
    if (alpha <= 0.01) {
        discard;
    }

    let pulse = 0.92 + 0.08 * sin(u.viewport_time.z * 5.0 + f32(tile_idx));
    var col = shade_cyber_metallic(
        in.color_primary.rgb * 0.78,
        in.color_accent.rgb,
        sig_rgb,
        texel,
        pulse,
        1.22,
    );
    col += vec3<f32>(1.0,0.37,0.08)*texel.b*sstep(0.06,0.42,p.x)*clamp(in.params.z*1.6 + muzzle_flash*0.6,0.0,1.0);
    col = mix(col, mix(in.color_accent.rgb, vec3<f32>(1.0, 1.0, 1.0), 0.72), flash);

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}

fn hash11(n: f32) -> f32 {
    return fract(sin(n * 127.1 + 311.7) * 43758.5453);
}

fn shade_shadow_glow(in: VsOut) -> vec4<f32> {
    let p = in.local;
    let sub = u32(round(in.rot_kind.w));
    let d = length(p);
    if (sub == 0u) {
        // Silhouette-accurate soft directional SE drop shadow (air height offset & ground contact).
        if (in.params.y >= 0.0) {
            let tile_idx = u32(round(clamp(in.params.y, 0.0, 255.0)));
            let soft = clamp(in.params.z, 0.018, 0.11);
            let is_air = in.params.w > 0.5;
            let a0 = sample_atlas_tile(in, p, tile_idx).a;
            let a1 = sample_atlas_tile(in, p + vec2<f32>(soft, soft), tile_idx).a;
            let a2 = sample_atlas_tile(in, p + vec2<f32>(-soft, soft), tile_idx).a;
            let a3 = sample_atlas_tile(in, p + vec2<f32>(soft, -soft), tile_idx).a;
            let a4 = sample_atlas_tile(in, p + vec2<f32>(-soft, -soft), tile_idx).a;
            let sil = a0 * 0.36 + (a1 + a2 + a3 + a4) * 0.16;
            let edge_fade = sstep(1.0, 0.86, max(abs(p.x), abs(p.y)));
            let contact = select(sstep(0.92, 0.24, d) * 0.32, 0.0, is_air);
            let a = clamp(max(sil * select(0.92, 1.0, is_air), contact), 0.0, 1.0)
                * edge_fade
                * in.color_primary.a;
            if (a <= 0.004) {
                discard;
            }
            return vec4<f32>(in.color_primary.rgb, a);
        }
        // Fallback soft elliptical shadow (parabolic artillery shells).
        let a = sstep(1.0, 0.22, d) * in.color_primary.a;
        return vec4<f32>(in.color_primary.rgb, a);
    } else if (sub == 1u) {
        // Hover pulse ring: animated concentric neon glow beneath hovercraft.
        let pulse = 0.5 + 0.5 * sin(in.params.x * 5.0 - d * 8.0);
        let ring = sstep(0.18, 0.02, abs(d - 0.68)) * (0.65 + 0.35 * pulse);
        let glow = exp(-d * 2.8) * 0.45;
        let a = clamp(ring + glow, 0.0, 1.0) * in.color_primary.a;
        return vec4<f32>(mix(in.color_primary.rgb, in.color_accent.rgb, ring * 0.45), a);
    } else if (sub == 2u) {
        // Scorch decal: dark blast crater + faint glowing embers.
        let a = sstep(1.0, 0.18, d) * in.color_primary.a;
        let ember = sstep(0.55, 0.15, d) * in.params.x * 0.32;
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, ember);
        return vec4<f32>(col, a);
    } else if (sub == 3u) {
        // Engine exhaust / contrail / afterburner plume (+X is toward unit rear, -X trails away).
        let along = clamp((p.x + 1.0) * 0.5, 0.0, 1.0);
        let is_ab = in.params.y > 0.5;
        let width_profile = mix(0.22, select(0.85, 0.94, is_ab), along);
        let cross = abs(p.y) / max(width_profile, 0.05);
        var plume = sstep(1.0, 0.0, cross) * pow(along, select(1.4, 1.05, is_ab));
        var core = sstep(0.48, 0.0, cross) * pow(along, select(3.0, 1.8, is_ab));
        if (is_ab) {
            let shock_d = pow(max(0.0, sin((along * 18.0) - in.params.x * 24.0)), 4.0) * sstep(0.55, 0.0, cross);
            core = clamp(core + shock_d * 0.72 * along, 0.0, 1.0);
            plume = clamp(plume + shock_d * 0.35, 0.0, 1.0);
        }
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, core);
        return vec4<f32>(col, plume * in.color_primary.a);
    } else if (sub == 5u) {
        // V-shaped frothy white/cyan water foam wake trailing behind moving naval/hover/amphibious units!
        let t = clamp((1.0 - p.x) * 0.5, 0.0, 1.0); // 0 near ship, 1 at trailing tail
        let arm_y = 0.14 + t * 0.76;
        let d_arm = abs(abs(p.y) - arm_y);
        let ripple = 0.65 + 0.35 * sin(t * 22.0 - in.params.x * 8.5 + abs(p.y) * 7.0);
        let v_foam = sstep(0.22, 0.02, d_arm) * (1.0 - t * 0.85) * ripple;
        let inner_wash = sstep(arm_y, 0.0, abs(p.y)) * (0.28 + 0.25 * sin(t * 28.0 - in.params.x * 10.0)) * (1.0 - t);
        let bow_fade = sstep(0.0, 0.10, t);
        let alpha = clamp((v_foam * 0.92 + inner_wash * 0.52) * bow_fade, 0.0, 0.92) * in.color_primary.a;
        if (alpha <= 0.01) {
            discard;
        }
        let col = mix(in.color_accent.rgb, in.color_primary.rgb, clamp(v_foam * 0.85, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    } else if (sub == 6u) {
        // Expanding circular concentric submerge dive ripples (Submarine / Heavy Sub / Nautilus)!
        if (d > 1.0) {
            discard;
        }
        let time = in.params.x;
        let seed = in.params.y;
        let p1 = fract(time * 0.62 + seed);
        let p2 = fract(time * 0.62 + seed + 0.5);
        let r1 = mix(0.20, 0.95, p1);
        let r2 = mix(0.20, 0.95, p2);
        let ring1 = sstep(0.075, 0.015, abs(d - r1)) * (1.0 - p1);
        let ring2 = sstep(0.075, 0.015, abs(d - r2)) * (1.0 - p2);
        let inner_tint = sstep(0.60, 0.12, d) * 0.18;
        let alpha = clamp((ring1 + ring2) * 0.95 + inner_tint, 0.0, 0.92) * in.color_primary.a;
        if (alpha <= 0.01) {
            discard;
        }
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(ring1 + ring2, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    } else if (sub == 7u) {
        // Articulated mechanical walking stride legs + glowing neon footstep pads (Mechs & Spiders)!
        let phase = in.params.x;
        let leg_pairs = u32(round(clamp(in.params.y, 1.0, 3.0)));
        let amp = in.params.z;

        var leg_mask = 0.0;
        var foot_glow = 0.0;
        var metal_shade = 0.0;

        for (var i = 0u; i < 3u; i = i + 1u) {
            if (i < leg_pairs) {
                let anchor_x = select(
                    (f32(i) - 1.0) * 0.42,
                    0.0,
                    leg_pairs == 1u,
                );
                let pair_off = f32(i) * 2.0943951;
                for (var s = 0u; s < 2u; s = s + 1u) {
                    let side = select(-1.0, 1.0, s == 1u);
                    let leg_ph = phase + pair_off + select(0.0, 3.14159265, s == 1u);
                    let stride_x = sin(leg_ph) * 0.34 * amp;
                    let stride_y = side * (0.76 + 0.10 * cos(leg_ph) * amp);
                    let hip = vec2<f32>(anchor_x * 0.65, side * 0.22);
                    let lift = max(0.0,-cos(leg_ph))*amp;
                    let knee = vec2<f32>(anchor_x + stride_x * 0.55 - 0.085*lift, side * (0.54-0.1*lift));
                    let foot = vec2<f32>(anchor_x + stride_x, stride_y);

                    let d1 = sd_segment(p, hip, knee) - 0.068;
                    let d2 = sd_segment(p, knee, foot) - 0.056;
                    let joint = length(p-knee)-0.084;
                    let boot = sd_box(p-foot,vec2<f32>(0.102,0.058));
                    let d_leg = min(min(d1,d2),min(joint,boot));
                    let m = sstep(0.03, -0.015, d_leg);
                    leg_mask = max(leg_mask, m);
                    metal_shade = max(metal_shade, sstep(0.015, -0.045, d_leg));

                    let d_foot = length(p - foot);
                    let planted = 0.55 + 0.45 * max(0.0, cos(leg_ph));
                    let pad = sstep(0.08,0.02,d_foot)*planted;
                    let ring = sstep(0.04, 0.008, abs(d_foot - 0.15)) * planted * 0.45 * amp;
                    foot_glow = max(foot_glow, max(pad, ring));
                }
            }
        }
        let alpha = clamp(max(leg_mask * in.color_primary.a, foot_glow * in.color_accent.a), 0.0, 1.0);
        if (alpha <= 0.01) {
            discard;
        }
        var col = mix(in.color_primary.rgb * 0.55, in.color_primary.rgb * 1.45, metal_shade);
        col = mix(col, in.color_accent.rgb, clamp(foot_glow * 0.92, 0.0, 1.0));
        col = mix(col, vec3<f32>(1.0, 1.0, 1.0), clamp(foot_glow * 0.38, 0.0, 1.0));
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
    } else if (sub == 8u) {
        // Deployed stabilizer legs + fortified shield anchor ring (Mobile Turret, Support Hovertank)!
        if (d > 1.0) {
            discard;
        }
        let time = in.params.x;
        let ap = abs(p);
        let leg = sstep(0.03, -0.01, sd_segment(ap, vec2<f32>(0.36, 0.36), vec2<f32>(0.84, 0.84)) - 0.065);
        let pad = sstep(0.13, 0.04, length(ap - vec2<f32>(0.84, 0.84)));
        let ang = safe_atan2(p.y, p.x);
        let dashes = step(0.28, fract(ang / 6.2831853 * 12.0 + time * 0.25));
        let ring = sstep(0.055, 0.012, abs(d - 0.90)) * (0.45 + 0.55 * dashes);
        let alpha = clamp(max(max(leg * 0.90, pad), ring * 0.85), 0.0, 0.95) * in.color_primary.a;
        if (alpha <= 0.01) {
            discard;
        }
        var col = mix(vec3<f32>(0.18, 0.22, 0.28), in.color_primary.rgb, clamp(ring + pad * 0.4, 0.0, 1.0));
        col = mix(col, in.color_accent.rgb, clamp(pad * 0.9, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    } else if (sub == 9u) {
        // Rising translucent wreck smoke + flickering smoldering orange embers!
        let time = in.params.y;
        let seed = in.params.z;
        var smoke = 0.0;
        var embers = 0.0;
        for (var i = 0u; i < 3u; i = i + 1u) {
            let fi = f32(i);
            let cyc = fract(time * 0.34 + seed + fi * 0.333);
            let c = vec2<f32>(sin(cyc * 5.2 + fi * 2.1) * 0.22, 0.42 - cyc * 1.12);
            let r = mix(0.26, 0.58, cyc);
            smoke = max(smoke, sstep(r, r * 0.25, length(p - c)) * (1.0 - cyc) * 0.72);
            let ec = c + vec2<f32>(cos(time * 4.0 + fi * 3.7) * 0.14, 0.18);
            embers = max(embers, exp(-length(p - ec) * 14.0) * (1.0 - cyc));
        }
        let alpha = clamp(smoke * in.color_primary.a + embers * in.color_accent.a, 0.0, 0.90);
        if (alpha <= 0.01) {
            discard;
        }
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(embers * 1.4, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    } else if (sub == 10u) {
        // SUB_STRUCTURE_PULSE (10u): Extractor core pulse, Fabricator golden ring, Nuke Silo charge core!
        if (d > 1.0) {
            discard;
        }
        let time = in.params.x;
        let charge = in.params.y;
        let mode = u32(round(in.params.z));
        let ang = safe_atan2(p.y, p.x);
        if (mode == 0u) {
            // Extractor: expanding emerald-cyan extraction wave + pulsing core.
            let p1 = fract(time * 0.75);
            let ring = sstep(0.08, 0.015, abs(d - mix(0.25, 0.92, p1))) * (1.0 - p1);
            let core = exp(-d * 4.2) * (0.65 + 0.35 * sin(time * 4.5));
            let a = clamp((ring * 0.85 + core * 0.75) * charge, 0.0, 0.92) * in.color_primary.a;
            return vec4<f32>(mix(in.color_primary.rgb, in.color_accent.rgb, clamp(core, 0.0, 1.0)), a);
        } else if (mode == 1u) {
            // Fabricator: rotating segmented golden energy ring.
            let segs = step(0.32, fract(ang / 6.2831853 * 8.0 + time * 0.55));
            let ring = sstep(0.085, 0.015, abs(d - 0.82)) * (0.45 + 0.55 * segs);
            let glow = exp(-d * 3.8) * 0.45;
            let a = clamp((ring + glow) * charge, 0.0, 0.90) * in.color_primary.a;
            return vec4<f32>(mix(in.color_primary.rgb, in.color_accent.rgb, clamp(ring * 0.65, 0.0, 1.0)), a);
        } else {
            // Nuke Silo: intense pulsing crimson/magenta nuclear charge core + rotating hazard ring!
            let pulse = 0.68 + 0.32 * sin(time * 6.5);
            let ticks = step(0.42, fract(ang / 6.2831853 * 6.0 - time * 0.45));
            let ring = sstep(0.07, 0.015, abs(d - 0.86)) * (0.55 + 0.45 * ticks);
            let core = exp(-d * 3.6) * pulse * (0.65 + 0.45 * charge);
            let a = clamp(ring * 0.90 + core * 0.95, 0.0, 0.96) * in.color_primary.a;
            return vec4<f32>(mix(in.color_primary.rgb, in.color_accent.rgb, clamp(core * 0.85, 0.0, 1.0)), a);
        }
    } else if (sub == 11u) {
        // SUB_FOUNDATION_PAD (11u): Grounded concrete/armored foundation skirt + tight SE ambient shadow!
        let mode = u32(round(in.params.x));
        let sh_p = p - vec2<f32>(0.10, 0.12);
        var pad_d = 0.0;
        var sh_d = 0.0;
        if (mode == 1u) {
            // Turret hexagonal armored plinth.
            pad_d = sd_hex(p, 0.74);
            sh_d = sd_hex(sh_p, 0.75);
        } else if (mode == 2u) {
            // Extractor octagonal mounting flange with open center pit for resource node glow.
            let outer = sd_oct(p, 0.98);
            let inner = 0.36 - d;
            pad_d = max(outer, inner);
            sh_d = sd_oct(sh_p, 1.00);
        } else if (mode == 3u) {
            // Nuke Silo heavy octagonal blast apron.
            pad_d = sd_oct(p, 1.04);
            sh_d = sd_oct(sh_p, 1.05);
        } else {
            // Factory / Command Center beveled rectangular concrete foundation slab.
            pad_d = sd_rounded_box(p, vec2<f32>(0.83, 0.83), 0.10);
            sh_d = sd_rounded_box(sh_p, vec2<f32>(0.84, 0.84), 0.11);
        }

        let shadow_m = sstep(0.14, -0.04, sh_d) * 0.50;
        let pad_m = sstep(0.035, -0.025, pad_d);
        let outer_ao = sstep(0.10, 0.0, pad_d) * 0.24;
        let total_a = clamp(max(pad_m * 0.94, max(shadow_m, outer_ao)), 0.0, 0.96) * in.color_primary.a;
        if (total_a <= 0.008) {
            discard;
        }

        // NW sunlit concrete bevel rim + dark SE lip + subtle slab joints & corner bolts.
        let nw_lit = clamp((-p.x - p.y) * 0.55 + 0.52, 0.0, 1.0);
        let rim = sstep(-0.11, -0.01, pad_d) * pad_m;
        let seam = max(
            sstep(0.022, 0.004, abs(p.x)),
            sstep(0.022, 0.004, abs(p.y)),
        ) * 0.14;
        let bolt_d = length(abs(p) - vec2<f32>(0.64, 0.64));
        let bolt = sstep(0.075, 0.028, bolt_d) * pad_m;
        let tex_grain = (hash11(floor(p.x * 18.0) * 19.3 + floor(p.y * 18.0) * 37.1) - 0.5) * 0.06;

        var pad_col = in.color_primary.rgb * (0.84 + nw_lit * 0.28 + tex_grain) - vec3<f32>(seam);
        // Bevel highlight on NW edge, dark recessed edge on SE edge.
        let rim_col = mix(in.color_primary.rgb * 0.46, in.color_primary.rgb * 1.42, nw_lit);
        pad_col = mix(pad_col, rim_col, rim * 0.72);
        pad_col = mix(pad_col, vec3<f32>(0.16, 0.18, 0.21), bolt * 0.75);
        // Subtle recessed team-accent corner indicator pips on foundation apron.
        let corner_pip = sstep(0.055, 0.018, length(abs(p) - vec2<f32>(0.73, 0.73))) * pad_m;
        pad_col = mix(pad_col, in.color_accent.rgb, corner_pip * 0.55);

        let shadow_col = vec3<f32>(0.02, 0.03, 0.05);
        let out_col = mix(shadow_col, pad_col, pad_m);
        return vec4<f32>(clamp(out_col, vec3<f32>(0.0), vec3<f32>(1.0)), total_a);
    } else if (sub == 12u) {
        // SUB_DUST_PUFF (12u): Subtle warm twin-track dust clouds trailing heavy tanks on dry terrain!
        let time = in.params.x;
        let seed = in.params.y;
        var dust = 0.0;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let fi = f32(i);
            let side = select(-1.0, 1.0, (i & 1u) == 1u);
            let cyc = fract(time * 1.25 + seed + fi * 0.25);
            let cx = mix(0.68, -0.78, cyc);
            let cy = side * (0.36 + cyc * 0.20) + sin(cyc * 6.0 + fi * 2.3) * 0.08;
            let pr = mix(0.18, 0.44, cyc);
            let pd = length(vec2<f32>((p.x - cx) * 1.15, p.y - cy));
            let puff = sstep(pr, pr * 0.22, pd) * sin(cyc * 3.14159265);
            dust = max(dust, puff);
        }
        let a = dust * in.color_primary.a;
        if (a <= 0.005) {
            discard;
        }
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(dust * 0.65, 0.0, 1.0));
        return vec4<f32>(col, a);
    }
    discard;
    return vec4<f32>(0.0);
}

fn shade_ordnance(in: VsOut) -> vec4<f32> {
    let p = in.local;
    let style = u32(round(in.rot_kind.w));
    let intensity = in.params.x;
    let is_ld = in.params.y;
    let time = in.params.z;
    let param3 = in.params.w;

    let fx = u.viewport_time.w;
    var glow = 0.0;
    var core = 0.0;
    var custom_col = in.color_primary.rgb;

    if (style == 1u) {
        // RailgunSlug: razor-sharp core + electric bloom + electromagnetic shock rings!
        let end_fade = sstep(1.0, 0.84, abs(p.x));
        core = exp(-abs(p.y) * 9.5) * end_fade;
        glow = exp(-abs(p.y) * 3.0) * end_fade;
        let rings = pow(max(0.0, sin((p.x - time * 1.4) * 28.0)), 6.0) * exp(-abs(p.y) * 2.2) * end_fade;
        glow = glow + rings * 0.55 * fx;
    } else if (style == 2u) {
        // PlasmaBolt: blazing hot teardrop orb with trailing plasma wake.
        let head = length(vec2<f32>((p.x - 0.35) * 1.5, p.y * 1.55));
        let tail = sstep(1.0, 0.0, abs(p.y) * 1.9) * sstep(-1.0, 0.45, p.x) * sstep(0.85, 0.3, p.x);
        core = exp(-head * 4.5) + tail * 0.35;
        glow = exp(-head * 1.9) + tail * 0.68;
    } else if (style == 3u) {
        // Continuous LaserBeam + blazing impact flare + Laser Defense point-defense zap!
        let end_fade = sstep(1.0, 0.90, abs(p.x));
        let pulse = 0.88 + 0.12 * sin(p.x * 24.0 - time * 26.0);
        core = exp(-abs(p.y) * 11.5) * end_fade * pulse;
        glow = exp(-abs(p.y) * 3.1) * end_fade;
        // Glowing impact flare star at beam terminus (+X) & emitter lens at (-X).
        let tip = length(vec2<f32>((p.x - 0.89) * 3.6, p.y * 1.35));
        let emitter = length(vec2<f32>((p.x + 0.89) * 4.0, p.y * 1.6));
        let flare_mul = select(0.92, 1.35, is_ld > 0.5);
        let flare = exp(-tip * 4.4) * flare_mul;
        core = max(core, max(flare * 1.15, exp(-emitter * 5.2) * 0.72));
        glow = max(glow, max(flare * 1.1, exp(-emitter * 2.8) * 0.65));
    } else if (style == 4u) {
        // IonArc: TRUE piecewise-linear jagged animated Tesla / Lightning bolt + forked violet branch!
        let u_x = clamp((p.x + 1.0) * 0.5, 0.0, 1.0);
        let segs = 10.0;
        let seg_i = floor(min(u_x * segs, segs - 0.001));
        let seg_f = fract(min(u_x * segs, segs - 0.001));
        let step_t = floor(time * 16.0) + floor(param3 * 7.0);

        let v0 = select((hash11(seg_i + step_t * 13.7) * 2.0 - 1.0) * 0.56, 0.0, seg_i < 0.5 || seg_i > 9.5);
        let v1 = select((hash11(seg_i + 1.0 + step_t * 13.7) * 2.0 - 1.0) * 0.56, 0.0, seg_i + 1.0 < 0.5 || seg_i + 1.0 > 9.5);
        let bolt_y = mix(v0, v1, seg_f);

        let f0 = select((hash11(seg_i + step_t * 29.3 + 41.0) * 2.0 - 1.0) * 0.74, 0.0, seg_i < 0.5 || seg_i > 9.5);
        let f1 = select((hash11(seg_i + 1.0 + step_t * 29.3 + 41.0) * 2.0 - 1.0) * 0.74, 0.0, seg_i + 1.0 < 0.5 || seg_i + 1.0 > 9.5);
        let fork_y = mix(f0, f1, seg_f);

        let dy1 = abs(p.y - bolt_y);
        let dy2 = abs(p.y - fork_y);
        let end_fade = sstep(1.0, 0.90, abs(p.x));
        let end_spark = exp(-length(vec2<f32>((abs(p.x) - 0.92) * 3.8, p.y * 2.0)) * 4.5);

        core = max(exp(-dy1 * 17.0), exp(-dy2 * 15.0) * 0.45) * end_fade + end_spark * 0.85;
        glow = max(exp(-dy1 * 4.5), exp(-dy2 * 4.2) * 0.62) * end_fade + end_spark * 0.9;
        // Blend outer fork subtly toward electric violet!
        let fork_dom = clamp(exp(-dy2 * 5.0) - exp(-dy1 * 5.0), 0.0, 1.0);
        custom_col = mix(in.color_primary.rgb, vec3<f32>(0.68, 0.34, 1.0), fork_dom * 0.75);
    } else if (style == 5u) {
        // MissilePlume: bright warhead tip + blazing orange tail flame + billowing white/orange exhaust smoke puffs!
        let head = length(vec2<f32>((p.x - 0.72) * 3.0, p.y * 2.5));
        let tail_flame = exp(-abs(p.y) * 5.2) * sstep(0.18, 0.68, p.x) * sstep(0.84, 0.64, p.x);
        var smoke_puffs = 0.0;
        for (var i = 0u; i < 5u; i = i + 1u) {
            let fi = f32(i);
            let px = 0.44 - fi * 0.30;
            let py = sin(fi * 2.3 - time * 10.0) * 0.14 * (0.4 + fi * 0.16);
            let pr = 0.16 + fi * 0.065;
            let pd = length(vec2<f32>((p.x - px) * 1.4, p.y - py));
            smoke_puffs = max(smoke_puffs, sstep(pr * 1.6, pr * 0.25, pd) * (1.0 - fi * 0.15));
        }
        core = exp(-head * 5.2) + tail_flame * 0.95;
        glow = exp(-head * 2.4) + tail_flame * 0.85 + smoke_puffs * 0.78;
        custom_col = mix(vec3<f32>(0.90, 0.92, 0.96), in.color_primary.rgb, clamp(tail_flame * 1.2 + exp(-head * 3.0), 0.0, 1.0));
    } else if (style == 6u) {
        // ArtilleryShell: incandescent heavy shell + fiery parabolic comet tail!
        let head = length(vec2<f32>((p.x - 0.46) * 2.0, p.y * 1.7));
        let tail = exp(-abs(p.y) * 3.4) * sstep(-1.0, 0.52, p.x) * sstep(0.85, 0.40, p.x);
        core = exp(-head * 4.8) + tail * 0.48;
        glow = exp(-head * 2.0) + tail * 0.85;
    } else if (style == 7u) {
        // ThermonuclearWarhead: high-visibility pulsing magenta/amber ICBM + rocket flare + warning halo!
        let d = length(vec2<f32>((p.x - 0.25) * 1.4, p.y * 1.7));
        let pulse = 0.78 + 0.22 * sin(time * 12.0);
        let tail = exp(-abs(p.y) * 4.0) * sstep(-1.0, 0.30, p.x) * sstep(0.55, 0.22, p.x);
        let ring = sstep(0.08, 0.015, abs(length(p - vec2<f32>(0.25, 0.0)) - 0.62)) * pulse;
        core = exp(-d * 4.5) + tail * 0.65;
        glow = exp(-d * 1.7) * pulse + tail * 0.9 + ring * 0.65;
    } else if (style == 9u) {
        // SUB_TORPEDO_TRAIL: sleek underwater torpedo + perfectly round trailing expanding bubble rings!
        let aspect = max(param3, 1.0);
        let nose = length(vec2<f32>((p.x - 0.76) * aspect * 0.75, p.y * 2.4));
        var bubbles = 0.0;
        for (var i = 0u; i < 6u; i = i + 1u) {
            let fi = f32(i);
            let bx = 0.48 - fi * 0.25;
            let by = sin(fi * 2.7 + time * 8.0) * 0.24;
            let br = 0.14 + fi * 0.06;
            let bd = length(vec2<f32>((p.x - bx) * aspect, p.y - by));
            let ring = sstep(0.09, 0.02, abs(bd - br)) * (1.0 - fi * 0.11);
            let fill = sstep(br, 0.0, bd) * 0.24 * (1.0 - fi * 0.12);
            bubbles = max(bubbles, ring + fill);
        }
        core = exp(-nose * 4.8) + bubbles * 0.55;
        glow = exp(-nose * 2.2) + bubbles * 0.95;
        custom_col = vec3<f32>(0.34, 0.94, 1.0);
    } else if (style == 10u) {
        // SUB_FLAME_STREAM: penetrating volumetric multi-puff flamethrower fire cone + swirling embers!
        let u_x = clamp((p.x + 1.0) * 0.5, 0.0, 1.0); // 0 = nozzle, 1 = wide penetrating tip
        let cone_w = mix(0.14, 0.96, pow(u_x, 0.72));
        let in_cone = sstep(cone_w * 1.15, cone_w * 0.22, abs(p.y));
        // Pressurized blazing white-yellow penetrating flame jet core extending through the cone.
        let jet_core = exp(-abs(p.y) / max(cone_w * 0.44, 0.06)) * sstep(0.90, 0.04, u_x) * sstep(0.0, 0.06, u_x);
        var puffs = 0.0;
        var embers = 0.0;
        for (var i = 0u; i < 7u; i = i + 1u) {
            let fi = f32(i);
            let cyc = fract(fi / 7.0 + time * 2.4 + param3 * 0.13);
            let px = mix(-0.88, 0.90, cyc);
            let py = sin(cyc * 9.5 + fi * 2.1 + param3) * mix(0.04, 0.38, cyc);
            let pr = mix(0.18, 0.50, cyc);
            let pd = length(vec2<f32>((p.x - px) * 1.32, p.y - py));
            let puff = sstep(pr, pr * 0.18, pd) * sin(cyc * 3.14159265);
            puffs = max(puffs, puff);
            let ex = px + 0.12;
            let ey = py + cos(cyc * 14.0 + fi * 3.1) * 0.22 * cyc;
            embers = max(embers, exp(-length(vec2<f32>((p.x - ex) * 2.2, p.y - ey)) * 11.0) * (1.0 - cyc * 0.6));
        }
        let body = max(puffs, in_cone * 0.56 * sstep(1.0, 0.76, u_x) * sstep(0.0, 0.06, u_x));
        core = clamp(jet_core * 1.18 + puffs * (1.0 - u_x * 0.55) * 0.68 + embers * 0.85, 0.0, 1.25);
        glow = clamp(body * 1.12 + embers * 0.55, 0.0, 1.25);
        // Shift from blazing yellow-orange near nozzle to fiery crimson-orange at outer tips.
        custom_col = mix(vec3<f32>(1.0, 0.58, 0.09), vec3<f32>(1.0, 0.20, 0.02), u_x * 0.85);
    } else if (style == 11u) {
        // Build uses paired rails, repair braids pulses, reclaim draws fragments inward.
        let end_fade = sstep(1.0,0.88,abs(p.x));
        let packet = sstep(0.22,0.07,abs(fract(p.x*2.7-is_ld*time*2.3)-0.5));
        var rail = 0.20 * (1.0-abs(p.x));
        if (param3 > 0.5) {
            rail = abs(sin(p.x*8.5-time*6.0)) * 0.21;
        }
        let filament = sstep(0.105,0.012,abs(abs(p.y)-rail));
        let center = sstep(0.23,0.06,abs(p.y));
        var beam_core = (filament*0.64+center*packet)*end_fade;
        var beam_glow = (0.48*exp(-abs(p.y)*3.3)+filament*0.36+packet*center*0.44)*end_fade;
        if (param3 > 1.5) {
            let fragments = sstep(0.11,0.03,abs(abs(p.y)-rail-0.08));
            beam_core = (fragments+center)*packet*end_fade;
            beam_glow = (0.24*center+filament*0.24+fragments*packet)*end_fade;
        }

        // Animated flickering welding spark starburst at target end (+X = 0.88)!
        let sp = vec2<f32>((p.x - 0.88) * 3.6, p.y * 1.45);
        let sd = length(sp);
        let sa = safe_atan2(sp.y, sp.x) + time * 5.5;
        let flicker = 0.72 + 0.28 * sin(time * 34.0 + p.x * 12.0);
        let rays = pow(abs(cos(sa * 3.0)), 8.0) * exp(-sd * 2.6) * flicker;
        let weld_dot = exp(-sd * 5.5) * (0.85 + 0.25 * flicker);

        core = max(beam_core, weld_dot * 1.25 + rays * 0.75);
        glow = max(beam_glow, weld_dot * 1.05 + rays * 1.05);
    } else if (style == 12u) {
        // SUB_MUZZLE_FLASH: per-weapon multi-layered star/cone/smoke ring at firing barrel tip!
        let m_style = u32(round(is_ld));
        let seed = param3;
        let origin = vec2<f32>(-0.42, 0.0);
        let q = p - origin;
        let dist = length(q);
        let ang = safe_atan2(q.y, q.x);
        if (m_style == 1u) {
            // Railgun: blinding cyan-white lance + transverse EM shock ring.
            let lance = exp(-abs(q.y) * 9.0) * sstep(-0.15, 0.10, q.x) * sstep(1.35, 0.05, q.x);
            let ring = exp(-sq((length(vec2<f32>((q.x - 0.25) * 2.4, q.y * 1.15)) - 0.55) * 9.0));
            core = exp(-dist * 5.5) + lance * 0.95;
            glow = exp(-dist * 2.4) + lance * 0.85 + ring * 0.95;
        } else if (m_style == 2u) {
            // Minigun: rapid flickering tri-spark burst.
            let flick = 0.65 + 0.35 * sin(time * 48.0 + seed * 5.0);
            let rays = pow(max(0.0, cos(ang * 3.0 + sin(time * 22.0) * 0.4)), 6.0) * exp(-dist * 2.6) * flick;
            core = exp(-dist * 6.0) * flick + rays * 0.75;
            glow = exp(-dist * 2.8) + rays * 1.0;
        } else if (m_style == 3u) {
            // Artillery: huge fiery blast star + expanding luminous smoke ring!
            let cone = exp(-abs(q.y) * 3.6) * sstep(-0.12, 0.15, q.x) * sstep(1.42, 0.10, q.x);
            let star = pow(abs(cos(ang * 4.0)), 6.0) * exp(-dist * 2.2);
            let smoke_ring = exp(-sq((length(vec2<f32>((q.x - 0.32) * 1.5, q.y * 1.15)) - 0.68) * 7.5)) * 0.78;
            core = exp(-dist * 4.2) + cone * 0.85 + star * 0.65;
            glow = exp(-dist * 1.9) + cone * 0.90 + star * 0.85 + smoke_ring;
        } else if (m_style == 5u) {
            // Laser: crisp concentrated optical emitter lens flare + cross gleam.
            let cross_h = exp(-abs(q.y) * 16.0 - abs(q.x) * 3.2);
            let cross_v = exp(-abs(q.x) * 14.0 - abs(q.y) * 5.0) * 0.72;
            let lens_ring = exp(-sq((dist - 0.38) * 11.0)) * 0.82;
            core = exp(-dist * 6.4) + (cross_h + cross_v) * 0.85;
            glow = exp(-dist * 2.6) + cross_h * 0.90 + lens_ring;
        } else if (m_style == 6u) {
            // Flame: wide turbulent pilot ignition bloom cone.
            let flame_w = mix(0.16, 0.64, clamp((q.x + 0.15) * 0.8, 0.0, 1.0));
            let cone = exp(-abs(q.y) / flame_w * 2.2) * sstep(-0.15, 0.08, q.x) * sstep(1.32, 0.08, q.x);
            let flick = 0.78 + 0.22 * sin(time * 32.0 + seed * 4.0);
            core = (exp(-dist * 4.8) + cone * 0.82) * flick;
            glow = (exp(-dist * 2.0) + cone * 1.05) * flick;
        } else if (m_style == 7u) {
            // Tesla: crackling electric multi-spike crown flash.
            let spikes = pow(abs(cos(ang * 5.0 + time * 14.0)), 10.0) * exp(-dist * 2.2);
            core = exp(-dist * 5.2) + spikes * 0.95;
            glow = exp(-dist * 2.4) + spikes * 1.1;
        } else {
            // Cannon / Missile: crisp multi-layered star + forward blast cone.
            let cone = exp(-abs(q.y) * 5.2) * sstep(-0.10, 0.12, q.x) * sstep(1.38, 0.08, q.x);
            let star = pow(abs(cos(ang * 2.0)), 8.0) * exp(-dist * 3.0);
            core = exp(-dist * 5.2) + cone * 0.92 + star * 0.55;
            glow = exp(-dist * 2.2) + cone * 0.90 + star * 0.82;
        }
    } else if (style == 13u) {
        // SUB_INTERCEPT_RING: Laser Defense mid-air spark/fizzle ring!
        let d = length(p);
        let ang = safe_atan2(p.y, p.x) + time * 4.0 + is_ld;
        let ring = exp(-sq((d - 0.64) * 12.0));
        let sparks = pow(abs(cos(ang * 3.0)), 10.0) * exp(-d * 2.2);
        let flash = exp(-d * 5.8);
        core = flash * 1.2 + sparks * 0.72 + ring * 0.55;
        glow = flash + sparks * 0.95 + ring * 1.05;
    } else {
        // KineticTracer (0u) / FlakBurst (8u) crisp high-velocity incandescent tracer streak.
        let head = length(vec2<f32>((p.x - 0.45) * 2.2, p.y * 2.4));
        let streak = exp(-abs(p.y) * 5.5) * sstep(-1.0, 0.55, p.x) * sstep(0.95, 0.45, p.x);
        core = exp(-head * 5.0) + streak * 0.72;
        glow = exp(-head * 2.2) + streak * 0.88;
    }

    let col = custom_col * glow + in.color_accent.rgb * core;
    let alpha = clamp((glow * 0.88 + core) * intensity, 0.0, 1.0);
    if (alpha <= 0.005) {
        discard;
    }
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}

fn hex_grid_line(p_in: vec2<f32>, scale: f32) -> f32 {
    let p = p_in * scale;
    let r = vec2<f32>(1.0, 1.7320508);
    let h = r * 0.5;
    let a = p - r * floor(p / r + 0.5);
    let b = (p - h) - r * floor((p - h) / r + 0.5);
    let gv = select(b, a, dot(a, a) < dot(b, b));
    let hex_d = max(dot(abs(gv), normalize(r)), abs(gv.x));
    return sstep(0.42, 0.49, hex_d);
}

fn shade_shield_shockwave(in: VsOut) -> vec4<f32> {
    let p = in.local;
    let sub = u32(round(in.rot_kind.w));
    let d = length(p);
    if (d > 1.0) {
        discard;
    }
    let alpha_scale = clamp(in.color_primary.a, 0.0, 1.0);

    if (sub == 0u) {
        // Hexagonal energy shield dome with directional impact arc & concentric hex-ripple flash (+X = hit_angle)!
        let strength = in.params.x;
        let hit_flash = in.params.y;
        let time = in.params.z;
        // A segmented outer capacitor band browns out as the shield is depleted.
        let segment = fract((safe_atan2(p.y,p.x)/6.2831853+0.5)*16.0);
        let online = sstep(0.025,0.12,segment) * sstep(0.98,0.90,segment);
        let rim = sstep(0.84,0.96,d)*sstep(1.0,0.96,d)*(0.23+0.77*online*strength);
        let inner_fresnel = (d * d * d) * 0.18;
        let hex = hex_grid_line(p, 5.5) * (0.16 + 0.36 * pow(max(d, 0.0), 1.8));
        let wave = 0.85 + 0.15 * sin(time * 4.5 - d * 9.0);

        // Directional impact arc + concentric ripple centered on (+0.92, 0.0) in hit-rotated space!
        let impact_d = length(p - vec2<f32>(0.90, 0.0));
        let dir_align = clamp(p.x / max(d, 0.001), 0.0, 1.0);
        let hit_arc = pow(dir_align, 4.0) * sstep(0.68, 0.96, d) * hit_flash * 1.45;
        let hit_ripple = exp(-sq((impact_d - (0.18 + (1.0 - hit_flash) * 0.95)) * 11.0)) * hit_flash * 1.25;
        let hit_hex = hex_grid_line(p, 5.5) * exp(-impact_d * 2.4) * hit_flash * 1.35;

        let energy = (rim * 1.15 + hex * 0.62 + inner_fresnel) * (0.55 + 0.45 * strength) * wave
            + hit_arc + hit_ripple + hit_hex;
        let col = mix(
            in.color_primary.rgb,
            in.color_accent.rgb,
            clamp(rim * 0.55 + (hit_arc + hit_ripple) * 0.72, 0.0, 1.0),
        );
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(energy * 0.72, 0.0, 0.96) * alpha_scale);
    } else if (sub == 1u) {
        // Multi-Stage Nuclear Detonation: blinding white flash -> thermonuclear fireball -> neon shockwaves -> mushroom plume!
        let prog = clamp(in.params.x, 0.0, 1.0);
        let time = in.params.y;
        let fade = 1.0 - prog * prog * 0.88;
        let ang = safe_atan2(p.y, p.x);
        let turb = 0.85 + 0.15 * sin(ang * 7.0 + time * 4.0) * cos(d * 14.0 - prog * 10.0);

        // Stage 1: blinding white-hot flash
        let flash = exp(-d * (2.2 + prog * 5.2)) * sstep(0.45, 0.0, prog) * 1.65;
        // Stage 2: expanding orange/amber/magenta thermonuclear fireball
        let fire_r = mix(0.14, 0.68, pow(max(prog, 0.0), 0.65));
        let fireball = sstep(fire_r * 1.18, fire_r * 0.20, d) * turb * sstep(0.95, 0.12, prog);
        // Stage 3: triple expanding Mach shockwave rings (outer neon magenta + electric cyan secondary)
        let r1 = mix(0.14, 0.96, prog);
        let r2 = mix(0.08, 0.78, prog);
        let r3 = mix(0.03, 0.54, prog);
        let ring1 = exp(-sq((d - r1) * 14.0)) * 1.15;
        let ring2 = exp(-sq((d - r2) * 18.0)) * 0.88;
        let ring3 = exp(-sq((d - r3) * 11.0)) * 0.62;
        // Stage 4: lingering mushroom/fallout plume crown
        let plume = exp(-length(p - vec2<f32>(0.0, -0.18 * prog)) * 3.2) * sstep(0.28, 0.65, prog) * (1.0 - prog * 0.65) * turb;

        let edge_fade = sstep(1.0, 0.84, d);
        let energy = (ring1 + ring2 + ring3 + fireball * 1.05 + flash + plume * 0.85) * fade * edge_fade;
        var col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(fireball * 0.82 + plume * 0.6, 0.0, 1.0));
        col = mix(col, vec3<f32>(0.10, 0.92, 1.0), clamp(ring2 * 0.55, 0.0, 1.0));
        col = mix(col, vec3<f32>(1.0, 1.0, 1.0), clamp(flash * 0.92 + ring1 * 0.25, 0.0, 1.0));
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(energy, 0.0, 1.0) * alpha_scale);
    } else if (sub == 2u) {
        // Anti-Nuke Mid-Air EMP Intercept Burst: blinding 8-point starburst + cyan & violet EMP rings!
        let prog = clamp(in.params.x, 0.0, 1.0);
        let fade = 1.0 - prog * 0.92;
        let angle = safe_atan2(p.y, p.x);
        let rays = pow(abs(cos(angle * 4.0)), 10.0) * exp(-d * 2.3);
        let ring_cyan = exp(-sq((d - mix(0.18, 0.92, prog)) * 16.0));
        let ring_violet = exp(-sq((d - mix(0.08, 0.72, prog)) * 13.0)) * 0.85;
        let core = exp(-d * 4.8);
        let edge_fade = sstep(1.0, 0.85, d);
        let energy = (core * 1.4 + rays * 1.05 + ring_cyan + ring_violet) * fade * edge_fade;
        var col = mix(in.color_primary.rgb, vec3<f32>(0.68, 0.30, 1.0), clamp(ring_violet * 0.78, 0.0, 1.0));
        col = mix(col, in.color_accent.rgb, clamp(core + rays * 0.55, 0.0, 1.0));
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(energy, 0.0, 1.0) * alpha_scale);
    } else if (sub == 4u) {
        // Airburst Flak Burst: crisp shrapnel star + smoke puff.
        let prog = clamp(in.params.x, 0.0, 1.0);
        let fade = 1.0 - prog;
        let ang = safe_atan2(p.y, p.x);
        let shrapnel = pow(abs(cos(ang * 6.0)), 12.0) * exp(-d * 2.8);
        let ring = exp(-sq((d - mix(0.15, 0.86, prog)) * 14.0));
        let core = exp(-d * 4.6) * (1.0 - prog * 0.7);
        let energy = (ring + core + shrapnel * 0.9) * fade;
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(core + shrapnel * 0.5, 0.0, 1.0));
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(energy, 0.0, 1.0) * alpha_scale);
    } else if (sub == 5u) {
        // Laser Defense mid-air spark/fizzle deflection ring!
        let prog = clamp(in.params.x, 0.0, 1.0);
        let time = in.params.y;
        let fade = 1.0 - prog * 0.92;
        let ang = safe_atan2(p.y, p.x) + time * 4.5;
        let ring = exp(-sq((d - mix(0.24, 0.90, prog)) * 15.0));
        let sparks = pow(abs(cos(ang * 3.0)), 10.0) * exp(-d * 2.2);
        let core = exp(-d * 5.5) * (1.0 - prog * 0.65);
        let energy = (ring * 1.15 + sparks * 0.95 + core * 1.3) * fade;
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(core + sparks * 0.5, 0.0, 1.0));
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(energy, 0.0, 1.0) * alpha_scale);
    } else {
        // Scaled Multi-Stage Explosions (Small=0, Medium=1, Large=2, Experimental=3):
        // bright flash -> fiery ring + radial sparks -> shockwave -> smoke dissipation!
        let prog = clamp(in.params.x, 0.0, 1.0);
        let scale_tier = in.params.w;
        let fade = 1.0 - prog * 0.92;
        let ang = safe_atan2(p.y, p.x);
        let flash = exp(-d * (3.5 + prog * 4.5)) * sstep(0.45, 0.0, prog) * 1.35;
        let fire_r = mix(0.10, 0.74, prog);
        let fire_ring = exp(-sq((d - fire_r) * 9.5)) * (0.85 + 0.15 * sin(ang * 9.0));
        let shock_r = mix(0.18, 0.94, prog);
        let shock = exp(-sq((d - shock_r) * 14.0)) * (0.82 + 0.18 * scale_tier);
        let sparks = pow(abs(cos(ang * (5.0 + scale_tier * 2.0))), 10.0) * exp(-d * 2.4) * (0.45 + 0.20 * scale_tier) * (1.0 - prog * 0.5);
        let extra_ring = select(0.0, exp(-sq((d - mix(0.06, 0.62, prog)) * 14.0)) * 0.82, scale_tier >= 2.5);
        let smoke_halo = sstep(0.85, 0.25, d) * sstep(0.25, 0.65, prog) * (1.0 - prog) * 0.45;
        let edge_fade = sstep(1.0, 0.85, d);
        let streak = pow(abs(cos(ang*7.0+sin(ang*5.0))),22.0);
        let debris = streak*sstep(0.18,0.02,abs(d-sqrt(prog)*0.86))*(1.0-prog);
        let energy = (flash + fire_ring + shock + sparks + extra_ring + smoke_halo + debris) * fade * edge_fade * 0.60;
        var col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(flash * 0.70 + fire_ring * 0.40 + sparks * 0.28, 0.0, 1.0));
        // Preserve pure WeaponVisualProto.impact_ring primary color cleanly along the expanding shockwave ring!
        col = mix(col, in.color_primary.rgb, clamp(shock * 0.72, 0.0, 0.85));
        col = mix(col, vec3<f32>(0.55, 0.38, 0.28), clamp(smoke_halo * 0.65, 0.0, 0.55));
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(energy, 0.0, 1.0) * alpha_scale);
    }
}

fn shade_overlay(in: VsOut) -> vec4<f32> {
    let p = in.local;
    let sub = u32(round(in.rot_kind.w));

    if (sub == 15u) {
        let glyph = u32(round(clamp(in.params.x, 0.0, 15.0)));
        let flags = u32(round(clamp(in.params.w, 0.0, 15.0)));
        let q = abs(p);
        let r = length(p);
        if (r > 1.0) { discard; }
        let selected = (flags & 1u) != 0u;
        let tier = (flags & 2u) != 0u;
        var ink = in.color_accent.rgb;
        var mark = false;
        if (r > 0.82) {
            if (selected) { ink = vec3<f32>(1.0,0.92,0.46); }
            else if (in.params.z < 0.99 && p.y > 0.0) {
                ink = mix(vec3<f32>(1.0,0.16,0.05),vec3<f32>(0.2,0.95,0.6),in.params.z);
            } else if (glyph == 0u) { ink *= 0.35; }
            mark = true;
        } else if (glyph == 0u) { discard; }
        else if (in.params.y < 0.99) {
            ink = vec3<f32>(1.0,0.65,0.15);
            mark = p.y > 0.8 - 1.6 * in.params.y || fract((p.x+p.y)*2.5)<0.23;
        } else if (tier && q.x < 0.35 && p.y > 0.46) {
            mark = q.x > 0.06;
            ink = vec3<f32>(1.0,0.87,0.29);
        } else if (glyph == 7u) { discard; }
        else if (glyph == 1u) { mark = q.x<0.47 && q.y<0.42 && abs(q.y-0.2)<0.12; }
        else if (glyph == 2u) { mark = abs(max(q.x,q.x*0.5+q.y*0.86)-0.43)<0.11; }
        else if (glyph == 3u) { mark = abs(r-0.42)<0.09 || min(q.x,q.y)<0.08; }
        else if (glyph == 4u) { mark = abs(p.x+q.y-0.36)<0.16 || (q.y<0.1 && p.x<0.3); }
        else if (glyph == 5u) { mark = abs(abs(p.x+q.y-0.2)-0.24)<0.11; }
        else { mark = abs(q.x+q.y-0.49)<0.14; }
        return vec4<f32>(select(in.color_primary.rgb,ink,mark),in.color_primary.a);
    }

    if (sub == 14u) {
        let slot = (p.x + 1.0) * 0.5 * in.params.y;
        let edge = min(fract(slot), 1.0 - fract(slot)) * in.params.z;
        if (edge < min(0.75, in.params.z * 0.12)) {
            discard;
            return vec4<f32>(0.0);
        }
        if (edge < min(1.75, in.params.z * 0.27) || abs(p.y) > 0.5) {
            return in.color_accent;
        }
        if (slot < in.params.x) {
            return in.color_primary;
        }
        discard;
        return vec4<f32>(0.0);
    }

    if (sub == 0u) {
        // Smart-Path Dashed Flank Ghost Line: animated glowing neon dashes + directional chevrons!
        let seg_len = max(in.params.x, 0.1);
        let cum_dist = in.params.y;
        let time = in.params.z;
        let conf = in.params.w;

        let world_along = cum_dist + (p.x + 1.0) * 0.5 * seg_len;
        let dash_phase = fract(world_along * 0.72 - time * 1.45);
        let dash = sstep(0.06, 0.14, dash_phase) * sstep(0.76, 0.66, dash_phase);
        // Subtle forward chevron arrow accent inside each dash.
        let chev_x = (dash_phase - 0.42) * 3.0;
        let chev = sstep(0.18, 0.04, abs(abs(p.y) * 1.2 + chev_x));

        let core_line = sstep(0.32, 0.06, abs(p.y));
        let halo = exp(-abs(p.y) * 2.8) * 0.55;
        let end_cap = sstep(1.0, 0.92, abs(p.x));
        let alpha = (core_line * dash + halo * (0.35 + 0.65 * dash) + chev * 0.35 * dash) * end_cap * conf;
        if (alpha <= 0.01) {
            discard;
        }
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(core_line * 0.65 + chev * 0.4, 0.0, 1.0));
        return vec4<f32>(col, clamp(alpha, 0.0, 0.96));
    } else if (sub == 1u) {
        // Enemy AA Killzone / Threat Danger-Zone Ring overlay!
        let d = length(p);
        if (d > 1.0) {
            discard;
        }
        let severity = in.params.x;
        let is_aa = in.params.y;
        let time = in.params.z;
        let angle = safe_atan2(p.y, p.x);

        let dash_count = select(24.0, 32.0, is_aa > 0.5);
        let ring_dash = step(0.32, fract(angle / 6.2831853 * dash_count + time * 0.12));
        let outer_ring = sstep(0.05, 0.012, abs(d - 0.94)) * (0.45 + 0.55 * ring_dash);
        let inner_ring = sstep(0.032, 0.008, abs(d - 0.62)) * 0.42;
        let cross_ticks = sstep(0.025, 0.005, min(abs(p.x), abs(p.y))) * sstep(0.96, 0.78, d) * step(0.76, d);
        // Subtle hazard diagonal hatch inside the danger zone.
        let hatch = sstep(0.45, 0.55, sin((p.x + p.y) * 26.0)) * 0.08;
        let fill = (0.10 + hatch + (d * d * d) * 0.14) * severity;

        let alpha = clamp(fill + outer_ring * 0.92 + inner_ring + cross_ticks * 0.65, 0.0, 0.95);
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(outer_ring + cross_ticks, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    } else if (sub == 2u) {
        // Animated cyberpunk selection corners (selected) OR subtle rotating hover highlight ring (hovered)!
        let is_selected = in.params.x > 0.5;
        let time = in.params.y;
        if (!is_selected) {
            // Subtle crisp hover highlight ring under cursor.
            let d = length(p);
            if (d > 1.0) {
                discard;
            }
            let ang = safe_atan2(p.y, p.x);
            let seg = sstep(0.18, 0.32, fract(ang / 6.2831853 * 8.0 + time * 0.22));
            let ring = sstep(0.068, 0.014, abs(d - 0.86)) * (0.35 + 0.65 * seg);
            let glow = exp(-abs(d - 0.86) * 12.0) * 0.28;
            let a = clamp(ring + glow, 0.0, 0.92) * in.color_primary.a;
            if (a <= 0.01) {
                discard;
            }
            let col = mix(in.color_primary.rgb, in.color_accent.rgb, ring * 0.45);
            return vec4<f32>(col, a);
        }
        // Selected unit: animated breathing corner brackets + dark backing for legibility over snow/sand!
        let ap = abs(p);
        let breathe = 0.91 + 0.025 * sin(time * 4.2);
        let outer_box = sd_box(p, vec2<f32>(breathe, breathe));
        let keep_corner = max(step(0.48, ap.x) * step(0.76, ap.y), step(0.48, ap.y) * step(0.76, ap.x));
        let border = sstep(0.078, 0.014, abs(outer_box)) * keep_corner;
        let back = sstep(0.125, 0.055, abs(outer_box)) * keep_corner * 0.55;
        let alpha = clamp(max(border, back), 0.0, 1.0) * in.color_primary.a;
        if (alpha <= 0.01) {
            discard;
        }
        let neon = mix(in.color_primary.rgb, in.color_accent.rgb, 0.38);
        let col = mix(vec3<f32>(0.02, 0.04, 0.08), neon, clamp(border * 1.15, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    } else if (sub == 3u) {
        // Segmented status bar (HP / Shield / Energy / Build) + optional trailing damage bar (`params.z`).
        let frac = clamp(in.params.x, 0.0, 1.0);
        let segs = max(in.params.y, 1.0);
        let trail_frac = clamp(in.params.z, 0.0, 1.0);
        let u_x = (p.x + 1.0) * 0.5;
        let border = sstep(0.84, 0.96, max(abs(p.x), abs(p.y)));
        let inside = step(u_x, frac);
        let has_trail = step(frac + 0.005, trail_frac);
        let in_trail = step(frac, u_x) * step(u_x, trail_frac) * has_trail;
        let tick = sstep(0.04, 0.01, abs(fract(u_x * segs) - 0.5)) * 0.25;
        let trail_col = vec3<f32>(1.0, 0.86, 0.72) * (1.0 - tick * 0.45);
        var bar_col = mix(in.color_accent.rgb, trail_col, in_trail);
        bar_col = mix(bar_col, in.color_primary.rgb * (1.0 - tick), inside);
        let col = mix(bar_col, vec3<f32>(0.02, 0.04, 0.07), border * 0.75);
        return vec4<f32>(col, in.color_primary.a);
    } else if (sub == 4u) {
        // Rally line segment.
        let seg_len = max(in.params.x, 0.1);
        let dash = step(0.35, fract((p.x + 1.0) * 0.5 * seg_len * 1.2 - in.params.y * 1.1));
        let line = sstep(0.55, 0.12, abs(p.y)) * dash;
        if (line <= 0.01) {
            discard;
        }
        return vec4<f32>(in.color_primary.rgb, line * 0.85);
    } else if (sub == 5u) {
        // Pulsing radar contact blip.
        let d = length(p);
        let phase = in.params.x;
        let ping_r = mix(0.18, 0.94, phase);
        let ping_ring = sstep(0.08, 0.015, abs(d - ping_r)) * (1.0 - phase);
        let core = sstep(0.06, -0.02, sd_diamond(p, 0.34));
        let alpha = clamp(core + ping_ring * 0.85, 0.0, 1.0);
        if (alpha <= 0.01) {
            discard;
        }
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, core * 0.45);
        return vec4<f32>(col, alpha);
    } else if (sub == 6u) {
        // Drag selection box.
        let edge_x = (1.0 - abs(p.x)) * in.params.x;
        let edge_y = (1.0 - abs(p.y)) * in.params.y;
        let border = sstep(2.0, 0.5, min(edge_x, edge_y));
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, border);
        let alpha = mix(in.color_primary.a, in.color_accent.a, border);
        return vec4<f32>(col, alpha);
    } else if (sub == 7u) {
        // Waypoint node marker (glowing diamond + outer pulse ring at destination).
        let is_end = in.params.x;
        let time = in.params.y;
        let d = length(p);
        let dia = sstep(0.08, -0.02, sd_diamond(p, select(0.46, 0.54, is_end > 0.5)));
        let ring = sstep(0.09, 0.015, abs(d - 0.82)) * (0.65 + 0.35 * sin(time * 4.0)) * is_end;
        let alpha = clamp(dia + ring, 0.0, 1.0);
        if (alpha <= 0.01) {
            discard;
        }
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, dia * 0.65);
        return vec4<f32>(col, alpha);
    } else if (sub == 8u) {
        // SUB_ORDER_RIPPLE (8u): expanding click confirmation rings!
        let d = length(p);
        if (d > 1.0) {
            discard;
        }
        let prog = in.params.x;
        let fade = 1.0 - prog;
        let r1 = mix(0.14, 0.94, prog);
        let r2 = mix(0.06, 0.66, prog);
        let ring1 = sstep(0.075, 0.014, abs(d - r1));
        let ring2 = sstep(0.060, 0.012, abs(d - r2)) * 0.65;
        let center_dia = sstep(0.06, -0.02, sd_diamond(p, mix(0.24, 0.05, prog))) * (1.0 - prog * 0.8);
        let alpha = clamp((ring1 + ring2 + center_dia) * fade, 0.0, 0.95);
        if (alpha <= 0.01) {
            discard;
        }
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(center_dia * 0.7 + ring1 * 0.35, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    } else if (sub == 9u) {
        // SUB_WAYPOINT_CHAIN_SEGMENT (9u): Connected Shift waypoint dashed glowing line!
        let seg_len = max(in.params.x, 0.1);
        let cum_dist = in.params.y;
        let time = in.params.z;
        let world_along = cum_dist + (p.x + 1.0) * 0.5 * seg_len;
        let dash_phase = fract(world_along * 0.95 - time * 1.15);
        let dash = sstep(0.08, 0.16, dash_phase) * sstep(0.74, 0.64, dash_phase);
        let core_line = sstep(0.36, 0.08, abs(p.y)) * dash;
        let dark_back = sstep(0.70, 0.30, abs(p.y)) * dash * 0.55;
        let halo = exp(-abs(p.y) * 3.0) * (0.28 + 0.52 * dash);
        let end_cap = sstep(1.0, 0.92, abs(p.x));
        let alpha = clamp(max(core_line, max(dark_back, halo * 0.72)), 0.0, 0.96) * end_cap * in.color_primary.a;
        if (alpha <= 0.01) {
            discard;
        }
        let neon = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(core_line * 0.58, 0.0, 1.0));
        let col = mix(vec3<f32>(0.02, 0.04, 0.08), neon, clamp(core_line + halo * 0.85, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    } else if (sub == 10u) {
        // SUB_FORMATION_SLOT (10u): RMB-drag formation glowing cyan slot dot + tactical ring!
        let d = length(p);
        if (d > 1.0) {
            discard;
        }
        let time = in.params.x;
        let phase = in.params.y;
        let pulse = 0.86 + 0.14 * sin(time * 5.0 + phase);
        let outer_ring = sstep(0.095, 0.02, abs(d - 0.76)) * pulse;
        let core_dot = sstep(0.36, 0.14, d);
        let glow = exp(-d * 3.2) * 0.52 * pulse;
        let dark_rim = sstep(0.96, 0.78, d) * sstep(0.54, 0.76, d) * 0.42;
        let alpha = clamp(max(max(core_dot, outer_ring), max(glow, dark_rim)), 0.0, 0.96) * in.color_primary.a;
        if (alpha <= 0.01) {
            discard;
        }
        var col = mix(vec3<f32>(0.02, 0.05, 0.10), in.color_primary.rgb, clamp(outer_ring + glow + core_dot, 0.0, 1.0));
        col = mix(col, in.color_accent.rgb, clamp(core_dot * 0.85 + outer_ring * 0.35, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    } else if (sub == 11u) {
        // SUB_FORMATION_ARROW (11u): RMB-drag directional facing chevron/arrow along +X!
        let time = in.params.x;
        let pulse = 0.88 + 0.12 * sin(time * 5.5);
        let shaft = sd_segment(p, vec2<f32>(-0.82, 0.0), vec2<f32>(0.68, 0.0)) - 0.11;
        let wing_u = sd_segment(p, vec2<f32>(0.08, -0.68), vec2<f32>(0.84, 0.0)) - 0.12;
        let wing_d = sd_segment(p, vec2<f32>(0.08, 0.68), vec2<f32>(0.84, 0.0)) - 0.12;
        let arrow_d = min(shaft, min(wing_u, wing_d));
        let fill = sstep(0.06, -0.02, arrow_d);
        let back = sstep(0.18, 0.04, arrow_d) * 0.65;
        let glow = exp(-max(arrow_d, 0.0) * 6.0) * 0.45 * pulse;
        let alpha = clamp(max(fill, max(back, glow)), 0.0, 0.96) * in.color_primary.a;
        if (alpha <= 0.01) {
            discard;
        }
        let neon = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(sstep(-0.02, -0.09, arrow_d) * 0.72, 0.0, 1.0));
        let col = mix(vec3<f32>(0.02, 0.05, 0.10), neon, clamp(fill + glow * 0.6, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    } else if (sub == 12u) {
        // SUB_GROUP_BADGE (12u): Compact cyberpunk control-group pip badge (`0..=9`)!
        let digit = u32(round(clamp(in.params.x, 0.0, 9.0)));
        let box_d = sd_rounded_box(p, vec2<f32>(0.88, 0.88), 0.24);
        let bg = sstep(0.06, -0.03, box_d);
        let rim = sstep(0.09, 0.01, abs(box_d + 0.03));
        let dig = eval_digit_7seg(p, digit);
        let alpha = clamp(max(bg, rim), 0.0, 1.0) * in.color_primary.a;
        if (alpha <= 0.01) {
            discard;
        }
        var col = in.color_primary.rgb;
        col = mix(col, in.color_accent.rgb, clamp(rim * 0.95 + dig * 0.85, 0.0, 1.0));
        col = mix(col, vec3<f32>(1.0, 1.0, 1.0), clamp(dig * 0.72, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    } else {
        // SUB_RANGE_RING (13u): Live world unit / build-ghost tactical range ring!
        let d = length(p);
        if (d > 1.0) {
            discard;
        }
        let line_w = max(in.params.x, 0.0012);
        let dash_count = in.params.y;
        let time = in.params.z;
        let ring_r = clamp(in.params.w, 0.5, 0.975);
        let ring_dist = abs(d - ring_r);
        let aa = max(line_w * 0.55, 0.0008);
        var dash_mask = 1.0;
        if (dash_count > 0.5) {
            let angle = safe_atan2(p.y, p.x);
            let phase = fract(angle / 6.2831853 * dash_count + time * 0.18);
            dash_mask = sstep(0.14, 0.24, phase) * sstep(0.84, 0.74, phase);
        }
        let edge_fade = sstep(1.0, min(ring_r + line_w * 0.5, 0.992), d);
        let core_ring = sstep(line_w + aa, max(line_w * 0.25, 0.0003), ring_dist) * dash_mask;
        let halo_w = max(line_w * 2.2, 0.004);
        let halo = exp(-ring_dist / halo_w) * (0.11 * (0.22 + 0.78 * dash_mask)) * edge_fade;
        let norm_r = clamp(d / ring_r, 0.0, 1.0);
        let inside_mask = sstep(ring_r + aa, ring_r - aa, d);
        let fill_weight = clamp(in.color_accent.a, 0.0, 1.0);
        let inner_fill = inside_mask * (0.015 + 0.032 * (norm_r * norm_r * norm_r)) * fill_weight;
        let alpha = clamp(core_ring * 0.52 + halo + inner_fill, 0.0, 0.62) * in.color_primary.a;
        if (alpha <= 0.005) {
            discard;
        }
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(core_ring * 0.32, 0.0, 1.0));
        return vec4<f32>(col, alpha);
    }
}

fn eval_digit_7seg(p: vec2<f32>, digit: u32) -> f32 {
    var mask = 63u;
    if (digit == 1u) { mask = 6u; }
    else if (digit == 2u) { mask = 91u; }
    else if (digit == 3u) { mask = 79u; }
    else if (digit == 4u) { mask = 102u; }
    else if (digit == 5u) { mask = 109u; }
    else if (digit == 6u) { mask = 125u; }
    else if (digit == 7u) { mask = 7u; }
    else if (digit == 8u) { mask = 127u; }
    else if (digit == 9u) { mask = 111u; }

    var d = 10.0;
    if ((mask & 1u) != 0u)  { d = min(d, sd_segment(p, vec2<f32>(-0.28, -0.46), vec2<f32>(0.28, -0.46))); }
    if ((mask & 2u) != 0u)  { d = min(d, sd_segment(p, vec2<f32>(0.28, -0.46),  vec2<f32>(0.28, 0.0))); }
    if ((mask & 4u) != 0u)  { d = min(d, sd_segment(p, vec2<f32>(0.28, 0.0),    vec2<f32>(0.28, 0.46))); }
    if ((mask & 8u) != 0u)  { d = min(d, sd_segment(p, vec2<f32>(-0.28, 0.46),  vec2<f32>(0.28, 0.46))); }
    if ((mask & 16u) != 0u) { d = min(d, sd_segment(p, vec2<f32>(-0.28, 0.0),   vec2<f32>(-0.28, 0.46))); }
    if ((mask & 32u) != 0u) { d = min(d, sd_segment(p, vec2<f32>(-0.28, -0.46), vec2<f32>(-0.28, 0.0))); }
    if ((mask & 64u) != 0u) { d = min(d, sd_segment(p, vec2<f32>(-0.28, 0.0),   vec2<f32>(0.28, 0.0))); }
    return sstep(0.11, 0.045, d);
}

// ---------- Supreme Commander-Style Strategic Zoom Tactical Icons ----------
fn eval_strategic_icon(p: vec2<f32>, icon: u32) -> vec2<f32> {
    // Returns (outer_sdf, inner_glyph_mask) in [-1, 1] local space.
    if (icon == 0u) {
        // Infantry: crisp circle with central dot.
        let outer = length(p) - 0.54;
        let inner = sstep(0.24, 0.16, length(p));
        return vec2<f32>(outer, inner);
    } else if (icon == 1u) {
        // Tank: bold diamond with inner horizontal armor bar.
        let outer = sd_diamond(p, 0.72);
        let bar = sstep(0.06, 0.0, sd_box(p, vec2<f32>(0.34, 0.11)));
        return vec2<f32>(outer, bar);
    } else if (icon == 2u) {
        // Artillery: diamond with vertical lance & upper arc.
        let outer = sd_diamond(p, 0.74);
        let lance = sstep(0.05, 0.0, sd_box(p, vec2<f32>(0.09, 0.38)));
        return vec2<f32>(outer, lance);
    } else if (icon == 3u) {
        // AntiAir: double upward chevron / flak reticle.
        let c1 = sd_segment(vec2<f32>(abs(p.x), p.y), vec2<f32>(0.0, -0.58), vec2<f32>(0.58, 0.18)) - 0.11;
        let c2 = sd_segment(vec2<f32>(abs(p.x), p.y), vec2<f32>(0.0, -0.10), vec2<f32>(0.54, 0.58)) - 0.10;
        let outer = min(c1, c2);
        return vec2<f32>(outer, 1.0);
    } else if (icon == 4u) {
        // AirFighter: razor-sharp upward delta chevron.
        let wing = sd_segment(vec2<f32>(abs(p.x), p.y), vec2<f32>(0.0, -0.68), vec2<f32>(0.64, 0.48)) - 0.13;
        let tail = sd_segment(vec2<f32>(abs(p.x), p.y), vec2<f32>(0.0, 0.05), vec2<f32>(0.52, 0.48)) - 0.10;
        return vec2<f32>(min(wing, tail), 1.0);
    } else if (icon == 5u) {
        // AirBomber: heavy broad chevron with twin wing bars.
        let wing = sd_segment(vec2<f32>(abs(p.x), p.y), vec2<f32>(0.0, -0.64), vec2<f32>(0.76, 0.36)) - 0.16;
        let bar = sd_box(p - vec2<f32>(0.0, 0.36), vec2<f32>(0.44, 0.12));
        return vec2<f32>(min(wing, bar), 1.0);
    } else if (icon == 6u) {
        // NavalSurface: elongated diamond warship keel.
        let outer = sd_diamond(vec2<f32>(p.x * 0.78, p.y * 1.25), 0.72);
        let keel = sstep(0.05, 0.0, sd_box(p, vec2<f32>(0.42, 0.08)));
        return vec2<f32>(outer, keel);
    } else if (icon == 7u) {
        // Submarine: inverted dive chevron + sonar dot.
        let chev = sd_segment(vec2<f32>(abs(p.x), p.y), vec2<f32>(0.0, 0.56), vec2<f32>(0.62, -0.26)) - 0.12;
        let dot_d = length(p + vec2<f32>(0.0, 0.38)) - 0.14;
        return vec2<f32>(min(chev, dot_d), 1.0);
    } else if (icon == 8u) {
        // Builder: square frame with cross wrench core.
        let outer = sd_rounded_box(p, vec2<f32>(0.58, 0.58), 0.08);
        let cross = sstep(0.05, 0.0, min(sd_box(p, vec2<f32>(0.34, 0.09)), sd_box(p, vec2<f32>(0.09, 0.34))));
        return vec2<f32>(outer, cross);
    } else if (icon == 9u) {
        // Factory: bold industrial hexagon with inner bay square.
        let outer = sd_hex(p, 0.74);
        let bay = sstep(0.05, 0.0, sd_box(p, vec2<f32>(0.32, 0.32)));
        return vec2<f32>(outer, bay);
    } else if (icon == 10u) {
        // Resource: glowing concentric ring + core diamond.
        let outer = length(p) - 0.66;
        let ring = sstep(0.08, 0.01, abs(length(p) - 0.42));
        let core = sstep(0.05, -0.02, sd_diamond(p, 0.24));
        return vec2<f32>(outer, max(ring, core));
    } else if (icon == 11u) {
        // Defense: octagonal bastion with crosshair.
        let outer = sd_oct(p, 0.72);
        let cross = sstep(0.05, 0.0, min(sd_box(p, vec2<f32>(0.42, 0.07)), sd_box(p, vec2<f32>(0.07, 0.42))));
        return vec2<f32>(outer, cross);
    } else if (icon == 12u) {
        // Nuclear: high-contrast radiation trefoil / warning circle.
        let outer = length(p) - 0.76;
        let ang = safe_atan2(p.y, p.x);
        let blade = step(0.35, cos(ang * 3.0)) * step(0.18, length(p)) * step(length(p), 0.56);
        let hub = sstep(0.16, 0.10, length(p));
        return vec2<f32>(outer, max(blade, hub));
    } else {
        // Experimental (13): blazing 4-point star inside hex frame!
        let star_h = sd_diamond(vec2<f32>(p.x * 0.58, p.y * 1.45), 0.78);
        let star_v = sd_diamond(vec2<f32>(p.x * 1.45, p.y * 0.58), 0.78);
        let outer = min(star_h, star_v);
        let core = sstep(0.24, 0.08, length(p));
        return vec2<f32>(outer, max(core, 0.65));
    }
}

fn shade_strategic_icon(in: VsOut) -> vec4<f32> {
    let p = in.local;
    let icon = u32(round(in.rot_kind.w));
    let tier = u32(round(in.params.x));
    let selected = in.params.z;
    let is_ghost = in.params.w < -0.5;

    let res = eval_strategic_icon(p, icon);
    let d = res.x;
    let glyph = res.y;

    let fill = sstep(0.06, -0.03, d);
    let rim = sstep(0.14, 0.02, abs(d + 0.05));
    if (is_ghost) {
        let ghost_alpha = clamp(max(rim * 0.92, fill * 0.16), 0.0, 1.0) * in.color_accent.a;
        if (ghost_alpha <= 0.01) {
            discard;
        }
        let col = mix(in.color_primary.rgb, in.color_accent.rgb, clamp(rim * 0.95 + glyph * 0.25, 0.0, 1.0));
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), ghost_alpha);
    }

    // Soft outer neon halo + crisp obsidian backing + bright neon stroke!
    let halo = exp(-max(d, 0.0) * 6.5) * 0.52;

    // Tier pips below icon for T2, T3, T4 units.
    var pip = 0.0;
    if (tier >= 2u) {
        let count = min(tier, 4u);
        for (var i = 0u; i < 4u; i = i + 1u) {
            if (i < count) {
                let offset = (f32(i) - f32(count - 1u) * 0.5) * 0.34;
                let pd = sd_box(p - vec2<f32>(offset, 0.84), vec2<f32>(0.09, 0.06));
                pip = max(pip, sstep(0.04, -0.02, pd));
            }
        }
    }

    // Extra selection ring when selected in strategic view.
    let sel_ring = sstep(0.08, 0.015, abs(length(p) - 0.92)) * selected;

    let alpha = clamp(max(max(fill, halo), max(pip, sel_ring)), 0.0, 1.0) * in.color_accent.a;
    if (alpha <= 0.01) {
        discard;
    }

    var col = in.color_primary.rgb;
    col = mix(col, in.color_accent.rgb, clamp(rim + glyph * 0.82, 0.0, 1.0));
    col = mix(col, vec3<f32>(1.0, 1.0, 1.0), clamp(pip * 0.65 + sel_ring * 0.85, 0.0, 1.0));
    if (fill < 0.1 && pip < 0.1 && sel_ring < 0.1) {
        col = in.color_accent.rgb;
    }
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let kind = u32(round(in.rot_kind.z));
    if (kind == 1u) {
        return shade_unit_hull(in);
    } else if (kind == 2u) {
        return shade_turret(in);
    } else if (kind == 3u) {
        return shade_shadow_glow(in);
    } else if (kind == 4u) {
        return shade_wreck(in);
    } else if (kind == 5u) {
        return shade_ordnance(in);
    } else if (kind == 6u) {
        return shade_shield_shockwave(in);
    } else if (kind == 7u) {
        return shade_overlay(in);
    } else if (kind == 8u) {
        return shade_strategic_icon(in);
    } else if (kind == 9u) {
        return shade_rotor(in);
    } else if (kind == 10u) {
        return shade_map_prop(in);
    } else if (kind == 11u) {
        return shade_fog_ghost(in);
    }
    discard;
    return vec4<f32>(0.0);
}
