// Smooth fog-of-war shroud & explored-terrain dimming pass (1 full-screen draw call).

struct FrameUniforms {
    camera: vec4<f32>,
    viewport_time: vec4<f32>,
    map_info: vec4<f32>,
    fog_info: vec4<f32>, // fog_w, fog_h, fog_cell_size, fog_enabled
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
@group(0) @binding(1) var fog_tex: texture_2d<f32>;
@group(0) @binding(2) var fog_sampler: sampler;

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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (u.fog_info.w < 0.5) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let vp = u.viewport_time.xy;
    let zoom = max(u.camera.z, 0.25);
    let world = (in.pos.xy - vp * 0.5) / zoom + u.camera.xy;

    let fog_world_size = max(u.fog_info.xy * u.fog_info.z, vec2<f32>(1.0, 1.0));
    let uv = clamp(world / fog_world_size, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));

    // Bilinearly sampled visibility: 0.0 = shroud, ~0.502 (128/255) = explored, 1.0 = visible.
    let vis = textureSample(fog_tex, fog_sampler, uv).r;

    // 100% opaque pitch-black unexplored shroud (zero terrain/cliff/resource silhouette leak)
    // smoothly ramping into clean dark cool-twilight RTS memory on explored tiles.
    let explored_alpha = sstep(0.96, 0.51, vis) * 0.55;
    let shroud_t = sstep(0.48, 0.04, vis);
    let alpha = clamp(mix(explored_alpha, 1.0, shroud_t), 0.0, 1.0);
    let col = mix(vec3<f32>(0.02, 0.04, 0.08), vec3<f32>(0.0, 0.0, 0.0), shroud_t);

    return vec4<f32>(col, alpha);
}
