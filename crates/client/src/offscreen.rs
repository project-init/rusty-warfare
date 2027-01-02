//! Offscreen composited renderer combining `rw_render::CyberpunkRenderer` (battlefield)
//! and `egui_wgpu::Renderer` (cyberpunk HUD/UI chrome) into crisp `RGBA8` PNG screenshots,
//! plus the live hardware Vulkan/Metal/DX12 GPU smoke test (`--gpu-smoke-test <png_path>`).

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

use egui::{Pos2, RawInput, Rect, Vec2};
use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use rw_render::{
    CyberpunkRenderer, FrameStats, GpuAdapterInfo, RenderError, RenderQuality, RenderSnapshot,
    render_snapshot_to_rgba, write_rgba_png,
};
use rw_sim::{SimCommand, unit_ids};
use rw_types::{FogMode, OrderId, PERF_BUDGETS, PlayerCommand, PlayerId, RoutePolicy, TeamId};

use crate::adapters::resolve_unit_type;
use crate::app::configure_egui_context;
use crate::input::vec2_from_f32;
use crate::screens::ClientApp;

/// Telemetry returned by [`run_gpu_smoke_test`] proving real hardware GPU execution.
#[derive(Clone, Debug)]
pub struct GpuSmokeReport {
    /// Hardware GPU adapter metadata (`AMD Radeon 780M Graphics`, `Vulkan`, etc.).
    pub adapter: GpuAdapterInfo,
    /// Number of `.tmx` maps loaded from `maps/`.
    pub maps_loaded: usize,
    /// Number of baked units loaded from `mods/core`.
    pub units_baked: usize,
    /// Map identifier simulated (`dual_ridge`).
    pub map_id: String,
    /// Number of `60 Hz` active combat ticks simulated (`180`).
    pub ticks_simulated: u64,
    /// Rendered GPU framebuffer width in pixels.
    pub width: u32,
    /// Rendered GPU framebuffer height in pixels.
    pub height: u32,
    /// Total GPU draw calls submitted for the composited frame (`<= 20`).
    pub draw_calls: u32,
    /// Total instanced sprites/VFX rendered in the battlefield pass.
    pub instance_count: u32,
    /// Estimated resident GPU VRAM footprint in megabytes (`< 150 MB`).
    pub vram_estimate_mb: f32,
    /// Average real hardware GPU frame render + queue completion time in milliseconds.
    pub gpu_frame_ms: f32,
    /// Fraction of pixels above near-black threshold (catches black-screen/shader bugs).
    pub non_black_pixel_ratio: f32,
    /// Output PNG path written from GPU texture readback.
    pub png_path: PathBuf,
}

/// Runs the end-to-end hardware Vulkan/Metal/DX12 GPU smoke test:
/// - Acquires a real hardware `wgpu` GPU adapter (refusing CPU fallback)
/// - Loads all 70 `.tmx` maps + 121 units from `mods/core`
/// - Launches active combat on `dual_ridge.tmx` and advances `180` deterministic `60 Hz` ticks
/// - Renders real GPU frames (`wgpu` WGSL terrain/instanced/fog shaders + `UnitAtlas` + `PropAtlas` + `egui-wgpu` HUD)
/// - Reads back the `1280x720` RGBA8 GPU texture to `png_path` and validates budgets & non-blank output
///
/// # Errors
/// Returns a descriptive error string if no hardware GPU is available, budgets are exceeded,
/// or rendering/readback/PNG encoding fails.
#[allow(clippy::too_many_lines)]
pub fn run_gpu_smoke_test(png_path: impl AsRef<Path>) -> Result<GpuSmokeReport, String> {
    let out_path = png_path.as_ref().to_path_buf();
    let mut app = ClientApp::initialize_with_options(false);
    app.validate_launch_content()?;
    app.skirmish.selected_map_idx = app
        .maps
        .entries
        .iter()
        .position(|m| m.id == "dual_ridge")
        .ok_or_else(|| {
            String::from("RW_MAPS_DIR is missing dual_ridge.tmx for the GPU smoke test")
        })?;
    let mut renderer = CyberpunkRenderer::new_headless_hardware()
        .map_err(|e| format!("real hardware GPU unavailable: {e}"))?;
    let adapter = renderer
        .adapter_info()
        .cloned()
        .ok_or_else(|| String::from("missing GPU adapter metadata"))?;
    if !adapter.is_hardware {
        return Err(format!(
            "refusing non-hardware GPU adapter '{}' ({})",
            adapter.name, adapter.device_type
        ));
    }

    let maps_loaded = app.maps.entries.len();
    let units_baked = app.mods.active_registry().units.len();
    app.settings.render_quality = RenderQuality::High;
    app.skirmish.fog_mode = FogMode::Los;
    app.launch_skirmish(false);

    // Stage an active multi-domain cyberpunk battlefront in the center of `dual_ridge.tmx`
    let cx = app.runner.world.map().world_width().to_f32() * 0.5;
    let cy = app.runner.world.map().world_height().to_f32() * 0.5;
    let reg = app.runner.world.registry().clone();
    let heavy_tank = resolve_unit_type(&reg, &["heavy_tank"], unit_ids::HEAVY_TANK);
    let tank = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let hover = resolve_unit_type(&reg, &["hovertank"], unit_ids::HOVER_TANK);
    let laser_tank = resolve_unit_type(&reg, &["laser_tank"], unit_ids::ARTILLERY);
    let mech = resolve_unit_type(
        &reg,
        &["tesla_mech", "lightning_mech", "basic_mech"],
        unit_ids::LIGHTNING_MECH,
    );
    let gunship = resolve_unit_type(&reg, &["gunship", "light_gunship"], unit_ids::GUNSHIP);
    let turret = resolve_unit_type(&reg, &["turret_t2", "turret"], unit_ids::AA_TURRET);

    let mut team0_force = Vec::new();
    let mut team1_force = Vec::new();
    for i in 0_i32..6 {
        #[allow(clippy::cast_precision_loss)]
        let y = cy - 7.5 + i as f32 * 3.0;
        let t0_type = match i % 3 {
            0 => heavy_tank,
            1 => laser_tank,
            _ => hover,
        };
        let t1_type = match i % 3 {
            0 => heavy_tank,
            1 => mech,
            _ => tank,
        };
        if let Some(id) =
            app.runner
                .world
                .spawn_unit(TeamId(0), t0_type, vec2_from_f32([cx - 6.5, y]))
        {
            team0_force.push(id);
        }
        if let Some(id) =
            app.runner
                .world
                .spawn_unit(TeamId(1), t1_type, vec2_from_f32([cx + 6.5, y]))
        {
            team1_force.push(id);
        }
    }
    for i in 0_i32..3 {
        #[allow(clippy::cast_precision_loss)]
        let y = cy - 4.0 + i as f32 * 4.0;
        if let Some(id) =
            app.runner
                .world
                .spawn_unit(TeamId(0), gunship, vec2_from_f32([cx - 9.0, y]))
        {
            team0_force.push(id);
        }
        if let Some(id) =
            app.runner
                .world
                .spawn_unit(TeamId(1), gunship, vec2_from_f32([cx + 9.0, y]))
        {
            team1_force.push(id);
        }
    }
    let _ = app
        .runner
        .world
        .spawn_unit(TeamId(0), turret, vec2_from_f32([cx - 11.0, cy]));
    let _ = app
        .runner
        .world
        .spawn_unit(TeamId(1), turret, vec2_from_f32([cx + 11.0, cy]));

    app.runner.enqueue_command(SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackMove {
            order_id: OrderId(9001),
            units: team0_force.clone(),
            destination: vec2_from_f32([cx + 3.0, cy]),
            policy: RoutePolicy::SafeFlank,
            queued: false,
        },
    });
    app.runner.enqueue_command(SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::AttackMove {
            order_id: OrderId(9002),
            units: team1_force,
            destination: vec2_from_f32([cx - 3.0, cy]),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    });

    // Run 180 deterministic 60 Hz combat ticks (3.0 seconds of active battle)
    let smoke_ticks = 180_u64;
    for _ in 0..smoke_ticks {
        app.runner.step_single_tick(RenderQuality::High);
    }

    // Center camera directly over the active clash and select surviving front-line units for HUD
    app.runner.input.camera.center = [cx, cy];
    app.runner.input.camera.zoom = 26.0;
    app.runner.input.selected = team0_force
        .into_iter()
        .filter(|&id| app.runner.world.unit(id).is_some())
        .take(5)
        .collect();
    app.runner.refresh_snapshot_now(RenderQuality::High);

    let snapshot = app.current_render_snapshot();
    let width = 1_280_u32;
    let height = 720_u32;

    // Create persistent GPU render target + egui-wgpu state (mirrors real live desktop loop!)
    let target_tex = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("rw-client-gpu-smoke-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let egui_ctx = egui::Context::default();
    let mut egui_renderer = EguiRenderer::new(
        renderer.device(),
        wgpu::TextureFormat::Rgba8Unorm,
        RendererOptions::PREDICTABLE,
    );

    // Warm up shaders, pipelines, and egui font atlas on the real hardware GPU
    let base_time = f64::from(snapshot.time_secs);
    let _ = render_frame_into_view(
        &mut renderer,
        &view,
        &egui_ctx,
        &mut egui_renderer,
        &mut app,
        &snapshot,
        width,
        height,
        base_time,
        3,
    )
    .map_err(|e| format!("GPU warmup frame failed: {e}"))?;
    let _ = renderer.device().poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });

    // Measure steady-state real hardware GPU frame render time across 10 live frames
    // with strictly monotonic egui timestamps so HUD opacity stays 100% crisp.
    let timed_runs = 10_u32;
    let t0 = Instant::now();
    let mut last_stats = FrameStats::default();
    for frame_idx in 0..timed_runs {
        let frame_time = base_time + 1.0 + f64::from(frame_idx) * (1.0 / 60.0);
        last_stats = render_frame_into_view(
            &mut renderer,
            &view,
            &egui_ctx,
            &mut egui_renderer,
            &mut app,
            &snapshot,
            width,
            height,
            frame_time,
            1,
        )
        .map_err(|e| format!("GPU render frame failed: {e}"))?;
        let _ = renderer.device().poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    let gpu_frame_ms = (t0.elapsed().as_secs_f64() * 1_000.0 / f64::from(timed_runs)) as f32;

    let final_rgba = readback_texture_rgba(&renderer, &target_tex, width, height)
        .map_err(|e| format!("GPU texture readback failed: {e}"))?;

    if !last_stats.used_gpu {
        return Err(String::from(
            "GPU smoke test unexpectedly fell back to CPU software rendering",
        ));
    }
    if last_stats.draw_calls > PERF_BUDGETS.max_draw_calls_per_frame {
        return Err(format!(
            "draw calls {} exceeded budget {}",
            last_stats.draw_calls, PERF_BUDGETS.max_draw_calls_per_frame
        ));
    }

    let total_pixels = (width as usize).saturating_mul(height as usize).max(1);
    let non_black = final_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
        .count();
    #[allow(clippy::cast_precision_loss)]
    let non_black_pixel_ratio = non_black as f32 / total_pixels as f32;
    if non_black_pixel_ratio < 0.15 {
        return Err(format!(
            "rendered GPU frame looks blank/black (non_black_ratio={non_black_pixel_ratio:.3})"
        ));
    }

    write_rgba_png(&final_rgba, width, height, &out_path)
        .map_err(|e| format!("failed to write GPU smoke PNG: {e}"))?;

    #[allow(clippy::cast_precision_loss)]
    let vram_estimate_mb = last_stats.vram_estimate_bytes as f32 / (1024.0 * 1024.0);
    let max_vram_bytes = u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024;
    if last_stats.vram_estimate_bytes > max_vram_bytes {
        return Err(format!(
            "VRAM estimate {vram_estimate_mb:.2} MB exceeded budget {} MB",
            PERF_BUDGETS.max_vram_mb
        ));
    }
    let map_id = app.runner.world.config().map_id.clone();
    let ticks_simulated = app.runner.world.tick().0;

    Ok(GpuSmokeReport {
        adapter,
        maps_loaded,
        units_baked,
        map_id,
        ticks_simulated,
        width,
        height,
        draw_calls: last_stats.draw_calls,
        instance_count: last_stats.instance_count,
        vram_estimate_mb,
        gpu_frame_ms,
        non_black_pixel_ratio,
        png_path: out_path,
    })
}

/// Renders a full composited desktop client frame (`rw-render` battlefield + cyberpunk `egui` UI)
/// offscreen to `path` at `width x height`.
///
/// # Errors
/// Returns [`RenderError`] if rendering budgets are violated or PNG encoding/I/O fails.
pub fn render_client_frame_to_png(
    app: &mut ClientApp,
    width: u32,
    height: u32,
    path: impl AsRef<Path>,
) -> Result<FrameStats, RenderError> {
    let snapshot = app.current_render_snapshot();
    render_snapshot_with_ui_to_png(app, &snapshot, width, height, path)
}

/// Renders an explicit [`RenderSnapshot`] plus `app`'s active cyberpunk `egui` UI overlay
/// into a composited `RGBA8` PNG file at `path`.
///
/// # Errors
/// Returns [`RenderError`] on budget violation, GPU readback error, or PNG/IO failure.
pub fn render_snapshot_with_ui_to_png(
    app: &mut ClientApp,
    snapshot: &RenderSnapshot,
    width: u32,
    height: u32,
    path: impl AsRef<Path>,
) -> Result<FrameStats, RenderError> {
    let w = width.max(1);
    let h = height.max(1);

    match rw_render::with_shared_headless_renderer(|renderer| {
        render_composited_on_renderer(renderer, app, snapshot, w, h, true)
    }) {
        Ok((stats, maybe_rgba)) => {
            if let Some(rgba) = maybe_rgba {
                write_rgba_png(&rgba, w, h, path)?;
            }
            Ok(stats)
        }
        Err(RenderError::AdapterUnavailable | RenderError::DeviceRequest(_)) => {
            let (rgba, stats) = render_snapshot_to_rgba(snapshot, w, h)?;
            write_rgba_png(&rgba, w, h, path)?;
            Ok(stats)
        }
        Err(err) => Err(err),
    }
}

fn build_offscreen_egui_raw_input(
    egui_ctx: &egui::Context,
    width: u32,
    height: u32,
    native_dpi: f32,
    ui_scale: f32,
    time_secs: f64,
) -> (RawInput, f32) {
    let applied_ui_scale = configure_egui_context(egui_ctx, ui_scale);
    let effective_ppp = native_dpi * applied_ui_scale;
    #[allow(clippy::cast_precision_loss)]
    let screen_rect = Rect::from_min_size(
        Pos2::ZERO,
        Vec2::new(
            (width as f32 / effective_ppp).max(1.0),
            (height as f32 / effective_ppp).max(1.0),
        ),
    );
    let mut raw_input = RawInput {
        screen_rect: Some(screen_rect),
        time: Some(time_secs),
        ..Default::default()
    };
    raw_input
        .viewports
        .entry(egui::ViewportId::ROOT)
        .or_default()
        .native_pixels_per_point = Some(native_dpi);
    (raw_input, effective_ppp)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_frame_into_view(
    renderer: &mut CyberpunkRenderer,
    view: &wgpu::TextureView,
    egui_ctx: &egui::Context,
    egui_renderer: &mut EguiRenderer,
    app: &mut ClientApp,
    snapshot: &RenderSnapshot,
    width: u32,
    height: u32,
    egui_start_time: f64,
    settle_passes: u32,
) -> Result<FrameStats, RenderError> {
    let w = width.max(1);
    let h = height.max(1);

    // Pass 1: Instanced cyberpunk battlefield rendered via `rw-render`
    let mut stats = renderer.render_to_view(view, snapshot, w, h)?;
    app.runner.perf.frame_stats = stats;

    // Pass 2: Full cyberpunk `egui` HUD / menu pass composited directly on top, honoring BOTH
    // `snapshot.safe_dpi_scale()` (battlefield native DPI) and decoupled `app.settings.ui_scale`
    // so world-to-HUD overlays align pixel-for-pixel at every `(dpi_scale, ui_scale)` pair!
    let native_dpi = snapshot.safe_dpi_scale();
    let mut full_output = None;
    for pass_idx in 0..settle_passes.max(1) {
        let (raw_input, _ppp) = build_offscreen_egui_raw_input(
            egui_ctx,
            w,
            h,
            native_dpi,
            app.settings.ui_scale,
            egui_start_time + f64::from(pass_idx) * 0.25,
        );
        let mut out = egui_ctx.run_ui(raw_input, |ui| {
            app.draw_ui(ui);
        });
        for (id, deltas) in &out.textures_delta.set {
            for delta in deltas {
                egui_renderer.update_texture(renderer.device(), renderer.queue(), *id, delta);
            }
        }
        for id in &out.textures_delta.free {
            egui_renderer.free_texture(id);
        }
        out.textures_delta.clear();
        full_output = Some(out);
    }

    if let Some(out) = full_output {
        let paint_jobs = egui_ctx.tessellate(out.shapes, out.pixels_per_point);
        let screen_desc = ScreenDescriptor {
            size_in_pixels: [w, h],
            pixels_per_point: out.pixels_per_point,
        };

        let mut encoder =
            renderer
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rw-client-offscreen-egui-encoder"),
                });
        let extra_cmds = egui_renderer.update_buffers(
            renderer.device(),
            renderer.queue(),
            &mut encoder,
            &paint_jobs,
            &screen_desc,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rw-client-offscreen-egui-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass_static = pass.forget_lifetime();
            egui_renderer.render(&mut pass_static, &paint_jobs, &screen_desc);
        }

        let mut all_cmds = extra_cmds;
        all_cmds.push(encoder.finish());
        renderer.queue().submit(all_cmds);
        stats.draw_calls = stats.draw_calls.saturating_add(1);
    }

    Ok(stats)
}

pub(crate) fn readback_texture_rgba(
    renderer: &CyberpunkRenderer,
    target_tex: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, RenderError> {
    readback_texture_as_rgba8(
        renderer,
        target_tex,
        wgpu::TextureFormat::Rgba8Unorm,
        width,
        height,
    )
}

/// Reads back a rendered texture of `format` (including 8-bit `Rgba8*`/`Bgra8*`, 10-bit
/// `Rgb10a2Unorm`, and HDR 16-bit float `Rgba16Float` swapchain formats) and converts it cleanly
/// into tightly packed `RGBA8` bytes for PNG encoding (`P3CU-004`).
pub(crate) fn readback_texture_as_rgba8(
    renderer: &CyberpunkRenderer,
    target_tex: &wgpu::Texture,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, RenderError> {
    let bytes_per_pixel: u32 = match format {
        wgpu::TextureFormat::Rgba8Unorm
        | wgpu::TextureFormat::Rgba8UnormSrgb
        | wgpu::TextureFormat::Bgra8Unorm
        | wgpu::TextureFormat::Bgra8UnormSrgb
        | wgpu::TextureFormat::Rgb10a2Unorm => 4,
        wgpu::TextureFormat::Rgba16Float => 8,
        other => {
            return Err(RenderError::BufferMap(format!(
                "unsupported screenshot texture format: {other:?}"
            )));
        }
    };
    let w = width.max(1);
    let h = height.max(1);
    let unpadded_bpr = w.saturating_mul(bytes_per_pixel);
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align).saturating_mul(align);
    let readback_size = u64::from(padded_bpr).saturating_mul(u64::from(h));
    let readback_buf = renderer.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("rw-client-offscreen-readback"),
        size: readback_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = renderer
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rw-client-readback-encoder"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: target_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    renderer.queue().submit(Some(encoder.finish()));

    let slice = readback_buf.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = renderer.device().poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv()
        .map_err(|err| RenderError::BufferMap(err.to_string()))?
        .map_err(|err| RenderError::BufferMap(err.to_string()))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|err| RenderError::BufferMap(err.to_string()))?;
    let mut raw = Vec::with_capacity(
        (w as usize)
            .saturating_mul(h as usize)
            .saturating_mul(bytes_per_pixel as usize),
    );
    for row in 0..(h as usize) {
        let start = row.saturating_mul(padded_bpr as usize);
        let end = start.saturating_add(unpadded_bpr as usize);
        raw.extend_from_slice(&mapped[start..end]);
    }
    drop(mapped);
    readback_buf.unmap();
    convert_packed_pixels_to_rgba8(raw, format)
}

/// Converts tightly packed pixel rows from `format` into `RGBA8` (`P3CU-004`, `P4CU-008`).
///
/// # Errors
///
/// Returns [`RenderError::BufferMap`] if `format` is not a supported screenshot texture format.
pub fn convert_packed_pixels_to_rgba8(
    mut raw: Vec<u8>,
    format: wgpu::TextureFormat,
) -> Result<Vec<u8>, RenderError> {
    match format {
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => Ok(raw),
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => {
            crate::app::swizzle_bgra_to_rgba_in_place(&mut raw);
            Ok(raw)
        }
        wgpu::TextureFormat::Rgb10a2Unorm => {
            let mut out = Vec::with_capacity(raw.len());
            for px in raw.as_chunks::<4>().0 {
                let word = u32::from_le_bytes(*px);
                let r10 = word & 0x3FF;
                let g10 = (word >> 10) & 0x3FF;
                let b10 = (word >> 20) & 0x3FF;
                let a2 = (word >> 30) & 0x3;
                #[allow(clippy::cast_possible_truncation)]
                out.extend_from_slice(&[
                    ((r10 * 255 + 511) / 1023) as u8,
                    ((g10 * 255 + 511) / 1023) as u8,
                    ((b10 * 255 + 511) / 1023) as u8,
                    (a2 * 85) as u8,
                ]);
            }
            Ok(out)
        }
        wgpu::TextureFormat::Rgba16Float => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for px in raw.as_chunks::<8>().0 {
                // P4CU-008: `Rgba16Float` swapchains store linear light in RGB; encode to sRGB
                // for 8-bit PNG readback while keeping alpha linear.
                let r = f16_bits_linear_to_srgb_u8(u16::from_le_bytes([px[0], px[1]]));
                let g = f16_bits_linear_to_srgb_u8(u16::from_le_bytes([px[2], px[3]]));
                let b = f16_bits_linear_to_srgb_u8(u16::from_le_bytes([px[4], px[5]]));
                let a = f16_bits_to_u8(u16::from_le_bytes([px[6], px[7]]));
                out.extend_from_slice(&[r, g, b, a]);
            }
            Ok(out)
        }
        other => Err(RenderError::BufferMap(format!(
            "unsupported screenshot texture format: {other:?}"
        ))),
    }
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e = e.saturating_sub(1);
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Applies the standard IEC 61966-2-1 linear-to-sRGB transfer curve to a `[0.0, 1.0]` channel.
#[inline]
fn linear_to_srgb_channel(linear: f32) -> f32 {
    if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn f16_bits_linear_to_srgb_u8(bits: u16) -> u8 {
    let v = f16_bits_to_f32(bits);
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    if v >= 1.0 {
        return 255;
    }
    let srgb = linear_to_srgb_channel(v).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let q = (srgb * 255.0 + 0.5) as u8;
    q
}

#[inline]
fn f16_bits_to_u8(bits: u16) -> u8 {
    let v = f16_bits_to_f32(bits);
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    if v >= 1.0 {
        return 255;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let q = (v * 255.0 + 0.5) as u8;
    q
}

pub(crate) fn render_composited_on_renderer(
    renderer: &mut CyberpunkRenderer,
    app: &mut ClientApp,
    snapshot: &RenderSnapshot,
    width: u32,
    height: u32,
    readback: bool,
) -> Result<(FrameStats, Option<Vec<u8>>), RenderError> {
    let w = width.max(1);
    let h = height.max(1);
    let target_tex = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("rw-client-offscreen-composite"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let egui_ctx = egui::Context::default();
    let mut egui_renderer = EguiRenderer::new(
        renderer.device(),
        wgpu::TextureFormat::Rgba8Unorm,
        RendererOptions::PREDICTABLE,
    );
    let stats = render_frame_into_view(
        renderer,
        &view,
        &egui_ctx,
        &mut egui_renderer,
        app,
        snapshot,
        w,
        h,
        f64::from(snapshot.time_secs),
        3,
    )?;
    let rgba = if readback {
        Some(readback_texture_rgba(renderer, &target_tex, w, h)?)
    } else {
        None
    };
    Ok((stats, rgba))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::paths::ClientPaths;

    #[test]
    fn w17_render_snapshot_with_ui_to_png_writes_valid_png_with_exact_dimensions() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root =
            std::env::temp_dir().join(format!("rw_offscreen_w17_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&root).expect("create temp root");
        let paths = ClientPaths::with_data_dir(root.join("user_data"));
        let mut app = ClientApp::initialize_with_paths(paths, false);
        let snapshot = app.current_render_snapshot();
        let png_path = root.join("smoke_frame.png");
        let width = 320_u32;
        let height = 180_u32;

        let stats = render_snapshot_with_ui_to_png(&mut app, &snapshot, width, height, &png_path)
            .expect("offscreen render_snapshot_with_ui_to_png succeeds");
        assert!(stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);

        let bytes = fs::read(&png_path).expect("read generated PNG");
        assert!(bytes.len() > 32, "PNG output must be non-empty");
        // Verify PNG magic signature and IHDR width/height bytes (offsets 16..24)
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&bytes[12..16], b"IHDR");
        let png_w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let png_h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        assert_eq!((png_w, png_h), (width, height));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn w18_offscreen_honors_ui_scale_and_snapshot_dpi_scale() {
        // 1. Verify exact coordinate scaling math for HiDPI `dpi_scale = 2.0` x `ui_scale = 1.25`:
        //    effective `pixels_per_point == 2.5`, `egui_viewport == [w / 2.5, h / 2.5]`,
        //    and decoupled battlefield logical viewport == [w / 2.0, h / 2.0]!
        let egui_ctx = egui::Context::default();
        let width = 1_280_u32;
        let height = 720_u32;
        let native_dpi = 2.0_f32;
        let ui_scale = 1.25_f32;

        let mut last_ppp = 0.0_f32;
        for pass_idx in 0..2 {
            let (raw, expected_ppp) = build_offscreen_egui_raw_input(
                &egui_ctx,
                width,
                height,
                native_dpi,
                ui_scale,
                f64::from(pass_idx) * 0.25,
            );
            assert!((expected_ppp - 2.5).abs() < 1e-4);
            let mut out = egui_ctx.run_ui(raw, |_ui| {});
            out.textures_delta.clear();
            last_ppp = out.pixels_per_point;
        }
        assert!(
            (last_ppp - 2.5).abs() < 1e-4,
            "offscreen egui pixels_per_point must equal native_dpi * ui_scale (2.5), got {last_ppp}"
        );
        assert!(
            (crate::app::read_ui_scale_from_egui_ctx(&egui_ctx) - 1.25).abs() < 1e-4,
            "offscreen egui context must store decoupled ui_scale = 1.25"
        );
        assert!(
            egui_ctx.options(|o| !o.zoom_with_keyboard),
            "offscreen egui context must disable zoom_with_keyboard via configure_egui_context"
        );
        let rect = egui_ctx.content_rect();
        assert!((rect.width() - 512.0).abs() < 0.5);
        assert!((rect.height() - 288.0).abs() < 0.5);
        let bf = crate::app::egui_viewport_to_battlefield_logical(
            [rect.width(), rect.height()],
            ui_scale,
        );
        assert!((bf[0] - 640.0).abs() < 0.5);
        assert!((bf[1] - 360.0).abs() < 0.5);

        // 2. End-to-end offscreen composited PNG with non-1.0 `ui_scale` and `snapshot.dpi_scale`
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root =
            std::env::temp_dir().join(format!("rw_offscreen_w18_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&root).expect("create temp root");
        let paths = ClientPaths::with_data_dir(root.join("user_data"));
        let mut app = ClientApp::initialize_with_paths(paths, false);
        app.settings.ui_scale = 1.25;
        let mut snapshot = app.current_render_snapshot();
        snapshot.dpi_scale = 2.0;
        let png_path = root.join("scaled_frame.png");
        let stats = render_snapshot_with_ui_to_png(&mut app, &snapshot, 640, 360, &png_path)
            .expect("scaled offscreen render succeeds");
        assert!(stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
        let bytes = fs::read(&png_path).expect("read scaled PNG");
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
        let png_w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let png_h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        assert_eq!((png_w, png_h), (640, 360));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn p3cu_004_packed_pixel_conversion_and_hdr_swapchain_screenshot_capture() {
        // 1. Exact CPU readback conversion for Bgra8Unorm, Rgb10a2Unorm, and Rgba16Float
        let bgra = vec![10_u8, 20, 30, 255];
        let rgba_from_bgra =
            convert_packed_pixels_to_rgba8(bgra, wgpu::TextureFormat::Bgra8Unorm).unwrap();
        assert_eq!(rgba_from_bgra, vec![30, 20, 10, 255]);

        // Rgb10a2Unorm: r=1023 (255), g=512 (~128), b=0 (0), a=3 (255)
        let word: u32 = 1023 | (512 << 10) | (3 << 30);
        let rgba_from_10bit = convert_packed_pixels_to_rgba8(
            word.to_le_bytes().to_vec(),
            wgpu::TextureFormat::Rgb10a2Unorm,
        )
        .unwrap();
        assert_eq!(rgba_from_10bit, vec![255, 128, 0, 255]);

        // Rgba16Float: r=1.0 (0x3C00 -> 255), g=0.5 linear (0x3800 -> sRGB 188),
        // b=0.0 (0x0000 -> 0), a=1.5 HDR clamp (0x3E00 -> 255);
        // second pixel: negative (-1.0 = 0xBC00 -> 0), NaN (0x7E00 -> 0),
        // subnormal (0x0001 -> 0), alpha=0.5 (0x3800 -> linear 128, NOT sRGB-encoded!).
        let mut f16_bytes = Vec::new();
        for bits in [
            0x3C00_u16, 0x3800, 0x0000, 0x3E00, 0xBC00, 0x7E00, 0x0001, 0x3800,
        ] {
            f16_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let rgba_from_f16 =
            convert_packed_pixels_to_rgba8(f16_bytes, wgpu::TextureFormat::Rgba16Float).unwrap();
        assert_eq!(rgba_from_f16, vec![255, 188, 0, 255, 0, 0, 0, 128]);

        // 2. Real headless wgpu pipeline verification on Rgba16Float & Rgb10a2Unorm targets:
        //    proves CyberpunkRenderer + EguiRenderer render into `format`-matched textures and
        //    read back valid RGBA8 PNGs with ZERO wgpu color-attachment validation errors!
        let instance = wgpu::Instance::default();
        let adapter_opt =
            crate::app::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .ok()
            .or_else(|| {
                crate::app::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                    ..Default::default()
                }))
                .ok()
            });
        let Some(adapter) = adapter_opt else {
            return;
        };

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root = std::env::temp_dir().join(format!(
            "rw_offscreen_p3cu004_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&root).expect("create temp root");
        let paths = ClientPaths::with_data_dir(root.join("user_data"));
        let mut app = ClientApp::initialize_with_paths(paths, false);
        let snapshot = app.current_render_snapshot();
        let width = 160_u32;
        let height = 90_u32;

        for format in [
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Rgb10a2Unorm,
            wgpu::TextureFormat::Bgra8Unorm,
        ] {
            let features = adapter.get_texture_format_features(format);
            if !features
                .allowed_usages
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC)
            {
                continue;
            }
            let Ok((device, queue)) =
                crate::app::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("rw-p3cu004-test-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits:
                        wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                    ..Default::default()
                }))
            else {
                continue;
            };
            let mut renderer = CyberpunkRenderer::from_device(device, queue, format);
            let target_tex = renderer.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("rw-p3cu004-hdr-target"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let egui_ctx = egui::Context::default();
            let mut egui_renderer =
                EguiRenderer::new(renderer.device(), format, RendererOptions::PREDICTABLE);
            let stats = render_frame_into_view(
                &mut renderer,
                &view,
                &egui_ctx,
                &mut egui_renderer,
                &mut app,
                &snapshot,
                width,
                height,
                f64::from(snapshot.time_secs),
                1,
            )
            .expect("HDR/10-bit composited render must succeed without validation error");
            assert!(stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
            let rgba = readback_texture_as_rgba8(&renderer, &target_tex, format, width, height)
                .expect("HDR/10-bit readback_texture_as_rgba8 must succeed");
            assert_eq!(rgba.len(), (width as usize) * (height as usize) * 4);
            let png_path = root.join(format!("shot_{format:?}.png"));
            write_rgba_png(&rgba, width, height, &png_path).expect("encode HDR PNG");
            let bytes = fs::read(&png_path).expect("read HDR PNG");
            assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
        }
        let _ = fs::remove_dir_all(&root);
    }
}
