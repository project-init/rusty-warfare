//! Instanced cyberpunk `wgpu` 2D renderer supporting live `wgpu::Surface` presentation
//! and headless offscreen PNG rendering with automatic CPU software fallback.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::future::Future;
use std::hash::BuildHasher;
use std::io::BufWriter;
use std::path::Path;
use std::pin::pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, mpsc};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use rw_types::{PERF_BUDGETS, UnitId};
use thiserror::Error;
use tracing::{debug, warn};

use crate::RenderBudgetError;
use crate::atlas::{Atlas, MIP_COUNT};
use crate::batch::{
    FRAME_UNIFORMS_BYTES, GPU_INSTANCE_BYTES, PreparedFrame, instance_capacity, prepare_frame,
    prepare_frame_with_atlas,
};
use crate::prop_atlas::global_prop_atlas;
use crate::snapshot::{FrameStats, RenderSnapshot};
use crate::software;
use crate::unit_atlas::{UnitAtlas, active_unit_atlas};

const TERRAIN_SHADER_SRC: &str = include_str!("shaders/terrain.wgsl");
const INSTANCED_SHADER_SRC: &str = include_str!("shaders/instanced.wgsl");
const FOG_SHADER_SRC: &str = include_str!("shaders/fog.wgsl");

/// Errors raised by GPU initialization, surface presentation, or PNG export.
#[derive(Debug, Error)]
pub enum RenderError {
    /// No compatible `wgpu` adapter could be created.
    #[error("no compatible wgpu adapter available")]
    AdapterUnavailable,
    /// `wgpu::Adapter::request_device` failed.
    #[error("failed to create wgpu device: {0}")]
    DeviceRequest(String),
    /// Acquiring the next swapchain surface texture failed with an unrecoverable status.
    #[error("failed to acquire surface texture: {0}")]
    SurfaceAcquire(String),
    /// Swapchain surface was lost and must be reconfigured by the caller.
    #[error("swapchain surface lost")]
    SurfaceLost,
    /// Swapchain surface is outdated (e.g. resized) and must be reconfigured by the caller.
    #[error("swapchain surface outdated")]
    SurfaceOutdated,
    /// Swapchain frame acquisition timed out; caller may skip this frame.
    #[error("swapchain surface timed out")]
    SurfaceTimeout,
    /// Swapchain surface is occluded (e.g. minimized); caller may skip this frame.
    #[error("swapchain surface occluded")]
    SurfaceOccluded,
    /// GPU readback buffer mapping failed.
    #[error("failed to map GPU readback buffer: {0}")]
    BufferMap(String),
    /// Frame exceeded desktop draw-call or VRAM performance budgets.
    #[error(transparent)]
    Budget(#[from] RenderBudgetError),
    /// Encoding an RGBA PNG image failed.
    #[error("failed to encode PNG: {0}")]
    PngEncode(String),
    /// Filesystem I/O failed while writing PNG output.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Metadata describing the active `wgpu` GPU adapter backing [`CyberpunkRenderer`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuAdapterInfo {
    /// Hardware or software GPU name (e.g. `"AMD Radeon 780M Graphics (RADV PHOENIX)"`).
    pub name: String,
    /// Graphics API backend (`"Vulkan"`, `"Metal"`, `"Dx12"`, `"Gl"`).
    pub backend: String,
    /// Adapter device class (`"IntegratedGpu"`, `"DiscreteGpu"`, `"Cpu"`, etc.).
    pub device_type: String,
    /// Driver identifier (e.g. `"radv"`).
    pub driver: String,
    /// Driver version string (e.g. `"Mesa 25.2.8"`).
    pub driver_info: String,
    /// `true` when backed by a real hardware GPU (`IntegratedGpu` or `DiscreteGpu`).
    pub is_hardware: bool,
}

impl GpuAdapterInfo {
    #[must_use]
    pub(crate) fn from_wgpu(info: &wgpu::AdapterInfo) -> Self {
        let is_hardware = matches!(
            info.device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
        );
        Self {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            is_hardware,
        }
    }
}

/// Minimum baseline instance buffer capacity retained across match resets and shrink cycles.
const BASE_INSTANCE_CAPACITY: usize = 8_192;
/// Consecutive low-utilization frames (`len <= capacity / 4`) before shrinking `instance_buf`.
const INSTANCE_SHRINK_HYSTERESIS_FRAMES: u32 = 60;

/// Instanced cyberpunk dystopian 2D renderer backed by `wgpu`.
pub struct CyberpunkRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    is_cpu_adapter: bool,
    adapter_info: Option<GpuAdapterInfo>,
    target_format: wgpu::TextureFormat,
    scene: OnceLock<ScenePipelines>,
    presenter: Option<SoftwarePresenter>,
    terrain_bgl: wgpu::BindGroupLayout,
    instanced_bgl: wgpu::BindGroupLayout,
    fog_bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    instance_capacity: usize,
    low_instance_frames: u32,
    instance_staging: Vec<u8>,
    terrain_tex: wgpu::Texture,
    terrain_size: (u32, u32),
    uploaded_terrain_fingerprint: Option<(u64, u64)>,
    terrain_upload_count: u64,
    terrain_bind_group: wgpu::BindGroup,
    fog_tex: wgpu::Texture,
    fog_size: (u32, u32),
    fog_sampler: wgpu::Sampler,
    fog_bind_group: wgpu::BindGroup,
    uploaded_atlas_generation: AtomicU64,
    // Must remain the LAST field so `Drop::drop` can park `WGPU_CPU_LOCK` here and keep it
    // locked while Rust drops every `wgpu` handle above in declaration order.
    warp_drop_guard: Option<SendLockGuard>,
}

struct ScenePipelines {
    terrain_pipeline: wgpu::RenderPipeline,
    instanced_alpha_pipeline: wgpu::RenderPipeline,
    instanced_additive_pipeline: wgpu::RenderPipeline,
    fog_pipeline: wgpu::RenderPipeline,
    unit_atlas_tex: wgpu::Texture,
    _prop_atlas_tex: wgpu::Texture,
    instanced_bind_group: wgpu::BindGroup,
}

// Software Vulkan otherwise keeps both copies of every atlas and compiles
// all scene shaders into native code. Rasterize once with the CPU sampler and
// let wgpu composite the full-resolution image into the surface.
struct SoftwarePresenter {
    blitter: wgpu::util::TextureBlitter,
    texture: Option<wgpu::Texture>,
}

impl SoftwarePresenter {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        Self {
            blitter: wgpu::util::TextureBlitter::new(device, format),
            texture: None,
        }
    }

    fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        frame: &PreparedFrame,
        atlas: &UnitAtlas,
    ) -> FrameStats {
        let (w, h) = (frame.viewport_width, frame.viewport_height);
        if self
            .texture
            .as_ref()
            .is_some_and(|t| t.width() != w || t.height() != h)
        {
            self.texture = None;
        }
        let texture = self.texture.get_or_insert_with(|| {
            create_r8_texture(
                device,
                "rw-software-frame",
                w,
                h,
                wgpu::TextureFormat::Rgba8Unorm,
            )
        });
        software::stream_frame(frame, atlas, |y, height, rgba| {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    origin: wgpu::Origin3d { x: 0, y, z: 0 },
                    ..texture.as_image_copy()
                },
                rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width: w,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            // Flush every strip to recycle staging allocations before the next one.
            queue.submit([]);
        });
        self.blitter.copy(
            device,
            encoder,
            &texture.create_view(&wgpu::TextureViewDescriptor::default()),
            view,
        );
        FrameStats {
            draw_calls: 1,
            instance_count: u32::try_from(frame.instances.len()).unwrap_or(u32::MAX),
            vram_estimate_bytes: frame.vram_estimate_bytes,
            used_gpu: true,
            strategic_blend: frame.uniforms.camera[3],
        }
    }
}

impl fmt::Debug for CyberpunkRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CyberpunkRenderer")
            .field("target_format", &self.target_format)
            .field("instance_capacity", &self.instance_capacity)
            .field("terrain_size", &self.terrain_size)
            .field("fog_size", &self.fog_size)
            .finish_non_exhaustive()
    }
}

/// Process-wide shared `wgpu::Instance` reused across headless device requests so
/// DXGI / software drivers never race factory creation and teardown across threads.
static WGPU_INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();

fn shared_wgpu_instance() -> &'static wgpu::Instance {
    WGPU_INSTANCE
        .get_or_init(|| wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle()))
}

/// Safe `Send` mutex lock whose guard can be stored in `CyberpunkRenderer` during `Drop`
/// so `WGPU_CPU_LOCK` stays held across every `wgpu` field destructor without `unsafe`.
struct SendLock {
    locked: Mutex<bool>,
    cvar: Condvar,
}

impl SendLock {
    const fn new() -> Self {
        Self {
            locked: Mutex::new(false),
            cvar: Condvar::new(),
        }
    }

    fn lock(&'static self) -> SendLockGuard {
        let mut locked = self.locked.lock().unwrap_or_else(PoisonError::into_inner);
        while *locked {
            locked = self
                .cvar
                .wait(locked)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *locked = true;
        SendLockGuard(self)
    }
}

struct SendLockGuard(&'static SendLock);

impl Drop for SendLockGuard {
    fn drop(&mut self) {
        let mut locked = self.0.locked.lock().unwrap_or_else(PoisonError::into_inner);
        *locked = false;
        self.0.cvar.notify_one();
    }
}

/// Serializes headless `wgpu` adapter + device creation (and on Windows CPU software
/// adapters, DX12 WARP shader compilation, submission, and teardown) across threads so
/// software drivers never race device initialization or JIT compilation.
static WGPU_CPU_LOCK: SendLock = SendLock::new();

/// Process-wide shared headless [`CyberpunkRenderer`] reused by one-shot offscreen helpers
/// (`render_snapshot_to_rgba*` / `render_snapshot_to_png*`), avoiding repeated device
/// creation/destruction crashes under parallel tests and cutting offscreen latency.
static HEADLESS_RENDERER: OnceLock<Mutex<Option<CyberpunkRenderer>>> = OnceLock::new();

impl Drop for CyberpunkRenderer {
    fn drop(&mut self) {
        if cfg!(target_os = "windows") && self.is_cpu_adapter {
            // Park the lock guard in the final struct field BEFORE polling so `WGPU_CPU_LOCK`
            // remains held throughout the drop of every `wgpu` resource and `self.device`.
            self.warp_drop_guard = Some(WGPU_CPU_LOCK.lock());
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
    }
}

/// Runs `render` against the process-wide shared headless [`CyberpunkRenderer`] under a
/// global mutex, automatically creating it on first use and resetting transient match buffers
/// afterward.
///
/// Reusing a single process-wide headless device avoids concurrent device creation/teardown
/// crashes on software GPU drivers (notably Windows DX12 WARP) and eliminates repeated atlas
/// uploads across offscreen captures.
///
/// # Errors
/// Returns [`RenderError::AdapterUnavailable`] or [`RenderError::DeviceRequest`] if no usable
/// `wgpu` adapter exists, or propagates any [`RenderError`] returned by `render`.
pub fn with_shared_headless_renderer<T>(
    render: impl FnOnce(&mut CyberpunkRenderer) -> Result<T, RenderError>,
) -> Result<T, RenderError> {
    let mutex = HEADLESS_RENDERER.get_or_init(|| Mutex::new(None));
    let mut slot = match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            // A prior caller panicked inside `render`; discard any dirty or broken renderer.
            *guard = None;
            guard
        }
    };
    let mut renderer = match slot.take() {
        Some(existing) => existing,
        None => CyberpunkRenderer::new_headless()?,
    };
    let result = render(&mut renderer);
    if result.is_ok() || matches!(&result, Err(RenderError::Budget(_))) {
        renderer.reset_match_resources();
        *slot = Some(renderer);
    }
    // On panic or non-budget `RenderError`, `renderer` is dropped immediately (under
    // `WGPU_CPU_LOCK` via `Drop`) without touching broken GPU resources and `*slot` stays `None`.
    result
}

impl CyberpunkRenderer {
    /// Initializes a headless `wgpu` renderer targeting `Rgba8Unorm` offscreen textures.
    ///
    /// Attempts hardware GPU adapters first (Vulkan/Metal/DX12/GL), then falls back to
    /// software `wgpu` adapters (e.g. Mesa llvmpipe) if hardware is unavailable.
    ///
    /// # Errors
    /// Returns [`RenderError::AdapterUnavailable`] or [`RenderError::DeviceRequest`] if
    /// no usable `wgpu` adapter exists on the host.
    pub fn new_headless() -> Result<Self, RenderError> {
        let _guard = WGPU_CPU_LOCK.lock();
        let adapter = block_on(request_best_adapter(shared_wgpu_instance()))?;
        Self::from_adapter(&adapter, "rw-render-headless-device")
    }

    /// Initializes a headless `wgpu` renderer strictly requiring a **real hardware GPU**
    /// (`IntegratedGpu` or `DiscreteGpu` — refuses CPU software adapters like `llvmpipe`).
    ///
    /// # Errors
    /// Returns [`RenderError::AdapterUnavailable`] if no hardware GPU adapter is available,
    /// or [`RenderError::DeviceRequest`] if logical device creation fails.
    pub fn new_headless_hardware() -> Result<Self, RenderError> {
        let _guard = WGPU_CPU_LOCK.lock();
        let adapter = block_on(request_hardware_adapter(shared_wgpu_instance()))?;
        Self::from_adapter(&adapter, "rw-render-hw-smoke-device")
    }

    fn lock_warp_cpu(&self) -> Option<SendLockGuard> {
        if cfg!(target_os = "windows") && self.is_cpu_adapter {
            Some(WGPU_CPU_LOCK.lock())
        } else {
            None
        }
    }

    fn from_adapter(adapter: &wgpu::Adapter, label: &str) -> Result<Self, RenderError> {
        let raw_info = adapter.get_info();
        let gpu_info = GpuAdapterInfo::from_wgpu(&raw_info);
        debug!(
            name = %gpu_info.name,
            backend = %gpu_info.backend,
            device_type = %gpu_info.device_type,
            driver = %gpu_info.driver,
            "initialized headless wgpu adapter"
        );
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some(label),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .map_err(|err| RenderError::DeviceRequest(err.to_string()))?;

        Ok(Self::from_device_with_info_inner(
            device,
            queue,
            wgpu::TextureFormat::Rgba8Unorm,
            Some(gpu_info),
            true,
        ))
    }

    /// Creates a [`CyberpunkRenderer`] from an existing `wgpu::Device`, `wgpu::Queue`,
    /// and swapchain/render-target [`wgpu::TextureFormat`] (used by `crates/client`).
    #[must_use]
    pub fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        Self::from_device_with_info(device, queue, target_format, None)
    }

    /// Creates a [`CyberpunkRenderer`] with explicit [`GpuAdapterInfo`] metadata attached.
    #[must_use]
    pub fn from_device_with_info(
        device: wgpu::Device,
        queue: wgpu::Queue,
        target_format: wgpu::TextureFormat,
        adapter_info: Option<GpuAdapterInfo>,
    ) -> Self {
        Self::from_device_with_info_inner(device, queue, target_format, adapter_info, false)
    }

    fn from_device_with_info_inner(
        device: wgpu::Device,
        queue: wgpu::Queue,
        target_format: wgpu::TextureFormat,
        adapter_info: Option<GpuAdapterInfo>,
        lock_held: bool,
    ) -> Self {
        let software = device.adapter_info().device_type == wgpu::DeviceType::Cpu;
        let _warp_guard = if cfg!(target_os = "windows") && software && !lock_held {
            Some(WGPU_CPU_LOCK.lock())
        } else {
            None
        };

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rw-frame-uniforms"),
            size: FRAME_UNIFORMS_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instance_buf = create_instance_buffer(&device, instance_capacity(0));

        let (terrain_bgl, instanced_bgl, fog_bgl) = build_bind_group_layouts(&device);
        let terrain_tex = create_r8_texture(
            &device,
            "rw-terrain-tex",
            1,
            1,
            wgpu::TextureFormat::Rgba8Uint,
        );
        let terrain_bind_group =
            create_terrain_bind_group(&device, &terrain_bgl, &uniform_buf, &terrain_tex);

        let fog_tex = create_r8_texture(&device, "rw-fog-tex", 1, 1, wgpu::TextureFormat::R8Unorm);
        let fog_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rw-fog-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let fog_bind_group =
            create_fog_bind_group(&device, &fog_bgl, &uniform_buf, &fog_tex, &fog_sampler);

        let presenter = software.then(|| SoftwarePresenter::new(&device, target_format));
        let atlas = active_unit_atlas();
        let renderer = Self {
            device,
            queue,
            is_cpu_adapter: software,
            adapter_info,
            target_format,
            scene: OnceLock::new(),
            presenter,
            terrain_bgl,
            instanced_bgl,
            fog_bgl,
            uniform_buf,
            instance_buf,
            instance_capacity: instance_capacity(0),
            low_instance_frames: 0,
            instance_staging: Vec::new(),
            terrain_tex,
            terrain_size: (1, 1),
            uploaded_terrain_fingerprint: None,
            terrain_upload_count: 0,
            terrain_bind_group,
            fog_tex,
            fog_size: (1, 1),
            fog_sampler,
            fog_bind_group,
            uploaded_atlas_generation: AtomicU64::new(atlas.generation()),
            warp_drop_guard: None,
        };
        if !software {
            renderer.scene(&atlas);
        }
        renderer
    }

    fn scene(&self, atlas: &UnitAtlas) -> &ScenePipelines {
        self.scene.get_or_init(|| {
            let device = &self.device;
            let queue = &self.queue;

            let unit_atlas_tex =
                create_atlas_texture(device, queue, "rw-unit-atlas", atlas.texture());
            let prop_atlas_tex = create_atlas_texture(
                device,
                queue,
                "rw-prop-atlas",
                global_prop_atlas().texture(),
            );
            let instanced_bind_group = create_instanced_bind_group(
                device,
                &self.instanced_bgl,
                &self.uniform_buf,
                &unit_atlas_tex,
                &prop_atlas_tex,
            );
            let (
                terrain_pipeline,
                instanced_alpha_pipeline,
                instanced_additive_pipeline,
                fog_pipeline,
            ) = build_pipelines(
                device,
                self.target_format,
                &self.terrain_bgl,
                &self.instanced_bgl,
                &self.fog_bgl,
            );
            ScenePipelines {
                terrain_pipeline,
                instanced_alpha_pipeline,
                instanced_additive_pipeline,
                fog_pipeline,
                unit_atlas_tex,
                _prop_atlas_tex: prop_atlas_tex,
                instanced_bind_group,
            }
        })
    }

    /// Returns a reference to the underlying `wgpu::Device`.
    #[must_use]
    pub const fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Returns a reference to the underlying `wgpu::Queue`.
    #[must_use]
    pub const fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Returns metadata describing the backing `wgpu` adapter, if captured during initialization.
    #[must_use]
    pub const fn adapter_info(&self) -> Option<&GpuAdapterInfo> {
        self.adapter_info.as_ref()
    }

    /// Renders `snapshot` into an arbitrary [`wgpu::TextureView`] (live desktop presentation).
    ///
    /// CPU adapters rasterize with the same full-resolution sampler as headless
    /// screenshots, then use one wgpu draw to present the image. Hardware
    /// automatically re-uploads the GPU unit atlas texture whenever [`crate::active_unit_atlas_generation`]
    /// has incremented (e.g. after loading/reloading community mod PNG sprites).
    ///
    /// If the frame exceeds [`PERF_BUDGETS`] (for example on 6K / dual-4K desktops), a warning is
    /// logged via `tracing::warn!` and rendering continues so the live window never freezes blank.
    /// Strict budget enforcement remains active on [`Self::render_to_rgba`] and headless tests.
    ///
    /// # Errors
    /// Returns [`RenderError::Budget`] with [`RenderBudgetError::TextureDimensionExceeded`] if
    /// terrain, fog, or software-presenter dimensions exceed `max_texture_dimension_2d`.
    pub fn render_to_view(
        &mut self,
        view: &wgpu::TextureView,
        snapshot: &RenderSnapshot,
        width: u32,
        height: u32,
    ) -> Result<FrameStats, RenderError> {
        let w = width.max(1);
        let h = height.max(1);
        let atlas = active_unit_atlas();
        let prepared = prepare_frame_with_atlas::<std::collections::hash_map::RandomState>(
            snapshot, None, &atlas, w, h,
        );
        self.present_frame(view, prepared, &atlas)
    }

    /// Presents a viewer-filtered frame with overhead cargo and seen shell state.
    ///
    /// # Errors
    /// Same live presentation policy as [`Self::render_to_view`].
    pub fn render_to_view_with_presentation(
        &mut self,
        view: &wgpu::TextureView,
        snapshot: &RenderSnapshot,
        width: u32,
        height: u32,
        viewer: rw_types::TeamId,
        presentation: &crate::ViewerPresentation,
    ) -> Result<FrameStats, RenderError> {
        let atlas = active_unit_atlas();
        let prepared = crate::prepare_frame_with_presentation(
            snapshot,
            &atlas,
            width,
            height,
            viewer,
            presentation,
        );
        self.present_frame(view, prepared, &atlas)
    }

    /// Presents a viewer-filtered frame with overhead cargo and seen shell state while reusing an
    /// immutable [`crate::SharedMapStatic`] cache to skip per-frame terrain re-hashing (`RND-006`).
    ///
    /// # Errors
    /// Same live presentation policy as [`Self::render_to_view`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_view_with_presentation_and_shared_map(
        &mut self,
        view: &wgpu::TextureView,
        snapshot: &RenderSnapshot,
        shared_map: &crate::SharedMapStatic,
        width: u32,
        height: u32,
        viewer: rw_types::TeamId,
        presentation: &crate::ViewerPresentation,
    ) -> Result<FrameStats, RenderError> {
        let atlas = active_unit_atlas();
        let prepared = crate::prepare_frame_with_presentation_and_shared_map(
            snapshot,
            shared_map,
            &atlas,
            width,
            height,
            viewer,
            presentation,
        );
        self.present_frame(view, prepared, &atlas)
    }

    fn present_frame(
        &mut self,
        view: &wgpu::TextureView,
        prepared: PreparedFrame,
        atlas: &UnitAtlas,
    ) -> Result<FrameStats, RenderError> {
        let _warp_guard = self.lock_warp_cpu();
        let (w, h) = (prepared.viewport_width, prepared.viewport_height);
        let max_dim = self.device.limits().max_texture_dimension_2d;
        validate_offscreen_dimensions(prepared.terrain_width, prepared.terrain_height, max_dim)?;
        if prepared.has_fog {
            validate_offscreen_dimensions(prepared.fog_width, prepared.fog_height, max_dim)?;
        }
        if self.presenter.is_some() {
            validate_offscreen_dimensions(w, h, max_dim)?;
        }
        let prepared = if self.presenter.is_some() {
            // The blit uses one additional full-size texture. Scene resources
            // may still be resident from a previous offscreen capture.
            let mut frame = prepared;
            frame.draw_calls = 1;
            frame.vram_estimate_bytes = crate::batch::estimate_resident_bytes(
                w,
                h,
                u64::from(self.terrain_size.0) * u64::from(self.terrain_size.1) * 4,
                u64::from(self.fog_size.0) * u64::from(self.fog_size.1),
                self.instance_buf.size(),
                self.scene.get().is_some(),
            )
            .saturating_add((u64::from(w) * u64::from(h)).saturating_mul(4));
            frame
        } else {
            self.account_for_retained_resources(prepared)
        };
        if let Err(err) = validate_prepared_budgets(&prepared) {
            warn!(
                error = %err,
                width = w,
                height = h,
                draw_calls = prepared.draw_calls,
                vram_estimate_mb = prepared.vram_estimate_bytes / (1024 * 1024),
                "live render_to_view exceeded PERF_BUDGETS; continuing presentation"
            );
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rw-frame-encoder"),
            });
        let stats = if let Some(presenter) = &mut self.presenter {
            presenter.render(
                &self.device,
                &self.queue,
                &mut encoder,
                view,
                &prepared,
                atlas,
            )
        } else {
            self.sync_unit_atlas_unlocked(atlas);
            self.encode_prepared(&mut encoder, view, &prepared)
        };
        self.queue.submit(Some(encoder.finish()));
        Ok(stats)
    }

    /// Releases high-water transient GPU buffers and textures (`instance_buf`, `fog_tex`,
    /// `terrain_tex`, software blit target, and CPU instance staging) back to baseline sizes.
    ///
    /// Invoke on match end, map switch, or return to main menu so prior late-game spikes never
    /// permanently inflate resident VRAM accounting.
    pub fn reset_match_resources(&mut self) {
        let _warp_guard = self.lock_warp_cpu();
        if self.instance_capacity > BASE_INSTANCE_CAPACITY {
            self.instance_buf = create_instance_buffer(&self.device, BASE_INSTANCE_CAPACITY);
            self.instance_capacity = BASE_INSTANCE_CAPACITY;
        }
        self.low_instance_frames = 0;
        self.instance_staging.clear();
        self.instance_staging
            .shrink_to(BASE_INSTANCE_CAPACITY * GPU_INSTANCE_BYTES);

        if self.fog_size != (1, 1) {
            self.shrink_fog_texture_to_1x1();
        }
        if self.terrain_size != (1, 1) {
            self.terrain_tex = create_r8_texture(
                &self.device,
                "rw-terrain-tex",
                1,
                1,
                wgpu::TextureFormat::Rgba8Uint,
            );
            self.terrain_size = (1, 1);
            self.terrain_bind_group = create_terrain_bind_group(
                &self.device,
                &self.terrain_bgl,
                &self.uniform_buf,
                &self.terrain_tex,
            );
            self.uploaded_terrain_fingerprint = None;
        }
        if let Some(presenter) = &mut self.presenter {
            presenter.texture = None;
        }
    }

    fn shrink_fog_texture_to_1x1(&mut self) {
        self.fog_tex = create_r8_texture(
            &self.device,
            "rw-fog-tex",
            1,
            1,
            wgpu::TextureFormat::R8Unorm,
        );
        self.fog_size = (1, 1);
        self.fog_bind_group = create_fog_bind_group(
            &self.device,
            &self.fog_bgl,
            &self.uniform_buf,
            &self.fog_tex,
            &self.fog_sampler,
        );
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.fog_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255_u8],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(1),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Uploads a custom [`UnitAtlas`] (e.g., after registering community-modded units) to the GPU,
    /// invalidating the cached active atlas generation so subsequent `sync_unit_atlas` calls
    /// cleanly restore the active global atlas instead of silently rendering the stale custom one.
    pub fn upload_unit_atlas(&self, atlas: &UnitAtlas) {
        let _warp_guard = self.lock_warp_cpu();
        self.upload_unit_atlas_unlocked(atlas);
    }

    fn upload_unit_atlas_unlocked(&self, atlas: &UnitAtlas) {
        if let Some(scene) = self.scene.get() {
            upload_atlas_pixels(
                &self.device,
                &self.queue,
                &scene.unit_atlas_tex,
                atlas.texture(),
            );
        } else {
            self.scene(atlas);
        }
        self.uploaded_atlas_generation
            .store(u64::MAX, Ordering::Relaxed);
    }

    /// Ensures the resident GPU unit atlas matches `atlas`, uploading only when its generation
    /// differs from the last uploaded generation. Returns `true` if an upload occurred.
    pub fn sync_unit_atlas(&mut self, atlas: &UnitAtlas) -> bool {
        let _warp_guard = self.lock_warp_cpu();
        self.sync_unit_atlas_unlocked(atlas)
    }

    fn sync_unit_atlas_unlocked(&mut self, atlas: &UnitAtlas) -> bool {
        if self.scene.get().is_some()
            && self.uploaded_atlas_generation.load(Ordering::Relaxed) == atlas.generation()
        {
            false
        } else {
            self.upload_unit_atlas_unlocked(atlas);
            self.uploaded_atlas_generation
                .store(atlas.generation(), Ordering::Relaxed);
            true
        }
    }

    /// Returns the total number of GPU `terrain_tex` texture uploads performed by this renderer.
    ///
    /// Stays constant across consecutive frames of the same static map thanks to fingerprint caching!
    #[must_use]
    pub const fn terrain_upload_count(&self) -> u64 {
        self.terrain_upload_count
    }

    /// Returns the `128`-bit fingerprint of the terrain currently resident in GPU VRAM, if any.
    #[must_use]
    pub const fn uploaded_terrain_fingerprint(&self) -> Option<(u64, u64)> {
        self.uploaded_terrain_fingerprint
    }

    /// Generation selected for the GPU atlas. Software surfaces defer its upload
    /// until the first explicit GPU render.
    #[must_use]
    pub fn uploaded_atlas_generation(&self) -> u64 {
        self.uploaded_atlas_generation.load(Ordering::Relaxed)
    }

    /// Renders `snapshot` into an offscreen `wgpu::Texture` and reads back tight `RGBA8` pixels.
    ///
    /// # Errors
    /// Returns [`RenderError::Budget`] if budgets are exceeded or [`RenderError::BufferMap`]
    /// if GPU readback fails.
    pub fn render_to_rgba(
        &mut self,
        snapshot: &RenderSnapshot,
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, FrameStats), RenderError> {
        let w = width.max(1);
        let h = height.max(1);
        let atlas = active_unit_atlas();
        let _ = self.sync_unit_atlas(&atlas);
        let prepared = prepare_frame_with_atlas::<std::collections::hash_map::RandomState>(
            snapshot, None, &atlas, w, h,
        );
        self.render_prepared_to_rgba_gpu(prepared)
    }

    /// Renders a screenshot with the same viewer-local state as the live view.
    ///
    /// # Errors
    /// As for [`Self::render_to_rgba`], including strict resident memory checks.
    pub fn render_to_rgba_with_presentation(
        &mut self,
        snapshot: &RenderSnapshot,
        width: u32,
        height: u32,
        viewer: rw_types::TeamId,
        presentation: &crate::ViewerPresentation,
    ) -> Result<(Vec<u8>, FrameStats), RenderError> {
        let atlas = active_unit_atlas();
        self.sync_unit_atlas(&atlas);
        let prepared = crate::prepare_frame_with_presentation(
            snapshot,
            &atlas,
            width,
            height,
            viewer,
            presentation,
        );
        self.render_prepared_to_rgba_gpu(prepared)
    }

    /// Renders `snapshot` with explicit per-unit `code_name` slugs resolved against the active
    /// bespoke cyberpunk [`UnitAtlas`].
    ///
    /// # Errors
    /// Returns [`RenderError::Budget`] or [`RenderError::BufferMap`] on failure.
    pub fn render_to_rgba_with_unit_names<S: BuildHasher>(
        &mut self,
        snapshot: &RenderSnapshot,
        unit_code_names: &HashMap<UnitId, String, S>,
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, FrameStats), RenderError> {
        let w = width.max(1);
        let h = height.max(1);
        let atlas = active_unit_atlas();
        let _ = self.sync_unit_atlas(&atlas);
        let prepared = prepare_frame_with_atlas(snapshot, Some(unit_code_names), &atlas, w, h);
        self.render_prepared_to_rgba_gpu(prepared)
    }

    /// Renders `snapshot` using an explicit [`UnitAtlas`] (automatically uploaded to GPU).
    ///
    /// # Errors
    /// Returns [`RenderError::Budget`] or [`RenderError::BufferMap`] on failure.
    pub fn render_to_rgba_with_atlas<S: BuildHasher>(
        &mut self,
        snapshot: &RenderSnapshot,
        unit_code_names: Option<&HashMap<UnitId, String, S>>,
        atlas: &UnitAtlas,
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, FrameStats), RenderError> {
        let w = width.max(1);
        let h = height.max(1);
        self.upload_unit_atlas(atlas);
        let prepared = prepare_frame_with_atlas(snapshot, unit_code_names, atlas, w, h);
        self.render_prepared_to_rgba_gpu(prepared)
    }

    fn planned_instance_capacity(&self, needed: usize) -> usize {
        let should_shrink = self.instance_capacity > BASE_INSTANCE_CAPACITY
            && needed <= self.instance_capacity / 4
            && self.low_instance_frames.saturating_add(1) >= INSTANCE_SHRINK_HYSTERESIS_FRAMES;
        if needed > self.instance_capacity || should_shrink {
            instance_capacity(needed)
        } else {
            self.instance_capacity
        }
    }

    // Account for actual GPU buffer residency after this frame's grow/shrink & fog policy.
    fn account_for_retained_resources(&self, mut frame: PreparedFrame) -> PreparedFrame {
        let fog_bytes = if frame.has_fog {
            frame.fog_texels.len()
        } else {
            1
        };
        let planned_cap = self.planned_instance_capacity(frame.instances.len());
        frame.vram_estimate_bytes = crate::batch::estimate_vram_bytes(
            frame.viewport_width,
            frame.viewport_height,
            frame.terrain_rgba.len(),
            fog_bytes,
            planned_cap,
        );
        frame
    }

    #[allow(clippy::too_many_lines)]
    fn render_prepared_to_rgba_gpu(
        &mut self,
        prepared: PreparedFrame,
    ) -> Result<(Vec<u8>, FrameStats), RenderError> {
        let _warp_guard = self.lock_warp_cpu();
        // Drop the cached surface image when switching to strict offscreen rendering.
        if let Some(presenter) = &mut self.presenter {
            presenter.texture = None;
        }
        let prepared = self.account_for_retained_resources(prepared);
        let (w, h) = (prepared.viewport_width, prepared.viewport_height);
        validate_prepared_budgets(&prepared)?;
        let max_dim = self.device.limits().max_texture_dimension_2d;
        validate_offscreen_dimensions(w, h, max_dim)?;
        validate_offscreen_dimensions(prepared.terrain_width, prepared.terrain_height, max_dim)?;
        if prepared.has_fog {
            validate_offscreen_dimensions(prepared.fog_width, prepared.fog_height, max_dim)?;
        }

        let unpadded_bpr = w.saturating_mul(4);
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align).saturating_mul(align);
        let readback_size = u64::from(padded_bpr).saturating_mul(u64::from(h));
        if readback_size > self.device.limits().max_buffer_size {
            let estimated_mb =
                u32::try_from(readback_size.div_ceil(1024 * 1024)).unwrap_or(u32::MAX);
            return Err(RenderError::Budget(RenderBudgetError::VramBudgetExceeded {
                estimated_mb,
                limit_mb: PERF_BUDGETS.max_vram_mb,
            }));
        }

        let target_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rw-offscreen-target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rw-offscreen-readback"),
            size: readback_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rw-offscreen-encoder"),
            });
        let stats = self.encode_prepared(&mut encoder, &view, &prepared);

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_tex,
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
        self.queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|err| RenderError::BufferMap(err.to_string()))?;
        rx.recv()
            .map_err(|err| RenderError::BufferMap(err.to_string()))?
            .map_err(|err| RenderError::BufferMap(err.to_string()))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|err| RenderError::BufferMap(err.to_string()))?;
        let mut rgba =
            Vec::with_capacity((w as usize).saturating_mul(h as usize).saturating_mul(4));
        for row in 0..(h as usize) {
            let start = row.saturating_mul(padded_bpr as usize);
            let end = start.saturating_add(unpadded_bpr as usize);
            rgba.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        readback_buf.unmap();
        swizzle_bgra_to_rgba_in_place(self.target_format, &mut rgba);
        decode_srgb_readback_in_place(self.target_format, &mut rgba);

        Ok((rgba, stats))
    }

    #[allow(clippy::too_many_lines)]
    fn encode_prepared(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        prepared: &PreparedFrame,
    ) -> FrameStats {
        self.upload_frame_resources(prepared);
        let scene = self
            .scene
            .get()
            .unwrap_or_else(|| self.scene(&active_unit_atlas()));

        let mut draw_calls = 0_u32;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rw-cyberpunk-main-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.02,
                            g: 0.03,
                            b: 0.06,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // Pass 1: Procedural cyberpunk terrain & neon tactical grid (1 draw call).
            pass.set_pipeline(&scene.terrain_pipeline);
            pass.set_bind_group(0, &self.terrain_bind_group, &[]);
            pass.draw(0..3, 0..1);
            draw_calls += 1;

            // Instanced passes sharing one vertex buffer (0..=8 draw calls).
            let ranges = &prepared.ranges;
            if ranges.ground_and_props_contiguous() {
                let ground_and_props = ranges.ground_and_props_range();
                draw_calls += draw_instanced_batch(
                    &mut pass,
                    &scene.instanced_alpha_pipeline,
                    &scene.instanced_bind_group,
                    &self.instance_buf,
                    &ground_and_props,
                );
            } else {
                draw_calls += draw_instanced_batch(
                    &mut pass,
                    &scene.instanced_alpha_pipeline,
                    &scene.instanced_bind_group,
                    &self.instance_buf,
                    &ranges.ground_props_alpha,
                );
                draw_calls += draw_instanced_batch(
                    &mut pass,
                    &scene.instanced_alpha_pipeline,
                    &scene.instanced_bind_group,
                    &self.instance_buf,
                    &ranges.ground_alpha,
                );
                draw_calls += draw_instanced_batch(
                    &mut pass,
                    &scene.instanced_alpha_pipeline,
                    &scene.instanced_bind_group,
                    &self.instance_buf,
                    &ranges.map_props_alpha,
                );
            }
            draw_calls += draw_instanced_batch(
                &mut pass,
                &scene.instanced_additive_pipeline,
                &scene.instanced_bind_group,
                &self.instance_buf,
                &ranges.underlay_additive,
            );
            draw_calls += draw_instanced_batch(
                &mut pass,
                &scene.instanced_alpha_pipeline,
                &scene.instanced_bind_group,
                &self.instance_buf,
                &ranges.unit_hulls,
            );
            draw_calls += draw_instanced_batch(
                &mut pass,
                &scene.instanced_additive_pipeline,
                &scene.instanced_bind_group,
                &self.instance_buf,
                &ranges.ordnance_additive,
            );
            draw_calls += draw_instanced_batch(
                &mut pass,
                &scene.instanced_additive_pipeline,
                &scene.instanced_bind_group,
                &self.instance_buf,
                &ranges.shields_shockwaves,
            );

            // Fog-of-war shroud pass above battlefield units/VFX, below tactical overlays & radar!
            if prepared.has_fog {
                pass.set_pipeline(&scene.fog_pipeline);
                pass.set_bind_group(0, &self.fog_bind_group, &[]);
                pass.draw(0..3, 0..1);
                draw_calls += 1;
            }

            draw_calls += draw_instanced_batch(
                &mut pass,
                &scene.instanced_additive_pipeline,
                &scene.instanced_bind_group,
                &self.instance_buf,
                &ranges.seen_shells,
            );

            // Tactical overlays (flank ghost routes, AA threat rings, brackets, bars, radar).
            draw_calls += draw_instanced_batch(
                &mut pass,
                &scene.instanced_alpha_pipeline,
                &scene.instanced_bind_group,
                &self.instance_buf,
                &ranges.overlays_alpha,
            );

            // Strategic-zoom tactical icons.
            draw_calls += draw_instanced_batch(
                &mut pass,
                &scene.instanced_alpha_pipeline,
                &scene.instanced_bind_group,
                &self.instance_buf,
                &ranges.strategic_icons,
            );
        }

        FrameStats {
            draw_calls,
            instance_count: u32::try_from(prepared.instances.len()).unwrap_or(u32::MAX),
            vram_estimate_bytes: prepared.vram_estimate_bytes,
            used_gpu: true,
            strategic_blend: prepared.uniforms.camera[3],
        }
    }

    #[allow(clippy::too_many_lines)]
    fn upload_frame_resources(&mut self, prepared: &PreparedFrame) {
        self.queue
            .write_buffer(&self.uniform_buf, 0, &prepared.uniforms.to_bytes());

        let needed = prepared.instances.len();
        if needed > self.instance_capacity {
            let new_cap = instance_capacity(needed);
            self.instance_buf = create_instance_buffer(&self.device, new_cap);
            self.instance_capacity = new_cap;
            self.low_instance_frames = 0;
        } else if self.instance_capacity > BASE_INSTANCE_CAPACITY
            && needed <= self.instance_capacity / 4
        {
            self.low_instance_frames = self.low_instance_frames.saturating_add(1);
            if self.low_instance_frames >= INSTANCE_SHRINK_HYSTERESIS_FRAMES {
                let new_cap = instance_capacity(needed);
                self.instance_buf = create_instance_buffer(&self.device, new_cap);
                self.instance_capacity = new_cap;
                self.low_instance_frames = 0;
                self.instance_staging
                    .shrink_to(new_cap * GPU_INSTANCE_BYTES);
            }
        } else {
            self.low_instance_frames = 0;
        }
        if !prepared.instances.is_empty() {
            prepared.write_instance_bytes_into(&mut self.instance_staging);
            self.queue
                .write_buffer(&self.instance_buf, 0, &self.instance_staging);
        }

        let terrain_resized =
            self.terrain_size != (prepared.terrain_width, prepared.terrain_height);
        let terrain_dirty = terrain_resized
            || self.uploaded_terrain_fingerprint != Some(prepared.terrain_fingerprint);
        if terrain_resized {
            self.terrain_tex = create_r8_texture(
                &self.device,
                "rw-terrain-tex",
                prepared.terrain_width,
                prepared.terrain_height,
                wgpu::TextureFormat::Rgba8Uint,
            );
            self.terrain_size = (prepared.terrain_width, prepared.terrain_height);
            self.terrain_bind_group = create_terrain_bind_group(
                &self.device,
                &self.terrain_bgl,
                &self.uniform_buf,
                &self.terrain_tex,
            );
        }
        if terrain_dirty {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.terrain_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &prepared.terrain_rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(prepared.terrain_width.saturating_mul(4)),
                    rows_per_image: Some(prepared.terrain_height),
                },
                wgpu::Extent3d {
                    width: prepared.terrain_width,
                    height: prepared.terrain_height,
                    depth_or_array_layers: 1,
                },
            );
            self.uploaded_terrain_fingerprint = Some(prepared.terrain_fingerprint);
            self.terrain_upload_count = self.terrain_upload_count.saturating_add(1);
        }

        if prepared.has_fog {
            if self.fog_size != (prepared.fog_width, prepared.fog_height) {
                self.fog_tex = create_r8_texture(
                    &self.device,
                    "rw-fog-tex",
                    prepared.fog_width,
                    prepared.fog_height,
                    wgpu::TextureFormat::R8Unorm,
                );
                self.fog_size = (prepared.fog_width, prepared.fog_height);
                self.fog_bind_group = create_fog_bind_group(
                    &self.device,
                    &self.fog_bgl,
                    &self.uniform_buf,
                    &self.fog_tex,
                    &self.fog_sampler,
                );
            }
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.fog_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &prepared.fog_texels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(prepared.fog_width),
                    rows_per_image: Some(prepared.fog_height),
                },
                wgpu::Extent3d {
                    width: prepared.fog_width,
                    height: prepared.fog_height,
                    depth_or_array_layers: 1,
                },
            );
        } else if self.fog_size != (1, 1) {
            self.shrink_fog_texture_to_1x1();
        }
    }
}

/// Renders a [`RenderSnapshot`] to tight `RGBA8` pixels using headless `wgpu` if an adapter
/// is available, automatically falling back to the shared-math CPU cyberpunk rasterizer.
///
/// # Errors
/// Returns [`RenderError::Budget`] if frame budgets are violated.
pub fn render_snapshot_to_rgba(
    snapshot: &RenderSnapshot,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, FrameStats), RenderError> {
    let w = width.max(1);
    let h = height.max(1);
    match with_shared_headless_renderer(|renderer| renderer.render_to_rgba(snapshot, w, h)) {
        Ok(res) => return Ok(res),
        Err(RenderError::Budget(err)) => return Err(RenderError::Budget(err)),
        Err(err) => {
            warn!(error = %err, "wgpu offscreen render failed; using CPU cyberpunk fallback");
        }
    }

    let prepared = prepare_frame(snapshot, w, h);
    validate_prepared_budgets(&prepared)?;
    let (rgba, stats) = software::render_prepared_to_rgba(&prepared);
    Ok((rgba, stats))
}

/// Renders a [`RenderSnapshot`] with explicit per-unit `code_name` slugs to tight `RGBA8` pixels.
///
/// # Errors
/// Returns [`RenderError::Budget`] if frame budgets are violated.
pub fn render_snapshot_to_rgba_with_unit_names<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    unit_code_names: &HashMap<UnitId, String, S>,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, FrameStats), RenderError> {
    let atlas = active_unit_atlas();
    render_snapshot_to_rgba_with_atlas(snapshot, Some(unit_code_names), &atlas, width, height)
}

/// Renders a [`RenderSnapshot`] using an explicit [`UnitAtlas`] to tight `RGBA8` pixels.
///
/// # Errors
/// Returns [`RenderError::Budget`] if frame budgets are violated.
pub fn render_snapshot_to_rgba_with_atlas<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    atlas: &UnitAtlas,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, FrameStats), RenderError> {
    let w = width.max(1);
    let h = height.max(1);
    match with_shared_headless_renderer(|renderer| {
        renderer.render_to_rgba_with_atlas(snapshot, unit_code_names, atlas, w, h)
    }) {
        Ok(res) => return Ok(res),
        Err(RenderError::Budget(err)) => return Err(RenderError::Budget(err)),
        Err(err) => {
            warn!(error = %err, "wgpu offscreen render failed; using CPU cyberpunk fallback");
        }
    }

    let prepared = prepare_frame_with_atlas(snapshot, unit_code_names, atlas, w, h);
    validate_prepared_budgets(&prepared)?;
    let (rgba, stats) = software::render_prepared_to_rgba_with_atlas(&prepared, atlas);
    Ok((rgba, stats))
}

/// Renders a [`RenderSnapshot`] offscreen and saves a crisp `RGBA8` PNG to `path`.
///
/// Uses headless `wgpu` offscreen rendering when available and automatically falls back
/// to the identical-palette CPU software rasterizer in GPU-less CI environments.
///
/// # Errors
/// Returns [`RenderError`] on budget violation, PNG encoding error, or filesystem I/O error.
pub fn render_snapshot_to_png(
    snapshot: &RenderSnapshot,
    width: u32,
    height: u32,
    path: impl AsRef<Path>,
) -> Result<FrameStats, RenderError> {
    let w = width.max(1);
    let h = height.max(1);
    let (rgba, stats) = render_snapshot_to_rgba(snapshot, w, h)?;
    write_rgba_png(&rgba, w, h, path)?;
    Ok(stats)
}

/// Renders a [`RenderSnapshot`] with explicit per-unit `code_name` slugs offscreen and saves PNG.
///
/// # Errors
/// Returns [`RenderError`] on budget violation, PNG encoding error, or filesystem I/O error.
pub fn render_snapshot_to_png_with_unit_names<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    unit_code_names: &HashMap<UnitId, String, S>,
    width: u32,
    height: u32,
    path: impl AsRef<Path>,
) -> Result<FrameStats, RenderError> {
    let atlas = active_unit_atlas();
    render_snapshot_to_png_with_atlas(snapshot, Some(unit_code_names), &atlas, width, height, path)
}

/// Renders a [`RenderSnapshot`] using an explicit [`UnitAtlas`] offscreen and saves PNG.
///
/// # Errors
/// Returns [`RenderError`] on budget violation, PNG encoding error, or filesystem I/O error.
pub fn render_snapshot_to_png_with_atlas<S: BuildHasher>(
    snapshot: &RenderSnapshot,
    unit_code_names: Option<&HashMap<UnitId, String, S>>,
    atlas: &UnitAtlas,
    width: u32,
    height: u32,
    path: impl AsRef<Path>,
) -> Result<FrameStats, RenderError> {
    let w = width.max(1);
    let h = height.max(1);
    let (rgba, stats) = render_snapshot_to_rgba_with_atlas(snapshot, unit_code_names, atlas, w, h)?;
    write_rgba_png(&rgba, w, h, path)?;
    Ok(stats)
}

/// Writes an `RGBA8` pixel buffer (`width * height * 4` bytes) to `path` as a PNG file.
///
/// # Errors
/// Returns [`RenderError::Io`] or [`RenderError::PngEncode`] on write/encoding failure.
pub fn write_rgba_png(
    rgba: &[u8],
    width: u32,
    height: u32,
    path: impl AsRef<Path>,
) -> Result<(), RenderError> {
    let path_ref = path.as_ref();
    if let Some(parent) = path_ref.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path_ref)?;
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .map_err(|err| RenderError::PngEncode(err.to_string()))?;
    png_writer
        .write_image_data(rgba)
        .map_err(|err| RenderError::PngEncode(err.to_string()))?;
    Ok(())
}

pub(crate) fn swizzle_bgra_to_rgba_in_place(format: wgpu::TextureFormat, pixels: &mut [u8]) {
    if matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    ) {
        for px in pixels.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
    }
}

/// Shaders emit already display-encoded RGB values directly; when `render_to_rgba` reads back
/// from an `*Srgb` target texture, undo the hardware linear-to-sRGB transfer so returned RGBA8
/// pixels match `Rgba8Unorm` readbacks without double-gamma shift.
pub(crate) fn decode_srgb_readback_in_place(format: wgpu::TextureFormat, pixels: &mut [u8]) {
    if !format.is_srgb() {
        return;
    }
    for px in pixels.as_chunks_mut::<4>().0 {
        for ch in &mut px[..3] {
            let s = f32::from(*ch) / 255.0;
            let lin = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                *ch = (lin.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
}

/// Validates that 2D texture dimensions fit strictly within a GPU's `max_texture_dimension_2d`
/// limit, returning [`RenderError::Budget`] instead of panicking inside `wgpu::Device::create_texture`.
///
/// # Errors
/// Returns [`RenderError::Budget`] with [`RenderBudgetError::TextureDimensionExceeded`] if either
/// dimension exceeds `max_texture_dimension_2d`.
pub const fn validate_offscreen_dimensions(
    width: u32,
    height: u32,
    max_texture_dimension_2d: u32,
) -> Result<(), RenderError> {
    if width > max_texture_dimension_2d || height > max_texture_dimension_2d {
        return Err(RenderError::Budget(
            RenderBudgetError::TextureDimensionExceeded {
                width,
                height,
                max_dimension: max_texture_dimension_2d,
            },
        ));
    }
    Ok(())
}

/// Validates that a [`PreparedFrame`] strictly satisfies desktop [`PERF_BUDGETS`]
/// (`draw_calls <= 20` and `vram_estimate_bytes < 150 MiB`).
///
/// # Errors
/// Returns [`RenderError::Budget`] if draw calls or estimated VRAM exceed [`PERF_BUDGETS`].
pub fn validate_prepared_budgets(prepared: &PreparedFrame) -> Result<(), RenderError> {
    if prepared.draw_calls > PERF_BUDGETS.max_draw_calls_per_frame {
        return Err(RenderError::Budget(
            RenderBudgetError::DrawCallBudgetExceeded {
                planned: prepared.draw_calls,
                limit: PERF_BUDGETS.max_draw_calls_per_frame,
            },
        ));
    }
    let max_bytes = u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024;
    if prepared.vram_estimate_bytes >= max_bytes {
        let estimated_mb =
            u32::try_from(prepared.vram_estimate_bytes / (1024 * 1024)).unwrap_or(u32::MAX);
        return Err(RenderError::Budget(RenderBudgetError::VramBudgetExceeded {
            estimated_mb,
            limit_mb: PERF_BUDGETS.max_vram_mb,
        }));
    }
    Ok(())
}

fn draw_instanced_batch<'a>(
    pass: &mut wgpu::RenderPass<'a>,
    pipeline: &'a wgpu::RenderPipeline,
    bind_group: &'a wgpu::BindGroup,
    instance_buf: &'a wgpu::Buffer,
    range: &std::ops::Range<u32>,
) -> u32 {
    if range.end <= range.start {
        return 0;
    }
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.set_vertex_buffer(0, instance_buf.slice(..));
    pass.draw(0..6, range.clone());
    1
}

async fn request_hardware_adapter(instance: &wgpu::Instance) -> Result<wgpu::Adapter, RenderError> {
    if let Ok(adapter) = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
    {
        let info = adapter.get_info();
        if matches!(
            info.device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
        ) {
            return Ok(adapter);
        }
    }

    // Enumerate adapters explicitly to find any hardware Vulkan/Metal/DX12 GPU
    let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
    if let Some(hw) = adapters.into_iter().find(|a| {
        matches!(
            a.get_info().device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
        )
    }) {
        return Ok(hw);
    }

    Err(RenderError::AdapterUnavailable)
}

async fn request_best_adapter(instance: &wgpu::Instance) -> Result<wgpu::Adapter, RenderError> {
    if let Ok(adapter) = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
    {
        return Ok(adapter);
    }

    instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|_| RenderError::AdapterUnavailable)
}

fn build_bind_group_layouts(
    device: &wgpu::Device,
) -> (
    wgpu::BindGroupLayout,
    wgpu::BindGroupLayout,
    wgpu::BindGroupLayout,
) {
    let terrain_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("rw-terrain-bgl"),
        entries: &[
            uniform_bgl_entry(0),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    });
    let instanced_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("rw-instanced-bgl"),
        entries: &[
            uniform_bgl_entry(0),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    });
    let fog_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("rw-fog-bgl"),
        entries: &[
            uniform_bgl_entry(0),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    (terrain_bgl, instanced_bgl, fog_bgl)
}

fn build_pipelines(
    device: &wgpu::Device,
    target_format: wgpu::TextureFormat,
    terrain_bgl: &wgpu::BindGroupLayout,
    instanced_bgl: &wgpu::BindGroupLayout,
    fog_bgl: &wgpu::BindGroupLayout,
) -> (
    wgpu::RenderPipeline,
    wgpu::RenderPipeline,
    wgpu::RenderPipeline,
    wgpu::RenderPipeline,
) {
    let terrain_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rw-terrain-wgsl"),
        source: wgpu::ShaderSource::Wgsl(TERRAIN_SHADER_SRC.into()),
    });
    let instanced_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rw-instanced-wgsl"),
        source: wgpu::ShaderSource::Wgsl(INSTANCED_SHADER_SRC.into()),
    });
    let fog_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rw-fog-wgsl"),
        source: wgpu::ShaderSource::Wgsl(FOG_SHADER_SRC.into()),
    });

    let terrain_pipeline = create_fullscreen_pipeline(
        device,
        "rw-terrain-pipeline",
        terrain_bgl,
        &terrain_shader,
        target_format,
        None,
    );
    let fog_pipeline = create_fullscreen_pipeline(
        device,
        "rw-fog-pipeline",
        fog_bgl,
        &fog_shader,
        target_format,
        Some(wgpu::BlendState::ALPHA_BLENDING),
    );
    let instanced_alpha_pipeline = create_instanced_pipeline(
        device,
        "rw-instanced-alpha-pipeline",
        instanced_bgl,
        &instanced_shader,
        target_format,
        wgpu::BlendState::ALPHA_BLENDING,
    );
    let instanced_additive_pipeline = create_instanced_pipeline(
        device,
        "rw-instanced-additive-pipeline",
        instanced_bgl,
        &instanced_shader,
        target_format,
        wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        },
    );

    (
        terrain_pipeline,
        instanced_alpha_pipeline,
        instanced_additive_pipeline,
        fog_pipeline,
    )
}

fn uniform_bgl_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rw-instance-buffer"),
        size: (capacity.saturating_mul(GPU_INSTANCE_BYTES)) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_atlas_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    atlas: Atlas<'_>,
) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: atlas.dim,
            height: atlas.dim,
            depth_or_array_layers: 1,
        },
        mip_level_count: MIP_COUNT,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    upload_atlas_pixels(device, queue, &tex, atlas);
    tex
}

fn upload_atlas_pixels(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    atlas: Atlas<'_>,
) {
    // CPU adapters back both the staging allocation and texture with system RAM.
    // Submit bounded strips so the next upload can reuse that staging memory.
    let software = device.adapter_info().device_type == wgpu::DeviceType::Cpu;
    atlas.for_each_level(|mip_level, pixels| {
        let dim = atlas.dim >> mip_level;
        if dim == 0 {
            return;
        }
        let stride = dim.saturating_mul(4);
        let rows = if software {
            (1024 * 1024 / stride).min(dim).max(1)
        } else {
            dim
        };
        for y in (0..dim).step_by(rows as usize) {
            let height = rows.min(dim - y);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level,
                    origin: wgpu::Origin3d { x: 0, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &pixels[(y * stride) as usize..((y + height) * stride) as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width: dim,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            if software {
                let submission = queue.submit([]);
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: None,
                });
            }
        }
    });
}

fn create_r8_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn create_instanced_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    unit_atlas_tex: &wgpu::Texture,
    prop_atlas_tex: &wgpu::Texture,
) -> wgpu::BindGroup {
    let unit_atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("rw-atlas-sampler"),
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let unit_atlas_view = unit_atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let prop_atlas_view = prop_atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rw-instanced-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&unit_atlas_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&unit_atlas_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&prop_atlas_view),
            },
        ],
    })
}

fn create_terrain_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    terrain_tex: &wgpu::Texture,
) -> wgpu::BindGroup {
    let view = terrain_tex.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rw-terrain-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
        ],
    })
}

fn create_fog_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    fog_tex: &wgpu::Texture,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let view = fog_tex.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rw-fog-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn create_fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_instanced_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    blend: wgpu::BlendState,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    let instance_attrs = [
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x4,
        },
        wgpu::VertexAttribute {
            offset: 16,
            shader_location: 1,
            format: wgpu::VertexFormat::Float32x4,
        },
        wgpu::VertexAttribute {
            offset: 32,
            shader_location: 2,
            format: wgpu::VertexFormat::Float32x4,
        },
        wgpu::VertexAttribute {
            offset: 48,
            shader_location: 3,
            format: wgpu::VertexFormat::Float32x4,
        },
        wgpu::VertexAttribute {
            offset: 64,
            shader_location: 4,
            format: wgpu::VertexFormat::Float32x4,
        },
    ];
    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: GPU_INSTANCE_BYTES as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &instance_attrs,
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(instance_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Minimal zero-dependency, 100% safe synchronous `Future` executor for `wgpu` setup calls.
fn block_on<F: Future>(future: F) -> F::Output {
    struct ThreadWaker(Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut pinned = pin!(future);
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(output) => return output,
            Poll::Pending => thread::park(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::{Camera2D, RenderUnit};
    use rw_types::{BiomeKind, Rgba8, TerrainKind, UnitId};

    static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn software_surface_round_trip_preserves_rows_and_resizes() {
        let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let Ok(mut gpu) = CyberpunkRenderer::new_headless() else {
            return;
        };
        // Exercise the software presenter on hardware-only test hosts too.
        gpu.presenter = Some(SoftwarePresenter::new(&gpu.device, gpu.target_format));
        let snap = RenderSnapshot {
            camera: Camera2D::new([4., 4.], 18.),
            units: vec![RenderUnit {
                pos: [3., 3.5],
                selected: true,
                ..RenderUnit::default()
            }],
            ..RenderSnapshot::default()
        };
        for (width, height) in [(128, 97), (192, 131), (128, 97)] {
            let size = wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            };
            let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: gpu.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let stats = gpu
                .render_to_view(
                    &target.create_view(&wgpu::TextureViewDescriptor::default()),
                    &snap,
                    width,
                    height,
                )
                .unwrap();
            assert_eq!(stats.draw_calls, 1);
            let output = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(width * height * 4),
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &output,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width * 4),
                        rows_per_image: Some(height),
                    },
                },
                size,
            );
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = mpsc::channel();
            wgpu::util::DownloadBuffer::read_buffer(
                &gpu.device,
                &gpu.queue,
                &output.slice(..),
                move |result| tx.send(result.unwrap().to_vec()).unwrap(),
            );
            gpu.device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .unwrap();
            let actual = rx.recv().unwrap();
            let expected = software::render_snapshot_software(&snap, width, height).0;
            assert!(
                actual[..] == expected[..],
                "surface mismatch at {width}x{height}"
            );
        }
    }

    #[test]
    fn resident_estimate_follows_actual_buffer_high_water_and_disabled_fog() {
        let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let Ok(mut gpu) = CyberpunkRenderer::new_headless() else {
            return;
        };
        let snapshot = RenderSnapshot {
            camera: Camera2D::new([8., 8.], 16.),
            units: vec![RenderUnit {
                pos: [8., 8.],
                ..RenderUnit::default()
            }],
            ..RenderSnapshot::default()
        };
        let mut frame = prepare_frame(&snapshot, 96, 96);
        let primitive = frame.instances[0];
        let cold = frame.vram_estimate_bytes;
        for (count, capacity) in [
            (8192, 8192),
            (8193, 16384),
            (1, 16384),
            (24577, 32768),
            (0, 32768),
        ] {
            frame.instances.resize(count, primitive);
            gpu.upload_frame_resources(&frame);
            assert_eq!(
                gpu.instance_buf.size(),
                capacity * GPU_INSTANCE_BYTES as u64
            );
            let projected = gpu.account_for_retained_resources(frame.clone());
            assert_eq!(
                projected.vram_estimate_bytes,
                cold + gpu.instance_buf.size() - 8192 * GPU_INSTANCE_BYTES as u64
            );
        }
        let mut fogged = snapshot.clone();
        fogged.fog = Some(crate::RenderFogGrid::filled(
            9,
            7,
            1.,
            crate::FogVisibility::Visible,
        ));
        gpu.upload_frame_resources(&prepare_frame(&fogged, 96, 96));
        assert_eq!(gpu.fog_size, (9, 7));

        // Disabling fog shrinks `fog_tex` back to 1x1 immediately instead of leaking stale fog VRAM.
        let expected_high_water = cold + 24576 * GPU_INSTANCE_BYTES as u64;
        let (_, stats) = gpu.render_to_rgba(&snapshot, 96, 96).unwrap();
        assert_eq!(gpu.fog_size, (1, 1));
        assert_eq!(stats.vram_estimate_bytes, expected_high_water);
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 96,
                height: 96,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: gpu.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let live = gpu.render_to_view(&view, &snapshot, 96, 96).unwrap();
        let blit = if gpu.presenter.is_some() {
            96 * 96 * 4
        } else {
            0
        };
        assert_eq!(live.vram_estimate_bytes, expected_high_water + blit);

        // Sustained low utilization shrinks `instance_buf` via hysteresis back to 8192!
        let low_frame = prepare_frame(&snapshot, 96, 96);
        for _ in 0..INSTANCE_SHRINK_HYSTERESIS_FRAMES {
            gpu.upload_frame_resources(&low_frame);
        }
        assert_eq!(gpu.instance_capacity, BASE_INSTANCE_CAPACITY);
        assert_eq!(
            gpu.instance_buf.size(),
            BASE_INSTANCE_CAPACITY as u64 * GPU_INSTANCE_BYTES as u64
        );
        let (_, after_shrink) = gpu.render_to_rgba(&snapshot, 96, 96).unwrap();
        assert_eq!(after_shrink.vram_estimate_bytes, cold);

        // Explicit `reset_match_resources()` also immediately releases high-water allocations.
        frame.instances.resize(24577, primitive);
        gpu.upload_frame_resources(&frame);
        gpu.upload_frame_resources(&prepare_frame(&fogged, 96, 96));
        assert_eq!(gpu.instance_capacity, 32768);
        assert_eq!(gpu.fog_size, (9, 7));
        gpu.reset_match_resources();
        assert_eq!(gpu.instance_capacity, BASE_INSTANCE_CAPACITY);
        assert_eq!(gpu.fog_size, (1, 1));
        assert_eq!(gpu.terrain_size, (1, 1));
        assert!(gpu.uploaded_terrain_fingerprint.is_none());
    }

    #[test]
    fn swizzle_bgra_to_rgba_swaps_only_bgra_formats() {
        let mut bgra = vec![10_u8, 20, 30, 255, 1, 2, 3, 128];
        swizzle_bgra_to_rgba_in_place(wgpu::TextureFormat::Bgra8Unorm, &mut bgra);
        assert_eq!(bgra, vec![30, 20, 10, 255, 3, 2, 1, 128]);

        let mut bgra_srgb = vec![40_u8, 50, 60, 255];
        swizzle_bgra_to_rgba_in_place(wgpu::TextureFormat::Bgra8UnormSrgb, &mut bgra_srgb);
        assert_eq!(bgra_srgb, vec![60, 50, 40, 255]);

        let mut rgba = vec![10_u8, 20, 30, 255];
        swizzle_bgra_to_rgba_in_place(wgpu::TextureFormat::Rgba8Unorm, &mut rgba);
        assert_eq!(rgba, vec![10, 20, 30, 255]);

        // sRGB readback decoding converts hardware gamma-encoded midtones (188 ≈ encode_srgb(0.5))
        // back to linear/shader-emitted ~128 without altering alpha or non-sRGB formats.
        let mut srgb_px = vec![188_u8, 0, 255, 200];
        decode_srgb_readback_in_place(wgpu::TextureFormat::Bgra8UnormSrgb, &mut srgb_px);
        assert!(srgb_px[0].abs_diff(128) <= 2, "got {srgb_px:?}");
        assert_eq!(srgb_px[1], 0);
        assert_eq!(srgb_px[2], 255);
        assert_eq!(srgb_px[3], 200);

        let mut unorm_px = vec![188_u8, 100, 50, 200];
        decode_srgb_readback_in_place(wgpu::TextureFormat::Bgra8Unorm, &mut unorm_px);
        assert_eq!(unorm_px, vec![188, 100, 50, 200]);
    }

    #[test]
    fn gpu_bgra_target_render_to_rgba_matches_rgba_target_channels() {
        let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let Ok(adapter) = ({
            let _init_guard = WGPU_CPU_LOCK.lock();
            block_on(request_best_adapter(shared_wgpu_instance()))
        }) else {
            return;
        };

        let make_renderer = |fmt: wgpu::TextureFormat| -> Option<CyberpunkRenderer> {
            let _init_guard = WGPU_CPU_LOCK.lock();
            let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("rw-bgra-test-device"),
                required_features: wgpu::Features::empty(),
                required_limits:
                    wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                ..Default::default()
            }))
            .ok()?;
            Some(CyberpunkRenderer::from_device_with_info_inner(
                device, queue, fmt, None, true,
            ))
        };

        // Strongly red-dominant SlagCaldera lava + bright red team unit so R/B swap is unmistakable.
        let snap = RenderSnapshot {
            biome: BiomeKind::SlagCaldera,
            camera: Camera2D::new([8.0, 8.0], 24.0),
            map_width: 16,
            map_height: 16,
            tile_size: 1.0,
            terrain: vec![TerrainKind::MoltenSlag; 16 * 16],
            units: vec![RenderUnit {
                id: UnitId::new(1, 0),
                code_name: "core:tank".to_owned(),
                pos: [8.0, 8.0],
                radius: 1.1,
                accent_color: Rgba8::from_rgb(255, 20, 20),
                ..Default::default()
            }],
            ..RenderSnapshot::default()
        };

        // Render and drop the RGBA device completely before creating the BGRA device so
        // software adapters (DX12 WARP) never hold two concurrent devices.
        let Some(mut rgba_renderer) = make_renderer(wgpu::TextureFormat::Rgba8Unorm) else {
            return;
        };
        let (rgba_px, _) = rgba_renderer
            .render_to_rgba(&snap, 128, 128)
            .expect("Rgba8Unorm render_to_rgba");
        drop(rgba_renderer);

        let Some(mut bgra_renderer) = make_renderer(wgpu::TextureFormat::Bgra8Unorm) else {
            return;
        };
        let (bgra_px, _) = bgra_renderer
            .render_to_rgba(&snap, 128, 128)
            .expect("Bgra8Unorm render_to_rgba");
        drop(bgra_renderer);

        assert_eq!(rgba_px.len(), bgra_px.len());
        let mut max_diff = 0_u8;
        let mut r_sum = 0_u64;
        let mut b_sum = 0_u64;
        for (a, b) in rgba_px
            .as_chunks::<4>()
            .0
            .iter()
            .zip(bgra_px.as_chunks::<4>().0)
        {
            r_sum += u64::from(b[0]);
            b_sum += u64::from(b[2]);
            for c in 0..4 {
                max_diff = max_diff.max(a[c].abs_diff(b[c]));
            }
        }
        assert!(
            r_sum > b_sum * 2,
            "red lava scene must remain red-dominant on Bgra8Unorm readback (r_sum={r_sum}, b_sum={b_sum})"
        );
        assert!(
            max_diff <= 2,
            "Bgra8Unorm render_to_rgba must match Rgba8Unorm channels without R/B swap (max_diff={max_diff})"
        );
    }
}
