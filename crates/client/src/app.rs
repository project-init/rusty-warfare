//! Live desktop `winit` + `wgpu` + `egui-wgpu` + `egui-winit` window loop for Rusty Warfare.
//!
//! Runs the `60 Hz` deterministic simulation decoupled from smooth `144 Hz+` presentation,
//! rendering `rw-render`'s instanced cyberpunk battlefield followed by `egui`'s holographic HUD.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use rw_render::{CyberpunkRenderer, RenderSnapshot};
use thiserror::Error;
use tracing::{error, info, warn};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode as WinitKeyCode, ModifiersState, PhysicalKey};
#[cfg(target_os = "linux")]
use winit::platform::wayland::WindowAttributesExtWayland;
#[cfg(target_os = "linux")]
use winit::platform::x11::WindowAttributesExtX11;
use winit::window::{Fullscreen, Icon, Window, WindowId};

use crate::input::TacticalToast;
use crate::input::keybinds::{KeyAction, KeyCode, KeyModifiers};
use crate::screens::ClientApp;
use crate::state::{ClientScreen, ClientSettings, DisplayMode};

/// Maximum pixel budget for offscreen Hi-Res screenshots (`12M` px -> `~96 MiB` framebuffer,
/// staying strictly below `rw-render`'s `150 MiB` VRAM cap even on large maps with 5k units).
const MAX_SCREENSHOT_PIXELS: f32 = 12_000_000.0;
/// Upper `dpi_scale` cap matching `rw_render::sanitize_dpi_scale` (`6.0`).
const MAX_RENDER_DPI_SCALE: f32 = 6.0;

/// Physical Numpad key state captured directly from `winit` `PhysicalKey::Code` events so
/// `Numpad8/2/4/6` pan, `Numpad+/-` speed, and Control Group `0..9` filtering can distinguish
/// physical Numpad keys from top-row digits (`egui::Key` merges both into `Key::Num0..9`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct NumpadInputState {
    /// Physical Numpad keys currently held down.
    pub held: BTreeSet<KeyCode>,
    /// Physical Numpad keys newly pressed (non-repeat) during the current frame.
    pub pressed: BTreeSet<KeyCode>,
    /// Physical Numpad keys pressed (including OS key-repeat) during the current frame.
    pub pressed_with_repeat: BTreeSet<KeyCode>,
}

impl NumpadInputState {
    /// Stable `egui` temporary-memory key storing [`NumpadInputState`] for the active frame.
    #[must_use]
    pub fn egui_data_id() -> egui::Id {
        egui::Id::unique("rw_physical_numpad_input_state")
    }

    /// Reads the current frame's physical [`NumpadInputState`] from `egui` context memory.
    #[must_use]
    pub fn from_egui_ctx(ctx: &egui::Context) -> Self {
        ctx.data(|d| d.get_temp::<Self>(Self::egui_data_id()))
            .unwrap_or_default()
    }

    /// Publishes this physical [`NumpadInputState`] into `egui` context memory for UI/HUD reads.
    pub fn store_in_egui_ctx(&self, ctx: &egui::Context) {
        ctx.data_mut(|d| d.insert_temp(Self::egui_data_id(), self.clone()));
    }

    /// Returns `true` while physical Numpad `code` is currently held down.
    #[must_use]
    pub fn is_down(&self, code: KeyCode) -> bool {
        self.held.contains(&code)
    }

    /// Returns `true` if physical Numpad `code` was freshly pressed (non-repeat) this frame.
    #[must_use]
    pub fn is_pressed(&self, code: KeyCode) -> bool {
        self.pressed.contains(&code)
    }

    /// Returns `true` if physical Numpad `code` was pressed (including key repeat) this frame.
    #[must_use]
    pub fn is_pressed_or_repeat(&self, code: KeyCode) -> bool {
        self.pressed_with_repeat.contains(&code)
    }

    /// Returns `true` if physical Numpad digit `0..=9` was freshly pressed this frame.
    #[must_use]
    pub fn is_numpad_digit_pressed(&self, digit: u8) -> bool {
        numpad_digit_key(digit).is_some_and(|code| self.pressed.contains(&code))
    }

    /// Returns `true` if physical Numpad digit `0..=9` is currently held down.
    #[must_use]
    pub fn is_numpad_digit_down(&self, digit: u8) -> bool {
        numpad_digit_key(digit).is_some_and(|code| self.held.contains(&code))
    }

    /// Returns `true` if any physical Numpad digit (`Numpad0..=Numpad9`) was pressed this frame.
    #[must_use]
    pub fn any_numpad_digit_pressed(&self) -> bool {
        self.pressed.iter().any(|c| c.is_numpad_digit())
    }

    /// Records a physical Numpad key press/release transition.
    pub fn record_key_event(&mut self, code: KeyCode, pressed: bool, repeat: bool) {
        if !code.is_numpad() {
            return;
        }
        if pressed {
            self.held.insert(code);
            self.pressed_with_repeat.insert(code);
            if !repeat {
                self.pressed.insert(code);
            }
        } else {
            self.held.remove(&code);
        }
    }

    /// Clears single-frame edge presses after `egui` finishes processing the frame.
    pub fn clear_frame_presses(&mut self) {
        self.pressed.clear();
        self.pressed_with_repeat.clear();
    }

    /// Clears all held and pressed state (e.g. on window focus loss so keys never stick).
    pub fn clear_all(&mut self) {
        self.held.clear();
        self.pressed.clear();
        self.pressed_with_repeat.clear();
    }
}

const fn numpad_digit_key(digit: u8) -> Option<KeyCode> {
    match digit {
        0 => Some(KeyCode::Numpad0),
        1 => Some(KeyCode::Numpad1),
        2 => Some(KeyCode::Numpad2),
        3 => Some(KeyCode::Numpad3),
        4 => Some(KeyCode::Numpad4),
        5 => Some(KeyCode::Numpad5),
        6 => Some(KeyCode::Numpad6),
        7 => Some(KeyCode::Numpad7),
        8 => Some(KeyCode::Numpad8),
        9 => Some(KeyCode::Numpad9),
        _ => None,
    }
}

/// Maps a physical `winit` Numpad key code (`Numpad0..=Numpad9`, `NumpadAdd`, `NumpadSubtract`)
/// into [`KeyCode`].
#[must_use]
pub const fn map_winit_numpad_key(code: WinitKeyCode) -> Option<KeyCode> {
    match code {
        WinitKeyCode::Numpad0 => Some(KeyCode::Numpad0),
        WinitKeyCode::Numpad1 => Some(KeyCode::Numpad1),
        WinitKeyCode::Numpad2 => Some(KeyCode::Numpad2),
        WinitKeyCode::Numpad3 => Some(KeyCode::Numpad3),
        WinitKeyCode::Numpad4 => Some(KeyCode::Numpad4),
        WinitKeyCode::Numpad5 => Some(KeyCode::Numpad5),
        WinitKeyCode::Numpad6 => Some(KeyCode::Numpad6),
        WinitKeyCode::Numpad7 => Some(KeyCode::Numpad7),
        WinitKeyCode::Numpad8 => Some(KeyCode::Numpad8),
        WinitKeyCode::Numpad9 => Some(KeyCode::Numpad9),
        WinitKeyCode::NumpadAdd => Some(KeyCode::NumpadAdd),
        WinitKeyCode::NumpadSubtract => Some(KeyCode::NumpadSubtract),
        _ => None,
    }
}

/// Maps a physical `winit` key code into [`KeyCode`] for global `KeybindConfig` matching.
#[must_use]
#[allow(clippy::too_many_lines)]
pub const fn map_winit_key_code(code: WinitKeyCode) -> Option<KeyCode> {
    if let Some(np) = map_winit_numpad_key(code) {
        return Some(np);
    }
    match code {
        WinitKeyCode::KeyA => Some(KeyCode::A),
        WinitKeyCode::KeyB => Some(KeyCode::B),
        WinitKeyCode::KeyC => Some(KeyCode::C),
        WinitKeyCode::KeyD => Some(KeyCode::D),
        WinitKeyCode::KeyE => Some(KeyCode::E),
        WinitKeyCode::KeyF => Some(KeyCode::F),
        WinitKeyCode::KeyG => Some(KeyCode::G),
        WinitKeyCode::KeyH => Some(KeyCode::H),
        WinitKeyCode::KeyI => Some(KeyCode::I),
        WinitKeyCode::KeyJ => Some(KeyCode::J),
        WinitKeyCode::KeyK => Some(KeyCode::K),
        WinitKeyCode::KeyL => Some(KeyCode::L),
        WinitKeyCode::KeyM => Some(KeyCode::M),
        WinitKeyCode::KeyN => Some(KeyCode::N),
        WinitKeyCode::KeyO => Some(KeyCode::O),
        WinitKeyCode::KeyP => Some(KeyCode::P),
        WinitKeyCode::KeyQ => Some(KeyCode::Q),
        WinitKeyCode::KeyR => Some(KeyCode::R),
        WinitKeyCode::KeyS => Some(KeyCode::S),
        WinitKeyCode::KeyT => Some(KeyCode::T),
        WinitKeyCode::KeyU => Some(KeyCode::U),
        WinitKeyCode::KeyV => Some(KeyCode::V),
        WinitKeyCode::KeyW => Some(KeyCode::W),
        WinitKeyCode::KeyX => Some(KeyCode::X),
        WinitKeyCode::KeyY => Some(KeyCode::Y),
        WinitKeyCode::KeyZ => Some(KeyCode::Z),
        WinitKeyCode::Digit0 => Some(KeyCode::Num0),
        WinitKeyCode::Digit1 => Some(KeyCode::Num1),
        WinitKeyCode::Digit2 => Some(KeyCode::Num2),
        WinitKeyCode::Digit3 => Some(KeyCode::Num3),
        WinitKeyCode::Digit4 => Some(KeyCode::Num4),
        WinitKeyCode::Digit5 => Some(KeyCode::Num5),
        WinitKeyCode::Digit6 => Some(KeyCode::Num6),
        WinitKeyCode::Digit7 => Some(KeyCode::Num7),
        WinitKeyCode::Digit8 => Some(KeyCode::Num8),
        WinitKeyCode::Digit9 => Some(KeyCode::Num9),
        WinitKeyCode::F1 => Some(KeyCode::F1),
        WinitKeyCode::F2 => Some(KeyCode::F2),
        WinitKeyCode::F3 => Some(KeyCode::F3),
        WinitKeyCode::F4 => Some(KeyCode::F4),
        WinitKeyCode::F5 => Some(KeyCode::F5),
        WinitKeyCode::F6 => Some(KeyCode::F6),
        WinitKeyCode::F7 => Some(KeyCode::F7),
        WinitKeyCode::F8 => Some(KeyCode::F8),
        WinitKeyCode::F9 => Some(KeyCode::F9),
        WinitKeyCode::F10 => Some(KeyCode::F10),
        WinitKeyCode::F11 => Some(KeyCode::F11),
        WinitKeyCode::F12 => Some(KeyCode::F12),
        WinitKeyCode::ArrowUp => Some(KeyCode::ArrowUp),
        WinitKeyCode::ArrowDown => Some(KeyCode::ArrowDown),
        WinitKeyCode::ArrowLeft => Some(KeyCode::ArrowLeft),
        WinitKeyCode::ArrowRight => Some(KeyCode::ArrowRight),
        WinitKeyCode::Space => Some(KeyCode::Space),
        WinitKeyCode::Enter | WinitKeyCode::NumpadEnter => Some(KeyCode::Enter),
        WinitKeyCode::Escape => Some(KeyCode::Escape),
        WinitKeyCode::Tab => Some(KeyCode::Tab),
        WinitKeyCode::Backspace => Some(KeyCode::Backspace),
        WinitKeyCode::Delete => Some(KeyCode::Delete),
        WinitKeyCode::Pause => Some(KeyCode::Pause),
        WinitKeyCode::PageUp => Some(KeyCode::PageUp),
        WinitKeyCode::PageDown => Some(KeyCode::PageDown),
        WinitKeyCode::Home => Some(KeyCode::Home),
        WinitKeyCode::Equal => Some(KeyCode::Equals),
        WinitKeyCode::Minus => Some(KeyCode::Minus),
        WinitKeyCode::BracketLeft => Some(KeyCode::OpenBracket),
        WinitKeyCode::BracketRight => Some(KeyCode::CloseBracket),
        WinitKeyCode::Period => Some(KeyCode::Period),
        _ => None,
    }
}

/// Computes uniform aspect-preserving offscreen screenshot dimensions `(cap_w, cap_h, scale)`
/// bounded safely by `max_texture_dim`, the `150 MiB` VRAM pixel cap, and `rw-render`'s `6.0`
/// `dpi_scale` limit so `2x` Hi-Res captures truly supersample the exact same battlefield viewport
/// without aspect distortion or `VramBudgetExceeded`.
#[must_use]
pub fn compute_screenshot_dimensions(
    width: u32,
    height: u32,
    hi_res: bool,
    max_texture_dim: u32,
    current_dpi_scale: f32,
) -> (u32, u32, f32) {
    let w = width.max(1);
    let h = height.max(1);
    let max_dim_u32 = max_texture_dim.clamp(1, 4_096);
    #[allow(clippy::cast_precision_loss)]
    let wf = w as f32;
    #[allow(clippy::cast_precision_loss)]
    let hf = h as f32;
    #[allow(clippy::cast_precision_loss)]
    let max_dim = max_dim_u32 as f32;

    let base_dpi = if current_dpi_scale.is_finite() && current_dpi_scale > 0.0 {
        current_dpi_scale.clamp(0.5, MAX_RENDER_DPI_SCALE)
    } else {
        1.0
    };
    let desired = if hi_res { 2.0_f32 } else { 1.0_f32 };
    let dim_scale = max_dim / wf.max(hf);
    let pixel_scale = (MAX_SCREENSHOT_PIXELS / (wf * hf).max(1.0)).sqrt();
    let dpi_headroom = MAX_RENDER_DPI_SCALE / base_dpi;
    let scale = desired
        .min(dim_scale)
        .min(pixel_scale)
        .min(dpi_headroom)
        .max(1.0 / wf.max(hf));

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let cap_w = (wf * scale).round().clamp(1.0, max_dim) as u32;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let cap_h = (hf * scale).round().clamp(1.0, max_dim) as u32;
    #[allow(clippy::cast_precision_loss)]
    let actual_scale = (cap_w as f32 / wf).min(cap_h as f32 / hf);
    (cap_w, cap_h, actual_scale)
}

/// Selects the optimal exclusive fullscreen video mode index from `(width, height, refresh_mHz, bit_depth)`
/// candidates: prefers native `monitor_size` with highest refresh rate and bit depth, falling back
/// to highest total pixel count then highest refresh rate and bit depth.
#[must_use]
pub fn select_best_video_mode_index(
    monitor_size: (u32, u32),
    candidates: &[(u32, u32, u32, u16)],
) -> Option<usize> {
    if candidates.is_empty() {
        return None;
    }
    let native_best = candidates
        .iter()
        .enumerate()
        .filter(|&(_, &(w, h, _, _))| (w, h) == monitor_size)
        .max_by_key(|&(_, &(_, _, refresh_mhz, bit_depth))| (refresh_mhz, bit_depth))
        .map(|(idx, _)| idx);
    if native_best.is_some() {
        return native_best;
    }
    candidates
        .iter()
        .enumerate()
        .max_by_key(|&(_, &(w, h, refresh_mhz, bit_depth))| {
            (
                u64::from(w).saturating_mul(u64::from(h)),
                refresh_mhz,
                bit_depth,
            )
        })
        .map(|(idx, _)| idx)
}

fn clamp_surface_extent(dim: u32, max_texture_dimension_2d: u32) -> u32 {
    dim.clamp(1, max_texture_dimension_2d.max(1))
}

/// Resolves the `wgpu::PresentMode` for the user's `VSync` preference.
#[must_use]
pub const fn resolve_present_mode(vsync: bool) -> wgpu::PresentMode {
    if vsync {
        wgpu::PresentMode::AutoVsync
    } else {
        wgpu::PresentMode::AutoNoVsync
    }
}

/// Sanitizes and clamps the `egui` UI zoom scale factor into `[0.75, 1.5]`.
#[must_use]
pub const fn sanitize_ui_scale(ui_scale: f32) -> f32 {
    if !ui_scale.is_finite() {
        return 1.0;
    }
    if ui_scale < 0.75 {
        0.75
    } else if ui_scale > 1.5 {
        1.5
    } else {
        ui_scale
    }
}

/// Stable `egui` temporary-memory key storing the active decoupled `ui_scale` factor (`0.75..=1.5`).
#[must_use]
pub fn ui_scale_egui_data_id() -> egui::Id {
    egui::Id::unique("rw_decoupled_ui_scale_factor")
}

/// Stable `egui` temporary-memory key storing an active non-InGame menu toast (e.g. screenshot saved).
#[must_use]
pub fn menu_toast_egui_data_id() -> egui::Id {
    egui::Id::unique("rw_menu_status_toast")
}

/// Stores the active decoupled `ui_scale` factor (`0.75..=1.5`) in `egui` context memory so HUD
/// world-to-screen / screen-to-world helpers stay 100% pixel-exact at every UI scale.
pub fn store_ui_scale_in_egui_ctx(ctx: &egui::Context, ui_scale: f32) {
    let clamped = sanitize_ui_scale(ui_scale);
    ctx.data_mut(|d| d.insert_temp(ui_scale_egui_data_id(), clamped));
}

/// Reads the active decoupled `ui_scale` factor (`0.75..=1.5`) from `egui` context memory,
/// falling back to `ctx.zoom_factor()` when not explicitly stored (e.g. headless tests).
#[must_use]
pub fn read_ui_scale_from_egui_ctx(ctx: &egui::Context) -> f32 {
    ctx.data(|d| d.get_temp::<f32>(ui_scale_egui_data_id()))
        .map_or_else(|| sanitize_ui_scale(ctx.zoom_factor()), sanitize_ui_scale)
}

/// Configures an `egui::Context` for Rusty Warfare:
/// - Disables `egui`'s built-in `zoom_with_keyboard` so `Ctrl+0` (Control Group 0) and
///   `Ctrl++`/`Ctrl+-` NEVER hijack or reset `settings.ui_scale`!
/// - Applies and stores the sanitized `ui_scale` (`0.75..=1.5`) for HUD-only scaling.
#[must_use]
pub fn configure_egui_context(ctx: &egui::Context, ui_scale: f32) -> f32 {
    ctx.options_mut(|o| {
        o.zoom_with_keyboard = false;
    });
    let scale = sanitize_ui_scale(ui_scale);
    ctx.set_zoom_factor(scale);
    store_ui_scale_in_egui_ctx(ctx, scale);
    scale
}

/// Resolves the OS native DPI scale factor passed into `rw_render::RenderSnapshot::dpi_scale`
/// so changing `settings.ui_scale` scales ONLY the `egui` HUD/menus and NEVER zooms the 2D
/// battlefield camera!
#[must_use]
pub fn resolve_battlefield_dpi_scale(
    pixels_per_point: f32,
    native_scale_factor: f32,
    ui_scale: f32,
) -> f32 {
    if native_scale_factor.is_finite() && native_scale_factor > 0.0 {
        return native_scale_factor.clamp(0.5, MAX_RENDER_DPI_SCALE);
    }
    let scale = sanitize_ui_scale(ui_scale);
    if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
        (pixels_per_point / scale).clamp(0.5, MAX_RENDER_DPI_SCALE)
    } else {
        1.0
    }
}

/// Converts a logical point coordinate in `egui` UI space (`ctx.content_rect()`) into the
/// matching logical point coordinate in the decoupled `rw-render` battlefield viewport.
#[must_use]
pub fn egui_point_to_battlefield_logical(pos: [f32; 2], ui_scale: f32) -> [f32; 2] {
    let s = sanitize_ui_scale(ui_scale);
    [pos[0] * s, pos[1] * s]
}

/// Converts a logical point coordinate in the decoupled `rw-render` battlefield viewport back
/// into `egui` UI logical point coordinates (`ctx.content_rect()`).
#[must_use]
pub fn battlefield_logical_to_egui(pos: [f32; 2], ui_scale: f32) -> [f32; 2] {
    let s = sanitize_ui_scale(ui_scale);
    [pos[0] / s, pos[1] / s]
}

/// Converts an `egui` logical viewport extent `[width, height]` into the matching decoupled
/// `rw-render` battlefield logical viewport extent `[width * ui_scale, height * ui_scale]`.
#[must_use]
pub fn egui_viewport_to_battlefield_logical(viewport: [f32; 2], ui_scale: f32) -> [f32; 2] {
    let s = sanitize_ui_scale(ui_scale);
    [(viewport[0] * s).max(1.0), (viewport[1] * s).max(1.0)]
}

/// Builds a clean Title/Sentence-case [`TacticalToast`] for screenshot capture success or failure
/// (displayed both in-game and on menu screens!).
#[must_use]
pub fn format_screenshot_toast(result: &Result<PathBuf, String>) -> TacticalToast {
    match result {
        Ok(saved_path) => TacticalToast {
            text: format!(
                "Screenshot saved: {}",
                saved_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("rw.png")
            ),
            is_smart_flank: true,
            ttl_secs: 3.5,
        },
        Err(err) => TacticalToast {
            text: format!("Screenshot failed: {err}"),
            is_smart_flank: false,
            ttl_secs: 4.0,
        },
    }
}

/// Reads an active non-InGame menu status toast from `egui` context memory, if present.
#[must_use]
pub fn menu_toast_from_egui_ctx(ctx: &egui::Context) -> Option<TacticalToast> {
    ctx.data(|d| d.get_temp::<Option<TacticalToast>>(menu_toast_egui_data_id()))
        .flatten()
}

/// Returns `true` when desktop screenshot capture should composite the `egui` UI/HUD layer
/// over the battlefield (`CN-040`): always on non-InGame menu screens, and in-game whenever
/// `hide_ui` is not active.
#[must_use]
pub const fn should_composite_ui_in_screenshot(screen: ClientScreen, hide_ui: bool) -> bool {
    !matches!(screen, ClientScreen::InGame) || !hide_ui
}

/// Converts packed `BGRA8` pixels to `RGBA8` in place for swapchain readback encoding.
pub fn swizzle_bgra_to_rgba_in_place(pixels: &mut [u8]) {
    for px in pixels.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
}

/// Captures `snapshot` via `renderer.render_to_rgba(...)` and saves an RGBA8 PNG cleanly into
/// `<screenshots_dir>/rw_<epoch>.png` (creating `screenshots_dir` if needed).
///
/// # Errors
/// Returns an error string if directory creation, GPU offscreen rendering, or PNG encoding fails.
pub fn capture_screenshot_png(
    renderer: &mut CyberpunkRenderer,
    snapshot: &RenderSnapshot,
    width: u32,
    height: u32,
    screenshots_dir: &Path,
) -> Result<PathBuf, String> {
    fs::create_dir_all(screenshots_dir).map_err(|e| format!("create screenshots dir: {e}"))?;
    let w = width.max(1);
    let h = height.max(1);
    let (rgba, _stats) = renderer
        .render_to_rgba(snapshot, w, h)
        .map_err(|e| format!("screenshot render failed: {e}"))?;
    let epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    save_screenshot(&rgba, w, h, screenshots_dir, epoch)
}

/// Captures a desktop client screenshot of `app`, compositing the `egui` menu/HUD layer over
/// the battlefield whenever [`should_composite_ui_in_screenshot`] is `true` (`CN-040`).
///
/// # Errors
/// Returns an error string if directory creation, GPU rendering, or PNG encoding fails.
pub fn capture_app_screenshot_png(
    renderer: &mut CyberpunkRenderer,
    app: &mut ClientApp,
    snapshot: &RenderSnapshot,
    width: u32,
    height: u32,
    screenshots_dir: &Path,
) -> Result<PathBuf, String> {
    if !should_composite_ui_in_screenshot(app.screen, app.runner.input.is_ui_hidden()) {
        return capture_screenshot_png(renderer, snapshot, width, height, screenshots_dir);
    }
    fs::create_dir_all(screenshots_dir).map_err(|e| format!("create screenshots dir: {e}"))?;
    let w = width.max(1);
    let h = height.max(1);
    let (_stats, maybe_rgba) =
        crate::offscreen::render_composited_on_renderer(renderer, app, snapshot, w, h, true)
            .map_err(|e| format!("composited screenshot render failed: {e}"))?;
    let rgba =
        maybe_rgba.ok_or_else(|| String::from("composited screenshot produced no pixels"))?;
    let epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    save_screenshot(&rgba, w, h, screenshots_dir, epoch)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn capture_live_composited_screenshot_png(
    gpu: &mut GpuSurfaceState,
    snapshot: &RenderSnapshot,
    shared_map: &rw_render::SharedMapStatic,
    viewer_team: rw_types::TeamId,
    presentation: &rw_render::ViewerPresentation,
    paint_jobs: &[egui::ClippedPrimitive],
    pixels_per_point: f32,
    composite_ui: bool,
    width: u32,
    height: u32,
    screenshots_dir: &Path,
) -> Result<PathBuf, String> {
    fs::create_dir_all(screenshots_dir).map_err(|e| format!("create screenshots dir: {e}"))?;
    let w = width.max(1);
    let h = height.max(1);
    // P3CU-004: Always allocate `target_tex` with the swapchain's `surface_config.format` so both
    // `gpu.renderer` and `gpu.egui_renderer` (compiled against `surface_config.format`) satisfy
    // `wgpu` color-attachment format validation on HDR (`Rgba16Float`) / 10-bit (`Rgb10a2Unorm`)
    // surfaces; `readback_texture_as_rgba8` converts cleanly to `RGBA8` on CPU readback.
    let format = gpu.surface_config.format;
    let target_tex = gpu
        .renderer
        .device()
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("rw-client-live-screenshot-composite"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
    let off_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let battlefield_rendered = gpu
        .renderer
        .render_to_view_with_presentation_and_shared_map(
            &off_view,
            snapshot,
            shared_map,
            w,
            h,
            viewer_team,
            presentation,
        )
        .is_ok();

    if composite_ui {
        let shot_screen_desc = ScreenDescriptor {
            size_in_pixels: [w, h],
            pixels_per_point,
        };
        let mut encoder =
            gpu.renderer
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rw-client-screenshot-egui-encoder"),
                });
        let extra_cmds = gpu.egui_renderer.update_buffers(
            gpu.renderer.device(),
            gpu.renderer.queue(),
            &mut encoder,
            paint_jobs,
            &shot_screen_desc,
        );
        {
            let egui_load = if battlefield_rendered {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(wgpu::Color {
                    r: 0.02,
                    g: 0.03,
                    b: 0.06,
                    a: 1.0,
                })
            };
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rw-client-screenshot-egui-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &off_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: egui_load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass_static = pass.forget_lifetime();
            gpu.egui_renderer
                .render(&mut pass_static, paint_jobs, &shot_screen_desc);
        }
        let mut all_cmds = extra_cmds;
        all_cmds.push(encoder.finish());
        gpu.renderer.queue().submit(all_cmds);
    }

    let rgba =
        crate::offscreen::readback_texture_as_rgba8(&gpu.renderer, &target_tex, format, w, h)
            .map_err(|e| format!("screenshot readback failed: {e}"))?;
    let epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    save_screenshot(&rgba, w, h, screenshots_dir, epoch)
}

fn save_screenshot(rgba: &[u8], w: u32, h: u32, dir: &Path, epoch: u64) -> Result<PathBuf, String> {
    let mut bytes = Vec::new();
    encode_screenshot(&mut bytes, rgba, w, h)
        .map_err(|e| format!("Screenshot encode failed: {e}"))?;
    rw_net::replay::publish_unique(dir, &format!("rw_{epoch}"), "png", &bytes)
        .map_err(|e| format!("Screenshot save failed: {e}"))
}

fn encode_screenshot(
    sink: impl std::io::Write,
    rgba: &[u8],
    w: u32,
    h: u32,
) -> Result<(), png::EncodingError> {
    let mut encoder = png::Encoder::new(sink, w, h);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(rgba)?;
    writer.finish()
}

/// Errors raised while creating or running the desktop client window & GPU context.
#[derive(Debug, Error)]
pub enum DesktopError {
    /// Failed to initialize the `winit` event loop.
    #[error("event loop error: {0}")]
    EventLoop(String),
    /// Failed to create the desktop window.
    #[error("window creation error: {0}")]
    Window(String),
    /// Failed to create `wgpu` surface, adapter, or logical device.
    #[error("wgpu initialization error: {0}")]
    Gpu(String),
}

struct GpuSurfaceState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    renderer: CyberpunkRenderer,
    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
    egui_renderer: EguiRenderer,
    last_frame: Instant,
    next_frame_at: Instant,
    applied_display_mode: DisplayMode,
    applied_window_resolution: Option<[u32; 2]>,
    applied_cursor_grab: bool,
    applied_vsync: bool,
    applied_ui_scale: f32,
    applied_match_generation: u64,
    snapshot_buf: RenderSnapshot,
}

impl fmt::Debug for GpuSurfaceState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuSurfaceState")
            .field("width", &self.surface_config.width)
            .field("height", &self.surface_config.height)
            .field("format", &self.surface_config.format)
            .finish_non_exhaustive()
    }
}

struct DesktopRunner {
    app: ClientApp,
    gpu: Option<GpuSurfaceState>,
    init_error: Option<DesktopError>,
    modifiers: ModifiersState,
    numpad: NumpadInputState,
    /// Menu-visible toast (e.g. screenshot capture feedback while not on `ClientScreen::InGame`).
    menu_toast: Option<TacticalToast>,
}

impl ApplicationHandler for DesktopRunner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        match init_gpu_surface(event_loop, &self.app.settings) {
            Ok(mut gpu) => {
                sync_display_and_ui_settings(&self.app.settings, &mut gpu);
                self.gpu = Some(gpu);
            }
            Err(err) => {
                error!(error = %err, "failed to initialize desktop GPU surface");
                self.init_error = Some(err);
                event_loop.exit();
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(gpu) = &mut self.gpu else {
            return;
        };

        // Toggle `egui-winit` clipboard shortcut interception dynamically so `Ctrl+C`
        // (`SelectCommandCenter`), `Ctrl+X`, and `Ctrl+V` arrive as `egui::Event::Key` whenever
        // no `TextEdit` is focused, while continuing to copy/cut/paste normally inside text boxes.
        gpu.egui_winit
            .set_clipboard_shortcuts(gpu.egui_ctx.text_edit_focused());
        let _ = gpu.egui_winit.on_window_event(&gpu.window, &event);

        match event {
            WindowEvent::Focused(focused) => {
                self.app.audio.set_window_focused(focused);
                if !focused {
                    self.numpad.clear_all();
                    self.modifiers = ModifiersState::empty();
                    self.app.runner.input.on_focus_lost();
                }
            }
            WindowEvent::ModifiersChanged(new_mods) => {
                self.modifiers = new_mods.state();
            }
            WindowEvent::KeyboardInput {
                event: key_ev,
                is_synthetic: false,
                ..
            } => {
                if let PhysicalKey::Code(winit_code) = key_ev.physical_key {
                    if let Some(np_code) = map_winit_numpad_key(winit_code) {
                        self.numpad.record_key_event(
                            np_code,
                            key_ev.state == ElementState::Pressed,
                            key_ev.repeat,
                        );
                    }
                    // Route screenshot hotkeys through `KeybindConfig` on non-InGame menu screens
                    // (InGame already dispatches via `RtsInputController::dispatch_key_press`,
                    // respecting F1 rebind capture, chat input, and user keybind overrides).
                    if key_ev.state == ElementState::Pressed
                        && !key_ev.repeat
                        && self.app.screen != ClientScreen::InGame
                        && self.app.settings_pending_rebind.is_none()
                        && !gpu.egui_ctx.text_edit_focused()
                        && let Some(code) = map_winit_key_code(winit_code)
                    {
                        let mods = KeyModifiers {
                            ctrl: self.modifiers.control_key() || self.modifiers.super_key(),
                            shift: self.modifiers.shift_key(),
                            alt: self.modifiers.alt_key(),
                        };
                        let alt_plus =
                            (code == KeyCode::Equals && mods.shift).then_some(KeyCode::Plus);
                        let matches_shot = |action: KeyAction| {
                            self.app.keybinds.matches_press(action, code, mods)
                                || alt_plus.is_some_and(|p| {
                                    self.app.keybinds.matches_press(action, p, mods)
                                })
                        };
                        if matches_shot(KeyAction::CaptureHiResScreenshot) {
                            self.app.runner.request_screenshot(true);
                        } else if matches_shot(KeyAction::CaptureScreenshot) {
                            self.app.runner.request_screenshot(false);
                        }
                    }
                }
            }
            WindowEvent::CloseRequested => {
                if self.app.handle_window_close_request() {
                    self.app.flush_settings();
                    event_loop.exit();
                }
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    let max_dim = gpu.renderer.device().limits().max_texture_dimension_2d;
                    gpu.surface_config.width = clamp_surface_extent(new_size.width, max_dim);
                    gpu.surface_config.height = clamp_surface_extent(new_size.height, max_dim);
                    gpu.surface
                        .configure(gpu.renderer.device(), &gpu.surface_config);
                }
            }
            WindowEvent::RedrawRequested => {
                let inner = gpu.window.inner_size();
                let minimized = inner.width == 0
                    || inner.height == 0
                    || gpu.window.is_minimized() == Some(true);
                let now = Instant::now();
                let dt = now
                    .duration_since(gpu.last_frame)
                    .as_secs_f64()
                    .clamp(0.0, 0.25);
                if minimized {
                    gpu.last_frame = now;
                    if Self::app_needs_background_simulation_pump(&self.app) {
                        self.app.update_simulation(dt);
                        if self.app.quit_requested {
                            self.app.flush_settings();
                            event_loop.exit();
                            return;
                        }
                        let target = now + Duration::from_millis(16);
                        gpu.next_frame_at = target;
                        event_loop.set_control_flow(ControlFlow::WaitUntil(target));
                    } else {
                        event_loop.set_control_flow(ControlFlow::Wait);
                    }
                    return;
                }
                gpu.last_frame = now;

                self.app.update_simulation(dt);
                if let Some(toast) = &mut self.menu_toast {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        toast.ttl_secs -= (dt as f32).clamp(0.0, 0.1);
                    }
                    if toast.ttl_secs <= 0.0 {
                        self.menu_toast = None;
                    }
                }
                if let Err(err) =
                    render_live_frame(&mut self.app, gpu, &mut self.numpad, &mut self.menu_toast)
                {
                    warn!(error = %err, "frame presentation error");
                }
                if self.app.quit_requested {
                    self.app.flush_settings();
                    event_loop.exit();
                } else if let Some(interval_us) = self.app.settings.fps_cap.frame_interval_us() {
                    let target = now + Duration::from_micros(interval_us);
                    gpu.next_frame_at = target;
                    event_loop.set_control_flow(ControlFlow::WaitUntil(target));
                } else {
                    gpu.next_frame_at = now;
                    event_loop.set_control_flow(ControlFlow::Poll);
                    gpu.window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let should_pump = self.needs_background_simulation_pump();
        if let Some(gpu) = &mut self.gpu {
            let inner = gpu.window.inner_size();
            let minimized =
                inner.width == 0 || inner.height == 0 || gpu.window.is_minimized() == Some(true);
            let now = Instant::now();
            if minimized {
                if should_pump {
                    if now >= gpu.next_frame_at {
                        let dt = now.duration_since(gpu.last_frame).as_secs_f64();
                        gpu.last_frame = now;
                        self.app.update_simulation(dt);
                        if self.app.quit_requested {
                            self.app.flush_settings();
                            event_loop.exit();
                            return;
                        }
                        gpu.next_frame_at = now + Duration::from_millis(16);
                    }
                    event_loop.set_control_flow(ControlFlow::WaitUntil(gpu.next_frame_at));
                } else {
                    event_loop.set_control_flow(ControlFlow::Wait);
                }
                return;
            }
            if now >= gpu.next_frame_at {
                gpu.window.request_redraw();
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(gpu.next_frame_at));
            }
        }
    }
}

impl DesktopRunner {
    /// Returns `true` when simulation/networking must continue pumping even while minimized (`[H-5]`).
    fn needs_background_simulation_pump(&self) -> bool {
        Self::app_needs_background_simulation_pump(&self.app)
    }

    fn app_needs_background_simulation_pump(app: &ClientApp) -> bool {
        app.screen == ClientScreen::InGame
            || app.net.is_host
            || app.net.is_p2p_connected()
            || app.net.hosting_in_progress
            || app.net.connecting_in_progress
            || app.net.match_active
    }
}

/// Launches the live cyberpunk desktop client window using `winit` + `wgpu` + `egui`.
///
/// # Errors
/// Returns [`DesktopError`] if the event loop, window, or GPU surface fails to initialize.
pub fn run_desktop_client(app: ClientApp) -> Result<(), DesktopError> {
    crate::paths::install_crash_handler(app.paths.crashes_dir.clone());
    let event_loop = EventLoop::new().map_err(|e| DesktopError::EventLoop(e.to_string()))?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut runner = DesktopRunner {
        app,
        gpu: None,
        init_error: None,
        modifiers: ModifiersState::empty(),
        numpad: NumpadInputState::default(),
        menu_toast: None,
    };
    event_loop
        .run_app(&mut runner)
        .map_err(|e| DesktopError::EventLoop(e.to_string()))?;
    if let Some(err) = runner.init_error {
        return Err(err);
    }
    Ok(())
}

/// Generates a crisp procedural RGBA8 cyberpunk emblem matching `packaging/rusty-warfare.svg`
/// (deep obsidian chamfered badge, neon cyan outer shield, hot magenta tactical chevron, acid core).
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn build_window_icon_rgba(size: u32) -> Vec<u8> {
    let s = size.max(16);
    let mut rgba = vec![0_u8; (s as usize) * (s as usize) * 4];
    #[allow(clippy::cast_precision_loss)]
    let half = (s as f32 - 1.0) * 0.5;
    let inv = 1.0 / half.max(1.0);

    for y in 0..s {
        for x in 0..s {
            #[allow(clippy::cast_precision_loss)]
            let nx = (x as f32 - half) * inv;
            #[allow(clippy::cast_precision_loss)]
            let ny = (y as f32 - half) * inv;
            let ax = nx.abs();
            let ay = ny.abs();
            // Octagonal/chamfered dark obsidian emblem mask
            let oct = ax.max(ay).max((ax + ay) * 0.72);
            let idx = ((y as usize) * (s as usize) + (x as usize)) * 4;
            if oct > 0.96 {
                continue;
            }

            // Base obsidian gunmetal gradient
            let mut r = 10_u8;
            let mut g = 15_u8;
            let mut b = 26_u8;
            let a = 255_u8;

            // Subtle dark cyan radial glow inside badge
            let rad = nx.hypot(ny);
            if rad < 0.78 {
                let glow = 1.0 - (rad / 0.78);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    g = g.saturating_add((glow * 26.0) as u8);
                    b = b.saturating_add((glow * 42.0) as u8);
                }
            }

            // Outer neon cyan chamfered frame
            if oct >= 0.84 {
                r = 0x00;
                g = 0xF0;
                b = 0xFF;
            } else if oct >= 0.78 {
                r = 0x0E;
                g = 0x4E;
                b = 0x6E;
            }

            // Inner stylized tactical turret/shield + chevron (magenta + cyan + acid core)
            let diamond = ax + ay;
            if (0.52..=0.62).contains(&diamond) {
                r = 0xFF;
                g = 0x2A;
                b = 0x85;
            } else if rad <= 0.17 {
                // Bright acid-green reactor core
                r = 0x62;
                g = 0xFF;
                b = 0x7A;
            } else if ax <= 0.08 && (-0.64..=-0.16).contains(&ny) {
                // Vertical railgun barrel pointing north (classic RW emblem silhouette)
                r = 0x00;
                g = 0xF0;
                b = 0xFF;
            } else if (ax - 0.14).abs() <= 0.05 && (-0.54..=-0.20).contains(&ny) {
                r = 0xB8;
                g = 0xF8;
                b = 0xFF;
            } else if ay <= 0.06 && (0.24..=0.46).contains(&ax) {
                // Tactical crosshair wings
                r = 0xFF;
                g = 0xB4;
                b = 0x1E;
            }

            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
            rgba[idx + 3] = a;
        }
    }
    rgba
}

fn build_cyberpunk_window_icon() -> Option<Icon> {
    let size = 64_u32;
    let rgba = build_window_icon_rgba(size);
    Icon::from_rgba(rgba, size, size).ok()
}

fn apply_window_display_mode(window: &Window, mode: DisplayMode) {
    match mode {
        DisplayMode::Windowed => {
            window.set_fullscreen(None);
        }
        DisplayMode::Borderless => {
            window.set_fullscreen(Some(Fullscreen::Borderless(None)));
        }
        DisplayMode::Fullscreen => {
            let exclusive = window
                .current_monitor()
                .or_else(|| window.primary_monitor())
                .and_then(|m| {
                    let target = m.size();
                    let modes: Vec<_> = m.video_modes().collect();
                    let specs: Vec<(u32, u32, u32, u16)> = modes
                        .iter()
                        .map(|vm| {
                            let sz = vm.size();
                            (
                                sz.width,
                                sz.height,
                                vm.refresh_rate_millihertz(),
                                vm.bit_depth(),
                            )
                        })
                        .collect();
                    let idx = select_best_video_mode_index((target.width, target.height), &specs)?;
                    modes.into_iter().nth(idx)
                })
                .map(Fullscreen::Exclusive);
            window.set_fullscreen(Some(exclusive.unwrap_or(Fullscreen::Borderless(None))));
        }
    }
}

fn sync_window_and_ui_settings(settings: &ClientSettings, gpu: &mut GpuSurfaceState) {
    if settings.display_mode != gpu.applied_display_mode {
        apply_window_display_mode(&gpu.window, settings.display_mode);
        gpu.applied_display_mode = settings.display_mode;
    }
    // P2CU-043 (`UI-031`): Apply live windowed resolution changes immediately via `request_inner_size`.
    if settings.display_mode == DisplayMode::Windowed
        && settings.window_resolution != gpu.applied_window_resolution
    {
        if let Some([w, h]) = settings.window_resolution {
            let _ = gpu.window.request_inner_size(LogicalSize::new(
                f64::from(w.max(960)),
                f64::from(h.max(600)),
            ));
        }
        gpu.applied_window_resolution = settings.window_resolution;
    }
    let desired_scale = sanitize_ui_scale(settings.ui_scale);
    if (desired_scale - gpu.applied_ui_scale).abs() > 1e-4 {
        gpu.applied_ui_scale = configure_egui_context(&gpu.egui_ctx, desired_scale);
    } else {
        store_ui_scale_in_egui_ctx(&gpu.egui_ctx, gpu.applied_ui_scale);
    }
}

/// Returns `true` when the desktop window should confine the OS cursor to the viewport.
///
/// Releases capture immediately whenever the game is paused, unfocused, not `InGame`, or any
/// in-game overlay, chat input, external lifecycle modal (Save/Load/Leave), or un-dismissed
/// post-match outcome overlay is open (`P4CU-001`).
#[must_use]
pub fn should_capture_cursor(app: &ClientApp, window_has_focus: bool) -> bool {
    let outcome_modal_visible = app.runner.match_outcome.is_some() && !app.runner.outcome_dismissed;
    app.settings.capture_cursor
        && app.screen == ClientScreen::InGame
        && !app.runner.paused
        && !app.runner.input.show_pause_menu
        && !app.runner.input.show_keybinds_overlay
        && !app.runner.input.show_in_game_settings
        && !app.runner.input.show_help_modal
        && !app.runner.input.chat_open
        && !app.runner.input.external_modal_blocking
        && !outcome_modal_visible
        && window_has_focus
}

fn sync_cursor_capture(app: &ClientApp, gpu: &mut GpuSurfaceState) {
    let want_grab = should_capture_cursor(app, gpu.window.has_focus());
    if want_grab != gpu.applied_cursor_grab {
        let mode = if want_grab {
            winit::window::CursorGrabMode::Confined
        } else {
            winit::window::CursorGrabMode::None
        };
        if gpu.window.set_cursor_grab(mode).is_ok() || !want_grab {
            gpu.applied_cursor_grab = want_grab;
        }
    }
}

/// Configures the `wgpu` surface present mode when `VSync` changed.
///
/// MUST ONLY be called when NO `wgpu::SurfaceTexture` from `get_current_texture()` is alive
/// (`wgpu 30.0.2` panics with `PreviousOutputExists` if configured while a frame is acquired!).
fn sync_surface_present_mode_when_idle(settings: &ClientSettings, gpu: &mut GpuSurfaceState) {
    let desired_present = resolve_present_mode(settings.vsync);
    if settings.vsync != gpu.applied_vsync || gpu.surface_config.present_mode != desired_present {
        gpu.surface_config.present_mode = desired_present;
        gpu.surface
            .configure(gpu.renderer.device(), &gpu.surface_config);
        gpu.applied_vsync = settings.vsync;
    }
}

fn sync_display_and_ui_settings(settings: &ClientSettings, gpu: &mut GpuSurfaceState) {
    sync_window_and_ui_settings(settings, gpu);
    sync_surface_present_mode_when_idle(settings, gpu);
}

#[allow(clippy::too_many_lines)]
fn init_gpu_surface(
    event_loop: &ActiveEventLoop,
    settings: &ClientSettings,
) -> Result<GpuSurfaceState, DesktopError> {
    let init_size = settings
        .window_resolution
        .map_or(LogicalSize::new(1280.0, 720.0), |[w, h]| {
            LogicalSize::new(f64::from(w.max(960)), f64::from(h.max(600)))
        });
    let mut attrs = Window::default_attributes()
        .with_title("Rusty Warfare")
        .with_inner_size(init_size)
        .with_min_inner_size(LogicalSize::new(960.0, 600.0));
    #[cfg(target_os = "linux")]
    {
        attrs = WindowAttributesExtWayland::with_name(attrs, "rw-client", "rw-client");
        attrs = WindowAttributesExtX11::with_name(attrs, "rw-client", "rw-client");
    }
    if let Some(icon) = build_cyberpunk_window_icon() {
        attrs = attrs.with_window_icon(Some(icon));
    }
    let window = Arc::new(
        event_loop
            .create_window(attrs)
            .map_err(|e| DesktopError::Window(e.to_string()))?,
    );

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let surface = instance
        .create_surface(Arc::clone(&window))
        .map_err(|e| DesktopError::Gpu(e.to_string()))?;

    let adapter = match block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(&surface),
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    })) {
        Ok(hw) => hw,
        Err(hw_err) => {
            warn!(
                error = %hw_err,
                "hardware wgpu adapter unavailable; retrying with software fallback adapter"
            );
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: Some(&surface),
                force_fallback_adapter: true,
                apply_limit_buckets: false,
            }))
            .map_err(|fb_err| {
                DesktopError::Gpu(format!(
                    "no hardware ({hw_err}) or software fallback ({fb_err}) GPU adapter available"
                ))
            })?
        }
    };

    let info = adapter.get_info();
    info!(
        gpu_name = %info.name,
        backend = ?info.backend,
        "initialized desktop wgpu surface"
    );

    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("rw-client-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
        ..Default::default()
    }))
    .map_err(|e| DesktopError::Gpu(e.to_string()))?;

    let caps = surface.get_capabilities(&adapter);
    let format = caps
        .formats
        .iter()
        .copied()
        .find(|f| {
            matches!(
                f,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
            )
        })
        .or_else(|| caps.formats.first().copied())
        .ok_or_else(|| DesktopError::Gpu(String::from("no supported surface formats")))?;

    let size = window.inner_size();
    let max_dim = device.limits().max_texture_dimension_2d;
    let surface_config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: clamp_surface_extent(size.width, max_dim),
        height: clamp_surface_extent(size.height, max_dim),
        present_mode: resolve_present_mode(settings.vsync),
        desired_maximum_frame_latency: 2,
        alpha_mode: caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Opaque),
        view_formats: Vec::new(),
        color_space: wgpu::SurfaceColorSpace::default(),
    };
    surface.configure(&device, &surface_config);

    let egui_ctx = egui::Context::default();
    let initial_ui_scale = configure_egui_context(&egui_ctx, settings.ui_scale);
    apply_window_display_mode(&window, settings.display_mode);
    #[allow(clippy::cast_possible_truncation)]
    let scale_factor = window.scale_factor() as f32;
    let egui_winit = egui_winit::State::new(
        egui_ctx.clone(),
        egui::ViewportId::ROOT,
        &*window,
        Some(scale_factor),
        window.theme(),
        Some(device.limits().max_texture_dimension_2d as usize),
    );
    let egui_renderer = EguiRenderer::new(&device, format, RendererOptions::default());
    let renderer = CyberpunkRenderer::from_device(device, queue, format);

    let now = Instant::now();
    Ok(GpuSurfaceState {
        window,
        surface,
        surface_config,
        renderer,
        egui_ctx,
        egui_winit,
        egui_renderer,
        last_frame: now,
        next_frame_at: now,
        applied_display_mode: settings.display_mode,
        applied_window_resolution: settings.window_resolution,
        applied_cursor_grab: false,
        applied_vsync: settings.vsync,
        applied_ui_scale: initial_ui_scale,
        applied_match_generation: 0,
        snapshot_buf: RenderSnapshot::default(),
    })
}

#[allow(clippy::too_many_lines)]
fn render_live_frame(
    app: &mut ClientApp,
    gpu: &mut GpuSurfaceState,
    numpad: &mut NumpadInputState,
    menu_toast: &mut Option<TacticalToast>,
) -> Result<(), String> {
    // 0. Dynamically apply any changed Display Mode, VSync, UI Scale, Visual Overlay & Interface
    //    Volume settings BEFORE acquiring the swapchain texture (safe for `surface.configure`).
    sync_display_and_ui_settings(&app.settings, gpu);
    app.runner.set_ui_scale_factor(gpu.applied_ui_scale);
    app.runner.sync_visual_settings(
        app.settings.always_show_hp,
        app.settings.show_hp_changes,
        app.settings.show_unit_waypoints,
    );
    app.audio
        .set_interface_volume(app.settings.interface_volume);
    let audio_paused = app.screen == ClientScreen::InGame
        && (app.runner.paused
            || (app.runner.mode == crate::state::GameModeKind::Replay && app.runner.replay.paused));
    app.audio.set_paused(audio_paused);

    // 1. Acquire the swapchain frame BEFORE running `egui_ctx.run_ui(...)` so `Outdated`/`Lost`
    //    or transient swapchain skips NEVER discard non-empty `egui` `textures_delta` uploads
    //    (e.g. font atlas on frame 1 or DPI/resize transitions)!
    let (frame, suboptimal) = match gpu.surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(tex) => (tex, false),
        wgpu::CurrentSurfaceTexture::Suboptimal(tex) => (tex, true),
        wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
            let inner = gpu.window.inner_size();
            if inner.width > 0 && inner.height > 0 {
                let max_dim = gpu.renderer.device().limits().max_texture_dimension_2d;
                gpu.surface_config.width = clamp_surface_extent(inner.width, max_dim);
                gpu.surface_config.height = clamp_surface_extent(inner.height, max_dim);
                gpu.surface
                    .configure(gpu.renderer.device(), &gpu.surface_config);
            }
            return Ok(());
        }
        wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
            return Ok(());
        }
        wgpu::CurrentSurfaceTexture::Validation => {
            return Err(String::from("surface acquire: validation error"));
        }
    };

    // 2. Run `egui` UI & RTS input BEFORE building the world snapshot so camera pans,
    //    box-select drags, formation previews, physical Numpad state, and HiDPI `pixels_per_point`
    //    are 0-frame-lag synced between `egui` and `rw-render` on the exact same frame!
    numpad.store_in_egui_ctx(&gpu.egui_ctx);
    store_ui_scale_in_egui_ctx(&gpu.egui_ctx, gpu.applied_ui_scale);
    gpu.egui_ctx.data_mut(|d| {
        d.insert_temp::<Option<TacticalToast>>(menu_toast_egui_data_id(), menu_toast.clone())
    });
    let raw_input = gpu.egui_winit.take_egui_input(&gpu.window);
    let mut full_output = gpu.egui_ctx.run_ui(raw_input, |ui| {
        // Non-InGame status toast is presented exclusively once inside `ClientApp::draw_ui` (`UI-035`).
        app.draw_ui(ui);
    });
    numpad.clear_frame_presses();
    // Apply window/UI zoom changes immediately, but NEVER call `gpu.surface.configure(...)` while
    // `frame` (`SurfaceTexture`) is alive — VSync present-mode changes reconfigure after `present`.
    sync_window_and_ui_settings(&app.settings, gpu);
    sync_cursor_capture(app, gpu);
    app.runner.set_ui_scale_factor(gpu.applied_ui_scale);
    app.runner.sync_visual_settings(
        app.settings.always_show_hp,
        app.settings.show_hp_changes,
        app.settings.show_unit_waypoints,
    );
    app.audio
        .set_interface_volume(app.settings.interface_volume);
    let audio_paused = app.screen == ClientScreen::InGame
        && (app.runner.paused
            || (app.runner.mode == crate::state::GameModeKind::Replay && app.runner.replay.paused));
    app.audio.set_paused(audio_paused);
    gpu.egui_winit
        .handle_platform_output(&gpu.window, full_output.platform_output);

    // Always upload `textures_delta.set` immediately after `run_ui` so font atlas & UI textures
    // are guaranteed to persist even if a subsequent battlefield render call fails.
    for (id, deltas) in &full_output.textures_delta.set {
        for delta in deltas {
            gpu.egui_renderer.update_texture(
                gpu.renderer.device(),
                gpu.renderer.queue(),
                *id,
                delta,
            );
        }
    }

    let view = frame
        .texture
        .create_view(&wgpu::TextureViewDescriptor::default());
    // Always use the ACTUAL acquired swapchain texture dimensions (critical on Suboptimal/Wayland)
    let width = frame.texture.width().max(1);
    let height = frame.texture.height().max(1);

    // 3. Release high-water transient GPU resources whenever a match ends, switches maps,
    //    or returns to the main menu (`RND-004`), and interpolate into `gpu.snapshot_buf`
    //    in place to eliminate 144 Hz static-map deep clones (`RND-006`).
    let cur_match_gen = app.match_generation();
    if cur_match_gen != gpu.applied_match_generation {
        gpu.renderer.reset_match_resources();
        gpu.applied_match_generation = cur_match_gen;
    }

    //    Render instanced cyberpunk battlefield via `rw-render` using OS native DPI scale ONLY
    //    (decoupled from `settings.ui_scale` so changing UI Scale never zooms the 2D battlefield!).
    //    Non-fatal battlefield render errors MUST NOT skip the `egui` HUD/menu pass or drop
    //    the swapchain frame (which would freeze the window blank with unreachable UI!).
    app.fill_current_render_snapshot(&mut gpu.snapshot_buf);
    #[allow(clippy::cast_possible_truncation)]
    let native_scale = gpu.window.scale_factor() as f32;
    gpu.snapshot_buf.dpi_scale = resolve_battlefield_dpi_scale(
        full_output.pixels_per_point,
        native_scale,
        gpu.applied_ui_scale,
    );
    let viewer_team = app.runner.active_viewer_team();
    let battlefield_rendered = match gpu
        .renderer
        .render_to_view_with_presentation_and_shared_map(
            &view,
            &gpu.snapshot_buf,
            app.runner.shared_map_static(),
            width,
            height,
            viewer_team,
            &app.runner.viewer_presentation,
        ) {
        Ok(stats) => {
            app.runner.viewer_presentation.record_presented(
                viewer_team,
                &gpu.snapshot_buf,
                width,
                height,
            );
            app.runner.perf.frame_stats = stats;
            true
        }
        Err(err) => {
            warn!(
                error = %err,
                width,
                height,
                "non-fatal battlefield render error; presenting egui HUD/menus"
            );
            false
        }
    };

    // 4. Render cyberpunk `egui` HUD / menu pass on top of the battlefield
    let paint_jobs = gpu
        .egui_ctx
        .tessellate(full_output.shapes, full_output.pixels_per_point);
    let screen_desc = ScreenDescriptor {
        size_in_pixels: [width, height],
        pixels_per_point: full_output.pixels_per_point,
    };

    let mut encoder =
        gpu.renderer
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rw-client-live-egui-encoder"),
            });
    let extra_cmds = gpu.egui_renderer.update_buffers(
        gpu.renderer.device(),
        gpu.renderer.queue(),
        &mut encoder,
        &paint_jobs,
        &screen_desc,
    );
    {
        let egui_load = if battlefield_rendered {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(wgpu::Color {
                r: 0.02,
                g: 0.03,
                b: 0.06,
                a: 1.0,
            })
        };
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rw-client-live-egui-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: egui_load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let mut pass_static = pass.forget_lifetime();
        gpu.egui_renderer
            .render(&mut pass_static, &paint_jobs, &screen_desc);
    }

    let mut all_cmds = extra_cmds;
    all_cmds.push(encoder.finish());
    gpu.renderer.queue().submit(all_cmds);
    gpu.renderer.queue().present(frame);

    if let Some(hi_res) = app.runner.take_screenshot_requested() {
        let max_dim = gpu.renderer.device().limits().max_texture_dimension_2d;
        let base_dpi = gpu.snapshot_buf.dpi_scale;
        let (cap_w, cap_h, actual_scale) =
            compute_screenshot_dimensions(width, height, hi_res, max_dim, base_dpi);
        let mut shot_snapshot = gpu.snapshot_buf.clone();
        shot_snapshot.dpi_scale =
            (shot_snapshot.dpi_scale * actual_scale).clamp(0.5, MAX_RENDER_DPI_SCALE);
        let shots_dir = app.paths.screenshots_dir();
        let composite_ui =
            should_composite_ui_in_screenshot(app.screen, app.runner.input.is_ui_hidden());
        // Always render via the unified live shared-map & viewer-presentation pipeline (`UI-024`)
        // so hidden-HUD captures preserve identical terrain, fog, and world effects without UI/tactical cues.
        let shot_res = capture_live_composited_screenshot_png(
            gpu,
            &shot_snapshot,
            app.runner.shared_map_static(),
            viewer_team,
            &app.runner.viewer_presentation,
            &paint_jobs,
            full_output.pixels_per_point * actual_scale,
            composite_ui,
            cap_w,
            cap_h,
            &shots_dir,
        );
        match &shot_res {
            Ok(saved_path) => {
                info!(
                    path = %saved_path.display(),
                    width = cap_w,
                    height = cap_h,
                    scale = actual_scale,
                    hi_res,
                    "captured desktop client screenshot"
                );
            }
            Err(err) => {
                warn!(error = %err, "desktop screenshot capture failed");
            }
        }
        let toast = format_screenshot_toast(&shot_res);
        if app.screen == ClientScreen::InGame {
            app.runner.input.toast = Some(toast);
        } else {
            // P2CU-086: Menu screenshots write only `menu_toast` so a stale toast never pops on match entry.
            *menu_toast = Some(toast);
        }
    }

    for id in &full_output.textures_delta.free {
        gpu.egui_renderer.free_texture(id);
    }
    full_output.textures_delta.clear();

    // `frame` has been consumed by `queue().present(frame)`, so reconfiguring the swapchain
    // surface for resize, suboptimal state, or a live VSync toggle is now 100% safe!
    let desired_present = resolve_present_mode(app.settings.vsync);
    let vsync_changed = app.settings.vsync != gpu.applied_vsync
        || gpu.surface_config.present_mode != desired_present;
    let size_changed =
        suboptimal || width != gpu.surface_config.width || height != gpu.surface_config.height;
    if size_changed || vsync_changed {
        let inner = gpu.window.inner_size();
        if inner.width > 0 && inner.height > 0 {
            let max_dim = gpu.renderer.device().limits().max_texture_dimension_2d;
            gpu.surface_config.width = clamp_surface_extent(inner.width, max_dim);
            gpu.surface_config.height = clamp_surface_extent(inner.height, max_dim);
        }
        gpu.surface_config.present_mode = desired_present;
        gpu.surface
            .configure(gpu.renderer.device(), &gpu.surface_config);
        gpu.applied_vsync = app.settings.vsync;
    }
    Ok(())
}

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::park(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screenshot_rejects_a_failed_final_flush() {
        struct FailFlush;
        impl std::io::Write for FailFlush {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::other("flush failed"))
            }
        }
        assert!(encode_screenshot(FailFlush, &[0; 4], 1, 1).is_err());
        assert!(encode_screenshot(Vec::new(), &[0; 3], 1, 1).is_err());
    }

    #[test]
    fn concurrent_screenshots_preserve_each_complete_image() {
        let dir = std::env::temp_dir().join(format!("rw_shots_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let paths = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..8_u8)
                .map(|value| {
                    let dir = &dir;
                    scope.spawn(move || save_screenshot(&[value; 4], 1, 1, dir, 7).unwrap())
                })
                .collect();
            jobs.into_iter()
                .map(|job| job.join().unwrap())
                .collect::<Vec<_>>()
        });
        for (value, path) in (0..8_u8).zip(paths) {
            let bytes = std::fs::read(&path).unwrap();
            let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
                .read_info()
                .unwrap();
            let mut pixel = [0; 4];
            reader.next_frame(&mut pixel).unwrap();
            reader.finish().unwrap();
            assert_eq!(pixel, [value; 4]);
            std::fs::remove_file(path).unwrap();
        }
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn w15_present_mode_and_ui_scale_sanitization() {
        assert_eq!(resolve_present_mode(true), wgpu::PresentMode::AutoVsync);
        assert_eq!(resolve_present_mode(false), wgpu::PresentMode::AutoNoVsync);
        assert!((sanitize_ui_scale(0.2) - 0.75).abs() < 1e-6);
        assert!((sanitize_ui_scale(1.25) - 1.25).abs() < 1e-6);
        assert!((sanitize_ui_scale(3.0) - 1.5).abs() < 1e-6);
        assert!((sanitize_ui_scale(f32::NAN) - 1.0).abs() < 1e-6);
        assert!((sanitize_ui_scale(f32::INFINITY) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn w16_numpad_input_state_hires_screenshot_and_fullscreen_mode_selection() {
        // 1. Physical Numpad state tracking + egui ctx storage + focus-loss clear
        let mut np = NumpadInputState::default();
        assert_eq!(
            map_winit_numpad_key(WinitKeyCode::Numpad8),
            Some(KeyCode::Numpad8)
        );
        assert_eq!(
            map_winit_numpad_key(WinitKeyCode::NumpadAdd),
            Some(KeyCode::NumpadAdd)
        );
        assert_eq!(map_winit_numpad_key(WinitKeyCode::Digit8), None);
        np.record_key_event(KeyCode::Numpad8, true, false);
        assert!(np.is_down(KeyCode::Numpad8));
        assert!(np.is_pressed(KeyCode::Numpad8));
        assert!(np.is_numpad_digit_pressed(8));
        assert!(np.any_numpad_digit_pressed());

        let ctx = egui::Context::default();
        np.store_in_egui_ctx(&ctx);
        assert_eq!(NumpadInputState::from_egui_ctx(&ctx), np);

        np.clear_frame_presses();
        assert!(np.is_down(KeyCode::Numpad8));
        assert!(!np.is_pressed(KeyCode::Numpad8));
        assert!(!np.any_numpad_digit_pressed());

        np.clear_all();
        assert!(!np.is_down(KeyCode::Numpad8));

        // 2. 2x Hi-Res screenshot uniform scaling, aspect preservation, VRAM & DPI bounds
        let (w1, h1, s1) = compute_screenshot_dimensions(1920, 1080, true, 8192, 1.0);
        assert_eq!((w1, h1), (3840, 2160));
        assert!((s1 - 2.0).abs() < 1e-3);

        let (w2, h2, s2) = compute_screenshot_dimensions(2560, 1440, true, 8192, 1.0);
        assert_eq!((w2, h2), (4096, 2304));
        let orig_aspect = 2560.0_f32 / 1440.0_f32;
        #[allow(clippy::cast_precision_loss)]
        let shot_aspect = w2 as f32 / h2 as f32;
        assert!(
            (orig_aspect - shot_aspect).abs() < 0.01,
            "1440p Hi-Res must preserve exact 16:9 aspect ratio ({w2}x{h2})"
        );
        assert!((s2 - 1.6).abs() < 0.01);
        assert!(u64::from(w2) * u64::from(h2) <= 12_000_000);

        let (w3, h3, _) = compute_screenshot_dimensions(4096, 4096, true, 8192, 1.0);
        assert!(u64::from(w3) * u64::from(h3) <= 12_000_000);
        assert_eq!(w3, h3, "square window must keep 1:1 aspect ratio");

        let (_, _, s4) = compute_screenshot_dimensions(1280, 720, true, 8192, 4.0);
        assert!(
            4.0 * s4 <= MAX_RENDER_DPI_SCALE + 1e-3,
            "Hi-Res scale must stay within 6.0 dpi_scale headroom"
        );

        // 3. Fullscreen exclusive video mode selection prefers native size + highest refresh
        let modes = [
            (640, 480, 60_000, 32),
            (2560, 1440, 60_000, 32),
            (2560, 1440, 144_000, 24),
            (2560, 1440, 144_000, 32),
            (1920, 1080, 240_000, 32),
        ];
        assert_eq!(select_best_video_mode_index((2560, 1440), &modes), Some(3));
        assert_eq!(select_best_video_mode_index((3840, 2160), &modes), Some(3));
        assert_eq!(select_best_video_mode_index((1920, 1080), &[]), None);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w17_key_mapping_numpad_ui_scale_decoupling_and_menu_toast() {
        // 1. Exhaustive `map_winit_key_code` coverage (letters, digits, F1-F12, arrows, punctuation, numpad, unmapped)
        let mappings: &[(WinitKeyCode, KeyCode)] = &[
            (WinitKeyCode::KeyA, KeyCode::A),
            (WinitKeyCode::KeyB, KeyCode::B),
            (WinitKeyCode::KeyC, KeyCode::C),
            (WinitKeyCode::KeyD, KeyCode::D),
            (WinitKeyCode::KeyE, KeyCode::E),
            (WinitKeyCode::KeyF, KeyCode::F),
            (WinitKeyCode::KeyG, KeyCode::G),
            (WinitKeyCode::KeyH, KeyCode::H),
            (WinitKeyCode::KeyI, KeyCode::I),
            (WinitKeyCode::KeyJ, KeyCode::J),
            (WinitKeyCode::KeyK, KeyCode::K),
            (WinitKeyCode::KeyL, KeyCode::L),
            (WinitKeyCode::KeyM, KeyCode::M),
            (WinitKeyCode::KeyN, KeyCode::N),
            (WinitKeyCode::KeyO, KeyCode::O),
            (WinitKeyCode::KeyP, KeyCode::P),
            (WinitKeyCode::KeyQ, KeyCode::Q),
            (WinitKeyCode::KeyR, KeyCode::R),
            (WinitKeyCode::KeyS, KeyCode::S),
            (WinitKeyCode::KeyT, KeyCode::T),
            (WinitKeyCode::KeyU, KeyCode::U),
            (WinitKeyCode::KeyV, KeyCode::V),
            (WinitKeyCode::KeyW, KeyCode::W),
            (WinitKeyCode::KeyX, KeyCode::X),
            (WinitKeyCode::KeyY, KeyCode::Y),
            (WinitKeyCode::KeyZ, KeyCode::Z),
            (WinitKeyCode::Digit0, KeyCode::Num0),
            (WinitKeyCode::Digit1, KeyCode::Num1),
            (WinitKeyCode::Digit2, KeyCode::Num2),
            (WinitKeyCode::Digit3, KeyCode::Num3),
            (WinitKeyCode::Digit4, KeyCode::Num4),
            (WinitKeyCode::Digit5, KeyCode::Num5),
            (WinitKeyCode::Digit6, KeyCode::Num6),
            (WinitKeyCode::Digit7, KeyCode::Num7),
            (WinitKeyCode::Digit8, KeyCode::Num8),
            (WinitKeyCode::Digit9, KeyCode::Num9),
            (WinitKeyCode::F1, KeyCode::F1),
            (WinitKeyCode::F2, KeyCode::F2),
            (WinitKeyCode::F3, KeyCode::F3),
            (WinitKeyCode::F4, KeyCode::F4),
            (WinitKeyCode::F5, KeyCode::F5),
            (WinitKeyCode::F6, KeyCode::F6),
            (WinitKeyCode::F7, KeyCode::F7),
            (WinitKeyCode::F8, KeyCode::F8),
            (WinitKeyCode::F9, KeyCode::F9),
            (WinitKeyCode::F10, KeyCode::F10),
            (WinitKeyCode::F11, KeyCode::F11),
            (WinitKeyCode::F12, KeyCode::F12),
            (WinitKeyCode::ArrowUp, KeyCode::ArrowUp),
            (WinitKeyCode::ArrowDown, KeyCode::ArrowDown),
            (WinitKeyCode::ArrowLeft, KeyCode::ArrowLeft),
            (WinitKeyCode::ArrowRight, KeyCode::ArrowRight),
            (WinitKeyCode::Space, KeyCode::Space),
            (WinitKeyCode::Enter, KeyCode::Enter),
            (WinitKeyCode::NumpadEnter, KeyCode::Enter),
            (WinitKeyCode::Escape, KeyCode::Escape),
            (WinitKeyCode::Tab, KeyCode::Tab),
            (WinitKeyCode::Backspace, KeyCode::Backspace),
            (WinitKeyCode::Delete, KeyCode::Delete),
            (WinitKeyCode::Pause, KeyCode::Pause),
            (WinitKeyCode::PageUp, KeyCode::PageUp),
            (WinitKeyCode::PageDown, KeyCode::PageDown),
            (WinitKeyCode::Home, KeyCode::Home),
            (WinitKeyCode::Equal, KeyCode::Equals),
            (WinitKeyCode::Minus, KeyCode::Minus),
            (WinitKeyCode::BracketLeft, KeyCode::OpenBracket),
            (WinitKeyCode::BracketRight, KeyCode::CloseBracket),
            (WinitKeyCode::Period, KeyCode::Period),
            (WinitKeyCode::Numpad0, KeyCode::Numpad0),
            (WinitKeyCode::Numpad1, KeyCode::Numpad1),
            (WinitKeyCode::Numpad2, KeyCode::Numpad2),
            (WinitKeyCode::Numpad3, KeyCode::Numpad3),
            (WinitKeyCode::Numpad4, KeyCode::Numpad4),
            (WinitKeyCode::Numpad5, KeyCode::Numpad5),
            (WinitKeyCode::Numpad6, KeyCode::Numpad6),
            (WinitKeyCode::Numpad7, KeyCode::Numpad7),
            (WinitKeyCode::Numpad8, KeyCode::Numpad8),
            (WinitKeyCode::Numpad9, KeyCode::Numpad9),
            (WinitKeyCode::NumpadAdd, KeyCode::NumpadAdd),
            (WinitKeyCode::NumpadSubtract, KeyCode::NumpadSubtract),
        ];
        for &(winit_code, expected) in mappings {
            assert_eq!(map_winit_key_code(winit_code), Some(expected));
        }
        assert_eq!(map_winit_key_code(WinitKeyCode::ShiftLeft), None);
        assert_eq!(map_winit_key_code(WinitKeyCode::ControlRight), None);
        assert_eq!(map_winit_key_code(WinitKeyCode::ScrollLock), None);

        // 2. `is_numpad_digit_down` and `is_pressed_or_repeat` across press, repeat, clear, release
        let mut np = NumpadInputState::default();
        for d in 0..=9_u8 {
            assert!(!np.is_numpad_digit_down(d));
            let key = numpad_digit_key(d).expect("digit key");
            np.record_key_event(key, true, false);
            assert!(np.is_numpad_digit_down(d));
            assert!(np.is_pressed(key));
            assert!(np.is_pressed_or_repeat(key));
        }
        assert!(!np.is_numpad_digit_down(10));
        np.clear_frame_presses();
        assert!(!np.is_pressed(KeyCode::NumpadAdd));
        assert!(!np.is_pressed_or_repeat(KeyCode::NumpadAdd));
        // OS key-repeat sets `is_pressed_or_repeat` WITHOUT firing non-repeat `is_pressed`
        np.record_key_event(KeyCode::NumpadAdd, true, true);
        assert!(np.is_down(KeyCode::NumpadAdd));
        assert!(!np.is_pressed(KeyCode::NumpadAdd));
        assert!(np.is_pressed_or_repeat(KeyCode::NumpadAdd));
        np.record_key_event(KeyCode::NumpadAdd, false, false);
        assert!(!np.is_down(KeyCode::NumpadAdd));

        // 3. `configure_egui_context` disables `zoom_with_keyboard` and stores `ui_scale`
        let ctx = egui::Context::default();
        let applied = configure_egui_context(&ctx, 1.25);
        assert!((applied - 1.25).abs() < 1e-6);
        assert!(
            !ctx.options(|o| o.zoom_with_keyboard),
            "egui zoom_with_keyboard must be disabled so Ctrl+0/Ctrl++/Ctrl+- never hijack UI scale"
        );
        assert!((read_ui_scale_from_egui_ctx(&ctx) - 1.25).abs() < 1e-6);

        // 4. Decoupled UI Scale <-> battlefield logical coordinate conversion across 0.75x..1.5x
        for scale in [0.75_f32, 1.0, 1.25, 1.5] {
            let native_dpi = 2.0_f32;
            let ppp = native_dpi * scale;
            assert!(
                (resolve_battlefield_dpi_scale(ppp, native_dpi, scale) - native_dpi).abs() < 1e-6,
                "battlefield dpi_scale must track OS native DPI, independent of UI scale {scale}"
            );
            assert!(
                (resolve_battlefield_dpi_scale(ppp, 0.0, scale) - native_dpi).abs() < 1e-4,
                "fallback dpi_scale must divide out ui_scale={scale}"
            );
            let egui_pt = [420.0_f32, 215.5_f32];
            let bf_pt = egui_point_to_battlefield_logical(egui_pt, scale);
            let roundtrip = battlefield_logical_to_egui(bf_pt, scale);
            assert!((roundtrip[0] - egui_pt[0]).abs() < 1e-4);
            assert!((roundtrip[1] - egui_pt[1]).abs() < 1e-4);
            let bf_vp =
                egui_viewport_to_battlefield_logical([1280.0 / scale, 720.0 / scale], scale);
            assert!((bf_vp[0] - 1280.0).abs() < 1e-3);
            assert!((bf_vp[1] - 720.0).abs() < 1e-3);
        }
        assert!((resolve_battlefield_dpi_scale(f32::NAN, f32::NAN, 1.0) - 1.0).abs() < 1e-6);

        // 5. Screenshot menu toast formatting + egui ctx temp storage + headless render smoke
        let ok_toast = format_screenshot_toast(&Ok(PathBuf::from("/tmp/screenshot-2026-01.png")));
        assert!(ok_toast.is_smart_flank);
        assert!(
            ok_toast
                .text
                .contains("Screenshot saved: screenshot-2026-01.png")
        );
        let err_toast = format_screenshot_toast(&Err(String::from("disk full")));
        assert!(!err_toast.is_smart_flank);
        assert!(err_toast.text.contains("Screenshot failed: disk full"));

        assert!(menu_toast_from_egui_ctx(&ctx).is_none());
        ctx.data_mut(|d| {
            d.insert_temp::<Option<TacticalToast>>(
                menu_toast_egui_data_id(),
                Some(ok_toast.clone()),
            );
        });
        assert_eq!(
            menu_toast_from_egui_ctx(&ctx).map(|t| t.text),
            Some(ok_toast.text.clone())
        );
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            crate::screens::draw_non_ingame_menu_toast(ui.ctx(), &ok_toast);
        });
        out.textures_delta.clear();
        ctx.data_mut(|d| {
            d.insert_temp::<Option<TacticalToast>>(menu_toast_egui_data_id(), None);
        });
        assert!(menu_toast_from_egui_ctx(&ctx).is_none());
    }
}
