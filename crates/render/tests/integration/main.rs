//! Consolidated integration test binary for `render`.

#![allow(clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

static GLOBAL_ATLAS_LOCK: Mutex<()> = Mutex::new(());
static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) struct GlobalAtlasGuard(#[allow(dead_code)] MutexGuard<'static, ()>);

impl Drop for GlobalAtlasGuard {
    fn drop(&mut self) {
        let _ = rw_render::reset_active_unit_atlas();
    }
}

/// Serializes tests that mutate the process-global active [`rw_render::UnitAtlas`]
/// and resets it to the default procedural atlas when the guard drops.
pub(crate) fn lock_global_atlas() -> GlobalAtlasGuard {
    GlobalAtlasGuard(
        GLOBAL_ATLAS_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner),
    )
}

/// Runs a headless GPU test against the shared [`rw_render::CyberpunkRenderer`], skipping
/// ONLY [`rw_render::RenderError::AdapterUnavailable`] and panicking on every other
/// [`rw_render::RenderError`] so real GPU/driver/budget regressions are never silently masked.
pub(crate) fn run_headless_gpu_test<T>(
    render: impl FnOnce(&mut rw_render::CyberpunkRenderer) -> Result<T, rw_render::RenderError>,
) -> Option<T> {
    match rw_render::with_shared_headless_renderer(render) {
        Ok(value) => Some(value),
        Err(rw_render::RenderError::AdapterUnavailable) => None,
        Err(err) => panic!("headless GPU test failed with unexpected RenderError: {err}"),
    }
}

/// RAII temporary output directory that uses an explicit environment override when provided
/// (preserving outputs for inspection) or creates an isolated per-PID/per-test directory under
/// `std::env::temp_dir()` and removes it cleanly on drop (even on test panic).
pub(crate) struct TestTempDir {
    path: PathBuf,
    cleanup: bool,
}

impl TestTempDir {
    pub(crate) fn from_env_or_temp(env_var: &str, prefix: &str) -> Self {
        if let Ok(dir) = std::env::var(env_var)
            && !dir.is_empty()
        {
            let path = PathBuf::from(dir);
            std::fs::create_dir_all(&path).expect("create configured test output dir");
            return Self {
                path,
                cleanup: false,
            };
        }
        Self::new(prefix)
    }

    pub(crate) fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{seq}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create isolated test temp dir");
        Self {
            path,
            cleanup: true,
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        if self.cleanup {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

/// Samples a single RGBA8 pixel `(x, y)` from a tight row-major pixel buffer.
pub(crate) fn sample_rgba(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

/// Deterministic 64-bit FNV-1a hash over raw byte slices for pixel/frame fingerprinting.
pub(crate) fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

mod all_maps_contact_sheet;
mod maps_parity_render_tests;
mod p2_render_regressions_tests;
mod p3_render_regressions_tests;
mod p4_render_regressions_tests;
mod render_tests;
mod unit_art_tests;
mod viewer_presentation;
mod w13_visuals_tests;
mod w14_render_fixes_tests;
mod w15_render_parity_tests;
mod w16_render_fixes_tests;
mod w17_render_coverage_tests;
mod w18_render_fixes_tests;
mod w19_render_fixes_tests;
