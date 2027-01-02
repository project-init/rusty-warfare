//! Shared hermetic test helpers guaranteeing ZERO client integration tests ever read or write
//! the host user's `~/.local/share/rusty-warfare/` directory.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rw_client::match_runner::MatchRunner;
use rw_client::{ClientApp, ClientPaths};
use rw_render::RenderQuality;
use rw_sim::FogState;
use rw_types::{TeamId, TilePos};

static ISOLATED_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

/// RAII temporary data directory automatically deleted when the test ends (even on panic).
///
/// Bind to a named variable (e.g. `_data_dir`) so the directory stays alive for the test scope.
#[must_use]
#[derive(Debug)]
pub struct TempDataDir {
    path: PathBuf,
}

impl TempDataDir {
    /// Creates a unique temporary directory under `std::env::temp_dir()`.
    #[allow(clippy::expect_used)]
    pub fn new(tag: &str) -> Self {
        let seq = ISOLATED_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rw_client_test_{tag}_{pid}_{seq}"));
        std::fs::create_dir_all(&path).expect("create isolated temp test dir");
        Self { path }
    }

    /// Returns the filesystem path of this isolated temporary directory.
    #[allow(dead_code)]
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDataDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Initializes a hermetic [`ClientApp`] whose `data_dir`, `settings_path`, `saves_dir`,
/// `replays_dir`, and `crashes_dir` all reside inside a unique temporary directory cleaned up
/// automatically when the returned [`TempDataDir`] guard is dropped.
pub fn isolated_client_app(tag: &str) -> (ClientApp, TempDataDir) {
    let data_dir = TempDataDir::new(tag);
    let paths = ClientPaths::with_data_dir(data_dir.path.clone());
    let app = ClientApp::initialize_with_paths(paths, false);
    (app, data_dir)
}

/// Check the last tick of retained sight and the first tick of fog memory.
#[allow(
    dead_code,
    reason = "only the fog fixtures need to advance through an LOS sweep"
)]
pub fn step_through_los_sweep(runner: &mut MatchRunner, tile: TilePos, sweep: u64) {
    for _ in runner.world.tick().0..sweep - 1 {
        runner.step_single_tick(RenderQuality::High);
    }
    assert_eq!(
        runner.world.fog().tile_state(TeamId(0), tile),
        FogState::Visible
    );
    runner.step_single_tick(RenderQuality::High);
    assert_eq!(runner.world.tick().0, sweep);
    assert_eq!(
        runner.world.fog().tile_state(TeamId(0), tile),
        FogState::Explored
    );
}

/// Wait for an exact lockstep barrier, allowing slow frames while bounding a real stall.
#[allow(dead_code, reason = "only used by multiplayer tests")]
#[track_caller]
pub fn advance_to_tick(peers: &mut [&mut ClientApp], target: u64) {
    use std::time::{Duration, Instant};

    assert!(!peers.is_empty());
    let mut slowest = 0;
    let mut deadline = Instant::now() + Duration::from_secs(12);
    loop {
        for app in peers.iter_mut() {
            if app.runner.world.tick().0 < target {
                // A blocked turn retains its time budget. Don't accumulate extra steps
                // while polling or a delayed packet could carry us past the barrier.
                let dt = (rw_client::SIM_STEP_SECS - app.runner.accumulator_secs).max(0.0);
                app.update_simulation(dt);
            } else {
                app.net.poll_network_events();
            }
            assert!(
                app.runner.world.tick().0 <= target,
                "overshot tick {target}"
            );
        }
        let tick = peers
            .iter()
            .map(|a| a.runner.world.tick().0)
            .fold(target, u64::min);
        if tick == target {
            return;
        }
        if tick > slowest {
            slowest = tick;
            deadline = Instant::now() + Duration::from_secs(12);
        }
        assert!(
            Instant::now() < deadline,
            "stalled advancing to {target}: {:?}",
            peers
                .iter()
                .map(|a| (
                    a.runner.world.tick(),
                    &a.net.status_message,
                    &a.runner.mp_disconnect_banner
                ))
                .collect::<Vec<_>>()
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Returns the workspace root directory derived strictly from `CARGO_MANIFEST_DIR` so tests
/// never depend on process CWD (`P2CU-062`).
#[allow(dead_code)]
#[must_use]
pub fn workspace_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

/// Resolves a required unit prototype by `code_name` (exact or `<pack>:<slug>` suffix), panicking
/// loudly on a miss instead of silently falling back to an unrelated `UnitTypeId` (`P2CU-008`).
#[allow(dead_code, clippy::panic)]
#[track_caller]
#[must_use]
pub fn require_unit_type(reg: &rw_types::BakedRegistry, names: &[&str]) -> rw_types::UnitTypeId {
    for &name in names {
        if let Some(proto) = reg.unit_by_code_name(name) {
            return proto.id;
        }
        let suffix = format!(":{name}");
        if let Some(proto) = reg.units.iter().find(|u| u.code_name.ends_with(&suffix)) {
            return proto.id;
        }
    }
    panic!(
        "require_unit_type: none of {names:?} found in registry ({} units)",
        reg.units.len()
    );
}

/// Advances an isolated desktop match or replay to an exact simulation tick.
#[allow(dead_code, reason = "shared by continuation and reload tests")]
pub fn step_to(app: &mut ClientApp, tick: u64) {
    for _ in app.runner.world.tick().0..tick {
        app.runner.step_single_tick(RenderQuality::High);
    }
    assert_eq!(app.runner.world.tick().0, tick);
    assert_eq!(app.runner.replay.error, None);
}
