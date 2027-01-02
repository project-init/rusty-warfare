//! Desktop-only cyberpunk client binary entry point for **Rusty Warfare**.
//!
//! Usage:
//! - `mise run play` — launches the live `winit` + `wgpu` + `egui` cyberpunk desktop client.
//! - `rw-client --mode skirmish|sandbox|menu` — opens directly in the requested mode.
//! - `rw-client --headless-check` — validates maps, mods and 60 Hz simulation startup without opening a window.
//! - `rw-client --gpu-smoke-test <png_path>` — initializes a real hardware `wgpu` GPU device, runs 180 combat ticks on `dual_ridge.tmx`, renders & reads back a live GPU frame PNG, and logs GPU metrics.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use rw_client::{
    BoundedLogFile, ClientApp, ClientPaths, install_crash_handler, run_desktop_client,
    run_gpu_smoke_test,
};
use rw_types::{PERF_BUDGETS, SIM_TICK_HZ};
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::util::SubscriberInitExt as _;

const USAGE: &str = "Usage: rw-client [--mode menu|skirmish|sandbox] [--headless-check]
       rw-client --gpu-smoke-test <output.png>
       rw-client --version | --help";

#[derive(Debug)]
enum Launch {
    Help,
    Version,
    Gpu(PathBuf),
    Desktop {
        mode: rw_client::ClientScreen,
        sandbox: bool,
        check: bool,
    },
}

fn parse_args() -> Result<Launch, String> {
    let mut args = std::env::args_os().skip(1).peekable();
    let mut mode = None;
    let mut check = false;
    while let Some(arg) = args.next() {
        let alone = mode.is_none() && !check;
        match arg.to_str() {
            Some("--help" | "-h") if alone && args.peek().is_none() => return Ok(Launch::Help),
            Some("--version" | "-V") if alone && args.peek().is_none() => {
                return Ok(Launch::Version);
            }
            Some("--gpu-smoke-test") if alone => {
                let output = args
                    .next()
                    .filter(|p| !p.is_empty() && !p.to_string_lossy().starts_with('-'))
                    .ok_or("--gpu-smoke-test requires an output PNG path")?;
                if args.next().is_some() {
                    return Err("--gpu-smoke-test takes one output path".into());
                }
                return Ok(Launch::Gpu(output.into()));
            }
            Some("--mode") if mode.is_none() => {
                mode = Some(
                    match args.next().as_deref().and_then(std::ffi::OsStr::to_str) {
                        Some("menu") => (rw_client::ClientScreen::MainMenu, false),
                        Some("sandbox") => (rw_client::ClientScreen::InGame, true),
                        Some("skirmish") => (rw_client::ClientScreen::InGame, false),
                        _ => return Err("--mode requires menu, skirmish or sandbox".into()),
                    },
                );
            }
            Some("--headless-check") if !check => check = true,
            _ => {
                return Err(format!(
                    "Unexpected or duplicate option {}",
                    arg.to_string_lossy()
                ));
            }
        }
    }
    let (mode, sandbox) = mode.unwrap_or((rw_client::ClientScreen::MainMenu, false));
    Ok(Launch::Desktop {
        mode,
        sandbox,
        check,
    })
}

fn main() -> ExitCode {
    let action = match parse_args() {
        Ok(Launch::Help) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Ok(Launch::Version) => {
            println!("rw-client {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Ok(action) => action,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    let paths = ClientPaths::discover();
    install_crash_handler(paths.crashes_dir.clone());

    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,rw_sim=info,rw_ai=info,rw_net=info"));
    init_client_tracing(&paths.logs_dir(), filter);

    let (mode, sandbox, headless_check) = match action {
        Launch::Desktop {
            mode,
            sandbox,
            check,
        } => (mode, sandbox, check),
        Launch::Gpu(png_path) => return gpu_check(&png_path),
        Launch::Help | Launch::Version => return ExitCode::SUCCESS,
    };
    let mut app = ClientApp::initialize_with_options(!headless_check);
    if headless_check && let Err(reason) = app.validate_launch_content() {
        eprintln!("Startup check failed: {reason}");
        return ExitCode::FAILURE;
    }
    if mode == rw_client::ClientScreen::InGame {
        if sandbox {
            if let Some(preset) = app.mods.game_modes().iter().find(|m| m.id() == "sandbox") {
                app.skirmish.apply_game_mode_preset(preset);
            } else {
                app.skirmish.game_mode = "sandbox".into();
            }
            app.skirmish.launch_as_sandbox = true;
        }
        app.launch_skirmish(sandbox);
    }
    info!(
        sim_tick_hz = SIM_TICK_HZ,
        maps_loaded = app.maps.entries.len(),
        units_baked = app.mods.active_registry().units.len(),
        mods_dir = %app.paths.mods_dir.display(),
        maps_dir = %app.paths.maps_dir.display(),
        data_dir = %app.paths.data_dir.display(),
        audio_backend = %app.audio.backend_label,
        max_ram_mb = PERF_BUDGETS.max_game_ram_mb,
        max_vram_mb = PERF_BUDGETS.max_vram_mb,
        "Rusty Warfare cyberpunk desktop client initialized"
    );

    if headless_check {
        let before = app.runner.world.tick().0;
        app.update_simulation(1.0 / f64::from(SIM_TICK_HZ));
        let tick = app.runner.world.tick().0;
        if app.screen != mode || tick != before + 1 {
            eprintln!(
                "Startup check failed: screen={:?} tick={before} -> {tick}",
                app.screen
            );
            return ExitCode::FAILURE;
        }
        println!(
            "screen={:?} rules={} map_id={} tick={tick} maps_loaded={} units_baked={} ai_capable=true active_ai_seats={}",
            app.screen,
            app.runner.world.config().game_mode,
            app.runner.active_map_id(),
            app.maps.entries.len(),
            app.runner.world.registry().units.len(),
            app.runner.ai_commanders.len(),
        );
        return ExitCode::SUCCESS;
    }

    if let Err(err) = run_desktop_client(app) {
        error!(error = %err, "desktop client exited with error");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

fn init_client_tracing(logs_dir: &std::path::Path, filter: EnvFilter) {
    match BoundedLogFile::open(logs_dir) {
        Ok(log_file) => {
            let stdout_layer = tracing_subscriber::fmt::layer().with_writer(std::io::stdout);
            let file_layer = tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .with_writer(log_file);
            let _ = tracing_subscriber::registry()
                .with(filter)
                .with(stdout_layer)
                .with(file_layer)
                .try_init();
        }
        Err(err) => {
            let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
            warn!(
                path = %logs_dir.display(),
                error = %err,
                "unable to open bounded runtime log file; continuing with stdout-only logging"
            );
        }
    }
}

fn gpu_check(png_path: &std::path::Path) -> ExitCode {
    match run_gpu_smoke_test(png_path) {
        Ok(report) => {
            info!(
                gpu_adapter = %report.adapter.name,
                gpu_backend = %report.adapter.backend,
                gpu_device_type = %report.adapter.device_type,
                gpu_driver = %report.adapter.driver,
                gpu_driver_info = %report.adapter.driver_info,
                maps_loaded = report.maps_loaded,
                units_baked = report.units_baked,
                map_id = %report.map_id,
                ticks_simulated = report.ticks_simulated,
                resolution = format!("{}x{}", report.width, report.height),
                draw_calls = report.draw_calls,
                instances = report.instance_count,
                vram_mb = format!("{:.2}", report.vram_estimate_mb),
                gpu_frame_ms = format!("{:.3}", report.gpu_frame_ms),
                non_black_ratio = format!("{:.3}", report.non_black_pixel_ratio),
                png_path = %report.png_path.display(),
                "REAL HARDWARE GPU SMOKE TEST PASSED"
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            error!(error = %err, "hardware GPU smoke test failed");
            ExitCode::FAILURE
        }
    }
}
