//! Binary entry point for `rw-headless`.
//!
//! - Default (no args), `mcp`, or `--mcp`: runs the 14-tool + 4-resource pure-Rust JSON-RPC 2.0
//!   stdio MCP server (tracing logs go exclusively to `stderr` so `stdout` stays pure JSON-RPC 2.0).
//! - `--soak [--full] [--ticks N] [--seed S] [--matches M] [--maps-dir DIR] [--mods-dir DIR]`:
//!   runs a dual-world + `.rwr` replay deterministic `60 Hz` multi-biome soak test with
//!   `p99_tick_ms` and RSS reporting.
//! - `mod-init <dir> [--id <mod_id>]`:
//!   scaffolds a valid starter mod package with `mod.toml`, sample TOML data, `scripts/init.luau`,
//!   and `rusty_warfare.d.luau` strict LSP typedefs.
//! - `mod-check <dir> [--core-mods-dir <dir>]`:
//!   validates a mod package or mods directory with per-mod diagnostics and Luau sandbox checks.
//! - `--help` / `-h` / `help`, `--version` / `-V`:
//!   prints CLI usage or version information and exits `0`.

#![forbid(unsafe_code)]

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use rw_headless::{
    FULL_MATCH_TICKS_30_MIN, FULL_SOAK_MATCH_COUNT, McpServer, SoakConfig, run_mod_check,
    run_mod_init, run_soak_suite,
};
use rw_types::SIM_TICK_HZ;
use tracing_subscriber::EnvFilter;

const CLI_OK_EXIT_CODE: u8 = 0;
const CLI_FAILURE_EXIT_CODE: u8 = 1;
const CLI_USAGE_EXIT_CODE: u8 = 2;

fn main() -> ExitCode {
    rw_headless::paths::install_headless_crash_handler(rw_headless::paths::headless_crashes_dir());
    init_stderr_tracing();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut stdout = io::stdout();
    let mut stderr = io::stderr();
    match dispatch_cli_args(&args, &mut stdout, &mut stderr) {
        CliOutcome::Exit(code) => ExitCode::from(code),
        CliOutcome::StartMcp => {
            tracing::debug!("starting rw-headless stdio MCP server");
            let stdin = io::stdin();
            let mut server = McpServer::new();
            match server.serve_stdio(stdin.lock(), stdout.lock()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    let _ = writeln!(stderr, "rw-headless MCP error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum CliOutcome {
    Exit(u8),
    StartMcp,
}

fn dispatch_cli_args<WOut: Write, WErr: Write>(
    args: &[String],
    stdout: &mut WOut,
    stderr: &mut WErr,
) -> CliOutcome {
    if let Some(first) = args.first().map(String::as_str) {
        match first {
            "--help" | "-h" | "help" => {
                print_usage(stdout);
                return CliOutcome::Exit(CLI_OK_EXIT_CODE);
            }
            "--version" | "-V" => {
                let _ = writeln!(stdout, "rw-headless {}", env!("CARGO_PKG_VERSION"));
                return CliOutcome::Exit(CLI_OK_EXIT_CODE);
            }
            "mcp" | "--mcp" => {
                if let Some(extra) = args.get(1).map(String::as_str) {
                    if matches!(extra, "--help" | "-h" | "help") {
                        print_usage(stdout);
                        return CliOutcome::Exit(CLI_OK_EXIT_CODE);
                    }
                    let _ = writeln!(
                        stderr,
                        "rw-headless mcp ERROR: unexpected argument '{extra}'"
                    );
                    let _ = writeln!(stderr, "Run 'rw-headless --help' for usage.");
                    return CliOutcome::Exit(CLI_USAGE_EXIT_CODE);
                }
            }
            "mod-init" => return CliOutcome::Exit(run_mod_init_cli(&args[1..], stdout, stderr)),
            "mod-check" => return CliOutcome::Exit(run_mod_check_cli(&args[1..], stdout, stderr)),
            "--soak" => return CliOutcome::Exit(run_soak_cli(args, stdout, stderr)),
            _ if has_standalone_soak_flag(args) => {
                return CliOutcome::Exit(run_soak_cli(args, stdout, stderr));
            }
            other => {
                let _ = writeln!(
                    stderr,
                    "rw-headless ERROR: unknown command or flag '{other}'"
                );
                let _ = writeln!(stderr, "Run 'rw-headless --help' for usage.");
                return CliOutcome::Exit(CLI_USAGE_EXIT_CODE);
            }
        }
    }
    CliOutcome::StartMcp
}

fn has_standalone_soak_flag(args: &[String]) -> bool {
    let mut idx = 0_usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--soak" => return true,
            "--ticks" | "--seed" | "--matches" | "--maps-dir" | "--mods-dir" | "--id"
            | "--core-mods-dir" => {
                idx += 2;
                continue;
            }
            _ => {}
        }
        idx += 1;
    }
    false
}

fn print_usage<W: Write>(writer: &mut W) {
    let _ = writeln!(
        writer,
        "rw-headless {} — Rusty Warfare headless MCP server, soak verifier & modder CLI",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(writer);
    let _ = writeln!(writer, "USAGE:");
    let _ = writeln!(
        writer,
        "  rw-headless [mcp | --mcp]                           Run 14-tool + 4-resource stdio MCP server"
    );
    let _ = writeln!(
        writer,
        "  rw-headless --soak [--full] [--ticks N] [--seed S]  Run deterministic 60 Hz multi-biome soak test"
    );
    let _ = writeln!(
        writer,
        "                     [--matches M] [--maps-dir DIR] [--mods-dir DIR]"
    );
    let _ = writeln!(
        writer,
        "  rw-headless mod-init <dir> [--id <mod_id>]          Scaffold a starter mod package"
    );
    let _ = writeln!(
        writer,
        "  rw-headless mod-check <dir> [--core-mods-dir DIR]   Validate mod TOML/Luau packages"
    );
    let _ = writeln!(
        writer,
        "  rw-headless --version | -V                          Print version information"
    );
    let _ = writeln!(
        writer,
        "  rw-headless --help | -h | help                      Print this help message"
    );
}

fn init_stderr_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .with_ansi(false)
        .try_init();
}

fn run_mod_init_cli<WOut: Write, WErr: Write>(
    args: &[String],
    stdout: &mut WOut,
    stderr: &mut WErr,
) -> u8 {
    let mut target_dir: Option<PathBuf> = None;
    let mut mod_id: Option<String> = None;

    let mut idx = 0_usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--help" | "-h" => {
                let _ = writeln!(stdout, "Usage: rw-headless mod-init <dir> [--id <mod_id>]");
                return CLI_OK_EXIT_CODE;
            }
            "--id" => {
                let Some(val) = args.get(idx + 1) else {
                    let _ = writeln!(stderr, "rw-headless mod-init ERROR: missing value for --id");
                    return CLI_USAGE_EXIT_CODE;
                };
                mod_id = Some(val.clone());
                idx += 1;
            }
            other if other.starts_with('-') => {
                let _ = writeln!(stderr, "rw-headless mod-init ERROR: unknown flag '{other}'");
                return CLI_USAGE_EXIT_CODE;
            }
            positional => {
                if target_dir.is_some() {
                    let _ = writeln!(
                        stderr,
                        "rw-headless mod-init ERROR: unexpected extra argument '{positional}'"
                    );
                    return CLI_USAGE_EXIT_CODE;
                }
                target_dir = Some(PathBuf::from(positional));
            }
        }
        idx += 1;
    }

    let Some(dir) = target_dir else {
        let _ = writeln!(stderr, "Usage: rw-headless mod-init <dir> [--id <mod_id>]");
        return CLI_USAGE_EXIT_CODE;
    };

    match run_mod_init(&dir, mod_id.as_deref()) {
        Ok(report) => {
            let _ = writeln!(
                stdout,
                "rw-headless mod-init OK: created mod '{}' in '{}' ({} files)",
                report.mod_id,
                report.dir.display(),
                report.created_files.len()
            );
            for file in &report.created_files {
                let _ = writeln!(stdout, "  + {file}");
            }
            CLI_OK_EXIT_CODE
        }
        Err(err) => {
            let _ = writeln!(stderr, "rw-headless mod-init ERROR: {err}");
            CLI_FAILURE_EXIT_CODE
        }
    }
}

fn run_mod_check_cli<WOut: Write, WErr: Write>(
    args: &[String],
    stdout: &mut WOut,
    stderr: &mut WErr,
) -> u8 {
    let mut target_dir: Option<PathBuf> = None;
    let mut core_mods_dir: Option<PathBuf> = None;

    let mut idx = 0_usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--help" | "-h" => {
                let _ = writeln!(
                    stdout,
                    "Usage: rw-headless mod-check <dir> [--core-mods-dir <dir>]"
                );
                return CLI_OK_EXIT_CODE;
            }
            "--core-mods-dir" | "--mods-dir" => {
                let Some(val) = args.get(idx + 1) else {
                    let _ = writeln!(
                        stderr,
                        "rw-headless mod-check ERROR: missing value for {}",
                        args[idx]
                    );
                    return CLI_USAGE_EXIT_CODE;
                };
                core_mods_dir = Some(PathBuf::from(val));
                idx += 1;
            }
            other if other.starts_with('-') => {
                let _ = writeln!(
                    stderr,
                    "rw-headless mod-check ERROR: unknown flag '{other}'"
                );
                return CLI_USAGE_EXIT_CODE;
            }
            positional => {
                if target_dir.is_some() {
                    let _ = writeln!(
                        stderr,
                        "rw-headless mod-check ERROR: unexpected extra argument '{positional}'"
                    );
                    return CLI_USAGE_EXIT_CODE;
                }
                target_dir = Some(PathBuf::from(positional));
            }
        }
        idx += 1;
    }

    let Some(dir) = target_dir else {
        let _ = writeln!(
            stderr,
            "Usage: rw-headless mod-check <dir> [--core-mods-dir <dir>]"
        );
        return CLI_USAGE_EXIT_CODE;
    };

    let report = run_mod_check(&dir, core_mods_dir.as_deref());
    let status_tag = if report.valid { "PASS" } else { "FAIL" };
    let hash_short = report
        .registry_hash_hex
        .as_deref()
        .map_or("n/a", |h| &h[..h.len().min(16)]);
    let _ = writeln!(
        stdout,
        "rw-headless mod-check {status_tag}: dir='{}' mods={} units={} weapons={} abilities={} modes={} maps={} hash={hash_short}",
        report.target_dir.display(),
        report.loaded_mod_count,
        report.unit_count,
        report.weapon_count,
        report.ability_count,
        report.game_mode_count,
        report.map_count
    );
    for entry in &report.mods {
        let tag = if entry.valid { "OK" } else { "ERR" };
        let ver = if entry.version.is_empty() {
            "?"
        } else {
            entry.version.as_str()
        };
        let _ = writeln!(stdout, "  [{tag}] {} v{ver}", entry.mod_id);
        for d in &entry.diagnostics {
            let _ = writeln!(stdout, "        - {d}");
        }
    }
    if !report.valid {
        for err in &report.errors {
            let _ = writeln!(stderr, "rw-headless mod-check ERROR: {err}");
        }
        return CLI_FAILURE_EXIT_CODE;
    }
    CLI_OK_EXIT_CODE
}

#[expect(
    clippy::too_many_lines,
    reason = "sequential CLI flag parser plus soak execution and pass/fail reporting"
)]
fn run_soak_cli<WOut: Write, WErr: Write>(
    args: &[String],
    stdout: &mut WOut,
    stderr: &mut WErr,
) -> u8 {
    let mut full_mode = false;
    let mut ticks: Option<u64> = None;
    let mut seed: u64 = 0x50A4_0001;
    let mut matches: Option<u32> = None;
    let mut maps_dir: Option<PathBuf> = None;
    let mut mods_dir: Option<PathBuf> = None;

    let mut idx = 0_usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--help" | "-h" => {
                print_usage(stdout);
                return CLI_OK_EXIT_CODE;
            }
            "--soak" => {}
            "--full" => {
                full_mode = true;
            }
            "--ticks" => {
                let Some(val) = args.get(idx + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    let _ = writeln!(stderr, "rw-headless soak ERROR: invalid --ticks value");
                    return CLI_USAGE_EXIT_CODE;
                };
                if val == 0 {
                    let _ = writeln!(stderr, "rw-headless soak ERROR: --ticks must be >= 1");
                    return CLI_USAGE_EXIT_CODE;
                }
                ticks = Some(val);
                idx += 1;
            }
            "--seed" => {
                let Some(val) = args.get(idx + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    let _ = writeln!(stderr, "rw-headless soak ERROR: invalid --seed value");
                    return CLI_USAGE_EXIT_CODE;
                };
                seed = val;
                idx += 1;
            }
            "--matches" => {
                let Some(val) = args.get(idx + 1).and_then(|s| s.parse::<u32>().ok()) else {
                    let _ = writeln!(stderr, "rw-headless soak ERROR: invalid --matches value");
                    return CLI_USAGE_EXIT_CODE;
                };
                if val == 0 {
                    let _ = writeln!(stderr, "rw-headless soak ERROR: --matches must be >= 1");
                    return CLI_USAGE_EXIT_CODE;
                }
                matches = Some(val);
                idx += 1;
            }
            "--maps-dir" => {
                let Some(val) = args.get(idx + 1) else {
                    let _ = writeln!(
                        stderr,
                        "rw-headless soak ERROR: missing value for --maps-dir"
                    );
                    return CLI_USAGE_EXIT_CODE;
                };
                maps_dir = Some(PathBuf::from(val));
                idx += 1;
            }
            "--mods-dir" => {
                let Some(val) = args.get(idx + 1) else {
                    let _ = writeln!(
                        stderr,
                        "rw-headless soak ERROR: missing value for --mods-dir"
                    );
                    return CLI_USAGE_EXIT_CODE;
                };
                mods_dir = Some(PathBuf::from(val));
                idx += 1;
            }
            other => {
                let _ = writeln!(stderr, "rw-headless soak ERROR: unknown flag '{other}'");
                return CLI_USAGE_EXIT_CODE;
            }
        }
        idx += 1;
    }

    let ticks = ticks.unwrap_or(if full_mode {
        FULL_MATCH_TICKS_30_MIN
    } else {
        3_600
    });
    let matches = matches.unwrap_or(if full_mode { FULL_SOAK_MATCH_COUNT } else { 1 });

    let report = match run_soak_suite(&SoakConfig {
        matches,
        ticks,
        base_seed: seed,
        verify_rwr: true,
        maps_dir,
        mods_dir,
    }) {
        Ok(r) => r,
        Err(err) => {
            let _ = writeln!(stderr, "rw-headless soak ERROR: {err}");
            return CLI_FAILURE_EXIT_CODE;
        }
    };

    let enforce_p99 = full_mode || !cfg!(debug_assertions);
    let failures = report.budget_failures(enforce_p99);
    if !failures.is_empty() {
        let _ = writeln!(
            stderr,
            "rw-headless soak FAILED: deterministic_match={} rwr_verified={} rss_within_budget={} (rss={:?} MB) p99_within_budget={} (p99={:.3} ms) [{}]",
            report.deterministic_match,
            report.rwr_verified,
            report.rss_within_budget,
            report.rss_mb,
            report.p99_within_budget,
            report.p99_tick_ms,
            failures.join("; ")
        );
        return CLI_FAILURE_EXIT_CODE;
    }

    let rss_str = report
        .rss_mb
        .map_or_else(|| String::from("n/a"), |mb| format!("{mb:.2} MB"));
    let _ = writeln!(
        stdout,
        "rw-headless soak PASS: {matches} match(es) x {ticks} ticks @ {SIM_TICK_HZ} Hz (seed={seed}, mods={}, biomes={:?}, p99={:.3} ms, avg={:.3} ms, max={:.3} ms, rss={rss_str}, dual-world + .rwr BLAKE3 verified)",
        report.mod_count,
        report.biomes_covered,
        report.p99_tick_ms,
        report.avg_tick_ms,
        report.max_tick_ms
    );
    for m in &report.matches {
        let _ = writeln!(
            stdout,
            "  [match #{:02}] map={} ({:?}) ticks={} p99={:.3}ms hash={} rwr={}",
            m.match_index + 1,
            m.map_id,
            m.biome,
            m.ticks,
            m.p99_tick_ms,
            &m.final_checksum_hex[..16],
            m.rwr_verified
        );
    }
    CLI_OK_EXIT_CODE
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_owned()).collect()
    }

    fn run_cli(args: &[&str]) -> (CliOutcome, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let outcome = dispatch_cli_args(&s(args), &mut out, &mut err);
        (
            outcome,
            String::from_utf8(out).unwrap_or_default(),
            String::from_utf8(err).unwrap_or_default(),
        )
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let p = std::env::temp_dir().join(format!(
            "rw_headless_main_cli_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn cli_help_version_mcp_and_unknown_top_level_flags() {
        assert_eq!(run_cli(&[]).0, CliOutcome::StartMcp);
        assert_eq!(run_cli(&["mcp"]).0, CliOutcome::StartMcp);
        assert_eq!(run_cli(&["--mcp"]).0, CliOutcome::StartMcp);

        for flag in ["--help", "-h", "help"] {
            let (outcome, out, err) = run_cli(&[flag]);
            assert_eq!(outcome, CliOutcome::Exit(CLI_OK_EXIT_CODE));
            assert!(out.contains("USAGE:"), "flag={flag} out={out}");
            assert_eq!(err, "");
        }

        for flag in ["--version", "-V"] {
            let (outcome, out, _) = run_cli(&[flag]);
            assert_eq!(outcome, CliOutcome::Exit(CLI_OK_EXIT_CODE));
            assert!(out.contains("rw-headless "));
        }

        let (mcp_help, out, _) = run_cli(&["mcp", "--help"]);
        assert_eq!(mcp_help, CliOutcome::Exit(CLI_OK_EXIT_CODE));
        assert!(out.contains("USAGE:"));

        let (mcp_extra, _, err) = run_cli(&["mcp", "extra_arg"]);
        assert_eq!(mcp_extra, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("unexpected argument 'extra_arg'"));

        let (unknown, _, err) = run_cli(&["--bogus-flag"]);
        assert_eq!(unknown, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("unknown command or flag '--bogus-flag'"));
    }

    #[test]
    fn cli_mod_init_and_mod_check_parse_flags_errors_and_happy_path() {
        let (help_init, out, _) = run_cli(&["mod-init", "--help"]);
        assert_eq!(help_init, CliOutcome::Exit(CLI_OK_EXIT_CODE));
        assert!(out.contains("Usage: rw-headless mod-init"));

        let (missing_dir, _, err) = run_cli(&["mod-init"]);
        assert_eq!(missing_dir, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("Usage: rw-headless mod-init"));

        let (missing_id, _, err) = run_cli(&["mod-init", "/tmp/x", "--id"]);
        assert_eq!(missing_id, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("missing value for --id"));

        let (unknown_flag, _, err) = run_cli(&["mod-init", "--nope"]);
        assert_eq!(unknown_flag, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("unknown flag '--nope'"));

        let (extra_arg, _, err) = run_cli(&["mod-init", "dir_a", "dir_b"]);
        assert_eq!(extra_arg, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("unexpected extra argument 'dir_b'"));

        let (help_chk, out, _) = run_cli(&["mod-check", "--help"]);
        assert_eq!(help_chk, CliOutcome::Exit(CLI_OK_EXIT_CODE));
        assert!(out.contains("Usage: rw-headless mod-check"));

        let (chk_no_dir, _, err) = run_cli(&["mod-check"]);
        assert_eq!(chk_no_dir, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("Usage: rw-headless mod-check"));

        let (chk_missing_val, _, err) = run_cli(&["mod-check", "d", "--core-mods-dir"]);
        assert_eq!(chk_missing_val, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("missing value for --core-mods-dir"));

        let (chk_unknown, _, err) = run_cli(&["mod-check", "--bogus"]);
        assert_eq!(chk_unknown, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("unknown flag '--bogus'"));

        let (chk_extra, _, err) = run_cli(&["mod-check", "a", "b"]);
        assert_eq!(chk_extra, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("unexpected extra argument 'b'"));

        // Happy path: scaffold a temp mod, verify overwrite refusal, then run mod-check PASS.
        let dir = temp_dir("roundtrip");
        let dir_str = dir.display().to_string();
        let (ok_init, out, err) = run_cli(&["mod-init", &dir_str, "--id", "w17_cli_mod"]);
        assert_eq!(
            ok_init,
            CliOutcome::Exit(CLI_OK_EXIT_CODE),
            "out={out} err={err}"
        );
        assert!(out.contains("mod-init OK: created mod 'w17_cli_mod'"));

        let (dup_init, _, err) = run_cli(&["mod-init", &dir_str]);
        assert_eq!(dup_init, CliOutcome::Exit(CLI_FAILURE_EXIT_CODE));
        assert!(err.contains("already contains a mod.toml"));

        let (ok_chk, out, err) = run_cli(&["mod-check", &dir_str]);
        assert_eq!(
            ok_chk,
            CliOutcome::Exit(CLI_OK_EXIT_CODE),
            "out={out} err={err}"
        );
        assert!(out.contains("mod-check PASS"));

        let missing = dir.join("does_not_exist");
        let missing_str = missing.display().to_string();
        let (fail_chk, _, err) = run_cli(&["mod-check", &missing_str]);
        assert_eq!(fail_chk, CliOutcome::Exit(CLI_FAILURE_EXIT_CODE));
        assert!(err.contains("mod-check ERROR"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_soak_validates_error_flags_help_and_bad_asset_dirs() {
        let (help, out, _) = run_cli(&["--soak", "--help"]);
        assert_eq!(help, CliOutcome::Exit(CLI_OK_EXIT_CODE));
        assert!(out.contains("USAGE:"));

        let (ticks_zero, _, err) = run_cli(&["--soak", "--ticks", "0"]);
        assert_eq!(ticks_zero, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("--ticks must be >= 1"));

        let (ticks_bad, _, err) = run_cli(&["--ticks", "not_a_num", "--soak"]);
        assert_eq!(ticks_bad, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("invalid --ticks value"));

        let (matches_zero, _, err) = run_cli(&["--soak", "--matches", "0"]);
        assert_eq!(matches_zero, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("--matches must be >= 1"));

        let (matches_bad, _, err) = run_cli(&["--soak", "--matches", "xyz"]);
        assert_eq!(matches_bad, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("invalid --matches value"));

        let (seed_bad, _, err) = run_cli(&["--soak", "--seed", "not_u64"]);
        assert_eq!(seed_bad, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("invalid --seed value"));

        let (maps_missing, _, err) = run_cli(&["--soak", "--maps-dir"]);
        assert_eq!(maps_missing, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("missing value for --maps-dir"));

        let (mods_missing, _, err) = run_cli(&["--soak", "--mods-dir"]);
        assert_eq!(mods_missing, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("missing value for --mods-dir"));

        let (soak_as_val, _, err) = run_cli(&["--maps-dir", "--soak"]);
        assert_eq!(soak_as_val, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("unknown command or flag '--maps-dir'"));

        let (unknown_flag, _, err) = run_cli(&["--soak", "--bogus"]);
        assert_eq!(unknown_flag, CliOutcome::Exit(CLI_USAGE_EXIT_CODE));
        assert!(err.contains("unknown flag '--bogus'"));

        let bad_dir = temp_dir("bad_soak_dir");
        let bad_str = bad_dir.display().to_string();
        let (bad_maps, _, err) = run_cli(&["--soak", "--ticks", "2", "--maps-dir", &bad_str]);
        assert_eq!(bad_maps, CliOutcome::Exit(CLI_FAILURE_EXIT_CODE));
        assert!(err.contains("soak maps directory"));

        let (bad_mods, _, err) = run_cli(&["--soak", "--ticks", "2", "--mods-dir", &bad_str]);
        assert_eq!(bad_mods, CliOutcome::Exit(CLI_FAILURE_EXIT_CODE));
        assert!(err.contains("soak mods directory"));
    }
}
