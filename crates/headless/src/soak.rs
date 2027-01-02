//! Deterministic headless soak runner measuring tick latency (`p99_tick_ms`), process RSS,
//! dual-world bit-identical determinism, and `.rwr` replay round-trip BLAKE3 integrity across
//! real `.tmx` cyberpunk multi-biome maps and real `mods/core` TOML + Luau hooks.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use rw_ai::{AiCommander, AiDifficulty};
use rw_modding::{
    DEFAULT_GAME_MODE_ID, GameModeProto, LoadedModPack, LuauRuntime, LuauRuntimeConfig, ModLoader,
    seed_game_mode_state,
};
use rw_net::hex32;
use rw_net::replay::{
    ReplayCommand, ReplayFile, ReplayRecorder, verify_replay_with_assets_mode_and_hooks,
};
use rw_sim::pathing::is_passable;
use rw_sim::tmx::{LoadedMap, load_tmx_map};
use rw_sim::{MapData, SimWorld, default_cyberpunk_registry, unit_ids};
use rw_types::{
    AbilityId, BakedRegistry, BiomeKind, Fixed, MatchConfig, MoveDomain, OrderId, PERF_BUDGETS,
    PerfBudgets, PlayerCommand, PlayerControl, PlayerId, PlayerSlot, RoutePolicy, SIM_TICK_HZ,
    StampedCommand, TeamId, Tick, TilePos, UnitTypeId, Vec2Fx,
};
use serde::{Deserialize, Serialize};

use crate::mcp_commands::sim_command_to_replay_command;
use crate::mod_bridge::LuauModSink;
use crate::paths;

/// Preferred 10-match multi-biome rotation covering ALL 6 cyberpunk biomes (`NeonRidge`,
/// `DarkArchipelago`, `AcidWetlands`, `AshDesert`, `SlagCaldera`, `ToxicHighlands`) within
/// the first 6 matches.
const MULTI_BIOME_MAP_ROTATION: [&str; 10] = [
    "dual_ridge",       // NeonRidge (2p)
    "central_atoll",    // DarkArchipelago (2p)
    "sunken_marsh",     // AcidWetlands (10p)
    "central_lake",     // AshDesert (2p)
    "volcanic_caldera", // SlagCaldera (4p)
    "ice_island",       // ToxicHighlands (2p)
    "sandstorm_basin",  // AshDesert (4p)
    "dune_arena",       // DarkArchipelago (2p)
    "two_cold_sides",   // ToxicHighlands (2p)
    "magma_rift",       // NeonRidge (10p)
];

/// Full 30-minute match duration in `60 Hz` ticks (`30 * 60 * 60 = 108,000`).
pub const FULL_MATCH_TICKS_30_MIN: u64 = 108_000;

/// Full multi-biome soak match count (`10` matches × `30` minutes = `5` simulated hours).
pub const FULL_SOAK_MATCH_COUNT: u32 = 10;

/// Configuration for [`run_soak_suite`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SoakConfig {
    /// Number of independent seeded matches to run (`>= 1`).
    pub matches: u32,
    /// Number of `60 Hz` ticks per match (`>= 1`).
    pub ticks: u64,
    /// Starting deterministic seed (incremented per match).
    pub base_seed: u64,
    /// Whether to record, serialize, decode, and verify a `.rwr` replay for each match.
    pub verify_rwr: bool,
    /// Optional directory containing `.tmx` maps (auto-discovers `RW_MAPS_DIR` / `./maps` / `<exe_dir>/maps` / FHS when `None`).
    #[serde(default)]
    pub maps_dir: Option<PathBuf>,
    /// Optional directory containing mod packages (auto-discovers `RW_MODS_DIR` / `./mods` / `<exe_dir>/mods` / FHS when `None`).
    #[serde(default)]
    pub mods_dir: Option<PathBuf>,
}

impl Default for SoakConfig {
    fn default() -> Self {
        Self {
            matches: 1,
            ticks: 3_600,
            base_seed: 0x50A4_0001,
            verify_rwr: true,
            maps_dir: None,
            mods_dir: None,
        }
    }
}

impl SoakConfig {
    /// Returns the full release-gate soak configuration (`10` × `30`-minute = `108,000`-tick
    /// multi-biome matches with real `.tmx` maps, `mods/core`, Luau hooks, and `.rwr` verification).
    #[must_use]
    pub fn full_ten_by_thirty_min(base_seed: u64) -> Self {
        Self {
            matches: FULL_SOAK_MATCH_COUNT,
            ticks: FULL_MATCH_TICKS_30_MIN,
            base_seed,
            verify_rwr: true,
            maps_dir: None,
            mods_dir: None,
        }
    }
}

/// Per-match determinism and latency report from a headless soak run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoakMatchResult {
    /// Zero-based match index.
    pub match_index: u32,
    /// Map identifier simulated.
    pub map_id: String,
    /// Cyberpunk biome simulated.
    pub biome: BiomeKind,
    /// Number of loaded mods executed via `LuauModSink` (`0` if builtin fallback).
    pub mod_count: usize,
    /// Deterministic RNG seed used.
    pub seed: u64,
    /// Number of `60 Hz` ticks executed.
    pub ticks: u64,
    /// `true` if dual-world `SimChecksums` matched bit-identically at every checkpoint and end.
    pub deterministic_match: bool,
    /// `true` if `.rwr` replay round-trip verification was requested and passed with identical final checksum.
    pub rwr_verified: bool,
    /// Total Luau hook errors recorded across `world_a`, `world_b`, and replay verification sinks.
    #[serde(default)]
    pub hook_errors: u64,
    /// Live process resident set size (`VmRSS`) sampled immediately before dropping match worlds.
    #[serde(default)]
    pub rss_mb_after: Option<f64>,
    /// Per-match change in `VmRSS` (in MB) from match start to pre-drop end.
    #[serde(default)]
    pub rss_delta_mb: Option<f64>,
    /// Final overall BLAKE3 checksum hex.
    pub final_checksum_hex: String,
    /// Canonical BLAKE3 hash hex of the serialized `.rwr` replay bytes (if verified).
    pub rwr_hash_hex: Option<String>,
    /// Mean tick duration in milliseconds.
    pub avg_tick_ms: f64,
    /// 99th-percentile single-tick duration in milliseconds.
    pub p99_tick_ms: f64,
    /// Peak single-tick duration in milliseconds.
    pub max_tick_ms: f64,
    /// Peak live unit count observed during this match.
    #[serde(default)]
    pub peak_unit_count: usize,
    /// First tick where `SimWorld::is_match_over()` became `true` (if reached before `ticks`).
    #[serde(default)]
    pub match_over_tick: Option<u64>,
    /// Total wall-clock elapsed time for this match in milliseconds.
    pub total_elapsed_ms: f64,
}

const fn default_true() -> bool {
    true
}

/// Aggregated report across all matches in a headless soak suite.
#[expect(
    clippy::struct_excessive_bools,
    reason = "soak report surfaces independent determinism, replay, RSS, and latency budget flags"
)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoakSuiteReport {
    /// Number of matches executed.
    pub matches_run: u32,
    /// Ticks simulated per match.
    pub ticks_per_match: u64,
    /// Canonical simulation tick rate (`60`).
    pub tick_hz: u32,
    /// Distinct cyberpunk biomes exercised across this soak run.
    pub biomes_covered: Vec<String>,
    /// Number of mods loaded (e.g. `1` for `mods/core`).
    pub mod_count: usize,
    /// `true` if every match produced bit-identical dual-world checksums.
    pub deterministic_match: bool,
    /// Whether `.rwr` replay verification was enabled for this run.
    #[serde(default = "default_true")]
    pub verify_rwr_enabled: bool,
    /// `true` if `.rwr` replay verification was enabled and passed for every match.
    pub rwr_verified: bool,
    /// Total Luau hook errors across all matches and replay verifications (must be `0`).
    #[serde(default)]
    pub hook_errors: u64,
    /// Overall `p99` tick duration in milliseconds across all recorded ticks.
    pub p99_tick_ms: f64,
    /// Overall mean tick duration in milliseconds.
    pub avg_tick_ms: f64,
    /// Peak tick duration in milliseconds.
    pub max_tick_ms: f64,
    /// Peak process resident set size (`VmHWM` / in-loop `VmRSS`) in megabytes, if readable.
    pub rss_mb: Option<f64>,
    /// Linux `VmHWM` high-water mark in megabytes sampled during the soak loop, if readable.
    #[serde(default)]
    pub peak_rss_mb: Option<f64>,
    /// `true` if measured RSS is within `PERF_BUDGETS.max_game_ram_mb` (or unavailable).
    pub rss_within_budget: bool,
    /// `true` if `p99_tick_ms <= PERF_BUDGETS.p99_sim_tick_ms`.
    pub p99_within_budget: bool,
    /// Canonical desktop performance budgets.
    pub budgets: PerfBudgets,
    /// Per-match breakdown.
    pub matches: Vec<SoakMatchResult>,
}

impl SoakSuiteReport {
    /// Returns a list of human-readable failure descriptions for any failed determinism, `.rwr`,
    /// Luau hook error, RSS, or (when `enforce_p99` is `true`) `p99_tick_ms` performance budgets.
    #[must_use]
    pub fn budget_failures(&self, enforce_p99: bool) -> Vec<String> {
        let mut failures = Vec::new();
        if !self.deterministic_match {
            failures.push(String::from(
                "dual-world deterministic_match failed (checksum divergence)",
            ));
        }
        if self.verify_rwr_enabled && !self.rwr_verified {
            failures.push(String::from("rwr_verified failed (replay mismatch)"));
        }
        let total_hook_errors = self
            .hook_errors
            .max(self.matches.iter().map(|m| m.hook_errors).sum());
        if total_hook_errors > 0 {
            failures.push(format!(
                "Luau hook_errors failed ({total_hook_errors} runtime hook error(s) observed during soak)"
            ));
        }
        if !self.rss_within_budget {
            failures.push(format!(
                "rss_within_budget failed (rss={:?} MB, peak={:?} MB > budget={} MB)",
                self.rss_mb, self.peak_rss_mb, self.budgets.max_game_ram_mb
            ));
        }
        if enforce_p99 && !self.p99_within_budget {
            failures.push(format!(
                "p99_within_budget failed (p99={:.3} ms > budget={:.3} ms)",
                self.p99_tick_ms,
                f64::from(self.budgets.p99_sim_tick_ms)
            ));
        }
        failures
    }
}

/// Bounded fixed-memory microsecond histogram for exact global `p99` across >1M ticks
/// without keeping multi-megabyte raw sample vectors alive across matches.
struct LatencyHistogram {
    /// `0..=20_000` us (`0..=20 ms`) at 1 us resolution, plus overflow bucket at index `20_000`.
    buckets: Vec<u64>,
    count: u64,
    sum_us: u128,
    max_us: u64,
}

impl LatencyHistogram {
    const MAX_TRACKED_US: usize = 20_000;

    fn new() -> Self {
        Self {
            buckets: vec![0_u64; Self::MAX_TRACKED_US + 1],
            count: 0,
            sum_us: 0,
            max_us: 0,
        }
    }

    fn record(&mut self, us: u64) {
        let idx = usize::try_from(us)
            .unwrap_or(Self::MAX_TRACKED_US)
            .min(Self::MAX_TRACKED_US);
        if let Some(slot) = self.buckets.get_mut(idx) {
            *slot = slot.saturating_add(1);
        }
        self.count = self.count.saturating_add(1);
        self.sum_us = self.sum_us.saturating_add(u128::from(us));
        if us > self.max_us {
            self.max_us = us;
        }
    }

    fn stats_ms(&self) -> (f64, f64, f64) {
        if self.count == 0 {
            return (0.0, 0.0, 0.0);
        }
        let target_rank = (self.count.saturating_mul(99) / 100).max(1);
        let mut seen = 0_u64;
        let mut percentile_99_us = self.max_us;
        for (us, &freq) in self.buckets.iter().enumerate() {
            seen = seen.saturating_add(freq);
            if seen >= target_rank {
                percentile_99_us = if us == Self::MAX_TRACKED_US {
                    self.max_us
                } else {
                    u64::try_from(us).unwrap_or(self.max_us)
                };
                break;
            }
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "microsecond sums and counts fit cleanly in f64 precision"
        )]
        let avg_ms = (self.sum_us as f64) / (self.count as f64) / 1_000.0;
        #[expect(
            clippy::cast_precision_loss,
            reason = "microsecond p99 value fits cleanly in f64 precision"
        )]
        let p99_ms = (percentile_99_us as f64) / 1_000.0;
        #[expect(
            clippy::cast_precision_loss,
            reason = "microsecond peak value fits cleanly in f64 precision"
        )]
        let max_ms = (self.max_us as f64) / 1_000.0;

        (
            (avg_ms * 1_000.0).round() / 1_000.0,
            (p99_ms * 1_000.0).round() / 1_000.0,
            (max_ms * 1_000.0).round() / 1_000.0,
        )
    }
}

fn read_proc_status_mb(field_prefix: &str) -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(field_prefix) {
            let kb_str = rest.split_whitespace().next()?;
            let kb: u64 = kb_str.parse().ok()?;
            #[expect(
                clippy::cast_precision_loss,
                reason = "VmRSS/VmHWM KiB easily fits within exact f64 mantissa precision"
            )]
            let mb = (kb as f64) / 1024.0;
            return Some((mb * 100.0).round() / 100.0);
        }
    }
    None
}

/// Reads the current Linux process `VmRSS` in megabytes from `/proc/self/status`.
#[must_use]
pub fn read_process_rss_mb() -> Option<f64> {
    read_proc_status_mb("VmRSS:")
}

/// Reads the Linux process peak resident set size (`VmHWM`) in megabytes from `/proc/self/status`.
#[must_use]
pub fn read_process_hwm_mb() -> Option<f64> {
    read_proc_status_mb("VmHWM:")
}

/// Executes a full deterministic headless soak suite:
/// - Auto-loads real `.tmx` maps across all 6 cyberpunk biomes and real `mods/core` + Luau hooks
///   when available (falling back cleanly to built-in assets if omitted).
/// - Runs `config.matches` dual-world (`world_a` vs `world_b`) matches with continuous economy,
///   production, movement, combat, and ability orders for `config.ticks` ticks each.
/// - Records and verifies `.rwr` replay round-trips (including `LuauModSink` `mod_state` hashes)
///   when `config.verify_rwr` is enabled.
/// - Computes global `p99_tick_ms`, `avg_tick_ms`, `max_tick_ms`, and process `VmRSS`.
///
/// # Errors
/// Returns a descriptive error string if map/mod loading, simulation, or replay encoding fails.
pub fn run_soak_suite(config: &SoakConfig) -> Result<SoakSuiteReport, String> {
    let match_count = config.matches.max(1);
    let ticks = config.ticks.max(1);

    let discovered_maps = discover_soak_map_paths(config.maps_dir.as_deref())?;
    let mut loaded_map_cache: BTreeMap<PathBuf, LoadedMap> = BTreeMap::new();
    let loaded_mod_pack = discover_soak_mod_pack(config.mods_dir.as_deref())?;
    let mod_count = loaded_mod_pack
        .as_ref()
        .map_or(0, |pack| pack.manifests.len());
    let registry = loaded_mod_pack.as_ref().map_or_else(
        || Arc::new(default_cyberpunk_registry()),
        |pack| Arc::new(pack.registry.clone()),
    );

    let mut global_hist = LatencyHistogram::new();
    let mut results = Vec::with_capacity(usize::try_from(match_count).unwrap_or(1));
    let mut biomes_seen = BTreeSet::new();
    let mut all_deterministic = true;
    let mut all_rwr_verified = config.verify_rwr;
    let mut total_hook_errors: u64 = 0;
    let mut peak_rss_mb = read_process_hwm_mb().or_else(read_process_rss_mb);

    for idx in 0..match_count {
        let seed = config.base_seed.wrapping_add(u64::from(idx));
        let (map_id, map_data) =
            select_and_load_map_for_match(idx, &discovered_maps, &mut loaded_map_cache)?;
        biomes_seen.insert(format!("{:?}", map_data.biome));

        let res = run_single_soak_match(
            idx,
            &map_id,
            &map_data,
            &registry,
            loaded_mod_pack.as_ref(),
            seed,
            ticks,
            config.verify_rwr,
            &mut global_hist,
        )?;
        all_deterministic &= res.deterministic_match;
        if config.verify_rwr {
            all_rwr_verified &= res.rwr_verified;
        }
        total_hook_errors = total_hook_errors.saturating_add(res.hook_errors);
        for sample in [res.rss_mb_after, read_process_hwm_mb()]
            .into_iter()
            .flatten()
        {
            peak_rss_mb = Some(peak_rss_mb.map_or(sample, |cur| cur.max(sample)));
        }
        results.push(res);
    }

    let (avg_tick_ms, p99_tick_ms, max_tick_ms) = global_hist.stats_ms();
    let rss_mb = peak_rss_mb.or_else(read_process_rss_mb);
    let rss_within_budget = rss_mb.is_none_or(|mb| mb <= f64::from(PERF_BUDGETS.max_game_ram_mb));
    let p99_within_budget = p99_tick_ms <= f64::from(PERF_BUDGETS.p99_sim_tick_ms);

    Ok(SoakSuiteReport {
        matches_run: match_count,
        ticks_per_match: ticks,
        tick_hz: SIM_TICK_HZ,
        biomes_covered: biomes_seen.into_iter().collect(),
        mod_count,
        deterministic_match: all_deterministic,
        verify_rwr_enabled: config.verify_rwr,
        rwr_verified: all_rwr_verified,
        hook_errors: total_hook_errors,
        p99_tick_ms,
        avg_tick_ms,
        max_tick_ms,
        rss_mb,
        peak_rss_mb,
        rss_within_budget,
        p99_within_budget,
        budgets: PERF_BUDGETS,
        matches: results,
    })
}

/// Lazily discovers top-level skirmish `.tmx` paths (excluding scenario subdirectories and
/// symlinks) so soak only parses the selected match maps instead of loading all 70+ TMX files.
fn discover_soak_map_paths(explicit_dir: Option<&Path>) -> Result<Vec<(String, PathBuf)>, String> {
    let Some(dir) = explicit_dir
        .map(Path::to_owned)
        .or_else(paths::env_maps_dir)
        .or_else(|| paths::discover_maps_dir(None))
    else {
        return Ok(Vec::new());
    };
    if !dir.is_dir() {
        return Err(format!(
            "soak maps directory '{}' does not exist or is not a directory",
            dir.display()
        ));
    }
    let mut entries = Vec::new();
    let read_dir = fs::read_dir(&dir).map_err(|err| {
        format!(
            "failed reading soak maps directory '{}': {err}",
            dir.display()
        )
    })?;
    for item in read_dir {
        let entry = item.map_err(|err| {
            format!(
                "failed reading entry in soak maps directory '{}': {err}",
                dir.display()
            )
        })?;
        let path = entry.path();
        if !path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("tmx"))
        {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        let stem = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        entries.push((stem, path));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if entries.is_empty() {
        return Err(format!(
            "soak maps directory '{}' has no TMX maps",
            dir.display()
        ));
    }
    Ok(entries)
}

fn discover_soak_mod_pack(explicit_dir: Option<&Path>) -> Result<Option<LoadedModPack>, String> {
    match paths::discover_mods_dir(explicit_dir) {
        Some(d) => {
            if explicit_dir.is_some() && !d.is_dir() {
                return Err(format!(
                    "soak mods directory '{}' does not exist or is not a directory",
                    d.display()
                ));
            }
            let pack = ModLoader::new()
                .load_directory(&d)
                .map_err(|err| format!("failed loading soak mods from '{}': {err}", d.display()))?;
            Ok(Some(pack))
        }
        None => Ok(None),
    }
}

fn select_and_load_map_for_match(
    match_index: u32,
    discovered_maps: &[(String, PathBuf)],
    cache: &mut BTreeMap<PathBuf, LoadedMap>,
) -> Result<(String, MapData), String> {
    if !discovered_maps.is_empty() {
        let preferred_slug = MULTI_BIOME_MAP_ROTATION
            [usize::try_from(match_index).unwrap_or(0) % MULTI_BIOME_MAP_ROTATION.len()];
        let selected_path = discovered_maps
            .iter()
            .find(|(stem, _)| stem.eq_ignore_ascii_case(preferred_slug))
            .or_else(|| {
                let fallback_idx =
                    usize::try_from(match_index).unwrap_or(0) % discovered_maps.len();
                discovered_maps.get(fallback_idx)
            })
            .map(|(_, path)| path.clone());
        if let Some(path) = selected_path {
            if !cache.contains_key(&path) {
                let loaded = load_tmx_map(&path).map_err(|err| {
                    format!("failed loading soak map '{}': {err}", path.display())
                })?;
                cache.insert(path.clone(), loaded);
            }
            if let Some(lm) = cache.get(&path) {
                return Ok((lm.metadata.id.clone(), lm.map.clone()));
            }
        }
    }

    let biomes = [
        BiomeKind::NeonRidge,
        BiomeKind::DarkArchipelago,
        BiomeKind::AcidWetlands,
        BiomeKind::AshDesert,
        BiomeKind::SlagCaldera,
        BiomeKind::ToxicHighlands,
    ];
    let biome = biomes[usize::try_from(match_index).unwrap_or(0) % biomes.len()];
    let map_id = format!("soak_{biome:?}_{match_index}").to_lowercase();
    let mut map = MapData::flat_industrial(64, 64)
        .with_name(map_id.clone())
        .with_biome(biome);
    map.spawns = vec![TilePos::new(10, 10), TilePos::new(54, 54)];
    Ok((map_id, map))
}

fn build_luau_sink(pack: &LoadedModPack, seed: u64) -> Result<LuauModSink, String> {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed,
        ..LuauRuntimeConfig::default()
    })
    .map_err(|err| format!("LuauRuntime init failed: {err}"))?;
    rt.load_mod_pack(pack)
        .map_err(|err| format!("LuauRuntime load_mod_pack failed: {err}"))?;
    let _ = seed_game_mode_state(&mut rt, DEFAULT_GAME_MODE_ID)
        .map_err(|err| format!("LuauRuntime seed_game_mode_state failed: {err}"))?;
    Ok(LuauModSink::from_pack(rt, pack))
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "self-contained dual-world + Luau + .rwr replay verification loop per soak match"
)]
fn run_single_soak_match(
    match_index: u32,
    map_id: &str,
    map: &MapData,
    registry: &Arc<BakedRegistry>,
    mod_pack: Option<&LoadedModPack>,
    seed: u64,
    ticks: u64,
    verify_rwr: bool,
    global_hist: &mut LatencyHistogram,
) -> Result<SoakMatchResult, String> {
    let team_count: u8 = 2;
    let players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Soak-Alpha"),
            control: PlayerControl::Ai,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("Soak-Omega"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
    ];
    let mut cfg = MatchConfig::default_skirmish(seed, map_id);
    cfg.biome = map.biome;
    cfg.tick_hz = SIM_TICK_HZ;
    cfg.players = players;
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.nukes_enabled = true;
    cfg.starting_credits = 8_000;
    cfg.income_multiplier_pct = 100;
    cfg.p2p_mode = None;
    let matched_mode =
        mod_pack.and_then(|pack| GameModeProto::find(&pack.game_modes, DEFAULT_GAME_MODE_ID));
    if let Some(gm) = matched_mode {
        let mut rules = gm.rules();
        rules.tech_level_cap = gm.tech_level_cap.clamp(1, 4);
        cfg.mode_rules = Some(rules);
    }

    let rss_before = read_process_rss_mb();
    let mut world_a = SimWorld::with_world(
        map.clone(),
        Arc::clone(registry),
        seed,
        team_count,
        cfg.clone(),
    );
    let mut world_b = SimWorld::with_world(
        map.clone(),
        Arc::clone(registry),
        seed,
        team_count,
        cfg.clone(),
    );
    if let Some(gm) = matched_mode {
        world_a.configure_survival_rosters(gm.survival_normal_roster(), gm.survival_boss_roster());
        world_b.configure_survival_rosters(gm.survival_normal_roster(), gm.survival_boss_roster());
    }
    let mut sink_a = match mod_pack {
        Some(pack) => Some(build_luau_sink(pack, seed)?),
        None => None,
    };
    let mut sink_b = match mod_pack {
        Some(pack) => Some(build_luau_sink(pack, seed)?),
        None => None,
    };

    let map_hash = map.content_hash();
    let reg_hash = registry.content_hash;
    let mod_hashes: Vec<(String, [u8; 32])> = registry
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();
    let checkpoint_interval: u64 = if ticks >= 18_000 { 600 } else { 60 };
    let mut recorder =
        ReplayRecorder::new(cfg, map_hash, reg_hash, mod_hashes, checkpoint_interval);

    let mut ai_commanders = [
        (
            PlayerId(0),
            AiCommander::new(TeamId(0), PlayerId(0))
                .with_difficulty(AiDifficulty::Medium)
                .with_nukes_enabled(true),
        ),
        (
            PlayerId(1),
            AiCommander::new(TeamId(1), PlayerId(1))
                .with_difficulty(AiDifficulty::Medium)
                .with_nukes_enabled(true),
        ),
    ];
    let resource_nodes = map.resource_nodes.clone();

    let mut deterministic_match = true;
    let mut match_hist = LatencyHistogram::new();
    let mut next_seq: u32 = 1;
    let mut peak_unit_count: usize = 0;
    let mut match_over_tick: Option<u64> = None;
    let match_start = Instant::now();

    for t in 0..ticks {
        let tick = Tick(t);
        let mut replay_cmds =
            soak_commands_for_tick(tick, &world_a, sink_a.is_some(), &mut next_seq);

        if t > 0
            && !world_a.is_match_over()
            && ai_commanders.iter().any(|(_, cmdr)| cmdr.is_due_at(tick))
        {
            let snap = world_a.snapshot();
            for (player_id, commander) in &mut ai_commanders {
                if !commander.is_due_at(tick) {
                    continue;
                }
                for cmd in commander.tick_with_world(&snap, &world_a, &resource_nodes, false) {
                    if let Some(rc) =
                        sim_command_to_replay_command(cmd, tick, *player_id, &mut next_seq)
                    {
                        replay_cmds.push(rc);
                    }
                }
            }
        }

        let sim_cmds: Vec<_> = replay_cmds
            .iter()
            .map(ReplayCommand::to_sim_command)
            .collect();

        let step_start = Instant::now();
        let _ev_a = world_a.step_with_hooks(
            &sim_cmds,
            sink_a.as_mut().map(|s| s as &mut dyn rw_sim::ModEventSink),
        );
        let elapsed_us = u64::try_from(step_start.elapsed().as_micros()).unwrap_or(u64::MAX);
        match_hist.record(elapsed_us);
        global_hist.record(elapsed_us);

        let _ev_b = world_b.step_with_hooks(
            &sim_cmds,
            sink_b.as_mut().map(|s| s as &mut dyn rw_sim::ModEventSink),
        );

        peak_unit_count = peak_unit_count.max(world_a.units().len());
        if match_over_tick.is_none() && world_a.is_match_over() {
            match_over_tick = Some(world_a.tick().0);
        }

        let post_tick = world_a.tick();
        let checkpoint = if post_tick.0.is_multiple_of(checkpoint_interval) || t + 1 == ticks {
            let cs_a = world_a.checksums();
            let cs_b = world_b.checksums();
            if cs_a != cs_b {
                deterministic_match = false;
            }
            Some(cs_a)
        } else {
            None
        };
        recorder.record_tick(tick, &replay_cmds, checkpoint);
    }

    let final_a = world_a.checksums();
    let final_b = world_b.checksums();
    if final_a != final_b {
        deterministic_match = false;
    }

    let mut hook_errors = sink_a
        .as_ref()
        .map_or(0, LuauModSink::hook_error_count)
        .saturating_add(sink_b.as_ref().map_or(0, LuauModSink::hook_error_count));

    let (rwr_verified, rwr_hash_hex) = if verify_rwr {
        let replay = recorder.finish(final_a);
        let wire_bytes = replay.to_bytes().map_err(|err| err.to_string())?;
        let rwr_hash = *blake3::hash(&wire_bytes).as_bytes();
        let decoded = ReplayFile::from_bytes(&wire_bytes).map_err(|err| err.to_string())?;
        let mut sink_rwr = match mod_pack {
            Some(pack) => Some(build_luau_sink(pack, seed)?),
            None => None,
        };
        let report = verify_replay_with_assets_mode_and_hooks(
            &decoded,
            Some(map.clone()),
            Some(Arc::clone(registry)),
            matched_mode.cloned(),
            sink_rwr
                .as_mut()
                .map(|s| s as &mut dyn rw_sim::ModEventSink),
        )
        .map_err(|err| err.to_string())?;
        hook_errors =
            hook_errors.saturating_add(sink_rwr.as_ref().map_or(0, LuauModSink::hook_error_count));
        (
            report.passed && report.final_checksum == final_a,
            Some(hex32(&rwr_hash)),
        )
    } else {
        (false, None)
    };

    // Sample live RSS while worlds, sinks, and buffers are still allocated in memory.
    let rss_mb_after = read_process_rss_mb();
    let rss_delta_mb = rss_before
        .zip(rss_mb_after)
        .map(|(b, a)| ((a - b) * 100.0).round() / 100.0);

    let (avg_tick_ms, p99_tick_ms, max_tick_ms) = match_hist.stats_ms();
    let total_elapsed_ms = match_start.elapsed().as_secs_f64() * 1_000.0;

    Ok(SoakMatchResult {
        match_index,
        map_id: map_id.to_owned(),
        biome: map.biome,
        mod_count: mod_pack.map_or(0, |p| p.manifests.len()),
        seed,
        ticks,
        deterministic_match,
        rwr_verified,
        hook_errors,
        rss_mb_after,
        rss_delta_mb,
        final_checksum_hex: hex32(&final_a.overall),
        rwr_hash_hex,
        avg_tick_ms,
        p99_tick_ms,
        max_tick_ms,
        peak_unit_count,
        match_over_tick,
        total_elapsed_ms: (total_elapsed_ms * 100.0).round() / 100.0,
    })
}

fn resolve_unit_by_suffix(
    registry: &BakedRegistry,
    suffixes: &[&str],
    fallback: UnitTypeId,
) -> UnitTypeId {
    for suffix in suffixes {
        if let Some(proto) = registry.units.iter().find(|u| {
            u.code_name == *suffix
                || u.code_name
                    .rsplit_once(':')
                    .is_some_and(|(_, tail)| tail == *suffix)
        }) {
            return proto.id;
        }
    }
    fallback
}

fn find_safe_spawn_world(map: &MapData, center: TilePos, dx: i32, dy: i32) -> Vec2Fx {
    let desired = map.clamp_tile(TilePos::new(center.x + dx, center.y + dy));
    if map
        .tile_at(desired)
        .is_some_and(|t| is_passable(t, MoveDomain::Land))
    {
        return map.tile_to_world_center(desired);
    }
    for radius in 1_i32..=6 {
        for oy in -radius..=radius {
            for ox in -radius..=radius {
                let cand = map.clamp_tile(TilePos::new(center.x + ox, center.y + oy));
                if map
                    .tile_at(cand)
                    .is_some_and(|t| is_passable(t, MoveDomain::Land))
                {
                    return map.tile_to_world_center(cand);
                }
            }
        }
    }
    map.tile_to_world_center(center)
}

#[expect(
    clippy::too_many_lines,
    reason = "emits multi-phase deterministic soak commands covering spawns, combat, production, and Luau abilities"
)]
fn soak_commands_for_tick(
    tick: Tick,
    world: &SimWorld,
    has_mod_sink: bool,
    next_seq: &mut u32,
) -> Vec<ReplayCommand> {
    let reg = world.registry();
    let map = world.map();
    let cc_type = resolve_unit_by_suffix(reg, &["command_center"], unit_ids::COMMAND_CENTER);
    let builder_type = resolve_unit_by_suffix(reg, &["builder"], unit_ids::BUILDER);
    let fac_type = resolve_unit_by_suffix(
        reg,
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    let tank_type = resolve_unit_by_suffix(reg, &["tank"], unit_ids::TANK);
    let plasma_type = resolve_unit_by_suffix(reg, &["plasma_tank", "heavy_tank"], unit_ids::TANK);
    let gunship_type =
        resolve_unit_by_suffix(reg, &["gunship", "light_gunship"], unit_ids::GUNSHIP);

    let sp0 = map
        .spawns
        .first()
        .copied()
        .unwrap_or_else(|| TilePos::new(10, i32::from(map.height) / 2));
    let sp1 = map.spawns.get(1).copied().unwrap_or_else(|| {
        TilePos::new(
            i32::from(map.width).saturating_sub(11),
            i32::from(map.height) / 2,
        )
    });

    if tick.0 == 0 {
        return vec![
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: cc_type,
                pos: find_safe_spawn_world(map, sp0, 0, 0),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(1),
                unit_type: cc_type,
                pos: find_safe_spawn_world(map, sp1, 0, 0),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: builder_type,
                pos: find_safe_spawn_world(map, sp0, -2, 2),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(1),
                unit_type: builder_type,
                pos: find_safe_spawn_world(map, sp1, 2, -2),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: fac_type,
                pos: find_safe_spawn_world(map, sp0, 3, 2),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(1),
                unit_type: fac_type,
                pos: find_safe_spawn_world(map, sp1, -3, -2),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: tank_type,
                pos: find_safe_spawn_world(map, sp0, 3, -2),
                count: 2,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(1),
                unit_type: tank_type,
                pos: find_safe_spawn_world(map, sp1, -3, 2),
                count: 2,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: plasma_type,
                pos: find_safe_spawn_world(map, sp0, 2, -3),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: gunship_type,
                pos: map.tile_to_world_center(sp0),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(1),
                unit_type: gunship_type,
                pos: map.tile_to_world_center(sp1),
                count: 1,
            },
        ];
    }

    // Periodically exercise ability casts with valid target points alongside live AiCommanders.
    if tick.0 == 10 || (tick.0 > 0 && tick.0.is_multiple_of(1_800)) {
        let mut cmds = Vec::new();
        let center = Vec2Fx::new(
            map.world_width().saturating_div(Fixed::TWO),
            map.world_height().saturating_div(Fixed::TWO),
        );

        // Trigger Luau/native ability hook deterministically with a valid target_point when ranged.
        'ability_search: for caster in world.units().dense_slice() {
            if caster.team != TeamId(0) || caster.under_construction || caster.is_embarked() {
                continue;
            }
            for ab in world.unit_abilities(caster.unit_type) {
                let target_point = (ab.range > Fixed::ZERO).then_some(caster.pos);
                if world.can_activate_ability(caster.id, ab, target_point, has_mod_sink) {
                    let seq = *next_seq;
                    *next_seq = next_seq.saturating_add(1);
                    cmds.push(ReplayCommand::Stamped(StampedCommand {
                        tick,
                        player: PlayerId(0),
                        sequence: seq,
                        command: PlayerCommand::UseAbility {
                            units: vec![caster.id],
                            ability: AbilityId(ab.id.0),
                            target_point,
                            target_unit: None,
                        },
                    }));
                    break 'ability_search;
                }
            }
        }

        if tick.0 == 10 {
            let team0_mobile: Vec<_> = world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| u.team == TeamId(0) && !u.is_structure && u.unit_type != builder_type)
                .map(|u| u.id)
                .collect();
            let team1_mobile: Vec<_> = world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| u.team == TeamId(1) && !u.is_structure && u.unit_type != builder_type)
                .map(|u| u.id)
                .collect();
            if !team0_mobile.is_empty() {
                let seq = *next_seq;
                *next_seq = next_seq.saturating_add(1);
                cmds.push(ReplayCommand::Stamped(StampedCommand {
                    tick,
                    player: PlayerId(0),
                    sequence: seq,
                    command: PlayerCommand::AttackMove {
                        order_id: OrderId(u64::from(seq)),
                        units: team0_mobile,
                        destination: center,
                        policy: RoutePolicy::Direct,
                        queued: false,
                    },
                }));
            }
            if !team1_mobile.is_empty() {
                let seq = *next_seq;
                *next_seq = next_seq.saturating_add(1);
                cmds.push(ReplayCommand::Stamped(StampedCommand {
                    tick,
                    player: PlayerId(1),
                    sequence: seq,
                    command: PlayerCommand::AttackMove {
                        order_id: OrderId(u64::from(seq)),
                        units: team1_mobile,
                        destination: center,
                        policy: RoutePolicy::Direct,
                        queued: false,
                    },
                }));
            }
        }
        return cmds;
    }

    Vec::new()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::Path;

    use rw_sim::tmx::load_tmx_map;
    use rw_types::BiomeKind;

    use super::MULTI_BIOME_MAP_ROTATION;

    #[test]
    fn soak_rotation_covers_all_six_biomes_without_deleted_quad_divide() {
        assert!(
            !MULTI_BIOME_MAP_ROTATION.contains(&"quad_divide"),
            "deleted quad_divide must not appear in soak map rotation"
        );
        let maps_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps");
        let mut biomes = BTreeSet::new();
        for slug in MULTI_BIOME_MAP_ROTATION.iter().take(6) {
            let path = maps_dir.join(format!("{slug}.tmx"));
            let loaded = load_tmx_map(&path)
                .unwrap_or_else(|e| panic!("failed to load soak map '{}': {e}", path.display()));
            biomes.insert(loaded.map.biome);
        }
        for expected in [
            BiomeKind::NeonRidge,
            BiomeKind::AshDesert,
            BiomeKind::SlagCaldera,
            BiomeKind::AcidWetlands,
            BiomeKind::DarkArchipelago,
            BiomeKind::ToxicHighlands,
        ] {
            assert!(
                biomes.contains(&expected),
                "first 6 soak maps must include biome {expected:?}, got {biomes:?}"
            );
        }
        assert_eq!(biomes.len(), 6);
        for slug in MULTI_BIOME_MAP_ROTATION {
            let path = maps_dir.join(format!("{slug}.tmx"));
            assert!(
                path.is_file(),
                "soak rotation map '{}' missing on disk",
                path.display()
            );
        }
    }

    #[test]
    fn soak_config_full_preset_rss_and_budget_failure_reporting() {
        use rw_types::{PERF_BUDGETS, SIM_TICK_HZ};

        use super::{
            FULL_MATCH_TICKS_30_MIN, FULL_SOAK_MATCH_COUNT, SoakConfig, SoakSuiteReport,
            run_soak_suite,
        };

        let full = SoakConfig::full_ten_by_thirty_min(0xCAFE_1234);
        assert_eq!(full.matches, FULL_SOAK_MATCH_COUNT);
        assert_eq!(full.ticks, FULL_MATCH_TICKS_30_MIN);
        assert_eq!(full.base_seed, 0xCAFE_1234);
        assert!(full.verify_rwr);
        assert!(full.maps_dir.is_none());
        assert!(full.mods_dir.is_none());

        #[cfg(target_os = "linux")]
        {
            let rss =
                super::read_process_rss_mb().expect("Linux /proc/self/status must report VmRSS");
            assert!(rss > 0.0, "expected positive RSS MB, got {rss}");
        }

        let base_report = SoakSuiteReport {
            matches_run: 1,
            ticks_per_match: 10,
            tick_hz: SIM_TICK_HZ,
            biomes_covered: vec![String::from("NeonRidge")],
            mod_count: 1,
            deterministic_match: true,
            verify_rwr_enabled: true,
            rwr_verified: true,
            hook_errors: 0,
            p99_tick_ms: 1.5,
            avg_tick_ms: 0.5,
            max_tick_ms: 2.0,
            rss_mb: Some(128.0),
            peak_rss_mb: Some(128.0),
            rss_within_budget: true,
            p99_within_budget: true,
            budgets: PERF_BUDGETS,
            matches: Vec::new(),
        };
        assert_eq!(base_report.budget_failures(true), Vec::<String>::new());

        let mut bad_p99 = base_report.clone();
        bad_p99.p99_tick_ms = 25.0;
        bad_p99.p99_within_budget = false;
        assert_eq!(bad_p99.budget_failures(false), Vec::<String>::new());
        let p99_errs = bad_p99.budget_failures(true);
        assert_eq!(p99_errs.len(), 1);
        assert!(p99_errs[0].contains("p99_within_budget"));

        let mut all_bad = base_report;
        all_bad.deterministic_match = false;
        all_bad.rwr_verified = false;
        all_bad.rss_within_budget = false;
        all_bad.rss_mb = Some(9_999.0);
        all_bad.p99_within_budget = false;
        all_bad.p99_tick_ms = 99.0;
        let errs = all_bad.budget_failures(true);
        assert_eq!(errs.len(), 4, "expected all 4 budget failures: {errs:?}");
        assert!(errs.iter().any(|e| e.contains("deterministic_match")));
        assert!(errs.iter().any(|e| e.contains("rwr_verified")));
        assert!(errs.iter().any(|e| e.contains("rss_within_budget")));
        assert!(errs.iter().any(|e| e.contains("p99_within_budget")));

        let bad_maps = run_soak_suite(&SoakConfig {
            matches: 1,
            ticks: 2,
            base_seed: 1,
            verify_rwr: false,
            maps_dir: Some(std::env::temp_dir().join("nonexistent_soak_maps_dir")),
            mods_dir: None,
        })
        .expect_err("nonexistent --maps-dir must fail");
        assert!(bad_maps.contains("soak maps directory"), "err={bad_maps}");

        let bad_mods = run_soak_suite(&SoakConfig {
            matches: 1,
            ticks: 2,
            base_seed: 1,
            verify_rwr: false,
            maps_dir: None,
            mods_dir: Some(std::env::temp_dir().join("nonexistent_soak_mods_dir")),
        })
        .expect_err("nonexistent --mods-dir must fail");
        assert!(bad_mods.contains("soak mods directory"), "err={bad_mods}");
    }
}
