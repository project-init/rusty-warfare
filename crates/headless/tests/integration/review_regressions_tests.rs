//! Release review regression tests for `rw-headless` MCP save/load/AI/atomic I/O:
//!
//! 1. **Defect #3**: Accepted future `pending_cmds` and `next_sequence` survive `save_match` ->
//!    `load_match` bit-identically.
//! 2. **Defect #4**: Persisted `AiCommanderState` preserves exact AI decision continuity across
//!    `save_match` -> `load_match` over multiple decision intervals.
//! 3. **Defect #8**: Explicit `ai_difficulty` override on `load_match` updates live team income
//!    immediately AND records a replayable income transition so `verify_replay` and re-saves pass.
//! 4. **Defect #9**: `save_match` writes atomically (temp file + rename) so an already-open file
//!    handle continues reading the original save bytes undisturbed.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_lines)]

use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rw_headless::McpServer;
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rw_headless_review_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn core_mods_dir() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        .join("mods")
        .display()
        .to_string()
}

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": arguments
        }
    });
    let mut input = serde_json::to_string(&req)?;
    input.push('\n');
    let mut out = Vec::new();
    server.serve_stdio(Cursor::new(input.as_bytes()), &mut out)?;
    let resp_str = String::from_utf8(out)?;
    let val: Value = serde_json::from_str(resp_str.trim())?;
    if let Some(err) = val.get("error").filter(|v| !v.is_null()) {
        return Err(format!("MCP tool '{name}' failed: {err}").into());
    }
    let text = val["result"]["content"][0]["text"]
        .as_str()
        .ok_or("missing text content")?;
    if val["result"]["isError"].as_bool().unwrap_or(false) {
        return Err(format!("MCP tool '{name}' returned error: {text}").into());
    }
    Ok(serde_json::from_str(text)?)
}

#[test]
fn review_p1_scheduled_future_commands_and_atomic_save_survive_headless_load() -> TestResult {
    let tmp = unique_tmp_dir("pending_atomic");
    let save_path = tmp.join("mid.rws");
    let mut server = McpServer::new();

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 101,
            "map_id": "dual_ridge",
            "game_mode": "sandbox",
            "enable_ai_opponents": false,
            "mods_dir": core_mods_dir()
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let tick0 = created["tick"].as_u64().ok_or("tick")?;

    // Schedule an accepted future credit grant at `tick + 2`.
    let issued = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [{
                "type": "sandbox_grant_credits",
                "tick": tick0 + 2,
                "team": 0,
                "delta": 500
            }]
        }),
    )?;
    assert_eq!(issued["accepted_count"], 1);
    assert_eq!(issued["queued_count"], 1);

    let saved = call_tool(
        &mut server,
        "save_match",
        &json!({
            "match_id": mid,
            "path": save_path.display().to_string()
        }),
    )?;

    // Defect #9: Verify atomic rename replacement while holding an open read handle to original inode.
    let mut orig_handle = File::open(&save_path)?;
    let mut orig_bytes = Vec::new();
    orig_handle.read_to_end(&mut orig_bytes)?;

    let other = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 202,
            "map_id": "dual_ridge",
            "enable_ai_opponents": false,
            "mods_dir": core_mods_dir()
        }),
    )?;
    let other_id = other["match_id"].as_str().ok_or("other_id")?.to_owned();
    call_tool(
        &mut server,
        "save_match",
        &json!({
            "match_id": other_id,
            "path": save_path.display().to_string()
        }),
    )?;
    orig_handle.seek(SeekFrom::Start(0))?;
    let mut after_bytes = Vec::new();
    orig_handle.read_to_end(&mut after_bytes)?;
    assert_eq!(
        orig_bytes, after_bytes,
        "atomic save replacement must never overwrite an existing open file handle in place"
    );

    // Re-save original match with pending order and load it.
    let saved_again = call_tool(
        &mut server,
        "save_match",
        &json!({
            "match_id": mid,
            "path": save_path.display().to_string()
        }),
    )?;
    assert_eq!(
        saved["overall_checksum_hex"],
        saved_again["overall_checksum_hex"]
    );

    let restored = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.display().to_string(),
            "enable_ai_opponents": false,
            "mods_dir": core_mods_dir()
        }),
    )?;
    let restored_id = restored["match_id"]
        .as_str()
        .ok_or("restored_id")?
        .to_owned();
    assert_eq!(
        saved_again["overall_checksum_hex"],
        restored["overall_checksum_hex"]
    );

    let step_orig = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 4 }),
    )?;
    let step_restored = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": restored_id, "ticks": 4 }),
    )?;
    assert_eq!(step_orig["team_credits"]["0"], 200_500);
    assert_eq!(
        step_orig["team_credits"], step_restored["team_credits"],
        "restored match must execute accepted future commands identically"
    );
    assert_eq!(
        step_orig["overall_checksum_hex"], step_restored["overall_checksum_hex"],
        "restored match checksum must remain bit-identical after scheduled commands execute"
    );

    let _ = fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn review_p1_native_ai_preserves_continuity_across_headless_save_load_over_multiple_intervals()
-> TestResult {
    let tmp = unique_tmp_dir("ai_continuity");
    let save_path = tmp.join("hard_ai.rws");
    let mut server = McpServer::new();

    let orig = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 123,
            "map_id": "dual_ridge",
            "ai_difficulty": "Hard",
            "enable_ai_opponents": true,
            "mods_dir": core_mods_dir()
        }),
    )?;
    let orig_id = orig["match_id"].as_str().ok_or("orig_id")?.to_owned();

    let ctrl = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 123,
            "map_id": "dual_ridge",
            "ai_difficulty": "Hard",
            "enable_ai_opponents": true,
            "mods_dir": core_mods_dir()
        }),
    )?;
    let ctrl_id = ctrl["match_id"].as_str().ok_or("ctrl_id")?.to_owned();

    call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 9 }),
    )?;
    call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": ctrl_id, "ticks": 9 }),
    )?;

    let saved = call_tool(
        &mut server,
        "save_match",
        &json!({
            "match_id": orig_id,
            "path": save_path.display().to_string()
        }),
    )?;
    let restored = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.display().to_string(),
            "enable_ai_opponents": true,
            "mods_dir": core_mods_dir()
        }),
    )?;
    let restored_id = restored["match_id"]
        .as_str()
        .ok_or("restored_id")?
        .to_owned();
    assert_eq!(
        saved["overall_checksum_hex"],
        restored["overall_checksum_hex"]
    );

    // Step across tick 11 (immediate next tick) AND multiple economy/tactics/strategy intervals!
    for step_len in [1_u64, 45, 90, 120] {
        let s_orig = call_tool(
            &mut server,
            "step_ticks",
            &json!({ "match_id": orig_id, "ticks": step_len }),
        )?;
        let s_ctrl = call_tool(
            &mut server,
            "step_ticks",
            &json!({ "match_id": ctrl_id, "ticks": step_len }),
        )?;
        let s_rest = call_tool(
            &mut server,
            "step_ticks",
            &json!({ "match_id": restored_id, "ticks": step_len }),
        )?;
        assert_eq!(
            s_orig["overall_checksum_hex"],
            s_ctrl["overall_checksum_hex"]
        );
        assert_eq!(
            s_orig["overall_checksum_hex"], s_rest["overall_checksum_hex"],
            "restored AI AI diverged after advancing {step_len} ticks to tick {}",
            s_orig["tick"]
        );
        assert_eq!(s_orig["team_credits"], s_rest["team_credits"]);
        assert_eq!(
            s_orig["events"]["units_spawned"],
            s_rest["events"]["units_spawned"]
        );
    }

    let verified = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": restored_id }),
    )?;
    assert_eq!(verified["passed"], true, "{verified}");

    let _ = fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn review_p2_load_match_difficulty_override_updates_income_and_replays_cleanly() -> TestResult {
    let tmp = unique_tmp_dir("diff_override");
    let save1 = tmp.join("very_easy.rws");
    let save2 = tmp.join("overridden.rws");
    let mut server = McpServer::new();

    let ve = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 123,
            "map_id": "dual_ridge",
            "ai_difficulty": "VeryEasy",
            "enable_ai_opponents": true,
            "mods_dir": core_mods_dir()
        }),
    )?;
    let ve_id = ve["match_id"].as_str().ok_or("ve_id")?.to_owned();
    call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": ve_id, "path": save1.display().to_string() }),
    )?;

    let overridden = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save1.display().to_string(),
            "ai_difficulty": "Impossible",
            "enable_ai_opponents": true,
            "mods_dir": core_mods_dir()
        }),
    )?;
    let ov_id = overridden["match_id"].as_str().ok_or("ov_id")?.to_owned();
    assert_eq!(overridden["ai_difficulties"]["1"], "Impossible");

    let fresh = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 123,
            "map_id": "dual_ridge",
            "ai_difficulty": "Impossible",
            "enable_ai_opponents": true,
            "mods_dir": core_mods_dir()
        }),
    )?;
    let fresh_id = fresh["match_id"].as_str().ok_or("fresh_id")?.to_owned();

    let state_ve = call_tool(&mut server, "inspect_state", &json!({ "match_id": ve_id }))?;
    let state_ov = call_tool(&mut server, "inspect_state", &json!({ "match_id": ov_id }))?;
    let state_fresh = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": fresh_id }),
    )?;
    assert_eq!(state_ve["economy"][1]["income_per_sec"], 10);
    assert_eq!(
        state_ov["economy"][1]["income_per_sec"], state_fresh["economy"][1]["income_per_sec"],
        "Impossible override must immediately match fresh Impossible income_per_sec (99)"
    );
    assert_eq!(state_ov["economy"][1]["income_per_sec"], 99);

    // Immediate verify_replay right at the override tick must pass!
    let verify_immediate = call_tool(&mut server, "verify_replay", &json!({ "match_id": ov_id }))?;
    assert_eq!(verify_immediate["passed"], true, "{verify_immediate}");

    // Step 120 ticks, verify replay, and save/load again!
    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": ov_id, "ticks": 120 }),
    )?;
    let verify_after = call_tool(&mut server, "verify_replay", &json!({ "match_id": ov_id }))?;
    assert_eq!(verify_after["passed"], true, "{verify_after}");

    call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": ov_id, "path": save2.display().to_string() }),
    )?;
    let reloaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save2.display().to_string(),
            "enable_ai_opponents": true,
            "mods_dir": core_mods_dir()
        }),
    )?;
    assert_eq!(
        reloaded["overall_checksum_hex"],
        stepped["overall_checksum_hex"]
    );
    let reloaded_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": reloaded["match_id"] }),
    )?;
    assert_eq!(reloaded_state["economy"][1]["income_per_sec"], 99);

    // Overriding VeryEasy -> Medium (100% baseline removes override entry) must also work & verify!
    let med = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save1.display().to_string(),
            "ai_difficulty": "Medium",
            "enable_ai_opponents": true,
            "mods_dir": core_mods_dir()
        }),
    )?;
    let med_id = med["match_id"].as_str().ok_or("med_id")?.to_owned();
    let med_state = call_tool(&mut server, "inspect_state", &json!({ "match_id": med_id }))?;
    assert_eq!(med_state["economy"][1]["income_per_sec"], 27);
    call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": med_id, "ticks": 60 }),
    )?;
    let verify_med = call_tool(&mut server, "verify_replay", &json!({ "match_id": med_id }))?;
    assert_eq!(verify_med["passed"], true, "{verify_med}");

    let _ = fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn mod007_mcp_load_match_applies_world_rules_before_tick_zero_checkpoint() -> TestResult {
    use rw_modding::ModLoader;
    use rw_net::{MatchSave, ReplayRecorder, SavedWorldRules};
    use rw_sim::{MapData, SimWorld};
    use rw_types::{BiomeKind, MatchConfig};
    use std::sync::Arc;

    let tmp = unique_tmp_dir("mod007_tick0_rules");
    let save_path = tmp.join("tick0_world_rules.rws");
    let mods_path = PathBuf::from(core_mods_dir());
    let pack = ModLoader::new().load_directory(&mods_path)?;
    let reg = Arc::new(pack.registry.clone());
    let mod_hashes: Vec<(String, [u8; 32])> = reg
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();

    let map = MapData::flat_industrial(64, 64)
        .with_name("mod007_flat")
        .with_biome(BiomeKind::NeonRidge);
    let mut cfg = MatchConfig::default_skirmish(707, "mod007_flat");
    cfg.game_mode = String::from("standard_skirmish");
    cfg.mode_rules = None;
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), 707, 2, cfg.clone());
    world.set_max_tech_level(2);
    world.set_reveal_on_fire(true);
    world.set_passive_requires_sight(true);

    let mut rec = ReplayRecorder::new(cfg, map.content_hash(), reg.content_hash, mod_hashes, 60);
    // Tick-0 checkpoint hashes the non-default world_rules (`game_mode_flags`).
    rec.record_checkpoint(world.checksums());
    let mut save = MatchSave::capture("mod007_tick0", &rec, &world);
    // Synced into `header.config.mode_rules` (`header.world_rules` is canonical `None`),
    // and clearing `mode_rules` + setting explicit `header.world_rules` also works before tick 0.
    assert_eq!(save.replay.header.world_rules, None);
    let synced = save
        .replay
        .header
        .config
        .mode_rules
        .ok_or("missing synced mode_rules")?;
    assert_eq!(synced.tech_level_cap, 2);
    assert!(synced.reveal_on_fire);
    assert!(synced.passive_requires_sight);
    save.replay.header.config.mode_rules = None;
    save.replay.header.world_rules = Some(SavedWorldRules {
        max_tech_level: 2,
        reveal_on_fire: true,
        passive_requires_sight: true,
    });
    fs::write(&save_path, save.to_bytes()?)?;

    let mut server = McpServer::new();
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.display().to_string(),
            "mods_dir": core_mods_dir()
        }),
    )?;
    let match_id = loaded["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    let verified = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verified["passed"], true, "{verified}");

    let _ = fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn mod019_mod_check_single_mod_validates_and_stages_explicit_core_mods_dir() -> TestResult {
    let tmp = unique_tmp_dir("mod019_single_core_dir");
    let standalone = tmp.join("standalone_mod");
    fs::create_dir_all(standalone.join("data"))?;
    // Intentionally omits `[dependencies] core = "*"`.
    fs::write(
        standalone.join("mod.toml"),
        "id = \"standalone_mod\"\nname = \"Standalone Mod\"\nversion = \"1.0.0\"\n",
    )?;
    fs::write(
        standalone.join("data/units.toml"),
        "[[units]]\ncode_name = \"standalone_mod:drone\"\ndisplay_name = \"Drone\"\nmax_hp = 120\n",
    )?;

    let mods_dir = PathBuf::from(core_mods_dir());
    // 1. Explicit valid `--core-mods-dir` stages `core` even without `dependencies.core`.
    let with_core = rw_headless::run_mod_check(&standalone, Some(&mods_dir));
    assert!(
        with_core.valid,
        "expected mod-check with explicit --core-mods-dir to pass: {:?}",
        with_core.errors
    );
    assert_eq!(
        with_core.loaded_mod_count, 2,
        "must load both core and standalone_mod"
    );

    // 2. Explicit invalid `--core-mods-dir` returns an explicit error instead of silently skipping.
    let bad_core_dir = tmp.join("nonexistent_core_dir");
    let with_bad_core = rw_headless::run_mod_check(&standalone, Some(&bad_core_dir));
    assert!(
        !with_bad_core.valid,
        "invalid --core-mods-dir must fail mod-check"
    );
    assert!(
        with_bad_core
            .errors
            .iter()
            .any(|e| e.contains("core mods directory")),
        "expected explicit core mods directory error, got: {:?}",
        with_bad_core.errors
    );

    // 3. Without `--core-mods-dir`, standalone mod without `dependencies.core` still loads alone.
    let without_core = rw_headless::run_mod_check(&standalone, None);
    assert!(
        without_core.valid,
        "standalone mod without --core-mods-dir should pass: {:?}",
        without_core.errors
    );
    assert_eq!(without_core.loaded_mod_count, 1);

    let _ = fs::remove_dir_all(&tmp);
    Ok(())
}
