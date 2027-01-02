//! Wave 1 single-version v1 persistence, fog policy, strict MCP `load_match` schema,
//! non-migrating desync diagnostics, and 3-generation hook continuation tests.

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::too_many_lines)]

use std::collections::BTreeSet;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rw_headless::McpServer;
use rw_net::replay::{MatchSave, ReplayCommand, ReplayFile, verify_replay_file_with_assets_dir};
use rw_types::{PlayerId, TeamId, Tick};
use serde_json::{Value, json};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, std::io::Error> {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rw_v1_persist_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn workspace_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| manifest_dir.to_path_buf(), Path::to_path_buf)
}

fn core_mods_dir() -> String {
    workspace_root().join("mods").display().to_string()
}

fn call_rpc(server: &mut McpServer, method: &str, params: &Value) -> Result<Value, String> {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params
    });
    let input = format!("{req}\n");
    let mut out = Vec::new();
    server
        .serve_stdio(Cursor::new(input.into_bytes()), &mut out)
        .map_err(|e| format!("serve_stdio failed for '{method}': {e}"))?;
    let text = String::from_utf8(out).map_err(|e| format!("utf8 error: {e}"))?;
    let line = text
        .lines()
        .next()
        .ok_or_else(|| format!("no response for '{method}'"))?;
    serde_json::from_str(line).map_err(|e| format!("invalid json response for '{method}': {e}"))
}

fn call_tool_raw(server: &mut McpServer, name: &str, arguments: &Value) -> Result<Value, String> {
    call_rpc(
        server,
        "tools/call",
        &json!({ "name": name, "arguments": arguments }),
    )
}

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> Result<Value, String> {
    let resp = call_tool_raw(server, name, arguments)?;
    if let Some(err) = resp.get("error") {
        return Err(format!("tool '{name}' RPC error: {err}"));
    }
    let result = &resp["result"];
    if result["isError"] != false {
        return Err(format!("tool '{name}' returned error: {result}"));
    }
    Ok(result["structuredContent"].clone())
}

fn find_unit(state: &Value, team: u64, unit_type: &str) -> Result<Value, String> {
    let units = state["units"]
        .as_array()
        .ok_or_else(|| String::from("missing units array"))?;
    units
        .iter()
        .find(|u| {
            u["team"].as_u64() == Some(team)
                && u["code_name"]
                    .as_str()
                    .is_some_and(|t| t == unit_type || t.ends_with(&format!(":{unit_type}")))
        })
        .map(|u| u["id"].clone())
        .ok_or_else(|| format!("unit '{unit_type}' for team {team} not found"))
}

fn create_scripted_mod_dir(root: &Path) -> Result<PathBuf, std::io::Error> {
    let mods_dir = root.join("scripted_mods");
    fs::create_dir_all(mods_dir.join("core/data/units"))?;
    fs::create_dir_all(mods_dir.join("core/scripts"))?;
    fs::write(
        mods_dir.join("core/mod.toml"),
        "id = \"core\"\nname = \"Core\"\nversion = \"0.1.0\"\nauthor = \"test\"\n",
    )?;
    fs::write(
        mods_dir.join("core/data/units/tank.toml"),
        "code_name = \"tank\"\nhp = 300\n",
    )?;
    fs::write(
        mods_dir.join("core/scripts/main.luau"),
        "rw.state.counter = 0\nrw.on_tick(function(t)\n  rw.state.counter = rw.state.counter + 1\nend)\n",
    )?;
    Ok(mods_dir)
}

#[test]
fn fog_policy_is_portable_and_positional() -> TestResult {
    let src_dir = TempDirGuard::new("fog_src")?;
    let dst_dir = TempDirGuard::new("fog_dst")?;
    let orig_rws = src_dir.path().join("orig.rws");
    let copied_rws = dst_dir.path().join("moved.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1414,
            "map_id": "fog_portable_flat",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "fog_mode": "los",
            "team_count": 2,
            "human_teams": [0, 1],
            "enable_ai_opponents": false,
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 55.0, "y": 55.0 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;
    let st = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let t0 = find_unit(&st, 0, "tank")?;
    let t1 = find_unit(&st, 1, "tank")?;
    let tick_a = st["tick"].as_u64().ok_or("tick")? + 4;
    let tick_b = tick_a + 2;

    // 1. Vary true/false BOTH within tick_a ([true, false, true]) and across tick_b ([false, true]).
    for (tick, respect_fog) in [
        (tick_a, true),
        (tick_a, false),
        (tick_a, true),
        (tick_b, false),
        (tick_b, true),
    ] {
        let res = call_tool(
            &mut server,
            "issue_commands",
            &json!({
                "match_id": mid,
                "respect_fog": respect_fog,
                "commands": [{
                    "type": "attack_target",
                    "tick": tick,
                    "player": 0,
                    "units": [t0],
                    "target": t1
                }]
            }),
        )?;
        assert_eq!(res["accepted_count"], 1, "{res}");
    }

    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": orig_rws.display().to_string() }),
    )?;
    let loaded_raw = MatchSave::load_from_path(&orig_rws)?;
    assert_eq!(
        loaded_raw.pending_respect_fog,
        vec![
            (Tick(tick_a), vec![true, false, true]),
            (Tick(tick_b), vec![false, true]),
        ]
    );

    // Copy ONLY the `.rws` file and plant a conflicting `.pending_fog.json` sidecar beside it.
    fs::copy(&orig_rws, &copied_rws)?;
    let conflicting_sidecar = PathBuf::from(format!("{}.pending_fog.json", copied_rws.display()));
    fs::write(
        &conflicting_sidecar,
        r#"{"entries":[{"tick":0,"respect_fog":[false,false,false]}]}"#,
    )?;

    // Default load preserves exact positional true/false flags (3 rejected, 2 admitted) and ignores sidecar.
    let loaded_default = call_tool(
        &mut server,
        "load_match",
        &json!({ "path": copied_rws.display().to_string(), "mods_dir": core_mods_dir() }),
    )?;
    let mid_default = loaded_default["match_id"]
        .as_str()
        .ok_or("mid_default")?
        .to_owned();
    let step_default = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid_default, "ticks": 8, "respect_fog": false }),
    )?;
    let rej_default = step_default["events"]["commands_rejected"]
        .as_array()
        .ok_or("rej_default")?;
    assert_eq!(
        rej_default.len(),
        3,
        "expected exactly the 3 respect_fog=true orders to be rejected: {step_default}"
    );
    assert_eq!(rej_default[0]["tick"], tick_a);
    assert_eq!(rej_default[1]["tick"], tick_a);
    assert_eq!(rej_default[2]["tick"], tick_b);

    // 2. Explicit `pending_respect_fog` override on MCP `load_match` overrides embedded flags.
    let loaded_false = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": copied_rws.display().to_string(),
            "mods_dir": core_mods_dir(),
            "pending_respect_fog": false
        }),
    )?;
    let step_false = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": loaded_false["match_id"],
            "ticks": 8,
            "respect_fog": false
        }),
    )?;
    assert_eq!(
        step_false["events"]["commands_rejected"]
            .as_array()
            .ok_or("rej_false")?
            .len(),
        0,
        "pending_respect_fog=false override must admit all 5 orders"
    );

    let loaded_true = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": copied_rws.display().to_string(),
            "mods_dir": core_mods_dir(),
            "pending_respect_fog": true
        }),
    )?;
    let step_true = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": loaded_true["match_id"],
            "ticks": 8,
            "respect_fog": false
        }),
    )?;
    assert_eq!(
        step_true["events"]["commands_rejected"]
            .as_array()
            .ok_or("rej_true")?
            .len(),
        5,
        "pending_respect_fog=true override must reject all 5 orders"
    );

    // 3. Reject mismatched lengths, mismatched ticks, and extra flags on direct save validation & restore.
    let mut bad_tick_count = loaded_raw.clone();
    bad_tick_count.pending_respect_fog.pop();
    assert!(bad_tick_count.to_bytes().is_err());
    assert!(bad_tick_count.restore_world(None, None).is_err());

    let mut bad_tick_value = loaded_raw.clone();
    bad_tick_value.pending_respect_fog[0].0 = Tick(tick_a + 100);
    assert!(bad_tick_value.to_bytes().is_err());
    assert!(bad_tick_value.restore_world(None, None).is_err());

    let mut extra_flag = loaded_raw.clone();
    extra_flag.pending_respect_fog[0].1.push(false);
    assert!(extra_flag.to_bytes().is_err());
    assert!(extra_flag.restore_world(None, None).is_err());

    // 4. Desktop/direct `with_pending_commands` auto-aligns empty and nonempty policies cleanly.
    let desktop_empty = loaded_raw.clone().with_pending_commands(Vec::new());
    assert_eq!(desktop_empty.pending_respect_fog.len(), 0);
    assert!(MatchSave::from_bytes(&desktop_empty.to_bytes()?).is_ok());

    let desktop_nonempty = loaded_raw.with_pending_commands(vec![(
        Tick(tick_a),
        vec![ReplayCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 10,
        }],
    )]);
    assert_eq!(
        desktop_nonempty.pending_respect_fog,
        vec![(Tick(tick_a), vec![false])]
    );
    assert!(MatchSave::from_bytes(&desktop_nonempty.to_bytes()?).is_ok());
    Ok(())
}

#[test]
fn desync_never_retries_or_migrates() -> TestResult {
    let tmp = TempDirGuard::new("desync_strict")?;
    let mods_dir = create_scripted_mod_dir(tmp.path())?;
    let rws_path = tmp.path().join("clean.rws");
    let rwr_path = tmp.path().join("clean.rwr");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1515,
            "map_id": "desync_flat",
            "test_flat_map": true,
            "mods_dir": mods_dir.display().to_string(),
            "spawn_starting_units": false,
            "enable_ai_opponents": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 120, "stop_on_winner": false }),
    )?;
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": rws_path.display().to_string() }),
    )?;

    let clean_save = MatchSave::load_from_path(&rws_path)?;
    clean_save.replay.save_to_path(&rwr_path)?;
    assert!(
        clean_save.replay.checkpoints.len() >= 3,
        "expected opening, middle, and terminal checkpoints, got {}",
        clean_save.replay.checkpoints.len()
    );

    // Tamper opening (Tick 0 -> units), middle (Tick 60 -> economy), and terminal (Tick 120 -> mod_state)
    // checkpoints, saving valid BLAKE3-sealed v1 envelopes each time.
    let cases = [
        (0_usize, 0_u64, "units"),
        (1_usize, 60_u64, "economy"),
        (
            clean_save.replay.checkpoints.len() - 1,
            120_u64,
            "mod_state",
        ),
    ];
    for (cp_idx, expected_tick, subsystem) in cases {
        let mut tampered_save = clean_save.clone();
        let cp = &mut tampered_save.replay.checkpoints[cp_idx];
        assert_eq!(cp.tick, Tick(expected_tick));
        match subsystem {
            "units" => cp.units[0] ^= 0x01,
            "economy" => cp.economy[0] ^= 0x01,
            "mod_state" => cp.mod_state[0] ^= 0x01,
            _ => unreachable!(),
        }
        if cp_idx == tampered_save.replay.checkpoints.len() - 1 {
            match subsystem {
                "units" => tampered_save.expected_checksum.units[0] ^= 0x01,
                "economy" => tampered_save.expected_checksum.economy[0] ^= 0x01,
                "mod_state" => tampered_save.expected_checksum.mod_state[0] ^= 0x01,
                _ => unreachable!(),
            }
        }
        let tampered_replay_path = tmp.path().join(format!("tampered_{subsystem}.rwr"));
        let tampered_save_path = tmp.path().join(format!("tampered_{subsystem}.rws"));
        let forbidden_export = tmp.path().join(format!("never_created_{subsystem}.rwr"));
        tampered_save.replay.save_to_path(&tampered_replay_path)?;
        tampered_save.save_to_path(&tampered_save_path)?;

        // 1. Direct rw-net verifier reports exact tick and subsystem.
        let net_rep =
            verify_replay_file_with_assets_dir(&tampered_replay_path, None, Some(&mods_dir))?;
        assert!(!net_rep.passed);
        let desync = net_rep.desync.expect("expected desync report");
        assert_eq!(desync.tick, Tick(expected_tick));
        assert!(
            desync.diverged_subsystems.contains(&subsystem),
            "expected subsystem '{subsystem}', got {:?}",
            desync.diverged_subsystems
        );

        // 2. MCP `verify_replay` reports exact tick and subsystem.
        let mcp_ver = call_tool(
            &mut server,
            "verify_replay",
            &json!({
                "path": tampered_replay_path.display().to_string(),
                "mods_dir": mods_dir.display().to_string()
            }),
        )?;
        assert_eq!(mcp_ver["passed"], false);
        assert_eq!(mcp_ver["verified"], false);
        assert_eq!(mcp_ver["desync"]["tick"], expected_tick);
        let subs = mcp_ver["desync"]["diverged_subsystems"]
            .as_array()
            .ok_or("diverged_subsystems")?;
        assert!(
            subs.iter().any(|s| s.as_str() == Some(subsystem)),
            "MCP verify_replay must report '{subsystem}': {mcp_ver}"
        );

        // 3. MCP `load_match` rejects strictly with -32602, creates NO export file, and never migrates.
        let load_err = call_tool_raw(
            &mut server,
            "load_match",
            &json!({
                "path": tampered_save_path.display().to_string(),
                "mods_dir": mods_dir.display().to_string(),
                "export_replay_path": forbidden_export.display().to_string()
            }),
        )?;
        assert_eq!(load_err["error"]["code"], -32602, "{load_err}");
        let msg = load_err["error"]["message"].as_str().unwrap_or("");
        assert!(
            msg.contains(subsystem),
            "load_match error must identify diverged subsystem '{subsystem}': {msg}"
        );
        assert!(
            !forbidden_export.exists(),
            "failed load_match must not create export_replay_path"
        );
    }

    // 4. Carry forward MCP mismatched-registry rejection on both `load_match` and `verify_replay`.
    let mut bad_reg_save = clean_save;
    bad_reg_save.replay.header.mod_registry_hash[0] ^= 0x01;
    let bad_reg_save_path = tmp.path().join("bad_reg.rws");
    let bad_reg_replay_path = tmp.path().join("bad_reg.rwr");
    bad_reg_save.save_to_path(&bad_reg_save_path)?;
    bad_reg_save.replay.save_to_path(&bad_reg_replay_path)?;
    for (tool, path) in [
        ("load_match", &bad_reg_save_path),
        ("verify_replay", &bad_reg_replay_path),
    ] {
        let err = call_tool_raw(
            &mut server,
            tool,
            &json!({
                "path": path.display().to_string(),
                "mods_dir": mods_dir.display().to_string()
            }),
        )?;
        assert_eq!(err["error"]["code"], -32602, "{err}");
        let msg = err["error"]["message"].as_str().unwrap_or("");
        assert!(
            msg.contains("registry hash mismatch") || msg.contains("mod bundle"),
            "{tool} must report registry mismatch, got: {msg}"
        );
    }
    Ok(())
}

#[test]
fn load_match_schema_is_strict() -> TestResult {
    let tmp = TempDirGuard::new("load_schema_strict")?;
    let save_path = tmp.path().join("schema.rws");
    let mut server = McpServer::new();

    // 1. Snapshot exact `load_match` inputSchema properties and confirm `allow_legacy_migration` is absent.
    let tools = call_rpc(&mut server, "tools/list", &json!({}))?;
    let load_tool = tools["result"]["tools"]
        .as_array()
        .ok_or("tools array")?
        .iter()
        .find(|t| t["name"] == "load_match")
        .ok_or("load_match tool")?;
    let input_schema = &load_tool["inputSchema"];
    assert_eq!(input_schema["additionalProperties"], false);
    let prop_keys: BTreeSet<&str> = input_schema["properties"]
        .as_object()
        .ok_or("properties object")?
        .keys()
        .map(String::as_str)
        .collect();
    let expected_props: BTreeSet<&str> = [
        "ai_difficulties",
        "ai_difficulty",
        "enable_ai_opponents",
        "export_replay_path",
        "maps_dir",
        "mods_dir",
        "path",
        "pending_respect_fog",
    ]
    .into_iter()
    .collect();
    assert_eq!(prop_keys, expected_props);
    assert!(!prop_keys.contains("allow_legacy_migration"));

    // 2. Create and save a valid match, then verify passing `allow_legacy_migration` (false or true) is rejected.
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1616,
            "map_id": "schema_flat",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": save_path.display().to_string() }),
    )?;

    for flag in [false, true] {
        let rejected = call_tool_raw(
            &mut server,
            "load_match",
            &json!({
                "path": save_path.display().to_string(),
                "mods_dir": core_mods_dir(),
                "allow_legacy_migration": flag
            }),
        )?;
        assert_eq!(rejected["error"]["code"], -32602, "{rejected}");
        assert!(
            rejected["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("unknown argument 'allow_legacy_migration'"),
            "{rejected}"
        );
    }

    // 3. Snapshot exact success response keys and verify `migrated_from_legacy` is absent.
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.display().to_string(),
            "mods_dir": core_mods_dir(),
            "pending_respect_fog": false
        }),
    )?;
    let resp_keys: BTreeSet<&str> = loaded
        .as_object()
        .ok_or("response object")?
        .keys()
        .map(String::as_str)
        .collect();
    let expected_resp: BTreeSet<&str> = [
        "ai_difficulties",
        "checksums",
        "elevation_tactics",
        "enable_ai_opponents",
        "fog_mode",
        "game_mode",
        "is_sandbox",
        "map_hash_hex",
        "map_height",
        "map_id",
        "map_source",
        "map_width",
        "match_id",
        "nukes_enabled",
        "overall_checksum_hex",
        "path",
        "player_credits",
        "revealed_map",
        "save_name",
        "seed",
        "shared_control",
        "starting_units",
        "status",
        "structure_counts_per_team",
        "team_count",
        "team_credits",
        "tick",
        "unit_cap_per_team",
        "unit_counts_per_team",
    ]
    .into_iter()
    .collect();
    assert_eq!(resp_keys, expected_resp);
    assert!(!resp_keys.contains("migrated_from_legacy"));
    Ok(())
}

#[test]
fn three_generation_current_continuation_headless_hooks() -> TestResult {
    let tmp = TempDirGuard::new("three_gen_hooks")?;
    let mods_dir = create_scripted_mod_dir(tmp.path())?;
    let mut server = McpServer::new();

    // Control match runs uninterrupted 0..180 with Luau `rw.state.counter` hook.
    let ctrl = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1717,
            "map_id": "hooks_3gen",
            "test_flat_map": true,
            "mods_dir": mods_dir.display().to_string(),
            "spawn_starting_units": false,
            "enable_ai_opponents": false
        }),
    )?;
    let ctrl_id = ctrl["match_id"].as_str().ok_or("ctrl_id")?.to_owned();
    let ctrl_end = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": ctrl_id, "ticks": 180, "stop_on_winner": false }),
    )?;

    // Continued match saves and reloads at tick 60, tick 120, and tick 180.
    let live = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1717,
            "map_id": "hooks_3gen",
            "test_flat_map": true,
            "mods_dir": mods_dir.display().to_string(),
            "spawn_starting_units": false,
            "enable_ai_opponents": false
        }),
    )?;
    let mut active_id = live["match_id"].as_str().ok_or("live_id")?.to_owned();
    for gen_idx in 1_u32..=3 {
        let _ = call_tool(
            &mut server,
            "step_ticks",
            &json!({ "match_id": active_id, "ticks": 60, "stop_on_winner": false }),
        )?;
        let save_path = tmp.path().join(format!("gen{gen_idx}.rws"));
        let export_rwr = tmp.path().join(format!("gen{gen_idx}.rwr"));
        let _ = call_tool(
            &mut server,
            "save_match",
            &json!({ "match_id": active_id, "path": save_path.display().to_string() }),
        )?;
        let reloaded = call_tool(
            &mut server,
            "load_match",
            &json!({
                "path": save_path.display().to_string(),
                "mods_dir": mods_dir.display().to_string(),
                "export_replay_path": export_rwr.display().to_string()
            }),
        )?;
        active_id = reloaded["match_id"]
            .as_str()
            .ok_or("reloaded_id")?
            .to_owned();
        let ver = call_tool(
            &mut server,
            "verify_replay",
            &json!({
                "path": export_rwr.display().to_string(),
                "mods_dir": mods_dir.display().to_string()
            }),
        )?;
        assert_eq!(ver["passed"], true, "gen {gen_idx} verify failed: {ver}");
        if gen_idx == 3 {
            assert_eq!(reloaded["checksums"], ctrl_end["checksums"]);
            let saved = MatchSave::load_from_path(&save_path)?;
            assert_eq!(saved.replay, ReplayFile::load_from_path(&export_rwr)?);
            let _ = PlayerId(0);
        }
    }
    Ok(())
}

#[test]
fn phase3_medium4_headless_rejects_duplicate_unassigned_and_malformed_ai_blobs_while_preserving_scenario_ai()
-> TestResult {
    use rw_ai::{AiCommander, AiDifficulty};
    use rw_net::replay::SAVE_MAGIC;

    let tmp = TempDirGuard::new("phase3_medium4_headless")?;
    let valid_path = tmp.path().join("island_valid.rws");
    let dup_path = tmp.path().join("island_dup.rws");
    let unassigned_path = tmp.path().join("island_unassigned.rws");
    let malformed_path = tmp.path().join("island_malformed.rws");
    let maps_dir = workspace_root().join("maps").display().to_string();

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4040,
            "map_id": "challenge_1v3_island",
            "maps_dir": maps_dir,
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": true
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 20, "stop_on_winner": false }),
    )?;
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": valid_path.display().to_string() }),
    )?;

    // 1. Valid Island save restores authored AI actors 1, 2, 4 cleanly and matches continuation.
    let loaded_ok = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": valid_path.display().to_string(),
            "maps_dir": maps_dir,
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": true
        }),
    )?;
    let loaded_mid = loaded_ok["match_id"]
        .as_str()
        .ok_or("loaded_mid")?
        .to_owned();
    let ctrl_step = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 20, "stop_on_winner": false }),
    )?;
    let load_step = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": loaded_mid, "ticks": 20, "stop_on_winner": false }),
    )?;
    assert_eq!(ctrl_step["checksums"], load_step["checksums"]);

    let base_save = MatchSave::load_from_path(&valid_path)?;

    // 2. Duplicate PlayerId(4) blob (sealed directly with valid BLAKE3 footer) must fail `load_match`.
    let mut dup_save = base_save.clone();
    dup_save
        .ai_commander_states
        .push((PlayerId(4), b"{corrupt".to_vec()));
    let dup_payload = postcard::to_stdvec(&dup_save)?;
    let mut dup_raw = Vec::from(SAVE_MAGIC);
    dup_raw.extend_from_slice(&dup_payload);
    dup_raw.extend_from_slice(blake3::hash(&dup_raw).as_bytes());
    fs::write(&dup_path, &dup_raw)?;
    let dup_resp = call_rpc(
        &mut server,
        "tools/call",
        &json!({
            "name": "load_match",
            "arguments": {
                "path": dup_path.display().to_string(),
                "maps_dir": maps_dir,
                "mods_dir": core_mods_dir()
            }
        }),
    )?;
    assert!(
        dup_resp.get("error").is_some(),
        "MCP load_match must reject duplicate AI player blob: {dup_resp}"
    );

    // 3. Extra unassigned PlayerId(111) blob (even well-formed JSON!) must fail `load_match`.
    let ghost_blob = AiCommander::new(TeamId(1), PlayerId(111))
        .with_difficulty(AiDifficulty::Hard)
        .to_state_bytes()
        .map_err(|e| format!("serialize ghost AI: {e}"))?;
    let mut unassigned_save = base_save.clone();
    unassigned_save
        .ai_commander_states
        .push((PlayerId(111), ghost_blob));
    unassigned_save.save_to_path(&unassigned_path)?;
    let unassigned_resp = call_rpc(
        &mut server,
        "tools/call",
        &json!({
            "name": "load_match",
            "arguments": {
                "path": unassigned_path.display().to_string(),
                "maps_dir": maps_dir,
                "mods_dir": core_mods_dir()
            }
        }),
    )?;
    assert!(
        unassigned_resp.get("error").is_some(),
        "MCP load_match must reject unassigned PlayerId(111) AI blob: {unassigned_resp}"
    );

    // 4. Malformed blob for an existing authored AI actor must fail `load_match`.
    let mut malformed_save = base_save;
    if let Some((_, blob)) = malformed_save
        .ai_commander_states
        .iter_mut()
        .find(|(pid, _)| *pid == PlayerId(4))
    {
        *blob = b"{bad_json".to_vec();
    }
    malformed_save.save_to_path(&malformed_path)?;
    let malformed_resp = call_rpc(
        &mut server,
        "tools/call",
        &json!({
            "name": "load_match",
            "arguments": {
                "path": malformed_path.display().to_string(),
                "maps_dir": maps_dir,
                "mods_dir": core_mods_dir()
            }
        }),
    )?;
    assert!(
        malformed_resp.get("error").is_some(),
        "MCP load_match must reject malformed AI blob: {malformed_resp}"
    );
    Ok(())
}

#[test]
fn phase3_recheck_medium_c_headless_rejects_scenario_disabled_human_seat_commander() -> TestResult {
    use rw_ai::{AiCommander, AiDifficulty};

    let tmp = TempDirGuard::new("phase3_recheck_medium_c_headless")?;
    let valid_path = tmp.path().join("river_valid.rws");
    let disabled_p3_path = tmp.path().join("river_disabled_p3.rws");
    let takeover_p0_path = tmp.path().join("river_takeover_p0.rws");
    let resave_path = tmp.path().join("river_resave.rws");
    let maps_dir = workspace_root().join("maps");
    let maps_dir_str = maps_dir.display().to_string();

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 222,
            "map_id": "campaign_m01_dividing_river",
            "maps_dir": maps_dir_str,
            "mods_dir": core_mods_dir(),
            "team_count": 4,
            "human_teams": [0, 3],
            "enable_ai_opponents": true
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 2, "stop_on_winner": false }),
    )?;
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": valid_path.display().to_string() }),
    )?;

    let base_save = MatchSave::load_from_path(&valid_path)?;
    let restored_world = base_save
        .restore_world_with_assets_dir(Some(&maps_dir), Some(Path::new(&core_mods_dir())))?;
    assert!(
        restored_world.scenario_ai_disabled_for(PlayerId(3)),
        "Dividing River must mark P3 as scenario AI-disabled"
    );
    assert!(
        !restored_world.scenario_ai_disabled_for(PlayerId(0)),
        "Dividing River must leave P0 eligible (not scenario AI-disabled)"
    );
    let active_ids: Vec<PlayerId> = restored_world
        .active_ai_actors()
        .into_iter()
        .map(|a| a.player)
        .collect();
    assert_eq!(active_ids, vec![PlayerId(1), PlayerId(2)]);

    let p3_team = base_save
        .replay
        .header
        .config
        .players
        .iter()
        .find(|s| s.id == PlayerId(3))
        .ok_or("P3 slot")?
        .team;
    let p3_blob = AiCommander::new(p3_team, PlayerId(3))
        .with_difficulty(AiDifficulty::Medium)
        .to_state_bytes()
        .map_err(|e| format!("serialize P3 commander: {e}"))?;
    let mut disabled_save = base_save.clone();
    disabled_save
        .ai_commander_states
        .push((PlayerId(3), p3_blob));
    disabled_save.save_to_path(&disabled_p3_path)?;

    let rejected = call_rpc(
        &mut server,
        "tools/call",
        &json!({
            "name": "load_match",
            "arguments": {
                "path": disabled_p3_path.display().to_string(),
                "maps_dir": maps_dir_str,
                "mods_dir": core_mods_dir(),
                "enable_ai_opponents": true
            }
        }),
    )?;
    assert!(
        rejected.get("error").is_some(),
        "MCP load_match must reject identity-correct commander blob for scenario-disabled human seat P3: {rejected}"
    );
    let err_msg = rejected["error"]["message"].as_str().unwrap_or("");
    assert!(
        err_msg.contains("scenario-disabled player 3"),
        "expected scenario-disabled player 3 error, got: {err_msg}"
    );
    // Live match state remains completely intact after failed load.
    let live_inspect = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    assert_eq!(live_inspect["tick"], 3);

    // Control 1: Unmodified valid Dividing River save loads and re-saves with only active actors [1, 2].
    let loaded_ok = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": valid_path.display().to_string(),
            "maps_dir": maps_dir_str,
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": true
        }),
    )?;
    let loaded_mid = loaded_ok["match_id"]
        .as_str()
        .ok_or("loaded_mid")?
        .to_owned();
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": loaded_mid, "path": resave_path.display().to_string() }),
    )?;
    let resaved = MatchSave::load_from_path(&resave_path)?;
    let resaved_ids: Vec<PlayerId> = resaved
        .ai_commander_states
        .iter()
        .map(|(pid, _)| *pid)
        .collect();
    assert_eq!(resaved_ids, vec![PlayerId(1), PlayerId(2)]);

    // Control 2: Eligible non-disabled human seat takeover (P0) remains accepted.
    let p0_team = base_save
        .replay
        .header
        .config
        .players
        .iter()
        .find(|s| s.id == PlayerId(0))
        .ok_or("P0 slot")?
        .team;
    let p0_blob = AiCommander::new(p0_team, PlayerId(0))
        .with_difficulty(AiDifficulty::Hard)
        .to_state_bytes()
        .map_err(|e| format!("serialize P0 takeover commander: {e}"))?;
    let mut takeover_save = base_save;
    takeover_save
        .ai_commander_states
        .push((PlayerId(0), p0_blob));
    takeover_save.save_to_path(&takeover_p0_path)?;
    let loaded_takeover = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": takeover_p0_path.display().to_string(),
            "maps_dir": maps_dir_str,
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": true
        }),
    )?;
    assert_eq!(loaded_takeover["tick"], 3);
    Ok(())
}
