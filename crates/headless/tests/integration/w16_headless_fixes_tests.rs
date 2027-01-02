//! Wave 16 Stage 16C `rw-headless` regression test suite.
//!
//! Covers every verified `crates/headless/**` finding from audit `#429` and Stage 16A/16B sync:
//! 1. **P0**: `ModularSlotAction` + all 8 Wave 15 `Sandbox*` commands + all 11 `PingKind` variants
//!    record into `.rwr`/`.rws` with 100% bit-identical `save_match` -> `load_match` -> `verify_replay`.
//! 2. **P1**: `maps_dir` and `mods_dir` confinement via `paths::confine_read_dir` across all 5 MCP
//!    tools (`inspect_catalog`, `create_match`, `load_match`, `verify_replay`, `validate_assets`).
//! 3. **P1**: All 5 MCP `FoW` & `respect_fog` leaks (dead fogged enemy killer fail-closed, visible
//!    enemy `stance` redaction, `suggest_build_tile` requiring explicit `team` under `respect_fog`,
//!    `issue_commands` rejecting sandbox cheats under `respect_fog`, plus `FogMode::Regular` +
//!    `revealed_map: true` end-to-end).
//! 4. **P2**: `save_match`/`load_match` persisting `ai_difficulties`, `shared_control`, and
//!    `is_sandbox`; `inspect_map` 2v2 allied spawn teams; `suggest_build_tile` OOB vs fog priority;
//!    modded `max_module_slots` (`1..=5`) pre-validation; and `mod_cli` 64-byte cap, dotdir skip,
//!    depth cap, and RAII temp-dir cleanup.

use std::error::Error;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rw_headless::{McpServer, mod_cli, run_mod_check, run_mod_init};
use rw_types::{
    ModularSlotAction, ModularSlotKind, PlayerCommand, PlayerId, StampedCommand, Tick, UnitId,
};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> TestResult<Self> {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rw_w16_headless_{tag}_{}_{seq}",
            std::process::id()
        ));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

fn copy_dir_plain(src: &Path, dst: &Path) -> TestResult {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_plain(&src_path, &dst_path)?;
        } else if entry.file_type()?.is_file() {
            let _ = fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

fn call_rpc(server: &mut McpServer, method: &str, params: &Value) -> TestResult<Value> {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params
    });
    let mut input = serde_json::to_string(&req)?;
    input.push('\n');
    let mut out = Vec::new();
    server.serve_stdio(Cursor::new(input.as_bytes()), &mut out)?;
    let resp_str = String::from_utf8(out)?;
    Ok(serde_json::from_str(resp_str.trim())?)
}

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    let resp = call_rpc(
        server,
        "tools/call",
        &json!({ "name": name, "arguments": arguments }),
    )?;
    if let Some(err) = resp.get("error") {
        return Err(format!("tool '{name}' returned RPC error: {err}").into());
    }
    Ok(resp["result"]["structuredContent"].clone())
}

fn call_tool_err(
    server: &mut McpServer,
    name: &str,
    arguments: &Value,
) -> TestResult<(i64, String)> {
    let resp = call_rpc(
        server,
        "tools/call",
        &json!({ "name": name, "arguments": arguments }),
    )?;
    let code = resp["error"]["code"]
        .as_i64()
        .ok_or_else(|| format!("expected JSON-RPC error from '{name}', got: {resp}"))?;
    let msg = resp["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    Ok((code, msg))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end bit-identity test exercising ModularSlotAction, all 8 Wave 15 Sandbox commands, all 11 PingKinds, save_match, load_match, and verify_replay"
)]
fn w16_p0_modular_slot_all_8_sandbox_and_all_11_pings_save_load_verify_replay_bit_identical()
-> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let tmp = TempDirGuard::new("p0_replay_all9")?;
    let rwr_path = tmp.path().join("all9_and_11_pings.rwr");
    let rws_path = tmp.path().join("all9_and_11_pings.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 16101,
            "test_flat_map": true, "map_id": "w16_p0_replay_arena",
            "mods_dir": mods_dir,
            "game_mode": "sandbox",
            "fog_mode": "los",
            "starting_credits": 200_000,
            "spawn_starting_units": false,
            "enable_ai_opponents": true,
            "ai_difficulty": "Hard",
            "export_replay_path": rwr_path.display().to_string()
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Seed Modular Spider, tanks, and factory.
    let seed_issue = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": 16.0, "y": 16.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 22.0, "y": 16.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 28.0, "y": 16.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "land_factory_t1", "x": 36.0, "y": 36.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "command_center", "x": 52.0, "y": 52.0, "count": 1 }
            ]
        }),
    )?;
    assert_eq!(seed_issue["accepted_count"], 5);
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;

    let st0 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let units0 = st0["units"].as_array().ok_or("units0")?;
    let spider_val = units0
        .iter()
        .find(|u| u["code_name"] == "core:modular_spider")
        .ok_or("modular_spider")?["id"]
        .clone();
    let spider_uid = UnitId::new(
        u32::try_from(spider_val["index"].as_u64().ok_or("spider index")?)?,
        u32::try_from(spider_val["generation"].as_u64().ok_or("spider gen")?)?,
    );
    let factory_val = units0
        .iter()
        .find(|u| u["code_name"] == "core:land_factory_t1")
        .ok_or("land_factory_t1")?["id"]
        .clone();

    // Exercise ALL 11 PingKind variants + shorthand modular_slot_action + canonical PlayerCommand::ModularSlotAction
    // + all 8 Wave 15 Sandbox* shorthands!
    let all_11_pings = [
        "Alert", "Attack", "Defend", "Build", "Upgrade", "Ok", "No", "Happy", "Sad", "Retreat",
        "Nuke",
    ];
    let mut batch: Vec<Value> = all_11_pings
        .iter()
        .enumerate()
        .map(|(i, kind)| {
            let offset = f64::from(u32::try_from(i).unwrap_or(0));
            json!({
                "type": "team_ping",
                "player": 0,
                "x": 10.0 + offset,
                "y": 10.0,
                "kind": kind
            })
        })
        .collect();
    batch.push(json!({
        "type": "modular_slot_action",
        "player": 0,
        "spider": spider_val,
        "slot_index": 0,
        "action": "install:small_gun"
    }));
    batch.push(serde_json::to_value(StampedCommand {
        tick: Tick(2),
        player: PlayerId(0),
        sequence: 900,
        command: PlayerCommand::ModularSlotAction {
            unit: spider_uid,
            slot_index: 1,
            action: ModularSlotAction::Install(ModularSlotKind::Fabricator),
        },
    })?);
    batch.push(json!({ "type": "queue_unit", "player": 0, "factory": factory_val, "unit_type": "tank", "count": 1 }));
    batch.push(json!({ "type": "sandbox_clone_at", "x": 22.0, "y": 16.0, "count": 1 }));
    batch.push(json!({ "type": "sandbox_set_unit_team_at", "x": 28.0, "y": 16.0, "radius": 1.5, "new_team": 1 }));
    batch.push(json!({ "type": "sandbox_set_invincible", "team": 0, "enabled": true }));
    batch.push(json!({ "type": "sandbox_set_freeze_ai", "team": 1, "ticks": 300 }));

    let batch1 = call_tool(
        &mut server,
        "issue_commands",
        &json!({ "match_id": match_id, "commands": batch }),
    )?;
    assert_eq!(
        batch1["rejected_count"], 0,
        "all 11 pings + modular + sandbox commands must be accepted: {batch1}"
    );

    let step1 = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 5, "stop_on_winner": false }),
    )?;
    let emitted_pings: Vec<&str> = step1["events"]["pings"]
        .as_array()
        .ok_or("pings")?
        .iter()
        .filter_map(|p| p["kind"].as_str())
        .collect();
    for expected_ping in all_11_pings {
        assert!(
            emitted_pings.contains(&expected_ping),
            "missing emitted PingKind '{expected_ping}' in {emitted_pings:?}"
        );
    }

    // Under B02, an unfinished SmallGun slot admits its own upgrade (small_gun_t2), while
    // a mismatched upgrade branch (gun_turret_t2) must still be rejected as invalid_module_upgrade.
    let preparing = call_tool(
        &mut server,
        "issue_commands",
        &json!({"match_id":match_id,"commands":[
            {"type":"modular_slot_action","player":0,"spider":spider_val,"slot_index":0,"action":"upgrade:gun_turret_t2"},
            {"type":"sandbox_finish_queue_at","x":16,"y":16,"radius":3}
        ]}),
    )?;
    assert_eq!(preparing["rejected"][0]["code"], "invalid_module_upgrade");
    assert_eq!(preparing["accepted_count"], 1);
    call_tool(
        &mut server,
        "step_ticks",
        &json!({"match_id":match_id,"ticks":1}),
    )?;

    // Issue upgrade + finish_queue_at + drop_nuke + kill_at + delete_at!
    let batch2 = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "spider": spider_val, "slot_index": 0, "action": "upgrade:small_gun_t2" },
                { "type": "sandbox_finish_queue_at", "x": 36.0, "y": 36.0, "radius": 3.0 },
                { "type": "sandbox_drop_nuke", "x": 22.0, "y": 16.0, "team": 1 },
                { "type": "sandbox_kill_at", "x": 28.0, "y": 16.0, "radius": 2.0 },
                { "type": "sandbox_delete_at", "x": 36.0, "y": 36.0, "radius": 2.0 }
            ]
        }),
    )?;
    assert_eq!(batch2["rejected_count"], 0, "{batch2}");

    let step2 = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 25, "stop_on_winner": false }),
    )?;
    let final_overall = step2["checksums"]["overall"]
        .as_str()
        .ok_or("overall checksum")?
        .to_owned();

    // 1. save_match -> load_match MUST restore bit-identical checksum!
    let saved = call_tool(
        &mut server,
        "save_match",
        &json!({
            "match_id": match_id,
            "path": rws_path.display().to_string(),
            "save_name": "w16_all9"
        }),
    )?;
    assert_eq!(saved["overall_checksum_hex"], final_overall);

    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": rws_path.display().to_string(),
            "mods_dir": mods_dir
        }),
    )?;
    assert_eq!(
        loaded["checksums"]["overall"],
        Value::String(final_overall.clone()),
        "load_match must reproduce bit-identical checksum after ModularSlotAction + all 8 Sandbox* commands"
    );

    // 2. verify_replay(match_id) AND verify_replay(path) MUST both pass with zero desync!
    let verify_live = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(
        verify_live["passed"], true,
        "live verify_replay: {verify_live}"
    );
    assert_eq!(verify_live["actual_checksum_hex"], final_overall);
    assert!(verify_live["desync"].is_null());

    let verify_disk = call_tool(
        &mut server,
        "verify_replay",
        &json!({
            "path": rwr_path.display().to_string(),
            "mods_dir": mods_dir
        }),
    )?;
    assert_eq!(
        verify_disk["passed"], true,
        "disk verify_replay: {verify_disk}"
    );
    assert_eq!(verify_disk["actual_checksum_hex"], final_overall);
    assert!(verify_disk["desync"].is_null());

    Ok(())
}

#[test]
fn w16_p1_maps_dir_and_mods_dir_confined_across_all_five_mcp_tools() -> TestResult {
    let tmp = TempDirGuard::new("p1_dir_confinement")?;
    let rws_path = tmp.path().join("valid.rws");
    let rwr_path = tmp.path().join("valid.rwr");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 16102,
            "test_flat_map": true, "map_id": "confine_dir_flat",
            "export_replay_path": rwr_path.display().to_string()
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": match_id, "path": rws_path.display().to_string() }),
    )?;

    let mut bad_dirs: Vec<String> = vec![String::from("../../etc")];
    #[cfg(unix)]
    {
        bad_dirs.push(String::from("/etc"));
        bad_dirs.push(String::from("/etc/rw_w16_nonexistent_dir_probe"));
        let sym = tmp.path().join("symlink_to_etc");
        std::os::unix::fs::symlink("/etc", &sym)?;
        bad_dirs.push(sym.display().to_string());
    }
    #[cfg(windows)]
    {
        bad_dirs.push(String::from(r"C:\Windows"));
    }

    for bad in &bad_dirs {
        // 1. inspect_catalog
        for args in [
            json!({ "maps_dir": bad }),
            json!({ "mods_dir": bad }),
            json!({ "include_maps": false, "maps_dir": bad }),
        ] {
            let (code, _) = call_tool_err(&mut server, "inspect_catalog", &args)?;
            assert_eq!(code, -32602, "inspect_catalog must reject {args}");
        }

        // 2. create_match
        let (code, _) = call_tool_err(
            &mut server,
            "create_match",
            &json!({ "seed": 16103, "mods_dir": bad }),
        )?;
        assert_eq!(code, -32602, "create_match must reject mods_dir={bad}");

        // 3. load_match
        for args in [
            json!({ "path": rws_path.display().to_string(), "maps_dir": bad }),
            json!({ "path": rws_path.display().to_string(), "mods_dir": bad }),
        ] {
            let (code, _) = call_tool_err(&mut server, "load_match", &args)?;
            assert_eq!(code, -32602, "load_match must reject {args}");
        }

        // 4. verify_replay (both path and match_id forms)
        for args in [
            json!({ "path": rwr_path.display().to_string(), "maps_dir": bad }),
            json!({ "path": rwr_path.display().to_string(), "mods_dir": bad }),
            json!({ "match_id": match_id, "maps_dir": bad }),
            json!({ "match_id": match_id, "mods_dir": bad }),
        ] {
            let (code, _) = call_tool_err(&mut server, "verify_replay", &args)?;
            assert_eq!(code, -32602, "verify_replay must reject {args}");
        }

        // 5. validate_assets
        for args in [
            json!({ "check_maps": true, "check_mods": false, "maps_dir": bad }),
            json!({ "check_maps": false, "check_mods": true, "mods_dir": bad }),
            json!({ "check_maps": false, "check_mods": true, "maps_dir": bad }),
        ] {
            let (code, _) = call_tool_err(&mut server, "validate_assets", &args)?;
            assert_eq!(code, -32602, "validate_assets must reject {args}");
        }
    }

    // Confirm no directory-existence oracle on out-of-root paths (existing `/etc` and nonexistent
    // `/etc/rw_w16_nonexistent_dir_probe` both fail with confinement before `.is_dir()`).
    #[cfg(unix)]
    {
        let (_, msg_existing) = call_tool_err(
            &mut server,
            "inspect_catalog",
            &json!({ "maps_dir": "/etc" }),
        )?;
        let (_, msg_missing) = call_tool_err(
            &mut server,
            "inspect_catalog",
            &json!({ "maps_dir": "/etc/rw_w16_nonexistent_dir_probe" }),
        )?;
        assert!(msg_existing.contains("outside allowed"), "{msg_existing}");
        assert!(msg_missing.contains("outside allowed"), "{msg_missing}");
    }

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies dead enemy killer fail-closed, visible enemy stance redaction, suggest_build_tile team requirement, and sandbox rejection under respect_fog"
)]
fn w16_p1_fow_dead_enemy_killer_stance_redaction_suggest_build_tile_team_and_sandbox_rejection()
-> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    // --- Part A: Dead fogged enemy killer MUST fail closed (`killer: null`) under respect_fog ---
    // Run two identical matches (one stepped with respect_fog: true, one omniscient control) so
    // we prove `ev.killer` really was `Some(enemy_artillery)` and was redacted when artillery died
    // before its shell landed.
    let run_dead_killer_scenario = |step_respect_fog: bool| -> TestResult<Value> {
        let mut srv = McpServer::new();
        let created = call_tool(
            &mut srv,
            "create_match",
            &json!({
                "seed": 16201,
                "test_flat_map": true, "map_id": "dead_killer_arena",
                "mods_dir": mods_dir,
                "fog_mode": "los",
                "spawn_starting_units": false
            }),
        )?;
        let mid = created["match_id"].as_str().ok_or("mid")?.to_owned();
        // Team 1 artillery at (12, 12) faces East (+x) toward Team 0 tank at (28, 12) (16t away,
        // strictly beyond tank's 14t sight -> fogged from Team 0!). Reveal fog for Team 1 ONLY so
        // artillery can target Team 0 tank immediately while remaining hidden from Team 0.
        let _ = call_tool(
            &mut srv,
            "issue_commands",
            &json!({
                "match_id": mid,
                "commands": [
                    { "type": "sandbox_reveal_fog", "team": 1, "enabled": true },
                    { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 28.0, "y": 12.0, "count": 1 },
                    { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "artillery", "x": 12.0, "y": 12.0, "count": 1 }
                ]
            }),
        )?;
        let _ = call_tool(
            &mut srv,
            "step_ticks",
            &json!({ "match_id": mid, "ticks": 2, "stop_on_winner": false }),
        )?;
        let omni = call_tool(
            &mut srv,
            "inspect_state",
            &json!({ "match_id": mid, "respect_fog": false }),
        )?;
        let units = omni["units"].as_array().ok_or("units")?;
        let t0_tank = units.iter().find(|u| u["team"] == 0).ok_or("t0 tank")?["id"].clone();
        let t1_arty = units.iter().find(|u| u["team"] == 1).ok_or("t1 arty")?["id"].clone();

        // Set Team 0 tank HP=1 and order fogged Team 1 artillery to fire at it.
        let _ = call_tool(
            &mut srv,
            "issue_commands",
            &json!({
                "match_id": mid,
                "commands": [
                    { "type": "sandbox_set_health", "unit": t0_tank, "hp": 1 },
                    { "type": "attack_target", "player": 1, "units": [t1_arty], "target": t0_tank }
                ]
            }),
        )?;
        // Step tick-by-tick until the artillery projectile is in flight, then destroy the artillery
        // BEFORE the shell impacts so `world.unit(killer)` is `None` on impact!
        let mut launched = false;
        for _ in 0..60 {
            let _ = call_tool(
                &mut srv,
                "step_ticks",
                &json!({ "match_id": mid, "ticks": 1, "stop_on_winner": false }),
            )?;
            let st = call_tool(
                &mut srv,
                "inspect_state",
                &json!({ "match_id": mid, "respect_fog": false }),
            )?;
            if st["threat_stats"]["active_projectiles"]
                .as_u64()
                .unwrap_or(0)
                > 0
            {
                launched = true;
                break;
            }
        }
        assert!(launched, "fogged Team 1 artillery must launch a shell");

        // Destroy the fogged artillery while its shell is mid-air.
        let _ = call_tool(
            &mut srv,
            "issue_commands",
            &json!({
                "match_id": mid,
                "commands": [
                    { "type": "sandbox_destroy_unit", "unit": t1_arty }
                ]
            }),
        )?;

        let step_args = if step_respect_fog {
            json!({ "match_id": mid, "ticks": 90, "team": 0, "respect_fog": true, "stop_on_winner": false })
        } else {
            json!({ "match_id": mid, "ticks": 90, "respect_fog": false, "stop_on_winner": false })
        };
        let step_res = call_tool(&mut srv, "step_ticks", &step_args)?;
        let death = step_res["events"]["units_destroyed"]
            .as_array()
            .ok_or("units_destroyed")?
            .iter()
            .find(|d| d["team"] == 0)
            .cloned()
            .ok_or("Team 0 tank must die from in-flight shell")?;
        Ok(death)
    };

    let omni_death = run_dead_killer_scenario(false)?;
    assert!(
        omni_death["killer"].is_object(),
        "omniscient control must record dead artillery killer handle: {omni_death}"
    );
    let fog_death = run_dead_killer_scenario(true)?;
    assert!(
        fog_death["killer"].is_null(),
        "respect_fog: true MUST fail closed (`killer: null`) when fogged enemy killer is dead: {fog_death}"
    );

    // --- Part B: Visible enemy `stance` redaction + `suggest_build_tile` explicit team requirement
    //             + `issue_commands(respect_fog: true)` rejects all sandbox cheats ---
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 16202,
            "test_flat_map": true, "map_id": "fow_stance_and_sandbox",
            "mods_dir": mods_dir,
            "fog_mode": "los",
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 16.0, "y": 16.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 20.0, "y": 16.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 54.0, "y": 54.0, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;

    let omni_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let omni_units = omni_state["units"].as_array().ok_or("omni units")?;
    let t0_tank = omni_units
        .iter()
        .find(|u| u["team"] == 0)
        .ok_or("t0_tank")?["id"]
        .clone();
    let t1_vis_tank = omni_units
        .iter()
        .find(|u| u["team"] == 1 && u["x"].as_f64().unwrap_or(0.0) < 30.0)
        .ok_or("t1_vis_tank")?["id"]
        .clone();
    let t1_fog_tank = omni_units
        .iter()
        .find(|u| u["team"] == 1 && u["x"].as_f64().unwrap_or(0.0) > 40.0)
        .ok_or("t1_fog_tank")?["id"]
        .clone();

    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "set_stance", "player": 0, "units": [t0_tank], "stance": "HoldFire" },
                { "type": "set_stance", "player": 1, "units": [t1_vis_tank], "stance": "Scout" }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;

    // Visible enemy `stance` MUST be null under `respect_fog: true`, while friendly stance is visible!
    let fog_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let fog_units = fog_state["units"].as_array().ok_or("fog units")?;
    let fog_t0 = fog_units.iter().find(|u| u["team"] == 0).ok_or("fog t0")?;
    let fog_t1 = fog_units
        .iter()
        .find(|u| u["team"] == 1)
        .ok_or("fog t1 visible enemy")?;
    assert_eq!(fog_t0["stance"], "HoldFire");
    assert!(
        fog_t1["stance"].is_null(),
        "visible enemy stance MUST be redacted to null under respect_fog: {fog_t1}"
    );

    // `suggest_build_tile` with `respect_fog: true` and OMITTED `team` MUST return -32602!
    let (code, msg) = call_tool_err(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "structure": "land_factory",
            "respect_fog": true
        }),
    )?;
    assert_eq!(code, -32602);
    assert!(
        msg.contains("explicit 'team'"),
        "expected explicit team error from suggest_build_tile, got: {msg}"
    );

    // `issue_commands(respect_fog: true)` MUST reject ALL sandbox cheat commands AND prevent
    // fogged UnitId probing or batch spawn-flag poisoning!
    let bogus_id = json!({ "index": 9999, "generation": 1 });
    let fog_cheat_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": true,
            "commands": [
                { "type": "sandbox_destroy_unit", "unit": t1_fog_tank },
                { "type": "sandbox_destroy_unit", "unit": bogus_id },
                { "type": "sandbox_set_health", "unit": t1_fog_tank, "hp": 1 },
                { "type": "sandbox_grant_credits", "team": 0, "delta": 99999 },
                { "type": "sandbox_reveal_fog", "team": 0, "enabled": true },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 16.0, "y": 16.0, "count": 1 },
                { "type": "sandbox_kill_at", "x": 54.0, "y": 54.0, "radius": 3.0 },
                { "type": "sandbox_drop_nuke", "x": 54.0, "y": 54.0, "team": 0 },
                { "type": "attack_target", "player": 0, "units": [t0_tank], "target": t1_fog_tank }
            ]
        }),
    )?;
    assert_eq!(
        fog_cheat_res["accepted_count"], 0,
        "no sandbox cheat or fogged attack_target may be accepted under respect_fog: {fog_cheat_res}"
    );
    let rejected = fog_cheat_res["rejected"].as_array().ok_or("rejected")?;
    assert_eq!(rejected.len(), 9);
    for rej in &rejected[..8] {
        assert_eq!(
            rej["code"], "sandbox_forbidden_under_fog",
            "sandbox command must be rejected with sandbox_forbidden_under_fog: {rej}"
        );
    }
    // Index 8 (`attack_target` after rejected `sandbox_spawn_unit`) must STILL be rejected as
    // `unknown_unit_id`, proving rejected spawn never poisoned `earliest_pending_spawn`!
    assert_eq!(rejected[8]["code"], "unknown_unit_id");

    Ok(())
}

#[test]
fn w16_p2_save_load_preserves_ai_difficulties_shared_control_and_is_sandbox() -> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let tmp = TempDirGuard::new("p2_save_metadata")?;
    let save1_path = tmp.path().join("meta1.rws");
    let save2_path = tmp.path().join("meta2.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 16301,
            "map_id": "sandstorm_basin",
            "mods_dir": mods_dir,
            "team_count": 4,
            "alliances": "2v2",
            "game_mode": "sandbox",
            "shared_control": true,
            "human_teams": [0],
            "enable_ai_opponents": true,
            "ai_difficulties": {
                "1": "Easy",
                "2": "Hard",
                "3": "Impossible"
            }
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    assert_eq!(created["shared_control"], true);
    assert_eq!(created["is_sandbox"], true);
    assert_eq!(created["ai_difficulties"]["1"], "Easy");
    assert_eq!(created["ai_difficulties"]["2"], "Hard");
    assert_eq!(created["ai_difficulties"]["3"], "Impossible");

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 15, "stop_on_winner": false }),
    )?;
    let saved1 = call_tool(
        &mut server,
        "save_match",
        &json!({
            "match_id": match_id,
            "path": save1_path.display().to_string()
        }),
    )?;
    assert_eq!(saved1["shared_control"], true);
    assert_eq!(saved1["is_sandbox"], true);

    // Reload WITHOUT passing `ai_difficulty` or `ai_difficulties`: MUST restore exact saved tiers!
    let loaded1 = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save1_path.display().to_string(),
            "mods_dir": mods_dir,
            "enable_ai_opponents": true
        }),
    )?;
    assert_eq!(loaded1["shared_control"], true);
    assert_eq!(loaded1["is_sandbox"], true);
    assert_eq!(loaded1["ai_difficulties"]["1"], "Easy");
    assert_eq!(loaded1["ai_difficulties"]["2"], "Hard");
    assert_eq!(loaded1["ai_difficulties"]["3"], "Impossible");

    // Re-save the loaded match and reload again to confirm lossless multi-hop persistence!
    let resumed_id = loaded1["match_id"].as_str().ok_or("resumed_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({
            "match_id": resumed_id,
            "path": save2_path.display().to_string()
        }),
    )?;
    let loaded2 = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save2_path.display().to_string(),
            "mods_dir": mods_dir,
            "enable_ai_opponents": true
        }),
    )?;
    assert_eq!(loaded2["shared_control"], true);
    assert_eq!(loaded2["is_sandbox"], true);
    assert_eq!(loaded2["ai_difficulties"]["1"], "Easy");
    assert_eq!(loaded2["ai_difficulties"]["2"], "Hard");
    assert_eq!(loaded2["ai_difficulties"]["3"], "Impossible");

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 2v2 inspect_map spawn teams, suggest_build_tile OOB vs fog, and modded 2-slot max_module_slots end-to-end"
)]
fn w16_p2_inspect_map_2v2_teams_suggest_build_tile_oob_vs_fog_and_modded_max_module_slots()
-> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    // 1. `inspect_map` reports actual `players[idx].team.0` on allied 2v2 spawns (NOT raw idx).
    let created_2v2 = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 16302,
            "map_id": "volcanic_caldera",
            "mods_dir": mods_dir,
            "team_count": 4,
            "alliances": "2v2"
        }),
    )?;
    let mid_2v2 = created_2v2["match_id"]
        .as_str()
        .ok_or("mid_2v2")?
        .to_owned();
    let map_info = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": mid_2v2, "respect_fog": false, "include_terrain": false }),
    )?;
    let spawns = map_info["spawns"].as_array().ok_or("spawns")?;
    assert!(spawns.len() >= 4, "volcanic_caldera must have >= 4 spawns");
    let first_four_teams: Vec<i64> = spawns[..4]
        .iter()
        .filter_map(|s| s["team"].as_i64())
        .collect();
    assert_eq!(
        first_four_teams,
        vec![0, 0, 1, 1],
        "2v2 allied spawns must report actual player teams [0, 0, 1, 1], got {first_four_teams:?}"
    );

    // 2. `suggest_build_tile` reports OOB candidate tiles as `"out_of_bounds"` even under `respect_fog: true`.
    for (tx, ty) in [(-1, -1), (999, 999)] {
        let oob = call_tool(
            &mut server,
            "suggest_build_tile",
            &json!({
                "match_id": mid_2v2,
                "team": 0,
                "structure": "land_factory",
                "tile_x": tx,
                "tile_y": ty,
                "respect_fog": true
            }),
        )?;
        assert_eq!(oob["candidate"]["valid"], false);
        assert_eq!(
            oob["candidate"]["code"], "out_of_bounds",
            "OOB tile ({tx}, {ty}) under respect_fog must report out_of_bounds, got: {oob}"
        );
    }

    // 3. Modded unit with `max_module_slots = 2` validates slot_index against `2` (NOT hardcoded `6`)!
    let tmp = TempDirGuard::new("p2_modded_slots")?;
    let temp_mods = tmp.path().join("mods");
    copy_dir_plain(&root.join("mods").join("core"), &temp_mods.join("core"))?;
    let slot_mod = temp_mods.join("mini_modular");
    fs::create_dir_all(slot_mod.join("data").join("units"))?;
    fs::write(
        slot_mod.join("mod.toml"),
        r#"id = "mini_modular"
name = "Mini Modular Spider Test"
version = "0.1.0"
description = "Defines a 2-slot modular walker."
author = "RW Tests"

[dependencies]
core = "^1.0.0"
"#,
    )?;
    fs::write(
        slot_mod.join("data").join("units").join("mini_walker.toml"),
        r#"[[units]]
code_name = "mini_walker"
display_name = "Mini 2-Slot Modular Walker"
move_domain = "land"
max_hp = 4000
cost_credits = 5000
build_time_seconds = 10.0
move_speed = 1.0
turn_rate_deg_per_sec = 120.0
radius = 1.2
sight_range = 16.0
max_module_slots = 2
[units.module_weapons]
small_gun = "core:modular_small_gun"
"#,
    )?;

    let created_mod = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 16303,
            "test_flat_map": true, "map_id": "mini_slot_arena",
            "mods_dir": temp_mods.display().to_string(),
            "starting_credits": 50_000,
            "spawn_starting_units": false
        }),
    )?;
    let mid_mod = created_mod["match_id"]
        .as_str()
        .ok_or("mid_mod")?
        .to_owned();
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid_mod,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "mini_modular:mini_walker", "x": 20.0, "y": 20.0, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid_mod, "ticks": 2, "stop_on_winner": false }),
    )?;

    let st_mod = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid_mod, "respect_fog": false }),
    )?;
    let walker = st_mod["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["code_name"] == "mini_modular:mini_walker")
        .ok_or("mini_walker")?;
    assert_eq!(
        walker["modular_slots"].as_array().map(Vec::len),
        Some(2),
        "inspect_state must serialize exact max_module_slots (2): {walker}"
    );
    let walker_id = walker["id"].clone();

    let slot_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid_mod,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "spider": walker_id, "slot_index": 1, "action": "install:small_gun" },
                { "type": "modular_slot_action", "player": 0, "spider": walker_id, "slot_index": 2, "action": "install:small_gun" },
                { "type": "modular_slot_action", "player": 0, "spider": walker_id, "slot_index": 5, "action": "install:small_gun" }
            ]
        }),
    )?;
    assert_eq!(slot_res["accepted_count"], 1, "{slot_res}");
    assert_eq!(slot_res["rejected_count"], 2, "{slot_res}");
    let rejs = slot_res["rejected"].as_array().ok_or("rejected")?;
    assert_eq!(rejs[0]["code"], "invalid_slot_index");
    assert_eq!(rejs[1]["code"], "invalid_slot_index");

    Ok(())
}

#[test]
fn w16_p2_mod_cli_64_byte_cap_dotdir_skip_depth_cap_and_raii_cleanup() -> TestResult {
    let tmp = TempDirGuard::new("p2_mod_cli")?;

    // 1. `normalize_mod_id` enforces the 64-byte cap so `mod-init` NEVER scaffolds an uncheckable mod.
    let id_64 = "a".repeat(64);
    let id_65 = "a".repeat(65);
    assert_eq!(mod_cli::normalize_mod_id(&id_64)?, id_64);
    assert!(
        mod_cli::normalize_mod_id(&id_65).is_err(),
        "65-byte mod id must be rejected by normalize_mod_id"
    );
    let overlong_dir = tmp.path().join("overlong_mod");
    assert!(
        run_mod_init(&overlong_dir, Some(&id_65)).is_err(),
        "run_mod_init must reject 65-byte --id"
    );
    assert!(
        !overlong_dir.join("mod.toml").exists(),
        "failed run_mod_init must not scaffold mod.toml"
    );

    // 2. Valid scaffolded mod with `.git/` (even containing a symlink inside `.git/`!) and `.DS_Store`
    //    MUST pass `run_mod_check` because dotfiles/dotdirs are skipped during staging.
    let git_mod_dir = tmp.path().join("git_starter");
    let init_rep = run_mod_init(&git_mod_dir, Some("git_starter_pack"))?;
    assert_eq!(init_rep.mod_id, "git_starter_pack");
    fs::create_dir_all(git_mod_dir.join(".git").join("hooks"))?;
    fs::write(git_mod_dir.join(".DS_Store"), b"mac")?;
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(
            "/nonexistent_git_hook_target",
            git_mod_dir.join(".git").join("hooks").join("pre-commit"),
        )?;
    }
    let check_ok = run_mod_check(&git_mod_dir, None);
    assert!(
        check_ok.valid,
        "mod with .git/ (including dotdir symlink) and .DS_Store must pass mod-check: {check_ok:?}"
    );

    // 3. Excessive directory nesting (> 16 levels) fails cleanly AND leaks zero temp staging dirs!
    let deep_mod_dir = tmp.path().join("deep_starter");
    let _ = run_mod_init(&deep_mod_dir, Some("deep_nest_probe"))?;
    let mut deep_path = deep_mod_dir.join("extra");
    for i in 0..18 {
        deep_path = deep_path.join(format!("d{i}"));
    }
    fs::create_dir_all(&deep_path)?;
    fs::write(deep_path.join("leaf.txt"), "too deep")?;

    let stage_prefix = "rw_mod_check_deep_nest_probe_";
    let pid_needle = format!("_{}_", std::process::id());
    let count_matching_stages = || -> usize {
        fs::read_dir(std::env::temp_dir())
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                name.starts_with(stage_prefix) && name.contains(&pid_needle)
            })
            .count()
    };
    let before = count_matching_stages();
    let check_deep = run_mod_check(&deep_mod_dir, None);
    assert!(!check_deep.valid, "depth > 16 must fail mod-check");
    assert!(
        check_deep
            .errors
            .iter()
            .any(|e| e.contains("maximum depth")),
        "expected maximum depth error: {:?}",
        check_deep.errors
    );
    assert_eq!(
        count_matching_stages(),
        before,
        "RAII guard must remove temp staging directory on copy error"
    );

    Ok(())
}
