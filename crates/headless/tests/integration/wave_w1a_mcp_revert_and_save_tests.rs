//! Wave W1A headless integration tests:
//! - I07: MCP `cancel_work_action` `"revert"` on Overclocked & Reinforced Extractors vs ordinary upgrades
//! - B01 + V07: `.rws` `MatchSave` save/load & replay round-trip mid-construction with queued work.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rw_headless::McpServer;
use rw_modding::ModLoader;
use rw_net::{MatchSave, ReplayCommand, ReplayRecorder};
use rw_sim::SimCommand;
use rw_sim::map::MapData;
use rw_sim::world::SimWorld;
use rw_types::{
    FogMode, MatchConfig, PlayerCommand, PlayerId, TeamId, TilePos, UnitTypeId, Vec2Fx,
};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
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
    server.serve_stdio(std::io::Cursor::new(input.as_bytes()), &mut out)?;
    let resp_str = String::from_utf8(out)?;
    Ok(serde_json::from_str(resp_str.trim())?)
}

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    let resp = call_rpc(
        server,
        "tools/call",
        &json!({
            "name": name,
            "arguments": arguments
        }),
    )?;
    if let Some(err) = resp.get("error") {
        return Err(format!("tool '{name}' RPC error: {err}").into());
    }
    let result = &resp["result"];
    assert_eq!(result["isError"], false, "tool '{name}' failed: {result}");
    Ok(result["structuredContent"].clone())
}

fn find_uid(reg: &rw_types::BakedRegistry, slug: &str) -> UnitTypeId {
    reg.units
        .iter()
        .find(|u| u.code_name == slug || u.code_name.ends_with(&format!(":{slug}")))
        .expect("core unit present")
        .id
}

#[test]
fn i07_mcp_cancel_work_action_revert_cancels_overclocked_and_reinforced_reverts_only() -> TestResult
{
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1707,
            "game_mode": "sandbox",
            "starting_credits": 100_000,
            "fog_mode": "none",
            "team_count": 2
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("missing match_id")?;

    // Spawn Overclocked Extractor, Reinforced Extractor, and ordinary T2 Extractor on team 0.
    let spawn = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "extractor_overclocked", "x": 20.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "extractor_reinforced", "x": 24.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "extractor_t2", "x": 28.0, "y": 20.0 }
            ]
        }),
    )?;
    assert_eq!(spawn["rejected"].as_array().map(Vec::len), Some(0));
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1 }),
    )?;

    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "include_units": true }),
    )?;
    let find_unit = |code: &str| -> Value {
        state["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| {
                u["code_name"]
                    .as_str()
                    .is_some_and(|c| c == code || c.strip_prefix("core:") == Some(code))
            })
            .expect("spawned extractor")["id"]
            .clone()
    };
    let oc_id = find_unit("extractor_overclocked");
    let rf_id = find_unit("extractor_reinforced");
    let t2_id = find_unit("extractor_t2");

    // Queue Revert on Overclocked & Reinforced, and ordinary Upgrade(T3) on T2 Extractor.
    let queue = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "revert_structure", "structure": oc_id },
                { "type": "revert_structure", "structure": rf_id },
                { "type": "upgrade_structure", "structure": t2_id, "target_type": "extractor_t3" }
            ]
        }),
    )?;
    assert_eq!(queue["accepted"].as_array().map(Vec::len), Some(3));
    assert_eq!(queue["rejected"].as_array().map(Vec::len), Some(0));
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 5 }),
    )?;

    // Typed cancel_work_action "revert" MUST succeed on Overclocked & Reinforced and be rejected on T2!
    let cancel_oc_rf = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "cancel_work_action", "factory": oc_id, "action": "revert" },
                { "type": "cancel_work_action", "factory": rf_id, "action": "revert" },
                { "type": "cancel_work_action", "factory": t2_id, "action": "revert" }
            ]
        }),
    )?;
    assert_eq!(
        cancel_oc_rf["accepted"].as_array().map(Vec::len),
        Some(2),
        "Overclocked & Reinforced Revert cancel must be accepted: {cancel_oc_rf}"
    );
    let rejected = cancel_oc_rf["rejected"]
        .as_array()
        .ok_or("missing rejected")?;
    assert_eq!(rejected.len(), 1);
    assert_eq!(rejected[0]["code"], "nothing_to_cancel");

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1 }),
    )?;
    let after = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "include_units": true }),
    )?;
    let get_unit = |target_id: &Value| -> &Value {
        after["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| &u["id"] == target_id)
            .expect("extractor still present")
    };
    assert_eq!(
        get_unit(&oc_id)["production_queue"]
            .as_array()
            .map(Vec::len),
        Some(0)
    );
    assert_eq!(
        get_unit(&rf_id)["production_queue"]
            .as_array()
            .map(Vec::len),
        Some(0)
    );
    assert_eq!(
        get_unit(&t2_id)["production_queue"]
            .as_array()
            .map(Vec::len),
        Some(1),
        "ordinary T2->T3 upgrade must remain untouched"
    );
    Ok(())
}

#[test]
fn b01_v07_rws_save_load_mid_construction_with_queued_work_bit_identical() -> TestResult {
    let mods_dir = workspace_root().join("mods");
    let pack = ModLoader::new().load_directory(&mods_dir)?;
    let reg = Arc::new(pack.registry);

    let builder_t = find_uid(&reg, "builder");
    let lf1_t = find_uid(&reg, "land_factory_t1");
    let lf2_t = find_uid(&reg, "land_factory_t2");
    let tank_t = find_uid(&reg, "tank");
    let nuke_t = find_uid(&reg, "nuke_launcher");

    let map = MapData::flat_industrial(48, 48);
    let mut cfg = MatchConfig::default_skirmish(1_801, "w1a_save_load");
    cfg.starting_credits = 100_000;
    cfg.nukes_enabled = true;
    cfg.set_fog_mode(FogMode::None);

    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
    let mod_hashes: Vec<(String, [u8; 32])> = reg
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();
    let mut recorder = ReplayRecorder::new(
        cfg.clone(),
        map.content_hash(),
        reg.content_hash,
        mod_hashes,
        60,
    );

    let mut seq = 0_u32;
    let mut record_step = |w: &mut SimWorld, rec: &mut ReplayRecorder, cmds: &[SimCommand]| {
        let tick = w.tick();
        let rcmds: Vec<ReplayCommand> = cmds
            .iter()
            .map(|c| {
                let s = seq;
                seq = seq.saturating_add(1);
                ReplayCommand::from_sim_command(tick, PlayerId(0), s, c)
            })
            .collect();
        let ev = w.step(cmds);
        let cp = w.tick().0.is_multiple_of(60).then(|| w.checksums());
        rec.record_tick(tick, &rcmds, cp);
        ev
    };

    // Spawn two builders via SandboxSpawnUnit so every mutation is captured in the replay stream.
    let lf_tile = TilePos::new(24, 24);
    let nuke_tile = TilePos::new(34, 24);
    let lf_center = world.structure_position(lf1_t, lf_tile);
    let nuke_center = world.structure_position(nuke_t, nuke_tile);
    let ev0 = record_step(
        &mut world,
        &mut recorder,
        &[
            SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: Some(PlayerId(0)),
                unit_type: builder_t,
                pos: lf_center - Vec2Fx::from_ints(2, 0),
                count: 1,
            },
            SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: Some(PlayerId(0)),
                unit_type: builder_t,
                pos: nuke_center - Vec2Fx::from_ints(2, 0),
                count: 1,
            },
        ],
    );
    let b1 = ev0.spawned[0].unit;
    let b2 = ev0.spawned[1].unit;

    // Place real Land Factory and Nuke Launcher construction sites.
    let ev1 = record_step(
        &mut world,
        &mut recorder,
        &[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::BuildStructure {
                    builders: vec![b1],
                    structure_type: lf1_t,
                    tile: lf_tile,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::BuildStructure {
                    builders: vec![b2],
                    structure_type: nuke_t,
                    tile: nuke_tile,
                    queued: false,
                },
            },
        ],
    );
    let lf_site = ev1
        .spawned
        .iter()
        .find(|s| s.unit_type == lf1_t)
        .unwrap()
        .unit;
    let nuke_site = ev1
        .spawned
        .iter()
        .find(|s| s.unit_type == nuke_t)
        .unwrap()
        .unit;

    // Advance to ~50% construction, queue Tank + Factory T2 + Warhead while unfinished.
    for _ in 0..532 {
        record_step(&mut world, &mut recorder, &[]);
    }
    record_step(
        &mut world,
        &mut recorder,
        &[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: lf_site,
                    unit_type: tank_t,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UpgradeStructure {
                    structure: lf_site,
                    target_type: lf2_t,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueNukeMissile {
                    silo: nuke_site,
                    count: 1,
                },
            },
        ],
    );
    for _ in 0..20 {
        record_step(&mut world, &mut recorder, &[]);
    }
    assert!(world.unit(lf_site).unwrap().under_construction);
    assert!(world.unit(nuke_site).unwrap().under_construction);
    assert_eq!(
        world.unit(lf_site).unwrap().work_queue[0].progress_bits,
        (-1.0_f32).to_bits()
    );
    assert_eq!(
        world.unit(nuke_site).unwrap().work_queue[0].progress_bits,
        (-1.0_f32).to_bits()
    );

    // Capture .rws MatchSave mid-construction, round-trip through bytes, and restore!
    let save = MatchSave::capture("mid_construction_queues", &recorder, &world);
    let raw = save.to_bytes()?;
    let decoded = MatchSave::from_bytes(&raw)?;
    let mut restored = decoded.restore_world_with_hooks(Some(map), Some(Arc::clone(&reg)), None)?;
    assert_eq!(restored.checksums(), world.checksums());

    // Continue both original and restored worlds through completion, first productive update,
    // and full Tank spawn -> every tick's state and final SimChecksums must stay bit-identical!
    for _ in 0..1_200 {
        world.step_tick();
        restored.step_tick();
        if world.tick().0 == 1_035 {
            assert!(!world.unit(lf_site).unwrap().under_construction);
            assert!(!restored.unit(lf_site).unwrap().under_construction);
            assert_eq!(
                world.unit(lf_site).unwrap().work_queue[0].progress_bits,
                restored.unit(lf_site).unwrap().work_queue[0].progress_bits
            );
            assert_eq!(restored.checksums(), world.checksums());
        }
    }
    assert_eq!(restored.checksums(), world.checksums());
    assert_eq!(
        restored.player_credits(PlayerId(0)),
        world.player_credits(PlayerId(0))
    );
    Ok(())
}
