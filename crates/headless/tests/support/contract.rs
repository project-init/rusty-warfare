//! Exercise the public stdio contract, including commands that span multiple calls.
use std::fs;
use std::path::PathBuf;

use rw_net::replay::{ReplayCommand, ReplayFile};
use rw_types::PlayerCommand;
use serde_json::{Value, json};

use super::{McpHarness, TestResult, copy_mod_tree, repo_root};

struct Scratch(PathBuf);
impl Scratch {
    fn new(tag: &str) -> TestResult<Self> {
        let dir = std::env::temp_dir().join(format!("rw_contract_{tag}_{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn issue(mcp: &mut McpHarness, id: &Value, commands: Value) -> TestResult<Value> {
    let mut args = json!({"match_id":id});
    args["commands"] = commands;
    mcp.call_tool("issue_commands", &args)
}
fn step(mcp: &mut McpHarness, id: &Value, ticks: u64) -> TestResult<Value> {
    mcp.call_tool("step_ticks", &json!({"match_id":id,"ticks":ticks}))
}
fn state(mcp: &mut McpHarness, id: &Value) -> TestResult<Value> {
    mcp.call_tool("inspect_state", &json!({"match_id":id}))
}
fn unit<'a>(s: &'a Value, owner: u8, code: &str) -> TestResult<&'a Value> {
    s["units"]
        .as_array()
        .ok_or("missing units")?
        .iter()
        .find(|u| u["owner"] == owner && u["code_name"] == code)
        .ok_or_else(|| format!("missing {code} for player {owner}").into())
}
fn allies(mcp: &mut McpHarness, credits: u32, shared: bool) -> TestResult<Value> {
    Ok(mcp.call_tool(
        "create_match",
        &json!({
            "team_count":4,"alliances":[0,0,1,1],"map_id":"enclosed_island",
            "starting_credits":credits,"shared_control":shared,"game_mode":"standard_skirmish",
            "enable_ai_opponents":false,"human_teams":[0,1,2,3]
        }),
    )?["match_id"]
        .clone())
}
fn queue(owner: u8, fac: &Value) -> Value {
    json!({"type":"queue_unit","player":owner,"factory":fac,"unit_type":"builder"})
}

#[test]
fn pending_purchases_and_cancellations_use_the_factory_wallet() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    let save = Scratch::new("wallet")?;
    for shared in [false, true] {
        for first in [0, 1] {
            let id = allies(&mut mcp, 500, shared)?;
            let s = state(&mut mcp, &id)?;
            let a = &unit(&s, first, "core:command_center")?["id"];
            let b = &unit(&s, 1 - first, "core:command_center")?["id"];
            let actor = if shared { 1 - first } else { first };
            let buy = queue(actor, a);
            assert_eq!(issue(&mut mcp, &id, json!([buy]))?["accepted_count"], 1);
            let path = save.0.join("pending.rws");
            mcp.call_tool("save_match", &json!({"match_id":id,"path":path}))?;
            let resumed = mcp.call_tool("load_match", &json!({"path":path}))?;
            for current in [&id, &resumed["match_id"]] {
                let result = issue(
                    &mut mcp,
                    current,
                    json!([
                        buy,queue(1-first,b),{"type":"cancel_queue","player":actor,"factory":a},buy,buy
                    ]),
                )?;
                assert_eq!(result["accepted_count"], 3, "{result}");
                assert_eq!(result["rejected"][0]["index"], 0);
                assert_eq!(result["rejected"][1]["index"], 4);
                assert_eq!(result["rejected"][1]["code"], "insufficient_credits");
                assert_eq!(
                    step(&mut mcp, current, 1)?["events"]["commands_rejected"],
                    json!([])
                );
                let after = state(&mut mcp, current)?;
                for owner in [0, 1] {
                    assert_eq!(after["players"][usize::from(owner)]["credits"], 0);
                    assert_eq!(
                        unit(&after, owner, "core:command_center")?["production_queue"][0]["code_name"],
                        "core:builder"
                    );
                }
            }
        }
    }
    mcp.shutdown()
}

#[test]
fn control_changes_apply_in_order_and_at_dispatch() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    let id = allies(&mut mcp, 800, true)?;
    let s = mcp.call_tool(
        "inspect_state",
        &json!({"match_id":id,"team":0,"respect_fog":true}),
    )?;
    let hq = unit(&s, 1, "core:command_center")?;
    assert_eq!(hq["controllable_by"], json!([0, 1]));
    let mut future = queue(0, &hq["id"]);
    future["tick"] = json!(3);
    let res = issue(
        &mut mcp,
        &id,
        json!([
            future,{"tick":1,"sequence":3,"player":1,"command":{"SetShareOptOut":{"opt_out":true}}},
            queue(0,&hq["id"]),queue(1,&hq["id"])
        ]),
    )?;
    assert_eq!(res["accepted_count"], 3, "{res}");
    assert_eq!(res["rejected"][0]["code"], "not_owned");
    let events = step(&mut mcp, &id, 3)?;
    assert_eq!(
        events["events"]["commands_rejected"][0]["code"],
        "not_owned"
    );
    let after = state(&mut mcp, &id)?;
    assert_eq!(
        unit(&after, 1, "core:command_center")?["controllable_by"],
        json!([1])
    );
    assert_eq!(after["players"][1]["credits"], 300);
    mcp.shutdown()
}

#[test]
fn mobile_production_and_idle_lists_are_typed_and_scoped() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    let id = mcp.call_tool(
        "create_match",
        &json!({
            "map_id":"depth_charges","starting_credits":5000,"enable_ai_opponents":false
        }),
    )?["match_id"]
        .clone();
    let s = state(&mut mcp, &id)?;
    let hq = &unit(&s, 0, "core:command_center")?["id"];
    let builder = &unit(&s, 0, "core:builder")?["id"];
    let suggestion = mcp.call_tool(
        "suggest_build_tile",
        &json!({
            "match_id":id,"team":0,"builder":builder,"structure":"extractor_t1","max_suggestions":1
        }),
    )?;
    let tile = &suggestion["suggestions"][0];
    let orders = issue(
        &mut mcp,
        &id,
        json!([
            queue(0,hq),
            {"type":"build_structure","builders":[builder],"structure":"extractor_t1",
             "tile_x":tile["tile_x"],"tile_y":tile["tile_y"]}
        ]),
    )?;
    assert_eq!(orders["accepted_count"], 2);
    let summary = mcp.call_tool(
        "step_ticks",
        &json!({"match_id":id,"ticks":1500,"perspective_team":0,"respect_fog":false}),
    )?;
    let e = &summary["events"];
    let production = e["production_completed"]
        .as_array()
        .ok_or("missing production")?;
    assert_eq!(production.len(), 2);
    assert_eq!(production[0]["code_name"], "core:builder");
    assert_eq!(production[0]["unit"], e["units_spawned"][1]["id"]);
    assert_eq!(production[1]["code_name"], "core:extractor_t1");
    assert_eq!(e["structures_completed"], json!([production[1]]));
    assert_eq!(e["upgrades_completed"], json!([]));
    for key in ["idle_builders", "idle_factories"] {
        let idle = e[key].as_array().ok_or("idle list")?;
        assert!(!idle.is_empty() && idle.iter().all(|u| u["team"] == 0));
    }
    mcp.shutdown()
}

fn sandbox(mcp: &mut McpHarness, credits: u32) -> TestResult<Value> {
    Ok(mcp.call_tool(
        "create_match",
        &json!({
            "game_mode":"sandbox","map_id":"central_atoll","fog_mode":"none",
            "starting_credits":credits,"spawn_starting_units":false
        }),
    )?["match_id"]
        .clone())
}
fn spawn(code: &str, x: f64, y: f64) -> Value {
    json!({"type":"sandbox_spawn_unit","unit_type":code,"x":x,"y":y})
}

#[test]
fn grouped_casts_charge_once_per_eligible_caster_or_reject_atomically() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    for (balance, reverse, remaining) in [
        (20100, false, 100),
        (20100, true, 19400),
        (22000, false, 1300),
    ] {
        let id = sandbox(&mut mcp, balance)?;
        issue(
            &mut mcp,
            &id,
            json!([
                spawn("support_hovertank", 73.5, 17.5),
                spawn("support_hovertank", 80.5, 17.5),
                spawn("modular_spider", 87.5, 17.5)
            ]),
        )?;
        step(&mut mcp, &id, 2)?;
        let s = state(&mut mcp, &id)?;
        let u = &s["units"];
        let group = json!({"type":"use_ability","ability":"gunship_install_blink","units":[u[0]["id"],u[0]["id"],u[1]["id"],u[2]["id"]]});
        let gun =
            json!({"type":"use_ability","ability":"modular_install_small_gun","unit":u[2]["id"]});
        let result = issue(
            &mut mcp,
            &id,
            if reverse {
                json!([gun, group])
            } else {
                json!([group, gun])
            },
        )?;
        assert_eq!(
            result["accepted_count"],
            if balance == 22000 { 2 } else { 1 },
            "{result}"
        );
        step(&mut mcp, &id, 1)?;
        let after = state(&mut mcp, &id)?;
        assert_eq!(after["players"][0]["credits"], remaining);
        assert_eq!(after["units"][0]["is_idle"], reverse);
        assert_eq!(after["units"][1]["is_idle"], reverse);
    }
    mcp.shutdown()
}

#[test]
fn readiness_and_pending_work_are_distinct_from_cooldowns() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    let id = sandbox(&mut mcp, 100_000)?;
    issue(
        &mut mcp,
        &id,
        json!([
            spawn("support_hovertank", 73.5, 17.5),
            spawn("modular_spider", 80.5, 17.5),
            spawn("nuke_launcher", 87.5, 17.5),
            spawn("anti_nuke_defense", 94.5, 17.5)
        ]),
    )?;
    step(&mut mcp, &id, 2)?;
    let s = state(&mut mcp, &id)?;
    for (idx, ability) in [
        (0, "core:gunship_blink"),
        (1, "core:modular_upgrade_turret_t2"),
        (1, "core:modular_reclaim_slot"),
        (2, "core:launch_nuke"),
    ] {
        let u = &s["units"][idx];
        assert!(
            u["off_cooldown_abilities"]
                .as_array()
                .ok_or("cooldowns")?
                .contains(&json!(ability))
        );
        assert!(
            !u["ready_abilities"]
                .as_array()
                .ok_or("readiness")?
                .contains(&json!(ability))
        );
    }
    let result = issue(
        &mut mcp,
        &id,
        json!([
            {"type":"queue_nuke","unit":s["units"][2]["id"]},
            {"type":"queue_anti_nuke","unit":s["units"][3]["id"]}
        ]),
    )?;
    assert_eq!(result["accepted_count"], 2, "{result}");
    step(&mut mcp, &id, 500)?;
    let busy = state(&mut mcp, &id)?;
    for (idx, key) in [(2, "nuke_build_queue"), (3, "anti_nuke_build_queue")] {
        assert_eq!(busy["units"][idx][key], 1);
        assert_eq!(busy["units"][idx]["is_idle"], false);
    }
    mcp.shutdown()
}

#[test]
fn normalize_queued_moves_and_reserve_each_passenger_once() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    let id = sandbox(&mut mcp, 10000)?;
    let mut commands = vec![spawn("dropship", 80.5, 17.5)];
    for (x, y) in [(80.5, 18.5), (79.5, 17.5), (80.5, 16.5), (81.5, 17.5)] {
        commands.push(spawn("tank", x, y));
    }
    issue(&mut mcp, &id, json!(commands))?;
    step(&mut mcp, &id, 6)?;
    let s = state(&mut mcp, &id)?;
    let units = &s["units"];
    let tank = &units[1]["id"];
    let moves = issue(
        &mut mcp,
        &id,
        json!([
            {"type":"move","units":[tank],"x":73,"y":22},
            {"tick":6,"player":0,"sequence":8,"command":{"Move":{
                "units":[tank,tank,tank],"order_id":11,"policy":"Direct","queued":true,
                "destination":{"x":4_849_664,"y":1_048_576}
            }}}
        ]),
    )?;
    assert_eq!(moves["accepted_count"], 2);
    step(&mut mcp, &id, 1)?;
    assert_eq!(state(&mut mcp, &id)?["units"][1]["order_queue_len"], 1);
    let load = json!({"type":"load_transport","transport":units[0]["id"],
        "units":[tank,tank,tank,tank,units[2]["id"],units[3]["id"],units[4]["id"]]});
    let result = issue(&mut mcp, &id, json!([load, load]))?;
    assert_eq!(result["accepted_count"], 1);
    step(&mut mcp, &id, 500)?;
    assert_eq!(state(&mut mcp, &id)?["units"][0]["cargo_count"], 4);
    assert_eq!(
        mcp.call_tool("verify_replay", &json!({"match_id":id}))?["passed"],
        true
    );
    mcp.shutdown()
}

#[test]
fn boarding_requires_surface_water_and_obeys_later_changes() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    for (x, y, dive, valid) in [
        (80.5, 17.5, false, false),
        (50.5, 5.5, true, false),
        (50.5, 5.5, false, true),
    ] {
        let id = sandbox(&mut mcp, 10000)?;
        issue(
            &mut mcp,
            &id,
            json!([spawn("nautilus", x, y), spawn("hovertank", x, y + 1.0)]),
        )?;
        step(&mut mcp, &id, 6)?;
        let s = state(&mut mcp, &id)?;
        let carrier = &s["units"][0]["id"];
        let passenger = &s["units"][1]["id"];
        let board = json!({"type":"load_transport_queued","transport":carrier,"units":[passenger]});
        if dive {
            let mut scheduled = board.clone();
            scheduled["tick"] = json!(205);
            let orders = issue(
                &mut mcp,
                &id,
                json!([scheduled,{"type":"set_submerged","units":[carrier],"submerged":true}]),
            )?;
            assert_eq!(orders["accepted_count"], 2);
            let advanced = step(&mut mcp, &id, 200)?;
            assert_eq!(
                advanced["events"]["commands_rejected"][0]["code"],
                "boarding_unavailable"
            );
        }
        let result = issue(&mut mcp, &id, json!([board]))?;
        assert_eq!(result["accepted_count"], u8::from(valid), "{result}");
        step(&mut mcp, &id, 500)?;
        assert_eq!(
            state(&mut mcp, &id)?["units"][0]["cargo_count"],
            u8::from(valid)
        );
    }
    mcp.shutdown()
}

#[test]
fn catalog_identity_survives_collision_rename_and_restore() -> TestResult {
    let tmp = Scratch::new("identity")?;
    let maps = tmp.0.join("maps");
    let mods = tmp.0.join("mods");
    fs::create_dir(&maps)?;
    copy_mod_tree(&repo_root().join("mods/core"), &mods.join("core"))?;
    copy_mod_tree(
        &repo_root().join("examples/mods/neon_vanguard"),
        &mods.join("neon_vanguard"),
    )?;
    fs::copy(
        repo_root().join("maps/dual_ridge.tmx"),
        maps.join("renamed.tmx"),
    )?;
    let bundled = mods.join("neon_vanguard/maps/dual_ridge.tmx");
    fs::copy(repo_root().join("maps/central_atoll.tmx"), &bundled)?;
    let mut mcp = McpHarness::spawn()?;
    let args = json!({"maps_dir":maps,"mods_dir":mods});
    let catalog = mcp.call_tool("inspect_catalog", &args)?;
    for (key, width) in [("dual_ridge", 130), ("neon_vanguard:dual_ridge", 180)] {
        let entry = catalog["maps"]
            .as_array()
            .ok_or("maps")?
            .iter()
            .find(|m| m["id"] == key)
            .ok_or("missing map id")?;
        let path = tmp.0.join("identity.rwr");
        let save = tmp.0.join("identity.rws");
        let created = mcp.call_tool(
            "create_match",
            &json!({"maps_dir":maps,"mods_dir":mods,
            "map_id":key,"test_flat_map":true,"export_replay_path":path}),
        )?;
        assert_eq!(created["map_id"], key);
        assert_eq!(created["map_hash_hex"], entry["map_hash_hex"]);
        assert_eq!(created["map_width"], width);
        step(&mut mcp, &created["match_id"], 1)?;
        mcp.call_tool(
            "save_match",
            &json!({"match_id":created["match_id"],"path":save}),
        )?;
        for (tool, file) in [("verify_replay", &path), ("load_match", &save)] {
            let result =
                mcp.call_tool(tool, &json!({"path":file,"maps_dir":maps,"mods_dir":mods}))?;
            assert_eq!(result["map_id"], key);
            assert_eq!(result["map_hash_hex"], entry["map_hash_hex"]);
            assert_eq!(result["map_source"], entry["source"]);
            if tool == "verify_replay" {
                assert_eq!(result["passed"], true);
            }
        }
    }
    fs::copy(maps.join("renamed.tmx"), maps.join("duplicate.tmx"))?;
    mcp.expect_error("inspect_catalog", &args, -32602)?;
    mcp.expect_error(
        "create_match",
        &json!({"maps_dir":maps,"map_id":"dual_ridge","test_flat_map":true}),
        -32602,
    )?;
    mcp.expect_error(
        "create_match",
        &json!({"maps_dir":maps,"map_id":"renamed","test_flat_map":true}),
        -32602,
    )?;
    fs::remove_file(maps.join("duplicate.tmx"))?;
    fs::write(bundled, "<map>")?;
    let bad = mcp.call_tool("validate_assets", &args)?;
    assert_eq!(bad["valid"], false);
    assert_eq!(bad["mods"]["bundled_maps"]["failed_count"], 1);
    assert_eq!(bad["maps_checked"], 3);
    fs::remove_file(maps.join("renamed.tmx"))?;
    let empty = mcp.call_tool(
        "validate_assets",
        &json!({"maps_dir":maps,"check_mods":false}),
    )?;
    assert_eq!(empty["maps_checked"], 0);
    assert_eq!(empty["valid"], false);
    mcp.shutdown()
}

#[test]
fn explicit_and_implicit_destinations_and_roster_guards() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    let tmp = Scratch::new("roster")?;
    let file = tmp.0.join("roster.rwr");
    let created = mcp.call_tool(
        "create_match",
        &json!({"map_id":"enclosed_island",
        "team_count":4,"alliances":[1,1,0,0],"spectators":[3],"spawn_starting_units":false,
        "starting_credits":500,"game_mode":"sandbox","export_replay_path":file}),
    )?;
    let id = &created["match_id"];
    let result = issue(
        &mut mcp,
        id,
        json!([
            {"type":"sandbox_grant_credits","player":0,"delta":215},
            {"type":"sandbox_spawn_unit","player":0,"unit_type":"tank","x":5,"y":6},
            {"type":"sandbox_spawn_unit","team":0,"owner":3,"unit_type":"tank","x":5,"y":6},
            {"type":"sandbox_spawn_unit","team":0,"owner":0,"unit_type":"tank","x":5,"y":6},
            {"type":"sandbox_spawn_unit","team":1,"owner":7,"unit_type":"tank","x":5,"y":6,"tick":7},
            {"type":"sandbox_spawn_unit","team":4,"unit_type":"tank","x":5,"y":6},
            {"type":"sandbox_grant_credits","team":0,"player":0,"delta":80},
            {"type":"team_ping","player":5,"x":2,"y":3},
            {"type":"team_ping","player":1,"x":2,"y":3},
            {"Stamped":{"player":5,"tick":4,"sequence":1,"command":{"TeamPing":{"kind":"Alert","point":{"x":4,"y":2}}}}},
            {"player":3,"tick":4,"sequence":2,"command":"Surrender"}
        ]),
    )?;
    assert_eq!(result["accepted_count"], 4, "{result}");
    let delta = step(&mut mcp, id, 5)?;
    assert_eq!(delta["events"]["pings"].as_array().ok_or("pings")?.len(), 1);
    let s = state(&mut mcp, id)?;
    assert_eq!(s["players"][0]["credits"], 715);
    assert_eq!(s["players"][2]["credits"], 580);
    assert_eq!(unit(&s, 0, "core:tank")?["team"], 1);
    let replay = ReplayFile::load_from_path(&file)?;
    let commands: Vec<_> = replay.frames.iter().flat_map(|f| &f.commands).collect();
    assert_eq!(commands.len(), 4);
    assert!(commands.iter().any(|cmd|matches!(cmd,ReplayCommand::Stamped(sc) if sc.player.0==1 && matches!(sc.command,PlayerCommand::TeamPing{..}))));
    assert_eq!(
        mcp.call_tool("verify_replay", &json!({"path":file}))?["passed"],
        true
    );
    mcp.shutdown()
}

#[test]
fn effective_caps_and_scheduled_replay_orders_survive_restore() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    let tmp = Scratch::new("cap")?;
    for (requested, expected) in [
        (None, 1000),
        (Some(0), 1),
        (Some(1), 1),
        (Some(u32::MAX), u32::MAX),
    ] {
        let path = tmp.0.join("schedule.rws");
        let mut args = json!({"map_id":"enclosed_island","team_count":4,"alliances":[0,0,1,1],
            "starting_credits":1000,"game_mode":"sandbox","spawn_starting_units":false});
        if let Some(n) = requested {
            args["unit_cap_per_team"] = json!(n);
        }
        let created = mcp.call_tool("create_match", &args)?;
        assert_eq!(created["requested_unit_cap_per_team"], json!(requested));
        assert_eq!(created["unit_cap_per_team"], expected);
        let id = &created["match_id"];
        let orders = issue(
            &mut mcp,
            id,
            json!([
                {"SandboxGrantCredits":{"team":1,"delta":13},"tick":5},
                {"SandboxGrantCredits":{"team":1,"delta":17,"tick":6}},
                {"SandboxGrantCredits":{"team":1,"delta":19,"tick":7},"tick":7}
            ]),
        )?;
        assert_eq!(orders["accepted_count"], 3);
        let saved = mcp.call_tool("save_match", &json!({"match_id":id,"path":path}))?;
        assert_eq!(saved["unit_cap_per_team"], expected);
        let loaded = mcp.call_tool("load_match", &json!({"path":path}))?;
        assert_eq!(loaded["unit_cap_per_team"], expected);
        for m in [id, &loaded["match_id"]] {
            for (ticks, balance) in [(5, 1000), (1, 1013), (1, 1030), (1, 1049)] {
                step(&mut mcp, m, ticks)?;
                let s = state(&mut mcp, m)?;
                assert_eq!(s["unit_cap_per_team"], expected);
                assert_eq!(s["players"][2]["credits"], balance);
            }
            let verified = mcp.call_tool("verify_replay", &json!({"match_id":m}))?;
            assert_eq!(verified["passed"], true);
            assert_eq!(verified["unit_cap_per_team"], expected);
        }
    }
    mcp.shutdown()
}

#[test]
fn reject_empty_incomplete_and_conflicting_envelopes() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    let id = sandbox(&mut mcp, 1000)?;
    for commands in [
        json!([]),
        json!([{}]),
        json!([{"type":"move"}]),
        json!([{"type":"unknown"}]),
        json!([{"type":"move","units":[],"x":2,"y":3,"tick":7}]),
        json!([{"command":{"Stop":{"units":[]}},"tick":6,"player":0,"sequence":19}]),
        json!([{"SandboxGrantCredits":{"team":0,"delta":41,"tick":8},"tick":5}]),
        json!([{"Stamped":{"player":1,"sequence":4,"tick":5,"command":"Surrender"},"tick":7}]),
        json!([{"SandboxGrantCredits":{"team":0,"delta":41,"tick":-1}}]),
    ] {
        mcp.expect_error(
            "issue_commands",
            &json!({"match_id":id,"commands":commands}),
            -32602,
        )?;
    }
    step(&mut mcp, &id, 10)?;
    assert_eq!(state(&mut mcp, &id)?["players"][0]["credits"], 1000);
    mcp.shutdown()
}

#[test]
fn only_an_eligible_concession_advances_the_victory_check() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    let tmp = Scratch::new("concession")?;
    let empty = sandbox(&mut mcp, 500)?;
    let refused = issue(&mut mcp, &empty, json!([{"type":"surrender","player":1}]))?;
    assert_eq!(refused["rejected"][0]["code"], "ineligible_surrender");
    for actor in [None, Some(5), Some(1)] {
        let created = mcp.call_tool("create_match",&json!({
            "seed":47817,"map_id":"central_atoll","game_mode":"standard_skirmish",
            "enable_ai_opponents":false,"win_condition":"AllFactoriesAndBuilders","unit_cap_per_team":0
        }))?;
        let id = &created["match_id"];
        let s = state(&mut mcp, id)?;
        let mut commands: Vec<_> = s["units"]
            .as_array()
            .ok_or("no units")?
            .iter()
            .filter(|u| u["team"] == 1)
            .map(|u| json!({"type":"sandbox_destroy_unit","unit":u["id"],"tick":10}))
            .collect();
        commands.push(
            json!({"type":"sandbox_spawn_unit","unit_type":"tank","team":1,"x":20,"y":5,"tick":10}),
        );
        if let Some(player) = actor {
            commands.push(json!({"type":"surrender","player":player,"tick":11}));
        }
        let result = issue(&mut mcp, id, json!(commands))?;
        assert_eq!(result["rejected_count"], u8::from(actor == Some(5)));
        let path = tmp.0.join("pending.rws");
        mcp.call_tool("save_match", &json!({"match_id":id,"path":path}))?;
        let restored = mcp.call_tool("load_match", &json!({"path":path}))?;
        for current in [id, &restored["match_id"]] {
            let early = step(&mut mcp, current, 11)?;
            assert_eq!(early["tick"], 12);
            assert_eq!(early["winner_team"] == 0, actor == Some(1));
            let final_state = step(&mut mcp, current, 60)?;
            assert_eq!(final_state["tick"], if actor == Some(1) { 12 } else { 64 });
            assert_eq!(final_state["winner_team"], 0);
            assert_eq!(
                mcp.call_tool("verify_replay", &json!({"match_id":current}))?["passed"],
                true
            );
        }
    }
    mcp.shutdown()
}
