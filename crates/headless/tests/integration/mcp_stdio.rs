//! Integration tests exercising `rw-headless` MCP `initialize`, `notifications/initialized`,
//! `tools/list`, and `tools/call` over real spawned stdio pipes (including `RUST_LOG` stderr isolation).

use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use rw_headless::{MCP_PROTOCOL_VERSION, MCP_RESOURCE_URIS, MCP_TOOL_NAMES};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

struct McpTestClient {
    child: Child,
    stdin: Option<ChildStdin>,
    reader: BufReader<ChildStdout>,
}

impl McpTestClient {
    fn spawn_with_args(args: &[&str]) -> TestResult<Self> {
        let bin = env!("CARGO_BIN_EXE_rw-headless");
        let mut child = Command::new(bin)
            .args(args)
            .env("RUST_LOG", "debug")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdin = child.stdin.take().ok_or("missing piped stdin")?;
        let stdout = child.stdout.take().ok_or("missing piped stdout")?;
        Ok(Self {
            child,
            stdin: Some(stdin),
            reader: BufReader::new(stdout),
        })
    }

    fn spawn() -> TestResult<Self> {
        Self::spawn_with_args(&[])
    }

    fn send(&mut self, msg: &Value) -> TestResult {
        let stdin = self.stdin.as_mut().ok_or("stdin already closed")?;
        let encoded = serde_json::to_string(msg)?;
        writeln!(stdin, "{encoded}")?;
        stdin.flush()?;
        Ok(())
    }

    fn recv(&mut self) -> TestResult<Value> {
        let mut line = String::new();
        let n = self.reader.read_line(&mut line)?;
        assert!(n > 0, "unexpected EOF from rw-headless");
        Ok(serde_json::from_str(&line)?)
    }

    fn handshake(&mut self) -> TestResult<Value> {
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": { "name": "mcp-stdio-test", "version": "0.1.0" }
            }
        }))?;
        let init_resp = self.recv()?;
        self.send(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {}
        }))?;
        Ok(init_resp)
    }

    fn shutdown(mut self) -> TestResult {
        drop(self.stdin.take());
        let output = self.child.wait_with_output()?;
        assert!(
            output.status.success(),
            "rw-headless exited with {}",
            output.status
        );
        Ok(())
    }
}

#[test]
fn stdio_mcp_initialize_and_tools_list() -> TestResult {
    let mut client = McpTestClient::spawn()?;
    let init_resp = client.handshake()?;
    assert_eq!(init_resp["jsonrpc"], "2.0");
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "rw-headless");

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {}
    }))?;
    let list_resp = client.recv()?;
    assert_eq!(list_resp["id"], 2);
    let tools = list_resp["result"]["tools"]
        .as_array()
        .ok_or("tools array missing")?;
    assert_eq!(tools.len(), 14);
    assert_eq!(tools.len(), MCP_TOOL_NAMES.len());
    let listed_names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    for expected in MCP_TOOL_NAMES {
        assert!(
            listed_names.contains(&expected),
            "missing MCP tool '{expected}' in {listed_names:?}"
        );
    }
    for removed in [
        "run_soak",
        "validate_mods",
        "validate_maps",
        "export_telemetry",
    ] {
        assert!(
            !listed_names.contains(&removed),
            "removed MCP tool '{removed}' must not appear in tools/list"
        );
    }
    let create_match_schema = tools
        .iter()
        .find(|t| t["name"] == "create_match")
        .ok_or("create_match tool missing")?;
    assert!(
        create_match_schema["inputSchema"]["properties"]
            .get("ai_difficulty")
            .is_some(),
        "create_match inputSchema must advertise 'ai_difficulty'"
    );
    let verify_replay_schema = tools
        .iter()
        .find(|t| t["name"] == "verify_replay")
        .ok_or("verify_replay tool missing")?;
    assert!(
        verify_replay_schema["inputSchema"]
            .get("oneOf")
            .and_then(Value::as_array)
            .is_some_and(|arr| arr.len() == 2),
        "verify_replay inputSchema must declare mutual-exclusion oneOf for path vs match_id"
    );
    let load_match_schema = tools
        .iter()
        .find(|t| t["name"] == "load_match")
        .ok_or("load_match tool missing")?;
    assert!(
        load_match_schema["inputSchema"]["properties"]["ai_difficulties"]["oneOf"][0]["items"]
            ["anyOf"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|v| v["type"] == "null")),
        "load_match ai_difficulties array schema must allow null skips matching runtime"
    );
    assert!(
        init_resp["result"]["capabilities"]
            .get("resources")
            .is_some(),
        "initialize must advertise resources capability"
    );

    client.shutdown()
}

#[test]
fn stdio_mcp_resources_list_and_read() -> TestResult {
    let mut client = McpTestClient::spawn()?;
    let _ = client.handshake()?;

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "resources/list",
        "params": {}
    }))?;
    let res_list = client.recv()?;
    assert_eq!(res_list["id"], 3);
    let resources = res_list["result"]["resources"]
        .as_array()
        .ok_or("resources array missing")?;
    assert_eq!(resources.len(), MCP_RESOURCE_URIS.len());
    let uris: Vec<&str> = resources.iter().filter_map(|r| r["uri"].as_str()).collect();
    for expected in MCP_RESOURCE_URIS {
        assert!(
            uris.contains(&expected),
            "missing MCP resource URI '{expected}' in {uris:?}"
        );
    }

    for (idx, uri) in MCP_RESOURCE_URIS.iter().enumerate() {
        let req_id = 30 + idx;
        client.send(&json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "resources/read",
            "params": { "uri": uri }
        }))?;
        let read_resp = client.recv()?;
        assert_eq!(read_resp["id"], req_id);
        let contents = read_resp["result"]["contents"]
            .as_array()
            .ok_or("contents array missing")?;
        assert_eq!(contents.len(), 1);
        assert_eq!(contents[0]["uri"], *uri);
        assert!(
            contents[0]["text"].as_str().is_some_and(|s| !s.is_empty()),
            "resource '{uri}' text must be non-empty"
        );
    }

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "resources/read",
        "params": { "uri": "rw://does-not-exist" }
    }))?;
    let bad_res = client.recv()?;
    assert_eq!(bad_res["error"]["code"], -32602);

    client.shutdown()
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises end-to-end stdio match lifecycle and replay verification"
)]
fn stdio_mcp_match_lifecycle_and_verification_tools() -> TestResult {
    let mut client = McpTestClient::spawn()?;
    let _ = client.handshake()?;

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {
            "name": "inspect_catalog",
            "arguments": { "include_maps": true, "include_units": true, "include_abilities": true }
        }
    }))?;
    let cat_resp = client.recv()?;
    assert_eq!(cat_resp["result"]["isError"], false);
    assert_eq!(cat_resp["result"]["structuredContent"]["map_count"], 70);
    assert_eq!(cat_resp["result"]["structuredContent"]["unit_count"], 121);
    assert_eq!(cat_resp["result"]["structuredContent"]["ability_count"], 32);

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "tools/call",
        "params": {
            "name": "create_match",
            "arguments": { "seed": 777, "test_flat_map": true, "map_id": "neon_ridge_1v1" }
        }
    }))?;
    let create_resp = client.recv()?;
    assert_eq!(create_resp["result"]["isError"], false);
    let match_id = create_resp["result"]["structuredContent"]["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    assert_eq!(create_resp["result"]["structuredContent"]["tick_hz"], 60);
    assert_eq!(create_resp["result"]["structuredContent"]["tick"], 1);

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 11,
        "method": "tools/call",
        "params": {
            "name": "step_ticks",
            "arguments": { "match_id": match_id, "ticks": 59 }
        }
    }))?;
    let step_resp = client.recv()?;
    assert_eq!(step_resp["result"]["structuredContent"]["tick"], 60);
    assert_eq!(step_resp["result"]["structuredContent"]["elapsed_ms"], 1000);

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 12,
        "method": "tools/call",
        "params": {
            "name": "inspect_state",
            "arguments": { "match_id": match_id }
        }
    }))?;
    let inspect_resp = client.recv()?;
    assert_eq!(
        inspect_resp["result"]["structuredContent"]["match_id"],
        match_id
    );
    assert_eq!(inspect_resp["result"]["structuredContent"]["tick"], 60);
    assert_eq!(
        inspect_resp["result"]["structuredContent"]["checksums"]["overall"]
            .as_str()
            .map(str::len),
        Some(64)
    );

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 125,
        "method": "tools/call",
        "params": {
            "name": "inspect_map",
            "arguments": { "match_id": match_id }
        }
    }))?;
    let map_resp = client.recv()?;
    assert_eq!(
        map_resp["result"]["structuredContent"]["match_id"],
        match_id
    );
    assert!(map_resp["result"]["structuredContent"]["terrain_rows"].is_array());

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 13,
        "method": "tools/call",
        "params": {
            "name": "verify_replay",
            "arguments": { "match_id": match_id }
        }
    }))?;
    let verify_resp = client.recv()?;
    assert_eq!(verify_resp["result"]["structuredContent"]["passed"], true);
    assert_eq!(
        verify_resp["result"]["structuredContent"]["ticks_simulated"],
        60
    );
    assert_eq!(verify_resp["result"]["structuredContent"]["seed"], 777);
    assert_eq!(
        verify_resp["result"]["structuredContent"]["game_mode"],
        "standard_skirmish"
    );
    assert_eq!(verify_resp["result"]["structuredContent"]["team_count"], 2);

    client.shutdown()
}

#[test]
fn stdio_mcp_catalog_filters_list_and_close_match() -> TestResult {
    let mut client = McpTestClient::spawn()?;
    let _ = client.handshake()?;

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 14,
        "method": "tools/call",
        "params": {
            "name": "inspect_catalog",
            "arguments": {
                "include_maps": true,
                "include_units": true,
                "include_weapons": false,
                "include_abilities": false,
                "include_game_modes": false,
                "map_filter": "dual_ridge",
                "unit_filter": "modular_spider"
            }
        }
    }))?;
    let filt_resp = client.recv()?;
    assert_eq!(filt_resp["result"]["structuredContent"]["map_count"], 1);
    assert_eq!(filt_resp["result"]["structuredContent"]["unit_count"], 1);
    assert_eq!(
        filt_resp["result"]["structuredContent"]["units"][0]["code_name"],
        "core:modular_spider"
    );

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 15,
        "method": "tools/call",
        "params": {
            "name": "create_match",
            "arguments": { "seed": 888, "test_flat_map": true, "map_id": "lifecycle_flat" }
        }
    }))?;
    let create_resp = client.recv()?;
    let match_id = create_resp["result"]["structuredContent"]["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 16,
        "method": "tools/call",
        "params": { "name": "list_matches", "arguments": {} }
    }))?;
    let list_matches_resp = client.recv()?;
    assert_eq!(
        list_matches_resp["result"]["structuredContent"]["active_count"],
        1
    );
    assert_eq!(
        list_matches_resp["result"]["structuredContent"]["matches"][0]["match_id"],
        match_id
    );

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 17,
        "method": "tools/call",
        "params": { "name": "close_match", "arguments": { "match_id": match_id } }
    }))?;
    let close_resp = client.recv()?;
    assert_eq!(close_resp["result"]["structuredContent"]["closed"], true);
    assert_eq!(close_resp["result"]["structuredContent"]["active_count"], 0);

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 18,
        "method": "tools/call",
        "params": { "name": "close_match", "arguments": { "match_id": match_id } }
    }))?;
    let close_again = client.recv()?;
    assert_eq!(close_again["error"]["code"], -32602);

    client.shutdown()
}

#[test]
fn cli_help_and_version_exit_zero_with_usage() -> TestResult {
    let bin = env!("CARGO_BIN_EXE_rw-headless");
    for flag in ["--help", "-h", "help"] {
        let output = Command::new(bin).arg(flag).stdin(Stdio::piped()).output()?;
        assert!(
            output.status.success(),
            "rw-headless {flag} exited with {}",
            output.status
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        for expected in [
            "USAGE:",
            "mcp",
            "--soak",
            "mod-init",
            "mod-check",
            "--version",
        ] {
            assert!(
                stdout.contains(expected),
                "rw-headless {flag} stdout missing '{expected}':\n{stdout}"
            );
        }
    }

    for flag in ["--version", "-V"] {
        let output = Command::new(bin).arg(flag).stdin(Stdio::piped()).output()?;
        assert!(
            output.status.success(),
            "rw-headless {flag} exited with {}",
            output.status
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains("rw-headless") && stdout.contains(env!("CARGO_PKG_VERSION")),
            "unexpected version output for {flag}: {stdout}"
        );
    }

    Ok(())
}

#[test]
fn cli_unknown_subcommand_and_flag_fail_fast_without_blocking_stdin() -> TestResult {
    let bin = env!("CARGO_BIN_EXE_rw-headless");
    for argv in [
        vec!["validate"],
        vec!["--unknown"],
        vec!["mcp", "--unknown"],
    ] {
        // Leave stdin open (piped) so any silent fallback to the blocking MCP stdin loop would hang.
        let mut child = Command::new(bin)
            .args(&argv)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let status = loop {
            if let Some(st) = child.try_wait()? {
                break st;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "rw-headless {argv:?} hung waiting on stdin instead of failing fast!"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let output = child.wait_with_output()?;
        assert_eq!(
            status.code(),
            Some(2),
            "expected exit code 2 for rw-headless {argv:?}, got {status:?}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("ERROR:") && stderr.contains("--help"),
            "expected clear error + --help hint on stderr for {argv:?}, got:\n{stderr}"
        );
    }
    Ok(())
}

#[test]
fn cli_mcp_subcommand_serves_stdio_jsonrpc() -> TestResult {
    for flag in ["mcp", "--mcp"] {
        let mut client = McpTestClient::spawn_with_args(&[flag])?;
        let init_resp = client.handshake()?;
        assert_eq!(init_resp["result"]["serverInfo"]["name"], "rw-headless");

        client.send(&json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "ping",
            "params": {}
        }))?;
        let pong = client.recv()?;
        assert_eq!(pong["id"], 7);
        assert!(pong["result"].is_object());

        client.shutdown()?;
    }
    Ok(())
}
