//! Pure-Rust JSON-RPC 2.0 Model Context Protocol (MCP) server over stdio.
//!
//! Exposes `14` AI-piloting, match-lifecycle, vision, save/load, placement, and verification
//! headless automation tools (`inspect_catalog`, `create_match`, `list_matches`, `close_match`,
//! `inspect_map`, `suggest_build_tile`, `issue_commands`, `step_ticks`, `inspect_state`,
//! `save_match`, `load_match`, `render_frame`, `verify_replay`, `validate_assets`) plus `4` MCP
//! resources (`rw://catalog`, `rw://controls`, `rw://modding-api`, `rw://typedefs.d.luau`) wired
//! directly into `rw-sim`, `rw-modding`, `rw-net`, `rw-render`, and `rw-ai` over
//! newline-delimited JSON-RPC 2.0 stdin/stdout.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::maps::{MapIndex, normalize_id, validate_canonical_id};
use rw_ai::{AiCommander, AiCommanderState, AiDifficulty};
use rw_modding::{
    DEFAULT_GAME_MODE_ID, GameModeProto, LoadedModPack, LuauRuntime, LuauRuntimeConfig,
    ModDiagnostic, ModLoadOptions, ModLoader, normalize_game_mode_id, seed_game_mode_state,
};
use rw_net::replay::{
    MatchSave, ReplayCommand, ReplayFile, ReplayRecorder, ReplayVerificationReport,
    verify_replay_with_assets_mode_and_hooks,
};
use rw_net::{NetError, hex32};
use rw_sim::fog::{FogState, UnitVisibility};
use rw_sim::tmx::load_tmx_map;
use rw_sim::{
    MapData, SimCommand, SimWorld, TickEvents, UnitOrder, UnitRole, UnitSimProfile, UnitState,
    WeaponSimProfile, default_cyberpunk_registry,
};
use rw_types::{
    BakedRegistry, BiomeKind, FogMode, MatchConfig, MoveDomain, PlayerControl, PlayerId,
    PlayerSlot, ProjectileKind, SIM_TICK_HZ, SimChecksums, StartingUnitsPreset, TeamId,
    TerrainKind, Tick, TilePos, UnitId, WeaponProto, WinCondition,
};
use serde::Serialize;
use serde_json::{Value, json};
use thiserror::Error;

use crate::mcp_commands::{
    Admission, CommandRejection, HeadlessCommand, ability_off_cooldown, active_player_team,
    can_control, diagnose_build_placement_for_player, headless_command_label,
    issue_commands_item_schema, lookup_visible_unit_for_player, modular_slot_kind_slug,
    parse_command_value_with_actor, parse_single_unit_id, resolve_required_unit_type,
    sim_command_to_headless_command,
};
use crate::mcp_resources;
use crate::mod_bridge::{LuauModSink, run_sandbox_kill_switch_checks};
use crate::paths;
use crate::render_frame::{
    RenderFrameRequest, encode_base64, is_isolated_projectile_visible,
    is_tile_stealth_detected_for_player,
};

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Maximum number of concurrent live matches retained in [`McpServer`] before LRU eviction.
pub const MAX_ACTIVE_MATCHES: usize = 16;

/// Maximum ticks permitted in a single `step_ticks` MCP request (`10 minutes @ 60 Hz`,
/// preventing unbounded CPU-hang denial of service).
pub const MAX_MCP_STEP_TICKS: u64 = 36_000;

/// Maximum byte length of a single incoming JSON-RPC line accepted by [`McpServer::serve_stdio`]
/// (`4 MiB`, preventing unbounded line-read OOM).
pub const MAX_MCP_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Canonical list of all `14` headless MCP tools.
pub const MCP_TOOL_NAMES: [&str; 14] = [
    "inspect_catalog",
    "create_match",
    "list_matches",
    "close_match",
    "inspect_map",
    "suggest_build_tile",
    "issue_commands",
    "step_ticks",
    "inspect_state",
    "save_match",
    "load_match",
    "render_frame",
    "verify_replay",
    "validate_assets",
];

/// Transport/serialization error during the stdio MCP loop.
#[derive(Debug, Error)]
pub enum McpServerError {
    /// Underlying stdio read/write I/O failure.
    #[error("stdio I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialization failure while writing a response.
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Maximum commands accepted in a single `issue_commands` MCP tool call.
pub const MAX_COMMANDS_PER_BATCH: usize = 256;

/// Maximum pending commands allowed on any single scheduled tick.
pub const MAX_PENDING_COMMANDS_PER_TICK: usize = 512;

/// Maximum total pending commands retained across all future ticks in one match.
pub const MAX_TOTAL_PENDING_COMMANDS: usize = 8_192;

/// Maximum entries retained per event category in a single `step_ticks` response.
pub const MAX_EVENT_DELTA_PER_CATEGORY: usize = 1_024;

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
}

/// Pending command queued for a tick, retaining the `respect_fog` policy under which it was submitted.
#[derive(Clone, Debug)]
struct PendingHeadlessCommand {
    command: HeadlessCommand,
    respect_fog: bool,
}

/// Live headless match instance managed by [`McpServer`].
#[derive(Debug)]
struct HeadlessMatch {
    world: SimWorld,
    initial_map: MapData,
    map_source: String,
    registry: Arc<BakedRegistry>,
    /// Original immutable [`LoadedModPack`] captured at match creation so `verify_replay(match_id)`
    /// NEVER silently re-reads modified mod files from disk.
    loaded_mod_pack: Option<Arc<LoadedModPack>>,
    /// Match-local sprite atlas built lazily from `registry` + `loaded_mod_pack` (P04 / P24).
    unit_atlas: Option<Arc<rw_render::UnitAtlas>>,
    seed: u64,
    game_mode: String,
    recorder: ReplayRecorder,
    mod_sink: Option<LuauModSink>,
    mod_count: usize,
    ai_commanders: Vec<(PlayerId, TeamId, AiCommander)>,
    ai_difficulties: BTreeMap<u8, AiDifficulty>,
    shared_control: bool,
    is_sandbox: bool,
    random_starts: bool,
    /// Authoritative mapping from map spawn tiles to the team that actually spawned there
    /// (skips observers and reflects shuffled starts before and after save/load).
    spawn_teams: BTreeMap<TilePos, TeamId>,
    pending_cmds: BTreeMap<Tick, Vec<PendingHeadlessCommand>>,
    executed_commands_per_team: BTreeMap<TeamId, u64>,
    export_replay_path: Option<PathBuf>,
    next_sequence: u32,
    last_accessed: u64,
}

/// Internal tool result carrying either plain text JSON or text + image MCP content blocks.
enum ToolCallOutcome {
    Json(Value),
    JsonWithImage {
        payload: Value,
        image_base64: String,
        mime_type: &'static str,
    },
}

/// Stateful pure-Rust MCP server session managing bounded deterministic `SimWorld` instances.
#[derive(Debug, Default)]
pub struct McpServer {
    next_match_id: u64,
    access_counter: u64,
    matches: BTreeMap<String, HeadlessMatch>,
}

impl McpServer {
    /// Creates a new [`McpServer`] instance.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_match_id: 1,
            access_counter: 0,
            matches: BTreeMap::new(),
        }
    }

    /// Returns the number of active matches currently retained in memory (bounded by [`MAX_ACTIVE_MATCHES`]).
    #[must_use]
    pub fn active_match_count(&self) -> usize {
        self.matches.len()
    }

    /// Runs the blocking newline-delimited JSON-RPC 2.0 loop over `reader` and `writer`.
    ///
    /// Caps each incoming line at [`MAX_MCP_LINE_BYTES`] (`4 MiB`) and responds with a JSON-RPC
    /// `-32600` error for oversized lines without allocating beyond the cap.
    ///
    /// # Errors
    /// Returns [`McpServerError`] on unrecoverable stream I/O failure.
    pub fn serve_stdio<R: BufRead, W: Write>(
        &mut self,
        mut reader: R,
        mut writer: W,
    ) -> Result<(), McpServerError> {
        let mut line_buf: Vec<u8> = Vec::new();
        loop {
            match read_bounded_line(&mut reader, &mut line_buf, MAX_MCP_LINE_BYTES)? {
                BoundedLine::Eof => break,
                BoundedLine::Oversized => {
                    let reply = error_response(
                        Value::Null,
                        -32600,
                        format!(
                            "request line exceeds maximum allowed size ({MAX_MCP_LINE_BYTES} bytes)"
                        ),
                    );
                    serde_json::to_writer(&mut writer, &reply)?;
                    writer.write_all(b"\n")?;
                    writer.flush()?;
                    continue;
                }
                BoundedLine::Ok => {}
            }
            let Ok(line) = std::str::from_utf8(&line_buf) else {
                let reply = error_response(
                    Value::Null,
                    -32700,
                    String::from("parse error: invalid UTF-8 in JSON-RPC request line"),
                );
                serde_json::to_writer(&mut writer, &reply)?;
                writer.write_all(b"\n")?;
                writer.flush()?;
                continue;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(reply) = self.handle_line(trimmed) {
                serde_json::to_writer(&mut writer, &reply)?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
        }
        Ok(())
    }

    fn next_access_stamp(&mut self) -> u64 {
        self.access_counter = self.access_counter.saturating_add(1);
        self.access_counter
    }

    fn evict_lru_if_full(&mut self) {
        while self.matches.len() >= MAX_ACTIVE_MATCHES {
            let oldest_key = self
                .matches
                .iter()
                .min_by_key(|(id, m)| (m.last_accessed, (*id).as_str()))
                .map(|(id, _)| id.clone());
            if let Some(key) = oldest_key {
                tracing::debug!(evicted_match_id = %key, max_active = MAX_ACTIVE_MATCHES, "evicting least-recently-used match");
                let _ = self.matches.remove(&key);
            } else {
                break;
            }
        }
    }

    fn handle_line(&mut self, line: &str) -> Option<JsonRpcResponse> {
        let raw: Value = match serde_json::from_str(line) {
            Ok(parsed) => parsed,
            Err(err) => {
                return Some(error_response(
                    Value::Null,
                    -32700,
                    format!("parse error: {err}"),
                ));
            }
        };

        let Some(obj) = raw.as_object() else {
            return Some(error_response(
                Value::Null,
                -32600,
                String::from("invalid request: expected a JSON-RPC 2.0 request object"),
            ));
        };

        let id_opt = match obj.get("id") {
            None => None,
            Some(v @ (Value::Null | Value::String(_) | Value::Number(_))) => Some(v.clone()),
            Some(_) => {
                return Some(error_response(
                    Value::Null,
                    -32600,
                    String::from("invalid request: 'id' must be a string, number, or null"),
                ));
            }
        };

        let jsonrpc = obj.get("jsonrpc").and_then(Value::as_str);
        if jsonrpc != Some("2.0") {
            return Some(error_response(
                id_opt.unwrap_or(Value::Null),
                -32600,
                String::from("invalid jsonrpc version (expected 2.0)"),
            ));
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return Some(error_response(
                id_opt.unwrap_or(Value::Null),
                -32600,
                String::from("invalid request: missing string 'method'"),
            ));
        };

        let params = obj.get("params").cloned().unwrap_or(Value::Null);
        if !matches!(params, Value::Null | Value::Object(_) | Value::Array(_)) {
            return Some(error_response(
                id_opt.unwrap_or(Value::Null),
                -32600,
                String::from("invalid request: 'params' must be an object, array, or null"),
            ));
        }

        // JSON-RPC notifications omit `id` and MUST NOT produce a response.
        let id = id_opt?;

        let response = match method {
            "initialize" => ok_response(id, Self::handle_initialize()),
            "ping" => ok_response(id, json!({})),
            "tools/list" => ok_response(id, json!({ "tools": tool_definitions() })),
            "tools/call" => self.handle_tools_call(id, &params),
            "resources/list" => ok_response(
                id,
                json!({ "resources": mcp_resources::resource_definitions() }),
            ),
            "resources/read" => Self::handle_resources_read(id, &params),
            other => error_response(id, -32601, format!("method not found: {other}")),
        };
        Some(response)
    }

    fn handle_initialize() -> Value {
        json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {
                "tools": {
                    "listChanged": false
                },
                "resources": {
                    "subscribe": false,
                    "listChanged": false
                }
            },
            "serverInfo": {
                "name": "rw-headless",
                "version": env!("CARGO_PKG_VERSION")
            },
            "instructions": "Rusty Warfare deterministic 60 Hz headless RTS AI-piloting, catalog discovery, build-placement, fog-safe event deltas, save/load, offscreen PNG vision rendering, replay, modding, and map verification MCP server."
        })
    }

    fn handle_resources_read(id: Value, params: &Value) -> JsonRpcResponse {
        let Some(uri) = params.get("uri").and_then(Value::as_str) else {
            return error_response(
                id,
                -32602,
                String::from("missing required string parameter 'uri'"),
            );
        };
        match mcp_resources::read_resource(uri, || Self::tool_inspect_catalog(&json!({}))) {
            Ok(result) => ok_response(id, result),
            Err((code, msg)) => error_response(id, code, msg),
        }
    }

    fn handle_tools_call(&mut self, id: Value, params: &Value) -> JsonRpcResponse {
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return error_response(
                id,
                -32602,
                String::from("missing required 'name' parameter"),
            );
        };
        let args = match params.get("arguments") {
            None | Some(Value::Null) => json!({}),
            Some(v) if v.is_object() => v.clone(),
            Some(_) => {
                return error_response(
                    id,
                    -32602,
                    String::from("'arguments' must be a JSON object"),
                );
            }
        };

        let outcome = match name {
            "inspect_catalog" => Self::tool_inspect_catalog(&args).map(ToolCallOutcome::Json),
            "create_match" => self.tool_create_match(&args).map(ToolCallOutcome::Json),
            "list_matches" => self.tool_list_matches(&args).map(ToolCallOutcome::Json),
            "close_match" => self.tool_close_match(&args).map(ToolCallOutcome::Json),
            "inspect_map" => self.tool_inspect_map(&args).map(ToolCallOutcome::Json),
            "suggest_build_tile" => self
                .tool_suggest_build_tile(&args)
                .map(ToolCallOutcome::Json),
            "issue_commands" => self.tool_issue_commands(&args).map(ToolCallOutcome::Json),
            "step_ticks" => self.tool_step_ticks(&args).map(ToolCallOutcome::Json),
            "inspect_state" => self.tool_inspect_state(&args).map(ToolCallOutcome::Json),
            "save_match" => self.tool_save_match(&args).map(ToolCallOutcome::Json),
            "load_match" => self.tool_load_match(&args).map(ToolCallOutcome::Json),
            "render_frame" => self.tool_render_frame(&args),
            "verify_replay" => self.tool_verify_replay(&args).map(ToolCallOutcome::Json),
            "validate_assets" => Self::tool_validate_assets(&args).map(ToolCallOutcome::Json),
            unknown => Err((-32602, format!("unknown MCP tool: {unknown}"))),
        };

        match outcome {
            Ok(ToolCallOutcome::Json(payload)) => {
                ok_response(id, tool_text_result(&payload, false))
            }
            Ok(ToolCallOutcome::JsonWithImage {
                payload,
                image_base64,
                mime_type,
            }) => ok_response(
                id,
                tool_image_and_text_result(&payload, &image_base64, mime_type),
            ),
            Err((code, msg)) => error_response(id, code, msg),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "read-only catalog discovery across maps, full unit combat/economy/weapon stats, abilities, and game modes"
    )]
    fn tool_inspect_catalog(args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, INSPECT_CATALOG_ALLOWED_KEYS)?;
        let maps_dir_arg = optional_non_empty_str(args, "maps_dir")?;
        let mods_dir_arg = optional_non_empty_str(args, "mods_dir")?;
        let confined_maps_dir = match maps_dir_arg {
            Some(d) => Some(paths::confine_read_dir(Path::new(d)).map_err(|err| (-32602, err))?),
            None => None,
        };
        let confined_mods_dir = match mods_dir_arg {
            Some(d) => Some(paths::confine_read_dir(Path::new(d)).map_err(|err| (-32602, err))?),
            None => None,
        };
        let include_maps = optional_bool(args, "include_maps", true)?;
        let include_units = optional_bool(args, "include_units", true)?;
        let include_abilities = optional_bool(args, "include_abilities", true)?;
        let include_weapons = optional_bool(args, "include_weapons", true)?;
        let include_game_modes = optional_bool(args, "include_game_modes", true)?;
        let map_filter = optional_non_empty_str(args, "map_filter")?.map(str::to_ascii_lowercase);
        let category_filter = optional_non_empty_str(args, "category")?
            .or(optional_non_empty_str(args, "map_category")?)
            .map(str::to_ascii_lowercase);
        let unit_filter = optional_non_empty_str(args, "unit_filter")?.map(str::to_ascii_lowercase);

        if !include_maps
            && !include_units
            && !include_abilities
            && !include_weapons
            && !include_game_modes
        {
            return Err((
                -32602,
                String::from(
                    "at least one of 'include_maps', 'include_units', 'include_abilities', 'include_weapons', or 'include_game_modes' must be true",
                ),
            ));
        }

        let (mod_pack_opt, registry, _, _) = load_match_mod_pack(confined_mods_dir.as_deref())?;
        let registry_ref = registry.as_ref();

        let (maps_val, map_count) = if include_maps {
            let mut entries =
                MapIndex::installed(confined_maps_dir.as_deref(), mod_pack_opt.as_deref())
                    .catalog()
                    .map_err(|e| (-32602, e))?;
            if let Some(ref cat) = category_filter {
                entries.retain(|m| {
                    m["category"]
                        .as_str()
                        .is_some_and(|s| s.eq_ignore_ascii_case(cat))
                });
            }
            if let Some(ref needle) = map_filter {
                entries.retain(|m| {
                    m["id"]
                        .as_str()
                        .is_some_and(|s| s.to_ascii_lowercase().contains(needle))
                        || m["name"]
                            .as_str()
                            .is_some_and(|s| s.to_ascii_lowercase().contains(needle))
                });
            }
            let count = entries.len();
            (Value::Array(entries), count)
        } else {
            (Value::Null, 0)
        };

        let (units_val, unit_count) = if include_units {
            let mut units = Vec::with_capacity(registry_ref.units.len());
            for proto in &registry_ref.units {
                if let Some(ref needle) = unit_filter
                    && !proto.code_name.to_ascii_lowercase().contains(needle)
                    && !proto.display_name.to_ascii_lowercase().contains(needle)
                {
                    continue;
                }
                let profile = UnitSimProfile::derive_from_proto_in_registry(proto, registry_ref);
                let can_build: Vec<&str> = profile
                    .can_build
                    .iter()
                    .filter_map(|&id| registry_ref.unit(id).map(|p| p.code_name.as_str()))
                    .collect();
                let can_produce: Vec<&str> = profile
                    .can_produce
                    .iter()
                    .filter_map(|&id| registry_ref.unit(id).map(|p| p.code_name.as_str()))
                    .collect();
                let upgrade_to: Vec<&str> = profile
                    .upgrade_to
                    .iter()
                    .filter_map(|&id| registry_ref.unit(id).map(|p| p.code_name.as_str()))
                    .collect();
                let abilities: Vec<&str> = proto
                    .abilities
                    .iter()
                    .filter_map(|&id| registry_ref.ability(id).map(|a| a.code_name.as_str()))
                    .collect();
                let attached_weapons: Vec<Value> = proto
                    .weapons
                    .iter()
                    .filter_map(|&wid| registry_ref.weapon(wid).map(serialize_weapon_stats))
                    .collect();

                let laser_defense = profile.laser_defense.map(|ld| {
                    json!({
                        "range_tiles": ld.range.to_f64(),
                        "cooldown_ticks": ld.cooldown_ticks,
                        "max_charges": ld.max_charges,
                        "energy_per_shot": ld.energy_per_shot,
                        "recharge_ticks": ld.recharge_ticks,
                        "needs_full_recharge": ld.needs_full_recharge
                    })
                });
                let nuke_spec = profile.nuke_spec.map(|ns| {
                    json!({
                        "max_stored": ns.max_stored,
                        "missile_cost": ns.missile_cost,
                        "build_ticks": ns.build_ticks,
                        "blast_radius": ns.blast_radius.to_f64(),
                        "core_damage": ns.core_damage,
                        "launch_speed": ns.launch_speed.to_f64(),
                        "acceleration": ns.acceleration.to_f64(),
                        "move_height": ns.move_height.to_f64(),
                        "apex": ns.apex.to_f64(),
                        "travel_speed": ns.travel_speed.to_f64(),
                        "max_speed": ns.travel_speed.to_f64(),
                        "min_range": round3(ns.min_range.to_f64())
                    })
                });
                let anti_nuke_spec = profile.anti_nuke_spec.map(|ans| {
                    json!({
                        "max_stored": ans.max_stored,
                        "interceptor_cost": ans.interceptor_cost,
                        "build_ticks": ans.build_ticks,
                        "intercept_radius": ans.intercept_radius.to_f64(),
                        "target_intercept_radius": round3(ans.target_intercept_radius.to_f64()),
                        "launch_speed": ans.launch_speed.to_f64(),
                        "acceleration": ans.acceleration.to_f64(),
                        "move_height": ans.move_height.to_f64(),
                        "apex": ans.apex.to_f64(),
                        "min_height": ans.min_height.to_f64(),
                        "max_speed": ans.interceptor_speed.to_f64(),
                        "interceptor_speed": ans.interceptor_speed.to_f64()
                    })
                });
                let turrets_summary: Vec<Value> = profile
                    .turrets
                    .iter()
                    .enumerate()
                    .map(|(t_idx, t)| {
                        let weapon_code = registry_ref
                            .weapon(t.weapon_id)
                            .map_or("unknown", |w| w.code_name.as_str());
                        json!({
                            "index": t_idx,
                            "weapon_id": t.weapon_id.0,
                            "weapon": weapon_code,
                            "parent_turret": t.parent_turret,
                            "offset_x": round3(t.offset.x.to_f64()),
                            "offset_y": round3(t.offset.y.to_f64()),
                            "turn_rate_per_tick": t.turn_rate_per_tick,
                            "firing_arc_half": t.firing_arc_half,
                            "max_traverse_half": t.max_traverse_half,
                            "base_angle_offset_raw": t.base_angle_offset.to_raw(),
                            "linked_reload_turret": t.linked_reload_turret,
                            "applies_deployed_range_bonus": t.applies_deployed_range_bonus,
                            "warmup_ticks": t.warmup_ticks
                        })
                    })
                    .collect();

                let mut entry_obj = serde_json::Map::with_capacity(60);
                entry_obj.insert(String::from("id"), json!(proto.id.0));
                entry_obj.insert(String::from("code_name"), json!(proto.code_name));
                entry_obj.insert(String::from("display_name"), json!(proto.display_name));
                entry_obj.insert(String::from("cost_credits"), json!(proto.cost_credits));
                entry_obj.insert(
                    String::from("cumulative_cost"),
                    json!(profile.cumulative_cost),
                );
                entry_obj.insert(String::from("upgrade_cost"), json!(proto.cost_credits));
                entry_obj.insert(String::from("max_hp"), json!(proto.max_hp));
                entry_obj.insert(String::from("max_shield"), json!(proto.max_shield));
                entry_obj.insert(String::from("move_domain"), json!(proto.move_domain));
                entry_obj.insert(
                    String::from("move_speed"),
                    json!(round3(profile.effective_move_speed.to_f64())),
                );
                entry_obj.insert(
                    String::from("water_move_speed"),
                    json!(profile.water_move_speed.map(|s| round3(s.to_f64()))),
                );
                if !profile.is_structure
                    && profile.can_deploy
                    && let Some(size) = proto.traits.footprint_tiles
                {
                    entry_obj.insert("deployed_footprint_tiles".into(), json!(size));
                }
                if profile.is_structure {
                    let layout =
                        rw_sim::StructureLayout::for_unit(proto, profile.requires_resource_node);
                    entry_obj.insert("footprint_tiles".into(), json!(layout.size));
                    entry_obj.insert("footprint_anchor".into(), json!(layout.anchor));
                    entry_obj.insert("origin_half_tiles".into(), json!(layout.origin_half_tiles));
                    entry_obj.insert("construction_padding".into(), json!(layout.padding));
                    entry_obj.insert(
                        "construction_tiles".into(),
                        json!(layout.construction(TilePos::ZERO).size()),
                    );
                }
                entry_obj.insert(
                    String::from("turn_rate_deg_per_sec"),
                    json!(round3(
                        f64::from(proto.turn_rate_per_tick) * 360.0 * 60.0 / 65536.0
                    )),
                );
                entry_obj.insert(
                    String::from("acceleration_tiles_per_sec2"),
                    json!(round3(profile.accel_per_sec.to_f64())),
                );
                entry_obj.insert(
                    String::from("braking_tiles_per_sec2"),
                    json!(round3(profile.decel_per_sec.to_f64())),
                );
                entry_obj.insert(String::from("radius_tiles"), json!(proto.radius.to_f64()));
                entry_obj.insert(
                    String::from("sight_range"),
                    json!(round3(proto.sight_range.to_f64())),
                );
                entry_obj.insert(
                    String::from("radar_range"),
                    json!(round3(profile.radar_range.to_f64())),
                );
                entry_obj.insert(String::from("is_stealth"), json!(profile.is_stealth));
                entry_obj.insert(
                    String::from("detects_stealth_range"),
                    json!(round3(profile.detects_stealth_range.to_f64())),
                );
                entry_obj.insert(String::from("can_submerge"), json!(profile.can_submerge));
                entry_obj.insert(
                    String::from("submerged_only"),
                    json!(profile.submerged_only),
                );
                entry_obj.insert(String::from("over_cliff"), json!(profile.over_cliff));
                entry_obj.insert(String::from("tech_tier"), json!(profile.tech_tier));
                entry_obj.insert(String::from("is_structure"), json!(profile.is_structure));
                entry_obj.insert(
                    String::from("requires_resource_node"),
                    json!(profile.requires_resource_node),
                );
                entry_obj.insert(
                    String::from("build_time_ticks"),
                    json!(proto.build_time_ticks),
                );
                entry_obj.insert(
                    String::from("income_per_sec"),
                    json!(profile.income_per_sec),
                );
                entry_obj.insert(
                    String::from("build_range"),
                    json!(round3(profile.build_range.to_f64())),
                );
                entry_obj.insert(
                    String::from("max_energy"),
                    json!(round3(profile.max_energy.to_f64())),
                );
                entry_obj.insert(
                    String::from("energy_regen_per_sec"),
                    json!(round3(profile.energy_regen_per_sec.to_f64())),
                );
                entry_obj.insert(
                    String::from("production_speed_mult_pct"),
                    json!(profile.production_speed_mult_pct),
                );
                entry_obj.insert(
                    String::from("embark_on_produce"),
                    json!(profile.embark_on_produce),
                );
                entry_obj.insert(String::from("can_deploy"), json!(profile.can_deploy));
                entry_obj.insert(String::from("nuke_on_death"), json!(profile.nuke_on_death));
                let can_force_nano_build: Vec<String> = profile
                    .can_force_nano_build
                    .iter()
                    .filter_map(|uid| registry.unit(*uid).map(|p| p.code_name.clone()))
                    .collect();
                entry_obj.insert(String::from("can_build"), json!(can_build));
                entry_obj.insert(
                    String::from("can_force_nano_build"),
                    json!(can_force_nano_build),
                );
                entry_obj.insert(String::from("can_produce"), json!(can_produce));
                entry_obj.insert(String::from("upgrade_to"), json!(upgrade_to));
                entry_obj.insert(String::from("upgrades_to"), json!(upgrade_to));
                entry_obj.insert(String::from("abilities"), json!(abilities));
                let module_weapons: BTreeMap<_, _> = proto
                    .traits
                    .module_weapons
                    .iter()
                    .map(|(&kind, reference)| (modular_slot_kind_slug(kind), reference))
                    .collect();
                entry_obj.insert(String::from("module_weapons"), json!(module_weapons));
                entry_obj.insert(String::from("weapons"), json!(attached_weapons));
                let eff_cargo_cap = effective_catalog_cargo_capacity(Some(proto), &profile);
                entry_obj.insert(String::from("is_transport"), json!(eff_cargo_cap > 0));
                entry_obj.insert(String::from("transport_capacity"), json!(eff_cargo_cap));
                entry_obj.insert(String::from("cargo_capacity"), json!(eff_cargo_cap));
                entry_obj.insert(
                    String::from("transport_slot_cost"),
                    json!(profile.transport_slot_cost),
                );
                entry_obj.insert(String::from("laser_defense"), json!(laser_defense));
                entry_obj.insert(String::from("nuke_spec"), json!(nuke_spec));
                entry_obj.insert(String::from("anti_nuke_spec"), json!(anti_nuke_spec));
                entry_obj.insert(
                    String::from("is_nuke_silo"),
                    json!(profile.nuke_spec.is_some()),
                );
                entry_obj.insert(
                    String::from("is_anti_nuke"),
                    json!(profile.anti_nuke_spec.is_some()),
                );
                entry_obj.insert(
                    String::from("land_on_ground"),
                    json!(profile.land_on_ground),
                );
                entry_obj.insert(
                    String::from("max_damage_per_hit"),
                    json!(profile.max_damage_per_hit),
                );
                entry_obj.insert(String::from("armour"), json!(profile.armour));
                entry_obj.insert(String::from("sandbox_only"), json!(profile.sandbox_only));
                entry_obj.insert(
                    String::from("show_in_editor"),
                    json!(profile.show_in_editor),
                );
                entry_obj.insert(String::from("tech_level"), json!(profile.tech_level));
                entry_obj.insert(
                    String::from("declared_price"),
                    json!(profile.declared_price()),
                );
                entry_obj.insert(
                    String::from("starter_unit_only"),
                    json!(profile.starter_unit_only),
                );
                entry_obj.insert(
                    String::from("deployed_build_range"),
                    json!(profile.deployed_build_range.map(|v| round3(v.to_f64()))),
                );
                entry_obj.insert(
                    String::from("deployed_repair_per_sec"),
                    json!(profile.deployed_repair_per_sec.map(|v| round3(v.to_f64()))),
                );
                entry_obj.insert(String::from("turrets"), Value::Array(turrets_summary));
                units.push(Value::Object(entry_obj));
            }
            let count = units.len();
            (Value::Array(units), count)
        } else {
            (Value::Null, 0)
        };

        let (weapons_val, weapon_count) = if include_weapons {
            let list: Vec<Value> = registry_ref
                .weapons
                .iter()
                .map(serialize_weapon_stats)
                .collect();
            let count = list.len();
            (Value::Array(list), count)
        } else {
            (Value::Null, 0)
        };

        let (abilities_val, ability_count) = if include_abilities {
            let abilities: Vec<Value> = registry_ref
                .abilities
                .iter()
                .map(|ab| {
                    let params = ab.parameters();
                    json!({
                        "id": ab.id.0,
                        "code_name": ab.code_name,
                        "cooldown_ticks": ab.cooldown_ticks,
                        "energy_cost": ab.energy_cost,
                        "range": params.range.to_f64(),
                        "effect": params.effect.as_str(),
                        "requires_target": ab.requires_target(),
                        "cast_ticks":params.cast_ticks,
                        "spawn_count":params.spawn_count,
                        "effect_amount": params.amount,
                        "effect_radius": params.radius.to_f64(),
                        "shield_damage_mult_pct": params.shield_damage_mult_pct
                    })
                })
                .collect();
            let count = abilities.len();
            (Value::Array(abilities), count)
        } else {
            (Value::Null, 0)
        };

        let (game_modes_val, game_mode_count) = if include_game_modes {
            let modes: Vec<Value> = mod_pack_opt
                .as_ref()
                .map_or(&[][..], |p| p.game_modes.as_slice())
                .iter()
                .map(serialize_game_mode)
                .collect();
            let count = modes.len();
            (Value::Array(modes), count)
        } else {
            (Value::Null, 0)
        };

        Ok(json!({
            "map_count": map_count,
            "unit_count": unit_count,
            "weapon_count": weapon_count,
            "ability_count": ability_count,
            "game_mode_count": game_mode_count,
            "maps": maps_val,
            "units": units_val,
            "weapons": weapons_val,
            "abilities": abilities_val,
            "game_modes": game_modes_val
        }))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "validates parameters, game modes, alliances, per-slot AI difficulties, loads map/mods, seeds forces, enforces LRU bound"
    )]
    fn tool_create_match(&mut self, args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, CREATE_MATCH_ALLOWED_KEYS)?;
        let seed = optional_u64(args, "seed", 1)?;
        let map_id = optional_non_empty_str(args, "map_id")?.unwrap_or("dual_ridge");
        let test_flat_map = optional_bool(args, "test_flat_map", false)?;
        let map_path = optional_non_empty_str(args, "map_path")?;
        let maps_dir = optional_non_empty_str(args, "maps_dir")?
            .map(|d| paths::confine_read_dir(Path::new(d)))
            .transpose()
            .map_err(|e| (-32602, e))?;
        let mods_dir_arg = optional_non_empty_str(args, "mods_dir")?;
        let confined_mods_dir = match mods_dir_arg {
            Some(d) => Some(paths::confine_read_dir(Path::new(d)).map_err(|err| (-32602, err))?),
            None => None,
        };
        let export_replay_path = replay_export_path(args)?;

        let explicit_biome = match args.get("biome") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let raw = v
                    .as_str()
                    .ok_or_else(|| (-32602, String::from("'biome' must be a string")))?;
                let parsed = parse_biome_str(raw).ok_or_else(|| {
                    (
                        -32602,
                        format!(
                            "invalid biome '{raw}' (expected one of: NeonRidge, AshDesert, SlagCaldera, AcidWetlands, DarkArchipelago, ToxicHighlands)"
                        ),
                    )
                })?;
                Some(parsed)
            }
        };

        let requested_game_mode = optional_non_empty_str(args, "game_mode")?;
        let requested_win_cond = optional_non_empty_str(args, "win_condition")?;
        let (loaded_pack, registry, mod_count, mod_hashes) =
            load_match_mod_pack(confined_mods_dir.as_deref())?;
        let matched_mode = resolve_game_mode_proto(loaded_pack.as_deref(), requested_game_mode)?;
        let game_mode = matched_mode
            .map(|gm| gm.id().to_owned())
            .or_else(|| requested_game_mode.map(normalize_game_mode_id))
            .unwrap_or_else(|| String::from(DEFAULT_GAME_MODE_ID));

        let mut rules =
            matched_mode.map_or_else(rw_types::ModeRules::default, GameModeProto::rules);
        rules.allow_no_hq_start =
            optional_bool(args, "allow_no_hq_start", rules.allow_no_hq_start)?;
        rules.survival_classic_waves =
            optional_bool(args, "survival_classic_waves", rules.survival_classic_waves)?;
        let requested_survival_diff = optional_i32_min(
            args,
            "survival_difficulty",
            i32::from(rules.survival_difficulty),
            -2,
        )?;
        if requested_survival_diff > 3 {
            return Err((
                -32602,
                format!(
                    "survival_difficulty must be between -2 and 3 (got {requested_survival_diff})"
                ),
            ));
        }
        rules.survival_difficulty = i8::try_from(requested_survival_diff).unwrap_or(0);
        let requested_is_sandbox = rules.is_sandbox;
        let requested_is_survival = rules.is_survival;
        let explicit_team_count = match args.get("team_count") {
            None | Some(Value::Null) => None,
            Some(_) => Some(optional_u64(args, "team_count", 2)?),
        };
        let tentative_slots =
            u8::try_from(explicit_team_count.unwrap_or(2).clamp(1, 10)).unwrap_or(2);
        let (map, canonical_map_id, map_source) = load_match_map(
            map_path,
            maps_dir.as_deref(),
            map_id,
            test_flat_map,
            explicit_biome,
            loaded_pack.as_deref(),
            tentative_slots,
        )?;
        let map_is_scenario = map
            .scenario
            .as_ref()
            .is_some_and(rw_sim::MapScenario::is_non_skirmish_scenario);
        let default_slots = if map_is_scenario {
            u64::try_from(map.spawns.len().clamp(1, 10)).unwrap_or(1)
        } else {
            2
        };
        let slot_count_u64 = explicit_team_count.unwrap_or(default_slots);
        let min_slots = if requested_is_sandbox || requested_is_survival || map_is_scenario {
            1
        } else {
            2
        };
        if !(min_slots..=10).contains(&slot_count_u64) {
            return Err((
                -32602,
                format!("team_count must be between {min_slots} and 10 (got {slot_count_u64})"),
            ));
        }
        let slot_count = u8::try_from(slot_count_u64)
            .map_err(|_| (-32602, String::from("team_count out of range")))?;

        let unit_cap_u64 = optional_u64(args, "unit_cap_per_team", 1_000)?;
        let unit_cap_per_team = u32::try_from(unit_cap_u64.max(1)).map_err(|_| {
            (
                -32602,
                format!("unit_cap_per_team out of range: {unit_cap_u64}"),
            )
        })?;

        let default_credits = matched_mode.map_or(4_000, |gm| gm.starting_credits);
        let default_nukes = matched_mode.is_none_or(|gm| gm.nukes_enabled);
        let default_income_mult =
            u64::from(matched_mode.map_or(100_u16, |gm| gm.income_multiplier_pct));

        let starting_credits = optional_i32_min(args, "starting_credits", default_credits, 0)?;
        let requested_fog_mode = optional_non_empty_str(args, "fog_mode")?;
        let explicit_fog_bool = match args.get("fog_of_war") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_bool().ok_or_else(|| {
                (
                    -32602,
                    String::from("argument 'fog_of_war' must be a boolean"),
                )
            })?),
        };
        let effective_fog_mode = if let Some(raw) = requested_fog_mode {
            FogMode::from_mode_str(raw).ok_or_else(|| {
                (
                    -32602,
                    format!("invalid fog_mode '{raw}' (expected one of: none, regular, los)"),
                )
            })?
        } else if let Some(enabled) = explicit_fog_bool {
            if enabled { FogMode::Los } else { FogMode::None }
        } else if let Some(gm) = matched_mode {
            gm.effective_fog_mode()
        } else {
            FogMode::Los
        };
        let nukes_enabled = optional_bool(args, "nukes_enabled", default_nukes)?;

        let income_mult_u64 = optional_u64(args, "income_multiplier_pct", default_income_mult)?;
        if !(10..=u64::from(u16::MAX)).contains(&income_mult_u64) {
            return Err((
                -32602,
                format!(
                    "income_multiplier_pct must be between 10 and 65535 (got {income_mult_u64})"
                ),
            ));
        }
        let income_multiplier_pct = u16::try_from(income_mult_u64)
            .map_err(|_| (-32602, String::from("income_multiplier_pct out of range")))?;

        let win_condition = if let Some(wc) = requested_win_cond {
            parse_win_condition_str(wc).ok_or_else(|| {
                (
                    -32602,
                    format!(
                        "invalid win_condition '{wc}' (expected AllFactoriesAndBuilders, CommandCenterOnly, Annihilation, or CustomScript)"
                    ),
                )
            })?
        } else if let Some(gm) = matched_mode {
            WinCondition::from_rule_str(&gm.win_condition)
        } else {
            WinCondition::AllFactoriesAndBuilders
        };

        let spawn_starting_units = optional_bool(args, "spawn_starting_units", true)?;
        let starting_units = args
            .get("starting_units")
            .filter(|v| !v.is_null())
            .map(|value| parse_starting_units(value, "starting_units"))
            .transpose()?
            .unwrap_or_default();
        let mut player_starting_units: BTreeMap<u8, StartingUnitsPreset> = BTreeMap::new();
        if let Some(raw_map) = args.get("player_starting_units")
            && !raw_map.is_null()
        {
            let obj = raw_map.as_object().ok_or_else(|| {
                (
                    -32602,
                    String::from("'player_starting_units' must be an object mapping slot ID to preset name or numeric ID"),
                )
            })?;
            for (k, v) in obj {
                let slot_id: u8 = k.parse().map_err(|_| {
                    (
                        -32602,
                        format!("invalid player_starting_units slot key '{k}' (expected 0..=9)"),
                    )
                })?;
                if slot_id >= slot_count {
                    return Err((
                        -32602,
                        format!(
                            "player_starting_units slot {slot_id} out of range (player_count={slot_count})"
                        ),
                    ));
                }
                let preset = parse_starting_units(v, &format!("player_starting_units[{k}]"))?;
                player_starting_units.insert(slot_id, preset);
            }
        }
        let mut share_opt_out_players: BTreeSet<u8> = BTreeSet::new();
        if let Some(raw_opt) = args.get("share_opt_out_players")
            && !raw_opt.is_null()
        {
            let arr = raw_opt.as_array().ok_or_else(|| {
                (
                    -32602,
                    String::from("'share_opt_out_players' must be an array of player slot IDs"),
                )
            })?;
            for item in arr {
                let slot_id = item
                    .as_u64()
                    .and_then(|v| u8::try_from(v).ok())
                    .ok_or_else(|| {
                        (
                            -32602,
                            String::from(
                                "entries in 'share_opt_out_players' must be integers 0..=9",
                            ),
                        )
                    })?;
                if slot_id >= slot_count {
                    return Err((
                        -32602,
                        format!(
                            "share_opt_out_players entry {slot_id} out of range for team_count {slot_count}"
                        ),
                    ));
                }
                share_opt_out_players.insert(slot_id);
            }
        }
        let revealed_map = optional_bool(args, "revealed_map", false)?;
        let shared_control = optional_bool(args, "shared_control", false)?;
        let enable_ai_opponents = optional_bool(args, "enable_ai_opponents", false)?;
        let default_ai_difficulty = match args.get("ai_difficulty") {
            None | Some(Value::Null) => AiDifficulty::Medium,
            Some(v) => {
                let raw = v
                    .as_str()
                    .ok_or_else(|| (-32602, String::from("'ai_difficulty' must be a string")))?;
                parse_ai_difficulty_str(raw).ok_or_else(|| {
                    (
                        -32602,
                        format!(
                            "invalid ai_difficulty '{raw}' (expected one of: VeryEasy, Easy, Medium, Hard, VeryHard, Impossible)"
                        ),
                    )
                })?
            }
        };
        let human_slots = parse_human_teams(args.get("human_teams"), slot_count)?;
        let spectator_slots = parse_spectators(args.get("spectators"), slot_count)?;
        if spectator_slots.len() >= usize::from(slot_count) {
            return Err((
                -32602,
                String::from("at least one non-spectator player slot is required"),
            ));
        }
        let random_starts = optional_bool(args, "random_starts", false)?
            || optional_bool(args, "random_spawns", false)?;
        let slot_teams =
            parse_alliances(args.get("alliances"), args.get("team_groups"), slot_count)?;

        let mut mod_diagnostics: Vec<ModDiagnostic> = loaded_pack
            .as_ref()
            .map_or_else(Vec::new, |p| p.mod_diagnostics.clone());
        let mut mod_sink = if let Some(pack) = loaded_pack.as_ref() {
            let (sink, rt_diags) = build_mod_sink_from_pack(pack, seed, &game_mode)?;
            mod_diagnostics.extend(rt_diags);
            Some(sink)
        } else {
            None
        };

        let mut players = Vec::with_capacity(usize::from(slot_count));
        for slot in 0..slot_count {
            let team_id = slot_teams
                .get(usize::from(slot))
                .copied()
                .unwrap_or(TeamId(slot));
            let is_spectator = spectator_slots.contains(&slot);
            let is_human = !is_spectator && human_slots.contains(&slot);
            players.push(PlayerSlot {
                id: PlayerId(slot),
                team: team_id,
                name: if is_spectator {
                    format!("Spectator-{slot}")
                } else if is_human {
                    if slot == 0 {
                        String::from("Commander")
                    } else {
                        format!("Commander-{slot}")
                    }
                } else {
                    format!("Syndicate-{slot}")
                },
                control: if is_spectator {
                    PlayerControl::Observer
                } else if is_human {
                    PlayerControl::Human
                } else {
                    PlayerControl::Ai
                },
                color_index: slot % 10,
            });
        }

        let effective_team_count = players
            .iter()
            .map(|p| p.team.0)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
            .max(
                if requested_is_sandbox || requested_is_survival || map_is_scenario {
                    1
                } else {
                    2
                },
            );

        let is_sandbox = rules.is_sandbox;
        let allow_starter_units = is_sandbox || rules.experimental_wars;

        let mut config = MatchConfig::default_skirmish(seed, canonical_map_id.clone());
        config.biome = map.biome;
        config.tick_hz = SIM_TICK_HZ;
        config.players.clone_from(&players);
        config.set_fog_mode(effective_fog_mode);
        config.nukes_enabled = nukes_enabled && rules.allow_nukes;
        let elevation_tactics = optional_bool(args, "elevation_tactics", false)?;
        config.elevation_tactics = elevation_tactics;
        config.starting_credits = starting_credits;
        config.income_multiplier_pct = income_multiplier_pct;
        config.unit_cap_per_team = unit_cap_per_team;
        config.win_condition = win_condition;
        if let Some(gm) = matched_mode {
            rules.tech_level_cap = gm.tech_level_cap.clamp(1, 4);
        }
        config.mode_rules = Some(rules);
        config.game_mode.clone_from(&game_mode);
        config.starting_units = starting_units;
        config.revealed_map = revealed_map;
        config.shared_control = shared_control;
        config.player_starting_units = player_starting_units;
        config.share_opt_out_players = share_opt_out_players;
        for p in &config.players {
            if p.control != PlayerControl::Observer {
                config.player_income_multiplier_pct.insert(p.id.0, 100);
            }
        }
        config.p2p_mode = None;

        let map_hash = map.content_hash();
        let registry_hash = registry.content_hash;
        let mut world = SimWorld::with_world(
            map.clone(),
            Arc::clone(&registry),
            seed,
            effective_team_count,
            config,
        );
        if let Some(gm) = matched_mode {
            world.set_max_tech_level(gm.tech_level_cap);
        }
        if let Some(roster_gm) = resolve_survival_roster_mode(
            loaded_pack.as_deref(),
            matched_mode,
            world.survival_state().is_some(),
        ) {
            world.configure_survival_rosters(
                roster_gm.survival_normal_roster(),
                roster_gm.survival_boss_roster(),
            );
        }

        let valid_ai_ids = collect_valid_ai_player_ids(&world);
        let per_slot_difficulties = parse_ai_difficulties_for_players(
            args.get("ai_difficulties"),
            &valid_ai_ids,
            slot_count,
        )?;
        let requested_ai_tiers: Vec<(PlayerId, rw_sim::ScenarioAiDifficulty)> =
            if enable_ai_opponents {
                world
                    .active_ai_actors()
                    .into_iter()
                    .map(|actor| {
                        let req = per_slot_difficulties
                            .get(&actor.player.0)
                            .copied()
                            .unwrap_or(default_ai_difficulty);
                        (actor.player, ai_difficulty_to_scenario(req))
                    })
                    .collect()
            } else {
                Vec::new()
            };
        let authoritative_tiers =
            world.resolve_and_apply_locked_ai_difficulties(&requested_ai_tiers);
        let resolved_ai_difficulties: BTreeMap<u8, AiDifficulty> = authoritative_tiers
            .into_iter()
            .map(|(pid, tier)| (pid.0, ai_difficulty_from_scenario(tier)))
            .collect();

        let effective_team_count = world_team_count(&world);
        let (ai_commanders, ai_diff_report, resolved_ai_difficulties) = build_ai_commanders(
            &world,
            enable_ai_opponents,
            default_ai_difficulty,
            &resolved_ai_difficulties,
            nukes_enabled && rules.allow_nukes,
            allow_starter_units,
        );

        let mut recorder = ReplayRecorder::new(
            world.config().clone(),
            map_hash,
            registry_hash,
            mod_hashes,
            60,
        );
        let pending_cmds: BTreeMap<Tick, Vec<PendingHeadlessCommand>> = BTreeMap::new();
        let mut executed_commands_per_team: BTreeMap<TeamId, u64> = BTreeMap::new();

        // Record the clean unseeded Tick(0) checkpoint matching `ReplayPlayer::with_world_assets`.
        let initial_checksums = world.checksums();
        recorder.record_checkpoint(initial_checksums);

        let mut tick0_spawn_cmds: Vec<ReplayCommand> = Vec::new();
        if spawn_starting_units {
            let mode_max = matched_mode.map(|gm| gm.max_players);
            let _ = world
                .validate_starting_setup(world.config().players.as_slice(), mode_max)
                .map_err(|err| (-32602, err.to_string()))?;
            let spawn_cmds: Vec<ReplayCommand> = world
                .plan_match_starting_unit_commands(random_starts.then_some(seed))
                .map_err(|err| (-32602, err.to_string()))?
                .into_iter()
                .filter_map(|cmd| match cmd {
                    SimCommand::SandboxSpawnUnit {
                        team,
                        owner,
                        unit_type,
                        pos,
                        count,
                    } => Some(ReplayCommand::SandboxSpawnUnitOwned {
                        team,
                        owner: owner.unwrap_or(PlayerId(team.0)),
                        unit_type,
                        pos,
                        count,
                    }),
                    _ => None,
                })
                .collect();
            if !spawn_cmds.is_empty() {
                // Execute Tick(0)'s starting-force spawn batch immediately so starting units and
                // fog-of-war are live before `create_match` returns while keeping `.rwr` replay
                // verification 100% bit-identical (zero double spawns on `step_ticks`).
                let sim_cmds: Vec<SimCommand> = spawn_cmds
                    .iter()
                    .map(ReplayCommand::to_sim_command)
                    .collect();
                let _events = if let Some(sink) = mod_sink.as_mut() {
                    world.step_with_hooks(&sim_cmds, Some(sink))
                } else {
                    world.step(&sim_cmds)
                };
                record_executed_commands_per_team(
                    &mut executed_commands_per_team,
                    &spawn_cmds,
                    &world,
                );
                let post_spawn_checksums = world.checksums();
                recorder.record_tick(Tick::ZERO, &spawn_cmds, Some(post_spawn_checksums));
                tick0_spawn_cmds = spawn_cmds;
            }
        }
        let (spawn_teams, _) = derive_spawn_teams_and_random_starts(
            &map,
            &players,
            &tick0_spawn_cmds,
            !spawn_starting_units,
        );

        let checksums = world.checksums();

        write_initial_replay(export_replay_path.as_deref(), &recorder, checksums)?;

        let match_id = format!("match-{}", self.next_match_id);
        self.next_match_id = self.next_match_id.saturating_add(1);

        let (unit_counts, structure_counts) = count_units_and_structures(&world);
        let team_credits = collect_team_credits(&world);
        let player_credits = collect_player_credits(&world);
        let alliances_vec: Vec<u8> = players.iter().map(|p| p.team.0).collect();

        self.evict_lru_if_full();
        let stamp = self.next_access_stamp();
        self.matches.insert(
            match_id.clone(),
            HeadlessMatch {
                world,
                initial_map: map.clone(),
                map_source: map_source.clone(),
                registry,
                loaded_mod_pack: loaded_pack,
                unit_atlas: None,
                seed,
                game_mode: game_mode.clone(),
                recorder,
                mod_sink,
                mod_count,
                ai_commanders,
                ai_difficulties: resolved_ai_difficulties,
                shared_control,
                is_sandbox,
                random_starts,
                spawn_teams,
                pending_cmds,
                executed_commands_per_team,
                export_replay_path: export_replay_path.clone(),
                next_sequence: 1,
                last_accessed: stamp,
            },
        );

        let mod_diagnostics_json = serialize_mod_diagnostics(&mod_diagnostics);
        let human_teams_vec: Vec<u8> = human_slots
            .into_iter()
            .filter(|s| !spectator_slots.contains(s))
            .collect();
        let spectators_vec: Vec<u8> = spectator_slots.into_iter().collect();
        Ok(json!({
            "match_id": match_id,
            "seed": seed,
            "map_id": canonical_map_id,
            "map_source":map_source,
            "map_width": map.width,
            "map_height": map.height,
            "biome": map.biome,
            "team_count": effective_team_count,
            "player_count": slot_count,
            "alliances": alliances_vec,
            "game_mode": game_mode,
            "fog_mode": effective_fog_mode.as_str(),
            "nukes_enabled": nukes_enabled && rules.allow_nukes,
            "elevation_tactics": elevation_tactics,
            "allow_no_hq_start": rules.allow_no_hq_start,
            "fog_of_war": !matches!(effective_fog_mode, FogMode::None),
            "starting_credits": starting_credits,
            "starting_units": starting_units.as_str(),
            "revealed_map": revealed_map,
            "shared_control": shared_control,
            "is_sandbox": is_sandbox,
            "win_condition": format!("{win_condition:?}"),
            "requested_unit_cap_per_team": args.get("unit_cap_per_team"),
            "unit_cap_per_team": unit_cap_per_team,
            "human_teams": human_teams_vec,
            "spectators": spectators_vec,
            "random_starts": random_starts,
            "enable_ai_opponents": enable_ai_opponents,
            "ai_difficulty": default_ai_difficulty.label(),
            "ai_difficulties": ai_diff_report,
            "export_replay_path": export_replay_path.map(|p| p.display().to_string()),
            "tick_hz": SIM_TICK_HZ,
            "tick": checksums.tick.0,
            "mod_count": mod_count,
            "mod_diagnostics": mod_diagnostics_json,
            "map_hash_hex": hex32(&map_hash),
            "registry_hash_hex": hex32(&registry_hash),
            "unit_counts_per_team": unit_counts,
            "structure_counts_per_team": structure_counts,
            "team_credits": team_credits,
            "player_credits": player_credits,
            "overall_checksum_hex": hex32(&checksums.overall),
            "status": "ready"
        }))
    }

    fn tool_list_matches(&self, args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, LIST_MATCHES_ALLOWED_KEYS)?;
        let mut entries: Vec<(&String, &HeadlessMatch)> = self.matches.iter().collect();
        entries.sort_by_key(|(id, m)| (std::cmp::Reverse(m.last_accessed), (*id).as_str()));
        let matches: Vec<Value> = entries
            .into_iter()
            .map(|(match_id, entry)| {
                let cfg = entry.world.config();
                json!({
                    "match_id": match_id,
                    "map_id": cfg.map_id,
                    "map_source": entry.map_source,
                    "game_mode": entry.game_mode,
                    "seed": entry.seed,
                    "tick": entry.world.tick().0,
                    "team_count": world_team_count(&entry.world),
                    "player_count": cfg.players.len(),
                    "winner_team": entry.world.winner_team().map(|t| t.0),
                    "is_draw": entry.world.is_draw(),
                    "export_replay_path": entry.export_replay_path.as_ref().map(|p| p.display().to_string())
                })
            })
            .collect();
        Ok(json!({
            "active_count": self.matches.len(),
            "max_active_matches": MAX_ACTIVE_MATCHES,
            "matches": matches
        }))
    }

    fn tool_close_match(&mut self, args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, CLOSE_MATCH_ALLOWED_KEYS)?;
        let match_id = required_str(args, "match_id")?;
        if self.matches.remove(match_id).is_none() {
            return Err((-32602, format!("unknown match_id: {match_id}")));
        }
        Ok(json!({
            "match_id": match_id,
            "closed": true,
            "active_count": self.matches.len()
        }))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "serializes map geometry, spawns, fog-filtered resource nodes, and compact ASCII terrain"
    )]
    fn tool_inspect_map(&mut self, args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, INSPECT_MAP_ALLOWED_KEYS)?;
        let match_id = required_str(args, "match_id")?;
        let respect_fog = optional_bool(args, "respect_fog", false)?;
        let include_terrain = optional_bool(args, "include_terrain", true)?;

        let stamp = self.next_access_stamp();
        let entry = self
            .matches
            .get_mut(match_id)
            .ok_or_else(|| (-32602, format!("unknown match_id: {match_id}")))?;
        entry.last_accessed = stamp;

        let viewer = parse_viewer_context(args, &entry.world, respect_fog, false)?;
        let world = &entry.world;
        let map = world.map();

        let viewer_has_units = viewer.is_some_and(|v| {
            world
                .units()
                .dense_slice()
                .iter()
                .any(|u| v.owns_unit(u.team, u.owner))
        });
        let spawns: Vec<Value> = map
            .spawns
            .iter()
            .filter(|&&tile| {
                if respect_fog && let Some(v) = viewer {
                    let is_viewer_spawn = !entry.random_starts
                        && !viewer_has_units
                        && if let Some(vp) = v.isolated_player {
                            map.spawns.get(usize::from(vp.0)) == Some(&tile)
                        } else {
                            entry.spawn_teams.get(&tile) == Some(&v.team)
                        };
                    is_viewer_spawn || v.is_tile_explored(world, tile)
                } else {
                    true
                }
            })
            .map(|&tile| {
                let pos = map.tile_to_world_center(tile);
                let team_value = if respect_fog && entry.random_starts {
                    Value::Null
                } else {
                    entry
                        .spawn_teams
                        .get(&tile)
                        .map_or(Value::Null, |team| json!(team.0))
                };
                json!({
                    "team": team_value,
                    "tile_x": tile.x,
                    "tile_y": tile.y,
                    "x": pos.x.to_f64(),
                    "y": pos.y.to_f64()
                })
            })
            .collect();

        let mut occupied_nodes: BTreeMap<TilePos, (TeamId, PlayerId, UnitId)> = BTreeMap::new();
        for u in world.units().dense_slice() {
            if u.is_embarked() {
                continue;
            }
            if let Some(res_tile) = u.resource_tile {
                occupied_nodes.insert(res_tile, (u.team, u.owner, u.id));
            } else if world.occupies_grid(u) {
                for tile in world.occupied_cells(u).tiles() {
                    if map.tile_at(tile) == Some(TerrainKind::ResourceNode) {
                        occupied_nodes.insert(tile, (u.team, u.owner, u.id));
                    }
                }
            }
        }

        let mut resource_nodes = Vec::with_capacity(map.resource_nodes.len());
        for &tile in &map.resource_nodes {
            if respect_fog
                && let Some(v) = viewer
                && !v.is_tile_explored(world, tile)
            {
                continue;
            }
            let occupied_by_team =
                occupied_nodes
                    .get(&tile)
                    .and_then(|&(occ_team, occ_owner, occ_id)| {
                        if respect_fog
                            && let Some(v) = viewer
                            && !v.owns_unit(occ_team, occ_owner)
                            && v.unit_visibility_by_id(world, occ_id) != UnitVisibility::Visible
                        {
                            return None;
                        }
                        Some(occ_team.0)
                    });
            let pos = map.tile_to_world_center(tile);
            resource_nodes.push(json!({
                "tile_x": tile.x,
                "tile_y": tile.y,
                "x": pos.x.to_f64(),
                "y": pos.y.to_f64(),
                "occupied_by_team": occupied_by_team
            }));
        }

        let terrain_legend = json!({
            ".": "ground",
            "~": "shallow_water_or_swamp",
            "W": "deep_water",
            "#": "impassable_cliff_or_lava",
            "=": "road_or_bridge",
            "$": "resource_node",
            "?": "unexplored_fog"
        });

        let terrain_rows = if include_terrain {
            let mut rows = Vec::with_capacity(usize::from(map.height));
            for y in 0..i32::from(map.height) {
                let mut row = String::with_capacity(usize::from(map.width));
                for x in 0..i32::from(map.width) {
                    let tile = TilePos::new(x, y);
                    if respect_fog
                        && let Some(v) = viewer
                        && !v.is_tile_explored(world, tile)
                    {
                        row.push('?');
                        continue;
                    }
                    let ch = match map.tile_at(tile).unwrap_or(TerrainKind::IndustrialFloor) {
                        TerrainKind::ResourceNode => '$',
                        TerrainKind::Bridge => '=',
                        TerrainKind::DeepWater => 'W',
                        TerrainKind::ShallowWater | TerrainKind::AcidSwamp => '~',
                        TerrainKind::MegastructureCliff | TerrainKind::MoltenSlag => '#',
                        TerrainKind::IndustrialFloor | TerrainKind::AshSand => {
                            if map.road_at(tile).unwrap_or(0) > 0 {
                                '='
                            } else {
                                '.'
                            }
                        }
                    };
                    row.push(ch);
                }
                rows.push(Value::String(row));
            }
            Value::Array(rows)
        } else {
            Value::Null
        };

        let scenario = map.scenario.as_ref();
        let scenario_summary = scenario.map(|sc| {
            let objective_count = sc
                .triggers
                .iter()
                .filter(|t| matches!(t.kind, rw_sim::ScenarioTriggerKind::Objective { .. }))
                .count();
            json!({
                "map_type": sc.map_type,
                "win_condition": sc.win_condition,
                "lose_condition": sc.lose_condition,
                "intro_text": sc.intro_text,
                "fog_mode": sc.fog_mode,
                "attack_point_count": sc.attack_points.len(),
                "trigger_count": sc.triggers.len(),
                "objective_count": objective_count,
                "reveal_tile_count": sc.reveal_tiles.len(),
            })
        });

        Ok(json!({
            "match_id": match_id,
            "map_id": world.config().map_id,
            "map_source":entry.map_source,
            "map_hash_hex":hex32(&entry.initial_map.content_hash()),
            "width": map.width,
            "height": map.height,
            "biome": map.biome,
            "tile_size": map.tile_size.to_f64(),
            "spawns": spawns,
            "resource_nodes": resource_nodes,
            "scenario": scenario_summary,
            "terrain_legend": terrain_legend,
            "terrain_rows": terrain_rows
        }))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "validates optional candidate tile and suggests top valid buildable tiles near anchor or resource nodes"
    )]
    fn tool_suggest_build_tile(&mut self, args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, SUGGEST_BUILD_TILE_ALLOWED_KEYS)?;
        let match_id = required_str(args, "match_id")?;
        let respect_fog = optional_bool(args, "respect_fog", false)?;
        let max_suggestions = usize::try_from(optional_u64(args, "max_suggestions", 8)?)
            .unwrap_or(8)
            .clamp(1, 32);

        let stamp = self.next_access_stamp();
        let entry = self
            .matches
            .get_mut(match_id)
            .ok_or_else(|| (-32602, format!("unknown match_id: {match_id}")))?;
        entry.last_accessed = stamp;

        let viewer = parse_viewer_context(args, &entry.world, respect_fog, true)?
            .unwrap_or(ViewerContext::team_only(TeamId(0)));
        let team = viewer.team;
        let viewer_player = viewer.isolated_player.or(viewer.player);

        let structure_val = non_null(args, "structure").or_else(|| non_null(args, "unit_type"));
        let structure_type =
            resolve_required_unit_type(structure_val, entry.world.registry(), "structure")?;
        let builder = match args.get("builder") {
            None | Some(Value::Null) => None,
            Some(v) => Some(parse_single_unit_id(Some(v), "builder")?),
        };

        let world = &entry.world;
        let map = world.map();
        let proto = world.registry().unit(structure_type).ok_or_else(|| {
            (
                -32602,
                format!("unknown structure unit_type {}", structure_type.0),
            )
        })?;
        let profile = world.unit_profile(structure_type);

        // Optional exact candidate tile validation (explicit JSON `null` behaves as omitted).
        let candidate_report = if non_null(args, "tile_x").is_some()
            || non_null(args, "tile_y").is_some()
        {
            let tx = non_null(args, "tile_x")
                .and_then(Value::as_i64)
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| (-32602, String::from("'tile_x' must be an integer")))?;
            let ty = non_null(args, "tile_y")
                .and_then(Value::as_i64)
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| (-32602, String::from("'tile_y' must be an integer")))?;
            let tile = TilePos::new(tx, ty);
            let terrain_name = map
                .tile_at(tile)
                .map_or_else(|| String::from("out_of_bounds"), |t| format!("{t:?}"));
            let pos = world.structure_position(structure_type, tile);
            if map.in_bounds(tile) && respect_fog && !viewer.is_tile_explored(world, tile) {
                Some(json!({
                    "tile_x": tile.x,
                    "tile_y": tile.y,
                    "x": pos.x.to_f64(),
                    "y": pos.y.to_f64(),
                    "valid": false,
                    "code": "unexplored_territory",
                    "reason": format!("tile ({}, {}) is unexplored territory under fog-of-war", tile.x, tile.y),
                    "terrain": "unexplored"
                }))
            } else {
                let snapped_tile_json = if profile.requires_resource_node {
                    world
                        .snap_resource_node_tile(team, structure_type, tile)
                        .filter(|&snapped| snapped != tile)
                        .filter(|&snapped| !respect_fog || viewer.is_tile_explored(world, snapped))
                        .map(|snapped| {
                            let sp = world.structure_position(structure_type, snapped);
                            json!({
                                "tile_x": snapped.x,
                                "tile_y": snapped.y,
                                "x": sp.x.to_f64(),
                                "y": sp.y.to_f64()
                            })
                        })
                } else {
                    None
                };
                match diagnose_build_placement_for_player(
                    world,
                    team,
                    viewer_player,
                    structure_type,
                    tile,
                    builder,
                    respect_fog,
                ) {
                    Ok(()) => Some(json!({
                        "tile_x": tile.x,
                        "tile_y": tile.y,
                        "x": pos.x.to_f64(),
                        "y": pos.y.to_f64(),
                        "valid": true,
                        "code": "ok",
                        "reason": "valid placement tile",
                        "terrain": terrain_name
                    })),
                    Err((code, reason)) => {
                        let mut obj = serde_json::Map::new();
                        obj.insert(String::from("tile_x"), json!(tile.x));
                        obj.insert(String::from("tile_y"), json!(tile.y));
                        obj.insert(String::from("x"), json!(pos.x.to_f64()));
                        obj.insert(String::from("y"), json!(pos.y.to_f64()));
                        obj.insert(String::from("valid"), json!(false));
                        obj.insert(String::from("code"), json!(code));
                        obj.insert(String::from("reason"), json!(reason));
                        obj.insert(String::from("terrain"), json!(terrain_name));
                        if let Some(snapped) = snapped_tile_json {
                            obj.insert(String::from("snapped_tile"), snapped);
                        }
                        Some(Value::Object(obj))
                    }
                }
            }
        } else {
            None
        };

        // Determine search anchor tile.
        let anchor = resolve_build_search_anchor(args, world, viewer, builder, respect_fog)?;

        // Collect valid candidate tiles sorted by squared tile distance to anchor.
        let mut valid_tiles: Vec<(i64, TilePos, TerrainKind)> = Vec::new();
        if profile.requires_resource_node {
            for &tile in &map.resource_nodes {
                if respect_fog && !viewer.is_tile_explored(world, tile) {
                    continue;
                }
                if diagnose_build_placement_for_player(
                    world,
                    team,
                    viewer_player,
                    structure_type,
                    tile,
                    builder,
                    respect_fog,
                )
                .is_ok()
                {
                    let dx = i64::from(tile.x) - i64::from(anchor.x);
                    let dy = i64::from(tile.y) - i64::from(anchor.y);
                    let dist_sq = dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy));
                    valid_tiles.push((dist_sq, tile, TerrainKind::ResourceNode));
                }
            }
        } else {
            let max_r = i32::from(map.width.max(map.height));
            for r in 0..=max_r {
                for dy in -r..=r {
                    for dx in -r..=r {
                        if r > 0 && dx.abs() != r && dy.abs() != r {
                            continue;
                        }
                        let tile = TilePos::new(anchor.x + dx, anchor.y + dy);
                        if !map.in_bounds(tile) {
                            continue;
                        }
                        if respect_fog && !viewer.is_tile_explored(world, tile) {
                            continue;
                        }
                        if diagnose_build_placement_for_player(
                            world,
                            team,
                            viewer_player,
                            structure_type,
                            tile,
                            builder,
                            respect_fog,
                        )
                        .is_ok()
                        {
                            let ddx = i64::from(dx);
                            let ddy = i64::from(dy);
                            let dist_sq = ddx
                                .saturating_mul(ddx)
                                .saturating_add(ddy.saturating_mul(ddy));
                            let terrain = map.tile_at(tile).unwrap_or(TerrainKind::IndustrialFloor);
                            valid_tiles.push((dist_sq, tile, terrain));
                        }
                    }
                }
                if valid_tiles.len() >= max_suggestions.saturating_mul(2) {
                    break;
                }
            }
        }

        valid_tiles.sort_by_key(|(d, tile, _)| (*d, tile.y, tile.x));
        valid_tiles.truncate(max_suggestions);

        let suggestions: Vec<Value> = valid_tiles
            .into_iter()
            .map(|(dist_sq, tile, terrain)| {
                let pos = world.structure_position(structure_type, tile);
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "squared tile distance fits in f64"
                )]
                let dist_tiles = round3((dist_sq as f64).sqrt());
                json!({
                    "tile_x": tile.x,
                    "tile_y": tile.y,
                    "x": pos.x.to_f64(),
                    "y": pos.y.to_f64(),
                    "distance_tiles": dist_tiles,
                    "terrain": format!("{terrain:?}")
                })
            })
            .collect();

        Ok(json!({
            "match_id": match_id,
            "team": team.0,
            "structure": proto.code_name,
            "structure_id": structure_type.0,
            "requires_resource_node": profile.requires_resource_node,
            "anchor_tile": { "tile_x": anchor.x, "tile_y": anchor.y },
            "candidate": candidate_report,
            "suggestion_count": suggestions.len(),
            "suggestions": suggestions
        }))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "drives deterministic stepping, AiCommander AI, fog-safe event delta collection, win detection, and replay flush"
    )]
    fn tool_step_ticks(&mut self, args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, STEP_TICKS_ALLOWED_KEYS)?;
        let match_id = required_str(args, "match_id")?;
        let ticks = optional_u64(args, "ticks", 1)?;
        if !(1..=MAX_MCP_STEP_TICKS).contains(&ticks) {
            return Err((
                -32602,
                format!("ticks must be between 1 and {MAX_MCP_STEP_TICKS} (got {ticks})"),
            ));
        }
        let stop_on_winner = optional_bool(args, "stop_on_winner", true)?;

        let stamp = self.next_access_stamp();
        let entry = self
            .matches
            .get_mut(match_id)
            .ok_or_else(|| (-32602, format!("unknown match_id: {match_id}")))?;
        entry.last_accessed = stamp;

        let perspective_team_arg = viewer_team_arg(args)?;
        let perspective_player_arg = viewer_player_arg(args)?;
        let default_respect_fog =
            perspective_team_arg.is_some() || perspective_player_arg.is_some();
        let respect_fog = optional_bool(args, "respect_fog", default_respect_fog)?;
        let viewer = parse_viewer_context(args, &entry.world, respect_fog, false)?;
        let viewer_team = viewer.map(|v| v.team);

        let mut ticks_advanced = 0_u64;
        let mut delta = EventDeltaAccumulator::default();

        for _ in 0..ticks {
            if stop_on_winner && entry.world.is_match_over() {
                break;
            }
            let tick = entry.world.tick();
            let pre_queued_due = entry.world.pending_commands().get(&tick).cloned();
            let pending_items = entry.pending_cmds.remove(&tick).unwrap_or_default();

            let mut queued_cmds: Vec<HeadlessCommand> = Vec::with_capacity(pending_items.len());
            if !pending_items.is_empty() {
                enum BatchStep {
                    PreQueued(rw_types::StampedCommand),
                    Scheduled(PendingHeadlessCommand),
                }
                // `SimWorld::step_with_hooks` drains `pending_commands` (pre-queued world entries
                // plus newly admitted `EnqueuePending` commands for `tick`) in canonical
                // `(player, sequence)` order BEFORE executing direct `sim_cmds`. Evaluate
                // admission in that exact stable execution order (pre-queued tier 0 ahead of
                // scheduled tier 1) so desktop, MCP, and `.rwr`/`.rws` replay stay bit-identical
                // without re-queueing or re-recording pre-queued commands.
                let mut enq_items: Vec<(PlayerId, u32, u8, usize, BatchStep)> = Vec::new();
                if let Some(pre_queued) = pre_queued_due {
                    for (idx, sc) in pre_queued.into_iter().enumerate() {
                        enq_items.push((sc.player, sc.sequence, 0, idx, BatchStep::PreQueued(sc)));
                    }
                }
                let mut direct_items: Vec<PendingHeadlessCommand> = Vec::new();
                for (orig_idx, item) in pending_items.into_iter().enumerate() {
                    if let HeadlessCommand::Replay(ReplayCommand::EnqueuePending(sc)) =
                        &item.command
                    {
                        enq_items.push((
                            sc.player,
                            sc.sequence,
                            1,
                            orig_idx,
                            BatchStep::Scheduled(item),
                        ));
                    } else {
                        direct_items.push(item);
                    }
                }
                enq_items.sort_by_key(|(p, seq, tier, idx, _)| (*p, *seq, *tier, *idx));
                let ordered_steps = enq_items
                    .into_iter()
                    .map(|(_, _, _, _, step)| step)
                    .chain(direct_items.into_iter().map(BatchStep::Scheduled));

                let mut state = Admission::new(&entry.world, entry.mod_sink.is_some());
                for step in ordered_steps {
                    let mut item = match step {
                        BatchStep::PreQueued(sc) => {
                            state.project_pre_queued(tick, &sc);
                            continue;
                        }
                        BatchStep::Scheduled(item) => item,
                    };
                    if !item.command.normalize_selection() {
                        continue;
                    }
                    if let Err(error) = state.admit(tick, &item.command, item.respect_fog) {
                        let same_viewer = if let Some(vp) = viewer.and_then(|v| v.isolated_player) {
                            headless_command_owner_player(&item.command) == Some(vp)
                        } else {
                            headless_command_owner_team_in_world(&item.command, &entry.world)
                                == viewer_team
                        };
                        if !respect_fog || same_viewer {
                            let redact_reason = respect_fog || item.respect_fog;
                            delta.push_command_rejected(json!({
                                "tick": tick.0,
                                "type": headless_command_label(&item.command),
                                "code": error.code,
                                "reason": (!redact_reason).then_some(error.reason),
                            }));
                        }
                        continue;
                    }
                    queued_cmds.push(item.command);
                }
            }
            let mut surrendering_players: BTreeSet<PlayerId> = BTreeSet::new();
            if let Some(pre_queued) = entry.world.pending_commands().get(&tick) {
                for sc in pre_queued {
                    if matches!(sc.command, rw_types::PlayerCommand::Surrender)
                        && active_player_team(&entry.world, sc.player).is_ok()
                    {
                        surrendering_players.insert(sc.player);
                    }
                }
            }
            for qcmd in &queued_cmds {
                match qcmd {
                    HeadlessCommand::Replay(
                        ReplayCommand::Stamped(rw_types::StampedCommand {
                            player,
                            command: rw_types::PlayerCommand::Surrender,
                            ..
                        })
                        | ReplayCommand::EnqueuePending(rw_types::StampedCommand {
                            player,
                            command: rw_types::PlayerCommand::Surrender,
                            ..
                        }),
                    )
                    | HeadlessCommand::Direct(SimCommand::Player {
                        player,
                        command: rw_types::PlayerCommand::Surrender,
                    }) => {
                        surrendering_players.insert(*player);
                    }
                    _ => {}
                }
            }
            for (player_id, team_id, commander) in &mut entry.ai_commanders {
                let is_conceding = entry.world.has_surrendered(*player_id)
                    || surrendering_players.contains(player_id)
                    || entry.world.scenario_ai_disabled_for(*player_id);
                let mut frozen = entry.world.is_ai_frozen(*team_id) || is_conceding;
                for qcmd in &queued_cmds {
                    if let HeadlessCommand::Replay(ReplayCommand::SandboxSetFreezeAi {
                        team: target_team,
                        ticks: freeze_ticks,
                    })
                    | HeadlessCommand::Direct(SimCommand::SandboxSetFreezeAi {
                        team: target_team,
                        ticks: freeze_ticks,
                    }) = qcmd
                        && (target_team.is_none() || *target_team == Some(*team_id))
                    {
                        frozen = *freeze_ticks > 0 || is_conceding;
                    }
                }
                commander.set_frozen_at(tick, frozen);
            }

            if entry.ai_commanders.iter().any(|(pid, _, cmdr)| {
                !entry.world.has_surrendered(*pid)
                    && !surrendering_players.contains(pid)
                    && !entry.world.scenario_ai_disabled_for(*pid)
                    && cmdr.is_due_at(tick)
            }) {
                let snap = entry.world.snapshot();
                let resource_nodes = entry.world.map().resource_nodes.clone();
                for (player_id, _team_id, commander) in &mut entry.ai_commanders {
                    if entry.world.has_surrendered(*player_id)
                        || surrendering_players.contains(player_id)
                        || entry.world.scenario_ai_disabled_for(*player_id)
                        || !commander.is_due_at(tick)
                    {
                        continue;
                    }
                    let ai_cmds =
                        commander.tick_with_world(&snap, &entry.world, &resource_nodes, false);
                    for cmd in ai_cmds {
                        let mut order = sim_command_to_headless_command(
                            cmd,
                            tick,
                            *player_id,
                            &mut entry.next_sequence,
                        );
                        if order.normalize_selection() {
                            queued_cmds.push(order);
                        }
                    }
                }
            }

            let mut sim_cmds: Vec<SimCommand> = Vec::with_capacity(queued_cmds.len());
            for hc in &queued_cmds {
                if let HeadlessCommand::Replay(ReplayCommand::EnqueuePending(sc)) = hc {
                    let _ = entry.world.queue_command(sc.clone());
                } else {
                    sim_cmds.push(hc.to_sim_command());
                }
            }
            let replay_cmds: Vec<ReplayCommand> = queued_cmds
                .iter()
                .map(|hc| match hc {
                    HeadlessCommand::Replay(rc) => rc.clone(),
                    HeadlessCommand::Direct(sc) => {
                        let direct_player =
                            resolve_direct_command_player(sc, &entry.world.config().players);
                        ReplayCommand::from_sim_command(tick, direct_player, 0, sc)
                    }
                })
                .collect();

            let tick_events = if let Some(sink) = entry.mod_sink.as_mut() {
                entry.world.step_with_hooks(&sim_cmds, Some(sink))
            } else {
                entry.world.step(&sim_cmds)
            };
            // Keep AI commander team assignments synchronized after `SandboxCycleAlliance`
            // while preserving `stock_tactics`, active `directive`, and freeze state (`P4AH-008`).
            for (player_id, team_id, commander) in &mut entry.ai_commanders {
                if let Some(current_team) = resolve_world_player_team(&entry.world, *player_id)
                    && *team_id != current_team
                {
                    *team_id = current_team;
                    let diff = entry
                        .world
                        .scenario_locked_ai_difficulty(*player_id)
                        .map(ai_difficulty_from_scenario_lock)
                        .or_else(|| entry.ai_difficulties.get(&player_id.0).copied())
                        .unwrap_or(AiDifficulty::Medium);
                    commander.reassign_team(current_team);
                    commander.set_difficulty(diff);
                    commander.set_nukes_enabled(
                        entry.world.config().nukes_enabled && entry.world.nukes_allowed(),
                    );
                    commander.set_allow_starter_units(entry.world.can_produce_starter_units());
                }
            }
            record_executed_headless_commands_per_team(
                &mut entry.executed_commands_per_team,
                &queued_cmds,
                &entry.world,
            );
            delta.ingest(&entry.world, &tick_events, viewer, respect_fog);

            let post_tick = entry.world.tick();
            let cp = if entry.recorder.checkpoint_due(post_tick) {
                Some(entry.world.checksums())
            } else {
                None
            };
            entry.recorder.record_tick(tick, &replay_cmds, cp);
            ticks_advanced = ticks_advanced.saturating_add(1);
        }
        let stopped_early = ticks_advanced < ticks;

        let checksums = entry.world.checksums();
        entry.recorder.record_checkpoint(checksums);

        if let Some(ref replay_path) = entry.export_replay_path {
            let replay = entry.recorder.snapshot_world(&entry.world);
            replay.save_to_path(replay_path).map_err(|err| {
                (
                    -32603,
                    format!(
                        "failed flushing replay to '{}': {err}",
                        replay_path.display()
                    ),
                )
            })?;
        }

        let (all_unit_counts, all_structure_counts) = count_units_and_structures(&entry.world);
        let all_team_credits = collect_team_credits(&entry.world);
        let is_draw = entry.world.is_draw();
        let is_defeat = entry.world.is_defeat();
        let match_over = entry.world.is_match_over();
        let winner_team = entry.world.winner_team().map(|t| t.0);
        let events_json = delta.finalize(&entry.world, viewer, respect_fog);

        let (unit_counts, structure_counts, team_credits) =
            if respect_fog && let Some(vt) = viewer_team {
                (
                    all_unit_counts
                        .into_iter()
                        .filter(|&(t, _)| t == vt.0)
                        .collect(),
                    all_structure_counts
                        .into_iter()
                        .filter(|&(t, _)| t == vt.0)
                        .collect(),
                    all_team_credits
                        .into_iter()
                        .filter(|&(t, _)| t == vt.0)
                        .collect(),
                )
            } else {
                (all_unit_counts, all_structure_counts, all_team_credits)
            };

        let (executed_commands_val, overall_checksum_val, checksums_val) =
            if respect_fog && let Some(vt) = viewer_team {
                let team_cmds = entry
                    .executed_commands_per_team
                    .get(&vt)
                    .copied()
                    .unwrap_or(0);
                (json!(team_cmds), Value::Null, Value::Null)
            } else {
                (
                    json!(entry.world.executed_commands()),
                    Value::String(hex32(&checksums.overall)),
                    checksums_to_json(&checksums),
                )
            };

        Ok(json!({
            "match_id": match_id,
            "tick": checksums.tick.0,
            "ticks_advanced": ticks_advanced,
            "stopped_early": stopped_early,
            "elapsed_ms": checksums.tick.elapsed_ms(),
            "executed_commands": executed_commands_val,
            "unit_counts_per_team": unit_counts,
            "structure_counts_per_team": structure_counts,
            "team_credits": team_credits,
            "winner": winner_team,
            "winner_team": winner_team,
            "is_draw": is_draw,
            "is_defeat": is_defeat,
            "match_over": match_over,
            "events": events_json,
            "overall_checksum_hex": overall_checksum_val,
            "checksums": checksums_val
        }))
    }

    fn check_pending_tick_capacity(
        occupied_pending_ticks: &BTreeSet<Tick>,
        tick: Tick,
    ) -> Result<(), crate::CommandRejection> {
        if !occupied_pending_ticks.contains(&tick)
            && occupied_pending_ticks.len() >= rw_net::replay::MAX_PENDING_COMMAND_TICKS
        {
            return Err(crate::CommandRejection::new(
                "pending_tick_limit",
                format!(
                    "cannot schedule commands across more than {} distinct future ticks",
                    rw_net::replay::MAX_PENDING_COMMAND_TICKS
                ),
            ));
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "enforces batch/per-tick/total queue bounds, decodes shorthand and canonical commands, and validates immediate vs future-tick admission"
    )]
    fn tool_issue_commands(&mut self, args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, ISSUE_COMMANDS_ALLOWED_KEYS)?;
        let match_id = required_str(args, "match_id")?;
        let respect_fog = optional_bool(args, "respect_fog", false)?;
        let raw_cmds = args
            .get("commands")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                (
                    -32602,
                    String::from("missing required array argument 'commands'"),
                )
            })?;

        let stamp = self.next_access_stamp();
        let entry = self
            .matches
            .get_mut(match_id)
            .ok_or_else(|| (-32602, format!("unknown match_id: {match_id}")))?;
        entry.last_accessed = stamp;

        if raw_cmds.is_empty() {
            return Err((-32602, "commands must contain at least one order".into()));
        }
        if raw_cmds.len() > MAX_COMMANDS_PER_BATCH {
            return Err((
                -32602,
                format!(
                    "commands batch length {} exceeds MAX_COMMANDS_PER_BATCH ({MAX_COMMANDS_PER_BATCH})",
                    raw_cmds.len()
                ),
            ));
        }
        let current_tick = entry.world.tick();
        let existing_total_pending: usize = entry
            .pending_cmds
            .iter()
            .filter(|&(&t, _)| t >= current_tick)
            .map(|(_, cmds)| cmds.len())
            .sum();
        if existing_total_pending.saturating_add(raw_cmds.len()) > MAX_TOTAL_PENDING_COMMANDS {
            return Err((
                -32602,
                format!(
                    "pending commands total ({} + {}) exceeds MAX_TOTAL_PENDING_COMMANDS ({MAX_TOTAL_PENDING_COMMANDS})",
                    existing_total_pending,
                    raw_cmds.len()
                ),
            ));
        }
        let mut staged_seq = entry.next_sequence;
        let mut parsed_batch: Vec<(usize, Tick, HeadlessCommand, Option<PlayerId>)> =
            Vec::with_capacity(raw_cmds.len());
        let mut batch_per_tick: BTreeMap<Tick, usize> = BTreeMap::new();

        // 1. Validate syntax, schema, and per-tick capacity for every entry atomically before mutating state.
        for (idx, item) in raw_cmds.iter().enumerate() {
            if !item.is_object() {
                return Err((
                    -32602,
                    String::from("every entry in 'commands' must be a JSON object"),
                ));
            }
            let (tick, cmd, implicit_sandbox_player) = parse_command_value_with_actor(
                item,
                current_tick,
                &entry.world,
                &mut staged_seq,
                respect_fog,
            )?;
            if tick < current_tick {
                return Err((
                    -32602,
                    format!(
                        "cannot schedule command for past tick {} at current tick {}",
                        tick.0, current_tick.0
                    ),
                ));
            }
            let existing_on_tick = entry.pending_cmds.get(&tick).map_or(0, Vec::len);
            let added_on_tick = batch_per_tick.entry(tick).or_insert(0);
            *added_on_tick = added_on_tick.saturating_add(1);
            if existing_on_tick.saturating_add(*added_on_tick) > MAX_PENDING_COMMANDS_PER_TICK {
                return Err((
                    -32602,
                    format!(
                        "pending commands for tick {} ({} + {}) exceeds MAX_PENDING_COMMANDS_PER_TICK ({MAX_PENDING_COMMANDS_PER_TICK})",
                        tick.0, existing_on_tick, *added_on_tick
                    ),
                ));
            }
            parsed_batch.push((idx, tick, cmd, implicit_sandbox_player));
        }

        // 2. Semantic pre-execution validation returning per-command `accepted` / `rejected` diagnostics.
        let mut state = Admission::new(&entry.world, entry.mod_sink.is_some());
        {
            enum ExistingStep<'a> {
                PreQueued(&'a rw_types::StampedCommand),
                Scheduled(&'a PendingHeadlessCommand),
            }
            let mut enq_items: Vec<(PlayerId, u32, u8, usize, ExistingStep<'_>)> = Vec::new();
            if let Some(pre_queued) = entry.world.pending_commands().get(&current_tick) {
                for (idx, sc) in pre_queued.iter().enumerate() {
                    enq_items.push((sc.player, sc.sequence, 0, idx, ExistingStep::PreQueued(sc)));
                }
            }
            let mut direct_items: Vec<&PendingHeadlessCommand> = Vec::new();
            if let Some(pending) = entry.pending_cmds.get(&current_tick) {
                for (orig_idx, item) in pending.iter().enumerate() {
                    if let HeadlessCommand::Replay(ReplayCommand::EnqueuePending(sc)) =
                        &item.command
                    {
                        enq_items.push((
                            sc.player,
                            sc.sequence,
                            1,
                            orig_idx,
                            ExistingStep::Scheduled(item),
                        ));
                    } else {
                        direct_items.push(item);
                    }
                }
            }
            enq_items.sort_by_key(|(p, seq, tier, idx, _)| (*p, *seq, *tier, *idx));
            for (_, _, _, _, step) in enq_items {
                match step {
                    ExistingStep::PreQueued(sc) => state.project_pre_queued(current_tick, sc),
                    ExistingStep::Scheduled(item) => {
                        // A scheduled order can now be ineligible. It reserves nothing,
                        // and step_ticks reports the rejection at dispatch.
                        let _ = state.admit(current_tick, &item.command, item.respect_fog);
                    }
                }
            }
            for item in direct_items {
                // A scheduled order can now be ineligible. It reserves nothing,
                // and step_ticks reports the rejection at dispatch.
                let _ = state.admit(current_tick, &item.command, item.respect_fog);
            }
        }

        let mut accepted_cmds: Vec<(Tick, PendingHeadlessCommand)> =
            Vec::with_capacity(parsed_batch.len());
        let mut accepted_reports: Vec<Value> = Vec::with_capacity(parsed_batch.len());
        let mut rejected_reports: Vec<Value> = Vec::new();
        let mut occupied_pending_ticks: BTreeSet<Tick> = entry
            .pending_cmds
            .iter()
            .filter_map(|(&t, cmds)| (t >= current_tick && !cmds.is_empty()).then_some(t))
            .collect();

        for (idx, tick, cmd, implicit_sandbox_player) in parsed_batch {
            let label = headless_command_label(&cmd);
            let verdict = Self::check_pending_tick_capacity(&occupied_pending_ticks, tick)
                .and_then(|()| {
                    if respect_fog && cmd.is_sandbox_command() {
                        return Err(CommandRejection::new(
                            "sandbox_forbidden_under_fog",
                            "sandbox cheat commands are forbidden when respect_fog is true",
                        ));
                    }
                    if let Some(actor) = implicit_sandbox_player {
                        active_player_team(&entry.world, actor)?;
                    }
                    state.admit(tick, &cmd, respect_fog)
                });
            match verdict {
                Ok(()) => {
                    occupied_pending_ticks.insert(tick);
                    accepted_reports.push(json!({
                        "index": idx, "type": label, "tick": tick.0,
                        "status": "accepted", "provisional": tick > current_tick
                    }));
                    accepted_cmds.push((
                        tick,
                        PendingHeadlessCommand {
                            command: cmd,
                            respect_fog,
                        },
                    ));
                }
                Err(rej) => {
                    rejected_reports.push(json!({
                        "index": idx, "type": label, "tick": tick.0,
                        "status": "rejected", "code": rej.code, "reason": rej.reason
                    }));
                }
            }
        }

        let queued_count = accepted_cmds.len();
        let rejected_count = rejected_reports.len();
        entry.next_sequence = staged_seq;
        for (tick, item) in accepted_cmds {
            entry.pending_cmds.entry(tick).or_default().push(item);
        }

        Ok(json!({
            "match_id": match_id,
            "queued_count": queued_count,
            "accepted_count": queued_count,
            "rejected_count": rejected_count,
            "accepted": accepted_reports,
            "rejected": rejected_reports,
            "current_tick": current_tick.0
        }))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "serializes rich actionable unit state, fair fog-filtered perspective, squads, economy, profiler, winner, and checksums"
    )]
    fn tool_inspect_state(&mut self, args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, INSPECT_STATE_ALLOWED_KEYS)?;
        let match_id = required_str(args, "match_id")?;
        let respect_fog = optional_bool(args, "respect_fog", false)?;
        let include_units = optional_bool(args, "include_units", true)?;

        let stamp = self.next_access_stamp();
        let entry = self
            .matches
            .get_mut(match_id)
            .ok_or_else(|| (-32602, format!("unknown match_id: {match_id}")))?;
        entry.last_accessed = stamp;

        let viewer = parse_viewer_context(args, &entry.world, respect_fog, false)?;
        let viewer_team = viewer.map(|v| v.team);
        let world = &entry.world;
        let snap = world.snapshot();
        let cs = snap.checksums;

        let is_draw = world.is_draw();
        let is_defeat = world.is_defeat();
        let match_over = world.is_match_over();
        let winner = world.winner_team().map(|t| t.0);

        let mut seen_player_ids: BTreeSet<PlayerId> = BTreeSet::new();
        let mut players: Vec<Value> = world
            .config()
            .players
            .iter()
            .filter(|p| !respect_fog || viewer_team.is_none_or(|vt| p.team == vt))
            .map(|p| {
                seen_player_ids.insert(p.id);
                json!({
                    "player_id": p.id.0,
                    "team_id": p.team.0,
                    "name": p.name,
                    "credits": world.player_credits(p.id),
                    "income_per_sec": world.player_income_per_sec(p.id),
                    "income_multiplier_pct": world.config().effective_player_income_pct(p.id, p.team),
                    "unit_count": world.player_unit_count(p.id),
                    "unit_and_queue_count": world.player_unit_and_queue_count(p.id),
                    "share_opt_out": world.is_player_share_opt_out(p.id),
                    "starting_units": world.config().effective_starting_units(p.id).as_str()
                })
            })
            .collect();
        for actor in world.resolved_ai_actors() {
            if seen_player_ids.contains(&actor.player)
                || (respect_fog && viewer_team.is_some_and(|vt| actor.team != vt))
            {
                continue;
            }
            seen_player_ids.insert(actor.player);
            players.push(json!({
                "player_id": actor.player.0,
                "team_id": actor.team.0,
                "name": format!("ScenarioAI-{}", actor.player.0),
                "credits": world.player_credits(actor.player),
                "income_per_sec": world.player_income_per_sec(actor.player),
                "income_multiplier_pct": world.config().effective_player_income_pct(actor.player, actor.team),
                "unit_count": world.player_unit_count(actor.player),
                "unit_and_queue_count": world.player_unit_and_queue_count(actor.player),
                "share_opt_out": world.is_player_share_opt_out(actor.player),
                "starting_units": world.config().effective_starting_units(actor.player).as_str(),
                "is_authored": actor.is_authored,
                "ai_disabled": actor.ai_disabled,
                "is_wave_controller": actor.is_wave_controller
            }));
        }

        let visible_units: Vec<&UnitState> = world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| {
                if u.is_embarked() {
                    return false;
                }
                if respect_fog && let Some(v) = viewer {
                    return v.unit_visibility(world, u) == UnitVisibility::Visible;
                }
                true
            })
            .collect();

        let units_val = if include_units {
            let list: Vec<Value> = visible_units
                .iter()
                .map(|u| {
                    serialize_unit_state(
                        world,
                        u,
                        viewer.filter(|_| respect_fog),
                        entry.mod_sink.is_some(),
                    )
                })
                .collect();
            Value::Array(list)
        } else {
            Value::Null
        };

        let visible_ids: BTreeSet<UnitId> = visible_units.iter().map(|u| u.id).collect();
        let squads = build_squad_summaries(
            &snap,
            respect_fog.then_some(&visible_ids),
            if respect_fog { viewer } else { None },
        );

        let economy: Vec<Value> = snap
            .teams
            .iter()
            .filter(|t| !respect_fog || viewer_team.is_none_or(|vt| t.team == vt))
            .map(|t| {
                json!({
                    "team": t.team.0,
                    "credits": t.credits,
                    "income_per_sec": t.income_per_sec,
                    "unit_count": t.unit_count,
                    "structure_count": t.structure_count
                })
            })
            .collect();

        let total_tiles = usize::from(snap.map_width).saturating_mul(usize::from(snap.map_height));
        let fog_visibility_pct: Vec<Value> = if respect_fog
            && let Some(v) = viewer
            && let Some(vp) = v.isolated_player
        {
            let (visible_tiles, explored_tiles) = if world.fog().is_reveal_all(v.team) {
                (total_tiles, total_tiles)
            } else {
                let mut vis = 0_usize;
                let mut exp = 0_usize;
                for y in 0..i32::from(snap.map_height) {
                    for x in 0..i32::from(snap.map_width) {
                        match world.player_fog_tile_state(vp, TilePos::new(x, y)) {
                            FogState::Visible => {
                                vis = vis.saturating_add(1);
                                exp = exp.saturating_add(1);
                            }
                            FogState::Explored => {
                                exp = exp.saturating_add(1);
                            }
                            FogState::Unexplored => {}
                        }
                    }
                }
                (vis, exp)
            };
            vec![json!({
                "team": v.team.0,
                "player": vp.0,
                "visible_pct": pct_u64(visible_tiles, total_tiles),
                "explored_pct": pct_u64(explored_tiles, total_tiles)
            })]
        } else {
            snap.fog
                .iter()
                .filter(|f| !respect_fog || viewer_team.is_none_or(|vt| f.team == vt))
                .map(|f| {
                    let (visible_tiles, explored_tiles) = if world.fog().is_reveal_all(f.team) {
                        (total_tiles, total_tiles)
                    } else {
                        (
                            count_set_bits(&f.visible, total_tiles),
                            count_set_bits(&f.explored, total_tiles),
                        )
                    };
                    let vis_pct = pct_u64(visible_tiles, total_tiles);
                    let exp_pct = pct_u64(explored_tiles, total_tiles);
                    json!({
                        "team": f.team.0,
                        "visible_pct": vis_pct,
                        "explored_pct": exp_pct
                    })
                })
                .collect()
        };

        let damaged_units = visible_units.iter().filter(|u| u.hp < u.max_hp).count();
        let active_projectiles = if respect_fog && let Some(v) = viewer {
            snap.projectiles
                .iter()
                .filter(|p| v.is_projectile_visible(world, p))
                .count()
        } else {
            snap.projectiles.len()
        };
        let active_wrecks = if respect_fog && let Some(v) = viewer {
            snap.wrecks
                .iter()
                .filter(|w| v.is_tile_visible(world, world.map().world_to_tile(w.pos)))
                .count()
        } else {
            snap.wrecks.len()
        };
        let threat_stats = json!({
            "active_units": visible_units.len(),
            "damaged_units": damaged_units,
            "active_projectiles": active_projectiles,
            "active_wrecks": active_wrecks
        });

        let mod_profiler_stats = entry.mod_sink.as_ref().map_or_else(
            || json!({ "mod_count": entry.mod_count, "memory_used_bytes": 0, "mods": {} }),
            |sink| {
                json!({
                    "mod_count": entry.mod_count,
                    "memory_used_bytes": sink.memory_used_bytes(),
                    "mods": sink.profiler_stats()
                })
            },
        );

        let radar_blips: Vec<Value> = if respect_fog && let Some(v) = viewer {
            let mut blips: Vec<(i32, i32, MoveDomain, f64, f64)> = world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| {
                    !u.is_embarked()
                        && !v.owns_unit(u.team, u.owner)
                        && v.unit_visibility(world, u) == UnitVisibility::RadarBlip
                })
                .map(|u| {
                    (
                        u.pos.y.to_raw(),
                        u.pos.x.to_raw(),
                        u.move_domain,
                        round3(u.pos.x.to_f64()),
                        round3(u.pos.y.to_f64()),
                    )
                })
                .collect();
            blips.sort_by_key(|&(ry, rx, _, _, _)| (ry, rx));
            blips
                .into_iter()
                .map(|(_, _, domain, x, y)| {
                    json!({
                        "x": x,
                        "y": y,
                        "domain": format!("{domain:?}")
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        let remembered_structures: Vec<Value> = if respect_fog
            && let Some(v) = viewer
            && !world.fog().is_reveal_all(v.team)
        {
            world
                .fog()
                .remembered_structures(v.team)
                .filter(|rem| v.tile_state(world, rem.tile) == FogState::Explored)
                .map(|rem| {
                    let code_name = world
                        .registry()
                        .unit(rem.unit_type)
                        .map_or("unknown", |p| p.code_name.as_str());
                    json!({
                        "unit_type": rem.unit_type.0,
                        "code_name": code_name,
                        "team": rem.team.0,
                        "tile_x": rem.tile.x,
                        "tile_y": rem.tile.y,
                        "is_complete": rem.is_complete
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        let (executed_commands_val, profiler_val, checksums_val) =
            if respect_fog && let Some(vt) = viewer_team {
                let team_cmds = entry
                    .executed_commands_per_team
                    .get(&vt)
                    .copied()
                    .unwrap_or(0);
                (json!(team_cmds), Value::Null, Value::Null)
            } else {
                (
                    json!(world.executed_commands()),
                    mod_profiler_stats,
                    checksums_to_json(&cs),
                )
            };

        let wrecks: Vec<Value> = world
            .wrecks()
            .dense_slice()
            .iter()
            .filter(|w| {
                w.remaining_credits > 0
                    && w.decay_ticks > 0
                    && (!respect_fog
                        || viewer.is_none_or(|v| {
                            v.is_tile_visible(world, world.map().world_to_tile(w.pos))
                        }))
            })
            .map(|w| {
                let code_name = world
                    .registry()
                    .unit(w.unit_type)
                    .map_or("unknown", |p| p.code_name.as_str());
                json!({
                    "id": { "index": w.id.index, "generation": w.id.generation },
                    "unit_type": w.unit_type.0,
                    "code_name": code_name,
                    "x": round3(w.pos.x.to_f64()),
                    "y": round3(w.pos.y.to_f64()),
                    "remaining_credits": w.remaining_credits,
                    "decay_ticks": w.decay_ticks
                })
            })
            .collect();

        let survival_val = world.survival_state().map_or(Value::Null, |surv| {
            json!({
                "wave_number": surv.wave_number,
                "timer_ticks": surv.timer_ticks,
                "banner_ticks": surv.banner_ticks,
                "next_wave_preview": world.survival_next_wave_preview(),
                "last_wave_summary": surv.last_wave_summary,
                "classic_waves": surv.classic_waves,
                "custom_mode": surv.custom_mode,
                "difficulty": surv.difficulty,
                "defeated": surv.defeated,
                "wave_team": surv.wave_team.0,
                "wave_player": surv.wave_player.0,
                "spawn_point_count": surv.spawn_points.len(),
                "active_marker_count": surv.active_markers.len()
            })
        });

        let scenario_val = world.scenario_runtime().map_or(Value::Null, |rt| {
            let (objectives_total, objectives_completed) =
                world
                    .map()
                    .scenario
                    .as_ref()
                    .map_or((0_usize, 0_usize), |sc| {
                        let mut total = 0_usize;
                        let mut completed = 0_usize;
                        for (idx, trig) in sc.triggers.iter().enumerate() {
                            if matches!(trig.kind, rw_sim::ScenarioTriggerKind::Objective { .. }) {
                                total = total.saturating_add(1);
                                if rt
                                    .trigger_states
                                    .get(idx)
                                    .is_some_and(|st| st.exec_count > 0 || st.activated_once)
                                {
                                    completed = completed.saturating_add(1);
                                }
                            }
                        }
                        (total, completed)
                    });
            let active_map_texts: Vec<Value> = world
                .scenario_active_map_texts()
                .iter()
                .filter(|mt| {
                    if !respect_fog {
                        return true;
                    }
                    let Some(v) = viewer else {
                        return true;
                    };
                    let pos = rw_types::Vec2Fx::new(
                        rw_types::Fixed::from_raw(mt.pos_x_raw),
                        rw_types::Fixed::from_raw(mt.pos_y_raw),
                    );
                    v.is_tile_explored(world, world.map().world_to_tile(pos))
                })
                .map(|mt| {
                    json!({
                        "trigger_id": mt.trigger_id,
                        "text": mt.text,
                        "x": round3(rw_types::Fixed::from_raw(mt.pos_x_raw).to_f64()),
                        "y": round3(rw_types::Fixed::from_raw(mt.pos_y_raw).to_f64()),
                        "style": mt.style
                    })
                })
                .collect();
            let team_tags: BTreeMap<String, Vec<String>> = rt
                .team_tags
                .iter()
                .filter(|&(&t, _)| !respect_fog || viewer_team.is_none_or(|vt| vt.0 == t))
                .map(|(&t, tags)| (t.to_string(), tags.iter().cloned().collect()))
                .collect();
            json!({
                "objectives_total": objectives_total,
                "objectives_completed": objectives_completed,
                "active_map_texts": active_map_texts,
                "triggered_messages": world.scenario_triggered_messages(),
                "team_tags": team_tags,
                "scripted_outcome": rt.scripted_outcome
            })
        });

        Ok(json!({
            "match_id": match_id,
            "tick": cs.tick.0,
            "tick_hz": SIM_TICK_HZ,
            "game_mode": world.config().game_mode,
            "fog_mode": world.config().effective_fog_mode().as_str(),
            "nukes_enabled": world.nukes_allowed() && world.config().nukes_enabled,
            "elevation_tactics": world.config().elevation_tactics,
            "fog_of_war": !matches!(world.config().effective_fog_mode(), FogMode::None),
            "starting_units": world.config().starting_units.as_str(),
            "revealed_map": world.config().revealed_map,
            "shared_control": world.config().shared_control,
            "win_condition": format!("{:?}", world.config().win_condition),
            "unit_cap_per_team": world.config().effective_unit_cap(),
            "executed_commands": executed_commands_val,
            "winner": winner,
            "winner_team": winner,
            "is_draw": is_draw,
            "is_defeat": is_defeat,
            "match_over": match_over,
            "survival": survival_val,
            "scenario": scenario_val,
            "players": players,
            "economy": economy,
            "units": units_val,
            "wrecks": wrecks,
            "radar_blips": radar_blips,
            "remembered_structures": remembered_structures,
            "squads": squads,
            "fog_visibility_pct": fog_visibility_pct,
            "threat_stats": threat_stats,
            "mod_profiler_stats": profiler_val,
            "checksums": checksums_val
        }))
    }

    fn tool_save_match(&mut self, args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, SAVE_MATCH_ALLOWED_KEYS)?;
        let match_id = required_str(args, "match_id")?;
        let path_str = required_str(args, "path")?;
        let save_name = optional_non_empty_str(args, "save_name")?.unwrap_or(match_id);
        let confined_path =
            paths::confine_write_path(Path::new(path_str)).map_err(|err| (-32602, err))?;

        let stamp = self.next_access_stamp();
        let entry = self
            .matches
            .get_mut(match_id)
            .ok_or_else(|| (-32602, format!("unknown match_id: {match_id}")))?;
        entry.last_accessed = stamp;

        let cfg = entry.world.config();
        let ai_difficulties: Vec<u8> = cfg
            .players
            .iter()
            .map(|slot| {
                let diff = entry
                    .ai_difficulties
                    .get(&slot.id.0)
                    .copied()
                    .or_else(|| {
                        entry
                            .ai_commanders
                            .iter()
                            .find(|(pid, _, _)| *pid == slot.id)
                            .map(|(_, _, commander)| commander.difficulty())
                    })
                    .unwrap_or(AiDifficulty::Medium);
                ai_difficulty_to_code(diff)
            })
            .collect();
        let current_tick = entry.world.tick();
        let (pending_commands, pending_respect_fog) =
            collect_save_pending_commands(&entry.pending_cmds, current_tick, &cfg.players);
        let mut ai_commander_states: Vec<(PlayerId, Vec<u8>)> =
            Vec::with_capacity(entry.ai_commanders.len());
        for (player_id, _, commander) in &entry.ai_commanders {
            let blob = commander.to_state_bytes().map_err(|err| {
                (
                    -32603,
                    format!(
                        "failed serializing AI state for player {}: {err}",
                        player_id.0
                    ),
                )
            })?;
            ai_commander_states.push((*player_id, blob));
        }

        let save = MatchSave::capture(save_name, &entry.recorder, &entry.world)
            .with_random_starts(entry.random_starts)
            .with_ai_difficulties(ai_difficulties)
            .with_shared_control(entry.shared_control)
            .with_sandbox(entry.is_sandbox)
            .with_starting_units(cfg.starting_units)
            .with_revealed_map(cfg.revealed_map)
            .with_pending_commands_and_fog(pending_commands, pending_respect_fog)
            .with_next_sequence(entry.next_sequence)
            .with_ai_commander_states(ai_commander_states);
        save.save_to_path(&confined_path).map_err(|err| {
            (
                -32603,
                format!("failed atomically writing .rws save to '{path_str}': {err}"),
            )
        })?;
        let bytes_written = std::fs::metadata(&confined_path).map_or(0, |m| m.len());

        Ok(json!({
            "match_id": match_id,
            "path": path_str,
            "save_name": save.save_name,
            "unit_cap_per_team":cfg.effective_unit_cap(),
            "starting_units": save.starting_units.as_str(),
            "revealed_map": save.revealed_map,
            "shared_control": save.shared_control,
            "is_sandbox": save.is_sandbox,
            "tick": save.expected_checksum.tick.0,
            "bytes_written": bytes_written,
            "overall_checksum_hex": hex32(&save.expected_checksum.overall),
            "checksums": checksums_to_json(&save.expected_checksum)
        }))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "loads .rws MatchSave, resolves matching map & mod pack, restores SimWorld + Luau hooks + ReplayRecorder + optional AI"
    )]
    fn tool_load_match(&mut self, args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, LOAD_MATCH_ALLOWED_KEYS)?;
        let path_str = required_str(args, "path")?;
        let export_replay_path = replay_export_path(args)?;
        let maps_dir_arg = optional_non_empty_str(args, "maps_dir")?;
        let mods_dir_arg = optional_non_empty_str(args, "mods_dir")?;
        let enable_ai_opponents = optional_bool(args, "enable_ai_opponents", false)?;
        let explicit_pending_respect_fog = match args.get("pending_respect_fog") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_bool().ok_or_else(|| {
                (
                    -32602,
                    String::from("argument 'pending_respect_fog' must be a boolean"),
                )
            })?),
        };
        let explicit_default_ai_difficulty = match args.get("ai_difficulty") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let raw = v
                    .as_str()
                    .ok_or_else(|| (-32602, String::from("'ai_difficulty' must be a string")))?;
                let parsed = parse_ai_difficulty_str(raw)
                    .ok_or_else(|| (-32602, format!("invalid ai_difficulty '{raw}'")))?;
                Some(parsed)
            }
        };
        let default_ai_difficulty = explicit_default_ai_difficulty.unwrap_or(AiDifficulty::Medium);
        let confined_path =
            paths::confine_read_path(Path::new(path_str)).map_err(|err| (-32602, err))?;
        if export_replay_path.as_ref() == Some(&confined_path) {
            return Err((
                -32602,
                "export_replay_path must differ from the save path".into(),
            ));
        }
        let confined_maps_dir = match maps_dir_arg {
            Some(d) => Some(paths::confine_read_dir(Path::new(d)).map_err(|err| (-32602, err))?),
            None => None,
        };
        let confined_mods_dir = match mods_dir_arg {
            Some(d) => Some(paths::confine_read_dir(Path::new(d)).map_err(|err| (-32602, err))?),
            None => None,
        };

        let save = MatchSave::load_from_path(&confined_path).map_err(|err| {
            (
                -32602,
                format!("failed loading .rws save '{path_str}': {err}"),
            )
        })?;
        let cfg = &save.replay.header.config;
        let seed = save.replay.header.seed;
        let game_mode = cfg.game_mode.clone();

        let mut mods = resolve_mods_for_replay_header(&save.replay, confined_mods_dir.as_deref())?;
        let (initial_map, map_source) = resolve_map_for_replay_header(
            &save.replay,
            confined_maps_dir.as_deref(),
            mods.pack.as_deref(),
        )?;
        let resolved_load_mode = resolve_game_mode_proto(mods.pack.as_deref(), Some(&game_mode))
            .ok()
            .flatten()
            .cloned();
        let map_has_survival = initial_map
            .scenario
            .as_ref()
            .and_then(|sc| sc.map_type.as_deref())
            .is_some_and(|mt| mt.eq_ignore_ascii_case("survival"))
            || cfg.mode_rules.is_some_and(|r| r.is_survival);
        let restore_mode = resolve_survival_roster_mode(
            mods.pack.as_deref(),
            resolved_load_mode.as_ref(),
            map_has_survival,
        )
        .filter(|gm| has_custom_survival_rosters(gm))
        .cloned();
        let (mut world, mut recorder) =
            restore_for_resume(&save, &initial_map, &mut mods, restore_mode)?;
        if let Some(gm) = resolved_load_mode.as_ref()
            && save.replay.header.config.mode_rules.is_none()
            && save.replay.header.world_rules.is_none()
            && gm.tech_level_cap != world.max_tech_level()
        {
            world.set_max_tech_level(gm.tech_level_cap);
        }
        if let Some(roster_gm) = resolve_survival_roster_mode(
            mods.pack.as_deref(),
            resolved_load_mode.as_ref(),
            world.survival_state().is_some(),
        ) {
            world.configure_survival_rosters(
                roster_gm.survival_normal_roster(),
                roster_gm.survival_boss_roster(),
            );
        }
        let elevation_tactics = world.config().elevation_tactics;
        let world_nukes_allowed = world.nukes_allowed();
        let mod_count = mods.pack.as_ref().map_or(0, |pack| pack.manifests.len());

        let is_sandbox_save = save.is_sandbox || world.is_sandbox();
        let effective_team_count = world_team_count(&world);
        let slot_count = u8::try_from(cfg.players.len())
            .unwrap_or(effective_team_count)
            .max(1);
        let valid_player_ids = collect_valid_ai_player_ids(&world);
        let explicit_per_slot_difficulties = parse_ai_difficulties_for_players(
            args.get("ai_difficulties"),
            &valid_player_ids,
            slot_count,
        )?;
        let active_ai_actors = world.active_ai_actors();
        let validated_ai_states = validate_saved_ai_commander_states(
            &world,
            &active_ai_actors,
            &save.ai_commander_states,
        )
        .map_err(|err| (-32602, err))?;
        let mut saved_slot_difficulties: BTreeMap<u8, AiDifficulty> = BTreeMap::new();
        let mut effective_per_slot_difficulties: BTreeMap<u8, AiDifficulty> = BTreeMap::new();
        for actor in &active_ai_actors {
            let saved_diff = actor
                .locked_ai_difficulty
                .map(ai_difficulty_from_scenario)
                .or_else(|| {
                    cfg.players
                        .iter()
                        .position(|s| s.id == actor.player)
                        .and_then(|idx| save.ai_difficulties.get(idx).copied())
                        .map(ai_difficulty_from_code)
                })
                .or_else(|| {
                    validated_ai_states
                        .get(&actor.player)
                        .map(|(_, state)| state.difficulty)
                })
                .unwrap_or(default_ai_difficulty);
            saved_slot_difficulties.insert(actor.player.0, saved_diff);
            let resolved = if let Some(locked) = actor.locked_ai_difficulty {
                ai_difficulty_from_scenario(locked)
            } else {
                explicit_per_slot_difficulties
                    .get(&actor.player.0)
                    .copied()
                    .or(explicit_default_ai_difficulty)
                    .unwrap_or(saved_diff)
            };
            effective_per_slot_difficulties.insert(actor.player.0, resolved);
        }
        let allow_starter_units = world.can_produce_starter_units();
        let (mut ai_commanders, ai_diff_report, effective_per_slot_difficulties) =
            build_ai_commanders(
                &world,
                enable_ai_opponents,
                default_ai_difficulty,
                &effective_per_slot_difficulties,
                cfg.nukes_enabled && world.nukes_allowed(),
                allow_starter_units,
            );
        // Restore persisted AiCommander internal state (timers, intel memory, build targets,
        // wave hysteresis, production tracking) so resumed AI matches uninterrupted play, while
        // still honoring any map lock or explicit difficulty override passed to `load_match`.
        if enable_ai_opponents && !validated_ai_states.is_empty() {
            let mut states_by_player = validated_ai_states;
            for (&saved_pid, &(team, ref state)) in &states_by_player {
                if !ai_commanders.iter().any(|(pid, _, _)| *pid == saved_pid) {
                    let initial_diff = world
                        .scenario_locked_ai_difficulty(saved_pid)
                        .map(ai_difficulty_from_scenario_lock)
                        .or_else(|| explicit_per_slot_difficulties.get(&saved_pid.0).copied())
                        .or(explicit_default_ai_difficulty)
                        .unwrap_or(state.difficulty);
                    let commander = AiCommander::new(team, saved_pid)
                        .with_difficulty(initial_diff)
                        .with_nukes_enabled(cfg.nukes_enabled && world.nukes_allowed())
                        .with_allow_starter_units(allow_starter_units);
                    ai_commanders.push((saved_pid, team, commander));
                }
            }
            for (player_id, _, commander) in &mut ai_commanders {
                if let Some((_, state)) = states_by_player.remove(player_id) {
                    commander.try_restore_state(state).map_err(|err| {
                        (
                            -32602,
                            format!(
                                "failed restoring saved AI state for player {}: {err}",
                                player_id.0
                            ),
                        )
                    })?;
                    if let Some(override_diff) = world
                        .scenario_locked_ai_difficulty(*player_id)
                        .map(ai_difficulty_from_scenario_lock)
                        .or_else(|| explicit_per_slot_difficulties.get(&player_id.0).copied())
                        .or(explicit_default_ai_difficulty)
                        .or_else(|| effective_per_slot_difficulties.get(&player_id.0).copied())
                    {
                        commander.set_difficulty(override_diff);
                    }
                    commander.set_nukes_enabled(cfg.nukes_enabled && world.nukes_allowed());
                    commander.set_allow_starter_units(world.can_produce_starter_units());
                }
            }
        }

        let mut executed_commands_per_team: BTreeMap<TeamId, u64> = BTreeMap::new();
        for frame in &save.replay.frames {
            record_executed_commands_per_team(
                &mut executed_commands_per_team,
                &frame.commands,
                &world,
            );
        }
        // Apply replayable per-player AI income multiplier transitions ONLY for non-locked seats
        // explicitly overridden to a different AI difficulty tier on load,
        // while enforcing map-locked `lockAiDifficulty` multipliers authoritatively.
        let has_explicit_ai_override =
            explicit_default_ai_difficulty.is_some() || !explicit_per_slot_difficulties.is_empty();
        if enable_ai_opponents && has_explicit_ai_override {
            let current_tick = world.tick();
            let mut override_requests: Vec<(PlayerId, rw_sim::ScenarioAiDifficulty)> = Vec::new();
            for actor in &active_ai_actors {
                let Some(resolved) = actor
                    .locked_ai_difficulty
                    .map(ai_difficulty_from_scenario)
                    .or_else(|| explicit_per_slot_difficulties.get(&actor.player.0).copied())
                    .or(explicit_default_ai_difficulty)
                else {
                    continue;
                };
                let was_active_ai = save
                    .ai_commander_states
                    .iter()
                    .any(|(pid, _)| *pid == actor.player);
                if actor.locked_ai_difficulty.is_none()
                    && was_active_ai
                    && saved_slot_difficulties.get(&actor.player.0).copied() == Some(resolved)
                {
                    continue;
                }
                override_requests.push((actor.player, ai_difficulty_to_scenario(resolved)));
            }
            let prev_multipliers: BTreeMap<PlayerId, u16> = override_requests
                .iter()
                .map(|&(pid, _)| {
                    let team = resolve_world_player_team(&world, pid).unwrap_or(TeamId(pid.0));
                    let cur = world
                        .config()
                        .player_income_multiplier_pct
                        .get(&pid.0)
                        .or_else(|| world.config().team_income_multiplier_pct.get(&team.0))
                        .copied()
                        .unwrap_or(100);
                    (pid, cur)
                })
                .collect();
            let resolved_overrides =
                world.resolve_and_apply_locked_ai_difficulties(&override_requests);
            for (pid, effective_tier) in resolved_overrides {
                let desired_mult = effective_tier.income_multiplier_pct();
                let current_mult = prev_multipliers.get(&pid).copied().unwrap_or(100);
                if desired_mult != current_mult {
                    recorder
                        .try_record_player_income_multiplier_transition(
                            current_tick,
                            pid,
                            desired_mult,
                        )
                        .map_err(|err| {
                            (
                                -32602,
                                format!("cannot record AI difficulty override in replay: {err}"),
                            )
                        })?;
                }
            }
        } else {
            let _ = world.resolve_and_apply_locked_ai_difficulties(&[]);
        }
        let (_, next_sequence) = save.resume_commands();
        let mut pending_cmds: BTreeMap<Tick, Vec<PendingHeadlessCommand>> = BTreeMap::new();
        for ((c_tick, commands), (f_tick, flags)) in save
            .pending_commands
            .iter()
            .zip(save.pending_respect_fog.iter())
        {
            if c_tick != f_tick || commands.len() != flags.len() {
                return Err((
                    -32602,
                    format!(
                        "misaligned pending_respect_fog at tick {}: {} flags vs {} commands",
                        c_tick.0,
                        flags.len(),
                        commands.len()
                    ),
                ));
            }
            if *c_tick < save.expected_checksum.tick || commands.is_empty() {
                continue;
            }
            let slot = pending_cmds.entry(*c_tick).or_default();
            for (rc, &saved_flag) in commands.iter().zip(flags.iter()) {
                slot.push(PendingHeadlessCommand {
                    command: HeadlessCommand::Replay(rc.clone()),
                    respect_fog: explicit_pending_respect_fog.unwrap_or(saved_flag),
                });
            }
        }

        let checksums = world.checksums();
        let (unit_counts, structure_counts) = count_units_and_structures(&world);
        let team_credits = collect_team_credits(&world);
        let player_credits = collect_player_credits(&world);
        write_initial_replay(export_replay_path.as_deref(), &recorder, checksums)?;
        let match_id = format!("match-{}", self.next_match_id);
        self.next_match_id = self.next_match_id.saturating_add(1);

        let tick0_cmds: &[ReplayCommand] = save
            .replay
            .frames
            .iter()
            .find(|f| f.tick == Tick::ZERO)
            .map(|f| f.commands.as_slice())
            .or_else(|| {
                save.pending_commands
                    .iter()
                    .find(|(t, cmds)| *t == Tick::ZERO && !cmds.is_empty())
                    .map(|(_, cmds)| cmds.as_slice())
            })
            .unwrap_or(&[]);
        let (spawn_teams, inferred_random_starts) = derive_spawn_teams_and_random_starts(
            &initial_map,
            &cfg.players,
            tick0_cmds,
            tick0_cmds.is_empty(),
        );
        let random_starts = save.random_starts || inferred_random_starts;
        self.evict_lru_if_full();
        let stamp = self.next_access_stamp();
        self.matches.insert(
            match_id.clone(),
            HeadlessMatch {
                world,
                initial_map: initial_map.clone(),
                map_source: map_source.clone(),
                registry: mods.registry,
                loaded_mod_pack: mods.pack,
                unit_atlas: None,
                seed,
                game_mode: game_mode.clone(),
                recorder,
                mod_sink: mods.sink,
                mod_count,
                ai_commanders,
                ai_difficulties: effective_per_slot_difficulties,
                shared_control: save.shared_control,
                is_sandbox: is_sandbox_save,
                random_starts,
                spawn_teams,
                pending_cmds,
                executed_commands_per_team,
                export_replay_path,
                next_sequence,
                last_accessed: stamp,
            },
        );

        Ok(json!({
            "match_id": match_id,
            "path": path_str,
            "save_name": save.save_name,
            "unit_cap_per_team":cfg.effective_unit_cap(),
            "seed": seed,
            "map_id": cfg.map_id,
            "map_source":map_source,
            "map_hash_hex":hex32(&initial_map.content_hash()),
            "map_width": initial_map.width,
            "map_height": initial_map.height,
            "team_count": effective_team_count,
            "game_mode": game_mode,
            "fog_mode": cfg.effective_fog_mode().as_str(),
            "nukes_enabled": cfg.nukes_enabled && world_nukes_allowed,
            "elevation_tactics": elevation_tactics,
            "starting_units": save.starting_units.as_str(),
            "revealed_map": save.revealed_map,
            "shared_control": save.shared_control,
            "is_sandbox": is_sandbox_save,
            "tick": checksums.tick.0,
            "enable_ai_opponents": enable_ai_opponents,
            "ai_difficulties": ai_diff_report,
            "unit_counts_per_team": unit_counts,
            "structure_counts_per_team": structure_counts,
            "team_credits": team_credits,
            "player_credits": player_credits,
            "overall_checksum_hex": hex32(&checksums.overall),
            "checksums": checksums_to_json(&checksums),
            "status": "resumed"
        }))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "parses frame render options, syncs the mod sprite atlas, renders PNG, and formats MCP response"
    )]
    fn tool_render_frame(&mut self, args: &Value) -> Result<ToolCallOutcome, (i32, String)> {
        reject_unknown_keys(args, RENDER_FRAME_ALLOWED_KEYS)?;
        let match_id = required_str(args, "match_id")?;
        let respect_fog = optional_bool(args, "respect_fog", false)?;
        let width_u64 = optional_u64(args, "width", 512)?;
        let height_u64 = optional_u64(args, "height", 512)?;
        if !(64..=1920).contains(&width_u64) {
            return Err((
                -32602,
                format!("width must be between 64 and 1920 (got {width_u64})"),
            ));
        }
        if !(64..=1080).contains(&height_u64) {
            return Err((
                -32602,
                format!("height must be between 64 and 1080 (got {height_u64})"),
            ));
        }
        let width = u32::try_from(width_u64).unwrap_or(512);
        let height = u32::try_from(height_u64).unwrap_or(512);
        let output_path = optional_non_empty_str(args, "output_path")?;
        let confined_output_path = match output_path {
            Some(p) => Some(paths::confine_write_path(Path::new(p)).map_err(|err| (-32602, err))?),
            None => None,
        };
        let include_image_content = optional_bool(args, "include_image_content", true)?;

        let center = match (args.get("center_x"), args.get("center_y")) {
            (None | Some(Value::Null), None | Some(Value::Null)) => None,
            (Some(cx), Some(cy)) => {
                let x = parse_finite_f32(cx, "center_x")?;
                let y = parse_finite_f32(cy, "center_y")?;
                Some([x, y])
            }
            _ => {
                return Err((
                    -32602,
                    String::from("center_x and center_y must both be provided when framing camera"),
                ));
            }
        };
        let zoom = match args.get("zoom") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let z = parse_finite_f32(v, "zoom")?;
                if z <= 0.0 {
                    return Err((-32602, String::from("'zoom' must be > 0")));
                }
                Some(z)
            }
        };

        let stamp = self.next_access_stamp();
        let entry = self
            .matches
            .get_mut(match_id)
            .ok_or_else(|| (-32602, format!("unknown match_id: {match_id}")))?;
        entry.last_accessed = stamp;

        let viewer = parse_viewer_context(args, &entry.world, respect_fog, true)?
            .unwrap_or(ViewerContext::team_only(TeamId(0)));
        let viewer_team = viewer.team;
        let viewer_player = viewer.isolated_player.or(viewer.player);

        let atlas = entry.unit_atlas.get_or_insert_with(|| {
            crate::render_frame::build_headless_unit_atlas(
                &entry.registry,
                entry.loaded_mod_pack.as_deref(),
            )
        });
        let rendered = crate::render_frame::render_world_frame_png_with_atlas(
            &entry.world,
            atlas,
            RenderFrameRequest {
                viewer_team,
                viewer_player,
                respect_fog,
                width,
                height,
                center,
                zoom,
            },
            confined_output_path.as_deref(),
        )
        .map_err(|err| (-32603, err))?;

        let png_base64 = encode_base64(&rendered.png_bytes);
        let payload = json!({
            "match_id": match_id,
            "tick": entry.world.tick().0,
            "team": viewer_team.0,
            "respect_fog": respect_fog,
            "width": rendered.width,
            "height": rendered.height,
            "camera_center": [round3(f64::from(rendered.camera_center[0])), round3(f64::from(rendered.camera_center[1]))],
            "zoom": round3(f64::from(rendered.zoom)),
            "visible_units": rendered.visible_units,
            "radar_blips": rendered.radar_blips,
            "fog_ghosts": rendered.fog_ghosts,
            "draw_calls": rendered.draw_calls,
            "byte_len": rendered.png_bytes.len(),
            "mime_type": "image/png",
            "output_path": output_path,
            "png_base64": png_base64
        });

        if include_image_content {
            Ok(ToolCallOutcome::JsonWithImage {
                payload,
                image_base64: png_base64,
                mime_type: "image/png",
            })
        } else {
            Ok(ToolCallOutcome::Json(payload))
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles both path-based and live match_id replay verification with mode-aware hooks"
    )]
    fn tool_verify_replay(&mut self, args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, VERIFY_REPLAY_ALLOWED_KEYS)?;
        let path_arg = optional_non_empty_str(args, "path")?;
        let match_id_arg = optional_non_empty_str(args, "match_id")?;
        let maps_dir_arg = optional_non_empty_str(args, "maps_dir")?;
        let mods_dir_arg = optional_non_empty_str(args, "mods_dir")?;
        let confined_maps_dir = match maps_dir_arg {
            Some(d) => Some(paths::confine_read_dir(Path::new(d)).map_err(|err| (-32602, err))?),
            None => None,
        };
        let confined_mods_dir = match mods_dir_arg {
            Some(d) => Some(paths::confine_read_dir(Path::new(d)).map_err(|err| (-32602, err))?),
            None => None,
        };

        match (path_arg, match_id_arg) {
            (Some(_), Some(_)) => Err((
                -32602,
                String::from("verify_replay accepts either 'path' or 'match_id', not both"),
            )),
            (None, None) => Err((
                -32602,
                String::from("verify_replay requires either 'path' or 'match_id'"),
            )),
            (Some(path_str), None) => {
                let confined_path =
                    paths::confine_read_path(Path::new(path_str)).map_err(|err| (-32602, err))?;

                let replay = ReplayFile::load_from_path(&confined_path)
                    .map_err(|err| (-32602, format!("replay load error: {err}")))?;
                let mut mods =
                    resolve_mods_for_replay_header(&replay, confined_mods_dir.as_deref())?;
                let (map, map_source) = resolve_map_for_replay_header(
                    &replay,
                    confined_maps_dir.as_deref(),
                    mods.pack.as_deref(),
                )?;
                let explicit_mode = resolve_game_mode_proto(
                    mods.pack.as_deref(),
                    Some(&replay.header.config.game_mode),
                )
                .ok()
                .flatten();
                let map_has_survival = map
                    .scenario
                    .as_ref()
                    .and_then(|sc| sc.map_type.as_deref())
                    .is_some_and(|mt| mt.eq_ignore_ascii_case("survival"))
                    || replay
                        .header
                        .config
                        .mode_rules
                        .is_some_and(|r| r.is_survival);
                let replay_mode = resolve_survival_roster_mode(
                    mods.pack.as_deref(),
                    explicit_mode,
                    map_has_survival,
                )
                .or(explicit_mode)
                .cloned();
                let report = verify_replay_with_mode_and_hooks(
                    &replay,
                    Some(map),
                    Some(mods.registry),
                    replay_mode,
                    mods.sink
                        .as_mut()
                        .map(|s| s as &mut dyn rw_sim::ModEventSink),
                )
                .map_err(|err| (-32602, format!("replay verification error: {err}")))?;

                Ok(json!({
                    "path": path_str,
                    "passed": report.passed,
                    "verified": report.passed,
                    "seed": replay.header.seed,
                    "game_mode": replay.header.config.game_mode,
                    "team_count": replay.header.config.players.len(),
                    "frame_count": replay.frames.len(),
                    "unit_cap_per_team":replay.header.config.effective_unit_cap(),
                    "map_id":replay.header.config.map_id,
                    "map_source":map_source,
                    "map_hash_hex":hex32(&replay.header.map_hash),
                    "ticks_simulated": report.ticks_simulated,
                    "checkpoints_verified": report.checkpoints_verified,
                    "checkpoints_total": replay.checkpoints.len(),
                    "actual_checksum_hex": hex32(&report.final_checksum.overall),
                    "checksums": checksums_to_json(&report.final_checksum),
                    "desync": report.desync
                }))
            }
            (None, Some(match_id)) => {
                let stamp = self.next_access_stamp();
                let entry = self
                    .matches
                    .get_mut(match_id)
                    .ok_or_else(|| (-32602, format!("unknown match_id: {match_id}")))?;
                entry.last_accessed = stamp;

                let replay = entry.recorder.snapshot_world(&entry.world);
                // Strictly reuse the match's original immutable `LoadedModPack` (NEVER silently
                // re-reading modified mod files from disk!).
                let mut replay_sink = if let Some(pack) = entry.loaded_mod_pack.as_ref() {
                    let (sink, _) = build_mod_sink_from_pack(pack, entry.seed, &entry.game_mode)?;
                    Some(sink)
                } else {
                    None
                };
                let explicit_mode = resolve_game_mode_proto(
                    entry.loaded_mod_pack.as_deref(),
                    Some(&entry.game_mode),
                )
                .ok()
                .flatten();
                let replay_mode = resolve_survival_roster_mode(
                    entry.loaded_mod_pack.as_deref(),
                    explicit_mode,
                    entry.world.survival_state().is_some(),
                )
                .or(explicit_mode)
                .cloned();
                let report = verify_replay_with_mode_and_hooks(
                    &replay,
                    Some(entry.initial_map.clone()),
                    Some(Arc::clone(&entry.registry)),
                    replay_mode,
                    replay_sink
                        .as_mut()
                        .map(|s| s as &mut dyn rw_sim::ModEventSink),
                )
                .map_err(|err| (-32603, err.to_string()))?;

                Ok(json!({
                    "match_id": match_id,
                    "map_source":entry.map_source,
                    "passed": report.passed,
                    "verified": report.passed,
                    "seed": replay.header.seed,
                    "game_mode": replay.header.config.game_mode,
                    "team_count": replay.header.config.players.len(),
                    "frame_count": replay.frames.len(),
                    "unit_cap_per_team":replay.header.config.effective_unit_cap(),
                    "map_id":replay.header.config.map_id,
                    "map_hash_hex":hex32(&replay.header.map_hash),
                    "ticks_simulated": report.ticks_simulated,
                    "checkpoints_verified": report.checkpoints_verified,
                    "checkpoints_total": replay.checkpoints.len(),
                    "actual_checksum_hex": hex32(&report.final_checksum.overall),
                    "checksums": checksums_to_json(&report.final_checksum),
                    "desync": report.desync
                }))
            }
        }
    }

    fn tool_validate_assets(args: &Value) -> Result<Value, (i32, String)> {
        reject_unknown_keys(args, VALIDATE_ASSETS_ALLOWED_KEYS)?;
        let check_mods = optional_bool(args, "check_mods", true)?;
        let check_maps = optional_bool(args, "check_maps", true)?;
        let mods_dir = optional_non_empty_str(args, "mods_dir")?;
        let maps_dir = optional_non_empty_str(args, "maps_dir")?;

        if !check_mods && !check_maps {
            return Err((
                -32602,
                String::from("at least one of 'check_mods' or 'check_maps' must be true"),
            ));
        }

        let confined_mods_dir = match mods_dir {
            Some(d) => Some(paths::confine_read_dir(Path::new(d)).map_err(|err| (-32602, err))?),
            None => None,
        };
        let confined_maps_dir = match maps_dir {
            Some(d) => Some(paths::confine_read_dir(Path::new(d)).map_err(|err| (-32602, err))?),
            None => None,
        };

        let mut all_valid = true;
        let mut all_errors: Vec<String> = Vec::new();

        let mods_val = if check_mods {
            let (valid, report, errors) = validate_mods_report(confined_mods_dir.as_deref());
            all_valid &= valid;
            all_errors.extend(errors);
            report
        } else {
            Value::Null
        };

        let maps_val = if check_maps {
            let (valid, report, errors) = validate_maps_report(confined_maps_dir.as_deref());
            all_valid &= valid;
            all_errors.extend(errors);
            report
        } else {
            Value::Null
        };

        Ok(json!({
            "valid": all_valid && all_errors.is_empty(),
            "check_mods": check_mods,
            "check_maps": check_maps,
            "maps_checked":maps_val["map_count"].as_u64().unwrap_or(0)+mods_val["mod_map_count"].as_u64().unwrap_or(0),
            "mods": mods_val,
            "maps": maps_val,
            "errors": all_errors
        }))
    }
}

/// Fog-filtered structured event delta accumulator across one `step_ticks` call.
#[derive(Default)]
struct EventDeltaAccumulator {
    units_spawned: Vec<Value>,
    units_destroyed: Vec<Value>,
    structures_completed: Vec<Value>,
    upgrades_completed: Vec<Value>,
    production_completed: Vec<Value>,
    commands_rejected: Vec<Value>,
    nukes_launched: Vec<Value>,
    nuke_detonations: Vec<Value>,
    under_attack: BTreeMap<UnitId, (u64, u8, f64, f64, i32)>,
    notifications: Vec<Value>,
    pings: Vec<Value>,
    omitted_count: u64,
}

impl EventDeltaAccumulator {
    fn push_bounded(target: &mut Vec<Value>, omitted_count: &mut u64, val: Value) {
        if target.len() < MAX_EVENT_DELTA_PER_CATEGORY {
            target.push(val);
        } else {
            *omitted_count = omitted_count.saturating_add(1);
        }
    }

    fn push_command_rejected(&mut self, val: Value) {
        Self::push_bounded(&mut self.commands_rejected, &mut self.omitted_count, val);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "accumulates and fog-filters all TickEvents fields without leaking hidden enemy or isolated-ally state"
    )]
    fn ingest(
        &mut self,
        world: &SimWorld,
        events: &TickEvents,
        viewer: Option<ViewerContext>,
        respect_fog: bool,
    ) {
        let tick = events.tick.0;
        let reg = world.registry();
        let map = world.map();

        for ev in &events.spawned {
            let visible = if respect_fog && let Some(v) = viewer {
                if v.isolated_player.is_none() && ev.team == v.team {
                    true
                } else if let Some(u) = world.unit(ev.unit) {
                    if v.owns_unit(u.team, u.owner) {
                        true
                    } else {
                        let tile = map.world_to_tile(ev.pos);
                        v.is_tile_visible(world, tile)
                            && v.unit_visibility(world, u) == UnitVisibility::Visible
                    }
                } else {
                    let tile = map.world_to_tile(ev.pos);
                    let tile_vis = v.is_tile_visible(world, tile);
                    let fallback_vis = if world.unit_profile(ev.unit_type).is_stealth {
                        v.is_stealth_detected(world, ev.pos)
                    } else {
                        tile_vis
                    };
                    tile_vis && fallback_vis
                }
            } else {
                true
            };
            if !visible {
                continue;
            }
            let code_name = reg
                .unit(ev.unit_type)
                .map_or("unknown", |p| p.code_name.as_str());
            Self::push_bounded(
                &mut self.units_spawned,
                &mut self.omitted_count,
                json!({
                    "tick": tick,
                    "id": { "index": ev.unit.index, "generation": ev.unit.generation },
                    "unit_type": ev.unit_type.0,
                    "code_name": code_name,
                    "team": ev.team.0,
                    "x": round3(ev.pos.x.to_f64()),
                    "y": round3(ev.pos.y.to_f64()),
                    "under_construction": ev.under_construction
                }),
            );
        }

        for ev in &events.deaths {
            let visible = if respect_fog && let Some(v) = viewer {
                if v.isolated_player.is_none() && ev.team == v.team {
                    true
                } else {
                    let tile = map.world_to_tile(ev.pos);
                    if ev.actor_stealth {
                        v.is_tile_visible(world, tile) && v.is_stealth_detected(world, ev.pos)
                    } else {
                        v.is_tile_visible(world, tile)
                    }
                }
            } else {
                true
            };
            if !visible {
                continue;
            }
            let killer_json = ev.killer.and_then(|kid| {
                if respect_fog && let Some(v) = viewer {
                    let killer_visible = match world.unit(kid) {
                        Some(ku) => v.unit_visibility(world, ku) == UnitVisibility::Visible,
                        // Fail closed when the killer already died same tick unless shared-fog
                        // viewer's own team (never leak hidden enemy/isolated-ally UnitIds).
                        None => v.isolated_player.is_none() && ev.killer_team == Some(v.team),
                    };
                    if !killer_visible {
                        return None;
                    }
                }
                Some(json!({ "index": kid.index, "generation": kid.generation }))
            });
            let code_name = reg
                .unit(ev.unit_type)
                .map_or("unknown", |p| p.code_name.as_str());
            Self::push_bounded(
                &mut self.units_destroyed,
                &mut self.omitted_count,
                json!({
                    "tick": tick,
                    "id": { "index": ev.unit.index, "generation": ev.unit.generation },
                    "unit_type": ev.unit_type.0,
                    "code_name": code_name,
                    "team": ev.team.0,
                    "x": round3(ev.pos.x.to_f64()),
                    "y": round3(ev.pos.y.to_f64()),
                    "killer": killer_json
                }),
            );
        }

        for ev in &events.production_completed {
            let visible = if respect_fog && let Some(v) = viewer {
                (v.isolated_player.is_none() && ev.team == v.team)
                    || world
                        .unit(ev.unit)
                        .is_some_and(|u| v.unit_visibility(world, u) == UnitVisibility::Visible)
            } else {
                true
            };
            if !visible {
                continue;
            }
            let producer_visible = !respect_fog
                || viewer.is_none_or(|v| {
                    (v.isolated_player.is_none() && ev.team == v.team)
                        || world
                            .unit(ev.producer)
                            .is_some_and(|p| v.unit_visibility(world, p) == UnitVisibility::Visible)
                });
            let producer_json = producer_visible.then(
                || json!({ "index": ev.producer.index, "generation": ev.producer.generation }),
            );
            let code_name = reg
                .unit(ev.unit_type)
                .map_or("unknown", |p| p.code_name.as_str());
            let completion = json!({
                "is_upgrade": ev.is_upgrade,
                "tick": tick,
                "producer": producer_json,
                "unit": { "index": ev.unit.index, "generation": ev.unit.generation },
                "unit_type": ev.unit_type.0,
                "code_name": code_name,
                "team": ev.team.0
            });
            if ev.is_upgrade {
                Self::push_bounded(
                    &mut self.upgrades_completed,
                    &mut self.omitted_count,
                    completion.clone(),
                );
            } else if world.unit_profile(ev.unit_type).is_structure {
                Self::push_bounded(
                    &mut self.structures_completed,
                    &mut self.omitted_count,
                    completion.clone(),
                );
            }
            Self::push_bounded(
                &mut self.production_completed,
                &mut self.omitted_count,
                completion,
            );
        }

        // Detect strategic nuclear missile launches from `shots` (`ProjectileKind::Nuke`),
        // NEVER leaking fogged enemy silo coordinates while still delivering strategic warning!
        for shot in &events.shots {
            if shot.kind != ProjectileKind::Nuke {
                continue;
            }
            let shooter_team = world.unit(shot.shooter).map_or(shot.actor_team, |u| u.team);
            let shooter_owned = viewer.is_some_and(|v| {
                if v.isolated_player.is_some() {
                    world
                        .unit(shot.shooter)
                        .is_some_and(|u| v.owns_unit(u.team, u.owner))
                } else {
                    shooter_team == v.team
                }
            });
            let origin_visible = if respect_fog && let Some(v) = viewer {
                shooter_owned || v.is_tile_visible(world, map.world_to_tile(shot.origin))
            } else {
                true
            };
            let target_visible = if respect_fog && let Some(v) = viewer {
                shooter_owned || v.is_tile_visible(world, map.world_to_tile(shot.target_pos))
            } else {
                true
            };
            Self::push_bounded(
                &mut self.nukes_launched,
                &mut self.omitted_count,
                json!({
                    "tick": tick,
                    "team": origin_visible.then_some(shooter_team.0),
                    "launch_origin_visible": origin_visible,
                    "origin_x": origin_visible.then(|| round3(shot.origin.x.to_f64())),
                    "origin_y": origin_visible.then(|| round3(shot.origin.y.to_f64())),
                    "target_x": target_visible.then(|| round3(shot.target_pos.x.to_f64())),
                    "target_y": target_visible.then(|| round3(shot.target_pos.y.to_f64()))
                }),
            );
        }

        for det in &events.nuke_detonations {
            let visible = if respect_fog && let Some(v) = viewer {
                (v.isolated_player.is_none() && det.team == v.team)
                    || v.is_tile_visible(world, map.world_to_tile(det.pos))
            } else {
                true
            };
            Self::push_bounded(
                &mut self.nuke_detonations,
                &mut self.omitted_count,
                json!({
                    "tick": tick,
                    "team": visible.then_some(det.team.0),
                    "x": visible.then(|| round3(det.pos.x.to_f64())),
                    "y": visible.then(|| round3(det.pos.y.to_f64())),
                    "blast_radius": round3(det.blast_radius.to_f64()),
                    "core_damage": det.core_damage,
                    "visible": visible
                }),
            );
        }

        for dmg in &events.damages {
            let total = dmg.shield_damage.saturating_add(dmg.hull_damage);
            if total <= 0 {
                continue;
            }
            if let Some(target_u) = world.unit(dmg.target) {
                if respect_fog
                    && let Some(v) = viewer
                    && !v.owns_unit(target_u.team, target_u.owner)
                {
                    continue;
                }
                if !self.under_attack.contains_key(&dmg.target)
                    && self.under_attack.len() >= MAX_EVENT_DELTA_PER_CATEGORY
                {
                    self.omitted_count = self.omitted_count.saturating_add(1);
                    continue;
                }
                let entry = self.under_attack.entry(dmg.target).or_insert((
                    tick,
                    target_u.team.0,
                    round3(target_u.pos.x.to_f64()),
                    round3(target_u.pos.y.to_f64()),
                    0,
                ));
                entry.0 = tick;
                entry.2 = round3(target_u.pos.x.to_f64());
                entry.3 = round3(target_u.pos.y.to_f64());
                entry.4 = entry.4.saturating_add(total);
            }
        }

        for notif in &events.notifications {
            if respect_fog
                && let Some(v) = viewer
                && notif.team.is_some_and(|t| t != v.team)
            {
                continue;
            }
            Self::push_bounded(
                &mut self.notifications,
                &mut self.omitted_count,
                json!({
                    "tick": tick,
                    "team": notif.team.map(|t| t.0),
                    "title": notif.title,
                    "message": notif.message,
                    "severity": notif.severity
                }),
            );
        }

        for ping in &events.pings {
            if respect_fog
                && let Some(v) = viewer
                && ping.team != v.team
            {
                continue;
            }
            Self::push_bounded(
                &mut self.pings,
                &mut self.omitted_count,
                json!({
                    "tick": tick,
                    "team": ping.team.0,
                    "player": ping.player.0,
                    "x": round3(ping.point.x.to_f64()),
                    "y": round3(ping.point.y.to_f64()),
                    "kind": format!("{:?}", ping.kind)
                }),
            );
        }
    }

    fn finalize(self, world: &SimWorld, viewer: Option<ViewerContext>, respect_fog: bool) -> Value {
        let winner_team = world.winner_team().map(|t| t.0);
        let is_draw = world.is_draw();
        let is_defeat = world.is_defeat();
        let match_over = world.is_match_over();
        let reg = world.registry();
        let mut idle_builders = Vec::new();
        let mut idle_factories = Vec::new();
        let mut omitted_count = self.omitted_count;

        for u in world.units().dense_slice() {
            if !unit_is_idle(u) {
                continue;
            }
            if let Some(v) = viewer {
                if let Some(vp) = v.isolated_player.or(v.player) {
                    if u.owner != vp {
                        continue;
                    }
                } else if u.team != v.team {
                    continue;
                }
            }
            let profile = world.unit_profile(u.unit_type);
            let code_name = reg
                .unit(u.unit_type)
                .map_or("unknown", |p| p.code_name.as_str());
            if !u.is_structure && profile.build_power > 0 && profile.role != UnitRole::RepairBay {
                Self::push_bounded(
                    &mut idle_builders,
                    &mut omitted_count,
                    json!({
                        "id": { "index": u.id.index, "generation": u.id.generation },
                        "code_name": code_name,
                        "team": u.team.0,
                        "x": round3(u.pos.x.to_f64()),
                        "y": round3(u.pos.y.to_f64())
                    }),
                );
            }
            if u.is_structure && !profile.can_produce.is_empty() {
                Self::push_bounded(
                    &mut idle_factories,
                    &mut omitted_count,
                    json!({
                        "id": { "index": u.id.index, "generation": u.id.generation },
                        "code_name": code_name,
                        "team": u.team.0,
                        "x": round3(u.pos.x.to_f64()),
                        "y": round3(u.pos.y.to_f64())
                    }),
                );
            }
        }

        let under_attack_positions: Vec<Value> = self
            .under_attack
            .into_iter()
            .map(|(uid, (tick, team, x, y, total_damage))| {
                json!({
                    "tick": tick,
                    "target_id": { "index": uid.index, "generation": uid.generation },
                    "team": team,
                    "x": x,
                    "y": y,
                    "total_damage": total_damage
                })
            })
            .collect();

        json!({
            "perspective_team": viewer.map(|v| v.team.0),
            "respect_fog": respect_fog,
            "units_spawned": self.units_spawned,
            "units_destroyed": self.units_destroyed,
            "structures_completed": self.structures_completed,
            "upgrades_completed":self.upgrades_completed,
            "production_completed":self.production_completed,
            "commands_rejected":self.commands_rejected,
            "nukes_launched": self.nukes_launched,
            "nuke_detonations": self.nuke_detonations,
            "under_attack_positions": under_attack_positions,
            "idle_builders": idle_builders,
            "idle_factories": idle_factories,
            "notifications": self.notifications,
            "pings": self.pings,
            "truncated": omitted_count > 0,
            "omitted_count": omitted_count,
            "winner_team": winner_team,
            "is_draw": is_draw,
            "is_defeat": is_defeat,
            "match_over": match_over
        })
    }
}

fn serialize_weapon_stats(wp: &WeaponProto) -> Value {
    let profile = WeaponSimProfile::derive_from_proto(wp);
    let reload_sec = if wp.reload_ticks == 0 {
        0.0
    } else {
        round3(f64::from(wp.reload_ticks) / f64::from(SIM_TICK_HZ))
    };
    let dps = if wp.reload_ticks == 0 {
        0.0
    } else {
        let per_shot = f64::from(wp.damage) * f64::from(profile.salvo_count.max(1));
        round2(per_shot * f64::from(SIM_TICK_HZ) / f64::from(wp.reload_ticks))
    };
    let anti_air = wp.can_target_domains.contains(&MoveDomain::Air);
    json!({
        "id": wp.id.0,
        "code_name": wp.code_name,
        "kind": wp.kind,
        "dps": dps,
        "damage": wp.damage,
        "salvo_count": profile.salvo_count,
        "reload_ticks": wp.reload_ticks,
        "reload_sec": reload_sec,
        "ramped_reload_ticks": profile.ramped_reload_ticks,
        "range_tiles": round3(profile.effective_range.to_f64()),
        "min_range": round3(profile.min_range.to_f64()),
        "splash_radius": round3(wp.splash_radius.to_f64()),
        "projectile_speed": round3(wp.projectile_speed.to_f64()),
        "target_domains": wp.can_target_domains,
        "anti_air": anti_air,
        "anti_sub": profile.hits_submerged,
        "deflectable": profile.deflectable,
        "deflection_cost": profile.deflection_cost,
        "flame_cone": profile.is_flame,
        "is_lightning": profile.is_lightning,
        "shield_pierce_pct": profile.shield_pierce_pct,
        "building_damage_mult_pct": profile.building_damage_mult_pct,
        "shield_damage_mult_pct": profile.shield_damage_mult_pct,
        "energy_per_shot": round3(profile.energy_per_shot.to_f64()),
        "friendly_fire": profile.friendly_fire
    })
}

fn serialize_game_mode(gm: &GameModeProto) -> Value {
    json!({
        "code_name": gm.code_name,
        "display_name": gm.display_name,
        "description": gm.description,
        "starting_credits": gm.starting_credits,
        "income_multiplier_pct": gm.income_multiplier_pct,
        "fog_of_war": gm.fog_of_war,
        "fog_mode": gm.effective_fog_mode().as_str(),
        "nukes_enabled": gm.nukes_enabled,
        "max_players": gm.max_players,
        "tech_level_cap": gm.tech_level_cap,
        "experimental_wars": gm.experimental_wars,
        "win_condition": gm.win_condition,
        "allow_no_hq_start": gm.allow_no_hq_start,
        "extra_rules": gm.extra_rules
    })
}

fn unit_is_idle(u: &UnitState) -> bool {
    !u.under_construction
        && !u.is_embarked()
        && matches!(u.order, UnitOrder::Idle)
        && u.order_queue.is_empty()
        && u.work_queue.is_empty()
        && u.production_queue.is_empty()
        && u.upgrade.is_none()
        && !u.unloading_active
        && u.nuke_build_queue == 0
        && u.anti_nuke_build_queue == 0
        && u.deploy_transition_ticks == 0
        && u.transform_ticks == 0
        && u.blink_install_ticks == 0
        && u.blink_cast_ticks == 0
        && u.scout_bot_cast_ticks == 0
        && u.bee_explode_ticks == 0
        && u.is_submerged == u.submerge_target
        && !u
            .modular_slots
            .iter()
            .zip(&u.modular_slot_work)
            .any(|(slot, work)| {
                slot.is_occupied() && (!work.completed || work.pending_action.is_some())
            })
        && !u
            .modular_slot_children
            .iter()
            .any(|child| !child.work_queue.is_empty())
}

// Readiness is independent of a particular destination. Range and destination
// clearance are evaluated when issue_commands supplies the actual point.
fn ready_for_targeting(
    world: &SimWorld,
    u: &UnitState,
    ab: &rw_types::AbilityProto,
    has_mod_sink: bool,
) -> bool {
    use rw_types::AbilityEffect as Effect;
    if u.under_construction || u.is_embarked() || world.player_credits(u.owner) < ab.energy_cost {
        return false;
    }
    let profile = world.unit_profile(u.unit_type);
    match ab.effect_kind() {
        Effect::Blink => {
            if profile.max_module_slots > 0 {
                return world.can_queue_modular_blink(u.id, None)
                    && ab.blink_cast_ticks.is_some_and(|ticks| ticks > 0);
            }
            u.has_blink_upgrade
                && !u.is_deployed
                && u.deploy_transition_ticks == 0
                && u.blink_cast_ticks == 0
                && ab.blink_cast_ticks.is_some_and(|ticks| ticks > 0)
        }
        Effect::LaunchNuke => {
            world.nukes_allowed()
                && world.config().nukes_enabled
                && profile.nuke_spec.is_some()
                && u.stored_nukes > 0
                && world.nuke_launch_range_bounds_px(u.unit_type).is_some()
        }
        Effect::Script => has_mod_sink,
        Effect::Emp => true,
        _ => world.can_activate_ability(u.id, ab, None, has_mod_sink),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "serializes unit telemetry with fair owner-private redaction for visible enemies under fog-of-war"
)]
fn serialize_unit_state(
    world: &SimWorld,
    u: &UnitState,
    viewer: Option<ViewerContext>,
    has_mod_sink: bool,
) -> Value {
    let redact_private = viewer.is_some_and(|v| !v.owns_unit(u.team, u.owner));
    let target_sockets: Vec<_> = (0u8..)
        .zip(&u.attachments)
        .filter_map(|(slot, socket)| {
            if u.is_embarked() || !u.modular_slots[usize::from(slot)].is_occupied() {
                return None;
            }
            if let Some(v) = viewer
                && !v.owns_unit(u.team, u.owner)
            {
                if let Some(vp) = v.isolated_player {
                    let slot_pos = u.modular_slot_world_pos(usize::from(slot));
                    let slot_tile = world.map().world_to_tile(slot_pos);
                    if !world.fog().is_reveal_all(v.team)
                        && (world.player_fog_tile_state(vp, slot_tile) != FogState::Visible
                            || (u.is_stealth
                                && !is_tile_stealth_detected_for_player(
                                    world, v.team, vp, slot_pos,
                                )))
                    {
                        return None;
                    }
                } else {
                    world.attachment_target(v.team, u.id, slot, socket.generation)?;
                }
            }
            Some(json!({"slot":slot,"generation":socket.generation}))
        })
        .collect();
    let reg = world.registry();
    let proto = reg.unit(u.unit_type);
    let profile = world.unit_profile(u.unit_type);
    let code_name = proto.map_or("unknown", |p| p.code_name.as_str());

    let build_progress_pct: u8 = if !u.under_construction || u.build_time_ticks == 0 {
        100
    } else {
        let pct = u64::from(u.build_progress).saturating_mul(100) / u64::from(u.build_time_ticks);
        u8::try_from(pct.min(100)).unwrap_or(100)
    };

    let (
        stance,
        is_idle,
        active_order,
        order_queue_len,
        production_queue,
        rally_point,
        cargo_count,
        nuke_count,
        anti_nuke_count,
        ready_abilities,
        energy,
        energy_recharging,
        kills,
        modular_slots,
        modular_slot_work,
        modular_slot_children,
    ) = if redact_private {
        (
            Value::Null,
            Value::Null,
            Value::Null,
            0_usize,
            Vec::new(),
            None,
            0_usize,
            0_u16,
            0_u16,
            Vec::new(),
            Value::Null,
            Value::Null,
            Value::Null,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    } else {
        let production_queue: Vec<Value> = u
            .production_queue
            .iter()
            .map(|item| {
                let item_code = reg
                    .unit(item.unit_type)
                    .map_or("unknown", |p| p.code_name.as_str());
                let pct = if item.total_ticks == 0 {
                    100
                } else {
                    let raw = u64::from(item.progress_ticks).saturating_mul(100)
                        / u64::from(item.total_ticks);
                    u8::try_from(raw.min(100)).unwrap_or(100)
                };
                json!({
                    "unit_type": item.unit_type.0,
                    "code_name": item_code,
                    "progress_pct": pct
                })
            })
            .collect();

        let rally_point = u
            .rally_point
            .map(|(pt, _)| json!({ "x": pt.x.to_f64(), "y": pt.y.to_f64() }));

        let ready_abilities: Vec<&str> = world
            .unit_abilities(u.unit_type)
            .enumerate()
            .filter(|(idx, ab)| {
                ability_off_cooldown(world, u, *idx, ab)
                    && ready_for_targeting(world, u, ab, has_mod_sink)
            })
            .map(|(_, ab)| ab.code_name.as_str())
            .collect();

        let is_idle = unit_is_idle(u);

        let slot_limit = usize::from(profile.max_module_slots).min(u.modular_slots.len());
        let modular_slots: Vec<Value> = if slot_limit > 0 {
            u.modular_slots
                .iter()
                .take(slot_limit)
                .enumerate()
                .map(|(slot_idx, slot)| {
                    json!({
                        "slot_index": slot_idx,
                        "kind": format!("{:?}", slot.kind),
                        "kind_slug": modular_slot_kind_slug(slot.kind),
                        "hp": slot.hp,
                        "max_hp": slot.max_hp,
                        "paid_cost": slot.paid_cost,
                        "occupied": slot.is_occupied()
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        let modular_slot_work: Vec<Value> = if slot_limit > 0 {
            u.modular_slot_work
                .iter()
                .take(slot_limit)
                .enumerate()
                .map(|(slot_idx, w)| {
                    json!({
                        "slot_index": slot_idx,
                        "completed": w.completed,
                        "build_progress_ticks": w.build_progress_ticks,
                        "pending_action": w.pending_action.map(|a| format!("{a:?}")),
                        "action_progress_ticks": w.action_progress_ticks,
                        "action_total_ticks": w.action_total_ticks,
                        "action_paid_credits": w.action_paid_credits
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        let sim_clock_ms = world.sim_clock_ms();
        let modular_slot_children: Vec<Value> = if slot_limit > 0 {
            u.modular_slot_children
                .iter()
                .take(slot_limit)
                .enumerate()
                .map(|(slot_idx, child)| {
                    let queue: Vec<Value> = child
                        .work_queue
                        .iter()
                        .map(|qi| {
                            json!({
                                "kind": format!("{:?}", qi.kind),
                                "paid_credits": qi.paid_credits
                            })
                        })
                        .collect();
                    json!({
                        "slot_index": slot_idx,
                        "stored_interceptors": child.stored_interceptors,
                        "anti_nuke_disabled": child.anti_nuke_disabled,
                        "cooldown_until_ms": child.cooldown_until_ms,
                        "cooldown_remaining_ms": child.cooldown_until_ms.saturating_sub(sim_clock_ms).max(0),
                        "work_queue": queue
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        (
            json!(u.stance),
            Value::Bool(is_idle),
            Value::String(String::from(unit_order_name(&u.order))),
            u.order_queue.len(),
            production_queue,
            rally_point,
            u.passengers.len(),
            u.stored_nukes,
            u.stored_anti_nukes,
            ready_abilities,
            json!(round3(u.energy.to_f64())),
            Value::Bool(u.energy_recharging),
            json!(u.kills),
            modular_slots,
            modular_slot_work,
            modular_slot_children,
        )
    };

    let energy_max = round3(u.max_energy.to_f64());
    let controllers: Vec<_> = world
        .config()
        .players
        .iter()
        .filter(|p| {
            !redact_private && can_control(world, p.id, u, world.is_player_share_opt_out(u.owner))
        })
        .map(|p| p.id.0)
        .collect();
    let off_cooldown: Vec<_> = world
        .unit_abilities(u.unit_type)
        .enumerate()
        .filter(|(idx, ab)| !redact_private && ability_off_cooldown(world, u, *idx, ab))
        .map(|(_, ab)| ab.code_name.as_str())
        .collect();

    json!({
        "id": { "index": u.id.index, "generation": u.id.generation },
        "unit_type": u.unit_type.0,
        "code_name": code_name,
        "team": u.team.0,
        "x": u.pos.x.to_f64(),
        "y": u.pos.y.to_f64(),
        "hp": u.hp,
        "max_hp": u.max_hp,
        "shield": u.shield,
        "max_shield": u.max_shield,
        "armour": profile.armour,
        "kills": kills,
        "energy": energy,
        "energy_max": energy_max,
        "max_energy": energy_max,
        "energy_recharging": energy_recharging,
        "target_sockets": target_sockets,
        "modular_slots": modular_slots,
        "modular_slot_work": modular_slot_work,
        "modular_slot_children": modular_slot_children,
        "is_structure": u.is_structure,
        "move_domain": u.move_domain,
        "stance": stance,
        "build_progress_pct": build_progress_pct,
        "is_idle": is_idle,
        "is_deployed": u.is_deployed,
        "unloading_active": (!redact_private).then_some(u.unloading_active),
        "active_order": active_order,
        "order_queue_len": order_queue_len,
        "production_queue": production_queue,
        "rally_point": rally_point,
        "cargo_count": cargo_count,
        "cargo_capacity": effective_live_cargo_capacity(world, u),
        "nuke_count": nuke_count,
        "anti_nuke_count": anti_nuke_count,
        "submerged": u.is_submerged,
        "cloaked": u.is_stealth,
        "owner": (!redact_private && u.team!=rw_sim::world::NEUTRAL_TEAM).then_some(u.owner.0),
        "controllable_by":controllers,
        "nuke_build_queue":(!redact_private).then_some(u.nuke_build_queue),
        "anti_nuke_build_queue":(!redact_private).then_some(u.anti_nuke_build_queue),
        "off_cooldown_abilities":off_cooldown,
        "ready_abilities": ready_abilities
    })
}

const fn unit_order_name(order: &UnitOrder) -> &'static str {
    match order {
        UnitOrder::Idle => "Idle",
        UnitOrder::Move { .. } => "Move",
        UnitOrder::AttackMove { .. } => "AttackMove",
        UnitOrder::Patrol { .. } => "Patrol",
        UnitOrder::AttackTarget { .. } => "AttackTarget",
        UnitOrder::AttackAttachment { .. } => "AttackAttachment",
        UnitOrder::Guard { .. } => "Guard",
        UnitOrder::Build { .. } => "Build",
        UnitOrder::BuildBlueprint { .. } => "BuildBlueprint",
        UnitOrder::Repair { .. } => "Repair",
        UnitOrder::Reclaim { .. } => "Reclaim",
        UnitOrder::BoardTransport { .. } => "BoardTransport",
        UnitOrder::PickupPassenger { .. } => "PickupPassenger",
        UnitOrder::UnloadAt { .. } => "UnloadAt",
    }
}

fn resolve_build_search_anchor(
    args: &Value,
    world: &SimWorld,
    viewer: ViewerContext,
    builder: Option<UnitId>,
    respect_fog: bool,
) -> Result<TilePos, (i32, String)> {
    let map = world.map();
    let team = viewer.team;
    let viewer_player = viewer.isolated_player.or(viewer.player);
    if non_null(args, "near_tile_x").is_some() || non_null(args, "near_tile_y").is_some() {
        let tx = non_null(args, "near_tile_x")
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| (-32602, String::from("'near_tile_x' must be an integer")))?;
        let ty = non_null(args, "near_tile_y")
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| (-32602, String::from("'near_tile_y' must be an integer")))?;
        return Ok(map.clamp_tile(TilePos::new(tx, ty)));
    }
    if non_null(args, "near_x").is_some() || non_null(args, "near_y").is_some() {
        let nx = non_null(args, "near_x")
            .and_then(Value::as_f64)
            .filter(|f| f.is_finite())
            .ok_or_else(|| (-32602, String::from("'near_x' must be a finite number")))?;
        let ny = non_null(args, "near_y")
            .and_then(Value::as_f64)
            .filter(|f| f.is_finite())
            .ok_or_else(|| (-32602, String::from("'near_y' must be a finite number")))?;
        let ts = map.tile_size.to_f64().max(0.25);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped map tile coordinate fits safely in i32"
        )]
        let tx = (nx / ts).floor().clamp(0.0, f64::from(map.width)) as i32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped map tile coordinate fits safely in i32"
        )]
        let ty = (ny / ts).floor().clamp(0.0, f64::from(map.height)) as i32;
        return Ok(map.clamp_tile(TilePos::new(tx, ty)));
    }
    if let Some(bid) = builder
        && let Some(u) =
            lookup_visible_unit_for_player(world, team, viewer_player, bid, respect_fog)
        && u.team == team
    {
        return Ok(map.world_to_tile(u.pos));
    }
    if let Some(cc) = world.units().dense_slice().iter().find(|u| {
        viewer.owns_unit(u.team, u.owner)
            && !u.is_embarked()
            && world.unit_profile(u.unit_type).role == UnitRole::CommandCenter
    }) {
        return Ok(map.world_to_tile(cc.pos));
    }
    if let Some(u) = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| viewer.owns_unit(u.team, u.owner) && !u.is_embarked())
    {
        return Ok(map.world_to_tile(u.pos));
    }
    if let Some(vp) = viewer.isolated_player
        && let Some(&spawn) = map.spawns.get(usize::from(vp.0))
    {
        return Ok(spawn);
    }
    if let Some(&spawn) = map.spawns.get(usize::from(team.0)) {
        return Ok(spawn);
    }
    Ok(TilePos::new(
        i32::from(map.width / 2),
        i32::from(map.height / 2),
    ))
}

fn parse_stock_starting_units_id(id: i32) -> Option<StartingUnitsPreset> {
    match id {
        1 | 2 | 3 | 4 | 5 | 9 | 100 | 101 | 102 | 103 => {
            Some(StartingUnitsPreset::from_stock_id(id))
        }
        _ => None,
    }
}

fn parse_starting_units(value: &Value, field: &str) -> Result<StartingUnitsPreset, (i32, String)> {
    let preset = if let Some(raw) = value.as_str() {
        StartingUnitsPreset::from_preset_str(raw).or_else(|| {
            raw.trim()
                .parse::<i32>()
                .ok()
                .and_then(parse_stock_starting_units_id)
        })
    } else {
        value
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .and_then(parse_stock_starting_units_id)
    };
    preset.ok_or_else(|| {
        (
            -32602,
            format!(
                "invalid {field} '{value}' (expected a preset name or valid stock starting unit ID: 1, 2, 3, 4, 5, 9, 100, 101, 102, 103)"
            ),
        )
    })
}

fn parse_ai_difficulties_for_players(
    val: Option<&Value>,
    valid_player_ids: &[u8],
    slot_count: u8,
) -> Result<BTreeMap<u8, AiDifficulty>, (i32, String)> {
    let mut out = BTreeMap::new();
    let Some(v) = val else {
        return Ok(out);
    };
    if v.is_null() {
        return Ok(out);
    }
    if let Some(arr) = v.as_array() {
        for (idx, item) in arr.iter().enumerate() {
            let slot = u8::try_from(idx)
                .map_err(|_| (-32602, String::from("ai_difficulties index out of range")))?;
            if slot >= slot_count {
                return Err((
                    -32602,
                    format!(
                        "ai_difficulties length ({}) exceeds team_count ({slot_count})",
                        arr.len()
                    ),
                ));
            }
            if item.is_null() {
                continue;
            }
            let raw = item.as_str().ok_or_else(|| {
                (
                    -32602,
                    String::from("ai_difficulties entries must be difficulty strings"),
                )
            })?;
            let diff = parse_ai_difficulty_str(raw).ok_or_else(|| {
                (
                    -32602,
                    format!("invalid ai_difficulties[{idx}] value '{raw}'"),
                )
            })?;
            let target_id = valid_player_ids.get(idx).copied().unwrap_or(slot);
            out.insert(target_id, diff);
        }
        return Ok(out);
    }
    if let Some(obj) = v.as_object() {
        for (key, item) in obj {
            let slot = key.parse::<u8>().map_err(|_| {
                (
                    -32602,
                    format!("ai_difficulties key '{key}' must be a slot/team integer string"),
                )
            })?;
            if !valid_player_ids.contains(&slot) {
                return Err((
                    -32602,
                    format!("ai_difficulties key {slot} out of range for team_count {slot_count}"),
                ));
            }
            let raw = item.as_str().ok_or_else(|| {
                (
                    -32602,
                    format!("ai_difficulties['{key}'] must be a difficulty string"),
                )
            })?;
            let diff = parse_ai_difficulty_str(raw).ok_or_else(|| {
                (
                    -32602,
                    format!("invalid ai_difficulties['{key}'] value '{raw}'"),
                )
            })?;
            out.insert(slot, diff);
        }
        return Ok(out);
    }
    Err((
        -32602,
        String::from("'ai_difficulties' must be an array or object map of difficulty strings"),
    ))
}

#[expect(
    clippy::too_many_lines,
    reason = "parses alliances presets, slot arrays, and team_groups with fresh-team allocation for ungrouped slots"
)]
fn parse_alliances(
    alliances_val: Option<&Value>,
    team_groups_val: Option<&Value>,
    slot_count: u8,
) -> Result<Vec<TeamId>, (i32, String)> {
    let mut teams: Vec<TeamId> = (0..slot_count).map(TeamId).collect();
    if let Some(v) = alliances_val
        && !v.is_null()
    {
        if let Some(s) = v.as_str() {
            return parse_alliance_preset(s, slot_count);
        }
        let arr = v.as_array().ok_or_else(|| {
            (
                -32602,
                String::from(
                    "'alliances' must be an array of team IDs or preset string ('2v2', 'ffa')",
                ),
            )
        })?;
        if arr.len() != usize::from(slot_count) {
            return Err((
                -32602,
                format!(
                    "'alliances' length ({}) must equal team_count ({slot_count})",
                    arr.len()
                ),
            ));
        }
        for (idx, item) in arr.iter().enumerate() {
            let raw = item
                .as_u64()
                .and_then(|n| u8::try_from(n).ok())
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("'alliances' entries must be non-negative team integers"),
                    )
                })?;
            if raw >= 10 {
                return Err((-32602, format!("alliance team id {raw} must be in 0..10")));
            }
            teams[idx] = TeamId(raw);
        }
        return Ok(teams);
    }
    if let Some(v) = team_groups_val
        && !v.is_null()
    {
        if let Some(s) = v.as_str() {
            return parse_alliance_preset(s, slot_count);
        }
        let groups = v.as_array().ok_or_else(|| {
            (
                -32602,
                String::from("'team_groups' must be an array of player-slot arrays (e.g. [[0,1],[2,3]]) or preset string ('2v2', 'ffa')"),
            )
        })?;
        let mut assigned = BTreeSet::new();
        let mut assigned_teams: Vec<Option<TeamId>> = vec![None; usize::from(slot_count)];
        let mut next_team: u8 = 0;
        for group_val in groups {
            let members = group_val.as_array().ok_or_else(|| {
                (
                    -32602,
                    String::from("each entry in 'team_groups' must be an array of player slots"),
                )
            })?;
            if members.is_empty() {
                continue;
            }
            if next_team >= 10 {
                return Err((-32602, String::from("at most 10 team_groups supported")));
            }
            let group_team = TeamId(next_team);
            for m in members {
                let slot = m
                    .as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .ok_or_else(|| {
                        (
                            -32602,
                            String::from("team_groups slot entries must be non-negative integers"),
                        )
                    })?;
                if slot >= slot_count {
                    return Err((
                        -32602,
                        format!("team_groups slot {slot} out of range for team_count {slot_count}"),
                    ));
                }
                if !assigned.insert(slot) {
                    return Err((
                        -32602,
                        format!("player slot {slot} appears in multiple team_groups"),
                    ));
                }
                assigned_teams[usize::from(slot)] = Some(group_team);
            }
            next_team = next_team.saturating_add(1);
        }
        // Allocate fresh unused TeamIds for any ungrouped player slots so unmentioned slots
        // NEVER silently collide with an explicit group's TeamId.
        for slot_team in &mut assigned_teams {
            if slot_team.is_none() {
                if next_team >= 10 {
                    return Err((
                        -32602,
                        String::from("total teams across team_groups and solo slots exceeds 10"),
                    ));
                }
                *slot_team = Some(TeamId(next_team));
                next_team = next_team.saturating_add(1);
            }
        }
        for (idx, resolved) in assigned_teams.into_iter().enumerate() {
            if let Some(tid) = resolved {
                teams[idx] = tid;
            }
        }
    }
    Ok(teams)
}

fn parse_alliance_preset(preset: &str, slot_count: u8) -> Result<Vec<TeamId>, (i32, String)> {
    let norm = preset.trim().to_ascii_lowercase();
    if norm == "ffa" {
        return Ok((0..slot_count).map(TeamId).collect());
    }
    if let Some((a_str, b_str)) = norm.split_once('v')
        && let (Ok(a), Ok(b)) = (a_str.parse::<u8>(), b_str.parse::<u8>())
        && a > 0
        && b > 0
    {
        if a.saturating_add(b) != slot_count {
            return Err((
                -32602,
                format!(
                    "alliance preset '{preset}' requires team_count={} (got {slot_count})",
                    a.saturating_add(b)
                ),
            ));
        }
        let mut out = Vec::with_capacity(usize::from(slot_count));
        for _ in 0..a {
            out.push(TeamId(0));
        }
        for _ in 0..b {
            out.push(TeamId(1));
        }
        return Ok(out);
    }
    Err((
        -32602,
        format!(
            "unsupported alliance preset '{preset}' (expected 'ffa', '2v2', '3v3', '2v1', etc.)"
        ),
    ))
}

type BuiltAiCommanders = (
    Vec<(PlayerId, TeamId, AiCommander)>,
    BTreeMap<String, String>,
    BTreeMap<u8, AiDifficulty>,
);

type SavedPendingBatch = (Vec<(Tick, Vec<ReplayCommand>)>, Vec<(Tick, Vec<bool>)>);

fn collect_save_pending_commands(
    pending_cmds: &BTreeMap<Tick, Vec<PendingHeadlessCommand>>,
    current_tick: Tick,
    players: &[PlayerSlot],
) -> SavedPendingBatch {
    let mut pending_commands = Vec::new();
    let mut pending_respect_fog = Vec::new();
    for (&t, cmds) in pending_cmds {
        if t < current_tick || cmds.is_empty() {
            continue;
        }
        let converted = cmds
            .iter()
            .map(|item| match &item.command {
                HeadlessCommand::Replay(rc) => rc.clone(),
                HeadlessCommand::Direct(sc) => {
                    let direct_player = resolve_direct_command_player(sc, players);
                    ReplayCommand::from_sim_command(t, direct_player, 0, sc)
                }
            })
            .collect();
        let fog_flags = cmds.iter().map(|item| item.respect_fog).collect();
        pending_commands.push((t, converted));
        pending_respect_fog.push((t, fog_flags));
    }
    (pending_commands, pending_respect_fog)
}

fn world_team_count(world: &SimWorld) -> u8 {
    let mut count: u8 = 0;
    while count < u8::MAX && world.ai_directive(TeamId(count)).is_some() {
        count = count.saturating_add(1);
    }
    count.max(1)
}

const fn ai_difficulty_from_scenario_lock(raw: i32) -> AiDifficulty {
    match raw {
        ..=-2 => AiDifficulty::VeryEasy,
        -1 => AiDifficulty::Easy,
        0 => AiDifficulty::Medium,
        1 => AiDifficulty::Hard,
        2 => AiDifficulty::VeryHard,
        3.. => AiDifficulty::Impossible,
    }
}

const fn ai_difficulty_to_scenario(diff: AiDifficulty) -> rw_sim::ScenarioAiDifficulty {
    match diff {
        AiDifficulty::VeryEasy => rw_sim::ScenarioAiDifficulty::VeryEasy,
        AiDifficulty::Easy => rw_sim::ScenarioAiDifficulty::Easy,
        AiDifficulty::Medium => rw_sim::ScenarioAiDifficulty::Medium,
        AiDifficulty::Hard => rw_sim::ScenarioAiDifficulty::Hard,
        AiDifficulty::VeryHard => rw_sim::ScenarioAiDifficulty::VeryHard,
        AiDifficulty::Impossible => rw_sim::ScenarioAiDifficulty::Impossible,
    }
}

const fn ai_difficulty_from_scenario(diff: rw_sim::ScenarioAiDifficulty) -> AiDifficulty {
    match diff {
        rw_sim::ScenarioAiDifficulty::VeryEasy => AiDifficulty::VeryEasy,
        rw_sim::ScenarioAiDifficulty::Easy => AiDifficulty::Easy,
        rw_sim::ScenarioAiDifficulty::Medium => AiDifficulty::Medium,
        rw_sim::ScenarioAiDifficulty::Hard => AiDifficulty::Hard,
        rw_sim::ScenarioAiDifficulty::VeryHard => AiDifficulty::VeryHard,
        rw_sim::ScenarioAiDifficulty::Impossible => AiDifficulty::Impossible,
    }
}

fn collect_valid_ai_player_ids(world: &SimWorld) -> Vec<u8> {
    let mut ids: BTreeSet<u8> = world.config().players.iter().map(|s| s.id.0).collect();
    for actor in world.resolved_ai_actors() {
        ids.insert(actor.player.0);
    }
    ids.into_iter().collect()
}

fn validate_saved_ai_commander_states(
    world: &SimWorld,
    active_actors: &[rw_sim::ResolvedScenarioActor],
    states: &[(PlayerId, Vec<u8>)],
) -> Result<BTreeMap<PlayerId, (TeamId, AiCommanderState)>, String> {
    let mut out = BTreeMap::new();
    for (pid, blob) in states {
        if out.contains_key(pid) {
            return Err(format!(
                "duplicate saved AI state entry for player {}",
                pid.0
            ));
        }
        if world.scenario_ai_disabled_for(*pid) {
            return Err(format!(
                "saved AI state references scenario-disabled player {}",
                pid.0
            ));
        }
        let expected_team = active_actors
            .iter()
            .find(|a| a.player == *pid)
            .map(|a| a.team)
            .or_else(|| {
                world
                    .config()
                    .players
                    .iter()
                    .find(|s| s.id == *pid && s.control == PlayerControl::Human)
                    .map(|s| s.team)
            })
            .ok_or_else(|| {
                format!(
                    "saved AI state references unassigned or non-AI player {}",
                    pid.0
                )
            })?;
        let state: AiCommanderState = serde_json::from_slice(blob).map_err(|err| {
            format!(
                "failed restoring saved AI state for player {}: {err}",
                pid.0
            )
        })?;
        if state.team != expected_team || state.player != *pid {
            return Err(format!(
                "failed restoring saved AI state for player {}: AI commander state identity mismatch: expected (team={}, player={}), got (team={}, player={})",
                pid.0, expected_team.0, pid.0, state.team.0, state.player.0
            ));
        }
        out.insert(*pid, (expected_team, state));
    }
    Ok(out)
}

fn resolve_world_player_team(world: &SimWorld, player: PlayerId) -> Option<TeamId> {
    world
        .config()
        .players
        .iter()
        .find(|s| s.id == player)
        .map(|s| s.team)
        .or_else(|| {
            world
                .resolved_ai_actors()
                .into_iter()
                .find(|a| a.player == player)
                .map(|a| a.team)
        })
        .filter(|t| t.0 != u8::MAX)
}

fn effective_catalog_cargo_capacity(
    proto: Option<&rw_types::UnitProto>,
    profile: &rw_sim::UnitSimProfile,
) -> u16 {
    let normal_cap = proto
        .and_then(|p| p.traits.cargo_policy.as_ref())
        .and_then(|c| c.capacity)
        .unwrap_or(0);
    let sub_cap = proto
        .and_then(|p| p.traits.submerged_cargo_policy.as_ref())
        .and_then(|c| c.capacity)
        .unwrap_or(0);
    profile.transport_capacity.max(normal_cap).max(sub_cap)
}

fn effective_live_cargo_capacity(world: &SimWorld, u: &UnitState) -> u16 {
    let profile = world.unit_profile(u.unit_type);
    let proto = world.registry().unit(u.unit_type);
    let active_policy = proto.and_then(|p| {
        if profile.submerged_form(u) {
            p.traits.submerged_cargo_policy.as_ref()
        } else {
            p.traits.cargo_policy.as_ref()
        }
    });
    if let Some(policy) = active_policy
        && let Some(cap) = policy.capacity
    {
        return cap;
    }
    effective_catalog_cargo_capacity(proto, profile)
}

fn has_custom_survival_rosters(mode: &GameModeProto) -> bool {
    mode.survival_normal_roster().is_some_and(|s| !s.is_empty())
        || mode.survival_boss_roster().is_some_and(|s| !s.is_empty())
}

fn resolve_survival_roster_mode<'a>(
    pack: Option<&'a LoadedModPack>,
    explicit_mode: Option<&'a GameModeProto>,
    has_survival: bool,
) -> Option<&'a GameModeProto> {
    if let Some(gm) = explicit_mode
        && has_custom_survival_rosters(gm)
    {
        return Some(gm);
    }
    if has_survival
        && let Some(surv_gm) = pack.and_then(|p| GameModeProto::find(&p.game_modes, "survival"))
    {
        return Some(surv_gm);
    }
    explicit_mode
}

fn build_ai_commanders(
    world: &SimWorld,
    enable_ai_opponents: bool,
    default_difficulty: AiDifficulty,
    per_slot_difficulties: &BTreeMap<u8, AiDifficulty>,
    nukes_enabled: bool,
    allow_starter_units: bool,
) -> BuiltAiCommanders {
    let mut report = BTreeMap::new();
    let mut resolved_difficulties = BTreeMap::new();
    if !enable_ai_opponents {
        return (Vec::new(), report, resolved_difficulties);
    }
    let mut commanders = Vec::new();
    for actor in world.active_ai_actors() {
        let diff = actor
            .locked_ai_difficulty
            .map(ai_difficulty_from_scenario)
            .or_else(|| per_slot_difficulties.get(&actor.player.0).copied())
            .unwrap_or(default_difficulty);
        report.insert(actor.player.0.to_string(), diff.label().to_owned());
        resolved_difficulties.insert(actor.player.0, diff);
        commanders.push((
            actor.player,
            actor.team,
            AiCommander::new(actor.team, actor.player)
                .with_difficulty(diff)
                .with_nukes_enabled(nukes_enabled)
                .with_allow_starter_units(allow_starter_units),
        ));
    }
    (commanders, report, resolved_difficulties)
}

fn parse_human_teams(val: Option<&Value>, team_count: u8) -> Result<BTreeSet<u8>, (i32, String)> {
    let Some(v) = val else {
        let mut set = BTreeSet::new();
        set.insert(0);
        return Ok(set);
    };
    if v.is_null() {
        let mut set = BTreeSet::new();
        set.insert(0);
        return Ok(set);
    }
    let arr = v.as_array().ok_or_else(|| {
        (
            -32602,
            String::from("'human_teams' must be an array of team IDs"),
        )
    })?;
    let mut out = BTreeSet::new();
    for item in arr {
        let raw = item
            .as_u64()
            .and_then(|n| u8::try_from(n).ok())
            .ok_or_else(|| {
                (
                    -32602,
                    String::from("'human_teams' entries must be non-negative team integers"),
                )
            })?;
        if raw >= team_count {
            return Err((
                -32602,
                format!("human_teams entry {raw} out of range for team_count {team_count}"),
            ));
        }
        out.insert(raw);
    }
    Ok(out)
}

fn parse_spectators(val: Option<&Value>, slot_count: u8) -> Result<BTreeSet<u8>, (i32, String)> {
    let Some(v) = val else {
        return Ok(BTreeSet::new());
    };
    if v.is_null() {
        return Ok(BTreeSet::new());
    }
    let arr = v.as_array().ok_or_else(|| {
        (
            -32602,
            String::from("'spectators' must be an array of player slot indices"),
        )
    })?;
    let mut out = BTreeSet::new();
    for item in arr {
        let raw = item
            .as_u64()
            .and_then(|n| u8::try_from(n).ok())
            .ok_or_else(|| {
                (
                    -32602,
                    String::from("'spectators' entries must be non-negative slot integers"),
                )
            })?;
        if raw >= slot_count {
            return Err((
                -32602,
                format!("spectators entry {raw} out of range for team_count {slot_count}"),
            ));
        }
        out.insert(raw);
    }
    Ok(out)
}

/// Resolved fog & perspective context for MCP read/step/render/placement tools (`P4AH-001`).
#[derive(Clone, Copy, Debug)]
struct ViewerContext {
    team: TeamId,
    player: Option<PlayerId>,
    /// Populated when `respect_fog` is active and `!world.shares_fog_with_allies()`.
    isolated_player: Option<PlayerId>,
}

impl ViewerContext {
    const fn team_only(team: TeamId) -> Self {
        Self {
            team,
            player: None,
            isolated_player: None,
        }
    }

    fn owns_unit(self, u_team: TeamId, u_owner: PlayerId) -> bool {
        self.isolated_player
            .map_or(u_team == self.team, |vp| u_owner == vp)
    }

    fn tile_state(self, world: &SimWorld, tile: TilePos) -> FogState {
        if let Some(vp) = self.isolated_player {
            world.player_fog_tile_state(vp, tile)
        } else {
            world.fog().tile_state(self.team, tile)
        }
    }

    fn is_tile_visible(self, world: &SimWorld, tile: TilePos) -> bool {
        self.tile_state(world, tile) == FogState::Visible
    }

    fn is_tile_explored(self, world: &SimWorld, tile: TilePos) -> bool {
        self.tile_state(world, tile) != FogState::Unexplored
    }

    fn unit_visibility(self, world: &SimWorld, u: &UnitState) -> UnitVisibility {
        if let Some(vp) = self.isolated_player {
            if u.owner == vp {
                UnitVisibility::Visible
            } else {
                world.unit_visibility_for_player(vp, u.id)
            }
        } else if u.team == self.team {
            UnitVisibility::Visible
        } else {
            world.unit_visibility(self.team, u.id)
        }
    }

    fn unit_visibility_by_id(self, world: &SimWorld, uid: UnitId) -> UnitVisibility {
        if let Some(vp) = self.isolated_player {
            world.unit_visibility_for_player(vp, uid)
        } else {
            world.unit_visibility(self.team, uid)
        }
    }

    fn is_stealth_detected(self, world: &SimWorld, pos: rw_types::Vec2Fx) -> bool {
        if world.fog().is_explicit_reveal_all(self.team) {
            return true;
        }
        if let Some(vp) = self.isolated_player {
            is_tile_stealth_detected_for_player(world, self.team, vp, pos)
        } else {
            world
                .fog()
                .is_tile_stealth_detected(self.team, world.map().world_to_tile(pos))
        }
    }

    fn is_projectile_visible(self, world: &SimWorld, p: &rw_sim::ProjectileSnapshot) -> bool {
        if let Some(vp) = self.isolated_player {
            is_isolated_projectile_visible(world, self.team, vp, p)
        } else {
            world.is_projectile_visible(self.team, p, false)
        }
    }
}

fn viewer_team_arg(args: &Value) -> Result<Option<&Value>, (i32, String)> {
    let team = args.get("team").filter(|v| !v.is_null());
    let perspective = args.get("perspective_team").filter(|v| !v.is_null());
    match (team, perspective) {
        (Some(t), Some(p)) if t != p => Err((
            -32602,
            String::from("'team' and 'perspective_team' disagree; provide one or matching values"),
        )),
        (Some(t), _) => Ok(Some(t)),
        (None, Some(p)) => Ok(Some(p)),
        (None, None) => Ok(None),
    }
}

fn viewer_player_arg(args: &Value) -> Result<Option<&Value>, (i32, String)> {
    let player = args.get("player").filter(|v| !v.is_null());
    let perspective = args.get("perspective_player").filter(|v| !v.is_null());
    match (player, perspective) {
        (Some(p1), Some(p2)) if p1 != p2 => Err((
            -32602,
            String::from(
                "'player' and 'perspective_player' disagree; provide one or matching values",
            ),
        )),
        (Some(p), _) | (None, Some(p)) => Ok(Some(p)),
        (None, None) => Ok(None),
    }
}

fn parse_team_id_value(v: &Value, team_count: u8) -> Result<TeamId, (i32, String)> {
    let raw = v
        .as_u64()
        .and_then(|n| u8::try_from(n).ok())
        .ok_or_else(|| {
            (
                -32602,
                String::from("'team' / 'perspective_team' must be a non-negative integer"),
            )
        })?;
    if raw >= team_count {
        return Err((
            -32602,
            format!("team {raw} out of range (expected 0..{team_count})"),
        ));
    }
    Ok(TeamId(raw))
}

fn parse_viewer_context(
    args: &Value,
    world: &SimWorld,
    respect_fog: bool,
    default_team_zero: bool,
) -> Result<Option<ViewerContext>, (i32, String)> {
    let team_count = world_team_count(world);
    let team_val = viewer_team_arg(args)?;
    let player_val = viewer_player_arg(args)?;

    if let Some(pv) = player_val {
        let raw_pid = pv
            .as_u64()
            .and_then(|n| u8::try_from(n).ok())
            .ok_or_else(|| {
                (
                    -32602,
                    String::from("'player' / 'perspective_player' must be a non-negative integer"),
                )
            })?;
        let pid = PlayerId(raw_pid);
        let p_team = resolve_world_player_team(world, pid).ok_or_else(|| {
            (
                -32602,
                format!("player {raw_pid} is absent from this match"),
            )
        })?;
        if let Some(tv) = team_val {
            let explicit_team = parse_team_id_value(tv, team_count)?;
            if explicit_team != p_team {
                return Err((
                    -32602,
                    format!(
                        "'player' {raw_pid} belongs to team {}, which disagrees with 'team' {}",
                        p_team.0, explicit_team.0
                    ),
                ));
            }
        }
        let isolated_player = (respect_fog && !world.shares_fog_with_allies()).then_some(pid);
        return Ok(Some(ViewerContext {
            team: p_team,
            player: Some(pid),
            isolated_player,
        }));
    }

    let team_opt = match team_val {
        Some(tv) => Some(parse_team_id_value(tv, team_count)?),
        None if respect_fog => {
            return Err((
                -32602,
                String::from(
                    "'respect_fog: true' requires an explicit 'team' / 'perspective_team' (or 'player' / 'perspective_player') argument",
                ),
            ));
        }
        None if default_team_zero => Some(TeamId(0)),
        None => None,
    };

    let Some(team) = team_opt else {
        return Ok(None);
    };

    let isolated_player = if respect_fog && !world.shares_fog_with_allies() {
        let mut active_players: BTreeSet<PlayerId> = world
            .config()
            .players
            .iter()
            .filter(|p| p.team == team && p.control != PlayerControl::Observer)
            .map(|p| p.id)
            .collect();
        for actor in world.resolved_ai_actors() {
            if actor.team == team {
                active_players.insert(actor.player);
            }
        }
        match active_players.len() {
            1 => active_players.into_iter().next(),
            0 => {
                let any_players: Vec<PlayerId> = world
                    .config()
                    .players
                    .iter()
                    .filter(|p| p.team == team)
                    .map(|p| p.id)
                    .collect();
                (any_players.len() == 1).then(|| any_players[0])
            }
            _ => {
                return Err((
                    -32602,
                    format!(
                        "'respect_fog: true' on an isolated-fog scenario where multiple players share team {} requires an explicit 'player' / 'perspective_player' argument",
                        team.0
                    ),
                ));
            }
        }
    } else {
        None
    };

    Ok(Some(ViewerContext {
        team,
        player: isolated_player,
        isolated_player,
    }))
}

fn reject_unknown_keys(args: &Value, allowed: &[&str]) -> Result<(), (i32, String)> {
    if let Some(obj) = args.as_object() {
        for key in obj.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err((-32602, format!("unknown argument '{key}'")));
            }
        }
    }
    Ok(())
}

const INSPECT_CATALOG_ALLOWED_KEYS: &[&str] = &[
    "maps_dir",
    "mods_dir",
    "include_maps",
    "include_units",
    "include_weapons",
    "include_abilities",
    "include_game_modes",
    "category",
    "map_category",
    "map_filter",
    "unit_filter",
];

const CREATE_MATCH_ALLOWED_KEYS: &[&str] = &[
    "seed",
    "map_id",
    "maps_dir",
    "test_flat_map",
    "map_path",
    "mods_dir",
    "biome",
    "team_count",
    "alliances",
    "team_groups",
    "game_mode",
    "survival_classic_waves",
    "survival_difficulty",
    "win_condition",
    "unit_cap_per_team",
    "starting_credits",
    "fog_mode",
    "fog_of_war",
    "nukes_enabled",
    "allow_no_hq_start",
    "elevation_tactics",
    "income_multiplier_pct",
    "spawn_starting_units",
    "starting_units",
    "player_starting_units",
    "share_opt_out_players",
    "revealed_map",
    "shared_control",
    "enable_ai_opponents",
    "ai_difficulty",
    "ai_difficulties",
    "human_teams",
    "spectators",
    "random_starts",
    "random_spawns",
    "export_replay_path",
];

const LIST_MATCHES_ALLOWED_KEYS: &[&str] = &[];

const CLOSE_MATCH_ALLOWED_KEYS: &[&str] = &["match_id"];

const INSPECT_MAP_ALLOWED_KEYS: &[&str] = &[
    "match_id",
    "team",
    "perspective_team",
    "player",
    "perspective_player",
    "respect_fog",
    "include_terrain",
];

const SUGGEST_BUILD_TILE_ALLOWED_KEYS: &[&str] = &[
    "match_id",
    "team",
    "perspective_team",
    "player",
    "perspective_player",
    "structure",
    "unit_type",
    "builder",
    "tile_x",
    "tile_y",
    "near_tile_x",
    "near_tile_y",
    "near_x",
    "near_y",
    "max_suggestions",
    "respect_fog",
];

const ISSUE_COMMANDS_ALLOWED_KEYS: &[&str] = &["match_id", "respect_fog", "commands"];

const STEP_TICKS_ALLOWED_KEYS: &[&str] = &[
    "match_id",
    "ticks",
    "stop_on_winner",
    "perspective_team",
    "team",
    "perspective_player",
    "player",
    "respect_fog",
];

const INSPECT_STATE_ALLOWED_KEYS: &[&str] = &[
    "match_id",
    "team",
    "perspective_team",
    "player",
    "perspective_player",
    "respect_fog",
    "include_units",
];

const SAVE_MATCH_ALLOWED_KEYS: &[&str] = &["match_id", "path", "save_name"];

const LOAD_MATCH_ALLOWED_KEYS: &[&str] = &[
    "path",
    "export_replay_path",
    "maps_dir",
    "mods_dir",
    "enable_ai_opponents",
    "pending_respect_fog",
    "ai_difficulty",
    "ai_difficulties",
];

const RENDER_FRAME_ALLOWED_KEYS: &[&str] = &[
    "match_id",
    "team",
    "perspective_team",
    "player",
    "perspective_player",
    "respect_fog",
    "width",
    "height",
    "center_x",
    "center_y",
    "zoom",
    "output_path",
    "include_image_content",
];

const VERIFY_REPLAY_ALLOWED_KEYS: &[&str] = &["path", "match_id", "maps_dir", "mods_dir"];

const VALIDATE_ASSETS_ALLOWED_KEYS: &[&str] = &["check_mods", "check_maps", "mods_dir", "maps_dir"];

fn serialize_mod_diagnostics(diagnostics: &[ModDiagnostic]) -> Vec<Value> {
    diagnostics
        .iter()
        .map(|d| {
            json!({
                "mod_id": d.mod_id,
                "message": d.message,
                "skipped": d.skipped
            })
        })
        .collect()
}

#[expect(
    clippy::too_many_lines,
    reason = "validates mod manifests, bundled maps, Luau sandbox/runtime, and non-empty unit roster into one report"
)]
fn validate_mods_report(explicit_dir: Option<&Path>) -> (bool, Value, Vec<String>) {
    let mods_path =
        explicit_dir.map_or_else(|| paths::resolve_validate_mods_dir(None), Path::to_path_buf);
    let mods_dir_str = mods_path.display().to_string();

    let sandbox_checks = run_sandbox_kill_switch_checks();
    let mut errors = sandbox_checks.errors.clone();

    let loader = ModLoader::new();
    let options = ModLoadOptions {
        isolate_errors: true,
        ..ModLoadOptions::default()
    };
    match loader.load_directory_with_options(&mods_path, &options) {
        Ok(pack) => {
            let mut bundled = MapIndex::default();
            bundled.bundled(&pack);
            let (bundled_valid, bundled_report, bundled_errors) =
                bundled.validate(&mods_path, false);
            errors.extend(bundled_errors);
            let mut rt_ok = true;
            let mut all_diagnostics = pack.mod_diagnostics.clone();
            match LuauRuntime::new(LuauRuntimeConfig::default()) {
                Ok(mut rt) => match rt.load_mod_pack_isolated(&pack) {
                    Ok(rt_diags) => {
                        all_diagnostics.extend(rt_diags);
                    }
                    Err(err) => {
                        rt_ok = false;
                        errors.push(format!("Luau runtime script error: {err}"));
                    }
                },
                Err(err) => {
                    rt_ok = false;
                    errors.push(format!("LuauRuntime init error: {err}"));
                }
            }

            for diag in &all_diagnostics {
                if diag.skipped {
                    errors.push(format!("[{}] {}", diag.mod_id, diag.message));
                }
            }
            if pack.manifests.is_empty() {
                errors.push(format!(
                    "No mods found in '{}' (restore mods/core or specify a valid mods_dir).",
                    mods_path.display()
                ));
            } else if pack.registry.units.is_empty() {
                errors.push(format!(
                    "Mod pack in '{}' defines zero units.",
                    mods_path.display()
                ));
            }

            let mods_list: Vec<Value> = pack
                .registry
                .mods
                .iter()
                .map(|m| {
                    json!({
                        "id": m.mod_id,
                        "version": m.version,
                        "content_hash_hex": hex32(&m.content_hash)
                    })
                })
                .collect();

            let diagnostics = serialize_mod_diagnostics(&all_diagnostics);

            let valid = rt_ok
                && bundled_valid
                && sandbox_checks.stripped_globals_verified
                && sandbox_checks.env_isolation_verified
                && sandbox_checks.instruction_kill_switch_verified
                && errors.is_empty();

            let report = json!({
                "mods_dir": mods_dir_str,
                "valid": valid,
                "mod_count": pack.manifests.len(),
                "unit_count": pack.registry.units.len(),
                "weapon_count": pack.registry.weapons.len(),
                "ability_count": pack.registry.abilities.len(),
                "game_mode_count": pack.game_modes.len(),
                "runtime_script_count": pack.runtime_scripts.len(),
                "mod_map_count": pack.mod_maps.len(),
                "bundled_maps":bundled_report,
                "registry_hash_hex": hex32(&pack.registry.content_hash),
                "bundle_hash_hex": hex32(&pack.bundle_hash),
                "mods": mods_list,
                "mod_diagnostics": diagnostics,
                "sandbox_checks": sandbox_checks,
                "errors": errors
            });
            (valid, report, errors)
        }
        Err(err) => {
            errors.push(err.to_string());
            let report = json!({
                "mods_dir": mods_dir_str,
                "valid": false,
                "mod_count": 0,
                "unit_count": 0,
                "weapon_count": 0,
                "ability_count": 0,
                "game_mode_count": 0,
                "runtime_script_count": 0,
                "mod_map_count": 0,
                "registry_hash_hex": Value::Null,
                "bundle_hash_hex": Value::Null,
                "mods": [],
                "mod_diagnostics": [],
                "sandbox_checks": sandbox_checks,
                "errors": errors
            });
            (false, report, errors)
        }
    }
}

fn validate_maps_report(explicit_dir: Option<&Path>) -> (bool, Value, Vec<String>) {
    let maps_path =
        explicit_dir.map_or_else(|| paths::resolve_validate_maps_dir(None), Path::to_path_buf);
    let mut index = MapIndex::default();
    index.stock(&maps_path);
    index.validate(&maps_path, true)
}

fn build_synthetic_flat_map(map_id: &str, biome: BiomeKind, slot_count: u8) -> MapData {
    rw_net::replay::build_synthetic_flat_map(map_id, biome, slot_count)
}

fn load_match_map(
    map_path: Option<&str>,
    maps_dir: Option<&Path>,
    map_id: &str,
    test_flat_map: bool,
    explicit_biome: Option<BiomeKind>,
    mod_pack: Option<&LoadedModPack>,
    slot_count: u8,
) -> Result<(MapData, String, String), (i32, String)> {
    if let Some(path_str) = map_path {
        let confined =
            paths::confine_read_path(Path::new(path_str)).map_err(|err| (-32602, err))?;
        let loaded = load_tmx_map(&confined).map_err(|err| {
            (
                -32602,
                format!("failed loading TMX map '{path_str}': {err}"),
            )
        })?;
        let id = normalize_id(&loaded.metadata.id).map_err(|err| (-32602, err))?;
        return Ok((loaded.map, id.to_owned(), "map_path".into()));
    }

    let validated_lookup = validate_canonical_id(map_id).map_err(|err| (-32602, err))?;
    if let Some(entry) = MapIndex::installed(maps_dir, mod_pack)
        .resolve(validated_lookup)
        .map_err(|e| (-32602, e))?
    {
        let source = entry.source();
        let loaded = entry
            .loaded
            .map_err(|e| (-32602, format!("failed loading '{}': {e}", entry.id)))?;
        return Ok((loaded.map, entry.id, source));
    }
    let normalized_id = normalize_id(map_id).map_err(|err| (-32602, err))?;
    if !test_flat_map {
        return Err((
            -32602,
            format!(
                "Unknown map_id '{normalized_id}'. Use inspect_catalog to list installed maps."
            ),
        ));
    }
    let biome = explicit_biome.unwrap_or(BiomeKind::NeonRidge);
    Ok((
        build_synthetic_flat_map(normalized_id, biome, slot_count),
        normalized_id.to_owned(),
        "synthetic".into(),
    ))
}

type LoadedPackMeta = (
    Option<Arc<LoadedModPack>>,
    Arc<BakedRegistry>,
    usize,
    Vec<(String, [u8; 32])>,
);

fn load_match_mod_pack(explicit_dir: Option<&Path>) -> Result<LoadedPackMeta, (i32, String)> {
    let candidate_dir = paths::discover_mods_dir(explicit_dir);
    if let Some(dir) = candidate_dir {
        let opts = ModLoadOptions {
            isolate_errors: true,
            ..ModLoadOptions::default()
        };
        let pack = ModLoader::new()
            .load_directory_with_options(&dir, &opts)
            .map_err(|err| {
                (
                    -32602,
                    format!("failed loading mods from '{}': {err}", dir.display()),
                )
            })?;
        let mod_hashes: Vec<(String, [u8; 32])> = pack
            .registry
            .mods
            .iter()
            .map(|m| (m.mod_id.clone(), m.content_hash))
            .collect();
        let mod_count = pack.manifests.len();
        let registry = Arc::new(pack.registry.clone());
        return Ok((Some(Arc::new(pack)), registry, mod_count, mod_hashes));
    }

    Err((
        -32602,
        String::from("No unit pack found. Restore mods/core or specify mods_dir."),
    ))
}

fn build_mod_sink_from_pack(
    pack: &LoadedModPack,
    seed: u64,
    game_mode: &str,
) -> Result<(LuauModSink, Vec<ModDiagnostic>), (i32, String)> {
    let mut runtime = LuauRuntime::new(LuauRuntimeConfig {
        seed,
        ..LuauRuntimeConfig::default()
    })
    .map_err(|err| (-32603, format!("failed creating LuauRuntime: {err}")))?;
    let rt_diags = runtime
        .load_mod_pack_isolated(pack)
        .map_err(|err| (-32602, format!("failed executing mod scripts: {err}")))?;
    let _ = seed_game_mode_state(&mut runtime, game_mode).map_err(|err| {
        (
            -32603,
            format!("failed setting game_mode '{game_mode}': {err}"),
        )
    })?;
    Ok((LuauModSink::from_pack(runtime, pack), rt_diags))
}

fn replay_export_path(args: &Value) -> Result<Option<PathBuf>, (i32, String)> {
    optional_non_empty_str(args, "export_replay_path")?
        .map(|path| paths::confine_write_path(Path::new(path)).map_err(|err| (-32602, err)))
        .transpose()
}

fn write_initial_replay(
    path: Option<&Path>,
    recorder: &ReplayRecorder,
    checksums: SimChecksums,
) -> Result<(), (i32, String)> {
    if let Some(path) = path {
        recorder
            .snapshot_replay(checksums)
            .save_to_path(path)
            .map_err(|err| {
                (
                    -32603,
                    format!(
                        "failed writing initial replay to '{}': {err}",
                        path.display()
                    ),
                )
            })?;
    }
    Ok(())
}

struct ResolvedReplayMods {
    pack: Option<Arc<LoadedModPack>>,
    registry: Arc<BakedRegistry>,
    sink: Option<LuauModSink>,
}

fn verify_replay_with_mode_and_hooks(
    replay: &ReplayFile,
    map_override: Option<MapData>,
    registry: Option<Arc<BakedRegistry>>,
    mode: Option<GameModeProto>,
    sink: Option<&mut dyn rw_sim::ModEventSink>,
) -> Result<ReplayVerificationReport, NetError> {
    verify_replay_with_assets_mode_and_hooks(
        replay,
        map_override,
        registry,
        mode.filter(has_custom_survival_rosters),
        sink,
    )
}

fn restore_for_resume(
    save: &MatchSave,
    map: &MapData,
    mods: &mut ResolvedReplayMods,
    game_mode: Option<GameModeProto>,
) -> Result<(SimWorld, ReplayRecorder), (i32, String)> {
    let restore_error = |err| (-32602, format!("failed restoring MatchSave state: {err}"));
    let world = save
        .restore_world_with_mode_and_hooks(
            Some(map.clone()),
            Some(Arc::clone(&mods.registry)),
            game_mode,
            mods.sink
                .as_mut()
                .map(|s| s as &mut dyn rw_sim::ModEventSink),
        )
        .map_err(restore_error)?;
    let recorder = save.resume_recorder(&world).map_err(restore_error)?;
    Ok((world, recorder))
}

fn resolve_mods_for_replay_header(
    replay: &ReplayFile,
    explicit_mods_dir: Option<&Path>,
) -> Result<ResolvedReplayMods, (i32, String)> {
    let target_hash = replay.header.mod_registry_hash;
    if replay.header.mod_hashes.is_empty() {
        let builtin = default_cyberpunk_registry();
        if replay.matches_registry_hash(&builtin) {
            return Ok(ResolvedReplayMods {
                pack: None,
                registry: Arc::new(builtin),
                sink: None,
            });
        }
    }

    if let Some(dir) = paths::discover_mods_dir(explicit_mods_dir) {
        let opts = if replay.header.mod_hashes.is_empty() {
            ModLoadOptions {
                isolate_errors: true,
                ..ModLoadOptions::default()
            }
        } else {
            let enabled_mods: BTreeSet<String> = replay
                .header
                .mod_hashes
                .iter()
                .map(|(id, _)| id.clone())
                .collect();
            let load_order: Vec<String> = replay
                .header
                .mod_hashes
                .iter()
                .map(|(id, _)| id.clone())
                .collect();
            ModLoadOptions {
                enabled_mods: Some(enabled_mods),
                load_order,
                isolate_errors: true,
            }
        };
        let pack = ModLoader::new()
            .load_directory_with_options(&dir, &opts)
            .map_err(|err| {
                (
                    -32602,
                    format!("failed loading mods from '{}': {err}", dir.display()),
                )
            })?;
        if replay.matches_registry_hash(&pack.registry) {
            let (sink, _) = build_mod_sink_from_pack(
                &pack,
                replay.header.seed,
                &replay.header.config.game_mode,
            )?;
            return Ok(ResolvedReplayMods {
                registry: Arc::new(pack.registry.clone()),
                pack: Some(Arc::new(pack)),
                sink: Some(sink),
            });
        }
        return Err((
            -32602,
            format!(
                "mod registry hash mismatch: {}",
                replay.format_registry_mismatch_diff(&pack.registry)
            ),
        ));
    }
    Err((
        -32602,
        format!(
            "cannot locate mods matching registry hash {}",
            hex32(&target_hash)
        ),
    ))
}

fn resolve_map_for_replay_header(
    replay: &ReplayFile,
    explicit_maps_dir: Option<&Path>,
    mod_pack: Option<&LoadedModPack>,
) -> Result<(MapData, String), (i32, String)> {
    let target_hash = replay.header.map_hash;
    let map_id = &replay.header.config.map_id;
    let biome = replay.header.config.biome;
    let has_disallowed_slash = match map_id.split_once(':') {
        Some((pkg, rest)) => {
            pkg.contains('/')
                || rest.starts_with('/')
                || rest.ends_with('/')
                || rest.contains("//")
                || rest.split('/').any(|seg| seg.starts_with('.'))
        }
        None => map_id.contains('/'),
    };
    if map_id.trim().is_empty()
        || map_id.starts_with('.')
        || has_disallowed_slash
        || map_id.contains('\\')
        || map_id.contains("..")
        || map_id.chars().any(char::is_control)
    {
        return Err((
            -32602,
            format!(
                "invalid map_id '{map_id}': path traversal and control characters are forbidden"
            ),
        ));
    }
    if let Ok(id) = validate_canonical_id(map_id)
        && let Ok(Some(entry)) = MapIndex::installed(explicit_maps_dir, mod_pack).resolve(id)
    {
        let source = entry.source();
        if let Ok(loaded) = entry.loaded
            && replay.matches_map_hash(&loaded.map)
        {
            return Ok((loaded.map, source));
        }
    }
    // Match exact BLAKE3 content hash against approved installed catalog entries.
    let mut hash_matches = Vec::new();
    for entry in MapIndex::installed(explicit_maps_dir, mod_pack).entries_for_hash_lookup() {
        let source = entry.source();
        if let Ok(loaded) = entry.loaded
            && replay.matches_map_hash(&loaded.map)
        {
            hash_matches.push((loaded.map, source));
        }
    }
    if hash_matches.len() == 1 {
        return Ok(hash_matches.remove(0));
    }
    if let Some(flat) =
        rw_net::replay::resolve_synthetic_flat_map_by_hash(map_id, biome, target_hash)
    {
        return Ok((flat, "synthetic".into()));
    }

    Err((
        -32602,
        format!(
            "cannot locate map '{map_id}' matching hash {}",
            hex32(&target_hash)
        ),
    ))
}

fn resolve_game_mode_proto<'a>(
    pack: Option<&'a LoadedModPack>,
    requested: Option<&str>,
) -> Result<Option<&'a GameModeProto>, (i32, String)> {
    let Some(req) = requested else {
        return Ok(None);
    };
    if let Some(p) = pack {
        if let Some(gm) = GameModeProto::find(&p.game_modes, req) {
            return Ok(Some(gm));
        }
        if !p.game_modes.is_empty() {
            let valid_modes: Vec<&str> = p
                .game_modes
                .iter()
                .map(|gm| strip_mod_prefix(&gm.code_name))
                .collect();
            return Err((
                -32602,
                format!(
                    "unknown game_mode '{req}' (available: {})",
                    valid_modes.join(", ")
                ),
            ));
        }
    }
    Ok(None)
}

fn parse_win_condition_str(raw: &str) -> Option<WinCondition> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "allfactoriesandbuilders" | "all_factories_and_builders" | "standard" => {
            Some(WinCondition::AllFactoriesAndBuilders)
        }
        "commandcenteronly" | "command_center_only" | "hq_kill" | "cc_only" | "regicide" => {
            Some(WinCondition::CommandCenterOnly)
        }
        "annihilation" | "all_units" | "destroy_all" => Some(WinCondition::Annihilation),
        "customscript" | "custom_script" | "custom" | "none" | "luau" => {
            Some(WinCondition::CustomScript)
        }
        _ => None,
    }
}

fn strip_mod_prefix(code: &str) -> &str {
    code.rsplit_once(':').map_or(code, |(_, tail)| tail)
}

fn derive_spawn_teams_and_random_starts(
    map: &MapData,
    players: &[PlayerSlot],
    tick0_cmds: &[ReplayCommand],
    fallback_sequential: bool,
) -> (BTreeMap<TilePos, TeamId>, bool) {
    let mut spawn_teams: BTreeMap<TilePos, TeamId> = BTreeMap::new();
    let mut player_spawns: BTreeMap<PlayerId, TilePos> = BTreeMap::new();
    let active_players: Vec<&PlayerSlot> = players
        .iter()
        .filter(|p| p.control != PlayerControl::Observer)
        .collect();
    let active_ids: BTreeSet<PlayerId> = active_players.iter().map(|p| p.id).collect();

    for cmd in tick0_cmds {
        let (team, owner, pos) = match *cmd {
            ReplayCommand::SandboxSpawnUnitOwned {
                team, owner, pos, ..
            } => (team, Some(owner), pos),
            ReplayCommand::SandboxSpawnUnit { team, pos, .. } => (team, None, pos),
            _ => continue,
        };
        if team.0 == u8::MAX {
            continue;
        }
        if let Some(pid) = owner
            && !active_ids.contains(&pid)
        {
            continue;
        }
        let mut best: Option<(TilePos, f64)> = None;
        for &tile in &map.spawns {
            let center = map.tile_to_world_center(tile);
            let dx = pos.x.to_f64() - center.x.to_f64();
            let dy = pos.y.to_f64() - center.y.to_f64();
            let dist_sq = dx * dx + dy * dy;
            if dist_sq <= 256.0 && best.is_none_or(|(_, d)| dist_sq < d) {
                best = Some((tile, dist_sq));
            }
        }
        if let Some((tile, _)) = best {
            spawn_teams.entry(tile).or_insert(team);
            if let Some(pid) = owner {
                player_spawns.entry(pid).or_insert(tile);
            }
        }
    }

    if spawn_teams.is_empty() && fallback_sequential {
        for (idx, player) in active_players.iter().enumerate() {
            if let Some(&tile) = map.spawns.get(idx) {
                spawn_teams.insert(tile, player.team);
            }
        }
        return (spawn_teams, false);
    }

    let mut shuffled = false;
    for (idx, player) in active_players.iter().enumerate() {
        let expected = map.spawns.get(idx).copied();
        if let Some(actual) = player_spawns.get(&player.id).copied() {
            if expected != Some(actual) {
                shuffled = true;
                break;
            }
        } else if let Some(exp_tile) = expected
            && spawn_teams
                .get(&exp_tile)
                .is_some_and(|&t| t != player.team)
        {
            shuffled = true;
            break;
        }
    }
    (spawn_teams, shuffled)
}

fn count_units_and_structures(world: &SimWorld) -> (BTreeMap<u8, u32>, BTreeMap<u8, u32>) {
    let mut units: BTreeMap<u8, u32> = BTreeMap::new();
    let mut structures: BTreeMap<u8, u32> = BTreeMap::new();
    for slot in &world.config().players {
        units.entry(slot.team.0).or_insert(0);
        structures.entry(slot.team.0).or_insert(0);
    }
    for u in world.units().dense_slice() {
        if u.is_structure {
            let entry = structures.entry(u.team.0).or_insert(0);
            *entry = (*entry).saturating_add(1);
        } else {
            let entry = units.entry(u.team.0).or_insert(0);
            *entry = (*entry).saturating_add(1);
        }
    }
    (units, structures)
}

fn collect_team_credits(world: &SimWorld) -> BTreeMap<u8, i32> {
    let mut credits = BTreeMap::new();
    for slot in &world.config().players {
        credits.insert(slot.team.0, world.team_credits(slot.team));
    }
    for actor in world.resolved_ai_actors() {
        credits.insert(actor.team.0, world.team_credits(actor.team));
    }
    credits
}

fn collect_player_credits(world: &SimWorld) -> BTreeMap<u8, i32> {
    let mut credits = BTreeMap::new();
    for slot in &world.config().players {
        if slot.control != PlayerControl::Observer {
            credits.insert(slot.id.0, world.player_credits(slot.id));
        }
    }
    for actor in world.resolved_ai_actors() {
        credits
            .entry(actor.player.0)
            .or_insert_with(|| world.player_credits(actor.player));
    }
    credits
}

fn build_squad_summaries(
    snap: &rw_sim::WorldRenderSnapshot,
    visible_filter: Option<&BTreeSet<UnitId>>,
    redact_viewer: Option<ViewerContext>,
) -> Vec<Value> {
    let mut groups: BTreeMap<(u8, u8, u64), Vec<&rw_sim::UnitSnapshot>> = BTreeMap::new();
    for u in &snap.units {
        if u.is_structure {
            continue;
        }
        if let Some(allowed) = visible_filter
            && !allowed.contains(&u.id)
        {
            continue;
        }
        let domain_key = match u.move_domain {
            MoveDomain::Land => 0,
            MoveDomain::Naval => 1,
            MoveDomain::Hover => 2,
            MoveDomain::Amphibious => 3,
            MoveDomain::Air => 4,
        };
        let order_key = if redact_viewer.is_some_and(|v| !v.owns_unit(u.team, u.owner)) {
            0
        } else {
            u.active_order_id.map_or(0, |o| o.0)
        };
        groups
            .entry((u.team.0, domain_key, order_key))
            .or_default()
            .push(u);
    }

    groups
        .into_iter()
        .map(|((team, _domain, order_id), members)| {
            let count = members.len();
            let (mut sum_x, mut sum_y, mut sum_hp_pct) = (0.0_f64, 0.0_f64, 0.0_f64);
            for m in &members {
                sum_x += m.pos.x.to_f64();
                sum_y += m.pos.y.to_f64();
                let max_hp = f64::from(m.max_hp.max(1));
                sum_hp_pct += (f64::from(m.hp) * 100.0) / max_hp;
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "squad member count fits comfortably in f64"
            )]
            let denom = (count as f64).max(1.0);
            json!({
                "team": team,
                "active_order_id": if order_id == 0 { Value::Null } else { json!(order_id) },
                "unit_count": count,
                "centroid_x": ((sum_x / denom) * 100.0).round() / 100.0,
                "centroid_y": ((sum_y / denom) * 100.0).round() / 100.0,
                "avg_hp_pct": ((sum_hp_pct / denom) * 10.0).round() / 10.0
            })
        })
        .collect()
}

fn count_set_bits(words: &[u64], total_tiles: usize) -> usize {
    let raw: usize = words
        .iter()
        .map(|w| usize::try_from(w.count_ones()).unwrap_or(0))
        .sum();
    raw.min(total_tiles)
}

fn pct_u64(part: usize, total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "tile counts easily fit within f64 mantissa"
    )]
    let pct = (part as f64 * 100.0) / (total as f64);
    (pct * 100.0).round() / 100.0
}

fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

fn round3(val: f64) -> f64 {
    (val * 1000.0).round() / 1000.0
}

fn parse_finite_f32(val: &Value, key: &str) -> Result<f32, (i32, String)> {
    let f = val
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| (-32602, format!("argument '{key}' must be a finite number")))?;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "camera world coordinate / zoom fits safely in f32"
    )]
    let out = f as f32;
    if !out.is_finite() {
        return Err((-32602, format!("argument '{key}' out of f32 range")));
    }
    Ok(out)
}

fn parse_biome_str(raw: &str) -> Option<BiomeKind> {
    match raw {
        "NeonRidge" | "neon_ridge" => Some(BiomeKind::NeonRidge),
        "AshDesert" | "ash_desert" => Some(BiomeKind::AshDesert),
        "SlagCaldera" | "slag_caldera" => Some(BiomeKind::SlagCaldera),
        "AcidWetlands" | "acid_wetlands" => Some(BiomeKind::AcidWetlands),
        "DarkArchipelago" | "dark_archipelago" => Some(BiomeKind::DarkArchipelago),
        "ToxicHighlands" | "toxic_highlands" => Some(BiomeKind::ToxicHighlands),
        _ => None,
    }
}

const fn ai_difficulty_to_code(difficulty: AiDifficulty) -> u8 {
    match difficulty {
        AiDifficulty::VeryEasy => 0,
        AiDifficulty::Easy => 1,
        AiDifficulty::Medium => 2,
        AiDifficulty::Hard => 3,
        AiDifficulty::VeryHard => 4,
        AiDifficulty::Impossible => 5,
    }
}

const fn ai_difficulty_from_code(code: u8) -> AiDifficulty {
    match code {
        0 => AiDifficulty::VeryEasy,
        1 => AiDifficulty::Easy,
        3 => AiDifficulty::Hard,
        4 => AiDifficulty::VeryHard,
        5 => AiDifficulty::Impossible,
        _ => AiDifficulty::Medium,
    }
}

fn parse_ai_difficulty_str(raw: &str) -> Option<AiDifficulty> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "veryeasy" | "very_easy" | "very easy" | "very-easy" => Some(AiDifficulty::VeryEasy),
        "easy" => Some(AiDifficulty::Easy),
        "medium" => Some(AiDifficulty::Medium),
        "hard" => Some(AiDifficulty::Hard),
        "veryhard" | "very_hard" | "very hard" | "very-hard" => Some(AiDifficulty::VeryHard),
        "impossible" => Some(AiDifficulty::Impossible),
        _ => None,
    }
}

fn checksums_to_json(cs: &SimChecksums) -> Value {
    json!({
        "tick": cs.tick.0,
        "overall": hex32(&cs.overall),
        "units": hex32(&cs.units),
        "economy": hex32(&cs.economy),
        "projectiles": hex32(&cs.projectiles),
        "rng": hex32(&cs.rng),
        "mod_state": hex32(&cs.mod_state)
    })
}

fn non_null<'a>(args: &'a Value, key: &str) -> Option<&'a Value> {
    args.get(key).filter(|v| !v.is_null())
}

fn required_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, (i32, String)> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (-32602, format!("missing required string argument '{key}'")))
}

fn optional_non_empty_str<'a>(
    args: &'a Value,
    key: &str,
) -> Result<Option<&'a str>, (i32, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| (-32602, format!("argument '{key}' must be a string")))?;
            if s.is_empty() {
                return Err((-32602, format!("argument '{key}' must not be empty")));
            }
            Ok(Some(s))
        }
    }
}

fn optional_u64(args: &Value, key: &str, default: u64) -> Result<u64, (i32, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_u64().ok_or_else(|| {
            (
                -32602,
                format!("argument '{key}' must be a non-negative integer"),
            )
        }),
    }
}

fn optional_i32(args: &Value, key: &str, default: i32) -> Result<i32, (i32, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| (-32602, format!("argument '{key}' must be a 32-bit integer"))),
    }
}

fn optional_i32_min(args: &Value, key: &str, default: i32, min: i32) -> Result<i32, (i32, String)> {
    let val = optional_i32(args, key, default)?;
    if val < min {
        return Err((
            -32602,
            format!("argument '{key}' must be >= {min} (got {val})"),
        ));
    }
    Ok(val)
}

fn optional_bool(args: &Value, key: &str, default: bool) -> Result<bool, (i32, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| (-32602, format!("argument '{key}' must be a boolean"))),
    }
}

enum BoundedLine {
    Eof,
    Ok,
    Oversized,
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> io::Result<BoundedLine> {
    buf.clear();
    let mut oversized = false;
    let mut saw_any = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if available.is_empty() {
            return Ok(if !saw_any {
                BoundedLine::Eof
            } else if oversized {
                BoundedLine::Oversized
            } else {
                BoundedLine::Ok
            });
        }
        saw_any = true;
        let newline_pos = available.iter().position(|&b| b == b'\n');
        let chunk_len = newline_pos.map_or(available.len(), |idx| idx + 1);
        if !oversized {
            if buf.len().saturating_add(chunk_len) > max_bytes {
                oversized = true;
                buf.clear();
            } else {
                buf.extend_from_slice(&available[..chunk_len]);
            }
        }
        reader.consume(chunk_len);
        if newline_pos.is_some() {
            return Ok(if oversized {
                BoundedLine::Oversized
            } else {
                BoundedLine::Ok
            });
        }
    }
}

fn replay_command_owner_team(cmd: &ReplayCommand, players: &[PlayerSlot]) -> Option<TeamId> {
    match cmd {
        ReplayCommand::Stamped(sc) | ReplayCommand::EnqueuePending(sc) => Some(
            players
                .iter()
                .find(|p| p.id == sc.player)
                .map_or(TeamId(sc.player.0), |p| p.team),
        ),
        ReplayCommand::MoveSquad { team, .. }
        | ReplayCommand::RefineRoute { team, .. }
        | ReplayCommand::UpgradeStructure { team, .. }
        | ReplayCommand::RevertStructure { team, .. }
        | ReplayCommand::SellStructure { team, .. }
        | ReplayCommand::CancelUpgrade { team, .. }
        | ReplayCommand::CancelConstruction { team, .. }
        | ReplayCommand::RepairQueued { team, .. }
        | ReplayCommand::ReclaimQueued { team, .. }
        | ReplayCommand::GuardQueued { team, .. }
        | ReplayCommand::LoadTransportQueued { team, .. }
        | ReplayCommand::UnloadTransportQueued { team, .. }
        | ReplayCommand::SetRallyMode { team, .. }
        | ReplayCommand::SetRallyTarget { team, .. }
        | ReplayCommand::QueueNukeMissile { team, .. }
        | ReplayCommand::QueueAntiNuke { team, .. }
        | ReplayCommand::SetSubmerged { team, .. }
        | ReplayCommand::AiDirectiveUpdate { team, .. }
        | ReplayCommand::SandboxSpawnUnit { team, .. }
        | ReplayCommand::SandboxSpawnUnitOwned { team, .. }
        | ReplayCommand::SandboxGrantCredits { team, .. }
        | ReplayCommand::SandboxRevealFog { team, .. }
        | ReplayCommand::ModularSlotAction { team, .. }
        | ReplayCommand::SandboxDropNuke { team, .. } => Some(*team),
        ReplayCommand::SandboxSetInvincible { team, .. }
        | ReplayCommand::SandboxSetFreezeAi { team, .. } => *team,
        ReplayCommand::SandboxDestroyUnit { .. }
        | ReplayCommand::SandboxCompleteConstruction { .. }
        | ReplayCommand::SandboxSetTeam { .. }
        | ReplayCommand::SandboxSetHealth { .. }
        | ReplayCommand::SandboxStockpileOrdnance { .. }
        | ReplayCommand::SandboxKillAt { .. }
        | ReplayCommand::SandboxDeleteAt { .. }
        | ReplayCommand::SandboxCloneAt { .. }
        | ReplayCommand::SandboxFinishQueueAt { .. }
        | ReplayCommand::SandboxBrush { .. }
        | ReplayCommand::SandboxCycleAlliance { .. }
        | ReplayCommand::SandboxSetUnitTeamAt { .. } => None,
    }
}

fn resolve_direct_command_player(sc: &SimCommand, players: &[PlayerSlot]) -> PlayerId {
    direct_sim_command_team(sc)
        .and_then(|t| {
            players
                .iter()
                .find(|p| p.team == t && p.control != PlayerControl::Observer)
                .map(|p| p.id)
        })
        .unwrap_or(PlayerId(0))
}

fn direct_sim_command_team(sc: &SimCommand) -> Option<TeamId> {
    match sc {
        SimCommand::MoveSquad { team, .. }
        | SimCommand::RefineRoute { team, .. }
        | SimCommand::UpgradeStructure { team, .. }
        | SimCommand::RevertStructure { team, .. }
        | SimCommand::SellStructure { team, .. }
        | SimCommand::CancelUpgrade { team, .. }
        | SimCommand::CancelConstruction { team, .. }
        | SimCommand::RepairQueued { team, .. }
        | SimCommand::ReclaimQueued { team, .. }
        | SimCommand::SetRallyMode { team, .. }
        | SimCommand::SetRallyTarget { team, .. }
        | SimCommand::TeamPing { team, .. }
        | SimCommand::GuardQueued { team, .. }
        | SimCommand::LoadTransportQueued { team, .. }
        | SimCommand::UnloadTransportQueued { team, .. }
        | SimCommand::QueueNukeMissile { team, .. }
        | SimCommand::QueueAntiNuke { team, .. }
        | SimCommand::SetSubmerged { team, .. }
        | SimCommand::AiDirectiveUpdate { team, .. }
        | SimCommand::SandboxSpawnUnit { team, .. }
        | SimCommand::SandboxGrantCredits { team, .. }
        | SimCommand::SandboxRevealFog { team, .. }
        | SimCommand::ModularSlotAction { team, .. }
        | SimCommand::SandboxDropNuke { team, .. } => Some(*team),
        SimCommand::SandboxSetInvincible { team, .. }
        | SimCommand::SandboxSetFreezeAi { team, .. } => *team,
        _ => None,
    }
}

fn replay_command_owner_team_in_world(cmd: &ReplayCommand, world: &SimWorld) -> Option<TeamId> {
    match cmd {
        ReplayCommand::Stamped(sc) | ReplayCommand::EnqueuePending(sc) => {
            resolve_world_player_team(world, sc.player)
                .or_else(|| replay_command_owner_team(cmd, &world.config().players))
        }
        _ => replay_command_owner_team(cmd, &world.config().players),
    }
}

fn headless_command_owner_team_in_world(cmd: &HeadlessCommand, world: &SimWorld) -> Option<TeamId> {
    match cmd {
        HeadlessCommand::Replay(rc) => replay_command_owner_team_in_world(rc, world),
        HeadlessCommand::Direct(sc) => direct_sim_command_team(sc),
    }
}

fn headless_command_owner_player(cmd: &HeadlessCommand) -> Option<PlayerId> {
    match cmd {
        HeadlessCommand::Replay(ReplayCommand::Stamped(sc) | ReplayCommand::EnqueuePending(sc)) => {
            Some(sc.player)
        }
        HeadlessCommand::Replay(ReplayCommand::SandboxSpawnUnitOwned { owner, .. }) => Some(*owner),
        HeadlessCommand::Direct(SimCommand::Player { player, .. }) => Some(*player),
        _ => None,
    }
}

fn record_executed_headless_commands_per_team(
    counts: &mut BTreeMap<TeamId, u64>,
    cmds: &[HeadlessCommand],
    world: &SimWorld,
) {
    for cmd in cmds {
        if let Some(team) = headless_command_owner_team_in_world(cmd, world) {
            let entry = counts.entry(team).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }
}

fn record_executed_commands_per_team(
    counts: &mut BTreeMap<TeamId, u64>,
    cmds: &[ReplayCommand],
    world: &SimWorld,
) {
    for cmd in cmds {
        if let Some(team) = replay_command_owner_team_in_world(cmd, world) {
            let entry = counts.entry(team).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }
}

fn ok_response(id: Value, result: Value) -> JsonRpcResponse {
    JsonRpcResponse {
        jsonrpc: "2.0",
        id,
        result: Some(result),
        error: None,
    }
}

fn error_response(id: Value, code: i32, message: String) -> JsonRpcResponse {
    JsonRpcResponse {
        jsonrpc: "2.0",
        id,
        result: None,
        error: Some(JsonRpcError { code, message }),
    }
}

fn tool_text_result(payload: &Value, is_error: bool) -> Value {
    let text = serde_json::to_string_pretty(payload).unwrap_or_else(|_| payload.to_string());
    json!({
        "content": [
            {
                "type": "text",
                "text": text
            }
        ],
        "structuredContent": payload,
        "isError": is_error
    })
}

fn tool_image_and_text_result(
    payload: &Value,
    image_base64: &str,
    mime_type: &'static str,
) -> Value {
    let mut summary = payload.clone();
    if let Some(obj) = summary.as_object_mut() {
        obj.remove("png_base64");
    }
    let text = serde_json::to_string_pretty(&summary).unwrap_or_else(|_| summary.to_string());
    json!({
        "content": [
            {
                "type": "text",
                "text": text
            },
            {
                "type": "image",
                "data": image_base64,
                "mimeType": mime_type
            }
        ],
        "structuredContent": summary,
        "isError": false
    })
}

fn tool_spec(name: &str, description: &str, input_schema: Value) -> Value {
    let mut map = serde_json::Map::with_capacity(3);
    map.insert(String::from("name"), Value::String(name.to_owned()));
    map.insert(
        String::from("description"),
        Value::String(description.to_owned()),
    );
    map.insert(String::from("inputSchema"), input_schema);
    Value::Object(map)
}

/// Returns the JSON Schema definitions for all `14` Rusty Warfare MCP tools.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "declarative JSON Schema definitions for all 14 AI-piloting, match-lifecycle, vision, save/load, and verification MCP tools"
)]
pub fn tool_definitions() -> Vec<Value> {
    let difficulty_enum = json!([
        "VeryEasy",
        "Easy",
        "Medium",
        "Hard",
        "VeryHard",
        "Impossible",
        "Very Easy",
        "Very Hard",
        "very_easy",
        "easy",
        "medium",
        "hard",
        "very_hard",
        "impossible"
    ]);
    let preset_names = StartingUnitsPreset::STOCK_MENU_ORDER
        .into_iter()
        .chain([StartingUnitsPreset::CustomNone])
        .map(StartingUnitsPreset::as_str)
        .collect::<Vec<_>>();
    let preset_options = json!([
        { "type": "string", "enum": preset_names },
        { "type": "integer", "enum": [1, 2, 3, 4, 100, 101, 102, 103, 5, 9] }
    ]);
    vec![
        tool_spec(
            "inspect_catalog",
            "Fast read-only startup discovery returning .tmx maps (including mod-bundled maps), unit combat/economy/movement/tech-tree stats with attached weapon profiles, weapon catalog, abilities, and game modes. Use include_* flags and optional category/map_filter/unit_filter filters to keep responses compact.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "maps_dir": { "type": "string" },
                    "mods_dir": { "type": "string" },
                    "include_maps": { "type": "boolean", "default": true },
                    "include_units": { "type": "boolean", "default": true },
                    "include_weapons": { "type": "boolean", "default": true },
                    "include_abilities": { "type": "boolean", "default": true },
                    "include_game_modes": { "type": "boolean", "default": true },
                    "category": {
                        "type": "string",
                        "enum": ["skirmish", "survival", "challenge", "campaign"],
                        "description": "Optional case-insensitive map category filter."
                    },
                    "map_category": {
                        "type": "string",
                        "enum": ["skirmish", "survival", "challenge", "campaign"],
                        "description": "Alias for category."
                    },
                    "map_filter": { "type": "string", "description": "Optional case-insensitive substring filter matching map id or name." },
                    "unit_filter": { "type": "string", "description": "Optional case-insensitive substring filter matching unit code_name or display_name." }
                }
            }),
        ),
        tool_spec(
            "create_match",
            "Create a deterministic 60 Hz headless SimWorld match from a .tmx map, mod-bundled map, or synthetic flat map with full game_mode, win_condition, unit_cap_per_team, custom alliances/team_groups (e.g. 2v2, FFA), per-slot ai_difficulties, and optional .rwr replay auto-export.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "seed": { "type": "integer", "minimum": 0, "default": 1 },
                    "map_id": { "type": "string", "default": "dual_ridge" },
                    "maps_dir":{"type":"string","description":"Installed map directory, as in inspect_catalog."},
                    "test_flat_map": { "type": "boolean", "default": false, "description": "Allow a flat test fixture for a missing map ID. Installed maps always take precedence." },
                    "map_path": { "type": "string" },
                    "mods_dir": { "type": "string" },
                    "biome": {
                        "type": "string",
                        "enum": [
                            "NeonRidge",
                            "AshDesert",
                            "SlagCaldera",
                            "AcidWetlands",
                            "DarkArchipelago",
                            "ToxicHighlands",
                            "neon_ridge",
                            "ash_desert",
                            "slag_caldera",
                            "acid_wetlands",
                            "dark_archipelago",
                            "toxic_highlands"
                        ]
                    },
                    "team_count": { "type": "integer", "minimum": 1, "maximum": 10, "default": 2, "description": "Number of player slots (1..=10; 1 allowed in sandbox or survival mode)." },
                    "alliances": {
                        "oneOf": [
                            { "type": "array", "items": { "type": "integer", "minimum": 0, "maximum": 9 } },
                            { "type": "string", "description": "Alliance preset such as '2v2', '3v3', '2v1', or 'ffa'." }
                        ],
                        "description": "Per-slot team IDs (e.g. [0, 0, 1, 1] for 2v2) or alliance preset string."
                    },
                    "team_groups": {
                        "oneOf": [
                            { "type": "array", "items": { "type": "array", "items": { "type": "integer", "minimum": 0, "maximum": 9 } } },
                            { "type": "string" }
                        ],
                        "description": "Allied player slot groups (e.g. [[0, 1], [2, 3]] for 2v2)."
                    },
                    "game_mode": {
                        "type": "string",
                        "description": "Game mode code_name from mods/core (e.g. 'standard_skirmish', 'hq_assassination', 'sudden_death', 'income_wars', 'no_nukes_tactical', 'experimental_wars', 'sandbox', 'survival')."
                    },
                    "survival_classic_waves": {
                        "type": "boolean",
                        "default": false,
                        "description": "When game_mode is survival, use the classic 6-stage wave progression instead of modern weighted rosters."
                    },
                    "survival_difficulty": {
                        "type": "integer",
                        "minimum": -2,
                        "maximum": 3,
                        "default": 0,
                        "description": "When game_mode is survival, wave difficulty offset (-2 Very Easy .. 3 Impossible; 0 Medium)."
                    },
                    "win_condition": {
                        "type": "string",
                        "enum": ["AllFactoriesAndBuilders", "CommandCenterOnly", "Annihilation", "CustomScript", "all_factories_and_builders", "command_center_only", "hq_kill", "annihilation", "custom_script"]
                    },
                    "unit_cap_per_team": { "type": "integer", "minimum": 0, "maximum":u32::MAX, "default": 1000, "description": "Mobile units and queued units per player. Zero selects the minimum of one. Responses report the effective cap." },
                    "starting_credits": { "type": "integer", "minimum": 0 },
                    "fog_mode": {
                        "type": "string",
                        "enum": ["none", "regular", "los"],
                        "description": "3-way Fog-of-War mode: 'none' (no shroud/fog), 'regular' (black shroud; explored stays permanently visible), or 'los' (dynamic line-of-sight re-shrouding). Takes precedence over legacy fog_of_war."
                    },
                    "fog_of_war": { "type": "boolean" },
                    "nukes_enabled": { "type": "boolean" },
                    "allow_no_hq_start": { "type": "boolean", "description": "Use survival until the first completed HQ in a CommandCenterOnly match." },
                    "elevation_tactics": { "type": "boolean", "default": false, "description": "Enable elevation sight and range rules, radar and stealth detection." },
                    "income_multiplier_pct": { "type": "integer", "minimum": 10, "maximum": 65535 },
                    "spawn_starting_units": { "type": "boolean", "default": true },
                    "starting_units": {
                        "anyOf": preset_options,
                        "default": "default",
                        "description": "Starting army by name or stock menu ID. Legacy ID 5 selects Experimental Spider and 9 removes the initial builder and command center."
                    },
                    "player_starting_units": {
                        "type": "object",
                        "additionalProperties": { "anyOf": preset_options },
                        "description": "Optional per-player starting army preset overrides keyed by player slot ID (\"0\"..\"9\")."
                    },
                    "share_opt_out_players": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0, "maximum": 9 },
                        "description": "Optional player slot IDs opted out of shared allied control (-share off)."
                    },
                    "revealed_map": {
                        "type": "boolean",
                        "default": false,
                        "description": "Pre-reveals all terrain as Explored at match start while keeping live unit visibility governed by fog_mode."
                    },
                    "shared_control": {
                        "type": "boolean",
                        "default": false,
                        "description": "Whether allied players share direct unit control (persisted across save_match/load_match)."
                    },
                    "enable_ai_opponents": { "type": "boolean", "default": false },
                    "ai_difficulty": {
                        "type": "string",
                        "enum": difficulty_enum,
                        "default": "Medium",
                        "description": "Default zero-cheat difficulty tier for AI slots."
                    },
                    "ai_difficulties": {
                        "oneOf": [
                            { "type": "array", "items": { "anyOf": [{ "type": "string", "enum": difficulty_enum }, { "type": "null" }] } },
                            { "type": "object", "additionalProperties": { "type": "string", "enum": difficulty_enum } }
                        ],
                        "description": "Per-slot AI difficulty overrides (array by slot index with optional null skips, or map {\"1\": \"Hard\", \"2\": \"Impossible\"})."
                    },
                    "human_teams": { "type": "array", "items": { "type": "integer", "minimum": 0, "maximum": 9 } },
                    "spectators": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0, "maximum": 9 },
                        "description": "Optional player slot indices assigned PlayerControl::Observer (no starting units, no AI commander, gameplay commands rejected)."
                    },
                    "random_starts": {
                        "type": "boolean",
                        "default": false,
                        "description": "Deterministically shuffles map spawn positions using seed while preserving map_hash."
                    },
                    "random_spawns": {
                        "type": "boolean",
                        "default": false,
                        "description": "Alias for random_starts."
                    },
                    "export_replay_path": { "type": "string", "description": "Optional .rwr file path automatically written and kept up to date after step_ticks." }
                }
            }),
        ),
        tool_spec(
            "list_matches",
            "List all currently active headless matches retained in server memory (most recently accessed first), along with capacity against MAX_ACTIVE_MATCHES.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }),
        ),
        tool_spec(
            "close_match",
            "Close and free an active headless match from server memory by match_id to reclaim resources and avoid LRU eviction of other active matches.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["match_id"],
                "properties": {
                    "match_id": { "type": "string" }
                }
            }),
        ),
        tool_spec(
            "inspect_map",
            "Inspect map geometry, spawns, resource nodes (with extractor occupancy), and compact ASCII terrain rows for an active match, optionally filtered by team or isolated-player fog-of-war.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["match_id"],
                "properties": {
                    "match_id": { "type": "string" },
                    "team": { "type": "integer", "minimum": 0, "maximum": 9 },
                    "perspective_team": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Alias for team." },
                    "player": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Optional viewer player slot (required under respect_fog: true when multiple players share a team on an isolated-fog scenario)." },
                    "perspective_player": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Alias for player." },
                    "respect_fog": { "type": "boolean", "default": false },
                    "include_terrain": { "type": "boolean", "default": true }
                }
            }),
        ),
        tool_spec(
            "suggest_build_tile",
            "Validate a candidate build tile (tile_x, tile_y) and/or return top valid buildable tiles near a base, builder, or resource node using authoritative SimWorld placement & terrain rules.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["match_id"],
                "anyOf": [
                    { "required": ["structure"] },
                    { "required": ["unit_type"] }
                ],
                "properties": {
                    "match_id": { "type": "string" },
                    "team": { "type": "integer", "minimum": 0, "maximum": 9, "default": 0 },
                    "perspective_team": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Alias for team." },
                    "player": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Optional viewer player slot for isolated per-player fog scenarios." },
                    "perspective_player": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Alias for player." },
                    "structure": {
                        "oneOf": [
                            { "type": "string" },
                            { "type": "integer", "minimum": 0 }
                        ],
                        "description": "Structure code_name (e.g. 'extractor_t1', 'land_factory', 'naval_factory') or integer unit_type ID."
                    },
                    "unit_type": {
                        "oneOf": [
                            { "type": "string" },
                            { "type": "integer", "minimum": 0 }
                        ],
                        "description": "Alias for structure."
                    },
                    "builder": {
                        "type": "object",
                        "required": ["index"],
                        "properties": {
                            "index": { "type": "integer", "minimum": 0 },
                            "generation": { "type": "integer", "minimum": 0, "default": 1 }
                        }
                    },
                    "tile_x": { "type": "integer", "minimum": 0, "description": "Optional exact candidate tile X to diagnose." },
                    "tile_y": { "type": "integer", "minimum": 0, "description": "Optional exact candidate tile Y to diagnose." },
                    "near_tile_x": { "type": "integer", "minimum": 0 },
                    "near_tile_y": { "type": "integer", "minimum": 0 },
                    "near_x": { "type": "number" },
                    "near_y": { "type": "number" },
                    "max_suggestions": { "type": "integer", "minimum": 1, "maximum": 32, "default": 8 },
                    "respect_fog": { "type": "boolean", "default": false }
                }
            }),
        ),
        tool_spec(
            "issue_commands",
            "Inject deterministic StampedCommand, ReplayCommand, or any of 62 documented RTS, Modular Spider & Sandbox shorthand commands (including attack_attachment, blink_from_slot, refine_route, cancel_work_action, reclaim_target, pickup_passenger, unload_transport_now, cancel_unload_transport, set_share_opt_out, modular_slot_action, sandbox_brush, and sandbox_cycle_alliance) into a live match, returning per-command validation diagnostics. Future orders are provisional and rechecked at dispatch. Rejections appear in step_ticks events.commands_rejected. Group abilities require funds for every eligible caster.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["match_id", "commands"],
                "properties": {
                    "match_id": { "type": "string" },
                    "respect_fog": { "type": "boolean", "default": false, "description": "When true, pre-execution validation strictly respects each issuing team's Fog-of-War so fogged enemy UnitIds and structures cannot be probed." },
                    "commands": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": MAX_COMMANDS_PER_BATCH,
                        "items": issue_commands_item_schema()
                    }
                }
            }),
        ),
        tool_spec(
            "step_ticks",
            "Advance an active headless SimWorld match by 1..=36000 ticks (driving enabled AiCommander AI opponents deterministically), returning fog-safe structured TickEvents deltas (units_spawned, units_destroyed, production_completed, structures_completed, upgrades_completed, commands_rejected, nukes_launched, nuke_detonations, under_attack_positions, idle_builders, idle_factories, notifications, pings, winner_team, is_draw, is_defeat, match_over) and SimChecksums (null under respect_fog: true). Passing perspective_team/team or perspective_player/player always scopes idle_builders and idle_factories, while combat/spawn/damage deltas are filtered to fog-visible events only when respect_fog is true.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["match_id"],
                "properties": {
                    "match_id": { "type": "string" },
                    "ticks": { "type": "integer", "minimum": 1, "maximum": MAX_MCP_STEP_TICKS, "default": 1 },
                    "stop_on_winner": { "type": "boolean", "default": true },
                    "perspective_team": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Optional team perspective; always scopes idle_builders/idle_factories and serves as the fog viewer when respect_fog is true." },
                    "team": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Alias for perspective_team." },
                    "perspective_player": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Optional player perspective (required under respect_fog: true when multiple players share a team on an isolated-fog scenario)." },
                    "player": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Alias for perspective_player." },
                    "respect_fog": { "type": "boolean", "description": "Defaults to true when perspective_team/team or perspective_player/player is specified; filters event deltas strictly to avoid leaking hidden enemy state." }
                }
            }),
        ),
        tool_spec(
            "inspect_state",
            "Inspect actionable live unit state (orders, queues, rally points, kills, armour, energy/energy_max, modular_slots, cargo, nukes, stealth, ready abilities), fog_mode, starting_units, revealed_map, unidentified radar_blips, remembered_structures (fog memory), squads, economy, fog visibility %, winner_team, is_draw, is_defeat, match_over, threat stats, ModProfilerStats, and BLAKE3 checksums (with optional fair team or isolated-player fog filtering).",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["match_id"],
                "properties": {
                    "match_id": { "type": "string" },
                    "team": { "type": "integer", "minimum": 0, "maximum": 9 },
                    "perspective_team": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Alias for team." },
                    "player": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Optional viewer player slot (required under respect_fog: true when multiple players share a team on an isolated-fog scenario)." },
                    "perspective_player": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Alias for player." },
                    "respect_fog": { "type": "boolean", "default": false },
                    "include_units": { "type": "boolean", "default": true }
                }
            }),
        ),
        tool_spec(
            "save_match",
            "Save a live headless match to a deterministic .rws MatchSave checkpoint file on disk.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["match_id", "path"],
                "properties": {
                    "match_id": { "type": "string" },
                    "path": { "type": "string", "description": "Destination .rws file path." },
                    "save_name": { "type": "string", "description": "Optional human-readable save label." }
                }
            }),
        ),
        tool_spec(
            "load_match",
            "Resume a v1 .rws save after strict checkpoint verification.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["path"],
                "properties": {
                    "path": { "type": "string", "description": "Source .rws MatchSave file path." },
                    "export_replay_path": { "type": "string", "description": "Optional .rwr file path automatically written on resume and kept up to date after step_ticks." },
                    "maps_dir": { "type": "string" },
                    "mods_dir": { "type": "string" },
                    "enable_ai_opponents": { "type": "boolean", "default": false },
                    "pending_respect_fog": { "type": "boolean", "description": "Optional override for the respect_fog admission policy applied to restored future pending_commands (defaults to per-command flags embedded in the .rws file)." },
                    "ai_difficulty": { "type": "string", "enum": difficulty_enum },
                    "ai_difficulties": {
                        "oneOf": [
                            { "type": "array", "items": { "anyOf": [{ "type": "string", "enum": difficulty_enum }, { "type": "null" }] } },
                            { "type": "object", "additionalProperties": { "type": "string", "enum": difficulty_enum } }
                        ]
                    }
                }
            }),
        ),
        tool_spec(
            "render_frame",
            "Render a fog-respecting top-down PNG battlefield screenshot via rw-render's pure-Rust CPU SoftwareRenderer, returning MCP image content and/or saving to output_path for vision LLMs.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["match_id"],
                "properties": {
                    "match_id": { "type": "string" },
                    "team": { "type": "integer", "minimum": 0, "maximum": 9 },
                    "perspective_team": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Alias for team." },
                    "player": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Optional viewer player slot (required under respect_fog: true when multiple players share a team on an isolated-fog scenario)." },
                    "perspective_player": { "type": "integer", "minimum": 0, "maximum": 9, "description": "Alias for player." },
                    "respect_fog": { "type": "boolean", "default": false },
                    "width": { "type": "integer", "minimum": 64, "maximum": 1920, "default": 512 },
                    "height": { "type": "integer", "minimum": 64, "maximum": 1080, "default": 512 },
                    "center_x": { "type": "number" },
                    "center_y": { "type": "number" },
                    "zoom": { "type": "number", "exclusiveMinimum": 0 },
                    "output_path": { "type": "string", "description": "Optional PNG destination path on disk." },
                    "include_image_content": { "type": "boolean", "default": true }
                }
            }),
        ),
        tool_spec(
            "verify_replay",
            "Verify a .rwr replay file on disk (via path) or an active match's recording (via match_id, strictly reusing the match's original LoadedModPack without re-reading disk mods), returning replay header metadata and exact DesyncReport on mismatch.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "oneOf": [
                    { "required": ["path"], "not": { "required": ["match_id"] } },
                    { "required": ["match_id"], "not": { "required": ["path"] } }
                ],
                "properties": {
                    "path": { "type": "string" },
                    "match_id": { "type": "string" },
                    "maps_dir": { "type": "string" },
                    "mods_dir": { "type": "string" }
                }
            }),
        ),
        tool_spec(
            "validate_assets",
            "Validate TOML/Luau mod packages (ModLoader + per-mod diagnostics + LuauRuntime sandbox kill-switches + BLAKE3 hashes) and/or all .tmx maps (symmetry, bounds, spawns, extractor fairness, multi-domain PathingEngine reachability). At least one of check_mods or check_maps must be true.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "check_mods": { "type": "boolean", "default": true },
                    "check_maps": { "type": "boolean", "default": true },
                    "mods_dir": { "type": "string" },
                    "maps_dir": { "type": "string" }
                }
            }),
        ),
    ]
}

#[cfg(test)]
mod schema_tests {
    use super::*;

    #[test]
    fn p4ah009_all_14_mcp_tool_schemas_forbid_additional_properties_and_match_allowed_keys() {
        let defs = tool_definitions();
        assert_eq!(defs.len(), MCP_TOOL_NAMES.len());

        let expected: BTreeMap<&str, &[&str]> = BTreeMap::from([
            ("inspect_catalog", INSPECT_CATALOG_ALLOWED_KEYS),
            ("create_match", CREATE_MATCH_ALLOWED_KEYS),
            ("list_matches", LIST_MATCHES_ALLOWED_KEYS),
            ("close_match", CLOSE_MATCH_ALLOWED_KEYS),
            ("inspect_map", INSPECT_MAP_ALLOWED_KEYS),
            ("suggest_build_tile", SUGGEST_BUILD_TILE_ALLOWED_KEYS),
            ("issue_commands", ISSUE_COMMANDS_ALLOWED_KEYS),
            ("step_ticks", STEP_TICKS_ALLOWED_KEYS),
            ("inspect_state", INSPECT_STATE_ALLOWED_KEYS),
            ("save_match", SAVE_MATCH_ALLOWED_KEYS),
            ("load_match", LOAD_MATCH_ALLOWED_KEYS),
            ("render_frame", RENDER_FRAME_ALLOWED_KEYS),
            ("verify_replay", VERIFY_REPLAY_ALLOWED_KEYS),
            ("validate_assets", VALIDATE_ASSETS_ALLOWED_KEYS),
        ]);

        for def in &defs {
            let name = def["name"].as_str().expect("tool name");
            let schema = &def["inputSchema"];
            assert_eq!(
                schema["additionalProperties"],
                Value::Bool(false),
                "P4AH-009: tool '{name}' inputSchema must set additionalProperties: false"
            );
            let props = schema["properties"]
                .as_object()
                .expect("tool inputSchema.properties must be an object");
            let schema_keys: BTreeSet<&str> = props.keys().map(String::as_str).collect();
            let handler_keys: BTreeSet<&str> = expected
                .get(name)
                .copied()
                .expect("tool must have allowed key table")
                .iter()
                .copied()
                .collect();
            assert_eq!(
                schema_keys, handler_keys,
                "P4AH-009: tool '{name}' schema properties and handler allowed keys must match 1:1"
            );
        }
    }
}
