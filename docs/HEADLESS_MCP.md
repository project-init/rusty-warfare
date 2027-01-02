# Headless MCP Server & CLI (`rw-headless`)

`rw-headless` is a pure-Rust JSON-RPC 2.0 Model Context Protocol server over newline-delimited stdio (`protocolVersion = "2024-11-05"`), bundled with a deterministic multi-biome soak runner and a mod authoring CLI (`mod-init` / `mod-check`). Tracing logs go strictly to `stderr` so `stdout` stays clean JSON-RPC traffic.

The engine catalog uses `REGISTRY_SCHEMA_VERSION = 1` (70 playable maps across 4 categories — 48 skirmish, 5 Survival, 7 Challenge, and 10 Campaign — plus 121 core units, 104 weapons, 32 abilities, and 8 game modes).

## CLI Usage

```bash
# Start the 14-tool, 4-resource stdio MCP server
mise run mcp

# Scaffold and validate a community mod
cargo run -p rw-headless -- mod-init mods/my_mod --id my_mod
cargo run -p rw-headless -- mod-check mods/my_mod

# Run the deterministic multi-biome lockstep & replay soak (release, 6 matches × 3,600 ticks)
mise run soak
mise run soak -- --matches 4 --ticks 1800 --seed 42

# Run the 10 × 30-minute release soak (108,000 ticks × 10)
cargo run --release -p rw-headless -- --soak --full
```

Direct binary flags:

| Command | Purpose |
| :--- | :--- |
| `rw-headless` / `rw-headless mcp` / `rw-headless --mcp` | Start the stdio MCP server |
| `rw-headless --soak [--full] [--ticks N] [--seed S] [--matches M] [--maps-dir DIR] [--mods-dir DIR]` | Run dual-world lockstep and `.rwr` replay soak |
| `rw-headless mod-init <dir> [--id <mod_id>]` | Create a starter mod (`mod.toml`, sample TOML, `init.luau`, `rusty_warfare.d.luau`) |
| `rw-headless mod-check <dir> [--core-mods-dir DIR]` | Validate TOML, Luau sandbox, and bundled `.tmx` maps (`--mods-dir` alias) |
| `rw-headless --help` / `--version` | Print usage or version |

## MCP Client Configuration

### JSON MCP Client Configuration (`.mcp.json`)

```json
{
  "mcpServers": {
    "rusty-warfare": {
      "command": "mise",
      "args": ["run", "mcp"],
      "cwd": "/path/to/rusty-warfare"
    }
  }
}
```

### TOML MCP Client Configuration (`config.toml`)

```toml
[mcp_servers.rusty-warfare]
command = "mise"
args = ["run", "mcp"]
cwd = "/path/to/rusty-warfare"
```

## Protocol, Resources & Limits

Supported JSON-RPC methods: `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`, `resources/list`, and `resources/read`. Invalid parameters return `-32602`.

| Resource URI | MIME type | Contents |
| :--- | :--- | :--- |
| `rw://catalog` | `application/json` | Live baked catalog (70 maps, 121 units, 104 weapons, 32 abilities, 8 modes) |
| `rw://controls` | `text/markdown` | Controls & HUD reference (`docs/CONTROLS.md`) |
| `rw://modding-api` | `text/markdown` | Modding SDK guide (`docs/MODDING.md`) |
| `rw://typedefs.d.luau` | `text/plain` | Generated strict `luau-lsp` definitions |

Operational bounds:

- Up to `16` concurrent matches (`MAX_ACTIVE_MATCHES = 16`, LRU eviction).
- Maximum `4 MiB` per incoming JSON-RPC line; `1..=36_000` ticks per `step_ticks` call; up to `256` units per sandbox spawn/clone command.
- All file and directory arguments are confined to the workspace/assets root, OS user data directory, or system temp directory (`..` traversal and escaping symlinks are rejected).

## Tools (14)

### 1. `inspect_catalog`

Returns counts (`map_count: 70` — 48 skirmish, 5 survival, 7 challenge, 10 campaign; `unit_count: 121`, `weapon_count: 104`, `ability_count: 32`, `game_mode_count: 8`) and full baked profiles, filterable via `include_maps`, `include_units`, `include_weapons`, `include_abilities`, `include_game_modes`, an optional `category` enum (`"skirmish" | "survival" | "challenge" | "campaign"`, alias `map_category`), and optional case-insensitive substring filters `map_filter` and `unit_filter` for compact lookups.

### 2. `create_match`

Creates a deterministic 60 Hz match on any of the **70 official `.tmx` maps** — Skirmish (default `dual_ridge`), Survival (`survival_surrounded`, etc.), Challenge (`challenge_beachhead_landing`, etc.), or Campaign (`campaign_m01_dividing_river`, etc.) — as well as a mod map (`mod:map`), explicit `map_path`, or a `64×64` flat test fixture (`test_flat_map: true`).

```json
{
  "seed": 42,
  "map_id": "volcanic_caldera",
  "team_count": 4,
  "alliances": "2v2",
  "game_mode": "standard_skirmish",
  "win_condition": "AllFactoriesAndBuilders",
  "unit_cap_per_team": 1000,
  "starting_credits": 4000,
  "starting_units": "default",
  "fog_mode": "los",
  "revealed_map": false,
  "elevation_tactics": false,
  "enable_ai_opponents": true,
  "ai_difficulty": "Medium",
  "ai_difficulties": { "1": "Hard", "2": "VeryHard", "3": "Impossible" },
  "human_teams": [0],
  "export_replay_path": "replays/match_42.rwr"
}
```

Key options: `team_count` (`2–10`, or `1–10` in `sandbox`/`survival`), `alliances`/`team_groups` (flat IDs, nested arrays, or `"2v2"`/`"3v3"`/`"2v1"`/`"ffa"`), `spectators`, `random_starts`, `starting_units` & `player_starting_units` (see [Starting Units](PARITY.md#starting-units)), `allow_no_hq_start`, `nukes_enabled`, `income_multiplier_pct`, `survival_classic_waves`, and `survival_difficulty`.

### 3. `list_matches` & 4. `close_match`

`list_matches` returns all currently active matches in server memory (most recently accessed first) with `match_id`, `map_id`, `game_mode`, `seed`, `tick`, `team_count`, `winner_team`, `is_draw`, and capacity against `MAX_ACTIVE_MATCHES`. `close_match` removes an active match by `match_id` to free memory and avoid LRU eviction of other sessions.

### 5. `inspect_map`

Returns map dimensions, spawns, resource nodes (with extractor occupancy), `scenario` metadata when present (`map_type`, `win_condition`, `lose_condition`, `intro_text`, `fog_mode`, `attack_point_count`, `trigger_count`, `objective_count`, `reveal_tile_count`), and compact ASCII terrain rows. Pass `respect_fog: true` and `team` to mask unexplored tiles (`'?'`), hide unexplored resources/spawns, and redact enemy occupancy.

### 6. `suggest_build_tile`

Validates a candidate tile (`tile_x`, `tile_y`) and suggests nearest valid build tiles for a `structure`, checking terrain, footprint/blueprint clearance, resource snapping, nukes rules, and fog (`respect_fog: true`).

### 7. `issue_commands`

Queues commands and returns per-command `accepted` and `rejected` diagnostics (e.g. `insufficient_credits`, `invalid_terrain`, `unexplored_territory`, `footprint_blocked`, `unit_cap_reached`, `nukes_disabled`, `spectator_forbidden`). Pass `respect_fog: true` to enforce fog visibility on target handles and disable sandbox cheats.

`tools/list` publishes explicit `oneOf` schemas for all **62 shorthands** (plus canonical `StampedCommand` / `ReplayCommand` envelopes), each mapping 1:1 into `.rwr` replays:

The `target_sockets` field of each inspected unit gives the `slot` and `generation` of occupied sockets. With a fog perspective, it lists only visible hostile sockets. Both shorthand and raw commands support `attack_attachment` / `AttackAttachment` (`units`, `target`, zero-based `slot`, installation `generation`, `queued`), `blink_from_slot` / `BlinkFromSlot` (`spider`, `slot`, `destination`), `sandbox_brush` / `SandboxBrush` (`pos` with strict `2.5`-tile radius and `tool` of `Clone`, `Kill`, `Delete` or `FinishQueue`), and `sandbox_cycle_alliance` / `SandboxCycleAlliance` (`player`).

- **Movement & combat (12):** `move`, `attack_move`, `move_squad`, `refine_route`, `attack_target`, `attack_attachment`, `patrol`, `guard`, `guard_queued`, `stop`, `set_formation`, `set_stance` (`aggressive`, `defensive`/`guard_area`, `hold_position`/`only_in_range`, `return_fire`, `hold_fire`, `scout`).
- **Economy, structures & production (15):** `build_structure`, `queue_unit`, `cancel_queue`, `cancel_work_action`, `set_rally`, `set_rally_mode`, `set_rally_target`, `upgrade_structure`, `revert_structure`, `sell_structure`, `cancel_upgrade`, `cancel_construction`, `repair`, `reclaim`, `reclaim_target`.
- **Transports, abilities, ordnance, Modular Spider & comms (17):** `load_transport`, `load_transport_queued`, `pickup_passenger`, `unload_transport`, `unload_transport_queued`, `unload_transport_now`, `cancel_unload_transport`, `use_ability`, `blink_from_slot`, `queue_nuke`, `launch_nuke`, `queue_anti_nuke`, `set_submerged`, `team_ping` (11 `PingKind` variants), `surrender`, `set_share_opt_out`, `modular_slot_action` (`install:<module>`, `upgrade:<module>`, `reclaim`, `cancel*`, `build_interceptor`, `toggle_anti_nuke` across all 16 modules).
- **Sandbox (18):** `sandbox_spawn_unit`, `sandbox_grant_credits`, `sandbox_destroy_unit`, `sandbox_complete_construction`, `sandbox_set_team`, `sandbox_reveal_fog`, `sandbox_set_health`, `sandbox_stockpile_ordnance`, `sandbox_kill_at`, `sandbox_delete_at`, `sandbox_clone_at`, `sandbox_finish_queue_at`, `sandbox_brush`, `sandbox_cycle_alliance`, `sandbox_drop_nuke`, `sandbox_set_invincible`, `sandbox_set_freeze_ai`, `sandbox_set_unit_team_at`.

### 8. `step_ticks`

Advances `1..=36_000` ticks (stopping early on winner/draw unless `stop_on_winner: false`) and returns per-team counts, credits, outcome (`winner`, `winner_team`, `is_draw`), `SimChecksums`, and fog-safe event deltas (`units_spawned`, `units_destroyed`, `structures_completed`, `nukes_launched`, `nuke_detonations`, `under_attack_positions`, `idle_builders`, `idle_factories`, `notifications`, `pings`).

### 9. `inspect_state`

Returns live units (orders, queues, kills, armour, energy, Modular Spider slots), `radar_blips`, `remembered_structures`, squads, economy, fog visibility, outcome, threat stats, mod profiler timings, and `checksums`. With `respect_fog: true` and `team`, enemy economy and private unit internals are redacted.

### 10. `save_match` & 11. `load_match`

`save_match` writes an atomic v1 BLAKE3-footered `.rws` checkpoint (`path`, optional `save_name`) with embedded per-command fog policy. `load_match` restores a v1 `.rws` checkpoint bit-identically after strict exact-version verification under a new `match_id`, with optional `enable_ai_opponents`, `ai_difficulty`, `ai_difficulties`, and `pending_respect_fog` overrides.

### 12. `render_frame`

Renders a top-down fog-respecting PNG frame on CPU via `rw-render`'s `SoftwareRenderer`, returning a native MCP image block (`include_image_content: true`) and/or writing to `output_path`.

### 13. `verify_replay`

Replays and verifies a `.rwr` file from disk (`path`) or an active match (`match_id`), returning header metadata (`seed`, `game_mode`, `team_count`, `frame_count`, `map_id`) and a `DesyncReport` on any checkpoint mismatch.

### 14. `validate_assets`

Runs full `ModLoader` + Luau sandbox validation and/or 70-map geometry, symmetry, spawn, scenario, and pathing validation (optional `mods_dir` and `maps_dir`).
