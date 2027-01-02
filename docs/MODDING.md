# Modding Guide

Rusty Warfare is mod-first: the base game in [`mods/core/`](../mods/core/) loads through the exact same declarative TOML (`REGISTRY_SCHEMA_VERSION = 1`) and sandboxed Luau (`@rw/api`) pipeline used by community mods. Everything — units, multi-turrets, weapons, abilities, game modes, sprites, sound effects, and `.tmx` maps (both native CSV and standard Tiled `base64`+`gzip`/`zlib` & `.tsx` maps with scenario triggers) — can be added without modifying Rust.

> Unsupported `.ini` mod packages are not loaded; `mod-check` flags `.ini` / `mod-info.txt` folders with a clear diagnostic.

## Quick Start

Scaffold and validate a new mod with `rw-headless`:

```bash
cargo run -p rw-headless -- mod-init mods/my_mod --id my_mod
cargo run -p rw-headless -- mod-check mods/my_mod
```

`mod-init` creates a working starter mod with `mod.toml`, sample unit/weapon/ability TOML files, `scripts/init.luau`, and `rusty_warfare.d.luau` for `luau-lsp` autocomplete. Launch the game, enable your mod in **Mods**, and iterate live in **Sandbox** using **Hot-Reload Mods** (broken edits roll back cleanly instead of crashing).

For a full working example, see [`examples/mods/neon_vanguard/`](../examples/mods/neon_vanguard/) and run:

```bash
cargo run -p rw-headless -- mod-check examples/mods/neon_vanguard
```

## Mod Layout & `mod.toml`

```text
mods/my_mod/
├── mod.toml                  # Required manifest
├── rusty_warfare.d.luau      # Optional strict Luau LSP type definitions
├── assets/                   # Optional custom PNG sprites & WAV SFX
│   ├── rail_striker.png
│   ├── rail_turret.png
│   └── rail_fire.wav
├── maps/                     # Optional bundled .tmx maps ("my_mod:<stem>")
│   └── arena.tmx
├── data/
│   ├── units/*.toml          # [[units]] and [[units.turrets]]
│   ├── weapons/*.toml        # [[weapons]]
│   ├── abilities/*.toml      # [[abilities]]
│   ├── game_modes/*.toml     # [[game_modes]]
│   └── patches.luau          # Optional Stage-1 load-time patcher
└── scripts/
    └── init.luau             # Optional Stage-2 runtime hooks (entry_luau)
```

Example `mod.toml`:

```toml
id = "neon_vanguard"
name = "Neon Vanguard"
version = "0.1.0"
description = "Cliff-running amphibious mechs, custom sprites and SFX, Luau abilities, and a custom map."
author = "Your Name"
entry_luau = "scripts/init.luau"
runtime_scripts = []
conflicts = []

[dependencies]
core = "^1.0.0"
```

All prototype `code_name` entries are automatically namespaced as `<mod_id>:<code_name>` (e.g. `core:tank`, `neon_vanguard:rail_striker`). References inside the same mod can use short names (`"vanguard_railgun"` resolves to `"neon_vanguard:vanguard_railgun"`).

## How Deterministic Loading Works

Mods load in two deterministic stages so multiplayer peers and `.rwr` replays always produce identical registries and state:

1. **Stage 1 — Load, Patch & Bake (`rw-modding::ModLoader`):**
   - Scans `mods/*/` for `mod.toml`, hashes every file with BLAKE3 (rejecting `..`, absolute paths, and symlinks), and pins `core` first so community mods never shift core prototype IDs.
   - Respects `ModLoadOptions` (enabled set, custom load order, dependency ordering, `conflicts`, and error isolation so a broken mod is skipped with diagnostics without breaking `core`).
   - Parses declarative TOML (`REGISTRY_SCHEMA_VERSION = 1`), runs optional `data/patches.luau` scripts in dependency order, and bakes an immutable `BakedRegistry` stamped with a BLAKE3 `content_hash`.
2. **Stage 2 — Sandboxed Runtime (`rw-modding::LuauRuntime`):**
   - Runs `entry_luau` and `runtime_scripts` in isolated per-mod environments with read-only protected globals.
   - Strips nondeterministic or unsafe globals (`os`, `io`, `debug`, `package`, `require`, `dofile`, `loadfile`, `load`, `loadstring`, `collectgarbage`, `pairs`, `next`, `math.random`, `math.randomseed`, `getfenv`, `setfenv`, `tick`, `clock`, `newproxy`, `table.foreach*`).
   - Enforces a `16 MiB` memory cap and a `50,000`-instruction per-hook kill-switch (not catchable by `pcall`/`xpcall`) with atomic mutation rollback.
   - Use `rw.rng_next_u32()`, `rw.rng_range(min, max)`, and `rw.sorted_pairs(tbl)` for determinism, and store persistent match state in `rw.state` so it enters lockstep checksums.

## Declarative TOML (`REGISTRY_SCHEMA_VERSION = 1`)

The base pack in [`mods/core/data/`](../mods/core/data/) defines all 121 units, 104 weapons, 32 abilities, and 8 game modes. Browse those files or [`mods/core/rusty_warfare.d.luau`](../mods/core/rusty_warfare.d.luau) for the full list of optional fields. Below are the most common blocks.

### Weapons (`data/weapons/*.toml`)

```toml
[[weapons]]
code_name = "vanguard_railgun"
kind = "ballistic"                 # ballistic | homing | beam | instant_hit | nuke | anti_nuke
damage = 145
splash_damage = 90
splash_radius = 1.75
area_damage_no_falloff = false
range = 12.0                       # Tiles by default; set range_in_pixels = true for 20 px/tile
min_range = 0.0
reload_seconds = 1.60              # Or reload_ticks; optional ramped_reload_ticks
projectile_speed = 32.0
salvo_count = 1
armour_ignore_amount = 0
shield_pierce_pct = 0              # 0..=100
building_damage_mult_pct = 100
shield_damage_mult_pct = 100
shield_defection_mult_pct = 100    # e.g. 10 = 0.1x lightning shield overflow
deflectable = true                 # Interceptable by Laser Defense
deflection_cost = 2
hits_submerged = false
friendly_fire = false
energy_per_shot = 1.0
can_target_domains = ["land", "hover", "amphibious", "naval"]
sfx = "assets/rail_fire.wav"

[weapons.visual]
style = "RailgunSlug"              # KineticTracer | RailgunSlug | PlasmaBolt | LaserBeam | IonArc | MissilePlume | ArtilleryShell | ThermonuclearWarhead | FlakBurst
neon_glow = "#00F0FF"
core_color = "#FFFFFF"
muzzle_flash = "#38BDF8"
impact_ring = "#FF2A6D"
trail_width = 0.32
emissive_intensity = 1.85
```

For lofted artillery shells, add `[weapons.flight]` with `muzzle_offset_tiles`, `vertical_speed_px`, `gravity_px`, and `life_ticks`.

### Units & Multi-Turrets (`data/units/*.toml`)

```toml
[[units]]
code_name = "rail_striker"
display_name = "Rail Striker"
role = "combat"                    # combat | builder | factory | extractor | fabricator | turret | command_center | nuke_silo | anti_nuke | radar | repair_bay | experimental
move_domain = "amphibious"         # land | naval | hover | amphibious | air
max_hp = 1600
max_shield = 400
armour = 0
armour_min_damage_to_keep = 1
cost_credits = 2400
build_time_seconds = 24.0
move_speed = 2.80
water_speed = 2.20
turn_rate_deg_per_sec = 140.0
radius = 0.90
sight_range = 18.0
tech_tier = 2
shield_regen_per_sec = 18.0
max_energy = 4.0
energy_regen = 1.0                 # Negative values allow timed lifetime decay
needs_full_recharge = true
over_cliff = true                  # Climbs elevations up to 4
weapons = ["vanguard_railgun"]
abilities = ["vanguard_overdrive"]

[[units.turrets]]
name = "twin_rail"
offset_x = 0.20
offset_y = 0.00
weapon = "vanguard_railgun"
arc_degrees = 120.0
idle_angle_deg = 0
turn_rate_deg_per_sec = 160.0
recoil_distance = 0.28
turret_sprite = "assets/rail_turret.png"

[units.visual]
silhouette = "WalkerMech"          # TrackedHull | HeavyTrackedHull | WheeledChassis | HoverSkirt | WalkerMech | GunshipRotor | StealthJet | NavalDestroyer | Submersible | HexBastion | SpireTower | OrbitalSilo | ExperimentalTitan
primary_gunmetal = "#121826"
secondary_plate = "#253147"
neon_accent = "#00F0FF"
trail_style = "PlasmaExhaust"
strategic_icon = "Tank"
sprite = "assets/rail_striker.png"
```

Useful optional blocks and fields on `[[units]]`:

- **Production & economy:** `is_structure`, `requires_resource_node`, `income_per_sec`, `can_build`, `can_produce`, `upgrade_to`, `revert_to`, `production_speed_mult`, `embark_on_produce`, `declared_price`.
- **Mobility & stealth:** `steering_model` (`"standard"`, `"tracked"`, `"heavy_tracked"`, `"boarding"`, `"sliding_aircraft"`), `contact_mass`, `target_height`, `vertical_flight`, `can_submerge`, `submerged_only`, `stealth`, `detects_stealth_range`, `radar_range`, `can_deploy`, `land_on_ground`, `transport_capacity`, `transport_slot_cost`.
- **Death blasts:** `death_explosion_damage`, `death_explosion_radius`, `death_explosion_friendly_fire`, `nuke_on_death`, `nuke_on_death_damage`, `nuke_on_death_radius`.
- **Special hardware:** `[units.laser_defense]` (`radius`, `max_energy_micros`, `energy_per_shot_micros`, `recharge_per_tick_micros`, `needs_full_recharge`), `[units.nuke_spec]` (`build_cost`, `build_ticks`, `max_stored`, `core_damage`, `splash_damage`, `splash_radius`, `min_range`), `[units.anti_nuke_spec]` (`build_cost`, `build_ticks`, `max_stored`, `intercept_radius`, `target_intercept_radius`, `interceptor_speed`), and `module_weapons` for modular slots.

> **Sprite sizing note:** Mobile hulls size from `radius`, and structures align to their occupied tiles. Adjust transparent padding in your PNG rather than relying on `visual.scale`.

### Abilities & Game Modes

- **`data/abilities/*.toml`:** define `code_name`, `cooldown_seconds` (or `cooldown_ticks`), `energy_cost`, `range`, and `effect` (`"script"` for Luau-owned actions, or native effects such as `"emp"` / `"shield"` which run before your `rw.on_ability` hook).
- **`data/game_modes/*.toml`:** define `code_name`, `display_name`, `description`, `starting_credits` (`0` allowed), `income_multiplier_pct`, `fog_mode` (`"none"`, `"regular"`, or `"los"`), `nukes_enabled`, `max_players`, `tech_level_cap`, `win_condition` (`all_factories_and_builders`, `hq_kill`, `annihilation`, `sudden_death`, `custom_script`, or `none`), `allow_no_hq_start`, and `[game_modes.extra_rules]`.

## Load-Time Patching (`data/patches.luau`)

Modify existing core or mod prototypes before baking via the mutable `data` table (`data.units`, `data.weapons`, `data.abilities`, `data.game_modes`):

```luau
--!strict
local striker = data.units["neon_vanguard:rail_striker"]
if striker ~= nil then
	striker.max_hp = 1650
	striker.armour = 5
end

local railgun = data.weapons["neon_vanguard:vanguard_railgun"]
if railgun ~= nil then
	railgun.reload_seconds = 1.40 -- Automatically supersedes any tick-authored reload_ticks
end
```

Patching any `*_seconds` field (or `turn_rate_deg_per_sec`) automatically clears its stale `*_ticks` sibling and vice versa. If a patch edits both in the same script, `*_ticks` wins deterministically.

## Runtime Luau API (`@rw/api`)

Register deterministic callbacks on the global `rw` table in `scripts/init.luau`:

| Hook | Signature | Trigger |
| :--- | :--- | :--- |
| `rw.on_match_start` | `(ctx, event)` | Initial tick (map size, team count) |
| `rw.on_spawn` | `(ctx, event)` | Any unit or structure spawns |
| `rw.on_build_complete` | `(ctx, event)` | Structure or unit finishes building |
| `rw.on_death` | `(ctx, event)` | Unit or structure is destroyed |
| `rw.on_damage` | `(ctx, event)` | Damage applied (includes `event.weapon`) |
| `rw.on_fire` | `(ctx, event)` | Weapon fires (includes `event.kind`, `event.target_unit`) |
| `rw.on_ability` | `(ctx, event)` | Active ability triggered (includes `event.effect`, cast params) |
| `rw.on_tick` | `(interval_ticks, (ctx, event))` | Periodic interval callback |
| `rw.on_capture` | `(ctx, event)` | Unit changes team ownership |
| `rw.on_mode_payout` | `(ctx, event)` | Game-mode periodic income payout tick |

### `ctx` (`WorldView`) Methods

- **Queries & resolution:** `ctx:tick()`, `ctx:is_alive(u)`, `ctx:resolve_unit_type(name)`, `ctx:resolve_weapon(name)`, `ctx:resolve_ability(name)`, `ctx:unit_code_name(u_or_id)`, `ctx:uses_hq_victory()`, `ctx:map_size()`, `ctx:terrain_at(x, y)`, `ctx:units_in_radius(x, y, radius, filter?)`, `ctx:teams_with_units()`, `ctx:active_players()`, `ctx:unit_hp(u)`, `ctx:unit_max_hp(u)`, `ctx:unit_shield(u)`, `ctx:unit_team(u)`, `ctx:unit_position(u)`, `ctx:unit_type(u)`, `ctx:unit_is_submerged(u)`, `ctx:team_credits(team)`.
- **Mutations:** `ctx:add_shield(u, amount)`, `ctx:set_shield(u, amount)`, `ctx:heal_unit(u, amount)`, `ctx:destroy_unit(u)`, `ctx:spawn_unit(type_or_name, team, x, y)`, `ctx:deal_damage(target, amount, source?, shield_pierce?)`, `ctx:give_credits(team, amount)`, `ctx:give_player_credits(player, amount)`, `ctx:emit_notification(message, team?, title?, severity?)`, `ctx:set_winner(team)`, `ctx:set_draw()`.

Always resolve prototype IDs with `ctx:resolve_*` instead of hardcoding integers.

## Custom Assets, Hot-Reload & LSP

- **PNG sprites & WAV SFX:** point `[units.visual].sprite`, `[[units.turrets]].turret_sprite`, or `[[weapons]].sfx` to relative paths inside your mod folder. Custom sprites composite straight into `rw-render`'s unit atlas and HUD thumbnails.
- **Bundled `.tmx` maps:** place `.tmx` files in `mods/<id>/maps/` to expose them as `<id>:<stem>` under Single Player **Custom** (plus Skirmish, Multiplayer, `rw-headless`, and `mod-check`). The loader supports native CSV maps alongside standard Tiled `.tmx` files (`base64`+`gzip`/`zlib`/raw layers, inline/external `.tsx` tilesets, GID flip masking), live destructible trees, per-cell terrain material overrides, and typed scenario/campaign triggers — the same pipeline powering all 70 built-in maps (48 skirmish, 5 Survival, 7 Challenge, and 10 Campaign).
- **`luau-lsp` autocomplete:** point your editor at [`mods/core/rusty_warfare.d.luau`](../mods/core/rusty_warfare.d.luau) (also exported by `mod-init`, the in-game Mod Manager, and MCP resource `rw://typedefs.d.luau`):

```json
{
  "luau-lsp.types.definitionFiles": ["mods/core/rusty_warfare.d.luau"],
  "luau-lsp.sourcemap.enabled": false
}
```

- **Sandbox hot-reload:** edit TOML or Luau files while running Sandbox and click **Hot-Reload Mods**. Press **`F3`** to inspect per-mod Luau execution timings in microseconds.
