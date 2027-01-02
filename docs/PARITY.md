# Gameplay Specification & Parity

Rusty Warfare is a deterministic desktop RTS designed around classic tech trees, timings, footprints, maps, AI scaling, and PC hotkeys — wrapped in a procedural cyberpunk look, serverless multiplayer, and a modern TOML + Luau modding stack.

## Core Gameplay & Mechanics

### Simulation, Economy & Victory Rules

- **Deterministic 60 Hz simulation (`rw-sim`):** Q16.16 fixed-point coordinates, seeded `ChaCha8` RNG, ordered collections, and BLAKE3 subsystem checksums keep multiplayer lockstep, `.rwr` replays, and `.rws` saves bit-identical.
- **Income & upgrades:** Command Centers pay out every 10 ticks; Extractors, Fabricators, and Modular Spider fabricators pay out every 40 ticks. Allies keep independent budgets, income multipliers, and unit caps (minimum 1, counting active queues and embarked passengers). Shared control can be toggled mid-match with `-share off` / `-share on`.
- **Victory rules & `$0` starts:** supports `AllFactoriesAndBuilders`, `CommandCenterOnly` (including no-HQ starts until the first Command Center completes), `Annihilation`, and `CustomScript` modes.

### Roster & Game Modes

The base pack (`mods/core`) ships **121 units and buildings**, **104 weapons**, **32 abilities**, and **8 game modes**:

- Complete 91-unit Command Center tech tree across land, hover, amphibious, naval/submarine, and air domains, plus the 6-slot Modular Spider (16 module archetypes, visible socket modules, attachment targeting, slot-bound Blink, and 50% slot reclaim).
- All 108 Sandbox editor entries in stock order — including 18 classic bugs (Spore/Fly self-growing buildings, Bee timed `Explode` queue action), neutral Credit Crates (`800` credits) and Crystal Deposits (`5,000` credits), strict `2.5`-tile brush tools (`Clone`, `Kill`, `Delete`, `FinishQueue`), and live player Alliance cycling.
- **8 built-in modes:** Standard Skirmish, HQ Assassination, Sudden Death, Income Wars, No-Nukes Tactical, Experimental Wars (`$20,000` start, unlocks Modular Spider and Support Hovertank), Sandbox, and Survival (solo or Co-op MP escalating waves with modern weighted rosters, Classic Waves, and typed `.tmx` scenario triggers).

### Starting Units

Skirmish, multiplayer, and MCP share the same eight starting presets (plus per-slot overrides):

| Menu label | MCP preset | Stock ID |
| :--- | :--- | ---: |
| Normal (1 builder) | `default` | 1 |
| Small Army | `small_army` | 2 |
| 3 Engineers | `three_engineers` | 3 |
| 3 Engineers (No Command Center) | `three_engineers_no_cc` | 4 |
| Flying Fortress | `flying_fortress` | 100 |
| Support Hovertank | `support_hovertank` | 101 |
| Experimental Spider | `experimental_spider` | 102 |
| Modular Spider | `modular_spider` | 103 |

MCP also supports legacy ID `5` (Experimental Spider) and ID `9` (`custom_none`, removing the initial builder and Command Center).

### Maps, Terrain & Movement

- **70 playable maps across 4 categories & 6 biomes:** `48` skirmish maps (2-player `100×100` duels to 10-player `350×350` layouts, plus wide `270×80` and `270×110` arenas), `5` Survival arenas, `7` Challenge scenarios, and `10` Campaign missions across `NeonRidge`, `DarkArchipelago`, `SlagCaldera`, `ToxicHighlands`, `AshDesert`, and `AcidWetlands`, covering diverse resource layouts, cliffs, lava divides, and map-specific starting armies.
- **Standard `.tmx` loading, live trees, materials & scenario triggers:** supports both native CSV `.tmx` maps and standard Tiled `.tmx` maps (`base64`+`gzip`/`zlib`/raw layers, inline/external `.tsx` tilesets, GID flip masking), live destructible simulation trees synced to both GPU and software renderers, per-cell visual material identity without altering pathing masks, and a deterministic typed scenario/campaign trigger engine (objectives, briefings, initial reveals, waves, unit detection/spawning, credits, and win/lose rules).
- **Grid & domain rules:** exact building footprints, factory exit clearances, extractor snapping, Hover crossing cliffs up to elevation 3, OverCliff climbing up to elevation 4, air-only elevation 5 rocks and lava, naval units passing under bridges, and mass-based vehicle separation and tree clearing.
- **Fog of war:** `None`, `Regular`, and `Los` modes with explored shroud, last-seen structure ghosts, and decoupled submergence/stealth. Stock parity keeps `reveal_on_fire = false` (105-tick reveal-on-fire is opt-in) and hides unseen unit internals cleanly in replays and headless queries.

### Combat & Strategic Ordnance

- Turret traverse arcs, turn rates, warmup ramps, recoil, linked reloads, ballistic/lofted shells, homing missiles, beams, instant-hit weapons, lead targeting, and standard splash falloff.
- Zero-delay shield regeneration, weapon-specific shield deflection multipliers, flat armor reduction, Repair Bays, Fabricator death explosions, and experimental death nukes.
- **Laser Defense:** T1 (`8.0` tiles, 10 shots, `41.67 s` full recharge) and T2 (`10.5` tiles, 21 shots, `27.78 s` full recharge) with depletion lockout and multi-hit heavy projectile interception.
- **Nukes & Anti-Nuke:** silos (`$11,000`, `13.0` tile min range, `5,400` damage over `12.5` tiles) and Anti-Nuke interceptors (`$4,000`, strict `110`-tile missile and `50`-tile target envelope).

### Six-Tier Offline AI

All six tiers use distinct income multipliers and fog-limited perception with identical unit stats:

| Tier | Income | Economy (ticks) | Tactics (ticks) | Strategy (ticks) | Base assault sizes |
| :--- | :---: | ---: | ---: | ---: | :--- |
| Very Easy | 40% | 360 | 180 | 720 | 2 → 3 |
| Easy | 70% | 240 | 120 | 480 | 3 → 4 |
| Medium | 100% | 150 | 72 | 300 | 3 → 5 → 7 |
| Hard | 140% | 90 | 45 | 210 | 4 → 6 → 8 |
| Very Hard | 180% | 60 | 30 | 150 | 5 → 7 → 10 |
| Impossible | 370% | 45 | 24 | 120 | 3 → 5 → 14 → 18 |

An optional **Stock AI tactics** toggle in Skirmish Setup shares Medium's decision rules across Very Easy through Hard (differing only by income), while Very Hard and Impossible keep faster cadence, experimental factory access, and larger late-game waves.

### Controls, Replays & Saves

Default PC controls use classic RTS hotkeys (`Z..L` command card, arrow panning, Strategic Zoom, double right-click Attack-Move, configurable control-group bindings, live rebound shortcut hints, batch factory queues, Sandbox editor). The Single Player hub groups **Campaign**, **Skirmish**, **Challenge**, **Survival**, **Custom**, **Sandbox**, and **Saves** with pre-launch and in-game scenario briefings/objectives, Named Save and in-match Load, and Title **Continue** with live-session exit guards. See [`CONTROLS.md`](CONTROLS.md). Matches record deterministically to `.rwr` replays and save/restore bit-identically via `.rws` checkpoints, including **Edit Sandbox Copy**.

## Intentional Additions & Differences

- **Procedural cyberpunk art & 48 kHz audio:** original dark-gunmetal and neon-accent procedural sprite atlases, directional shadows, charred unit wrecks, visible Modular Spider socket modules, live destructible trees, tiered HUD portraits, and a 32-voice stereo mixer with four adaptive synth tracks.
- **Serverless P2P multiplayer:** 2–10 player encrypted host-star QUIC lockstep with LAN UDP discovery (`37778`), copy-paste `rw1:` room tickets, public Nostr relay + STUN signaling, Co-op MP Survival, host-controlled pause, teammate surrender voting, coordinated post-match Rematch, frozen post-game result summaries, and epoch-fenced mid-match reconnect.
- **Optional elevation tactics & Watch Tower radar:** off by default for stock parity (configured via custom/headless `MatchConfig::elevation_tactics`); enabling `elevation_tactics` adds cliff line-of-sight occlusion, `+1.5` tile high-ground sight, `1.08×` downhill ground range, and Watch Tower radar/stealth detection:

| Building | Sight | Radar (with `elevation_tactics`) | Stealth detection |
| :--- | :---: | :---: | :---: |
| Watch Tower T1 | 34 tiles | 42 tiles | 22 tiles |
| Watch Tower T2 | 44 tiles | 54 tiles | 30 tiles |

- **TOML + Luau modding SDK:** declarative TOML (`REGISTRY_SCHEMA_VERSION = 1`), sandboxed Luau runtime hooks, custom PNG/WAV/TMX assets, and live Sandbox hot-reload. See [`MODDING.md`](MODDING.md).
- **Headless MCP server:** pure-Rust stdio JSON-RPC 2.0 server (`rw-headless`) with 14 tools, 4 resources, 62 command shorthands, CPU PNG rendering, and deterministic soak testing. See [`HEADLESS_MCP.md`](HEADLESS_MCP.md).
- **Targeted quality-of-life fixes:** consistent blueprint overlap rejection, physical momentum braking on `Stop`, consistent fog redaction across telemetry/replays/renders, reachable-landmass AI scouting, and anti-exploit low-HP sell cooldowns (100 ticks below 50% HP after hostile damage).

## Out of Scope

- **Zero proprietary assets:** every map, sprite, sound, and data file is built from scratch for this project.
- **Desktop only:** targets Linux, macOS, and Windows with keyboard and mouse — no mobile/touch UI.
- **No central lobby server:** no accounts, hosted servers, or matchmaking queues.
- **No `.ini` mod support:** mods use the TOML + Luau SDK (`REGISTRY_SCHEMA_VERSION = 1`).
