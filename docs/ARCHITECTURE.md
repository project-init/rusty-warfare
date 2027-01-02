# Architecture

Rusty Warfare is a desktop-only, deterministic 60 Hz real-time strategy engine written in safe Rust (`#![forbid(unsafe_code)]` across all eight crates).

## Workspace Crates

| Crate | Package | Responsibility |
| :--- | :--- | :--- |
| `crates/types` | `rw-types` | Q16.16 fixed-point math, IDs, commands, `MatchConfig`, theme palettes, P2P DTOs, and `REGISTRY_SCHEMA_VERSION = 1` contracts |
| `crates/sim` | `rw-sim` | Deterministic 60 Hz simulation kernel: economy, combat, projectiles, pathing, fog of war, transports, Modular Spider, scenario triggers, destructible trees, and `.tmx` loading |
| `crates/modding` | `rw-modding` | Declarative TOML schema-v1 loader, BLAKE3 content hashing, sandboxed Luau runtime, hot-reload, and `.d.luau` generation |
| `crates/render` | `rw-render` | Instanced `wgpu` renderer + matching CPU `SoftwareRenderer`, procedural sprite atlases, shadows, wrecks, live trees, per-cell terrain materials, socket modules, range rings, and Strategic Zoom |
| `crates/ai` | `rw-ai` | Deterministic in-process AI commander (6 tiers, fog-limited perception) and threat-aware `SmartPathAdvisor` |
| `crates/net` | `rw-net` | Serverless P2P stack: LAN UDP discovery, Nostr relay signaling, STUN, encrypted QUIC lockstep, `.rwr` replays, `.rws` saves, and reconnect |
| `crates/headless` | `rw-headless` | Pure-Rust stdio MCP server (14 tools, 4 resources, 62 shorthands), CPU PNG renderer, mod CLI, and multi-biome soak runner |
| `crates/client` | `rw-client` | `winit` + `egui` desktop client, Single Player hub, Named Save/Load, Title `Continue`, rebindable PC controls, HUD, Sandbox editor, 48 kHz audio mixer, OS paths, screenshots, and crash logs |

### Safety & Determinism Guardrails

- `#![forbid(unsafe_code)]` on every crate, with workspace Clippy rules denying `warnings`, `pedantic`, `unwrap_used`, `expect_used`, `panic`, `todo`, and `unimplemented` in production code.
- `crates/sim/clippy.toml` forbids `HashMap`, `HashSet`, `SystemTime`, and `Instant` inside `rw-sim`. The kernel uses `BTreeMap`/`BTreeSet`, dense generational arenas, seeded `ChaCha8Rng`, and `rw_types::Tick`.
- Performance targets: under 250 MB RAM, under 150 MB VRAM, at most 20 instanced draw calls per frame, and `p99` simulation tick under 8 ms at 5,000 units.

## Simulation Kernel (`rw-types` + `rw-sim`)

- **Fixed clock & interpolation:** `SIM_TICK_HZ = 60`. Lockstep advances on discrete `Tick(u64)` boundaries while the desktop client interpolates visuals at 144 Hz+ using `sim_alpha`.
- **Fixed-point math:** `Fixed(i32)` Q16.16 coordinates with `i128` dot/cross/lerp intermediates, `u128::isqrt`, and `SIN_LUT`/`ATAN_LUT` trig tables (`AngleFx(u16)`).
- **Subsystems:** economy (40-tick extractor/fabricator cycle, 10-tick Command Center payouts), combat (turret arcs, warmup/recoil, splash falloff, zero-delay shield regen, flat armor), point-defense laser capacitors, nuclear/Anti-Nuke envelopes, 6-slot Modular Spider (attachment targeting, slot-bound Blink, visible socket modules), strict `2.5`-tile Sandbox brushes & player Alliance cycling, multi-domain pathing (land/hover/amphibious/naval/air/over-cliff), fog of war (`None` / `Regular` / `Los`), and `SimChecksums` (per-subsystem BLAKE3 digests for units, economy, projectiles, scenario triggers, RNG, and mod state).
- **Maps & scenarios:** ships **70 playable maps** across 4 categories (`48` skirmish, `5` Survival, `7` Challenge, `10` Campaign) and 6 biomes. The `.tmx` loader handles both native CSV maps and standard Tiled `.tmx` files (`base64`+`gzip`/`zlib`/raw layers, inline/external `.tsx` tilesets, GID flip masking), live destructible simulation trees, per-cell visual material overrides, and deterministic typed scenario/campaign triggers.
- **In-process AI (`rw-ai`):** runs deterministically on scheduled ticks reading only its team's fog-bounded perception (`TeamPerception` + `IntelMemory`).

## Renderer & Audio (`rw-render` + `rw-client`)

- **Dual backends:** an instanced `wgpu` pipeline for desktop play and a feature-matched CPU `SoftwareRenderer` for headless CI, desktop screenshots, and MCP `render_frame`. Both pipelines consume live destructible trees, per-cell terrain visual materials, and installed Modular Spider socket modules from `RenderSnapshot`.
- **Procedural atlas:** `2048×2048` RGBA8 unit and turret atlas with five tile-isolated mip levels, footprint-aligned buildings, directional shadows, unit-specific charred wrecks, and tiered HUD portraits. Custom mod PNG sprites composite into the same atlas on hot-reload.
- **48 kHz audio mixer:** pure-Rust 32-voice stereo mixer with soft-`tanh` master limiting, per-cue cooldowns, priority voice stealing, constant-power panning, distance attenuation, and four adaptive synth music tracks. Uses native `cpal` on Windows/macOS (and Linux with `--features native-audio`), a persistent `pw-cat`/`paplay`/`aplay` stream on default Linux builds, or a null sink when `RW_HEADLESS_AUDIO_SILENT=1`.

## Serverless P2P Multiplayer (`rw-net`)

Multiplayer supports 2–10 players with zero central servers or accounts:

| Mode | Discovery / Signaling | Transport |
| :--- | :--- | :--- |
| `NostrP2p` (default) | Public Nostr relays (`RW_NOSTR_RELAYS`, NIP-33 `kind 30720` lobby beacons & `kind 30721` NAT signals) | RFC 5389 STUN + UDP hole-punch (`RWPUNCH1`) → direct QUIC |
| `LanDiscovery` | UDP broadcast on port `37778` | Direct LAN QUIC |
| `DirectTicket` | Copy-paste `rw1:<base64url(postcard(RoomTicket))>` | Candidate sockets → direct QUIC |

- **Security & authentication (`NET_PROTOCOL_VERSION = 1`, ALPN `rusty-warfare/1`):** hosts generate an ephemeral self-signed TLS cert pinned by BLAKE3 DER digest in `RoomTicket` and Nostr beacons (`kind 30720` lobbies with `d = room_code` and `fog = none|regular|los`, `kind 30721` NAT signals with `d = <room_code>:<to_peer_hex>` and `p = to_peer_hex`), with typed `fog_mode` on both LAN `LobbyAnnouncement` (`LAN_BEACON_VERSION = 1`) and Nostr kind `30720` announcements. Joining and reconnecting peers present a BIP-340 Schnorr `PeerAuthProof` binding their `PeerId` and nonce to the pinned cert. Untrusted ticket relays are restricted to public `wss://` hosts with pre-resolved non-private IP checks to block SSRF.
- **Handshake & lockstep:** peers verify identical `map_hash`, `mod_bundle_hash`, and per-mod digests before launching (supporting skirmish, Co-op Survival, and custom maps). Control messages (`LobbyRulesSync` carrying typed `max_players` and `player_colors`, `StartMatch` with mandatory `MatchRulesSync`, `PeerRosterUpdate` with typed `ai_difficulty`, `ReadyState`, `RequestTeamChange`, `RequestColorChange`, `LobbyChat`, `InGameChat`, `KickPlayer`, `SetSpectator`, `ReturnToBattleroom`, `DesyncAlert`) share a reliable bi-stream while 60 Hz turns (`EpochTurn` / `EpochRelayedTurn`) run on a low-latency turn bi-stream (`DEFAULT_INPUT_DELAY_TICKS = 6`, periodic `SimChecksums` every 60 ticks), enabling coordinated post-match Rematch back through the Battleroom.
- **Mid-match reconnect:** a dropped peer sends `AuthenticatedReconnectRequest`; the host bumps `resync_epoch`, captures live state via `MatchSave::capture`, streams chunked BLAKE3-verified `StateResyncEpoch` / `StateResyncEpochChunk` payloads (up to 64 MiB), and fences stale pre-resync frames out of the turn buffer.
- **Replays & saves (`RWR1` / `RWS1`, format v1):** atomic BLAKE3-footered `postcard` files (capped at 64 MiB / 10 hours at 60 Hz) recording typed headers, world rules, and every command 1:1, including Modular Spider actions, sandbox actions, embedded fog policy, and map pings.

## Modding Pipeline (`rw-modding`)

All content — including `mods/core` (121 units, 104 weapons, 32 abilities, 8 game modes) — loads through `ModLoader` (`REGISTRY_SCHEMA_VERSION = 1`), optional load-time `data/patches.luau`, and a deterministic BLAKE3-signed `BakedRegistry`. Runtime scripts execute in a hardened vendored Luau VM (`16 MiB` RAM cap, `50,000`-instruction kill-switch, stripped nondeterministic globals). See [`MODDING.md`](MODDING.md).

## Paths, Packaging & CI

- **Asset discovery:** explicit CLI/MCP path → `RW_MODS_DIR` / `RW_MAPS_DIR` → current working directory → next to executable → Unix FHS (`../share/rusty-warfare`, `/usr/local/share/rusty-warfare`, `/usr/share/rusty-warfare`) → workspace parent.
- **User data (`settings.toml`, `saves/`, `replays/`, `screenshots/`, `logs/`, `crashes/`):** `RW_DATA_DIR`, or `~/.local/share/rusty-warfare` (Linux), `~/Library/Application Support/rusty-warfare` (macOS), `%APPDATA%\rusty-warfare` (Windows).
- **Packaging & releases:** `scripts/package-release.sh` (`mise run package`) produces standalone `.tar.gz` / `.zip` archives with `.sha256` checksums in `dist/`. `.github/workflows/ci.yml` verifies Linux, macOS, and Windows with optimized CI-profile workspace tests (`cargo test --profile ci --workspace --all-targets -- --skip bench_5000_`, including Linux `native-audio`), fast debug-assertions UI safety checks, and the 6-biome soak; `.github/workflows/release.yml` builds, self-tests, and uploads release archives on `v*` tags.

## Developer Tasks (`mise.toml`)

`mise.toml` pins Rust `1.99.1` and all workspace linters/formatters:

```bash
mise run play              # Launch desktop client (rw-client)
mise run mcp               # Run stdio MCP server (rw-headless)
mise run build             # Build optimized release binaries
mise run fmt / fmt-fix     # Check or auto-format Rust, TOML, Markdown, shell, Python
mise run lint              # Clippy, Rustdoc, Markdown, TOML, shell, Python, GitHub Actions
mise run test              # Run all workspace tests (--profile ci, --skip bench_5000_)
mise run check             # Full gate: fmt + lint + test
mise run soak              # Run release 6-biome soak (6 matches × 3,600 ticks)
mise run package           # Package standalone release archive into dist/
```
