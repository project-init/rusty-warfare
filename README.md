# Rusty Warfare

**Classic desktop RTS. Cyberpunk grit. Zero servers.**

Build your economy, expand across land, sea, and air, and trade blows with everything from hover tanks and stealth subs to point-defense laser grids and nuclear silos. Rusty Warfare is a deterministic Rust desktop RTS — fast to pick up, sharp to play, and built for both quiet offline skirmishes and chaotic 10-player battles with friends.

![Rusty Warfare gameplay](docs/images/battle-hud.png)

![Rusty Warfare live battle](docs/images/battle-demo.webp)

*[Watch the 6-second 720p 30 fps battle clip (MP4)](docs/images/battle-demo.mp4)*

## Why Play

- **Deep classic roster:** 121 units and buildings, 104 weapons, 32 abilities, and 8 game modes — including the 6-slot Modular Spider (with visible socket modules, attachment targeting, and slot-bound Blink), Experimental Wars, Survival waves, and a 108-entry Sandbox editor.
- **70 playable maps across 4 categories & 6 biomes:** 48 skirmish maps, 5 Survival arenas, 7 Challenge scenarios, and 10 Campaign missions across grasslands, archipelagos, volcanic calderas, ice fields, ash deserts, and acid wetlands — with live destructible trees, per-cell terrain materials, typed scenario triggers, and classic Tiled `.tmx` (`base64`+`gzip`/`zlib` & `.tsx`) support.
- **6-tier offline AI:** Very Easy through Impossible commanders run locally on your machine with fog-limited intel. Higher tiers scale income and strategy, never hidden unit stats.
- **Serverless 2–10 player multiplayer:** Host over LAN with automatic discovery, share a pasteable `rw1:` room ticket, or connect over the internet via public Nostr relays and STUN. Encrypted QUIC lockstep, battleroom, Co-op Survival, coordinated Rematch, AI slots, spectators, chat, and mid-match reconnect — no accounts, no central server.
- **Cyberpunk visuals & 48 kHz audio:** Procedural gunmetal-and-neon sprite atlases, footprint-aligned buildings, directional shadows, charred unit wrecks, and a 32-voice stereo mixer with four adaptive synth tracks.
- **First-class TOML + Luau modding:** Units, weapons, abilities, game modes, custom PNG sprites, WAV sound effects, and `.tmx` maps load through the same pipeline as the base game, with live hot-reload in Sandbox.
- **Deterministic replays & headless MCP:** A bit-identical 60 Hz fixed-point simulation powers `.rwr` replays, `.rws` saves, and `rw-headless` — a pure-Rust stdio MCP server with 14 tools, 4 resources, and 62 command shorthands.

---

## Getting Started

### Download a Prebuilt Release

Grab the release archive for your platform from [GitHub Releases](https://github.com/project-init/rusty-warfare/releases) (`linux-x86_64`, `linux-aarch64`, `macos-aarch64`, `macos-x86_64`, or `windows-x86_64`, with `SHA256SUMS.txt`). Each archive bundles `rw-client`, `rw-headless`, `mods/`, `maps/`, and `docs/`. Extract it anywhere and run `./rw-client` (`rw-client.exe` on Windows).

### Build & Run from Source

Rusty Warfare uses [mise](https://mise.jdx.dev/) to pin Rust `1.99.1` and project tools:

```bash
mise install
mise run play
```

Or run directly with Cargo (Rust 1.99+):

```bash
cargo run --release --bin rw-client
```

Useful client flags:

```bash
rw-client --mode skirmish          # Jump straight into a skirmish (also: menu | sandbox)
rw-client --headless-check         # Validate 70 maps, 121 core units, and sim startup
rw-client --gpu-smoke-test out.png # Render a live GPU combat frame to PNG
```

> **Linux audio note:** Default Linux builds stream cleanly through PipeWire, PulseAudio, or ALSA (`pw-cat`/`paplay`/`aplay`). Install `libasound2-dev` and build with `--features native-audio` for direct `cpal`/ALSA output.

## Controls & Gameplay

Controls default to a classic desktop RTS PC layout: Arrow Keys (or optional WASD preset) and middle-mouse drag pan the camera, scroll wheel drives Strategic Zoom, `Z`–`L` trigger command-card slots 1–10, `RMB Drag` lays line formations, and `F1` opens the live click-to-rebind overlay with live rebound shortcut hints across the HUD and configurable control-group bindings.

The Single Player hub organizes **Campaign**, **Skirmish**, **Challenge**, **Survival**, **Custom**, **Sandbox**, and **Saves** in one place with scenario briefings and live objective tracking, Named Save and in-match Load, plus Title **Continue** and live-session exit guards.

See [`docs/CONTROLS.md`](docs/CONTROLS.md) for the full keyboard, mouse, HUD, and Sandbox reference, and [`docs/PARITY.md`](docs/PARITY.md) for the gameplay specification, features, and project scope.

## Multiplayer

Play 2–10 player matches without accounts or hosted servers:

- **LAN:** Rooms broadcast on UDP port `37778` and show up automatically on your local network.
- **Direct tickets:** Copy and paste a compact `rw1:` ticket to connect directly over LAN, VPN, or a forwarded port.
- **Internet:** Public Nostr relays handle signed lobby listings and NAT signaling while RFC 5389 STUN discovers public QUIC addresses.

Everything runs over encrypted host-star QUIC lockstep with team presets, Co-op Survival, AI slots, spectators, All/Team chat, coordinated post-match Rematch, mid-match reconnect, and automatic `.rwr` replay recording.

## Modding & Headless MCP

Create and validate mods with `rw-headless`, then hot-reload changes live in Sandbox:

```bash
cargo run -p rw-headless -- mod-init mods/my_mod --id my_mod
cargo run -p rw-headless -- mod-check mods/my_mod
```

Check [`examples/mods/neon_vanguard/`](examples/mods/neon_vanguard/) for a full example mod and [`docs/MODDING.md`](docs/MODDING.md) for the TOML + Luau SDK reference.

For AI agents, scripting, and automated testing, start the pure-Rust stdio MCP server with `mise run mcp` (or `rw-headless`). See [`docs/HEADLESS_MCP.md`](docs/HEADLESS_MCP.md) for MCP client setup, all 14 tools, 4 resources, 62 command shorthands, and the multi-biome soak runner.

## Development

`mise.toml` defines all workspace tasks:

| Task | Description |
| :--- | :--- |
| `mise run play` | Launch the desktop client (`rw-client`) |
| `mise run mcp` | Start the stdio MCP server (`rw-headless`) |
| `mise run build` | Build optimized release binaries for the workspace |
| `mise run fmt` / `mise run fmt-fix` | Check or auto-format Rust, TOML, Markdown, shell, and Python |
| `mise run lint` | Run Clippy, Rustdoc, Markdown, TOML, shell, Python, and GitHub Actions linters |
| `mise run test` | Run all workspace unit, integration, and parity tests (`--profile ci`, skipping `bench_5000_`) |
| `mise run check` | Full verification gate (`fmt` + `lint` + `test`) |
| `mise run soak` | Run the release 6-biome lockstep & replay soak (6 matches × 3,600 ticks) |
| `mise run package` | Build standalone release archive + `.sha256` into `dist/` |

## Project Layout

| Crate | Purpose |
| :--- | :--- |
| `crates/types` (`rw-types`) | Fixed-point math, IDs, commands, match config, theme palettes, P2P DTOs, schema-v1 registry types |
| `crates/sim` (`rw-sim`) | Deterministic 60 Hz simulation kernel: economy, combat, pathing, fog, transports, scenario triggers, `.tmx` maps |
| `crates/modding` (`rw-modding`) | Declarative TOML loader, BLAKE3 hashing, sandboxed Luau runtime, hot-reload, `.d.luau` typedefs |
| `crates/render` (`rw-render`) | Instanced `wgpu` + CPU software renderer, procedural atlases, shadows, wrecks, range rings |
| `crates/ai` (`rw-ai`) | Deterministic 6-tier offline AI commander and threat-aware path advisor |
| `crates/net` (`rw-net`) | LAN/Nostr/STUN discovery, encrypted QUIC lockstep, `.rwr` replays, `.rws` saves, reconnect |
| `crates/headless` (`rw-headless`) | Stdio MCP server, CPU PNG frame renderer, mod CLI, and deterministic soak runner |
| `crates/client` (`rw-client`) | `winit`/`egui` desktop client, PC controls, HUD, Sandbox editor, and 48 kHz audio mixer |

## Documentation

- [`docs/CONTROLS.md`](docs/CONTROLS.md) — Keyboard, mouse, HUD, Sandbox, and rebinding reference
- [`docs/MODDING.md`](docs/MODDING.md) — Declarative TOML (`REGISTRY_SCHEMA_VERSION = 1`) and Luau modding guide
- [`docs/HEADLESS_MCP.md`](docs/HEADLESS_MCP.md) — `rw-headless` MCP server, 14 tools, 4 resources, and CLI
- [`docs/PARITY.md`](docs/PARITY.md) — Core gameplay specification, intentional additions, and project scope
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Engine design, determinism, networking internals, and packaging

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
