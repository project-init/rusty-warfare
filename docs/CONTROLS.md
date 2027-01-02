# Controls & HUD

Default PC shortcuts follow a classic desktop RTS layout. Every key can be rebound in **Settings → Controls** or the in-game **`F1`** overlay, with live rebound shortcut hints updated immediately across HUD badges and tooltips and saved to `<user data>/settings.toml`.

## Camera & Minimap

| Input | Alternate | Action |
| :--- | :--- | :--- |
| **`Up` / `Down` / `Left` / `Right`** | Numpad `8`/`2`/`4`/`6`, or WASD preset | Pan camera across the map |
| Middle Mouse Drag (`MMB`) | Screen edge scroll (`12 px` border) | Drag or edge-pan the viewport |
| Mouse Wheel | **`PageUp`** / **`PageDown`** or **`]`** / **`[`** | Zoom between tactical view and Strategic Zoom |
| **`H`** | **`Home`** | Center on your Command Center |
| **`Alt+C`** | Double-tap `1..0` (`< 700 ms`) | Center on current selection or recalled control group |
| **`Ctrl+F5`..`F8`** | **`Shift+F5`..`F8`** | Save (`Ctrl`) or recall (`Shift`) camera bookmarks 1–4 |
| **`Ctrl+Space`** | Click a War Log entry | Jump to the latest combat, build, nuke, or ping alert |
| Minimap `LMB` / Drag | — | Jump or drag camera (maps keep their true aspect ratio) |
| Minimap `RMB` | — | Issue Move, Attack-Move, Patrol, or Unload at point (modal targeting uses `LMB`; Nuke launch requires battlefield click) |
| Minimap **`Alt+LMB`** | **`Ctrl+P`** / **`Ctrl+M`** | Drop a tactical map ping (11 ping types) |

## Selection & Control Groups

| Input | Alternate | Action |
| :--- | :--- | :--- |
| `LMB` / `LMB` Drag | **`Ctrl + Drag`** | Select unit or box-select mobile units; hold `Ctrl + Drag` to include structures |
| Double `LMB` | — | Select all same-type friendly units on screen |
| **`Ctrl+LMB`** | Triple `LMB` or **`Ctrl+Shift+Z`** | Select all same-type friendly units across the map |
| **`Shift+LMB`** / **`Shift`** + Drag | — | Toggle individual units or add box-selected units |
| **`Space`** | — | Clear selection (optional `space_toggles_pause` in `settings.toml`) |
| **`Tab`** / **`Shift+Tab`** | Subgroup chips | Cycle focused subgroup forward/back; click chip to isolate, `Shift+Click` to remove |
| **`Ctrl+1..0`** | Selection bar `Ctrl+Pip` | Assign selection to control group `1..0` |
| **`Shift+1..0`** | Selection bar `Shift+Pip` | Add control group `1..0` to current selection |
| **`1..0`** | Selection bar `LMB` Pip | Recall control group `1..0` (double-tap `< 700 ms` to center) |
| **`Alt+0..9`** | Selection bar `Alt+Pip` | Move selection into group `0..9`, removing them from other groups |
| **`Alt+U`** | Selection bar `[×]` | Ungroup selected units from all control groups |
| **`Ctrl+Alt+0..9`** | Selection bar `RMB` Pip | Clear control group `0..9` |
| **`Ctrl+C`** | — | Select and center on your Command Center |
| **`Ctrl+B`** | **`.`** | Cycle builders (idle first, then busy) |
| **`Ctrl+E`** / **`Ctrl+F`** | — | Cycle Extractors / legacy Fabricator cycle |
| **`Ctrl+L`** / **`Ctrl+K`** | — | Cycle Land Factories / Air Factories |
| **`F8`** / **`F9`** | — | Select all builders / all factories across the map |
| **`Ctrl+A`** | — | Select all combat units across the map |
| **`Ctrl+Shift+L`** | **`F5`** | Select all Land (+Hover/Amphibious) combat units |
| **`Ctrl+Shift+F`** | **`F6`** | Select all Air combat units |
| **`Ctrl+Shift+N`** | **`F7`** | Select all Naval (+Submarine) combat units |

## Mouse Orders & Formations

Right-click dispatches context-sensitive orders. Hold **`Shift`** to queue any order onto a unit's command queue.

| Selection | Right-Click Target | Order |
| :--- | :--- | :--- |
| Modal cursor active | Anything | Cancel modal cursor (can be swapped in Settings) |
| Factories | Ground / friendly ally or transport | Batch **Set Rally** (Move, Attack-Move, Patrol) or entity rally |
| Mobile units | Open ground | Move with smart pathing; double right-click to Attack-Move; **`Alt+RMB`** forces direct move |
| Mobile units | **`RMB Drag`** (`>= 1.5` tiles) | Line formation perpendicular to the drag (`Shift` chains formations) |
| Mobile units | Enemy unit or structure | Focus-fire attack |
| Mobile units | Friendly transport | Board transport |
| Builders / repair units | Damaged ally or unfinished structure | Free repair or assist construction |
| Builders | Wreck or friendly structure | Reclaim for credits (80% refund on friendly buildings, subject to combat cooldown) |

Double right-click triggers Attack-Move when both clicks land within `500 ms` and `10 px` (scaled by UI scale). Disable **Double Right-Click Attack Move** in **Settings → Controls** if you prefer direct moves only.

## Command Card & Unit Orders

| Hotkey | Alternate / UI | Action |
| :--- | :--- | :--- |
| **`Z` `X` `C` `V` `B` `N` `M` `J` `K` `L`** | Right sidebar tiles 1–10 | Trigger command-card slots 1–10 (`Shift` +5, `Ctrl` +10 on factories) |
| **`A`** | Sidebar (`Alt+A` in WASD preset) | Attack-Move |
| **`S`** | Sidebar (`Alt+S` in WASD preset) | Stop and clear active orders |
| **`P`** | Sidebar | Patrol (rotates patrol legs in the 29-order queue) |
| **`G`** | Sidebar | Guard target (builders auto-repair or assist the guarded unit) |
| **`R`** | Sidebar | **Set Rally** for selected factories (or cycle Move / Attack-Move / Patrol rally) |
| **`Alt+B`** | Sidebar | Build Placement — click to place, `Shift+Click` to chain, drag for lines up to 29 buildings |
| **`Alt+R`** | Sidebar | **Area Repair** — repair damaged allies and incomplete structures within `6.0` tiles |
| **`E`** | Sidebar | **Area Reclaim** — reclaim wrecks within `6.0` tiles |
| **`U`** | Sidebar | Upgrade selected structure (branching upgrades show explicit branch buttons) |
| **`Alt+V`** | `Shift+Alt+V` / Sidebar | Sell structure or revert a branched T3 Extractor (50% refund) |
| **`Delete`** | Sidebar | Cancel incomplete build, active upgrade, or queued item with 100% refund |
| **`Alt+L`** | Sidebar | Load Transport — click a friendly transport to embark |
| **`Ctrl+U`** | Sidebar (`Unload` / `Unload Now`) | Unload Transport at drop zone; double-tap `Ctrl+U` or click **Unload Now** for immediate/moving unload |
| **`Q`** / **`F`** | Sidebar / `Z..L` | Activate first or second unit ability (`UseAbility1` / `UseAbility2`, e.g. Bee Explode fuse) |
| **`Alt+Z`** | Sidebar / `Z..L` | **Submerge** or surface in deep water |
| **`Alt+N`** | Sidebar / `Z..L` | Launch nuke or queue warheads/Anti-Nuke interceptors (`LMB` +1, `Shift+LMB` +5, `RMB` cancel) |
| **`O`** | Optional (off by default) | Cycle six-stance extension (enable **Settings → Controls → Enable stance cycle hotkey**) |
| Factory tile `LMB` / `RMB` | `Shift` (±5) / `Ctrl` (±10) | Load-balanced queue across selected factories (`LMB`) or cancel from longest queue (`RMB`) |

## Chat, Match Speed & System Shortcuts

| Hotkey | Alternate | Action |
| :--- | :--- | :--- |
| **`Enter`** | **`T`** | All Chat (supports `-share off` / `-share on`, `-surrender`, and host `-pause` / `-unpause` / `-endgame`) |
| **`Shift+Enter`** | **`Y`** | Team Chat (spectators chat privately with other observers) |
| **`Ctrl+P`** | **`Ctrl+M`** / Minimap `Alt+LMB` | Tactical Map Ping (Alert, Attack, Defend, Nuke, Build, Upgrade, OK, No, Happy, Sad, Retreat) |
| **`Pause`** | **`Backspace`** | Pause or resume match (host-only in multiplayer) |
| **`+`** (`=`) / **`-`** | Numpad `+` / `-` | Adjust speed (`0.25×`–`5.0×` SP, `0.1×`–`5.0×` Sandbox, `0.25×`–`64.0×` Replay) |
| **`Ctrl+S`** | Pause Menu (`Save Game...` / `Load Game...`) | Quick Save to `<user data>/saves/quicksave.rws` (use **Save Game...** for Named Saves or **Load Game...** for in-match loads) |
| **`Ctrl+N`** | Settings → Audio | Skip to the next adaptive synth music track |
| **`Ctrl+H`** / **`Ctrl+Shift+H`** | Pause Menu | Hide HUD temporarily (`Esc` restores) or toggle persistent Hide Interface |
| **`Ctrl+Shift+I`** | Sandbox Actions | Toggle Sandbox invincibility |
| **`Ctrl+Shift+Alt+S`** / **`Ctrl+Shift+Alt+D`** | — | Save 1× (`S`) or 2× high-res (`D`) PNG screenshot to `<user data>/screenshots/` |
| **`F1`** | Pause Menu | Toggle click-to-rebind Keybinds overlay |
| **`F3`** | Pause Menu | Toggle performance & per-mod Luau profiler |
| **`Esc`** | **`F10`** / HUD `Menu` | Cancel active cursor/overlay, clear selection, or open the **Pause Menu** / Match Menu |

## HUD, Multiplayer & Sandbox

- **Single Player hub & scenario briefings:** browse **Campaign** (10 missions), **Skirmish** (48 maps), **Challenge** (7 scenarios), **Survival** (5 arenas), **Custom** (mod maps), **Sandbox**, and **Saves** from the Single Player rail. Scenario maps display pre-launch briefings and objectives in setup and live objective progress in the HUD and **Pause Menu**.
- **Title `Continue` & exit guards:** returning to the Title screen from an active local match lets you keep it paused and resume via **Continue**, with confirmation guards preventing accidental loss of unsaved match or Sandbox progress.
- **Range rings & unit stats:** selected units and build ghosts draw Attack, Anti-Air, Build/Repair, Laser Defense, and dashed `50 t` Anti-Nuke envelopes. The sidebar displays armour, kills, energy, speed, range, income, and weapon cadence.
- **Modular Spider panel:** shows all 6 independent slots with visible socket modules on the hull, installed badges, slot HP bars, `Reclaim (50%)`, slot-bound Blink targeting from installed Blink sockets, hostile attachment targeting, and build tiles for all 16 modules.
- **Leaderboard, War Log & Charts:** toggle the live leaderboard from the **Pause Menu** or Replay HUD (`Income`, `Army Value`, `Building Value`, `Total Value`, `Credits`). Post-game screens show time-series charts (`Absolute`/`Relative`, `Players`/`Teams`) alongside a searchable **Unit Reference** encyclopedia.
- **Multiplayer Match Menu:** opening the menu keeps multiplayer running; only the host can pause (`Game Paused`) or end a match (`-endgame`). Supports Co-op MP Survival (solo or team defenders), teammate-only unanimous surrender votes (`-surrender`), **Lock Room** / **Lock Teams**, and coordinated post-match Rematch (**Battleroom / Rematch** for the host, **Request Rematch** for guests).
- **Sandbox Editor:** spawn any of the 108 stock entries (plus modded units) by click-to-place or `+1 / +3 / +5` buttons, filtered across `All`, `Land`, `Air`, `Sea`, `Buildings`, `Exp`, `Sandbox`, and `Actions`. Includes strict `2.5`-tile brush tools (`Clone ×50`, `Delete`, `Kill`, `Finish Queue`), Drop Nuke, Freeze AI, Change Team, live player Alliance cycling, Invincible (`Ctrl+Shift+I`), `0.1×` Slow-Mo, Reveal Fog, `+$10k`, Instant Build, **Edit Sandbox Copy** for saves, and **Hot-Reload Mods**.

## Settings & `settings.toml`

Preferences and keybinds are stored in `<user data>/settings.toml`:

- **Linux:** `~/.local/share/rusty-warfare`
- **macOS:** `~/Library/Application Support/rusty-warfare`
- **Windows:** `%APPDATA%\rusty-warfare`
- **Override:** set `RW_DATA_DIR`

Key options available in Settings:

- **Controls:** `RW Arrows` (default) or `WASD Camera` preset, mouse button layout, placement invert, Quick Rally, Double-Click Attack Move, Scroll & Edge Scroll speeds, configurable control-group bindings (top-row digits, optional Numpad digits, and `Ctrl`/`Alt`/`Shift` modifiers), and click-to-rebind with Clear, overlap warnings, and live rebound HUD hints.
- **Display & UI:** Windowed / Borderless / Fullscreen, UI scale (`0.75×`–`1.50×`), VSync, FPS cap (`60 / 120 / 144 / Uncapped`), Show FPS, Always Show HP, Trailing Damage Bar, Unit Waypoints, Minimap Ally Colors, War Log & Chat toggles, and per-team unit caps (default 1,000 SP / 250 MP; minimum 1).
- **Audio:** Master, SFX, Interface, and Music volume sliders across four adaptive synth tracks.
- **AI & Network:** threat-aware Smart Pathing, optional off-screen retreat, player callsign, and `RW_NOSTR_RELAYS`.
