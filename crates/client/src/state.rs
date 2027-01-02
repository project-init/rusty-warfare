//! Top-level desktop client application state, screens, settings, and lobby configuration.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use rw_ai::AiDifficulty;
use rw_modding::GameModeProto;
use rw_render::RenderQuality;
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, DEFAULT_NOSTR_RELAYS, FogMode, MatchConfig, P2pMode, PlayerControl,
    PlayerId, PlayerSlot, SIM_TICK_HZ, StartingUnitsPreset, TeamId, WinCondition,
};
use serde::{Deserialize, Serialize};

use crate::input::{ControlsPreset, KeyAction, KeyBindingPair, KeybindConfig};

static ATOMIC_SAVE_SEQ: AtomicU64 = AtomicU64::new(1);

fn sanitize_unit_scalar(value: f32, default: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        default
    }
}

fn sanitize_clamped_scalar(value: f32, min: f32, max: f32, default: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        default
    }
}

fn backup_corrupt_settings_file(path: &Path) -> Option<std::path::PathBuf> {
    let unix_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let base_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("settings.toml");
    let raw = fs::read(path).ok()?;
    for attempt in 0..16_u64 {
        let backup_name = if attempt == 0 {
            format!("{base_name}.corrupt-{unix_secs}.bak")
        } else {
            let seq = ATOMIC_SAVE_SEQ.fetch_add(1, Ordering::Relaxed);
            format!("{base_name}.corrupt-{unix_secs}-{seq}.bak")
        };
        let backup_path = path.with_file_name(backup_name);
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&backup_path)
        {
            Ok(mut file) => {
                use std::io::Write as _;
                if file.write_all(&raw).is_ok() {
                    let _ = file.sync_all();
                    return Some(backup_path);
                }
                let _ = fs::remove_file(&backup_path);
                return None;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(_) => return None,
        }
    }
    None
}

/// Single-player mission & setup category rail (`UI-019`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum SinglePlayerCategory {
    /// Scripted campaign missions (`maps/campaign/*.tmx`).
    Campaign,
    /// Free skirmish battles (`maps/skirmish/*.tmx`).
    #[default]
    Skirmish,
    /// Tactical challenge scenarios (`maps/challenge/*.tmx`).
    Challenge,
    /// Wave defense survival maps (`maps/survival/*.tmx`).
    Survival,
    /// Installed mod / custom maps.
    Custom,
    /// Live Sandbox editor & calibration arena.
    Sandbox,
}

impl SinglePlayerCategory {
    /// All categories in Single Player rail order.
    pub const ALL: [Self; 6] = [
        Self::Campaign,
        Self::Skirmish,
        Self::Challenge,
        Self::Survival,
        Self::Custom,
        Self::Sandbox,
    ];

    /// Human-readable label for the Single Player hub/rail.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Campaign => "Campaign",
            Self::Skirmish => "Skirmish",
            Self::Challenge => "Challenge",
            Self::Survival => "Survival",
            Self::Custom => "Custom",
            Self::Sandbox => "Sandbox",
        }
    }
}

/// Active top-level screen in the Rusty Warfare desktop client.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum ClientScreen {
    /// Cyberpunk title screen over a live animated background skirmish.
    #[default]
    MainMenu,
    /// Map & player slot configuration for local Skirmish or Sandbox launch.
    SkirmishSetup,
    /// Serverless P2P Multiplayer lobby (LAN / Nostr / Direct `rw1:` Ticket).
    MultiplayerLobby,
    /// Active 60 Hz match (Skirmish, Sandbox, Multiplayer, or Replay playback).
    InGame,
    /// `.rwr` deterministic replay browser & loader.
    Replays,
    /// Loaded TOML/Luau mod inspector, BLAKE3 hashes, and `.d.luau` exporter.
    ModManager,
    /// Graphics, FPS cap, AI/pathing, and cyberpunk synth audio settings.
    Settings,
}

/// Active gameplay session flavor while on [`ClientScreen::InGame`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum GameModeKind {
    /// Standard skirmish against native AI.
    #[default]
    Skirmish,
    /// Live Sandbox calibration & mod hot-reload arena.
    Sandbox,
    /// Serverless P2P lockstep multiplayer match.
    Multiplayer,
    /// Deterministic `.rwr` replay playback.
    Replay,
}

/// Desktop window presentation mode (Graphics Settings).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum DisplayMode {
    /// Standard resizable desktop window.
    #[default]
    Windowed,
    /// Borderless fullscreen desktop window (`Fullscreen::Borderless(None)`).
    Borderless,
    /// Exclusive fullscreen display mode (falls back cleanly to borderless when unavailable).
    Fullscreen,
}

impl DisplayMode {
    /// All supported desktop display modes in Settings UI order.
    pub const ALL: [Self; 3] = [Self::Windowed, Self::Borderless, Self::Fullscreen];

    /// Human-readable label for Settings UI.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Windowed => "Windowed",
            Self::Borderless => "Borderless",
            Self::Fullscreen => "Fullscreen",
        }
    }
}

/// Mouse left/right button assignment for RTS unit selection vs orders (`mouseOrders`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum MouseOrdersMode {
    /// Automatic context-sensitive desktop RTS controls (Left select / Right order).
    #[default]
    Auto,
    /// Explicit Left-Click Select / Right-Click Action.
    LeftSelectRightAction,
    /// Inverted Left-Click Action / Right-Click Select.
    LeftActionRightSelect,
}

impl MouseOrdersMode {
    /// All supported mouse order modes in Settings UI order.
    pub const ALL: [Self; 3] = [
        Self::Auto,
        Self::LeftSelectRightAction,
        Self::LeftActionRightSelect,
    ];

    /// Human-readable label for Settings UI.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::LeftSelectRightAction => "Left Select / Right Action",
            Self::LeftActionRightSelect => "Left Action / Right Select",
        }
    }
}

/// Mouse left/right button assignment during structure build placement (`mousePlacement`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum MousePlacementMode {
    /// Left-Click places structure, Right-Click cancels placement.
    #[default]
    LeftApplyRightCancel,
    /// Right-Click places structure, Left-Click cancels placement.
    LeftCancelRightApply,
}

impl MousePlacementMode {
    /// All supported mouse placement modes in Settings UI order.
    pub const ALL: [Self; 2] = [Self::LeftApplyRightCancel, Self::LeftCancelRightApply];

    /// Human-readable label for Settings UI.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LeftApplyRightCancel => "Left Apply / Right Cancel",
            Self::LeftCancelRightApply => "Left Cancel / Right Apply",
        }
    }
}

/// Desktop display frame-rate cap preference.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum FpsCap {
    /// 60 FPS lock.
    Cap60,
    /// 120 FPS cap.
    Cap120,
    /// 144 FPS cap (default smooth PC monitor).
    #[default]
    Cap144,
    /// Uncapped presentation rate.
    Uncapped,
}

impl FpsCap {
    /// Human-readable label for Settings UI.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cap60 => "60 FPS",
            Self::Cap120 => "120 FPS",
            Self::Cap144 => "144 FPS",
            Self::Uncapped => "Uncapped",
        }
    }

    /// Optional minimum frame interval in microseconds (`None` when uncapped).
    #[must_use]
    pub const fn frame_interval_us(self) -> Option<u64> {
        match self {
            Self::Cap60 => Some(16_667),
            Self::Cap120 => Some(8_333),
            Self::Cap144 => Some(6_944),
            Self::Uncapped => None,
        }
    }
}

/// Configurable player slot kind in Skirmish Setup (supports 2–10 slots).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SlotKind {
    /// Local human commander.
    Human,
    /// Native AI commander.
    Ai,
    /// Slot disabled / unoccupied.
    Empty,
}

impl SlotKind {
    /// Display string for slot selector buttons.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Human => "HUMAN",
            Self::Ai => "COMPUTER",
            Self::Empty => "EMPTY",
        }
    }
}

/// Single configurable slot on the Skirmish Setup screen.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SkirmishSlotConfig {
    /// Display callsign.
    pub name: String,
    /// Controller kind (`Human`, `Ai`, `Empty`).
    pub kind: SlotKind,
    /// Zero-cheat native AI difficulty tier (`VeryEasy` 0.40x .. `Impossible` 3.70x).
    pub difficulty: AiDifficulty,
    /// Alliance team number (`0..=9`).
    pub team: u8,
    /// Color index into `CYBERPUNK_HUD.team_palette`.
    pub color_index: u8,
    /// Optional per-player starting unit preset override (`None` inherits match-wide preset).
    pub starting_units: Option<StartingUnitsPreset>,
}

/// Complete Skirmish / Sandbox match launch settings.
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent orthogonal skirmish lobby toggles (nukes, revealed_map, shared_control, launch_as_sandbox)"
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SkirmishSetupState {
    /// Index into `MapCatalog::entries`.
    pub selected_map_idx: usize,
    /// 2–10 configurable player slots.
    pub slots: Vec<SkirmishSlotConfig>,
    /// Starting credits (`0..=200_000`; `$0` allowed).
    pub starting_credits: i32,
    /// Income multiplier percentage (`100` = 1.0x, `150` = 1.5x, `200` = 2.0x, `250` = 2.5x).
    pub income_multiplier_pct: u16,
    /// 3-way Fog-of-War mode (`None`, `Regular`, `Los`).
    pub fog_mode: FogMode,
    /// Enable strategic nuclear silos & experimental death blasts.
    pub nukes_enabled: bool,
    /// Allow allied players to share unit control.
    pub shared_control: bool,
    /// Deterministic match RNG seed.
    pub seed: u64,
    /// Selected game mode code name (`"standard_skirmish"`, `"hq_assassination"`, `"income_wars"`, etc.).
    pub game_mode: String,
    /// Mobile unit cap per player (default `1000`, minimum `1`).
    pub unit_cap_per_team: u32,
    /// Starting army composition preset (`startingUnits`).
    pub starting_units: StartingUnitsPreset,
    /// Pre-reveals terrain as `Explored` at match start while honoring [`Self::fog_mode`] (`revealedMap`).
    pub revealed_map: bool,
    /// Share base AI tactics across Very Easy through Hard in offline matches.
    pub stock_ai_tactics: bool,
    /// When Survival mode is active, use classic 6-stage wave progression instead of modern rosters.
    pub survival_classic_waves: bool,
    /// When Survival mode is active, wave difficulty offset (`-2` Very Easy .. `3` Impossible; `0` Medium).
    pub survival_difficulty: i8,
    /// Launch directly into Sandbox mode.
    pub launch_as_sandbox: bool,
}

impl Default for SkirmishSetupState {
    fn default() -> Self {
        Self {
            selected_map_idx: 0,
            slots: default_slots(2),
            starting_credits: 4_000,
            income_multiplier_pct: 100,
            fog_mode: FogMode::Los,
            nukes_enabled: true,
            shared_control: false,
            seed: 0x0000_2077,
            game_mode: String::from("standard_skirmish"),
            unit_cap_per_team: 1_000,
            starting_units: StartingUnitsPreset::Default,
            revealed_map: false,
            stock_ai_tactics: false,
            survival_classic_waves: false,
            survival_difficulty: 0,
            launch_as_sandbox: false,
        }
    }
}

/// Resolve a declared victory rule with the standard production-based default.
#[must_use]
pub fn resolve_win_condition(_mode_code: &str, mode_win_rule: Option<&str>) -> WinCondition {
    mode_win_rule.map_or(
        WinCondition::AllFactoriesAndBuilders,
        WinCondition::from_rule_str,
    )
}

/// Normalizes a potentially namespaced game mode slug (e.g. `"core:income_wars"` -> `"income_wars"`).
#[must_use]
pub fn short_game_mode_slug(mode_code: &str) -> &str {
    mode_code
        .rsplit_once(':')
        .map_or(mode_code, |(_, tail)| tail)
}

pub(crate) fn effective_nukes(enabled: bool, mode: Option<rw_types::ModeRules>) -> bool {
    enabled && mode.is_none_or(|rules| rules.allow_nukes)
}

impl SkirmishSetupState {
    /// Applies a [`GameModeProto`] preset's ruleset onto this setup state.
    pub fn apply_game_mode_preset(&mut self, mode: &GameModeProto) {
        mode.id().clone_into(&mut self.game_mode);
        self.starting_credits = mode.starting_credits.clamp(0, 200_000);
        self.income_multiplier_pct = mode.income_multiplier_pct.clamp(50, 500);
        self.fog_mode = mode.effective_fog_mode();
        self.nukes_enabled = mode.nukes_enabled;
        let rules = mode.rules();
        if rules.is_survival {
            self.survival_classic_waves = rules.survival_classic_waves;
            self.survival_difficulty = rules.survival_difficulty.clamp(-2, 3);
        }
    }

    /// Resizes slot roster cleanly to `max_players` (`1..=10`), preserving existing choices.
    /// Allows a single active seat (`1`) for solo Campaign, Challenge, and Survival maps while
    /// preserving the default Human + AI opening roster on `2..=10` player skirmish maps.
    pub fn resize_slots(&mut self, max_players: usize) {
        let palette_len = CYBERPUNK_HUD.team_palette.len();
        let target = max_players.clamp(1, 10);
        while self.slots.len() < target {
            let idx = self.slots.len();
            self.slots.push(SkirmishSlotConfig {
                name: if idx == 0 {
                    String::from("Commander")
                } else {
                    format!("Computer {:02}", idx + 1)
                },
                kind: if idx == 0 {
                    SlotKind::Human
                } else if idx < 2 {
                    SlotKind::Ai
                } else {
                    SlotKind::Empty
                },
                difficulty: AiDifficulty::Medium,
                team: u8::try_from(idx % 2).unwrap_or(0),
                color_index: u8::try_from(idx % palette_len).unwrap_or(0),
                starting_units: None,
            });
        }
        self.slots.truncate(target);
    }

    /// Configures playable lobby slots from map metadata:
    /// - 1-start solo scripted scenarios (`Campaign` / `Challenge` / `Survival`) configure a single
    ///   human seat (authored enemy/allied armies attach automatically via `SimWorld::active_ai_actors`).
    /// - Multi-start scripted maps and ordinary `2..=10` player skirmish maps resize cleanly to
    ///   `entry.playable_slot_cap()`.
    pub fn configure_slots_for_map(&mut self, entry: &crate::adapters::MapCatalogEntry) {
        let cap = entry.playable_slot_cap();
        self.resize_slots(cap);
        if entry.is_scripted_scenario()
            && cap == 1
            && let Some(slot0) = self.slots.first_mut()
            && slot0.kind == SlotKind::Empty
        {
            slot0.kind = SlotKind::Human;
            slot0.team = 0;
        }
    }

    /// Returns the configured [`AiDifficulty`] for every `Ai` player slot.
    #[must_use]
    pub fn ai_difficulties_by_player(&self) -> BTreeMap<PlayerId, AiDifficulty> {
        let mut map = BTreeMap::new();
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.kind == SlotKind::Ai {
                map.insert(PlayerId(u8::try_from(idx).unwrap_or(0)), slot.difficulty);
            }
        }
        map
    }

    /// Converts the UI configuration into a canonical [`MatchConfig`], automatically populating
    /// Per-team AI income multipliers (`40%`..`370%`) for AI-only teams.
    #[must_use]
    pub fn to_match_config(&self, map_id: &str, biome: BiomeKind) -> MatchConfig {
        self.to_match_config_with_modes(map_id, biome, &[])
    }

    /// Converts the UI configuration into a canonical [`MatchConfig`] using optional baked
    /// [`GameModeProto`] metadata to resolve [`WinCondition`].
    #[must_use]
    pub fn to_match_config_with_modes(
        &self,
        map_id: &str,
        biome: BiomeKind,
        modes: &[GameModeProto],
    ) -> MatchConfig {
        let palette_len = u8::try_from(CYBERPUNK_HUD.team_palette.len()).unwrap_or(10);
        let mut players = Vec::new();
        let mut human_teams = std::collections::BTreeSet::new();
        let mut ai_team_mults: BTreeMap<u8, u16> = BTreeMap::new();
        let mut player_income_multiplier_pct: BTreeMap<u8, u16> = BTreeMap::new();
        let mut player_starting_units: BTreeMap<u8, StartingUnitsPreset> = BTreeMap::new();
        for (idx, slot) in self.slots.iter().enumerate() {
            let pid = u8::try_from(idx).unwrap_or(0);
            let control = match slot.kind {
                SlotKind::Human => {
                    human_teams.insert(slot.team);
                    player_income_multiplier_pct.insert(pid, 100);
                    PlayerControl::Human
                }
                SlotKind::Ai => {
                    let mult = slot.difficulty.income_multiplier_pct();
                    player_income_multiplier_pct.insert(pid, mult);
                    ai_team_mults
                        .entry(slot.team)
                        .and_modify(|prev| *prev = (*prev).max(mult))
                        .or_insert(mult);
                    PlayerControl::Ai
                }
                SlotKind::Empty => continue,
            };
            if let Some(preset) = slot.starting_units {
                player_starting_units.insert(pid, preset);
            }
            players.push(PlayerSlot {
                id: PlayerId(pid),
                team: TeamId(slot.team),
                name: slot.name.clone(),
                control,
                color_index: slot.color_index % palette_len,
            });
        }
        // Keep human teams at exact 100% parity; apply RW difficulty income multipliers to AI teams.
        let mut team_income_multiplier_pct = BTreeMap::new();
        for (team, mult) in ai_team_mults {
            if !human_teams.contains(&team) && mult != 100 {
                team_income_multiplier_pct.insert(team, mult);
            }
        }
        let matched = GameModeProto::find(modes, &self.game_mode);
        let win_condition =
            resolve_win_condition(&self.game_mode, matched.map(|m| m.win_condition.as_str()));
        let mut cfg = MatchConfig {
            seed: self.seed,
            map_id: map_id.to_owned(),
            biome,
            tick_hz: SIM_TICK_HZ,
            players,
            nukes_enabled: effective_nukes(self.nukes_enabled, matched.map(GameModeProto::rules)),
            starting_credits: self.starting_credits,
            income_multiplier_pct: self.income_multiplier_pct,
            team_income_multiplier_pct,
            unit_cap_per_team: self.unit_cap_per_team.max(1),
            win_condition,
            game_mode: matched.map_or_else(
                || {
                    if self.game_mode.is_empty() {
                        String::from("standard_skirmish")
                    } else {
                        self.game_mode.clone()
                    }
                },
                |m| m.id().to_owned(),
            ),
            mode_rules: matched.map(|m| {
                let mut rules = m.rules();
                rules.tech_level_cap = m.tech_level_cap.clamp(1, 4);
                // P2CU-047: Always propagate survival wave/difficulty preferences so Scenario-Survival
                // maps launched under `standard_skirmish` also honor user settings!
                rules.survival_classic_waves = self.survival_classic_waves;
                rules.survival_difficulty = self.survival_difficulty.clamp(-2, 3);
                rules
            }),
            fog_mode: Some(self.fog_mode),
            p2p_mode: None,
            starting_units: self.starting_units,
            revealed_map: self.revealed_map,
            shared_control: self.shared_control,
            player_income_multiplier_pct,
            player_starting_units,
            share_opt_out_players: std::collections::BTreeSet::new(),
            elevation_tactics: false,
        };
        cfg.set_fog_mode(self.fog_mode);
        cfg
    }
}

/// Builds default 1..10 lobby slots with Slot 0 = Human and Slot 1 = AI (when `count >= 2`).
#[must_use]
pub fn default_slots(count: usize) -> Vec<SkirmishSlotConfig> {
    let palette_len = CYBERPUNK_HUD.team_palette.len();
    let n = count.clamp(1, 10);
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let (name, kind) = if idx == 0 {
            (String::from("Commander"), SlotKind::Human)
        } else if idx == 1 {
            (String::from("Computer 02"), SlotKind::Ai)
        } else {
            (format!("Computer {:02}", idx + 1), SlotKind::Empty)
        };
        out.push(SkirmishSlotConfig {
            name,
            kind,
            difficulty: AiDifficulty::Medium,
            team: u8::try_from(idx % 2).unwrap_or(0),
            color_index: u8::try_from(idx % palette_len).unwrap_or(0),
            starting_units: None,
        });
    }
    out
}

/// Active tab inside the Serverless Multiplayer Lobby screen.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum LobbyTab {
    /// Zero-config UDP broadcast LAN lobby auto-discovery.
    LanAutoDiscovery,
    /// Ephemeral serverless Nostr public relay lobby browser & host.
    #[default]
    NostrPublicRelays,
    /// Copy/paste compact `rw1:` room ticket join/host.
    DirectTicket,
}

/// Graphics, smart-pathing, Nostr, audio, keybinds, callsign, and mod load-order settings editable
/// from the client UI and persisted to `<data_dir>/settings.toml`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors independent desktop Graphics/HUD/Audio/Controls preference flags"
)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClientSettings {
    /// `High` (full cyberpunk bloom/trails) or `LowFx` (okay-machine capped FX).
    pub render_quality: RenderQuality,
    /// Target presentation FPS cap.
    pub fps_cap: FpsCap,
    /// Desktop window display mode (`Windowed`, `Borderless`, `Fullscreen`).
    pub display_mode: DisplayMode,
    /// `egui` HUD / menu zoom scale factor (`0.75..=1.5`, default `1.0`).
    pub ui_scale: f32,
    /// Vertical synchronization toggle (`AutoVsync` vs `AutoNoVsync`).
    pub vsync: bool,
    /// Show live FPS counter badge on the in-game HUD.
    pub show_fps: bool,
    /// Request health bars for unselected units as well as selected units.
    pub always_show_hp: bool,
    /// Render trailing damage bars when units take damage (`showHpChanges`).
    pub show_hp_changes: bool,
    /// Render queued unit waypoint chains on the battlefield (`showUnitWaypoints`).
    pub show_unit_waypoints: bool,
    /// Color minimap allies distinctly (`useMinimapAllyColors`).
    pub minimap_ally_colors: bool,
    /// Enable threat-aware deterministic Smart-Pathing for human move orders.
    pub enable_human_smart_pathing: bool,
    /// Enable opt-in off-screen self-preservation pullback micro for fragile idle units.
    pub enable_offscreen_self_preservation: bool,
    /// Public Nostr relays for serverless P2P signaling.
    pub nostr_relays: Vec<String>,
    /// Preferred P2P lobby mode.
    pub default_p2p_mode: P2pMode,
    /// Procedural cyberpunk audio master toggle.
    pub synth_sfx_enabled: bool,
    /// Master output volume `[0.0, 1.0]`.
    pub master_volume: f32,
    /// World sound effects bus volume `[0.0, 1.0]`.
    pub sfx_volume: f32,
    /// Dedicated UI / interface cues bus volume `[0.0, 1.0]` (`interfaceVolume`).
    pub interface_volume: f32,
    /// Procedural dark-cyberpunk ambient + adaptive combat music volume `[0.0, 1.0]`.
    pub music_volume: f32,
    /// Edge-of-screen mouse panning toggle.
    pub edge_scroll_enabled: bool,
    /// Keyboard / wheel camera scroll speed multiplier (`0.2..=4.0`, default `1.0`).
    pub scroll_speed: f32,
    /// Screen-edge mouse camera scroll speed multiplier (`0.0..=4.0`, default `1.0`).
    pub edge_scroll_speed: f32,
    /// Show the on-screen War Log event feed (`showWarLogOnScreen`).
    pub show_war_log: bool,
    /// Show incoming in-game player chat messages (`showPlayerChatInGame`).
    pub show_player_chat: bool,
    /// Render tactical team map pings on the world battlefield (`showMapPingsOnBattlefield`).
    pub show_map_pings_on_battlefield: bool,
    /// Render tactical team map pings on the minimap (`showMapPingsOnMinimap`).
    pub show_map_pings_on_minimap: bool,
    /// Mouse left/right selection vs order assignment (`mouseOrders`).
    pub mouse_orders: MouseOrdersMode,
    /// Mouse left/right build placement apply vs cancel assignment (`mousePlacement`).
    pub mouse_placement: MousePlacementMode,
    /// Allow right-clicking directly from a selected factory to set its rally point (`quickRally`).
    pub quick_rally: bool,
    /// Treat double right-click on ground as an Attack-Move order (`doubleClickToAttackMove`).
    pub double_click_attack_move: bool,
    /// Allow the keyboard-only six-stance cycle in addition to the stock controls.
    pub enable_stance_cycle_hotkey: bool,
    /// Default single-player / skirmish per-team mobile unit cap (`1000`).
    pub sp_unit_cap: u32,
    /// Default hosted multiplayer per-team mobile unit cap (`250`).
    pub mp_unit_cap: u32,
    /// Selected camera pan control preset (`RwArrows` default vs optional `WasdCamera`).
    pub camera_preset: ControlsPreset,
    /// Persistent customizable PC keybind profile.
    pub keybinds: KeybindConfig,
    /// Local commander callsign used in Skirmish and Serverless Multiplayer lobbies.
    pub callsign: String,
    /// Optional explicit allow-list of enabled mod IDs (`None` = enable all discovered mods;
    /// `"core"` is always kept enabled).
    pub enabled_mods: Option<Vec<String>>,
    /// Preferred mod load order (dependency DAG and `"core"` first always take precedence).
    pub mod_load_order: Vec<String>,
    /// Show zoomed-out strategic tactical icons (`UI-031`).
    pub show_strategic_icons: bool,
    /// Confine pointer inside the game window during active match play (`UI-031`).
    pub capture_cursor: bool,
    /// Default AI opponent difficulty for newly created skirmish/sandbox slots (`UI-031`).
    pub default_ai_difficulty: AiDifficulty,
    /// Display the selected-unit subgroup list strip in the bottom-left HUD (`UI-031`).
    pub show_selected_unit_list: bool,
    /// Prioritize combat units over builders/buildings during box-select (`UI-031`).
    pub smart_selection: bool,
    /// Automatically export `.rwr` replays when a multiplayer match finishes (`UI-031`).
    pub auto_save_mp_replays: bool,
    /// Display recorded chat lines during `.rwr` replay playback (`UI-031`).
    pub show_replay_chat: bool,
    /// Optional explicit windowed resolution `[width, height]` (`None` = desktop default, `UI-031`).
    pub window_resolution: Option<[u32; 2]>,
}

impl ClientSettings {
    /// Returns the sanitized decoupled UI scale factor (`0.75..=1.5`).
    #[must_use]
    pub const fn ui_scale_factor(&self) -> f32 {
        crate::app::sanitize_ui_scale(self.ui_scale)
    }

    /// Loads settings from `path` (`settings.toml`), gracefully falling back to defaults if
    /// missing or malformed.
    ///
    /// Environment variables (`RW_NOSTR_RELAYS`) act as defaults ONLY when the corresponding keys
    /// are missing from `settings.toml` so `mise.toml` never clobbers user-saved settings — unless
    /// `RW_FORCE_ENV_OVERRIDE=1` is explicitly set.
    #[must_use]
    pub fn load_or_default(path: &Path) -> Self {
        Self::load_with_env_reader(path, |key| std::env::var(key).ok())
    }

    /// Alias for [`Self::load_or_default`] loading `settings.toml` with partial `toml::Value` fallback.
    #[must_use]
    pub fn load_from_path(path: &Path) -> Self {
        Self::load_or_default(path)
    }

    /// Deterministic loader accepting a custom env lookup closure (used by [`Self::load_or_default`]
    /// and unit tests verifying env non-clobbering & `RW_FORCE_ENV_OVERRIDE=1`).
    ///
    /// If strict deserialization fails on a single invalid field, falls back to partial
    /// `toml::Value` table extraction so all valid user settings survive intact.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn load_with_env_reader(path: &Path, get_env: impl Fn(&str) -> Option<String>) -> Self {
        let force_override = get_env("RW_FORCE_ENV_OVERRIDE")
            .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"));

        let defaults = Self::baseline_defaults();
        let mut settings = defaults.clone();
        let mut has_nostr_relays = false;
        let mut has_camera_preset = false;
        let mut has_keybind_bindings = false;

        match fs::read_to_string(path) {
            Ok(raw) => match toml::from_str::<toml::Value>(&raw) {
                Ok(val) => {
                    match toml::from_str::<Self>(&raw) {
                        Ok(parsed) => {
                            has_nostr_relays = val.get("nostr_relays").is_some();
                            has_camera_preset = val.get("camera_preset").is_some();
                            has_keybind_bindings = val
                                .get("keybinds")
                                .and_then(toml::Value::as_table)
                                .and_then(|kb| kb.get("bindings"))
                                .and_then(toml::Value::as_table)
                                .is_some_and(|b| !b.is_empty());
                            settings = parsed;
                        }
                        Err(err) => {
                            tracing::warn!(
                                path = %path.display(),
                                error = %err,
                                "settings.toml contained invalid field(s); recovering valid fields via partial load"
                            );
                            if let Some(tbl) = val.as_table() {
                                let partial = Self::extract_partial_from_table(tbl);
                                settings = partial.settings;
                                has_nostr_relays = partial.has_nostr_relays;
                                has_camera_preset = partial.has_camera_preset;
                                has_keybind_bindings = partial.has_keybind_bindings;
                            }
                        }
                    }

                    if has_camera_preset {
                        if has_keybind_bindings {
                            settings.keybinds.camera_preset = settings.camera_preset;
                        } else {
                            settings
                                .keybinds
                                .apply_camera_preset(settings.camera_preset);
                        }
                    } else {
                        settings.camera_preset = settings.keybinds.camera_preset;
                        if !has_keybind_bindings
                            && settings.camera_preset != ControlsPreset::RwArrows
                        {
                            settings
                                .keybinds
                                .apply_camera_preset(settings.camera_preset);
                        }
                    }
                    settings.keybinds.ensure_all_actions_present();
                }
                Err(parse_err) => {
                    let backup = backup_corrupt_settings_file(path);
                    tracing::warn!(
                        path = %path.display(),
                        backup = ?backup,
                        error = %parse_err,
                        "corrupt settings.toml detected; backed up and falling back to defaults"
                    );
                }
            },
            Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to read settings.toml; falling back to defaults"
                );
            }
            Err(_) => {}
        }

        settings.apply_env_with_presence(&get_env, force_override || !has_nostr_relays);
        settings.master_volume =
            sanitize_unit_scalar(settings.master_volume, defaults.master_volume);
        settings.sfx_volume = sanitize_unit_scalar(settings.sfx_volume, defaults.sfx_volume);
        settings.interface_volume =
            sanitize_unit_scalar(settings.interface_volume, defaults.interface_volume);
        settings.music_volume = sanitize_unit_scalar(settings.music_volume, defaults.music_volume);
        settings.ui_scale =
            sanitize_clamped_scalar(settings.ui_scale, 0.75, 1.5, defaults.ui_scale);
        settings.scroll_speed =
            sanitize_clamped_scalar(settings.scroll_speed, 0.2, 4.0, defaults.scroll_speed);
        settings.edge_scroll_speed = sanitize_clamped_scalar(
            settings.edge_scroll_speed,
            0.0,
            4.0,
            defaults.edge_scroll_speed,
        );
        settings.sp_unit_cap = settings.sp_unit_cap.max(1);
        settings.mp_unit_cap = settings.mp_unit_cap.max(1);
        // P2CU-043: Sanitize `window_resolution` on the normal TOML load path as well as partial load.
        settings.window_resolution = settings
            .window_resolution
            .filter(|&[w, h]| (960..=7_680).contains(&w) && (600..=4_320).contains(&h));
        if settings.callsign.trim().is_empty() {
            settings.callsign = String::from("Commander");
        } else if settings.callsign.len() > 32 {
            let mut end = 32;
            while end > 0 && !settings.callsign.is_char_boundary(end) {
                end -= 1;
            }
            settings.callsign.truncate(end);
        }
        settings
    }

    /// Saves settings atomically to `path` (`settings.toml`) via a durable (`sync_all`) sibling
    /// temp file + rename, creating parent directories if needed (`T5-R1` / `[M-9]`).
    ///
    /// # Errors
    /// Returns an error string if serialization or filesystem I/O fails.
    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        use std::io::Write as _;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let encoded = toml::to_string_pretty(self).map_err(|e| e.to_string())?;
        let seq = ATOMIC_SAVE_SEQ.fetch_add(1, Ordering::Relaxed);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("settings.toml");
        let tmp_name = format!(".{file_name}.tmp.{}.{seq}", std::process::id());
        let tmp_path = path.with_file_name(tmp_name);
        let write_result = (|| -> std::io::Result<()> {
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            file.write_all(encoded.as_bytes())?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.to_string());
        }
        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.to_string());
        }
        Ok(())
    }

    /// Alias returning explicit save result for callers checking I/O errors.
    ///
    /// # Errors
    /// Returns an error string if serialization or filesystem I/O fails.
    pub fn save_to_path_checked(&self, path: &Path) -> Result<(), String> {
        self.save_to_path(path)
    }

    #[allow(clippy::too_many_lines)]
    fn extract_partial_from_table(tbl: &toml::map::Map<String, toml::Value>) -> PartialLoadResult {
        let mut settings = Self::baseline_defaults();
        let mut has_nostr_relays = false;
        let mut has_camera_preset = false;
        let mut has_keybind_bindings = false;

        if let Some(v) = tbl.get("render_quality")
            && let Ok(parsed) = v.clone().try_into::<RenderQuality>()
        {
            settings.render_quality = parsed;
        }
        if let Some(v) = tbl.get("fps_cap")
            && let Ok(parsed) = v.clone().try_into::<FpsCap>()
        {
            settings.fps_cap = parsed;
        }
        if let Some(v) = tbl.get("display_mode")
            && let Ok(parsed) = v.clone().try_into::<DisplayMode>()
        {
            settings.display_mode = parsed;
        }
        if let Some(v) = tbl.get("ui_scale")
            && let Ok(parsed) = v.clone().try_into::<f32>()
        {
            settings.ui_scale = parsed;
        }
        if let Some(b) = tbl.get("vsync").and_then(toml::Value::as_bool) {
            settings.vsync = b;
        }
        if let Some(b) = tbl.get("show_fps").and_then(toml::Value::as_bool) {
            settings.show_fps = b;
        }
        if let Some(b) = tbl.get("always_show_hp").and_then(toml::Value::as_bool) {
            settings.always_show_hp = b;
        }
        if let Some(b) = tbl.get("show_hp_changes").and_then(toml::Value::as_bool) {
            settings.show_hp_changes = b;
        }
        if let Some(b) = tbl
            .get("show_unit_waypoints")
            .and_then(toml::Value::as_bool)
        {
            settings.show_unit_waypoints = b;
        }
        if let Some(b) = tbl
            .get("minimap_ally_colors")
            .and_then(toml::Value::as_bool)
        {
            settings.minimap_ally_colors = b;
        }
        if let Some(sp) = tbl
            .get("enable_human_smart_pathing")
            .and_then(toml::Value::as_bool)
        {
            settings.enable_human_smart_pathing = sp;
        }
        if let Some(ma) = tbl
            .get("enable_offscreen_self_preservation")
            .and_then(toml::Value::as_bool)
        {
            settings.enable_offscreen_self_preservation = ma;
        }
        if let Some(v) = tbl.get("nostr_relays")
            && let Ok(parsed) = v.clone().try_into::<Vec<String>>()
        {
            settings.nostr_relays = parsed;
            has_nostr_relays = true;
        }
        if let Some(v) = tbl.get("default_p2p_mode")
            && let Ok(parsed) = v.clone().try_into::<P2pMode>()
        {
            settings.default_p2p_mode = parsed;
        }
        if let Some(b) = tbl.get("synth_sfx_enabled").and_then(toml::Value::as_bool) {
            settings.synth_sfx_enabled = b;
        }
        if let Some(v) = tbl.get("master_volume")
            && let Ok(parsed) = v.clone().try_into::<f32>()
        {
            settings.master_volume = parsed;
        }
        if let Some(v) = tbl.get("sfx_volume")
            && let Ok(parsed) = v.clone().try_into::<f32>()
        {
            settings.sfx_volume = parsed;
        }
        if let Some(v) = tbl.get("interface_volume")
            && let Ok(parsed) = v.clone().try_into::<f32>()
        {
            settings.interface_volume = parsed;
        }
        if let Some(v) = tbl.get("music_volume")
            && let Ok(parsed) = v.clone().try_into::<f32>()
        {
            settings.music_volume = parsed;
        }
        if let Some(b) = tbl
            .get("edge_scroll_enabled")
            .and_then(toml::Value::as_bool)
        {
            settings.edge_scroll_enabled = b;
        }
        if let Some(v) = tbl.get("scroll_speed")
            && let Ok(parsed) = v.clone().try_into::<f32>()
        {
            settings.scroll_speed = parsed;
        }
        if let Some(v) = tbl.get("edge_scroll_speed")
            && let Ok(parsed) = v.clone().try_into::<f32>()
        {
            settings.edge_scroll_speed = parsed;
        }
        if let Some(b) = tbl.get("show_war_log").and_then(toml::Value::as_bool) {
            settings.show_war_log = b;
        }
        if let Some(b) = tbl.get("show_player_chat").and_then(toml::Value::as_bool) {
            settings.show_player_chat = b;
        }
        if let Some(b) = tbl
            .get("show_map_pings_on_battlefield")
            .and_then(toml::Value::as_bool)
        {
            settings.show_map_pings_on_battlefield = b;
        }
        if let Some(b) = tbl
            .get("show_map_pings_on_minimap")
            .and_then(toml::Value::as_bool)
        {
            settings.show_map_pings_on_minimap = b;
        }
        if let Some(v) = tbl.get("mouse_orders")
            && let Ok(parsed) = v.clone().try_into::<MouseOrdersMode>()
        {
            settings.mouse_orders = parsed;
        }
        if let Some(v) = tbl.get("mouse_placement")
            && let Ok(parsed) = v.clone().try_into::<MousePlacementMode>()
        {
            settings.mouse_placement = parsed;
        }
        if let Some(b) = tbl.get("quick_rally").and_then(toml::Value::as_bool) {
            settings.quick_rally = b;
        }
        if let Some(b) = tbl
            .get("double_click_attack_move")
            .and_then(toml::Value::as_bool)
        {
            settings.double_click_attack_move = b;
        }
        if let Some(b) = tbl
            .get("enable_stance_cycle_hotkey")
            .and_then(toml::Value::as_bool)
        {
            settings.enable_stance_cycle_hotkey = b;
        }
        if let Some(v) = tbl.get("sp_unit_cap")
            && let Ok(parsed) = v.clone().try_into::<u32>()
        {
            settings.sp_unit_cap = parsed;
        }
        if let Some(v) = tbl.get("mp_unit_cap")
            && let Ok(parsed) = v.clone().try_into::<u32>()
        {
            settings.mp_unit_cap = parsed;
        }
        if let Some(v) = tbl.get("camera_preset")
            && let Ok(parsed) = v.clone().try_into::<ControlsPreset>()
        {
            settings.camera_preset = parsed;
            has_camera_preset = true;
        }
        if let Some(v) = tbl.get("keybinds") {
            if let Ok(parsed) = v.clone().try_into::<KeybindConfig>() {
                has_keybind_bindings = v
                    .as_table()
                    .and_then(|kb| kb.get("bindings"))
                    .and_then(toml::Value::as_table)
                    .is_some_and(|b| !b.is_empty());
                settings.keybinds = parsed;
            } else if let Some(kb_tbl) = v.as_table() {
                if let Some(preset_val) = kb_tbl.get("camera_preset")
                    && let Ok(parsed_preset) = preset_val.clone().try_into::<ControlsPreset>()
                {
                    settings.keybinds.camera_preset = parsed_preset;
                }
                if let Some(st) = kb_tbl
                    .get("space_toggles_pause")
                    .and_then(toml::Value::as_bool)
                {
                    settings.keybinds.space_toggles_pause = st;
                }
                if let Some(cg_val) = kb_tbl.get("control_groups")
                    && let Ok(parsed_cg) = cg_val
                        .clone()
                        .try_into::<crate::input::keybinds::ControlGroupKeybindConfig>(
                    )
                {
                    settings.keybinds.control_groups = parsed_cg;
                }
                if let Some(unbound_arr) = kb_tbl
                    .get("unbound_primary")
                    .and_then(toml::Value::as_array)
                {
                    for item in unbound_arr {
                        if let Ok(action) = item.clone().try_into::<KeyAction>() {
                            settings.keybinds.unbound_primary.insert(action);
                        }
                    }
                }
                if let Some(bindings_tbl) = kb_tbl.get("bindings").and_then(toml::Value::as_table) {
                    for (action_key, pair_val) in bindings_tbl {
                        if let Ok(action) =
                            toml::Value::String(action_key.clone()).try_into::<KeyAction>()
                            && let Ok(pair) = pair_val.clone().try_into::<KeyBindingPair>()
                        {
                            settings.keybinds.bindings.insert(action, pair);
                            has_keybind_bindings = true;
                        }
                    }
                }
            }
        }
        if let Some(s) = tbl.get("callsign").and_then(toml::Value::as_str) {
            s.clone_into(&mut settings.callsign);
        }
        if let Some(v) = tbl.get("enabled_mods")
            && let Ok(parsed) = v.clone().try_into::<Vec<String>>()
        {
            settings.enabled_mods = Some(parsed);
        }
        if let Some(v) = tbl.get("mod_load_order")
            && let Ok(parsed) = v.clone().try_into::<Vec<String>>()
        {
            settings.mod_load_order = parsed;
        }
        if let Some(b) = tbl
            .get("show_strategic_icons")
            .and_then(toml::Value::as_bool)
        {
            settings.show_strategic_icons = b;
        }
        if let Some(b) = tbl.get("capture_cursor").and_then(toml::Value::as_bool) {
            settings.capture_cursor = b;
        }
        if let Some(v) = tbl.get("default_ai_difficulty")
            && let Ok(parsed) = v.clone().try_into::<AiDifficulty>()
        {
            settings.default_ai_difficulty = parsed;
        }
        if let Some(b) = tbl
            .get("show_selected_unit_list")
            .and_then(toml::Value::as_bool)
        {
            settings.show_selected_unit_list = b;
        }
        if let Some(b) = tbl.get("smart_selection").and_then(toml::Value::as_bool) {
            settings.smart_selection = b;
        }
        if let Some(b) = tbl
            .get("auto_save_mp_replays")
            .and_then(toml::Value::as_bool)
        {
            settings.auto_save_mp_replays = b;
        }
        if let Some(b) = tbl.get("show_replay_chat").and_then(toml::Value::as_bool) {
            settings.show_replay_chat = b;
        }
        if let Some(v) = tbl.get("window_resolution")
            && let Ok(parsed) = v.clone().try_into::<[u32; 2]>()
            && (960..=7_680).contains(&parsed[0])
            && (600..=4_320).contains(&parsed[1])
        {
            settings.window_resolution = Some(parsed);
        }

        PartialLoadResult {
            settings,
            has_nostr_relays,
            has_camera_preset,
            has_keybind_bindings,
        }
    }

    /// Builds [`rw_modding::ModLoadOptions`] from the user's persisted mod settings.
    #[must_use]
    pub fn mod_load_options(&self) -> rw_modding::ModLoadOptions {
        let enabled_mods = self.enabled_mods.as_ref().map(|list| {
            let mut set: std::collections::BTreeSet<String> = list.iter().cloned().collect();
            set.insert(String::from("core"));
            set
        });
        rw_modding::ModLoadOptions {
            enabled_mods,
            load_order: self.mod_load_order.clone(),
            isolate_errors: true,
        }
    }

    fn baseline_defaults() -> Self {
        Self {
            render_quality: RenderQuality::High,
            fps_cap: FpsCap::Cap144,
            display_mode: DisplayMode::Windowed,
            ui_scale: 1.0,
            vsync: true,
            show_fps: false,
            always_show_hp: true,
            show_hp_changes: true,
            show_unit_waypoints: true,
            minimap_ally_colors: true,
            enable_human_smart_pathing: true,
            enable_offscreen_self_preservation: false,
            nostr_relays: DEFAULT_NOSTR_RELAYS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            default_p2p_mode: P2pMode::NostrP2p,
            synth_sfx_enabled: true,
            master_volume: 0.65,
            sfx_volume: 0.85,
            interface_volume: 0.85,
            music_volume: 0.45,
            edge_scroll_enabled: true,
            scroll_speed: 1.0,
            edge_scroll_speed: 1.0,
            show_war_log: true,
            show_player_chat: true,
            show_map_pings_on_battlefield: true,
            show_map_pings_on_minimap: true,
            mouse_orders: MouseOrdersMode::Auto,
            mouse_placement: MousePlacementMode::LeftApplyRightCancel,
            quick_rally: true,
            double_click_attack_move: true,
            enable_stance_cycle_hotkey: false,
            sp_unit_cap: 1_000,
            mp_unit_cap: 250,
            camera_preset: ControlsPreset::RwArrows,
            keybinds: KeybindConfig::rusted_warfare_defaults(),
            callsign: String::from("Commander"),
            enabled_mods: None,
            mod_load_order: Vec::new(),
            show_strategic_icons: true,
            capture_cursor: false,
            default_ai_difficulty: AiDifficulty::Medium,
            show_selected_unit_list: true,
            smart_selection: true,
            auto_save_mp_replays: false,
            show_replay_chat: true,
            window_resolution: None,
        }
    }

    fn apply_env_with_presence(
        &mut self,
        get_env: &impl Fn(&str) -> Option<String>,
        apply_nostr_relays: bool,
    ) {
        if apply_nostr_relays && let Some(raw) = get_env("RW_NOSTR_RELAYS") {
            let parsed: Vec<String> = raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .collect();
            if !parsed.is_empty() {
                self.nostr_relays = parsed;
            }
        }
    }
}

struct PartialLoadResult {
    settings: ClientSettings,
    has_nostr_relays: bool,
    has_camera_preset: bool,
    has_keybind_bindings: bool,
}

impl Default for ClientSettings {
    fn default() -> Self {
        let mut settings = Self::baseline_defaults();
        settings.apply_env_with_presence(&|key| std::env::var(key).ok(), true);
        settings
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::keybinds::{KeyAction, KeyCode};

    fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "rw_state_w14_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn settings_and_skirmish_clamp_zero_unit_caps() {
        let dir = unique_temp_dir("zero_caps");
        let path = dir.join("settings.toml");
        for extra in ["", "music_volume = 'invalid'"] {
            std::fs::write(&path, format!("sp_unit_cap = 0\nmp_unit_cap = 0\n{extra}"))
                .expect("settings");
            let loaded = ClientSettings::load_with_env_reader(&path, |_| None);
            assert_eq!((loaded.sp_unit_cap, loaded.mp_unit_cap), (1, 1));
        }
        let setup = SkirmishSetupState {
            unit_cap_per_team: 0,
            ..SkirmishSetupState::default()
        };
        let cfg = setup.to_match_config("zero_cap", BiomeKind::NeonRidge);
        assert_eq!(cfg.unit_cap_per_team, 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn w14_nan_volumes_sanitized_on_load() {
        let dir = unique_temp_dir("nan_vol");
        let path = dir.join("settings.toml");
        std::fs::write(
            &path,
            "master_volume = nan\nsfx_volume = inf\nmusic_volume = -inf\n",
        )
        .expect("write settings");

        let loaded = ClientSettings::load_with_env_reader(&path, |_: &str| None);
        assert!(loaded.master_volume.is_finite() && (loaded.master_volume - 0.65).abs() < 1e-6);
        assert!(loaded.sfx_volume.is_finite() && (loaded.sfx_volume - 0.85).abs() < 1e-6);
        assert!(loaded.music_volume.is_finite() && (loaded.music_volume - 0.45).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w14_partial_toml_fallback_preserves_valid_fields() {
        let dir = unique_temp_dir("partial_toml");
        let path = dir.join("settings.toml");
        std::fs::write(
            &path,
            r#"
callsign = "GhostOps"
render_quality = "LowFx"
fps_cap = "NotARealFpsCapVariant"
master_volume = 0.42
enable_human_smart_pathing = false
enable_offscreen_self_preservation = true
"#,
        )
        .expect("write partial settings");

        let loaded = ClientSettings::load_with_env_reader(&path, |_: &str| None);
        assert_eq!(loaded.callsign, "GhostOps");
        assert_eq!(loaded.render_quality, RenderQuality::LowFx);
        assert_eq!(loaded.fps_cap, FpsCap::Cap144);
        assert!((loaded.master_volume - 0.42).abs() < 1e-5);
        assert!(!loaded.enable_human_smart_pathing);
        assert!(loaded.enable_offscreen_self_preservation);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn removed_synth_volume_key_does_not_override_master_volume() {
        let dir = unique_temp_dir("no_synth_volume_alias");
        let path = dir.join("settings.toml");
        std::fs::write(&path, "synth_volume = 0.12\n").expect("write settings");
        let loaded = ClientSettings::load_with_env_reader(&path, |_: &str| None);
        assert!(
            (loaded.master_volume - ClientSettings::baseline_defaults().master_volume).abs() < 1e-6,
            "removed synth_volume key must be ignored on normal load"
        );
        std::fs::write(
            &path,
            "fps_cap = \"NotARealFpsCapVariant\"\nsynth_volume = 0.12\n",
        )
        .expect("write partial settings");
        let partial = ClientSettings::load_with_env_reader(&path, |_: &str| None);
        assert!(
            (partial.master_volume - ClientSettings::baseline_defaults().master_volume).abs()
                < 1e-6,
            "removed synth_volume key must be ignored on partial TOML recovery"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w14_wasd_camera_preset_applied_without_bindings_table() {
        let dir = unique_temp_dir("wasd_preset");
        let path = dir.join("settings.toml");
        std::fs::write(&path, "camera_preset = \"WasdCamera\"\n").expect("write preset");

        let loaded = ClientSettings::load_with_env_reader(&path, |_: &str| None);
        assert_eq!(loaded.camera_preset, ControlsPreset::WasdCamera);
        assert_eq!(loaded.keybinds.camera_preset, ControlsPreset::WasdCamera);
        let pan_up = loaded.keybinds.pair(KeyAction::CameraPanUp);
        assert!(
            pan_up.primary.key == KeyCode::W
                || pan_up.secondary.is_some_and(|s| s.key == KeyCode::W),
            "WasdCamera preset must bind W to CameraPanUp when [keybinds.bindings] is omitted"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w14_atomic_save_leaves_no_temp_files_and_roundtrips() {
        let dir = unique_temp_dir("atomic_save");
        let path = dir.join("settings.toml");
        let mut settings = ClientSettings::baseline_defaults();
        settings.callsign = String::from("AtomicTester");
        settings.master_volume = 0.33;
        settings
            .save_to_path_checked(&path)
            .expect("atomic save succeeds");

        let files: Vec<String> = std::fs::read_dir(&dir)
            .expect("read dir")
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        assert_eq!(files, vec![String::from("settings.toml")]);

        let reloaded = ClientSettings::load_with_env_reader(&path, |_: &str| None);
        assert_eq!(reloaded.callsign, "AtomicTester");
        assert!((reloaded.master_volume - 0.33).abs() < 1e-5);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w15_desktop_settings_roundtrip_partial_fallback_and_skirmish_zero_credits() {
        let dir = unique_temp_dir("w15_settings");
        let path = dir.join("settings.toml");
        let mut s = ClientSettings::baseline_defaults();
        assert!(s.always_show_hp);
        assert!(s.minimap_ally_colors);
        assert!(s.double_click_attack_move);
        assert!(!s.enable_stance_cycle_hotkey);
        s.display_mode = DisplayMode::Borderless;
        s.ui_scale = 1.25;
        s.vsync = false;
        s.show_fps = true;
        s.always_show_hp = false;
        s.show_hp_changes = false;
        s.show_unit_waypoints = false;
        s.minimap_ally_colors = false;
        s.interface_volume = 0.62;
        s.scroll_speed = 2.4;
        s.edge_scroll_speed = 1.8;
        s.show_war_log = false;
        s.show_player_chat = false;
        s.mouse_orders = MouseOrdersMode::LeftActionRightSelect;
        s.mouse_placement = MousePlacementMode::LeftCancelRightApply;
        s.quick_rally = false;
        s.double_click_attack_move = false;
        s.enable_stance_cycle_hotkey = true;
        s.sp_unit_cap = 2_500;
        s.mp_unit_cap = 400;
        s.save_to_path_checked(&path).expect("save w15 settings");

        let loaded = ClientSettings::load_from_path(&path);
        assert_eq!(loaded.display_mode, DisplayMode::Borderless);
        assert!((loaded.ui_scale - 1.25).abs() < 1e-5);
        assert!(!loaded.vsync);
        assert!(loaded.show_fps);
        assert!(!loaded.always_show_hp);
        assert!(!loaded.show_hp_changes);
        assert!(!loaded.show_unit_waypoints);
        assert!(!loaded.minimap_ally_colors);
        assert!((loaded.interface_volume - 0.62).abs() < 1e-5);
        assert!((loaded.scroll_speed - 2.4).abs() < 1e-5);
        assert!((loaded.edge_scroll_speed - 1.8).abs() < 1e-5);
        assert!(!loaded.show_war_log);
        assert!(!loaded.show_player_chat);
        assert_eq!(loaded.mouse_orders, MouseOrdersMode::LeftActionRightSelect);
        assert_eq!(
            loaded.mouse_placement,
            MousePlacementMode::LeftCancelRightApply
        );
        assert!(!loaded.quick_rally);
        assert!(!loaded.double_click_attack_move);
        assert!(loaded.enable_stance_cycle_hotkey);
        assert_eq!(loaded.sp_unit_cap, 2_500);
        assert_eq!(loaded.mp_unit_cap, 400);

        // Partial TOML fallback + NaN/out-of-range sanitization
        std::fs::write(
            &path,
            r#"
fps_cap = "BogusVariant"
display_mode = "Fullscreen"
ui_scale = 9.0
interface_volume = nan
scroll_speed = 0.01
edge_scroll_speed = 99.0
show_fps = true
always_show_hp = true
mouse_orders = "LeftSelectRightAction"
sp_unit_cap = 3000
mp_unit_cap = 500
"#,
        )
        .expect("write partial w15 toml");
        let fallback = ClientSettings::load_with_env_reader(&path, |_: &str| None);
        assert_eq!(fallback.display_mode, DisplayMode::Fullscreen);
        assert!((fallback.ui_scale - 1.5).abs() < 1e-5);
        assert!((fallback.interface_volume - 0.85).abs() < 1e-5);
        assert!((fallback.scroll_speed - 0.2).abs() < 1e-5);
        assert!((fallback.edge_scroll_speed - 4.0).abs() < 1e-5);
        assert!(fallback.show_fps);
        assert!(fallback.always_show_hp);
        assert_eq!(
            fallback.mouse_orders,
            MouseOrdersMode::LeftSelectRightAction
        );
        assert_eq!(fallback.sp_unit_cap, 3_000);
        assert_eq!(fallback.mp_unit_cap, 500);

        // SkirmishSetupState allows $0 starting credits + StartingUnitsPreset + revealed_map
        let setup = SkirmishSetupState {
            starting_credits: 0,
            starting_units: StartingUnitsPreset::ThreeEngineersNoCc,
            revealed_map: true,
            ..SkirmishSetupState::default()
        };
        let cfg = setup.to_match_config_with_modes("arena", rw_types::BiomeKind::NeonRidge, &[]);
        assert_eq!(cfg.starting_credits, 0);
        assert_eq!(cfg.starting_units, StartingUnitsPreset::ThreeEngineersNoCc);
        assert!(cfg.revealed_map);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w16_partial_toml_fallback_preserves_unbound_primary_and_space_toggles_pause() {
        let dir = unique_temp_dir("w16_partial_kb");
        let path = dir.join("settings.toml");
        std::fs::write(
            &path,
            r#"
fps_cap = "InvalidVariantForcesPartialFallback"

[keybinds]
camera_preset = "WasdCamera"
space_toggles_pause = true
unbound_primary = ["Stop", "CaptureScreenshot", "BogusIgnoredAction"]

[keybinds.bindings]
InvalidActionKey = { primary = { key = "Q", modifiers = { ctrl = false, shift = false, alt = false } } }
"#,
        )
        .expect("write partial keybinds toml");

        let loaded = ClientSettings::load_with_env_reader(&path, |_: &str| None);
        assert!(loaded.keybinds.space_toggles_pause);
        assert!(loaded.keybinds.unbound_primary.contains(&KeyAction::Stop));
        assert!(
            loaded
                .keybinds
                .unbound_primary
                .contains(&KeyAction::CaptureScreenshot)
        );
        assert_eq!(loaded.keybinds.camera_preset, ControlsPreset::WasdCamera);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn assert_modes_fps_cap_and_win_conditions() {
        // 1. MouseOrdersMode, MousePlacementMode, DisplayMode, FpsCap exhaustive checks
        assert_eq!(MouseOrdersMode::ALL.len(), 3);
        assert_eq!(MouseOrdersMode::Auto.label(), "Auto");
        assert_eq!(
            MouseOrdersMode::LeftSelectRightAction.label(),
            "Left Select / Right Action"
        );
        assert_eq!(
            MouseOrdersMode::LeftActionRightSelect.label(),
            "Left Action / Right Select"
        );

        assert_eq!(MousePlacementMode::ALL.len(), 2);
        assert_eq!(
            MousePlacementMode::LeftApplyRightCancel.label(),
            "Left Apply / Right Cancel"
        );
        assert_eq!(
            MousePlacementMode::LeftCancelRightApply.label(),
            "Left Cancel / Right Apply"
        );

        assert_eq!(DisplayMode::ALL.len(), 3);
        assert_eq!(DisplayMode::Windowed.label(), "Windowed");
        assert_eq!(DisplayMode::Borderless.label(), "Borderless");
        assert_eq!(DisplayMode::Fullscreen.label(), "Fullscreen");

        assert_eq!(FpsCap::Cap60.label(), "60 FPS");
        assert_eq!(FpsCap::Cap60.frame_interval_us(), Some(16_667));
        assert_eq!(FpsCap::Cap120.label(), "120 FPS");
        assert_eq!(FpsCap::Cap120.frame_interval_us(), Some(8_333));
        assert_eq!(FpsCap::Cap144.label(), "144 FPS");
        assert_eq!(FpsCap::Cap144.frame_interval_us(), Some(6_944));
        assert_eq!(FpsCap::Uncapped.label(), "Uncapped");
        assert_eq!(FpsCap::Uncapped.frame_interval_us(), None);

        // 2. Victory comes from the rule even for names matching stock modes.
        for (mode, rule, expected) in [
            (
                "standard_skirmish",
                Some("hq_kill"),
                WinCondition::CommandCenterOnly,
            ),
            (
                "standard_skirmish",
                Some("regicide"),
                WinCondition::CommandCenterOnly,
            ),
            (
                "standard_skirmish",
                Some("annihilation"),
                WinCondition::Annihilation,
            ),
            (
                "standard_skirmish",
                Some("luau"),
                WinCondition::CustomScript,
            ),
            (
                "standard_skirmish",
                Some("unknown_rule"),
                WinCondition::AllFactoriesAndBuilders,
            ),
            (
                "core:hq_assassination",
                Some("hq_kill"),
                WinCondition::CommandCenterOnly,
            ),
            ("core:sandbox", Some("luau"), WinCondition::CustomScript),
            ("core:sandbox", None, WinCondition::AllFactoriesAndBuilders),
            (
                "core:hq_assassination",
                None,
                WinCondition::AllFactoriesAndBuilders,
            ),
            (
                "core:income_wars",
                None,
                WinCondition::AllFactoriesAndBuilders,
            ),
        ] {
            assert_eq!(resolve_win_condition(mode, rule), expected);
        }
    }

    #[test]
    fn w17_modes_fps_cap_win_condition_game_mode_preset_and_ai_difficulties() {
        assert_modes_fps_cap_and_win_conditions();

        // 3. `apply_game_mode_preset`, `ai_difficulties_by_player`, `shared_control` propagation
        let mut setup = SkirmishSetupState::default();
        setup.resize_slots(4);
        setup.slots[1].kind = SlotKind::Ai;
        setup.slots[1].difficulty = AiDifficulty::VeryEasy; // 40%
        setup.slots[2].kind = SlotKind::Ai;
        setup.slots[2].team = 2;
        setup.slots[2].difficulty = AiDifficulty::Impossible; // 370%
        setup.shared_control = true;

        let preset = GameModeProto {
            schedule: rw_modding::schema::ModeSchedule::default(),
            code_name: String::from("core:income_wars"),
            display_name: String::from("Income Wars"),
            description: String::from("High economy preset"),
            win_condition: String::from("annihilation"),
            starting_credits: 25_000,
            income_multiplier_pct: 250,
            fog_of_war: true,
            fog_mode: Some(FogMode::Regular),
            nukes_enabled: false,
            max_players: 10,
            tech_level_cap: 4,
            extra_rules: BTreeMap::new(),
            is_sandbox: None,
            allow_nukes: None,
            experimental_wars: None,
            allow_no_hq_start: false,
        };
        setup.apply_game_mode_preset(&preset);
        assert_eq!(setup.game_mode, "income_wars");
        assert_eq!(setup.starting_credits, 25_000);
        assert_eq!(setup.income_multiplier_pct, 250);
        assert_eq!(setup.fog_mode, FogMode::Regular);
        assert!(!setup.nukes_enabled);

        let ai_diffs = setup.ai_difficulties_by_player();
        assert_eq!(ai_diffs.get(&PlayerId(0)), None);
        assert_eq!(ai_diffs.get(&PlayerId(1)), Some(&AiDifficulty::VeryEasy));
        assert_eq!(ai_diffs.get(&PlayerId(2)), Some(&AiDifficulty::Impossible));

        let cfg = setup.to_match_config_with_modes("arena", BiomeKind::NeonRidge, &[preset]);
        assert!(cfg.shared_control);
        assert_eq!(cfg.win_condition, WinCondition::Annihilation);
        assert_eq!(cfg.team_income_multiplier_pct.get(&1), Some(&40));
        assert_eq!(cfg.team_income_multiplier_pct.get(&2), Some(&370));

        // 4. `ClientSettings::ui_scale_factor` sanitizes NaN and out-of-range values
        let mut settings = ClientSettings::baseline_defaults();
        settings.ui_scale = 1.35;
        assert!((settings.ui_scale_factor() - 1.35).abs() < 1e-6);
        settings.ui_scale = 5.0;
        assert!((settings.ui_scale_factor() - 1.5).abs() < 1e-6);
        settings.ui_scale = 0.1;
        assert!((settings.ui_scale_factor() - 0.75).abs() < 1e-6);
        settings.ui_scale = f32::NAN;
        assert!((settings.ui_scale_factor() - 1.0).abs() < 1e-6);
    }
}
