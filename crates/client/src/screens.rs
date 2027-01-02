//! Complete desktop client UI state & all 7 interactive PC screens
//! (with subtle cyberpunk slate & neon accents):
//! Main Menu, Skirmish / Sandbox Setup, Multiplayer Lobby, In-Game HUD,
//! Replays & Saves Browser, Mods Manager, and Tabbed Settings.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use egui::{
    Align2, Color32, CornerRadius, FontId, Key, Order, Pos2, Rect, RichText, Sense, Stroke,
    StrokeKind, Ui, Vec2,
};
use rw_ai::AiDifficulty;
use rw_net::{MatchRulesSync, MatchSave, ReplayFile};
use rw_render::{RenderQuality, RenderSnapshot};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, FogMode, MatchConfig, P2pMode, PlayerControl, PlayerId, PlayerSlot,
    SIM_TICK_HZ, StartingUnitsPreset, TeamId, UnitTypeId,
};

use crate::adapters::{
    DiscoveredLobby, MapCatalog, MapCatalogEntry, ModBridge, MpConnectionPhase, NetBridge,
    ReplayArchive, SmartPathBridge, short_hex, terrain_visual_preview_rgba,
};
use crate::audio::{SfxCue, SynthAudioEngine};
use crate::hud::{draw_in_game_hud, draw_unit_encyclopedia_modal_with_inset};
use crate::input::{
    ControlsPreset, KeyAction, KeybindCategory, KeybindConfig, UnitEncyclopediaCategory,
};
use crate::match_runner::{MatchRunner, WarLogKind};
use crate::paths::ClientPaths;
use crate::state::{
    ClientScreen, ClientSettings, DisplayMode, FpsCap, GameModeKind, LobbyTab, MouseOrdersMode,
    MousePlacementMode, SinglePlayerCategory, SkirmishSetupState, SlotKind, resolve_win_condition,
};
use crate::theme::{
    RW_ACCENT_AMBER, RW_ACCENT_CYAN, RW_ACCENT_EMERALD, RW_ACCENT_RED, RW_BORDER_SLATE,
    RW_PANEL_BG, RW_PANEL_ELEVATED, apply_cyberpunk_theme, biome_accent_color, biome_label,
    draw_corner_brackets, draw_outlined_text, elevated_card_frame, hud_panel_frame, neon_badge,
    rgba8_to_color32, rw_menu_button, rw_menu_panel_frame, rw_tab_button, section_header,
    team_color32, team_shape_glyph,
};

/// Active tab inside the Settings screen.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SettingsTab {
    /// Callsign, camera controls, and general gameplay preferences.
    #[default]
    General,
    /// Render quality and FPS frame cap.
    Graphics,
    /// Audio mixer and sound test.
    Audio,
    /// Camera presets and full rebindable keybinds table.
    Controls,
    /// Unit-order smart-pathing and P2P/Nostr network settings.
    LocalAiNetwork,
}

impl SettingsTab {
    /// All Settings tabs in standard left-to-right order.
    pub const ALL: [Self; 5] = [
        Self::General,
        Self::Graphics,
        Self::Audio,
        Self::Controls,
        Self::LocalAiNetwork,
    ];

    /// Plain-English tab label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Graphics => "Graphics",
            Self::Audio => "Audio",
            Self::Controls => "Controls",
            Self::LocalAiNetwork => "Local AI & Network",
        }
    }
}

/// Discovered `.rwr` replay or `.rws` match-save file displayed in the Replays & Saves Browser.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SavedFileEntry {
    /// Display file name (e.g. `match_2077cafe_t480.rws`).
    pub file_name: String,
    /// Full filesystem path.
    pub path: PathBuf,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Last-modified Unix timestamp in seconds (used for newest-first sorting).
    pub modified_secs: u64,
}

/// Lightweight parsed header metadata for a `.rwr` replay or `.rws` save file.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SavedFileMetadata {
    /// Map ID stored in the file header, if readable.
    pub map_id: Option<String>,
    /// Recorded tick count (or saved tick), if readable.
    pub total_ticks: Option<u64>,
    /// Starting army composition preset, if stored.
    pub starting_units: Option<StartingUnitsPreset>,
    /// Whether the match started with terrain pre-revealed.
    pub revealed_map: Option<bool>,
    /// Optional compatibility or corruption warning badge text.
    pub warning: Option<String>,
}

/// Active tab inside the Title Help & Reference hub modal (`UI-039`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum HelpModalTab {
    /// Interactive searchable unit & weapon encyclopedia.
    #[default]
    UnitReference,
    /// Active controls & shortcuts reference.
    Controls,
    /// Project credits, license & community links.
    CreditsAndLinks,
}

impl HelpModalTab {
    /// All Help hub tabs in display order.
    pub const ALL: [Self; 3] = [Self::UnitReference, Self::Controls, Self::CreditsAndLinks];

    /// Plain-English tab label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::UnitReference => "Unit Reference",
            Self::Controls => "Controls",
            Self::CreditsAndLinks => "Credits & Links",
        }
    }
}

/// Destination intent when prompting to leave an active live match (`UI-003`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LeaveLiveMatchIntent {
    /// Returning from active match to the Main Menu.
    ReturnToMenu,
    /// Exiting the desktop application (window close / Quit).
    QuitApp,
}

/// Unified active-room transition target guarded before tearing down an active room (`UI-005`, `UI-012`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PendingRoomTransition {
    /// Close hosted room while staying on Multiplayer Lobby.
    CloseRoom,
    /// Leave connected guest room while staying on Multiplayer Lobby.
    LeaveRoom,
    /// Leave/close room and return to Main Menu.
    LeaveToMainMenu,
    /// Host closes current room to pick a different map and rehost (`UI-012`).
    ChangeMapAndRehost,
    /// Switch to a validated Direct `rw1:` ticket (`UI-005`).
    SwitchToDirectTicket {
        /// Validated destination room code.
        room_code: String,
        /// Raw `rw1:` ticket string.
        ticket_rw1: String,
        /// Matched local map hash.
        local_map_hash: [u8; 32],
        /// Optional matched map ID hint.
        map_id_hint: Option<String>,
    },
    /// Switch to a validated discovered LAN/Nostr room (`UI-005`).
    SwitchToDiscoveryLobby {
        /// Destination room code.
        room_code: String,
        /// Destination host name.
        host_name: String,
        /// Raw `rw1:` ticket string.
        ticket_rw1: String,
        /// Matched local map hash.
        local_map_hash: [u8; 32],
        /// Map ID advertised by the lobby.
        map_id: String,
        /// Fog mode advertised by the lobby.
        fog_mode: FogMode,
    },
}

/// Resolved effective Survival eligibility from BOTH map scenario metadata and game mode preset (`UI-006`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EffectiveSurvivalInfo {
    /// `true` when either the selected map scenario or the selected game mode activates Survival.
    pub active: bool,
    /// `true` when Survival is forced by map scenario metadata (`map_info.type = survival`).
    pub from_map_scenario: bool,
    /// `true` when the map supplies scripted wave overrides.
    pub has_scripted_waves: bool,
    /// `true` when classic 6-stage wave progression is active.
    pub classic_waves: bool,
    /// Effective survival difficulty offset (`-2..=3`).
    pub difficulty: i8,
}

/// State of the in-game Named Save dialog (`UI-015`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NamedSaveModalState {
    /// Editable save stem (without `.rws` extension).
    pub filename: String,
    /// When `Some`, asks user to confirm overwriting this existing file path.
    pub overwrite_confirm_path: Option<PathBuf>,
    /// Last save error message (allows retry without losing pause state).
    pub error: Option<String>,
    /// Optional leave intent to complete automatically after a successful save (`UI-003`).
    pub leave_after_save: Option<LeaveLiveMatchIntent>,
}

/// Snapshot captured on entering Settings so `Cancel` cleanly discards unsaved changes.
#[derive(Clone, Debug)]
struct SettingsSnapshot {
    settings: ClientSettings,
    keybinds: KeybindConfig,
    nostr_relays_draft: String,
    sp_unit_cap_in_skirmish: u32,
    mp_unit_cap_per_team: u32,
    lobby_tab: LobbyTab,
    slot0_name: Option<String>,
    last_synced_callsign: String,
}

/// Complete desktop client application model (GUI-framework-independent state + `egui` UI driver).
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent orthogonal UI modal, filter, quit, theme, and focus flags"
)]
#[derive(Debug)]
pub struct ClientApp {
    /// Active top-level screen.
    pub screen: ClientScreen,
    /// Standalone asset & OS user-data directories (`mods/`, `maps/`, `settings.toml`, `replays/`, `saves/`, `crashes/`).
    pub paths: ClientPaths,
    /// User graphics, smart-pathing, Nostr, and audio settings.
    pub settings: ClientSettings,
    /// Persistent customizable PC keybind profile with desktop RTS defaults.
    pub keybinds: KeybindConfig,
    /// Skirmish / Sandbox setup configuration.
    pub skirmish: SkirmishSetupState,
    /// Active Serverless Multiplayer Lobby tab.
    pub lobby_tab: LobbyTab,
    /// Active Settings tab.
    pub settings_tab: SettingsTab,
    /// Discovered skirmish maps, with a bundled copy of Hills for recovery.
    pub maps: MapCatalog,
    /// Live TOML + Luau mod & hot-reload bridge.
    pub mods: ModBridge,
    /// Deterministic Smart-Pathing & human micro-assist bridge.
    pub path_bridge: SmartPathBridge,
    /// Serverless P2P Multiplayer lobby & lockstep bridge.
    pub net: NetBridge,
    /// Procedural cyberpunk synth SFX engine.
    pub audio: SynthAudioEngine,
    /// Non-fatal mixer diagnostics from the most recent pack load.
    pub audio_warnings: Vec<String>,
    /// Most recent local map or roster setup error.
    pub launch_error: Option<String>,
    /// Active `60 Hz` match runner (also drives the live animated Main Menu battle!).
    pub runner: MatchRunner,
    /// Replay file path input on the Replays screen.
    pub replay_path_input: String,
    /// Status message displayed on the Replays screen.
    pub replay_status: String,
    /// Whether `replay_status` currently reports an error (rendered in alert red).
    pub replay_status_is_error: bool,
    /// Discovered `.rwr` replay files inside `paths.replays_dir` (newest first).
    pub discovered_replays: Vec<SavedFileEntry>,
    /// Discovered `.rws` match saves inside `paths.saves_dir` (newest first).
    pub discovered_saves: Vec<SavedFileEntry>,
    /// Lightweight parsed metadata keyed by saved/replay file path.
    pub saved_file_meta: BTreeMap<PathBuf, SavedFileMetadata>,
    /// Pending file deletion confirmation `(path, display_name, is_save)`.
    pub confirm_delete_file: Option<(PathBuf, String, bool)>,
    /// Pending confirmation modal before `Disable All` optional mods.
    pub confirm_disable_all_mods: bool,
    /// Pending confirmation modal before leaving an active/hosted Multiplayer room.
    pub confirm_leave_mp_lobby: bool,
    /// Multiplayer unit cap per team (wired distinctly from `skirmish.unit_cap_per_team` = `sp_unit_cap`).
    pub mp_unit_cap_per_team: u32,
    /// Editable comma-separated Nostr relay URLs draft shown in Settings.
    pub nostr_relays_draft: String,
    /// Deferred UI Scale slider draft (committed on drag release / focus loss to prevent mid-drag oscillation).
    pub ui_scale_draft: f32,
    /// Active interactive click-to-rebind target `(action, is_secondary)` in Settings -> Controls.
    pub settings_pending_rebind: Option<(KeyAction, bool)>,
    /// Flag set when the user clicks Quit on the Main Menu.
    pub quit_requested: bool,
    /// Whether the Unit Reference / Help Encyclopedia modal is open from the Main Menu.
    pub show_main_menu_help: bool,
    /// Live search query inside the Main Menu Unit Reference modal.
    pub help_search_query: String,
    /// Active category filter inside the Main Menu Unit Reference modal.
    pub help_category: UnitEncyclopediaCategory,
    /// Currently inspected unit prototype inside the Main Menu Unit Reference modal.
    pub help_selected_unit: Option<UnitTypeId>,
    /// Live search filter in the Mods Manager screen.
    pub mod_search_query: String,
    /// When `true`, Mods Manager shows only enabled mods (plus mandatory `core`).
    pub mod_only_enabled: bool,
    /// Live map search query inside the Skirmish / Sandbox Setup screen.
    pub skirmish_map_search: String,
    /// Live map search query inside the Multiplayer Lobby map picker.
    pub mp_map_search: String,
    // None shows both installed and mod-supplied maps in the room picker.
    mp_mod_maps_only: Option<bool>,
    /// One-shot flag requesting `scroll_to_me` on the selected map row in Skirmish Setup.
    skirmish_scroll_to_selected_map: bool,
    /// Whether the compact searchable map picker drawer is expanded in Multiplayer Lobby.
    mp_map_picker_open: bool,
    /// Selected mod folder name in the Mods Manager details pane.
    selected_mod_folder: Option<String>,
    /// Whether an `egui::TextEdit` held focus on the previous frame (for Escape unfocus gating).
    was_text_edit_focused: bool,
    /// Optional status feedback shown during keybind rebinding in Settings -> Controls.
    settings_rebind_status: Option<String>,
    /// Optional error notice if writing `settings.toml` or validating inputs failed.
    settings_save_status: Option<String>,
    /// Optional positive confirmation toast shown after saving Settings.
    settings_toast: Option<String>,
    /// Saved snapshot captured when opening Settings so `Cancel` can cleanly revert changes.
    settings_snapshot: Option<SettingsSnapshot>,
    /// Tracks the last callsign auto-synced into Skirmish Slot 0 so custom Slot 0 edits are preserved.
    last_synced_callsign: String,
    /// Monotonic match/map lifecycle counter incremented on every match start, switch, rematch,
    /// replay/save load, or return to menu so GPU transient resources reset cleanly (`RND-004`).
    match_generation: u64,
    /// Paused local Skirmish/Sandbox runner retained when returning to Title for `Continue` (`UI-003`).
    pub suspended_local_runner: Option<MatchRunner>,
    /// Pending Title Esc / Window Close quit confirmation (`UI-003`, `UI-009`).
    pub confirm_exit_app: bool,
    /// Pending guard before discarding/leaving an active live match (`UI-003`).
    pub confirm_leave_live_match: Option<LeaveLiveMatchIntent>,
    /// Unified pending transition modal for active multiplayer rooms (`UI-005`, `UI-012`).
    pub pending_room_transition: Option<PendingRoomTransition>,
    /// Pending named kick confirmation `(player_id, display_name)` (`UI-013`).
    pub confirm_kick_player: Option<(PlayerId, String)>,
    /// Active Single Player category rail selection (`UI-019`).
    pub single_player_category: SinglePlayerCategory,
    /// Optional player-count filter in SP map picker (`UI-037`).
    pub sp_player_count_filter: Option<u8>,
    /// Optional biome filter in SP map picker (`UI-037`).
    pub sp_biome_filter: Option<BiomeKind>,
    /// Optional mod pack ID filter when navigated from Mod Details -> View Maps (`UI-040`).
    pub sp_mod_pack_filter: Option<String>,
    /// Mod folder to restore when returning from `View Maps` back to Mod Manager (`UI-040`).
    pub return_to_mod_details: Option<String>,
    /// Active Named Save dialog state (`UI-015`).
    pub named_save_modal: Option<NamedSaveModalState>,
    /// Whether the in-match Load Saved Game browser modal is open (`UI-015`).
    pub in_match_load_modal_open: bool,
    /// Pending confirmation to replace the active match by loading a saved game (`UI-015`).
    pub confirm_load_replace_save: Option<PathBuf>,
    /// Active tab inside the Main Menu Help & Reference hub (`UI-039`).
    pub help_modal_tab: HelpModalTab,
    /// Host pre-room choice: restrict room to core-only vs active mod packs (`UI-038`).
    pub mp_host_core_only: bool,
    /// Stashed `settings.enabled_mods` prior to enabling `mp_host_core_only` so unchecking or
    /// leaving the lobby restores the user's real preference without overwriting `settings.toml`.
    pub mp_host_prior_enabled_mods: Option<Option<Vec<String>>>,
    /// Remaining seconds for the `"Copied!"` badge on the hosted `rw1:` ticket (`UI-036`).
    pub hosted_ticket_copied_ttl: f32,
    /// Pending timed resolution revert `(applied_res, previous_res, remaining_secs)` (`UI-031`).
    pub pending_resolution_revert: Option<([u32; 2], Option<[u32; 2]>, f32)>,
    /// Persistent metadata cache keyed by `(path, size_bytes, modified_secs, registry_hash)` (`UI-016`).
    saved_meta_cache: BTreeMap<(PathBuf, u64, u64, [u8; 32]), SavedFileMetadata>,
    /// Bounded queue of uncached saved/replay files awaiting incremental metadata inspection (`UI-016`).
    pending_meta_inspect: VecDeque<(PathBuf, u64, u64, bool)>,
    /// Monotonic inspection generation so refresh/delete discards superseded metadata work (`UI-016`).
    meta_inspect_generation: u64,
    /// Last mod-reload failure preserved visibly after rollback (`UI-040`).
    pub last_mod_reload_error: Option<String>,
    /// Pause state captured when opening Leave Live Match Guard so `Cancel` restores it (`P2CU-044`).
    pause_before_leave_guard: Option<bool>,
    /// Match generation for which `auto_save_mp_replays` already exported a replay (`P2CU-043`).
    mp_auto_replay_saved_gen: Option<u64>,
}

const fn lobby_tab_for_p2p_mode(mode: P2pMode) -> LobbyTab {
    match mode {
        P2pMode::LanDiscovery => LobbyTab::LanAutoDiscovery,
        P2pMode::NostrP2p => LobbyTab::NostrPublicRelays,
        P2pMode::DirectTicket => LobbyTab::DirectTicket,
    }
}

fn load_weapon_audio(audio: &mut SynthAudioEngine, mods: &ModBridge) -> Vec<String> {
    let warnings = audio.load_mod_weapon_sfx(&mods.weapon_sfx());
    for warning in &warnings {
        tracing::warn!("Weapon sound unavailable: {warning}");
    }
    warnings
}

impl ClientApp {
    /// Initializes the complete desktop client, discovering maps, mods, and OS data paths.
    #[must_use]
    pub fn initialize() -> Self {
        Self::initialize_with_options(true)
    }

    /// Initializes the desktop client with an explicit live audio backend flag.
    #[must_use]
    pub fn initialize_with_options(attach_desktop_audio: bool) -> Self {
        Self::initialize_with_paths(ClientPaths::discover(), attach_desktop_audio)
    }

    /// Initializes the desktop client using explicit [`ClientPaths`] so tests and portable
    /// sandboxes never read or mutate the host user's OS data directory.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn initialize_with_paths(paths: ClientPaths, attach_desktop_audio: bool) -> Self {
        let settings = ClientSettings::load_or_default(&paths.settings_path);
        let mods =
            ModBridge::load_from_dir_with_options(&paths.mods_dir, settings.mod_load_options());
        let mut maps = MapCatalog::load_from_dir(&paths.maps_dir);
        maps.merge_mod_maps(mods.mod_maps());
        let path_bridge = SmartPathBridge::new(
            settings.enable_human_smart_pathing,
            settings.enable_offscreen_self_preservation,
        );
        let first_map = maps
            .get_clamped(0)
            .cloned()
            .unwrap_or_else(crate::adapters::bundled_hills);

        let mut skirmish = SkirmishSetupState {
            unit_cap_per_team: settings.sp_unit_cap,
            ..SkirmishSetupState::default()
        };
        skirmish.configure_slots_for_map(&first_map);
        for slot in &mut skirmish.slots {
            if slot.kind == SlotKind::Ai {
                slot.difficulty = settings.default_ai_difficulty;
            }
        }
        if let Some(first_slot) = skirmish.slots.first_mut()
            && !settings.callsign.trim().is_empty()
        {
            first_slot.name.clone_from(&settings.callsign);
        }

        let mp_unit_cap_per_team = settings.mp_unit_cap;
        let last_synced_callsign = settings.callsign.clone();
        let ui_scale_draft = settings.ui_scale;
        let mut net = NetBridge::new(
            settings.nostr_relays.clone(),
            &first_map,
            mods.registry_hash(),
        );
        net.set_host_max_players(first_map.max_players);
        net.set_callsign(&settings.callsign);
        net.set_local_mods(mods.mod_digest_entries(), mods.registry_hash());
        let mut initial_rules = skirmish_state_to_match_rules(
            &skirmish,
            mods.game_modes(),
            mp_unit_cap_per_team,
            false,
            &net.mp_player_starting_units,
        );
        initial_rules.max_players = net.max_players;
        initial_rules.player_colors = net.mp_player_colors.clone();
        net.set_lobby_rules(initial_rules);

        let mut runner = MatchRunner::start_menu_background(
            &first_map,
            mods.active_registry(),
            settings.render_quality,
        );
        runner.input.keybinds = settings.keybinds.clone();
        runner.input.sync_from_settings(&settings);
        runner.sync_visual_settings(
            settings.always_show_hp,
            settings.show_hp_changes,
            settings.show_unit_waypoints,
        );

        let mut audio = if attach_desktop_audio {
            SynthAudioEngine::with_desktop_backend_all_volumes(
                settings.synth_sfx_enabled,
                settings.master_volume,
                settings.sfx_volume,
                settings.interface_volume,
                settings.music_volume,
            )
        } else {
            let mut silent = SynthAudioEngine::default();
            silent.set_all_volumes(
                settings.synth_sfx_enabled,
                settings.master_volume,
                settings.sfx_volume,
                settings.interface_volume,
                settings.music_volume,
            );
            silent
        };
        let audio_warnings = load_weapon_audio(&mut audio, &mods);
        let nostr_relays_draft = settings.nostr_relays.join(", ");
        let keybinds = settings.keybinds.clone();
        let lobby_tab = lobby_tab_for_p2p_mode(settings.default_p2p_mode);
        let discovered_replays = scan_saved_files(&paths.replays_dir, "rwr");
        let discovered_saves = scan_saved_files(&paths.saves_dir, "rws");
        // P2CU-104: Defer save/replay metadata parsing to bounded `refresh_replays_and_saves`
        // so large archive folders never stall desktop startup.
        let saved_file_meta = BTreeMap::new();
        let selected_mod_folder = mods
            .discovered_mods()
            .first()
            .map(|m| m.folder_name.clone());

        Self {
            screen: ClientScreen::MainMenu,
            paths,
            settings,
            keybinds,
            skirmish,
            lobby_tab,
            settings_tab: SettingsTab::General,
            maps,
            mods,
            path_bridge,
            net,
            audio,
            audio_warnings,
            launch_error: None,
            runner,
            replay_path_input: String::new(),
            replay_status: String::from(
                "Select a saved game (.rws) or replay (.rwr) below, or play the built-in demo replay.",
            ),
            replay_status_is_error: false,
            discovered_replays,
            discovered_saves,
            saved_file_meta,
            confirm_delete_file: None,
            confirm_disable_all_mods: false,
            confirm_leave_mp_lobby: false,
            mp_unit_cap_per_team,
            nostr_relays_draft,
            ui_scale_draft,
            settings_pending_rebind: None,
            quit_requested: false,
            show_main_menu_help: false,
            help_search_query: String::new(),
            help_category: UnitEncyclopediaCategory::All,
            help_selected_unit: None,
            mod_search_query: String::new(),
            mod_only_enabled: false,
            skirmish_map_search: String::new(),
            mp_map_search: String::new(),
            mp_mod_maps_only: None,
            skirmish_scroll_to_selected_map: false,
            mp_map_picker_open: false,
            selected_mod_folder,
            was_text_edit_focused: false,
            settings_rebind_status: None,
            settings_save_status: None,
            settings_toast: None,
            settings_snapshot: None,
            last_synced_callsign,
            match_generation: 0,
            suspended_local_runner: None,
            confirm_exit_app: false,
            confirm_leave_live_match: None,
            pending_room_transition: None,
            confirm_kick_player: None,
            single_player_category: SinglePlayerCategory::Skirmish,
            sp_player_count_filter: None,
            sp_biome_filter: None,
            sp_mod_pack_filter: None,
            return_to_mod_details: None,
            named_save_modal: None,
            in_match_load_modal_open: false,
            confirm_load_replace_save: None,
            help_modal_tab: HelpModalTab::UnitReference,
            mp_host_core_only: false,
            mp_host_prior_enabled_mods: None,
            hosted_ticket_copied_ttl: 0.0,
            pending_resolution_revert: None,
            saved_meta_cache: BTreeMap::new(),
            pending_meta_inspect: VecDeque::new(),
            meta_inspect_generation: 0,
            last_mod_reload_error: None,
            pause_before_leave_guard: None,
            mp_auto_replay_saved_gen: None,
        }
    }

    /// Re-scans `paths.replays_dir` (`.rwr`) and `paths.saves_dir` (`.rws`) sorted newest-first,
    /// serving cached metadata immediately by `(path, size, mtime, registry_hash)` and bounding
    /// synchronous inspection so large directories never stall the UI (`UI-016`).
    pub fn refresh_replays_and_saves(&mut self) {
        const MAX_SYNC_INSPECT: usize = 6;
        self.meta_inspect_generation = self.meta_inspect_generation.wrapping_add(1);
        self.discovered_replays = scan_saved_files(&self.paths.replays_dir, "rwr");
        self.discovered_saves = scan_saved_files(&self.paths.saves_dir, "rws");
        self.saved_file_meta.clear();
        self.pending_meta_inspect.clear();

        let reg = self.mods.active_registry();
        let reg_hash = reg.content_hash;
        let mut sync_budget = MAX_SYNC_INSPECT;

        for (entries, is_save) in [
            (&self.discovered_saves, true),
            (&self.discovered_replays, false),
        ] {
            for entry in entries {
                let cache_key = (
                    entry.path.clone(),
                    entry.size_bytes,
                    entry.modified_secs,
                    reg_hash,
                );
                if let Some(cached) = self.saved_meta_cache.get(&cache_key) {
                    self.saved_file_meta
                        .insert(entry.path.clone(), cached.clone());
                } else if sync_budget > 0 && entry.size_bytes <= 2 * 1024 * 1024 {
                    sync_budget -= 1;
                    let meta = inspect_saved_file_meta(
                        &entry.path,
                        entry.size_bytes,
                        is_save,
                        &self.maps,
                        &reg,
                    );
                    self.saved_meta_cache.insert(cache_key, meta.clone());
                    self.saved_file_meta.insert(entry.path.clone(), meta);
                } else {
                    self.pending_meta_inspect.push_back((
                        entry.path.clone(),
                        entry.size_bytes,
                        entry.modified_secs,
                        is_save,
                    ));
                }
            }
        }
    }

    /// Processes a small bounded batch of queued uncached replay/save metadata inspections per
    /// frame (`<= 4` items) so large archive folders stay responsive (`UI-016`).
    pub fn pump_saved_file_meta_inspection(&mut self, max_items: usize) {
        if self.pending_meta_inspect.is_empty() {
            return;
        }
        let reg = self.mods.active_registry();
        let reg_hash = reg.content_hash;
        for _ in 0..max_items.max(1) {
            let Some((path, size_bytes, modified_secs, is_save)) =
                self.pending_meta_inspect.pop_front()
            else {
                break;
            };
            let still_listed = if is_save {
                self.discovered_saves.iter().any(|e| e.path == path)
            } else {
                self.discovered_replays.iter().any(|e| e.path == path)
            };
            if !still_listed {
                continue;
            }
            let cache_key = (path.clone(), size_bytes, modified_secs, reg_hash);
            let meta = if let Some(cached) = self.saved_meta_cache.get(&cache_key) {
                cached.clone()
            } else {
                let inspected =
                    inspect_saved_file_meta(&path, size_bytes, is_save, &self.maps, &reg);
                self.saved_meta_cache.insert(cache_key, inspected.clone());
                inspected
            };
            self.saved_file_meta.insert(path, meta);
        }
    }

    /// Validates Settings inputs (`nostr_relays_draft` `wss://` format), returning parsed relays
    /// on success or a human-readable validation error.
    fn validate_settings_inputs(&self) -> Result<Vec<String>, String> {
        let mut parsed_relays = Vec::new();
        for token in self
            .nostr_relays_draft
            .split([',', '\n'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !token.starts_with("wss://") || token.len() <= "wss://".len() {
                return Err(format!(
                    "Invalid Nostr relay URL '{token}': every relay must start with 'wss://'."
                ));
            }
            parsed_relays.push(token.to_owned());
        }
        Ok(parsed_relays)
    }

    /// Captures a snapshot of persisted settings when opening the Settings screen so `Cancel` can
    /// revert cleanly, including customized single-player and multiplayer unit caps (`UI-008`).
    pub fn capture_settings_snapshot(&mut self) {
        self.nostr_relays_draft = self.settings.nostr_relays.join(", ");
        self.ui_scale_draft = self.settings.ui_scale;
        self.settings_snapshot = Some(SettingsSnapshot {
            settings: self.settings.clone(),
            keybinds: self.keybinds.clone(),
            nostr_relays_draft: self.nostr_relays_draft.clone(),
            sp_unit_cap_in_skirmish: self.skirmish.unit_cap_per_team,
            mp_unit_cap_per_team: self.mp_unit_cap_per_team,
            lobby_tab: self.lobby_tab,
            slot0_name: self.skirmish.slots.first().map(|s| s.name.clone()),
            last_synced_callsign: self.last_synced_callsign.clone(),
        });
        self.settings_toast = None;
        self.settings_save_status = None;
    }

    /// Discards unsaved edits made inside the Settings screen and restores the snapshot captured
    /// on entry, preserving customized SP/MP unit caps and avoiding writing mutated drafts (`UI-008`).
    pub fn cancel_settings_changes(&mut self) {
        if let Some(snap) = self.settings_snapshot.take() {
            self.settings = snap.settings;
            self.keybinds = snap.keybinds;
            self.nostr_relays_draft = snap.nostr_relays_draft;
            self.skirmish.unit_cap_per_team = snap.sp_unit_cap_in_skirmish;
            self.mp_unit_cap_per_team = snap.mp_unit_cap_per_team;
            self.lobby_tab = snap.lobby_tab;
            if let (Some(slot0), Some(orig_name)) =
                (self.skirmish.slots.first_mut(), snap.slot0_name)
            {
                slot0.name = orig_name;
            }
            self.last_synced_callsign = snap.last_synced_callsign;
            self.ui_scale_draft = self.settings.ui_scale;
            self.path_bridge.set_toggles(
                self.settings.enable_human_smart_pathing,
                self.settings.enable_offscreen_self_preservation,
            );
            self.audio.set_all_volumes(
                self.settings.synth_sfx_enabled,
                self.settings.master_volume,
                self.settings.sfx_volume,
                self.settings.interface_volume,
                self.settings.music_volume,
            );
            self.net.set_callsign(&self.settings.callsign);
            self.net
                .set_nostr_relays(self.settings.nostr_relays.clone());
            self.sync_runner_from_settings();
            self.sync_host_lobby_rules();
        }
        self.pending_resolution_revert = None;
        self.settings_pending_rebind = None;
        self.settings_rebind_status = None;
        self.settings_save_status = None;
        self.settings_toast = None;
    }

    /// Resets all user settings, audio volumes, UI scale, camera preset, and keybinds back to
    /// factory defaults (still revertible via `Cancel` until `Save`/`Back` is clicked).
    pub fn reset_all_settings_to_defaults(&mut self) {
        let defaults = ClientSettings::default();
        self.settings = defaults.clone();
        self.keybinds = defaults.keybinds;
        self.nostr_relays_draft = self.settings.nostr_relays.join(", ");
        self.mp_unit_cap_per_team = self.settings.mp_unit_cap;
        self.ui_scale_draft = self.settings.ui_scale;
        self.skirmish.unit_cap_per_team = self.settings.sp_unit_cap;
        self.lobby_tab = lobby_tab_for_p2p_mode(self.settings.default_p2p_mode);
        self.pending_resolution_revert = None;
        self.path_bridge.set_toggles(
            self.settings.enable_human_smart_pathing,
            self.settings.enable_offscreen_self_preservation,
        );
        self.audio.set_all_volumes(
            self.settings.synth_sfx_enabled,
            self.settings.master_volume,
            self.settings.sfx_volume,
            self.settings.interface_volume,
            self.settings.music_volume,
        );
        self.net.set_callsign(&self.settings.callsign);
        self.net
            .set_nostr_relays(self.settings.nostr_relays.clone());
        self.sync_runner_from_settings();
        self.sync_host_lobby_rules();
        self.settings_pending_rebind = None;
        self.settings_rebind_status = None;
        self.settings_save_status = None;
        self.settings_toast = Some(String::from(
            "All settings reset to defaults (click Save to persist or Cancel to revert).",
        ));
    }

    /// Synchronizes all live user preferences (keybinds, camera preset, callsign, Nostr relays,
    /// smart-pathing toggles, audio mixer, mod selection/load order) and persists them to `settings.toml`.
    pub fn flush_settings(&mut self) {
        let _ = self.flush_settings_checked();
    }

    /// Validates, synchronizes, and persists settings, returning `true` if validation & disk save
    /// succeeded. Validates Nostr relays BEFORE writing `settings.toml` so invalid relay input
    /// leaves the on-disk settings file completely untouched (`UI-008`).
    pub fn flush_settings_checked(&mut self) -> bool {
        let parsed_relays = match self.validate_settings_inputs() {
            Ok(relays) => relays,
            Err(err) => {
                self.settings_save_status = Some(err);
                self.settings_toast = None;
                return false;
            }
        };

        self.settings.keybinds = self.keybinds.clone();
        self.settings.camera_preset = self.keybinds.camera_preset;
        self.settings.nostr_relays = parsed_relays;

        self.path_bridge.set_toggles(
            self.settings.enable_human_smart_pathing,
            self.settings.enable_offscreen_self_preservation,
        );

        if self.settings.callsign.trim().is_empty() {
            self.settings.callsign = String::from("Commander");
        }
        // Preserve custom human slot callsigns edited in Skirmish Setup; only overwrite if the
        // active Human slot still held the previously auto-synced callsign (or was empty).
        if let Some(human_slot) = self
            .skirmish
            .slots
            .iter_mut()
            .find(|s| s.kind == SlotKind::Human)
            && (human_slot.name == self.last_synced_callsign || human_slot.name.trim().is_empty())
        {
            human_slot.name.clone_from(&self.settings.callsign);
        }
        self.last_synced_callsign
            .clone_from(&self.settings.callsign);
        self.net.set_callsign(&self.settings.callsign);
        self.net
            .set_nostr_relays(self.settings.nostr_relays.clone());
        self.audio.set_all_volumes(
            self.settings.synth_sfx_enabled,
            self.settings.master_volume,
            self.settings.sfx_volume,
            self.settings.interface_volume,
            self.settings.music_volume,
        );
        self.sync_runner_from_settings();
        match self
            .settings
            .save_to_path_checked(&self.paths.settings_path)
        {
            Ok(()) => {
                self.settings_save_status = None;
                true
            }
            Err(err) => {
                self.settings_save_status = Some(format!("Failed to save settings: {err}"));
                false
            }
        }
    }

    /// Scoped relay-only apply (`UI-008`): validates & persists ONLY `nostr_relays` onto the saved
    /// baseline without committing unrelated unconfirmed Audio/Keybind/Graphics draft edits!
    pub fn apply_nostr_relays_only(&mut self) -> bool {
        let parsed_relays = match self.validate_settings_inputs() {
            Ok(relays) => relays,
            Err(err) => {
                self.settings_save_status = Some(err);
                self.settings_toast = None;
                return false;
            }
        };
        let mut to_persist = self
            .settings_snapshot
            .as_ref()
            .map_or_else(|| self.settings.clone(), |s| s.settings.clone());
        to_persist.nostr_relays.clone_from(&parsed_relays);
        match to_persist.save_to_path_checked(&self.paths.settings_path) {
            Ok(()) => {
                self.settings.nostr_relays.clone_from(&parsed_relays);
                self.net.set_nostr_relays(parsed_relays.clone());
                if let Some(snap) = &mut self.settings_snapshot {
                    snap.settings.nostr_relays.clone_from(&parsed_relays);
                    snap.nostr_relays_draft = parsed_relays.join(", ");
                }
                self.settings_save_status = None;
                self.settings_toast = Some(if parsed_relays.is_empty() {
                    String::from("Cleared Nostr relays (other draft settings unchanged).")
                } else {
                    format!(
                        "Saved {} Nostr relay(s) (other draft settings unchanged).",
                        parsed_relays.len()
                    )
                });
                true
            }
            Err(err) => {
                self.settings_save_status = Some(format!("Failed to save relays: {err}"));
                false
            }
        }
    }

    /// Mirrors live desktop [`ClientSettings`] and [`KeybindConfig`] into the active [`MatchRunner`].
    pub fn sync_runner_from_settings(&mut self) {
        self.runner.input.keybinds = self.keybinds.clone();
        self.runner.input.sync_from_settings(&self.settings);
        self.runner.sync_visual_settings(
            self.settings.always_show_hp,
            self.settings.show_hp_changes,
            self.settings.show_unit_waypoints,
        );
    }

    /// Synchronizes current Multiplayer lobby rules into [`NetBridge`] (using distinct
    /// `mp_unit_cap_per_team` instead of single-player `sp_unit_cap` and isolated
    /// `NetBridge::mp_player_starting_units`) so connected Guests receive live Host rule updates,
    /// preserving the current `lock_teams` toggle and preventing sandbox modes in MP (`[M-12]`, `[M-13]`).
    fn sync_host_lobby_rules(&mut self) {
        let lock_teams = self.net.lobby_rules().lock_teams;
        let mut rules = skirmish_state_to_match_rules(
            &self.skirmish,
            self.mods.game_modes(),
            self.mp_unit_cap_per_team,
            lock_teams,
            &self.net.mp_player_starting_units,
        );
        rules.max_players = self.net.max_players;
        rules.player_colors = self.net.mp_player_colors.clone();
        self.net.set_lobby_rules(rules);
    }

    /// Unifies Skirmish / Sandbox entry, mode switch, and Reset transitions (`UI-007`) so
    /// `launch_as_sandbox` and preset rules (`200k` credits, `2.5x` income, no fog for Sandbox;
    /// standard defaults when returning to Skirmish) always agree with the displayed mode!
    pub fn set_skirmish_sandbox_mode(&mut self, sandbox: bool) {
        self.skirmish.launch_as_sandbox = sandbox;
        if sandbox {
            self.single_player_category = SinglePlayerCategory::Sandbox;
            if let Some(sb_mode) =
                rw_modding::GameModeProto::find(self.mods.game_modes(), "sandbox")
                    .or_else(|| self.mods.game_modes().iter().find(|m| m.rules().is_sandbox))
                    .cloned()
            {
                self.skirmish.apply_game_mode_preset(&sb_mode);
            } else {
                self.skirmish.game_mode = String::from("sandbox");
                self.skirmish.starting_credits = 200_000;
                self.skirmish.income_multiplier_pct = 250;
                self.skirmish.fog_mode = FogMode::None;
                self.skirmish.nukes_enabled = true;
            }
        } else {
            if self.single_player_category == SinglePlayerCategory::Sandbox {
                self.single_player_category = SinglePlayerCategory::Skirmish;
            }
            let current_is_sandbox =
                rw_modding::GameModeProto::find(self.mods.game_modes(), &self.skirmish.game_mode)
                    .is_some_and(|m| m.rules().is_sandbox)
                    || self.skirmish.game_mode == "sandbox";
            if current_is_sandbox {
                if let Some(std_mode) =
                    rw_modding::GameModeProto::find(self.mods.game_modes(), "standard_skirmish")
                        .cloned()
                {
                    self.skirmish.apply_game_mode_preset(&std_mode);
                } else {
                    self.skirmish.game_mode = String::from("standard_skirmish");
                    self.skirmish.starting_credits = 4_000;
                    self.skirmish.income_multiplier_pct = 100;
                    self.skirmish.fog_mode = FogMode::Los;
                    self.skirmish.nukes_enabled = true;
                }
            }
        }
    }

    /// Resolves effective Survival mode once from BOTH the active map's scenario metadata and
    /// the selected game-mode preset (`UI-006`).
    #[must_use]
    pub fn effective_survival_info(&self, is_mp: bool) -> EffectiveSurvivalInfo {
        let map_entry = if is_mp {
            self.active_lobby_map_readonly()
        } else {
            self.maps.get_clamped(self.skirmish.selected_map_idx)
        };
        let scenario = map_entry.and_then(|m| m.map.scenario.as_ref());
        let from_map_scenario = scenario.is_some_and(rw_sim::map::MapScenario::is_survival);
        let has_scripted_waves = scenario.is_some_and(|s| s.survival_waves.is_some());

        let preset_rules = if is_mp {
            let rules = self.net.lobby_rules();
            rules.mode_rules.or_else(|| {
                rw_modding::GameModeProto::find(self.mods.game_modes(), &rules.game_mode_id)
                    .map(rw_modding::GameModeProto::rules)
            })
        } else {
            rw_modding::GameModeProto::find(self.mods.game_modes(), &self.skirmish.game_mode)
                .map(rw_modding::GameModeProto::rules)
        };
        let from_preset = preset_rules.is_some_and(|r| r.is_survival);
        let active = from_map_scenario || from_preset;
        // P2CU-047: In MP Guest view, always read Survival settings from the Host's synced
        // `lobby_rules().mode_rules` instead of leaking local `self.skirmish.survival_*`!
        let (classic_waves, difficulty) = if is_mp {
            if let Some(mr) = preset_rules {
                (mr.survival_classic_waves, mr.survival_difficulty)
            } else {
                (false, 0)
            }
        } else {
            (
                self.skirmish.survival_classic_waves,
                self.skirmish.survival_difficulty,
            )
        };
        EffectiveSurvivalInfo {
            active,
            from_map_scenario,
            has_scripted_waves,
            classic_waves,
            difficulty,
        }
    }

    /// Cleanly leaves or closes any active Multiplayer room and resets `lock_teams`.
    fn leave_mp_lobby_and_reset(&mut self) {
        self.net.close_room();
        self.net.set_lock_teams(false);
        self.sync_host_lobby_rules();
        self.confirm_leave_mp_lobby = false;
    }

    /// Restores any stashed `mp_host_core_only` override when leaving the Multiplayer lobby.
    fn restore_mp_host_core_only_if_active(&mut self) {
        if self.mp_host_core_only {
            self.set_mp_host_core_only(false);
        }
    }

    /// Toggles temporary MP host core-only room mode without overwriting `settings.toml`.
    /// Stashes the user's prior `enabled_mods` before enabling and restores it when unchecked.
    pub fn set_mp_host_core_only(&mut self, enabled: bool) {
        if enabled {
            let had_prior = self.mp_host_prior_enabled_mods.is_some();
            if !had_prior {
                self.mp_host_prior_enabled_mods = Some(self.settings.enabled_mods.clone());
            }
            self.mp_host_core_only = true;
            let mut core_opts = self.settings.mod_load_options();
            core_opts.enabled_mods = Some(std::collections::BTreeSet::from([String::from("core")]));
            let ok = self.reload_mods_inner(Some(core_opts), false);
            if ok {
                if let Some(prior) = &self.mp_host_prior_enabled_mods {
                    self.settings.enabled_mods.clone_from(prior);
                }
            } else {
                self.mp_host_core_only = false;
                if !had_prior && let Some(prior) = self.mp_host_prior_enabled_mods.take() {
                    self.settings.enabled_mods = prior;
                }
            }
        } else {
            self.mp_host_core_only = false;
            if let Some(prior) = self.mp_host_prior_enabled_mods.take() {
                self.settings.enabled_mods.clone_from(&prior);
                let opts = self.settings.mod_load_options();
                if !self.reload_mods_inner(Some(opts), false) {
                    // P2CU-108: Preserve backup if reload failed so user's mod set is never lost.
                    self.mp_host_prior_enabled_mods = Some(prior);
                    self.mp_host_core_only = true;
                }
            }
        }
    }

    /// Opens Skirmish Setup filtered to maps provided by `mod_id` and selects the first matching map.
    pub fn open_mod_pack_maps(&mut self, mod_id: String, folder: String) {
        self.return_to_mod_details = Some(folder);
        self.sp_mod_pack_filter = if mod_id == "core" { None } else { Some(mod_id) };
        self.single_player_category = if self.sp_mod_pack_filter.is_some() {
            SinglePlayerCategory::Custom
        } else {
            SinglePlayerCategory::Skirmish
        };
        let first_idx = if let Some(pack_id) = &self.sp_mod_pack_filter {
            self.maps
                .entries
                .iter()
                .position(|entry| map_matches_mod_pack_filter(&entry.id, pack_id))
        } else {
            self.maps.entries.iter().position(|entry| {
                map_matches_sp_category(entry, &self.maps, SinglePlayerCategory::Skirmish)
            })
        };
        if let Some(idx) = first_idx {
            self.skirmish.selected_map_idx = idx;
            self.skirmish_scroll_to_selected_map = true;
            if let Some(entry) = self.maps.entries.get(idx) {
                self.skirmish.configure_slots_for_map(entry);
            }
        }
        self.set_skirmish_sandbox_mode(false);
        self.screen = ClientScreen::SkirmishSetup;
        self.audio.trigger(SfxCue::UiClick);
    }

    /// Clamps map index, slot counts, and active game mode after a mod reload (`#336 #6`).
    fn clamp_skirmish_after_reload(&mut self) {
        if !self.maps.entries.is_empty() {
            self.skirmish.selected_map_idx = self
                .skirmish
                .selected_map_idx
                .min(self.maps.entries.len() - 1);
            if let Some(entry) = self.maps.get_clamped(self.skirmish.selected_map_idx) {
                self.skirmish.configure_slots_for_map(entry);
                self.net.set_host_max_players(entry.max_players);
            }
        }
        let mode_exists = self.skirmish.game_mode == "standard_skirmish"
            || rw_modding::GameModeProto::find(self.mods.game_modes(), &self.skirmish.game_mode)
                .is_some();
        if !mode_exists {
            self.skirmish.game_mode = String::from("standard_skirmish");
        }
        if let Some(sel) = &self.selected_mod_folder {
            let still_present = self
                .mods
                .discovered_mods()
                .iter()
                .any(|m| &m.folder_name == sel);
            if !still_present {
                self.selected_mod_folder = self
                    .mods
                    .discovered_mods()
                    .first()
                    .map(|m| m.folder_name.clone());
            }
        } else {
            self.selected_mod_folder = self
                .mods
                .discovered_mods()
                .first()
                .map(|m| m.folder_name.clone());
        }
    }

    /// Advances the active `60 Hz` simulation (either live match or Main Menu background battle).
    ///
    /// Passes unscaled wall-clock `dt_secs` into `MatchRunner::advance_with_net` so FPS telemetry,
    /// UI timers, and VFX fade at real-time speed while simulation stepping scales cleanly.
    pub fn update_simulation(&mut self, dt_secs: f64) {
        self.net.poll_network_events();
        if let Some(reason) = self.net.take_kicked_reason() {
            self.net.status_message = format!("Kicked from room: {reason}");
            if self.screen == ClientScreen::InGame && self.runner.mode == GameModeKind::Multiplayer
            {
                self.clear_in_game_lifecycle_modals();
                self.reset_menu_background_runner();
                self.screen = ClientScreen::MultiplayerLobby;
            }
            self.audio.trigger(SfxCue::ErrorAlert);
        }
        if self.screen == ClientScreen::MultiplayerLobby
            && let Some((map_id_hint, seed_hint)) = self.net.peek_pending_match_launch()
        {
            self.launch_multiplayer_with_params(map_id_hint.as_deref(), seed_hint);
        }
        if ((self.screen == ClientScreen::InGame && self.runner.mode == GameModeKind::Multiplayer)
            || self.screen == ClientScreen::MultiplayerLobby)
            && !self.net.is_host
            && let Some(resync) = self.net.take_pending_state_resync()
        {
            self.apply_incoming_state_resync(&resync);
        }
        // Only drive lockstep/net tick pumping when actually in an active InGame match (`#336 #2`).
        let net_arg = if self.screen == ClientScreen::InGame {
            Some(&mut self.net)
        } else {
            None
        };
        self.runner.advance_with_net(
            dt_secs,
            self.settings.render_quality,
            &mut self.path_bridge,
            &mut self.audio,
            net_arg,
        );
        if self.screen == ClientScreen::InGame
            && let Some(error) = &self.runner.replay.error
        {
            self.replay_status.clone_from(error);
            self.replay_status_is_error = true;
            self.audio.trigger(SfxCue::ErrorAlert);
            self.clear_in_game_lifecycle_modals();
            self.reset_menu_background_runner();
            self.screen = ClientScreen::Replays;
        }
        // P2CU-043 (`UI-031`): Auto-save a `.rwr` replay once when a Multiplayer match finishes.
        if self.screen == ClientScreen::InGame
            && self.runner.mode == GameModeKind::Multiplayer
            && self.runner.match_outcome.is_some()
            && self.settings.auto_save_mp_replays
            && self.mp_auto_replay_saved_gen != Some(self.match_generation)
        {
            self.mp_auto_replay_saved_gen = Some(self.match_generation);
            self.save_active_match_replay();
        }
        if self.screen == ClientScreen::InGame
            && self.runner.mode == GameModeKind::Multiplayer
            && self.runner.take_return_to_battleroom_requested()
        {
            self.return_to_mp_battleroom(false);
        }
    }

    /// Returns the monotonic match/map lifecycle generation counter (`RND-004`).
    #[must_use]
    pub const fn match_generation(&self) -> u64 {
        self.match_generation
    }

    fn bump_match_generation(&mut self) {
        self.match_generation = self.match_generation.wrapping_add(1);
    }

    /// Returns the smoothly interpolated [`RenderSnapshot`] for the current display frame.
    #[must_use]
    pub fn current_render_snapshot(&self) -> RenderSnapshot {
        self.runner
            .interpolated_snapshot(self.settings.render_quality)
    }

    /// Interpolates the current display frame directly into reusable buffer `out` (`RND-006`).
    pub fn fill_current_render_snapshot(&self, out: &mut RenderSnapshot) {
        self.runner
            .interpolated_snapshot_into(self.settings.render_quality, out);
    }

    /// Diagnostics must distinguish installed content from the recovery map
    /// and menu-only registry used to keep the desktop UI accessible.
    ///
    /// # Errors
    /// Reports the asset root responsible for degraded startup.
    pub fn validate_launch_content(&self) -> Result<(), String> {
        for (key, root) in [
            ("RW_MAPS_DIR", &self.paths.maps_dir),
            ("RW_MODS_DIR", &self.paths.mods_dir),
        ] {
            if let Some(requested) = std::env::var_os(key).filter(|v| !v.is_empty())
                && std::path::Path::new(&requested) != root
            {
                return Err(format!(
                    "{key}={} was not loaded",
                    std::path::Path::new(&requested).display()
                ));
            }
        }
        if let Some(notice) = &self.maps.load_notice {
            return Err(format!(
                "RW_MAPS_DIR={} — {notice}",
                self.paths.maps_dir.display()
            ));
        }
        if self
            .mods
            .mod_pack()
            .is_none_or(|pack| pack.registry.units.is_empty())
        {
            return Err(format!(
                "RW_MODS_DIR={} has no active unit pack",
                self.paths.mods_dir.display()
            ));
        }
        Ok(())
    }

    fn require_match_content(&mut self) -> bool {
        if self.mods.mod_pack().is_some() {
            return true;
        }
        self.screen = ClientScreen::ModManager;
        self.audio.trigger(SfxCue::ErrorAlert);
        self.mods.last_banner = Some(crate::adapters::ModStatusBanner {
            ok: false,
            message: String::from(
                "Cannot start without the unit pack. Restore mods/core and reload.",
            ),
        });
        false
    }

    /// Launches a local Skirmish or Sandbox match using current [`Self::skirmish`] settings,
    /// attaching live `LuauRuntime` hooks (`mods/core/scripts/*.luau`) and `AiCommander` + `MicroAssist`.
    pub fn launch_skirmish(&mut self, sandbox: bool) {
        if !self.require_match_content() {
            return;
        }
        let Some(map_entry) = self
            .maps
            .get_clamped(self.skirmish.selected_map_idx)
            .cloned()
        else {
            return;
        };
        let cfg = self.skirmish.to_match_config_with_modes(
            &map_entry.id,
            map_entry.biome,
            self.mods.game_modes(),
        );
        if cfg.players.is_empty() {
            self.screen = ClientScreen::SkirmishSetup;
            self.launch_error = Some("Open at least one player or computer seat.".to_owned());
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        }
        let seed = cfg.seed;
        let game_mode = cfg.game_mode.clone();
        let mode = if sandbox {
            GameModeKind::Sandbox
        } else {
            GameModeKind::Skirmish
        };
        let game_mode_proto = rw_modding::GameModeProto::find(self.mods.game_modes(), &game_mode);
        let mut runner = MatchRunner::start_match_with_mode(
            &map_entry,
            self.mods.active_registry(),
            cfg,
            mode,
            self.settings.render_quality,
            self.skirmish.nukes_enabled,
            self.skirmish.shared_control,
            game_mode_proto,
        );
        self.launch_error = runner.start_error.clone();
        if self.launch_error.is_some() {
            self.screen = ClientScreen::SkirmishSetup;
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        }
        runner.input.keybinds = self.keybinds.clone();
        runner.input.sync_from_settings(&self.settings);
        runner.sync_visual_settings(
            self.settings.always_show_hp,
            self.settings.show_hp_changes,
            self.settings.show_unit_waypoints,
        );
        runner.attach_mod_sink(self.mods.build_match_mod_sink_for_mode(seed, &game_mode));
        let ai_difficulties = self.skirmish.ai_difficulties_by_player();
        runner.attach_ai_with_difficulties(&ai_difficulties);
        for commander in &mut runner.ai_commanders {
            commander.set_stock_tactics(self.skirmish.stock_ai_tactics);
        }
        self.suspended_local_runner = None;
        self.runner = runner;
        self.bump_match_generation();
        self.net.clear_pending_match_launch();
        self.path_bridge.reset_for_new_match();
        self.screen = ClientScreen::InGame;
        self.audio_warnings = load_weapon_audio(&mut self.audio, &self.mods);
        self.audio.trigger(SfxCue::BuildConfirm);
    }

    /// Centralized Host multiplayer launch validation shared across the primary lobby launch
    /// button, the verified Direct Ticket launch button, and programmatic host start triggers.
    ///
    /// Returns `(active_combatants, same_team_warning, can_start, disabled_tooltip)`.
    #[must_use]
    pub fn host_mp_launch_validation(&self) -> (usize, Option<u8>, bool, &'static str) {
        let active_players = self
            .net
            .roster
            .iter()
            .filter(|e| e.connected && !self.net.is_spectator(e.player))
            .count();
        let distinct_active_teams: std::collections::BTreeSet<u8> = self
            .net
            .roster
            .iter()
            .filter(|e| e.connected && !self.net.is_spectator(e.player))
            .map(|e| e.team)
            .collect();
        let survival_info = self.effective_survival_info(true);
        let is_survival = survival_info.active;
        let has_opposing_side = is_survival || distinct_active_teams.len() >= 2;
        let same_team_warning = (active_players >= 2 && !has_opposing_side)
            .then(|| distinct_active_teams.iter().next().copied())
            .flatten();
        if self.mods.mod_pack().is_none() {
            return (
                active_players,
                same_team_warning,
                false,
                "Restore the unit pack and reload before starting.",
            );
        }
        let has_remote_humans = self.net.roster.iter().any(|e| {
            e.connected && e.player != self.net.local_player_slot && !self.net.is_lobby_ai(e.player)
        });
        let peers_ready = !has_remote_humans || self.net.all_peers_ready();
        let min_combatants = if is_survival { 1 } else { 2 };
        let can_start = active_players >= min_combatants
            && has_opposing_side
            && active_players <= usize::from(self.net.max_players)
            && peers_ready;
        let disabled_tip = if active_players < min_combatants {
            if is_survival {
                "At least 1 active defender (non-spectator) is required for Survival."
            } else {
                "Add at least 1 AI (+ Add AI) or wait for a player to join before starting."
            }
        } else if active_players > usize::from(self.net.max_players) {
            "Active players exceed the room capacity."
        } else if !has_opposing_side {
            "All active players are on the same team — assign at least 2 opposing teams before launching."
        } else {
            "All connected players must click Ready before starting."
        };
        (active_players, same_team_warning, can_start, disabled_tip)
    }

    fn active_lobby_map_readonly(&self) -> Option<&MapCatalogEntry> {
        if let Some(hash) = self.net.active_lobby_map_hash.filter(|h| *h != [0; 32])
            && let Some(found) = self.maps.entries.iter().find(|m| m.content_hash == hash)
        {
            return Some(found);
        }
        if let Some(id) = self.net.active_lobby_map_id.as_deref()
            && let Some(found) = self.maps.entries.iter().find(|m| m.id == id)
        {
            return Some(found);
        }
        self.maps.get_clamped(self.skirmish.selected_map_idx)
    }

    /// Selects an installed or mod map before the room ticket pins its digest.
    /// Invalid choices and connected clients leave the current setup untouched.
    pub fn select_lobby_map(&mut self, index: usize) -> bool {
        if self.net.is_host
            || self.net.is_p2p_connected()
            || self.net.match_active
            || self.net.hosting_in_progress
            || self.net.connecting_in_progress
        {
            return false;
        }
        let Some(map) = self.maps.entries.get(index) else {
            return false;
        };
        self.skirmish.selected_map_idx = index;
        self.skirmish.configure_slots_for_map(map);
        self.net.set_host_max_players(map.max_players);
        self.net.active_lobby_map_id = None;
        self.net.active_lobby_map_hash = None;
        self.net.inspected_ticket = None;
        true
    }

    fn resolve_lobby_map(&mut self, lobby_map_id: Option<&str>) -> Option<MapCatalogEntry> {
        let entry = if let Some(hash) = self.net.active_lobby_map_hash.filter(|h| *h != [0; 32]) {
            self.maps.entries.iter().find(|m| m.content_hash == hash)
        } else if let Some(id) = lobby_map_id {
            self.maps.entries.iter().find(|m| m.id == id)
        } else {
            self.maps.entries.get(self.skirmish.selected_map_idx)
        };
        if entry.is_none() {
            self.net.status_message =
                String::from("The lobby map is missing or differs from the installed copy.");
            self.audio.trigger(SfxCue::ErrorAlert);
        }
        entry.cloned()
    }

    /// Validates Host multiplayer roster & team composition BEFORE broadcasting `StartMatch` so
    /// Host and Guests never split into `MultiplayerLobby` vs `InGame`.
    pub fn try_host_start_multiplayer_match(&mut self, map_id: &str, seed: u64) -> bool {
        if !self.net.is_host || self.net.match_active {
            return false;
        }
        let (_, _, can_start, err_msg) = self.host_mp_launch_validation();
        if !can_start {
            self.net.status_message = String::from(err_msg);
            self.audio.trigger(SfxCue::ErrorAlert);
            return false;
        }
        if self
            .net
            .active_lobby_map_id
            .as_deref()
            .is_some_and(|id| id != map_id)
        {
            self.net.status_message = String::from("Close the room before changing the map");
            return false;
        }
        let Some(map) = self.resolve_lobby_map(Some(map_id)) else {
            return false;
        };
        self.sync_host_lobby_rules();
        self.net.active_lobby_seed = Some(seed);
        self.launch_multiplayer_inner(Some(&map.id), Some(seed), true);
        self.screen == ClientScreen::InGame
    }

    /// Launches a serverless P2P multiplayer match honoring the host lobby's map, seed, synced
    /// rules (`NetBridge::lobby_rules()`), and dynamic `2..=10` player roster so Host and all
    /// Guests simulate identical deterministic state.
    pub fn launch_multiplayer_with_params(
        &mut self,
        lobby_map_id: Option<&str>,
        lobby_seed: Option<u64>,
    ) {
        self.launch_multiplayer_inner(lobby_map_id, lobby_seed, false);
    }

    #[allow(clippy::too_many_lines)]
    fn launch_multiplayer_inner(
        &mut self,
        lobby_map_id: Option<&str>,
        lobby_seed: Option<u64>,
        broadcast_start: bool,
    ) {
        if !self.require_match_content() {
            if !self.net.is_host {
                self.net.clear_pending_match_launch();
            }
            return;
        }
        let Some(map_entry) = self.resolve_lobby_map(lobby_map_id) else {
            if !self.net.is_host {
                self.net.clear_pending_match_launch();
            }
            return;
        };
        let seed = lobby_seed.unwrap_or(self.skirmish.seed);
        let mut ai_difficulties: BTreeMap<PlayerId, AiDifficulty> = BTreeMap::new();
        let mut human_teams = std::collections::BTreeSet::new();
        let mut ai_team_mults: BTreeMap<u8, u16> = BTreeMap::new();
        let mut players: Vec<PlayerSlot> = self
            .net
            .roster
            .iter()
            .filter(|entry| entry.connected)
            .map(|entry| {
                let is_ai = self.net.is_lobby_ai(entry.player);
                let is_spec = self.net.is_spectator(entry.player);
                let control = if is_ai {
                    let diff = self
                        .net
                        .lobby_ai_difficulty(entry.player)
                        .unwrap_or(AiDifficulty::Medium);
                    ai_difficulties.insert(entry.player, diff);
                    let mult = diff.income_multiplier_pct();
                    ai_team_mults
                        .entry(entry.team)
                        .and_modify(|prev| *prev = (*prev).max(mult))
                        .or_insert(mult);
                    PlayerControl::Ai
                } else if is_spec {
                    PlayerControl::Observer
                } else {
                    human_teams.insert(entry.team);
                    PlayerControl::Human
                };
                PlayerSlot {
                    id: entry.player,
                    team: TeamId(entry.team),
                    name: entry.player_name.clone(),
                    control,
                    color_index: self.net.player_color_index(entry.player),
                }
            })
            .collect();
        let launch_rules = self.net.lobby_rules();
        let launch_is_survival = launch_rules.mode_rules.is_some_and(|r| r.is_survival)
            || rw_modding::GameModeProto::find(self.mods.game_modes(), &launch_rules.game_mode_id)
                .is_some_and(|m| m.rules().is_survival)
            || map_entry
                .map
                .scenario
                .as_ref()
                .is_some_and(rw_sim::map::MapScenario::is_survival);
        let min_players_req = if launch_is_survival { 1 } else { 2 };
        let active_non_obs_count = players
            .iter()
            .filter(|p| p.control != PlayerControl::Observer)
            .count();
        if active_non_obs_count < min_players_req {
            let next_msg = if self.net.is_host {
                String::from(if launch_is_survival {
                    "At least 1 active defender is required for Survival."
                } else {
                    "Add at least 1 AI (+ Add AI) or wait for a player to join before starting."
                })
            } else {
                // A0222: Never fabricate synthetic Human + Medium AI seats on an incomplete guest
                // roster; reject/defer launch cleanly until a valid host roster arrives.
                String::from("Waiting for complete multiplayer roster from host before starting.")
            };
            if self.net.is_host || self.net.status_message != next_msg {
                self.net.status_message = next_msg;
                self.audio.trigger(SfxCue::ErrorAlert);
            }
            return;
        }
        players.sort_by_key(|p| p.id);
        let active_non_obs_teams: std::collections::BTreeSet<TeamId> = players
            .iter()
            .filter(|p| p.control != PlayerControl::Observer)
            .map(|p| p.team)
            .collect();
        if self.net.is_host
            && !launch_is_survival
            && active_non_obs_count >= 2
            && active_non_obs_teams.len() < 2
        {
            self.net.status_message = String::from(
                "All active players are on the same team — assign at least 2 opposing teams before launching.",
            );
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        }
        if self.net.is_host && active_non_obs_count > usize::from(self.net.max_players) {
            self.net.status_message = String::from("Active players exceed the room capacity.");
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        }
        if !map_entry.map.spawns.is_empty() && active_non_obs_count > map_entry.map.spawns.len() {
            self.net.status_message = format!(
                "Active player count {} exceeds usable map starts ({}).",
                active_non_obs_count,
                map_entry.map.spawns.len()
            );
            if !self.net.is_host {
                self.net.clear_pending_match_launch();
            }
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        }
        let lockstep_player_ids: Vec<PlayerId> = players
            .iter()
            .filter(|p| p.control != PlayerControl::Ai)
            .map(|p| p.id)
            .collect();

        let mut team_income_multiplier_pct = BTreeMap::new();
        for (team, mult) in ai_team_mults {
            if !human_teams.contains(&team) && mult != 100 {
                team_income_multiplier_pct.insert(team, mult);
            }
        }
        let mut player_income_multiplier_pct = BTreeMap::new();
        for slot in &players {
            match slot.control {
                PlayerControl::Human => {
                    player_income_multiplier_pct.insert(slot.id.0, 100);
                }
                PlayerControl::Ai | PlayerControl::DeterministicAi => {
                    let mult = ai_difficulties
                        .get(&slot.id)
                        .copied()
                        .unwrap_or(AiDifficulty::Medium)
                        .income_multiplier_pct();
                    player_income_multiplier_pct.insert(slot.id.0, mult);
                }
                PlayerControl::Observer => {}
            }
        }

        let local_team = players
            .iter()
            .find(|p| p.id == self.net.local_player_slot)
            .map_or(TeamId(self.net.local_player_slot.0 % 2), |p| p.team);
        let spawn_idx = usize::from(self.net.start_position(self.net.local_player_slot));

        // Read authoritative synced rules from `NetBridge::lobby_rules()` on BOTH Host & Guest (`#336 #3`).
        let rules = self.net.lobby_rules().clone();
        let game_mode = if rules.game_mode_id.trim().is_empty() {
            String::from("standard_skirmish")
        } else {
            rules.game_mode_id.clone()
        };
        let matched = rw_modding::GameModeProto::find(self.mods.game_modes(), &game_mode);
        let matched_rule = matched.map(|m| m.win_condition.as_str());
        let win_condition = resolve_win_condition(&game_mode, matched_rule);
        let effective_fog_mode = self.net.active_lobby_fog_mode.unwrap_or(rules.fog_mode);
        let starting_credits = i32::try_from(rules.starting_credits).unwrap_or(i32::MAX);
        let income_multiplier_pct = u16::try_from(rules.income_multiplier_pct).unwrap_or(u16::MAX);

        let mut cfg = MatchConfig {
            seed,
            map_id: map_entry.id.clone(),
            biome: map_entry.biome,
            tick_hz: SIM_TICK_HZ,
            players,
            nukes_enabled: rules.nukes_enabled,
            starting_credits,
            income_multiplier_pct,
            team_income_multiplier_pct,
            unit_cap_per_team: rules.unit_cap_per_team.max(1),
            win_condition,
            game_mode: game_mode.clone(),
            mode_rules: rules
                .mode_rules
                .or_else(|| matched.map(rw_modding::GameModeProto::rules)),
            fog_mode: Some(effective_fog_mode),
            p2p_mode: Some(self.net.transport_config.mode),
            starting_units: rules.starting_units,
            revealed_map: rules.revealed_map,
            shared_control: rules.shared_control,
            player_income_multiplier_pct,
            player_starting_units: rules.player_starting_units,
            share_opt_out_players: std::collections::BTreeSet::new(),
            elevation_tactics: false,
        };
        cfg.set_fog_mode(effective_fog_mode);
        let mut runner = MatchRunner::start_match_with_mode(
            &map_entry,
            self.mods.active_registry(),
            cfg,
            GameModeKind::Multiplayer,
            self.settings.render_quality,
            rules.nukes_enabled,
            rules.shared_control,
            matched,
        );
        runner.apply_lobby_starts(&self.net);
        if let Some(error) = runner.start_error {
            self.net.status_message = error;
            if !self.net.is_host {
                self.net.clear_pending_match_launch();
            }
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        }
        if broadcast_start && self.net.is_p2p_connected() {
            self.net.send_start_match(seed, map_entry.id.clone());
        }
        self.net
            .ensure_lockstep_session_for_players(&lockstep_player_ids);
        self.net.set_match_active(true);
        runner.input.keybinds = self.keybinds.clone();
        runner.input.sync_from_settings(&self.settings);
        runner.sync_visual_settings(
            self.settings.always_show_hp,
            self.settings.show_hp_changes,
            self.settings.show_unit_waypoints,
        );
        runner.input.local_player = self.net.local_player_slot;
        runner.input.local_team = local_team;
        runner.set_local_observer(self.net.is_spectator(self.net.local_player_slot));
        runner
            .input
            .set_observer_override(runner.is_local_observer());
        runner.local_callsign = Some(self.net.callsign.clone());
        // Center camera over this peer's own starting base (`players.iter().position(...)`, `#336 #12`)
        if let Some(sp) = map_entry
            .map
            .spawns
            .get(spawn_idx)
            .or_else(|| map_entry.map.spawns.first())
        {
            let c = map_entry.map.tile_to_world_center(*sp);
            runner.input.camera.center = [c.x.to_f32(), c.y.to_f32()];
        }
        runner.attach_mod_sink(self.mods.build_match_mod_sink_for_mode(seed, &game_mode));
        runner.attach_ai_with_difficulties(&ai_difficulties);
        // Snap fog smoother BEFORE first snapshot refresh so Guests never leak Frame-1 Host vision (`#336 #12`).
        runner.snap_fog_smoother();
        runner.refresh_snapshot_now(self.settings.render_quality);
        self.suspended_local_runner = None;
        self.runner = runner;
        self.bump_match_generation();
        self.net.clear_pending_match_launch();
        self.path_bridge.reset_for_new_match();
        self.screen = ClientScreen::InGame;
        self.audio_warnings = load_weapon_audio(&mut self.audio, &self.mods);
        self.audio.trigger(SfxCue::BuildConfirm);
    }

    /// Triggers a non-blocking mid-match QUIC reconnect to the last joined Host ticket so the
    /// Host responds with a verified `MatchSave` [`rw_net::NetMessage::StateResyncEpoch`].
    pub fn trigger_mp_reconnect(&mut self) {
        match self.net.start_reconnect_to_last_ticket(
            self.runner.map_hash,
            self.mods.registry_hash(),
            std::time::Duration::from_secs(4),
        ) {
            Ok(()) => {
                // Keep lockstep turn buffering active while mid-match reconnect awaits StateResyncEpoch
                // so future-epoch turns arriving before the snapshot are buffered instead of dropped!
                self.net.set_match_active(true);
                self.runner.reconnecting_mp = true;
                self.runner.can_reconnect_mp = false;
                self.runner.input.toast = Some(crate::input::TacticalToast {
                    text: String::from("Reconnecting to Host — requesting state resync..."),
                    is_smart_flank: true,
                    ttl_secs: 4.0,
                });
                self.audio.trigger(SfxCue::UiClick);
            }
            Err(err) => {
                self.runner.mp_disconnect_banner = Some(format!("Reconnect failed: {err}"));
                self.audio.trigger(SfxCue::ErrorAlert);
            }
        }
    }

    /// Host-only: permanently drops all currently offline multiplayer peers via
    /// [`rw_net::NetMessage::PeerDisconnectedAtTick`] + [`rw_net::LockstepSession::remove_player_from_tick`],
    /// broadcasts a fresh aligned `StateResyncEpoch` to all surviving peers, and resumes the match.
    pub fn trigger_mp_drop_offline_peers(&mut self) {
        if self.runner.mode != GameModeKind::Multiplayer || !self.net.is_host {
            return;
        }
        let offline = self.net.offline_roster_players();
        if offline.is_empty() {
            return;
        }
        let cur_tick = self.runner.world.tick();
        let mut dropped_labels = Vec::with_capacity(offline.len());
        for (pid, name) in offline {
            if self
                .net
                .drop_offline_player_at_tick(pid, cur_tick, "Dropped by Host")
            {
                dropped_labels.push(format!("P{} ({name})", pid.0 + 1));
            }
        }
        if dropped_labels.is_empty() {
            return;
        }

        if self.net.is_p2p_connected() {
            let remaining_players = self.net.active_connected_player_ids();
            self.runner.send_resync_stats(&self.net);
            let save = match self.runner.capture_resync("drop-offline-resync") {
                Ok(s) => s,
                Err(err) => {
                    self.runner.mp_disconnect_banner =
                        Some(format!("Resync snapshot capture failed: {err}"));
                    self.audio.trigger(SfxCue::ErrorAlert);
                    return;
                }
            };
            let authority = rw_net::replay::CommandAuthority::from_recording(&save.replay);
            let delay = self.net.lockstep_session.as_ref().map_or(
                rw_types::DEFAULT_INPUT_DELAY_TICKS,
                rw_net::LockstepSession::input_delay_ticks,
            );
            match save.to_bytes() {
                Ok(save_bytes) => {
                    if let Err(err) = self.net.broadcast_state_resync_to_all_with_authority(
                        cur_tick,
                        save_bytes,
                        remaining_players,
                        delay,
                        authority,
                    ) {
                        self.runner.mp_disconnect_banner =
                            Some(format!("Resync broadcast failed: {err}"));
                        self.audio.trigger(SfxCue::ErrorAlert);
                        return;
                    }
                }
                Err(err) => {
                    self.runner.mp_disconnect_banner =
                        Some(format!("Resync snapshot encoding failed: {err}"));
                    self.audio.trigger(SfxCue::ErrorAlert);
                    return;
                }
            }
        } else {
            self.runner.set_was_p2p_connected(false);
        }

        self.runner.clear_lockstep_resync_state();
        self.runner.mp_disconnect_banner = None;
        self.runner.can_drop_offline_mp = false;
        self.runner.paused = false;
        self.runner.input.toast = Some(crate::input::TacticalToast {
            text: format!(
                "Dropped offline peer(s): {} — match resuming.",
                dropped_labels.join(", ")
            ),
            is_smart_flank: true,
            ttl_secs: 4.5,
        });
        self.audio.trigger(SfxCue::BuildConfirm);
    }

    /// Host-only: hands all currently offline multiplayer human slots to Host-driven Medium AI
    /// commanders, broadcasts a fresh aligned `StateResyncEpoch` to surviving peers, and resumes.
    pub fn trigger_mp_ai_takeover_offline_peers(&mut self) {
        if self.runner.mode != GameModeKind::Multiplayer || !self.net.is_host {
            return;
        }
        let offline = self.net.offline_roster_players();
        if offline.is_empty() {
            return;
        }
        let cur_tick = self.runner.world.tick();
        let difficulty = AiDifficulty::Medium;
        let mut takeover_labels = Vec::with_capacity(offline.len());
        let mut dropped_observer_labels = Vec::new();
        for (pid, name) in offline {
            if self.net.is_spectator(pid) {
                if self
                    .net
                    .drop_offline_player_at_tick(pid, cur_tick, "Observer departed")
                {
                    dropped_observer_labels.push(format!("P{} ({name})", pid.0 + 1));
                }
            } else if self
                .net
                .convert_offline_player_to_ai_at_tick(pid, difficulty, cur_tick)
            {
                let _ = self.runner.attach_ai_takeover_for_player(pid, difficulty);
                takeover_labels.push(format!("P{} ({name})", pid.0 + 1));
            }
        }
        if takeover_labels.is_empty() && dropped_observer_labels.is_empty() {
            return;
        }

        if self.net.is_p2p_connected() {
            let remaining_players = self.net.active_connected_player_ids();
            self.runner.send_resync_stats(&self.net);
            let save = match self.runner.capture_resync("ai-takeover-resync") {
                Ok(s) => s,
                Err(err) => {
                    self.runner.mp_disconnect_banner =
                        Some(format!("Resync snapshot capture failed: {err}"));
                    self.audio.trigger(SfxCue::ErrorAlert);
                    return;
                }
            };
            let authority = rw_net::replay::CommandAuthority::from_recording(&save.replay);
            let delay = self.net.lockstep_session.as_ref().map_or(
                rw_types::DEFAULT_INPUT_DELAY_TICKS,
                rw_net::LockstepSession::input_delay_ticks,
            );
            match save.to_bytes() {
                Ok(save_bytes) => {
                    if let Err(err) = self.net.broadcast_state_resync_to_all_with_authority(
                        cur_tick,
                        save_bytes,
                        remaining_players,
                        delay,
                        authority,
                    ) {
                        self.runner.mp_disconnect_banner =
                            Some(format!("Resync broadcast failed: {err}"));
                        self.audio.trigger(SfxCue::ErrorAlert);
                        return;
                    }
                }
                Err(err) => {
                    self.runner.mp_disconnect_banner =
                        Some(format!("Resync snapshot encoding failed: {err}"));
                    self.audio.trigger(SfxCue::ErrorAlert);
                    return;
                }
            }
        } else {
            self.runner.set_was_p2p_connected(false);
        }

        self.runner.clear_lockstep_resync_state();
        self.runner.mp_disconnect_banner = None;
        self.runner.can_drop_offline_mp = false;
        self.runner.paused = false;
        let toast_text = if takeover_labels.is_empty() {
            format!(
                "Dropped offline observer(s): {} — match resuming.",
                dropped_observer_labels.join(", ")
            )
        } else if dropped_observer_labels.is_empty() {
            format!(
                "AI took over offline peer(s): {} — match resuming.",
                takeover_labels.join(", ")
            )
        } else {
            format!(
                "AI took over {} and dropped observer(s) {} — match resuming.",
                takeover_labels.join(", "),
                dropped_observer_labels.join(", ")
            )
        };
        self.runner.input.toast = Some(crate::input::TacticalToast {
            text: toast_text,
            is_smart_flank: true,
            ttl_secs: 4.5,
        });
        self.audio.trigger(SfxCue::BuildConfirm);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "validates incoming resync envelope, assets, mods, and restores session state"
    )]
    fn apply_incoming_state_resync(&mut self, resync: &crate::adapters::IncomingStateResync) {
        if self.net.is_host {
            return;
        }
        let save = match MatchSave::from_bytes(&resync.save_bytes) {
            Ok(s) => s,
            Err(err) => {
                let msg = format!("State resync decode failed: {err}");
                self.net.status_message.clone_from(&msg);
                self.runner.mp_disconnect_banner = Some(msg);
                self.audio.trigger(SfxCue::ErrorAlert);
                return;
            }
        };
        let map_entry = if save.replay.header.map_hash == [0; 32] {
            self.maps
                .entries
                .iter()
                .find(|m| m.id == save.replay.header.config.map_id)
                .cloned()
        } else {
            self.maps
                .entries
                .iter()
                .find(|m| m.content_hash == save.replay.header.map_hash)
                .cloned()
        };
        let Some(entry) = map_entry else {
            let msg = String::from("State resync failed: matching map not found");
            self.net.status_message.clone_from(&msg);
            self.runner.mp_disconnect_banner = Some(msg);
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        };
        let sink = self.mods.build_match_mod_sink_for_mode(
            save.replay.header.seed,
            &save.replay.header.config.game_mode,
        );
        let reg = self.mods.active_registry();
        if !matches_recording(&save.replay, &reg) {
            let msg = String::from("State resync failed: mod set mismatch");
            self.net.status_message.clone_from(&msg);
            self.runner.mp_disconnect_banner = Some(msg);
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        }
        let authority = rw_net::replay::CommandAuthority::from_recording(&save.replay);
        let resync_mode_proto = rw_modding::GameModeProto::find(
            self.mods.game_modes(),
            &save.replay.header.config.game_mode,
        );
        let joining_from_lobby = self.screen == ClientScreen::MultiplayerLobby
            || self.runner.mode != GameModeKind::Multiplayer;
        let restore_result = if joining_from_lobby {
            MatchRunner::from_match_save_with_mode(
                &save,
                &entry,
                Arc::clone(&reg),
                sink,
                &BTreeMap::new(),
                self.settings.render_quality,
                resync_mode_proto,
            )
            .map(|mut runner| {
                runner.mode = GameModeKind::Multiplayer;
                if self.net.local_player_slot != PlayerId(0) {
                    runner.clear_local_ai_commanders();
                }
                runner.input.local_player = self.net.local_player_slot;
                runner.input.local_team = save
                    .replay
                    .header
                    .config
                    .players
                    .iter()
                    .find(|p| p.id == self.net.local_player_slot)
                    .map_or(TeamId(self.net.local_player_slot.0 % 2), |p| p.team);
                runner.set_local_observer(self.net.is_spectator(self.net.local_player_slot));
                runner.local_callsign = Some(self.net.callsign.clone());
                runner.set_was_p2p_connected(true);
                runner.input.keybinds = self.keybinds.clone();
                runner.input.sync_from_settings(&self.settings);
                runner.sync_visual_settings(
                    self.settings.always_show_hp,
                    self.settings.show_hp_changes,
                    self.settings.show_unit_waypoints,
                );
                runner.snap_fog_smoother();
                runner.refresh_snapshot_now(self.settings.render_quality);
                let restored_tick = runner.world.tick();
                self.runner = runner;
                self.bump_match_generation();
                self.screen = ClientScreen::InGame;
                self.net.clear_pending_match_launch();
                self.audio_warnings = load_weapon_audio(&mut self.audio, &self.mods);
                restored_tick
            })
        } else {
            self.runner.apply_state_resync_with_mode(
                &save,
                &entry,
                &reg,
                sink,
                self.settings.render_quality,
                resync_mode_proto,
            )
        };
        match restore_result {
            Ok(restored_tick) => {
                self.runner
                    .set_local_observer(self.net.is_spectator(self.net.local_player_slot));
                self.runner
                    .input
                    .set_observer_override(self.runner.is_local_observer());
                self.path_bridge.reset_for_new_match();
                self.runner.restore_resync_stats(&mut self.net);
                self.net.apply_local_resync_session_with_authority(
                    resync.resync_epoch,
                    resync.target_tick,
                    &resync.players,
                    resync.input_delay_ticks,
                    authority,
                );
                // Drain pre-resync drop/disconnect notices already superseded by this StateResyncEpoch
                // so `advance_with_net` on the same frame never re-pauses a freshly resynced Guest!
                let _ = self.net.take_pending_dropped_players();
                let _ = self.net.take_disconnect_reason();
                let still_offline = self.net.offline_roster_players_for(&resync.players);
                if still_offline.is_empty() {
                    self.runner.mp_disconnect_banner = None;
                    self.runner.paused = false;
                    self.runner.input.toast = Some(crate::input::TacticalToast {
                        text: format!(
                            "Reconnected and resynced at tick {} (checksum verified).",
                            restored_tick.0
                        ),
                        is_smart_flank: true,
                        ttl_secs: 4.5,
                    });
                } else {
                    let waiting: Vec<String> = still_offline
                        .iter()
                        .map(|(pid, name)| format!("P{} ({name})", pid.0 + 1))
                        .collect();
                    let banner = format!(
                        "Resynced at tick {} — still waiting on offline peer(s): {}",
                        restored_tick.0,
                        waiting.join(", ")
                    );
                    self.runner.paused = true;
                    self.runner.mp_disconnect_banner = Some(banner.clone());
                    self.runner.input.toast = Some(crate::input::TacticalToast {
                        text: banner,
                        is_smart_flank: false,
                        ttl_secs: 6.0,
                    });
                }
                self.audio.trigger(SfxCue::BuildConfirm);
            }
            Err(err) => {
                self.net.status_message.clone_from(&err);
                self.runner.mp_disconnect_banner = Some(err);
                self.audio.trigger(SfxCue::ErrorAlert);
            }
        }
    }

    /// Launches a `.rwr` replay archive into the In-Game Replay Player.
    ///
    /// Matches map `content_hash` strictly before `map_id` and validates active mod registry hash
    /// so replays never silently play on the wrong map or incompatible mod set (`#336 #7`).
    pub fn launch_replay_archive(&mut self, archive: ReplayArchive) {
        if !self.require_match_content() {
            return;
        }
        let file = archive.into_net_replay_file();
        let registry = self.mods.active_registry();
        let local_mod_hash = registry.content_hash;
        if !matches_recording(&file, &registry) {
            self.replay_status = format!(
                "Cannot open replay: mod set mismatch (replay {}, active {}). Enable matching mods in Mods Manager.",
                short_hex(&file.header.mod_registry_hash),
                short_hex(&local_mod_hash)
            );
            self.replay_status_is_error = true;
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        }
        let map_entry = if file.header.map_hash == [0; 32] {
            self.maps
                .entries
                .iter()
                .find(|m| m.id == file.header.config.map_id)
                .cloned()
        } else {
            self.maps
                .entries
                .iter()
                .find(|m| m.content_hash == file.header.map_hash)
                .cloned()
        };
        let Some(entry) = map_entry else {
            self.replay_status = format!(
                "Cannot open replay: required map '{}' (hash {}) is not installed.",
                file.header.config.map_id,
                short_hex(&file.header.map_hash)
            );
            self.replay_status_is_error = true;
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        };
        let mut runner = MatchRunner::start_replay_with_pack(
            &entry,
            registry,
            file,
            self.mods.mod_pack().cloned().map(Arc::new),
            self.settings.render_quality,
        );
        if let Some(error) = &runner.replay.error {
            self.replay_status = format!("Cannot open replay: {error}");
            self.replay_status_is_error = true;
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        }
        self.replay_status_is_error = false;
        runner.input.keybinds = self.keybinds.clone();
        runner.input.sync_from_settings(&self.settings);
        runner.sync_visual_settings(
            self.settings.always_show_hp,
            self.settings.show_hp_changes,
            self.settings.show_unit_waypoints,
        );
        self.runner = runner;
        self.bump_match_generation();
        self.net.clear_pending_match_launch();
        self.path_bridge.reset_for_new_match();
        self.screen = ClientScreen::InGame;
        self.audio_warnings = load_weapon_audio(&mut self.audio, &self.mods);
        self.audio.trigger(SfxCue::UiClick);
    }

    /// Loads a saved `.rws` [`MatchSave`] from `path` and resumes playable simulation cleanly.
    ///
    /// # Errors
    /// Returns an error message if loading, map matching, mod matching, or checksum verification fails.
    pub fn launch_match_save_from_path(&mut self, path: &Path) -> Result<u64, String> {
        self.open_saved_match(path, false)
    }

    /// Opens an editable copy in memory with the original slots, map and victory rule.
    /// Save Game writes a separate checkpoint.
    ///
    /// # Errors
    /// Returns a compatibility or load error without replacing the current runner.
    pub fn edit_sandbox_copy(&mut self, path: &Path) -> Result<u64, String> {
        self.open_saved_match(path, true)
    }

    fn open_saved_match(&mut self, path: &Path, as_copy: bool) -> Result<u64, String> {
        if self.net.match_active {
            return Err(String::from(
                "Leave the multiplayer match before loading a save",
            ));
        }
        if self.mods.mod_pack().is_none() {
            return Err(String::from(
                "Cannot resume without the unit pack. Restore mods/core and reload.",
            ));
        }
        let save = MatchSave::load_from_path(path).map_err(|e| e.to_string())?;
        let registry = self.mods.active_registry();
        let local_mod_hash = registry.content_hash;
        let save_mod_hash = save.replay.header.mod_registry_hash;
        if !matches_recording(&save.replay, &registry) {
            return Err(format!(
                "Mod set mismatch (save {}, active {}). Enable matching mods before resuming.",
                short_hex(&save_mod_hash),
                short_hex(&local_mod_hash)
            ));
        }
        let map_entry = if save.replay.header.map_hash == [0; 32] {
            self.maps
                .entries
                .iter()
                .find(|m| m.id == save.replay.header.config.map_id)
                .cloned()
        } else {
            self.maps
                .entries
                .iter()
                .find(|m| m.content_hash == save.replay.header.map_hash)
                .cloned()
        }
        .ok_or_else(|| {
            format!(
                "Required map '{}' (hash {}) is not installed",
                save.replay.header.config.map_id,
                short_hex(&save.replay.header.map_hash)
            )
        })?;
        let game_mode = save.replay.header.config.game_mode.clone();
        let save_mode_proto = rw_modding::GameModeProto::find(self.mods.game_modes(), &game_mode);
        let sink = self
            .mods
            .build_match_mod_sink_for_mode(save.replay.header.seed, &game_mode);
        let empty_turrets = BTreeMap::new();
        let mut runner = MatchRunner::from_match_save_with_mode_and_sandbox(
            &save,
            &map_entry,
            registry,
            sink,
            &empty_turrets,
            self.settings.render_quality,
            save_mode_proto,
            as_copy,
        )?;
        runner.input.keybinds = self.keybinds.clone();
        runner.input.sync_from_settings(&self.settings);
        runner.sync_visual_settings(
            self.settings.always_show_hp,
            self.settings.show_hp_changes,
            self.settings.show_unit_waypoints,
        );
        runner.validate_saved_ai_commander_states(&save.ai_commander_states)?;
        let restored_ai_difficulties = crate::match_runner::resolve_save_ai_difficulties(&save);
        runner.attach_ai_with_difficulties(&restored_ai_difficulties);
        runner.restore_saved_ai_commander_states(&save.ai_commander_states)?;
        let tick = runner.world.tick().0;
        self.suspended_local_runner = None;
        self.path_bridge.reset_for_new_match();
        self.runner = runner;
        self.bump_match_generation();
        self.screen = ClientScreen::InGame;
        self.audio_warnings = load_weapon_audio(&mut self.audio, &self.mods);
        self.audio.trigger(SfxCue::BuildConfirm);
        Ok(tick)
    }

    /// Replaces the active runner with the animated menu background skirmish.
    fn reset_menu_background_runner(&mut self) {
        if let Some(map_entry) = self.maps.get_clamped(0).cloned() {
            let mut bg = MatchRunner::start_menu_background(
                &map_entry,
                self.mods.active_registry(),
                self.settings.render_quality,
            );
            bg.input.keybinds = self.keybinds.clone();
            bg.input.sync_from_settings(&self.settings);
            bg.sync_visual_settings(
                self.settings.always_show_hp,
                self.settings.show_hp_changes,
                self.settings.show_unit_waypoints,
            );
            self.runner = bg;
            self.bump_match_generation();
        }
    }

    /// Returns `true` when an active live match (not menu background, not completed outcome) is
    /// currently running and leaving/closing must protect against silent session loss (`UI-003`).
    #[must_use]
    pub fn has_active_unsaved_live_match(&self) -> bool {
        self.screen == ClientScreen::InGame
            && !self.runner.is_menu_background
            && self.runner.mode != GameModeKind::Replay
            && self.runner.match_outcome.is_none()
    }

    /// Handles a desktop window close request (`WindowEvent::CloseRequested`, `UI-003`):
    /// returns `true` if safe to exit immediately, or `false` if a leave/quit confirmation guard
    /// has been opened to protect an active live match or suspended `Continue` session.
    pub fn handle_window_close_request(&mut self) -> bool {
        if self.has_active_unsaved_live_match() {
            if matches!(
                self.runner.mode,
                GameModeKind::Skirmish | GameModeKind::Sandbox
            ) {
                self.pause_before_leave_guard
                    .get_or_insert(self.runner.paused);
                self.runner.paused = true;
            }
            self.confirm_leave_live_match = Some(LeaveLiveMatchIntent::QuitApp);
            self.audio.trigger(SfxCue::UiClick);
            return false;
        }
        if self.suspended_local_runner.is_some() {
            self.confirm_exit_app = true;
            self.audio.trigger(SfxCue::UiClick);
            return false;
        }
        true
    }

    /// Suspends an active local Skirmish/Sandbox match in [`Self::suspended_local_runner`] so the
    /// user can return to the Title screen and resume later via `Continue` (`UI-003`).
    pub fn suspend_local_match_to_menu(&mut self) {
        if self.screen == ClientScreen::InGame
            && !self.runner.is_menu_background
            && matches!(
                self.runner.mode,
                GameModeKind::Skirmish | GameModeKind::Sandbox
            )
            && self.runner.match_outcome.is_none()
            && let Some(map_entry) = self.maps.get_clamped(0).cloned()
        {
            let mut bg = MatchRunner::start_menu_background(
                &map_entry,
                self.mods.active_registry(),
                self.settings.render_quality,
            );
            bg.input.keybinds = self.keybinds.clone();
            bg.input.sync_from_settings(&self.settings);
            bg.sync_visual_settings(
                self.settings.always_show_hp,
                self.settings.show_hp_changes,
                self.settings.show_unit_waypoints,
            );
            let mut live = std::mem::replace(&mut self.runner, bg);
            live.cancel_inflight_async_micro();
            live.paused = true;
            live.input.show_pause_menu = false;
            live.input.pause_before_menu = None;
            live.input.external_modal_blocking = false;
            live.input.external_escape_consumed = false;
            self.suspended_local_runner = Some(live);
            self.clear_in_game_lifecycle_modals();
            self.path_bridge.reset_for_new_match();
            self.bump_match_generation();
            self.screen = ClientScreen::MainMenu;
            return;
        }
        self.return_to_main_menu();
    }

    /// Resumes the paused local match saved in [`Self::suspended_local_runner`] (`UI-003`).
    pub fn resume_suspended_local_match(&mut self) -> bool {
        let Some(mut live) = self.suspended_local_runner.take() else {
            return false;
        };
        // P2CU-046: Refuse to resume a suspended match whose registry/map no longer matches the
        // currently loaded mod pack so audio/registry/scripts can never desync.
        let active_hash = self.mods.registry_hash();
        let map_present = self
            .maps
            .entries
            .iter()
            .any(|m| m.content_hash == live.map_hash || live.map_hash == [0; 32]);
        if live.world.registry().content_hash != active_hash || !map_present {
            self.suspended_local_runner = Some(live);
            self.launch_error = Some(String::from(
                "Cannot resume Continue session: active mods or map changed. Restore matching mods or start a new match.",
            ));
            self.audio.trigger(SfxCue::ErrorAlert);
            return false;
        }
        live.input.keybinds = self.keybinds.clone();
        live.input.sync_from_settings(&self.settings);
        live.sync_visual_settings(
            self.settings.always_show_hp,
            self.settings.show_hp_changes,
            self.settings.show_unit_waypoints,
        );
        live.input.show_pause_menu = false;
        live.paused = false;
        self.runner = live;
        self.bump_match_generation();
        self.screen = ClientScreen::InGame;
        self.audio.trigger(SfxCue::BuildConfirm);
        true
    }

    /// Saves the active match to an explicit user-chosen filename stem under `paths.saves_dir`
    /// (`UI-015`). Returns `Ok(saved_path)` or an error string while preserving pause state.
    ///
    /// # Errors
    /// Returns an error if the stem is invalid or filesystem serialization fails.
    pub fn save_active_match_with_name(&mut self, raw_stem: &str) -> Result<PathBuf, String> {
        let sanitized = sanitize_save_stem(raw_stem)?;
        let path = self.paths.saves_dir.join(format!("{sanitized}.rws"));
        let saved_tick = self.runner.save_match_save_to_path(&path, &sanitized)?;
        self.refresh_replays_and_saves();
        let msg = format!("Saved game (tick {saved_tick}): {}", path.display());
        self.replay_status.clone_from(&msg);
        self.replay_status_is_error = false;
        self.runner.input.toast = Some(crate::input::TacticalToast {
            text: msg,
            is_smart_flank: true,
            ttl_secs: 4.0,
        });
        self.audio.trigger(SfxCue::BuildConfirm);
        Ok(path)
    }

    /// Clears all in-game lifecycle modals and pause-guard bookkeeping on every exit from `InGame`
    /// (`P2CU-109`).
    fn clear_in_game_lifecycle_modals(&mut self) {
        self.confirm_leave_live_match = None;
        self.named_save_modal = None;
        self.in_match_load_modal_open = false;
        self.confirm_load_replace_save = None;
        self.pause_before_leave_guard = None;
        self.runner.input.external_modal_blocking = false;
        self.runner.input.external_escape_consumed = false;
    }

    /// Returns cleanly to the Main Menu with its live animated background skirmish.
    pub fn return_to_main_menu(&mut self) {
        self.clear_in_game_lifecycle_modals();
        self.reset_menu_background_runner();
        self.restore_mp_host_core_only_if_active();
        self.screen = ClientScreen::MainMenu;
    }

    /// Returns from a Multiplayer match back to the connected Multiplayer Battleroom without
    /// tearing down P2P links (Host notifies all Guests when `notify_peers` is `true`).
    pub fn return_to_mp_battleroom(&mut self, notify_peers: bool) {
        if (notify_peers && (!self.net.is_host || !self.net.match_active))
            || (!notify_peers && self.net.match_active)
        {
            self.net.status_message = String::from("Only the host can end an active game");
            return;
        }
        if notify_peers {
            self.net.send_return_to_battleroom();
            let _ = self.net.take_return_to_battleroom();
        } else {
            self.net.set_match_active(false);
        }
        self.clear_in_game_lifecycle_modals();
        self.reset_menu_background_runner();
        self.screen = ClientScreen::MultiplayerLobby;
        self.audio.trigger(SfxCue::UiClick);
    }

    /// Quick-saves the active match directly to `<data_dir>/saves/quicksave.rws` (`Ctrl+S`),
    /// logging a War Log entry and HUD toast.
    pub fn quick_save_active_match(&mut self) {
        let path = self.paths.saves_dir.join("quicksave.rws");
        match self.runner.save_match_save_to_path(&path, "quicksave") {
            Ok(saved_tick) => {
                self.refresh_replays_and_saves();
                let msg = format!("Quick saved: saves/quicksave.rws (tick {saved_tick})");
                self.replay_status.clone_from(&msg);
                self.replay_status_is_error = false;
                self.runner.push_war_log(
                    WarLogKind::BuildingComplete,
                    String::from("Quick saved: saves/quicksave.rws"),
                    None,
                );
                self.runner.input.toast = Some(crate::input::TacticalToast {
                    text: msg,
                    is_smart_flank: true,
                    ttl_secs: 3.5,
                });
                self.audio.trigger(SfxCue::BuildConfirm);
            }
            Err(err) => {
                let msg = format!("Quick save failed: {err}");
                self.replay_status.clone_from(&msg);
                self.replay_status_is_error = true;
                self.runner.input.toast = Some(crate::input::TacticalToast {
                    text: msg,
                    is_smart_flank: false,
                    ttl_secs: 4.0,
                });
                self.audio.trigger(SfxCue::ErrorAlert);
            }
        }
    }

    /// Reloads data without replacing script state or publishing incompatible assets.
    pub fn trigger_mod_hot_reload(&mut self) {
        let _ = self.reload_mods_inner(None, false);
    }

    fn reload_mods_inner(
        &mut self,
        options: Option<rw_modding::ModLoadOptions>,
        persist_settings: bool,
    ) -> bool {
        let settings_change = options.is_some();
        if self.net.match_active
            || self.net.is_p2p_connected()
            || self.net.is_host
            || self.net.connecting_in_progress
            || self.net.hosting_in_progress
        {
            self.restore_mod_options();
            self.net.status_message = String::from("Leave the room before changing mods");
            return false;
        }
        let live = !(self.runner.is_menu_background
            || (settings_change
                && matches!(
                    self.screen,
                    ClientScreen::ModManager | ClientScreen::MultiplayerLobby
                )));
        let mut maps = self.maps.clone();
        let mut new_clips = None;
        let mut new_audio_warnings = Vec::new();
        let (status, banner) = self.mods.reload_checked(options, |previous, pack| {
            let (clips, warnings) = self.audio.decode_weapon_sfx(&pack.weapon_sfx);
            new_clips = Some(clips);
            new_audio_warnings = warnings;
            maps.merge_mod_maps(&pack.mod_maps);
            let check_runner = |target: &mut MatchRunner, label: &str| -> Result<(), String> {
                let previous = previous.ok_or("Missing active mod pack")?;
                // A registry transition carries baked data only. Hooks, mode schedules and
                // their name bindings must work unchanged from the start of the recording.
                if previous.runtime_scripts != pack.runtime_scripts
                    || previous.game_modes != pack.game_modes
                {
                    return Err(format!(
                        "Script or game mode changes require ending {label}"
                    ));
                }
                if !maps
                    .entries
                    .iter()
                    .any(|map| map.content_hash == target.map_hash)
                {
                    return Err(format!("The active map for {label} changed or was removed"));
                }
                if previous.registry != pack.registry {
                    target.apply_hot_reload(Arc::new(pack.registry.clone()), None)?;
                    if let Some(sink) = &mut target.mod_sink {
                        sink.bind_names(pack);
                    }
                }
                Ok(())
            };
            if live {
                check_runner(&mut self.runner, "the current match")?;
            }
            // P2CU-046: Keep any suspended Continue match synchronized (or refuse incompatible
            // mod switches while a suspended match is held) so Continue never desyncs!
            if let Some(suspended) = &mut self.suspended_local_runner {
                check_runner(suspended, "the paused Continue match")?;
            }
            Ok(())
        });
        if status == crate::adapters::ReloadStatus::RolledBack {
            self.last_mod_reload_error = Some(banner.message);
            self.restore_mod_options();
            self.audio.trigger(SfxCue::ErrorAlert);
            return false;
        }
        if banner.ok {
            self.last_mod_reload_error = None;
        } else {
            self.last_mod_reload_error = Some(banner.message.clone());
        }
        self.maps = maps;
        // P2CU-104: Invalidate cached save/replay metadata whenever map catalog may have changed.
        self.saved_meta_cache.clear();
        if !live {
            self.reset_menu_background_runner();
        }
        self.clamp_skirmish_after_reload();
        // P2CU-108: Re-sync host lobby rules after clamping any removed mod game modes.
        self.sync_host_lobby_rules();
        self.net
            .set_local_mods(self.mods.mod_digest_entries(), self.mods.registry_hash());
        self.refresh_replays_and_saves();
        if let Some(clips) = new_clips {
            self.audio.install_weapon_sfx(clips);
            self.audio_warnings = new_audio_warnings;
        }
        if settings_change && persist_settings {
            self.flush_settings();
        }
        self.audio.trigger(if banner.ok {
            SfxCue::BuildConfirm
        } else {
            SfxCue::ErrorAlert
        });
        true
    }

    fn restore_mod_options(&mut self) {
        let active = self.mods.load_options();
        self.settings.enabled_mods = active
            .enabled_mods
            .as_ref()
            .map(|ids| ids.iter().cloned().collect());
        self.settings.mod_load_order.clone_from(&active.load_order);
    }

    /// Launches a fresh rematch preserving the active match's map, config, mode, rules, and AI
    /// difficulties (so rematching a loaded `.rws` save uses that save's actual config, not stale Skirmish state!).
    pub fn launch_rematch_from_active_runner(&mut self) {
        if self.runner.mode == GameModeKind::Multiplayer {
            if self.net.is_host {
                self.return_to_mp_battleroom(true);
            }
            return;
        }
        if self.runner.mode == GameModeKind::Replay {
            self.clear_in_game_lifecycle_modals();
            self.runner.restart_replay(self.settings.render_quality);
            self.audio.trigger(SfxCue::UiClick);
            return;
        }
        if !self.require_match_content() {
            return;
        }
        let next_seed = self
            .runner
            .active_match_config()
            .seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let rematch_cfg = self.runner.rematch_config(next_seed);
        let map_id = self.runner.active_map_id().to_owned();
        let map_hash = self.runner.map_hash;
        let map_entry = self
            .maps
            .entries
            .iter()
            .find(|m| {
                if map_hash == [0; 32] {
                    m.id == map_id
                } else {
                    m.content_hash == map_hash
                }
            })
            .cloned();
        let Some(map_entry) = map_entry else {
            self.runner.input.toast = Some(crate::input::TacticalToast {
                text: String::from("Rematch unavailable. The original map is missing or changed."),
                is_smart_flank: false,
                ttl_secs: 4.0,
            });
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        };
        let mode = self.runner.mode;
        let nukes_enabled = self.runner.nukes_enabled;
        let shared_control = self.runner.shared_control;
        let ai_difficulties = self.runner.ai_difficulties().clone();
        let game_mode = rematch_cfg.game_mode.clone();
        let rematch_mode_proto =
            rw_modding::GameModeProto::find(self.mods.game_modes(), &game_mode);
        let mut runner = MatchRunner::start_match_with_mode(
            &map_entry,
            self.mods.active_registry(),
            rematch_cfg,
            mode,
            self.settings.render_quality,
            nukes_enabled,
            shared_control,
            rematch_mode_proto,
        );
        if let Some(error) = runner.start_error {
            self.runner.input.toast = Some(crate::input::TacticalToast {
                text: error,
                is_smart_flank: false,
                ttl_secs: 8.0,
            });
            self.audio.trigger(SfxCue::ErrorAlert);
            return;
        }
        runner.input.keybinds = self.keybinds.clone();
        runner.input.sync_from_settings(&self.settings);
        runner.sync_visual_settings(
            self.settings.always_show_hp,
            self.settings.show_hp_changes,
            self.settings.show_unit_waypoints,
        );
        runner.attach_mod_sink(
            self.mods
                .build_match_mod_sink_for_mode(next_seed, &game_mode),
        );
        let prev_stock_tactics = self.runner.ai_stock_tactics_by_player();
        runner.attach_ai_with_difficulties(&ai_difficulties);
        runner.apply_ai_stock_tactics_by_player(&prev_stock_tactics);
        self.runner = runner;
        self.bump_match_generation();
        self.net.clear_pending_match_launch();
        self.path_bridge.reset_for_new_match();
        self.clear_in_game_lifecycle_modals();
        self.screen = ClientScreen::InGame;
        self.audio_warnings = load_weapon_audio(&mut self.audio, &self.mods);
        self.audio.trigger(SfxCue::BuildConfirm);
    }

    /// Reloads mods after enable/disable or load-order changes in `ModManager` and persists `settings.toml`.
    pub fn apply_mod_settings_and_reload(&mut self) {
        self.mp_host_core_only = false;
        self.mp_host_prior_enabled_mods = None;
        let _ = self.reload_mods_inner(Some(self.settings.mod_load_options()), true);
    }

    /// Saves a real deterministic `.rws` [`MatchSave`] to `<data_dir>/saves/` with unique filename disambiguation.
    pub fn save_active_match_state(&mut self) {
        let seed = self.runner.world.config().seed;
        let tick = self.runner.world.tick().0;
        let stem = format!("match_{seed:x}_t{tick}");
        let result = self
            .runner
            .capture_match_save(&stem)
            .and_then(|save| save.to_bytes().map_err(|e| e.to_string()))
            .and_then(|bytes| {
                rw_net::replay::publish_unique(&self.paths.saves_dir, &stem, "rws", &bytes)
                    .map_err(|e| e.to_string())
            });
        match result {
            Ok(path) => {
                let saved_tick = tick;
                self.refresh_replays_and_saves();
                let msg = format!("Saved game (tick {saved_tick}): {}", path.display());
                self.replay_status.clone_from(&msg);
                self.replay_status_is_error = false;
                self.runner.input.toast = Some(crate::input::TacticalToast {
                    text: msg,
                    is_smart_flank: true,
                    ttl_secs: 4.0,
                });
                self.audio.trigger(SfxCue::BuildConfirm);
            }
            Err(err) => {
                let msg = format!("Save game failed: {err}");
                self.replay_status.clone_from(&msg);
                self.replay_status_is_error = true;
                self.runner.input.toast = Some(crate::input::TacticalToast {
                    text: msg,
                    is_smart_flank: false,
                    ttl_secs: 4.0,
                });
                self.audio.trigger(SfxCue::ErrorAlert);
            }
        }
    }

    /// Saves the currently active match recording to a `.rwr` replay file under `<data_dir>/replays/`.
    pub fn save_active_match_replay(&mut self) {
        let seed = self.runner.world.config().seed;
        let tick = self.runner.world.tick().0;
        let stem = format!("match_{seed:x}_t{tick}");
        let result = self.runner.recording_for_save().and_then(|file| {
            let ticks = file.header.total_ticks;
            let bytes = file.to_bytes().map_err(|err| err.to_string())?;
            rw_net::replay::publish_unique(&self.paths.replays_dir, &stem, "rwr", &bytes)
                .map(|path| (path, ticks))
                .map_err(|err| err.to_string())
        });
        match result {
            Ok((path, recorded_ticks)) => {
                self.replay_path_input = path.display().to_string();
                self.refresh_replays_and_saves();
                let msg = format!("Saved replay ({recorded_ticks} ticks): {}", path.display());
                self.replay_status.clone_from(&msg);
                self.replay_status_is_error = false;
                self.runner.input.toast = Some(crate::input::TacticalToast {
                    text: msg,
                    is_smart_flank: true,
                    ttl_secs: 4.0,
                });
                self.audio.trigger(SfxCue::BuildConfirm);
            }
            Err(err) => {
                let msg = format!("Replay save failed: {err}");
                self.replay_status.clone_from(&msg);
                self.replay_status_is_error = true;
                self.runner.input.toast = Some(crate::input::TacticalToast {
                    text: msg,
                    is_smart_flank: false,
                    ttl_secs: 4.0,
                });
                self.audio.trigger(SfxCue::ErrorAlert);
            }
        }
    }

    /// Draws the active desktop PC UI screen into `root_ui`.
    #[allow(clippy::too_many_lines)]
    pub fn draw_ui(&mut self, root_ui: &mut Ui) {
        let ctx = root_ui.ctx().clone();
        if ctx.theme() != egui::Theme::Dark
            || ctx.style_of(egui::Theme::Dark).visuals.panel_fill != RW_PANEL_BG
        {
            apply_cyberpunk_theme(&ctx);
        }

        // Pump incremental cached metadata inspection (`UI-016`) & transient UI timers.
        let dt_f = ctx.input(|i| i.stable_dt).clamp(0.0, 0.1);
        if self.hosted_ticket_copied_ttl > 0.0 {
            self.hosted_ticket_copied_ttl = (self.hosted_ticket_copied_ttl - dt_f).max(0.0);
        }
        if let Some((_, prev_res, rem)) = &mut self.pending_resolution_revert {
            *rem -= dt_f;
            if *rem <= 0.0 {
                self.settings.window_resolution = *prev_res;
                self.pending_resolution_revert = None;
                self.settings_toast = Some(String::from(
                    "Reverted display resolution after confirmation timeout.",
                ));
            }
        }
        if self.screen == ClientScreen::Replays || self.in_match_load_modal_open {
            self.pump_saved_file_meta_inspection(4);
        }

        // Unified Esc hierarchy across all menus & modals (`UI-009`):
        // capture -> child confirm modal -> parent modal/screen -> Title Quit prompt.
        let text_edit_now = ctx.text_edit_focused();
        let escape_unfocused_text_edit = self.was_text_edit_focused && !text_edit_now;
        let esc_pressed = !text_edit_now
            && !escape_unfocused_text_edit
            && self.settings_pending_rebind.is_none()
            && ctx.input(|i| i.key_pressed(Key::Escape));

        let mut escape_consumed_by_external_modal = false;
        if esc_pressed {
            if self.confirm_load_replace_save.is_some() {
                self.confirm_load_replace_save = None;
                escape_consumed_by_external_modal = true;
                self.audio.trigger(SfxCue::UiClick);
            } else if let Some(modal) = self.named_save_modal.take() {
                if modal.leave_after_save.is_some()
                    && let Some(prev) = self.pause_before_leave_guard.take()
                {
                    self.runner.paused = prev;
                }
                escape_consumed_by_external_modal = true;
                self.audio.trigger(SfxCue::UiClick);
            } else if self.in_match_load_modal_open {
                self.in_match_load_modal_open = false;
                escape_consumed_by_external_modal = true;
                self.audio.trigger(SfxCue::UiClick);
            } else if self.confirm_leave_live_match.is_some() {
                self.confirm_leave_live_match = None;
                if let Some(prev) = self.pause_before_leave_guard.take() {
                    self.runner.paused = prev;
                }
                escape_consumed_by_external_modal = true;
                self.audio.trigger(SfxCue::UiClick);
            } else if self.confirm_exit_app {
                self.confirm_exit_app = false;
                self.audio.trigger(SfxCue::UiClick);
            } else if self.confirm_kick_player.is_some() {
                self.confirm_kick_player = None;
                self.audio.trigger(SfxCue::UiClick);
            } else if self.pending_room_transition.is_some() {
                self.pending_room_transition = None;
                self.confirm_leave_mp_lobby = false;
                self.audio.trigger(SfxCue::UiClick);
            } else if self.confirm_delete_file.is_some() {
                self.confirm_delete_file = None;
                self.audio.trigger(SfxCue::UiClick);
            } else if self.confirm_disable_all_mods {
                self.confirm_disable_all_mods = false;
                self.audio.trigger(SfxCue::UiClick);
            } else if self.confirm_leave_mp_lobby {
                self.confirm_leave_mp_lobby = false;
                self.audio.trigger(SfxCue::UiClick);
            } else if self.screen == ClientScreen::MainMenu {
                if self.show_main_menu_help {
                    self.show_main_menu_help = false;
                } else {
                    self.confirm_exit_app = true;
                }
                self.audio.trigger(SfxCue::UiClick);
            } else if matches!(
                self.screen,
                ClientScreen::SkirmishSetup
                    | ClientScreen::MultiplayerLobby
                    | ClientScreen::Replays
                    | ClientScreen::ModManager
                    | ClientScreen::Settings
            ) {
                match self.screen {
                    ClientScreen::SkirmishSetup => {
                        if let Some(folder) = self.return_to_mod_details.take() {
                            self.sp_mod_pack_filter = None;
                            self.selected_mod_folder = Some(folder);
                            self.screen = ClientScreen::ModManager;
                        } else {
                            self.sp_mod_pack_filter = None;
                            self.screen = ClientScreen::MainMenu;
                        }
                        self.audio.trigger(SfxCue::UiClick);
                    }
                    ClientScreen::MultiplayerLobby => {
                        if self.net.connection_phase().is_in_room() {
                            self.confirm_leave_mp_lobby = true;
                            self.pending_room_transition =
                                Some(PendingRoomTransition::LeaveToMainMenu);
                        } else {
                            self.leave_mp_lobby_and_reset();
                            self.restore_mp_host_core_only_if_active();
                            self.screen = ClientScreen::MainMenu;
                        }
                        self.audio.trigger(SfxCue::UiClick);
                    }
                    ClientScreen::ModManager => {
                        self.mod_search_query.clear();
                        self.mod_only_enabled = false;
                        self.confirm_disable_all_mods = false;
                        self.flush_settings();
                        self.screen = ClientScreen::MainMenu;
                        self.audio.trigger(SfxCue::UiClick);
                    }
                    ClientScreen::Settings => {
                        self.settings_pending_rebind = None;
                        self.pending_resolution_revert = None;
                        self.settings.ui_scale = self.ui_scale_draft.clamp(0.75, 1.50);
                        if self.flush_settings_checked() {
                            self.settings_snapshot = None;
                            self.screen = ClientScreen::MainMenu;
                            self.audio.trigger(SfxCue::UiClick);
                        } else {
                            self.audio.trigger(SfxCue::ErrorAlert);
                        }
                    }
                    _ => {
                        self.screen = ClientScreen::MainMenu;
                        self.audio.trigger(SfxCue::UiClick);
                    }
                }
            }
        }

        match self.screen {
            ClientScreen::MainMenu => self.draw_main_menu(root_ui),
            ClientScreen::SkirmishSetup => self.draw_skirmish_setup(root_ui),
            ClientScreen::MultiplayerLobby => self.draw_multiplayer_lobby(root_ui),
            ClientScreen::InGame => {
                // P2CU-044: Propagate external lifecycle-modal blocking and same-frame Escape
                // consumption into `draw_in_game_hud` so RTS hotkeys and Tab focus never leak!
                self.runner.input.external_modal_blocking =
                    self.confirm_load_replace_save.is_some()
                        || self.named_save_modal.is_some()
                        || self.in_match_load_modal_open
                        || self.confirm_leave_live_match.is_some();
                self.runner.input.external_escape_consumed = escape_consumed_by_external_modal;
                let action = draw_in_game_hud(
                    root_ui,
                    &mut self.runner,
                    &mut self.path_bridge,
                    &self.mods,
                    &mut self.audio,
                    self.settings.edge_scroll_enabled,
                    self.settings.render_quality,
                );
                // Persist in-game Quick Settings / Keybinds / Micro edits back into `ClientSettings`
                // ONLY when actually modified (`action.settings_dirty`) so backward replay scrub or
                // runner resets NEVER overwrite persisted user preferences with defaults!
                self.audio.sync_params();
                self.audio.refresh_backend_status();
                if action.settings_dirty {
                    self.settings.enable_human_smart_pathing =
                        self.path_bridge.enable_human_smart_pathing;
                    self.settings.enable_offscreen_self_preservation =
                        self.path_bridge.enable_offscreen_self_preservation;
                    self.settings.synth_sfx_enabled = self.audio.enabled;
                    self.settings.master_volume = self.audio.master_volume;
                    self.settings.sfx_volume = self.audio.sfx_volume;
                    self.settings.interface_volume = self.audio.interface_volume;
                    self.settings.music_volume = self.audio.music_volume;
                    self.settings.show_fps = self.runner.input.show_fps;
                    self.settings.show_war_log = self.runner.input.show_war_log;
                    self.settings.minimap_ally_colors = self.runner.input.minimap_ally_colors;
                    self.settings.show_map_pings_on_battlefield =
                        self.runner.input.show_map_pings_on_battlefield;
                    self.settings.show_map_pings_on_minimap =
                        self.runner.input.show_map_pings_on_minimap;
                    self.keybinds = self.runner.input.keybinds.clone();
                    self.flush_settings();
                }
                if action.reconnect_mp {
                    self.trigger_mp_reconnect();
                }
                if action.drop_offline_mp {
                    self.trigger_mp_drop_offline_peers();
                }
                if action.ai_takeover_offline_mp {
                    self.trigger_mp_ai_takeover_offline_peers();
                }
                if action.trigger_hot_reload {
                    self.trigger_mod_hot_reload();
                }
                if action.quick_save {
                    self.quick_save_active_match();
                }
                if action.open_named_save {
                    let seed = self.runner.world.config().seed;
                    let tick = self.runner.world.tick().0;
                    self.named_save_modal = Some(NamedSaveModalState {
                        filename: format!("match_{seed:x}_t{tick}"),
                        overwrite_confirm_path: None,
                        error: None,
                        leave_after_save: None,
                    });
                }
                if action.open_in_match_load {
                    self.refresh_replays_and_saves();
                    self.in_match_load_modal_open = true;
                }
                if action.save_match {
                    self.save_active_match_state();
                }
                if action.save_replay {
                    self.save_active_match_replay();
                }
                if action.return_to_battleroom {
                    self.return_to_mp_battleroom(true);
                } else if self.runner.mode == GameModeKind::Multiplayer
                    && self.runner.take_return_to_battleroom_requested()
                {
                    self.return_to_mp_battleroom(false);
                }
                if action.request_guest_rematch && self.runner.mode == GameModeKind::Multiplayer {
                    self.runner
                        .queue_outgoing_chat(false, "Rematch requested — ready for Battleroom.");
                    self.runner.input.toast = Some(crate::input::TacticalToast {
                        text: String::from(
                            "Rematch request sent to Host — waiting for Battleroom return.",
                        ),
                        is_smart_flank: true,
                        ttl_secs: 4.0,
                    });
                }
                if action.leave_mp_room && self.runner.mode == GameModeKind::Multiplayer {
                    self.clear_in_game_lifecycle_modals();
                    self.leave_mp_lobby_and_reset();
                    self.reset_menu_background_runner();
                    if let Some(m) = self
                        .maps
                        .get_clamped(self.skirmish.selected_map_idx)
                        .cloned()
                    {
                        self.net.refresh_discovery(&m, self.mods.registry_hash());
                    }
                    self.net.status_message =
                        String::from("Left multiplayer room — host or join another room below.");
                    self.screen = ClientScreen::MultiplayerLobby;
                }
                if action.rematch {
                    if self.runner.mode == GameModeKind::Multiplayer {
                        // UI-004: Host reuses coordinated Battleroom return preserving map, roster,
                        // and rules while clearing readiness; Guests never disconnect silently!
                        if self.net.is_host {
                            self.return_to_mp_battleroom(true);
                        } else {
                            self.runner.queue_outgoing_chat(
                                false,
                                "Rematch requested — ready for Battleroom.",
                            );
                            self.runner.input.toast = Some(crate::input::TacticalToast {
                                text: String::from(
                                    "Rematch requested — waiting for Host to return to Battleroom.",
                                ),
                                is_smart_flank: true,
                                ttl_secs: 4.0,
                            });
                        }
                    } else {
                        self.suspended_local_runner = None;
                        self.launch_rematch_from_active_runner();
                    }
                }
                if action.return_to_menu {
                    if self.has_active_unsaved_live_match() {
                        if matches!(
                            self.runner.mode,
                            GameModeKind::Skirmish | GameModeKind::Sandbox
                        ) {
                            self.pause_before_leave_guard
                                .get_or_insert(self.runner.paused);
                            self.runner.paused = true;
                        }
                        self.confirm_leave_live_match = Some(LeaveLiveMatchIntent::ReturnToMenu);
                    } else {
                        if self.runner.mode == GameModeKind::Multiplayer {
                            self.leave_mp_lobby_and_reset();
                        }
                        self.return_to_main_menu();
                    }
                }
                // Draw in-game Named Save, In-Match Load, and Leave Live Match guard modals cleanly on top!
                self.draw_in_game_lifecycle_modals(&ctx);
            }
            ClientScreen::Replays => self.draw_replays_screen(root_ui),
            ClientScreen::ModManager => self.draw_mod_manager(root_ui),
            ClientScreen::Settings => self.draw_settings_screen(root_ui),
        }

        // P2CU-048: Render the app-exit confirmation modal at top level so Window Close `X`
        // protects a suspended `Continue` match from ANY non-InGame screen, not just MainMenu!
        if self.confirm_exit_app {
            let prompt = if self.suspended_local_runner.is_some() {
                "You have a paused local match ready to Continue. Quit Rusty Warfare anyway?"
            } else {
                "Exit Rusty Warfare to desktop?"
            };
            if let Some(confirmed) = draw_confirm_modal(
                &ctx,
                "rw_confirm_exit_app",
                "Quit Rusty Warfare?",
                prompt,
                "Quit",
                RW_ACCENT_RED,
            ) {
                self.confirm_exit_app = false;
                if confirmed {
                    self.flush_settings();
                    self.quit_requested = true;
                }
                self.audio.trigger(SfxCue::UiClick);
            }
        }

        if self.screen != ClientScreen::InGame
            && let Some(toast) = crate::app::menu_toast_from_egui_ctx(&ctx)
        {
            draw_non_ingame_menu_toast(&ctx, &toast);
        }

        self.was_text_edit_focused = ctx.text_edit_focused();
    }

    /// Desktop PC Main Menu over the live animated AI battle background.
    #[allow(clippy::too_many_lines)]
    fn draw_main_menu(&mut self, root_ui: &mut Ui) {
        let ctx = root_ui.ctx().clone();
        let screen = ctx.content_rect();
        let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
        let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

        // Clean light vignette so the live AI battle stays vivid and unobstructed
        let bg_painter = ctx.layer_painter(egui::LayerId::new(
            Order::Background,
            egui::Id::unique("rw_menu_vignette"),
        ));
        bg_painter.rect_filled(
            screen,
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(6, 10, 18, 108),
        );

        // Top Centered Classic RW Title Banner with subtle 2px cyberpunk neon underline
        // Compact scaling prevents title / menu / bottom-right status collisions at 768x480 & 640x400!
        let compact = screen.height() <= 500.0;
        let title_y = if compact {
            6.0
        } else {
            (screen.height() * 0.055).clamp(16.0, 44.0)
        };
        let title_size = if compact { 22.0 } else { 36.0 };
        let title_area = egui::Area::new(egui::Id::unique("rw_menu_title_banner"))
            .anchor(Align2::CENTER_TOP, Vec2::new(0.0, title_y))
            .show(&ctx, |ui| {
                ui.vertical_centered(|ui| {
                    let title_resp = ui.label(
                        RichText::new("RUSTY WARFARE")
                            .strong()
                            .size(title_size)
                            .color(text_primary),
                    );
                    let tr = title_resp.rect;
                    ui.painter().line_segment(
                        [
                            Pos2::new(tr.left() + 8.0, tr.bottom() + 2.0),
                            Pos2::new(tr.right() - 8.0, tr.bottom() + 2.0),
                        ],
                        Stroke::new(2.0, RW_ACCENT_CYAN),
                    );
                    ui.add_space(if compact { 2.0 } else { 4.0 });
                    ui.label(
                        RichText::new(format!("v{}", env!("CARGO_PKG_VERSION")))
                            .monospace()
                            .size(if compact { 9.5 } else { 11.0 })
                            .color(text_muted),
                    );
                });
            });

        // Centered Classic RW Vertical Stack of Beveled Buttons (strictly disabled while Help modal is open
        // so Tab+Enter cannot trigger hidden Quit, and sized to clear both title & status strip at 640x400!)
        let menu_w = if compact { 236.0 } else { 274.0 };
        let btn_h = if compact { 24.0 } else { 31.0 };
        let spacing_y = if compact { 3.0 } else { 5.0 };
        let menu_top_y = if compact {
            (title_area.response.rect.max.y + 6.0).clamp(48.0, 64.0)
        } else {
            (title_area.response.rect.max.y + 18.0)
                .max((screen.height() - 328.0) * 0.5)
                .clamp(92.0, 172.0)
        };
        let help_open = self.show_main_menu_help || self.confirm_exit_app;
        let suspended_label = self
            .suspended_local_runner
            .as_ref()
            .map(|r| format!("Continue ({} · {})", r.map_name, r.formatted_match_timer()));
        egui::Area::new(egui::Id::unique("rw_menu_column"))
            .interactable(!help_open)
            .anchor(Align2::CENTER_TOP, Vec2::new(0.0, menu_top_y))
            .show(&ctx, |ui| {
                ui.add_enabled_ui(!help_open, |ui| {
                    let card = rw_menu_panel_frame(RW_ACCENT_CYAN).show(ui, |ui| {
                        ui.set_width(menu_w);
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, spacing_y);
                        let btn_sz = Vec2::new(menu_w - 14.0, btn_h);

                        if let Some(cont_lbl) = &suspended_label
                            && rw_menu_button(ui, cont_lbl, RW_ACCENT_EMERALD, btn_sz)
                                .on_hover_text("Resume paused local session")
                                .clicked()
                        {
                            let _ = self.resume_suspended_local_match();
                        }
                        if rw_menu_button(ui, "Single Player", RW_ACCENT_CYAN, btn_sz)
                            .on_hover_text(
                                "Campaign, Skirmish, Challenge, Survival, Custom & Sandbox",
                            )
                            .clicked()
                        {
                            self.sp_mod_pack_filter = None;
                            self.return_to_mod_details = None;
                            if self.single_player_category == SinglePlayerCategory::Sandbox {
                                self.set_skirmish_sandbox_mode(true);
                            } else {
                                self.set_skirmish_sandbox_mode(false);
                            }
                            self.screen = ClientScreen::SkirmishSetup;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                        if rw_menu_button(ui, "Sandbox", RW_ACCENT_EMERALD, btn_sz).clicked() {
                            self.sp_mod_pack_filter = None;
                            self.return_to_mod_details = None;
                            self.set_skirmish_sandbox_mode(true);
                            self.screen = ClientScreen::SkirmishSetup;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                        if rw_menu_button(ui, "Multiplayer", RW_ACCENT_CYAN, btn_sz).clicked() {
                            // P2CU-113: Clear Sandbox presets before entering Multiplayer Lobby!
                            self.set_skirmish_sandbox_mode(false);
                            self.net.warm_quic_endpoint_async();
                            if !self.net.is_host && !self.net.is_p2p_connected() {
                                self.lobby_tab =
                                    lobby_tab_for_p2p_mode(self.settings.default_p2p_mode);
                            }
                            if let Some(m) = self
                                .maps
                                .get_clamped(self.skirmish.selected_map_idx)
                                .cloned()
                            {
                                self.net.set_host_max_players(m.max_players);
                                self.net.refresh_discovery(&m, self.mods.registry_hash());
                            }
                            self.sync_host_lobby_rules();
                            self.screen = ClientScreen::MultiplayerLobby;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                        if rw_menu_button(ui, "Replays & Saves", RW_ACCENT_AMBER, btn_sz).clicked()
                        {
                            self.refresh_replays_and_saves();
                            self.screen = ClientScreen::Replays;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                        if rw_menu_button(ui, "Mods", RW_ACCENT_CYAN, btn_sz).clicked() {
                            self.screen = ClientScreen::ModManager;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                        if rw_menu_button(ui, "Unit Reference / Help", RW_ACCENT_EMERALD, btn_sz)
                            .clicked()
                        {
                            self.show_main_menu_help = true;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                        if rw_menu_button(ui, "Settings", RW_ACCENT_AMBER, btn_sz).clicked() {
                            self.capture_settings_snapshot();
                            self.settings_pending_rebind = None;
                            self.settings_rebind_status = None;
                            self.screen = ClientScreen::Settings;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                        ui.add_space(if compact { 1.0 } else { 3.0 });
                        if rw_menu_button(ui, "Quit", RW_ACCENT_RED, btn_sz).clicked() {
                            if self.suspended_local_runner.is_some() {
                                self.confirm_exit_app = true;
                            } else {
                                self.flush_settings();
                                self.quit_requested = true;
                            }
                            self.audio.trigger(SfxCue::UiClick);
                        }
                    });
                    let r = card.response.rect;
                    ui.painter().line_segment(
                        [
                            Pos2::new(r.left() + 1.0, r.top() + 1.0),
                            Pos2::new(r.right() - 1.0, r.top() + 1.0),
                        ],
                        Stroke::new(2.0, RW_ACCENT_CYAN),
                    );
                });
            });

        // Minimal Bottom-Right Status Strip (active mods + native AI badge)
        let active_mods = self.mods.loaded_mods().len();
        egui::Area::new(egui::Id::unique("rw_menu_status_strip"))
            .interactable(!help_open)
            .anchor(
                Align2::RIGHT_BOTTOM,
                Vec2::new(
                    if compact { -8.0 } else { -14.0 },
                    if compact { -6.0 } else { -12.0 },
                ),
            )
            .show(&ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 2.0);
                    neon_badge(
                        ui,
                        &format!(
                            "Mods: {active_mods} active ({})",
                            short_hex(&self.mods.registry_hash())
                        ),
                        RW_ACCENT_CYAN,
                    );
                    neon_badge(ui, "Native AI", RW_ACCENT_EMERALD);
                });
            });

        if self.show_main_menu_help {
            self.draw_main_menu_help_hub(&ctx, screen);
        }
    }

    /// Tabbed Help & Reference hub (`Unit Reference | Controls | Credits & Links`, `UI-039`).
    #[allow(clippy::too_many_lines)]
    fn draw_main_menu_help_hub(&mut self, ctx: &egui::Context, screen: Rect) {
        egui::Area::new(egui::Id::unique("rw_main_menu_help_scrim"))
            .order(Order::Foreground)
            .fixed_pos(screen.min)
            .interactable(true)
            .show(ctx, |ui| {
                let (rect, _resp) = ui.allocate_exact_size(screen.size(), Sense::click_and_drag());
                ui.painter().rect_filled(
                    rect,
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(5, 9, 16, 178),
                );
            });

        // Floating top tab bar for Unit Reference / Controls / Credits & Links (`UI-039`)
        let tab_bar = egui::Area::new(egui::Id::unique("rw_main_menu_help_tabs"))
            .order(Order::Foreground)
            .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 10.0))
            .show(ctx, |ui| {
                rw_menu_panel_frame(RW_ACCENT_CYAN).show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                        for tab in HelpModalTab::ALL {
                            if rw_tab_button(
                                ui,
                                tab.label(),
                                self.help_modal_tab == tab,
                                RW_ACCENT_CYAN,
                                Vec2::new(0.0, 24.0),
                            )
                            .clicked()
                            {
                                self.help_modal_tab = tab;
                                self.audio.trigger(SfxCue::UiClick);
                            }
                        }
                        if rw_menu_button(ui, "Close", RW_ACCENT_RED, Vec2::new(64.0, 24.0))
                            .clicked()
                        {
                            self.show_main_menu_help = false;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                    });
                });
            });
        ctx.move_to_top(tab_bar.response.layer_id);

        match self.help_modal_tab {
            HelpModalTab::UnitReference => {
                let reg = self.mods.active_registry();
                draw_unit_encyclopedia_modal_with_inset(
                    ctx,
                    &reg,
                    Some(&self.runner.world),
                    56.0,
                    &mut self.help_search_query,
                    &mut self.help_category,
                    &mut self.help_selected_unit,
                    &mut self.show_main_menu_help,
                    &mut self.audio,
                );
            }
            HelpModalTab::Controls => {
                let card_w = (screen.width() - 48.0).clamp(300.0, 660.0);
                let card_h = (screen.height() - 120.0).clamp(220.0, 480.0);
                let area = egui::Area::new(egui::Id::unique("rw_help_controls_modal"))
                    .order(Order::Foreground)
                    .anchor(Align2::CENTER_CENTER, Vec2::new(0.0, 18.0))
                    .show(ctx, |ui| {
                        rw_menu_panel_frame(RW_ACCENT_CYAN).show(ui, |ui| {
                            ui.set_width(card_w);
                            ui.set_max_height(card_h);
                            section_header(ui, "Active Controls & Shortcuts", RW_ACCENT_CYAN);
                            ui.label(
                                RichText::new(self.keybinds.control_group_hint_summary())
                                    .size(11.5)
                                    .color(RW_ACCENT_AMBER),
                            );
                            ui.add_space(4.0);
                            egui::ScrollArea::vertical()
                                .id_salt("rw_help_controls_scroll")
                                .max_height((card_h - 80.0).max(120.0))
                                .show(ui, |ui| {
                                    for row in self.keybinds.all_doc_rows() {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(row.action.display_name())
                                                    .strong()
                                                    .size(12.0),
                                            );
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    neon_badge(
                                                        ui,
                                                        &self
                                                            .keybinds
                                                            .active_hint_label(row.action),
                                                        RW_ACCENT_CYAN,
                                                    );
                                                },
                                            );
                                        });
                                    }
                                });
                        });
                    });
                ctx.move_to_top(area.response.layer_id);
            }
            HelpModalTab::CreditsAndLinks => {
                let card_w = (screen.width() - 48.0).clamp(300.0, 560.0);
                let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);
                let area = egui::Area::new(egui::Id::unique("rw_help_credits_modal"))
                    .order(Order::Foreground)
                    .anchor(Align2::CENTER_CENTER, Vec2::new(0.0, 18.0))
                    .show(ctx, |ui| {
                        rw_menu_panel_frame(RW_ACCENT_EMERALD).show(ui, |ui| {
                            ui.set_width(card_w);
                            section_header(ui, "Rusty Warfare — Project Credits & Reference", RW_ACCENT_EMERALD);
                            ui.label(
                                RichText::new(format!(
                                    "Version v{} · Deterministic 60 Hz Rust RTS Engine",
                                    env!("CARGO_PKG_VERSION")
                                ))
                                .strong()
                                .size(12.5),
                            );
                            ui.add_space(4.0);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(
                                        "Deterministic real-time strategy engine with fixed-point simulation, serverless QUIC/LAN/Nostr multiplayer, native tactical AI, TOML/Luau modding, and procedural synth audio.",
                                    )
                                    .size(11.5)
                                    .color(text_muted),
                                )
                                .wrap(),
                            );
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(
                                    "Distance Units: 1.0 tile = 20 classic distance units. DPS readouts in Unit Reference reflect theoretical per-mount sustained damage without armor mitigation.",
                                )
                                .size(11.0)
                                .color(RW_ACCENT_AMBER),
                            );
                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                neon_badge(ui, "MIT / Apache-2.0", RW_ACCENT_CYAN);
                                neon_badge(ui, "wgpu + egui", RW_ACCENT_EMERALD);
                                neon_badge(ui, "Deterministic Lockstep", RW_ACCENT_AMBER);
                            });
                        });
                    });
                ctx.move_to_top(area.response.layer_id);
            }
        }
        // P2CU-105: Ensure the Help Hub tab bar stays above Unit Reference / Controls / Credits!
        ctx.move_to_top(tab_bar.response.layer_id);
    }

    /// Renders in-game lifecycle modals (`Named Save`, `In-Match Load`, `Leave Live Match Guard`, `UI-003`/`UI-015`).
    #[allow(clippy::too_many_lines)]
    fn draw_in_game_lifecycle_modals(&mut self, ctx: &egui::Context) {
        let screen = ctx.content_rect();
        let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
        let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

        // 1. Named Save Modal (`UI-015`)
        if let Some(mut modal) = self.named_save_modal.take() {
            let mut keep_open = true;
            let mut trigger_save_now = false;
            egui::Area::new(egui::Id::unique("rw_named_save_scrim"))
                .order(Order::Foreground)
                .fixed_pos(screen.min)
                .interactable(true)
                .show(ctx, |ui| {
                    let (rect, _) = ui.allocate_exact_size(screen.size(), Sense::click_and_drag());
                    ui.painter().rect_filled(
                        rect,
                        CornerRadius::ZERO,
                        Color32::from_rgba_unmultiplied(5, 9, 16, 188),
                    );
                });
            let card_w = (screen.width() - 32.0).clamp(280.0, 420.0);
            let area = egui::Area::new(egui::Id::unique("rw_named_save_modal"))
                .order(Order::Foreground)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    rw_menu_panel_frame(RW_ACCENT_CYAN).show(ui, |ui| {
                        ui.set_width(card_w);
                        section_header(ui, "Save Game", RW_ACCENT_CYAN);
                        if self.runner.mode == GameModeKind::Multiplayer {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(
                                        "Note: Multiplayer matches save a local snapshot; resuming requires Single Player or Replay inspection.",
                                    )
                                    .size(11.0)
                                    .color(RW_ACCENT_AMBER),
                                )
                                .wrap(),
                            );
                            ui.add_space(4.0);
                        }
                        ui.label(RichText::new("Save file name (.rws):").size(11.5).color(text_muted));
                        let edit_resp = ui.add(
                            egui::TextEdit::singleline(&mut modal.filename)
                                .desired_width(card_w - 20.0),
                        );
                        if edit_resp.changed() {
                            modal.overwrite_confirm_path = None;
                            modal.error = None;
                        }
                        if edit_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                            trigger_save_now = true;
                        }
                        if let Some(err) = &modal.error {
                            ui.add_space(4.0);
                            ui.colored_label(RW_ACCENT_RED, err);
                        }
                        if let Some(existing) = &modal.overwrite_confirm_path {
                            ui.add_space(4.0);
                            elevated_card_frame(RW_ACCENT_AMBER).show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(format!(
                                            "'{}' already exists. Click Overwrite to replace it.",
                                            existing
                                                .file_name()
                                                .and_then(|n| n.to_str())
                                                .unwrap_or("save.rws")
                                        ))
                                        .size(11.0)
                                        .color(RW_ACCENT_AMBER),
                                    )
                                    .wrap(),
                                );
                            });
                        }
                        ui.add_space(8.0);
                        let half_w = ((card_w - 24.0) * 0.5).max(100.0);
                        ui.horizontal(|ui| {
                            if rw_menu_button(ui, "Back", RW_BORDER_SLATE, Vec2::new(half_w, 26.0))
                                .clicked()
                            {
                                keep_open = false;
                                if modal.leave_after_save.is_some()
                                    && let Some(prev) = self.pause_before_leave_guard.take()
                                {
                                    self.runner.paused = prev;
                                }
                                self.audio.trigger(SfxCue::UiClick);
                            }
                            let save_lbl = if modal.overwrite_confirm_path.is_some() {
                                "Overwrite"
                            } else {
                                "Save"
                            };
                            let save_col = if modal.overwrite_confirm_path.is_some() {
                                RW_ACCENT_AMBER
                            } else {
                                RW_ACCENT_EMERALD
                            };
                            if rw_menu_button(ui, save_lbl, save_col, Vec2::new(half_w, 26.0))
                                .clicked()
                            {
                                trigger_save_now = true;
                            }
                        });
                    });
                });
            ctx.move_to_top(area.response.layer_id);

            if trigger_save_now {
                // P2CU-045: Use the single canonical `sanitize_save_stem` for BOTH overwrite
                // pre-check and actual write so unsanitized paths can never silently overwrite
                // existing saves or probe outside `saves_dir`.
                match sanitize_save_stem(&modal.filename) {
                    Err(err) => {
                        modal.error = Some(err);
                        modal.overwrite_confirm_path = None;
                        self.audio.trigger(SfxCue::ErrorAlert);
                    }
                    Ok(sanitized) => {
                        let candidate_path = self.paths.saves_dir.join(format!("{sanitized}.rws"));
                        if candidate_path.exists()
                            && modal.overwrite_confirm_path.as_ref() != Some(&candidate_path)
                        {
                            modal.overwrite_confirm_path = Some(candidate_path);
                            self.audio.trigger(SfxCue::UiClick);
                        } else {
                            match self.save_active_match_with_name(&sanitized) {
                                Ok(_) => {
                                    keep_open = false;
                                    self.pause_before_leave_guard = None;
                                    if let Some(intent) = modal.leave_after_save {
                                        self.complete_leave_live_match(intent, true);
                                    }
                                }
                                Err(err) => {
                                    modal.error = Some(err);
                                    self.audio.trigger(SfxCue::ErrorAlert);
                                }
                            }
                        }
                    }
                }
            }
            if keep_open {
                self.named_save_modal = Some(modal);
            }
            return;
        }

        // 2. In-Match Load Saved Game Browser Modal (`UI-015`)
        if self.in_match_load_modal_open {
            egui::Area::new(egui::Id::unique("rw_in_match_load_scrim"))
                .order(Order::Foreground)
                .fixed_pos(screen.min)
                .interactable(true)
                .show(ctx, |ui| {
                    let (rect, _) = ui.allocate_exact_size(screen.size(), Sense::click_and_drag());
                    ui.painter().rect_filled(
                        rect,
                        CornerRadius::ZERO,
                        Color32::from_rgba_unmultiplied(5, 9, 16, 188),
                    );
                });
            let card_w = (screen.width() - 48.0).clamp(300.0, 480.0);
            let card_h = (screen.height() - 96.0).clamp(220.0, 420.0);
            let saves = self.discovered_saves.clone();
            let meta_snap = self.saved_file_meta.clone();
            let is_mp = self.runner.mode == GameModeKind::Multiplayer;
            let mut close_load = false;
            let mut chosen_save: Option<PathBuf> = None;
            let area = egui::Area::new(egui::Id::unique("rw_in_match_load_modal"))
                .order(Order::Foreground)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    rw_menu_panel_frame(RW_ACCENT_AMBER).show(ui, |ui| {
                        ui.set_width(card_w);
                        ui.set_max_height(card_h);
                        section_header(ui, "Load Saved Game", RW_ACCENT_AMBER);
                        if is_mp {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(
                                        "In-match Load is unavailable during live Multiplayer sessions.",
                                    )
                                    .size(11.5)
                                    .color(RW_ACCENT_RED),
                                )
                                .wrap(),
                            );
                        } else if saves.is_empty() {
                            ui.label(
                                RichText::new("No saved games (.rws) found yet.")
                                    .size(11.5)
                                    .color(text_muted),
                            );
                        } else {
                            egui::ScrollArea::vertical()
                                .id_salt("rw_in_match_load_scroll")
                                .max_height((card_h - 90.0).max(110.0))
                                .show(ui, |ui| {
                                    for item in &saves {
                                        let meta = meta_snap.get(&item.path);
                                        let has_warn =
                                            meta.and_then(|m| m.warning.as_ref()).is_some();
                                        elevated_card_frame(if has_warn {
                                            RW_ACCENT_RED
                                        } else {
                                            RW_BORDER_SLATE
                                        })
                                        .show(ui, |ui| {
                                            egui::Sides::new().show(
                                                ui,
                                                |ui| {
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(&item.file_name)
                                                                .strong()
                                                                .size(11.5)
                                                                .color(text_primary),
                                                        )
                                                        .truncate(),
                                                    );
                                                },
                                                |ui| {
                                                    if rw_menu_button(
                                                        ui,
                                                        "Load",
                                                        RW_ACCENT_CYAN,
                                                        Vec2::new(56.0, 22.0),
                                                    )
                                                    .clicked()
                                                    {
                                                        chosen_save = Some(item.path.clone());
                                                    }
                                                },
                                            );
                                            if let Some(m) = meta {
                                                draw_saved_file_meta_badges(ui, m);
                                            }
                                        });
                                        ui.add_space(3.0);
                                    }
                                });
                        }
                        ui.add_space(6.0);
                        if rw_menu_button(ui, "Back", RW_BORDER_SLATE, Vec2::new(110.0, 26.0))
                            .clicked()
                        {
                            close_load = true;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                    });
                });
            ctx.move_to_top(area.response.layer_id);

            if let Some(path) = chosen_save {
                self.confirm_load_replace_save = Some(path);
                self.audio.trigger(SfxCue::UiClick);
            }
            if close_load {
                self.in_match_load_modal_open = false;
                self.confirm_load_replace_save = None;
            }
            if let Some(path) = self.confirm_load_replace_save.clone() {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("saved game");
                if let Some(confirmed) = draw_confirm_modal(
                    ctx,
                    "rw_confirm_replace_live_match_load",
                    "Replace Active Match?",
                    &format!("Load '{name}' and discard unsaved progress in the current match?"),
                    "Load Save",
                    RW_ACCENT_AMBER,
                ) {
                    self.confirm_load_replace_save = None;
                    if confirmed {
                        match self.launch_match_save_from_path(&path) {
                            Ok(_) => {
                                self.in_match_load_modal_open = false;
                                self.suspended_local_runner = None;
                            }
                            Err(err) => {
                                self.runner.input.toast = Some(crate::input::TacticalToast {
                                    text: format!("Load failed: {err}"),
                                    is_smart_flank: false,
                                    ttl_secs: 4.5,
                                });
                                self.audio.trigger(SfxCue::ErrorAlert);
                            }
                        }
                    }
                }
            }
            return;
        }

        // 3. Live Match Exit / Window-Close Guard (`UI-003`)
        if let Some(intent) = self.confirm_leave_live_match {
            let is_mp = self.runner.mode == GameModeKind::Multiplayer;
            let is_mp_host = is_mp && self.net.is_host;
            let is_sandbox = self.runner.mode == GameModeKind::Sandbox;
            let title = match intent {
                LeaveLiveMatchIntent::ReturnToMenu => "Leave Active Match?",
                LeaveLiveMatchIntent::QuitApp => "Quit During Active Match?",
            };
            let body = if is_mp_host {
                "You are hosting a live Multiplayer match. Leaving will disconnect all joined players and end the room."
            } else if is_mp {
                "Leaving will disconnect you from the Multiplayer match. Remaining players will continue without you."
            } else if is_sandbox {
                "Your Sandbox session has unsaved changes. Save first, keep it paused for Continue on Title, or discard it."
            } else {
                "Your live match is still in progress. Save before leaving, keep it paused for Continue on Title, or discard it."
            };

            egui::Area::new(egui::Id::unique("rw_leave_match_guard_scrim"))
                .order(Order::Foreground)
                .fixed_pos(screen.min)
                .interactable(true)
                .show(ctx, |ui| {
                    let (rect, _) = ui.allocate_exact_size(screen.size(), Sense::click_and_drag());
                    ui.painter().rect_filled(
                        rect,
                        CornerRadius::ZERO,
                        Color32::from_rgba_unmultiplied(5, 9, 16, 188),
                    );
                });
            let card_w = (screen.width() - 32.0).clamp(280.0, 420.0);
            let mut choice: Option<u8> = None;
            let area = egui::Area::new(egui::Id::unique("rw_leave_match_guard_modal"))
                .order(Order::Foreground)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    rw_menu_panel_frame(RW_ACCENT_AMBER).show(ui, |ui| {
                        ui.set_width(card_w);
                        section_header(ui, title, RW_ACCENT_AMBER);
                        ui.add(
                            egui::Label::new(RichText::new(body).size(11.5).color(text_muted))
                                .wrap(),
                        );
                        ui.add_space(8.0);
                        let btn_w = card_w - 20.0;
                        if !is_mp {
                            if rw_menu_button(
                                ui,
                                if intent == LeaveLiveMatchIntent::QuitApp {
                                    "Save & Quit"
                                } else {
                                    "Save & Leave"
                                },
                                RW_ACCENT_EMERALD,
                                Vec2::new(btn_w, 26.0),
                            )
                            .clicked()
                            {
                                choice = Some(1);
                            }
                            if intent == LeaveLiveMatchIntent::ReturnToMenu
                                && rw_menu_button(
                                    ui,
                                    "Keep Paused (Continue on Title)",
                                    RW_ACCENT_CYAN,
                                    Vec2::new(btn_w, 26.0),
                                )
                                .clicked()
                            {
                                choice = Some(2);
                            }
                        }
                        if rw_menu_button(
                            ui,
                            if is_mp_host {
                                "End Room & Leave"
                            } else if is_mp {
                                "Disconnect & Leave"
                            } else if intent == LeaveLiveMatchIntent::QuitApp {
                                "Discard & Quit"
                            } else {
                                "Discard & Leave"
                            },
                            RW_ACCENT_RED,
                            Vec2::new(btn_w, 26.0),
                        )
                        .clicked()
                        {
                            choice = Some(3);
                        }
                        if rw_menu_button(ui, "Cancel", RW_BORDER_SLATE, Vec2::new(btn_w, 26.0))
                            .clicked()
                        {
                            choice = Some(0);
                        }
                    });
                });
            ctx.move_to_top(area.response.layer_id);

            match choice {
                Some(0) => {
                    self.confirm_leave_live_match = None;
                    if let Some(prev) = self.pause_before_leave_guard.take() {
                        self.runner.paused = prev;
                    }
                    self.audio.trigger(SfxCue::UiClick);
                }
                Some(1) => {
                    self.confirm_leave_live_match = None;
                    let seed = self.runner.world.config().seed;
                    let tick = self.runner.world.tick().0;
                    self.named_save_modal = Some(NamedSaveModalState {
                        filename: format!("match_{seed:x}_t{tick}"),
                        overwrite_confirm_path: None,
                        error: None,
                        leave_after_save: Some(intent),
                    });
                    self.audio.trigger(SfxCue::UiClick);
                }
                Some(2) => {
                    self.confirm_leave_live_match = None;
                    self.pause_before_leave_guard = None;
                    self.suspend_local_match_to_menu();
                    self.audio.trigger(SfxCue::UiClick);
                }
                Some(3) => {
                    self.confirm_leave_live_match = None;
                    self.pause_before_leave_guard = None;
                    self.complete_leave_live_match(intent, false);
                    self.audio.trigger(SfxCue::UiClick);
                }
                _ => {}
            }
        }
    }

    fn complete_leave_live_match(&mut self, intent: LeaveLiveMatchIntent, _saved: bool) {
        if self.runner.mode == GameModeKind::Multiplayer {
            self.leave_mp_lobby_and_reset();
        }
        self.suspended_local_runner = None;
        match intent {
            LeaveLiveMatchIntent::ReturnToMenu => self.return_to_main_menu(),
            LeaveLiveMatchIntent::QuitApp => {
                self.flush_settings();
                self.quit_requested = true;
            }
        }
    }

    /// Desktop PC Single Player / Skirmish / Sandbox Setup screen (`UI-006`, `UI-007`,
    /// `UI-010`, `UI-011`, `UI-019`, `UI-037`, `UI-040`).
    #[allow(clippy::too_many_lines)]
    fn draw_skirmish_setup(&mut self, root_ui: &mut Ui) {
        let is_sandbox = self.skirmish.launch_as_sandbox;
        let header_accent = if is_sandbox {
            RW_ACCENT_EMERALD
        } else {
            RW_ACCENT_CYAN
        };
        let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
        let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

        egui::CentralPanel::default()
            .frame(hud_panel_frame(header_accent))
            .show(root_ui, |ui| {
                // Top Bar: Back | Category Rail (Campaign / Skirmish / Challenge / Survival / Custom / Sandbox / Saves) | Reset | Start Game
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                    if let Some(mod_folder) = self.return_to_mod_details.clone() {
                        if rw_menu_button(
                            ui,
                            "Back to Mod",
                            RW_ACCENT_AMBER,
                            Vec2::new(92.0, 28.0),
                        )
                        .clicked()
                        {
                            self.selected_mod_folder = Some(mod_folder);
                            self.sp_mod_pack_filter = None;
                            self.return_to_mod_details = None;
                            self.screen = ClientScreen::ModManager;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                    } else if rw_menu_button(ui, "Back", RW_ACCENT_RED, Vec2::new(68.0, 28.0))
                        .clicked()
                    {
                        self.screen = ClientScreen::MainMenu;
                        self.audio.trigger(SfxCue::UiClick);
                    }
                    ui.label(
                        RichText::new(if is_sandbox {
                            "Sandbox"
                        } else {
                            self.single_player_category.label()
                        })
                        .strong()
                        .size(18.0)
                        .color(text_primary),
                    );
                    for cat in SinglePlayerCategory::ALL {
                        let active = if is_sandbox {
                            cat == SinglePlayerCategory::Sandbox
                        } else {
                            self.single_player_category == cat
                        };
                        let accent = match cat {
                            SinglePlayerCategory::Sandbox => RW_ACCENT_EMERALD,
                            SinglePlayerCategory::Survival | SinglePlayerCategory::Challenge => {
                                RW_ACCENT_AMBER
                            }
                            _ => RW_ACCENT_CYAN,
                        };
                        if rw_tab_button(ui, cat.label(), active, accent, Vec2::new(0.0, 26.0))
                            .clicked()
                        {
                            self.single_player_category = cat;
                            self.sp_mod_pack_filter = None;
                            self.return_to_mod_details = None;
                            if cat == SinglePlayerCategory::Sandbox {
                                self.set_skirmish_sandbox_mode(true);
                            } else {
                                self.set_skirmish_sandbox_mode(false);
                                // Auto-select first matching map in category if current map doesn't match
                                if let Some(first_idx) =
                                    self.maps.entries.iter().position(|e| {
                                        map_matches_sp_category(e, &self.maps, cat)
                                    })
                                    && !self.maps.get_clamped(self.skirmish.selected_map_idx).is_some_and(
                                        |cur| map_matches_sp_category(cur, &self.maps, cat),
                                    )
                                {
                                    self.skirmish.selected_map_idx = first_idx;
                                    self.skirmish_scroll_to_selected_map = true;
                                    if let Some(m) = self.maps.get_clamped(first_idx) {
                                        self.skirmish.configure_slots_for_map(m);
                                    }
                                }
                            }
                            self.audio.trigger(SfxCue::UiClick);
                        }
                    }
                    if rw_menu_button(ui, "Saves", RW_BORDER_SLATE, Vec2::new(56.0, 26.0))
                        .on_hover_text("Open Saved Games & Replays browser")
                        .clicked()
                    {
                        self.refresh_replays_and_saves();
                        self.screen = ClientScreen::Replays;
                        self.audio.trigger(SfxCue::UiClick);
                    }
                    if rw_menu_button(ui, "Reset", RW_ACCENT_AMBER, Vec2::new(64.0, 26.0))
                        .on_hover_text("Reset rules and player slots to canonical defaults for this mode")
                        .clicked()
                    {
                        let keep_sandbox = self.skirmish.launch_as_sandbox;
                        let keep_map = self.skirmish.selected_map_idx;
                        let mut fresh = SkirmishSetupState {
                            selected_map_idx: keep_map,
                            launch_as_sandbox: keep_sandbox,
                            unit_cap_per_team: self.settings.sp_unit_cap,
                            ..SkirmishSetupState::default()
                        };
                        if let Some(m) = self.maps.get_clamped(keep_map) {
                            fresh.configure_slots_for_map(m);
                        }
                        for slot in &mut fresh.slots {
                            if slot.kind == SlotKind::Ai {
                                slot.difficulty = self.settings.default_ai_difficulty;
                            }
                        }
                        if let Some(slot0) = fresh.slots.first_mut()
                            && !self.settings.callsign.trim().is_empty()
                        {
                            slot0.name.clone_from(&self.settings.callsign);
                        }
                        self.skirmish = fresh;
                        // UI-007: Re-apply canonical Sandbox/Skirmish ruleset atomically!
                        self.set_skirmish_sandbox_mode(keep_sandbox);
                        self.audio.trigger(SfxCue::UiClick);
                    }
                    let survival_info = self.effective_survival_info(false);
                    let distinct_active_teams: std::collections::BTreeSet<u8> = self
                        .skirmish
                        .slots
                        .iter()
                        .filter(|s| s.kind != SlotKind::Empty)
                        .map(|s| s.team)
                        .collect();
                    // Solo defender is valid in Survival and scripted scenarios
                    // (Campaign/Challenge maps supply authored enemy armies automatically).
                    let is_scripted_scenario = self
                        .maps
                        .get_clamped(self.skirmish.selected_map_idx)
                        .is_some_and(MapCatalogEntry::is_scripted_scenario);
                    let low_team_warn = !is_sandbox
                        && !survival_info.active
                        && !is_scripted_scenario
                        && distinct_active_teams.len() < 2;
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let start_col = if low_team_warn {
                            RW_ACCENT_AMBER
                        } else {
                            RW_ACCENT_EMERALD
                        };
                        if distinct_active_teams.is_empty() {
                            ui.disable();
                            ui.colored_label(RW_ACCENT_AMBER, "Open a seat to play");
                        }
                        let start_resp = rw_menu_button(
                            ui,
                            "Start Game",
                            start_col,
                            Vec2::new(118.0, 28.0),
                        );
                        let start_resp = if low_team_warn {
                            start_resp.on_hover_text(
                                "Warning: fewer than 2 opposing teams configured — match may end immediately unless another team is added.",
                            )
                        } else {
                            start_resp
                        };
                        if start_resp.clicked() {
                            self.suspended_local_runner = None;
                            self.launch_skirmish(self.skirmish.launch_as_sandbox);
                        }
                    });
                });
                ui.separator();

                if let Some(error) = &self.launch_error {
                    ui.colored_label(RW_ACCENT_AMBER, error);
                }
                let body_h = (ui.available_height() - 4.0).max(160.0);
                ui.columns(2, |cols| {
                    // Left Column: Map Picker + Filters + Preview + Briefing + Rules
                    egui::ScrollArea::vertical()
                        .id_salt("skirmish_left_col")
                        .max_height(body_h)
                        .show(&mut cols[0], |ui| {
                            let active_cat = if is_sandbox {
                                SinglePlayerCategory::Sandbox
                            } else {
                                self.single_player_category
                            };
                            let cat_count = self
                                .maps
                                .entries
                                .iter()
                                .filter(|e| map_matches_sp_category(e, &self.maps, active_cat))
                                .count();
                            section_header(
                                ui,
                                &format!(
                                    "{} Maps ({cat_count} / {} total)",
                                    active_cat.label(),
                                    self.maps.entries.len()
                                ),
                                RW_ACCENT_CYAN,
                            );

                            let map_q = self.skirmish_map_search.trim().to_ascii_lowercase();
                            let visible_indices: Vec<usize> = self
                                .maps
                                .entries
                                .iter()
                                .enumerate()
                                .filter(|(_, entry)| {
                                    if let Some(pack_id) = &self.sp_mod_pack_filter {
                                        if !map_matches_mod_pack_filter(&entry.id, pack_id) {
                                            return false;
                                        }
                                    } else if !map_matches_sp_category(
                                        entry,
                                        &self.maps,
                                        active_cat,
                                    ) {
                                        return false;
                                    }
                                    if let Some(pf) = self.sp_player_count_filter {
                                        let ok = if pf >= 6 {
                                            entry.max_players >= 6
                                        } else {
                                            entry.max_players == pf
                                        };
                                        if !ok {
                                            return false;
                                        }
                                    }
                                    if let Some(bf) = self.sp_biome_filter
                                        && entry.biome != bf
                                    {
                                        return false;
                                    }
                                    if !map_q.is_empty()
                                        && !entry.name.to_ascii_lowercase().contains(&map_q)
                                        && !entry.id.to_ascii_lowercase().contains(&map_q)
                                        && !biome_label(entry.biome)
                                            .to_ascii_lowercase()
                                            .contains(&map_q)
                                    {
                                        return false;
                                    }
                                    true
                                })
                                .map(|(idx, _)| idx)
                                .collect();
                            let active_name = self
                                .maps
                                .get_clamped(self.skirmish.selected_map_idx)
                                .map_or_else(
                                    || String::from("Dual Ridge"),
                                    |m| {
                                        format!(
                                            "{} ({}p · {}x{})",
                                            m.name, m.max_players, m.map.width, m.map.height
                                        )
                                    },
                                );
                            let (prev_map_clicked, next_map_clicked) = egui::Sides::new().show(
                                ui,
                                |ui| {
                                    let prev = rw_menu_button(
                                        ui,
                                        "<",
                                        RW_ACCENT_CYAN,
                                        Vec2::new(28.0, 24.0),
                                    )
                                    .clicked();
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&active_name)
                                                .strong()
                                                .size(12.5)
                                                .color(text_primary),
                                        )
                                        .truncate(),
                                    );
                                    prev
                                },
                                |ui| {
                                    rw_menu_button(
                                        ui,
                                        ">",
                                        RW_ACCENT_CYAN,
                                        Vec2::new(28.0, 24.0),
                                    )
                                    .clicked()
                                },
                            );
                            if (prev_map_clicked || next_map_clicked) && !visible_indices.is_empty()
                            {
                                // P2CU-107: Cycle `<`/`>` strictly within the active category/filters!
                                let vis_len = visible_indices.len();
                                let cur_pos = visible_indices
                                    .iter()
                                    .position(|&i| i == self.skirmish.selected_map_idx);
                                let next_idx = if prev_map_clicked {
                                    match cur_pos {
                                        Some(p) => visible_indices[(p + vis_len - 1) % vis_len],
                                        None => visible_indices[vis_len - 1],
                                    }
                                } else {
                                    match cur_pos {
                                        Some(p) => visible_indices[(p + 1) % vis_len],
                                        None => visible_indices[0],
                                    }
                                };
                                self.skirmish.selected_map_idx = next_idx;
                                self.skirmish_scroll_to_selected_map = true;
                                if let Some(m) =
                                    self.maps.get_clamped(self.skirmish.selected_map_idx)
                                {
                                    self.skirmish.configure_slots_for_map(m);
                                }
                                self.audio.trigger(SfxCue::UiClick);
                            }

                            ui.add_space(4.0);
                            // Search + Player-count filter strip (`UI-037`)
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                                let search_w = (ui.available_width() - 180.0).clamp(96.0, 210.0);
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.skirmish_map_search)
                                        .hint_text("Search maps...")
                                        .desired_width(search_w),
                                );
                                for (pf, lbl) in [
                                    (None, "All"),
                                    (Some(2_u8), "2p"),
                                    (Some(4_u8), "4p"),
                                    (Some(6_u8), "6p+"),
                                ] {
                                    let sel = self.sp_player_count_filter == pf;
                                    if rw_menu_button(
                                        ui,
                                        lbl,
                                        if sel { RW_ACCENT_CYAN } else { RW_BORDER_SLATE },
                                        Vec2::new(34.0, 20.0),
                                    )
                                    .clicked()
                                    {
                                        self.sp_player_count_filter = pf;
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                }
                                if (!self.skirmish_map_search.is_empty()
                                    || self.sp_player_count_filter.is_some()
                                    || self.sp_biome_filter.is_some()
                                    || self.sp_mod_pack_filter.is_some())
                                    && rw_menu_button(
                                        ui,
                                        "Clr",
                                        RW_BORDER_SLATE,
                                        Vec2::new(34.0, 20.0),
                                    )
                                    .clicked()
                                {
                                    self.skirmish_map_search.clear();
                                    self.sp_player_count_filter = None;
                                    self.sp_biome_filter = None;
                                    self.sp_mod_pack_filter = None;
                                    self.audio.trigger(SfxCue::UiClick);
                                }
                            });
                            if let Some(pack_id) = &self.sp_mod_pack_filter {
                                neon_badge(ui, &format!("Pack Filter: {pack_id}"), RW_ACCENT_AMBER);
                            }
                            ui.add_space(3.0);
                            let do_scroll =
                                std::mem::take(&mut self.skirmish_scroll_to_selected_map);
                            let mut selected_visible = false;
                            egui::ScrollArea::vertical()
                                .id_salt("skirmish_map_list")
                                .max_height(148.0)
                                .show(ui, |ui| {
                                    let row_w = (ui.available_width() - 8.0).max(160.0);
                                    let shown_any = !visible_indices.is_empty();
                                    for &idx in &visible_indices {
                                        let Some(entry) = self.maps.entries.get(idx) else {
                                            continue;
                                        };
                                        let selected = self.skirmish.selected_map_idx == idx;
                                        if selected {
                                            selected_visible = true;
                                        }
                                        let col = if selected {
                                            biome_accent_color(entry.biome)
                                        } else {
                                            RW_BORDER_SLATE
                                        };
                                        let scenario_tag = if entry
                                            .map
                                            .scenario
                                            .as_ref()
                                            .is_some_and(rw_sim::map::MapScenario::is_survival)
                                        {
                                            " [Survival]"
                                        } else if entry.category == rw_sim::MapCategory::Campaign {
                                            " [Mission]"
                                        } else if entry.category == rw_sim::MapCategory::Challenge {
                                            " [Challenge]"
                                        } else if self.maps.is_mod_map(&entry.id) {
                                            " [Mod]"
                                        } else {
                                            ""
                                        };
                                        let label = format!(
                                            "[{}p] {}{} — {} ({}x{})",
                                            entry.max_players,
                                            entry.name,
                                            scenario_tag,
                                            biome_label(entry.biome),
                                            entry.map.width,
                                            entry.map.height
                                        );
                                        let resp =
                                            rw_menu_button(ui, &label, col, Vec2::new(row_w, 23.0));
                                        if selected && do_scroll {
                                            resp.scroll_to_me(Some(egui::Align::Center));
                                        }
                                        if resp.clicked() {
                                            self.skirmish.selected_map_idx = idx;
                                            self.skirmish.configure_slots_for_map(entry);
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                    if !shown_any {
                                        let empty_msg = if active_cat == SinglePlayerCategory::Custom
                                        {
                                            "No custom or mod maps installed yet. Enable a map pack in Mods or drop .tmx files into maps/."
                                        } else {
                                            "No maps match the current category and search filters."
                                        };
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(empty_msg)
                                                    .size(11.0)
                                                    .color(text_muted),
                                            )
                                            .wrap(),
                                        );
                                    }
                                });
                            if !selected_visible {
                                ui.label(
                                    RichText::new(format!("Selected (filtered out): {active_name}"))
                                        .size(10.5)
                                        .color(RW_ACCENT_AMBER),
                                );
                            }

                            if let Some(entry) =
                                self.maps.get_clamped(self.skirmish.selected_map_idx)
                            {
                                ui.add_space(6.0);
                                ui.horizontal_wrapped(|ui| {
                                    neon_badge(
                                        ui,
                                        biome_label(entry.biome),
                                        biome_accent_color(entry.biome),
                                    );
                                    neon_badge(ui, &entry.team_layout, RW_ACCENT_CYAN);
                                    neon_badge(ui, entry.category.as_str(), RW_ACCENT_AMBER);
                                    if entry.naval_capable {
                                        neon_badge(ui, "Naval", RW_ACCENT_EMERALD);
                                    }
                                    if entry
                                        .map
                                        .scenario
                                        .as_ref()
                                        .is_some_and(rw_sim::map::MapScenario::is_survival)
                                    {
                                        neon_badge(ui, "Survival Scenario", RW_ACCENT_AMBER);
                                    }
                                });
                                ui.add_space(4.0);
                                let preview_w = (ui.available_width() - 12.0).clamp(180.0, 310.0);
                                let seat_colors: Vec<(u8, u8)> = self
                                    .skirmish
                                    .slots
                                    .iter()
                                    .filter(|s| s.kind != SlotKind::Empty)
                                    .enumerate()
                                    .map(|(i, s)| (u8::try_from(i).unwrap_or(0), s.color_index))
                                    .collect();
                                draw_map_preview_box_with_seats(
                                    ui,
                                    entry,
                                    Vec2::new(preview_w, 168.0),
                                    &seat_colors,
                                );

                                // UI-019: Display scenario `introText` briefing & declared objectives BEFORE launch!
                                if let Some(scen) = &entry.map.scenario
                                    && (scen.intro_text.is_some()
                                        || scen.triggers.iter().any(|t| {
                                            matches!(
                                                t.kind,
                                                rw_sim::map::ScenarioTriggerKind::Objective { .. }
                                            )
                                        }))
                                {
                                    ui.add_space(6.0);
                                    elevated_card_frame(RW_ACCENT_CYAN).show(ui, |ui| {
                                        ui.label(
                                            RichText::new("Mission Briefing & Objectives")
                                                .strong()
                                                .size(12.0)
                                                .color(RW_ACCENT_CYAN),
                                        );
                                        if let Some(intro) = &scen.intro_text {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(intro)
                                                        .size(11.5)
                                                        .color(text_primary),
                                                )
                                                .wrap(),
                                            );
                                        }
                                        let objectives: Vec<&str> = scen
                                            .triggers
                                            .iter()
                                            .filter_map(|t| match &t.kind {
                                                rw_sim::map::ScenarioTriggerKind::Objective {
                                                    text,
                                                } => Some(text.as_str()),
                                                _ => None,
                                            })
                                            .collect();
                                        for obj in objectives.iter().take(4) {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!("• {obj}"))
                                                        .size(11.0)
                                                        .color(RW_ACCENT_EMERALD),
                                                )
                                                .wrap(),
                                            );
                                        }
                                    });
                                }
                            }

                            ui.add_space(8.0);
                            section_header(ui, "Match Rules", RW_ACCENT_AMBER);
                            self.draw_skirmish_rules_panel(ui, false, false);
                        });

                    // Right Column: Classic RW Players & Teams Slot Table (single local human enforcement `UI-010`)
                    egui::ScrollArea::vertical()
                        .id_salt("skirmish_right_col")
                        .max_height(body_h)
                        .show(&mut cols[1], |ui| {
                            section_header(ui, "Players & Teams", RW_ACCENT_CYAN);

                            let has_empty_slot = self
                                .skirmish
                                .slots
                                .iter()
                                .any(|s| s.kind == SlotKind::Empty);
                            let human_count = self
                                .skirmish
                                .slots
                                .iter()
                                .filter(|s| s.kind == SlotKind::Human)
                                .count();
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                                let add_ai_clicked = ui
                                    .add_enabled_ui(has_empty_slot, |ui| {
                                        rw_menu_button(
                                            ui,
                                            "Add AI",
                                            RW_ACCENT_EMERALD,
                                            Vec2::new(72.0, 24.0),
                                        )
                                        .on_disabled_hover_text(
                                            "All player slots on this map are full.",
                                        )
                                        .clicked()
                                    })
                                    .inner;
                                if add_ai_clicked
                                    && let Some(empty) = self
                                        .skirmish
                                        .slots
                                        .iter_mut()
                                        .find(|s| s.kind == SlotKind::Empty)
                                {
                                    empty.kind = SlotKind::Ai;
                                    empty.difficulty = self.settings.default_ai_difficulty;
                                    if empty.name.trim().is_empty() {
                                        empty.name = String::from("Computer");
                                    }
                                    self.audio.trigger(SfxCue::UiClick);
                                }
                                if rw_menu_button(ui, "FFA", RW_ACCENT_CYAN, Vec2::new(50.0, 24.0))
                                    .clicked()
                                {
                                    for (idx, slot) in self.skirmish.slots.iter_mut().enumerate() {
                                        slot.team = u8::try_from(idx % 10).unwrap_or(0);
                                    }
                                    self.audio.trigger(SfxCue::UiClick);
                                }
                                if rw_menu_button(
                                    ui,
                                    "2 Teams",
                                    RW_ACCENT_AMBER,
                                    Vec2::new(72.0, 24.0),
                                )
                                .clicked()
                                {
                                    for (idx, slot) in self.skirmish.slots.iter_mut().enumerate() {
                                        slot.team = u8::try_from(idx % 2).unwrap_or(0);
                                    }
                                    self.audio.trigger(SfxCue::UiClick);
                                }
                                if rw_menu_button(
                                    ui,
                                    "All Allies",
                                    RW_ACCENT_EMERALD,
                                    Vec2::new(78.0, 24.0),
                                )
                                .on_hover_text("Assign all active seats to Team 1 (for Co-op / Survival)")
                                .clicked()
                                {
                                    for slot in &mut self.skirmish.slots {
                                        slot.team = 0;
                                    }
                                    self.audio.trigger(SfxCue::UiClick);
                                }
                            });

                            ui.add_space(4.0);
                            // UI-010: Explicit AI-only spectate label when 0 human seats exist
                            if human_count == 0 {
                                elevated_card_frame(RW_ACCENT_CYAN).show(ui, |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(
                                                "AI-Only Spectate Mode (Observer) — zero human seats assigned; you will watch the AI battle with full map visibility.",
                                            )
                                            .size(11.0)
                                            .color(RW_ACCENT_CYAN),
                                        )
                                        .wrap(),
                                    );
                                });
                                ui.add_space(4.0);
                            }

                            let survival_info = self.effective_survival_info(false);
                            let distinct_active_teams: std::collections::BTreeSet<u8> = self
                                .skirmish
                                .slots
                                .iter()
                                .filter(|s| s.kind != SlotKind::Empty)
                                .map(|s| s.team)
                                .collect();
                            let is_scripted_scenario = self
                                .maps
                                .get_clamped(self.skirmish.selected_map_idx)
                                .is_some_and(MapCatalogEntry::is_scripted_scenario);
                            if !is_sandbox
                                && !survival_info.active
                                && !is_scripted_scenario
                                && distinct_active_teams.len() < 2
                            {
                                elevated_card_frame(RW_ACCENT_AMBER).show(ui, |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(
                                                "Warning: fewer than 2 opposing teams configured — add an enemy AI or assign another team.",
                                            )
                                            .size(11.0)
                                            .color(RW_ACCENT_AMBER),
                                        )
                                        .wrap(),
                                    );
                                });
                                ui.add_space(4.0);
                            }

                            let palette_len =
                                u8::try_from(CYBERPUNK_HUD.team_palette.len()).unwrap_or(10);
                            let narrow_slots = ui.available_width() < 370.0;
                            let name_w = if narrow_slots { 80.0 } else { 96.0 };
                            let diff_w = if narrow_slots { 92.0 } else { 104.0 };
                            let mut move_human_to: Option<usize> = None;
                            let used_colors: Vec<u8> = self
                                .skirmish
                                .slots
                                .iter()
                                .filter(|s| s.kind != SlotKind::Empty)
                                .map(|s| s.color_index % palette_len)
                                .collect();
                            for (slot_idx, slot) in self.skirmish.slots.iter_mut().enumerate() {
                                let is_closed = slot.kind == SlotKind::Empty;
                                let color_dup = !is_closed
                                    && used_colors.iter().fold(0_usize, |acc, &c| {
                                        acc + usize::from(c == slot.color_index % palette_len)
                                    }) > 1;
                                ui.push_id(slot_idx, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                                        ui.add_enabled_ui(!is_closed, |ui| {
                                            let tcol = if is_closed {
                                                RW_BORDER_SLATE
                                            } else {
                                                team_color32(usize::from(slot.color_index))
                                            };
                                            let (swatch_rect, swatch_resp) = ui
                                                .allocate_exact_size(
                                                    Vec2::splat(22.0),
                                                    Sense::click(),
                                                );
                                            ui.painter().rect_filled(
                                                swatch_rect,
                                                CornerRadius::same(3),
                                                tcol,
                                            );
                                            ui.painter().rect_stroke(
                                                swatch_rect,
                                                CornerRadius::same(3),
                                                Stroke::new(
                                                    if color_dup { 2.0 } else { 1.0 },
                                                    if color_dup {
                                                        RW_ACCENT_AMBER
                                                    } else {
                                                        Color32::from_rgb(220, 232, 245)
                                                            .gamma_multiply(if is_closed {
                                                                0.35
                                                            } else {
                                                                1.0
                                                            })
                                                    },
                                                ),
                                                StrokeKind::Inside,
                                            );
                                            if !is_closed {
                                                draw_outlined_text(
                                                    ui.painter(),
                                                    swatch_rect.center(),
                                                    Align2::CENTER_CENTER,
                                                    team_shape_glyph(TeamId(slot.team)),
                                                    FontId::proportional(11.0),
                                                    Color32::WHITE,
                                                );
                                            }
                                            let swatch_tip = if color_dup {
                                                "Color shared with another player — click to pick next unused color"
                                            } else {
                                                "Click to change player color (auto-skips used colors)"
                                            };
                                            if swatch_resp.on_hover_text(swatch_tip).clicked() {
                                                let cur = slot.color_index % palette_len;
                                                let mut next = (cur + 1) % palette_len;
                                                for step in 1..=palette_len {
                                                    let cand = (cur + step) % palette_len;
                                                    if !used_colors.contains(&cand) {
                                                        next = cand;
                                                        break;
                                                    }
                                                }
                                                slot.color_index = next;
                                                self.audio.trigger(SfxCue::UiClick);
                                            }

                                            ui.add(
                                                egui::TextEdit::singleline(&mut slot.name)
                                                    .desired_width(name_w),
                                            );
                                        });

                                        let kind_lbl = match slot.kind {
                                            SlotKind::Human => "Local You",
                                            SlotKind::Ai => "Computer",
                                            SlotKind::Empty => "Closed",
                                        };
                                        let kind_col = match slot.kind {
                                            SlotKind::Human => RW_ACCENT_CYAN,
                                            SlotKind::Ai => RW_ACCENT_EMERALD,
                                            SlotKind::Empty => RW_BORDER_SLATE,
                                        };
                                        if rw_menu_button(
                                            ui,
                                            kind_lbl,
                                            kind_col,
                                            Vec2::new(66.0, 22.0),
                                        )
                                        .on_hover_text(
                                            "Cycle seat controller (Single Player allows at most 1 local human seat)",
                                        )
                                        .clicked()
                                        {
                                            match slot.kind {
                                                SlotKind::Human => {
                                                    slot.kind = SlotKind::Ai;
                                                    slot.difficulty =
                                                        self.settings.default_ai_difficulty;
                                                    slot.name =
                                                        format!("Computer {:02}", slot_idx + 1);
                                                }
                                                SlotKind::Ai => slot.kind = SlotKind::Empty,
                                                SlotKind::Empty => {
                                                    if human_count == 0 {
                                                        move_human_to = Some(slot_idx);
                                                    } else {
                                                        slot.kind = SlotKind::Ai;
                                                        slot.difficulty =
                                                            self.settings.default_ai_difficulty;
                                                        if slot.name.trim().is_empty() {
                                                            slot.name = format!(
                                                                "Computer {:02}",
                                                                slot_idx + 1
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                            self.audio.trigger(SfxCue::UiClick);
                                        }

                                        if slot.kind != SlotKind::Human
                                            && rw_menu_button(
                                                ui,
                                                "Play Here",
                                                RW_BORDER_SLATE,
                                                Vec2::new(64.0, 22.0),
                                            )
                                            .on_hover_text("Move the local human player to this seat")
                                            .clicked()
                                        {
                                            move_human_to = Some(slot_idx);
                                            self.audio.trigger(SfxCue::UiClick);
                                        }

                                        ui.add_enabled_ui(!is_closed, |ui| {
                                            if rw_menu_button(
                                                ui,
                                                &format!(
                                                    "{} T{}",
                                                    team_shape_glyph(TeamId(slot.team)),
                                                    slot.team + 1
                                                ),
                                                RW_ACCENT_AMBER,
                                                Vec2::new(54.0, 22.0),
                                            )
                                            .on_hover_text("Click to cycle alliance team (1–10)")
                                            .clicked()
                                            {
                                                slot.team = (slot.team + 1) % 10;
                                                self.audio.trigger(SfxCue::UiClick);
                                            }
                                        });

                                        if slot.kind == SlotKind::Ai {
                                            let diff_col = match slot.difficulty {
                                                AiDifficulty::VeryEasy | AiDifficulty::Easy => {
                                                    RW_ACCENT_EMERALD
                                                }
                                                AiDifficulty::Medium => RW_ACCENT_CYAN,
                                                AiDifficulty::Hard | AiDifficulty::VeryHard => {
                                                    RW_ACCENT_AMBER
                                                }
                                                AiDifficulty::Impossible => RW_ACCENT_RED,
                                            };
                                            let mult =
                                                f32::from(slot.difficulty.income_multiplier_pct())
                                                    / 100.0;
                                            let diff_lbl =
                                                format!("{} ({mult:.2}x)", slot.difficulty.label());
                                            if rw_menu_button(
                                                ui,
                                                &diff_lbl,
                                                diff_col,
                                                Vec2::new(diff_w, 22.0),
                                            )
                                            .on_hover_text(
                                                "Computer difficulty (click to cycle)",
                                            )
                                            .clicked()
                                            {
                                                slot.difficulty = slot.difficulty.next();
                                                self.audio.trigger(SfxCue::UiClick);
                                            }
                                        }
                                        if slot.kind != SlotKind::Empty
                                            && starting_units_override(
                                                ui,
                                                slot_idx,
                                                &mut slot.starting_units,
                                            )
                                        {
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    });
                                });
                            }
                            if let Some(target_idx) = move_human_to {
                                self.move_local_human_to_slot(target_idx);
                            }
                        });
                });
            });
    }

    /// Moves the single local human player seat in Single Player Setup to `target_idx`, converting
    /// any previous human seat to AI so uncommanded extra humans can never be created (`UI-010`).
    pub fn move_local_human_to_slot(&mut self, target_idx: usize) {
        if target_idx >= self.skirmish.slots.len() {
            return;
        }
        let prev_human_name = self
            .skirmish
            .slots
            .iter()
            .find(|s| s.kind == SlotKind::Human)
            .map(|s| s.name.clone())
            .filter(|n| !n.trim().is_empty())
            .unwrap_or_else(|| self.settings.callsign.clone());
        for (idx, slot) in self.skirmish.slots.iter_mut().enumerate() {
            if idx == target_idx {
                slot.kind = SlotKind::Human;
                slot.name.clone_from(&prev_human_name);
            } else if slot.kind == SlotKind::Human {
                slot.kind = SlotKind::Ai;
                slot.name = format!("Computer {:02}", idx + 1);
            }
        }
    }

    /// Plain-English Match Rules panel shared between Skirmish Setup and Multiplayer Lobby.
    /// Returns `true` if any rule was modified by the local user.
    #[allow(clippy::too_many_lines)]
    fn draw_skirmish_rules_panel(
        &mut self,
        ui: &mut Ui,
        guest_readonly: bool,
        is_mp_lobby: bool,
    ) -> bool {
        let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);
        let mut changed = false;

        if guest_readonly {
            let rules = self.net.lobby_rules().clone();
            elevated_card_frame(RW_ACCENT_CYAN).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    neon_badge(ui, "Synced from Host", RW_ACCENT_EMERALD);
                    let fog_lbl = match self.net.active_lobby_fog_mode.unwrap_or(rules.fog_mode) {
                        FogMode::None => "Off",
                        FogMode::Regular => "Regular",
                        FogMode::Los => "Line of Sight",
                    };
                    neon_badge(ui, &format!("Fog: {fog_lbl}"), RW_ACCENT_CYAN);
                });
                ui.add_space(4.0);
                let mode_name =
                    rw_modding::GameModeProto::find(self.mods.game_modes(), &rules.game_mode_id)
                        .map_or(rules.game_mode_id.as_str(), |m| m.display_name.as_str());
                let cap_str = rules.unit_cap_per_team.max(1).to_string();
                #[allow(clippy::cast_precision_loss)]
                let inc_mult = rules.income_multiplier_pct as f32 / 100.0;
                egui::Grid::new("mp_guest_rules_grid")
                    .num_columns(2)
                    .spacing(Vec2::new(12.0, 4.0))
                    .show(ui, |ui| {
                        ui.label(RichText::new("Game Mode:").color(text_muted));
                        ui.label(RichText::new(mode_name).strong());
                        ui.end_row();
                        ui.label(RichText::new("Starting Units:").color(text_muted));
                        ui.label(
                            RichText::new(starting_units_label(rules.starting_units)).strong(),
                        );
                        ui.end_row();
                        ui.label(RichText::new("Starting Credits:").color(text_muted));
                        ui.label(RichText::new(format!("${}", rules.starting_credits)).monospace());
                        ui.end_row();
                        ui.label(RichText::new("Income:").color(text_muted));
                        ui.label(RichText::new(format!("{inc_mult:.1}x")).monospace());
                        ui.end_row();
                        ui.label(RichText::new("Unit Cap:").color(text_muted));
                        ui.label(RichText::new(cap_str).monospace());
                        ui.end_row();
                        ui.label(RichText::new("Start Revealed:").color(text_muted));
                        ui.label(if rules.revealed_map { "Yes" } else { "No" });
                        ui.end_row();
                        ui.label(RichText::new("Nukes:").color(text_muted));
                        ui.label(if rules.nukes_enabled {
                            "Enabled"
                        } else {
                            "Disabled"
                        });
                        ui.end_row();
                        ui.label(RichText::new("Shared Control:").color(text_muted));
                        ui.label(if rules.shared_control { "On" } else { "Off" });
                        ui.end_row();
                        ui.label(RichText::new("Lock Teams:").color(text_muted));
                        ui.label(if rules.lock_teams {
                            "Locked"
                        } else {
                            "Unlocked"
                        });
                        ui.end_row();
                        let survival_info = self.effective_survival_info(true);
                        if survival_info.active {
                            ui.label(RichText::new("Survival Mode:").color(text_muted));
                            ui.label(if survival_info.has_scripted_waves {
                                "Map-Scripted Waves (Locked)"
                            } else if survival_info.from_map_scenario {
                                "Scenario Survival"
                            } else if survival_info.classic_waves {
                                "Classic Waves"
                            } else {
                                "Modern Waves"
                            });
                            ui.end_row();
                            ui.label(RichText::new("Survival Difficulty:").color(text_muted));
                            ui.label(survival_difficulty_label(survival_info.difficulty));
                            ui.end_row();
                        }
                    });
            });
            return false;
        }

        // Game Mode selector
        let modes = self.mods.game_modes().to_vec();
        let active_slug = self.skirmish.game_mode.clone();
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Game Mode:").strong().size(11.5));
            let has_std = modes.iter().any(|m| m.id() == "standard_skirmish");
            if !has_std {
                let sel = active_slug == "standard_skirmish";
                let col = if sel { RW_ACCENT_CYAN } else { RW_BORDER_SLATE };
                if rw_menu_button(ui, "Standard", col, Vec2::new(84.0, 22.0)).clicked() {
                    self.skirmish.game_mode = String::from("standard_skirmish");
                    changed = true;
                    self.audio.trigger(SfxCue::UiClick);
                }
            }
            for mode in &modes {
                if is_mp_lobby && mode.rules().is_sandbox {
                    continue;
                }
                let slug = mode.id();
                let sel = active_slug == slug;
                let col = if sel { RW_ACCENT_CYAN } else { RW_BORDER_SLATE };
                if rw_menu_button(ui, &mode.display_name, col, Vec2::new(0.0, 22.0))
                    .on_hover_text(&mode.description)
                    .clicked()
                {
                    self.skirmish.apply_game_mode_preset(mode);
                    // UI-007: Keep `launch_as_sandbox` strictly synchronized with selected mode!
                    if !is_mp_lobby {
                        self.skirmish.launch_as_sandbox = mode.rules().is_sandbox;
                        if mode.rules().is_sandbox {
                            self.single_player_category = SinglePlayerCategory::Sandbox;
                        } else if self.single_player_category == SinglePlayerCategory::Sandbox {
                            self.single_player_category = SinglePlayerCategory::Skirmish;
                        }
                    }
                    changed = true;
                    self.audio.trigger(SfxCue::UiClick);
                }
            }
        });

        // Fog of War
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Fog of War:").strong().size(11.5));
            for (mode, lbl, tip) in [
                (
                    FogMode::None,
                    "Off",
                    "No Fog of War — entire map visible (stealth still requires detectors).",
                ),
                (
                    FogMode::Regular,
                    "Regular",
                    "Classic RW Fog — explored terrain stays permanently lit.",
                ),
                (
                    FogMode::Los,
                    "Line of Sight",
                    "Dynamic Fog — explored terrain dims outside active unit sight.",
                ),
            ] {
                let col = if self.skirmish.fog_mode == mode {
                    RW_ACCENT_CYAN
                } else {
                    RW_BORDER_SLATE
                };
                if rw_menu_button(ui, lbl, col, Vec2::new(0.0, 22.0))
                    .on_hover_text(tip)
                    .clicked()
                {
                    self.skirmish.fog_mode = mode;
                    changed = true;
                    self.audio.trigger(SfxCue::UiClick);
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Starting Units:").strong().size(11.5));
            for preset in StartingUnitsPreset::STOCK_MENU_ORDER {
                let col = if self.skirmish.starting_units == preset {
                    RW_ACCENT_CYAN
                } else {
                    RW_BORDER_SLATE
                };
                if rw_menu_button(ui, starting_units_label(preset), col, Vec2::new(0.0, 22.0))
                    .clicked()
                {
                    self.skirmish.starting_units = preset;
                    changed = true;
                    self.audio.trigger(SfxCue::UiClick);
                }
            }
        });

        // Starting Credits ($0..=$200,000 + quick RW presets)
        let credits_resp = ui.add(
            egui::Slider::new(&mut self.skirmish.starting_credits, 0..=200_000)
                .logarithmic(true)
                .text("Starting Credits"),
        );
        if if is_mp_lobby {
            // P2CU-112: Commit on release/blur in MP Lobby to avoid 60-144 Hz broadcast floods!
            credits_resp.drag_stopped() || (credits_resp.lost_focus() && !credits_resp.dragged())
        } else {
            credits_resp.changed()
        } {
            changed = true;
        }
        ui.horizontal_wrapped(|ui| {
            for (amt, lbl) in [
                (0_i32, "$0"),
                (1_000, "$1k"),
                (2_000, "$2k"),
                (4_000, "$4k"),
                (5_000, "$5k"),
                (10_000, "$10k"),
                (50_000, "$50k"),
                (100_000, "$100k"),
                (200_000, "$200k"),
            ] {
                let col = if self.skirmish.starting_credits == amt {
                    RW_ACCENT_AMBER
                } else {
                    RW_BORDER_SLATE
                };
                if rw_menu_button(ui, lbl, col, Vec2::new(0.0, 20.0)).clicked() {
                    self.skirmish.starting_credits = amt;
                    changed = true;
                    self.audio.trigger(SfxCue::UiClick);
                }
            }
        });

        // Income multiplier
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Income:").strong().size(11.5));
            for (pct, lbl) in [
                (100_u16, "1.0x"),
                (150, "1.5x"),
                (200, "2.0x"),
                (250, "2.5x"),
            ] {
                let col = if self.skirmish.income_multiplier_pct == pct {
                    RW_ACCENT_EMERALD
                } else {
                    RW_BORDER_SLATE
                };
                if rw_menu_button(ui, lbl, col, Vec2::new(46.0, 22.0)).clicked() {
                    self.skirmish.income_multiplier_pct = pct;
                    changed = true;
                    self.audio.trigger(SfxCue::UiClick);
                }
            }
        });

        // Unit Cap (distinct MP vs SP caps!) + Seed
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Unit Cap:").strong().size(11.5));
            let active_cap = if is_mp_lobby {
                self.mp_unit_cap_per_team
            } else {
                self.skirmish.unit_cap_per_team
            };
            for (cap, lbl) in UNIT_CAP_CHOICES {
                let col = if active_cap == cap {
                    RW_ACCENT_CYAN
                } else {
                    RW_BORDER_SLATE
                };
                if rw_menu_button(ui, lbl, col, Vec2::new(0.0, 22.0)).clicked() {
                    if is_mp_lobby {
                        self.mp_unit_cap_per_team = cap;
                    } else {
                        self.skirmish.unit_cap_per_team = cap;
                    }
                    changed = true;
                    self.audio.trigger(SfxCue::UiClick);
                }
            }
            if rw_menu_button(
                ui,
                &format!("Seed: {:016X}", self.skirmish.seed),
                RW_ACCENT_AMBER,
                Vec2::new(152.0, 22.0),
            )
            .on_hover_text(format!(
                "Full seed: {:016X} — click to roll a new random seed",
                self.skirmish.seed
            ))
            .clicked()
            {
                self.skirmish.seed = self
                    .skirmish
                    .seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                self.audio.trigger(SfxCue::UiClick);
            }
        });

        ui.horizontal_wrapped(|ui| {
            if ui
                .checkbox(&mut self.skirmish.revealed_map, "Start Revealed")
                .on_hover_text(
                    "Pre-reveal terrain as explored at match start while honoring Fog of War.",
                )
                .changed()
            {
                changed = true;
            }
            if rw_modding::GameModeProto::find(&modes, &self.skirmish.game_mode)
                .is_some_and(|mode| !mode.rules().allow_nukes)
            {
                ui.add_enabled(false, egui::Checkbox::new(&mut false, "Nukes (disabled by mode)"));
            } else if ui.checkbox(&mut self.skirmish.nukes_enabled, "Nukes").changed() {
                changed = true;
            }
            if ui
                .checkbox(&mut self.skirmish.shared_control, "Shared Control")
                .changed()
            {
                changed = true;
            }
            if !is_mp_lobby {
                changed |= ui.checkbox(&mut self.skirmish.stock_ai_tactics, "Stock AI tactics")
                    .on_hover_text("Very Easy through Hard share one decision profile. Income still varies by level.")
                    .changed();
            }
        });

        // UI-006: Expose Survival controls for BOTH preset AND map-scenario Survival,
        // labeling scripted map waves clearly as locked when overridden by the map scenario!
        let survival_info = self.effective_survival_info(is_mp_lobby);
        if survival_info.active {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Survival Waves:").strong().size(11.5));
                if survival_info.has_scripted_waves {
                    neon_badge(ui, "Map-Scripted Waves (Locked)", RW_ACCENT_AMBER);
                } else {
                    if survival_info.from_map_scenario {
                        neon_badge(ui, "Scenario Survival", RW_ACCENT_CYAN);
                    }
                    if ui
                        .checkbox(&mut self.skirmish.survival_classic_waves, "Classic Waves")
                        .on_hover_text(
                            "Use the classic 6-stage wave progression instead of modern weighted rosters.",
                        )
                        .changed()
                    {
                        changed = true;
                    }
                }
                for (diff, lbl) in [
                    (-2_i8, "Very Easy"),
                    (-1_i8, "Easy"),
                    (0_i8, "Medium"),
                    (1_i8, "Hard"),
                    (2_i8, "Very Hard"),
                    (3_i8, "Impossible"),
                ] {
                    let col = if self.skirmish.survival_difficulty == diff {
                        RW_ACCENT_CYAN
                    } else {
                        RW_BORDER_SLATE
                    };
                    if rw_menu_button(ui, lbl, col, Vec2::new(0.0, 22.0)).clicked() {
                        self.skirmish.survival_difficulty = diff;
                        changed = true;
                        self.audio.trigger(SfxCue::UiClick);
                    }
                }
            });
        }

        changed
    }

    /// Desktop PC Multiplayer Lobby with synced Host/Guest rules & server browser.
    #[allow(clippy::too_many_lines)]
    fn draw_multiplayer_lobby(&mut self, root_ui: &mut Ui) {
        let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
        let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

        let mp_modal_open = self.confirm_leave_mp_lobby
            || self.pending_room_transition.is_some()
            || self.confirm_kick_player.is_some();
        let conn_phase = self.net.connection_phase();
        let in_active_room = conn_phase.is_in_room();

        egui::CentralPanel::default()
            .frame(hud_panel_frame(RW_ACCENT_CYAN))
            .show(root_ui, |ui| {
                ui.add_enabled_ui(!mp_modal_open, |ui| {
                // Classic RW Top Bar: Back | Multiplayer | Tabs | Connection Phase + NAT + Mods + Audio shortcuts (`UI-014`, `UI-038`)
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                    if rw_menu_button(ui, "Back", RW_ACCENT_RED, Vec2::new(64.0, 26.0)).clicked() {
                        if in_active_room {
                            self.confirm_leave_mp_lobby = true;
                            self.pending_room_transition =
                                Some(PendingRoomTransition::LeaveToMainMenu);
                        } else {
                            self.leave_mp_lobby_and_reset();
                            self.restore_mp_host_core_only_if_active();
                            self.screen = ClientScreen::MainMenu;
                        }
                        self.audio.trigger(SfxCue::UiClick);
                    }
                    ui.label(
                        RichText::new("Multiplayer")
                            .strong()
                            .size(18.0)
                            .color(text_primary),
                    );
                    ui.add_space(2.0);
                    for (tab, lbl) in [
                        (LobbyTab::NostrPublicRelays, "Room Browser"),
                        (LobbyTab::LanAutoDiscovery, "LAN"),
                        (LobbyTab::DirectTicket, "Direct Join"),
                    ] {
                        let active = self.lobby_tab == tab;
                        if rw_tab_button(ui, lbl, active, RW_ACCENT_CYAN, Vec2::new(0.0, 26.0))
                            .clicked()
                        {
                            self.lobby_tab = tab;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                    }

                    let phase_col = match conn_phase {
                        MpConnectionPhase::LocalSetup => RW_BORDER_SLATE,
                        MpConnectionPhase::StartingHost | MpConnectionPhase::Joining => {
                            RW_ACCENT_AMBER
                        }
                        MpConnectionPhase::Advertising => RW_ACCENT_CYAN,
                        MpConnectionPhase::ConnectedHost | MpConnectionPhase::ConnectedGuest => {
                            RW_ACCENT_EMERALD
                        }
                    };
                    neon_badge(ui, conn_phase.label(), phase_col);
                    neon_badge(
                        ui,
                        if self.net.public_addr().is_some() {
                            "NAT: STUN OK"
                        } else {
                            "NAT: LAN/Direct"
                        },
                        if self.net.public_addr().is_some() {
                            RW_ACCENT_EMERALD
                        } else {
                            RW_ACCENT_AMBER
                        },
                    );
                    neon_badge(
                        ui,
                        &format!("Mods {}", short_hex(&self.mods.registry_hash())),
                        RW_ACCENT_CYAN,
                    );
                    // UI-038: Local audio convenience controls in lobby header
                    if rw_menu_button(
                        ui,
                        if self.audio.enabled { "Mute" } else { "Unmute" },
                        RW_BORDER_SLATE,
                        Vec2::new(56.0, 22.0),
                    )
                    .clicked()
                    {
                        self.settings.synth_sfx_enabled = !self.audio.enabled;
                        self.audio.set_all_volumes(
                            self.settings.synth_sfx_enabled,
                            self.settings.master_volume,
                            self.settings.sfx_volume,
                            self.settings.interface_volume,
                            self.settings.music_volume,
                        );
                        self.flush_settings();
                    }
                    if rw_menu_button(ui, "Track »", RW_BORDER_SLATE, Vec2::new(62.0, 22.0))
                        .on_hover_text("Skip to next procedural music track")
                        .clicked()
                    {
                        self.audio.next_music_track();
                    }
                });
                ui.separator();

                let body_h = (ui.available_height() - 4.0).max(160.0);
                let current_map = self
                    .maps
                    .get_clamped(self.skirmish.selected_map_idx)
                    .cloned();
                let mod_hash = self.mods.registry_hash();
                let guest_readonly =
                    !self.net.is_host && (self.net.is_p2p_connected() || self.net.connecting_in_progress);
                let room_locked = self.net.is_host
                    || self.net.is_p2p_connected()
                    || self.net.hosting_in_progress
                    || self.net.connecting_in_progress;
                let map_locked = room_locked;

                ui.columns(2, |cols| {
                    // Left Column: Host/Callsign Controls + Map Preview + Host-editable / Guest-read-only Rules
                    egui::ScrollArea::vertical()
                        .id_salt("mp_lobby_left_col")
                        .max_height(body_h)
                        .show(&mut cols[0], |ui| {
                            section_header(ui, "Room Setup", RW_ACCENT_CYAN);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("Callsign:").strong().size(11.5));
                                ui.add_enabled_ui(!room_locked, |ui| {
                                    let callsign_resp = ui
                                        .add(
                                            egui::TextEdit::singleline(&mut self.settings.callsign)
                                                .desired_width(136.0),
                                        )
                                        .on_disabled_hover_text(
                                            "Leave or close the current room to change your callsign.",
                                        );
                                    if callsign_resp.changed() {
                                        self.net.set_callsign(self.settings.callsign.clone());
                                    }
                                    if callsign_resp.lost_focus() {
                                        self.flush_settings();
                                    }
                                });
                            });

                            ui.add_space(4.0);
                            if !self.net.is_host && !self.net.is_p2p_connected() && !self.net.hosting_in_progress {
                                ui.horizontal_wrapped(|ui| {
                                    let joining = self.net.connecting_in_progress;
                                    let password = ui.add_enabled(!joining,
                                        egui::TextEdit::singleline(&mut self.net.room_password.0)
                                            .password(true)
                                            .hint_text("Room password (optional)")
                                            .desired_width(172.0)
                                            .char_limit(128),
                                    );
                                    if self.net.last_joined_ticket_rw1.is_some() {
                                        if !joining && (ui.button("Retry Join").clicked()
                                            || (password.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter))))
                                            && let Err(error) = self.net.retry_join(&self.maps, self.mods.registry_hash()) {
                                            self.net.status_message = error;
                                        }
                                        if ui.button("Cancel Join").clicked() {
                                            self.net.cancel_join();
                                        }
                                    }
                                });
                            }
                            // UI-038: Pre-host pack list summary, core-only choice & visibility explanation
                            if !room_locked {
                                let loaded_ids: Vec<String> = self
                                    .mods
                                    .loaded_mods()
                                    .into_iter()
                                    .map(|m| m.mod_id)
                                    .collect();
                                let visibility_note = match self.lobby_tab {
                                    LobbyTab::LanAutoDiscovery => {
                                        "Visibility: Local network (UDP broadcast only)"
                                    }
                                    LobbyTab::NostrPublicRelays => {
                                        "Visibility: Public room browser (Nostr relays + ticket)"
                                    }
                                    LobbyTab::DirectTicket => {
                                        "Visibility: Unlisted direct invite (rw1: ticket only)"
                                    }
                                };
                                ui.label(
                                    RichText::new(visibility_note)
                                        .size(10.5)
                                        .color(text_muted),
                                );
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "Active Packs: {}",
                                            loaded_ids.join(", ")
                                        ))
                                        .size(10.5)
                                        .color(text_muted),
                                    );
                                    let mut core_only_checked = self.mp_host_core_only;
                                    if (loaded_ids.len() > 1 || self.mp_host_core_only)
                                        && ui
                                            .checkbox(
                                                &mut core_only_checked,
                                                "Core Only Room",
                                            )
                                            .on_hover_text(
                                                "Reload with only core data before advertising so guests without optional mods can join.",
                                            )
                                            .changed()
                                    {
                                        self.set_mp_host_core_only(core_only_checked);
                                    }
                                });
                            }

                            // Host / Close / Start / Leave action strip (routed through unified transition guard `UI-005`)
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                                if self.net.is_host {
                                    if rw_menu_button(
                                        ui,
                                        "Close Room",
                                        RW_ACCENT_RED,
                                        Vec2::new(108.0, 26.0),
                                    )
                                    .on_hover_text(
                                        "Close this hosted room and disconnect any joined guests",
                                    )
                                    .clicked()
                                    {
                                        self.pending_room_transition =
                                            Some(PendingRoomTransition::CloseRoom);
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                } else if !guest_readonly
                                    && let Some(map_entry) = &current_map
                                {
                                    let host_mode = match self.lobby_tab {
                                        LobbyTab::LanAutoDiscovery => P2pMode::LanDiscovery,
                                        LobbyTab::NostrPublicRelays => P2pMode::NostrP2p,
                                        LobbyTab::DirectTicket => P2pMode::DirectTicket,
                                    };
                                    let host_btn_lbl = if self.net.hosting_in_progress {
                                        "Starting Room..."
                                    } else {
                                        match self.lobby_tab {
                                            LobbyTab::LanAutoDiscovery => "Host LAN Room",
                                            LobbyTab::NostrPublicRelays => "Host Online Room",
                                            LobbyTab::DirectTicket => "Host Direct Room",
                                        }
                                    };
                                    if rw_menu_button(
                                        ui,
                                        host_btn_lbl,
                                        RW_ACCENT_EMERALD,
                                        Vec2::new(138.0, 26.0),
                                    )
                                    .clicked()
                                        && !self.net.hosting_in_progress
                                    {
                                        self.net.set_host_max_players(map_entry.max_players);
                                        self.sync_host_lobby_rules();
                                        match self.net.start_host_room(host_mode, map_entry, mod_hash)
                                        {
                                            Ok(()) => {
                                                self.audio.trigger(SfxCue::BuildConfirm);
                                            }
                                            Err(err) => {
                                                self.net.status_message = err;
                                                self.audio.trigger(SfxCue::ErrorAlert);
                                            }
                                        }
                                    }
                                }

                                let (active_players, mp_same_team_warning, can_start, disabled_tip) =
                                    self.host_mp_launch_validation();
                                let _ = active_players;
                                if self.net.is_host && self.net.hosted_ticket_rw1.is_some() {
                                    let start_lbl = if self.net.is_p2p_connected() {
                                        "Start Match"
                                    } else {
                                        "Start vs AI"
                                    };
                                    let start_clicked = ui
                                        .add_enabled_ui(can_start, |ui| {
                                            rw_menu_button(
                                                ui,
                                                start_lbl,
                                                RW_ACCENT_CYAN,
                                                Vec2::new(118.0, 26.0),
                                            )
                                            .on_disabled_hover_text(disabled_tip)
                                            .clicked()
                                        })
                                        .inner;
                                    if start_clicked {
                                        let seed = self.skirmish.seed;
                                        let map_id = self
                                            .net
                                            .active_lobby_map_id
                                            .clone()
                                            .or_else(|| current_map.as_ref().map(|m| m.id.clone()))
                                            .unwrap_or_else(|| String::from("dual_ridge"));
                                        self.try_host_start_multiplayer_match(&map_id, seed);
                                    }
                                } else if guest_readonly {
                                    neon_badge(
                                        ui,
                                        if self.net.connecting_in_progress {
                                            "Connecting to Host..."
                                        } else {
                                            "Connected — Waiting for Host"
                                        },
                                        if self.net.connecting_in_progress {
                                            RW_ACCENT_AMBER
                                        } else {
                                            RW_ACCENT_EMERALD
                                        },
                                    );
                                    if rw_menu_button(
                                        ui,
                                        "Leave Room",
                                        RW_ACCENT_RED,
                                        Vec2::new(92.0, 24.0),
                                    )
                                    .clicked()
                                    {
                                        self.pending_room_transition =
                                            Some(PendingRoomTransition::LeaveRoom);
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                }
                                if let Some(shared_team) = mp_same_team_warning {
                                    elevated_card_frame(RW_ACCENT_AMBER).show(ui, |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(format!(
                                                    "Assign at least 2 opposing teams before launching (all active players are on Team {}).",
                                                    shared_team.saturating_add(1),
                                                ))
                                                .size(11.0)
                                                .color(RW_ACCENT_AMBER),
                                            )
                                            .wrap(),
                                        );
                                    });
                                }
                            });

                            ui.add_space(6.0);
                            // Map selector (locked while hosting or connected so peers never diverge, `#336 #5`)
                            let map_count = self.maps.entries.len().max(1);
                            let map_lbl = {
                                let displayed_map = if guest_readonly {
                                    self.active_lobby_map_readonly()
                                } else {
                                    self.maps.get_clamped(self.skirmish.selected_map_idx)
                                };
                                displayed_map.map_or_else(
                                    || format!("Dual Ridge ({}p)", self.net.max_players),
                                    |m| format!("{} ({}p)", m.name, m.max_players),
                                )
                            };
                            let map_locked_tip =
                                "Map selection is locked while hosting or connected to a room.";
                            let (prev_mp_map, next_mp_map) = egui::Sides::new().show(
                                ui,
                                |ui| {
                                    let prev = ui
                                        .add_enabled_ui(!map_locked, |ui| {
                                            rw_menu_button(
                                                ui,
                                                "<",
                                                RW_ACCENT_CYAN,
                                                Vec2::new(24.0, 22.0),
                                            )
                                            .on_disabled_hover_text(map_locked_tip)
                                            .clicked()
                                        })
                                        .inner;
                                    egui::Frame::new()
                                        .fill(Color32::from_rgba_unmultiplied(44, 34, 18, 232))
                                        .stroke(Stroke::new(
                                            1.0,
                                            RW_ACCENT_AMBER.gamma_multiply(0.75),
                                        ))
                                        .corner_radius(CornerRadius::same(2))
                                        .inner_margin(egui::Margin::symmetric(6, 2))
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&map_lbl)
                                                        .strong()
                                                        .size(11.0)
                                                        .color(RW_ACCENT_AMBER),
                                                )
                                                .truncate(),
                                            )
                                            .on_hover_text(&map_lbl);
                                        });
                                    prev
                                },
                                |ui| {
                                    let pick_clicked = ui
                                        .add_enabled_ui(!map_locked, |ui| {
                                            rw_menu_button(
                                                ui,
                                                if self.mp_map_picker_open {
                                                    "Hide"
                                                } else {
                                                    "Maps"
                                                },
                                                if self.mp_map_picker_open {
                                                    RW_ACCENT_AMBER
                                                } else {
                                                    RW_BORDER_SLATE
                                                },
                                                Vec2::new(42.0, 22.0),
                                            )
                                            .on_hover_text("Search and pick from all maps")
                                            .on_disabled_hover_text(map_locked_tip)
                                            .clicked()
                                        })
                                        .inner;
                                    if pick_clicked {
                                        self.mp_map_picker_open = !self.mp_map_picker_open;
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                    ui.add_enabled_ui(!map_locked, |ui| {
                                        rw_menu_button(
                                            ui,
                                            ">",
                                            RW_ACCENT_CYAN,
                                            Vec2::new(24.0, 22.0),
                                        )
                                        .on_disabled_hover_text(map_locked_tip)
                                        .clicked()
                                    })
                                    .inner
                                },
                            );
                            if prev_mp_map || next_mp_map {
                                let step = if prev_mp_map { map_count - 1 } else { 1 };
                                self.select_lobby_map((self.skirmish.selected_map_idx + step) % map_count);
                                self.audio.trigger(SfxCue::UiClick);
                            }
                            if !map_locked && self.mp_map_picker_open {
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    ui.selectable_value(&mut self.mp_mod_maps_only, None, "All");
                                    ui.selectable_value(&mut self.mp_mod_maps_only, Some(false), "Installed");
                                    ui.selectable_value(&mut self.mp_mod_maps_only, Some(true), "Mods");
                                });
                                ui.horizontal(|ui| {
                                    let sw = (ui.available_width() - 46.0).clamp(100.0, 240.0);
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.mp_map_search)
                                            .hint_text("Search maps...")
                                            .desired_width(sw),
                                    );
                                    if !self.mp_map_search.is_empty()
                                        && rw_menu_button(
                                            ui,
                                            "Clr",
                                            RW_BORDER_SLATE,
                                            Vec2::new(34.0, 20.0),
                                        )
                                        .clicked()
                                    {
                                        self.mp_map_search.clear();
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                });
                                ui.add_space(2.0);
                                let mut selected_map = None;
                                let mq = self.mp_map_search.trim().to_ascii_lowercase();
                                egui::ScrollArea::vertical()
                                    .id_salt("mp_lobby_map_picker")
                                    .max_height(104.0)
                                    .show(ui, |ui| {
                                        let row_w = (ui.available_width() - 8.0).max(140.0);
                                        let mut found_any = false;
                                        for (idx, entry) in self.maps.entries.iter().enumerate() {
                                            if self.mp_mod_maps_only.is_some_and(|mods| self.maps.is_mod_map(&entry.id) != mods) {
                                                continue;
                                            }
                                            if !mq.is_empty()
                                                && !entry.name.to_ascii_lowercase().contains(&mq)
                                                && !entry.id.to_ascii_lowercase().contains(&mq)
                                                && !biome_label(entry.biome)
                                                    .to_ascii_lowercase()
                                                    .contains(&mq)
                                            {
                                                continue;
                                            }
                                            found_any = true;
                                            let selected = self.skirmish.selected_map_idx == idx;
                                            let col = if selected {
                                                biome_accent_color(entry.biome)
                                            } else {
                                                RW_BORDER_SLATE
                                            };
                                            let lbl = format!(
                                                "[{}p] {} — {}",
                                                entry.max_players,
                                                entry.name,
                                                biome_label(entry.biome)
                                            );
                                            if rw_menu_button(
                                                ui,
                                                &lbl,
                                                col,
                                                Vec2::new(row_w, 20.0),
                                            )
                                            .clicked()
                                            {
                                                selected_map = Some(idx);
                                                self.mp_map_picker_open = false;
                                                self.audio.trigger(SfxCue::UiClick);
                                            }
                                        }
                                        if !found_any {
                                            ui.label(
                                                RichText::new("No maps match search.")
                                                    .size(10.5)
                                                    .color(rgba8_to_color32(
                                                        CYBERPUNK_HUD.text_muted,
                                                    )),
                                            );
                                        }
                                    });
                                if let Some(index) = selected_map { self.select_lobby_map(index); }
                            }

                            // UI-012: Map source + lock reason + explicit Change Map & Rehost action
                            let displayed_map_is_mod = {
                                let m = if guest_readonly {
                                    self.active_lobby_map_readonly()
                                } else {
                                    self.maps.get_clamped(self.skirmish.selected_map_idx)
                                };
                                m.map(|entry| self.maps.is_mod_map(&entry.id))
                            };
                            if let Some(is_mod_map) = displayed_map_is_mod {
                                let source_lbl = if is_mod_map {
                                    "Source: Mod Map"
                                } else {
                                    "Source: Installed"
                                };
                                ui.horizontal_wrapped(|ui| {
                                    neon_badge(ui, source_lbl, RW_ACCENT_CYAN);
                                    if map_locked {
                                        neon_badge(
                                            ui,
                                            "Map Locked (Pinned to Ticket Digest)",
                                            RW_ACCENT_AMBER,
                                        );
                                    }
                                    if self.net.is_host
                                        && rw_menu_button(
                                            ui,
                                            "Change Map & Rehost",
                                            RW_ACCENT_AMBER,
                                            Vec2::new(134.0, 20.0),
                                        )
                                        .on_hover_text(
                                            "Closes the current room ticket so you can pick another map and host a fresh room",
                                        )
                                        .clicked()
                                    {
                                        self.pending_room_transition =
                                            Some(PendingRoomTransition::ChangeMapAndRehost);
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                });
                                ui.add_space(2.0);
                            }
                            let preview_map = if guest_readonly {
                                self.active_lobby_map_readonly().cloned()
                            } else {
                                current_map.clone()
                            };
                            if let Some(entry) = &preview_map {
                                ui.add_space(4.0);
                                let pw = (ui.available_width() - 12.0).clamp(160.0, 260.0);
                                let mp_seats: Vec<(u8, u8)> = self
                                    .net
                                    .roster
                                    .iter()
                                    .filter(|e| e.connected && !self.net.is_spectator(e.player))
                                    .map(|e| {
                                        (
                                            self.net.start_position(e.player),
                                            self.net.player_color_index(e.player),
                                        )
                                    })
                                    .collect();
                                draw_map_preview_box_with_seats(
                                    ui,
                                    entry,
                                    Vec2::new(pw, 134.0),
                                    &mp_seats,
                                );
                            }

                            ui.add_space(6.0);
                            section_header(ui, "Match Rules", RW_ACCENT_AMBER);
                            let rules_changed =
                                self.draw_skirmish_rules_panel(ui, guest_readonly, true);
                            if rules_changed && !guest_readonly {
                                self.sync_host_lobby_rules();
                            }
                        });

                    // Right Column: Players/Teams/Ready Roster + Room Browser / Direct Join + Lobby Chat
                    egui::ScrollArea::vertical()
                        .id_salt("mp_lobby_right_col")
                        .max_height(body_h)
                        .show(&mut cols[1], |ui| {
                            // Status line
                            elevated_card_frame(RW_ACCENT_CYAN).show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&self.net.status_message)
                                            .size(11.0)
                                            .color(RW_ACCENT_CYAN),
                                    )
                                    .wrap(),
                                );
                            });

                            ui.add_space(6.0);
                            // Players Roster (section_header on its own line — ZERO underline painting over buttons!)
                            let connected_n = self
                                .net
                                .roster
                                .iter()
                                .filter(|p| p.connected)
                                .count()
                                .max(1);
                            section_header(
                                ui,
                                &format!("Players ({connected_n}/{})", self.net.max_players),
                                RW_ACCENT_CYAN,
                            );
                            let in_room_or_host = self.net.is_host || self.net.is_p2p_connected();
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                                let local_ready = self
                                    .net
                                    .roster
                                    .iter()
                                    .find(|e| e.player == self.net.local_player_slot)
                                    .is_some_and(|e| e.ready);
                                if ui
                                    .add_enabled_ui(in_room_or_host, |ui| {
                                        rw_menu_button(
                                            ui,
                                            if local_ready {
                                                "Ready: On"
                                            } else {
                                                "Ready: Off"
                                            },
                                            if local_ready {
                                                RW_ACCENT_EMERALD
                                            } else {
                                                RW_ACCENT_AMBER
                                            },
                                            Vec2::new(96.0, 22.0),
                                        )
                                        .on_disabled_hover_text(
                                            "Host or join a room to mark yourself Ready.",
                                        )
                                        .clicked()
                                    })
                                    .inner
                                {
                                    let _ = self.net.toggle_local_ready();
                                    self.audio.trigger(SfxCue::UiClick);
                                }
                                if self.net.is_host {
                                    if rw_menu_button(
                                        ui,
                                        "+ Add AI",
                                        RW_ACCENT_EMERALD,
                                        Vec2::new(72.0, 22.0),
                                    )
                                    .on_hover_text("Add a computer opponent slot to this room")
                                    .clicked()
                                    {
                                        if self.net.add_lobby_ai().is_some() {
                                            self.audio.trigger(SfxCue::BuildConfirm);
                                        } else {
                                            self.audio.trigger(SfxCue::ErrorAlert);
                                        }
                                    }
                                    if rw_menu_button(
                                        ui,
                                        "FFA",
                                        RW_ACCENT_CYAN,
                                        Vec2::new(46.0, 22.0),
                                    )
                                    .clicked()
                                    {
                                        self.net.assign_roster_ffa();
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                    if rw_menu_button(
                                        ui,
                                        "2 Teams",
                                        RW_ACCENT_AMBER,
                                        Vec2::new(66.0, 22.0),
                                    )
                                    .clicked()
                                    {
                                        self.net.assign_roster_two_teams();
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                    if rw_menu_button(
                                        ui,
                                        "3 Teams",
                                        RW_ACCENT_AMBER,
                                        Vec2::new(66.0, 22.0),
                                    )
                                    .clicked()
                                    {
                                        self.net.assign_roster_three_teams();
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                    if rw_menu_button(
                                        ui,
                                        "All Spec",
                                        RW_BORDER_SLATE,
                                        Vec2::new(62.0, 22.0),
                                    )
                                    .on_hover_text("Move all human players into Spectator mode")
                                    .clicked()
                                    {
                                        self.net.set_all_humans_spectator(true);
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                    let mut room_lock = self.net.room_locked();
                                    if ui.checkbox(&mut room_lock, "Lock Room").changed() {
                                        self.net.set_room_locked(room_lock);
                                    }
                                    let mut locked = self.net.lobby_rules().lock_teams;
                                    if ui
                                        .checkbox(&mut locked, "Lock Teams")
                                        .on_hover_text("Lock team assignments before match launch")
                                        .changed()
                                    {
                                        self.net.set_lock_teams(locked);
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                } else if self.net.lobby_rules().lock_teams {
                                    neon_badge(ui, "Teams Locked", RW_ACCENT_AMBER);
                                }
                            });

                            ui.add_space(4.0);
                            let roster_snapshot = self.net.roster.clone();
                            let teams_locked = self.net.lobby_rules().lock_teams;
                            let max_team_slots = self.net.max_players.clamp(2, 10);
                            for entry in &roster_snapshot {
                                let is_ai = self.net.is_lobby_ai(entry.player);
                                let is_spec = self.net.is_spectator(entry.player);
                                let is_local = entry.player == self.net.local_player_slot;
                                ui.horizontal_wrapped(|ui| {
                                    let p_color_idx = self.net.player_color_index(entry.player);
                                    let tcol = team_color32(usize::from(p_color_idx));
                                    let can_pick_color = self.net.is_host || is_local;
                                    let (sw_rect, sw_resp) = ui.allocate_exact_size(
                                        Vec2::splat(20.0),
                                        if can_pick_color {
                                            Sense::click()
                                        } else {
                                            Sense::hover()
                                        },
                                    );
                                    ui.painter().rect_filled(sw_rect, CornerRadius::same(3), tcol);
                                    ui.painter().rect_stroke(
                                        sw_rect,
                                        CornerRadius::same(3),
                                        Stroke::new(1.0, Color32::WHITE),
                                        StrokeKind::Inside,
                                    );
                                    draw_outlined_text(
                                        ui.painter(),
                                        sw_rect.center(),
                                        Align2::CENTER_CENTER,
                                        team_shape_glyph(TeamId(entry.team)),
                                        FontId::proportional(10.0),
                                        Color32::WHITE,
                                    );
                                    if can_pick_color
                                        && sw_resp
                                            .on_hover_text(
                                                "Click to cycle distinct player color (skips used colors)",
                                            )
                                            .clicked()
                                    {
                                        self.net.cycle_player_color(entry.player);
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                    neon_badge(ui, &format!("P{}", entry.player.0 + 1), tcol);
                                    let name_str = if entry.connected {
                                        entry.player_name.clone()
                                    } else {
                                        format!("{} (Offline)", entry.player_name)
                                    };
                                    ui.label(
                                        RichText::new(name_str)
                                            .strong()
                                            .size(12.0)
                                            .color(text_primary),
                                    );
                                    // UI-013: Occupant-annotated Start selector; Host can reassign or
                                    // atomically swap ANY human or AI seat; Guests see occupied labels!
                                    let can_edit_start = !is_spec
                                        && in_room_or_host
                                        && (self.net.is_host
                                            || (is_local && !teams_locked));
                                    if can_edit_start {
                                        let cur_start = self.net.start_position(entry.player);
                                        egui::ComboBox::from_id_salt(("start", entry.player.0))
                                            .selected_text(format!("Start {}", cur_start + 1))
                                            .width(86.0)
                                            .show_ui(ui, |ui| {
                                                for start in 0..max_team_slots {
                                                    let occ = self
                                                        .net
                                                        .occupant_at_start(start)
                                                        .filter(|o| o.player != entry.player)
                                                        .map(|o| o.player_name.clone());
                                                    let item_lbl = match &occ {
                                                        Some(who) if self.net.is_host => {
                                                            format!("Start {} (Swap: {who})", start + 1)
                                                        }
                                                        Some(who) => {
                                                            format!("Start {} (Taken: {who})", start + 1)
                                                        }
                                                        None => format!("Start {}", start + 1),
                                                    };
                                                    let selectable = self.net.is_host || occ.is_none();
                                                    if ui
                                                        .add_enabled(
                                                            selectable,
                                                            egui::Button::new(item_lbl),
                                                        )
                                                        .clicked()
                                                    {
                                                        let res = if self.net.is_host {
                                                            self.net.host_assign_or_swap_start(
                                                                entry.player,
                                                                start,
                                                            )
                                                        } else {
                                                            self.net.request_self_move(start)
                                                        };
                                                        if let Err(reason) = res {
                                                            self.net.status_message = reason;
                                                            self.audio.trigger(SfxCue::ErrorAlert);
                                                        } else {
                                                            self.audio.trigger(SfxCue::UiClick);
                                                        }
                                                    }
                                                }
                                            });
                                    } else if !is_spec {
                                        ui.label(format!("Start {}", self.net.start_position(entry.player) + 1));
                                    }
                                    if !is_spec && self.net.is_host {
                                        if rw_menu_button(
                                            ui,
                                            &format!("Team {}", entry.team + 1),
                                            RW_ACCENT_AMBER,
                                            Vec2::new(62.0, 20.0),
                                        )
                                        .on_hover_text("Click to change player team")
                                        .clicked()
                                        {
                                            self.net.cycle_roster_player_team(entry.player);
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    } else if !is_spec
                                        && in_room_or_host
                                        && is_local
                                        && !is_ai
                                        && !teams_locked
                                    {
                                        if rw_menu_button(
                                            ui,
                                            &format!("Team {}", entry.team + 1),
                                            RW_ACCENT_AMBER,
                                            Vec2::new(62.0, 20.0),
                                        )
                                        .on_hover_text("Click to request switching your team")
                                        .clicked()
                                        {
                                            let next_team = (entry.team + 1) % max_team_slots;
                                            if let Err(err) =
                                                self.net.request_team_change(TeamId(next_team))
                                            {
                                                self.net.status_message = err;
                                                self.audio.trigger(SfxCue::ErrorAlert);
                                            } else {
                                                self.audio.trigger(SfxCue::UiClick);
                                            }
                                        }
                                    } else if !is_spec {
                                        neon_badge(
                                            ui,
                                            &format!("Team {}", entry.team + 1),
                                            RW_ACCENT_AMBER,
                                        );
                                    }
                                    if !is_spec {
                                        let idx = usize::from(entry.player.0);
                                        if self.net.is_host {
                                            let mut current = self
                                                .net
                                                .mp_player_starting_units
                                                .get(&entry.player)
                                                .copied();
                                            if starting_units_override(ui, idx, &mut current) {
                                                if let Some(preset) = current {
                                                    self.net
                                                        .mp_player_starting_units
                                                        .insert(entry.player, preset);
                                                } else {
                                                    self.net
                                                        .mp_player_starting_units
                                                        .remove(&entry.player);
                                                }
                                                self.sync_host_lobby_rules();
                                                self.audio.trigger(SfxCue::UiClick);
                                            }
                                        } else if let Some(&preset) = self.net.lobby_rules().player_starting_units.get(&entry.player.0) {
                                            neon_badge(ui, starting_units_label(preset), RW_ACCENT_CYAN);
                                        }
                                    }
                                    if is_ai {
                                        let diff = self
                                            .net
                                            .lobby_ai_difficulty(entry.player)
                                            .unwrap_or(AiDifficulty::Medium);
                                        if self.net.is_host {
                                            if rw_menu_button(
                                                ui,
                                                diff.label(),
                                                RW_ACCENT_EMERALD,
                                                Vec2::new(78.0, 20.0),
                                            )
                                            .on_hover_text("Click to cycle computer difficulty")
                                            .clicked()
                                            {
                                                let _ = self.net.set_lobby_ai_difficulty(
                                                    entry.player,
                                                    diff.next(),
                                                );
                                                self.audio.trigger(SfxCue::UiClick);
                                            }
                                            if rw_menu_button(
                                                ui,
                                                "Remove",
                                                RW_ACCENT_RED,
                                                Vec2::new(58.0, 20.0),
                                            )
                                            .clicked()
                                            {
                                                let _ = self.net.remove_lobby_ai(entry.player);
                                                self.audio.trigger(SfxCue::UiClick);
                                            }
                                        } else {
                                            neon_badge(ui, diff.label(), RW_ACCENT_EMERALD);
                                        }
                                    } else {
                                        let can_toggle_spec =
                                            in_room_or_host && (self.net.is_host || is_local);
                                        let spec_enabled = self.net.is_host || !teams_locked;
                                        if can_toggle_spec {
                                            let spec_clicked = ui
                                                .add_enabled_ui(spec_enabled, |ui| {
                                                    rw_menu_button(
                                                        ui,
                                                        if is_spec { "Spectator" } else { "Player" },
                                                        if is_spec {
                                                            RW_ACCENT_CYAN
                                                        } else {
                                                            RW_BORDER_SLATE
                                                        },
                                                        Vec2::new(68.0, 20.0),
                                                    )
                                                    .on_hover_text(
                                                        "Toggle Observer / Spectator mode",
                                                    )
                                                    .on_disabled_hover_text(
                                                        "Spectator toggle is disabled while Teams are Locked by the Host.",
                                                    )
                                                    .clicked()
                                                })
                                                .inner;
                                            if spec_clicked {
                                                self.net.set_spectator(entry.player, !is_spec);
                                                self.audio.trigger(SfxCue::UiClick);
                                            }
                                        } else if is_spec {
                                            neon_badge(ui, "Spectator", RW_ACCENT_CYAN);
                                        }
                                        neon_badge(
                                            ui,
                                            if entry.mod_verified {
                                                "Mods OK"
                                            } else {
                                                "Mismatch"
                                            },
                                            if entry.mod_verified {
                                                RW_ACCENT_EMERALD
                                            } else {
                                                RW_ACCENT_RED
                                            },
                                        );
                                        let is_ready = entry.ready && entry.connected;
                                        neon_badge(
                                            ui,
                                            if is_ready { "Ready" } else { "Waiting" },
                                            if is_ready {
                                                RW_ACCENT_EMERALD
                                            } else {
                                                RW_ACCENT_AMBER
                                            },
                                        );
                                        if self.net.is_host
                                            && entry.player != self.net.local_player_slot
                                            && rw_menu_button(
                                                ui,
                                                "Kick",
                                                RW_ACCENT_RED,
                                                Vec2::new(44.0, 20.0),
                                            )
                                            .on_hover_text(format!(
                                                "Kick {} from this room",
                                                entry.player_name
                                            ))
                                            .clicked()
                                        {
                                            self.confirm_kick_player =
                                                Some((entry.player, entry.player_name.clone()));
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                });
                            }

                            ui.add_space(8.0);
                            // Active Discovery Server List or Direct Ticket Pane
                            self.draw_mp_discovery_or_direct(ui, current_map.as_ref(), mod_hash);

                            ui.add_space(8.0);
                            section_header(ui, "Lobby Chat", RW_ACCENT_CYAN);
                            egui::ScrollArea::vertical()
                                .id_salt("mp_lobby_chat_scroll")
                                .max_height(88.0)
                                .auto_shrink([false, true])
                                .stick_to_bottom(true)
                                .show(ui, |ui| {
                                    if self.net.lobby_chat.is_empty() {
                                        ui.label(
                                            RichText::new("No chat messages yet.")
                                                .size(11.0)
                                                .color(text_muted),
                                        );
                                    } else {
                                        for (sender, line) in &self.net.lobby_chat {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!("[{sender}] {line}"))
                                                        .size(11.5)
                                                        .color(text_primary),
                                                )
                                                .wrap(),
                                            );
                                        }
                                    }
                                });
                            let can_chat = self.net.can_send_lobby_chat();
                            ui.add_enabled_ui(can_chat, |ui| {
                                ui.horizontal(|ui| {
                                    let input_w = (ui.available_width() - 74.0).max(120.0);
                                    let hint = if can_chat {
                                        "Type a message..."
                                    } else {
                                        "Host or join a room to chat..."
                                    };
                                    let resp = ui.add(
                                        egui::TextEdit::singleline(&mut self.net.lobby_chat_draft)
                                            .hint_text(hint)
                                            .desired_width(input_w),
                                    );
                                    let send_clicked = rw_menu_button(
                                        ui,
                                        "Send",
                                        if can_chat {
                                            RW_ACCENT_CYAN
                                        } else {
                                            RW_BORDER_SLATE
                                        },
                                        Vec2::new(62.0, 22.0),
                                    )
                                    .on_disabled_hover_text(
                                        "Host or join a room before sending lobby chat.",
                                    )
                                    .clicked();
                                    if (send_clicked
                                        || (resp.lost_focus()
                                            && ui.input(|i| i.key_pressed(Key::Enter))))
                                        && !self.net.lobby_chat_draft.trim().is_empty()
                                    {
                                        let msg = std::mem::take(&mut self.net.lobby_chat_draft);
                                        self.net.send_lobby_chat(msg);
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                });
                            });
                        });
                });
                });
            });

        // Named Kick confirmation modal (`UI-013`)
        if let Some((target_pid, target_name)) = self.confirm_kick_player.clone()
            && let Some(confirmed) = draw_confirm_modal(
                root_ui.ctx(),
                "rw_confirm_kick_player",
                "Kick Player?",
                &format!(
                    "Kick '{target_name}' (P{}) from this room?",
                    target_pid.0 + 1
                ),
                "Kick",
                RW_ACCENT_RED,
            )
        {
            self.confirm_kick_player = None;
            if confirmed {
                self.net.kick_player(target_pid, "Kicked by Host");
            }
            self.audio.trigger(SfxCue::UiClick);
        }

        // Unified active-room transition guard modal (`UI-005`, `UI-012`)
        if self.confirm_leave_mp_lobby && self.pending_room_transition.is_none() {
            self.pending_room_transition = Some(PendingRoomTransition::LeaveToMainMenu);
        }
        if let Some(transition) = self.pending_room_transition.clone() {
            let active_room_desc = if self.net.is_host {
                format!("hosted room '{}'", self.net.host_room_code)
            } else {
                String::from("the current multiplayer room")
            };
            let (title, prompt, confirm_lbl) = match &transition {
                PendingRoomTransition::CloseRoom => (
                    "Close Hosted Room?",
                    format!("Close {active_room_desc} and disconnect any joined guests?"),
                    "Close Room",
                ),
                PendingRoomTransition::LeaveRoom => (
                    "Leave Multiplayer Room?",
                    format!("Disconnect from {active_room_desc}?"),
                    "Leave Room",
                ),
                PendingRoomTransition::LeaveToMainMenu => (
                    "Leave Multiplayer Room?",
                    if self.net.is_host {
                        format!("Close {active_room_desc} and return to the Main Menu?")
                    } else {
                        format!("Disconnect from {active_room_desc} and return to the Main Menu?")
                    },
                    "Disconnect",
                ),
                PendingRoomTransition::ChangeMapAndRehost => (
                    "Change Map & Rehost?",
                    format!(
                        "Changing the map closes {active_room_desc} and disconnects current guests so you can pick a new map and host a fresh room."
                    ),
                    "Close & Pick Map",
                ),
                PendingRoomTransition::SwitchToDirectTicket { room_code, .. } => (
                    "Switch Multiplayer Room?",
                    format!(
                        "Disconnect from {active_room_desc} and join direct room '{room_code}'?"
                    ),
                    "Switch Room",
                ),
                PendingRoomTransition::SwitchToDiscoveryLobby {
                    room_code,
                    host_name,
                    ..
                } => (
                    "Switch Multiplayer Room?",
                    format!(
                        "Disconnect from {active_room_desc} and join '{room_code}' hosted by {host_name}?"
                    ),
                    "Switch Room",
                ),
            };
            if let Some(confirmed) = draw_confirm_modal(
                root_ui.ctx(),
                "rw_confirm_room_transition",
                title,
                &prompt,
                confirm_lbl,
                RW_ACCENT_RED,
            ) {
                self.pending_room_transition = None;
                self.confirm_leave_mp_lobby = false;
                if confirmed {
                    match transition {
                        PendingRoomTransition::CloseRoom | PendingRoomTransition::LeaveRoom => {
                            self.leave_mp_lobby_and_reset();
                        }
                        PendingRoomTransition::LeaveToMainMenu => {
                            self.leave_mp_lobby_and_reset();
                            self.restore_mp_host_core_only_if_active();
                            self.screen = ClientScreen::MainMenu;
                        }
                        PendingRoomTransition::ChangeMapAndRehost => {
                            self.leave_mp_lobby_and_reset();
                            self.mp_map_picker_open = true;
                        }
                        PendingRoomTransition::SwitchToDirectTicket {
                            ticket_rw1,
                            local_map_hash,
                            map_id_hint,
                            ..
                        } => {
                            self.leave_mp_lobby_and_reset();
                            self.net.join_ticket_input.clone_from(&ticket_rw1);
                            if let Err(err) = self.net.start_connect_to_ticket(
                                &ticket_rw1,
                                local_map_hash,
                                self.mods.registry_hash(),
                                map_id_hint,
                                std::time::Duration::from_secs(3),
                            ) {
                                self.net.status_message = err;
                                self.audio.trigger(SfxCue::ErrorAlert);
                            }
                        }
                        PendingRoomTransition::SwitchToDiscoveryLobby {
                            ticket_rw1,
                            local_map_hash,
                            map_id,
                            fog_mode,
                            ..
                        } => {
                            self.leave_mp_lobby_and_reset();
                            self.net.join_ticket_input.clone_from(&ticket_rw1);
                            self.net.active_lobby_fog_mode = Some(fog_mode);
                            if let Err(err) = self.net.start_connect_to_ticket(
                                &ticket_rw1,
                                local_map_hash,
                                self.mods.registry_hash(),
                                Some(map_id),
                                std::time::Duration::from_secs(3),
                            ) {
                                self.net.status_message = err;
                                self.audio.trigger(SfxCue::ErrorAlert);
                            }
                        }
                    }
                }
                self.audio.trigger(SfxCue::UiClick);
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn draw_mp_discovery_or_direct(
        &mut self,
        ui: &mut Ui,
        current_map: Option<&MapCatalogEntry>,
        mod_hash: [u8; 32],
    ) {
        let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);
        match self.lobby_tab {
            LobbyTab::LanAutoDiscovery => {
                section_header(ui, "LAN Rooms", RW_ACCENT_CYAN);
                ui.horizontal(|ui| {
                    if rw_menu_button(ui, "Refresh", RW_ACCENT_AMBER, Vec2::new(76.0, 22.0))
                        .clicked()
                        && let Some(m) = current_map
                    {
                        self.net.refresh_discovery(m, mod_hash);
                        self.audio.trigger(SfxCue::UiClick);
                    }
                    ui.label(
                        RichText::new("Local UDP broadcast discovery (port 37778)")
                            .size(11.0)
                            .color(text_muted),
                    );
                });
                if let Some(err) = &self.net.last_lan_error {
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("LAN error: {err}"))
                                .size(11.0)
                                .color(RW_ACCENT_RED),
                        )
                        .wrap(),
                    );
                }
                ui.add_space(4.0);
                let lan_list = self.net.lan_lobbies.clone();
                if lan_list.is_empty() {
                    ui.label(
                        RichText::new("No LAN rooms found yet. Host a room or click Refresh.")
                            .size(11.0)
                            .color(text_muted),
                    );
                } else {
                    for lobby in &lan_list {
                        let matched_map = if lobby.map_hash == [0; 32] {
                            self.maps.entries.iter().find(|m| m.id == lobby.map_id)
                        } else {
                            self.maps
                                .entries
                                .iter()
                                .find(|m| m.content_hash == lobby.map_hash)
                        };
                        let target_hash = matched_map.map_or([0; 32], |m| m.content_hash);
                        let map_installed = matched_map.is_some();
                        let map_hash_mismatch = !map_installed
                            && lobby.map_hash != [0; 32]
                            && self.maps.entries.iter().any(|m| m.id == lobby.map_id);
                        if let Some(transition) = draw_lobby_row(
                            ui,
                            lobby,
                            &mut self.net,
                            target_hash,
                            map_installed,
                            map_hash_mismatch,
                            mod_hash,
                            &mut self.audio,
                        ) {
                            self.pending_room_transition = Some(transition);
                        }
                    }
                }
            }
            LobbyTab::NostrPublicRelays => {
                section_header(ui, "Public Room Browser", RW_ACCENT_CYAN);
                ui.horizontal(|ui| {
                    if rw_menu_button(ui, "Refresh", RW_ACCENT_AMBER, Vec2::new(76.0, 22.0))
                        .clicked()
                        && let Some(m) = current_map
                    {
                        self.net.refresh_discovery(m, mod_hash);
                        self.audio.trigger(SfxCue::UiClick);
                    }
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "Relays: {}",
                                self.net.transport_config.nostr_relays.join(", ")
                            ))
                            .size(10.5)
                            .color(text_muted),
                        )
                        .truncate(),
                    );
                });
                if let Some(err) = &self.net.last_nostr_error {
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("Relay notice: {err}"))
                                .size(11.0)
                                .color(RW_ACCENT_RED),
                        )
                        .wrap(),
                    );
                }
                ui.add_space(4.0);
                let nostr_list = self.net.nostr_lobbies.clone();
                if nostr_list.is_empty() {
                    ui.label(
                        RichText::new("No open rooms found yet. Host a room or click Refresh.")
                            .size(11.0)
                            .color(text_muted),
                    );
                } else {
                    for lobby in &nostr_list {
                        let matched_map = if lobby.map_hash == [0; 32] {
                            self.maps.entries.iter().find(|m| m.id == lobby.map_id)
                        } else {
                            self.maps
                                .entries
                                .iter()
                                .find(|m| m.content_hash == lobby.map_hash)
                        };
                        let target_hash = matched_map.map_or([0; 32], |m| m.content_hash);
                        let map_installed = matched_map.is_some();
                        let map_hash_mismatch = !map_installed
                            && lobby.map_hash != [0; 32]
                            && self.maps.entries.iter().any(|m| m.id == lobby.map_id);
                        if let Some(transition) = draw_lobby_row(
                            ui,
                            lobby,
                            &mut self.net,
                            target_hash,
                            map_installed,
                            map_hash_mismatch,
                            mod_hash,
                            &mut self.audio,
                        ) {
                            self.pending_room_transition = Some(transition);
                        }
                    }
                }
            }
            LobbyTab::DirectTicket => {
                section_header(ui, "Direct Room Ticket", RW_ACCENT_AMBER);
                let room_locked = self.net.is_host
                    || self.net.is_p2p_connected()
                    || self.net.hosting_in_progress
                    || self.net.connecting_in_progress;
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Room Code:").size(11.5));
                    ui.add_enabled_ui(!room_locked, |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.net.host_room_code)
                                .desired_width(130.0),
                        )
                        .on_disabled_hover_text(
                            "Close or leave the active room to edit the room code.",
                        );
                    });
                });
                if let Some(hosted) = self.net.hosted_ticket_rw1.clone() {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Hosted Ticket (read-only — share with guests):")
                                .size(11.0)
                                .color(RW_ACCENT_EMERALD),
                        );
                        if self.hosted_ticket_copied_ttl > 0.0 {
                            neon_badge(ui, "Copied!", RW_ACCENT_EMERALD);
                        }
                    });
                    ui.horizontal(|ui| {
                        let field_w = (ui.available_width() - 68.0).max(110.0);
                        // UI-036: True read-only selectable output — never editable!
                        let mut ro_slice: &str = hosted.as_str();
                        ui.add(
                            egui::TextEdit::singleline(&mut ro_slice)
                                .desired_width(field_w)
                                .font(FontId::monospace(10.5)),
                        );
                        if rw_menu_button(ui, "Copy", RW_ACCENT_CYAN, Vec2::new(56.0, 22.0))
                            .on_hover_text("Copy hosted rw1: room ticket to clipboard")
                            .clicked()
                        {
                            ui.ctx().copy_text(hosted);
                            self.hosted_ticket_copied_ttl = 2.5;
                            self.net.status_message =
                                String::from("Copied hosted room ticket to clipboard.");
                            self.audio.trigger(SfxCue::UiClick);
                        }
                    });
                }
                ui.add_space(4.0);
                ui.label(RichText::new("Join Ticket (paste rw1: invite):").size(11.5));
                let ticket_edit = ui.add(
                    egui::TextEdit::multiline(&mut self.net.join_ticket_input)
                        .desired_rows(2)
                        .desired_width((ui.available_width() - 12.0).max(160.0)),
                );
                if ticket_edit.changed() {
                    self.net.invalidate_inspected_ticket_if_changed();
                }

                ui.horizontal_wrapped(|ui| {
                    if rw_menu_button(ui, "Verify Ticket", RW_ACCENT_CYAN, Vec2::new(112.0, 24.0))
                        .clicked()
                    {
                        let raw = self.net.join_ticket_input.trim().to_owned();
                        match rw_types::RoomTicket::decode_rw1(&raw) {
                            Ok(decoded) => {
                                // P2CU-111: Never fall back to `current_map` when the ticket pins
                                // a non-zero `map_hash`, and only update `active_lobby_map_id` on
                                // successful verification!
                                let matched_map = if decoded.map_hash == [0; 32] {
                                    current_map
                                } else {
                                    self.maps
                                        .entries
                                        .iter()
                                        .find(|m| m.content_hash == decoded.map_hash)
                                };
                                let local_map_hash =
                                    matched_map.map_or([0; 32], |m| m.content_hash);
                                let verified_ok = self
                                    .net
                                    .inspect_and_verify_ticket(&raw, local_map_hash, mod_hash)
                                    .is_ok();
                                if verified_ok
                                    && !self.net.is_host
                                    && !self.net.is_p2p_connected()
                                    && let Some(m) = matched_map
                                {
                                    self.net.active_lobby_map_id = Some(m.id.clone());
                                }
                                self.audio.trigger(if verified_ok {
                                    SfxCue::UiClick
                                } else {
                                    SfxCue::ErrorAlert
                                });
                            }
                            Err(err) => {
                                self.net.inspected_ticket = None;
                                self.net.status_message = format!("Invalid ticket: {err}");
                                self.audio.trigger(SfxCue::ErrorAlert);
                            }
                        }
                    }

                    let verified_ticket = self
                        .net
                        .inspected_ticket
                        .as_ref()
                        .and_then(|(t, res)| res.is_ok().then(|| t.clone()));
                    if let Some(verified_ticket) = verified_ticket {
                        let is_self_hosted = self.net.is_host
                            && self.net.hosted_ticket_rw1.as_deref()
                                == Some(self.net.join_ticket_input.trim());
                        let already_joined = !self.net.is_host
                            && self.net.is_p2p_connected()
                            && self.net.last_joined_ticket_rw1.as_deref()
                                == Some(self.net.join_ticket_input.trim());
                        let (_, _, host_can_start, host_disabled_tip) =
                            self.host_mp_launch_validation();
                        let btn_enabled = !self.net.connecting_in_progress
                            && !already_joined
                            && (!is_self_hosted || host_can_start);
                        let btn_lbl = if self.net.connecting_in_progress {
                            "Connecting..."
                        } else if is_self_hosted {
                            "Start Match"
                        } else if already_joined {
                            "Joined"
                        } else {
                            "Join Room"
                        };
                        let join_clicked = ui
                            .add_enabled_ui(btn_enabled, |ui| {
                                rw_menu_button(
                                    ui,
                                    btn_lbl,
                                    RW_ACCENT_EMERALD,
                                    Vec2::new(108.0, 24.0),
                                )
                                .on_disabled_hover_text(if is_self_hosted {
                                    host_disabled_tip
                                } else {
                                    "Already joined or connecting..."
                                })
                                .clicked()
                            })
                            .inner;
                        if join_clicked {
                            let matched_map = self
                                .maps
                                .entries
                                .iter()
                                .find(|m| m.content_hash == verified_ticket.map_hash)
                                .or(current_map)
                                .cloned();
                            let local_map_hash =
                                matched_map.as_ref().map_or([0; 32], |m| m.content_hash);
                            let map_id_hint = matched_map.as_ref().map(|m| m.id.clone());
                            if is_self_hosted {
                                let seed = self.skirmish.seed;
                                let map_id =
                                    map_id_hint.unwrap_or_else(|| String::from("dual_ridge"));
                                self.try_host_start_multiplayer_match(&map_id, seed);
                            } else if !already_joined {
                                let raw = self.net.join_ticket_input.trim().to_owned();
                                // UI-005: Guard switching away from an active room!
                                if self.net.connection_phase().is_in_room() {
                                    self.pending_room_transition =
                                        Some(PendingRoomTransition::SwitchToDirectTicket {
                                            room_code: verified_ticket.room_code.clone(),
                                            ticket_rw1: raw,
                                            local_map_hash,
                                            map_id_hint,
                                        });
                                    self.audio.trigger(SfxCue::UiClick);
                                } else if let Err(err) = self.net.start_connect_to_ticket(
                                    &raw,
                                    local_map_hash,
                                    mod_hash,
                                    map_id_hint,
                                    std::time::Duration::from_secs(3),
                                ) {
                                    self.net.status_message = err;
                                    self.audio.trigger(SfxCue::ErrorAlert);
                                } else {
                                    self.audio.trigger(SfxCue::UiClick);
                                }
                            }
                        }
                    }
                });

                if let Some((ticket, res)) = &self.net.inspected_ticket {
                    let (badge, col) = match res {
                        Ok(()) => ("Map & Mods Verified", RW_ACCENT_EMERALD),
                        Err(err) => (
                            match err {
                                rw_net::NetError::ModRegistryMismatch { .. } => "Mod Mismatch",
                                rw_net::NetError::MapHashMismatch { .. } => "Map Mismatch",
                                _ => "Incompatible Ticket",
                            },
                            RW_ACCENT_RED,
                        ),
                    };
                    ui.horizontal_wrapped(|ui| {
                        neon_badge(ui, &format!("Room {}", ticket.room_code), RW_ACCENT_CYAN);
                        neon_badge(ui, badge, col);
                    });
                }
            }
        }
    }

    /// Desktop PC Replays & Saves Browser.
    #[allow(clippy::too_many_lines)]
    fn draw_replays_screen(&mut self, root_ui: &mut Ui) {
        let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
        let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

        let delete_modal_open = self.confirm_delete_file.is_some();
        egui::CentralPanel::default()
            .frame(hud_panel_frame(RW_ACCENT_AMBER))
            .show(root_ui, |ui| {
                ui.add_enabled_ui(!delete_modal_open, |ui| {
                // Classic RW Header: Back | Replays & Saves | Refresh | Demo Replay
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 4.0);
                    if rw_menu_button(ui, "Back", RW_ACCENT_RED, Vec2::new(72.0, 26.0)).clicked() {
                        self.screen = ClientScreen::MainMenu;
                        self.audio.trigger(SfxCue::UiClick);
                    }
                    ui.label(
                        RichText::new("Replays & Saves")
                            .strong()
                            .size(18.0)
                            .color(text_primary),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if rw_menu_button(
                            ui,
                            "Demo Replay",
                            RW_ACCENT_EMERALD,
                            Vec2::new(112.0, 26.0),
                        )
                        .clicked()
                        {
                            let reg = self.mods.active_registry();
                            if let Some(demo_map) = self
                                .maps
                                .find_demo_map()
                                .or_else(|| self.maps.get_clamped(0))
                                .cloned()
                            {
                                let demo = ReplayArchive::sample_demo_for_map(&demo_map, &reg);
                                self.launch_replay_archive(demo);
                            } else {
                                self.replay_status = String::from(
                                    "Demo replay unavailable: no playable maps are currently loaded.",
                                );
                                self.replay_status_is_error = true;
                                self.audio.trigger(SfxCue::ErrorAlert);
                            }
                        }
                        if rw_menu_button(ui, "Refresh", RW_ACCENT_CYAN, Vec2::new(82.0, 26.0))
                            .clicked()
                        {
                            self.refresh_replays_and_saves();
                            self.audio.trigger(SfxCue::UiClick);
                        }
                    });
                });
                ui.separator();

                // Load Path bar (trimmed cleanly, Enter submits, rejects empty input, refreshes list on NotFound)
                let mut trigger_load_path = false;
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Load Path:").strong().size(11.5));
                    let path_w = (ui.available_width() - 96.0).max(140.0);
                    let path_resp = ui.add(
                        egui::TextEdit::singleline(&mut self.replay_path_input)
                            .hint_text("Path to .rws saved game or .rwr replay...")
                            .desired_width(path_w),
                    );
                    if path_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                        trigger_load_path = true;
                    }
                    if rw_menu_button(ui, "Load File", RW_ACCENT_CYAN, Vec2::new(84.0, 24.0))
                        .clicked()
                    {
                        trigger_load_path = true;
                    }
                });
                if trigger_load_path {
                    let trimmed = self.replay_path_input.trim().to_owned();
                    self.replay_path_input.clone_from(&trimmed);
                    if trimmed.is_empty() {
                        self.replay_status =
                            String::from("Enter a path to a .rws saved game or .rwr replay file.");
                        self.replay_status_is_error = true;
                        self.audio.trigger(SfxCue::ErrorAlert);
                    } else {
                        let p = PathBuf::from(&trimmed);
                        if p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("rws"))
                        {
                            match self.launch_match_save_from_path(&p) {
                                Ok(tick) => {
                                    self.replay_status = format!(
                                        "Resumed saved game '{}' at tick {tick}",
                                        p.display()
                                    );
                                    self.replay_status_is_error = false;
                                }
                                Err(err) => {
                                    if is_not_found_error(&err) {
                                        self.refresh_replays_and_saves();
                                    }
                                    self.replay_status = format!("Save load error: {err}");
                                    self.replay_status_is_error = true;
                                    self.audio.trigger(SfxCue::ErrorAlert);
                                }
                            }
                        } else {
                            match ReplayArchive::load_from_path(&p) {
                                Ok(arch) => {
                                    self.replay_status = format!(
                                        "Loaded replay '{}' ({} ticks)",
                                        arch.map_id, arch.total_ticks
                                    );
                                    self.replay_status_is_error = false;
                                    self.launch_replay_archive(arch);
                                }
                                Err(err) => {
                                    if is_not_found_error(&err) {
                                        self.refresh_replays_and_saves();
                                    }
                                    self.replay_status = format!("Replay load error: {err}");
                                    self.replay_status_is_error = true;
                                    self.audio.trigger(SfxCue::ErrorAlert);
                                }
                            }
                        }
                    }
                }

                ui.add_space(6.0);
                let status_col = if self.replay_status_is_error {
                    RW_ACCENT_RED
                } else {
                    RW_ACCENT_AMBER
                };
                elevated_card_frame(status_col).show(ui, |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(&self.replay_status)
                                .size(11.5)
                                .color(status_col),
                        )
                        .wrap(),
                    );
                });

                ui.add_space(8.0);
                let replays_list = self.discovered_replays.clone();
                let saves_list = self.discovered_saves.clone();
                let meta_snapshot = self.saved_file_meta.clone();
                let mut replay_to_play: Option<PathBuf> = None;
                let mut save_to_resume = None;
                let mut delete_req: Option<(PathBuf, String, bool)> = None;

                // Two Columns: Saved Games (.rws) | Replays (.rwr), with `egui::Sides` so Load/Watch/Del
                // buttons NEVER clip off-screen even at 640x400, plus parsed metadata badges!
                ui.columns(2, |cols| {
                    section_header(
                        &mut cols[0],
                        &format!("Saved Games (.rws) — {}", saves_list.len()),
                        RW_ACCENT_CYAN,
                    );
                    let saves_h = (cols[0].available_height() - 6.0).max(100.0);
                    egui::ScrollArea::vertical()
                        .id_salt("saves_browser_list")
                        .max_height(saves_h)
                        .show(&mut cols[0], |ui| {
                            if saves_list.is_empty() {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(format!(
                                            "No saved games in {} yet. Use Pause -> Save Game in-game.",
                                            self.paths.saves_dir.display()
                                        ))
                                        .size(11.0)
                                        .color(text_muted),
                                    )
                                    .wrap(),
                                );
                            }
                            for item in &saves_list {
                                let meta = meta_snapshot.get(&item.path);
                                let border = if meta.and_then(|m| m.warning.as_ref()).is_some() {
                                    RW_ACCENT_RED
                                } else {
                                    RW_BORDER_SLATE
                                };
                                elevated_card_frame(border).show(ui, |ui| {
                                    egui::Sides::new().show(
                                        ui,
                                        |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&item.file_name)
                                                        .strong()
                                                        .size(12.0)
                                                        .color(text_primary),
                                                )
                                                .truncate(),
                                            );
                                        },
                                        |ui| {
                                            if rw_menu_button(
                                                ui,
                                                "Del",
                                                RW_ACCENT_RED,
                                                Vec2::new(36.0, 22.0),
                                            )
                                            .on_hover_text("Delete this saved game")
                                            .clicked()
                                            {
                                                delete_req = Some((
                                                    item.path.clone(),
                                                    item.file_name.clone(),
                                                    true,
                                                ));
                                            }
                                            if rw_menu_button(
                                                ui,
                                                "Load",
                                                RW_ACCENT_CYAN,
                                                Vec2::new(54.0, 22.0),
                                            )
                                            .clicked()
                                            {
                                                save_to_resume = Some((item.path.clone(), false));
                                            }
                                            neon_badge(
                                                ui,
                                                &format!("{} KB", item.size_bytes.div_ceil(1024)),
                                                RW_ACCENT_AMBER,
                                            );
                                        },
                                    );
                                    if ui.small_button("Edit Sandbox Copy").clicked() {
                                        save_to_resume = Some((item.path.clone(), true));
                                    }
                                    if let Some(m) = meta {
                                        draw_saved_file_meta_badges(ui, m);
                                    }
                                });
                                ui.add_space(3.0);
                            }
                        });

                    section_header(
                        &mut cols[1],
                        &format!("Replays (.rwr) — {}", replays_list.len()),
                        RW_ACCENT_AMBER,
                    );
                    let replays_h = (cols[1].available_height() - 6.0).max(100.0);
                    egui::ScrollArea::vertical()
                        .id_salt("replays_browser_list")
                        .max_height(replays_h)
                        .show(&mut cols[1], |ui| {
                            if replays_list.is_empty() {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(format!(
                                            "No replays in {} yet. Use Pause -> Export Replay in-game.",
                                            self.paths.replays_dir.display()
                                        ))
                                        .size(11.0)
                                        .color(text_muted),
                                    )
                                    .wrap(),
                                );
                            }
                            for item in &replays_list {
                                let meta = meta_snapshot.get(&item.path);
                                let border = if meta.and_then(|m| m.warning.as_ref()).is_some() {
                                    RW_ACCENT_RED
                                } else {
                                    RW_BORDER_SLATE
                                };
                                elevated_card_frame(border).show(ui, |ui| {
                                    egui::Sides::new().show(
                                        ui,
                                        |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&item.file_name)
                                                        .strong()
                                                        .size(12.0)
                                                        .color(text_primary),
                                                )
                                                .truncate(),
                                            );
                                        },
                                        |ui| {
                                            if rw_menu_button(
                                                ui,
                                                "Del",
                                                RW_ACCENT_RED,
                                                Vec2::new(36.0, 22.0),
                                            )
                                            .on_hover_text("Delete this replay")
                                            .clicked()
                                            {
                                                delete_req = Some((
                                                    item.path.clone(),
                                                    item.file_name.clone(),
                                                    false,
                                                ));
                                            }
                                            if rw_menu_button(
                                                ui,
                                                "Watch",
                                                RW_ACCENT_EMERALD,
                                                Vec2::new(56.0, 22.0),
                                            )
                                            .clicked()
                                            {
                                                replay_to_play = Some(item.path.clone());
                                            }
                                            neon_badge(
                                                ui,
                                                &format!("{} KB", item.size_bytes.div_ceil(1024)),
                                                RW_ACCENT_CYAN,
                                            );
                                        },
                                    );
                                    if let Some(m) = meta {
                                        draw_saved_file_meta_badges(ui, m);
                                    }
                                });
                                ui.add_space(3.0);
                            }
                        });
                });

                if let Some(req) = delete_req {
                    self.confirm_delete_file = Some(req);
                    self.audio.trigger(SfxCue::UiClick);
                } else if let Some(p) = replay_to_play {
                    self.replay_path_input = p.display().to_string();
                    match ReplayArchive::load_from_path(&p) {
                        Ok(arch) => {
                            self.replay_status = format!(
                                "Loaded replay '{}' ({} ticks)",
                                arch.map_id, arch.total_ticks
                            );
                            self.replay_status_is_error = false;
                            self.launch_replay_archive(arch);
                        }
                        Err(err) => {
                            if is_not_found_error(&err) {
                                self.refresh_replays_and_saves();
                            }
                            self.replay_status = format!("Replay load error: {err}");
                            self.replay_status_is_error = true;
                            self.audio.trigger(SfxCue::ErrorAlert);
                        }
                    }
                } else if let Some((p, as_copy)) = save_to_resume {
                    self.replay_path_input = p.display().to_string();
                    match self.open_saved_match(&p, as_copy) {
                        Ok(tick) => {
                            self.replay_status =
                                format!("Resumed saved game '{}' at tick {tick}", p.display());
                            self.replay_status_is_error = false;
                        }
                        Err(err) => {
                            if is_not_found_error(&err) {
                                self.refresh_replays_and_saves();
                            }
                            self.replay_status = format!("Save load error: {err}");
                            self.replay_status_is_error = true;
                            self.audio.trigger(SfxCue::ErrorAlert);
                        }
                    }
                }
                });
            });

        if let Some((path, name, is_save)) = self.confirm_delete_file.clone() {
            let kind = if is_save { "saved game" } else { "replay" };
            if let Some(confirmed) = draw_confirm_modal(
                root_ui.ctx(),
                "rw_confirm_delete_saved_file",
                "Delete File?",
                &format!("Permanently delete {kind} '{name}'? This cannot be undone."),
                "Delete",
                RW_ACCENT_RED,
            ) {
                self.confirm_delete_file = None;
                if confirmed {
                    match fs::remove_file(&path) {
                        Ok(()) => {
                            self.refresh_replays_and_saves();
                            self.replay_status = format!("Deleted {kind} '{name}'.");
                            self.replay_status_is_error = false;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                        Err(err) => {
                            if err.kind() == std::io::ErrorKind::NotFound {
                                self.refresh_replays_and_saves();
                            }
                            self.replay_status = format!("Failed to delete '{name}': {err}");
                            self.replay_status_is_error = true;
                            self.audio.trigger(SfxCue::ErrorAlert);
                        }
                    }
                } else {
                    self.audio.trigger(SfxCue::UiClick);
                }
            }
        }
    }

    /// Desktop PC Mods Manager with clean header, mod list & details/diagnostics pane.
    #[allow(clippy::too_many_lines)]
    fn draw_mod_manager(&mut self, root_ui: &mut Ui) {
        let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
        let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

        let mods_modal_open = self.confirm_disable_all_mods;
        let mut view_maps_for_mod: Option<(String, String)> = None;
        egui::CentralPanel::default()
            .frame(hud_panel_frame(RW_ACCENT_CYAN))
            .show(root_ui, |ui| {
                ui.add_enabled_ui(!mods_modal_open, |ui| {
                    // Classic RW Header: Back | Mods | Reload | Export Types (zero overlap at 960x600!)
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(8.0, 4.0);
                        if rw_menu_button(ui, "Back", RW_ACCENT_RED, Vec2::new(72.0, 26.0))
                            .clicked()
                        {
                            self.mod_search_query.clear();
                            self.mod_only_enabled = false;
                            self.confirm_disable_all_mods = false;
                            self.flush_settings();
                            self.screen = ClientScreen::MainMenu;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                        ui.label(
                            RichText::new("Mods")
                                .strong()
                                .size(18.0)
                                .color(text_primary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if rw_menu_button(
                                ui,
                                "Export Types",
                                RW_ACCENT_EMERALD,
                                Vec2::new(108.0, 26.0),
                            )
                            .on_hover_text(
                                "Export rusty_warfare.d.luau type definitions for modders",
                            )
                            .clicked()
                            {
                                let primary_out = self.mods.mods_dir().join("rusty_warfare.d.luau");
                                let banner = self.mods.export_luau_typedefs(&primary_out);
                                if banner.ok {
                                    self.audio.trigger(SfxCue::BuildConfirm);
                                } else {
                                    // Fallback to writable user data dir if mods_dir is read-only (`#336 #13`).
                                    let fallback_out =
                                        self.paths.data_dir.join("rusty_warfare.d.luau");
                                    let fb_banner = self.mods.export_luau_typedefs(&fallback_out);
                                    if fb_banner.ok {
                                        self.audio.trigger(SfxCue::BuildConfirm);
                                    } else {
                                        self.audio.trigger(SfxCue::ErrorAlert);
                                    }
                                }
                            }
                            if rw_menu_button(ui, "Reload", RW_ACCENT_AMBER, Vec2::new(82.0, 26.0))
                                .clicked()
                            {
                                self.apply_mod_settings_and_reload();
                            }
                        });
                    });
                    ui.separator();

                    let discovered = self.mods.discovered_mods().to_vec();
                    let loaded_hashes: BTreeMap<String, [u8; 32]> = self
                        .mods
                        .loaded_mods()
                        .into_iter()
                        .map(|m| (m.mod_id, m.content_hash))
                        .collect();
                    let mut toggle_mod: Option<(String, bool)> = None;
                    let mut move_mod: Option<(String, isize)> = None;
                    let mut disable_all_mods = false;

                    let body_h = (ui.available_height() - 4.0).max(260.0);
                    ui.columns(2, |cols| {
                        // Left Column: Search / Enabled Only / Disable All + Mod List
                        section_header(
                            &mut cols[0],
                            &format!("Installed Mods ({})", discovered.len()),
                            RW_ACCENT_CYAN,
                        );
                        cols[0].horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                            ui.add(
                                egui::TextEdit::singleline(&mut self.mod_search_query)
                                    .hint_text("Search mods...")
                                    .desired_width(146.0),
                            );
                            ui.checkbox(&mut self.mod_only_enabled, "Enabled Only");
                            if rw_menu_button(
                                ui,
                                "Disable All",
                                RW_ACCENT_RED,
                                Vec2::new(82.0, 22.0),
                            )
                            .on_hover_text(
                                "Disable all optional mods (keeps mandatory core mod enabled)",
                            )
                            .clicked()
                            {
                                disable_all_mods = true;
                            }
                        });
                        cols[0].add_space(4.0);
                        let mod_query = self.mod_search_query.trim().to_ascii_lowercase();
                        let list_h = (cols[0].available_height() - 6.0).max(160.0);
                        egui::ScrollArea::vertical()
                            .id_salt("mods_list_scroll")
                            .max_height(list_h)
                            .show(&mut cols[0], |ui| {
                                if discovered.is_empty() {
                                    for m in self.mods.loaded_mods() {
                                        elevated_card_frame(RW_BORDER_SLATE).show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    RichText::new(&m.mod_id)
                                                        .strong()
                                                        .color(text_primary),
                                                );
                                                neon_badge(
                                                    ui,
                                                    &format!("v{}", m.version),
                                                    RW_ACCENT_CYAN,
                                                );
                                                neon_badge(ui, "Core", RW_ACCENT_EMERALD);
                                            });
                                        });
                                        ui.add_space(3.0);
                                    }
                                } else {
                                    let visible_reorderable_ids: Vec<String> = discovered
                                        .iter()
                                        .filter(|entry| {
                                            let can_manage = !entry.is_core
                                                && entry.manifest_valid
                                                && !entry.duplicate_id;
                                            if !can_manage {
                                                return false;
                                            }
                                            if self.mod_only_enabled && !entry.enabled {
                                                return false;
                                            }
                                            if !mod_query.is_empty()
                                                && !entry
                                                    .name
                                                    .to_ascii_lowercase()
                                                    .contains(&mod_query)
                                                && !entry
                                                    .mod_id
                                                    .to_ascii_lowercase()
                                                    .contains(&mod_query)
                                                && !entry
                                                    .author
                                                    .to_ascii_lowercase()
                                                    .contains(&mod_query)
                                                && !entry
                                                    .folder_name
                                                    .to_ascii_lowercase()
                                                    .contains(&mod_query)
                                            {
                                                return false;
                                            }
                                            true
                                        })
                                        .map(|m| m.mod_id.clone())
                                        .collect();
                                    let visible_reorder_count = visible_reorderable_ids.len();
                                    let mut shown_count = 0_usize;

                                    for entry in &discovered {
                                        let can_manage = !entry.is_core
                                            && entry.manifest_valid
                                            && !entry.duplicate_id;
                                        if self.mod_only_enabled && !entry.enabled && !entry.is_core
                                        {
                                            continue;
                                        }
                                        if !mod_query.is_empty()
                                            && !entry.name.to_ascii_lowercase().contains(&mod_query)
                                            && !entry
                                                .mod_id
                                                .to_ascii_lowercase()
                                                .contains(&mod_query)
                                            && !entry
                                                .author
                                                .to_ascii_lowercase()
                                                .contains(&mod_query)
                                            && !entry
                                                .folder_name
                                                .to_ascii_lowercase()
                                                .contains(&mod_query)
                                        {
                                            continue;
                                        }
                                        let visible_pos = visible_reorderable_ids
                                            .iter()
                                            .position(|id| id == &entry.mod_id);
                                        shown_count += 1;
                                        let is_selected = self.selected_mod_folder.as_deref()
                                            == Some(entry.folder_name.as_str());
                                        let border = if entry.error.is_some()
                                            || !entry.manifest_valid
                                            || entry.duplicate_id
                                        {
                                            RW_ACCENT_RED
                                        } else if is_selected {
                                            RW_ACCENT_CYAN
                                        } else {
                                            RW_BORDER_SLATE
                                        };
                                        ui.push_id(&entry.folder_name, |ui| {
                                            elevated_card_frame(border).show(ui, |ui| {
                                                egui::Sides::new().show(
                                                    ui,
                                                    |ui| {
                                                        ui.spacing_mut().item_spacing =
                                                            Vec2::new(4.0, 2.0);
                                                        let mut checked = (entry.enabled
                                                            && can_manage)
                                                            || entry.is_core;
                                                        let cb = ui.add_enabled(
                                                            can_manage,
                                                            egui::Checkbox::new(&mut checked, ""),
                                                        );
                                                        if cb.changed() && can_manage {
                                                            toggle_mod = Some((
                                                                entry.mod_id.clone(),
                                                                checked,
                                                            ));
                                                        }

                                                        if can_manage
                                                            && let Some(vis_idx) = visible_pos
                                                        {
                                                            ui.add_enabled_ui(vis_idx > 0, |ui| {
                                                                if rw_menu_button(
                                                                    ui,
                                                                    "Up",
                                                                    RW_ACCENT_CYAN,
                                                                    Vec2::new(26.0, 20.0),
                                                                )
                                                                .on_hover_text("Load earlier")
                                                                .clicked()
                                                                {
                                                                    move_mod = Some((
                                                                        entry.mod_id.clone(),
                                                                        -1,
                                                                    ));
                                                                }
                                                            });
                                                            ui.add_enabled_ui(
                                                                vis_idx + 1 < visible_reorder_count,
                                                                |ui| {
                                                                    if rw_menu_button(
                                                                        ui,
                                                                        "Dn",
                                                                        RW_ACCENT_CYAN,
                                                                        Vec2::new(26.0, 20.0),
                                                                    )
                                                                    .on_hover_text("Load later")
                                                                    .clicked()
                                                                    {
                                                                        move_mod = Some((
                                                                            entry.mod_id.clone(),
                                                                            1,
                                                                        ));
                                                                    }
                                                                },
                                                            );
                                                        }

                                                        let title_btn = ui.add(
                                                            egui::Button::new(
                                                                RichText::new(&entry.name)
                                                                    .strong()
                                                                    .size(12.0)
                                                                    .color(if entry.active {
                                                                        text_primary
                                                                    } else {
                                                                        text_muted
                                                                    }),
                                                            )
                                                            .truncate()
                                                            .frame(false),
                                                        );
                                                        if title_btn.clicked() {
                                                            self.selected_mod_folder =
                                                                Some(entry.folder_name.clone());
                                                        }
                                                    },
                                                    |ui| {
                                                        let (badge, bcol) = if entry.is_core {
                                                            ("Core", RW_ACCENT_CYAN)
                                                        } else if entry.error.is_some()
                                                            || !entry.manifest_valid
                                                            || entry.duplicate_id
                                                        {
                                                            ("Error", RW_ACCENT_RED)
                                                        } else if entry.active {
                                                            ("Active", RW_ACCENT_EMERALD)
                                                        } else {
                                                            ("Disabled", RW_ACCENT_AMBER)
                                                        };
                                                        neon_badge(ui, badge, bcol);
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "v{}",
                                                                entry.version
                                                            ))
                                                            .monospace()
                                                            .size(10.5)
                                                            .color(text_muted),
                                                        );
                                                    },
                                                );
                                                if !entry.author.is_empty() {
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "by {}",
                                                            entry.author
                                                        ))
                                                        .size(10.5)
                                                        .color(text_muted),
                                                    );
                                                }
                                            });
                                        });
                                        ui.add_space(3.0);
                                    }
                                    if shown_count == 0 {
                                        ui.label(
                                            RichText::new("No mods match the current filter.")
                                                .size(11.5)
                                                .color(text_muted),
                                        );
                                    }
                                }
                            });

                        // Right Column: Selected Mod Details, Registry Summary & Isolated Diagnostics
                        egui::ScrollArea::vertical()
                            .id_salt("mods_details_scroll")
                            .max_height(body_h)
                            .show(&mut cols[1], |ui| {
                                section_header(ui, "Active Registry", RW_ACCENT_CYAN);
                                let reg = self.mods.active_registry();
                                ui.horizontal_wrapped(|ui| {
                                    neon_badge(
                                        ui,
                                        &format!("Hash {}", short_hex(&reg.content_hash)),
                                        RW_ACCENT_CYAN,
                                    );
                                    neon_badge(
                                        ui,
                                        &format!("Units: {}", reg.units.len()),
                                        RW_ACCENT_EMERALD,
                                    );
                                    neon_badge(
                                        ui,
                                        &format!("Weapons: {}", reg.weapons.len()),
                                        RW_ACCENT_AMBER,
                                    );
                                    neon_badge(
                                        ui,
                                        &format!("Abilities: {}", reg.abilities.len()),
                                        RW_ACCENT_CYAN,
                                    );
                                    neon_badge(
                                        ui,
                                        &format!("Maps: {}", self.mods.mod_maps().len()),
                                        RW_ACCENT_EMERALD,
                                    );
                                });

                                if let Some(banner) = &self.mods.last_banner {
                                    ui.add_space(6.0);
                                    let col = if banner.ok {
                                        RW_ACCENT_EMERALD
                                    } else {
                                        RW_ACCENT_RED
                                    };
                                    elevated_card_frame(col).show(ui, |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&banner.message)
                                                    .size(11.5)
                                                    .color(col),
                                            )
                                            .wrap(),
                                        );
                                    });
                                }
                                // UI-040: Preserve last reload failure visibly even after rollback!
                                if let Some(err) = &self.last_mod_reload_error
                                    && self
                                        .mods
                                        .last_banner
                                        .as_ref()
                                        .is_none_or(|b| b.message != *err)
                                {
                                    ui.add_space(4.0);
                                    elevated_card_frame(RW_ACCENT_RED).show(ui, |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(format!(
                                                    "Last Reload Rollback Error: {err}"
                                                ))
                                                .size(11.0)
                                                .color(RW_ACCENT_RED),
                                            )
                                            .wrap(),
                                        );
                                    });
                                }

                                ui.add_space(8.0);
                                section_header(ui, "Mod Details", RW_ACCENT_AMBER);
                                let active_opts = self.mods.load_options();
                                let desired_opts = self.settings.mod_load_options();
                                let pending_reload = active_opts.enabled_mods
                                    != desired_opts.enabled_mods
                                    || active_opts.load_order != desired_opts.load_order;
                                let selected_entry = self
                                    .selected_mod_folder
                                    .as_deref()
                                    .and_then(|f| discovered.iter().find(|m| m.folder_name == f))
                                    .or_else(|| discovered.first());
                                if let Some(entry) = selected_entry {
                                    elevated_card_frame(RW_BORDER_SLATE).show(ui, |ui| {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.label(
                                                RichText::new(&entry.name)
                                                    .strong()
                                                    .size(14.0)
                                                    .color(text_primary),
                                            );
                                            if pending_reload {
                                                neon_badge(ui, "Pending Reload", RW_ACCENT_AMBER);
                                            }
                                        });
                                        ui.label(
                                            RichText::new(format!(
                                                "ID: {}  ·  Folder: {}  ·  v{}",
                                                entry.mod_id, entry.folder_name, entry.version
                                            ))
                                            .monospace()
                                            .size(10.5)
                                            .color(text_muted),
                                        );
                                        if !entry.author.is_empty() {
                                            ui.label(
                                                RichText::new(format!("Author: {}", entry.author))
                                                    .size(11.5)
                                                    .color(text_primary),
                                            );
                                        }
                                        if !entry.description.is_empty() {
                                            ui.add_space(3.0);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&entry.description)
                                                        .size(11.5)
                                                        .color(text_muted),
                                                )
                                                .wrap(),
                                            );
                                        }
                                        ui.add_space(4.0);
                                        ui.horizontal_wrapped(|ui| {
                                            if let Some(hash) = loaded_hashes.get(&entry.mod_id) {
                                                neon_badge(
                                                    ui,
                                                    &format!("BLAKE3 {}", short_hex(hash)),
                                                    RW_ACCENT_CYAN,
                                                );
                                            }
                                            // UI-040: Direct route from Mod Details -> Pack Maps with return!
                                            let has_pack_maps = mod_pack_has_maps(
                                                &self.maps,
                                                &entry.mod_id,
                                                entry.is_core,
                                                entry.active,
                                            );
                                            if has_pack_maps
                                                && rw_menu_button(
                                                    ui,
                                                    "View Maps",
                                                    RW_ACCENT_EMERALD,
                                                    Vec2::new(88.0, 22.0),
                                                )
                                                .on_hover_text("Browse maps provided by this pack")
                                                .clicked()
                                            {
                                                view_maps_for_mod = Some((
                                                    entry.mod_id.clone(),
                                                    entry.folder_name.clone(),
                                                ));
                                            }
                                        });
                                        if let Some(err) = &entry.error {
                                            ui.add_space(4.0);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!("Error: {err}"))
                                                        .size(11.0)
                                                        .color(RW_ACCENT_RED),
                                                )
                                                .wrap(),
                                            );
                                        }
                                    });
                                } else {
                                    ui.label(
                                        RichText::new(
                                            "Select a mod on the left to inspect details.",
                                        )
                                        .size(11.5)
                                        .color(text_muted),
                                    );
                                }

                                if !self.mods.last_sprite_warnings.is_empty() {
                                    ui.add_space(8.0);
                                    section_header(
                                        ui,
                                        &format!(
                                            "Sprite Warnings ({})",
                                            self.mods.last_sprite_warnings.len()
                                        ),
                                        RW_ACCENT_AMBER,
                                    );
                                    elevated_card_frame(RW_ACCENT_AMBER).show(ui, |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(
                                                    self.mods.last_sprite_warnings.join(" | "),
                                                )
                                                .size(10.5)
                                                .color(RW_ACCENT_AMBER),
                                            )
                                            .wrap(),
                                        );
                                    });
                                }

                                let diagnostics = self.mods.mod_diagnostics();
                                if !diagnostics.is_empty() {
                                    ui.add_space(8.0);
                                    section_header(
                                        ui,
                                        &format!("Isolated Diagnostics ({})", diagnostics.len()),
                                        RW_ACCENT_RED,
                                    );
                                    for diag in diagnostics {
                                        elevated_card_frame(RW_ACCENT_RED).show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!(
                                                        "[{}] {}",
                                                        diag.mod_id, diag.message
                                                    ))
                                                    .size(11.0)
                                                    .color(RW_ACCENT_RED),
                                                )
                                                .wrap(),
                                            );
                                        });
                                        ui.add_space(3.0);
                                    }
                                }
                            });
                    });

                    if disable_all_mods {
                        self.confirm_disable_all_mods = true;
                        self.audio.trigger(SfxCue::UiClick);
                    } else if let Some((mod_id, enable)) = toggle_mod {
                        let mut enabled_list =
                            self.settings.enabled_mods.clone().unwrap_or_else(|| {
                                discovered
                                    .iter()
                                    .filter(|m| (m.enabled && m.manifest_valid) || m.is_core)
                                    .map(|m| m.mod_id.clone())
                                    .collect()
                            });
                        if !enabled_list.iter().any(|id| id == "core") {
                            enabled_list.insert(0, String::from("core"));
                        }
                        if enable {
                            if !enabled_list.iter().any(|id| id == &mod_id) {
                                enabled_list.push(mod_id);
                            }
                        } else if mod_id != "core" {
                            enabled_list.retain(|id| id != &mod_id);
                        }
                        self.settings.enabled_mods = Some(enabled_list);
                        self.apply_mod_settings_and_reload();
                    } else if let Some((mod_id, delta)) = move_mod {
                        // P2CU-115: Swap directly with the adjacent *visible* reorderable mod so
                        // Up/Dn always produces visible movement under search / Enabled Only filters!
                        let mod_query = self.mod_search_query.trim().to_ascii_lowercase();
                        let mut order: Vec<String> = discovered
                            .iter()
                            .filter(|m| !m.is_core && m.manifest_valid && !m.duplicate_id)
                            .map(|m| m.mod_id.clone())
                            .collect();
                        let vis_order: Vec<String> = discovered
                            .iter()
                            .filter(|entry| {
                                if entry.is_core || !entry.manifest_valid || entry.duplicate_id {
                                    return false;
                                }
                                if self.mod_only_enabled && !entry.enabled {
                                    return false;
                                }
                                if !mod_query.is_empty()
                                    && !entry.name.to_ascii_lowercase().contains(&mod_query)
                                    && !entry.mod_id.to_ascii_lowercase().contains(&mod_query)
                                    && !entry.author.to_ascii_lowercase().contains(&mod_query)
                                    && !entry.folder_name.to_ascii_lowercase().contains(&mod_query)
                                {
                                    return false;
                                }
                                true
                            })
                            .map(|m| m.mod_id.clone())
                            .collect();
                        if let Some(vis_idx) = vis_order.iter().position(|id| id == &mod_id) {
                            let neighbor_vis_idx = if delta < 0 {
                                vis_idx.checked_sub(1)
                            } else {
                                (vis_idx + 1 < vis_order.len()).then_some(vis_idx + 1)
                            };
                            if let Some(n_vis_idx) = neighbor_vis_idx
                                && let Some(idx) = order.iter().position(|id| id == &mod_id)
                                && let Some(target) =
                                    order.iter().position(|id| id == &vis_order[n_vis_idx])
                            {
                                order.swap(idx, target);
                                let mut full_order = vec![String::from("core")];
                                full_order.extend(order);
                                self.settings.mod_load_order = full_order;
                                self.apply_mod_settings_and_reload();
                            }
                        }
                    }
                });
            });

        if let Some((mod_id, folder)) = view_maps_for_mod {
            self.open_mod_pack_maps(mod_id, folder);
        }

        if self.confirm_disable_all_mods
            && let Some(confirmed) = draw_confirm_modal(
                root_ui.ctx(),
                "rw_confirm_disable_all_mods",
                "Disable All Optional Mods?",
                "This will disable every optional mod and reload only the mandatory core mod.",
                "Disable All",
                RW_ACCENT_RED,
            )
        {
            self.confirm_disable_all_mods = false;
            if confirmed {
                self.settings.enabled_mods = Some(vec![String::from("core")]);
                self.apply_mod_settings_and_reload();
            } else {
                self.audio.trigger(SfxCue::UiClick);
            }
        }
    }

    /// Desktop PC Tabbed Settings Screen (`General`, `Graphics`, `Audio`, `Controls`, `Local AI & Network`).
    #[allow(clippy::too_many_lines)]
    fn draw_settings_screen(&mut self, root_ui: &mut Ui) {
        let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
        let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

        if self.settings_snapshot.is_none() {
            self.capture_settings_snapshot();
        }

        // Capture interactive click-to-rebind key press (reject reserved 0..9 digits, swap conflicts cleanly!).
        let numpad = crate::app::NumpadInputState::from_egui_ctx(root_ui.ctx());
        let mut rebind_captured_this_frame = false;
        if let Some((pending_action, is_secondary)) = self.settings_pending_rebind {
            if root_ui
                .ctx()
                .input(|i| self.keybinds.pressed_reserved_digit_for_config(i, &numpad))
            {
                self.settings_rebind_status = Some(String::from(
                    "Keys 0–9 are reserved for Control Groups. Press another key or Esc to cancel.",
                ));
                self.audio.trigger(SfxCue::ErrorAlert);
                rebind_captured_this_frame = true;
            } else if let Some(captured) = root_ui
                .ctx()
                .input(|i| self.keybinds.capture_rebind_press_for_config(i, &numpad))
            {
                rebind_captured_this_frame = true;
                if let Some(chord) = captured
                    && let Some(reason) = self.keybinds.reserved_reason(pending_action, chord)
                {
                    self.settings_rebind_status = Some(reason.to_owned());
                    self.audio.trigger(SfxCue::ErrorAlert);
                } else {
                    if let Some(chord) = captured {
                        let swapped =
                            self.keybinds
                                .rebind_slot_checked(pending_action, is_secondary, chord);
                        self.runner.input.keybinds = self.keybinds.clone();
                        self.settings_rebind_status = swapped.map(|other| {
                            format!(
                                "Bound {} to {} (resolved conflict with {}).",
                                chord.display_label(),
                                pending_action.display_name(),
                                other.display_name()
                            )
                        });
                        // UI-008: Keep keybind rebinds reversible in draft until Save/Back!
                        self.audio.trigger(SfxCue::BuildConfirm);
                    } else {
                        self.settings_rebind_status = None;
                        self.audio.trigger(SfxCue::UiClick);
                    }
                    self.settings_pending_rebind = None;
                }
            }
        }

        egui::CentralPanel::default()
            .frame(hud_panel_frame(RW_ACCENT_AMBER))
            .show(root_ui, |ui| {
                // Top Bar: Back | Settings | Cancel / Save
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                    if rw_menu_button(ui, "Back", RW_ACCENT_RED, Vec2::new(68.0, 26.0)).clicked() {
                        self.settings_pending_rebind = None;
                        self.pending_resolution_revert = None;
                        self.settings.ui_scale = self.ui_scale_draft.clamp(0.75, 1.50);
                        if self.flush_settings_checked() {
                            self.settings_snapshot = None;
                            self.screen = ClientScreen::MainMenu;
                            self.audio.trigger(SfxCue::UiClick);
                        } else {
                            self.audio.trigger(SfxCue::ErrorAlert);
                        }
                    }
                    ui.label(
                        RichText::new("Settings")
                            .strong()
                            .size(18.0)
                            .color(text_primary),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if rw_menu_button(ui, "Save", RW_ACCENT_EMERALD, Vec2::new(78.0, 26.0))
                            .clicked()
                        {
                            self.settings_pending_rebind = None;
                            self.pending_resolution_revert = None;
                            self.settings.ui_scale = self.ui_scale_draft.clamp(0.75, 1.50);
                            if self.flush_settings_checked() {
                                self.capture_settings_snapshot();
                                self.settings_toast =
                                    Some(String::from("Settings validated and saved."));
                                self.audio.trigger(SfxCue::BuildConfirm);
                            } else {
                                self.audio.trigger(SfxCue::ErrorAlert);
                            }
                        }
                        if rw_menu_button(ui, "Cancel", RW_ACCENT_AMBER, Vec2::new(78.0, 26.0))
                            .on_hover_text("Discard changes made since opening Settings")
                            .clicked()
                        {
                            self.cancel_settings_changes();
                            self.screen = ClientScreen::MainMenu;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                        if rw_menu_button(
                            ui,
                            "Reset All",
                            RW_BORDER_SLATE,
                            Vec2::new(88.0, 26.0),
                        )
                        .on_hover_text("Reset all settings and keybinds to factory defaults")
                        .clicked()
                        {
                            self.reset_all_settings_to_defaults();
                            self.audio.trigger(SfxCue::UiClick);
                        }
                    });
                });

                ui.add_space(4.0);
                // Classic RW Tab Row: General | Graphics | Audio | Controls | Local AI & Network
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                    for tab in SettingsTab::ALL {
                        let active = self.settings_tab == tab;
                        let accent = match tab {
                            SettingsTab::General | SettingsTab::Controls => RW_ACCENT_CYAN,
                            SettingsTab::Graphics => RW_ACCENT_EMERALD,
                            SettingsTab::Audio | SettingsTab::LocalAiNetwork => RW_ACCENT_AMBER,
                        };
                        if rw_tab_button(ui, tab.label(), active, accent, Vec2::new(0.0, 26.0))
                            .clicked()
                        {
                            self.settings_tab = tab;
                            self.settings_pending_rebind = None;
                            self.audio.trigger(SfxCue::UiClick);
                        }
                    }
                });
                ui.separator();

                if let Some(save_err) = &self.settings_save_status {
                    elevated_card_frame(RW_ACCENT_RED).show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(save_err).size(11.0).color(RW_ACCENT_RED),
                            )
                            .wrap(),
                        );
                    });
                    ui.add_space(4.0);
                } else if let Some(toast) = &self.settings_toast {
                    elevated_card_frame(RW_ACCENT_EMERALD).show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(toast).size(11.0).color(RW_ACCENT_EMERALD),
                            )
                            .wrap(),
                        );
                    });
                    ui.add_space(4.0);
                }

                let body_h = (ui.available_height() - 6.0).max(140.0);
                egui::ScrollArea::vertical()
                    .id_salt(("rw_settings_tab_scroll", self.settings_tab as u8))
                    .max_height(body_h)
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                        match self.settings_tab {
                            SettingsTab::General => {
                                section_header(ui, "General", RW_ACCENT_CYAN);
                                ui.horizontal(|ui| {
                                    ui.add_sized(
                                        Vec2::new(150.0, 22.0),
                                        egui::Label::new(RichText::new("Player Name:").strong()),
                                    );
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.settings.callsign)
                                            .desired_width(220.0),
                                    );
                                });

                                ui.add_space(4.0);
                                section_header(ui, "Battlefield & HUD Overlays", RW_ACCENT_EMERALD);
                                let mut general_dirty = false;
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.show_war_log,
                                        "Show War Log Feed on Screen",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.show_player_chat,
                                        "Show In-Game Player Chat Messages",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.show_replay_chat,
                                        "Show Recorded Chat During Replays",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.show_map_pings_on_battlefield,
                                        "Show Map Pings on Battlefield",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.show_map_pings_on_minimap,
                                        "Show Map Pings on Minimap",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.always_show_hp,
                                        "Show Unit HP Bars",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.show_hp_changes,
                                        "Show Trailing Damage Bar",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.show_unit_waypoints,
                                        "Show Queued Unit Waypoints",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.show_selected_unit_list,
                                        "Show Selected Unit Subgroup List",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.smart_selection,
                                        "Smart Selection (Prioritize Combat Units)",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.minimap_ally_colors,
                                        "Use Distinct Ally Colors on Minimap",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.edge_scroll_enabled,
                                        "Enable Mouse Edge-Scroll Camera Panning",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.capture_cursor,
                                        "Capture Mouse Cursor During Active Play",
                                    )
                                    .changed();
                                general_dirty |= ui
                                    .checkbox(
                                        &mut self.settings.auto_save_mp_replays,
                                        "Automatically Save Multiplayer Replays",
                                    )
                                    .changed();
                                if ui
                                    .checkbox(
                                        &mut self.keybinds.space_toggles_pause,
                                        "Spacebar toggles Single-Player Pause (default: Deselect All)",
                                    )
                                    .changed()
                                {
                                    general_dirty = true;
                                }

                                ui.horizontal_wrapped(|ui| {
                                    ui.add_sized(
                                        Vec2::new(150.0, 22.0),
                                        egui::Label::new(
                                            RichText::new("Default AI Difficulty:").strong(),
                                        ),
                                    );
                                    for diff in [
                                        AiDifficulty::VeryEasy,
                                        AiDifficulty::Easy,
                                        AiDifficulty::Medium,
                                        AiDifficulty::Hard,
                                        AiDifficulty::VeryHard,
                                        AiDifficulty::Impossible,
                                    ] {
                                        let col = if self.settings.default_ai_difficulty == diff {
                                            RW_ACCENT_CYAN
                                        } else {
                                            RW_BORDER_SLATE
                                        };
                                        if rw_menu_button(ui, diff.label(), col, Vec2::new(0.0, 22.0))
                                            .clicked()
                                        {
                                            self.settings.default_ai_difficulty = diff;
                                            general_dirty = true;
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                });

                                ui.add_space(4.0);
                                section_header(ui, "Default Unit Caps", RW_ACCENT_AMBER);
                                ui.horizontal_wrapped(|ui| {
                                    ui.add_sized(
                                        Vec2::new(150.0, 22.0),
                                        egui::Label::new(
                                            RichText::new("Single-Player Unit Cap:").strong(),
                                        ),
                                    );
                                    for (cap, lbl) in UNIT_CAP_CHOICES {
                                        let col = if self.settings.sp_unit_cap == cap {
                                            RW_ACCENT_CYAN
                                        } else {
                                            RW_BORDER_SLATE
                                        };
                                        if rw_menu_button(ui, lbl, col, Vec2::new(0.0, 24.0))
                                            .clicked()
                                        {
                                            self.settings.sp_unit_cap = cap;
                                            self.skirmish.unit_cap_per_team = cap;
                                            general_dirty = true;
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.add_sized(
                                        Vec2::new(150.0, 22.0),
                                        egui::Label::new(
                                            RichText::new("Multiplayer Unit Cap:").strong(),
                                        ),
                                    );
                                    for (cap, lbl) in UNIT_CAP_CHOICES {
                                        let col = if self.settings.mp_unit_cap == cap {
                                            RW_ACCENT_AMBER
                                        } else {
                                            RW_BORDER_SLATE
                                        };
                                        if rw_menu_button(ui, lbl, col, Vec2::new(0.0, 24.0))
                                            .clicked()
                                        {
                                            self.settings.mp_unit_cap = cap;
                                            self.mp_unit_cap_per_team = cap;
                                            self.sync_host_lobby_rules();
                                            general_dirty = true;
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                });
                                // UI-008: Live-sync preview in memory; persist on Save/Back only!
                                if general_dirty {
                                    self.sync_runner_from_settings();
                                }

                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(format!(
                                        "User Data Directory: {}",
                                        self.paths.data_dir.display()
                                    ))
                                    .monospace()
                                    .size(11.0)
                                    .color(text_muted),
                                );
                            }
                            SettingsTab::Graphics => {
                                section_header(ui, "Graphics", RW_ACCENT_EMERALD);
                                ui.horizontal_wrapped(|ui| {
                                    ui.add_sized(
                                        Vec2::new(150.0, 22.0),
                                        egui::Label::new(RichText::new("Display Mode:").strong()),
                                    );
                                    for mode in DisplayMode::ALL {
                                        let col = if self.settings.display_mode == mode {
                                            RW_ACCENT_CYAN
                                        } else {
                                            RW_BORDER_SLATE
                                        };
                                        if rw_menu_button(
                                            ui,
                                            mode.label(),
                                            col,
                                            Vec2::new(98.0, 26.0),
                                        )
                                        .clicked()
                                        {
                                            self.settings.display_mode = mode;
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                });
                                // UI-031: Window Resolution presets with 15s timed revert confirmation
                                ui.horizontal_wrapped(|ui| {
                                    ui.add_sized(
                                        Vec2::new(150.0, 22.0),
                                        egui::Label::new(RichText::new("Resolution:").strong()),
                                    );
                                    for (res_opt, lbl) in [
                                        (None, "Native"),
                                        (Some([1280_u32, 720]), "1280×720"),
                                        (Some([1600, 900]), "1600×900"),
                                        (Some([1920, 1080]), "1920×1080"),
                                        (Some([2560, 1440]), "2560×1440"),
                                    ] {
                                        let col = if self.settings.window_resolution == res_opt {
                                            RW_ACCENT_CYAN
                                        } else {
                                            RW_BORDER_SLATE
                                        };
                                        if rw_menu_button(ui, lbl, col, Vec2::new(0.0, 24.0))
                                            .clicked()
                                        {
                                            // P2CU-043: Preserve the original confirmed baseline
                                            // across rapid preset switches before Keep/Revert!
                                            let prev = self
                                                .pending_resolution_revert
                                                .map_or(self.settings.window_resolution, |(_, orig, _)| orig);
                                            self.settings.window_resolution = res_opt;
                                            if let Some(new_res) = res_opt {
                                                self.pending_resolution_revert =
                                                    Some((new_res, prev, 15.0));
                                            } else {
                                                self.pending_resolution_revert = None;
                                            }
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                });
                                if let Some(([new_w, new_h], prev_res, rem)) =
                                    self.pending_resolution_revert
                                {
                                    elevated_card_frame(RW_ACCENT_AMBER).show(ui, |ui| {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.label(
                                                RichText::new(format!(
                                                    "Keep {new_w}×{new_h}? Reverting in {:.0}s...",
                                                    rem.ceil()
                                                ))
                                                .size(11.5)
                                                .color(RW_ACCENT_AMBER),
                                            );
                                            if rw_menu_button(
                                                ui,
                                                "Keep",
                                                RW_ACCENT_EMERALD,
                                                Vec2::new(62.0, 22.0),
                                            )
                                            .clicked()
                                            {
                                                self.pending_resolution_revert = None;
                                                self.audio.trigger(SfxCue::BuildConfirm);
                                            }
                                            if rw_menu_button(
                                                ui,
                                                "Revert",
                                                RW_ACCENT_RED,
                                                Vec2::new(66.0, 22.0),
                                            )
                                            .clicked()
                                            {
                                                self.settings.window_resolution = prev_res;
                                                self.pending_resolution_revert = None;
                                                self.audio.trigger(SfxCue::UiClick);
                                            }
                                        });
                                    });
                                }
                                ui.horizontal_wrapped(|ui| {
                                    ui.add_sized(
                                        Vec2::new(150.0, 22.0),
                                        egui::Label::new(RichText::new("Render Quality:").strong()),
                                    );
                                    for (q, lbl) in [
                                        (RenderQuality::High, "High"),
                                        (RenderQuality::LowFx, "Reduced Effects (Low FX)"),
                                    ] {
                                        let col = if self.settings.render_quality == q {
                                            RW_ACCENT_EMERALD
                                        } else {
                                            RW_BORDER_SLATE
                                        };
                                        if rw_menu_button(ui, lbl, col, Vec2::new(0.0, 26.0))
                                            .clicked()
                                        {
                                            self.settings.render_quality = q;
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.add_sized(
                                        Vec2::new(150.0, 22.0),
                                        egui::Label::new(RichText::new("UI Scale:").strong()),
                                    );
                                    // UI-008: Live preview reversible on Cancel; no unrelated disk flush!
                                    let scale_resp = ui.add(
                                        egui::Slider::new(&mut self.ui_scale_draft, 0.75..=1.50)
                                            .step_by(0.05)
                                            .suffix("x"),
                                    );
                                    if scale_resp.drag_stopped()
                                        || (scale_resp.lost_focus() && !scale_resp.dragged())
                                    {
                                        self.settings.ui_scale =
                                            self.ui_scale_draft.clamp(0.75, 1.50);
                                    }
                                    if rw_menu_button(
                                        ui,
                                        "1.0x",
                                        RW_BORDER_SLATE,
                                        Vec2::new(48.0, 24.0),
                                    )
                                    .clicked()
                                    {
                                        self.ui_scale_draft = 1.0;
                                        self.settings.ui_scale = 1.0;
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.add_sized(
                                        Vec2::new(150.0, 22.0),
                                        egui::Label::new(RichText::new("Frame Rate Cap:").strong()),
                                    );
                                    for cap in [
                                        FpsCap::Cap60,
                                        FpsCap::Cap120,
                                        FpsCap::Cap144,
                                        FpsCap::Uncapped,
                                    ] {
                                        let col = if self.settings.fps_cap == cap {
                                            RW_ACCENT_CYAN
                                        } else {
                                            RW_BORDER_SLATE
                                        };
                                        if rw_menu_button(
                                            ui,
                                            cap.label(),
                                            col,
                                            Vec2::new(82.0, 26.0),
                                        )
                                        .clicked()
                                        {
                                            self.settings.fps_cap = cap;
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                });
                                ui.checkbox(&mut self.settings.vsync, "Vertical Sync (VSync)");
                                ui.checkbox(
                                    &mut self.settings.show_fps,
                                    "Show Live FPS Counter on HUD",
                                );
                                ui.checkbox(
                                    &mut self.settings.show_strategic_icons,
                                    "Show Zoomed-Out Strategic Icons",
                                );
                            }
                            SettingsTab::Audio => {
                                section_header(ui, "Audio", RW_ACCENT_AMBER);
                                let mut audio_preview_changed = false;
                                if ui
                                    .checkbox(
                                        &mut self.settings.synth_sfx_enabled,
                                        "Enable Sound Effects & Music",
                                    )
                                    .changed()
                                {
                                    audio_preview_changed = true;
                                }
                                self.audio.refresh_backend_status();
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new("Audio Output:").color(text_muted));
                                    let badge_col = if self.audio.backend_available {
                                        RW_ACCENT_EMERALD
                                    } else {
                                        RW_ACCENT_AMBER
                                    };
                                    neon_badge(ui, &self.audio.backend_label, badge_col);
                                    for warning in &self.audio_warnings {
                                        ui.colored_label(RW_ACCENT_AMBER, warning);
                                    }
                                });
                                for (val, label) in [
                                    (&mut self.settings.master_volume, "Master Volume"),
                                    (&mut self.settings.sfx_volume, "SFX Volume"),
                                    (&mut self.settings.interface_volume, "Interface Volume"),
                                    (&mut self.settings.music_volume, "Music Volume"),
                                ] {
                                    let r = ui.add(egui::Slider::new(val, 0.0..=1.0).text(label));
                                    if r.changed() {
                                        audio_preview_changed = true;
                                    }
                                }
                                if audio_preview_changed {
                                    self.audio.set_all_volumes(
                                        self.settings.synth_sfx_enabled,
                                        self.settings.master_volume,
                                        self.settings.sfx_volume,
                                        self.settings.interface_volume,
                                        self.settings.music_volume,
                                    );
                                }
                                ui.horizontal_wrapped(|ui| {
                                    let next_hk = self
                                        .keybinds
                                        .active_primary(KeyAction::NextMusicTrack)
                                        .map(crate::input::KeyChord::display_label)
                                        .unwrap_or_default();
                                    let next_tip = if next_hk.is_empty() {
                                        String::from("Switch to next procedural cyberpunk music track")
                                    } else {
                                        format!("Switch to next procedural cyberpunk music track ({next_hk})")
                                    };
                                    if rw_menu_button(
                                        ui,
                                        "Next Track",
                                        RW_ACCENT_AMBER,
                                        Vec2::new(108.0, 26.0),
                                    )
                                    .on_hover_text(next_tip)
                                    .clicked()
                                    {
                                        self.audio.next_music_track();
                                        self.audio.trigger(SfxCue::UiClick);
                                    }
                                    neon_badge(
                                        ui,
                                        &format!("Track: {}", self.audio.current_music_track_name()),
                                        RW_ACCENT_CYAN,
                                    );
                                    let test_lbl = if self.audio.backend_available {
                                        "Test Sound"
                                    } else {
                                        "Test Sound (Silent)"
                                    };
                                    if rw_menu_button(
                                        ui,
                                        test_lbl,
                                        RW_ACCENT_CYAN,
                                        Vec2::new(150.0, 26.0),
                                    )
                                    .on_hover_text("Play a world SFX cue controlled by SFX Volume")
                                    .clicked()
                                    {
                                        self.audio.set_all_volumes(
                                            self.settings.synth_sfx_enabled,
                                            self.settings.master_volume,
                                            self.settings.sfx_volume,
                                            self.settings.interface_volume,
                                            self.settings.music_volume,
                                        );
                                        self.audio.trigger(SfxCue::WeaponFire);
                                    }
                                });
                            }
                            SettingsTab::Controls => {
                                self.draw_settings_controls_tab(ui, rebind_captured_this_frame);
                            }
                            SettingsTab::LocalAiNetwork => {
                                section_header(ui, "Multiplayer & Network", RW_ACCENT_CYAN);
                                ui.horizontal_wrapped(|ui| {
                                    ui.add_sized(
                                        Vec2::new(165.0, 22.0),
                                        egui::Label::new(
                                            RichText::new("Default Lobby Tab:").strong(),
                                        ),
                                    );
                                    for (mode, lbl) in [
                                        (P2pMode::NostrP2p, "Room Browser"),
                                        (P2pMode::LanDiscovery, "LAN"),
                                        (P2pMode::DirectTicket, "Direct Join"),
                                    ] {
                                        let col = if self.settings.default_p2p_mode == mode {
                                            RW_ACCENT_CYAN
                                        } else {
                                            RW_BORDER_SLATE
                                        };
                                        if rw_menu_button(ui, lbl, col, Vec2::new(112.0, 24.0))
                                            .clicked()
                                        {
                                            self.settings.default_p2p_mode = mode;
                                            self.lobby_tab = lobby_tab_for_p2p_mode(mode);
                                            self.audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                });
                                ui.label(
                                    RichText::new(
                                        "Nostr Relays (comma-separated wss:// URLs; leave empty to disable public relays):",
                                    )
                                    .size(11.5)
                                    .color(text_muted),
                                );
                                ui.add(
                                    egui::TextEdit::multiline(&mut self.nostr_relays_draft)
                                        .desired_rows(2)
                                        .desired_width(
                                            (ui.available_width() - 20.0).clamp(220.0, 620.0),
                                        ),
                                );
                                ui.horizontal_wrapped(|ui| {
                                    // UI-008: Scoped relay-only apply never commits unrelated draft changes!
                                    if rw_menu_button(
                                        ui,
                                        "Apply Relays",
                                        RW_ACCENT_CYAN,
                                        Vec2::new(116.0, 24.0),
                                    )
                                    .clicked()
                                    {
                                        if self.apply_nostr_relays_only() {
                                            self.audio.trigger(SfxCue::BuildConfirm);
                                        } else {
                                            self.audio.trigger(SfxCue::ErrorAlert);
                                        }
                                    }
                                    if rw_menu_button(
                                        ui,
                                        "Reset Default Relays",
                                        RW_BORDER_SLATE,
                                        Vec2::new(148.0, 24.0),
                                    )
                                    .clicked()
                                    {
                                        self.nostr_relays_draft =
                                            ClientSettings::default().nostr_relays.join(", ");
                                        if self.apply_nostr_relays_only() {
                                            self.audio.trigger(SfxCue::BuildConfirm);
                                        } else {
                                            self.audio.trigger(SfxCue::ErrorAlert);
                                        }
                                    }
                                });

                                ui.add_space(10.0);
                                section_header(ui, "Unit orders", RW_ACCENT_EMERALD);
                                ui.label("The simulation controls computer opponents and unit movement.");
                                let mut toggles_changed = false;
                                toggles_changed |= ui
                                    .checkbox(
                                        &mut self.settings.enable_human_smart_pathing,
                                        "Avoid known threats while moving",
                                    )
                                    .changed();
                                toggles_changed |= ui
                                    .checkbox(
                                        &mut self.settings.enable_offscreen_self_preservation,
                                        "Off-Screen Smart Micro Assist",
                                    )
                                    .changed();
                                if toggles_changed {
                                    self.path_bridge.set_toggles(
                                        self.settings.enable_human_smart_pathing,
                                        self.settings.enable_offscreen_self_preservation,
                                    );
                                    self.sync_runner_from_settings();
                                }
                            }
                        }
                    });
            });
    }

    #[allow(clippy::too_many_lines)]
    fn draw_settings_controls_tab(&mut self, ui: &mut Ui, rebind_captured_this_frame: bool) {
        let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
        let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

        section_header(ui, "Controls & Keybinds", RW_ACCENT_CYAN);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Camera Preset:").strong().size(12.0));
            for preset in [ControlsPreset::RwArrows, ControlsPreset::WasdCamera] {
                let col = if self.settings.camera_preset == preset {
                    RW_ACCENT_EMERALD
                } else {
                    RW_BORDER_SLATE
                };
                if rw_menu_button(ui, preset.label(), col, Vec2::new(146.0, 24.0)).clicked() {
                    self.settings.camera_preset = preset;
                    self.keybinds.apply_camera_preset(preset);
                    self.runner.input.keybinds = self.keybinds.clone();
                    self.settings_pending_rebind = None;
                    self.settings_rebind_status = None;
                    self.audio.trigger(SfxCue::UiClick);
                }
            }
            if rw_menu_button(
                ui,
                "Reset Defaults",
                RW_ACCENT_AMBER,
                Vec2::new(118.0, 24.0),
            )
            .clicked()
            {
                self.settings.camera_preset = ControlsPreset::RwArrows;
                self.keybinds.reset_defaults();
                self.runner.input.keybinds = self.keybinds.clone();
                self.settings_pending_rebind = None;
                self.settings_rebind_status = Some(String::from("Restored default PC keybinds."));
                self.audio.trigger(SfxCue::UiClick);
            }
        });

        let mut ctrl_dirty = false;
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Mouse Orders:").strong().size(11.5));
            for mode in MouseOrdersMode::ALL {
                let col = if self.settings.mouse_orders == mode {
                    RW_ACCENT_CYAN
                } else {
                    RW_BORDER_SLATE
                };
                if rw_menu_button(ui, mode.label(), col, Vec2::new(0.0, 22.0)).clicked() {
                    self.settings.mouse_orders = mode;
                    ctrl_dirty = true;
                    self.audio.trigger(SfxCue::UiClick);
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Mouse Placement:").strong().size(11.5));
            for mode in MousePlacementMode::ALL {
                let col = if self.settings.mouse_placement == mode {
                    RW_ACCENT_CYAN
                } else {
                    RW_BORDER_SLATE
                };
                if rw_menu_button(ui, mode.label(), col, Vec2::new(0.0, 22.0)).clicked() {
                    self.settings.mouse_placement = mode;
                    ctrl_dirty = true;
                    self.audio.trigger(SfxCue::UiClick);
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ctrl_dirty |= ui
                .checkbox(
                    &mut self.settings.quick_rally,
                    "Quick Rally (Right-Click Factory)",
                )
                .changed();
            ctrl_dirty |= ui
                .checkbox(
                    &mut self.settings.double_click_attack_move,
                    "Double Right-Click Attack Move",
                )
                .changed();
            ctrl_dirty |= ui
                .checkbox(
                    &mut self.settings.enable_stance_cycle_hotkey,
                    "Enable stance cycle hotkey",
                )
                .changed();
            ctrl_dirty |= ui
                .checkbox(
                    &mut self.settings.edge_scroll_enabled,
                    "Edge-Scroll Panning",
                )
                .changed();
            ctrl_dirty |= ui
                .checkbox(
                    &mut self.keybinds.space_toggles_pause,
                    "Spacebar toggles Pause (default: Deselect All)",
                )
                .changed();
        });
        ui.horizontal_wrapped(|ui| {
            let s_resp = ui.add(
                egui::Slider::new(&mut self.settings.scroll_speed, 0.2..=4.0)
                    .step_by(0.1)
                    .suffix("x")
                    .text("Scroll Speed"),
            );
            let e_resp = ui.add(
                egui::Slider::new(&mut self.settings.edge_scroll_speed, 0.0..=4.0)
                    .step_by(0.1)
                    .suffix("x")
                    .text("Edge-Scroll Speed"),
            );
            if s_resp.drag_stopped()
                || (s_resp.lost_focus() && !s_resp.dragged())
                || e_resp.drag_stopped()
                || (e_resp.lost_focus() && !e_resp.dragged())
            {
                ctrl_dirty = true;
            }
        });
        if ctrl_dirty {
            self.sync_runner_from_settings();
        }

        // UI-028: Control Group bindings configuration (Create / Select / Add + Number Row & Numpad)
        ui.add_space(4.0);
        section_header(ui, "Control Group Bindings (0–9)", RW_ACCENT_AMBER);
        ui.label(
            RichText::new(self.keybinds.control_group_hint_summary())
                .size(11.5)
                .color(RW_ACCENT_CYAN),
        );
        let mut cg_changed = false;
        ui.horizontal_wrapped(|ui| {
            cg_changed |= ui
                .checkbox(
                    &mut self.keybinds.control_groups.enable_number_row,
                    "Number Row (0–9)",
                )
                .changed();
            cg_changed |= ui
                .checkbox(
                    &mut self.keybinds.control_groups.enable_numpad_groups,
                    "Numpad (0–9)",
                )
                .on_hover_text(
                    "Enable Numpad 0–9 for control groups (reserves Numpad digits from camera pan).",
                )
                .changed();
            cg_changed |= ui
                .checkbox(
                    &mut self.keybinds.control_groups.create_uses_alt,
                    "Create with Alt (instead of Ctrl)",
                )
                .changed();
            cg_changed |= ui
                .checkbox(
                    &mut self.keybinds.control_groups.add_uses_ctrl_shift,
                    "Add with Ctrl+Shift (instead of Shift)",
                )
                .changed();
        });
        if cg_changed {
            self.runner.input.keybinds = self.keybinds.clone();
        }

        // Overlapping Keybind Warning Banner (`#378 #15`)
        let overlaps = self.keybinds.overlapping_bindings();
        if !overlaps.is_empty() {
            elevated_card_frame(RW_ACCENT_RED).show(ui, |ui| {
                let summary: Vec<String> = overlaps
                    .iter()
                    .take(4)
                    .map(|(chord, acts)| {
                        let names: Vec<&str> = acts.iter().map(|a| a.display_name()).collect();
                        format!("{}: {}", chord.display_label(), names.join(" / "))
                    })
                    .collect();
                ui.add(
                    egui::Label::new(
                        RichText::new(format!(
                            "Overlapping keybinds ({}): {}",
                            overlaps.len(),
                            summary.join("  |  ")
                        ))
                        .strong()
                        .size(11.0)
                        .color(RW_ACCENT_RED),
                    )
                    .wrap(),
                );
            });
        }

        if let Some((act, is_sec)) = self.settings_pending_rebind {
            elevated_card_frame(RW_ACCENT_AMBER).show(ui, |ui| {
                ui.label(
                    RichText::new(format!(
                        "Press any key chord for '{}' ({}) — press Esc to cancel (0–9 reserved for Control Groups).",
                        act.display_name(),
                        if is_sec { "Alternate" } else { "Primary" }
                    ))
                    .strong()
                    .size(11.5)
                    .color(RW_ACCENT_AMBER),
                );
            });
        } else if let Some(msg) = &self.settings_rebind_status {
            ui.label(RichText::new(msg).size(11.0).color(RW_ACCENT_AMBER));
        } else {
            ui.label(
                RichText::new(
                    "Click Primary or Alternate to rebind; right-click any slot or click Clear to unbind.",
                )
                .size(11.0)
                .color(text_muted),
            );
        }

        // Full-width keybind table — responsive so zero right-edge clipping at 960x600 AND 640x400!
        let avail_w = ui.available_width();
        let compact_tbl = avail_w < 560.0;
        let chord_w = if compact_tbl { 80.0 } else { 122.0 };
        let act_btn_w = if compact_tbl { 38.0 } else { 48.0 };
        let name_w = (avail_w - (chord_w * 2.0 + act_btn_w * 2.0 + 36.0)).clamp(110.0, 290.0);

        for category in KeybindCategory::ALL {
            ui.add_space(4.0);
            section_header(ui, category.title(), RW_ACCENT_CYAN);
            for action in KeyAction::ALL {
                if action.category() != category {
                    continue;
                }
                let (pri_txt, sec_opt) = self.keybinds.effective_display_labels(action);
                let sec_txt = sec_opt.unwrap_or_else(|| String::from("—"));
                let listening_pri = self.settings_pending_rebind == Some((action, false));
                let listening_sec = self.settings_pending_rebind == Some((action, true));

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                    if compact_tbl {
                        ui.spacing_mut().button_padding = Vec2::new(4.0, 3.0);
                    }
                    ui.add_sized(
                        Vec2::new(name_w, 22.0),
                        egui::Label::new(
                            RichText::new(action.display_name())
                                .size(12.0)
                                .color(text_primary),
                        )
                        .truncate(),
                    )
                    .on_hover_text(action.tooltip_description());

                    let pri_resp = rw_menu_button(
                        ui,
                        if listening_pri {
                            "Press key..."
                        } else {
                            &pri_txt
                        },
                        if listening_pri {
                            RW_ACCENT_AMBER
                        } else if pri_txt == "Unbound" || pri_txt.starts_with("Off ") {
                            RW_BORDER_SLATE
                        } else {
                            RW_ACCENT_CYAN
                        },
                        Vec2::new(chord_w, 22.0),
                    )
                    .on_hover_text("Left-click: Rebind primary | Right-click: Clear");
                    if !rebind_captured_this_frame && pri_resp.clicked() {
                        self.settings_pending_rebind = Some((action, false));
                        self.settings_rebind_status = None;
                        self.audio.trigger(SfxCue::UiClick);
                    } else if pri_resp.secondary_clicked() {
                        self.keybinds.clear_primary(action);
                        self.runner.input.keybinds = self.keybinds.clone();
                        self.settings_pending_rebind = None;
                        self.audio.trigger(SfxCue::UiClick);
                    }

                    let sec_resp = rw_menu_button(
                        ui,
                        if listening_sec {
                            "Press key..."
                        } else {
                            &sec_txt
                        },
                        if listening_sec {
                            RW_ACCENT_AMBER
                        } else {
                            RW_BORDER_SLATE
                        },
                        Vec2::new(chord_w, 22.0),
                    )
                    .on_hover_text("Left-click: Rebind alternate | Right-click: Clear");
                    if !rebind_captured_this_frame && sec_resp.clicked() {
                        self.settings_pending_rebind = Some((action, true));
                        self.settings_rebind_status = None;
                        self.audio.trigger(SfxCue::UiClick);
                    } else if sec_resp.secondary_clicked() {
                        self.keybinds.clear_secondary(action);
                        self.runner.input.keybinds = self.keybinds.clone();
                        self.settings_pending_rebind = None;
                        self.audio.trigger(SfxCue::UiClick);
                    }

                    let clr_lbl = if compact_tbl { "Clr" } else { "Clear" };
                    let rst_lbl = if compact_tbl { "Rst" } else { "Reset" };
                    if rw_menu_button(ui, clr_lbl, RW_ACCENT_RED, Vec2::new(act_btn_w, 22.0))
                        .on_hover_text("Unbind primary and alternate keys for this action")
                        .clicked()
                    {
                        self.keybinds.clear_action(action);
                        self.runner.input.keybinds = self.keybinds.clone();
                        self.settings_pending_rebind = None;
                        self.audio.trigger(SfxCue::UiClick);
                    }

                    if rw_menu_button(ui, rst_lbl, RW_BORDER_SLATE, Vec2::new(act_btn_w, 22.0))
                        .on_hover_text("Restore default binding for this action")
                        .clicked()
                    {
                        self.keybinds.reset_action(action);
                        self.runner.input.keybinds = self.keybinds.clone();
                        self.settings_pending_rebind = None;
                        self.audio.trigger(SfxCue::UiClick);
                    }
                });
            }
        }
    }
}

const UNIT_CAP_CHOICES: [(u32, &str); 7] = [
    (100, "100"),
    (250, "250"),
    (500, "500"),
    (1_000, "1000"),
    (2_000, "2000"),
    (5_000, "5000"),
    (10_000, "10000"),
];

fn starting_units_override(
    ui: &mut Ui,
    slot: usize,
    choice: &mut Option<StartingUnitsPreset>,
) -> bool {
    let previous = *choice;
    egui::ComboBox::from_id_salt(("starting_units", slot))
        .selected_text(choice.map_or("Match default", starting_units_label))
        .show_ui(ui, |ui| {
            ui.selectable_value(choice, None, "Match default");
            for preset in StartingUnitsPreset::STOCK_MENU_ORDER {
                ui.selectable_value(choice, Some(preset), starting_units_label(preset));
            }
        })
        .response
        .on_hover_text("Starting units for this player");
    *choice != previous
}

const fn starting_units_label(preset: StartingUnitsPreset) -> &'static str {
    match preset {
        StartingUnitsPreset::Default => "Normal (1 builder)",
        StartingUnitsPreset::SmallArmy => "Small Army",
        StartingUnitsPreset::ThreeEngineers => "3 Engineers",
        StartingUnitsPreset::ThreeEngineersNoCc => "3 Engineers (No Command Center)",
        StartingUnitsPreset::ExperimentalSpider => "Experimental Spider",
        StartingUnitsPreset::ModularSpider => "Modular Spider",
        StartingUnitsPreset::FlyingFortress => "Flying Fortress",
        StartingUnitsPreset::SupportHovertank => "Support Hovertank",
        StartingUnitsPreset::CustomNone => "Custom (None)",
    }
}

const fn survival_difficulty_label(diff: i8) -> &'static str {
    match diff {
        ..=-2 => "Very Easy",
        -1 => "Easy",
        0 => "Medium",
        1 => "Hard",
        2 => "Very Hard",
        3.. => "Impossible",
    }
}

/// Converts lobby [`SkirmishSetupState`] settings into a network-synced [`MatchRulesSync`]
/// preserving Survival wave progression and difficulty (`CN-007`).
#[must_use]
pub fn skirmish_state_to_match_rules(
    skirmish: &SkirmishSetupState,
    modes: &[rw_modding::GameModeProto],
    unit_cap_per_team: u32,
    lock_teams: bool,
    mp_player_starting_units: &BTreeMap<PlayerId, StartingUnitsPreset>,
) -> MatchRulesSync {
    let raw_mode = rw_modding::GameModeProto::find(modes, &skirmish.game_mode);
    let resolve_rules = |m: &rw_modding::GameModeProto| {
        let mut r = m.rules();
        r.tech_level_cap = m.tech_level_cap.clamp(1, 4);
        // P2CU-047: Always propagate Survival wave style and difficulty so Scenario-Survival maps
        // launched under `standard_skirmish` honor user choices in both SP and MP!
        r.survival_classic_waves = skirmish.survival_classic_waves;
        r.survival_difficulty = skirmish.survival_difficulty.clamp(-2, 3);
        r
    };
    let (game_mode_id, mode_rules) = if raw_mode.is_some_and(|m| m.rules().is_sandbox) {
        let fallback =
            rw_modding::GameModeProto::find(modes, "standard_skirmish").map(resolve_rules);
        (String::from("standard_skirmish"), fallback)
    } else {
        (skirmish.game_mode.clone(), raw_mode.map(resolve_rules))
    };
    MatchRulesSync {
        game_mode_id,
        mode_rules,
        starting_credits: u32::try_from(skirmish.starting_credits.max(0)).unwrap_or(4_000),
        income_multiplier_pct: u32::from(skirmish.income_multiplier_pct),
        unit_cap_per_team: unit_cap_per_team.max(1),
        nukes_enabled: crate::state::effective_nukes(skirmish.nukes_enabled, mode_rules),
        shared_control: skirmish.shared_control,
        fog_mode: skirmish.fog_mode,
        starting_units: skirmish.starting_units,
        player_starting_units: mp_player_starting_units
            .iter()
            .map(|(pid, &preset)| (pid.0, preset))
            .collect(),
        revealed_map: skirmish.revealed_map,
        lock_teams,
        max_players: u8::try_from(rw_net::MAX_MULTIPLAYER_PLAYERS).unwrap_or(10),
        player_colors: BTreeMap::new(),
    }
}

/// Canonical save-filename sanitizer shared between the Named Save overwrite pre-check and
/// [`ClientApp::save_active_match_with_name`] (`P2CU-045` / `UI-015`).
///
/// # Errors
/// Returns a user-facing error message if the sanitized stem is empty or a reserved OS device name.
pub fn sanitize_save_stem(raw_stem: &str) -> Result<String, String> {
    let trimmed = raw_stem.trim();
    // Strip at most one trailing `.rws` (case-insensitive)
    let without_ext =
        if trimmed.len() >= 4 && trimmed[trimmed.len() - 4..].eq_ignore_ascii_case(".rws") {
            &trimmed[..trimmed.len() - 4]
        } else {
            trimmed
        };
    let mut sanitized: String = without_ext
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ' ') {
                c
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim()
        .to_owned();
    if sanitized.len() > 96 {
        sanitized.truncate(96);
        sanitized.trim().to_owned().clone_into(&mut sanitized);
    }
    if sanitized.is_empty() || sanitized.chars().all(|c| c == '_' || c == '.') {
        return Err(String::from("Enter a valid save file name."));
    }
    let upper = sanitized.to_ascii_uppercase();
    let is_windows_reserved = matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    );
    if is_windows_reserved {
        return Err(format!(
            "'{sanitized}' is a reserved filename — choose another name."
        ));
    }
    Ok(sanitized)
}

fn matches_recording(file: &ReplayFile, registry: &rw_types::BakedRegistry) -> bool {
    file.header.mod_registry_hash == [0; 32] || file.matches_registry_hash(registry)
}

/// Returns `true` if `maps` contains a map matching `file`'s exact recorded content hash.
#[must_use]
pub fn map_catalog_matches_recording(maps: &MapCatalog, file: &ReplayFile) -> bool {
    let hdr = &file.header;
    if hdr.map_hash == [0; 32] {
        maps.entries.iter().any(|m| m.id == hdr.config.map_id)
    } else {
        maps.entries.iter().any(|m| m.content_hash == hdr.map_hash)
    }
}

fn inspect_saved_file_meta(
    path: &Path,
    size_bytes: u64,
    is_save: bool,
    maps: &MapCatalog,
    registry: &rw_types::BakedRegistry,
) -> SavedFileMetadata {
    const MAX_INSPECT_BYTES: u64 = 32 * 1024 * 1024;
    if size_bytes > MAX_INSPECT_BYTES {
        return SavedFileMetadata {
            warning: Some(String::from("Oversized")),
            ..SavedFileMetadata::default()
        };
    }
    let result = if is_save {
        MatchSave::load_from_path(path).map(|save| {
            let revealed = save.revealed_map || save.replay.header.config.revealed_map;
            (
                save.replay,
                save.expected_checksum.tick.0,
                Some(save.starting_units),
                Some(revealed),
            )
        })
    } else {
        ReplayFile::load_from_path(path).map(|file| {
            let header = &file.header;
            let (ticks, units, revealed) = (
                header.total_ticks,
                header.config.starting_units,
                header.config.revealed_map,
            );
            (file, ticks, Some(units), Some(revealed))
        })
    };
    let (file, ticks, starting_units, revealed_map) = match result {
        Ok(tuple) => tuple,
        Err(err) => {
            let err_lc = err.to_string().to_ascii_lowercase();
            let warning = if err_lc.contains("version") || err_lc.contains("unsupported") {
                String::from("Version Mismatch")
            } else {
                String::from("Corrupt")
            };
            return SavedFileMetadata {
                warning: Some(warning),
                ..SavedFileMetadata::default()
            };
        }
    };
    let map_ok = map_catalog_matches_recording(maps, &file);
    let warning = if !matches_recording(&file, registry) {
        Some(String::from("Mod Mismatch"))
    } else if !map_ok {
        Some(String::from("Map Missing"))
    } else {
        None
    };
    SavedFileMetadata {
        map_id: Some(file.header.config.map_id),
        total_ticks: Some(ticks),
        starting_units,
        revealed_map,
        warning,
    }
}

fn draw_saved_file_meta_badges(ui: &mut Ui, meta: &SavedFileMetadata) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
        if let Some(map_id) = &meta.map_id {
            neon_badge(ui, map_id, RW_ACCENT_CYAN);
        }
        if let Some(ticks) = meta.total_ticks {
            let secs = ticks / u64::from(SIM_TICK_HZ);
            let mins = secs / 60;
            let rem = secs % 60;
            neon_badge(
                ui,
                &format!("{mins:02}:{rem:02} (t{ticks})"),
                RW_ACCENT_AMBER,
            );
        }
        if let Some(preset) = meta.starting_units
            && preset != StartingUnitsPreset::Default
        {
            neon_badge(ui, starting_units_label(preset), RW_ACCENT_EMERALD);
        }
        if meta.revealed_map == Some(true) {
            neon_badge(ui, "Revealed", RW_ACCENT_CYAN);
        }
        if let Some(warn) = &meta.warning {
            neon_badge(ui, warn, RW_ACCENT_RED);
        }
    });
}

/// Centered foreground confirmation modal with click-blocking scrim.
/// Returns `Some(true)` on confirm, `Some(false)` on cancel, or `None` while awaiting input.
fn draw_confirm_modal(
    ctx: &egui::Context,
    id_salt: &str,
    title: &str,
    body: &str,
    confirm_label: &str,
    confirm_accent: Color32,
) -> Option<bool> {
    let screen = ctx.content_rect();
    let card_w = (screen.width() - 32.0).clamp(240.0, 360.0);
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

    egui::Area::new(egui::Id::unique((id_salt, "scrim")))
        .order(Order::Foreground)
        .fixed_pos(screen.min)
        .interactable(true)
        .show(ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(screen.size(), Sense::click_and_drag());
            ui.painter().rect_filled(
                rect,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(5, 9, 16, 178),
            );
        });

    let mut result = None;
    let area_resp = egui::Area::new(egui::Id::unique(id_salt))
        .order(Order::Foreground)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            rw_menu_panel_frame(confirm_accent).show(ui, |ui| {
                ui.set_width(card_w);
                ui.label(RichText::new(title).strong().size(15.0).color(text_primary));
                ui.add_space(4.0);
                ui.add(egui::Label::new(RichText::new(body).size(11.5).color(text_muted)).wrap());
                ui.add_space(10.0);
                let half_w = ((card_w - 22.0) * 0.5).floor().max(90.0);
                ui.horizontal(|ui| {
                    if rw_menu_button(ui, "Cancel", RW_BORDER_SLATE, Vec2::new(half_w, 26.0))
                        .clicked()
                    {
                        result = Some(false);
                    }
                    if rw_menu_button(ui, confirm_label, confirm_accent, Vec2::new(half_w, 26.0))
                        .clicked()
                    {
                        result = Some(true);
                    }
                });
            });
        });
    ctx.move_to_top(area_resp.response.layer_id);
    result
}

fn is_not_found_error(err: &str) -> bool {
    let lc = err.to_ascii_lowercase();
    lc.contains("no such file") || lc.contains("not found") || lc.contains("cannot find the file")
}

/// Scans `dir` for files matching extension `ext` (case-insensitive) and returns newest-first entries.
fn scan_saved_files(dir: &Path, ext: &str) -> Vec<SavedFileEntry> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let matches_ext = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case(ext));
        if !matches_ext {
            continue;
        }
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_owned();
        let meta = entry.metadata().ok();
        let size_bytes = meta.as_ref().map_or(0, fs::Metadata::len);
        let modified_secs = meta
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        out.push(SavedFileEntry {
            file_name,
            path,
            size_bytes,
            modified_secs,
        });
    }
    out.sort_by(|a, b| {
        b.modified_secs
            .cmp(&a.modified_secs)
            .then_with(|| a.file_name.cmp(&b.file_name))
    });
    out
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn draw_lobby_row(
    ui: &mut Ui,
    lobby: &DiscoveredLobby,
    net: &mut NetBridge,
    local_map_hash: [u8; 32],
    map_installed: bool,
    map_hash_mismatch: bool,
    local_mod_hash: [u8; 32],
    audio: &mut SynthAudioEngine,
) -> Option<PendingRoomTransition> {
    let mut pending_switch = None;
    // P2CU-052: Compute mod hash match live against current `local_mod_hash` so toggling Core Only
    // or reloading mods updates discovered room compatibility immediately!
    let mod_hash_matches = lobby.mod_registry_hash == local_mod_hash;
    let compatible = mod_hash_matches && map_installed;
    let border = if compatible {
        RW_ACCENT_CYAN
    } else {
        RW_ACCENT_RED
    };

    egui::Frame::NONE
        .fill(RW_PANEL_ELEVATED)
        .stroke(Stroke::new(1.0, border.gamma_multiply(0.65)))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 3.0);
                neon_badge(ui, &lobby.room_code, RW_ACCENT_CYAN);
                ui.label(
                    RichText::new(format!(
                        "{}  ·  {} ({}/{})",
                        lobby.host_name, lobby.map_id, lobby.player_count, lobby.max_players
                    ))
                    .strong()
                    .size(11.5),
                );
                neon_badge(
                    ui,
                    biome_label(lobby.biome),
                    biome_accent_color(lobby.biome),
                );
                let fog_lbl = match lobby.fog_mode {
                    FogMode::None => "Fog: Off",
                    FogMode::Regular => "Fog: Regular",
                    FogMode::Los => "Fog: LOS",
                };
                neon_badge(ui, fog_lbl, RW_ACCENT_CYAN);
                if !map_installed {
                    neon_badge(
                        ui,
                        if map_hash_mismatch {
                            "Map Mismatch"
                        } else {
                            "Map Missing"
                        },
                        RW_ACCENT_RED,
                    );
                }
                neon_badge(
                    ui,
                    if mod_hash_matches {
                        "Mods Match"
                    } else {
                        "Mod Mismatch"
                    },
                    if mod_hash_matches {
                        RW_ACCENT_EMERALD
                    } else {
                        RW_ACCENT_RED
                    },
                );
                // P2CU-114: Prefer exact hosted ticket comparison when present so another host's
                // room sharing the same short room code is never mislabeled as our own!
                let is_own_room = net.is_host
                    && if let Some(hosted) = net.hosted_ticket_rw1.as_deref() {
                        hosted == lobby.ticket_rw1.as_str()
                    } else {
                        !net.host_room_code.is_empty() && net.host_room_code == lobby.room_code
                    };
                let is_full = lobby.max_players > 0 && lobby.player_count >= lobby.max_players;
                if is_full && !is_own_room {
                    neon_badge(ui, "Full", RW_ACCENT_AMBER);
                }
                let in_other_room = net.connection_phase().is_in_room() && !is_own_room;
                // UI-014: Disable Join on known incompatible content with clear remediation!
                let join_enabled =
                    compatible && !net.connecting_in_progress && !is_own_room && !is_full;
                let join_lbl = if is_own_room {
                    "Hosting"
                } else if !mod_hash_matches {
                    "Mod Mismatch"
                } else if map_hash_mismatch {
                    "Map Mismatch"
                } else if !map_installed {
                    "Map Missing"
                } else if is_full {
                    "Full"
                } else if net.connecting_in_progress {
                    "Joining..."
                } else if in_other_room {
                    "Switch"
                } else {
                    "Join"
                };
                let disabled_tip = if is_own_room {
                    "This is your own hosted room."
                } else if !mod_hash_matches {
                    "Mod mismatch — enable the matching mod packs in Mods and reload before joining."
                } else if map_hash_mismatch {
                    "Local map file differs from the host's map hash — install the exact matching map version."
                } else if !map_installed {
                    "Required map is not installed locally — install the map or its mod pack first."
                } else if is_full {
                    "This room is full."
                } else {
                    "Connecting to a room..."
                };
                let join_clicked = ui
                    .add_enabled_ui(join_enabled, |ui| {
                        rw_menu_button(
                            ui,
                            join_lbl,
                            if in_other_room {
                                RW_ACCENT_AMBER
                            } else {
                                RW_ACCENT_EMERALD
                            },
                            Vec2::new(if compatible { 68.0 } else { 96.0 }, 22.0),
                        )
                        .on_disabled_hover_text(disabled_tip)
                        .clicked()
                    })
                    .inner;
                if join_clicked {
                    // UI-005: Guard switching away from an active room!
                    if in_other_room {
                        pending_switch = Some(PendingRoomTransition::SwitchToDiscoveryLobby {
                            room_code: lobby.room_code.clone(),
                            host_name: lobby.host_name.clone(),
                            ticket_rw1: lobby.ticket_rw1.clone(),
                            local_map_hash,
                            map_id: lobby.map_id.clone(),
                            fog_mode: lobby.fog_mode,
                        });
                        audio.trigger(SfxCue::UiClick);
                    } else {
                        net.join_ticket_input.clone_from(&lobby.ticket_rw1);
                        net.active_lobby_fog_mode = Some(lobby.fog_mode);
                        if let Err(err) = net.start_connect_to_ticket(
                            &lobby.ticket_rw1,
                            local_map_hash,
                            local_mod_hash,
                            Some(lobby.map_id.clone()),
                            std::time::Duration::from_secs(3),
                        ) {
                            net.status_message = err;
                            audio.trigger(SfxCue::ErrorAlert);
                        } else {
                            audio.trigger(SfxCue::UiClick);
                        }
                    }
                }
            });
        });
    ui.add_space(3.0);
    pending_switch
}

/// Returns `true` when `entry` belongs to the active Single Player category (`UI-019`).
fn map_matches_sp_category(
    entry: &MapCatalogEntry,
    catalog: &MapCatalog,
    cat: SinglePlayerCategory,
) -> bool {
    match cat {
        SinglePlayerCategory::Campaign => entry.category == rw_sim::MapCategory::Campaign,
        SinglePlayerCategory::Skirmish => {
            entry.category == rw_sim::MapCategory::Skirmish && !catalog.is_mod_map(&entry.id)
        }
        SinglePlayerCategory::Challenge => entry.category == rw_sim::MapCategory::Challenge,
        SinglePlayerCategory::Survival => {
            entry.category == rw_sim::MapCategory::Survival
                || entry
                    .map
                    .scenario
                    .as_ref()
                    .is_some_and(rw_sim::map::MapScenario::is_survival)
        }
        SinglePlayerCategory::Custom => catalog.is_mod_map(&entry.id),
        SinglePlayerCategory::Sandbox => true,
    }
}

/// Returns `true` iff `entry_id` belongs to mod pack `pack_id` (`"<pack_id>:<map>"`).
#[must_use]
pub fn map_matches_mod_pack_filter(entry_id: &str, pack_id: &str) -> bool {
    entry_id
        .strip_prefix(pack_id)
        .is_some_and(|rest| rest.starts_with(':'))
}

/// Returns `true` iff Mod Details should offer `"View Maps"` for this mod pack.
#[must_use]
pub fn mod_pack_has_maps(maps: &MapCatalog, mod_id: &str, is_core: bool, active: bool) -> bool {
    is_core
        || (active
            && maps
                .entries
                .iter()
                .any(|m| map_matches_mod_pack_filter(&m.id, mod_id)))
}

/// Paints a true-aspect terrain + seat-colored numbered spawns minimap preview (`UI-030`, `UI-032`).
/// Centers an exact true-aspect content rectangle inside the panel box so extreme aspect ratios
/// (e.g. 4:1 maps) never stretch or bleed outside bounds, and ellipsizes long map titles cleanly.
#[allow(clippy::too_many_lines)]
fn draw_map_preview_box_with_seats(
    ui: &mut Ui,
    entry: &MapCatalogEntry,
    max_size: Vec2,
    seat_start_colors: &[(u8, u8)],
) {
    let map = &entry.map;
    let mw = f32::from(map.width.max(1));
    let mh = f32::from(map.height.max(1));
    let outer_size = Vec2::new(max_size.x.max(96.0), max_size.y.max(72.0));
    let (outer_rect, resp) = ui.allocate_exact_size(outer_size, Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(outer_rect, CornerRadius::same(2), RW_PANEL_BG);

    // Compute exact true-aspect letterboxed content rectangle centered inside `outer_rect` (`UI-030`)
    let inner_pad = 4.0;
    let avail = Vec2::new(
        (outer_rect.width() - inner_pad * 2.0).max(16.0),
        (outer_rect.height() - inner_pad * 2.0).max(16.0),
    );
    let scale = (avail.x / mw).min(avail.y / mh);
    let content_size = Vec2::new((mw * scale).max(4.0), (mh * scale).max(4.0));
    let content_rect = Rect::from_center_size(outer_rect.center(), content_size);
    let terrain_painter = painter.with_clip_rect(content_rect);

    let step_x = (usize::from(map.width) / 48).max(1);
    let step_y = (usize::from(map.height) / 48).max(1);
    #[allow(clippy::cast_precision_loss)]
    let cw = content_rect.width() * (step_x as f32 / mw);
    #[allow(clippy::cast_precision_loss)]
    let ch = content_rect.height() * (step_y as f32 / mh);

    for ty in (0..usize::from(map.height)).step_by(step_y) {
        for tx in (0..usize::from(map.width)).step_by(step_x) {
            let idx = ty * usize::from(map.width) + tx;
            if let Some(&kind) = map.tiles.get(idx) {
                let vmat = map.visual_material.get(idx).copied().map_or(
                    rw_types::TerrainVisualMaterial::Default,
                    rw_types::TerrainVisualMaterial::from_u8,
                );
                let col = rgba8_to_color32(terrain_visual_preview_rgba(map.biome, kind, vmat));
                #[allow(clippy::cast_precision_loss)]
                let px = content_rect.min.x + (tx as f32 / mw) * content_rect.width();
                #[allow(clippy::cast_precision_loss)]
                let py = content_rect.min.y + (ty as f32 / mh) * content_rect.height();
                let cell_rect =
                    Rect::from_min_size(Pos2::new(px, py), Vec2::new(cw + 0.6, ch + 0.6))
                        .intersect(content_rect);
                if cell_rect.is_positive() {
                    terrain_painter.rect_filled(cell_rect, CornerRadius::ZERO, col);
                }
            }
        }
    }

    // Highlight spawns numbered 1..N and colored by actual assigned seat color (`UI-030`)
    for (idx, sp) in map.spawns.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let px = content_rect.min.x + (sp.x as f32 / mw) * content_rect.width();
        #[allow(clippy::cast_precision_loss)]
        let py = content_rect.min.y + (sp.y as f32 / mh) * content_rect.height();
        let idx_u8 = u8::try_from(idx).unwrap_or(0);
        let assigned_color = seat_start_colors
            .iter()
            .find(|&&(start_idx, _)| start_idx == idx_u8)
            .map(|&(_, cidx)| team_color32(usize::from(cidx)));
        let col = assigned_color.unwrap_or(RW_BORDER_SLATE);
        let center = Pos2::new(px, py);
        terrain_painter.circle_filled(center, 6.0, col);
        terrain_painter.circle_stroke(center, 7.2, Stroke::new(1.2, Color32::WHITE));
        draw_outlined_text(
            &terrain_painter,
            center,
            Align2::CENTER_CENTER,
            &format!("{}", idx + 1),
            FontId::monospace(8.5),
            Color32::WHITE,
        );
    }

    painter.rect_stroke(
        outer_rect,
        CornerRadius::same(2),
        Stroke::new(1.0, RW_BORDER_SLATE),
        StrokeKind::Inside,
    );
    draw_corner_brackets(
        painter,
        outer_rect,
        biome_accent_color(entry.biome),
        8.0,
        1.5,
    );

    // UI-032: Measure and ellipsize long preview titles cleanly with hover tooltip
    let title_font = FontId::proportional(11.0);
    let title_col = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let max_title_w = (outer_rect.width() - 12.0).max(32.0);
    let mut title_text = entry.name.clone();
    let full_w = painter
        .layout_no_wrap(title_text.clone(), title_font.clone(), title_col)
        .size()
        .x;
    let truncated = if full_w > max_title_w {
        let mut chars: Vec<char> = entry.name.chars().collect();
        let mut fitted = false;
        while chars.len() > 1 {
            chars.pop();
            let cand = chars.iter().collect::<String>() + "…";
            if painter
                .layout_no_wrap(cand.clone(), title_font.clone(), title_col)
                .size()
                .x
                <= max_title_w
            {
                title_text = cand;
                fitted = true;
                break;
            }
        }
        if !fitted {
            title_text = String::from("…");
        }
        true
    } else {
        false
    };
    let clipped = painter.with_clip_rect(outer_rect);
    draw_outlined_text(
        &clipped,
        Pos2::new(outer_rect.min.x + 6.0, outer_rect.max.y - 5.0),
        Align2::LEFT_BOTTOM,
        &title_text,
        title_font,
        title_col,
    );
    if truncated {
        resp.on_hover_text(&entry.name);
    }
}

/// Renders a non-InGame status toast stored in `egui` context memory (e.g. screenshot capture
/// feedback on Main Menu, Skirmish Setup, Lobby, Replays, Mods, or Settings).
/// Draws the unified non-in-game status toast on menu screens (`UI-035`).
pub(crate) fn draw_non_ingame_menu_toast(ctx: &egui::Context, toast: &crate::input::TacticalToast) {
    let accent = if toast.is_smart_flank {
        RW_ACCENT_CYAN
    } else {
        RW_ACCENT_RED
    };
    let max_w = (ctx.content_rect().width() - 32.0).clamp(180.0, 520.0);
    egui::Area::new(egui::Id::unique("rw_menu_screen_toast_overlay"))
        .order(Order::Tooltip)
        .interactable(false)
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -18.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(10, 16, 26, 244))
                .stroke(Stroke::new(1.2, accent))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(egui::Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    ui.set_max_width(max_w);
                    ui.add(
                        egui::Label::new(
                            RichText::new(&toast.text).size(12.0).strong().color(accent),
                        )
                        .wrap(),
                    );
                });
        });
}
