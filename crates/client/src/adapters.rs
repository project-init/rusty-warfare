//! Clean integration adapters bridging `rw-client` to `rw-sim`, `rw-modding`, `rw-ai`, and `rw-net`.
//!
//! All subsystems gracefully degrade when optional local assets or network services
//! (such as public Nostr relays) are offline.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket as StdUdpSocket};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rw_ai::{
    AiDifficulty, DEFAULT_AMBUSH_THREAT_DELTA, MoveOrderRequest, PathRefinement, SmartPathAdvisor,
    SquadComposition, SquadTacticalContext, TransitAmbushCheck,
};
use rw_modding::{
    GameModeProto, HotReloadManager, LoadedModPack, LuauRuntimeConfig, ModDiagnostic,
    ModLoadOptions, ModManifest, ModMapEntry, ModProfilerStats, write_luau_typedefs,
};
use rw_net::replay::{CommandAuthority, MatchSave};
use rw_net::transport::{RoomPassword, TeamMatchStats};
use rw_net::{
    DEFAULT_STUN_SERVERS, DEFAULT_STUN_TIMEOUT, DesyncReport, LanBroadcaster, LanDiscoveryListener,
    LobbyAnnouncement, LobbyPeerEntry, LockstepBuffer, LockstepSession, MAX_CHAT_SENDER_BYTES,
    MAX_CHAT_TEXT_BYTES, MAX_KICK_REASON_BYTES, MAX_MULTIPLAYER_PLAYERS, MAX_PLAYER_COLOR_INDICES,
    MAX_TICKET_NOSTR_RELAYS, MatchRulesSync, ModDigestEntry, NOSTR_KIND_LOBBY_ANNOUNCEMENT,
    NetError, NetMessage, NostrFilter, NostrKeypair, NostrRelayPool, PeerIdentity, QuicP2pEndpoint,
    QuicPeerConnection, RECOMMENDED_CONNECT_TIMEOUT, REPLAY_FORMAT_VERSION, ReplayCommand,
    ReplayFile, ReplayHeader, ReplayTickFrame, decode_beacon, detect_lan_ipv4, encode_beacon,
    hex32, parse_lobby_announcement, sanitize_ticket_relays, send_udp_hole_punch_burst,
    sign_lobby_announcement, sign_nat_signal, sign_reconnect_proof,
    verify_authenticated_reconnect_request, verify_ticket_compatibility,
};
use rw_render::{RenderGhostRoute, RenderThreatZone, reload_unit_atlas_from_named_sprites};
use rw_sim::tmx::{LoadedMap, TmxMapMetadata, load_tmx_map};
use rw_sim::{
    MapData, SimCommand, SimWorld, UnitOrder, UnitRole, can_place_structure_terrain,
    default_cyberpunk_registry,
};
use rw_types::{
    BakedRegistry, BiomeKind, CYBERPUNK_HUD, DEFAULT_INPUT_DELAY_TICKS, FogMode, Formation,
    LockstepTurn, MatchConfig, ModManifestMeta, MoveDomain, NatSignalKind, OrderId, P2pMode,
    P2pTransportConfig, PeerId, PlayerCommand, PlayerId, Rgba8, RoomTicket, RoutePolicy,
    SimChecksums, SquadId, StampedCommand, StartingUnitsPreset, TeamId, TerrainKind, Tick, TilePos,
    UnitId, UnitTypeId, Vec2Fx, WeaponId,
};
use serde::{Deserialize, Serialize};
use tokio::runtime::{Builder as TokioRuntimeBuilder, Runtime as TokioRuntime};
use tokio::sync::{Semaphore, mpsc, watch};

use crate::mod_sink::ClientModSink;

/// Compact entry representing a playable map in [`MapCatalog`].
#[derive(Clone, Debug)]
pub struct MapCatalogEntry {
    /// Stable map identifier slug.
    pub id: String,
    /// Display name shown in Skirmish & Lobby UI.
    pub name: String,
    /// Playable map category (`skirmish`, `survival`, `challenge`, `campaign`).
    pub category: rw_sim::MapCategory,
    /// Cyberpunk visual biome.
    pub biome: BiomeKind,
    /// Maximum supported players (`1..=10`; `1` permitted for solo survival/campaign/challenge maps).
    pub max_players: u8,
    /// Team layout label (`1v1`, `2v2`, `5v5`, etc.).
    pub team_layout: String,
    /// Whether naval units are viable.
    pub naval_capable: bool,
    /// Source `.tmx` path (`None` for built-in fallback maps).
    pub source_path: Option<PathBuf>,
    /// Loaded simulation [`MapData`].
    pub map: MapData,
    /// Canonical BLAKE3 content hash (`map.content_hash()`).
    pub content_hash: [u8; 32],
}

impl MapCatalogEntry {
    /// Returns `true` for Campaign, Challenge, Survival, or other non-skirmish scripted scenario
    /// maps.
    #[must_use]
    pub fn is_scripted_scenario(&self) -> bool {
        self.category != rw_sim::MapCategory::Skirmish
            || self
                .map
                .scenario
                .as_ref()
                .is_some_and(rw_sim::MapScenario::is_non_skirmish_scenario)
    }

    /// Derives the playable lobby seat capacity from map metadata (`1..=10` for scripted scenario
    /// maps so 1-start solo missions never force a spurious second seat, `2..=10` for standard
    /// skirmish maps).
    #[must_use]
    pub fn playable_slot_cap(&self) -> usize {
        let min_cap = if self.is_scripted_scenario() { 1 } else { 2 };
        let declared = usize::from(self.max_players);
        if self.is_scripted_scenario() && self.map.spawns.len() == 1 && declared <= 1 {
            return 1;
        }
        declared.clamp(min_cap, 10)
    }
}

/// Discovered `.tmx` map roster, with a bundled copy of Hills for asset recovery.
#[derive(Clone, Debug)]
pub struct MapCatalog {
    /// Directory scanned for `.tmx` maps.
    pub maps_dir: PathBuf,
    /// Ordered playable map entries.
    pub entries: Vec<MapCatalogEntry>,
    /// Last non-fatal load notice, if any.
    pub load_notice: Option<String>,
    /// Map IDs sourced from active mods (`mods/<id>/maps/*.tmx`) so live reloads replace them cleanly.
    mod_map_ids: BTreeSet<String>,
}

impl MapCatalog {
    /// Loads maps from disk. If the directory fails to load, use the same Hills map
    /// that ships in the package so its ID never refers to a different battlefield.
    #[must_use]
    pub fn load_from_dir(maps_dir: impl Into<PathBuf>) -> Self {
        let dir = maps_dir.into();
        let mut load_notice = None;
        let mut entries = Vec::new();

        if dir.is_dir() {
            match rw_sim::tmx::load_all_playable_maps_isolated(&dir) {
                Ok((loaded, errors)) => {
                    for lm in loaded {
                        entries.push(entry_from_loaded_map(lm));
                    }
                    entries.sort_by(|a, b| {
                        a.category
                            .cmp(&b.category)
                            .then(a.max_players.cmp(&b.max_players))
                            .then(a.id.cmp(&b.id))
                    });
                    if !errors.is_empty() {
                        let first = &errors[0];
                        load_notice = Some(if entries.is_empty() {
                            format!(
                                "TMX scan failed for {} map(s) (first: {first}). Using bundled Hills.",
                                errors.len()
                            )
                        } else {
                            format!(
                                "Loaded {} map(s); skipped {} invalid TMX file(s) (first: {first}).",
                                entries.len(),
                                errors.len()
                            )
                        });
                    } else if entries.is_empty() {
                        load_notice = Some(format!(
                            "No .tmx files found in {}. Using bundled Hills.",
                            dir.display()
                        ));
                    }
                }
                Err(err) => {
                    load_notice = Some(format!("TMX scan notice: {err}. Using bundled Hills."));
                }
            }
        } else {
            load_notice = Some(format!(
                "Maps directory {} not found. Using bundled Hills.",
                dir.display()
            ));
        }

        if entries.is_empty() {
            entries.push(bundled_hills());
        }

        Self {
            maps_dir: dir,
            entries,
            load_notice,
            mod_map_ids: BTreeSet::new(),
        }
    }

    /// Resolves the default `maps/` directory using standalone OS asset priority
    /// (`RW_MAPS_DIR` -> CWD -> executable dir -> Unix FHS -> workspace parent).
    #[must_use]
    pub fn discover_default() -> Self {
        Self::load_from_dir(crate::paths::resolve_maps_dir())
    }

    /// Merges mod-bundled `.tmx` skirmish maps (`mods/<id>/maps/*.tmx`) into the catalog,
    /// cleanly replacing any previously merged mod maps on reload.
    pub fn merge_mod_maps(&mut self, mod_maps: &[ModMapEntry]) {
        if !self.mod_map_ids.is_empty() {
            self.entries.retain(|e| !self.mod_map_ids.contains(&e.id));
            self.mod_map_ids.clear();
        }
        for mm in mod_maps {
            let Ok(meta) = fs::symlink_metadata(&mm.path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            match load_tmx_map(&mm.path) {
                Ok(loaded) => {
                    let mut entry = entry_from_loaded_map(loaded);
                    entry.id.clone_from(&mm.map_id);
                    entry.name = format!("[{}] {}", mm.mod_id, entry.name);
                    if !self.entries.iter().any(|e| e.id == entry.id) {
                        self.mod_map_ids.insert(entry.id.clone());
                        self.entries.push(entry);
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        mod_id = %mm.mod_id,
                        map_id = %mm.map_id,
                        path = %mm.path.display(),
                        error = %err,
                        "skipping invalid mod-bundled .tmx map"
                    );
                }
            }
        }
        // Keep merged mod maps in deterministic sorted order at the end of the catalog (`P2CU-081`).
        let mod_ids = &self.mod_map_ids;
        self.entries.sort_by(|a, b| {
            let a_mod = mod_ids.contains(&a.id);
            let b_mod = mod_ids.contains(&b.id);
            a_mod.cmp(&b_mod).then_with(|| {
                if a_mod {
                    a.id.cmp(&b.id)
                } else {
                    std::cmp::Ordering::Equal
                }
            })
        });
    }

    /// True if this map came from an active optional package.
    #[must_use]
    pub fn is_mod_map(&self, id: &str) -> bool {
        self.mod_map_ids.contains(id)
    }

    /// Returns the map entry at `idx`, clamping safely to index `0`.
    #[must_use]
    pub fn get_clamped(&self, idx: usize) -> Option<&MapCatalogEntry> {
        self.entries.get(idx).or_else(|| self.entries.first())
    }

    /// Resolves the preferred land skirmish map for the built-in demo replay (`dual_ridge`,
    /// falling back to the first non-naval 2-player arena, then index `0`).
    #[must_use]
    pub fn find_demo_map(&self) -> Option<&MapCatalogEntry> {
        self.entries
            .iter()
            .find(|m| m.id == "dual_ridge")
            .or_else(|| {
                self.entries
                    .iter()
                    .find(|m| !m.naval_capable && m.max_players <= 2)
            })
            .or_else(|| self.entries.iter().find(|m| !m.naval_capable))
            .or_else(|| self.entries.first())
    }
}

fn entry_from_loaded_map(lm: LoadedMap) -> MapCatalogEntry {
    let TmxMapMetadata {
        id,
        name,
        category,
        biome,
        max_players,
        team_layout,
        naval_capable,
        ..
    } = lm.metadata;
    let is_scenario = category != rw_sim::MapCategory::Skirmish
        || lm
            .map
            .scenario
            .as_ref()
            .is_some_and(rw_sim::MapScenario::is_non_skirmish_scenario);
    let min_cap = if is_scenario { 1 } else { 2 };
    MapCatalogEntry {
        id,
        name,
        category,
        biome,
        max_players: max_players.clamp(min_cap, 10),
        team_layout,
        naval_capable,
        source_path: Some(lm.path),
        map: lm.map,
        content_hash: lm.content_hash,
    }
}

/// Builds a synthetic tactical arena for simulation and rendering tests.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_tactical_arena(
    id: &str,
    name: &str,
    biome: BiomeKind,
    width: u16,
    height: u16,
    max_players: u8,
) -> MapCatalogEntry {
    let mut map = MapData::flat_industrial(width, height)
        .with_name(name)
        .with_biome(biome);

    let w = i32::from(width);
    let h = i32::from(height);
    let cx = w / 2;
    let cy = h / 2;

    for y in 0..h {
        for x in 0..w {
            let pos = TilePos::new(x, y);
            let kind = match biome {
                BiomeKind::DarkArchipelago => {
                    let dx = (x - cx).abs();
                    let dy = (y - cy).abs();
                    if ((dx > w / 4 || dy > h / 4) && (dx + dy > (w + h) / 3))
                        || (dx <= 6 && dy <= 6)
                    {
                        TerrainKind::IndustrialFloor
                    } else if (x - cx).abs() <= 1 || (y - cy).abs() <= 1 {
                        TerrainKind::ShallowWater
                    } else {
                        TerrainKind::DeepWater
                    }
                }
                BiomeKind::SlagCaldera => {
                    if (x - cx).abs() <= 2 && (y - cy).abs() > 4 {
                        TerrainKind::MoltenSlag
                    } else if (x - cx).abs() <= 2 {
                        TerrainKind::Bridge
                    } else {
                        TerrainKind::AshSand
                    }
                }
                BiomeKind::AcidWetlands => {
                    if (x - cx).abs() <= 3 && (y - cy).abs() != 8 && (y - cy).abs() != 9 {
                        if (x - cx).abs() <= 1 {
                            TerrainKind::DeepWater
                        } else {
                            TerrainKind::AcidSwamp
                        }
                    } else if (x - cx).abs() <= 3 {
                        TerrainKind::Bridge
                    } else {
                        TerrainKind::IndustrialFloor
                    }
                }
                BiomeKind::AshDesert => {
                    if (x - cx).abs() == 10 && (y - cy).abs() < 6 {
                        TerrainKind::MegastructureCliff
                    } else {
                        TerrainKind::AshSand
                    }
                }
                BiomeKind::ToxicHighlands => {
                    if ((x - cx).abs() == 8 && (y - cy).abs() > 5)
                        || ((y - cy).abs() == 10 && (x - cx).abs() > 8)
                    {
                        TerrainKind::MegastructureCliff
                    } else if (x - cx).abs() <= 2 && (y - cy).abs() <= 2 {
                        TerrainKind::AcidSwamp
                    } else {
                        TerrainKind::IndustrialFloor
                    }
                }
                BiomeKind::NeonRidge => {
                    if (x - cx).abs() <= 2 && (y - cy).abs() >= 6 && (y - cy).abs() <= 11 {
                        TerrainKind::MegastructureCliff
                    } else if (x - cx).abs() <= 1 && (y - cy).abs() > 14 {
                        TerrainKind::DeepWater
                    } else if (x - cx).abs() <= 1 && (y - cy).abs() == 14 {
                        TerrainKind::Bridge
                    } else {
                        TerrainKind::IndustrialFloor
                    }
                }
            };
            map.set_tile(pos, kind);
        }
    }

    // Symmetrical spawns & resource pools
    let margin_x = (w / 6).max(6);
    let margin_y = (h / 6).max(6);
    let spawn_coords = if max_players <= 2 {
        vec![
            TilePos::new(margin_x, cy),
            TilePos::new(w - 1 - margin_x, cy),
        ]
    } else {
        vec![
            TilePos::new(margin_x, margin_y),
            TilePos::new(w - 1 - margin_x, margin_y),
            TilePos::new(w - 1 - margin_x, h - 1 - margin_y),
            TilePos::new(margin_x, h - 1 - margin_y),
        ]
    };
    for sp in &spawn_coords {
        // Ensure clear industrial floor around each spawn
        for dy in -3..=3 {
            for dx in -3..=3 {
                map.set_tile(
                    TilePos::new(sp.x + dx, sp.y + dy),
                    TerrainKind::IndustrialFloor,
                );
            }
        }
        map.spawns.push(*sp);
        let r1 = TilePos::new((sp.x - 4).clamp(2, w - 3), (sp.y - 4).clamp(2, h - 3));
        let r2 = TilePos::new((sp.x - 4).clamp(2, w - 3), (sp.y + 4).clamp(2, h - 3));
        map.set_tile(r1, TerrainKind::ResourceNode);
        map.set_tile(r2, TerrainKind::ResourceNode);
    }
    // Contested center resource nodes
    map.set_tile(TilePos::new(cx, (cy - 5).max(2)), TerrainKind::ResourceNode);
    map.set_tile(
        TilePos::new(cx, (cy + 5).min(h - 3)),
        TerrainKind::ResourceNode,
    );

    let content_hash = map.content_hash();
    let naval_capable = matches!(biome, BiomeKind::DarkArchipelago | BiomeKind::AcidWetlands);
    MapCatalogEntry {
        id: id.to_owned(),
        name: name.to_owned(),
        category: rw_sim::MapCategory::Skirmish,
        biome,
        max_players,
        team_layout: if max_players <= 2 {
            String::from("1v1")
        } else {
            String::from("2v2 / FFA")
        },
        naval_capable,
        source_path: None,
        map,
        content_hash,
    }
}

/// Parses the compile-time embedded `dual_ridge.tmx` fallback map (`P4CU-011`).
///
/// # Errors
///
/// Returns an error string if the embedded TMX payload fails to parse.
pub fn parse_bundled_hills() -> Result<rw_sim::tmx::LoadedMap, String> {
    rw_sim::tmx::parse_tmx_str(
        include_str!("../../../maps/dual_ridge.tmx"),
        "dual_ridge.tmx",
    )
    .map_err(|err| err.to_string())
}

pub(crate) fn bundled_hills() -> MapCatalogEntry {
    match parse_bundled_hills() {
        Ok(hills) => {
            let mut entry = entry_from_loaded_map(hills);
            entry.source_path = None;
            entry
        }
        Err(err) => {
            tracing::error!(
                error = %err,
                "embedded dual_ridge.tmx failed to parse; falling back to synthetic arena"
            );
            build_tactical_arena("dual_ridge", "Dual Ridge", BiomeKind::NeonRidge, 40, 40, 2)
        }
    }
}

/// Renders a natural terrain color for `(BiomeKind, TerrainKind)`,
/// matching the in-game minimap and `terrain.wgsl` across all 6 biomes.
#[must_use]
pub const fn terrain_preview_rgba(biome: BiomeKind, terrain: TerrainKind) -> Rgba8 {
    terrain_visual_preview_rgba(biome, terrain, rw_types::TerrainVisualMaterial::Default)
}

/// Renders a visual-material-aware terrain color for `(BiomeKind, TerrainKind, TerrainVisualMaterial)`,
/// keeping the HUD minimap and map preview thumbnails 100% consistent with `terrain.wgsl` and
/// `software.rs` (`MAP-007`).
#[must_use]
pub const fn terrain_visual_preview_rgba(
    biome: BiomeKind,
    terrain: TerrainKind,
    visual: rw_types::TerrainVisualMaterial,
) -> Rgba8 {
    match visual {
        rw_types::TerrainVisualMaterial::FrozenIceBarrier => {
            return Rgba8::from_rgb(0x6D, 0xC8, 0xF0);
        }
        rw_types::TerrainVisualMaterial::TemperateGrass => {
            return Rgba8::from_rgb(0x5C, 0x86, 0x42);
        }
        rw_types::TerrainVisualMaterial::CoastalSandTransition => {
            return Rgba8::from_rgb(0x9E, 0x94, 0x62);
        }
        rw_types::TerrainVisualMaterial::ShallowWaterSurface => {
            return Rgba8::from_rgb(0x3B, 0x7D, 0xAC);
        }
        rw_types::TerrainVisualMaterial::Default => {}
    }
    match terrain {
        TerrainKind::DeepWater => Rgba8::from_rgb(0x1D, 0x4E, 0x7E),
        TerrainKind::ShallowWater => Rgba8::from_rgb(0x3B, 0x7D, 0xAC),
        TerrainKind::Bridge => Rgba8::from_rgb(0x8B, 0x94, 0x9E),
        TerrainKind::ResourceNode => Rgba8::from_rgb(0xF5, 0xDF, 0x76),
        TerrainKind::MoltenSlag => Rgba8::from_rgb(0xDF, 0x52, 0x1A),
        TerrainKind::AcidSwamp => Rgba8::from_rgb(0x58, 0x72, 0x42),
        TerrainKind::MegastructureCliff => match biome {
            BiomeKind::ToxicHighlands => Rgba8::from_rgb(0x7C, 0x8A, 0x98),
            BiomeKind::SlagCaldera => Rgba8::from_rgb(0x3C, 0x37, 0x35),
            _ => Rgba8::from_rgb(0x60, 0x5C, 0x55),
        },
        TerrainKind::IndustrialFloor => match biome {
            BiomeKind::NeonRidge => Rgba8::from_rgb(0x5C, 0x86, 0x42),
            BiomeKind::AshDesert => Rgba8::from_rgb(0xC5, 0xA6, 0x67),
            BiomeKind::SlagCaldera => Rgba8::from_rgb(0x4B, 0x45, 0x42),
            BiomeKind::AcidWetlands => Rgba8::from_rgb(0x52, 0x75, 0x42),
            BiomeKind::DarkArchipelago => Rgba8::from_rgb(0x56, 0x80, 0x44),
            BiomeKind::ToxicHighlands => Rgba8::from_rgb(0xD4, 0xE1, 0xEC),
        },
        TerrainKind::AshSand => match biome {
            BiomeKind::NeonRidge => Rgba8::from_rgb(0x74, 0x94, 0x52),
            BiomeKind::AshDesert => Rgba8::from_rgb(0xB4, 0x93, 0x54),
            BiomeKind::SlagCaldera => Rgba8::from_rgb(0x5E, 0x54, 0x4D),
            BiomeKind::AcidWetlands => Rgba8::from_rgb(0x6B, 0x72, 0x48),
            BiomeKind::DarkArchipelago => Rgba8::from_rgb(0xBA, 0xA3, 0x6C),
            BiomeKind::ToxicHighlands => Rgba8::from_rgb(0xB5, 0xC6, 0xD6),
        },
    }
}

/// Metadata for a mod folder discovered inside `mods/` (including disabled or errored mods).
#[expect(
    clippy::struct_excessive_bools,
    reason = "mod package metadata tracks independent core, enabled, active, valid, and duplicate flags"
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveredModEntry {
    /// Mod identifier (`mod.toml` `id`, or folder name if manifest parse failed).
    pub mod_id: String,
    /// Containing folder name inside `mods/` (disambiguates duplicate `mod_id` entries cleanly).
    pub folder_name: String,
    /// Human-readable display name.
    pub name: String,
    /// Semantic version string.
    pub version: String,
    /// Mod author.
    pub author: String,
    /// Short description.
    pub description: String,
    /// `true` for the mandatory `"core"` base mod.
    pub is_core: bool,
    /// Whether this mod is currently enabled in user settings.
    pub enabled: bool,
    /// Whether this mod is currently active in the loaded [`BakedRegistry`].
    pub active: bool,
    /// Whether this folder's `mod.toml` parsed cleanly (invalid/symlink/duplicate entries are false).
    pub manifest_valid: bool,
    /// `true` if another folder already claimed the same `mod_id`.
    pub duplicate_id: bool,
    /// Optional load/runtime diagnostic error message if isolated & skipped.
    pub error: Option<String>,
}

/// Status banner emitted by [`ModBridge::hot_reload`] or [`ModBridge::reload_with_options`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModStatusBanner {
    /// `true` when reload succeeded; `false` when rolled back or diagnostics occurred.
    pub ok: bool,
    /// Human-readable message displayed in Sandbox / Mod Manager HUD.
    pub message: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ReloadStatus {
    Applied,
    Isolated,
    RolledBack,
}

/// Live bridge to `rw-modding` (`ModLoader`, `ModLoadOptions`, per-mod error isolation,
/// `LuauRuntime`, `.d.luau` export, custom sprite atlas reload, and profiler).
#[derive(Debug)]
pub struct ModBridge {
    mods_dir: PathBuf,
    options: ModLoadOptions,
    hot_reload_manager: Option<HotReloadManager>,
    discovered_mods: Vec<DiscoveredModEntry>,
    fallback_registry: Arc<BakedRegistry>,
    /// Cached immutable `Arc<BakedRegistry>` avoiding deep clones on every call (`P2CU-076`).
    cached_registry: Arc<BakedRegistry>,
    /// Last hot-reload or export notification banner.
    pub last_banner: Option<ModStatusBanner>,
    /// Non-fatal custom PNG sprite warnings returned by `rw_render::reload_unit_atlas_from_registry`.
    pub last_sprite_warnings: Vec<String>,
}

impl ModBridge {
    /// Initializes the mod bridge against `mods_dir` using default options (all mods enabled,
    /// per-mod error isolation on so a broken community mod never kills `"core"`).
    #[must_use]
    pub fn load_from_dir(mods_dir: impl Into<PathBuf>) -> Self {
        Self::load_from_dir_with_options(
            mods_dir,
            ModLoadOptions {
                enabled_mods: None,
                load_order: Vec::new(),
                isolate_errors: true,
            },
        )
    }

    /// Initializes the mod bridge against `mods_dir` with explicit enable/disable & load-order options.
    #[must_use]
    pub fn load_from_dir_with_options(
        mods_dir: impl Into<PathBuf>,
        mut options: ModLoadOptions,
    ) -> Self {
        options.isolate_errors = true;
        let dir = mods_dir.into();
        let fallback_registry = Arc::new(default_cyberpunk_registry());
        let cached_registry = Arc::clone(&fallback_registry);
        let mut bridge = Self {
            mods_dir: dir,
            options,
            hot_reload_manager: None,
            discovered_mods: Vec::new(),
            fallback_registry,
            cached_registry,
            last_banner: None,
            last_sprite_warnings: Vec::new(),
        };
        let _ = bridge.hot_reload();
        bridge
    }

    /// Discovers `mods/` using standalone OS asset priority
    /// (`RW_MODS_DIR` -> CWD -> executable dir -> Unix FHS -> workspace parent).
    #[must_use]
    pub fn discover_default() -> Self {
        Self::load_from_dir(crate::paths::resolve_mods_dir())
    }

    /// Returns the currently active immutable [`BakedRegistry`].
    #[must_use]
    pub fn active_registry(&self) -> Arc<BakedRegistry> {
        Arc::clone(&self.cached_registry)
    }

    /// Returns loaded mod metadata entries (or a synthetic baseline entry when using default registry).
    #[must_use]
    pub fn loaded_mods(&self) -> Vec<ModManifestMeta> {
        if let Some(pack) = self.mod_pack() {
            pack.registry.mods.clone()
        } else {
            vec![ModManifestMeta {
                mod_id: String::from("core-builtin"),
                version: String::from("0.1.0"),
                content_hash: self.fallback_registry.content_hash,
            }]
        }
    }

    /// Returns per-mod [`ModDigestEntry`] records for exact multiplayer handshake diffing.
    #[must_use]
    pub fn mod_digest_entries(&self) -> Vec<ModDigestEntry> {
        self.loaded_mods()
            .into_iter()
            .map(|m| ModDigestEntry {
                mod_id: m.mod_id,
                version: m.version,
                hash_hex: hex32(&m.content_hash),
            })
            .collect()
    }

    /// Returns ALL mod folders discovered inside `mods_dir` (enabled, disabled, and errored).
    #[must_use]
    pub fn discovered_mods(&self) -> &[DiscoveredModEntry] {
        &self.discovered_mods
    }

    /// Returns non-fatal load/runtime diagnostics recorded for isolated community mods.
    #[must_use]
    pub fn mod_diagnostics(&self) -> &[ModDiagnostic] {
        self.mod_pack()
            .map_or(&[], |p| p.mod_diagnostics.as_slice())
    }

    /// Returns baked game mode presets from loaded mods (`mods/core/data/game_modes/game_modes.toml` + mods).
    #[must_use]
    pub fn game_modes(&self) -> &[GameModeProto] {
        self.mod_pack().map_or(&[], |p| p.game_modes.as_slice())
    }

    /// Returns custom `.tmx` maps bundled inside loaded mods (`mods/<id>/maps/*.tmx`).
    #[must_use]
    pub fn mod_maps(&self) -> &[ModMapEntry] {
        self.mod_pack().map_or(&[], |p| p.mod_maps.as_slice())
    }

    /// Returns multi-turret mount overrides for `SimWorld::apply_unit_turrets`.
    #[must_use]
    pub fn sim_unit_turrets(&self) -> BTreeMap<UnitTypeId, Vec<rw_types::TurretProto>> {
        self.mod_pack()
            .map(LoadedModPack::sim_unit_turrets)
            .unwrap_or_default()
    }

    /// Returns custom mod weapon WAV file paths keyed by [`WeaponId`] for [`crate::audio::SynthAudioEngine`].
    #[must_use]
    pub fn weapon_sfx(&self) -> BTreeMap<WeaponId, PathBuf> {
        self.mod_pack()
            .map(|p| p.weapon_sfx.clone())
            .unwrap_or_default()
    }

    /// Returns the canonical BLAKE3 digest of the active [`BakedRegistry`].
    #[must_use]
    pub fn registry_hash(&self) -> [u8; 32] {
        self.mod_pack()
            .map_or(self.fallback_registry.content_hash, |pack| {
                pack.registry.content_hash
            })
    }

    /// Returns the configured mods directory path.
    #[must_use]
    pub fn mods_dir(&self) -> &Path {
        &self.mods_dir
    }

    /// Returns current [`ModLoadOptions`].
    #[must_use]
    pub const fn load_options(&self) -> &ModLoadOptions {
        &self.options
    }

    /// Returns the live [`HotReloadManager`] initialized with [`Self::load_options`], if any.
    #[must_use]
    pub const fn hot_reload_manager(&self) -> Option<&HotReloadManager> {
        self.hot_reload_manager.as_ref()
    }

    /// Checks for edits without publishing a new pack before validation.
    pub fn poll_disk_hot_reload(&mut self) -> Option<ModStatusBanner> {
        if matches!(self.hot_reload_manager.as_mut()?.poll_changed_files(), Ok(files) if files.is_empty())
        {
            return None;
        }
        Some(self.hot_reload())
    }

    /// Applies enablement and load order changes only after a successful load.
    pub fn reload_with_options(&mut self, options: ModLoadOptions) -> ModStatusBanner {
        self.reload_checked(Some(options), |_, _| Ok(())).1
    }

    /// Reloads preserving assigned IDs and the last usable pack on failure.
    pub fn hot_reload(&mut self) -> ModStatusBanner {
        self.reload_checked(None, |_, _| Ok(())).1
    }

    /// Run the host's last fallible check before publishing any assets, options or runtime.
    pub(crate) fn reload_checked(
        &mut self,
        options: Option<ModLoadOptions>,
        validate: impl FnOnce(Option<&LoadedModPack>, &LoadedModPack) -> Result<(), String>,
    ) -> (ReloadStatus, ModStatusBanner) {
        let preserve_ids = options.is_none();
        let mut options = options.unwrap_or_else(|| self.options.clone());
        options.isolate_errors = true;
        let mut scanned = scan_discovered_mod_entries(&self.mods_dir, &options);
        let candidate = if !self.mods_dir.is_dir() || !has_any_mod_manifest(&self.mods_dir) {
            Err(format!(
                "No unit pack found in {}. Restore mods/core and reload.",
                self.mods_dir.display()
            ))
        } else if preserve_ids && let Some(manager) = &self.hot_reload_manager {
            manager.stage_reload().map_err(|e| e.to_string())
        } else {
            HotReloadManager::new_with_options(
                &self.mods_dir,
                LuauRuntimeConfig::default(),
                options.clone(),
            )
            .map_err(|e| e.to_string())
        };
        let candidate = match candidate {
            Ok(candidate) => candidate,
            Err(error) => return self.rollback(scanned, &[], &error),
        };
        let pack = candidate.mod_pack();
        let skipped: Vec<_> = pack
            .mod_diagnostics
            .iter()
            .filter(|diag| diag.skipped)
            .collect();
        if let Some(previous) = self.mod_pack()
            && (pack.manifests.is_empty()
                || (preserve_ids
                    && skipped.iter().any(|diag| {
                        !previous
                            .mod_diagnostics
                            .iter()
                            .any(|old| old.skipped && old.mod_id == diag.mod_id)
                    })))
        {
            let error = skipped
                .iter()
                .map(|diag| format!("[{}] {}", diag.mod_id, diag.message))
                .collect::<Vec<_>>()
                .join("; ");
            return self.rollback(scanned, &pack.mod_diagnostics, &error);
        }
        if let Err(error) = validate(self.mod_pack(), pack) {
            return self.rollback(scanned, &pack.mod_diagnostics, &error);
        }

        apply_pack_status_and_dag_order(&mut scanned, pack, &options, &[], false);
        let status = if skipped.is_empty() {
            ReloadStatus::Applied
        } else {
            ReloadStatus::Isolated
        };
        let mut message = format!(
            "Loaded {} mod(s) ({} units)",
            pack.manifests.len(),
            pack.registry.units.len()
        );
        if !skipped.is_empty() {
            let _ = write!(message, ", skipped {} broken mod(s)", skipped.len());
        }
        let _ = write!(
            message,
            " | BLAKE3 {}",
            short_hex(&pack.registry.content_hash)
        );
        let banner = ModStatusBanner {
            ok: status == ReloadStatus::Applied,
            message,
        };
        if self.mod_pack() == Some(pack) {
            // P2CU-076: Even on no-op pack equality, refresh `hot_reload_manager` fingerprints
            // from `candidate` so edited comments/non-semantic files don't re-trigger hot-reload.
            self.hot_reload_manager = Some(candidate);
            if let Some(manager) = &mut self.hot_reload_manager {
                manager.set_load_options(options.clone());
            }
        } else {
            self.last_sprite_warnings = reload_unit_atlas_from_named_sprites(
                &pack.registry.units,
                &pack.unit_sprites,
                &pack.turret_sprites,
            )
            .1;
            self.cached_registry = Arc::new(pack.registry.clone());
            self.hot_reload_manager = Some(candidate);
        }
        self.options = options;
        self.discovered_mods = scanned;
        self.last_banner = Some(banner.clone());
        (status, banner)
    }

    fn rollback(
        &mut self,
        mut scanned: Vec<DiscoveredModEntry>,
        diagnostics: &[ModDiagnostic],
        error: &str,
    ) -> (ReloadStatus, ModStatusBanner) {
        self.reconcile_discovered_against_retained(&mut scanned, diagnostics);
        self.discovered_mods = scanned;
        let banner = ModStatusBanner {
            ok: false,
            message: format!("HOT-RELOAD ROLLED BACK (last-good active): {error}"),
        };
        self.last_banner = Some(banner.clone());
        (ReloadStatus::RolledBack, banner)
    }

    fn reconcile_discovered_against_retained(
        &self,
        entries: &mut [DiscoveredModEntry],
        rollback_diags: &[ModDiagnostic],
    ) {
        // P2CU-076: Always restore `entry.enabled` from the retained `self.options` so a rolled-back
        // toggle never displays the rejected candidate enablement in Mod Manager UI.
        for entry in entries.iter_mut() {
            if !entry.duplicate_id && entry.manifest_valid {
                entry.enabled = entry.is_core
                    || self
                        .options
                        .enabled_mods
                        .as_ref()
                        .is_none_or(|set| set.contains(&entry.mod_id));
            }
        }
        if let Some(retained) = self.mod_pack() {
            apply_pack_status_and_dag_order(entries, retained, &self.options, rollback_diags, true);
        } else {
            for entry in entries.iter_mut() {
                if !entry.duplicate_id
                    && let Some(diag) = rollback_diags.iter().find(|d| d.mod_id == entry.mod_id)
                {
                    entry.error = Some(diag.message.clone());
                }
            }
        }
    }

    /// Exports strict `rusty_warfare.d.luau` LSP definitions to `path`.
    pub fn export_luau_typedefs(&mut self, path: &Path) -> ModStatusBanner {
        match write_luau_typedefs(path) {
            Ok(()) => {
                let banner = ModStatusBanner {
                    ok: true,
                    message: format!("Exported Luau typedefs to {}", path.display()),
                };
                self.last_banner = Some(banner.clone());
                banner
            }
            Err(err) => {
                let banner = ModStatusBanner {
                    ok: false,
                    message: format!("Typedef export failed: {err}"),
                };
                self.last_banner = Some(banner.clone());
                banner
            }
        }
    }

    /// Returns the currently loaded [`LoadedModPack`], if disk mods are active.
    #[must_use]
    pub const fn mod_pack(&self) -> Option<&LoadedModPack> {
        match &self.hot_reload_manager {
            Some(manager) => Some(manager.mod_pack()),
            None => None,
        }
    }

    /// Creates a deterministic match-scoped [`ClientModSink`] executing all loaded mod Luau
    /// scripts (`core_abilities.luau`, `game_modes.luau`, and any community mods).
    #[must_use]
    pub fn build_match_mod_sink(&self, seed: u64) -> Option<ClientModSink> {
        let pack = self.mod_pack()?;
        ClientModSink::from_mod_pack(pack, seed).ok()
    }

    /// Creates a deterministic match-scoped [`ClientModSink`] initialized for `game_mode`.
    #[must_use]
    pub fn build_match_mod_sink_for_mode(
        &self,
        seed: u64,
        game_mode: &str,
    ) -> Option<ClientModSink> {
        let pack = self.mod_pack()?;
        ClientModSink::from_mod_pack_with_game_mode(pack, seed, game_mode).ok()
    }

    /// Returns per-mod Luau execution profiler statistics `(mod_id, stats)` for the `F3` overlay.
    #[must_use]
    pub fn profiler_stats(&self) -> Vec<(String, ModProfilerStats)> {
        self.hot_reload_manager
            .as_ref()
            .map(HotReloadManager::runtime)
            .map(|rt| {
                rt.profiler_stats()
                    .iter()
                    .map(|(k, v)| (k.clone(), *v))
                    .collect()
            })
            .unwrap_or_default()
    }
}

fn apply_pack_status_and_dag_order(
    entries: &mut [DiscoveredModEntry],
    pack: &LoadedModPack,
    options: &ModLoadOptions,
    extra_diags: &[ModDiagnostic],
    is_rollback: bool,
) {
    let dag_pos: BTreeMap<&str, usize> = pack
        .manifests
        .iter()
        .enumerate()
        .map(|(idx, m)| (m.id.as_str(), idx))
        .collect();
    for entry in entries.iter_mut() {
        entry.active = (entry.manifest_valid || is_rollback)
            && !entry.duplicate_id
            && dag_pos.contains_key(entry.mod_id.as_str());
        if !entry.duplicate_id {
            if let Some(diag) = extra_diags.iter().find(|d| d.mod_id == entry.mod_id) {
                entry.error = Some(diag.message.clone());
            } else if let Some(diag) = pack
                .mod_diagnostics
                .iter()
                .find(|d| d.mod_id == entry.mod_id)
            {
                entry.error = Some(diag.message.clone());
            }
        }
    }
    entries.sort_by(|a, b| {
        let key = |e: &DiscoveredModEntry| -> (usize, usize, String, String) {
            if e.active
                && let Some(&pos) = dag_pos.get(e.mod_id.as_str())
            {
                return (0, pos, e.mod_id.clone(), e.folder_name.clone());
            }
            if e.mod_id == "core" && !e.duplicate_id {
                return (1, 0, e.mod_id.clone(), e.folder_name.clone());
            }
            if let Some(pos) = options.load_order.iter().position(|x| x == &e.mod_id) {
                return (2, pos, e.mod_id.clone(), e.folder_name.clone());
            }
            (3, usize::MAX, e.mod_id.clone(), e.folder_name.clone())
        };
        key(a).cmp(&key(b))
    });
}

#[allow(clippy::too_many_lines)]
fn scan_discovered_mod_entries(
    mods_dir: &Path,
    options: &ModLoadOptions,
) -> Vec<DiscoveredModEntry> {
    let Ok(read_dir) = fs::read_dir(mods_dir) else {
        return Vec::new();
    };
    let mut subdirs: Vec<(String, PathBuf)> = read_dir
        .flatten()
        .map(|entry| {
            let path = entry.path();
            let folder_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_owned();
            (folder_name, path)
        })
        .collect();
    // Deterministic folder order with `"core"` first so the real `core/` folder always claims `"core"`.
    subdirs.sort_by(|(a, _), (b, _)| (a != "core").cmp(&(b != "core")).then_with(|| a.cmp(b)));

    let mut entries = Vec::new();
    let mut seen_mod_ids: BTreeSet<String> = BTreeSet::new();
    for (folder_name, path) in subdirs {
        let Ok(sym_meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if sym_meta.file_type().is_symlink() {
            let is_core = folder_name == "core";
            entries.push(DiscoveredModEntry {
                mod_id: folder_name.clone(),
                folder_name: folder_name.clone(),
                name: folder_name,
                version: String::from("0.0.0"),
                author: String::from("unknown"),
                description: String::new(),
                is_core,
                enabled: false,
                active: false,
                manifest_valid: false,
                duplicate_id: false,
                error: Some(String::from("Symlinked mod directory rejected by loader")),
            });
            continue;
        }
        if !sym_meta.is_dir() {
            continue;
        }
        let manifest_path = path.join("mod.toml");
        let Ok(manifest_sym) = fs::symlink_metadata(&manifest_path) else {
            continue;
        };
        if manifest_sym.file_type().is_symlink() {
            let is_core = folder_name == "core";
            entries.push(DiscoveredModEntry {
                mod_id: folder_name.clone(),
                folder_name: folder_name.clone(),
                name: folder_name,
                version: String::from("0.0.0"),
                author: String::from("unknown"),
                description: String::new(),
                is_core,
                enabled: false,
                active: false,
                manifest_valid: false,
                duplicate_id: false,
                error: Some(String::from("Symlinked mod.toml rejected by loader")),
            });
            continue;
        }
        if !manifest_sym.is_file() {
            continue;
        }
        let max_mod_manifest_bytes: u64 = 4 * 1024 * 1024;
        if manifest_sym.len() > max_mod_manifest_bytes {
            let is_core = folder_name == "core";
            entries.push(DiscoveredModEntry {
                mod_id: folder_name.clone(),
                folder_name: folder_name.clone(),
                name: folder_name,
                version: String::from("0.0.0"),
                author: String::from("unknown"),
                description: String::new(),
                is_core,
                enabled: false,
                active: false,
                manifest_valid: false,
                duplicate_id: false,
                error: Some(format!(
                    "mod.toml exceeds maximum size ({} bytes > {max_mod_manifest_bytes})",
                    manifest_sym.len()
                )),
            });
            continue;
        }
        match fs::read_to_string(&manifest_path)
            .map_err(|e| e.to_string())
            .and_then(|raw| toml::from_str::<ModManifest>(&raw).map_err(|e| e.to_string()))
        {
            Ok(manifest) => {
                let reserved_core_violation = manifest.id == "core" && folder_name != "core";
                let duplicate_id =
                    reserved_core_violation || !seen_mod_ids.insert(manifest.id.clone());
                let is_core = manifest.id == "core" && !duplicate_id;
                let enabled = !duplicate_id
                    && (is_core
                        || options
                            .enabled_mods
                            .as_ref()
                            .is_none_or(|set| set.contains(&manifest.id)));
                let error = if reserved_core_violation {
                    Some(format!(
                        "Mod id \"core\" is reserved for the core/ directory (found in {folder_name}/)"
                    ))
                } else if duplicate_id {
                    Some(format!(
                        "Duplicate mod id \"{}\" in folder {folder_name}/",
                        manifest.id
                    ))
                } else {
                    None
                };
                entries.push(DiscoveredModEntry {
                    mod_id: manifest.id,
                    folder_name,
                    name: manifest.name,
                    version: manifest.version,
                    author: manifest.author.unwrap_or_default(),
                    description: manifest.description.unwrap_or_default(),
                    is_core,
                    enabled,
                    active: false,
                    manifest_valid: !duplicate_id,
                    duplicate_id,
                    error,
                });
            }
            Err(err) => {
                let is_core = folder_name == "core";
                entries.push(DiscoveredModEntry {
                    mod_id: folder_name.clone(),
                    folder_name: folder_name.clone(),
                    name: folder_name,
                    version: String::from("0.0.0"),
                    author: String::from("unknown"),
                    description: String::new(),
                    is_core,
                    enabled: false,
                    active: false,
                    manifest_valid: false,
                    duplicate_id: false,
                    error: Some(format!("Invalid mod.toml: {err}")),
                });
            }
        }
    }
    let order_pos = |e: &DiscoveredModEntry| -> (usize, usize, String, String) {
        if e.mod_id == "core" && !e.duplicate_id {
            return (0, 0, e.mod_id.clone(), e.folder_name.clone());
        }
        if let Some(pos) = options.load_order.iter().position(|x| x == &e.mod_id) {
            (1, pos, e.mod_id.clone(), e.folder_name.clone())
        } else {
            (2, usize::MAX, e.mod_id.clone(), e.folder_name.clone())
        }
    };
    entries.sort_by_key(order_pos);
    entries
}

fn has_any_mod_manifest(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            continue;
        }
        let manifest = p.join("mod.toml");
        if let Ok(m_meta) = fs::symlink_metadata(&manifest)
            && !m_meta.file_type().is_symlink()
            && m_meta.is_file()
        {
            return true;
        }
    }
    false
}

/// Result of consulting deterministic Smart-Pathing for a human move order.
#[derive(Clone, Debug, PartialEq)]
pub struct SmartMoveRefinement {
    /// Deterministic `SimCommand::RefineRoute` applied seamlessly on the next tick.
    pub command: SimCommand,
    /// Optional companion formation adjustment command (`PlayerCommand::SetFormation`).
    pub formation_cmd: Option<SimCommand>,
    /// Glowing neon ghost flank route rendered on the battlefield.
    pub ghost_route: RenderGhostRoute,
    /// Concise tactical tooltip banner (e.g. `"FLANK: avoiding AA zone"`).
    pub tooltip: String,
    /// Confidence score `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Full `0 ms` result of consulting deterministic Smart-Pathing for a human move order, exposing
/// the optimistic [`Self::move_cmd`] (`RoutePolicy::SafeFlank` on threatened corridors,
/// `RoutePolicy::Direct` on safe corridors or `force_direct`) alongside any ready refinements.
#[derive(Clone, Debug, PartialEq)]
pub struct SmartMoveDispatch {
    /// Immediate deterministic [`SimCommand::MoveSquad`] carrying the optimistic route policy.
    pub move_cmd: SimCommand,
    /// Any immediately available refinements.
    pub refinements: Vec<SmartMoveRefinement>,
    /// `true` if a Smart-Pathing corridor refinement was dispatched.
    pub refinement_dispatched: bool,
}

/// Client-side adapter coordinating deterministic `rw-ai` [`SmartPathAdvisor`] and human
/// Smart-Pathing / off-screen self-preservation toggles.
#[derive(Debug)]
pub struct SmartPathBridge {
    /// Enable deterministic threat-aware Smart-Pathing for human move orders.
    pub enable_human_smart_pathing: bool,
    /// Enable opt-in off-screen self-preservation pullback micro for fragile idle units.
    pub enable_offscreen_self_preservation: bool,
    advisor: SmartPathAdvisor,
    /// True `(origin, destination, domain)` tracked per submitted `OrderId` for refinement handback.
    pending_order_meta: BTreeMap<OrderId, (Vec2Fx, Vec2Fx, MoveDomain)>,
    /// Last evaluated direct-route threat per `(OrderId, MoveDomain)` for true `threat_delta` calculation.
    last_route_threat: BTreeMap<(OrderId, MoveDomain), u32>,
    /// Total smart-pathing consultations executed.
    pub total_consultations: u64,
    /// Total flank refinements accepted.
    pub accepted_refinements: u64,
}

impl SmartPathBridge {
    /// Creates a new deterministic [`SmartPathBridge`].
    #[must_use]
    pub fn new(enable_human_smart_pathing: bool, enable_offscreen_self_preservation: bool) -> Self {
        Self {
            enable_human_smart_pathing,
            enable_offscreen_self_preservation,
            advisor: SmartPathAdvisor::new(enable_human_smart_pathing),
            pending_order_meta: BTreeMap::new(),
            last_route_threat: BTreeMap::new(),
            total_consultations: 0,
            accepted_refinements: 0,
        }
    }

    /// Returns the underlying Loop 4 [`SmartPathAdvisor`].
    #[must_use]
    pub const fn advisor(&self) -> &SmartPathAdvisor {
        &self.advisor
    }

    /// Returns the set of active human `force_direct` (`Alt+RightClick` / double-right-click)
    /// order IDs tracked by [`SmartPathAdvisor`] so [`rw_ai::MicroAssist`] never overrides
    /// explicit player direct-move orders.
    #[must_use]
    pub fn active_force_direct_orders(&self) -> BTreeSet<OrderId> {
        self.advisor.active_force_direct_orders()
    }

    /// Updates human smart-pathing and off-screen self-preservation settings.
    pub fn set_toggles(
        &mut self,
        enable_human_smart_pathing: bool,
        enable_offscreen_self_preservation: bool,
    ) {
        if self.enable_human_smart_pathing != enable_human_smart_pathing {
            self.enable_human_smart_pathing = enable_human_smart_pathing;
            self.advisor.set_enabled(enable_human_smart_pathing);
            self.last_route_threat.clear();
            if !enable_human_smart_pathing {
                self.pending_order_meta.clear();
            }
        }
        self.enable_offscreen_self_preservation = enable_offscreen_self_preservation;
    }

    /// Resets per-match advisor history, threat caches, and monotonic tick state (`AIZ033`).
    pub fn reset_for_new_match(&mut self) {
        self.advisor.reset();
        self.last_route_threat.clear();
        self.pending_order_meta.clear();
    }

    /// Retrieves and removes stored `(origin, destination, domain)` metadata for an order.
    #[must_use]
    pub fn take_order_meta(&mut self, order_id: OrderId) -> Option<(Vec2Fx, Vec2Fx, MoveDomain)> {
        self.pending_order_meta.remove(&order_id)
    }

    /// Polls any queued [`PathRefinement`] responses from [`SmartPathAdvisor`].
    #[must_use]
    pub fn poll_async_refinements(&self) -> Vec<PathRefinement> {
        self.advisor.poll_refinements()
    }

    /// Immediately fences [`SmartPathAdvisor`] for a human `Alt+RightClick` / double-right-click
    /// `force_direct = true` override, purging queued & ready refinements for `units` so stale
    /// flank responses can NEVER overwrite the direct order!
    pub fn record_direct_override(&mut self, order_id: OrderId, units: &[UnitId]) {
        if units.is_empty() {
            return;
        }
        self.pending_order_meta.remove(&order_id);
        self.last_route_threat
            .retain(|(oid, _), _| *oid != order_id);
        let squad_id = derive_squad_id(units);
        self.advisor
            .record_direct_override(squad_id, order_id, units);
    }

    /// Cancels any queued or in-flight [`SmartPathAdvisor`] jobs for `units` when a new
    /// authoritative order (`AttackTarget`, `Stop`, RMB line formation, etc.) supersedes them.
    pub fn cancel_orders_for_units(
        &mut self,
        order_id: OrderId,
        units: &[UnitId],
        force_direct: bool,
    ) {
        if units.is_empty() {
            return;
        }
        self.pending_order_meta.remove(&order_id);
        self.last_route_threat
            .retain(|(oid, _), _| *oid != order_id);
        let squad_id = derive_squad_id(units);
        self.advisor
            .cancel_orders_for_units(Some(squad_id), order_id, units, force_direct);
    }

    /// Prunes stale [`SmartPathAdvisor`] order/squad entries for dead units so long matches
    /// never accumulate unbounded unit/order metadata.
    pub fn prune_stale_state(&mut self, now: Tick, live_units: &BTreeSet<UnitId>) {
        self.advisor.prune_stale_state(now, live_units);
        if self.pending_order_meta.len() > 64 {
            let excess = self.pending_order_meta.len().saturating_sub(64);
            let old_keys: Vec<OrderId> = self
                .pending_order_meta
                .keys()
                .take(excess)
                .copied()
                .collect();
            for key in old_keys {
                self.pending_order_meta.remove(&key);
            }
        }
        if self.last_route_threat.len() > 64 {
            let excess = self.last_route_threat.len().saturating_sub(64);
            let old_keys: Vec<(OrderId, MoveDomain)> = self
                .last_route_threat
                .keys()
                .take(excess)
                .copied()
                .collect();
            for key in old_keys {
                self.last_route_threat.remove(&key);
            }
        }
    }

    fn record_last_route_threat(&mut self, order_id: OrderId, domain: MoveDomain, threat: u32) {
        let key = (order_id, domain);
        if self.last_route_threat.len() >= 64
            && !self.last_route_threat.contains_key(&key)
            && let Some(oldest) = self.last_route_threat.keys().next().copied()
        {
            self.last_route_threat.remove(&oldest);
        }
        self.last_route_threat.insert(key, threat);
    }

    /// Periodically inspects active local moving squads for newly revealed Fog-of-War corridor
    /// ambushes and dispatches [`SmartPathAdvisor::check_transit_ambush_ext_with_speed`]
    /// with cliff-climbing capability and exact bottleneck squad speed.
    #[allow(clippy::too_many_lines)]
    pub fn check_transit_ambushes(
        &mut self,
        world: &mut SimWorld,
        team: TeamId,
        player: PlayerId,
    ) -> usize {
        if !self.enable_human_smart_pathing {
            return 0;
        }
        let mut squads: BTreeMap<(OrderId, i32, i32, MoveDomain), Vec<UnitId>> = BTreeMap::new();
        for u in world.units().dense_slice() {
            // SA006/AIZ019: Respect `shared_control` AND per-owner `SetShareOptOut` before
            // computing transit centroids or ambush refinements.
            if !world.player_can_control_unit(player, team, u) || u.is_structure || u.is_embarked()
            {
                continue;
            }
            if let UnitOrder::Move {
                order_id: Some(oid),
                waypoints,
                waypoint_idx,
                policy,
                ..
            } = &u.order
                && !policy.is_forced_direct()
                && *policy != rw_types::RoutePolicy::HoldSafe
                && *waypoint_idx < waypoints.len()
                && let Some(&dest) = waypoints.last()
            {
                squads
                    .entry((*oid, dest.x.to_raw(), dest.y.to_raw(), u.move_domain))
                    .or_default()
                    .push(u.id);
            }
        }
        // Prune completed or superseded orders so `last_route_threat` never leaks memory.
        self.last_route_threat.retain(|(oid, dom), _| {
            squads
                .keys()
                .any(|(k_oid, _, _, k_dom)| k_oid == oid && k_dom == dom)
        });
        if squads.is_empty() {
            return 0;
        }

        // P2CU-023: Read squad positions & mobility directly from `SimWorld` in O(|squad|)
        // without deep-cloning `WorldRenderSnapshot` + `BakedRegistry` at 60 Hz!
        let team_fog = world.fog().team_fog_snapshot(team);
        let map_w = world.map().width;
        let map_h = world.map().height;
        let tile_size = world.map().tile_size;
        let cur_tick = world.tick();

        let mut dispatched = 0_usize;
        for ((order_id, dest_x, dest_y, domain), units) in squads {
            let destination = Vec2Fx::new(
                rw_types::Fixed::from_raw(dest_x),
                rw_types::Fixed::from_raw(dest_y),
            );
            let mut sum_x = 0.0_f32;
            let mut sum_y = 0.0_f32;
            let mut live_count = 0_usize;
            for &uid in &units {
                if let Some(u) = world.unit(uid)
                    && !u.is_structure
                    && !u.is_embarked()
                {
                    sum_x += u.pos.x.to_f32();
                    sum_y += u.pos.y.to_f32();
                    live_count += 1;
                }
            }
            if live_count == 0 {
                self.last_route_threat.remove(&(order_id, domain));
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let inv = 1.0 / (live_count as f32);
            let current_pos = crate::input::vec2_from_f32([sum_x * inv, sum_y * inv]);
            let cur_tile = world.map().world_to_tile(current_pos);
            let goal_tile = world.map().world_to_tile(destination);
            if cur_tile == goal_tile {
                self.last_route_threat.remove(&(order_id, domain));
                continue;
            }

            let (over_cliff, speed_opt) = compute_squad_mobility(world, team, &units);

            let direct = world
                .pathing_mut()
                .score_candidate_routes_ext(domain, team, cur_tile, goal_tile, over_cliff)[0];
            // SA033/AIZ017: Query the unit's domain-specific threat channel so ground units never
            // flank around air-only AA towers.
            let current_threat = if domain == MoveDomain::Air {
                direct.aa_exposure
            } else {
                direct.max_threat
            };
            let prev_threat = self
                .last_route_threat
                .get(&(order_id, domain))
                .copied()
                .unwrap_or(0);
            if current_threat < prev_threat {
                self.record_last_route_threat(order_id, domain, current_threat);
            }
            let threat_delta = current_threat.saturating_sub(prev_threat);
            if threat_delta < DEFAULT_AMBUSH_THREAT_DELTA {
                continue;
            }

            let squad_id = derive_squad_id(&units);
            let (composition, tactical_context) = compute_fog_fair_squad_context(
                world,
                team,
                domain,
                current_pos,
                cur_tile,
                goal_tile,
                &units,
            );
            let check = TransitAmbushCheck {
                tick: cur_tick,
                team,
                player,
                squad_id,
                order_id,
                units,
                current_pos,
                destination,
                tile_size,
                composition,
                threat_delta,
            };
            if self.advisor.check_transit_ambush_ext_with_speed(
                check,
                world.pathing_mut(),
                team_fog.as_ref(),
                map_w,
                map_h,
                tactical_context,
                over_cliff,
                speed_opt,
            ) {
                self.record_last_route_threat(order_id, domain, current_threat);
                self.total_consultations = self.total_consultations.saturating_add(1);
                if self.pending_order_meta.len() >= 64
                    && let Some(oldest) = self.pending_order_meta.keys().next().copied()
                {
                    self.pending_order_meta.remove(&oldest);
                }
                self.pending_order_meta
                    .insert(order_id, (current_pos, destination, domain));
                dispatched = dispatched.saturating_add(1);
            }
        }
        dispatched
    }

    /// Evaluates deterministic Human Smart-Pathing after a `0 ms` optimistic `MoveSquad` dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn advise_smart_move(
        &mut self,
        world: &mut SimWorld,
        team: TeamId,
        player: PlayerId,
        order_id: OrderId,
        units: &[UnitId],
        domain: MoveDomain,
        origin: Vec2Fx,
        destination: Vec2Fx,
        force_direct: bool,
    ) -> Vec<SmartMoveRefinement> {
        self.advise_smart_move_ext(
            world,
            team,
            player,
            order_id,
            units,
            domain,
            origin,
            destination,
            force_direct,
            false,
            false,
        )
    }

    /// Extended [`Self::advise_smart_move`] additionally forwarding `queued` (`Shift`-queued)
    /// and `double_click` urgency flags into [`SmartPathAdvisor::submit_move_order_ext_with_speed`].
    #[allow(clippy::too_many_arguments)]
    pub fn advise_smart_move_ext(
        &mut self,
        world: &mut SimWorld,
        team: TeamId,
        player: PlayerId,
        order_id: OrderId,
        units: &[UnitId],
        domain: MoveDomain,
        origin: Vec2Fx,
        destination: Vec2Fx,
        force_direct: bool,
        queued: bool,
        double_click: bool,
    ) -> Vec<SmartMoveRefinement> {
        self.dispatch_smart_move_ext(
            world,
            team,
            player,
            order_id,
            units,
            domain,
            origin,
            destination,
            force_direct,
            queued,
            double_click,
        )
        .refinements
    }

    /// Evaluates deterministic Human Smart-Pathing and returns the full `0 ms` [`SmartMoveDispatch`]
    /// including the optimistic [`SmartMoveDispatch::move_cmd`] (`RoutePolicy::SafeFlank` on
    /// threatened corridors, `RoutePolicy::Direct` on safe corridors or `force_direct`) and any
    /// immediately ready [`SmartMoveRefinement`] handbacks.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn dispatch_smart_move_ext(
        &mut self,
        world: &mut SimWorld,
        team: TeamId,
        player: PlayerId,
        order_id: OrderId,
        units: &[UnitId],
        domain: MoveDomain,
        origin: Vec2Fx,
        destination: Vec2Fx,
        force_direct: bool,
        queued: bool,
        double_click: bool,
    ) -> SmartMoveDispatch {
        let make_move_cmd =
            |policy: RoutePolicy, squad_id: Option<SquadId>| SimCommand::MoveSquad {
                team,
                order_id,
                squad_id,
                units: units.to_vec(),
                destination,
                policy,
                formation: Formation::Default,
                queued,
            };
        if units.is_empty() {
            return SmartMoveDispatch {
                move_cmd: make_move_cmd(RoutePolicy::Direct, None),
                refinements: Vec::new(),
                refinement_dispatched: false,
            };
        }
        if force_direct {
            self.record_direct_override(order_id, units);
            return SmartMoveDispatch {
                move_cmd: make_move_cmd(RoutePolicy::ForcedDirect, Some(derive_squad_id(units))),
                refinements: Vec::new(),
                refinement_dispatched: false,
            };
        }
        if !self.enable_human_smart_pathing {
            return SmartMoveDispatch {
                move_cmd: make_move_cmd(RoutePolicy::Direct, None),
                refinements: Vec::new(),
                refinement_dispatched: false,
            };
        }

        let start_tile = world.map().world_to_tile(origin);
        let goal_tile = world.map().world_to_tile(destination);
        let (over_cliff, squad_speed) = compute_squad_mobility(world, team, units);
        let squad_id = derive_squad_id(units);
        let (composition, tactical_context) = compute_fog_fair_squad_context(
            world, team, domain, origin, start_tile, goal_tile, units,
        );
        let team_fog = world.fog().team_fog_snapshot(team);
        let map_w = world.map().width;
        let map_h = world.map().height;
        let req = MoveOrderRequest {
            tick: world.tick(),
            team,
            player,
            squad_id,
            order_id,
            units: units.to_vec(),
            origin,
            destination,
            tile_size: world.map().tile_size,
            composition,
            double_click,
            force_direct: false,
            queued,
        };
        let dispatch = self.advisor.submit_move_order_ext_with_speed(
            req,
            world.pathing_mut(),
            team_fog.as_ref(),
            map_w,
            map_h,
            tactical_context,
            over_cliff,
            squad_speed,
        );
        let refinement_dispatched = dispatch.refinement_dispatched && !queued;
        if refinement_dispatched {
            self.total_consultations = self.total_consultations.saturating_add(1);
            if self.pending_order_meta.len() >= 64
                && let Some(oldest) = self.pending_order_meta.keys().next().copied()
            {
                self.pending_order_meta.remove(&oldest);
            }
            self.pending_order_meta
                .insert(order_id, (origin, destination, domain));
            self.record_last_route_threat(order_id, domain, dispatch.initial_threat);
        } else {
            self.record_last_route_threat(order_id, domain, 0);
        }

        let ready = self.advisor.poll_refinements();
        let mut refinements = Vec::with_capacity(ready.len());
        for refined in ready {
            let (orig, dest, dom) =
                self.take_order_meta(refined.order_id)
                    .unwrap_or((origin, destination, domain));
            refinements.push(self.convert_async_refinement(refined, orig, dest, dom));
        }
        SmartMoveDispatch {
            move_cmd: dispatch.move_cmd,
            refinements,
            refinement_dispatched,
        }
    }

    /// Converts an arriving [`PathRefinement`] into a [`SmartMoveRefinement`],
    /// prepending `origin` when `refined.ghost_waypoints` does not already begin near the squad
    /// and rendering threat rings at the real `DangerMap` peak (`threat_peak_pos` /
    /// `threat_peak_radius_tiles`) when detected (falling back to chord midpoint only if `None`).
    pub fn convert_async_refinement(
        &mut self,
        refined: PathRefinement,
        origin: Vec2Fx,
        destination: Vec2Fx,
        domain: MoveDomain,
    ) -> SmartMoveRefinement {
        let origin_pt = [origin.x.to_f32(), origin.y.to_f32()];
        let ghost_points: Vec<[f32; 2]> = if refined.ghost_waypoints.is_empty() {
            vec![origin_pt, [destination.x.to_f32(), destination.y.to_f32()]]
        } else {
            let mut pts = Vec::with_capacity(refined.ghost_waypoints.len() + 1);
            let first = refined.ghost_waypoints[0];
            let dx = first.x.to_f32() - origin_pt[0];
            let dy = first.y.to_f32() - origin_pt[1];
            if dx * dx + dy * dy > 0.25 {
                pts.push(origin_pt);
            }
            pts.extend(
                refined
                    .ghost_waypoints
                    .iter()
                    .map(|p| [p.x.to_f32(), p.y.to_f32()]),
            );
            pts
        };
        let (ring_center, ring_radius) = resolve_threat_ring_geometry(
            refined.threat_peak_pos,
            refined.threat_peak_radius_tiles,
            origin,
            destination,
        );
        self.accepted_refinements = self.accepted_refinements.saturating_add(1);
        SmartMoveRefinement {
            command: refined.cmd,
            formation_cmd: refined.formation_cmd,
            ghost_route: RenderGhostRoute {
                waypoints: ghost_points,
                is_flank: refined.route_policy == RoutePolicy::SafeFlank,
                confidence: refined.confidence,
                color: CYBERPUNK_HUD.accent_cyan,
                threat_rings: vec![RenderThreatZone {
                    center: ring_center,
                    radius: ring_radius,
                    severity: 0.85,
                    is_anti_air: domain == MoveDomain::Air,
                    color: CYBERPUNK_HUD.accent_magenta,
                }],
            },
            tooltip: refined.ghost_reason,
            confidence: refined.confidence,
        }
    }
}

fn resolve_threat_ring_geometry(
    threat_peak_pos: Option<Vec2Fx>,
    threat_peak_radius_tiles: f32,
    origin: Vec2Fx,
    destination: Vec2Fx,
) -> ([f32; 2], f32) {
    if let Some(peak) = threat_peak_pos {
        let radius = if threat_peak_radius_tiles.is_finite() && threat_peak_radius_tiles > 0.5 {
            threat_peak_radius_tiles.clamp(1.5, 24.0)
        } else {
            4.5
        };
        ([peak.x.to_f32(), peak.y.to_f32()], radius)
    } else {
        (
            [
                f32::midpoint(origin.x.to_f32(), destination.x.to_f32()),
                f32::midpoint(origin.y.to_f32(), destination.y.to_f32()),
            ],
            4.5,
        )
    }
}

fn compute_squad_mobility(world: &SimWorld, team: TeamId, units: &[UnitId]) -> (bool, Option<f32>) {
    let mut found = 0_usize;
    let mut all_over_cliff = true;
    let mut slowest: Option<f32> = None;
    for &uid in units {
        let Some(u) = world.unit(uid) else {
            continue;
        };
        if u.team != team || u.is_structure || u.is_embarked() {
            continue;
        }
        found += 1;
        let profile = world.unit_profile(u.unit_type);
        if !profile.over_cliff {
            all_over_cliff = false;
        }
        let speed = profile.effective_move_speed.to_f32();
        if speed.is_finite() && speed > 0.0 {
            slowest = Some(slowest.map_or(speed, |cur| cur.min(speed)));
        }
    }
    (found > 0 && all_over_cliff, slowest)
}

/// Samples cumulative recent friendly casualty `death_heat` from [`rw_sim::PathingEngine`] along the
/// direct 3-tile-wide corridor between `start` and `goal` (100% fog-fair, team-scoped).
#[must_use]
pub fn sample_corridor_death_heat(
    world: &SimWorld,
    team: TeamId,
    start: TilePos,
    goal: TilePos,
) -> u32 {
    let pathing = world.pathing();
    let mut total = 0_u32;
    let mut seen = BTreeSet::new();
    let dx = goal.x.saturating_sub(start.x);
    let dy = goal.y.saturating_sub(start.y);
    let steps = dx.unsigned_abs().max(dy.unsigned_abs()).clamp(1, 256);
    for i in 0..=steps {
        let tx = start.x.saturating_add(
            i32::try_from((i64::from(dx) * i64::from(i)) / i64::from(steps)).unwrap_or(0),
        );
        let ty = start.y.saturating_add(
            i32::try_from((i64::from(dy) * i64::from(i)) / i64::from(steps)).unwrap_or(0),
        );
        for oy in -1..=1 {
            for ox in -1..=1 {
                let tile = TilePos::new(tx.saturating_add(ox), ty.saturating_add(oy));
                if seen.insert(tile) {
                    total = total.saturating_add(u32::from(pathing.death_heat_at(team, tile)));
                }
            }
        }
    }
    total
}

fn compute_fog_fair_squad_context(
    world: &SimWorld,
    team: TeamId,
    domain: MoveDomain,
    origin: Vec2Fx,
    start_tile: TilePos,
    goal_tile: TilePos,
    units: &[UnitId],
) -> (SquadComposition, SquadTacticalContext) {
    let cur_tick = world.tick().0;
    let reg = world.registry();
    let selected_set: BTreeSet<UnitId> = units.iter().copied().collect();

    let mut count = 0_u32;
    let mut hp_pct_sum = 0_u32;
    let mut damaged_count = 0_u32;
    let mut total_cost = 0_i32;
    let mut has_anti_air = false;
    let mut has_anti_ground = false;
    let mut under_fire = false;

    for &uid in units {
        let Some(u) = world.unit(uid) else {
            continue;
        };
        if u.team != team || u.is_structure || u.is_embarked() {
            continue;
        }
        count = count.saturating_add(1);
        let max_hp = u.max_hp.max(1);
        let hp_pct = u32::try_from((i64::from(u.hp.max(0)) * 100) / i64::from(max_hp))
            .unwrap_or(100)
            .min(100);
        hp_pct_sum = hp_pct_sum.saturating_add(hp_pct);
        if hp_pct < 70 {
            damaged_count = damaged_count.saturating_add(1);
        }
        if u.last_damaged_tick
            .is_some_and(|hit| cur_tick.saturating_sub(hit) <= 180)
        {
            under_fire = true;
        }
        if let Some(proto) = reg.unit(u.unit_type) {
            total_cost = total_cost.saturating_add(proto.cost_credits.max(0));
            for &wid in &proto.weapons {
                if let Some(w) = reg.weapon(wid) {
                    if w.can_target_domains.contains(&MoveDomain::Air) {
                        has_anti_air = true;
                    }
                    if w.can_target_domains.iter().any(|d| *d != MoveDomain::Air) {
                        has_anti_ground = true;
                    }
                }
            }
        }
    }

    let ox = origin.x.to_f32();
    let oy = origin.y.to_f32();
    let mut nearby_friendly_escorts = 0_u16;
    for u in world.units().dense_slice() {
        if u.team != team || u.is_structure || u.is_embarked() || selected_set.contains(&u.id) {
            continue;
        }
        let dx = u.pos.x.to_f32() - ox;
        let dy = u.pos.y.to_f32() - oy;
        if dx * dx + dy * dy <= 144.0
            && reg.unit(u.unit_type).is_some_and(|p| !p.weapons.is_empty())
        {
            nearby_friendly_escorts = nearby_friendly_escorts.saturating_add(1);
        }
    }

    let avg_health_pct = hp_pct_sum
        .checked_div(count)
        .and_then(|v| u8::try_from(v.min(100)).ok())
        .unwrap_or(100);
    let damaged_ratio_pct = damaged_count
        .saturating_mul(100)
        .checked_div(count)
        .and_then(|v| u8::try_from(v.min(100)).ok())
        .unwrap_or(0);
    let composition = SquadComposition {
        domain,
        unit_count: u16::try_from(count.max(1)).unwrap_or(u16::MAX),
        avg_health_pct,
        total_cost_value: total_cost.max(100),
        is_fragile: domain == MoveDomain::Air || avg_health_pct < 60,
        has_anti_air,
    };
    let recent_death_heat = sample_corridor_death_heat(world, team, start_tile, goal_tile);
    let tactical = SquadTacticalContext {
        damaged_ratio_pct,
        has_anti_ground,
        under_fire,
        nearby_friendly_escorts,
        recent_death_heat,
    };
    (composition, tactical)
}

fn derive_squad_id(units: &[UnitId]) -> SquadId {
    let mut ids: Vec<u32> = units.iter().map(|u| u.index).collect();
    ids.sort_unstable();
    let mut hash: u32 = 2_166_136_261;
    for id in ids {
        for b in id.to_le_bytes() {
            hash ^= u32::from(b);
            hash = hash.wrapping_mul(16_777_619);
        }
    }
    SquadId(hash.max(1))
}

const fn lobby_ai_diff_to_code(diff: AiDifficulty) -> u8 {
    match diff {
        AiDifficulty::VeryEasy => 0,
        AiDifficulty::Easy => 1,
        AiDifficulty::Medium => 2,
        AiDifficulty::Hard => 3,
        AiDifficulty::VeryHard => 4,
        AiDifficulty::Impossible => 5,
    }
}

const fn lobby_ai_diff_from_code(code: u8) -> Option<AiDifficulty> {
    match code {
        0 => Some(AiDifficulty::VeryEasy),
        1 => Some(AiDifficulty::Easy),
        2 => Some(AiDifficulty::Medium),
        3 => Some(AiDifficulty::Hard),
        4 => Some(AiDifficulty::VeryHard),
        5 => Some(AiDifficulty::Impossible),
        _ => None,
    }
}

/// Maximum permitted byte length for [`NetMessage::LobbyChat`] `sender_name`.
pub const MAX_LOBBY_CHAT_SENDER_BYTES: usize = 64;

/// Maximum permitted byte length for [`NetMessage::LobbyChat`] `text`.
pub const MAX_LOBBY_CHAT_TEXT_BYTES: usize = 512;

/// Maximum concurrent Host QUIC handshake tasks (defeats head-of-line Slowloris `DoS`).
const MAX_CONCURRENT_QUIC_HANDSHAKES: usize = 16;

/// Per-handshake timeout on the Host QUIC accept pool (`8 s`).
const HOST_QUIC_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(8);

/// Maximum candidate UDP endpoints accepted per Host Kind `30721` NAT offer.
const MAX_NAT_RESPONDER_ENDPOINTS: usize = 8;

/// Maximum tracked `(PeerId, nonce)` replay entries in the Host Kind `30721` NAT responder.
const MAX_NAT_SEEN_NONCES: usize = 4_096;

/// Minimum interval between Host Kind `30721` NAT responses to the same remote `PeerId`.
const NAT_PER_PEER_COOLDOWN: Duration = Duration::from_secs(2);

/// Maximum global Host Kind `30721` NAT responses allowed in a 10-second sliding window.
const NAT_GLOBAL_WINDOW_MAX: usize = 24;

/// Minimum interval between accepted mid-match `AuthenticatedReconnectRequest` resyncs per player.
const RECONNECT_RESYNC_COOLDOWN: Duration = Duration::from_secs(3);

/// Temporary ban duration applied when Host kicks a player from a battleroom or match
/// (60-second temporary kick-ban duration).
pub const KICK_BAN_DURATION: Duration = Duration::from_secs(60);

/// Sliding-window anti-spam limit for remote peer chat messages on the Host
/// (chat anti-spam guard: max 5 messages per 4 seconds).
pub const CHAT_RATE_LIMIT_MAX_MSGS: usize = 5;

/// Sliding-window duration for Host per-peer chat anti-spam enforcement.
pub const CHAT_RATE_LIMIT_WINDOW: Duration = Duration::from_secs(4);

/// Periodic Nostr kind `30720` lobby republish cadence (`180 s`, safely under `240 s` expiry).
const NOSTR_LOBBY_REFRESH_INTERVAL: Duration = Duration::from_secs(180);

/// Maximum age (seconds) for discovered Nostr kind `30720` lobbies before treating them as stale.
pub const NOSTR_LOBBY_STALE_TTL_SECS: u64 = 240;

/// Filters stale/closed Nostr lobby events and deduplicates NIP-33 `(host_peer, room_code)` entries
/// keeping the newest `created_at` event (deterministic tie-break on smallest event `id`).
#[must_use]
pub fn deduplicate_and_filter_nostr_lobbies(
    events: &[rw_net::NostrEvent],
    min_created_at: u64,
) -> Vec<LobbyAnnouncement> {
    let mut by_lobby: BTreeMap<(PeerId, String), (u64, String, LobbyAnnouncement)> =
        BTreeMap::new();
    for ev in events {
        if ev.created_at < min_created_at {
            continue;
        }
        let Ok(ann) = parse_lobby_announcement(ev) else {
            continue;
        };
        let key = (ann.host_peer, ann.room_code.clone());
        let replace = by_lobby.get(&key).is_none_or(|(prev_ts, prev_id, _)| {
            ev.created_at > *prev_ts
                || (ev.created_at == *prev_ts && ev.id.as_str() < prev_id.as_str())
        });
        if replace {
            by_lobby.insert(key, (ev.created_at, ev.id.clone(), ann));
        }
    }
    by_lobby
        .into_values()
        .map(|(_, _, ann)| ann)
        .filter(|ann| {
            ann.player_count > 0
                && (2..=10).contains(&ann.max_players)
                && ann.player_count <= ann.max_players
        })
        .collect()
}

/// Sentinel [`TeamId`] tagging Spectator-only `[TEAM]` chat messages so they NEVER leak into any
/// combatant team's (`0..=9`) private chat channel over the wire.
pub const SPECTATOR_CHAT_TEAM: TeamId = TeamId(u8::MAX);

/// Recommended direct P2P QUIC dial timeout (`6 s`) for parallel staggered candidate dialing.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = RECOMMENDED_CONNECT_TIMEOUT;

static ROOM_CODE_SEQ: AtomicU64 = AtomicU64::new(1);
static NAT_NONCE_SEQ: AtomicU64 = AtomicU64::new(1);

struct AtomicBoolResetGuard(Arc<AtomicBool>);

impl Drop for AtomicBoolResetGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn next_nat_nonce(peer: PeerId) -> u64 {
    let seq = NAT_NONCE_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rw-nat-nonce-v1");
    hasher.update(&peer.0);
    hasher.update(&nanos.to_le_bytes());
    hasher.update(&seq.to_le_bytes());
    let digest = hasher.finalize();
    let b = digest.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]).max(1)
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

/// Ensures a joining multiplayer callsign is non-empty, bounded to `MAX_CHAT_SENDER_BYTES`,
/// and unique (case-insensitive) against all other players currently in the room roster.
pub(crate) fn disambiguate_roster_name(existing_names: &[String], desired: &str) -> String {
    let trimmed = desired.trim();
    let base = if trimmed.is_empty() {
        String::from("Commander")
    } else {
        truncate_utf8_bytes(trimmed, MAX_CHAT_SENDER_BYTES)
    };
    let is_taken = |cand: &str| {
        existing_names
            .iter()
            .any(|name| name.trim().eq_ignore_ascii_case(cand))
    };
    if !is_taken(&base) {
        return base;
    }
    for n in 2_u32..=99 {
        let suffix = format!(" ({n})");
        let max_base = MAX_CHAT_SENDER_BYTES.saturating_sub(suffix.len());
        let prefix = truncate_utf8_bytes(&base, max_base);
        let candidate = format!("{prefix}{suffix}");
        if !is_taken(&candidate) {
            return candidate;
        }
    }
    base
}

fn is_valid_nat_punch_target_with_policy(addr: SocketAddr, allow_loopback: bool) -> bool {
    if addr.port() == 0 {
        return false;
    }
    match addr.ip() {
        IpAddr::V4(v4) => {
            !v4.is_unspecified()
                && (allow_loopback || !v4.is_loopback())
                && !v4.is_multicast()
                && !v4.is_broadcast()
                && !v4.is_link_local()
        }
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return !mapped.is_unspecified()
                    && (allow_loopback || !mapped.is_loopback())
                    && !mapped.is_multicast()
                    && !mapped.is_broadcast()
                    && !mapped.is_link_local();
            }
            !v6.is_unspecified()
                && (allow_loopback || !v6.is_loopback())
                && !v6.is_multicast()
                && !v6.is_unicast_link_local()
        }
    }
}

fn filter_nat_punch_targets_with_policy(
    endpoints: &[String],
    allow_loopback: bool,
) -> Vec<SocketAddr> {
    let mut out = Vec::with_capacity(MAX_NAT_RESPONDER_ENDPOINTS);
    for raw in endpoints {
        if out.len() >= MAX_NAT_RESPONDER_ENDPOINTS {
            break;
        }
        if let Ok(addr) = raw.parse::<SocketAddr>()
            && is_valid_nat_punch_target_with_policy(addr, allow_loopback)
            && !out.contains(&addr)
        {
            out.push(addr);
        }
    }
    out
}

fn filter_nat_punch_targets(endpoints: &[String]) -> Vec<SocketAddr> {
    filter_nat_punch_targets_with_policy(endpoints, false)
}

fn is_accepted_host_nat_offer_kind(kind: NatSignalKind) -> bool {
    matches!(
        kind,
        NatSignalKind::PunchOffer | NatSignalKind::ReflexiveCandidate
    )
}

#[derive(Debug)]
struct BoundedNatNonceCache {
    seen: BTreeSet<(PeerId, u64)>,
    order: VecDeque<(PeerId, u64)>,
    cap: usize,
}

impl BoundedNatNonceCache {
    fn new(cap: usize) -> Self {
        Self {
            seen: BTreeSet::new(),
            order: VecDeque::with_capacity(cap.min(256)),
            cap: cap.max(1),
        }
    }

    fn insert_if_new(&mut self, key: (PeerId, u64)) -> bool {
        if !self.seen.insert(key) {
            return false;
        }
        if self.order.len() >= self.cap
            && let Some(evicted) = self.order.pop_front()
        {
            self.seen.remove(&evicted);
        }
        self.order.push_back(key);
        true
    }
}

#[derive(Debug, Default)]
struct NatResponderRateLimiter {
    per_peer: BTreeMap<PeerId, Instant>,
    global_window: VecDeque<Instant>,
}

impl NatResponderRateLimiter {
    fn allow(&mut self, peer: PeerId, now: Instant) -> bool {
        const WINDOW: Duration = Duration::from_secs(10);
        while let Some(&front) = self.global_window.front() {
            if now.saturating_duration_since(front) >= WINDOW {
                self.global_window.pop_front();
            } else {
                break;
            }
        }
        if self.global_window.len() >= NAT_GLOBAL_WINDOW_MAX {
            return false;
        }
        if let Some(&prev) = self.per_peer.get(&peer)
            && now.saturating_duration_since(prev) < NAT_PER_PEER_COOLDOWN
        {
            return false;
        }
        if self.per_peer.len() >= 1_024 {
            self.per_peer
                .retain(|_, &mut ts| now.saturating_duration_since(ts) < WINDOW);
            if self.per_peer.len() >= 1_024
                && let Some(oldest_peer) = self
                    .per_peer
                    .iter()
                    .min_by_key(|(_, ts)| *ts)
                    .map(|(&p, _)| p)
            {
                self.per_peer.remove(&oldest_peer);
            }
        }
        self.per_peer.insert(peer, now);
        self.global_window.push_back(now);
        true
    }
}

fn sanitize_dial_ticket_relays(
    ticket_relays: &[String],
    local_configured_relays: &[String],
) -> Vec<String> {
    if local_configured_relays.is_empty() {
        return Vec::new();
    }
    let mut safe = sanitize_ticket_relays(ticket_relays);
    let trusted_local: BTreeSet<&str> =
        local_configured_relays.iter().map(String::as_str).collect();
    for raw in ticket_relays {
        let trimmed = raw.trim();
        if trusted_local.contains(trimmed)
            && !safe.iter().any(|existing| existing == trimmed)
            && safe.len() < MAX_TICKET_NOSTR_RELAYS
        {
            safe.push(trimmed.to_owned());
        }
    }
    safe
}

fn prepend_nat_candidates(direct_addrs: &mut Vec<String>, endpoints: &[String]) -> Vec<SocketAddr> {
    let mut extra_targets = Vec::new();
    for addr in endpoints.iter().rev() {
        if !direct_addrs.contains(addr) {
            if let Ok(parsed) = addr.parse::<SocketAddr>() {
                extra_targets.push(parsed);
            }
            direct_addrs.insert(0, addr.clone());
        }
    }
    extra_targets.reverse();
    extra_targets
}

fn format_lobby_room_name(callsign: &str, map_name: &str) -> String {
    format!("{callsign} // {map_name}")
}

/// Discovered lobby listing displayed in LAN or Nostr tabs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveredLobby {
    /// Human-readable room code (e.g. `NEON-7X4K`).
    pub room_code: String,
    /// Host callsign.
    pub host_name: String,
    /// Target map identifier.
    pub map_id: String,
    /// Map biome.
    pub biome: BiomeKind,
    /// Current connected players.
    pub player_count: u8,
    /// Max player capacity.
    pub max_players: u8,
    /// Transport mode (`LanDiscovery` or `NostrP2p`).
    pub mode: P2pMode,
    /// Required BLAKE3 mod registry hash.
    pub mod_registry_hash: [u8; 32],
    /// Required map BLAKE3 hash.
    pub map_hash: [u8; 32],
    /// Direct `rw1:` ticket string for one-click join.
    pub ticket_rw1: String,
    /// Whether this peer's local mod bundle hash matches the lobby's hash.
    pub mod_hash_matches: bool,
    /// Advertised 3-way [`FogMode`] (`None`, `Regular`, `Los`) from the host beacon.
    pub fog_mode: FogMode,
}

/// Incoming mid-match [`NetMessage::StateResyncEpoch`] payload queued for
/// [`crate::screens::ClientApp`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IncomingStateResync {
    /// Monotonic resync epoch fencing pre-resync in-flight turns from surviving peers.
    pub resync_epoch: u32,
    /// Deterministic simulation tick captured in `save_bytes`.
    pub target_tick: Tick,
    /// Serialized [`rw_net::MatchSave`] (`RWS1` magic + `postcard` payload).
    pub save_bytes: Vec<u8>,
    /// Active lockstep player slots (`2..=10`).
    pub players: Vec<PlayerId>,
    /// Lockstep input delay to align on resume.
    pub input_delay_ticks: u32,
}

type ConnectOutcome = Result<(RoomTicket, Option<String>, bool), String>;

/// Queued QUIC dial awaiting asynchronous STUN/UDP endpoint bind completion.
struct PendingDialRequest {
    session_gen: u64,
    ticket: RoomTicket,
    local_map_hash: [u8; 32],
    local_mod_hash: [u8; 32],
    map_id_hint: Option<String>,
    timeout: Duration,
    is_reconnect: bool,
}

type BoundEndpointOutcome = Result<(Arc<QuicP2pEndpoint>, Option<Arc<StdUdpSocket>>), String>;

/// Internal mailbox shared between the background Tokio P2P tasks and the 144 Hz UI thread.
#[derive(Default)]
struct NetEventInbox {
    /// `Some(vec)` replaces `lan_lobbies` cleanly (even when empty, clearing stale rooms!).
    lan_discovered: Option<Vec<LobbyAnnouncement>>,
    /// `Some(vec)` replaces `nostr_lobbies` cleanly (even when empty, clearing stale rooms!).
    nostr_discovered: Option<Vec<LobbyAnnouncement>>,
    /// Honest LAN UDP bind/discovery error (`Some(Some(err))` sets error, `Some(None)` clears it).
    #[allow(clippy::option_option)]
    lan_error: Option<Option<String>>,
    /// Honest Nostr relay connectivity/error summary (`Some(Some(err))` sets error, `Some(None)` clears it).
    #[allow(clippy::option_option)]
    nostr_error: Option<Option<String>>,
    relay_status: Option<String>,
    status_updates: Vec<String>,
    connect_finished: Option<(u64, ConnectOutcome)>,
    endpoint_bound: Option<BoundEndpointOutcome>,
}

impl std::fmt::Debug for NetEventInbox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetEventInbox")
            .field(
                "lan_discovered",
                &self.lan_discovered.as_ref().map(Vec::len),
            )
            .field(
                "nostr_discovered",
                &self.nostr_discovered.as_ref().map(Vec::len),
            )
            .field("lan_error", &self.lan_error)
            .field("nostr_error", &self.nostr_error)
            .field("relay_status", &self.relay_status)
            .field("status_updates", &self.status_updates.len())
            .field("connect_finished", &self.connect_finished.is_some())
            .field("endpoint_bound", &self.endpoint_bound.is_some())
            .finish()
    }
}

/// Shared atomic Host slot & accept-gate state accessed by both the background QUIC accept loop
/// and the main UI thread (single lock prevents slot-hijacking, `PlayerId(0)` impersonation, and
/// mid-match late-joiner races).
#[derive(Debug, Default)]
struct HostAcceptState {
    /// Host's own cryptographic `PeerId` (reserved for `PlayerId(0)`, rejected for all remote peers).
    host_peer: Option<PeerId>,
    room_locked: bool,
    password: RoomPassword,
    /// Live maximum player capacity (`2..=10`), kept synchronized with `NetBridge::set_host_max_players`.
    max_players: u8,
    /// Assigned `PeerId -> PlayerId` mapping (`1..max_players`; NEVER `PlayerId(0)`).
    slot_assignments: BTreeMap<PeerId, PlayerId>,
    /// Active/connected remote slots (`None` while post-resolve turn stream is opening,
    /// `Some(conn)` once installed). Prevents taking over an actively connected peer's slot.
    active_slots: BTreeMap<PlayerId, Option<Arc<QuicPeerConnection>>>,
    /// Whether a multiplayer match is actively running (blocks unknown mid-match late-joiners).
    match_active: bool,
    /// Permanently dropped mid-match peers (via `PeerDisconnectedAtTick`) who cannot rejoin.
    permanently_dropped_peers: BTreeSet<PeerId>,
    /// Temporary kick-ban deadlines (`PeerId -> ban_expires_at`, 60 s).
    banned_peers: BTreeMap<PeerId, Instant>,
}

/// Provisional `(slot, newly_assigned_peer)` reservation rolled back if post-hello setup fails.
type ProvisionalSlotGuard = Arc<Mutex<Option<(PlayerId, Option<PeerId>)>>>;

/// Bounded per-link channel capacity for `spawn_turn_pump` (`[H-8]`).
const LINK_CHANNEL_CAPACITY: usize = 512;

/// Bounded non-blocking outbound sender that closes the QUIC link fast when a stalled peer fills
/// its outbound queue (`[H-8]`).
struct BoundedLinkSender<T> {
    tx: mpsc::Sender<T>,
    conn: Arc<QuicPeerConnection>,
    shutdown_tx: watch::Sender<bool>,
}

impl<T> BoundedLinkSender<T> {
    fn send(&self, msg: T) -> Result<(), mpsc::error::TrySendError<T>> {
        match self.tx.try_send(msg) {
            Ok(()) => Ok(()),
            Err(err @ mpsc::error::TrySendError::Full(_)) => {
                self.conn.close("outbound channel full (stalled peer)");
                let _ = self.shutdown_tx.send(true);
                Err(err)
            }
            Err(err) => Err(err),
        }
    }
}

/// Guest-side signing metadata retained on an active link so a returning guest joining an
/// already-active match via `MultiplayerLobby` can automatically emit
/// [`NetMessage::AuthenticatedReconnectRequest`] (`[H-6]`).
#[derive(Clone, Debug)]
struct GuestReconnectMeta {
    host_cert_fingerprint: [u8; 32],
    room_code: String,
    local_map_hash: [u8; 32],
    local_mod_hash: [u8; 32],
}

/// Keyed pending multiplayer launch retained until a complete consistent roster arrives (`P1-30`).
#[derive(Clone, Debug, Eq, PartialEq)]
struct PendingMatchLaunch {
    launch_epoch: u32,
    map_id: Option<String>,
    seed: Option<u64>,
    setup_rev: u64,
}

/// Active direct P2P QUIC link bridging async `QuicPeerConnection` streams to synchronous lockstep.
struct ActiveP2pLink {
    room_mode: P2pMode,
    conn: Arc<QuicPeerConnection>,
    remote_peer: PeerId,
    remote_name: String,
    rtt_ms: u32,
    local_player: PlayerId,
    remote_player: PlayerId,
    turn_tx: BoundedLinkSender<(u32, LockstepTurn)>,
    relayed_turn_tx: BoundedLinkSender<(u32, LockstepTurn)>,
    turn_rx: mpsc::Receiver<(u32, LockstepTurn)>,
    control_tx: BoundedLinkSender<NetMessage>,
    control_rx: mpsc::Receiver<NetMessage>,
    shutdown_tx: watch::Sender<bool>,
    /// Whether this link may trigger a Host `StateResyncEpoch` via `AuthenticatedReconnectRequest`
    /// (cleared once `send_start_match` launches, once live turns flow, or once a resync is queued;
    /// re-enabled ONLY when the peer disconnects & reconnects mid-match!).
    resync_eligible: bool,
    /// Optional guest signing metadata for automatic mid-match reconnect from `MultiplayerLobby`.
    reconnect_meta: Option<GuestReconnectMeta>,
}

impl std::fmt::Debug for ActiveP2pLink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActiveP2pLink")
            .field("remote_peer", &self.remote_peer)
            .field("remote_name", &self.remote_name)
            .field("local_player", &self.local_player)
            .field("remote_player", &self.remote_player)
            .finish_non_exhaustive()
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum NostrHostLoopWake {
    Shutdown,
    AnnouncementUpdated,
    AnnouncementClosed,
    PollTick,
    Ignore,
}

async fn wait_nostr_host_loop_event(
    nat_shutdown: &mut watch::Receiver<bool>,
    ann_rx: &mut watch::Receiver<Option<LobbyAnnouncement>>,
    ann_closed: &mut bool,
    poll_ticker: &mut tokio::time::Interval,
) -> NostrHostLoopWake {
    if *nat_shutdown.borrow() {
        return NostrHostLoopWake::Shutdown;
    }
    tokio::select! {
        changed = nat_shutdown.changed() => {
            if changed.is_err() || *nat_shutdown.borrow() {
                NostrHostLoopWake::Shutdown
            } else {
                NostrHostLoopWake::Ignore
            }
        }
        ann_res = ann_rx.changed(), if !*ann_closed => {
            if ann_res.is_ok() {
                NostrHostLoopWake::AnnouncementUpdated
            } else {
                *ann_closed = true;
                NostrHostLoopWake::AnnouncementClosed
            }
        }
        _ = poll_ticker.tick() => {
            if *nat_shutdown.borrow() {
                NostrHostLoopWake::Shutdown
            } else {
                NostrHostLoopWake::PollTick
            }
        }
    }
}

const SURRENDER_WINDOW_MS: i32 = 120_000;

#[derive(Default)]
struct TeamBallot {
    votes: BTreeMap<PlayerId, i32>,
    last_counts: Option<(u8, u8)>,
}

impl TeamBallot {
    fn expired(&self, eligible: &BTreeSet<PlayerId>, now: i32) -> bool {
        self.votes
            .iter()
            .filter(|(id, _)| eligible.contains(id))
            .map(|(_, stamp)| *stamp)
            .max()
            .is_some_and(|latest| {
                now > latest.saturating_add(SURRENDER_WINDOW_MS)
                    || now < latest.saturating_sub(1_000)
            })
    }
}

struct Activity {
    last_order: Instant,
    game_ms: i32,
}

impl Activity {
    fn idle(&self, now: Instant) -> bool {
        let timeout = if self.game_ms > 180_000 { 160 } else { 60 };
        now.saturating_duration_since(self.last_order) > Duration::from_secs(timeout)
    }
}

#[derive(Default)]
struct MatchControls {
    pause_at: Option<Tick>,
    requests: BTreeSet<PlayerId>,
    ballots: BTreeMap<TeamId, TeamBallot>,
    prompt: Option<(u8, u8)>,
    // A decision rides with a required host turn, so a slower control stream cannot
    // cause a guest to execute the turn before seeing the decision.
    pending: BTreeSet<PlayerId>,
    decisions: BTreeMap<(u32, Tick), Vec<PlayerId>>,
    committed: BTreeSet<PlayerId>,
    handoff: Vec<SimCommand>,
    statistics: Option<NetMessage>,
    lost_production: BTreeSet<PlayerId>,
    last_scan: Option<Tick>,
    activity: BTreeMap<PlayerId, Activity>,
    game_clock: Option<(Tick, i32)>,
}

impl MatchControls {
    fn game_ms(&mut self, world: &SimWorld) -> i32 {
        if let Some((tick, ms)) = self.game_clock
            && tick == world.tick()
        {
            return ms;
        }
        let ms = world.sim_clock_ms();
        self.game_clock = Some((world.tick(), ms));
        ms
    }

    fn requeue_decisions(&mut self) {
        for players in std::mem::take(&mut self.decisions).into_values() {
            self.pending.extend(players);
        }
    }

    // The first scan follows the opening spawns. The second is staggered by slot,
    // then ten updates are skipped between scans. Re-evaluates production live (`P2CU-134`).
    fn scan_production(&mut self, world: &SimWorld) {
        let tick = world.tick();
        if tick == Tick::ZERO || self.last_scan == Some(tick) || world.config().shared_control {
            return;
        }
        let previous = self.last_scan.replace(tick);
        for slot in &world.config().players {
            if slot.control != rw_types::PlayerControl::Human {
                continue;
            }
            let second = u64::from(slot.id.0) + 2;
            let due = tick.0 >= second && (tick.0 - second).is_multiple_of(11);
            if previous.is_some() && !due {
                continue;
            }
            let producing = world.units().dense_slice().iter().any(|u| {
                if u.owner != slot.id || u.under_construction {
                    return false;
                }
                let profile = world.unit_profile(u.unit_type);
                matches!(
                    profile.role,
                    UnitRole::CommandCenter | UnitRole::Factory | UnitRole::Builder
                ) || profile.is_builder_for_victory
                    || !profile.can_produce.is_empty()
                    || (profile.role != UnitRole::RepairBay && !profile.can_build.is_empty())
            });
            if !producing {
                self.lost_production.insert(slot.id);
            }
        }
    }

    fn refresh_activity(&mut self, world: &SimWorld, roster: &[LobbyPeerEntry], wall: Instant) {
        let suspended = self.pause_at.is_some_and(|at| world.tick() >= at)
            || roster.iter().any(|p| !p.connected);
        for p in roster {
            if p.is_ai() {
                continue;
            }
            if !self.activity.contains_key(&p.player)
                || (suspended && self.activity.get(&p.player).is_some_and(|a| !a.idle(wall)))
            {
                let game_ms = self.game_ms(world);
                self.activity.insert(
                    p.player,
                    Activity {
                        last_order: wall,
                        game_ms,
                    },
                );
            }
        }
    }

    fn eligible_players(
        &self,
        world: &SimWorld,
        roster: &[LobbyPeerEntry],
        now: Instant,
    ) -> BTreeSet<PlayerId> {
        world
            .config()
            .players
            .iter()
            .filter(|slot| {
                let connected = roster
                    .iter()
                    .any(|p| p.player == slot.id && p.connected && !p.is_ai());
                let voting = self.requests.contains(&slot.id)
                    || self
                        .ballots
                        .get(&slot.team)
                        .is_some_and(|b| b.votes.contains_key(&slot.id));
                let idle = self.activity.get(&slot.id).is_some_and(|a| a.idle(now));
                slot.control == rw_types::PlayerControl::Human
                && !self.committed.contains(&slot.id)
                && !world.is_team_eliminated(slot.team)
                && connected
                && (world.config().shared_control || !self.lost_production.contains(&slot.id))
                // Inactivity affects the host ballot only. Control still requires consent.
                && (voting || !idle)
            })
            .map(|p| p.id)
            .collect()
    }
}

/// Unified multiplayer room connection state derived from [`NetBridge`] (`UI-014`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum MpConnectionPhase {
    /// Local pre-room configuration (not hosting or connected).
    LocalSetup,
    /// Binding host socket & initializing room ticket.
    StartingHost,
    /// Hosting an active room (advertising / accepting guests; no remote peer yet).
    Advertising,
    /// Dialing / handshaking with a remote host.
    Joining,
    /// Hosting an active room with at least one connected remote peer.
    ConnectedHost,
    /// Connected to a remote host as a guest.
    ConnectedGuest,
}

impl MpConnectionPhase {
    /// Concise badge label for the Multiplayer Lobby header.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LocalSetup => "Local Setup",
            Self::StartingHost => "Starting Host...",
            Self::Advertising => "Hosting (Open)",
            Self::Joining => "Joining...",
            Self::ConnectedHost => "Hosting (Connected)",
            Self::ConnectedGuest => "Connected (Guest)",
        }
    }

    /// Returns `true` when the client is actively inside or transitioning into a room.
    #[must_use]
    pub const fn is_in_room(self) -> bool {
        !matches!(self, Self::LocalSetup)
    }
}

/// Serverless P2P Multiplayer Lobby & Lockstep adapter wrapping real `rw-net` transports
/// (`QuicP2pEndpoint`, RFC 5389 STUN, `LanBroadcaster`/`LanDiscoveryListener`,
/// `NostrRelayPool`, `2..=10` player host-star `LockstepSession`, and `MatchSave` reconnect).
#[expect(
    clippy::struct_excessive_bools,
    reason = "NetBridge tracks independent host, STUN, connecting, reconnecting, and active-match flags"
)]
pub struct NetBridge {
    controls: MatchControls,
    launch_epoch: u32,
    room_locked: bool,
    starts: BTreeMap<PlayerId, u8>,
    /// One-shot password input for the next host or join attempt.
    pub room_password: RoomPassword,
    /// Local transport configuration.
    pub transport_config: P2pTransportConfig,
    /// Ephemeral local Nostr/Schnorr keypair & cryptographic `PeerId`.
    keypair: Option<NostrKeypair>,
    /// Ephemeral local peer ID derived from `NostrKeypair` (zero central accounts).
    pub local_peer: PeerId,
    /// Local host room code.
    pub host_room_code: String,
    /// Local display callsign.
    pub callsign: String,
    /// Whether this client is acting as the host-star coordinator for the active room.
    pub is_host: bool,
    /// Maximum supported players (`2..=10`) for the hosted/joined map.
    pub max_players: u8,
    /// Whether RFC 5389 STUN reflexive public IP discovery is enabled on QUIC bind.
    pub stun_enabled: bool,
    /// Public reflexive `SocketAddr` discovered via RFC 5389 STUN (`None` when offline/LAN-only).
    pub discovered_public_addr: Option<SocketAddr>,
    /// Generated `rw1:` ticket when hosting.
    pub hosted_ticket_rw1: Option<String>,
    /// User-pasted `rw1:` ticket input box text.
    pub join_ticket_input: String,
    /// Last successfully joined `rw1:` ticket (retained for 1-click mid-match Reconnect).
    pub last_joined_ticket_rw1: Option<String>,
    /// Room code of the last joined lobby (used in [`NetMessage::AuthenticatedReconnectRequest`]).
    pub last_joined_room_code: Option<String>,
    /// Last decoded ticket and its verification status.
    pub inspected_ticket: Option<(RoomTicket, Result<(), NetError>)>,
    /// Exact trimmed ticket text corresponding to [`Self::inspected_ticket`] (for edit invalidation).
    inspected_ticket_raw: Option<String>,
    /// Live discovered LAN lobbies (populated by real `LanDiscoveryListener` UDP beacons).
    pub lan_lobbies: Vec<DiscoveredLobby>,
    /// Live discovered Nostr public relay lobbies (populated by real `NostrRelayPool`).
    pub nostr_lobbies: Vec<DiscoveredLobby>,
    /// Canonical `2..=10` player lobby roster synced via [`NetMessage::PeerRosterUpdate`].
    pub roster: Vec<LobbyPeerEntry>,
    /// Recent multiplayer lobby chat history `(sender_label, text)`.
    pub lobby_chat: Vec<(String, String)>,
    /// Draft text box for sending lobby chat messages.
    pub lobby_chat_draft: String,
    /// Status message displayed in Multiplayer Lobby.
    pub status_message: String,
    /// Active 60 Hz lockstep turn buffer (`DEFAULT_INPUT_DELAY_TICKS = 6`).
    pub lockstep: LockstepBuffer,
    /// Active 60 Hz [`LockstepSession`] driving real `2..=10` player P2P turns.
    pub lockstep_session: Option<LockstepSession>,
    /// Background Tokio runtime driving QUIC, STUN, UDP LAN beacons, and Nostr `WebSockets`.
    runtime: Option<Arc<TokioRuntime>>,
    /// Bound direct QUIC P2P endpoint (reused for hosting and dialing).
    endpoint: Option<Arc<QuicP2pEndpoint>>,
    /// Cloned UDP socket sharing the exact local QUIC port for RFC 5389 / Nostr UDP hole-punching.
    punch_socket: Option<Arc<StdUdpSocket>>,
    /// Per-mod BLAKE3 digest entries sent in `HandshakeHello` / verified on accept for exact mismatch diffs.
    local_mods: Vec<ModDigestEntry>,
    /// Honest diagnostic from the latest Nostr relay poll/publish (surfaced in MP Lobby UI).
    pub last_nostr_error: Option<String>,
    /// Honest diagnostic from the latest LAN UDP listener bind/scan (surfaced in MP Lobby UI).
    pub last_lan_error: Option<String>,
    /// Stop signal for active LAN broadcaster / Nostr NAT responder / multi-peer accept loop.
    host_shutdown: Option<watch::Sender<bool>>,
    /// Live host lobby announcement watch channel feeding LAN UDP & Nostr kind `30720` loops
    /// (`None` while a match is actively running so launched rooms stop advertising!).
    host_announcement_tx: Option<watch::Sender<Option<LobbyAnnouncement>>>,
    /// Metadata for the currently hosted map (`map_id, map_name, biome, map_hash`) used to
    /// rebuild dynamic [`LobbyAnnouncement`] updates on roster/fog/max-player changes.
    host_map_meta: Option<(String, String, BiomeKind, [u8; 32])>,
    /// Guards against overlapping LAN UDP discovery scans on port `37778`.
    lan_scan_in_progress: Arc<AtomicBool>,
    /// Active connected P2P QUIC links keyed by remote [`PlayerId`] (`2..=10` players).
    active_links: BTreeMap<PlayerId, ActiveP2pLink>,
    /// Monotonic session generation incremented in [`Self::disconnect_p2p`] to drop stale async dials.
    session_gen: u64,
    /// Shared atomic mirror of [`Self::session_gen`] checked by background async dial/accept tasks.
    active_session_gen: Arc<AtomicU64>,
    /// Pending newly connected/accepted links handed off from background QUIC tasks, tagged with `session_gen`.
    pending_links: Arc<Mutex<Vec<(u64, ActiveP2pLink)>>>,
    /// Shared atomic Host slot/auth/late-joiner accept state.
    host_accept_state: Arc<Mutex<HostAcceptState>>,
    /// Non-blocking async event mailbox drained on every frame by `poll_network_events`.
    inbox: Arc<Mutex<NetEventInbox>>,
    relay_changes: watch::Sender<()>,
    /// Last local mod hash used for tagging discovered lobby compatibility.
    last_local_mod_hash: [u8; 32],
    /// Local player slot (`PlayerId(0)` for host, `1..=9` for joined peers).
    pub local_player_slot: PlayerId,
    /// Map ID hosted or joined for the active multiplayer lobby.
    pub active_lobby_map_id: Option<String>,
    /// BLAKE3 map hash of the active hosted or joined multiplayer lobby.
    pub active_lobby_map_hash: Option<[u8; 32]>,
    /// Shared deterministic match seed announced by the Host on `StartMatch`.
    pub active_lobby_seed: Option<u64>,
    /// Host's selected 3-way [`FogMode`] advertised in beacons and synced to connected guests.
    pub host_fog_mode: FogMode,
    /// Authoritative [`FogMode`] synced for the active hosted or joined multiplayer lobby.
    pub active_lobby_fog_mode: Option<FogMode>,
    /// Authoritative Host-synced match ruleset (`game_mode`, credits, income, unit cap, nukes,
    /// shared control, fog mode) broadcast via `LobbyRulesSync` and `StartMatch`.
    pub lobby_rules: MatchRulesSync,
    /// Host-configured match ruleset preserved across `disconnect_p2p()` until replaced.
    host_lobby_rules: MatchRulesSync,
    /// Whether an asynchronous QUIC dial (`start_connect_to_ticket`) is currently in progress.
    pub connecting_in_progress: bool,
    /// Whether an asynchronous Host room bind (`start_host_room`) is currently in progress.
    pub hosting_in_progress: bool,
    /// Whether a background `QuicP2pEndpoint::bind_with_stun` task is currently running.
    endpoint_binding_in_progress: bool,
    /// Queued async host request waiting for background STUN/QUIC endpoint bind.
    pending_host_request: Option<(u64, P2pMode, MapCatalogEntry, [u8; 32])>,
    /// Queued async dial/reconnect request waiting for background STUN/QUIC endpoint bind.
    pending_dial_request: Option<PendingDialRequest>,
    /// Whether a mid-match reconnect dial is currently in progress.
    pub reconnect_in_progress: bool,
    /// Whether this connected guest received `PeerDisconnected` and is awaiting Host `StateResync`.
    awaiting_peer_resync: bool,
    /// Whether a multiplayer match is actively running (preserves lockstep on reconnect).
    pub match_active: bool,
    /// Pending auto-launch trigger once Host's authoritative `NetMessage::StartMatch` arrives,
    /// keyed by launch epoch/map/seed/setup revision until a complete roster is ready (`P1-30`).
    pending_match_launch: Option<PendingMatchLaunch>,
    /// Monotonic lobby setup revision bumped on `RoomSetup`, `PeerRosterUpdate`, `LobbyRulesSync`.
    lobby_setup_rev: u64,
    /// Disconnect diagnostic set when a peer's QUIC stream closes mid-session.
    disconnected_reason: Option<String>,
    /// Host-side players who actually disconnected mid-match and are eligible for reconnect resync.
    resync_eligible_players: BTreeSet<PlayerId>,
    /// Host-side returning mid-match peers whose link is up but who have NOT yet finished
    /// `StateResyncEpoch`, keeping Host Drop/AI-Takeover controls visible (`[H-6]`).
    awaiting_resync_players: BTreeSet<PlayerId>,
    /// Last auto-generated room code used to distinguish untouched defaults from custom user codes (`[M-11]`).
    auto_generated_room_code: String,
    /// Isolated multiplayer per-player starting-units overrides (`[M-12]`), cleared on disconnect/kick/AI-removal.
    pub mp_player_starting_units: BTreeMap<PlayerId, StartingUnitsPreset>,
    /// Per-player multiplayer color palette overrides (`0..10`, conflict-aware, `UI-011`).
    pub mp_player_colors: BTreeMap<PlayerId, u8>,
    /// Per-player timestamp of the last accepted reconnect resync request (rate limiting).
    last_resync_request_at: BTreeMap<PlayerId, Instant>,
    /// Host-side validated [`NetMessage::AuthenticatedReconnectRequest`] queue awaiting `MatchSave` `StateResyncEpoch`.
    pending_resync_requests: Vec<(PlayerId, PeerId, String)>,
    /// Client-side received [`NetMessage::StateResyncEpoch`] waiting to restore `SimWorld`.
    pending_state_resync: Option<IncomingStateResync>,
    /// Early remote `(epoch, LockstepTurn)` frames received while awaiting/applying resync,
    /// filtered strictly by `epoch == resync_epoch` on resume so stale turns are never replayed.
    buffered_resync_turns: Vec<(u32, LockstepTurn)>,
    /// Client-side permanently dropped peer notices received via [`NetMessage::PeerDisconnectedAtTick`].
    pending_dropped_players: Vec<(PlayerId, Tick, String)>,
    /// Incoming typed remote in-game chat lines `(sender, team, team_only, text)` via [`NetMessage::InGameChat`].
    incoming_typed_in_game_chats: Vec<(String, TeamId, bool, String)>,
    /// Roster slots marked as Observer/Spectator via [`NetMessage::SetSpectator`].
    spectators: BTreeSet<PlayerId>,
    /// Host-managed AI slots added to the multiplayer battleroom (`player -> difficulty`).
    lobby_ai_slots: BTreeMap<PlayerId, AiDifficulty>,
    /// Flag raised when Host broadcasts [`NetMessage::ReturnToBattleroom`].
    pending_return_to_battleroom: bool,
    /// Optional kick reason stored when Host kicks the local client via [`NetMessage::KickPlayer`].
    kicked_reason: Option<String>,
    /// Host-buffered AI [`PlayerCommand`]s waiting for the next outgoing lockstep turn horizon.
    pending_ai_turn_commands: BTreeMap<PlayerId, Vec<PlayerCommand>>,
    /// Per-AI monotonic sequence numbers for Host-authoritative relayed AI `LockstepTurn`s.
    ai_turn_seq: BTreeMap<PlayerId, u32>,
    /// Raised on Host when `kick_player` removes an active peer mid-match so `MatchRunner`
    /// broadcasts a fresh aligned `StateResyncEpoch` to all surviving peers on the next tick.
    pending_kick_resync: bool,
    /// Raised on Host when `kick_player` removes the LAST connected remote human Guest mid-match
    /// so `MatchRunner` clears `was_p2p_connected` instead of soft-locking the Host!
    pending_host_all_guests_kicked: bool,
    /// Pending bilateral lockstep desync report (detected locally or received via `DesyncAlert`)
    /// drained by `MatchRunner::advance_with_net` to pause the match with a diagnostic banner.
    pending_desync_report: Option<DesyncReport>,
    /// Per-remote-player sliding-window chat arrival timestamps for Host anti-spam throttling.
    peer_chat_timestamps: BTreeMap<PlayerId, VecDeque<Instant>>,
}

impl std::fmt::Debug for NetBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetBridge")
            .field("local_peer", &self.local_peer)
            .field("host_room_code", &self.host_room_code)
            .field("callsign", &self.callsign)
            .field("is_host", &self.is_host)
            .field("discovered_public_addr", &self.discovered_public_addr)
            .field("lan_lobbies", &self.lan_lobbies.len())
            .field("nostr_lobbies", &self.nostr_lobbies.len())
            .field("connected_peers", &self.active_links.len())
            .field("status_message", &self.status_message)
            .finish_non_exhaustive()
    }
}

impl Drop for NetBridge {
    fn drop(&mut self) {
        self.session_gen = self.session_gen.wrapping_add(1).max(1);
        self.active_session_gen
            .store(self.session_gen, Ordering::Release);
        self.relay_changes.send_replace(());
        if let Some(ann_tx) = self.host_announcement_tx.take() {
            let _ = ann_tx.send_replace(None);
        }
        self.host_map_meta = None;
        if let Some(tx) = self.host_shutdown.take() {
            let _ = tx.send(true);
        }
        for (_, link) in std::mem::take(&mut self.active_links) {
            link.conn.close("session ended");
            let _ = link.shutdown_tx.send(true);
        }
        if let Ok(mut queue) = self.pending_links.lock() {
            for (_, link) in queue.drain(..) {
                link.conn.close("session ended");
                let _ = link.shutdown_tx.send(true);
            }
        }
        if let Some(ep) = self.endpoint.take() {
            ep.close();
        }
    }
}

fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn generate_ephemeral_room_code(peer: PeerId) -> String {
    const ALPHABET: &[u8; 32] = b"23456789ABCDEFGHJKLMNPQRSTUVWXYZ";
    let seq = ROOM_CODE_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rw-room-code-v1");
    hasher.update(&peer.0);
    hasher.update(&nanos.to_le_bytes());
    hasher.update(&seq.to_le_bytes());
    let digest = hasher.finalize();
    let bytes = digest.as_bytes();
    let mut suffix = String::with_capacity(4);
    for &byte in bytes.iter().take(4) {
        let ch = ALPHABET[usize::from(byte) % ALPHABET.len()] as char;
        suffix.push(ch);
    }
    format!("NEON-{suffix}")
}

// A settings change cancels all I/O using the previous list, including NAT replies.
// Dropping a relay future closes its sockets without cancelling LAN or direct QUIC.
async fn until_relay_change(mut changes: watch::Receiver<()>, job: impl Future<Output = ()>) {
    tokio::select! {
        biased;
        _ = changes.changed() => {}
        () = job => {}
    }
}

impl NetBridge {
    /// Creates a new serverless [`NetBridge`] with fresh ephemeral cryptographic identity
    /// (`NostrKeypair` + `PeerIdentity`) and a lightweight background Tokio runtime.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn new(
        nostr_relays: Vec<String>,
        local_map: &MapCatalogEntry,
        local_mod_hash: [u8; 32],
    ) -> Self {
        let transport_config = P2pTransportConfig {
            nostr_relays,
            ..Default::default()
        };
        let keypair = NostrKeypair::generate_ephemeral().ok();
        let local_peer = keypair.as_ref().map_or_else(
            || {
                let ts = current_unix_secs().to_le_bytes();
                PeerId(*blake3::hash(&ts).as_bytes())
            },
            NostrKeypair::peer_id,
        );
        let host_room_code = generate_ephemeral_room_code(local_peer);
        let runtime = TokioRuntimeBuilder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .thread_name("rw-p2p-net")
            .build()
            .ok()
            .map(Arc::new);

        let initial_roster = vec![LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: local_peer,
            player_name: String::from("Commander (Local)"),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        }];
        let max_players = local_map
            .max_players
            .clamp(2, u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap_or(10));
        let default_rules = MatchRulesSync {
            max_players,
            ..MatchRulesSync::default()
        };
        let stun_enabled = std::env::var_os("RW_DISABLE_STUN").is_none();

        Self {
            transport_config,
            keypair,
            local_peer,
            controls: MatchControls::default(),
            launch_epoch: 0,
            starts: BTreeMap::new(),
            room_locked: false,
            room_password: RoomPassword::default(),
            auto_generated_room_code: host_room_code.clone(),
            host_room_code,
            mp_player_starting_units: BTreeMap::new(),
            callsign: String::from("Commander"),
            is_host: false,
            max_players,
            stun_enabled,
            discovered_public_addr: None,
            hosted_ticket_rw1: None,
            join_ticket_input: String::new(),
            last_joined_ticket_rw1: None,
            last_joined_room_code: None,
            inspected_ticket: None,
            inspected_ticket_raw: None,
            lan_lobbies: Vec::new(),
            nostr_lobbies: Vec::new(),
            roster: initial_roster,
            lobby_chat: Vec::new(),
            lobby_chat_draft: String::new(),
            status_message: String::from(
                "Serverless P2P ready (2-10p QUIC + Nostr 30720/30721 + STUN + LAN).",
            ),
            lockstep: LockstepBuffer::new([PlayerId(0), PlayerId(1)], DEFAULT_INPUT_DELAY_TICKS),
            lockstep_session: None,
            runtime,
            endpoint: None,
            punch_socket: None,
            local_mods: Vec::new(),
            last_nostr_error: None,
            last_lan_error: None,
            host_shutdown: None,
            host_announcement_tx: None,
            host_map_meta: None,
            lan_scan_in_progress: Arc::new(AtomicBool::new(false)),
            active_links: BTreeMap::new(),
            session_gen: 1,
            active_session_gen: Arc::new(AtomicU64::new(1)),
            pending_links: Arc::new(Mutex::new(Vec::new())),
            host_accept_state: Arc::new(Mutex::new(HostAcceptState {
                host_peer: Some(local_peer),
                max_players,
                ..HostAcceptState::default()
            })),
            inbox: Arc::new(Mutex::new(NetEventInbox::default())),
            relay_changes: watch::channel(()).0,
            last_local_mod_hash: local_mod_hash,
            local_player_slot: PlayerId(0),
            active_lobby_map_id: None,
            active_lobby_map_hash: None,
            active_lobby_seed: None,
            host_fog_mode: FogMode::Los,
            active_lobby_fog_mode: None,
            lobby_rules: default_rules.clone(),
            host_lobby_rules: default_rules,
            connecting_in_progress: false,
            hosting_in_progress: false,
            endpoint_binding_in_progress: false,
            pending_host_request: None,
            pending_dial_request: None,
            reconnect_in_progress: false,
            awaiting_peer_resync: false,
            match_active: false,
            pending_match_launch: None,
            lobby_setup_rev: 0,
            disconnected_reason: None,
            resync_eligible_players: BTreeSet::new(),
            awaiting_resync_players: BTreeSet::new(),
            last_resync_request_at: BTreeMap::new(),
            mp_player_colors: BTreeMap::new(),
            pending_resync_requests: Vec::new(),
            pending_state_resync: None,
            buffered_resync_turns: Vec::new(),
            pending_dropped_players: Vec::new(),
            incoming_typed_in_game_chats: Vec::new(),
            spectators: BTreeSet::new(),
            lobby_ai_slots: BTreeMap::new(),
            pending_return_to_battleroom: false,
            kicked_reason: None,
            pending_ai_turn_commands: BTreeMap::new(),
            ai_turn_seq: BTreeMap::new(),
            pending_kick_resync: false,
            pending_host_all_guests_kicked: false,
            pending_desync_report: None,
            peer_chat_timestamps: BTreeMap::new(),
        }
    }

    /// Updates the local player callsign and mirrors it into the local lobby roster entry.
    pub fn set_callsign(&mut self, callsign: impl Into<String>) {
        let cleaned = callsign.into().trim().to_owned();
        if cleaned.is_empty() {
            return;
        }
        self.callsign = cleaned;
        if let Some(entry) = self
            .roster
            .iter_mut()
            .find(|p| p.player == self.local_player_slot)
        {
            entry.player_name = if self.is_host {
                format!("{} (Host)", self.callsign)
            } else {
                format!("{} (Local)", self.callsign)
            };
        }
        self.sync_peers_from_roster();
        if self.is_host {
            self.broadcast_roster_update();
            if !self.match_active {
                self.broadcast_lobby_rules();
            }
            self.refresh_host_lobby_announcement();
        }
    }

    /// Updates configured Nostr public relay WebSocket URLs (e.g. after editing Settings).
    pub fn set_nostr_relays(&mut self, relays: Vec<String>) {
        if self.transport_config.nostr_relays == relays {
            return;
        }
        self.transport_config.nostr_relays = relays;
        self.relay_changes.send_replace(());
        self.nostr_lobbies.clear();
        self.last_nostr_error = None;
        if let Ok(mut inbox) = self.inbox.lock() {
            inbox.nostr_discovered = None;
            inbox.nostr_error = None;
            inbox.relay_status = None;
        }
        // P2CU-025: If actively hosting a Nostr room, respawn the Nostr announce/NAT loop
        // against the newly configured relays so it does not stay dead after `relay_changes`.
        if self.is_host
            && self.transport_config.mode == P2pMode::NostrP2p
            && !self.transport_config.nostr_relays.is_empty()
            && let Some(ep) = self.endpoint.clone()
            && let Some(ann_rx) = self
                .host_announcement_tx
                .as_ref()
                .map(watch::Sender::subscribe)
            && let Some(shutdown_rx) = self.host_shutdown.as_ref().map(watch::Sender::subscribe)
        {
            let current_ann = ann_rx.borrow().clone();
            self.spawn_nostr_host_loop(&ep, current_ann, shutdown_rx, ann_rx);
        }
    }

    /// Updates per-mod BLAKE3 digests exchanged during QUIC handshake for exact mismatch diffs.
    pub fn set_local_mods(&mut self, mods: Vec<ModDigestEntry>, mod_hash: [u8; 32]) {
        if self.last_local_mod_hash != mod_hash || self.local_mods != mods {
            self.inspected_ticket = None;
            self.inspected_ticket_raw = None;
        }
        self.local_mods = mods;
        self.last_local_mod_hash = mod_hash;
    }

    fn can_edit_lobby(&self) -> bool {
        !self.match_active
            && self.pending_match_launch.is_none()
            && (self.is_host
                || (!self.is_p2p_connected()
                    && !self.connecting_in_progress
                    && self.local_player_slot == PlayerId(0)))
    }

    /// Whether the host has closed admission to new players.
    #[must_use]
    pub const fn room_locked(&self) -> bool {
        self.room_locked
    }

    /// Locks admission independently of team editing and existing player reconnects.
    pub fn set_room_locked(&mut self, locked: bool) -> bool {
        if !self.is_host || self.match_active {
            return false;
        }
        let Ok(mut gate) = self.host_accept_state.lock() else {
            return false;
        };
        gate.room_locked = locked;
        drop(gate);
        self.room_locked = locked;
        self.broadcast_setup();
        true
    }

    fn broadcast_setup(&self) {
        let msg = NetMessage::RoomSetup {
            locked: self.room_locked,
            starts: self.starts.clone(),
        };
        for link in self.active_links.values() {
            let _ = link.control_tx.send(msg.clone());
        }
    }

    // Reserve explicit moves before assigning unseated participants by stable slot ID.
    // Neither the order of roster messages nor a spectator occupies a start.
    fn assigned_starts(&self) -> BTreeMap<PlayerId, u8> {
        let active: BTreeSet<_> = self
            .roster
            .iter()
            .filter(|p| p.connected && !self.is_spectator(p.player))
            .map(|p| p.player)
            .collect();
        let mut used = BTreeSet::new();
        let mut assigned = BTreeMap::new();
        for (&player, &start) in &self.starts {
            if active.contains(&player) && start < self.max_players && used.insert(start) {
                assigned.insert(player, start);
            }
        }
        let mut free = (0..self.max_players).filter(|n| !used.contains(n));
        for player in active {
            if let std::collections::btree_map::Entry::Vacant(slot) = assigned.entry(player)
                && let Some(start) = free.next()
            {
                slot.insert(start);
            }
        }
        assigned
    }

    /// Returns the single authoritative multiplayer connection phase (`UI-014`).
    #[must_use]
    pub fn connection_phase(&self) -> MpConnectionPhase {
        if self.hosting_in_progress {
            MpConnectionPhase::StartingHost
        } else if self.connecting_in_progress {
            MpConnectionPhase::Joining
        } else if self.is_host {
            if self.is_p2p_connected() {
                MpConnectionPhase::ConnectedHost
            } else {
                MpConnectionPhase::Advertising
            }
        } else if self.is_p2p_connected() {
            MpConnectionPhase::ConnectedGuest
        } else {
            MpConnectionPhase::LocalSetup
        }
    }

    /// Returns `true` when lobby chat can actually be delivered (`is_host` or connected guest, `UI-014`).
    #[must_use]
    pub fn can_send_lobby_chat(&self) -> bool {
        self.is_host || self.is_p2p_connected()
    }

    /// Resolves the active palette color index (`0..MAX_PLAYER_COLOR_INDICES`) for `player` in
    /// Multiplayer (`UI-011`).
    #[must_use]
    pub fn player_color_index(&self, player: PlayerId) -> u8 {
        let palette_len = u8::try_from(MAX_PLAYER_COLOR_INDICES).unwrap_or(10);
        self.mp_player_colors
            .get(&player)
            .copied()
            .unwrap_or(player.0 % palette_len)
            % palette_len
    }

    fn set_mp_player_color(&mut self, player: PlayerId, color: u8) {
        let palette_len = u8::try_from(MAX_PLAYER_COLOR_INDICES).unwrap_or(10);
        let bounded = color % palette_len;
        self.mp_player_colors.insert(player, bounded);
        self.lobby_rules.player_colors.insert(player, bounded);
        self.host_lobby_rules.player_colors.insert(player, bounded);
    }

    fn remove_mp_player_color(&mut self, player: PlayerId) -> bool {
        let a = self.mp_player_colors.remove(&player).is_some();
        let b = self.lobby_rules.player_colors.remove(&player).is_some();
        let c = self
            .host_lobby_rules
            .player_colors
            .remove(&player)
            .is_some();
        a || b || c
    }

    fn clear_mp_player_colors(&mut self) {
        self.mp_player_colors.clear();
        self.lobby_rules.player_colors.clear();
        self.host_lobby_rules.player_colors.clear();
    }

    /// Requests changing the local player's palette color (`0..MAX_PLAYER_COLOR_INDICES`) in the
    /// pre-launch multiplayer battleroom.
    ///
    /// Hosts apply the color immediately and broadcast [`NetMessage::LobbyRulesSync`]; Guests
    /// transmit [`NetMessage::RequestColorChange`] to the Host.
    ///
    /// # Errors
    /// Returns an error string if a match is active, `color_index` is out of bounds, or the Host
    /// control channel is unavailable.
    pub fn request_color_change(&mut self, color_index: u8) -> Result<(), String> {
        if self.match_active || self.pending_match_launch.is_some() {
            return Err(String::from("cannot change colors while match is active"));
        }
        if usize::from(color_index) >= MAX_PLAYER_COLOR_INDICES {
            return Err(format!(
                "color index {color_index} out of range (0..{MAX_PLAYER_COLOR_INDICES})"
            ));
        }
        if self.is_host {
            self.set_mp_player_color(self.local_player_slot, color_index);
            self.broadcast_lobby_rules();
            return Ok(());
        }
        if !self.is_p2p_connected() {
            self.set_mp_player_color(self.local_player_slot, color_index);
            return Ok(());
        }
        let host_link = self
            .active_links
            .get(&PlayerId(0))
            .ok_or_else(|| String::from("not connected to Host"))?;
        host_link
            .control_tx
            .send(NetMessage::RequestColorChange { color_index })
            .map_err(|_| String::from("Host control stream closed"))?;
        Ok(())
    }

    /// Advances `player`'s color swatch to the next palette color not currently held by another
    /// connected roster seat (falling back to wrapping if all 10 are occupied, `UI-011`).
    ///
    /// Syncs the color change over QUIC via typed messages: Hosts broadcast authoritative
    /// [`NetMessage::LobbyRulesSync`] (`MatchRulesSync::player_colors`) to all connected Guests,
    /// while Guests transmit [`NetMessage::RequestColorChange`] to the Host.
    pub fn cycle_player_color(&mut self, player: PlayerId) -> u8 {
        let current = self.player_color_index(player);
        if self.match_active
            || self.pending_match_launch.is_some()
            || (!self.is_host && player != self.local_player_slot)
        {
            return current;
        }
        let palette_len = u8::try_from(MAX_PLAYER_COLOR_INDICES).unwrap_or(10);
        let used: BTreeSet<u8> = self
            .roster
            .iter()
            .filter(|e| e.connected && e.player != player)
            .map(|e| self.player_color_index(e.player))
            .collect();
        let mut next = (current + 1) % palette_len;
        for step in 1..=palette_len {
            let cand = (current + step) % palette_len;
            if !used.contains(&cand) {
                next = cand;
                break;
            }
        }
        if self.is_host {
            self.set_mp_player_color(player, next);
            self.broadcast_lobby_rules();
        } else if !self.is_p2p_connected() {
            self.set_mp_player_color(player, next);
        } else if let Some(host_link) = self.active_links.get(&PlayerId(0)) {
            let _ = host_link
                .control_tx
                .send(NetMessage::RequestColorChange { color_index: next });
        }
        next
    }

    /// Returns the roster entry currently occupying `start`, if any (`UI-013`).
    #[must_use]
    pub fn occupant_at_start(&self, start: u8) -> Option<&LobbyPeerEntry> {
        let assigned = self.assigned_starts();
        assigned
            .iter()
            .find(|&(_, &pos)| pos == start)
            .and_then(|(&pid, _)| self.roster.iter().find(|e| e.player == pid && e.connected))
    }

    /// Host-only: assigns `player` (human or Lobby AI) to `target_start`, atomically swapping
    /// with any current occupant at `target_start`, clearing human ready states, and broadcasting
    /// the updated roster (`UI-013`).
    ///
    /// # Errors
    /// Returns an error if not host, match is active, target start is out of range, or player is a spectator.
    pub fn host_assign_or_swap_start(
        &mut self,
        player: PlayerId,
        target_start: u8,
    ) -> Result<(), String> {
        if !self.is_host {
            return Err(String::from(
                "Only the host can reassign player start positions.",
            ));
        }
        if self.match_active || self.pending_match_launch.is_some() {
            return Err(String::from(
                "Cannot change start positions while a match is launching.",
            ));
        }
        if target_start >= self.max_players {
            return Err(String::from("Start position exceeds map capacity."));
        }
        if self.is_spectator(player) {
            return Err(String::from(
                "Spectators do not occupy a map start position.",
            ));
        }
        if !self
            .roster
            .iter()
            .any(|e| e.player == player && e.connected)
        {
            return Err(String::from("Player is not connected."));
        }
        let mut assigned = self.assigned_starts();
        let prev_start = assigned.get(&player).copied().unwrap_or(0);
        if prev_start == target_start {
            return Ok(());
        }
        let occupant = assigned
            .iter()
            .find(|&(&pid, &pos)| pid != player && pos == target_start)
            .map(|(&pid, _)| pid);
        assigned.insert(player, target_start);
        if let Some(other) = occupant {
            assigned.insert(other, prev_start);
        }
        self.starts = assigned;
        self.reset_human_ready_states();
        self.broadcast_roster_update();
        Ok(())
    }

    /// Host-only: toggles all connected human players into Spectator mode (`UI-013`).
    pub fn set_all_humans_spectator(&mut self, spectator: bool) {
        if !self.is_host || self.match_active {
            return;
        }
        let human_ids: Vec<PlayerId> = self
            .roster
            .iter()
            .filter(|e| e.connected && !e.is_ai())
            .map(|e| e.player)
            .collect();
        let mut removed_override = false;
        for pid in human_ids {
            if spectator {
                self.spectators.insert(pid);
                self.starts.remove(&pid);
                removed_override |= self.remove_mp_player_starting_unit(pid);
            } else {
                self.spectators.remove(&pid);
            }
        }
        self.reset_human_ready_states();
        self.broadcast_spectator_states();
        self.broadcast_roster_update();
        if removed_override {
            self.broadcast_lobby_rules();
        }
    }

    /// Map position used for preview, opening forces and camera. Observers watch start zero.
    #[must_use]
    pub fn start_position(&self, player: PlayerId) -> u8 {
        self.assigned_starts().get(&player).copied().unwrap_or(0)
    }

    pub(crate) fn assigned_starts_map(&self) -> BTreeMap<PlayerId, u8> {
        self.assigned_starts()
    }

    fn may_move(&self, player: PlayerId, start: u8) -> bool {
        !self.match_active
            && self.pending_match_launch.is_none()
            && (player == PlayerId(0) || !self.lobby_rules.lock_teams)
            && start < self.max_players
            && !self.is_spectator(player)
            && self
                .roster
                .iter()
                .any(|p| p.player == player && p.connected && !p.is_ai())
            && !self
                .assigned_starts()
                .iter()
                .any(|(&id, &pos)| id != player && pos == start)
    }

    fn apply_move(&mut self, player: PlayerId, start: u8) {
        if self.may_move(player, start) && self.start_position(player) != start {
            self.starts = self.assigned_starts();
            self.starts.insert(player, start);
            self.reset_human_ready_states();
            self.broadcast_roster_update();
        }
    }

    /// Requests a vacant start. Guests wait for an authoritative update.
    ///
    /// # Errors
    /// Returns a denial for occupied or locked positions and disconnected players.
    pub fn request_self_move(&mut self, start: u8) -> Result<(), String> {
        if !self.may_move(self.local_player_slot, start) {
            return Err(String::from("Start position unavailable or teams locked"));
        }
        if self.is_host {
            self.apply_move(self.local_player_slot, start);
            Ok(())
        } else {
            self.active_links
                .get(&PlayerId(0))
                .ok_or("Not connected")?
                .control_tx
                .send(NetMessage::RequestMove(start))
                .map_err(|_| String::from("Host unavailable"))
        }
    }

    /// Retries a rejected join after validating the current map and content again.
    ///
    /// # Errors
    /// Returns a denial for stale invitations, busy rooms, or missing content.
    pub fn retry_join(
        &mut self,
        maps: &MapCatalog,
        local_mod_hash: [u8; 32],
    ) -> Result<(), String> {
        if self.is_host
            || self.match_active
            || self.is_p2p_connected()
            || self.connecting_in_progress
            || self.hosting_in_progress
        {
            return Err(String::from("Already in a room or connecting"));
        }
        let raw = self
            .last_joined_ticket_rw1
            .clone()
            .ok_or("No pending invitation")?;
        let ticket = RoomTicket::decode_rw1(&raw).map_err(|e| e.to_string())?;
        let map = maps
            .entries
            .iter()
            .find(|m| m.content_hash == ticket.map_hash)
            .ok_or("The invited map is unavailable")?;
        self.start_connect_to_ticket(
            &raw,
            map.content_hash,
            local_mod_hash,
            Some(map.id.clone()),
            DEFAULT_CONNECT_TIMEOUT,
        )
    }

    /// Cancels a pending join or password retry without affecting an established room.
    pub fn cancel_join(&mut self) {
        if self.is_host || self.match_active || self.is_p2p_connected() {
            return;
        }
        self.disconnect_p2p();
        self.room_password.0.clear();
        self.last_joined_ticket_rw1 = None;
        self.last_joined_room_code = None;
        self.status_message = String::from("Join cancelled");
    }

    /// Schedules an intentional pause at the first turn the host has not sent.
    /// No client can step past that boundary, even when the control stream lags.
    ///
    /// # Errors
    /// Only the host of an active match can change this state.
    pub fn set_shared_pause(&mut self, paused: bool, now: Tick) -> Result<(), &'static str> {
        if !self.match_active {
            return Err("Game not yet started");
        }
        if !self.is_host {
            return Err("Only the host can change pause state");
        }
        if paused == self.controls.pause_at.is_some() {
            return Ok(());
        }
        self.controls.pause_at = paused.then(|| {
            if self.is_p2p_connected() {
                self.lockstep_session
                    .as_ref()
                    .and_then(LockstepSession::next_local_turn_tick)
                    .unwrap_or(now)
            } else {
                now
            }
        });
        for link in self.active_links.values() {
            let _ = link
                .control_tx
                .send(NetMessage::MatchPause(self.controls.pause_at));
        }
        Ok(())
    }

    pub(crate) const fn pause_at(&self) -> Option<Tick> {
        self.controls.pause_at
    }

    /// Current team-only surrender counts, absent on other teams and after expiry.
    #[must_use]
    pub const fn surrender_prompt(&self) -> Option<(u8, u8)> {
        self.controls.prompt
    }

    /// Sends one vote using the connection's authenticated player slot.
    pub fn vote_surrender(&mut self) -> bool {
        if !self.match_active
            || self.is_spectator(self.local_player_slot)
            || self.controls.committed.contains(&self.local_player_slot)
        {
            return false;
        }
        if self.is_host {
            self.controls.requests.insert(self.local_player_slot);
            return true;
        }
        self.active_links.get(&PlayerId(0)).is_some_and(|link| {
            link.control_tx
                .send(NetMessage::SurrenderVote(self.launch_epoch))
                .is_ok()
        })
    }

    pub(crate) fn record_player_orders(&mut self, world: &SimWorld, orders: &[StampedCommand]) {
        if !self.is_host || orders.is_empty() {
            return;
        }
        let now = Instant::now();
        for cmd in orders {
            if self.controls.activity.contains_key(&cmd.player)
                && !matches!(cmd.command, PlayerCommand::Surrender)
            {
                let game_ms = self.controls.game_ms(world);
                self.controls.activity.insert(
                    cmd.player,
                    Activity {
                        last_order: now,
                        game_ms,
                    },
                );
            }
        }
    }

    pub(crate) fn update_surrender(&mut self, world: &SimWorld) {
        if !self.match_active {
            return;
        }
        let controls = &mut self.controls;
        if world.is_match_over() {
            controls.requests.clear();
            controls.ballots.clear();
            controls.prompt = None;
            return;
        }
        if !self.is_host {
            return;
        }
        controls.scan_production(world);
        let wall = Instant::now();
        controls.refresh_activity(world, &self.roster, wall);
        if controls.requests.is_empty() && controls.ballots.is_empty() {
            return;
        }
        let now = controls.game_ms(world);
        let players = &world.config().players;
        let eligible = controls.eligible_players(world, &self.roster, wall);
        // Refresh incoming votes before testing unanimity and only then expiry.
        for id in std::mem::take(&mut controls.requests) {
            if eligible.contains(&id)
                && !controls.pending.contains(&id)
                && !controls.decisions.values().any(|ids| ids.contains(&id))
                && let Some(slot) = players.iter().find(|p| p.id == id)
            {
                controls
                    .ballots
                    .entry(slot.team)
                    .or_default()
                    .votes
                    .insert(id, now);
            }
        }
        controls.ballots.retain(|&team, ballot| {
            let members = || {
                players
                    .iter()
                    .filter(|p| p.team == team && p.control != rw_types::PlayerControl::Observer)
            };
            let living = members()
                .filter(|p| eligible.contains(&p.id))
                .collect::<Vec<_>>();
            let count = living
                .iter()
                .filter(|p| ballot.votes.contains_key(&p.id))
                .count();
            // Do not commit while a combatant disconnect has stopped lockstep. A reconnecting
            // combatant must participate in the quorum again; observers never count or block.
            let decided = count > 0
                && count == living.len()
                && self
                    .roster
                    .iter()
                    .all(|p| p.connected || self.spectators.contains(&p.player));
            let expired = !decided && ballot.expired(&eligible, now);
            let votes = if expired || decided {
                0
            } else {
                u8::try_from(count).unwrap_or(0)
            };
            let total = u8::try_from(living.len()).unwrap_or(0);
            if ballot.last_counts != Some((votes, total)) {
                ballot.last_counts = Some((votes, total));
                for p in members() {
                    if p.id == self.local_player_slot {
                        controls.prompt = (votes > 0).then_some((votes, total));
                    } else if let Some(link) = self.active_links.get(&p.id) {
                        let _ = link.control_tx.send(NetMessage::SurrenderProgress {
                            votes,
                            eligible: total,
                        });
                    }
                }
            }
            if decided {
                for player in members() {
                    if controls.committed.insert(player.id) {
                        controls.pending.insert(player.id);
                    }
                }
            }
            !expired && !decided
        });
    }

    fn finish_lockstep(&mut self) {
        if let Some(session) = self.lockstep_session.take() {
            let player = self.local_player_slot;
            self.controls.handoff.extend(
                session
                    .into_unsent_commands()
                    .into_iter()
                    .filter(|command| !matches!(command, PlayerCommand::Surrender))
                    .map(|command| SimCommand::Player { player, command }),
            );
        }
        for (player, commands) in std::mem::take(&mut self.pending_ai_turn_commands) {
            if self.is_lobby_ai(player) {
                self.controls.handoff.extend(
                    commands
                        .into_iter()
                        .map(|command| SimCommand::Player { player, command }),
                );
            }
        }
    }

    pub(crate) fn take_local_handoff(&mut self) -> Vec<SimCommand> {
        if !self.is_host || self.is_p2p_connected() || self.roster.iter().any(|p| !p.connected) {
            return Vec::new();
        }
        self.finish_lockstep();
        std::mem::take(&mut self.controls.handoff)
    }

    pub(crate) fn take_concessions(&mut self, tick: Tick) -> Vec<PlayerId> {
        if self.is_host && !self.is_p2p_connected() {
            // A local continuation has no future network turns. Commit once on its first step.
            self.controls.requeue_decisions();
            return std::mem::take(&mut self.controls.pending)
                .into_iter()
                .collect();
        }
        let epoch = self
            .lockstep_session
            .as_ref()
            .map_or(0, LockstepSession::resync_epoch);
        self.controls
            .decisions
            .remove(&(epoch, tick))
            .unwrap_or_default()
    }

    pub(crate) fn send_statistics(
        &self,
        tick: Tick,
        result: Option<Tick>,
        teams: &BTreeMap<TeamId, TeamMatchStats>,
        players: &BTreeMap<PlayerId, TeamMatchStats>,
    ) {
        if !self.is_host {
            return;
        }
        let msg = NetMessage::MatchStatistics {
            tick,
            result,
            teams: teams.clone(),
            players: players.clone(),
        };
        for link in self.active_links.values() {
            let _ = link.control_tx.send(msg.clone());
        }
    }

    pub(crate) fn take_statistics(&mut self) -> Option<NetMessage> {
        self.controls.statistics.take()
    }

    /// Toggles local lobby ready status, broadcasts [`NetMessage::ReadyState`] over QUIC, and
    /// returns the new ready state.
    pub fn toggle_local_ready(&mut self) -> bool {
        if self.match_active || self.pending_match_launch.is_some() {
            return false;
        }
        let mut next_ready = true;
        if let Some(entry) = self
            .roster
            .iter_mut()
            .find(|p| p.player == self.local_player_slot)
        {
            entry.ready = !entry.ready;
            next_ready = entry.ready;
        }
        self.sync_peers_from_roster();
        let msg = NetMessage::ReadyState {
            peer: self.local_peer,
            ready: next_ready,
        };
        for link in self.active_links.values() {
            let _ = link.control_tx.send(msg.clone());
        }
        if self.is_host {
            self.broadcast_roster_update();
            if !self.match_active {
                self.broadcast_lobby_rules();
            }
        }
        next_ready
    }

    /// Host-only: resets `ready = false` for all connected non-AI human players when the Host
    /// modifies pre-launch lobby settings, teams, or AI slots so guests see that rules changed.
    fn reset_human_ready_states(&mut self) -> bool {
        if !self.is_host || self.match_active {
            return false;
        }
        let mut changed = false;
        for entry in &mut self.roster {
            if entry.connected && !entry.is_ai() && entry.ready {
                entry.ready = false;
                changed = true;
            }
        }
        if changed {
            self.sync_peers_from_roster();
        }
        changed
    }

    /// Host-only: cycles a lobby player's assigned alliance team (`0..max_players`, wrapping).
    pub fn cycle_roster_player_team(&mut self, player: PlayerId) {
        if !self.is_host || self.match_active {
            return;
        }
        let max_t = self.max_players.clamp(2, 10);
        let mut changed = false;
        if let Some(entry) = self.roster.iter_mut().find(|p| p.player == player) {
            let next_team = (entry.team + 1) % max_t;
            if entry.team != next_team {
                entry.team = next_team;
                changed = true;
            }
        }
        if changed {
            let _ = self.reset_human_ready_states();
        }
        self.sync_peers_from_roster();
        self.broadcast_roster_update();
    }

    /// Host-only: assigns every roster player to their own distinct team (Free-For-All).
    pub fn assign_roster_ffa(&mut self) {
        if !self.is_host || self.match_active {
            return;
        }
        let mut changed = false;
        for (idx, entry) in self.roster.iter_mut().enumerate() {
            let next_team = u8::try_from(idx % 10).unwrap_or(0);
            if entry.team != next_team {
                entry.team = next_team;
                changed = true;
            }
        }
        if changed {
            let _ = self.reset_human_ready_states();
        }
        self.sync_peers_from_roster();
        self.broadcast_roster_update();
    }

    /// Host-only: splits roster players into two balanced teams (`Team 0` vs `Team 1`).
    pub fn assign_roster_two_teams(&mut self) {
        if !self.is_host || self.match_active {
            return;
        }
        let mut changed = false;
        for (idx, entry) in self.roster.iter_mut().enumerate() {
            let next_team = u8::try_from(idx % 2).unwrap_or(0);
            if entry.team != next_team {
                entry.team = next_team;
                changed = true;
            }
        }
        if changed {
            let _ = self.reset_human_ready_states();
        }
        self.sync_peers_from_roster();
        self.broadcast_roster_update();
    }

    /// Host-only: splits roster players into three balanced teams (`Team 0`, `Team 1`, `Team 2`).
    pub fn assign_roster_three_teams(&mut self) {
        if !self.is_host || self.match_active {
            return;
        }
        let mut changed = false;
        for (idx, entry) in self.roster.iter_mut().enumerate() {
            let next_team = u8::try_from(idx % 3).unwrap_or(0);
            if entry.team != next_team {
                entry.team = next_team;
                changed = true;
            }
        }
        if changed {
            let _ = self.reset_human_ready_states();
        }
        self.sync_peers_from_roster();
        self.broadcast_roster_update();
    }

    /// Host-only: locks or unlocks lobby team assignments (`MatchRulesSync::lock_teams`) and
    /// broadcasts the updated ruleset to all connected guests.
    pub fn set_lock_teams(&mut self, locked: bool) {
        if !self.can_edit_lobby() {
            return;
        }
        let changed = self.lobby_rules.lock_teams != locked;
        self.host_lobby_rules.lock_teams = locked;
        self.lobby_rules.lock_teams = locked;
        if self.is_host {
            if changed && self.reset_human_ready_states() {
                self.broadcast_roster_update();
            }
            self.broadcast_lobby_rules();
        }
    }

    /// Host-only: updates the room's maximum player capacity (`2..=10`) and broadcasts it to all
    /// connected guests so their `Players (N/max)` header stays strictly synced with the Host map.
    pub fn set_host_max_players(&mut self, max_players: u8) {
        if !self.can_edit_lobby() {
            return;
        }
        let clamped = max_players.clamp(2, 10);
        let active_combatants = self
            .roster
            .iter()
            .filter(|entry| !self.is_spectator(entry.player))
            .count();
        if usize::from(clamped) < active_combatants {
            self.status_message = format!(
                "Cannot reduce room capacity to {clamped} with {active_combatants} active players."
            );
            return;
        }
        let changed = self.max_players != clamped || self.lobby_rules.max_players != clamped;
        self.max_players = clamped;
        self.lobby_rules.max_players = clamped;
        self.host_lobby_rules.max_players = clamped;
        self.starts.retain(|_, &mut start| start < clamped);
        if let Ok(mut st) = self.host_accept_state.lock() {
            st.max_players = clamped;
        }
        if self.is_host {
            if changed {
                if self.reset_human_ready_states() {
                    self.broadcast_roster_update();
                } else {
                    self.broadcast_setup();
                }
            }
            self.broadcast_lobby_rules();
            self.refresh_host_lobby_announcement();
        }
    }

    /// Closes any active hosted multiplayer room (or leaves a joined room), tearing down QUIC
    /// links, Host accept loops, LAN/Nostr broadcasters, and resetting local battleroom state.
    pub fn close_room(&mut self) {
        self.disconnect_p2p();
        self.room_password.0.clear();
        self.last_joined_ticket_rw1 = None;
        self.last_joined_room_code = None;
        self.status_message = String::from("Closed multiplayer room.");
    }

    /// Requests changing the local player's alliance team in the pre-launch multiplayer battleroom.
    ///
    /// Hosts apply the team change immediately and broadcast [`NetMessage::PeerRosterUpdate`];
    /// Guests transmit [`NetMessage::RequestTeamChange`] to the Host (rejected if a match is
    /// active, `lock_teams` is enabled, or the local player is a Spectator).
    ///
    /// # Errors
    /// Returns an error string if the team change is disallowed or the Host control channel is unavailable.
    pub fn request_team_change(&mut self, team: TeamId) -> Result<(), String> {
        if self.match_active || self.pending_match_launch.is_some() {
            return Err(String::from("cannot change teams while match is active"));
        }
        if !self.is_host && self.lobby_rules.lock_teams {
            return Err(String::from("teams are locked by the Host"));
        }
        if self.spectators.contains(&self.local_player_slot) {
            return Err(String::from("spectators cannot switch teams"));
        }
        let max_t = self.max_players.clamp(2, 10);
        if team.0 >= max_t {
            return Err(format!("team {} out of range (0..{max_t})", team.0));
        }
        if self.is_host {
            let mut team_changed = false;
            if let Some(entry) = self
                .roster
                .iter_mut()
                .find(|p| p.player == self.local_player_slot)
                && entry.team != team.0
            {
                entry.team = team.0;
                team_changed = true;
            }
            if team_changed {
                let _ = self.reset_human_ready_states();
            }
            self.sync_peers_from_roster();
            self.broadcast_roster_update();
            return Ok(());
        }
        let host_link = self
            .active_links
            .get(&PlayerId(0))
            .ok_or_else(|| String::from("not connected to Host"))?;
        host_link
            .control_tx
            .send(NetMessage::RequestTeamChange { team })
            .map_err(|_| String::from("Host control stream closed"))?;
        Ok(())
    }

    /// Sends a typed in-game chat message (`All` or `Team`-only) over the reliable QUIC control
    /// stream via [`NetMessage::InGameChat`].
    ///
    /// Spectator `team_only` chat is strictly routed to spectators only (`SPECTATOR_CHAT_TEAM`)
    /// so spectator remarks never leak into a combatant team's private channel!
    pub fn send_in_game_chat(&mut self, team: TeamId, team_only: bool, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let body = truncate_utf8_bytes(trimmed, MAX_CHAT_TEXT_BYTES);
        let sender_name = truncate_utf8_bytes(&self.callsign, MAX_CHAT_SENDER_BYTES);
        let local_is_spectator = self.spectators.contains(&self.local_player_slot);
        let effective_team = if team_only && local_is_spectator {
            SPECTATOR_CHAT_TEAM
        } else {
            team
        };
        let msg = NetMessage::InGameChat {
            sender_name,
            team: effective_team,
            team_only,
            text: body,
        };
        if self.is_host && team_only {
            for (&slot, link) in &self.active_links {
                let recipient_is_spectator = self.spectators.contains(&slot);
                if local_is_spectator {
                    if recipient_is_spectator {
                        let _ = link.control_tx.send(msg.clone());
                    }
                } else {
                    let on_same_team = !recipient_is_spectator
                        && self
                            .roster
                            .iter()
                            .any(|p| p.player == slot && TeamId(p.team) == effective_team);
                    if on_same_team {
                        let _ = link.control_tx.send(msg.clone());
                    }
                }
            }
        } else {
            for link in self.active_links.values() {
                let _ = link.control_tx.send(msg.clone());
            }
        }
    }

    /// Drains incoming typed in-game chat messages `(sender, team, team_only, text)` received via
    /// [`NetMessage::InGameChat`].
    pub fn drain_in_game_chat(&mut self) -> Vec<(String, TeamId, bool, String)> {
        std::mem::take(&mut self.incoming_typed_in_game_chats)
    }

    /// Host-only: kicks `target` from the multiplayer battleroom or live match, delivering
    /// [`NetMessage::KickPlayer`] before closing the peer's QUIC link and updating all remaining peers.
    ///
    /// When `self.match_active == true`, routes cleanly through [`Self::drop_offline_player_at_tick`]
    /// (adding `target_peer` to `permanently_dropped_peers`, removing `target` from `LockstepSession`,
    /// and flagging a follow-up `StateResyncEpoch` broadcast) so surviving players NEVER deadlock!
    pub fn kick_player(&mut self, target: PlayerId, reason: &str) {
        if !self.is_host || target == self.local_player_slot {
            return;
        }
        if self.lobby_ai_slots.contains_key(&target) {
            let _ = self.remove_lobby_ai(target);
            return;
        }
        let clean_reason = if reason.trim().is_empty() {
            String::from("Kicked by host")
        } else {
            truncate_utf8_bytes(reason.trim(), MAX_KICK_REASON_BYTES)
        };
        let kick_msg = NetMessage::KickPlayer {
            target_player: target,
            reason: clean_reason.clone(),
        };

        let target_peer = self
            .roster
            .iter()
            .find(|p| p.player == target)
            .map(|p| p.peer_id);

        if let Some(link) = self.active_links.remove(&target) {
            self.flush_and_close_kicked_link(link, kick_msg.clone());
        }

        if self.match_active {
            self.peer_chat_timestamps.remove(&target);
            self.spectators.remove(&target);
            self.resync_eligible_players.remove(&target);
            let effective_tick = self
                .lockstep_session
                .as_ref()
                .map_or(Tick::ZERO, LockstepSession::current_tick);
            // Route active-match kick through `drop_offline_player_at_tick` so `LockstepSession`
            // immediately drops `target`, `permanently_dropped_peers` blocks reconnects, and all
            // surviving peers receive `PeerDisconnectedAtTick` + `PeerRosterUpdate`.
            let dropped =
                self.drop_offline_player_at_tick(target, effective_tick, clean_reason.clone());
            if let Ok(mut st) = self.host_accept_state.lock() {
                st.active_slots.remove(&target);
                if let Some(pid) = target_peer {
                    st.slot_assignments.remove(&pid);
                    st.permanently_dropped_peers.insert(pid);
                    st.banned_peers
                        .insert(pid, Instant::now() + KICK_BAN_DURATION);
                }
            }
            if !dropped {
                self.pending_resync_requests
                    .retain(|(pid, _, _)| *pid != target);
                self.roster.retain(|entry| entry.player != target);
                self.sync_peers_from_roster();
                self.broadcast_roster_update();
            }
            for link in self.active_links.values() {
                let _ = link.control_tx.send(kick_msg.clone());
            }
            if self.active_links.is_empty() && self.offline_roster_players().is_empty() {
                // Host kicked the last remote human Guest (none online and none offline awaiting
                // reconnect): transition cleanly to local execution (solo or vs AI) without
                // triggering the remote-disconnect soft-lock!
                self.pending_host_all_guests_kicked = true;
                self.finish_lockstep();
                self.disconnected_reason = None;
            } else {
                self.pending_kick_resync = true;
            }
            self.status_message = format!("Kicked player P{} ({clean_reason}).", target.0 + 1);
            return;
        }

        if let Ok(mut st) = self.host_accept_state.lock() {
            st.active_slots.remove(&target);
            if let Some(pid) = target_peer {
                st.slot_assignments.remove(&pid);
                st.banned_peers
                    .insert(pid, Instant::now() + KICK_BAN_DURATION);
            }
        }
        self.peer_chat_timestamps.remove(&target);
        self.spectators.remove(&target);
        let removed_color = self.remove_mp_player_color(target);
        self.resync_eligible_players.remove(&target);
        self.awaiting_resync_players.remove(&target);
        let removed_override = self.remove_mp_player_starting_unit(target);
        self.pending_resync_requests
            .retain(|(pid, _, _)| *pid != target);
        self.roster.retain(|entry| entry.player != target);
        self.sync_peers_from_roster();

        for link in self.active_links.values() {
            let _ = link.control_tx.send(kick_msg.clone());
        }
        self.rebuild_pre_launch_lockstep_session();
        self.broadcast_roster_update();
        if removed_override || removed_color {
            self.broadcast_lobby_rules();
        }
        self.refresh_host_lobby_announcement();
        self.status_message = format!("Kicked player P{} ({clean_reason}).", target.0 + 1);
    }

    fn flush_and_close_kicked_link(&self, link: ActiveP2pLink, kick_msg: NetMessage) {
        let _ = link.control_tx.send(kick_msg);
        // Keep the entire `ActiveP2pLink` (including `turn_tx` & `relayed_turn_tx`) alive briefly
        // so the send pump flushes `KickPlayer` over QUIC instead of seeing a closed `out_rx`
        // channel and closing the connection before `send_control` completes!
        if let Some(rt) = &self.runtime {
            rt.spawn(async move {
                let held_link = link;
                tokio::time::sleep(Duration::from_millis(80)).await;
                let _ = held_link.shutdown_tx.send(true);
                held_link.conn.close("kicked by host");
                drop(held_link);
            });
        } else {
            let _ = link.shutdown_tx.send(true);
            link.conn.close("kicked by host");
        }
    }

    fn reset_guest_lobby_after_host_disconnect(&mut self) {
        self.local_player_slot = PlayerId(0);
        self.room_locked = false;
        self.starts.clear();
        self.spectators.clear();
        self.lobby_ai_slots.clear();
        self.clear_mp_player_colors();
        self.clear_mp_player_starting_units();
        self.lobby_rules = self.host_lobby_rules.clone();
        self.max_players = self.lobby_rules.max_players.clamp(2, 10);
        self.sync_mp_player_starting_units_from_rules();
        self.active_lobby_map_id = None;
        self.active_lobby_map_hash = None;
        self.active_lobby_fog_mode = None;
        self.active_lobby_seed = None;
        self.last_joined_ticket_rw1 = None;
        self.last_joined_room_code = None;
        self.lockstep_session = None;
        self.pending_match_launch = None;
        self.roster = vec![LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: self.local_peer,
            player_name: format!("{} (Local)", self.callsign),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        }];
    }

    /// Returns `true` if `peer` is currently under an active temporary kick ban (`60 s`).
    #[must_use]
    pub fn is_peer_kick_banned(&self, peer: PeerId) -> bool {
        let now = Instant::now();
        self.host_accept_state
            .lock()
            .ok()
            .and_then(|st| st.banned_peers.get(&peer).copied())
            .is_some_and(|until| until > now)
    }

    /// Clears all temporary kick bans on the Host (e.g., when resetting or reopening a room).
    pub fn clear_kick_bans(&mut self) {
        if let Ok(mut st) = self.host_accept_state.lock() {
            st.banned_peers.clear();
        }
    }

    /// Checks and updates the Host sliding-window anti-spam limiter for `from_player`.
    /// Returns `true` if the chat message is allowed, or `false` if throttled.
    pub fn allow_peer_chat_message(&mut self, from_player: PlayerId, now: Instant) -> bool {
        if !self.is_host || from_player == self.local_player_slot {
            return true;
        }
        let history = self.peer_chat_timestamps.entry(from_player).or_default();
        while let Some(&oldest) = history.front() {
            if now.saturating_duration_since(oldest) >= CHAT_RATE_LIMIT_WINDOW {
                let _ = history.pop_front();
            } else {
                break;
            }
        }
        if history.len() >= CHAT_RATE_LIMIT_MAX_MSGS {
            self.status_message = format!(
                "Anti-spam: Too many chat messages from P{} (throttled).",
                from_player.0 + 1
            );
            return false;
        }
        history.push_back(now);
        true
    }

    /// Consumes and returns `true` when an active-match [`Self::kick_player`] requires Host's
    /// `MatchRunner` to broadcast an aligned `StateResyncEpoch` to surviving peers.
    pub fn take_pending_kick_resync(&mut self) -> bool {
        std::mem::replace(&mut self.pending_kick_resync, false)
    }

    /// Consumes and returns `true` when Host kicked the last connected remote human Guest
    /// mid-match so `MatchRunner` clears `was_p2p_connected` instead of soft-locking.
    pub fn take_pending_host_all_guests_kicked(&mut self) -> bool {
        std::mem::replace(&mut self.pending_host_all_guests_kicked, false)
    }

    /// Pops any pending bilateral lockstep [`DesyncReport`] detected locally or received from a
    /// peer via [`NetMessage::DesyncAlert`].
    #[must_use]
    pub fn take_pending_desync_report(&mut self) -> Option<DesyncReport> {
        self.pending_desync_report.take()
    }

    #[cfg(test)]
    pub(crate) fn set_test_desync_report(&mut self, report: DesyncReport) {
        self.pending_desync_report = Some(report);
    }

    #[cfg(test)]
    pub(crate) const fn set_test_host_all_guests_kicked(&mut self, kicked: bool) {
        self.pending_host_all_guests_kicked = kicked;
    }

    fn record_and_broadcast_desync(&mut self, report: DesyncReport, broadcast: bool) {
        self.status_message = format!(
            "DESYNC DETECTED at tick {} (subsystems: {:?})",
            report.tick.0, report.diverged_subsystems
        );
        if self.pending_desync_report.is_none() {
            self.pending_desync_report = Some(report.clone());
        }
        if broadcast {
            let alert = NetMessage::DesyncAlert(report);
            for link in self.active_links.values() {
                let _ = link.control_tx.send(alert.clone());
            }
        }
    }

    /// Returns human-readable labels (e.g. `"P2"`) for peers whose lockstep turn for `tick`
    /// has not yet arrived (used for `"Waiting for P#..."` stall diagnostics before QUIC timeout).
    #[must_use]
    pub fn missing_lockstep_peer_labels(&self, tick: Tick) -> Vec<String> {
        let Some(session) = &self.lockstep_session else {
            return Vec::new();
        };
        session
            .missing_players_for_tick(tick)
            .into_iter()
            .filter(|&pid| pid != self.local_player_slot)
            .map(|pid| format!("P{}", pid.0 + 1))
            .collect()
    }

    /// Consumes and returns the kick reason if the Host kicked this client from a room.
    #[must_use]
    pub fn take_kicked_reason(&mut self) -> Option<String> {
        self.kicked_reason.take()
    }

    /// Sets Observer/Spectator state for `player` and synchronizes via [`NetMessage::SetSpectator`].
    ///
    /// Hosts may toggle any non-AI player in the pre-launch roster; Guests may toggle only their
    /// own slot before match start when `lock_teams` is `false`. Strictly rejected while
    /// `self.match_active == true` to prevent mid-match team-chat eavesdropping!
    pub fn set_spectator(&mut self, player: PlayerId, spectator: bool) {
        if self.match_active || self.pending_match_launch.is_some() || self.is_lobby_ai(player) {
            return;
        }
        if !self.is_host && (player != self.local_player_slot || self.lobby_rules.lock_teams) {
            return;
        }
        if !self.roster.iter().any(|p| p.player == player) {
            return;
        }
        if !self.is_host && self.is_p2p_connected() {
            if let Some(host) = self.active_links.get(&PlayerId(0)) {
                let _ = host
                    .control_tx
                    .send(NetMessage::SetSpectator { player, spectator });
            }
            return;
        }
        let changed = if spectator {
            self.spectators.insert(player)
        } else {
            self.spectators.remove(&player)
        };
        if changed && self.is_host {
            self.starts.remove(&player);
            let removed_override = spectator && self.remove_mp_player_starting_unit(player);
            self.reset_human_ready_states();
            self.broadcast_roster_update();
            if removed_override {
                self.broadcast_lobby_rules();
            }
        }
        let msg = NetMessage::SetSpectator { player, spectator };
        for link in self.active_links.values() {
            let _ = link.control_tx.send(msg.clone());
        }
    }

    /// Returns `true` if `player` is currently configured as an Observer/Spectator.
    #[must_use]
    pub fn is_spectator(&self, player: PlayerId) -> bool {
        self.spectators.contains(&player)
    }

    /// Returns the full set of player slots currently marked as Observer/Spectator.
    #[must_use]
    pub const fn spectators(&self) -> &BTreeSet<PlayerId> {
        &self.spectators
    }

    /// Host-only: adds a new native AI opponent slot to the multiplayer battleroom (`+New AI`),
    /// reserving the slot atomically under `host_accept_state` against concurrent incoming human
    /// QUIC handshakes and syncing via [`NetMessage::PeerRosterUpdate`].
    pub fn add_lobby_ai(&mut self) -> Option<PlayerId> {
        if !self.is_host || self.match_active || self.hosting_in_progress {
            return None;
        }
        let max_p = self.max_players.clamp(2, 10);
        let difficulty = AiDifficulty::Medium;
        let mut chosen: Option<PlayerId> = None;
        if let Ok(mut st) = self.host_accept_state.lock() {
            for slot_num in 1..max_p {
                let candidate = PlayerId(slot_num);
                let occupied_in_roster = self.roster.iter().any(|p| p.player == candidate);
                let occupied_in_accept = st.active_slots.contains_key(&candidate)
                    || st.slot_assignments.values().any(|&v| v == candidate);
                if !occupied_in_roster && !occupied_in_accept {
                    st.active_slots.insert(candidate, None);
                    chosen = Some(candidate);
                    break;
                }
            }
        }
        let player = chosen?;
        self.lobby_ai_slots.insert(player, difficulty);
        self.roster.push(LobbyPeerEntry {
            player,
            peer_id: PeerId::default(),
            player_name: format!("Computer {} ({})", player.0 + 1, difficulty.label()),
            team: player.0 % 2,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: Some(lobby_ai_diff_to_code(difficulty)),
        });
        self.roster.sort_by_key(|p| p.player);
        let _ = self.reset_human_ready_states();
        self.sync_peers_from_roster();
        self.rebuild_pre_launch_lockstep_session();
        self.broadcast_roster_update();
        self.refresh_host_lobby_announcement();
        self.status_message = format!("Added computer slot P{} to lobby.", player.0 + 1);
        Some(player)
    }

    /// Host-only: removes a previously added AI slot from the multiplayer battleroom.
    pub fn remove_lobby_ai(&mut self, player: PlayerId) -> bool {
        if !self.is_host || self.match_active {
            return false;
        }
        if self.lobby_ai_slots.remove(&player).is_none() {
            return false;
        }
        if let Ok(mut st) = self.host_accept_state.lock() {
            st.active_slots.remove(&player);
        }
        self.spectators.remove(&player);
        let removed_color = self.remove_mp_player_color(player);
        let removed_override = self.remove_mp_player_starting_unit(player);
        self.pending_ai_turn_commands.remove(&player);
        self.ai_turn_seq.remove(&player);
        self.roster.retain(|p| p.player != player);
        let _ = self.reset_human_ready_states();
        self.sync_peers_from_roster();
        self.rebuild_pre_launch_lockstep_session();
        self.broadcast_roster_update();
        if removed_override || removed_color {
            self.broadcast_lobby_rules();
        }
        self.refresh_host_lobby_announcement();
        self.status_message = format!("Removed computer slot P{} from lobby.", player.0 + 1);
        true
    }

    /// Host-only: updates the [`AiDifficulty`] tier of a multiplayer battleroom AI slot.
    pub fn set_lobby_ai_difficulty(&mut self, player: PlayerId, difficulty: AiDifficulty) -> bool {
        if !self.is_host || self.match_active || !self.lobby_ai_slots.contains_key(&player) {
            return false;
        }
        let prev_diff = self.lobby_ai_slots.insert(player, difficulty);
        if let Some(entry) = self.roster.iter_mut().find(|p| p.player == player) {
            entry.peer_id = PeerId::default();
            entry.player_name = format!("Computer {} ({})", player.0 + 1, difficulty.label());
            entry.ai_difficulty = Some(lobby_ai_diff_to_code(difficulty));
        }
        if prev_diff != Some(difficulty) {
            let _ = self.reset_human_ready_states();
        }
        self.sync_peers_from_roster();
        self.broadcast_roster_update();
        true
    }

    /// Returns `true` if `player` is an AI slot inside the multiplayer lobby roster.
    #[must_use]
    pub fn is_lobby_ai(&self, player: PlayerId) -> bool {
        self.lobby_ai_slots.contains_key(&player)
            || self.roster.iter().any(|p| p.player == player && p.is_ai())
    }

    /// Returns the [`AiDifficulty`] for an AI slot in the multiplayer lobby roster, if any.
    #[must_use]
    pub fn lobby_ai_difficulty(&self, player: PlayerId) -> Option<AiDifficulty> {
        self.lobby_ai_slots.get(&player).copied().or_else(|| {
            self.roster
                .iter()
                .find(|p| p.player == player)
                .and_then(|p| p.ai_difficulty.and_then(lobby_ai_diff_from_code))
        })
    }

    fn reset_transient_match_state_for_battleroom(&mut self) {
        self.launch_epoch = self
            .lockstep_session
            .as_ref()
            .map_or(self.launch_epoch, LockstepSession::resync_epoch)
            .saturating_add(1);
        self.pending_match_launch = None;
        self.active_lobby_seed = None;
        self.set_match_active(false);
        self.awaiting_peer_resync = false;
        self.pending_state_resync = None;
        self.buffered_resync_turns.clear();
        self.incoming_typed_in_game_chats.clear();
        self.pending_dropped_players.clear();
        self.resync_eligible_players.clear();
        self.awaiting_resync_players.clear();
        self.last_resync_request_at.clear();
        self.pending_resync_requests.clear();
        self.pending_ai_turn_commands.clear();
        self.ai_turn_seq.clear();
        self.pending_kick_resync = false;
        self.pending_host_all_guests_kicked = false;
        self.pending_desync_report = None;
        self.disconnected_reason = None;
        self.reconnect_in_progress = false;
        self.peer_chat_timestamps.clear();

        if self.is_host {
            // Prune offline Match-1 human ghosts & permanently_dropped_peers so dropped Match-1
            // peers can rejoin fresh Match-2 battlerooms cleanly!
            self.roster.retain(|entry| {
                entry.player == self.local_player_slot
                    || entry.is_ai()
                    || (entry.connected && self.active_links.contains_key(&entry.player))
            });
            for link in self.active_links.values_mut() {
                link.resync_eligible = false;
            }
            if let Ok(mut st) = self.host_accept_state.lock() {
                st.permanently_dropped_peers.clear();
                st.match_active = false;
                let live_players: BTreeSet<PlayerId> = self
                    .active_links
                    .keys()
                    .copied()
                    .chain(self.lobby_ai_slots.keys().copied())
                    .collect();
                let live_peers: BTreeSet<PeerId> =
                    self.active_links.values().map(|l| l.remote_peer).collect();
                st.active_slots.retain(|pid, _| live_players.contains(pid));
                st.slot_assignments
                    .retain(|peer, _| live_peers.contains(peer));
            }
        } else {
            self.roster.retain(|entry| entry.connected || entry.is_ai());
        }
        self.spectators
            .retain(|pid| self.roster.iter().any(|e| e.player == *pid));
        self.mp_player_colors
            .retain(|pid, _| self.roster.iter().any(|e| e.player == *pid));
        self.lobby_rules
            .player_colors
            .retain(|pid, _| self.roster.iter().any(|e| e.player == *pid));
        self.host_lobby_rules
            .player_colors
            .retain(|pid, _| self.roster.iter().any(|e| e.player == *pid));
        self.mp_player_starting_units
            .retain(|pid, _| self.roster.iter().any(|e| e.player == *pid));
        self.lobby_rules
            .player_starting_units
            .retain(|&slot, _| self.roster.iter().any(|e| e.player.0 == slot));
        self.host_lobby_rules
            .player_starting_units
            .retain(|&slot, _| self.roster.iter().any(|e| e.player.0 == slot));
        for entry in &mut self.roster {
            if !entry.is_ai() {
                entry.ready = false;
            }
        }
        self.sync_peers_from_roster();
        self.rebuild_pre_launch_lockstep_session();
    }

    /// Host-only: returns all connected peers from a finished or aborted match back to the
    /// multiplayer battleroom via [`NetMessage::ReturnToBattleroom`], clearing all transient
    /// Match-1 session state, offline roster ghosts, and `permanently_dropped_peers`.
    pub fn send_return_to_battleroom(&mut self) {
        if !self.is_host || !self.match_active {
            return;
        }
        self.reset_transient_match_state_for_battleroom();
        self.reset_human_ready_states();
        for link in self.active_links.values() {
            let _ = link.control_tx.send(NetMessage::ReturnToBattleroom);
        }
        self.broadcast_roster_update();
        self.broadcast_lobby_rules();
        self.broadcast_spectator_states();
        self.refresh_host_lobby_announcement();
        self.pending_return_to_battleroom = true;
        self.status_message = String::from("Returned lobby to battleroom.");
    }

    /// Consumes and returns `true` when [`NetMessage::ReturnToBattleroom`] was triggered or received.
    pub fn take_return_to_battleroom(&mut self) -> bool {
        std::mem::replace(&mut self.pending_return_to_battleroom, false)
    }

    fn rebuild_pre_launch_lockstep_session(&mut self) {
        let connected_humans = self
            .roster
            .iter()
            .filter(|p| p.connected && !p.is_ai())
            .count();
        if connected_humans >= 2 {
            let all_lockstep_ids = self.lockstep_roster_player_ids();
            let mut session = LockstepSession::new(self.local_player_slot, all_lockstep_ids);
            session.bootstrap_initial_turns();
            self.lockstep_session = Some(session);
        } else {
            self.lockstep_session = None;
        }
    }

    /// Returns `true` when every connected peer in `self.roster` has marked Ready.
    #[must_use]
    pub fn all_peers_ready(&self) -> bool {
        self.roster.iter().filter(|e| e.connected).all(|e| e.ready)
    }

    /// Starts non-blocking dual-stack `QuicP2pEndpoint::bind_dual_stack_with_stun` + RFC 5389
    /// STUN probe on the background Tokio runtime so opening the Lobby or clicking Host/Join
    /// NEVER freezes the `144 Hz` UI thread.
    pub fn warm_quic_endpoint_async(&mut self) {
        if self.endpoint.is_some() || self.endpoint_binding_in_progress {
            return;
        }
        let Some(rt) = self.runtime.clone() else {
            return;
        };
        self.endpoint_binding_in_progress = true;
        let local_peer = self.local_peer;
        let keypair = self.keypair.clone();
        let stun_enabled = self.stun_enabled;
        let inbox = Arc::clone(&self.inbox);
        rt.spawn(async move {
            let bind_res = async {
                let identity = build_peer_identity(local_peer, keypair.as_ref())?;
                let stun_timeout = Duration::from_millis(650).min(DEFAULT_STUN_TIMEOUT);
                let stun_servers: &[&str] = if stun_enabled {
                    &DEFAULT_STUN_SERVERS
                } else {
                    &[]
                };
                let (ep, punch_sock) = QuicP2pEndpoint::bind_dual_stack_with_stun_and_punch_socket(
                    0,
                    identity,
                    stun_servers,
                    stun_timeout,
                )
                .await
                .map_err(|e| e.to_string())?;
                Ok::<(Arc<QuicP2pEndpoint>, Option<Arc<StdUdpSocket>>), String>((
                    Arc::new(ep),
                    punch_sock,
                ))
            }
            .await;
            if let Ok(mut guard) = inbox.lock() {
                guard.endpoint_bound = Some(bind_res);
            }
        });
    }

    /// Drops an idle endpoint lacking a STUN reflexive address so the next Host/Join re-probes
    /// RFC 5389 STUN (e.g. when WAN comes online after startup).
    pub fn refresh_stun_if_missing(&mut self) {
        if self.stun_enabled
            && self.discovered_public_addr.is_none()
            && self.active_links.is_empty()
            && self.host_shutdown.is_none()
            && !self.endpoint_binding_in_progress
        {
            self.endpoint = None;
            self.punch_socket = None;
        }
    }

    /// Returns `true` when the background Host QUIC accept loop / LAN broadcaster is running.
    #[must_use]
    pub const fn has_active_host_loop(&self) -> bool {
        self.host_shutdown.is_some()
    }

    /// Drains permanent player drop notices received from the Host via `PeerDisconnectedAtTick`.
    pub fn take_pending_dropped_players(&mut self) -> Vec<(PlayerId, Tick, String)> {
        std::mem::take(&mut self.pending_dropped_players)
    }

    /// Updates `self.match_active` and synchronizes the shared Host accept gate atomically so
    /// mid-match unknown late-joiners are strictly rejected the instant a match begins, and
    /// pauses/resumes live LAN/Nostr lobby announcements accordingly (publishing a best-effort
    /// NIP-33 `player_count = 0` tombstone when a Nostr room enters an active match, `[M-8]`).
    pub fn set_match_active(&mut self, active: bool) {
        let entering_match = active && !self.match_active;
        if !active {
            self.controls = MatchControls::default();
            self.awaiting_resync_players.clear();
        }
        self.match_active = active;
        if let Ok(mut st) = self.host_accept_state.lock() {
            st.match_active = active;
        }
        if entering_match {
            self.publish_nostr_lobby_tombstone();
        }
        self.refresh_host_lobby_announcement();
    }

    /// Best-effort async NIP-33 `kind 30720` tombstone (`player_count = 0`) so closed or
    /// already-started Nostr lobbies vanish immediately instead of lingering for 4 minutes (`[M-8]`).
    fn publish_nostr_lobby_tombstone(&self) {
        if !self.is_host || self.transport_config.mode != P2pMode::NostrP2p {
            return;
        }
        let (Some(rt), Some(ep), Some(kp), Some((map_id, map_name, biome, map_hash))) = (
            &self.runtime,
            &self.endpoint,
            &self.keypair,
            &self.host_map_meta,
        ) else {
            return;
        };
        let relays = self.transport_config.nostr_relays.clone();
        if relays.is_empty() {
            return;
        }
        let Ok(mut ann) = ep.create_lobby_announcement(
            &self.transport_config,
            self.host_room_code.clone(),
            format_lobby_room_name(&self.callsign, map_name),
            self.callsign.clone(),
            map_id.clone(),
            *biome,
            self.host_fog_mode,
            0,
            self.max_players,
            *map_hash,
            self.last_local_mod_hash,
        ) else {
            return;
        };
        let ts = current_unix_secs();
        ann.timestamp_unix_s = ts;
        let Ok(ev) = sign_lobby_announcement(kp, &ann, ts) else {
            return;
        };
        rt.spawn(async move {
            let pool = NostrRelayPool::new(relays);
            let _ = pool.publish_event(&ev, Duration::from_secs(2)).await;
        });
    }

    /// Returns offline (or mid-match `awaiting_resync`) remote human players currently tracked
    /// in `self.roster` (`[H-6]`).
    #[must_use]
    pub fn offline_roster_players(&self) -> Vec<(PlayerId, String)> {
        self.roster
            .iter()
            .filter(|entry| {
                entry.player != self.local_player_slot
                    && (!entry.connected || self.awaiting_resync_players.contains(&entry.player))
                    && !entry.is_ai()
            })
            .map(|entry| (entry.player, entry.player_name.clone()))
            .collect()
    }

    /// Returns offline (or `awaiting_resync`) remote human players among `players` according to
    /// the current synchronized `self.roster`.
    #[must_use]
    pub fn offline_roster_players_for(&self, players: &[PlayerId]) -> Vec<(PlayerId, String)> {
        self.roster
            .iter()
            .filter(|entry| {
                entry.player != self.local_player_slot
                    && players.contains(&entry.player)
                    && (!entry.connected || self.awaiting_resync_players.contains(&entry.player))
                    && !entry.is_ai()
            })
            .map(|entry| (entry.player, entry.player_name.clone()))
            .collect()
    }

    /// Returns all currently connected active lockstep player IDs (connected humans + lobby AI
    /// slots, sorted & deduplicated, always including the local player slot).
    #[must_use]
    pub fn lockstep_roster_player_ids(&self) -> Vec<PlayerId> {
        let mut ids: Vec<PlayerId> = self
            .roster
            .iter()
            .filter(|entry| entry.connected || entry.is_ai())
            .map(|entry| entry.player)
            .collect();
        if !ids.contains(&self.local_player_slot) {
            ids.push(self.local_player_slot);
        }
        ids.sort();
        ids.dedup();
        ids
    }

    /// Returns all currently connected active player IDs (connected humans + lobby AI slots,
    /// sorted & deduplicated, including local) so Host drop/resync preserves MP AI lockstep slots.
    #[must_use]
    pub fn active_connected_player_ids(&self) -> Vec<PlayerId> {
        self.lockstep_roster_player_ids()
    }

    /// Returns the local QUIC endpoint's pinned TLS certificate fingerprint if bound.
    #[must_use]
    pub fn cert_fingerprint(&self) -> Option<[u8; 32]> {
        self.endpoint
            .as_ref()
            .map(|ep| ep.identity().cert_fingerprint())
    }

    fn ensure_quic_endpoint(&mut self) -> Result<Arc<QuicP2pEndpoint>, String> {
        if let Some(ep) = &self.endpoint {
            return Ok(Arc::clone(ep));
        }
        let rt = self
            .runtime
            .as_ref()
            .ok_or_else(|| String::from("P2P async runtime unavailable"))?;
        let identity = build_peer_identity(self.local_peer, self.keypair.as_ref())?;
        let stun_timeout = Duration::from_millis(650).min(DEFAULT_STUN_TIMEOUT);
        let stun_servers: &[&str] = if self.stun_enabled {
            &DEFAULT_STUN_SERVERS
        } else {
            &[]
        };
        let (ep, punch_sock) = rt
            .block_on(async {
                QuicP2pEndpoint::bind_dual_stack_with_stun_and_punch_socket(
                    0,
                    identity,
                    stun_servers,
                    stun_timeout,
                )
                .await
            })
            .map_err(|e| e.to_string())?;
        self.discovered_public_addr = ep.public_addr();
        let arc_ep = Arc::new(ep);
        self.endpoint = Some(Arc::clone(&arc_ep));
        self.punch_socket = punch_sock;
        Ok(arc_ep)
    }

    /// Returns the actual bound QUIC socket address if this peer has initialized its P2P endpoint.
    #[must_use]
    pub fn bound_quic_addr(&self) -> Option<SocketAddr> {
        self.endpoint.as_ref().map(|ep| ep.local_addr())
    }

    /// Returns the STUN-discovered public reflexive address if available (`None` on LAN/offline).
    #[must_use]
    pub const fn public_addr(&self) -> Option<SocketAddr> {
        self.discovered_public_addr
    }

    /// Returns `true` when at least one authenticated direct QUIC P2P peer connection is active.
    #[must_use]
    pub fn is_p2p_connected(&self) -> bool {
        !self.active_links.is_empty()
    }

    /// Returns the number of currently connected remote QUIC peers (`0..=9`).
    #[must_use]
    pub fn connected_peer_count(&self) -> usize {
        self.active_links.len()
    }

    /// Returns `true` when this guest client can trigger a 1-click mid-match QUIC reconnect.
    #[must_use]
    pub fn can_reconnect_mid_match(&self) -> bool {
        !self.is_host
            && self.last_joined_ticket_rw1.is_some()
            && !self.is_p2p_connected()
            && !self.reconnect_in_progress
    }

    /// Pops any pending disconnect diagnostic raised when a remote peer closed its QUIC link.
    #[must_use]
    pub fn take_disconnect_reason(&mut self) -> Option<String> {
        self.disconnected_reason.take()
    }

    /// Non-destructively peeks any pending match launch trigger (`P1-30`), retaining it until
    /// a complete consistent roster arrives and launch succeeds (or is cleared/superseded).
    #[must_use]
    pub fn peek_pending_match_launch(&self) -> Option<(Option<String>, Option<u64>)> {
        self.pending_match_launch
            .as_ref()
            .map(|p| (p.map_id.clone(), p.seed))
    }

    /// Clears any retained pending match launch trigger (on successful launch, disconnect,
    /// or returning to lobby) (`P1-30`).
    pub fn clear_pending_match_launch(&mut self) {
        self.pending_match_launch = None;
    }

    /// Pops any pending match launch trigger received from async join completion or Host `StartMatch`.
    #[must_use]
    pub fn take_pending_match_launch(&mut self) -> Option<(Option<String>, Option<u64>)> {
        self.pending_match_launch.take().map(|p| (p.map_id, p.seed))
    }

    /// Drains validated Host-side mid-match [`NetMessage::AuthenticatedReconnectRequest`] entries
    /// awaiting [`NetMessage::StateResyncEpoch`].
    pub fn take_pending_resync_requests(&mut self) -> Vec<(PlayerId, PeerId, String)> {
        std::mem::take(&mut self.pending_resync_requests)
    }

    /// Pops an incoming Client-side [`IncomingStateResync`] received from the Host after reconnect.
    #[must_use]
    pub fn take_pending_state_resync(&mut self) -> Option<IncomingStateResync> {
        self.pending_state_resync.take()
    }

    /// Returns the authoritative [`MatchRulesSync`] for the active multiplayer lobby.
    #[must_use]
    pub const fn lobby_rules(&self) -> &MatchRulesSync {
        &self.lobby_rules
    }

    /// Updates the Host's authoritative [`MatchRulesSync`] and broadcasts
    /// [`NetMessage::LobbyRulesSync`] to all connected guests when hosting.
    pub fn set_lobby_rules(&mut self, mut rules: MatchRulesSync) {
        rules.nukes_enabled = crate::state::effective_nukes(rules.nukes_enabled, rules.mode_rules);
        if !self.can_edit_lobby() {
            return;
        }
        let max_mp = u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap_or(10);
        let active_combatants = u8::try_from(
            self.roster
                .iter()
                .filter(|entry| !self.is_spectator(entry.player))
                .count(),
        )
        .unwrap_or(max_mp);
        rules.max_players = rules.max_players.clamp(active_combatants.max(2), max_mp);
        rules.player_colors.retain(|pid, col| {
            usize::from(pid.0) < MAX_MULTIPLAYER_PLAYERS
                && usize::from(*col) < MAX_PLAYER_COLOR_INDICES
        });

        let changed = self.lobby_rules != rules;
        let capacity_changed = self.max_players != rules.max_players;
        self.max_players = rules.max_players;
        self.starts.retain(|_, &mut start| start < self.max_players);
        if let Ok(mut st) = self.host_accept_state.lock() {
            st.max_players = self.max_players;
        }
        self.host_fog_mode = rules.fog_mode;
        self.mp_player_colors = rules.player_colors.clone();
        self.host_lobby_rules = rules.clone();
        self.lobby_rules = rules;
        self.sync_mp_player_starting_units_from_rules();
        if self.is_host {
            self.active_lobby_fog_mode = Some(self.lobby_rules.fog_mode);
            if changed {
                if self.reset_human_ready_states() {
                    self.broadcast_roster_update();
                } else if capacity_changed {
                    self.broadcast_setup();
                }
            }
            self.broadcast_lobby_rules();
            self.refresh_host_lobby_announcement();
        }
    }

    fn broadcast_lobby_rules(&self) {
        if !self.is_host {
            return;
        }
        let msg = NetMessage::LobbyRulesSync(self.lobby_rules.clone());
        for link in self.active_links.values() {
            let _ = link.control_tx.send(msg.clone());
        }
    }

    /// Clears [`Self::inspected_ticket`] whenever `join_ticket_input` no longer matches the
    /// previously inspected ticket text (prevents stale verification badges after editing input).
    pub fn invalidate_inspected_ticket_if_changed(&mut self) {
        if self.inspected_ticket.is_some()
            && self.inspected_ticket_raw.as_deref() != Some(self.join_ticket_input.trim())
        {
            self.inspected_ticket = None;
            self.inspected_ticket_raw = None;
        }
    }

    fn send_spectator_states_to_link(&self, link: &ActiveP2pLink) {
        for entry in &self.roster {
            if entry.is_ai() {
                continue;
            }
            let _ = link.control_tx.send(NetMessage::SetSpectator {
                player: entry.player,
                spectator: self.spectators.contains(&entry.player),
            });
        }
    }

    fn broadcast_spectator_states(&self) {
        if !self.is_host {
            return;
        }
        for link in self.active_links.values() {
            self.send_spectator_states_to_link(link);
        }
    }

    fn refresh_host_lobby_announcement(&self) {
        let Some(tx) = &self.host_announcement_tx else {
            return;
        };
        if !self.is_host || self.match_active {
            let _ = tx.send_replace(None);
            return;
        }
        let Some(ep) = &self.endpoint else {
            return;
        };
        let Some((map_id, map_name, biome, map_hash)) = &self.host_map_meta else {
            return;
        };
        let live_players = self
            .roster
            .iter()
            .filter(|e| e.connected || e.is_ai())
            .count();
        let player_count = u8::try_from(live_players.max(1)).unwrap_or(1);
        if let Ok(ann) = ep.create_lobby_announcement(
            &self.transport_config,
            self.host_room_code.clone(),
            format_lobby_room_name(&self.callsign, map_name),
            self.callsign.clone(),
            map_id.clone(),
            *biome,
            self.host_fog_mode,
            player_count,
            self.max_players,
            *map_hash,
            self.last_local_mod_hash,
        ) {
            let _ = tx.send_replace(Some(ann));
        }
    }

    /// Broadcasts a reliable [`NetMessage::StartMatch`] signal over all connected QUIC control
    /// streams (preceded by a final `PeerRosterUpdate`, `LobbyRulesSync`, and full
    /// `SetSpectator` states) so every peer (`2..=10`) launches on the exact same `seed`, `map_id`,
    /// authoritative `MatchRulesSync`, spectator set, and live player roster.
    pub fn send_start_match(&mut self, seed: u64, map_id: String) {
        if !self.is_host
            || self.match_active
            || self
                .active_lobby_map_id
                .as_ref()
                .is_some_and(|id| id != &map_id)
        {
            return;
        }
        self.controls = MatchControls::default();
        self.pending_return_to_battleroom = false;
        for link in self.active_links.values() {
            let _ = link
                .control_tx
                .send(NetMessage::LaunchEpoch(self.launch_epoch));
        }
        self.pending_desync_report = None;
        self.pending_kick_resync = false;
        self.pending_host_all_guests_kicked = false;
        // Freeze the seats and roster together before issuing the launch.
        self.roster.retain(|entry| entry.connected);
        self.sync_peers_from_roster();
        self.broadcast_setup();
        self.set_match_active(true);
        self.resync_eligible_players.clear();
        for link in self.active_links.values_mut() {
            link.resync_eligible = false;
        }
        self.broadcast_roster_update();
        self.broadcast_lobby_rules();
        self.broadcast_spectator_states();
        let msg = NetMessage::StartMatch {
            seed,
            map_id,
            rules: self.lobby_rules.clone(),
        };
        for link in self.active_links.values() {
            let _ = link.control_tx.send(msg.clone());
        }
    }

    /// Broadcasts a reliable [`NetMessage::LobbyChat`] message (capped to
    /// `sender_name <= 64 B` and `text <= 512 B`) to all connected lobby peers.
    ///
    /// Rejects chat when idle/disconnected (`UI-014`) so unsent messages never masquerade as sent.
    pub fn send_lobby_chat(&mut self, text: impl Into<String>) {
        let text = text.into();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if !self.can_send_lobby_chat() {
            self.status_message =
                String::from("Not in a room — host or join a room before sending lobby chat.");
            return;
        }
        let body = truncate_utf8_bytes(trimmed, MAX_LOBBY_CHAT_TEXT_BYTES);
        let sender_name = truncate_utf8_bytes(&self.callsign, MAX_LOBBY_CHAT_SENDER_BYTES);
        self.lobby_chat.push((
            format!("{sender_name} (P{})", self.local_player_slot.0 + 1),
            body.clone(),
        ));
        if self.lobby_chat.len() > 32 {
            self.lobby_chat.remove(0);
        }
        let msg = NetMessage::LobbyChat {
            from: self.local_peer,
            sender_name,
            text: body,
        };
        for link in self.active_links.values() {
            let _ = link.control_tx.send(msg.clone());
        }
    }

    /// Ensures the local [`LockstepSession`] is configured for the exact `players` roster plus
    /// any connected Lobby AI slots (`2..=10`), resetting to tick `0` on fresh `StartMatch` while
    /// preserving any already-delivered Tick-0 pre-launch turns from peers that started a frame earlier.
    pub fn ensure_lockstep_session_for_players(&mut self, players: &[PlayerId]) {
        if players.is_empty() {
            return;
        }
        let mut sorted: Vec<PlayerId> = players.to_vec();
        for entry in &self.roster {
            if entry.connected && entry.is_ai() {
                sorted.push(entry.player);
            }
        }
        sorted.sort();
        sorted.dedup();
        let reuse_existing = self.lockstep_session.as_ref().is_some_and(|s| {
            s.players() == sorted
                && s.current_tick() == Tick::ZERO
                && s.resync_epoch() == self.launch_epoch
        });
        if !reuse_existing {
            let mut session = LockstepSession::new(self.local_player_slot, sorted.iter().copied());
            session.reset_to_resync_with_epoch(
                Tick::ZERO,
                sorted,
                DEFAULT_INPUT_DELAY_TICKS,
                self.launch_epoch,
            );
            self.lockstep_session = Some(session);
        }
        self.pending_ai_turn_commands.clear();
        self.ai_turn_seq.clear();
        if let Some(session) = &mut self.lockstep_session {
            let active_epoch = session.resync_epoch();
            let buffered = std::mem::take(&mut self.buffered_resync_turns);
            for (epoch, turn) in buffered {
                if epoch > active_epoch {
                    self.buffered_resync_turns.push((epoch, turn));
                } else if epoch == active_epoch {
                    let _ = session.receive_remote_turn_for_epoch(epoch, turn);
                }
            }
        }
    }

    /// Resets the local [`LockstepSession`] after restoring a bit-identical [`rw_net::replay::MatchSave`]
    /// during mid-match reconnect, fencing away any pre-resync turns (`epoch != resync_epoch`)
    /// and replaying only fresh post-resync turns buffered for `resync_epoch`.
    pub fn apply_local_resync_session(
        &mut self,
        resync_epoch: u32,
        target_tick: Tick,
        players: &[PlayerId],
        input_delay_ticks: u32,
    ) {
        self.apply_local_resync_session_with_authority(
            resync_epoch,
            target_tick,
            players,
            input_delay_ticks,
            CommandAuthority::default(),
        );
    }

    /// Resets the local [`LockstepSession`] after restoring a [`MatchSave`] while installing the
    /// exact restored [`CommandAuthority`] (`T3-H12`).
    pub fn apply_local_resync_session_with_authority(
        &mut self,
        resync_epoch: u32,
        target_tick: Tick,
        players: &[PlayerId],
        input_delay_ticks: u32,
        authority: CommandAuthority,
    ) {
        self.set_match_active(true);
        self.controls
            .decisions
            .retain(|(epoch, _), _| *epoch >= resync_epoch);
        let session = self.lockstep_session.get_or_insert_with(|| {
            LockstepSession::new(self.local_player_slot, players.iter().copied())
        });
        session.resume_after_roster_change_with_authority(
            target_tick,
            players,
            input_delay_ticks,
            resync_epoch,
            authority,
        );
        self.pending_desync_report = None;
        let first_live_turn_tick = target_tick.advancing(u64::from(input_delay_ticks));
        let buffered = std::mem::take(&mut self.buffered_resync_turns);
        let mut desync_reports = Vec::new();
        for (epoch, turn) in buffered {
            if epoch > resync_epoch {
                self.buffered_resync_turns.push((epoch, turn));
            } else if epoch == resync_epoch
                && turn.tick >= first_live_turn_tick
                && let Err(report) = session.receive_remote_turn_for_epoch(epoch, turn)
            {
                desync_reports.push(report);
            }
        }
        for report in desync_reports {
            self.record_and_broadcast_desync(*report, true);
        }
        let still_offline = self.offline_roster_players_for(players);
        self.awaiting_peer_resync = !still_offline.is_empty();
        self.disconnected_reason = None;
        self.reconnect_in_progress = false;
        self.status_message = if still_offline.is_empty() {
            format!(
                "RECONNECTED & RESYNCED at tick {} (epoch {resync_epoch}, {} players, delay {} ticks)",
                target_tick.0,
                players.len(),
                input_delay_ticks
            )
        } else {
            format!(
                "RESYNCED at tick {} (epoch {resync_epoch}) — still waiting on {} offline peer(s)",
                target_tick.0,
                still_offline.len()
            )
        };
    }

    /// Host-side helper: bumps `resync_epoch`, resets Host's [`LockstepSession`] to `target_tick`,
    /// broadcasts the up-to-date [`NetMessage::PeerRosterUpdate`] FIRST, and then broadcasts
    /// [`NetMessage::StateResyncEpoch`] to **ALL connected peers** (`2..=10` players) so every peer
    /// fences pre-resync turns and sees the exact live connectivity of all players!
    ///
    /// # Errors
    /// Returns an error string if `target_player` is not connected or control send fails.
    pub fn send_state_resync(
        &mut self,
        target_player: PlayerId,
        target_tick: Tick,
        save_bytes: Vec<u8>,
        players: Vec<PlayerId>,
        input_delay_ticks: u32,
    ) -> Result<(), String> {
        let authority = MatchSave::from_bytes(&save_bytes)
            .map(|save| CommandAuthority::from_recording(&save.replay))
            .unwrap_or_default();
        self.send_state_resync_with_authority(
            target_player,
            target_tick,
            save_bytes,
            players,
            input_delay_ticks,
            authority,
        )
    }

    /// Host-side helper restoring explicit [`CommandAuthority`] while sending `StateResyncEpoch`
    /// (`T3-H12`).
    ///
    /// # Errors
    /// Returns an error string if `target_player` is not connected or control send fails.
    pub fn send_state_resync_with_authority(
        &mut self,
        target_player: PlayerId,
        target_tick: Tick,
        save_bytes: Vec<u8>,
        players: Vec<PlayerId>,
        input_delay_ticks: u32,
        authority: CommandAuthority,
    ) -> Result<(), String> {
        if !self.is_host {
            return Err(String::from("only Host may broadcast StateResyncEpoch"));
        }
        if !self.active_links.contains_key(&target_player) {
            return Err(format!(
                "target player P{} not connected",
                target_player.0 + 1
            ));
        }
        let delivered = self.broadcast_state_resync_to_all_with_authority(
            target_tick,
            save_bytes,
            players,
            input_delay_ticks,
            authority,
        )?;
        self.status_message = format!(
            "SENT StateResyncEpoch (for P{}) to {delivered} peer(s) at tick {}!",
            target_player.0 + 1,
            target_tick.0
        );
        Ok(())
    }

    /// Host-side helper installing explicit [`CommandAuthority`] (`T3-H12`) and marking synced
    /// peers as connected before broadcasting [`NetMessage::StateResyncEpoch`] to all peers.
    ///
    /// # Errors
    /// Returns an error string if not Host or if no connected peer received the resync.
    pub fn broadcast_state_resync_to_all_with_authority(
        &mut self,
        target_tick: Tick,
        save_bytes: Vec<u8>,
        mut players: Vec<PlayerId>,
        input_delay_ticks: u32,
        authority: CommandAuthority,
    ) -> Result<usize, String> {
        if !self.is_host {
            return Err(String::from("only Host may broadcast StateResyncEpoch"));
        }
        // Always include connected lobby AI slots consistently so Host & Guests stay aligned on resync!
        for entry in &self.roster {
            if entry.is_ai() {
                players.push(entry.player);
            }
        }
        players.sort();
        players.dedup();
        let next_epoch = self
            .lockstep_session
            .as_ref()
            .map_or(1, |s| s.resync_epoch().saturating_add(1));

        self.controls.requeue_decisions();
        for ballot in self.controls.ballots.values_mut() {
            ballot.last_counts = None;
        }
        // Reset Host lockstep cleanly to align with ALL peers on `(target_tick, next_epoch)`
        let session = self.lockstep_session.get_or_insert_with(|| {
            LockstepSession::new(self.local_player_slot, players.iter().copied())
        });
        session.resume_after_roster_change_with_authority(
            target_tick,
            &players,
            input_delay_ticks,
            next_epoch,
            authority,
        );
        self.buffered_resync_turns.clear();
        self.pending_ai_turn_commands
            .retain(|player, _| players.contains(player));
        self.pending_desync_report = None;

        // Returning peers who have an active link are now completing resync: clear their
        // `awaiting_resync_players` guard and mark them `connected = true` in the roster broadcast (`[H-6]`).
        let linked_players: BTreeSet<PlayerId> = self.active_links.keys().copied().collect();
        self.awaiting_resync_players
            .retain(|pid| !linked_players.contains(pid));
        for entry in &mut self.roster {
            if linked_players.contains(&entry.player) {
                entry.connected = true;
            }
        }
        self.sync_peers_from_roster();

        // Send refreshed PeerRosterUpdate + SetSpectator states FIRST on the FIFO control stream
        // so every guest has exact `connected` & spectator flags before applying StateResyncEpoch!
        self.broadcast_roster_update();
        self.broadcast_spectator_states();

        let msg = NetMessage::StateResyncEpoch {
            resync_epoch: next_epoch,
            target_tick,
            save_bytes,
            players,
            input_delay_ticks,
        };
        let mut delivered = 0_usize;
        for link in self.active_links.values() {
            let _ = link
                .control_tx
                .send(NetMessage::MatchPause(self.controls.pause_at));
            if link.control_tx.send(msg.clone()).is_ok() {
                delivered += 1;
            }
        }
        if delivered == 0 && !self.active_links.is_empty() {
            return Err(String::from(
                "failed to queue StateResyncEpoch on any control channel",
            ));
        }

        if self.offline_roster_players().is_empty() {
            self.disconnected_reason = None;
        }
        Ok(delivered)
    }

    /// Host-only: permanently drops an offline remote player effective at `effective_tick`,
    /// calling [`LockstepSession::remove_player_from_tick`], removing them from the roster & slot
    /// table, blocking them from reconnecting, and broadcasting
    /// [`NetMessage::PeerDisconnectedAtTick`] + [`NetMessage::PeerRosterUpdate`] to all connected peers.
    pub fn drop_offline_player_at_tick(
        &mut self,
        player: PlayerId,
        effective_tick: Tick,
        reason: impl Into<String>,
    ) -> bool {
        if !self.is_host || player == self.local_player_slot {
            return false;
        }
        let reason_str = reason.into();
        let peer_id = self
            .roster
            .iter()
            .find(|e| e.player == player)
            .map(|e| e.peer_id);
        let Some(peer_id) = peer_id else {
            return false;
        };

        if let Some(link) = self.active_links.remove(&player) {
            link.conn.close("dropped by host");
            let _ = link.shutdown_tx.send(true);
        }
        if let Ok(mut st) = self.host_accept_state.lock() {
            st.active_slots.remove(&player);
            st.slot_assignments.remove(&peer_id);
            st.permanently_dropped_peers.insert(peer_id);
        }
        if let Some(session) = &mut self.lockstep_session {
            let _ = session.remove_player_from_tick(player, effective_tick);
        }
        self.peer_chat_timestamps.remove(&player);
        self.spectators.remove(&player);
        let _ = self.remove_mp_player_color(player);
        self.resync_eligible_players.remove(&player);
        self.awaiting_resync_players.remove(&player);
        let _ = self.remove_mp_player_starting_unit(player);
        self.buffered_resync_turns
            .retain(|(_, turn)| !(turn.player == player && turn.tick >= effective_tick));
        self.pending_resync_requests
            .retain(|(pid, _, _)| *pid != player);
        self.roster.retain(|entry| entry.player != player);
        self.sync_peers_from_roster();

        let notice = NetMessage::PeerDisconnectedAtTick {
            player,
            peer: peer_id,
            effective_tick,
            reason: reason_str.clone(),
        };
        for link in self.active_links.values() {
            let _ = link.control_tx.send(notice.clone());
        }
        self.broadcast_roster_update();

        if self.active_links.is_empty() && self.offline_roster_players().is_empty() {
            self.finish_lockstep();
        }
        if self.offline_roster_players().is_empty() {
            self.disconnected_reason = None;
        }
        self.status_message = format!(
            "DROPPED OFFLINE PEER P{} at tick {} ({reason_str}).",
            player.0 + 1,
            effective_tick.0
        );
        true
    }

    /// Host-only: converts an offline remote human slot into a Host-authoritative AI commander
    /// effective at `effective_tick`, keeping the player's units & lockstep slot active while
    /// blocking the dropped human peer from reconnecting into that slot.
    pub fn convert_offline_player_to_ai_at_tick(
        &mut self,
        player: PlayerId,
        difficulty: AiDifficulty,
        effective_tick: Tick,
    ) -> bool {
        if !self.is_host || player == self.local_player_slot || self.spectators.contains(&player) {
            return false;
        }
        let Some((old_peer, already_ai)) = self
            .roster
            .iter()
            .find(|e| e.player == player)
            .map(|e| (e.peer_id, e.is_ai()))
        else {
            return false;
        };
        if already_ai {
            return false;
        }

        if let Some(link) = self.active_links.remove(&player) {
            link.conn.close("replaced by AI takeover");
            let _ = link.shutdown_tx.send(true);
        }
        if let Ok(mut st) = self.host_accept_state.lock() {
            st.slot_assignments.remove(&old_peer);
            st.permanently_dropped_peers.insert(old_peer);
            st.active_slots.insert(player, None);
        }
        self.lobby_ai_slots.insert(player, difficulty);
        self.buffered_resync_turns
            .retain(|(_, turn)| !(turn.player == player && turn.tick >= effective_tick));
        self.pending_resync_requests
            .retain(|(pid, _, _)| *pid != player);
        self.resync_eligible_players.remove(&player);
        self.awaiting_resync_players.remove(&player);
        if let Some(entry) = self.roster.iter_mut().find(|e| e.player == player) {
            entry.peer_id = PeerId::default();
            entry.player_name = format!("Computer {} ({})", player.0 + 1, difficulty.label());
            entry.connected = true;
            entry.ready = true;
            entry.mod_verified = true;
            entry.ai_difficulty = Some(lobby_ai_diff_to_code(difficulty));
        }
        self.sync_peers_from_roster();
        self.broadcast_roster_update();

        if self.active_links.is_empty() && self.offline_roster_players().is_empty() {
            self.finish_lockstep();
        }
        if self.offline_roster_players().is_empty() {
            self.disconnected_reason = None;
        }
        self.status_message = format!(
            "AI ({}) took over offline slot P{} at tick {}.",
            difficulty.label(),
            player.0 + 1,
            effective_tick.0
        );
        true
    }

    fn broadcast_roster_update(&self) {
        if !self.is_host {
            return;
        }
        if !self.match_active {
            self.broadcast_setup();
        }
        let msg = NetMessage::PeerRosterUpdate {
            peers: self.roster.clone(),
        };
        for link in self.active_links.values() {
            let _ = link.control_tx.send(msg.clone());
        }
    }

    fn sync_peers_from_roster(&mut self) {
        if self.is_host && !self.match_active {
            self.starts.retain(|id, pos| {
                !self.spectators.contains(id)
                    && *pos < self.max_players
                    && self.roster.iter().any(|e| e.player == *id)
            });
        }
    }

    fn sync_mp_player_colors_from_rules(&mut self) {
        self.mp_player_colors = self.lobby_rules.player_colors.clone();
    }

    fn sync_mp_player_starting_units_from_rules(&mut self) {
        self.mp_player_starting_units = self
            .lobby_rules
            .player_starting_units
            .iter()
            .map(|(&slot, &preset)| (PlayerId(slot), preset))
            .collect();
    }

    fn clear_mp_player_starting_units(&mut self) {
        self.mp_player_starting_units.clear();
        self.lobby_rules.player_starting_units.clear();
        self.host_lobby_rules.player_starting_units.clear();
    }

    fn remove_mp_player_starting_unit(&mut self, player: PlayerId) -> bool {
        let a = self.mp_player_starting_units.remove(&player).is_some();
        let b = self
            .lobby_rules
            .player_starting_units
            .remove(&player.0)
            .is_some();
        let c = self
            .host_lobby_rules
            .player_starting_units
            .remove(&player.0)
            .is_some();
        a || b || c
    }

    /// Gracefully tears down all active P2P links, Host QUIC accept loops, LAN UDP broadcasters,
    /// and lockstep session (e.g. leaving Lobby or returning to Main Menu), immediately
    /// transmitting QUIC `CONNECTION_CLOSE` frames to notify remote peers and incrementing
    /// `session_gen` so in-flight async dial tasks cannot leak into a new session.
    pub fn disconnect_p2p(&mut self) {
        if self.is_host && !self.match_active {
            self.publish_nostr_lobby_tombstone();
        }
        self.controls = MatchControls::default();
        self.launch_epoch = 0;
        self.starts.clear();
        if self.is_host || self.is_p2p_connected() {
            self.host_lobby_rules.lock_teams = false;
            self.host_lobby_rules.player_starting_units.clear();
            self.host_lobby_rules.player_colors.clear();
        }
        self.room_locked = false;
        self.session_gen = self.session_gen.wrapping_add(1).max(1);
        self.active_session_gen
            .store(self.session_gen, Ordering::Release);
        if let Some(ann_tx) = self.host_announcement_tx.take() {
            let _ = ann_tx.send_replace(None);
        }
        self.host_map_meta = None;
        if let Some(tx) = self.host_shutdown.take() {
            let _ = tx.send(true);
        }
        for (_, link) in std::mem::take(&mut self.active_links) {
            link.conn.close("peer disconnected");
            let _ = link.shutdown_tx.send(true);
        }
        if let Some(hosted) = self.hosted_ticket_rw1.take()
            && self.join_ticket_input.trim() == hosted.trim()
        {
            self.join_ticket_input.clear();
        }
        self.is_host = false;
        self.hosting_in_progress = false;
        self.pending_host_request = None;
        self.pending_dial_request = None;
        self.lockstep_session = None;
        self.connecting_in_progress = false;
        self.reconnect_in_progress = false;
        self.awaiting_peer_resync = false;
        self.match_active = false;
        self.inspected_ticket = None;
        self.inspected_ticket_raw = None;
        self.lobby_chat.clear();
        self.lobby_chat_draft.clear();
        self.active_lobby_map_id = None;
        self.active_lobby_map_hash = None;
        self.active_lobby_seed = None;
        self.active_lobby_fog_mode = None;
        self.host_lobby_rules.max_players = self.max_players.clamp(2, 10);
        self.lobby_rules = self.host_lobby_rules.clone();
        self.sync_mp_player_starting_units_from_rules();
        self.sync_mp_player_colors_from_rules();
        self.disconnected_reason = None;
        self.pending_match_launch = None;
        self.resync_eligible_players.clear();
        self.awaiting_resync_players.clear();
        self.last_resync_request_at.clear();
        self.pending_resync_requests.clear();
        self.pending_state_resync = None;
        self.buffered_resync_turns.clear();
        self.pending_dropped_players.clear();
        self.incoming_typed_in_game_chats.clear();
        self.spectators.clear();
        self.lobby_ai_slots.clear();
        self.pending_ai_turn_commands.clear();
        self.ai_turn_seq.clear();
        self.pending_kick_resync = false;
        self.pending_host_all_guests_kicked = false;
        self.pending_desync_report = None;
        self.pending_return_to_battleroom = false;
        self.peer_chat_timestamps.clear();
        if let Ok(mut guard) = self.inbox.lock() {
            guard.connect_finished = None;
        }
        if let Ok(mut queue) = self.pending_links.lock() {
            for (_, link) in queue.drain(..) {
                link.conn.close("session disconnected");
                let _ = link.shutdown_tx.send(true);
            }
        }
        // P2CU-019: Allocate a fresh `HostAcceptState` per room so any exiting workers from a
        // previous room cannot mutate or race the new room's slot/ban/password state.
        self.host_accept_state = Arc::new(Mutex::new(HostAcceptState::default()));
        self.local_player_slot = PlayerId(0);
        self.roster = vec![LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: self.local_peer,
            player_name: format!("{} (Local)", self.callsign),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        }];
        self.sync_peers_from_roster();
    }

    /// Initiates hosting a serverless P2P room WITHOUT blocking the `144 Hz` UI thread on STUN I/O.
    ///
    /// If the QUIC endpoint is already bound, finishes hosting immediately; otherwise binds
    /// `QuicP2pEndpoint::bind_with_stun` asynchronously on the Tokio runtime and completes hosting
    /// inside [`Self::poll_network_events`].
    ///
    /// # Errors
    /// Returns an error string if the async runtime is unavailable or immediate ticket encoding fails.
    pub fn start_host_room(
        &mut self,
        mode: P2pMode,
        map: &MapCatalogEntry,
        local_mod_hash: [u8; 32],
    ) -> Result<(), String> {
        if self.runtime.is_none() {
            return Err(String::from("P2P async runtime unavailable"));
        }
        self.disconnect_p2p();
        self.refresh_stun_if_missing();
        if let Some(ep) = self.endpoint.clone() {
            self.finish_host_room_with_endpoint(&ep, mode, map, local_mod_hash)
                .map(|_| ())
        } else {
            self.transport_config.mode = mode;
            self.last_local_mod_hash = local_mod_hash;
            self.is_host = true;
            self.hosting_in_progress = true;
            self.max_players = map
                .max_players
                .clamp(2, u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap_or(10));
            self.lobby_rules.max_players = self.max_players;
            self.host_lobby_rules.max_players = self.max_players;
            self.local_player_slot = PlayerId(0);
            self.active_lobby_map_id = Some(map.id.clone());
            self.active_lobby_map_hash = Some(map.content_hash);
            self.disconnected_reason = None;
            self.pending_host_request = Some((self.session_gen, mode, map.clone(), local_mod_hash));
            self.status_message =
                String::from("Binding QUIC P2P endpoint & probing RFC 5389 STUN (non-blocking)...");
            self.warm_quic_endpoint_async();
            Ok(())
        }
    }

    /// Binds a real dual-stack STUN-aware `QuicP2pEndpoint`, generates a fresh pinned `rw1:`
    /// [`RoomTicket`] with STUN reflexive + LAN candidates, spawns a continuous `2..=10` player
    /// async QUIC accept loop (preserving slot identity for reconnects), and broadcasts dynamically
    /// on LAN UDP or publishes signed Nostr `kind 30720` + `kind 30721` signaling events.
    ///
    /// # Errors
    /// Returns an error string if QUIC endpoint binding or `rw1:` ticket binary encoding fails.
    pub fn host_room(
        &mut self,
        mode: P2pMode,
        map: &MapCatalogEntry,
        local_mod_hash: [u8; 32],
    ) -> Result<String, String> {
        self.disconnect_p2p();
        self.refresh_stun_if_missing();
        let ep = self.ensure_quic_endpoint()?;
        self.finish_host_room_with_endpoint(&ep, mode, map, local_mod_hash)
    }

    #[allow(clippy::too_many_lines)]
    fn finish_host_room_with_endpoint(
        &mut self,
        ep: &Arc<QuicP2pEndpoint>,
        mode: P2pMode,
        map: &MapCatalogEntry,
        local_mod_hash: [u8; 32],
    ) -> Result<String, String> {
        // Preserve a custom user-edited room code (sanitized), auto-rotating only when empty or
        // still equal to the previous auto-generated code (`[M-11]`).
        let sanitized_custom: String = self
            .host_room_code
            .trim()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .take(32)
            .collect::<String>()
            .to_ascii_uppercase();
        if sanitized_custom.is_empty() || sanitized_custom == self.auto_generated_room_code {
            let fresh = generate_ephemeral_room_code(self.local_peer);
            self.auto_generated_room_code.clone_from(&fresh);
            self.host_room_code = fresh;
        } else {
            self.host_room_code = sanitized_custom;
        }
        self.sync_mp_player_starting_units_from_rules();
        self.sync_mp_player_colors_from_rules();
        self.hosting_in_progress = false;
        self.kicked_reason = None;
        self.transport_config.mode = mode;
        self.last_local_mod_hash = local_mod_hash;
        self.is_host = true;
        self.max_players = map
            .max_players
            .clamp(2, u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap_or(10));
        self.lobby_rules.max_players = self.max_players;
        self.host_lobby_rules.max_players = self.max_players;
        self.local_player_slot = PlayerId(0);
        self.active_lobby_map_id = Some(map.id.clone());
        self.active_lobby_map_hash = Some(map.content_hash);
        self.active_lobby_fog_mode = Some(self.host_fog_mode);
        self.host_map_meta = Some((
            map.id.clone(),
            map.name.clone(),
            map.biome,
            map.content_hash,
        ));
        self.disconnected_reason = None;
        self.lobby_ai_slots.clear();
        self.spectators.clear();
        self.pending_ai_turn_commands.clear();
        self.ai_turn_seq.clear();
        self.pending_kick_resync = false;
        self.pending_host_all_guests_kicked = false;
        self.pending_desync_report = None;
        self.roster = vec![LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: self.local_peer,
            player_name: format!("{} (Host)", self.callsign),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        }];
        self.sync_peers_from_roster();
        if let Ok(mut st) = self.host_accept_state.lock() {
            st.password = std::mem::take(&mut self.room_password);
            st.host_peer = Some(self.local_peer);
            st.max_players = self.max_players;
            st.slot_assignments.clear();
            st.active_slots.clear();
            st.match_active = false;
            st.permanently_dropped_peers.clear();
            st.banned_peers.clear();
        }

        if let Some(prev_tx) = self.host_shutdown.take() {
            let _ = prev_tx.send(true);
        }

        let bound_addr = ep.local_addr();
        let advertised_quic = if let Some(pub_addr) = ep.public_addr() {
            pub_addr.to_string()
        } else if bound_addr.ip().is_unspecified() {
            let ip = detect_lan_ipv4().unwrap_or(Ipv4Addr::LOCALHOST);
            format!("{ip}:{}", bound_addr.port())
        } else {
            bound_addr.to_string()
        };
        let ticket = ep.create_ticket(
            &self.transport_config,
            self.host_room_code.clone(),
            map.content_hash,
            local_mod_hash,
        );
        let announcement = match ep.create_lobby_announcement(
            &self.transport_config,
            self.host_room_code.clone(),
            format_lobby_room_name(&self.callsign, &map.name),
            self.callsign.clone(),
            map.id.clone(),
            map.biome,
            self.host_fog_mode,
            u8::try_from(self.roster.len()).unwrap_or(1),
            self.max_players,
            map.content_hash,
            local_mod_hash,
        ) {
            Ok(ann) => ann,
            Err(e) => {
                // Reset wedge state cleanly if ticket/announcement encoding fails (`[H-7]`).
                self.disconnect_p2p();
                return Err(e.to_string());
            }
        };
        let encoded = announcement.ticket_rw1.clone();
        self.hosted_ticket_rw1 = Some(encoded.clone());
        self.join_ticket_input.clone_from(&encoded);

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        self.host_shutdown = Some(shutdown_tx);
        let (ann_tx, ann_rx) =
            watch::channel::<Option<LobbyAnnouncement>>(Some(announcement.clone()));
        self.host_announcement_tx = Some(ann_tx);

        // Spawn bounded concurrent multi-peer authenticated QUIC accept pool (16 concurrent
        // handshakes behind a Tokio Semaphore with 8s per-handshake timeout -> defeats Slowloris
        // head-of-line DoS; BIP-340 Schnorr PoP required, PlayerId(0) reserved for Host).
        if let Some(rt) = &self.runtime {
            let accept_ep = Arc::clone(ep);
            let host_peer = self.local_peer;
            let map_hash = map.content_hash;
            let inbox = Arc::clone(&self.inbox);
            let pending_links = Arc::clone(&self.pending_links);
            let accept_state = Arc::clone(&self.host_accept_state);
            let expected_mods = Arc::new(self.local_mods.clone());
            let host_session_gen = self.session_gen;
            let active_session_gen = Arc::clone(&self.active_session_gen);
            let mut dispatch_shutdown = shutdown_rx.clone();
            let worker_shutdown = shutdown_rx.clone();

            let (conn_tx, mut conn_rx) = mpsc::channel::<QuicPeerConnection>(32);
            let handshake_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_QUIC_HANDSHAKES));

            for _ in 0..MAX_CONCURRENT_QUIC_HANDSHAKES {
                let ep_w = Arc::clone(&accept_ep);
                let state_w = Arc::clone(&accept_state);
                let mods_w = Arc::clone(&expected_mods);
                let inbox_w = Arc::clone(&inbox);
                let tx_w = conn_tx.clone();
                let sem_w = Arc::clone(&handshake_sem);
                let mut stop_w = worker_shutdown.clone();
                rt.spawn(async move {
                    loop {
                        if *stop_w.borrow() {
                            break;
                        }
                        let Ok(_permit) = sem_w.acquire().await else {
                            break;
                        };
                        if *stop_w.borrow() {
                            break;
                        }
                        let state_for_resolver = Arc::clone(&state_w);
                        let provisional: ProvisionalSlotGuard = Arc::new(Mutex::new(None));
                        let provisional_for_resolver = Arc::clone(&provisional);
                        let _provisional_drop_guard = ProvisionalSlotDropGuard {
                            accept_state: Arc::clone(&state_w),
                            provisional: Arc::clone(&provisional),
                        };
                        tokio::select! {
                            changed = stop_w.changed() => {
                                if changed.is_err() || *stop_w.borrow() {
                                    break;
                                }
                            }
                            res = ep_w.accept_room_peer(
                                map_hash,
                                local_mod_hash,
                                &mods_w,
                                move |hello, password| {
                                    let mut st = state_for_resolver
                                        .lock()
                                        .map_err(|_| String::from("host slot table poisoned"))?;
                                    if hello.peer_id == host_peer || st.host_peer == Some(hello.peer_id) {
                                        return Err(String::from(
                                            "peer_id matches host identity (PlayerId(0) is reserved)",
                                        ));
                                    }
                                    let now_accept = Instant::now();
                                    st.banned_peers.retain(|_, until| *until > now_accept);
                                    if let Some(&ban_until) = st.banned_peers.get(&hello.peer_id) {
                                        let secs = ban_until
                                            .saturating_duration_since(now_accept)
                                            .as_secs()
                                            .max(1);
                                        return Err(format!(
                                            "Temporarily banned due to recent kick ({secs}s remaining)"
                                        ));
                                    }
                                    if st.permanently_dropped_peers.contains(&hello.peer_id) {
                                        return Err(String::from(
                                            "player was permanently dropped from active match",
                                        ));
                                    }
                                    if let Some(&existing) = st.slot_assignments.get(&hello.peer_id) {
                                        if existing == PlayerId(0) {
                                            return Err(String::from("PlayerId(0) is reserved for host"));
                                        }
                                        if let Some(slot_entry) = st.active_slots.get(&existing) {
                                            let still_alive = slot_entry
                                                .as_ref()
                                                .is_none_or(|c| !c.is_closed());
                                            if still_alive {
                                                return Err(format!(
                                                    "slot P{} is already actively connected",
                                                    existing.0 + 1
                                                ));
                                            }
                                        }
                                        st.active_slots.insert(existing, None);
                                        if let Ok(mut prov) = provisional_for_resolver.lock() {
                                            *prov = Some((existing, None));
                                        }
                                        return Ok(existing);
                                    }
                                    if st.match_active {
                                        return Err(String::from(
                                            "match already in progress — mid-match late-joiners rejected",
                                        ));
                                    }
                                    if st.room_locked {
                                        return Err(String::from("Room is locked"));
                                    }
                                    if !st.password.0.is_empty() && password != &st.password {
                                        return Err(String::from("Password required or incorrect"));
                                    }
                                    let live_max = st.max_players.clamp(2, 10);
                                    for slot_num in 1..live_max {
                                        let candidate = PlayerId(slot_num);
                                        if !st.slot_assignments.values().any(|&v| v == candidate)
                                            && !st.active_slots.contains_key(&candidate)
                                        {
                                            st.slot_assignments.insert(hello.peer_id, candidate);
                                            st.active_slots.insert(candidate, None);
                                            if let Ok(mut prov) = provisional_for_resolver.lock() {
                                                *prov = Some((candidate, Some(hello.peer_id)));
                                            }
                                            return Ok(candidate);
                                        }
                                    }
                                    Err(format!("lobby full ({live_max}/{live_max} players)"))
                                },
                                HOST_QUIC_HANDSHAKE_TIMEOUT,
                            ) => {
                                let prov_taken = provisional
                                    .lock()
                                    .ok()
                                    .and_then(|mut guard| guard.take());
                                match res {
                                    Ok(conn) => {
                                        let remote_peer = conn.remote_peer();
                                        let assigned = conn.assigned_player();
                                        if assigned == PlayerId(0)
                                            || remote_peer == host_peer
                                            || !conn.is_peer_authenticated()
                                        {
                                            conn.close("rejected unauthorized host slot");
                                            rollback_provisional_slot(&state_w, prov_taken);
                                            continue;
                                        }
                                        if tx_w.send(conn).await.is_err() {
                                            rollback_provisional_slot(&state_w, prov_taken);
                                            break;
                                        }
                                    }
                                    Err(NetError::Timeout(_)) => {
                                        rollback_provisional_slot(&state_w, prov_taken);
                                    }
                                    Err(err) => {
                                        rollback_provisional_slot(&state_w, prov_taken);
                                        if let Ok(mut guard) = inbox_w.lock() {
                                            guard
                                                .status_updates
                                                .push(format!("QUIC accept notice: {err}"));
                                        }
                                        if *stop_w.borrow() {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            }

            rt.spawn(async move {
                loop {
                    tokio::select! {
                        changed = dispatch_shutdown.changed() => {
                            if changed.is_err() || *dispatch_shutdown.borrow() {
                                break;
                            }
                        }
                        maybe_conn = conn_rx.recv() => {
                            let Some(conn) = maybe_conn else {
                                break;
                            };
                            if active_session_gen.load(Ordering::Acquire) != host_session_gen {
                                conn.close("host session ended");
                                break;
                            }
                            let remote_peer = conn.remote_peer();
                            let assigned = conn.assigned_player();
                            let rtt = conn.rtt_ms();
                            let remote_name = if conn.remote_player_name().trim().is_empty() {
                                format!("Peer-{}", &remote_peer.to_hex()[..8])
                            } else {
                                conn.remote_player_name().to_owned()
                            };
                            let handle = tokio::runtime::Handle::current();
                            let link = spawn_turn_pump(
                                &handle,
                                conn,
                                PlayerId(0),
                                assigned,
                                remote_name.clone(),
                                rtt,
                                mode,
                                None,
                            );
                            if let Ok(mut st) = accept_state.lock() {
                                st.active_slots
                                    .insert(assigned, Some(Arc::clone(&link.conn)));
                            }
                            if let Ok(mut queue) = pending_links.lock() {
                                queue.push((host_session_gen, link));
                            }
                            if let Ok(mut guard) = inbox.lock() {
                                guard.status_updates.push(format!(
                                    "QUIC P2P AUTHENTICATED: {remote_name} [{}] (slot P{}, {rtt} ms RTT)",
                                    &remote_peer.to_hex()[..10],
                                    assigned.0 + 1,
                                ));
                            }
                        }
                    }
                }
            });
        }

        let stun_tag = self.discovered_public_addr.map_or_else(
            || String::from(" | LAN/Direct"),
            |pub_addr| format!(" | STUN PUBLIC {pub_addr}"),
        );
        let mut extra_tag = format!(" | QUIC {advertised_quic}{stun_tag}");
        match mode {
            P2pMode::LanDiscovery => {
                if let Ok(beacon) = encode_beacon(&announcement)
                    && decode_beacon(&beacon).is_ok()
                {
                    let _ = write!(extra_tag, " | LAN beacon {}B", beacon.len());
                }
                if let Some(rt) = &self.runtime {
                    let mut ann_rx = ann_rx;
                    let mut stop_rx = shutdown_rx;
                    let port = self.transport_config.lan_broadcast_port;
                    let lan_inbox = Arc::clone(&self.inbox);
                    rt.spawn(async move {
                        let broadcaster = match LanBroadcaster::bind_broadcast(port).await {
                            Ok(b) => {
                                if let Ok(mut guard) = lan_inbox.lock() {
                                    guard.lan_error = Some(None);
                                }
                                b
                            }
                            Err(err) => {
                                if let Ok(mut guard) = lan_inbox.lock() {
                                    guard.lan_error = Some(Some(format!(
                                        "LAN UDP broadcast bind failed on port {port}: {err}"
                                    )));
                                }
                                return;
                            }
                        };
                        let loopback_fallback = LanBroadcaster::bind_to_target(
                            SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
                            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port),
                        )
                        .await
                        .ok();
                        let mut beacon_interval = tokio::time::interval(Duration::from_millis(500));
                        loop {
                            tokio::select! {
                                changed = stop_rx.changed() => {
                                    if changed.is_err() || *stop_rx.borrow() {
                                        break;
                                    }
                                }
                                _ = beacon_interval.tick() => {
                                    if *stop_rx.borrow() {
                                        break;
                                    }
                                    let maybe_ann = ann_rx.borrow_and_update().clone();
                                    if let Some(mut live_ann) = maybe_ann {
                                        live_ann.timestamp_unix_s = current_unix_secs();
                                        if let Err(NetError::Io(_)) = broadcaster.broadcast_once(&live_ann).await
                                            && let Some(fallback) = &loopback_fallback
                                        {
                                            let _ = fallback.broadcast_once(&live_ann).await;
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
            }
            P2pMode::NostrP2p => {
                if self.keypair.is_some() {
                    let _ = write!(extra_tag, " | Nostr 30720/30721 signed");
                    self.spawn_nostr_host_loop(ep, Some(announcement.clone()), shutdown_rx, ann_rx);
                }
            }
            P2pMode::DirectTicket => {
                extra_tag.push_str(" | rw1: ready");
            }
        }

        let verification = verify_ticket_compatibility(&ticket, map.content_hash, local_mod_hash);
        self.inspected_ticket = Some((ticket, verification));
        self.inspected_ticket_raw = Some(encoded.trim().to_owned());
        let mode_str = match mode {
            P2pMode::LanDiscovery => "LAN UDP Broadcast",
            P2pMode::NostrP2p => "Nostr Public Relays",
            P2pMode::DirectTicket => "Direct rw1: Ticket",
        };
        self.status_message = format!(
            "Hosting {} ({}p max) via {mode_str} | BLAKE3 {}{extra_tag}",
            self.host_room_code,
            self.max_players,
            short_hex(&local_mod_hash)
        );
        Ok(encoded)
    }

    #[allow(clippy::too_many_lines)]
    fn spawn_nostr_host_loop(
        &self,
        ep: &Arc<QuicP2pEndpoint>,
        initial_announcement: Option<LobbyAnnouncement>,
        mut nat_shutdown: watch::Receiver<bool>,
        mut ann_rx: watch::Receiver<Option<LobbyAnnouncement>>,
    ) {
        let Some(kp) = self.keypair.clone() else {
            return;
        };
        let Some(rt) = &self.runtime else {
            return;
        };
        if self.transport_config.nostr_relays.is_empty() {
            return;
        }
        let now_unix = current_unix_secs();
        let initial_ev = initial_announcement.and_then(|ann| {
            sign_lobby_announcement(&kp, &ann, now_unix)
                .ok()
                .filter(|ev| parse_lobby_announcement(ev).is_ok())
        });
        let nat_env = ep.create_nat_signal_envelope(
            self.host_room_code.clone(),
            self.local_peer,
            next_nat_nonce(self.local_peer),
            NatSignalKind::ReflexiveCandidate,
        );
        let nat_event = sign_nat_signal(&kp, &nat_env).ok();
        let changes = self.relay_changes.subscribe();
        let pool = NostrRelayPool::new(self.transport_config.nostr_relays.clone());
        let inbox = Arc::clone(&self.inbox);
        let host_peer = self.local_peer;
        let room_code = self.host_room_code.clone();
        let nat_ep = Arc::clone(ep);
        let punch_sock = self.punch_socket.clone();
        rt.spawn(until_relay_change(changes.clone(), async move {
            if let Some(ev) = initial_ev {
                let report = pool.publish_event(&ev, Duration::from_secs(4)).await;
                if let Some(sig_ev) = nat_event {
                    let _ = pool.publish_event(&sig_ev, Duration::from_secs(4)).await;
                }
                if let Ok(mut guard) = inbox.lock()
                    && matches!(changes.has_changed(), Ok(false))
                {
                    if report.any_succeeded() {
                        guard.nostr_error = Some(None);
                        guard.relay_status = Some(format!(
                            "Nostr kind {NOSTR_KIND_LOBBY_ANNOUNCEMENT} + NAT signal published to {}/{} relay(s).",
                            report.succeeded_relays.len(),
                            report.succeeded_relays.len() + report.failed_relays.len()
                        ));
                    } else {
                        let detail = report.failed_relays.first().map_or_else(
                            || String::from("all relays unreachable"),
                            |(u, e)| format!("{u}: {e}"),
                        );
                        guard.nostr_error =
                            Some(Some(format!("Nostr publish failed ({detail})")));
                        guard.relay_status = Some(String::from(
                            "Nostr relays offline — share Direct rw1: ticket or use LAN.",
                        ));
                    }
                }
            }
            let mut seen_nonces = BoundedNatNonceCache::new(MAX_NAT_SEEN_NONCES);
            let mut rate_limiter = NatResponderRateLimiter::default();
            let responder_sem = Arc::new(Semaphore::new(8));
            let mut last_poll = now_unix.saturating_sub(30);
            let mut last_lobby_publish = Instant::now();
            let mut ann_dirty = false;
            let mut ann_closed = false;
            let mut poll_ticker = tokio::time::interval_at(
                tokio::time::Instant::now() + Duration::from_millis(400),
                Duration::from_millis(1_000),
            );
            poll_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let _ = ann_rx.borrow_and_update();
            loop {
                match wait_nostr_host_loop_event(
                    &mut nat_shutdown,
                    &mut ann_rx,
                    &mut ann_closed,
                    &mut poll_ticker,
                )
                .await
                {
                    NostrHostLoopWake::Shutdown => break,
                    NostrHostLoopWake::AnnouncementUpdated => {
                        ann_dirty = true;
                    }
                    NostrHostLoopWake::AnnouncementClosed | NostrHostLoopWake::Ignore => {}
                    NostrHostLoopWake::PollTick => {
                        let should_republish = !ann_closed
                            && ((ann_dirty
                                && last_lobby_publish.elapsed() >= Duration::from_secs(2))
                                || last_lobby_publish.elapsed() >= NOSTR_LOBBY_REFRESH_INTERVAL);
                        if should_republish {
                            let maybe_ann = ann_rx.borrow_and_update().clone();
                            ann_dirty = false;
                            if let Some(mut live_ann) = maybe_ann {
                                let ts = current_unix_secs();
                                live_ann.timestamp_unix_s = ts;
                                if let Ok(fresh_ev) = sign_lobby_announcement(&kp, &live_ann, ts) {
                                    let _ = pool
                                        .publish_event(&fresh_ev, Duration::from_secs(3))
                                        .await;
                                    last_lobby_publish = Instant::now();
                                }
                            }
                        }
                        let signals = pool
                            .poll_nat_signals(
                                host_peer,
                                &room_code,
                                Some(last_poll),
                                Duration::from_secs(2),
                            )
                            .await;
                        last_poll = current_unix_secs().saturating_sub(15);
                        let now_inst = Instant::now();
                        for sig in signals {
                            if sig.from_peer == host_peer
                                || sig.to_peer != host_peer
                                || sig.room_code != room_code
                                || !is_accepted_host_nat_offer_kind(sig.kind)
                                || !seen_nonces.insert_if_new((sig.from_peer, sig.nonce))
                                || !rate_limiter.allow(sig.from_peer, now_inst)
                            {
                                continue;
                            }
                            let Ok(permit) = Arc::clone(&responder_sem).try_acquire_owned() else {
                                continue;
                            };
                            let targets = filter_nat_punch_targets(&sig.endpoints);
                            let reply_env = nat_ep.create_nat_signal_envelope(
                                room_code.clone(),
                                sig.from_peer,
                                sig.nonce.wrapping_add(1),
                                NatSignalKind::PunchAnswer,
                            );
                            let pool_task = pool.clone();
                            let kp_task = kp.clone();
                            let punch_sock_task = punch_sock.clone();
                            let room_task = room_code.clone();
                            let mut child_stop = nat_shutdown.clone();
                            let child_changes = changes.clone();
                            tokio::spawn(async move {
                                let _permit = permit;
                                let work = until_relay_change(child_changes, async move {
                                    let _ = pool_task
                                        .send_nat_signal(&kp_task, &reply_env, Duration::from_secs(2))
                                        .await;
                                    if let Some(sock) = &punch_sock_task
                                        && !targets.is_empty()
                                    {
                                        let _ = send_udp_hole_punch_burst(
                                            sock,
                                            &targets,
                                            &room_task,
                                            host_peer,
                                            4,
                                            Duration::from_millis(50),
                                        )
                                        .await;
                                    }
                                });
                                tokio::select! {
                                    () = work => {}
                                    () = async {
                                        if *child_stop.borrow() {
                                            return;
                                        }
                                        while child_stop.changed().await.is_ok() {
                                            if *child_stop.borrow() {
                                                break;
                                            }
                                        }
                                    } => {}
                                }
                            });
                        }
                    }
                }
            }
        }));
    }

    /// Decodes a pasted `rw1:` ticket and verifies map & mod BLAKE3 hashes against local assets.
    ///
    /// # Errors
    /// Returns an error string if `raw_ticket` is malformed or has an unsupported version.
    pub fn inspect_and_verify_ticket(
        &mut self,
        raw_ticket: &str,
        local_map_hash: [u8; 32],
        local_mod_hash: [u8; 32],
    ) -> Result<RoomTicket, String> {
        let ticket = RoomTicket::decode_rw1(raw_ticket).map_err(|e| {
            let msg = format!("Invalid rw1: ticket: {e}");
            self.status_message.clone_from(&msg);
            msg
        })?;
        let verification = verify_ticket_compatibility(&ticket, local_map_hash, local_mod_hash);
        match &verification {
            Ok(()) => {
                self.status_message = format!(
                    "VERIFIED room {} | Mod & Map BLAKE3 hashes match!",
                    ticket.room_code
                );
            }
            Err(err) => {
                self.status_message =
                    format!("COMPATIBILITY BLOCKED for {}: {err}", ticket.room_code);
            }
        }
        self.inspected_ticket = Some((ticket.clone(), verification));
        self.inspected_ticket_raw = Some(raw_ticket.trim().to_owned());
        Ok(ticket)
    }

    /// Dials a verified `rw1:` ticket over real direct P2P QUIC (`QuicP2pEndpoint::connect_ticket`)
    /// with pinned `rcgen` TLS certificate verification and BLAKE3 mod-hash handshake.
    ///
    /// # Errors
    /// Returns an error string if the ticket is invalid, incompatible, or QUIC dial fails.
    pub fn connect_to_ticket(
        &mut self,
        raw_ticket: &str,
        local_map_hash: [u8; 32],
        local_mod_hash: [u8; 32],
        timeout: Duration,
    ) -> Result<RoomTicket, String> {
        let ticket = self.inspect_and_verify_ticket(raw_ticket, local_map_hash, local_mod_hash)?;
        if let Some((_, Err(err))) = &self.inspected_ticket {
            return Err(err.to_string());
        }
        self.disconnect_p2p();
        self.refresh_stun_if_missing();
        let ep = self.ensure_quic_endpoint()?;
        let rt = self
            .runtime
            .as_ref()
            .ok_or_else(|| String::from("P2P async runtime unavailable"))?
            .clone();
        let callsign = self.callsign.clone();
        let mods_entries = self.local_mods.clone();
        let conn = rt
            .block_on(async {
                ep.connect_room(
                    &ticket,
                    local_map_hash,
                    local_mod_hash,
                    mods_entries,
                    callsign,
                    std::mem::take(&mut self.room_password),
                    timeout,
                )
                .await
            })
            .map_err(|e| {
                let msg = format!("QUIC P2P dial failed: {e}");
                self.status_message.clone_from(&msg);
                msg
            })?;

        let remote_peer = conn.remote_peer();
        let assigned_local = conn.assigned_player();
        let rtt = conn.rtt_ms();
        let remote_name = format!("Host-{}", &remote_peer.to_hex()[..8]);
        let link = spawn_turn_pump(
            rt.handle(),
            conn,
            assigned_local,
            PlayerId(0),
            remote_name,
            rtt,
            ticket.mode,
            Some(GuestReconnectMeta {
                host_cert_fingerprint: ticket.cert_fingerprint,
                room_code: ticket.room_code.clone(),
                local_map_hash,
                local_mod_hash,
            }),
        );
        self.is_host = false;
        self.kicked_reason = None;
        self.last_joined_ticket_rw1 = Some(raw_ticket.trim().to_owned());
        self.last_joined_room_code = Some(ticket.room_code.clone());
        self.active_lobby_map_hash = Some(ticket.map_hash);
        self.disconnected_reason = None;
        self.install_connected_link(link);
        Ok(ticket)
    }

    /// Initiates a non-blocking QUIC P2P dial in the background Tokio runtime so the `144 Hz`
    /// lobby UI thread never freezes while connecting. Completion is drained via
    /// [`Self::poll_network_events`].
    ///
    /// # Errors
    /// Returns an error string immediately if the ticket is invalid or fails hash verification.
    pub fn start_connect_to_ticket(
        &mut self,
        raw_ticket: &str,
        local_map_hash: [u8; 32],
        local_mod_hash: [u8; 32],
        map_id_hint: Option<String>,
        timeout: Duration,
    ) -> Result<(), String> {
        self.start_dial_ticket_internal(
            raw_ticket,
            local_map_hash,
            local_mod_hash,
            map_id_hint,
            timeout,
            false,
        )
    }

    /// Initiates a non-blocking mid-match QUIC reconnect to the last joined room and immediately
    /// sends [`NetMessage::AuthenticatedReconnectRequest`] so the Host responds with
    /// [`NetMessage::StateResyncEpoch`].
    ///
    /// # Errors
    /// Returns an error string if no previous ticket is stored or the ticket fails verification.
    pub fn start_reconnect_to_last_ticket(
        &mut self,
        local_map_hash: [u8; 32],
        local_mod_hash: [u8; 32],
        timeout: Duration,
    ) -> Result<(), String> {
        let Some(raw_ticket) = self.last_joined_ticket_rw1.clone() else {
            return Err(String::from(
                "No previous multiplayer ticket available for reconnect.",
            ));
        };
        let map_id_hint = self.active_lobby_map_id.clone();
        self.start_dial_ticket_internal(
            &raw_ticket,
            local_map_hash,
            local_mod_hash,
            map_id_hint,
            timeout,
            true,
        )
    }

    fn start_dial_ticket_internal(
        &mut self,
        raw_ticket: &str,
        local_map_hash: [u8; 32],
        local_mod_hash: [u8; 32],
        map_id_hint: Option<String>,
        timeout: Duration,
        is_reconnect: bool,
    ) -> Result<(), String> {
        if self.connecting_in_progress || (is_reconnect && self.reconnect_in_progress) {
            return Ok(());
        }
        let ticket = self.inspect_and_verify_ticket(raw_ticket, local_map_hash, local_mod_hash)?;
        if let Some((_, Err(err))) = &self.inspected_ticket {
            return Err(err.to_string());
        }
        if self.runtime.is_none() {
            return Err(String::from("P2P async runtime unavailable"));
        }
        if is_reconnect {
            if let Some(tx) = self.host_shutdown.take() {
                let _ = tx.send(true);
            }
            self.hosted_ticket_rw1 = None;
            self.hosting_in_progress = false;
            self.pending_host_request = None;
            self.is_host = false;
        } else {
            // Host->Join or Room A->Room B switch MUST tear down any prior Host loop, pending host
            // bind, hosted ticket, and active links so dual-role NEVER occurs!
            self.disconnect_p2p();
            self.refresh_stun_if_missing();
        }
        self.is_host = false;
        self.kicked_reason = None;
        self.last_joined_ticket_rw1 = Some(raw_ticket.trim().to_owned());
        self.last_joined_room_code = Some(ticket.room_code.clone());
        let effective_timeout = if timeout >= Duration::from_secs(1) {
            timeout.max(RECOMMENDED_CONNECT_TIMEOUT)
        } else {
            timeout
        };
        if is_reconnect {
            self.reconnect_in_progress = true;
            self.status_message = format!("Reconnecting to QUIC P2P room {}...", ticket.room_code);
        } else {
            self.connecting_in_progress = true;
            self.status_message = format!("Dialing QUIC P2P room {}...", ticket.room_code);
        }
        self.disconnected_reason = None;
        self.active_lobby_map_hash = Some(ticket.map_hash);
        if let Some(id) = &map_id_hint {
            self.active_lobby_map_id = Some(id.clone());
        }

        let req = PendingDialRequest {
            session_gen: self.session_gen,
            ticket,
            local_map_hash,
            local_mod_hash,
            map_id_hint,
            timeout: effective_timeout,
            is_reconnect,
        };
        if let Some(ep) = self.endpoint.clone() {
            self.spawn_dial_with_endpoint(ep, req);
        } else {
            self.pending_dial_request = Some(req);
            self.warm_quic_endpoint_async();
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn spawn_dial_with_endpoint(&mut self, ep: Arc<QuicP2pEndpoint>, req: PendingDialRequest) {
        let Some(rt) = &self.runtime else {
            return;
        };
        let PendingDialRequest {
            session_gen: dial_session_gen,
            ticket,
            local_map_hash,
            local_mod_hash,
            map_id_hint,
            timeout,
            is_reconnect,
        } = req;
        let password = std::mem::take(&mut self.room_password);
        let callsign = self.callsign.clone();
        let local_peer = self.local_peer;
        let keypair = self.keypair.clone();
        let local_mods = self.local_mods.clone();
        let local_configured_relays = self.transport_config.nostr_relays.clone();
        let changes = self.relay_changes.subscribe();
        let punch_sock = self.punch_socket.clone();
        let pending_links = Arc::clone(&self.pending_links);
        let inbox = Arc::clone(&self.inbox);
        let active_session_gen = Arc::clone(&self.active_session_gen);
        let room_code = ticket.room_code.clone();
        let host_cert_fingerprint = ticket.cert_fingerprint;
        rt.spawn(async move {
            let mut dial_ticket = ticket;
            // Live Nostr Kind 30721 NAT signaling + UDP hole-punching burst before QUIC dial!
            if dial_ticket.mode == P2pMode::NostrP2p && !dial_ticket.nostr_relays.is_empty() {
                let safe_relays =
                    sanitize_dial_ticket_relays(&dial_ticket.nostr_relays, &local_configured_relays);
                if !safe_relays.is_empty() {
                    until_relay_change(changes, async {
                        let pool = NostrRelayPool::new(safe_relays);
                        let now_s = current_unix_secs();
                        let nat_nonce = next_nat_nonce(local_peer);
                        let mut relay_published = false;
                        if let Some(kp) = &keypair {
                            let guest_env = ep.create_nat_signal_envelope(
                                dial_ticket.room_code.clone(),
                                dial_ticket.host_peer,
                                nat_nonce,
                                NatSignalKind::ReflexiveCandidate,
                            );
                            if let Ok((_, report)) = pool
                                .send_nat_signal(kp, &guest_env, Duration::from_millis(1_500))
                                .await
                            {
                                relay_published = report.any_succeeded();
                            }
                        }
                        if active_session_gen.load(Ordering::Acquire) != dial_session_gen {
                            return;
                        }
                        let allow_loopback_punch = dial_ticket.direct_addrs.iter().any(|s| {
                            s.parse::<SocketAddr>()
                                .is_ok_and(|a| a.ip().is_loopback())
                        }) || dial_ticket.nostr_relays.iter().any(|r| {
                            r.contains("127.0.0.1") || r.contains("[::1]") || r.contains("localhost")
                        });
                        if let Some(sock) = &punch_sock {
                            let initial_targets = filter_nat_punch_targets_with_policy(
                                &dial_ticket.direct_addrs,
                                allow_loopback_punch,
                            );
                            if !initial_targets.is_empty() {
                                let _ = send_udp_hole_punch_burst(
                                    sock,
                                    &initial_targets,
                                    &dial_ticket.room_code,
                                    local_peer,
                                    3,
                                    Duration::from_millis(45),
                                )
                                .await;
                            }
                        }
                        let mut signals = Vec::new();
                        let poll_attempts: usize = if relay_published { 4 } else { 1 };
                        for attempt in 0..poll_attempts {
                            if active_session_gen.load(Ordering::Acquire) != dial_session_gen {
                                return;
                            }
                            let batch = pool
                                .poll_nat_signals(
                                    local_peer,
                                    &dial_ticket.room_code,
                                    Some(now_s.saturating_sub(30)),
                                    Duration::from_millis(900),
                                )
                                .await;
                            let got_host_reply =
                                batch.iter().any(|s| s.from_peer == dial_ticket.host_peer);
                            signals.extend(batch);
                            if got_host_reply || attempt + 1 >= poll_attempts {
                                break;
                            }
                            tokio::time::sleep(Duration::from_millis(350)).await;
                        }
                        let mut extra_targets = Vec::new();
                        for sig in signals {
                            if sig.from_peer != dial_ticket.host_peer
                                || !matches!(
                                    sig.kind,
                                    NatSignalKind::PunchAnswer | NatSignalKind::ReflexiveCandidate
                                )
                            {
                                continue;
                            }
                            let safe_addrs = filter_nat_punch_targets_with_policy(
                                &sig.endpoints,
                                allow_loopback_punch,
                            );
                            let safe_strs: Vec<String> =
                                safe_addrs.iter().map(SocketAddr::to_string).collect();
                            extra_targets.extend(prepend_nat_candidates(
                                &mut dial_ticket.direct_addrs,
                                &safe_strs,
                            ));
                            if extra_targets.len() >= MAX_NAT_RESPONDER_ENDPOINTS {
                                extra_targets.truncate(MAX_NAT_RESPONDER_ENDPOINTS);
                                break;
                            }
                        }
                        if let Some(sock) = &punch_sock
                            && !extra_targets.is_empty()
                        {
                            let _ = send_udp_hole_punch_burst(
                                sock,
                                &extra_targets,
                                &dial_ticket.room_code,
                                local_peer,
                                3,
                                Duration::from_millis(45),
                            )
                            .await;
                        }
                    }).await;
                }
            }
            if active_session_gen.load(Ordering::Acquire) != dial_session_gen {
                return;
            }

            let res = ep
                .connect_room(
                    &dial_ticket,
                    local_map_hash,
                    local_mod_hash,
                    local_mods,
                    callsign.clone(),
                    password,
                    timeout,
                )
                .await;
            if active_session_gen.load(Ordering::Acquire) != dial_session_gen {
                if let Ok(conn) = res {
                    conn.close("stale async dial cancelled");
                }
                return;
            }
            match res {
                Ok(conn) => {
                    let remote_peer = conn.remote_peer();
                    let assigned_local = conn.assigned_player();
                    let rtt = conn.rtt_ms();
                    let remote_name = format!("Host-{}", &remote_peer.to_hex()[..8]);
                    let handle = tokio::runtime::Handle::current();
                    let link = spawn_turn_pump(
                        &handle,
                        conn,
                        assigned_local,
                        PlayerId(0),
                        remote_name,
                        rtt,
                        dial_ticket.mode,
                        Some(GuestReconnectMeta {
                            host_cert_fingerprint,
                            room_code: room_code.clone(),
                            local_map_hash,
                            local_mod_hash,
                        }),
                    );
                    if is_reconnect {
                        match build_authenticated_reconnect_msg(
                            keypair.as_ref(),
                            local_peer,
                            host_cert_fingerprint,
                            callsign,
                            room_code.clone(),
                            local_map_hash,
                            local_mod_hash,
                        ) {
                            Ok(auth_req) => {
                                let _ = link.control_tx.send(auth_req);
                            }
                            Err(err) => {
                                link.conn.close("reconnect signing failed");
                                let _ = link.shutdown_tx.send(true);
                                if active_session_gen.load(Ordering::Acquire) == dial_session_gen
                                    && let Ok(mut guard) = inbox.lock()
                                {
                                    guard.connect_finished =
                                        Some((dial_session_gen, Err(err.clone())));
                                    guard.status_updates.push(err);
                                }
                                return;
                            }
                        }
                    }
                    if active_session_gen.load(Ordering::Acquire) != dial_session_gen {
                        link.conn.close("stale async dial cancelled");
                        let _ = link.shutdown_tx.send(true);
                        return;
                    }
                    if let Ok(mut queue) = pending_links.lock() {
                        queue.push((dial_session_gen, link));
                    }
                    if let Ok(mut guard) = inbox.lock() {
                        guard.connect_finished = Some((
                            dial_session_gen,
                            Ok((dial_ticket, map_id_hint, is_reconnect)),
                        ));
                        guard.status_updates.push(if is_reconnect {
                            format!(
                                "QUIC RECONNECTED to {room_code} (slot P{}, {rtt} ms RTT) — awaiting StateResync...",
                                assigned_local.0 + 1
                            )
                        } else {
                            format!(
                                "QUIC P2P JOINED room {room_code} (slot P{}, {rtt} ms RTT) — waiting for Host launch.",
                                assigned_local.0 + 1
                            )
                        });
                    }
                }
                Err(err) => {
                    if active_session_gen.load(Ordering::Acquire) != dial_session_gen {
                        return;
                    }
                    let msg = format!("QUIC P2P dial failed: {err}");
                    if let Ok(mut guard) = inbox.lock() {
                        guard.connect_finished = Some((dial_session_gen, Err(msg.clone())));
                        guard.status_updates.push(msg);
                    }
                }
            }
        });
    }

    #[allow(clippy::too_many_lines)]
    fn install_connected_link(&mut self, link: ActiveP2pLink) {
        let local_player = link.local_player;
        let remote_player = link.remote_player;
        let remote_peer = link.remote_peer;
        let remote_name = link.remote_name.clone();
        let rtt_ms = link.rtt_ms;

        if self.is_host {
            // Defense-in-depth: Host NEVER assigns PlayerId(0) to any remote peer, NEVER allows
            // remote impersonation of `self.local_peer`, NEVER installs unauthenticated peers, and
            // NEVER evicts an already-connected live peer from its active slot!
            if remote_player == PlayerId(0)
                || remote_peer == self.local_peer
                || !link.conn.is_peer_authenticated()
            {
                link.conn.close("rejected unauthorized host slot");
                let _ = link.shutdown_tx.send(true);
                return;
            }
            if let Some(existing_link) = self.active_links.get(&remote_player)
                && !existing_link.conn.is_closed()
            {
                link.conn.close("slot already actively connected");
                let _ = link.shutdown_tx.send(true);
                return;
            }
            // During an active match, reject any unknown peer not already in `self.roster`!
            if self.match_active
                && !self
                    .roster
                    .iter()
                    .any(|p| p.player == remote_player && p.peer_id == remote_peer)
            {
                link.conn.close("mid-match late-joiner rejected");
                let _ = link.shutdown_tx.send(true);
                if let Ok(mut st) = self.host_accept_state.lock() {
                    st.active_slots.remove(&remote_player);
                    st.slot_assignments.remove(&remote_peer);
                }
                return;
            }
        } else {
            // Install the accepted ticket mode before any queued StartMatch can launch.
            self.transport_config.mode = link.room_mode;
        }

        self.local_player_slot = local_player;
        let replaced_closed = self
            .active_links
            .get(&remote_player)
            .is_some_and(|old| old.conn.is_closed());
        let was_offline = self
            .roster
            .iter()
            .any(|p| p.player == remote_player && !p.connected);
        let returning_mid_match =
            self.is_host && self.match_active && (was_offline || replaced_closed);
        if returning_mid_match {
            self.resync_eligible_players.insert(remote_player);
            // Keep returning mid-match peer in `awaiting_resync_players` until StateResyncEpoch
            // completes so Host retains Drop / AI-Takeover recovery controls (`[H-6]`).
            self.awaiting_resync_players.insert(remote_player);
        }
        if let Some(old_link) = self.active_links.insert(remote_player, link) {
            old_link.conn.close("replaced by reconnected peer");
            let _ = old_link.shutdown_tx.send(true);
        }

        // Disambiguate duplicate player callsigns on the Host so no two roster entries share an
        // identical display name (case-insensitive, bounded to `MAX_CHAT_SENDER_BYTES`).
        let remote_name = if self.is_host {
            let taken: Vec<String> = self
                .roster
                .iter()
                .filter(|p| p.player != remote_player)
                .map(|p| p.player_name.clone())
                .collect();
            disambiguate_roster_name(&taken, &remote_name)
        } else {
            remote_name
        };

        // Update canonical `2..=10` player roster
        if let Some(existing) = self.roster.iter_mut().find(|p| p.player == remote_player) {
            existing.peer_id = remote_peer;
            existing.player_name = remote_name;
            existing.mod_verified = true;
            existing.ready = true;
            existing.connected = !returning_mid_match;
            existing.ai_difficulty = None;
        } else {
            self.roster.push(LobbyPeerEntry {
                player: remote_player,
                peer_id: remote_peer,
                player_name: remote_name,
                team: remote_player.0 % 2,
                mod_verified: true,
                ready: true,
                connected: true,
                ai_difficulty: None,
            });
            self.roster.sort_by_key(|p| p.player);
        }

        // Ensure local entry itself is represented in the roster (for joining guests)
        if !self.roster.iter().any(|p| p.player == local_player) {
            self.roster.push(LobbyPeerEntry {
                player: local_player,
                peer_id: self.local_peer,
                player_name: format!("{} (Local)", self.callsign),
                team: local_player.0 % 2,
                mod_verified: true,
                ready: true,
                connected: true,
                ai_difficulty: None,
            });
            self.roster.sort_by_key(|p| p.player);
        }
        self.sync_peers_from_roster();

        // Only rebuild LockstepSession when the player roster actually changed before an active match begins;
        // mid-match reconnects align via StateResync!
        if !self.match_active {
            let mut players = self.lockstep_roster_player_ids();
            if players.len() < 2 {
                players = vec![local_player, remote_player];
                players.sort();
                players.dedup();
            }
            let needs_rebuild = self
                .lockstep_session
                .as_ref()
                .is_none_or(|s| s.players() != players);
            if needs_rebuild {
                let mut session = LockstepSession::new(local_player, players);
                session.bootstrap_initial_turns();
                session.record_rtt_ms(rtt_ms);
                self.lockstep_session = Some(session);
            } else if let Some(session) = &mut self.lockstep_session {
                session.record_rtt_ms(rtt_ms);
            }
        } else if let Some(session) = &mut self.lockstep_session {
            session.record_rtt_ms(rtt_ms);
        }

        if self.is_host {
            self.broadcast_roster_update();
            // ALWAYS replay full spectator state to the connected link (EVEN when
            // `self.match_active == true`) so mid-match reconnects and Match #2 battlerooms
            // never lose spectator status and never hit Tick-0 desync!
            if let Some(target_link) = self.active_links.get(&remote_player) {
                let _ = target_link
                    .control_tx
                    .send(NetMessage::LaunchEpoch(self.launch_epoch));
                self.send_spectator_states_to_link(target_link);
                if returning_mid_match {
                    // Signal active match to returning guest joining from `MultiplayerLobby` so it
                    // automatically sends `AuthenticatedReconnectRequest` without soft-locking (`[H-6]`).
                    let _ = target_link.control_tx.send(NetMessage::PeerDisconnected {
                        player: remote_player,
                        peer: remote_peer,
                        reason: String::from("Match in progress — awaiting resync"),
                    });
                }
            }
            if !self.match_active {
                self.broadcast_lobby_rules();
            }
            self.refresh_host_lobby_announcement();
        }

        let peer_count = self.active_links.len();
        self.status_message = format!(
            "QUIC P2P LOCKSTEP CONNECTED ({} peer(s), slot P{}, {rtt_ms} ms RTT, delay {} ticks)",
            peer_count,
            local_player.0 + 1,
            self.lockstep_session.as_ref().map_or(
                DEFAULT_INPUT_DELAY_TICKS,
                LockstepSession::input_delay_ticks
            )
        );
    }

    /// Triggers non-blocking real LAN UDP beacon scan (`LanDiscoveryListener`) and Nostr public
    /// relay lobby discovery (`NostrRelayPool::discover_lobbies`), gracefully degrading offline.
    #[allow(clippy::too_many_lines)]
    pub fn refresh_discovery(&mut self, _local_map: &MapCatalogEntry, local_mod_hash: [u8; 32]) {
        self.last_local_mod_hash = local_mod_hash;
        self.status_message = format!(
            "Scanning LAN UDP beacons (port {}) and Nostr public relays (kind {NOSTR_KIND_LOBBY_ANNOUNCEMENT})...",
            self.transport_config.lan_broadcast_port
        );
        let Some(rt) = &self.runtime else {
            return;
        };

        // 1. Real UDP LAN beacon discovery scan (collects multiple rooms across 1500 ms window).
        //    Coalesced via `lan_scan_in_progress` so rapid refreshes never spawn overlapping listeners!
        if self
            .lan_scan_in_progress
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let lan_inbox = Arc::clone(&self.inbox);
            let lan_port = self.transport_config.lan_broadcast_port;
            let scan_flag = Arc::clone(&self.lan_scan_in_progress);
            rt.spawn(async move {
                let _reset_guard = AtomicBoolResetGuard(scan_flag);
                let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), lan_port);
                match LanDiscoveryListener::bind(bind_addr).await {
                    Ok(listener) => {
                        let mut found = Vec::new();
                        let mut seen = BTreeSet::new();
                        let deadline = Instant::now() + Duration::from_millis(1_500);
                        while let Some(remaining) = deadline.checked_duration_since(Instant::now())
                        {
                            if remaining.is_zero() {
                                break;
                            }
                            let slice = remaining.min(Duration::from_millis(350));
                            if let Ok((ann, _src)) = listener.recv_announcement(slice).await {
                                if ann.player_count > 0
                                    && (2..=10).contains(&ann.max_players)
                                    && ann.player_count <= ann.max_players
                                    && found.len() < rw_net::MAX_LAN_LOBBY_ENTRIES
                                    && seen.insert((ann.host_peer, ann.room_code.clone()))
                                {
                                    found.push(ann);
                                }
                            } else if !found.is_empty() && remaining < Duration::from_millis(600) {
                                break;
                            }
                        }
                        if let Ok(mut guard) = lan_inbox.lock() {
                            guard.lan_error = Some(None);
                            guard.lan_discovered = Some(found);
                        }
                    }
                    Err(err) => {
                        if let Ok(mut guard) = lan_inbox.lock() {
                            guard.lan_error =
                                Some(Some(format!("LAN UDP port {lan_port} bind failed: {err}")));
                        }
                    }
                }
            });
        }

        // 2. Real Nostr public relay lobby discovery (kind 30720) with honest FetchReport errors
        if self.transport_config.nostr_relays.is_empty() {
            self.status_message = String::from("Scanning LAN only (public relays disabled)");
            return;
        }
        let changes = self.relay_changes.subscribe();
        let nostr_inbox = Arc::clone(&self.inbox);
        let relays = self.transport_config.nostr_relays.clone();
        rt.spawn(until_relay_change(changes.clone(), async move {
            let pool = NostrRelayPool::new(relays);
            let since = current_unix_secs().saturating_sub(NOSTR_LOBBY_STALE_TTL_SECS);
            let filter = NostrFilter::lobbies(Some(since), None);
            let report = pool.fetch_events(&filter, Duration::from_secs(3)).await;
            let lobbies = deduplicate_and_filter_nostr_lobbies(&report.events, since);
            let reachable = report.reachable_relays.len();
            let failed = report.failed_relays.len();
            if let Ok(mut guard) = nostr_inbox.lock() && matches!(changes.has_changed(), Ok(false)) {
                let count = lobbies.len();
                guard.nostr_discovered = Some(lobbies);
                if reachable == 0 && failed > 0 {
                    let first_err = report.failed_relays.first().map_or_else(
                        || String::from("relays unreachable"),
                        |(u, e)| format!("{u}: {e}"),
                    );
                    let msg = format!(
                        "All {failed} Nostr relay(s) unreachable ({first_err}) — use LAN or Direct rw1: ticket."
                    );
                    guard.nostr_error = Some(Some(msg.clone()));
                    guard.relay_status = Some(msg);
                } else {
                    guard.nostr_error = Some(if failed > 0 {
                        Some(format!(
                            "{reachable}/{} relays reachable ({failed} failed)",
                            reachable + failed
                        ))
                    } else {
                        None
                    });
                    guard.relay_status = Some(if count > 0 {
                        format!(
                            "Discovered {count} live Nostr P2P lobby(ies) from {reachable} relay(s)."
                        )
                    } else {
                        format!(
                            "Discovery complete ({reachable} relay(s) OK): 0 remote lobbies active."
                        )
                    });
                }
            }
        }));
    }

    /// Drains non-blocking network events (discovered LAN/Nostr lobbies, accepted QUIC peers,
    /// `2..=10` player roster sync, lobby chat, reconnect/resync control messages, disconnects,
    /// and incoming/relayed `LockstepTurn` frames) without blocking `144 Hz` UI.
    #[allow(clippy::too_many_lines)]
    pub fn poll_network_events(&mut self) {
        const MAX_BUFFERED_RESYNC_TURNS: usize = 4_096;

        // Keep shared accept-loop gate strictly synced with `self.match_active` even if callers
        // toggle the public field directly.
        if let Ok(mut st) = self.host_accept_state.lock() {
            st.match_active = self.match_active;
        }
        if self.is_host && !self.match_active {
            let clamped = self.max_players.clamp(2, 10);
            if self.lobby_rules.max_players != clamped {
                self.lobby_rules.max_players = clamped;
                self.host_lobby_rules.max_players = clamped;
                if !self.active_links.is_empty() {
                    self.broadcast_lobby_rules();
                }
            }
        }

        let bound_result = self
            .inbox
            .lock()
            .ok()
            .and_then(|mut guard| guard.endpoint_bound.take());
        if let Some(res) = bound_result {
            self.endpoint_binding_in_progress = false;
            match res {
                Ok((ep, punch_sock)) => {
                    // P2CU-022: If a synchronous `host_room()`/`connect_to_ticket()` already bound
                    // an active endpoint while background warming was in flight, close and discard
                    // the late warmed endpoint instead of overwriting the live socket!
                    let active_ep = if let Some(existing) = self.endpoint.clone() {
                        ep.close();
                        existing
                    } else {
                        self.discovered_public_addr = ep.public_addr();
                        self.endpoint = Some(Arc::clone(&ep));
                        self.punch_socket = punch_sock;
                        ep
                    };
                    if let Some((req_gen, mode, map, mod_hash)) = self.pending_host_request.take() {
                        if req_gen == self.session_gen
                            && let Err(err) = self
                                .finish_host_room_with_endpoint(&active_ep, mode, &map, mod_hash)
                        {
                            self.disconnect_p2p();
                            self.status_message = format!("Host room failed: {err}");
                        }
                    } else if let Some(dial_req) = self.pending_dial_request.take()
                        && dial_req.session_gen == self.session_gen
                    {
                        self.spawn_dial_with_endpoint(active_ep, dial_req);
                    }
                }
                Err(err) => {
                    if self.is_host
                        || self.hosting_in_progress
                        || self.pending_host_request.is_some()
                    {
                        self.disconnect_p2p();
                    } else {
                        self.hosting_in_progress = false;
                        self.connecting_in_progress = false;
                        self.reconnect_in_progress = false;
                        self.pending_host_request = None;
                        self.pending_dial_request = None;
                    }
                    self.status_message = format!("QUIC endpoint bind failed: {err}");
                }
            }
        }

        let newly_connected: Vec<(u64, ActiveP2pLink)> = self
            .pending_links
            .lock()
            .map_or_else(|_| Vec::new(), |mut queue| std::mem::take(&mut *queue));
        for (link_gen, link) in newly_connected {
            if link_gen != self.session_gen {
                link.conn.close("stale session link discarded");
                let _ = link.shutdown_tx.send(true);
                continue;
            }
            self.install_connected_link(link);
        }

        if let Ok(mut guard) = self.inbox.lock() {
            if let Some((fin_gen, connect_res)) = guard.connect_finished.take()
                && fin_gen == self.session_gen
            {
                self.connecting_in_progress = false;
                match connect_res {
                    Ok((ticket, map_id_hint, _is_reconnect)) => {
                        self.active_lobby_map_hash = Some(ticket.map_hash);
                        if let Some(id) = map_id_hint {
                            self.active_lobby_map_id = Some(id);
                        }
                        // Stay in MultiplayerLobby receiving PeerRosterUpdate & LobbyChat;
                        // Guest launches ONLY when Host sends authoritative NetMessage::StartMatch!
                    }
                    Err(msg) => {
                        if !self.reconnect_in_progress {
                            self.active_lobby_map_hash = None;
                            self.active_lobby_map_id = None;
                        }
                        self.reconnect_in_progress = false;
                        self.status_message = msg;
                    }
                }
            }
            if let Some(lan_err) = guard.lan_error.take() {
                self.last_lan_error = lan_err;
            }
            if let Some(nostr_err) = guard.nostr_error.take() {
                self.last_nostr_error = nostr_err;
            }
            if let Some(anns) = guard.lan_discovered.take() {
                self.lan_lobbies = anns
                    .into_iter()
                    .map(|a| {
                        announcement_to_discovered(
                            a,
                            P2pMode::LanDiscovery,
                            self.last_local_mod_hash,
                        )
                    })
                    .collect();
            }
            if let Some(anns) = guard.nostr_discovered.take() {
                self.nostr_lobbies = anns
                    .into_iter()
                    .map(|a| {
                        announcement_to_discovered(a, P2pMode::NostrP2p, self.last_local_mod_hash)
                    })
                    .collect();
            }
            if let Some(last) = guard.relay_status.take() {
                self.status_message = last;
            }
            if let Some(last) = guard.status_updates.pop() {
                guard.status_updates.clear();
                self.status_message = last;
            }
        }

        // Drain incoming QUIC control messages & epoch-stamped lockstep turns across all `2..=10` peers
        let mut disconnected_players: Vec<PlayerId> = Vec::new();
        let mut turns_to_relay: Vec<(PlayerId, u32, LockstepTurn)> = Vec::new();
        let mut chats_to_relay: Vec<(PlayerId, PeerId, String, String)> = Vec::new();
        let mut typed_chats_to_relay: Vec<(PlayerId, String, TeamId, bool, bool, String)> =
            Vec::new();
        let mut spectator_updates_to_relay: Vec<(PlayerId, bool)> = Vec::new();
        let mut desync_alerts_to_relay: Vec<(PlayerId, DesyncReport)> = Vec::new();
        let mut kicked_locally: Option<String> = None;
        let mut incoming_controls: Vec<(PlayerId, NetMessage)> = Vec::new();
        let mut incoming_turns: Vec<(PlayerId, u32, LockstepTurn)> = Vec::new();

        for (&remote_player, link) in &mut self.active_links {
            let mut closed = false;
            loop {
                match link.control_rx.try_recv() {
                    Ok(msg) => incoming_controls.push((remote_player, msg)),
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        closed = true;
                        break;
                    }
                }
            }
            loop {
                match link.turn_rx.try_recv() {
                    Ok((epoch, turn)) => incoming_turns.push((remote_player, epoch, turn)),
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        closed = true;
                        break;
                    }
                }
            }
            if closed {
                disconnected_players.push(remote_player);
            }
        }

        for (from_player, msg) in incoming_controls {
            let from_host = !self.is_host && from_player == PlayerId(0);
            match msg {
                NetMessage::LaunchEpoch(epoch) if from_host => {
                    if epoch != self.launch_epoch {
                        self.pending_match_launch = None;
                    }
                    self.launch_epoch = epoch;
                }
                NetMessage::RoomSetup { locked, starts } if from_host && !self.match_active => {
                    self.room_locked = locked;
                    self.starts = starts;
                    self.lobby_setup_rev = self.lobby_setup_rev.wrapping_add(1);
                }
                NetMessage::RequestMove(start) if self.is_host => {
                    self.apply_move(from_player, start);
                }
                NetMessage::MatchPause(at)
                    if from_host
                        && (self.match_active
                            || self.pending_match_launch.is_some()
                            || self.reconnect_in_progress
                            || self.pending_state_resync.is_some()) =>
                {
                    self.controls.pause_at = at;
                }
                NetMessage::SurrenderVote(epoch)
                    if self.is_host && self.match_active && epoch == self.launch_epoch =>
                {
                    self.controls.requests.insert(from_player);
                }
                NetMessage::SurrenderProgress { votes, eligible }
                    if from_host
                        && (self.match_active
                            || self.pending_match_launch.is_some()
                            || self.reconnect_in_progress
                            || self.pending_state_resync.is_some()) =>
                {
                    self.controls.prompt = (votes > 0).then_some((votes, eligible));
                }
                NetMessage::EpochTurn { epoch, turn }
                    if from_host
                        && (self.match_active
                            || self.pending_match_launch.is_some()
                            || self.reconnect_in_progress
                            || self.pending_state_resync.is_some())
                        && turn.player == PlayerId(0)
                        && turn.commands.iter().all(|c| c.player == turn.player) =>
                {
                    incoming_turns.push((from_player, epoch, turn));
                }
                NetMessage::SurrenderTurn {
                    epoch,
                    turn,
                    players,
                } if from_host
                    && turn.player == PlayerId(0)
                    && (self.match_active
                        || self.pending_match_launch.is_some()
                        || self.reconnect_in_progress
                        || self.pending_state_resync.is_some())
                    && turn.commands.iter().all(|c| c.player == turn.player) =>
                {
                    self.controls.decisions.insert((epoch, turn.tick), players);
                    incoming_turns.push((from_player, epoch, turn));
                }
                msg @ NetMessage::MatchStatistics { .. }
                    if from_host
                        && (self.match_active
                            || self.reconnect_in_progress
                            || self.pending_state_resync.is_some()) =>
                {
                    self.controls.statistics = Some(msg);
                }
                NetMessage::StartMatch {
                    seed,
                    map_id,
                    rules,
                } => {
                    if !from_host || self.match_active {
                        continue;
                    }
                    // Ignore duplicate identical StartMatch for the same epoch/map/seed, but allow
                    // superseding a stale pending launch from an earlier epoch (`P1-30`).
                    if self.pending_match_launch.as_ref().is_some_and(|p| {
                        p.launch_epoch == self.launch_epoch
                            && p.map_id.as_deref() == Some(map_id.as_str())
                            && p.seed == Some(seed)
                    }) {
                        continue;
                    }
                    self.controls = MatchControls::default();
                    self.pending_desync_report = None;
                    self.pending_kick_resync = false;
                    self.pending_host_all_guests_kicked = false;
                    self.pending_return_to_battleroom = false;
                    self.active_lobby_fog_mode = Some(rules.fog_mode);
                    self.max_players = rules.max_players.clamp(2, 10);
                    self.mp_player_colors = rules.player_colors.clone();
                    self.lobby_rules = rules;
                    self.sync_mp_player_starting_units_from_rules();
                    self.active_lobby_seed = Some(seed);
                    self.active_lobby_map_id = Some(map_id.clone());
                    self.pending_match_launch = Some(PendingMatchLaunch {
                        launch_epoch: self.launch_epoch,
                        map_id: Some(map_id),
                        seed: Some(seed),
                        setup_rev: self.lobby_setup_rev,
                    });
                }
                NetMessage::LobbyRulesSync(synced_rules) => {
                    if !from_host || self.match_active {
                        continue;
                    }
                    self.active_lobby_fog_mode = Some(synced_rules.fog_mode);
                    self.max_players = synced_rules.max_players.clamp(2, 10);
                    self.mp_player_colors = synced_rules.player_colors.clone();
                    self.lobby_rules = synced_rules;
                    self.sync_mp_player_starting_units_from_rules();
                    self.lobby_setup_rev = self.lobby_setup_rev.wrapping_add(1);
                }
                NetMessage::PeerRosterUpdate { peers } => {
                    if !from_host {
                        continue;
                    }
                    self.lobby_setup_rev = self.lobby_setup_rev.wrapping_add(1);
                    self.lobby_ai_slots.clear();
                    for entry in &peers {
                        if let Some(diff) = entry.ai_difficulty.and_then(lobby_ai_diff_from_code) {
                            self.lobby_ai_slots.insert(entry.player, diff);
                        }
                    }
                    self.roster = peers;
                    self.spectators
                        .retain(|pid| self.roster.iter().any(|p| p.player == *pid));
                    self.sync_peers_from_roster();
                    if self.match_active
                        && self.awaiting_peer_resync
                        && self.roster.iter().all(|p| p.connected)
                    {
                        // All peers back online right ahead of Host's StateResyncEpoch — discard
                        // any stale pre-disconnect turns so only fresh post-resync turns remain.
                        let cur_epoch = self
                            .lockstep_session
                            .as_ref()
                            .map_or(0, LockstepSession::resync_epoch);
                        self.buffered_resync_turns.retain(|(ep, _)| *ep > cur_epoch);
                    }
                    if !self.match_active {
                        let connected_humans = self
                            .roster
                            .iter()
                            .filter(|p| p.connected && !p.is_ai())
                            .count();
                        if connected_humans >= 2 {
                            let player_ids = self.lockstep_roster_player_ids();
                            let needs_rebuild = self
                                .lockstep_session
                                .as_ref()
                                .is_none_or(|s| s.players() != player_ids);
                            if needs_rebuild {
                                let mut session =
                                    LockstepSession::new(self.local_player_slot, player_ids);
                                session.bootstrap_initial_turns();
                                self.lockstep_session = Some(session);
                            }
                        }
                    }
                }
                NetMessage::LobbyChat {
                    from,
                    sender_name,
                    text,
                } => {
                    // Reject oversized chat frames on receive to stop 4 MiB memory/relay amplification
                    if sender_name.len() > MAX_LOBBY_CHAT_SENDER_BYTES
                        || text.len() > MAX_LOBBY_CHAT_TEXT_BYTES
                    {
                        continue;
                    }
                    if !self.allow_peer_chat_message(from_player, Instant::now()) {
                        continue;
                    }
                    // On Host, bind sender identity AND display name strictly to the authoritative
                    // `self.roster` entry for `from_player` (never trust client-supplied `sender_name`!).
                    let authenticated_from = if self.is_host {
                        self.active_links
                            .get(&from_player)
                            .map_or(from, |l| l.remote_peer)
                    } else {
                        from
                    };
                    let display_sender = if self.is_host {
                        self.roster
                            .iter()
                            .find(|p| {
                                p.player == from_player
                                    || (!p.is_ai() && p.peer_id == authenticated_from)
                            })
                            .map_or_else(
                                || format!("P{}", from_player.0 + 1),
                                |p| {
                                    truncate_utf8_bytes(&p.player_name, MAX_LOBBY_CHAT_SENDER_BYTES)
                                },
                            )
                    } else if sender_name.trim().is_empty() {
                        self.roster
                            .iter()
                            .find(|p| !p.is_ai() && p.peer_id == authenticated_from)
                            .map_or_else(
                                || format!("P{}", from_player.0 + 1),
                                |p| {
                                    truncate_utf8_bytes(&p.player_name, MAX_LOBBY_CHAT_SENDER_BYTES)
                                },
                            )
                    } else {
                        sender_name.clone()
                    };
                    self.lobby_chat.push((display_sender.clone(), text.clone()));
                    if self.lobby_chat.len() > 32 {
                        self.lobby_chat.remove(0);
                    }
                    // P4CU-003: Never forward or relay `LobbyChat` as in-game chat while a match
                    // is active; active-match chat uses strictly typed `NetMessage::InGameChat`.
                    if self.is_host && !self.match_active {
                        chats_to_relay.push((
                            from_player,
                            authenticated_from,
                            display_sender,
                            text,
                        ));
                    }
                }
                NetMessage::AuthenticatedReconnectRequest {
                    peer_id,
                    player_name,
                    room_code,
                    map_hash,
                    mod_bundle_hash,
                    proof,
                } => {
                    if self.is_host && self.match_active && from_player != PlayerId(0) {
                        let link_matches =
                            self.active_links.get(&from_player).is_some_and(|link| {
                                link.remote_peer == peer_id
                                    && peer_id != self.local_peer
                                    && link.conn.is_peer_authenticated()
                            });
                        let in_roster = self
                            .roster
                            .iter()
                            .any(|p| p.player == from_player && p.peer_id == peer_id);
                        let eligible = self.resync_eligible_players.contains(&from_player)
                            || self
                                .active_links
                                .get(&from_player)
                                .is_some_and(|link| link.resync_eligible);
                        let already_queued = self
                            .pending_resync_requests
                            .iter()
                            .any(|(pid, _, _)| *pid == from_player);
                        let now_inst = Instant::now();
                        let rate_limited = self
                            .last_resync_request_at
                            .get(&from_player)
                            .is_some_and(|&prev| {
                                now_inst.saturating_duration_since(prev) < RECONNECT_RESYNC_COOLDOWN
                            });
                        let host_cert_fp = self
                            .endpoint
                            .as_ref()
                            .map(|ep| ep.identity().cert_fingerprint());
                        if !link_matches || !in_roster {
                            self.status_message = format!(
                                "AuthenticatedReconnectRequest from P{} rejected: peer identity mismatch.",
                                from_player.0 + 1
                            );
                        } else if !eligible || already_queued || rate_limited {
                            self.status_message = format!(
                                "AuthenticatedReconnectRequest from P{} throttled (already synced or rate-limited).",
                                from_player.0 + 1
                            );
                        } else if let Some(cert_fp) = host_cert_fp {
                            let Some(expected_map_hash) = self.active_lobby_map_hash else {
                                self.status_message = String::from(
                                    "Authenticated reconnect rejected: host map hash unavailable.",
                                );
                                continue;
                            };
                            match verify_authenticated_reconnect_request(
                                peer_id,
                                cert_fp,
                                &self.host_room_code,
                                expected_map_hash,
                                self.last_local_mod_hash,
                                &room_code,
                                map_hash,
                                mod_bundle_hash,
                                &proof,
                            ) {
                                Ok(()) => {
                                    self.resync_eligible_players.remove(&from_player);
                                    if let Some(link) = self.active_links.get_mut(&from_player) {
                                        link.resync_eligible = false;
                                    }
                                    self.last_resync_request_at.insert(from_player, now_inst);
                                    self.pending_resync_requests.push((
                                        from_player,
                                        peer_id,
                                        truncate_utf8_bytes(
                                            &player_name,
                                            MAX_LOBBY_CHAT_SENDER_BYTES,
                                        ),
                                    ));
                                }
                                Err(err) => {
                                    self.status_message =
                                        format!("Authenticated reconnect rejected: {err}");
                                }
                            }
                        }
                    }
                }
                NetMessage::StateResyncEpoch {
                    resync_epoch,
                    target_tick,
                    save_bytes,
                    players,
                    input_delay_ticks,
                } => {
                    if !from_host {
                        continue;
                    }
                    let current_epoch = self
                        .lockstep_session
                        .as_ref()
                        .map_or(0, LockstepSession::resync_epoch);
                    // P2CU-079: Reject stale OR duplicate same-epoch resync while an active
                    // match lockstep session is already running at `current_epoch`.
                    if resync_epoch < current_epoch
                        || (self.match_active
                            && self.lockstep_session.is_some()
                            && resync_epoch == current_epoch)
                    {
                        continue;
                    }
                    self.pending_state_resync = Some(IncomingStateResync {
                        resync_epoch,
                        target_tick,
                        save_bytes,
                        players,
                        input_delay_ticks,
                    });
                    self.reconnect_in_progress = false;
                }
                NetMessage::PeerDisconnected { player, reason, .. } => {
                    if !from_host {
                        continue;
                    }
                    // Returning guest joining an active match via `MultiplayerLobby`: Host notifies
                    // us with `PeerDisconnected` for our own slot -> automatically send signed
                    // `AuthenticatedReconnectRequest` so we transition cleanly into `InGame` (`[H-6]`).
                    if !self.match_active
                        && player == self.local_player_slot
                        && !self.reconnect_in_progress
                        && let Some(host_link) = self.active_links.get(&PlayerId(0))
                        && let Some(meta) = host_link.reconnect_meta.clone()
                        && let Ok(auth_req) = build_authenticated_reconnect_msg(
                            self.keypair.as_ref(),
                            self.local_peer,
                            meta.host_cert_fingerprint,
                            self.callsign.clone(),
                            meta.room_code,
                            meta.local_map_hash,
                            meta.local_mod_hash,
                        )
                    {
                        if host_link.control_tx.send(auth_req).is_ok() {
                            self.reconnect_in_progress = true;
                            self.status_message = String::from(
                                "Rejoining active match — awaiting StateResync from Host...",
                            );
                        }
                        continue;
                    }
                    if let Some(entry) = self.roster.iter_mut().find(|p| p.player == player) {
                        entry.connected = false;
                    }
                    self.sync_peers_from_roster();
                    if self.match_active {
                        self.awaiting_peer_resync = true;
                        let cur_epoch = self
                            .lockstep_session
                            .as_ref()
                            .map_or(0, LockstepSession::resync_epoch);
                        self.buffered_resync_turns.retain(|(ep, _)| *ep > cur_epoch);
                    }
                    let msg_txt = format!(
                        "PEER P{} DISCONNECTED ({reason}) — awaiting reconnect.",
                        player.0 + 1
                    );
                    self.status_message.clone_from(&msg_txt);
                    self.disconnected_reason = Some(msg_txt);
                }
                NetMessage::PeerDisconnectedAtTick {
                    player,
                    effective_tick,
                    reason,
                    ..
                } => {
                    if !from_host {
                        continue;
                    }
                    if let Some(session) = &mut self.lockstep_session {
                        let _ = session.remove_player_from_tick(player, effective_tick);
                    }
                    self.spectators.remove(&player);
                    self.roster.retain(|p| p.player != player);
                    self.sync_peers_from_roster();
                    self.buffered_resync_turns.retain(|(_, turn)| {
                        !(turn.player == player && turn.tick >= effective_tick)
                    });
                    self.pending_dropped_players
                        .push((player, effective_tick, reason.clone()));
                    if self.offline_roster_players().is_empty() {
                        self.awaiting_peer_resync = false;
                        self.disconnected_reason = None;
                    }
                    self.status_message = format!(
                        "PEER P{} DROPPED AT TICK {} ({reason}).",
                        player.0 + 1,
                        effective_tick.0
                    );
                }
                NetMessage::ReadyState { peer, ready } => {
                    if self.match_active {
                        continue;
                    }
                    let verified_peer = if self.is_host {
                        self.active_links
                            .get(&from_player)
                            .map_or(peer, |l| l.remote_peer)
                    } else {
                        peer
                    };
                    if let Some(entry) = self
                        .roster
                        .iter_mut()
                        .find(|p| !p.is_ai() && p.peer_id == verified_peer)
                    {
                        entry.ready = ready;
                    }
                    self.sync_peers_from_roster();
                    if self.is_host {
                        self.broadcast_roster_update();
                    }
                }
                NetMessage::DesyncAlert(report) => {
                    if !self.match_active {
                        continue;
                    }
                    self.status_message = format!(
                        "PEER DESYNC ALERT at tick {} ({:?})",
                        report.tick.0, report.diverged_subsystems
                    );
                    if self.pending_desync_report.is_none() {
                        self.pending_desync_report = Some(report.clone());
                    }
                    if self.is_host {
                        desync_alerts_to_relay.push((from_player, report));
                    }
                }
                NetMessage::InGameChat {
                    sender_name,
                    team,
                    team_only,
                    text,
                } => {
                    if sender_name.len() > MAX_CHAT_SENDER_BYTES
                        || text.len() > MAX_CHAT_TEXT_BYTES
                        || text.trim().is_empty()
                    {
                        continue;
                    }
                    if !self.allow_peer_chat_message(from_player, Instant::now()) {
                        continue;
                    }
                    // P1-29: Derive channel at Host from the originating roster seat; on Guests,
                    // honor the explicit relayed wire audience (`team_only`, `team`) independently
                    // of whether the forwarding Host (`PlayerId(0)`) is observing!
                    let sender_is_spectator = if self.is_host {
                        self.spectators.contains(&from_player)
                    } else {
                        team_only && team == SPECTATOR_CHAT_TEAM
                    };
                    let effective_team = if team_only && sender_is_spectator {
                        SPECTATOR_CHAT_TEAM
                    } else if self.is_host {
                        self.roster
                            .iter()
                            .find(|p| p.player == from_player)
                            .map_or(team, |p| TeamId(p.team))
                    } else {
                        team
                    };
                    let display_sender = if self.is_host {
                        // Host ALWAYS overwrites sender_name from authoritative `self.roster` so
                        // Guests can never spoof another player's callsign in InGameChat!
                        self.roster
                            .iter()
                            .find(|p| p.player == from_player)
                            .map_or_else(
                                || format!("P{}", from_player.0 + 1),
                                |p| truncate_utf8_bytes(&p.player_name, MAX_CHAT_SENDER_BYTES),
                            )
                    } else if sender_name.trim().is_empty() {
                        self.roster
                            .iter()
                            .find(|p| p.player == from_player)
                            .map_or_else(
                                || format!("P{}", from_player.0 + 1),
                                |p| truncate_utf8_bytes(&p.player_name, MAX_CHAT_SENDER_BYTES),
                            )
                    } else {
                        sender_name
                    };
                    let local_is_spectator = self.spectators.contains(&self.local_player_slot);
                    let local_team = self
                        .roster
                        .iter()
                        .find(|p| p.player == self.local_player_slot)
                        .map_or(TeamId(self.local_player_slot.0 % 2), |p| TeamId(p.team));
                    let can_deliver_locally = if !team_only {
                        true
                    } else if sender_is_spectator {
                        local_is_spectator
                    } else {
                        !local_is_spectator && local_team == effective_team
                    };
                    if can_deliver_locally {
                        self.incoming_typed_in_game_chats.push((
                            display_sender.clone(),
                            effective_team,
                            team_only,
                            text.clone(),
                        ));
                        if self.incoming_typed_in_game_chats.len() > 64 {
                            self.incoming_typed_in_game_chats.remove(0);
                        }
                    }
                    if self.is_host {
                        typed_chats_to_relay.push((
                            from_player,
                            display_sender,
                            effective_team,
                            team_only,
                            sender_is_spectator,
                            text,
                        ));
                    }
                }
                NetMessage::KickPlayer {
                    target_player,
                    reason,
                } => {
                    if !from_host || reason.len() > MAX_KICK_REASON_BYTES {
                        continue;
                    }
                    let clean_reason = if reason.trim().is_empty() {
                        String::from("Kicked by host")
                    } else {
                        reason
                    };
                    if target_player == self.local_player_slot {
                        kicked_locally = Some(clean_reason);
                    } else {
                        self.roster.retain(|p| p.player != target_player);
                        self.spectators.remove(&target_player);
                        self.sync_peers_from_roster();
                        self.status_message = format!(
                            "Player P{} was kicked ({clean_reason}).",
                            target_player.0 + 1
                        );
                    }
                }
                NetMessage::SetSpectator { player, spectator } => {
                    if self.is_host {
                        if self.match_active
                            || self.lobby_rules.lock_teams
                            || player != from_player
                            || self.is_lobby_ai(player)
                            || !self.roster.iter().any(|p| p.player == player)
                        {
                            // Reject unauthorized / mid-match / locked-team spectator change and
                            // echo authoritative spectator state back to the requesting guest.
                            if let Some(link) = self.active_links.get(&from_player) {
                                let _ = link.control_tx.send(NetMessage::SetSpectator {
                                    player: from_player,
                                    spectator: self.spectators.contains(&from_player),
                                });
                            }
                            continue;
                        }
                        let changed = if spectator {
                            self.spectators.insert(player)
                        } else {
                            self.spectators.remove(&player)
                        };
                        if changed {
                            self.starts.remove(&player);
                            let removed_override =
                                spectator && self.remove_mp_player_starting_unit(player);
                            self.reset_human_ready_states();
                            self.broadcast_roster_update();
                            if removed_override {
                                self.broadcast_lobby_rules();
                            }
                        }
                        spectator_updates_to_relay.push((player, spectator));
                    } else if from_host {
                        if spectator {
                            self.spectators.insert(player);
                        } else {
                            self.spectators.remove(&player);
                        }
                    }
                }
                NetMessage::RequestTeamChange { team } => {
                    if self.is_host
                        && !self.match_active
                        && !self.lobby_rules.lock_teams
                        && !self.spectators.contains(&from_player)
                    {
                        let max_t = self.max_players.clamp(2, 10);
                        let mut team_changed = false;
                        if team.0 < max_t
                            && let Some(entry) =
                                self.roster.iter_mut().find(|p| p.player == from_player)
                            && entry.team != team.0
                        {
                            entry.team = team.0;
                            team_changed = true;
                        }
                        if team_changed {
                            let _ = self.reset_human_ready_states();
                            self.sync_peers_from_roster();
                            self.broadcast_roster_update();
                        }
                    }
                }
                NetMessage::RequestColorChange { color_index } => {
                    if self.is_host
                        && !self.match_active
                        && self.pending_match_launch.is_none()
                        && from_player != PlayerId(0)
                        && usize::from(color_index) < MAX_PLAYER_COLOR_INDICES
                        && self
                            .roster
                            .iter()
                            .any(|p| p.player == from_player && p.connected && !p.is_ai())
                    {
                        self.set_mp_player_color(from_player, color_index);
                        self.broadcast_lobby_rules();
                    }
                }
                NetMessage::ReturnToBattleroom => {
                    if !from_host {
                        continue;
                    }
                    self.reset_transient_match_state_for_battleroom();
                    self.pending_return_to_battleroom = true;
                    self.status_message = String::from("Host returned everyone to the battleroom.");
                }
                _ => {}
            }
        }

        if let Some(reason) = kicked_locally {
            self.disconnect_p2p();
            self.kicked_reason = Some(reason.clone());
            self.status_message = format!("Kicked from room: {reason}");
            self.disconnected_reason = Some(format!("Kicked from room: {reason}"));
            return;
        }

        // Host relays LobbyChat to all other connected peers (`3..=10` player lobbies)
        for (sender_slot, from, sender_name, text) in chats_to_relay {
            let relay_msg = NetMessage::LobbyChat {
                from,
                sender_name,
                text,
            };
            for (&other_slot, link) in &self.active_links {
                if other_slot != sender_slot {
                    let _ = link.control_tx.send(relay_msg.clone());
                }
            }
        }

        // Host relays typed InGameChat (strictly isolating Spectator `team_only` chat from combatants!)
        for (sender_slot, sender_name, team, team_only, sender_is_spectator, text) in
            typed_chats_to_relay
        {
            let relay_msg = NetMessage::InGameChat {
                sender_name,
                team,
                team_only,
                text,
            };
            for (&other_slot, link) in &self.active_links {
                if other_slot == sender_slot {
                    continue;
                }
                if team_only {
                    let recipient_is_spectator = self.spectators.contains(&other_slot);
                    if sender_is_spectator {
                        if !recipient_is_spectator {
                            continue;
                        }
                    } else {
                        let same_team = !recipient_is_spectator
                            && self
                                .roster
                                .iter()
                                .any(|p| p.player == other_slot && TeamId(p.team) == team);
                        if !same_team {
                            continue;
                        }
                    }
                }
                let _ = link.control_tx.send(relay_msg.clone());
            }
        }

        // Host relays DesyncAlert to all other connected peers so every peer pauses with diagnostic!
        for (sender_slot, report) in desync_alerts_to_relay {
            let alert = NetMessage::DesyncAlert(report);
            for (&other_slot, link) in &self.active_links {
                if other_slot != sender_slot {
                    let _ = link.control_tx.send(alert.clone());
                }
            }
        }

        // Host relays SetSpectator updates to all other connected peers
        for (player, spectator) in spectator_updates_to_relay {
            let relay_msg = NetMessage::SetSpectator { player, spectator };
            for link in self.active_links.values() {
                let _ = link.control_tx.send(relay_msg.clone());
            }
        }

        // Process incoming epoch-stamped LockstepTurns and queue host-star relays for `3..=10`
        // players. Pre-resync turns (`epoch != session.resync_epoch()`) are strictly fenced and
        // NEVER inserted into LockstepBuffer or relayed to other peers!
        //
        // Because QUIC control and turn streams are independent, Host's first post-resync
        // `EpochTurn(epoch = N+1)` can arrive on a Guest BEFORE `StateResyncEpoch(resync_epoch = N+1)`
        // finishes arriving/reassembling on the control stream (for example immediately after
        // `PeerDisconnectedAtTick` clears `awaiting_peer_resync`). Buffer any Guest future-epoch
        // turn (`epoch > active_epoch`) into `buffered_resync_turns` so `apply_local_resync_session`
        // replays it cleanly without lockstep deadlock, while immediately discarding stale
        // `epoch < active_epoch` turns.
        let defer_for_resync = !self.is_host
            && (!self.match_active
                || self.reconnect_in_progress
                || self.awaiting_peer_resync
                || self.pending_state_resync.is_some());
        let active_epoch = self
            .lockstep_session
            .as_ref()
            .map_or(0, LockstepSession::resync_epoch);
        let mut detected_desyncs: Vec<DesyncReport> = Vec::new();
        let allow_rejoin_turn =
            !self.is_host && (self.reconnect_in_progress || self.pending_state_resync.is_some());
        for (from_player, epoch, turn) in incoming_turns {
            // The first turns can beat StartMatch or StateResyncEpoch over the independent turn
            // stream (`P2CU-006`). Retain turns for the upcoming match OR an active lobby rejoin.
            if !self.match_active
                && (self.is_host || (!allow_rejoin_turn && epoch != self.launch_epoch))
            {
                continue;
            }
            if self.is_host {
                if self.match_active
                    && let Some(link) = self.active_links.get_mut(&from_player)
                {
                    link.resync_eligible = false;
                }
                if epoch != active_epoch {
                    // Strictly drop stale pre-resync in-flight turns so they NEVER poison Host's
                    // post-resync LockstepBuffer or get relayed to reconnecting peers!
                    continue;
                }
                turns_to_relay.push((from_player, epoch, turn.clone()));
            } else if epoch < active_epoch {
                // Guest: immediately skip stale pre-resync turns (never buffer them).
                continue;
            }
            if defer_for_resync || (!self.is_host && epoch > active_epoch) {
                if let Some(slot) = self
                    .buffered_resync_turns
                    .iter_mut()
                    .find(|(ep, t)| *ep == epoch && t.tick == turn.tick && t.player == turn.player)
                {
                    *slot = (epoch, turn);
                } else if self.buffered_resync_turns.len() < MAX_BUFFERED_RESYNC_TURNS {
                    self.buffered_resync_turns.push((epoch, turn));
                }
            } else if let Some(session) = &mut self.lockstep_session
                && let Err(report) = session.receive_remote_turn_for_epoch(epoch, turn)
            {
                detected_desyncs.push(*report);
            }
        }
        for report in detected_desyncs {
            self.record_and_broadcast_desync(report, true);
        }

        for (sender_slot, epoch, turn) in turns_to_relay {
            for (&other_slot, link) in &self.active_links {
                if other_slot != sender_slot {
                    let _ = link.relayed_turn_tx.send((epoch, turn.clone()));
                }
            }
        }

        if !disconnected_players.is_empty() {
            self.handle_disconnected_players(disconnected_players, "QUIC stream closed");
        }
    }

    fn handle_disconnected_players(
        &mut self,
        mut disconnected_players: Vec<PlayerId>,
        stream_reason: &str,
    ) {
        disconnected_players.sort();
        disconnected_players.dedup();
        let mut last_reason = None;
        for pid in disconnected_players {
            if let Some(link) = self.active_links.remove(&pid) {
                link.conn.close(stream_reason);
                let _ = link.shutdown_tx.send(true);
                self.peer_chat_timestamps.remove(&pid);
                if self.is_host
                    && let Ok(mut st) = self.host_accept_state.lock()
                {
                    st.active_slots.remove(&pid);
                    if !self.match_active {
                        // Pre-launch lobby disconnect: free the slot immediately so new guests can join!
                        st.slot_assignments.remove(&link.remote_peer);
                    }
                }
                if self.match_active {
                    if self.is_host {
                        self.resync_eligible_players.insert(pid);
                    }
                    if let Some(entry) = self.roster.iter_mut().find(|p| p.player == pid) {
                        entry.connected = false;
                    }
                    let reason = if self.is_host {
                        format!(
                            "PEER P{} ({}) DISCONNECTED — {stream_reason}. Match paused (awaiting reconnect).",
                            pid.0 + 1,
                            link.remote_name
                        )
                    } else {
                        format!(
                            "REMOTE PEER DISCONNECTED — {stream_reason}. Click RECONNECT to resume."
                        )
                    };
                    if self.is_host {
                        let notice = NetMessage::PeerDisconnected {
                            player: pid,
                            peer: link.remote_peer,
                            reason: stream_reason.to_owned(),
                        };
                        for other in self.active_links.values() {
                            let _ = other.control_tx.send(notice.clone());
                        }
                    }
                    last_reason = Some(reason);
                } else {
                    self.roster.retain(|p| p.player != pid);
                    self.spectators.remove(&pid);
                    let _ = self.remove_mp_player_color(pid);
                    let _ = self.remove_mp_player_starting_unit(pid);
                    let notice_txt = if self.is_host {
                        format!(
                            "PEER P{} ({}) LEFT LOBBY — slot freed.",
                            pid.0 + 1,
                            link.remote_name
                        )
                    } else {
                        // Guest lost the Host link pre-launch: cleanly restore editable local lobby state
                        // (including `local_player_slot = PlayerId(0)`) so Guest is never wedged!
                        if self.active_links.is_empty() {
                            self.reset_guest_lobby_after_host_disconnect();
                        }
                        String::from("DISCONNECTED FROM HOST LOBBY.")
                    };
                    self.status_message = notice_txt;
                }
            }
        }
        self.sync_peers_from_roster();
        if !self.match_active {
            self.rebuild_pre_launch_lockstep_session();
        }
        if self.is_host {
            self.broadcast_roster_update();
            if !self.match_active {
                self.broadcast_lobby_rules();
            }
            self.refresh_host_lobby_announcement();
        }
        if let Some(reason) = last_reason {
            self.status_message.clone_from(&reason);
            self.disconnected_reason = Some(reason);
        }
    }

    /// Produces and broadcasts all contiguous local [`LockstepTurn`]s required for `current_tick`
    /// stamped with the active `resync_epoch` over every active QUIC turn stream (`2..=10` players).
    pub fn send_local_lockstep_turn(
        &mut self,
        current_tick: Tick,
        local_commands: Vec<PlayerCommand>,
        checksum: Option<SimChecksums>,
    ) -> Option<LockstepTurn> {
        self.send_local_and_ai_lockstep_turns(
            current_tick,
            local_commands,
            BTreeMap::new(),
            checksum,
        )
    }

    /// Produces and broadcasts local [`LockstepTurn`]s PLUS (on Host) authoritative relayed
    /// [`LockstepTurn`]s for every Lobby AI slot in the active [`LockstepSession`], stamping
    /// each AI command with its own AI [`PlayerId`] and delivering it both into Host's local
    /// `LockstepSession` and to every connected Guest via `send_relayed_turn_with_epoch`.
    #[allow(clippy::too_many_lines)]
    pub fn send_local_and_ai_lockstep_turns(
        &mut self,
        current_tick: Tick,
        local_commands: Vec<PlayerCommand>,
        ai_commands: BTreeMap<PlayerId, Vec<PlayerCommand>>,
        checksum: Option<SimChecksums>,
    ) -> Option<LockstepTurn> {
        if self.is_host {
            for (ai_pid, cmds) in ai_commands {
                if !cmds.is_empty() {
                    self.pending_ai_turn_commands
                        .entry(ai_pid)
                        .or_default()
                        .extend(cmds);
                }
            }
        }
        // Sample the slowest active path every eight steps. A guest has just its host link.
        // The session drains a shrinking lead and bridges a growing one without overwrites.
        if current_tick.0.is_multiple_of(8)
            && let Some(sample) = self
                .active_links
                .values()
                .map(|link| link.conn.rtt_ms())
                .max()
            && let Some(session) = &mut self.lockstep_session
        {
            session.record_rtt_ms(sample);
        }
        let (epoch, turns, local_desync, ai_players) = {
            let session = self.lockstep_session.as_mut()?;
            let epoch = session.resync_epoch();
            for cmd in local_commands {
                session.queue_local_command(cmd);
            }
            let turns = session.produce_local_turns(current_tick, checksum);
            let local_desync = session.take_detected_desync();
            let ai_players: Vec<PlayerId> = if self.is_host {
                session
                    .players()
                    .iter()
                    .copied()
                    .filter(|&pid| {
                        self.lobby_ai_slots.contains_key(&pid)
                            || self.roster.iter().any(|p| p.player == pid && p.is_ai())
                    })
                    .collect()
            } else {
                Vec::new()
            };
            (epoch, turns, local_desync, ai_players)
        };
        if let Some(report) = local_desync {
            self.record_and_broadcast_desync(report, true);
        }

        let mut ai_turns_to_relay: Vec<LockstepTurn> = Vec::new();
        if self.is_host && !turns.is_empty() && !ai_players.is_empty() {
            let last_idx = turns.len().saturating_sub(1);
            for (idx, local_turn) in turns.iter().enumerate() {
                let is_final = idx == last_idx;
                for &ai_pid in &ai_players {
                    let raw_cmds = if is_final {
                        self.pending_ai_turn_commands
                            .remove(&ai_pid)
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    let mut stamped = Vec::with_capacity(raw_cmds.len());
                    let seq_counter = self.ai_turn_seq.entry(ai_pid).or_insert(1);
                    for command in raw_cmds {
                        let sequence = *seq_counter;
                        *seq_counter = seq_counter.saturating_add(1);
                        stamped.push(StampedCommand {
                            tick: local_turn.tick,
                            player: ai_pid,
                            sequence,
                            command,
                        });
                    }
                    let ai_turn = LockstepTurn {
                        tick: local_turn.tick,
                        input_delay_ticks: local_turn.input_delay_ticks,
                        player: ai_pid,
                        commands: stamped,
                        checksum: None,
                    };
                    if let Some(session) = &mut self.lockstep_session {
                        let _ = session.receive_remote_turn_for_epoch(epoch, ai_turn.clone());
                    }
                    ai_turns_to_relay.push(ai_turn);
                }
            }
        }

        if self.is_host
            && !self.controls.pending.is_empty()
            && let Some(first) = turns.first()
        {
            self.controls.decisions.insert(
                (epoch, first.tick),
                std::mem::take(&mut self.controls.pending)
                    .into_iter()
                    .collect(),
            );
        }
        let mut failed_players = Vec::new();
        for (&pid, link) in &self.active_links {
            let mut send_failed = false;
            for turn in &turns {
                if let Some(players) = self.controls.decisions.get(&(epoch, turn.tick))
                    && self.is_host
                {
                    send_failed |= link
                        .control_tx
                        .send(NetMessage::SurrenderTurn {
                            epoch,
                            turn: turn.clone(),
                            players: players.clone(),
                        })
                        .is_err();
                } else if self.is_host && self.controls.pause_at == Some(turn.tick) {
                    // The barrier turn must follow the pause announcement on the same FIFO.
                    send_failed |= link
                        .control_tx
                        .send(NetMessage::EpochTurn {
                            epoch,
                            turn: turn.clone(),
                        })
                        .is_err();
                } else if link.turn_tx.send((epoch, turn.clone())).is_err() {
                    send_failed = true;
                    break;
                }
            }
            if !send_failed {
                for ai_turn in &ai_turns_to_relay {
                    if link.relayed_turn_tx.send((epoch, ai_turn.clone())).is_err() {
                        send_failed = true;
                        break;
                    }
                }
            }
            if send_failed {
                failed_players.push(pid);
            }
        }
        if !failed_players.is_empty() {
            self.handle_disconnected_players(failed_players, "failed to send QUIC lockstep turn");
        }
        turns.into_iter().last()
    }

    /// Pops ready lockstep commands for `tick` when all connected peers have delivered their turns.
    ///
    /// # Errors
    /// Returns a formatted desync diagnostic string if remote peer checksums diverged.
    pub fn try_pop_ready_lockstep_commands(
        &mut self,
        tick: Tick,
    ) -> Result<Option<Vec<StampedCommand>>, String> {
        self.poll_network_events();
        if self.controls.pause_at.is_some_and(|at| tick >= at) {
            return Ok(None);
        }
        let pop_res = {
            let Some(session) = self.lockstep_session.as_mut() else {
                return Ok(None);
            };
            if !session.is_tick_ready(tick) {
                return Ok(None);
            }
            session.pop_ready_commands(tick)
        };
        match pop_res {
            Ok(cmds) => Ok(cmds),
            Err(report) => {
                let msg = format!(
                    "DESYNC at tick {} (subsystems: {:?})",
                    report.tick.0, report.diverged_subsystems
                );
                self.record_and_broadcast_desync(*report, true);
                Err(msg)
            }
        }
    }
}

fn announcement_to_discovered(
    ann: LobbyAnnouncement,
    mode: P2pMode,
    local_mod_hash: [u8; 32],
) -> DiscoveredLobby {
    let mod_hash_matches = ann.mod_bundle_hash == local_mod_hash;
    DiscoveredLobby {
        room_code: ann.room_code,
        host_name: ann.host_name,
        map_id: ann.map_id,
        biome: ann.biome,
        player_count: ann.player_count,
        max_players: ann.max_players,
        mode,
        mod_registry_hash: ann.mod_bundle_hash,
        map_hash: ann.map_hash,
        ticket_rw1: ann.ticket_rw1,
        mod_hash_matches,
        fog_mode: ann.fog_mode,
    }
}

fn build_peer_identity(
    local_peer: PeerId,
    keypair: Option<&NostrKeypair>,
) -> Result<PeerIdentity, String> {
    if let Some(kp) = keypair {
        PeerIdentity::generate_authenticated(kp.clone()).map_err(|e| e.to_string())
    } else {
        PeerIdentity::generate(local_peer).map_err(|e| e.to_string())
    }
}

fn build_authenticated_reconnect_msg(
    keypair: Option<&NostrKeypair>,
    local_peer: PeerId,
    host_cert_fingerprint: [u8; 32],
    player_name: String,
    room_code: String,
    map_hash: [u8; 32],
    mod_bundle_hash: [u8; 32],
) -> Result<NetMessage, String> {
    let kp = keypair.ok_or_else(|| {
        String::from("cannot send authenticated reconnect without signing keypair")
    })?;
    let proof = sign_reconnect_proof(
        kp,
        host_cert_fingerprint,
        &room_code,
        map_hash,
        mod_bundle_hash,
        current_unix_secs(),
    )
    .map_err(|e| format!("failed to sign reconnect proof: {e}"))?;
    Ok(NetMessage::AuthenticatedReconnectRequest {
        peer_id: local_peer,
        player_name,
        room_code,
        map_hash,
        mod_bundle_hash,
        proof,
    })
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn spawn_turn_pump(
    handle: &tokio::runtime::Handle,
    conn: QuicPeerConnection,
    local_player: PlayerId,
    remote_player: PlayerId,
    remote_name: String,
    rtt_ms: u32,
    room_mode: P2pMode,
    reconnect_meta: Option<GuestReconnectMeta>,
) -> ActiveP2pLink {
    let remote_peer = conn.remote_peer();
    let conn = Arc::new(conn);
    let (out_tx, mut out_rx) = mpsc::channel::<(u32, LockstepTurn)>(LINK_CHANNEL_CAPACITY);
    let (relay_tx, mut relay_rx) = mpsc::channel::<(u32, LockstepTurn)>(LINK_CHANNEL_CAPACITY);
    let (in_tx, in_rx) = mpsc::channel::<(u32, LockstepTurn)>(LINK_CHANNEL_CAPACITY);
    let (ctrl_out_tx, mut ctrl_out_rx) = mpsc::channel::<NetMessage>(LINK_CHANNEL_CAPACITY);
    let (ctrl_in_tx, ctrl_in_rx) = mpsc::channel::<NetMessage>(LINK_CHANNEL_CAPACITY);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    // P2CU-020: Split control-stream sends (large chunked StateResyncEpoch) from 60 Hz turn
    // sends into independent tasks so turns are never HoL-blocked behind resync transfers.
    let ctrl_send_conn = Arc::clone(&conn);
    let mut ctrl_send_stop = shutdown_rx.clone();
    let ctrl_send_shutdown = shutdown_tx.clone();
    handle.spawn(async move {
        loop {
            if *ctrl_send_stop.borrow() {
                break;
            }
            tokio::select! {
                changed = ctrl_send_stop.changed() => {
                    if changed.is_err() || *ctrl_send_stop.borrow() {
                        break;
                    }
                }
                maybe_ctrl = ctrl_out_rx.recv() => {
                    let Some(msg) = maybe_ctrl else { break; };
                    if ctrl_send_conn.send_control(&msg).await.is_err() {
                        let _ = ctrl_send_shutdown.send(true);
                        break;
                    }
                }
            }
        }
        ctrl_send_conn.close("session ended");
    });

    let turn_send_conn = Arc::clone(&conn);
    let mut turn_send_stop = shutdown_rx.clone();
    let turn_send_shutdown = shutdown_tx.clone();
    handle.spawn(async move {
        loop {
            if *turn_send_stop.borrow() {
                break;
            }
            tokio::select! {
                changed = turn_send_stop.changed() => {
                    if changed.is_err() || *turn_send_stop.borrow() {
                        break;
                    }
                }
                maybe_turn = out_rx.recv() => {
                    let Some((epoch, turn)) = maybe_turn else { break; };
                    if turn_send_conn.send_turn_with_epoch(epoch, &turn).await.is_err() {
                        let _ = turn_send_shutdown.send(true);
                        break;
                    }
                }
                maybe_relayed = relay_rx.recv() => {
                    let Some((epoch, turn)) = maybe_relayed else { break; };
                    if turn_send_conn.send_relayed_turn_with_epoch(epoch, &turn).await.is_err() {
                        let _ = turn_send_shutdown.send(true);
                        break;
                    }
                }
            }
        }
        turn_send_conn.close("session ended");
    });

    let recv_conn = Arc::clone(&conn);
    let mut recv_stop = shutdown_rx.clone();
    let recv_shutdown = shutdown_tx.clone();
    handle.spawn(async move {
        loop {
            tokio::select! {
                changed = recv_stop.changed() => {
                    if changed.is_err() || *recv_stop.borrow() {
                        break;
                    }
                }
                res = recv_conn.recv_turn_with_epoch() => {
                    if let Ok(epoch_turn) = res {
                        if in_tx.send(epoch_turn).await.is_err() {
                            break;
                        }
                    } else {
                        let _ = recv_shutdown.send(true);
                        break;
                    }
                }
            }
        }
    });

    let ctrl_recv_conn = Arc::clone(&conn);
    let mut ctrl_recv_stop = shutdown_rx;
    let ctrl_recv_shutdown = shutdown_tx.clone();
    handle.spawn(async move {
        loop {
            tokio::select! {
                changed = ctrl_recv_stop.changed() => {
                    if changed.is_err() || *ctrl_recv_stop.borrow() {
                        break;
                    }
                }
                res = ctrl_recv_conn.recv_control() => {
                    if let Ok(msg) = res {
                        if ctrl_in_tx.send(msg).await.is_err() {
                            break;
                        }
                    } else {
                        let _ = ctrl_recv_shutdown.send(true);
                        break;
                    }
                }
            }
        }
    });

    ActiveP2pLink {
        room_mode,
        conn: Arc::clone(&conn),
        remote_peer,
        remote_name,
        rtt_ms,
        local_player,
        remote_player,
        turn_tx: BoundedLinkSender {
            tx: out_tx,
            conn: Arc::clone(&conn),
            shutdown_tx: shutdown_tx.clone(),
        },
        relayed_turn_tx: BoundedLinkSender {
            tx: relay_tx,
            conn: Arc::clone(&conn),
            shutdown_tx: shutdown_tx.clone(),
        },
        turn_rx: in_rx,
        control_tx: BoundedLinkSender {
            tx: ctrl_out_tx,
            conn,
            shutdown_tx: shutdown_tx.clone(),
        },
        control_rx: ctrl_in_rx,
        shutdown_tx,
        resync_eligible: true,
        reconnect_meta,
    }
}

struct ProvisionalSlotDropGuard {
    accept_state: Arc<Mutex<HostAcceptState>>,
    provisional: ProvisionalSlotGuard,
}

impl Drop for ProvisionalSlotDropGuard {
    fn drop(&mut self) {
        let taken = self.provisional.lock().ok().and_then(|mut g| g.take());
        rollback_provisional_slot(&self.accept_state, taken);
    }
}

fn rollback_provisional_slot(
    accept_state: &Arc<Mutex<HostAcceptState>>,
    prov_taken: Option<(PlayerId, Option<PeerId>)>,
) {
    if let Some((slot, new_peer)) = prov_taken
        && let Ok(mut st) = accept_state.lock()
    {
        if matches!(st.active_slots.get(&slot), Some(None)) {
            st.active_slots.remove(&slot);
        }
        if let Some(peer) = new_peer {
            st.slot_assignments.remove(&peer);
        }
    }
}

/// Compact deterministic `.rwr` replay archive saved and played back by the client.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReplayArchive {
    /// Format version (`REPLAY_FORMAT_VERSION`).
    pub version: u16,
    /// Match seed.
    pub seed: u64,
    /// Map identifier.
    pub map_id: String,
    /// Canonical BLAKE3 map digest.
    pub map_hash: [u8; 32],
    /// Map biome.
    pub biome: BiomeKind,
    /// Total recorded `60 Hz` ticks.
    pub total_ticks: u64,
    /// BLAKE3 hash of the mod registry at recording time.
    pub mod_registry_hash: [u8; 32],
    /// Per-mod `(mod_id, content_hash)` digests preserved for strict cross-crate `.rwr` verification.
    pub mod_hashes: Vec<(String, [u8; 32])>,
    /// Full recorded [`MatchConfig`] (players, credits, income, fog, nukes).
    pub config: Option<MatchConfig>,
    /// Deterministically ordered stamped commands recorded during the match.
    pub commands: Vec<StampedCommand>,
    /// Complete lossless tick frames preserving every [`ReplayCommand`] variant (formations,
    /// upgrades, nukes, sandbox commands, AI directives, etc.).
    pub tick_frames: Vec<ReplayTickFrame>,
    /// Periodic checksum checkpoints for replay verification.
    pub checkpoints: Vec<SimChecksums>,
    /// Original checkpoint cadence, world rules, and out-of-band events.
    pub history: ReplayHistory,
}

/// Out-of-band replay metadata and deterministic mid-match state transitions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReplayHistory {
    /// Recorded periodic checkpoint interval.
    pub checkpoint_interval: u64,
    /// Optional world rule override relative to `config.mode_rules`.
    pub world_rules: Option<rw_net::SavedWorldRules>,
    /// Explicit map edits between simulation steps.
    pub tree_edits: Vec<(Tick, rw_sim::world::TreeEdit)>,
    /// Opening registry when the recording spans a reload.
    pub initial_registry: Option<BakedRegistry>,
    /// Successive registry replacements.
    pub registry_transitions: Vec<(Tick, BakedRegistry)>,
    /// Team income changes.
    pub income_multiplier_transitions: Vec<(Tick, TeamId, u16)>,
    /// Player-specific income changes.
    pub player_income_multiplier_transitions: Vec<(Tick, PlayerId, u16)>,
}

impl Default for ReplayHistory {
    fn default() -> Self {
        Self {
            checkpoint_interval: rw_net::CHECKSUM_INTERVAL_TICKS,
            world_rules: None,
            tree_edits: Vec::new(),
            initial_registry: None,
            registry_transitions: Vec::new(),
            income_multiplier_transitions: Vec::new(),
            player_income_multiplier_transitions: Vec::new(),
        }
    }
}

impl ReplayArchive {
    /// Generates a deterministic playable demo `.rwr` replay archive resolving unit prototypes
    /// dynamically from `registry` (never hardcoded numeric `UnitTypeId`s!), populating real
    /// Tick-0 spawned tank handles so both squads move, adopt formations, and fight in the center.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn sample_demo(map_id: &str, biome: BiomeKind, registry: &BakedRegistry) -> Self {
        let mut cfg = MatchConfig::default_skirmish(0x2077_CAFE, map_id);
        cfg.biome = biome;
        let cc_type = resolve_unit_type(
            registry,
            &["core:command_center", "command_center"],
            rw_sim::unit_ids::COMMAND_CENTER,
        );
        let tank_type = resolve_unit_type(registry, &["core:tank", "tank"], rw_sim::unit_ids::TANK);
        let mod_hashes: Vec<(String, [u8; 32])> = registry
            .mods
            .iter()
            .map(|m| (m.mod_id.clone(), m.content_hash))
            .collect();
        // Deterministic Tick-0 UnitArena handles (generation 1):
        // idx 0 = T0 CC, idx 1..=2 = T0 Tanks, idx 3 = T1 CC, idx 4..=5 = T1 Tanks.
        let t0_tanks = vec![UnitId::new(1, 1), UnitId::new(2, 1)];
        let t1_tanks = vec![UnitId::new(4, 1), UnitId::new(5, 1)];
        let commands = vec![
            StampedCommand {
                tick: Tick(30),
                player: PlayerId(0),
                sequence: 1,
                command: PlayerCommand::AttackMove {
                    order_id: OrderId(1),
                    units: t0_tanks.clone(),
                    destination: Vec2Fx::from_ints(32, 32),
                    policy: RoutePolicy::SafeFlank,
                    queued: false,
                },
            },
            StampedCommand {
                tick: Tick(30),
                player: PlayerId(1),
                sequence: 2,
                command: PlayerCommand::AttackMove {
                    order_id: OrderId(2),
                    units: t1_tanks,
                    destination: Vec2Fx::from_ints(32, 32),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
            StampedCommand {
                tick: Tick(120),
                player: PlayerId(0),
                sequence: 3,
                command: PlayerCommand::SetFormation {
                    units: t0_tanks,
                    formation: Formation::SpreadAntiSplash,
                },
            },
        ];
        let mut tick_frames = vec![ReplayTickFrame {
            tick: Tick::ZERO,
            commands: vec![
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(0),
                    unit_type: cc_type,
                    pos: Vec2Fx::from_ints(10, 32),
                    count: 1,
                },
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(0),
                    unit_type: tank_type,
                    pos: Vec2Fx::from_ints(15, 31),
                    count: 2,
                },
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(1),
                    unit_type: cc_type,
                    pos: Vec2Fx::from_ints(53, 32),
                    count: 1,
                },
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(1),
                    unit_type: tank_type,
                    pos: Vec2Fx::from_ints(48, 33),
                    count: 2,
                },
            ],
        }];
        let mut grouped: BTreeMap<Tick, Vec<ReplayCommand>> = BTreeMap::new();
        for sc in &commands {
            grouped
                .entry(sc.tick)
                .or_default()
                .push(ReplayCommand::Stamped(sc.clone()));
        }
        tick_frames.extend(grouped.into_iter().map(|(tick, cmds)| ReplayTickFrame {
            tick,
            commands: cmds,
        }));
        Self {
            version: REPLAY_FORMAT_VERSION,
            seed: 0x2077_CAFE,
            map_id: map_id.to_owned(),
            map_hash: [0_u8; 32],
            biome,
            total_ticks: 1_800,
            mod_registry_hash: registry.content_hash,
            mod_hashes,
            config: Some(cfg),
            commands,
            tick_frames,
            checkpoints: Vec::new(),
            history: ReplayHistory::default(),
        }
    }

    /// Generates a deterministic playable demo `.rwr` replay archive tailored to `map_entry`'s
    /// real passable land spawn anchors, exact `map_hash`, and real Tick-0 spawned unit IDs.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn sample_demo_for_map(map_entry: &MapCatalogEntry, registry: &BakedRegistry) -> Self {
        let mut cfg = MatchConfig::default_skirmish(0x2077_CAFE, &map_entry.id);
        cfg.biome = map_entry.biome;
        let cc_type = resolve_unit_type(
            registry,
            &["core:command_center", "command_center"],
            rw_sim::unit_ids::COMMAND_CENTER,
        );
        let tank_type = resolve_unit_type(registry, &["core:tank", "tank"], rw_sim::unit_ids::TANK);
        let mod_hashes: Vec<(String, [u8; 32])> = registry
            .mods
            .iter()
            .map(|m| (m.mod_id.clone(), m.content_hash))
            .collect();

        let map = &map_entry.map;
        let w = i32::from(map.width);
        let h = i32::from(map.height);
        let sp0 = map
            .spawns
            .first()
            .copied()
            .unwrap_or_else(|| TilePos::new((w / 6).max(4), h / 2));
        let sp1 = map
            .spawns
            .get(1)
            .copied()
            .unwrap_or_else(|| TilePos::new((w - 1 - (w / 6).max(4)).max(4), h / 2));
        let find_land = |anchor: TilePos, dx: i32, dy: i32| -> Vec2Fx {
            let desired = map.clamp_tile(TilePos::new(anchor.x + dx, anchor.y + dy));
            if map
                .tile_at(desired)
                .is_some_and(|t| rw_sim::pathing::is_passable(t, MoveDomain::Land))
            {
                return map.tile_to_world_center(desired);
            }
            for r in 1_i32..=10 {
                for oy in -r..=r {
                    for ox in -r..=r {
                        let cand = map.clamp_tile(TilePos::new(anchor.x + ox, anchor.y + oy));
                        if map
                            .tile_at(cand)
                            .is_some_and(|t| rw_sim::pathing::is_passable(t, MoveDomain::Land))
                        {
                            return map.tile_to_world_center(cand);
                        }
                    }
                }
            }
            map.tile_to_world_center(anchor)
        };
        let mid_tile = TilePos::new(i32::midpoint(sp0.x, sp1.x), i32::midpoint(sp0.y, sp1.y));
        let rally_center = find_land(mid_tile, 0, 0);
        let dir0 = if sp1.x >= sp0.x { 4 } else { -4 };
        let dir1 = -dir0;

        let tick0_cmds = vec![
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: cc_type,
                pos: find_land(sp0, 0, 0),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: tank_type,
                pos: find_land(sp0, dir0, -1),
                count: 2,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(1),
                unit_type: cc_type,
                pos: find_land(sp1, 0, 0),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(1),
                unit_type: tank_type,
                pos: find_land(sp1, dir1, 1),
                count: 2,
            },
        ];

        // Simulate Tick 0 to capture exact spawned mobile tank handles on this map!
        let mut sim = SimWorld::with_world(
            map.clone(),
            Arc::new(registry.clone()),
            0x2077_CAFE,
            2,
            cfg.clone(),
        );
        let sim_t0: Vec<SimCommand> = tick0_cmds
            .iter()
            .map(ReplayCommand::to_sim_command)
            .collect();
        let _ = sim.step(&sim_t0);
        let t0_tanks: Vec<UnitId> = sim
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.team == TeamId(0) && !u.is_structure)
            .map(|u| u.id)
            .collect();
        let t1_tanks: Vec<UnitId> = sim
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.team == TeamId(1) && !u.is_structure)
            .map(|u| u.id)
            .collect();

        let commands = vec![
            StampedCommand {
                tick: Tick(30),
                player: PlayerId(0),
                sequence: 1,
                command: PlayerCommand::AttackMove {
                    order_id: OrderId(1),
                    units: t0_tanks.clone(),
                    destination: rally_center,
                    policy: RoutePolicy::SafeFlank,
                    queued: false,
                },
            },
            StampedCommand {
                tick: Tick(30),
                player: PlayerId(1),
                sequence: 2,
                command: PlayerCommand::AttackMove {
                    order_id: OrderId(2),
                    units: t1_tanks,
                    destination: rally_center,
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
            StampedCommand {
                tick: Tick(120),
                player: PlayerId(0),
                sequence: 3,
                command: PlayerCommand::SetFormation {
                    units: t0_tanks,
                    formation: Formation::SpreadAntiSplash,
                },
            },
        ];
        let mut tick_frames = vec![ReplayTickFrame {
            tick: Tick::ZERO,
            commands: tick0_cmds,
        }];
        let mut grouped: BTreeMap<Tick, Vec<ReplayCommand>> = BTreeMap::new();
        for sc in &commands {
            grouped
                .entry(sc.tick)
                .or_default()
                .push(ReplayCommand::Stamped(sc.clone()));
        }
        tick_frames.extend(grouped.into_iter().map(|(tick, cmds)| ReplayTickFrame {
            tick,
            commands: cmds,
        }));
        Self {
            version: REPLAY_FORMAT_VERSION,
            seed: 0x2077_CAFE,
            map_id: map_entry.id.clone(),
            map_hash: map_entry.content_hash,
            biome: map_entry.biome,
            total_ticks: 1_800,
            mod_registry_hash: registry.content_hash,
            mod_hashes,
            config: Some(cfg),
            commands,
            tick_frames,
            checkpoints: Vec::new(),
            history: ReplayHistory::default(),
        }
    }

    /// Saves this replay archive as a canonical `rw-net` `RWR1` `.rwr` file.
    ///
    /// # Errors
    /// Returns an error message if serialization or filesystem I/O fails.
    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        let rwr = self.to_net_replay_file();
        rwr.save_to_path(path).map_err(|e| e.to_string())
    }

    /// Loads a canonical `rw-net` `RWR1` `.rwr` replay archive from disk.
    ///
    /// # Errors
    /// Returns an error message if reading or decoding fails.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let rwr = ReplayFile::load_from_path(path).map_err(|e| e.to_string())?;
        Ok(Self::from_net_replay_file(&rwr))
    }

    /// Converts this client archive into a canonical [`rw_net::ReplayFile`], grouping commands
    /// on the same [`Tick`] into a single [`ReplayTickFrame`] and preserving `map_hash`,
    /// full [`MatchConfig`], and all [`ReplayCommand`] variants.
    #[must_use]
    pub fn to_net_replay_file(&self) -> ReplayFile {
        self.clone().into_net_replay_file()
    }

    pub(crate) fn into_net_replay_file(self) -> ReplayFile {
        let mut cfg = self
            .config
            .unwrap_or_else(|| MatchConfig::default_skirmish(self.seed, &self.map_id));
        cfg.seed = self.seed;
        cfg.map_id = self.map_id;
        cfg.biome = self.biome;

        let frames = if self.tick_frames.is_empty() {
            let mut grouped: BTreeMap<Tick, Vec<ReplayCommand>> = BTreeMap::new();
            for sc in self.commands {
                grouped
                    .entry(sc.tick)
                    .or_default()
                    .push(ReplayCommand::Stamped(sc));
            }
            grouped
                .into_iter()
                .map(|(tick, commands)| ReplayTickFrame { tick, commands })
                .collect()
        } else {
            self.tick_frames
        };
        ReplayFile {
            header: ReplayHeader {
                version: self.version,
                seed: self.seed,
                map_hash: self.map_hash,
                mod_registry_hash: self.mod_registry_hash,
                mod_hashes: self.mod_hashes,
                config: cfg,
                total_ticks: self.total_ticks,
                checkpoint_interval: self.history.checkpoint_interval,
                world_rules: self.history.world_rules,
            },
            tree_edits: self.history.tree_edits,
            frames,
            checkpoints: self.checkpoints,
            initial_registry: self.history.initial_registry,
            registry_transitions: self.history.registry_transitions,
            income_multiplier_transitions: self.history.income_multiplier_transitions,
            player_income_multiplier_transitions: self.history.player_income_multiplier_transitions,
        }
    }

    /// Converts a canonical [`rw_net::ReplayFile`] into a client [`ReplayArchive`].
    #[must_use]
    pub fn from_net_replay_file(rwr: &ReplayFile) -> Self {
        let mut commands = Vec::new();
        for frame in &rwr.frames {
            for cmd in &frame.commands {
                if let ReplayCommand::Stamped(sc) = cmd {
                    commands.push(sc.clone());
                }
            }
        }
        Self {
            version: rwr.header.version,
            seed: rwr.header.seed,
            map_id: rwr.header.config.map_id.clone(),
            map_hash: rwr.header.map_hash,
            biome: rwr.header.config.biome,
            total_ticks: rwr.header.total_ticks,
            mod_registry_hash: rwr.header.mod_registry_hash,
            mod_hashes: rwr.header.mod_hashes.clone(),
            config: Some(rwr.header.config.clone()),
            commands,
            tick_frames: rwr.frames.clone(),
            checkpoints: rwr.checkpoints.clone(),
            history: ReplayHistory {
                checkpoint_interval: rwr.header.checkpoint_interval,
                world_rules: rwr.header.world_rules,
                tree_edits: rwr.tree_edits.clone(),
                initial_registry: rwr.initial_registry.clone(),
                registry_transitions: rwr.registry_transitions.clone(),
                income_multiplier_transitions: rwr.income_multiplier_transitions.clone(),
                player_income_multiplier_transitions: rwr
                    .player_income_multiplier_transitions
                    .clone(),
            },
        }
    }
}

/// Resolves a unit prototype ID dynamically from any loaded [`BakedRegistry`] (both `mods/core/`
/// and `default_cyberpunk_registry()`) by matching `code_name` suffixes, falling back safely.
#[must_use]
pub fn resolve_unit_type(
    registry: &BakedRegistry,
    code_suffixes: &[&str],
    fallback: UnitTypeId,
) -> UnitTypeId {
    for suffix in code_suffixes {
        if let Some(proto) = registry.units.iter().find(|u| {
            u.code_name == *suffix
                || u.code_name
                    .rsplit_once(':')
                    .is_some_and(|(_, tail)| tail == *suffix)
        }) {
            return proto.id;
        }
    }
    if registry.unit(fallback).is_some() {
        fallback
    } else {
        registry.units.first().map_or(fallback, |first| first.id)
    }
}

/// Formats the first 6 bytes (`12` hex chars) of a 32-byte BLAKE3 hash for compact HUD display.
#[must_use]
pub fn short_hex(hash: &[u8; 32]) -> String {
    let mut out = String::with_capacity(12);
    for &b in &hash[..6] {
        let hi = nibble(b >> 4);
        let lo = nibble(b & 0x0F);
        out.push(hi);
        out.push(lo);
    }
    out
}

const fn nibble(v: u8) -> char {
    match v {
        0..=9 => (b'0' + v) as char,
        10..=15 => (b'a' + (v - 10)) as char,
        _ => '0',
    }
}

/// Reads current process resident RAM (`VmRSS`) in MB when available (`/proc/self/status` on
/// Linux; returns `None` on platforms where `/proc/self/status` is unavailable so HUD displays `n/a`).
#[must_use]
pub fn read_process_rss_mb_opt() -> Option<f32> {
    let contents = fs::read_to_string("/proc/self/status").ok()?;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            #[allow(clippy::cast_precision_loss)]
            return Some((kb as f32) / 1024.0);
        }
    }
    None
}

/// Reads current process resident RAM (`VmRSS`) in MB on Linux (`/proc/self/status`),
/// returning `0.0` when unavailable.
#[must_use]
pub fn read_process_rss_mb() -> f32 {
    read_process_rss_mb_opt().unwrap_or(0.0)
}

/// Evaluates whether a structure with movement domain `domain` can be placed at `tile` on `map`,
/// matching `rw_sim`'s static cell rules (`can_place_structure_terrain` and `extra_move_cost_at >= 0`
/// for non-air, non-resource-node structures).
#[must_use]
pub fn validate_build_tile_for_domain(
    map: &MapData,
    tile: TilePos,
    requires_resource_node: bool,
    domain: MoveDomain,
) -> bool {
    let Some(terrain) = map.tile_at(tile) else {
        return false;
    };
    if !can_place_structure_terrain(terrain, domain, requires_resource_node) {
        return false;
    }
    if !requires_resource_node && domain != MoveDomain::Air && map.extra_move_cost_at(tile) < 0 {
        return false;
    }
    true
}

/// Evaluates whether a land or naval structure can be placed at `tile` on `map`,
/// delegating directly to [`validate_build_tile_for_domain`].
#[must_use]
pub fn validate_build_tile(
    map: &MapData,
    tile: TilePos,
    requires_resource_node: bool,
    is_naval_structure: bool,
) -> bool {
    let domain = if is_naval_structure {
        MoveDomain::Naval
    } else {
        MoveDomain::Land
    };
    validate_build_tile_for_domain(map, tile, requires_resource_node, domain)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_ballot_clocks_use_independent_strict_boundaries() {
        let start = Instant::now();
        for (game_ms, seconds) in [(180_000, 60), (180_001, 160)] {
            let activity = Activity {
                last_order: start,
                game_ms,
            };
            let until = start + Duration::from_secs(seconds);
            assert!(!activity.idle(until));
            assert!(activity.idle(until + Duration::from_millis(1)));
        }
        let mut ballot = TeamBallot::default();
        ballot.votes.insert(PlayerId(0), 20_000_001);
        ballot.votes.insert(PlayerId(1), 20_080_001);
        let voters = BTreeSet::from([PlayerId(0)]);
        assert!(!ballot.expired(&voters, 20_120_001));
        assert!(ballot.expired(&voters, 20_120_002));
        assert!(!ballot.expired(&voters, 19_999_001));
        assert!(ballot.expired(&voters, 19_999_000));
        assert!(!ballot.expired(&BTreeSet::from([PlayerId(0), PlayerId(1)]), 20_120_002));
    }

    #[test]
    fn host_counts_idle_voters_and_accepts_deciding_vote_before_expiry() {
        let map = build_tactical_arena("ballot", "Ballot", BiomeKind::NeonRidge, 32, 32, 2);
        let mods =
            ModBridge::load_from_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"));
        let mut host = NetBridge::new(Vec::new(), &map, [0; 32]);
        host.is_host = true;
        host.match_active = true;
        let teammate = PlayerId(1);
        host.roster.push(LobbyPeerEntry {
            player: teammate,
            ..host.roster[0].clone()
        });
        let mut cfg = MatchConfig::default_skirmish(109, &map.id);
        cfg.players[1].team = TeamId(0);
        cfg.players[1].control = rw_types::PlayerControl::Human;
        let world = SimWorld::with_world(map.map, mods.active_registry(), 109, 2, cfg);
        host.update_surrender(&world);
        let now = Instant::now();
        host.controls
            .activity
            .get_mut(&teammate)
            .unwrap()
            .last_order = now.checked_sub(Duration::from_secs(61)).unwrap();
        assert!(
            !host
                .controls
                .eligible_players(&world, &host.roster, now)
                .contains(&teammate)
        );
        host.controls.requests.insert(teammate);
        assert!(
            host.controls
                .eligible_players(&world, &host.roster, now)
                .contains(&teammate)
        );
        host.controls.requests.clear();
        host.record_player_orders(
            &world,
            &[StampedCommand {
                player: teammate,
                tick: Tick::ZERO,
                sequence: 1,
                command: PlayerCommand::SetShareOptOut { opt_out: true },
            }],
        );
        assert!(
            host.controls
                .eligible_players(&world, &host.roster, Instant::now())
                .contains(&teammate)
        );
        host.controls
            .ballots
            .entry(TeamId(0))
            .or_default()
            .votes
            .insert(PlayerId(0), -120_001);
        host.controls.requests.insert(teammate);
        host.update_surrender(&world);
        assert_eq!(host.take_concessions(Tick::ZERO), [PlayerId(0), teammate]);
    }

    #[test]
    fn disabling_relays_cancels_old_generation_and_blocks_ticket_override() {
        let map = build_tactical_arena("relay", "Relay", BiomeKind::NeonRidge, 32, 32, 2);
        let ticket = vec!["wss://example.org".to_string()];
        let mut bridge = NetBridge::new(ticket.clone(), &map, [0; 32]);
        let changed = bridge.relay_changes.subscribe();
        bridge.set_nostr_relays(Vec::new());
        bridge
            .runtime
            .as_ref()
            .unwrap()
            .block_on(until_relay_change(changed, async {
                panic!("obsolete relay work started")
            }));
        assert_eq!(
            sanitize_dial_ticket_relays(&ticket, &bridge.transport_config.nostr_relays),
            Vec::<String>::new()
        );
        bridge.set_nostr_relays(ticket.clone());
        assert_eq!(bridge.transport_config.nostr_relays, ticket);
    }

    #[test]
    fn missing_map_directory_keeps_the_packaged_hills_layout() {
        let maps = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps");
        let catalog = MapCatalog::load_from_dir(maps.join("missing-directory"));
        assert!(catalog.load_notice.is_some());
        let [entry] = catalog.entries.as_slice() else {
            panic!("only the bundled map should be available");
        };
        let shipped = load_tmx_map(&maps.join("dual_ridge.tmx")).unwrap();
        assert_eq!(entry.id, shipped.metadata.id);
        assert_eq!(entry.name, shipped.metadata.name);
        assert_eq!(entry.content_hash, shipped.content_hash);
        assert!(entry.source_path.is_none());
    }

    #[test]
    fn w12_send_local_lockstep_turn_drop_broadcasts_peer_disconnected_and_roster_update() {
        let map = build_tactical_arena(
            "w12_send_drop",
            "W12 Send Drop",
            BiomeKind::NeonRidge,
            32,
            32,
            4,
        );
        let mod_hash = [7_u8; 32];
        let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
        host.stun_enabled = false;
        let ticket = host
            .host_room(P2pMode::DirectTicket, &map, mod_hash)
            .expect("host 4p room");

        let mut g1 = NetBridge::new(Vec::new(), &map, mod_hash);
        g1.stun_enabled = false;
        g1.connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g1 connects");

        let mut g2 = NetBridge::new(Vec::new(), &map, mod_hash);
        g2.stun_enabled = false;
        g2.connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g2 connects");

        for _ in 0..100 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if host.connected_peer_count() == 2 && g1.roster.len() == 3 && g2.roster.len() == 3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        host.set_match_active(true);
        g1.set_match_active(true);
        g2.set_match_active(true);

        // Simulate a send-channel drop specifically on P2's `turn_tx` inside Host WITHOUT polling
        // P2's closed recv stream first, then call `send_local_lockstep_turn`!
        let (dead_tx, dead_rx) = mpsc::channel::<(u32, LockstepTurn)>(1);
        drop(dead_rx);
        if let Some(link) = host.active_links.get_mut(&PlayerId(2)) {
            link.turn_tx.tx = dead_tx;
        }
        let _ = host.send_local_lockstep_turn(Tick(0), Vec::new(), None);

        // Remaining connected Guest 1 MUST receive BOTH `PeerDisconnected` (`awaiting_peer_resync`)
        // AND updated `PeerRosterUpdate` marking P2 offline!
        for _ in 0..80 {
            g1.poll_network_events();
            if g1.awaiting_peer_resync
                && g1
                    .roster
                    .iter()
                    .any(|p| p.player == PlayerId(2) && !p.connected)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            g1.awaiting_peer_resync,
            "Remaining guest must set awaiting_peer_resync via PeerDisconnected broadcast on Host send-channel drop"
        );
        assert!(
            g1.roster
                .iter()
                .any(|p| p.player == PlayerId(2) && !p.connected),
            "Remaining guest must receive PeerRosterUpdate marking dropped peer offline"
        );
        assert!(g1.take_disconnect_reason().is_some());

        g1.disconnect_p2p();
        g2.disconnect_p2p();
        host.disconnect_p2p();
    }

    #[test]
    fn w14_match_rules_sync_broadcast_and_start_match() {
        let map = build_tactical_arena(
            "w14_rules_sync",
            "W14 Rules Sync",
            BiomeKind::NeonRidge,
            32,
            32,
            2,
        );
        let mod_hash = [11_u8; 32];
        let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
        host.stun_enabled = false;
        let custom_rules = MatchRulesSync {
            game_mode_id: String::from("income_wars"),
            mode_rules: None,
            starting_credits: 10_000,
            income_multiplier_pct: 200,
            unit_cap_per_team: 350,
            nukes_enabled: false,
            shared_control: true,
            fog_mode: FogMode::Regular,
            starting_units: rw_types::StartingUnitsPreset::SmallArmy,
            revealed_map: true,
            lock_teams: true,
            max_players: 2,
            player_starting_units: [(1, rw_types::StartingUnitsPreset::FlyingFortress)].into(),
            player_colors: [(PlayerId(0), 4), (PlayerId(1), 7)].into(),
        };
        host.set_lobby_rules(custom_rules.clone());
        let ticket = host
            .host_room(P2pMode::DirectTicket, &map, mod_hash)
            .expect("host room");

        let mut guest = NetBridge::new(Vec::new(), &map, mod_hash);
        guest.stun_enabled = false;
        guest
            .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("guest connects");

        for _ in 0..80 {
            host.poll_network_events();
            guest.poll_network_events();
            if host.connected_peer_count() == 1 && guest.lobby_rules() == &custom_rules {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            guest.lobby_rules(),
            &custom_rules,
            "Guest must receive authoritative LobbyRulesSync upon joining"
        );

        let updated_rules = MatchRulesSync {
            starting_credits: 15_000,
            ..custom_rules
        };
        host.set_lobby_rules(updated_rules.clone());
        host.send_start_match(0xABCD_1234, map.id.clone());

        let mut started = None;
        for _ in 0..80 {
            host.poll_network_events();
            guest.poll_network_events();
            if let Some(ev) = guest.take_pending_match_launch() {
                started = Some(ev);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(started, Some((Some(map.id.clone()), Some(0xABCD_1234))));
        assert_eq!(
            guest.lobby_rules(),
            &updated_rules,
            "StartMatch must deliver latest authoritative Host rules to Guest"
        );

        guest.disconnect_p2p();
        host.disconnect_p2p();
    }

    #[test]
    fn w14_disconnect_p2p_clears_state_and_bumps_session_gen() {
        let map = build_tactical_arena(
            "w14_disc_clear",
            "W14 Disc Clear",
            BiomeKind::NeonRidge,
            32,
            32,
            2,
        );
        let mod_hash = [19_u8; 32];
        let mut net = NetBridge::new(Vec::new(), &map, mod_hash);
        net.stun_enabled = false;
        let ticket = net
            .host_room(P2pMode::DirectTicket, &map, mod_hash)
            .expect("host");
        net.join_ticket_input = ticket.clone();
        let _ = net.inspect_and_verify_ticket(&ticket, map.content_hash, mod_hash);
        assert!(net.inspected_ticket.is_some());
        net.lobby_chat
            .push((String::from("Host"), String::from("glhf")));
        net.lobby_chat_draft = String::from("draft");
        net.disconnected_reason = Some(String::from("stale disconnect"));
        let gen_before = net.session_gen;

        // Editing join_ticket_input invalidates inspected_ticket
        net.join_ticket_input.push('x');
        net.invalidate_inspected_ticket_if_changed();
        assert!(net.inspected_ticket.is_none());

        // Re-inspect self-hosted ticket then disconnect_p2p -> wipes self-hosted ticket & all lobby state
        net.join_ticket_input = ticket.clone();
        let _ = net.inspect_and_verify_ticket(&ticket, map.content_hash, mod_hash);
        assert!(net.inspected_ticket.is_some());

        net.disconnect_p2p();
        assert!(net.session_gen > gen_before);
        assert!(net.inspected_ticket.is_none());
        assert_eq!(net.join_ticket_input, "");
        assert_eq!(net.lobby_chat.len(), 0);
        assert_eq!(net.lobby_chat_draft, "");
        assert!(net.active_lobby_map_id.is_none());
        assert!(net.disconnected_reason.is_none());
    }

    #[test]
    fn w14_lobby_chat_caps_and_nat_hardening_helpers() {
        // UTF-8 safe byte truncation caps
        let long_name = "é".repeat(40); // 80 bytes
        let capped_name = truncate_utf8_bytes(&long_name, MAX_LOBBY_CHAT_SENDER_BYTES);
        assert!(capped_name.len() <= MAX_LOBBY_CHAT_SENDER_BYTES);
        let long_text = "x".repeat(900);
        let capped_text = truncate_utf8_bytes(&long_text, MAX_LOBBY_CHAT_TEXT_BYTES);
        assert_eq!(capped_text.len(), MAX_LOBBY_CHAT_TEXT_BYTES);

        // Guest NAT candidate priority order preserved: [public, lan, loopback] before existing
        let mut addrs: Vec<String> = vec![String::from("198.51.100.99:9000")];
        let candidates: Vec<String> = vec![
            String::from("203.0.113.10:7777"),
            String::from("192.168.1.20:7777"),
            String::from("127.0.0.1:7777"),
        ];
        prepend_nat_candidates(&mut addrs, &candidates);
        assert_eq!(
            addrs,
            vec![
                String::from("203.0.113.10:7777"),
                String::from("192.168.1.20:7777"),
                String::from("127.0.0.1:7777"),
                String::from("198.51.100.99:9000"),
            ]
        );

        // Host NAT responder target filtering & kind validation
        assert!(is_accepted_host_nat_offer_kind(NatSignalKind::PunchOffer));
        assert!(is_accepted_host_nat_offer_kind(
            NatSignalKind::ReflexiveCandidate
        ));
        assert!(!is_accepted_host_nat_offer_kind(NatSignalKind::PunchAnswer));
        assert!(!is_accepted_host_nat_offer_kind(NatSignalKind::KeepAlive));

        let mut raw_endpoints: Vec<String> = vec![
            String::from("203.0.113.1:0"),           // port 0 rejected
            String::from("0.0.0.0:7777"),            // unspecified rejected
            String::from("127.0.0.1:7777"),          // loopback rejected
            String::from("[::1]:7777"),              // v6 loopback rejected
            String::from("[::ffff:127.0.0.1]:7777"), // mapped v4 loopback rejected
            String::from("224.0.0.1:7777"),          // multicast rejected
            String::from("255.255.255.255:7777"),    // broadcast rejected
        ];
        for i in 1..=12_u8 {
            raw_endpoints.push(format!("203.0.113.{i}:7777"));
        }
        let filtered = filter_nat_punch_targets(&raw_endpoints);
        assert_eq!(filtered.len(), MAX_NAT_RESPONDER_ENDPOINTS);
        assert!(
            filtered
                .iter()
                .all(|a| a.port() == 7777 && !a.ip().is_loopback())
        );

        // Bounded NAT nonce cache & rate limiter
        let mut cache = BoundedNatNonceCache::new(2);
        let p = PeerId([1_u8; 32]);
        assert!(cache.insert_if_new((p, 1)));
        assert!(!cache.insert_if_new((p, 1)));
        assert!(cache.insert_if_new((p, 2)));
        assert!(cache.insert_if_new((p, 3))); // evicts nonce 1
        assert!(cache.insert_if_new((p, 1)));

        let mut rl = NatResponderRateLimiter::default();
        let now = Instant::now();
        assert!(rl.allow(p, now));
        assert!(!rl.allow(p, now + Duration::from_millis(500)));
        assert!(rl.allow(p, now + Duration::from_secs(3)));

        // Untrusted ticket relay sanitization
        let trusted_local = vec![String::from("ws://127.0.0.1:7777")];
        let ticket_relays = vec![
            String::from("wss://relay.damus.io"),
            String::from("ws://169.254.169.254/latest/meta-data"),
            String::from("ws://127.0.0.1:7777"),
            String::from("http://evil.example.com"),
        ];
        let cleaned = sanitize_dial_ticket_relays(&ticket_relays, &trusted_local);
        assert!(cleaned.iter().any(|r| r == "wss://relay.damus.io"));
        assert!(cleaned.iter().any(|r| r == "ws://127.0.0.1:7777"));
        assert!(!cleaned.iter().any(|r| r.contains("169.254.169.254")));
        assert!(!cleaned.iter().any(|r| r.contains("evil.example.com")));
    }

    #[test]
    fn w14_mod_bridge_rollback_empty_dir_and_sandbox_hot_reload() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root =
            std::env::temp_dir().join(format!("rw_mods_w14_{}_{}", std::process::id(), nanos));
        let core_dir = root.join("core");
        let broken_dir = root.join("broken_community");
        let _ = fs::create_dir_all(&core_dir);
        let _ = fs::create_dir_all(&broken_dir);
        fs::write(
            core_dir.join("mod.toml"),
            "id = \"core\"\nname = \"Core\"\nversion = \"1.0.0\"\nauthor = \"RW\"\n",
        )
        .expect("write core mod.toml");
        fs::write(broken_dir.join("mod.toml"), "id = [not valid toml\n")
            .expect("write broken mod.toml");

        let mut mods = ModBridge::load_from_dir(&root);
        assert!(mods.mod_pack().is_some());
        assert!(
            mods.discovered_mods
                .iter()
                .any(|m| m.mod_id == "core" && m.active),
            "core must be active despite broken community mod"
        );

        // Sandbox hot_reload must NOT permanently roll back due to pre-existing broken community mod!
        fs::write(
            core_dir.join("mod.toml"),
            "id = \"core\"\nname = \"Core\"\nversion = \"1.0.1\"\nauthor = \"RW\"\n",
        )
        .expect("bump core version");
        let hr = mods.hot_reload();
        assert!(
            !hr.message.contains("ROLLED BACK") && hr.message.starts_with("Loaded 1 mod(s)"),
            "Sandbox hot_reload must commit despite pre-existing isolated broken mod: {hr:?}"
        );
        assert_eq!(
            mods.mod_pack()
                .and_then(|p| p.manifests.first())
                .map(|m| m.version.as_str()),
            Some("1.0.1"),
            "Hot-reload must actually swap active_pack to updated version"
        );
        assert!(mods.poll_disk_hot_reload().is_none());
        fs::write(
            core_dir.join("mod.toml"),
            "id = \"core\"\nname = \"Core\"\nversion = \"1.0.1\"\nauthor = \"RW\"\n\n",
        )
        .expect("edit whitespace");
        assert!(mods.poll_disk_hot_reload().is_some());
        assert!(mods.poll_disk_hot_reload().is_none());

        // Now break core itself -> hot_reload rolls back AND preserves `active == true` on core!
        fs::write(core_dir.join("mod.toml"), "id = [corrupted core\n")
            .expect("corrupt core mod.toml");
        let rolled = mods.hot_reload();
        assert!(!rolled.ok && rolled.message.contains("ROLLED BACK"));
        assert!(!mods.poll_disk_hot_reload().expect("noticed edit").ok);
        assert!(mods.poll_disk_hot_reload().is_none());
        assert!(
            mods.discovered_mods
                .iter()
                .any(|m| m.mod_id == "core" && m.active),
            "Rollback must reconcile active badges from retained active_pack"
        );

        // A missing directory retains the working pack. Cold startup has no pack to retain.
        let empty_dir = root.join("empty_mods");
        let _ = fs::create_dir_all(&empty_dir);
        let previous = mods.registry_hash();
        fs::rename(&root, root.with_extension("moved")).expect("move whole directory");
        assert!(!mods.reload_with_options(ModLoadOptions::default()).ok);
        assert_eq!(mods.registry_hash(), previous);
        assert!(mods.mod_pack().is_some());
        fs::rename(root.with_extension("moved"), &root).expect("restore directory");
        let empty = ModBridge::load_from_dir(empty_dir);
        assert!(empty.mod_pack().is_none());
        assert!(empty.hot_reload_manager().is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn w14_demo_replay_real_unit_ids_and_mod_hashes_roundtrip() {
        let map = build_tactical_arena("dual_ridge", "Dual Ridge", BiomeKind::NeonRidge, 64, 64, 2);
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("mods");
        let mods = ModBridge::load_from_dir(&mods_dir);
        let reg = mods.active_registry();
        let demo = ReplayArchive::sample_demo_for_map(&map, &reg);
        assert_eq!(demo.map_id, "dual_ridge");
        assert_eq!(demo.map_hash, map.content_hash);
        assert!(
            !demo.mod_hashes.is_empty(),
            "demo archive must retain core mod hashes"
        );
        assert_eq!(
            demo.mod_hashes,
            reg.mods
                .iter()
                .map(|m| (m.mod_id.clone(), m.content_hash))
                .collect::<Vec<_>>()
        );
        assert!(
            demo.commands.iter().any(|sc| matches!(
                &sc.command,
                PlayerCommand::AttackMove { units, .. } if !units.is_empty()
            )),
            "Demo replay AttackMove orders must target real spawned UnitIds"
        );

        let rwr = demo.to_net_replay_file();
        assert_eq!(rwr.header.mod_hashes, demo.mod_hashes);
        let back = ReplayArchive::from_net_replay_file(&rwr);
        assert_eq!(back.mod_hashes, demo.mod_hashes);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w15_match_rules_sync_and_mp_chat_kick_spectator_ai_battleroom() {
        let map = build_tactical_arena(
            "w15_net_arena",
            "W15 Net Arena",
            BiomeKind::NeonRidge,
            32,
            32,
            4,
        );
        let mod_hash = [15_u8; 32];
        let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
        host.stun_enabled = false;
        host.set_callsign("HostCmdr");
        let ticket = host
            .host_room(P2pMode::DirectTicket, &map, mod_hash)
            .expect("host w15 room");

        let mut g1 = NetBridge::new(Vec::new(), &map, mod_hash);
        g1.stun_enabled = false;
        g1.set_callsign("GuestOne");
        g1.connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g1 connects");

        let mut g2 = NetBridge::new(Vec::new(), &map, mod_hash);
        g2.stun_enabled = false;
        g2.set_callsign("GuestTwo");
        g2.connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g2 connects");

        for _ in 0..120 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if host.connected_peer_count() == 2 && g1.roster.len() == 3 && g2.roster.len() == 3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(host.connected_peer_count(), 2);

        // 1. MatchRulesSync propagates starting_units, revealed_map, lock_teams
        let mut rules = host.lobby_rules.clone();
        rules.starting_units = rw_types::StartingUnitsPreset::ExperimentalSpider;
        rules.revealed_map = true;
        rules.lock_teams = true;
        host.set_lobby_rules(rules);
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if g1.lobby_rules.starting_units == rw_types::StartingUnitsPreset::ExperimentalSpider
                && g1.lobby_rules.revealed_map
                && g1.lobby_rules.lock_teams
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            g1.lobby_rules.starting_units,
            rw_types::StartingUnitsPreset::ExperimentalSpider
        );
        assert!(g1.lobby_rules.revealed_map);
        assert!(g1.lobby_rules.lock_teams);

        // 2. AI lobby slot add/remove + verify human-only lockstep exclusion
        let ai_pid = host.add_lobby_ai().expect("add MP AI slot");
        assert!(host.is_lobby_ai(ai_pid));
        assert!(host.roster.iter().any(|r| r.player == ai_pid));
        assert!(host.remove_lobby_ai(ai_pid));
        assert!(!host.is_lobby_ai(ai_pid));

        // 3. Spectator toggle propagates to peers
        let g1_pid = g1.local_player_slot;
        host.set_spectator(g1_pid, true);
        assert!(host.is_spectator(g1_pid));
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if g1.is_spectator(g1_pid) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(g1.is_spectator(g1_pid));

        // 4. Typed InGameChat (All chat + Team-only chat, A0219 alliance isolation:
        //    spectator g1 receives public chat but NOT combatant team-only chat!)
        host.send_in_game_chat(TeamId(0), false, "GLHF all!");
        host.send_in_game_chat(TeamId(0), true, "Rush mid!");
        let mut g1_msgs = Vec::new();
        for _ in 0..40 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            g1_msgs.extend(g1.drain_in_game_chat());
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            g1_msgs
                .iter()
                .any(|(s, _, team_only, txt)| s == "HostCmdr" && !team_only && txt == "GLHF all!")
        );
        assert!(
            !g1_msgs
                .iter()
                .any(|(_, _, team_only, txt)| *team_only && txt == "Rush mid!"),
            "A0219: combatant team-only chat must not be delivered to spectators: {g1_msgs:?}"
        );

        // 5. ReturnToBattleroom broadcast received by guest
        host.set_match_active(true);
        host.send_return_to_battleroom();
        let mut saw_return = false;
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if g1.take_return_to_battleroom() {
                saw_return = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(saw_return, "Guest must receive ReturnToBattleroom signal");

        // 6. KickPlayer notifies kicked target cleanly
        let g2_pid = g2.local_player_slot;
        host.kick_player(g2_pid, "AFK in lobby");
        let mut kicked_reason = None;
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if let Some(reason) = g2.take_kicked_reason() {
                kicked_reason = Some(reason);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(kicked_reason.as_deref(), Some("AFK in lobby"));
        assert!(!host.roster.iter().any(|r| r.player == g2_pid));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w16_mp_security_team_change_sender_spoof_active_kick_battleroom_and_ai_lockstep() {
        let map = build_tactical_arena("w16_mp", "W16 MP", BiomeKind::NeonRidge, 64, 64, 4);
        let mod_hash = [0xAA_u8; 32];

        let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
        host.stun_enabled = false;
        host.set_callsign("HostReal");
        let ticket = host
            .host_room(P2pMode::DirectTicket, &map, mod_hash)
            .expect("host room");
        host.set_host_max_players(4);

        let mut g1 = NetBridge::new(Vec::new(), &map, mod_hash);
        g1.stun_enabled = false;
        g1.set_callsign("GuestOne");
        g1.max_players = 2; // intentionally stale before sync

        let mut g2 = NetBridge::new(Vec::new(), &map, mod_hash);
        g2.stun_enabled = false;
        g2.set_callsign("GuestTwo");

        let _ = g1
            .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g1 connect");
        let _ = g2
            .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g2 connect");

        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if host.connected_peer_count() == 2 && g1.roster.len() >= 3 && g1.max_players == 4 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(g1.max_players, 4, "Host max_players must sync to Guest");

        // 1. Add Lobby AI -> included consistently in LockstepSession on BOTH Host & Guests
        let ai_pid = host.add_lobby_ai().expect("add lobby AI");
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if g1.is_lobby_ai(ai_pid)
                && g1
                    .lockstep_session
                    .as_ref()
                    .is_some_and(|s| s.players().contains(&ai_pid))
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            host.lockstep_session
                .as_ref()
                .is_some_and(|s| s.players().contains(&ai_pid)),
            "Host LockstepSession must include lobby AI slot"
        );
        assert!(
            g1.lockstep_session
                .as_ref()
                .is_some_and(|s| s.players().contains(&ai_pid)),
            "Guest LockstepSession must include lobby AI slot"
        );

        // 2. RequestTeamChange succeeds when unlocked, blocked when lock_teams = true
        let g1_pid = g1.local_player_slot;
        g1.request_team_change(TeamId(2)).expect("send team change");
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if host
                .roster
                .iter()
                .any(|r| r.player == g1_pid && r.team == 2)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            host.roster
                .iter()
                .any(|r| r.player == g1_pid && r.team == 2)
        );

        host.set_lock_teams(true);
        for _ in 0..50 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if g1.lobby_rules().lock_teams {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            g1.request_team_change(TeamId(3)).is_err(),
            "Guest request_team_change must be rejected when lock_teams is enabled"
        );
        // Even if a malicious client sends SetSpectator directly on the wire while locked, Host rejects it!
        if let Some(link) = g1.active_links.get(&PlayerId(0)) {
            let _ = link.control_tx.send(NetMessage::SetSpectator {
                player: g1_pid,
                spectator: true,
            });
            let _ = link
                .control_tx
                .send(NetMessage::RequestTeamChange { team: TeamId(3) });
        }
        for _ in 0..30 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            !host.is_spectator(g1_pid),
            "Host must reject SetSpectator when lock_teams is enabled"
        );
        assert!(
            host.roster
                .iter()
                .any(|r| r.player == g1_pid && r.team == 2),
            "Host must reject RequestTeamChange when lock_teams is enabled"
        );

        // 3. Authoritative sender_name overwrite on Host (anti-spoof for LobbyChat & InGameChat)
        if let Some(link) = g1.active_links.get(&PlayerId(0)) {
            let _ = link.control_tx.send(NetMessage::LobbyChat {
                from: g1.local_peer,
                sender_name: String::from("SpoofedAdmin"),
                text: String::from("hello spoof"),
            });
            let _ = link.control_tx.send(NetMessage::InGameChat {
                sender_name: String::from("SpoofedHost"),
                team: TeamId(0),
                team_only: false,
                text: String::from("ingame spoof"),
            });
        }
        let mut g2_ingame = Vec::new();
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            g2_ingame.extend(g2.drain_in_game_chat());
            if g2.lobby_chat.iter().any(|(_, t)| t == "hello spoof")
                && g2_ingame.iter().any(|(_, _, _, t)| t == "ingame spoof")
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let lobby_entry = g2
            .lobby_chat
            .iter()
            .find(|(_, t)| t == "hello spoof")
            .expect("relayed lobby chat");
        assert_eq!(
            lobby_entry.0, "GuestOne",
            "Host must overwrite spoofed LobbyChat sender_name from authoritative roster"
        );
        let ingame_entry = g2_ingame
            .iter()
            .find(|(_, _, _, t)| t == "ingame spoof")
            .expect("relayed in-game chat");
        assert_eq!(
            ingame_entry.0, "GuestOne",
            "Host must overwrite spoofed InGameChat sender_name from authoritative roster"
        );

        // 4. Launch match: Host rejects mid-match SetSpectator AND relays Host-authoritative AI turns!
        host.set_lock_teams(false);
        host.send_start_match(777, map.id.clone());
        let mut g1_started = false;
        let mut g2_started = false;
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if g1.take_pending_match_launch().is_some() {
                g1_started = true;
            }
            if g2.take_pending_match_launch().is_some() {
                g2_started = true;
            }
            if g1_started && g2_started {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(g1_started && g2_started, "Guests must receive StartMatch");
        let human_only = vec![PlayerId(0), g1.local_player_slot, g2.local_player_slot];
        host.ensure_lockstep_session_for_players(&human_only);
        g1.ensure_lockstep_session_for_players(&human_only);
        g2.ensure_lockstep_session_for_players(&human_only);
        g1.set_match_active(true);
        g2.set_match_active(true);
        // Verify ensure_lockstep_session_for_players automatically merged ai_pid!
        assert!(
            host.lockstep_session
                .as_ref()
                .is_some_and(|s| s.players().contains(&ai_pid))
        );
        assert!(
            g1.lockstep_session
                .as_ref()
                .is_some_and(|s| s.players().contains(&ai_pid))
        );

        // Mid-match SetSpectator exploit rejected on Host!
        if let Some(link) = g1.active_links.get(&PlayerId(0)) {
            let _ = link.control_tx.send(NetMessage::SetSpectator {
                player: g1_pid,
                spectator: true,
            });
        }
        for _ in 0..30 {
            host.poll_network_events();
            g1.poll_network_events();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            !host.is_spectator(g1_pid),
            "Host MUST reject SetSpectator while match_active == true"
        );

        // Exchange lockstep turns with AI command stamped with ai_pid!
        let mut ai_cmds = BTreeMap::new();
        ai_cmds.insert(
            ai_pid,
            vec![PlayerCommand::TeamPing {
                point: Vec2Fx::from_ints(12, 12),
                kind: rw_types::PingKind::Attack,
            }],
        );
        let _ = host.send_local_and_ai_lockstep_turns(Tick::ZERO, Vec::new(), ai_cmds, None);
        let _ = g1.send_local_lockstep_turn(Tick::ZERO, Vec::new(), None);
        let _ = g2.send_local_lockstep_turn(Tick::ZERO, Vec::new(), None);
        // Tick 0..6 are bootstrapped; Tick 6 carries the AI ping turn!
        for t in 0..6_u64 {
            assert!(
                host.try_pop_ready_lockstep_commands(Tick(t))
                    .expect("host bootstrap")
                    .is_some()
            );
            assert!(
                g1.try_pop_ready_lockstep_commands(Tick(t))
                    .expect("g1 bootstrap")
                    .is_some()
            );
            assert!(
                g2.try_pop_ready_lockstep_commands(Tick(t))
                    .expect("g2 bootstrap")
                    .is_some()
            );
        }
        let mut host_t6 = None;
        let mut g1_t6 = None;
        for _ in 0..80 {
            if host_t6.is_none() {
                host_t6 = host
                    .try_pop_ready_lockstep_commands(Tick(6))
                    .expect("host t6");
            }
            if g1_t6.is_none() {
                g1_t6 = g1.try_pop_ready_lockstep_commands(Tick(6)).expect("g1 t6");
            }
            g2.poll_network_events();
            if host_t6.is_some() && g1_t6.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let h_cmds = host_t6.expect("Host received ready tick 6 with AI turn");
        let g_cmds = g1_t6.expect("Guest received ready tick 6 with Host-relayed AI turn");
        assert!(
            h_cmds.iter().any(|c| c.player == ai_pid),
            "Host tick 6 must preserve AI command stamped with ai_pid"
        );
        assert!(
            g_cmds.iter().any(|c| c.player == ai_pid),
            "Guest tick 6 must receive Host-relayed AI command stamped with ai_pid"
        );

        // 5. Mid-match kick_player adds target to permanently_dropped_peers & prevents deadlock
        let g2_pid = g2.local_player_slot;
        let g2_peer = g2.local_peer;
        host.kick_player(g2_pid, "Mid-match kick");
        assert!(
            host.take_pending_kick_resync(),
            "Active-match kick with surviving peer must flag pending_kick_resync"
        );
        assert!(
            host.host_accept_state
                .lock()
                .expect("accept state")
                .permanently_dropped_peers
                .contains(&g2_peer),
            "Mid-match kick must record target in permanently_dropped_peers"
        );
        assert!(
            !host
                .lockstep_session
                .as_ref()
                .expect("host session")
                .players()
                .contains(&g2_pid),
            "Mid-match kick must remove kicked player from Host LockstepSession"
        );

        // 6. ReturnToBattleroom clears permanently_dropped_peers & transient state and resets tick 0
        host.send_return_to_battleroom();
        assert!(
            host.host_accept_state
                .lock()
                .expect("accept state")
                .permanently_dropped_peers
                .is_empty(),
            "ReturnToBattleroom must clear permanently_dropped_peers for Match 2"
        );
        assert_eq!(
            host.lockstep_session
                .as_ref()
                .map(LockstepSession::current_tick),
            Some(Tick::ZERO)
        );
        host.close_room();
        assert!(!host.is_host);
        assert!(!host.is_p2p_connected());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w17_bilateral_desync_spectator_sync_chat_isolation_last_kick_and_hardening() {
        let map = build_tactical_arena("w17_mp", "W17 MP", BiomeKind::NeonRidge, 64, 64, 4);
        let reg_hash = [0x17; 32];

        // 1. Room code rotation across hosted rooms + monotonic/unique NAT nonces + trimmed join ticket
        let mut host = NetBridge::new(Vec::new(), &map, reg_hash);
        host.stun_enabled = false;
        host.set_callsign("HostAlpha");
        host.set_host_max_players(4);
        let ticket_1 = host
            .host_room(P2pMode::DirectTicket, &map, reg_hash)
            .expect("first host_room");
        let code_1 = host.host_room_code.clone();
        host.close_room();
        let ticket_2 = host
            .host_room(P2pMode::DirectTicket, &map, reg_hash)
            .expect("second host_room");
        let code_2 = host.host_room_code.clone();
        assert_ne!(
            code_1, code_2,
            "consecutive hosted rooms must rotate host_room_code"
        );
        assert_ne!(ticket_1, ticket_2);
        let n1 = next_nat_nonce(host.local_peer);
        let n2 = next_nat_nonce(host.local_peer);
        let n3 = next_nat_nonce(host.local_peer);
        assert!(n1 != n2 && n2 != n3 && n1 != n3);

        let rw1_padded = format!("  {ticket_2} \n ");
        let mut g1 = NetBridge::new(Vec::new(), &map, reg_hash);
        g1.stun_enabled = false;
        g1.set_callsign("SpecGuest");
        let _ = g1
            .connect_to_ticket(
                &rw1_padded,
                map.content_hash,
                reg_hash,
                Duration::from_secs(3),
            )
            .expect("g1 connect");
        assert_eq!(
            g1.last_joined_ticket_rw1.as_deref(),
            Some(ticket_2.as_str()),
            "last_joined_ticket_rw1 must be trimmed cleanly"
        );

        let mut g2 = NetBridge::new(Vec::new(), &map, reg_hash);
        g2.stun_enabled = false;
        g2.set_callsign("CombatGuest");
        let _ = g2
            .connect_to_ticket(
                &ticket_2,
                map.content_hash,
                reg_hash,
                Duration::from_secs(3),
            )
            .expect("g2 connect");

        for _ in 0..100 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if host.active_links.len() == 2 && g1.roster.len() >= 3 && g2.roster.len() >= 3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(host.active_links.len(), 2);

        // 2. Spectator mode sync across `send_start_match`, `send_return_to_battleroom`, and
        //    Spectator `team_only` chat isolation (NEVER leaking into Team 0 combatant chat!)
        let g1_pid = g1.local_player_slot;
        let g2_pid = g2.local_player_slot;
        host.set_spectator(g1_pid, true);
        host.send_start_match(1717, map.id.clone());
        let mut g1_launched = false;
        let mut g2_launched = false;
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if g1.take_pending_match_launch().is_some() {
                g1_launched = true;
            }
            if g2.take_pending_match_launch().is_some() {
                g2_launched = true;
            }
            if g1_launched && g2_launched && g1.is_spectator(g1_pid) && g2.is_spectator(g1_pid) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(g1_launched && g2_launched);
        assert!(g1.is_spectator(g1_pid));
        assert!(
            g2.is_spectator(g1_pid),
            "StartMatch must replay SetSpectator for all active spectators"
        );

        // Spectator sends `team_only = true` chat -> Host routes ONLY to spectators (Team 255), NOT combatant G2!
        g1.send_in_game_chat(TeamId(0), true, "spectator-secret-note");
        let mut g2_chats = Vec::new();
        let mut host_chats = Vec::new();
        for _ in 0..40 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            g2_chats.extend(g2.drain_in_game_chat());
            host_chats.extend(host.drain_in_game_chat());
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            !g2_chats
                .iter()
                .any(|(_, _, _, t)| t == "spectator-secret-note"),
            "Spectator team_only chat MUST NOT leak to non-spectator combatant G2"
        );
        assert!(
            !host_chats
                .iter()
                .any(|(_, _, _, t)| t == "spectator-secret-note"),
            "Spectator team_only chat MUST NOT leak to non-spectator Host"
        );

        // 3. Bilateral desync detection & `DesyncAlert` broadcast across Host and Guest!
        let combat_players = vec![PlayerId(0), g2_pid];
        host.ensure_lockstep_session_for_players(&combat_players);
        g2.ensure_lockstep_session_for_players(&combat_players);
        g2.set_match_active(true);

        let bad_checksum = SimChecksums {
            units: [0xAA; 32],
            overall: [0xBB; 32],
            ..SimChecksums::default()
        };
        let good_checksum = SimChecksums {
            units: [0x11; 32],
            overall: [0x22; 32],
            ..SimChecksums::default()
        };

        // Tick 0..5 bootstrap, then Tick 6 carries mismatched checksums -> BOTH sides detect/receive DesyncAlert!
        for t in 0..6_u64 {
            let _ = host.try_pop_ready_lockstep_commands(Tick(t));
            let _ = g2.try_pop_ready_lockstep_commands(Tick(t));
        }
        let _ = host.send_local_lockstep_turn(Tick::ZERO, Vec::new(), Some(good_checksum));
        let _ = g2.send_local_lockstep_turn(Tick::ZERO, Vec::new(), Some(bad_checksum));

        let mut host_desync = None;
        let mut g2_desync = None;
        for _ in 0..100 {
            host.poll_network_events();
            g2.poll_network_events();
            let _ = host.try_pop_ready_lockstep_commands(Tick(6));
            let _ = g2.try_pop_ready_lockstep_commands(Tick(6));
            if host_desync.is_none() {
                host_desync = host.take_pending_desync_report();
            }
            if g2_desync.is_none() {
                g2_desync = g2.take_pending_desync_report();
            }
            if host_desync.is_some() && g2_desync.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let h_rep = host_desync.expect("Host must detect/capture bilateral DesyncReport");
        let g_rep = g2_desync.expect("Guest must receive/capture bilateral DesyncReport");
        assert_eq!(h_rep.tick, Tick::ZERO);
        assert_eq!(g_rep.tick, Tick::ZERO);

        // 4. `missing_lockstep_peer_labels` reports waiting peers cleanly when a turn is missing
        let missing = host.missing_lockstep_peer_labels(Tick(999));
        assert!(
            !missing.is_empty(),
            "missing_lockstep_peer_labels must identify peers who have not delivered Tick(999)"
        );

        // 5. ReturnToBattleroom preserves & broadcasts active spectator state
        host.send_return_to_battleroom();
        for _ in 0..50 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if g2.take_return_to_battleroom() && g2.is_spectator(g1_pid) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(host.is_spectator(g1_pid));
        assert!(g2.is_spectator(g1_pid));

        // 6. Kicking all remaining guests mid-match sets `pending_host_all_guests_kicked` (zero soft-lock!)
        host.set_match_active(true);
        host.kick_player(g1_pid, "kick spec");
        assert!(
            !host.take_pending_host_all_guests_kicked(),
            "kicking 1 of 2 guests still leaves G2 connected"
        );
        host.kick_player(g2_pid, "kick last guest");
        assert!(
            host.take_pending_host_all_guests_kicked(),
            "kicking the final connected human guest mid-match must flag pending_host_all_guests_kicked"
        );
        assert!(host.active_links.is_empty());

        host.close_room();
        g1.close_room();
        g2.close_room();
    }

    fn make_w17_test_path_refinement(
        order_id: OrderId,
        unit: UnitId,
        waypoints: Vec<Vec2Fx>,
        formation: Formation,
        ghost_waypoints: Vec<Vec2Fx>,
        threat_peak: Option<(Vec2Fx, f32)>,
    ) -> PathRefinement {
        let (threat_peak_pos, threat_peak_radius_tiles) =
            threat_peak.map_or((None, 0.0), |(pos, radius)| (Some(pos), radius));
        PathRefinement {
            squad_id: SquadId(u32::try_from(order_id.0).unwrap_or(1)),
            order_id,
            cmd: SimCommand::RefineRoute {
                team: TeamId(0),
                order_id,
                units: vec![unit],
                waypoints,
                policy: RoutePolicy::SafeFlank,
            },
            formation_cmd: None,
            route_policy: RoutePolicy::SafeFlank,
            formation,
            avoid_killzones: true,
            player_urgency: 2,
            confidence: 0.91,
            latency_ms: 21,
            ghost_reason: String::from("FLANK"),
            ghost_waypoints,
            threat_peak_pos,
            threat_peak_radius_tiles,
            is_ambush_reroute: false,
        }
    }

    #[test]
    fn w17_smart_path_bridge_cancel_prune_threat_peak_and_over_cliff() {
        let mut bridge = SmartPathBridge::new(true, false);

        // 1. `poll_async_refinements`, `cancel_orders_for_units`, `prune_stale_state`
        assert_eq!(bridge.poll_async_refinements(), Vec::new());
        let u1 = UnitId::new(1, 1);
        let u2 = UnitId::new(2, 1);
        bridge.cancel_orders_for_units(OrderId(10), &[u1, u2], false);
        for i in 0_u64..80 {
            bridge.pending_order_meta.insert(
                OrderId(i),
                (
                    Vec2Fx::from_ints(1, 1),
                    Vec2Fx::from_ints(10, 10),
                    MoveDomain::Land,
                ),
            );
        }
        let mut live = BTreeSet::new();
        live.insert(u1);
        bridge.prune_stale_state(Tick(180), &live);
        assert!(
            bridge.pending_order_meta.len() <= 64,
            "prune_stale_state must bound pending_order_meta to <= 64"
        );

        // 2. `convert_async_refinement` uses real `threat_peak_pos`/`threat_peak_radius_tiles`
        //    and falls back to midpoint (radius 4.5) ONLY when `threat_peak_pos` is `None`!
        let origin = Vec2Fx::from_ints(4, 10);
        let dest = Vec2Fx::from_ints(44, 10);
        let peak = Vec2Fx::from_ints(31, 13);
        let refined_real = make_w17_test_path_refinement(
            OrderId(50),
            u1,
            vec![Vec2Fx::from_ints(24, 22), dest],
            Formation::TanksFront,
            vec![origin, Vec2Fx::from_ints(24, 22), dest],
            Some((peak, 7.5)),
        );
        let smart_real =
            bridge.convert_async_refinement(refined_real, origin, dest, MoveDomain::Air);
        assert_eq!(smart_real.ghost_route.threat_rings.len(), 1);
        let ring = &smart_real.ghost_route.threat_rings[0];
        assert!((ring.center[0] - 31.0).abs() < 0.01);
        assert!((ring.center[1] - 13.0).abs() < 0.01);
        assert!((ring.radius - 7.5).abs() < 0.01);
        assert!(ring.is_anti_air);

        let refined_fallback = make_w17_test_path_refinement(
            OrderId(51),
            u2,
            vec![dest],
            Formation::Default,
            Vec::new(),
            None,
        );
        let smart_fb =
            bridge.convert_async_refinement(refined_fallback, origin, dest, MoveDomain::Land);
        let ring_fb = &smart_fb.ghost_route.threat_rings[0];
        assert!((ring_fb.center[0] - 24.0).abs() < 0.01);
        assert!((ring_fb.center[1] - 10.0).abs() < 0.01);
        assert!((ring_fb.radius - 4.5).abs() < 0.01);
        assert!(!ring_fb.is_anti_air);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w18_loop4_optimistic_safe_flank_ghost_origin_and_true_threat_delta() {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let mods = ModBridge::load_from_dir(&mods_dir);
        let reg = mods.active_registry();
        let arena = build_tactical_arena("w18_l4", "W18 L4", BiomeKind::NeonRidge, 64, 64, 2);
        let mut cfg = MatchConfig::default_skirmish(1801, &arena.id);
        cfg.set_fog_mode(FogMode::Los);
        let mut world = SimWorld::with_world(arena.map, Arc::clone(&reg), 1801, 2, cfg);

        let tank_ty = resolve_unit_type(&reg, &["tank"], rw_sim::unit_ids::TANK);
        let scout_ty = resolve_unit_type(&reg, &["scout", "tank"], rw_sim::unit_ids::TANK);
        let turret_ty = resolve_unit_type(
            &reg,
            &["turret_t3", "turret_t2", "turret_t1"],
            rw_sim::unit_ids::AA_TURRET,
        );

        let tank_id = world
            .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(10, 32))
            .expect("spawn friendly tank");
        let _scout_id = world
            .spawn_unit(TeamId(0), scout_ty, Vec2Fx::from_ints(22, 32))
            .expect("spawn friendly spotter");
        let _enemy_turret = world
            .spawn_unit(TeamId(1), turret_ty, Vec2Fx::from_ints(24, 32))
            .expect("spawn visible enemy turret");

        // Step a few ticks so fog + DangerMap populate real threat along (10,32)->(42,32).
        for _ in 0..8 {
            let _ = world.step(&[]);
        }

        let mut bridge = SmartPathBridge::new(true, false);

        let origin = Vec2Fx::from_ints(10, 32);
        let threatened_dest = Vec2Fx::from_ints(42, 32);

        // 1. Optimistic dispatch carries `RoutePolicy::SafeFlank` on threatened corridors,
        //    and `RoutePolicy::Direct` on safe corridors!
        let threatened_dispatch = bridge.dispatch_smart_move_ext(
            &mut world,
            TeamId(0),
            PlayerId(0),
            OrderId(100),
            &[tank_id],
            MoveDomain::Land,
            origin,
            threatened_dest,
            false,
            false,
            false,
        );
        assert!(
            threatened_dispatch.refinement_dispatched,
            "threatened corridor must dispatch deterministic corridor refinement"
        );
        assert!(
            matches!(
                threatened_dispatch.move_cmd,
                SimCommand::MoveSquad {
                    policy: RoutePolicy::SafeFlank,
                    ..
                }
            ),
            "optimistic move_cmd must start flanking at 0 ms, got {:?}",
            threatened_dispatch.move_cmd
        );

        let safe_origin = Vec2Fx::from_ints(4, 8);
        let safe_dest = Vec2Fx::from_ints(4, 18);
        let safe_dispatch = bridge.dispatch_smart_move_ext(
            &mut world,
            TeamId(0),
            PlayerId(0),
            OrderId(101),
            &[tank_id],
            MoveDomain::Land,
            safe_origin,
            safe_dest,
            false,
            false,
            false,
        );
        assert!(!safe_dispatch.refinement_dispatched);
        assert!(matches!(
            safe_dispatch.move_cmd,
            SimCommand::MoveSquad {
                policy: RoutePolicy::Direct,
                ..
            }
        ));
        let _ = bridge.advisor().wait_idle(Duration::from_secs(2));
        let _ = bridge.poll_async_refinements();

        // 2. `convert_async_refinement` prepends `origin` when `ghost_waypoints`
        //    excludes it (without duplicating when `origin` is already present).
        let mid = Vec2Fx::from_ints(24, 20);
        let refined_no_origin = make_w17_test_path_refinement(
            OrderId(102),
            tank_id,
            vec![mid, threatened_dest],
            Formation::Default,
            vec![mid, threatened_dest],
            None,
        );
        let smart_prepended = bridge.convert_async_refinement(
            refined_no_origin,
            origin,
            threatened_dest,
            MoveDomain::Land,
        );
        assert_eq!(smart_prepended.ghost_route.waypoints.len(), 3);
        assert!((smart_prepended.ghost_route.waypoints[0][0] - 10.0).abs() < 0.01);
        assert!((smart_prepended.ghost_route.waypoints[0][1] - 32.0).abs() < 0.01);

        let refined_with_origin = make_w17_test_path_refinement(
            OrderId(103),
            tank_id,
            vec![mid, threatened_dest],
            Formation::Default,
            vec![origin, mid, threatened_dest],
            None,
        );
        let smart_dedup = bridge.convert_async_refinement(
            refined_with_origin,
            origin,
            threatened_dest,
            MoveDomain::Land,
        );
        assert_eq!(
            smart_dedup.ghost_route.waypoints.len(),
            3,
            "origin must NOT be duplicated when ghost_waypoints already starts at origin"
        );

        // 3. `check_transit_ambushes` computes true `threat_delta`, prevents flat-threat
        //    2s spam, re-triggers on genuine new threat increase, and prunes stopped orders!
        let slow_ty = resolve_unit_type(
            &reg,
            &["artillery", "heavy_tank", "tank"],
            rw_sim::unit_ids::TANK,
        );
        let transit_unit = world
            .spawn_unit(TeamId(0), slow_ty, Vec2Fx::from_ints(4, 32))
            .expect("spawn transit unit");
        let order_id = OrderId(200);
        let _ = world.step(&[SimCommand::MoveSquad {
            team: TeamId(0),
            order_id,
            squad_id: None,
            units: vec![transit_unit],
            destination: Vec2Fx::from_ints(58, 32),
            policy: RoutePolicy::Direct,
            formation: Formation::Default,
            queued: false,
        }]);
        bridge.last_route_threat.clear();

        let first = bridge.check_transit_ambushes(&mut world, TeamId(0), PlayerId(0));
        assert_eq!(
            first, 1,
            "first transit ambush check with newly observed corridor threat >= 20 must dispatch"
        );
        let recorded = bridge
            .last_route_threat
            .get(&(order_id, MoveDomain::Land))
            .copied()
            .expect("last_route_threat recorded for active order");
        assert!(recorded >= DEFAULT_AMBUSH_THREAT_DELTA);

        // Advance past the 120-tick ambush cooldown with flat threat -> MUST NOT spam!
        for _ in 0..130 {
            let _ = world.step(&[]);
        }
        let flat_again = bridge.check_transit_ambushes(&mut world, TeamId(0), PlayerId(0));
        assert_eq!(
            flat_again, 0,
            "flat route threat after 2s cooldown must produce threat_delta == 0 (zero spam!)"
        );

        // Reveal additional heavy enemy turrets along the remaining corridor to push threat higher
        // by >= 20 -> true positive `threat_delta` must trigger a fresh ambush check!
        let watch_ty = resolve_unit_type(
            &reg,
            &["watch_tower_t1", "radar_tower", "radar"],
            rw_sim::unit_ids::RADAR_TOWER,
        );
        let _spotter2 = world
            .spawn_unit(TeamId(0), watch_ty, Vec2Fx::from_ints(42, 16))
            .expect("spawn safe watch tower spotter");
        for (x, y) in [(40, 32), (41, 32), (42, 32), (43, 32)] {
            let _ = world.spawn_unit(TeamId(1), turret_ty, Vec2Fx::from_ints(x, y));
        }
        for _ in 0..35 {
            let _ = world.step(&[]);
        }
        // Ensure the transit unit is still moving toward (58, 32) on `order_id`
        if let Some(u) = world.unit(transit_unit)
            && matches!(u.order, UnitOrder::Move { .. })
        {
            let _ = bridge.advisor().wait_idle(Duration::from_secs(2));
            let spike = bridge.check_transit_ambushes(&mut world, TeamId(0), PlayerId(0));
            assert_eq!(
                spike, 1,
                "genuinely newly revealed corridor threat spike >= 20 must dispatch ambush reroute"
            );
        }

        // Stop the unit -> completed/inactive OrderId MUST be pruned from `last_route_threat`!
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Stop {
                units: vec![transit_unit],
            },
        }]);
        let after_stop = bridge.check_transit_ambushes(&mut world, TeamId(0), PlayerId(0));
        assert_eq!(after_stop, 0);
        assert!(
            bridge.last_route_threat.is_empty(),
            "stopped/completed orders must be pruned from last_route_threat (zero leak)"
        );
    }

    #[test]
    fn w18_nostr_host_loop_no_busy_spin_and_no_poll_starvation() {
        let rt = TokioRuntimeBuilder::new_current_thread()
            .enable_time()
            .build()
            .expect("build test tokio runtime");

        rt.block_on(async {
            // 1. Dropping `ann_tx` before `shutdown_tx` must disable the `ann_rx` select branch
            //    (`ann_closed = true`) instead of busy-spinning!
            let (_shutdown_tx, mut shutdown_rx) = watch::channel(false);
            let (ann_tx, mut ann_rx) = watch::channel::<Option<LobbyAnnouncement>>(None);
            let _ = ann_rx.borrow_and_update();
            drop(ann_tx);

            let mut ann_closed = false;
            let mut ticker = tokio::time::interval_at(
                tokio::time::Instant::now() + Duration::from_millis(45),
                Duration::from_millis(45),
            );
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

            let first =
                wait_nostr_host_loop_event(&mut shutdown_rx, &mut ann_rx, &mut ann_closed, &mut ticker)
                    .await;
            assert_eq!(first, NostrHostLoopWake::AnnouncementClosed);
            assert!(ann_closed, "closed ann_rx must latch ann_closed = true");

            let t0 = Instant::now();
            let second =
                wait_nostr_host_loop_event(&mut shutdown_rx, &mut ann_rx, &mut ann_closed, &mut ticker)
                    .await;
            assert_eq!(second, NostrHostLoopWake::PollTick);
            assert!(
                t0.elapsed() >= Duration::from_millis(25),
                "after ann_rx closes, loop must sleep until poll_ticker instead of busy-spinning (elapsed={:?})",
                t0.elapsed()
            );

            // 2. Frequent lobby edits (`edit_ann_tx.send_replace` every 8ms) must NEVER starve a
            //    persistent `tokio::time::Interval` (35ms period)!
            let (_edit_shutdown_tx, mut edit_shutdown_rx) = watch::channel(false);
            let (edit_ann_tx, mut edit_ann_rx) = watch::channel::<Option<LobbyAnnouncement>>(None);
            let _ = edit_ann_rx.borrow_and_update();
            let mut edit_ann_closed = false;
            let mut edit_ticker = tokio::time::interval_at(
                tokio::time::Instant::now() + Duration::from_millis(35),
                Duration::from_millis(35),
            );
            edit_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

            let spammer = tokio::spawn(async move {
                for _ in 0..25 {
                    tokio::time::sleep(Duration::from_millis(8)).await;
                    let _ = edit_ann_tx.send_replace(None);
                }
            });

            let mut poll_ticks = 0_u32;
            let mut ann_updates = 0_u32;
            let deadline = tokio::time::Instant::now() + Duration::from_millis(260);
            while poll_ticks < 2 && tokio::time::Instant::now() < deadline {
                let wake = tokio::time::timeout_at(
                    deadline,
                    wait_nostr_host_loop_event(
                        &mut edit_shutdown_rx,
                        &mut edit_ann_rx,
                        &mut edit_ann_closed,
                        &mut edit_ticker,
                    ),
                )
                .await
                .expect("persistent poll_ticker must not be starved by frequent lobby edits");
                match wake {
                    NostrHostLoopWake::PollTick => poll_ticks += 1,
                    NostrHostLoopWake::AnnouncementUpdated => ann_updates += 1,
                    _ => {}
                }
            }
            let _ = spammer.await;
            assert!(
                poll_ticks >= 2,
                "persistent interval must fire >= 2 PollTicks during lobby edit burst (got {poll_ticks})"
            );
            assert!(
                ann_updates >= 1,
                "lobby edits must still be observed alongside PollTicks"
            );
        });
    }

    #[test]
    fn w18_desync_alert_ignored_pre_match_and_cleared_on_start_match() {
        let map = build_tactical_arena("w18_desync", "W18 Desync", BiomeKind::NeonRidge, 32, 32, 2);
        let mod_hash = [18_u8; 32];
        let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
        host.stun_enabled = false;
        let ticket = host
            .host_room(P2pMode::DirectTicket, &map, mod_hash)
            .expect("host 2p room");

        let mut guest = NetBridge::new(Vec::new(), &map, mod_hash);
        guest.stun_enabled = false;
        guest
            .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("guest connects");

        for _ in 0..100 {
            host.poll_network_events();
            guest.poll_network_events();
            if host.connected_peer_count() == 1 && guest.roster.len() == 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!host.match_active && !guest.match_active);

        // 1. Pre-match `NetMessage::DesyncAlert` arriving while `!match_active` MUST be ignored!
        let stale_report = DesyncReport {
            tick: Tick(77),
            peer_a: PlayerId(0),
            peer_b: PlayerId(1),
            checksum_a: SimChecksums::default(),
            checksum_b: SimChecksums::default(),
            diverged_subsystems: vec!["units"],
        };
        for link in guest.active_links.values() {
            let _ = link
                .control_tx
                .send(NetMessage::DesyncAlert(stale_report.clone()));
        }
        for link in host.active_links.values() {
            let _ = link
                .control_tx
                .send(NetMessage::DesyncAlert(stale_report.clone()));
        }
        for _ in 0..25 {
            host.poll_network_events();
            guest.poll_network_events();
            std::thread::sleep(Duration::from_millis(8));
        }
        assert!(
            host.take_pending_desync_report().is_none(),
            "Host must ignore DesyncAlert while !match_active"
        );
        assert!(
            guest.take_pending_desync_report().is_none(),
            "Guest must ignore DesyncAlert while !match_active"
        );

        // 2. Stale Match #1 flags on BOTH Host and Guest MUST be cleared on `send_start_match` /
        //    `NetMessage::StartMatch` so Match #2 never starts poisoned!
        host.pending_desync_report = Some(stale_report.clone());
        host.pending_kick_resync = true;
        host.pending_host_all_guests_kicked = true;
        guest.pending_desync_report = Some(stale_report);
        guest.pending_kick_resync = true;
        guest.pending_host_all_guests_kicked = true;

        host.send_start_match(1818, map.id.clone());
        assert!(host.take_pending_desync_report().is_none());
        assert!(!host.take_pending_kick_resync());
        assert!(!host.take_pending_host_all_guests_kicked());

        let mut guest_launched = false;
        for _ in 0..80 {
            host.poll_network_events();
            guest.poll_network_events();
            if guest.pending_match_launch.is_some() {
                guest_launched = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(guest_launched, "Guest must receive StartMatch");
        assert!(guest.take_pending_desync_report().is_none());
        assert!(!guest.take_pending_kick_resync());
        assert!(!guest.take_pending_host_all_guests_kicked());

        host.close_room();
        guest.close_room();
    }

    #[test]
    fn w18_mid_match_kick_with_offline_peer_preserves_pause_and_lockstep() {
        let map = build_tactical_arena("w18_kick3p", "W18 Kick3p", BiomeKind::NeonRidge, 32, 32, 4);
        let mod_hash = [19_u8; 32];
        let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
        host.stun_enabled = false;
        let ticket = host
            .host_room(P2pMode::DirectTicket, &map, mod_hash)
            .expect("host 4p room");

        let mut g1 = NetBridge::new(Vec::new(), &map, mod_hash);
        g1.stun_enabled = false;
        g1.connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g1 connects");

        let mut g2 = NetBridge::new(Vec::new(), &map, mod_hash);
        g2.stun_enabled = false;
        g2.connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g2 connects");

        for _ in 0..100 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if host.connected_peer_count() == 2 && g1.roster.len() == 3 && g2.roster.len() == 3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let g1_pid = g1.local_player_slot;
        let g2_pid = g2.local_player_slot;
        host.send_start_match(1819, map.id.clone());
        host.ensure_lockstep_session_for_players(&[PlayerId(0), g1_pid, g2_pid]);

        // G2 disconnects temporarily mid-match -> offline in Host roster awaiting reconnect.
        g2.close_room();
        for _ in 0..100 {
            host.poll_network_events();
            if host
                .offline_roster_players()
                .iter()
                .any(|(pid, _)| *pid == g2_pid)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            host.offline_roster_players()
                .iter()
                .any(|(pid, _)| *pid == g2_pid),
            "G2 must be tracked as offline in Host roster"
        );

        // Host kicks online G1 while G2 is offline -> `active_links` becomes empty, YET Host
        // MUST NOT set `pending_host_all_guests_kicked` or drop `lockstep_session` while G2 is offline!
        host.kick_player(g1_pid, "kick online peer while g2 offline");
        assert!(host.active_links.is_empty());
        assert!(
            !host.take_pending_host_all_guests_kicked(),
            "kicking online peer while another peer is offline must NOT solo-unpause Host"
        );
        assert!(
            host.take_pending_kick_resync(),
            "kicking online peer while another peer is offline must trigger kick resync"
        );
        let session = host
            .lockstep_session
            .as_ref()
            .expect("lockstep_session must remain active while offline G2 is still in roster");
        assert!(session.players().contains(&g2_pid));
        assert!(!session.players().contains(&g1_pid));

        // Now kicking offline G2 removes the final remote human -> solo-unpause path activates!
        host.kick_player(g2_pid, "kick final offline peer");
        assert!(
            host.take_pending_host_all_guests_kicked(),
            "kicking the final remaining offline peer must activate solo-unpause cleanly"
        );
        assert!(host.lockstep_session.is_none());

        host.close_room();
        g1.close_room();
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w19_check_transit_ambushes_respects_shared_control_false_owner_filter() {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let mods = ModBridge::load_from_dir(&mods_dir);
        let reg = mods.active_registry();
        let arena = build_tactical_arena(
            "w19_ambush_shared_ctrl",
            "W19 Ambush Shared Control",
            BiomeKind::NeonRidge,
            64,
            64,
            2,
        );
        let mut cfg = MatchConfig::default_skirmish(19_006, &arena.id);
        cfg.shared_control = false;
        cfg.players = vec![
            rw_types::PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("LocalHuman"),
                control: rw_types::PlayerControl::Human,
                color_index: 0,
            },
            rw_types::PlayerSlot {
                id: PlayerId(1),
                team: TeamId(0),
                name: String::from("AllyAI"),
                control: rw_types::PlayerControl::Ai,
                color_index: 1,
            },
            rw_types::PlayerSlot {
                id: PlayerId(2),
                team: TeamId(1),
                name: String::from("EnemyAI"),
                control: rw_types::PlayerControl::Ai,
                color_index: 2,
            },
        ];
        let mut world = SimWorld::with_world(arena.map, reg.clone(), 19_006, 2, cfg);

        let slow_ty = resolve_unit_type(
            &reg,
            &["artillery", "heavy_tank", "tank"],
            rw_sim::unit_ids::TANK,
        );
        let watch_ty = resolve_unit_type(
            &reg,
            &["watch_tower_t1", "radar_tower", "radar"],
            rw_sim::unit_ids::RADAR_TOWER,
        );
        let turret_ty = resolve_unit_type(
            &reg,
            &["turret_t3", "turret_t2", "turret_t1"],
            rw_sim::unit_ids::AA_TURRET,
        );

        // Spotter + enemy turret cluster along corridor y=32 so Team 0 DangerMap sees >= 20 threat.
        let _spotter = world
            .spawn_unit_for_player(PlayerId(0), watch_ty, Vec2Fx::from_ints(24, 18))
            .expect("spawn watch tower spotter");
        for (x, y) in [(24, 32), (25, 32), (26, 32)] {
            let _ = world.spawn_unit_for_player(PlayerId(2), turret_ty, Vec2Fx::from_ints(x, y));
        }

        // Spawn an ALLY-owned moving squad on TeamId(0) (owner = PlayerId(1), NOT PlayerId(0)!).
        let ally_unit = world
            .spawn_unit_for_player(PlayerId(1), slow_ty, Vec2Fx::from_ints(4, 32))
            .expect("spawn ally unit");
        assert_eq!(world.unit(ally_unit).map(|u| u.owner), Some(PlayerId(1)));
        let ally_order = OrderId(300);
        let _ = world.step(&[SimCommand::MoveSquad {
            team: TeamId(0),
            order_id: ally_order,
            squad_id: None,
            units: vec![ally_unit],
            destination: Vec2Fx::from_ints(58, 32),
            policy: RoutePolicy::Direct,
            formation: Formation::Default,
            queued: false,
        }]);
        for _ in 0..8 {
            let _ = world.step(&[]);
        }

        let mut bridge = SmartPathBridge::new(true, false);

        // 1. With `shared_control == false`, polling as `PlayerId(0)` MUST skip `PlayerId(1)`'s squad!
        let dispatched_ally_only =
            bridge.check_transit_ambushes(&mut world, TeamId(0), PlayerId(0));
        assert_eq!(
            dispatched_ally_only, 0,
            "shared_control == false MUST skip ally-owned moving squads on same team"
        );
        assert!(
            !bridge
                .last_route_threat
                .keys()
                .any(|(oid, _)| *oid == ally_order),
            "ally-owned order must not be tracked in local player's last_route_threat"
        );
        assert_eq!(
            bridge.total_consultations, 0,
            "ally-owned moving squad must trigger ZERO ambush consultations"
        );

        // 2. Adding a local `PlayerId(0)` moving squad on the same team MUST still be inspected!
        let own_unit = world
            .spawn_unit_for_player(PlayerId(0), slow_ty, Vec2Fx::from_ints(4, 34))
            .expect("spawn own unit");
        assert_eq!(world.unit(own_unit).map(|u| u.owner), Some(PlayerId(0)));
        let own_order = OrderId(301);
        let _ = world.step(&[SimCommand::MoveSquad {
            team: TeamId(0),
            order_id: own_order,
            squad_id: None,
            units: vec![own_unit],
            destination: Vec2Fx::from_ints(58, 34),
            policy: RoutePolicy::Direct,
            formation: Formation::Default,
            queued: false,
        }]);
        let dispatched_with_own = bridge.check_transit_ambushes(&mut world, TeamId(0), PlayerId(0));
        assert_eq!(
            dispatched_with_own, 1,
            "local player's own moving squad must still be inspected while ally squad is skipped"
        );
        assert!(
            bridge
                .last_route_threat
                .keys()
                .any(|(oid, _)| *oid == own_order)
        );
        assert!(
            !bridge
                .last_route_threat
                .keys()
                .any(|(oid, _)| *oid == ally_order)
        );

        // 3. Enabling `shared_control == true` allows sweeping teammate squads on TeamId(0).
        let _ = bridge.advisor().wait_idle(Duration::from_secs(2));
        world.set_shared_control(true);
        let dispatched_shared = bridge.check_transit_ambushes(&mut world, TeamId(0), PlayerId(0));
        assert_eq!(
            dispatched_shared, 1,
            "shared_control == true should sweep teammate squad on same team"
        );
        assert!(
            bridge
                .last_route_threat
                .keys()
                .any(|(oid, _)| *oid == ally_order)
        );
    }

    #[test]
    fn duplicate_roster_names_are_disambiguated_case_insensitively() {
        let existing = vec![String::from("Commander"), String::from("commander (2)")];
        assert_eq!(
            disambiguate_roster_name(&existing, "Commander"),
            "Commander (3)"
        );
        assert_eq!(disambiguate_roster_name(&existing, "   "), "Commander (3)");
        assert_eq!(disambiguate_roster_name(&existing, "Valkyrie"), "Valkyrie");
        let long = "A".repeat(80);
        let dedup_long =
            disambiguate_roster_name(&[long[..MAX_CHAT_SENDER_BYTES].to_owned()], &long);
        assert!(dedup_long.len() <= MAX_CHAT_SENDER_BYTES);
        assert!(dedup_long.ends_with(" (2)"));
    }

    #[test]
    fn map_007_minimap_visual_material_identity_and_70_map_catalog() {
        use rw_types::TerrainVisualMaterial;

        // FrozenIceBarrier on MoltenSlag renders icy blue, not molten orange lava.
        let lava = terrain_visual_preview_rgba(
            BiomeKind::ToxicHighlands,
            TerrainKind::MoltenSlag,
            TerrainVisualMaterial::Default,
        );
        let ice = terrain_visual_preview_rgba(
            BiomeKind::ToxicHighlands,
            TerrainKind::MoltenSlag,
            TerrainVisualMaterial::FrozenIceBarrier,
        );
        assert!(
            lava.r() > lava.b(),
            "default lava should be warm orange: {lava:?}"
        );
        assert!(
            ice.b() > ice.r(),
            "frozen ice barrier should be cool blue: {ice:?}"
        );

        // TemperateGrass on ToxicHighlands IndustrialFloor renders green, not bright snow.
        let snow = terrain_visual_preview_rgba(
            BiomeKind::ToxicHighlands,
            TerrainKind::IndustrialFloor,
            TerrainVisualMaterial::Default,
        );
        let grass = terrain_visual_preview_rgba(
            BiomeKind::ToxicHighlands,
            TerrainKind::IndustrialFloor,
            TerrainVisualMaterial::TemperateGrass,
        );
        assert!(
            snow.r() > 180 && snow.b() > 180,
            "default snow should be bright: {snow:?}"
        );
        assert!(
            grass.g() > grass.r() && grass.g() > grass.b(),
            "grass override should be green: {grass:?}"
        );

        // CoastalSandTransition on AcidWetlands AcidSwamp renders warm sand, not toxic green.
        let acid = terrain_visual_preview_rgba(
            BiomeKind::AcidWetlands,
            TerrainKind::AcidSwamp,
            TerrainVisualMaterial::Default,
        );
        let sand = terrain_visual_preview_rgba(
            BiomeKind::AcidWetlands,
            TerrainKind::AcidSwamp,
            TerrainVisualMaterial::CoastalSandTransition,
        );
        assert!(
            acid.g() > acid.r(),
            "default acid swamp should be green: {acid:?}"
        );
        assert!(
            sand.r() > sand.b(),
            "coastal sand transition should be warm sand: {sand:?}"
        );

        // MapCatalog discovers all 70 playable maps across skirmish + survival + challenge + campaign.
        let maps_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps");
        let catalog = MapCatalog::load_from_dir(&maps_dir);
        assert_eq!(catalog.entries.len(), 70);
        assert!(
            catalog.load_notice.is_none(),
            "unexpected catalog load_notice: {:?}",
            catalog.load_notice
        );
    }

    #[test]
    fn queued_smart_move_never_leaks_pending_order_meta() {
        let reg = Arc::new(rw_sim::default_cyberpunk_registry());
        let map = rw_sim::MapData::flat_industrial(64, 64);
        let cfg = rw_types::MatchConfig::default_skirmish(4242, "flat_64");
        let mut world = rw_sim::SimWorld::with_world(map, Arc::clone(&reg), 4242, 2, cfg);
        let tank_ty = resolve_unit_type(&reg, &["tank"], rw_sim::unit_ids::TANK);
        let unit = world
            .spawn_unit(
                rw_types::TeamId(0),
                tank_ty,
                rw_types::Vec2Fx::from_ints(10, 10),
            )
            .expect("spawn tank");
        let mut bridge = SmartPathBridge::new(true, false);
        let before_consults = bridge.total_consultations;
        let dispatch = bridge.dispatch_smart_move_ext(
            &mut world,
            rw_types::TeamId(0),
            rw_types::PlayerId(0),
            rw_types::OrderId(77),
            &[unit],
            MoveDomain::Land,
            rw_types::Vec2Fx::from_ints(10, 10),
            rw_types::Vec2Fx::from_ints(50, 50),
            false,
            true,
            false,
        );
        assert!(!dispatch.refinement_dispatched);
        assert_eq!(bridge.total_consultations, before_consults);
        assert!(
            bridge.take_order_meta(rw_types::OrderId(77)).is_none(),
            "queued == true move order must never insert into pending_order_meta"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wave3b_typed_lobby_config_color_requests_ai_slots_and_no_chat_smuggling() {
        let map = build_tactical_arena(
            "wave3b_mp",
            "Wave 3B Arena",
            BiomeKind::NeonRidge,
            64,
            64,
            8,
        );
        let mod_hash = [0x3B_u8; 32];

        let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
        host.stun_enabled = false;
        host.set_callsign("HostW3B");
        let ticket = host
            .host_room(P2pMode::DirectTicket, &map, mod_hash)
            .expect("host room");
        host.set_host_max_players(6);

        let mut g1 = NetBridge::new(Vec::new(), &map, mod_hash);
        g1.stun_enabled = false;
        g1.set_callsign("GuestAlpha");
        g1.max_players = 2; // intentionally stale before typed LobbyRulesSync

        let mut g2 = NetBridge::new(Vec::new(), &map, mod_hash);
        g2.stun_enabled = false;
        g2.set_callsign("GuestBravo");

        g1.connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g1 connects");
        g2.connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g2 connects");

        for _ in 0..100 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if host.connected_peer_count() == 2
                && g1.roster.len() == 3
                && g2.roster.len() == 3
                && g1.max_players == 6
                && g2.max_players == 6
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(g1.max_players, 6);
        assert_eq!(g2.max_players, 6);
        assert_eq!(g1.lobby_rules().max_players, 6);
        assert_eq!(g2.lobby_rules().max_players, 6);
        assert!(
            host.lobby_chat.is_empty() && g1.lobby_chat.is_empty() && g2.lobby_chat.is_empty(),
            "typed max_players sync must never emit LobbyChat messages"
        );

        // 1. Host updates max_players and host color -> synced via typed LobbyRulesSync (zero chat!).
        host.set_host_max_players(5);
        let host_col = host.cycle_player_color(PlayerId(0));
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if g1.max_players == 5
                && g2.max_players == 5
                && g1.player_color_index(PlayerId(0)) == host_col
                && g2.player_color_index(PlayerId(0)) == host_col
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(g1.max_players, 5);
        assert_eq!(g2.max_players, 5);
        assert_eq!(g1.player_color_index(PlayerId(0)), host_col);
        assert_eq!(g2.player_color_index(PlayerId(0)), host_col);

        // 2. Guest sends typed RequestColorChange -> Host validates & broadcasts typed player_colors.
        let g1_pid = g1.local_player_slot;
        assert!(
            g1.request_color_change(u8::try_from(MAX_PLAYER_COLOR_INDICES).unwrap())
                .is_err(),
            "OOB color index must be rejected"
        );
        g1.request_color_change(7)
            .expect("guest sends RequestColorChange");
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if host.player_color_index(g1_pid) == 7
                && g1.player_color_index(g1_pid) == 7
                && g2.player_color_index(g1_pid) == 7
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(host.player_color_index(g1_pid), 7);
        assert_eq!(g1.player_color_index(g1_pid), 7);
        assert_eq!(g2.player_color_index(g1_pid), 7);
        assert_eq!(host.lobby_rules().player_colors.get(&g1_pid), Some(&7));
        assert!(
            host.lobby_chat.is_empty() && g1.lobby_chat.is_empty() && g2.lobby_chat.is_empty(),
            "typed color sync must never smuggle LobbyChat messages"
        );

        // 3. Literal `\x1eRW_LOBBY_CFG:...` sent over LobbyChat (by either Host or Guest) is
        //    treated strictly as plain chat text and NEVER mutates max_players or player_colors!
        let smuggled_max = "\x1eRW_LOBBY_CFG:max_players=9";
        let smuggled_colors = "\x1eRW_LOBBY_CFG:colors=0=9,1=8";
        let smuggled_req = "\x1eRW_LOBBY_CFG:color_req=4";
        host.send_lobby_chat(smuggled_max);
        host.send_lobby_chat(smuggled_colors);
        g1.send_lobby_chat(smuggled_req);
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if g1.lobby_chat.iter().any(|(_, t)| t == smuggled_colors)
                && host.lobby_chat.iter().any(|(_, t)| t == smuggled_req)
                && g2.lobby_chat.iter().any(|(_, t)| t == smuggled_req)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            g1.lobby_chat.iter().any(|(_, t)| t == smuggled_max),
            "LobbyChat carrying old max_players prefix must appear verbatim as normal chat"
        );
        assert!(
            g1.lobby_chat.iter().any(|(_, t)| t == smuggled_colors),
            "LobbyChat carrying old colors prefix must appear verbatim as normal chat"
        );
        assert!(
            host.lobby_chat.iter().any(|(_, t)| t == smuggled_req),
            "LobbyChat carrying old color_req prefix must appear verbatim as normal chat"
        );
        assert_eq!(host.max_players, 5);
        assert_eq!(g1.max_players, 5);
        assert_eq!(g2.max_players, 5);
        assert_eq!(host.player_color_index(PlayerId(0)), host_col);
        assert_eq!(g1.player_color_index(PlayerId(0)), host_col);
        assert_eq!(host.player_color_index(g1_pid), 7);
        assert_eq!(g1.player_color_index(g1_pid), 7);

        // 4. Typed AI roster slot carries `ai_difficulty: Some(...)` with zeroed `PeerId` (no magic prefix!).
        let ai_pid = host.add_lobby_ai().expect("add AI slot");
        assert!(host.set_lobby_ai_difficulty(ai_pid, AiDifficulty::Impossible));
        for _ in 0..80 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if g1.lobby_ai_difficulty(ai_pid) == Some(AiDifficulty::Impossible)
                && g2.lobby_ai_difficulty(ai_pid) == Some(AiDifficulty::Impossible)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let g1_ai_entry = g1
            .roster
            .iter()
            .find(|e| e.player == ai_pid)
            .expect("AI entry synced to guest");
        assert_eq!(g1_ai_entry.peer_id, PeerId::default());
        assert_eq!(g1_ai_entry.ai_difficulty, Some(5));
        assert!(g1_ai_entry.is_ai());

        // 5. Guest-forged `LobbyRulesSync` attempting to overwrite `max_players` / `player_colors`
        //    is rejected by Host's QUIC control-stream authority guard without mutating Host state.
        let forged_rules = MatchRulesSync {
            max_players: 10,
            player_colors: [(PlayerId(0), 9), (g1_pid, 1)].into(),
            ..MatchRulesSync::default()
        };
        if let Some(link) = g2.active_links.get(&PlayerId(0)) {
            let _ = link
                .control_tx
                .send(NetMessage::LobbyRulesSync(forged_rules));
        }
        for _ in 0..50 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            if host.connected_peer_count() == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(host.max_players, 5);
        assert_eq!(host.player_color_index(PlayerId(0)), host_col);
        assert_eq!(host.player_color_index(g1_pid), 7);
        assert_eq!(
            host.connected_peer_count(),
            1,
            "Host must drop the guest connection that forged LobbyRulesSync"
        );

        // 6. `announcement_to_discovered` uses typed `ann.fog_mode` and ignores literal `[FOG:LOS]` in `room_name`.
        let tricky_ann = LobbyAnnouncement {
            room_code: String::from("TRICKY-1"),
            room_name: String::from("Battle [FOG:LOS]"),
            host_name: String::from("HostW3B"),
            host_peer: host.local_peer,
            map_id: map.id.clone(),
            biome: map.biome,
            fog_mode: FogMode::None,
            player_count: 1,
            max_players: 5,
            map_hash: map.content_hash,
            mod_bundle_hash: mod_hash,
            quic_addr: String::from("127.0.0.1:37780"),
            ticket_rw1: ticket,
            timestamp_unix_s: current_unix_secs(),
        };
        let discovered = announcement_to_discovered(tricky_ann, P2pMode::LanDiscovery, mod_hash);
        assert_eq!(discovered.fog_mode, FogMode::None);

        host.close_room();
        g1.close_room();
        g2.close_room();
    }
}
