//! Standard Tiled XML (`.tmx`) map loader and programmatic map integrity validator.
//!
//! Parses standard Tiled `.tmx` files containing:
//! - Map-level `<properties>` (`id`, `name`, `biome`, `max_players`, `symmetry_check`,
//!   `team_layout`, `naval_capable`, and any custom properties).
//! - CSV-encoded `<layer name="terrain">` mapped deterministically onto [`TerrainKind`].
//! - Optional CSV-encoded `<layer name="elevation">` (`0..=5`, defaults from `terrain` if omitted).
//! - Optional CSV-encoded `<layer name="roads">` (`0` = none, `1` = dirt path, `2` = paved road/pad).
//! - `<objectgroup name="spawns">` with `slot` and `team` properties.
//! - `<objectgroup name="resources">` with `tier` properties (`natural`, `expansion`, `contested`).
//! - Optional `<objectgroup name="landmarks">` parsed into [`MapProp`] entries (deterministically
//!   synthesized as fallback if omitted).
//! - Optional `<objectgroup name="trees">` with trunk centers in pixels and an optional
//!   `type` property such as `1.4` (tree family and variant).
//!
//! Also provides [`validate_map_integrity`] and [`validate_loaded_map`] to verify bounds,
//! spawn count, radial / mirror-X symmetry (`<= 0.5` tiles), extractor fairness per spawn,
//! and multi-domain [`PathingEngine`] reachability.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use quick_xml::events::{BytesStart, Event};
use quick_xml::{Reader, XmlVersion};
use rw_types::{
    BiomeKind, Fixed, MoveDomain, RoutePolicy, TeamId, TerrainKind, TerrainVisualMaterial, TilePos,
    Vec2Fx,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::map::{
    AuthoredStartingUnit, AuthoredUnitMeta, MAX_ELEVATION_TIER, MAX_ROAD_MASK, MapCategory,
    MapData, MapProp, MapPropKind, MapScenario, MapTreePlacement, ScenarioPoint, ScenarioRect,
    ScenarioSetupAction, ScenarioTeamInfo, ScenarioTriggerDef, ScenarioTriggerKind,
    UnitDetectFilter,
};
use crate::pathing::{PathingEngine, is_passable};
use crate::tmx_classic::RawTmxObject;

/// Default symmetry tolerance in tiles (`<= 0.5` tiles per parity specification).
pub const DEFAULT_SYMMETRY_TOLERANCE_TILES: f64 = 0.5;

/// Mask removing Tiled's horizontal/vertical/diagonal flip bits from a tile GID.
const TILED_GID_MASK: u32 = 0x1FFF_FFFF;

/// Maximum supported TMX map width or height in tiles (`P3SC-001`).
pub(crate) const MAX_TMX_MAP_DIM: u16 = 512;

/// Maximum supported TMX tile count (`512 * 512 = 262_144`, `P3SC-001`).
pub(crate) const MAX_TMX_TILES: usize = 262_144;

/// Maximum allowed decompressed layer payload in bytes (`MAX_TMX_TILES * 4`, `P3SC-001`).
pub(crate) const MAX_TMX_DECOMPRESSED_BYTES: usize = MAX_TMX_TILES * 4;

/// Maximum coastal search radius (in tiles) when locating a spawn's nearest naval launch tile.
const NAVAL_COAST_SEARCH_RADIUS: i32 = 48;

/// Errors returned while loading, parsing, or validating a `.tmx` map.
#[derive(Debug, Error)]
pub enum TmxError {
    /// Filesystem I/O error reading a `.tmx` file or maps directory.
    #[error("failed to read TMX path '{path}': {message}")]
    Io {
        /// Offending file or directory path.
        path: PathBuf,
        /// Human-readable I/O error reason.
        message: String,
    },
    /// Malformed XML stream encountered by `quick-xml`.
    #[error("TMX XML parse error in '{source_name}': {message}")]
    Xml {
        /// File name or logical stream identifier.
        source_name: String,
        /// Underlying XML error text.
        message: String,
    },
    /// Required XML attribute missing on an element.
    #[error("TMX element <{element}> missing required attribute '{attribute}'")]
    MissingAttribute {
        /// XML element tag name.
        element: &'static str,
        /// Missing attribute name.
        attribute: &'static str,
    },
    /// Invalid or unparseable XML attribute value.
    #[error("TMX element <{element}> has invalid attribute {attribute}='{value}'")]
    InvalidAttribute {
        /// XML element tag name.
        element: &'static str,
        /// Attribute name.
        attribute: &'static str,
        /// Raw attribute text.
        value: String,
    },
    /// Required TMX layer (such as `terrain`) was not found.
    #[error("TMX map missing required layer '{name}'")]
    MissingLayer {
        /// Missing layer name.
        name: &'static str,
    },
    /// Unsupported `<data encoding="...">` format (only `csv` is supported).
    #[error("unsupported TMX layer encoding '{encoding}' (expected 'csv')")]
    UnsupportedEncoding {
        /// Encountered encoding attribute value.
        encoding: String,
    },
    /// Invalid map dimensions (`0` width or height).
    #[error("invalid TMX map dimensions {width}x{height} (must be >= 1x1)")]
    InvalidMapDimensions {
        /// Parsed map width.
        width: u16,
        /// Parsed map height.
        height: u16,
    },
    /// Terrain CSV layer tile count did not match `width * height`.
    #[error("TMX terrain layer tile count mismatch: expected {expected}, found {found}")]
    TileCountMismatch {
        /// Expected tile count (`width * height`).
        expected: usize,
        /// Actual parsed CSV entries.
        found: usize,
    },
    /// Unknown or unsupported tile GID encountered in CSV layer data.
    #[error("unknown TMX terrain GID {gid} at tile index {tile_index} (expected 1..=9)")]
    UnknownTileId {
        /// Raw GID with flip flags masked off.
        gid: u32,
        /// Row-major index of the offending tile.
        tile_index: usize,
    },
    /// Unrecognized biome property string.
    #[error("unknown TMX biome '{value}'")]
    UnknownBiome {
        /// Raw biome property value.
        value: String,
    },
    /// Invalid map-level custom property value.
    #[error("invalid TMX property '{name}'='{value}'")]
    InvalidProperty {
        /// Property name.
        name: String,
        /// Raw property value.
        value: String,
    },
    /// Unrecognized symmetry check mode passed to validator.
    #[error("unknown symmetry mode '{mode}' (expected 'radial_center' or 'mirror_x_pairs')")]
    UnknownSymmetryMode {
        /// Unrecognized symmetry string.
        mode: String,
    },
    /// TMX file is a Tiled automapping editor ruleset rather than a playable map (`MAP-001`).
    #[error("TMX file '{source_name}' is an editor automapping ruleset, not a playable map")]
    EditorRuleset {
        /// File name or logical identifier.
        source_name: String,
    },
}

/// Parsed player spawn point from `<objectgroup name="spawns">`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpawnPoint {
    /// 1-based player slot index.
    pub slot: u8,
    /// Default team assignment (`1`, `2`, ...).
    pub team: u8,
    /// Integer simulation tile coordinate.
    pub tile: TilePos,
    /// Exact sub-tile X coordinate (`object.x / tilewidth`).
    pub x_tiles: f64,
    /// Exact sub-tile Y coordinate (`object.y / tileheight`).
    pub y_tiles: f64,
}

/// Parsed resource pool marker from `<objectgroup name="resources">`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResourcePoolMeta {
    /// Integer simulation tile coordinate.
    pub tile: TilePos,
    /// Exact sub-tile X coordinate (`object.x / tilewidth`).
    pub x_tiles: f64,
    /// Exact sub-tile Y coordinate (`object.y / tileheight`).
    pub y_tiles: f64,
    /// Pool tier tag (`"natural"`, `"expansion"`, `"contested"`).
    pub tier: String,
}

/// Structured TMX metadata parsed alongside [`MapData`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TmxMapMetadata {
    /// Stable map slug identifier (from `id` property or filename stem).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Playable map category (`skirmish`, `survival`, `challenge`, `campaign`).
    #[serde(default)]
    pub category: MapCategory,
    /// Cyberpunk battlefield biome.
    pub biome: BiomeKind,
    /// Maximum supported players (`2..=10`).
    pub max_players: u8,
    /// Symmetry verification mode (`"radial_center"` or `"mirror_x_pairs"`).
    pub symmetry_check: String,
    /// Suggested team layout (e.g. `"1v1"`, `"2v2_or_FFA"`, `"5v5"`).
    pub team_layout: String,
    /// Whether this map includes playable naval waters connecting spawns.
    pub naval_capable: bool,
    /// Source Tiled pixel width per tile (typically `20`).
    pub tile_width_px: u16,
    /// Source Tiled pixel height per tile (typically `20`).
    pub tile_height_px: u16,
    /// Detailed spawn points in deterministic slot order.
    pub spawn_points: Vec<SpawnPoint>,
    /// Detailed resource pool placements.
    pub resource_pools: Vec<ResourcePoolMeta>,
    /// All raw map-level `<property>` key-value entries.
    pub properties: BTreeMap<String, String>,
}

/// Complete loaded TMX map asset bundling [`MapData`], metadata, and canonical BLAKE3 digest.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedMap {
    /// Source filesystem path (or logical name for in-memory parses).
    pub path: PathBuf,
    /// Deterministic simulation tile map.
    pub map: MapData,
    /// Rich TMX map metadata, spawns, and resource pool tiers.
    pub metadata: TmxMapMetadata,
    /// Canonical BLAKE3 digest matching `map.content_hash()`.
    pub content_hash: [u8; 32],
}

/// Programmatic integrity and fairness validation report for a map.
#[expect(
    clippy::struct_excessive_bools,
    reason = "validation report surfaces independent orthogonal reachability and bounds checks"
)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MapValidationReport {
    /// Map display name.
    pub map_name: String,
    /// Width in tiles.
    pub width: u16,
    /// Height in tiles.
    pub height: u16,
    /// Map biome.
    pub biome: BiomeKind,
    /// Number of spawns validated.
    pub spawn_count: usize,
    /// Number of resource nodes validated.
    pub resource_node_count: usize,
    /// Symmetry mode checked (`"radial_center"` or `"mirror_x_pairs"`).
    pub symmetry_mode: String,
    /// Worst-case symmetry deviation in tiles (`<= 0.5` required).
    pub max_symmetry_error_tiles: f64,
    /// Minimum count of nearby/natural extractors assigned to any spawn.
    pub min_extractors_per_spawn: usize,
    /// Maximum count of nearby/natural extractors assigned to any spawn.
    pub max_extractors_per_spawn: usize,
    /// Worst-case difference in nearest-extractor distance across spawns (in tiles).
    pub max_nearest_extractor_dist_diff_tiles: f64,
    /// Whether opposing spawns are reachable via `MoveDomain::Land`.
    pub land_connected: bool,
    /// Whether opposing spawns are reachable via `MoveDomain::Hover`.
    pub hover_connected: bool,
    /// Whether opposing spawns have mutually reachable coastal `MoveDomain::Naval` access.
    pub naval_connected: bool,
    /// Whether opposing spawns are reachable via `MoveDomain::Air`.
    pub air_connected: bool,
    /// Whether every spawn lies in-bounds on land-passable terrain and can reach its own pools.
    pub all_spawns_passable: bool,
    /// Whether every resource node lies strictly within map bounds.
    pub all_resources_in_bounds: bool,
    /// Overall pass/fail verdict.
    pub passed: bool,
    /// Human-readable list of any failed assertions.
    pub issues: Vec<String>,
}

/// Maps a 1-based Tiled terrain GID (`1..=9`, flip flags stripped) to [`TerrainKind`].
#[must_use]
pub const fn gid_to_terrain(gid: u32) -> Option<TerrainKind> {
    match gid & TILED_GID_MASK {
        1 => Some(TerrainKind::IndustrialFloor),
        2 => Some(TerrainKind::AshSand),
        3 => Some(TerrainKind::DeepWater),
        4 => Some(TerrainKind::ShallowWater),
        5 => Some(TerrainKind::MegastructureCliff),
        6 => Some(TerrainKind::MoltenSlag),
        7 => Some(TerrainKind::AcidSwamp),
        8 => Some(TerrainKind::Bridge),
        9 => Some(TerrainKind::ResourceNode),
        _ => None,
    }
}

/// Parses a biome name (case- and separator-insensitive) into [`BiomeKind`].
///
/// # Errors
/// Returns [`TmxError::UnknownBiome`] if unrecognized.
pub fn parse_biome_kind(raw: &str) -> Result<BiomeKind, TmxError> {
    let normalized: String = raw
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match normalized.as_str() {
        "neonridge" => Ok(BiomeKind::NeonRidge),
        "ashdesert" => Ok(BiomeKind::AshDesert),
        "slagcaldera" => Ok(BiomeKind::SlagCaldera),
        "acidwetlands" => Ok(BiomeKind::AcidWetlands),
        "darkarchipelago" => Ok(BiomeKind::DarkArchipelago),
        "toxichighlands" => Ok(BiomeKind::ToxicHighlands),
        _ => Err(TmxError::UnknownBiome {
            value: raw.to_owned(),
        }),
    }
}

/// Loads and parses a single `.tmx` file from disk into a [`LoadedMap`].
///
/// # Errors
/// Returns [`TmxError`] on filesystem read failure or malformed TMX content.
pub fn load_tmx_map(path: &Path) -> Result<LoadedMap, TmxError> {
    let xml = fs::read_to_string(path).map_err(|e| TmxError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unnamed_map");
    let mut loaded = parse_tmx_str_with_dir(&xml, stem, path.parent())?;
    loaded.path = path.to_path_buf();
    if loaded.metadata.category == MapCategory::Skirmish
        && let Some(parent_name) = path
            .parent()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
        && let Some(folder_cat) = MapCategory::parse_name(parent_name)
    {
        loaded.metadata.category = folder_cat;
    }
    Ok(loaded)
}

/// Discovers and parses every playable `.tmx` map across `dir/` (`skirmish`) and its scenario
/// subdirectories `dir/{survival,challenge,campaign}/`, isolating malformed files (`MAP-001`).
///
/// # Errors
/// Returns [`TmxError::Io`] only if `dir` itself cannot be listed.
pub fn load_all_playable_maps_isolated(
    dir: &Path,
) -> Result<(Vec<LoadedMap>, Vec<TmxError>), TmxError> {
    let (mut maps, mut errors) = load_all_maps_isolated(dir)?;
    for (subdir, fallback_cat) in [
        ("survival", MapCategory::Survival),
        ("challenge", MapCategory::Challenge),
        ("campaign", MapCategory::Campaign),
    ] {
        let sub_path = dir.join(subdir);
        if !sub_path.is_dir() {
            continue;
        }
        let (mut sub_maps, sub_errors) = load_all_maps_isolated(&sub_path)?;
        for lm in &mut sub_maps {
            if lm.metadata.category == MapCategory::Skirmish {
                lm.metadata.category = fallback_cat;
            }
        }
        maps.extend(sub_maps);
        errors.extend(sub_errors);
    }
    Ok((maps, errors))
}

/// Loads every `.tmx` file in `dir` in deterministic lexicographical path order.
///
/// # Errors
/// Returns [`TmxError`] if `dir` cannot be read or any `.tmx` map fails parsing.
pub fn load_all_maps(dir: &Path) -> Result<Vec<LoadedMap>, TmxError> {
    let (maps, errors) = load_all_maps_isolated(dir)?;
    if let Some(first_err) = errors.into_iter().next() {
        return Err(first_err);
    }
    Ok(maps)
}

/// Discovers and parses every `.tmx` map in `dir` (case-insensitively, `P17`), isolating
/// malformed files so one bad map never hides the working installed collection (`P16`).
///
/// # Errors
/// Returns [`TmxError::Io`] only if `dir` itself cannot be listed.
pub fn load_all_maps_isolated(dir: &Path) -> Result<(Vec<LoadedMap>, Vec<TmxError>), TmxError> {
    let entries = fs::read_dir(dir).map_err(|e| TmxError::Io {
        path: dir.to_path_buf(),
        message: e.to_string(),
    })?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| TmxError::Io {
            path: dir.to_path_buf(),
            message: e.to_string(),
        })?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("tmx"))
        {
            paths.push(path);
        }
    }
    paths.sort();

    let mut maps = Vec::with_capacity(paths.len());
    let mut errors = Vec::new();
    for path in paths {
        match load_tmx_map(&path) {
            Ok(loaded) => maps.push(loaded),
            Err(err) => errors.push(err),
        }
    }
    Ok((maps, errors))
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ParseScope {
    Root,
    MapProperties,
    TerrainLayer,
    TerrainDataCsv,
    ElevationLayer,
    ElevationDataCsv,
    RoadsLayer,
    RoadsDataCsv,
    TerrainCostLayer,
    TerrainCostDataCsv,
    VisualMaterialLayer,
    VisualMaterialDataCsv,
    OtherLayer,
    SpawnsGroup,
    ResourcesGroup,
    LandmarksGroup,
    StartingUnitsGroup,
    TreesGroup,
    UnitsGroup,
    RevealTilesGroup,
    TriggersGroup,
    OtherObjectGroup,
}

impl ParseScope {
    fn accepts_objects(self) -> bool {
        matches!(
            self,
            Self::SpawnsGroup
                | Self::ResourcesGroup
                | Self::LandmarksGroup
                | Self::StartingUnitsGroup
                | Self::TreesGroup
                | Self::UnitsGroup
                | Self::RevealTilesGroup
                | Self::TriggersGroup
        )
    }
}

#[derive(Default)]
struct MapObjects {
    spawn_points: Vec<SpawnPoint>,
    resource_pools: Vec<ResourcePoolMeta>,
    landmark_props: Vec<MapProp>,
    authored_starting_units: Vec<AuthoredStartingUnit>,
    authored_unit_meta: Vec<AuthoredUnitMeta>,
    has_authored_unit_meta: bool,
    trees: Vec<MapTreePlacement>,
    tree_source_order: Vec<u32>,
    has_tree_source_order: bool,
    reveal_tiles: Vec<TilePos>,
    reveal_tile_radii: Vec<u8>,
    raw_triggers: Vec<RawTmxObject>,
}

#[derive(Clone, Debug)]
struct PendingObject {
    group: ParseScope,
    name: String,
    obj_type: String,
    gid: Option<u32>,
    x_px: f64,
    y_px: f64,
    width_px: f64,
    height_px: f64,
    rotation_deg: Option<f64>,
    properties: BTreeMap<String, String>,
}

/// Parses an in-memory Tiled XML `.tmx` string into a [`LoadedMap`].
///
/// Supports both Rusty Warfare's native CSV schema (`terrain`, `elevation`, `roads`,
/// `terrain_cost`, `visual_material`) and original base64+gzip/zlib maps (`Ground`, `Items`,
/// `Units`, `UnitObjects`, `Triggers`).
///
/// # Errors
/// Returns [`TmxError`] if XML syntax, required layers, tile GIDs, or properties are invalid.
pub fn parse_tmx_str(xml: &str, source_name: &str) -> Result<LoadedMap, TmxError> {
    parse_tmx_str_with_dir(xml, source_name, None)
}

/// Parses an in-memory Tiled XML `.tmx` string with an optional base directory for resolving
/// external `.tsx` tilesets.
/// Fast pre-scan to detect classic Ground-layer TMX files before running the native CSV parser,
/// avoiding double XML parsing of every classic map (`P2SC-052`).
fn looks_like_classic_tmx(xml: &str) -> bool {
    let mut has_ground = false;
    let mut has_terrain = false;
    for chunk in xml.split("<layer").skip(1) {
        let header = chunk.split('>').next().unwrap_or("");
        if let Some(name_pos) = header.find("name=") {
            let after = &header[name_pos + 5..];
            let quote = after.as_bytes().first().copied();
            if let Some(q @ (b'"' | b'\'')) = quote {
                let inner = &after[1..];
                if let Some(end) = inner.find(q as char) {
                    let lname = inner[..end].trim();
                    if lname.eq_ignore_ascii_case("ground") {
                        has_ground = true;
                    } else if lname.eq_ignore_ascii_case("terrain") {
                        has_terrain = true;
                    }
                }
            }
        }
    }
    has_ground && !has_terrain
}

/// Parses a TMX map XML string with an optional base directory for resolving external `.tsx` tilesets.
///
/// # Errors
/// Returns [`TmxError`] if XML syntax, required layers, tile GIDs, external tilesets, or properties are invalid.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass streaming quick-xml TMX state machine handling map, layers, and objectgroups"
)]
pub fn parse_tmx_str_with_dir(
    xml: &str,
    source_name: &str,
    base_dir: Option<&Path>,
) -> Result<LoadedMap, TmxError> {
    if looks_like_classic_tmx(xml) {
        return crate::tmx_classic::parse_classic_tmx_str(xml, source_name, base_dir);
    }
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false);

    let mut width: u16 = 0;
    let mut height: u16 = 0;
    let mut tile_width_px: u16 = 20;
    let mut tile_height_px: u16 = 20;
    let mut map_seen = false;

    let mut map_properties: BTreeMap<String, String> = BTreeMap::new();
    let mut terrain_csv = String::new();
    let mut terrain_layer_seen = false;
    let mut elevation_csv = String::new();
    let mut elevation_layer_seen = false;
    let mut roads_csv = String::new();
    let mut roads_layer_seen = false;
    let mut terrain_cost_csv = String::new();
    let mut terrain_cost_layer_seen = false;
    let mut visual_material_csv = String::new();
    let mut visual_material_layer_seen = false;
    let mut ground_layer_seen = false;
    let mut ruleset_layer_seen = false;
    let mut seen_layer_ids: BTreeSet<u32> = BTreeSet::new();
    let mut duplicate_id_issues: Vec<String> = Vec::new();
    let mut objects = MapObjects::default();
    let mut landmarks_group_seen = false;

    let mut scope = ParseScope::Root;
    let mut pending_obj: Option<PendingObject> = None;
    let mut in_map_props = false;
    let mut element_depth: usize = 0;
    let mut pending_prop_text: Option<(String, bool, String)> = None;

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                element_depth = element_depth.saturating_add(1);
                let tag = e.name();
                match tag.as_ref() {
                    "map" => {
                        map_seen = true;
                        width = parse_required_u16(&e, "map", "width")?;
                        height = parse_required_u16(&e, "map", "height")?;
                        if width == 0
                            || height == 0
                            || width > MAX_TMX_MAP_DIM
                            || height > MAX_TMX_MAP_DIM
                            || usize::from(width).saturating_mul(usize::from(height))
                                > MAX_TMX_TILES
                        {
                            return Err(TmxError::InvalidMapDimensions { width, height });
                        }
                        tile_width_px = parse_optional_u16(&e, "map", "tilewidth")?.unwrap_or(20);
                        tile_height_px = parse_optional_u16(&e, "map", "tileheight")?.unwrap_or(20);
                        if tile_width_px == 0 || tile_height_px == 0 {
                            return Err(TmxError::InvalidAttribute {
                                element: "map",
                                attribute: "tilewidth",
                                value: format!("{tile_width_px}x{tile_height_px}"),
                            });
                        }
                    }
                    // Strictly scope global map properties to direct `<map><properties>` children
                    // (depth 2) so nested `<tileset><tile><properties>` never overwrite map globals (`P26`).
                    "properties"
                        if element_depth == 2
                            && scope == ParseScope::Root
                            && pending_obj.is_none() =>
                    {
                        in_map_props = true;
                        scope = ParseScope::MapProperties;
                    }
                    "property" => {
                        if let Some(name) = attr_string(&e, "name")? {
                            if let Some(v) = attr_string(&e, "value")? {
                                if let Some(obj) = pending_obj.as_mut() {
                                    obj.properties.insert(name, v);
                                } else if in_map_props && element_depth == 3 {
                                    map_properties.insert(name, v);
                                }
                            } else if pending_obj.is_some() || (in_map_props && element_depth == 3)
                            {
                                pending_prop_text =
                                    Some((name, pending_obj.is_some(), String::new()));
                            }
                        }
                    }
                    "layer" => {
                        let layer_name = attr_string(&e, "name")?.unwrap_or_default();
                        if let Some(raw_id) = attr_string(&e, "id")?
                            && let Ok(parsed_id) = raw_id.trim().parse::<u32>()
                            && !seen_layer_ids.insert(parsed_id)
                        {
                            duplicate_id_issues.push(format!(
                                "duplicate layer/objectgroup id {parsed_id} on layer '{layer_name}'"
                            ));
                        }
                        if layer_name.eq_ignore_ascii_case("terrain") {
                            terrain_layer_seen = true;
                            scope = ParseScope::TerrainLayer;
                        } else if layer_name.eq_ignore_ascii_case("elevation") {
                            elevation_layer_seen = true;
                            scope = ParseScope::ElevationLayer;
                        } else if layer_name.eq_ignore_ascii_case("roads") {
                            roads_layer_seen = true;
                            scope = ParseScope::RoadsLayer;
                        } else if layer_name.eq_ignore_ascii_case("terrain_cost") {
                            terrain_cost_layer_seen = true;
                            scope = ParseScope::TerrainCostLayer;
                        } else if layer_name.eq_ignore_ascii_case("visual_material") {
                            visual_material_layer_seen = true;
                            scope = ParseScope::VisualMaterialLayer;
                        } else {
                            if layer_name.eq_ignore_ascii_case("ground") {
                                ground_layer_seen = true;
                            } else if crate::tmx_classic::is_editor_ruleset_layer(&layer_name) {
                                ruleset_layer_seen = true;
                            }
                            scope = ParseScope::OtherLayer;
                        }
                    }
                    "data"
                        if matches!(
                            scope,
                            ParseScope::TerrainLayer
                                | ParseScope::ElevationLayer
                                | ParseScope::RoadsLayer
                                | ParseScope::TerrainCostLayer
                                | ParseScope::VisualMaterialLayer
                        ) =>
                    {
                        let encoding = attr_string(&e, "encoding")?.unwrap_or_default();
                        if !encoding.eq_ignore_ascii_case("csv") {
                            return Err(TmxError::UnsupportedEncoding { encoding });
                        }
                        scope = match scope {
                            ParseScope::TerrainLayer => ParseScope::TerrainDataCsv,
                            ParseScope::ElevationLayer => ParseScope::ElevationDataCsv,
                            ParseScope::RoadsLayer => ParseScope::RoadsDataCsv,
                            ParseScope::TerrainCostLayer => ParseScope::TerrainCostDataCsv,
                            ParseScope::VisualMaterialLayer => ParseScope::VisualMaterialDataCsv,
                            _ => scope,
                        };
                    }
                    "objectgroup" => {
                        let group_name = attr_string(&e, "name")?.unwrap_or_default();
                        if let Some(raw_id) = attr_string(&e, "id")?
                            && let Ok(parsed_id) = raw_id.trim().parse::<u32>()
                            && !seen_layer_ids.insert(parsed_id)
                        {
                            duplicate_id_issues.push(format!(
                                "duplicate layer/objectgroup id {parsed_id} on objectgroup '{group_name}'"
                            ));
                        }
                        if group_name.eq_ignore_ascii_case("spawns") {
                            scope = ParseScope::SpawnsGroup;
                        } else if group_name.eq_ignore_ascii_case("resources") {
                            scope = ParseScope::ResourcesGroup;
                        } else if group_name.eq_ignore_ascii_case("landmarks") {
                            landmarks_group_seen = true;
                            scope = ParseScope::LandmarksGroup;
                        } else if group_name.eq_ignore_ascii_case("starting_units") {
                            scope = ParseScope::StartingUnitsGroup;
                        } else if group_name.eq_ignore_ascii_case("trees") {
                            scope = ParseScope::TreesGroup;
                        } else if group_name.eq_ignore_ascii_case("units")
                            || group_name.eq_ignore_ascii_case("unitobjects")
                        {
                            scope = ParseScope::UnitsGroup;
                        } else if group_name.eq_ignore_ascii_case("reveal_tiles") {
                            scope = ParseScope::RevealTilesGroup;
                        } else if group_name.eq_ignore_ascii_case("triggers") {
                            scope = ParseScope::TriggersGroup;
                        } else {
                            scope = ParseScope::OtherObjectGroup;
                        }
                    }
                    "object" if scope.accepts_objects() => {
                        pending_obj = Some(start_object(&e, scope)?);
                    }
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => {
                let tag = e.name();
                match tag.as_ref() {
                    "objectgroup" => {
                        let group_name = attr_string(&e, "name")?.unwrap_or_default();
                        if let Some(raw_id) = attr_string(&e, "id")?
                            && let Ok(parsed_id) = raw_id.trim().parse::<u32>()
                            && !seen_layer_ids.insert(parsed_id)
                        {
                            duplicate_id_issues.push(format!(
                                "duplicate layer/objectgroup id {parsed_id} on objectgroup '{group_name}'"
                            ));
                        }
                    }
                    "property" => {
                        if let Some((k, v)) = parse_property_kv(&e)? {
                            if let Some(obj) = pending_obj.as_mut() {
                                obj.properties.insert(k, v);
                            } else if in_map_props && element_depth == 2 {
                                map_properties.insert(k, v);
                            }
                        }
                    }
                    "object" if scope.accepts_objects() => {
                        let obj = start_object(&e, scope)?;
                        finalize_object(obj, tile_width_px, tile_height_px, &mut objects)?;
                    }
                    _ => {}
                }
            }
            Ok(Event::Text(t)) => {
                if let Some((_, _, ref mut buf)) = pending_prop_text {
                    let text = t.xml_content(XmlVersion::Implicit1_0);
                    buf.push_str(&text);
                } else if matches!(
                    scope,
                    ParseScope::TerrainDataCsv
                        | ParseScope::ElevationDataCsv
                        | ParseScope::RoadsDataCsv
                        | ParseScope::TerrainCostDataCsv
                        | ParseScope::VisualMaterialDataCsv
                ) {
                    let text = t.xml_content(XmlVersion::Implicit1_0);
                    match scope {
                        ParseScope::TerrainDataCsv => terrain_csv.push_str(&text),
                        ParseScope::ElevationDataCsv => elevation_csv.push_str(&text),
                        ParseScope::RoadsDataCsv => roads_csv.push_str(&text),
                        ParseScope::TerrainCostDataCsv => terrain_cost_csv.push_str(&text),
                        ParseScope::VisualMaterialDataCsv => visual_material_csv.push_str(&text),
                        _ => {}
                    }
                }
            }
            Ok(Event::CData(c)) => {
                if let Some((_, _, ref mut buf)) = pending_prop_text {
                    buf.push_str(c.as_ref());
                }
            }
            Ok(Event::End(e)) => {
                let closing_depth = element_depth;
                element_depth = element_depth.saturating_sub(1);
                match e.name().as_ref() {
                    "property" => {
                        if let Some((name, for_obj, val)) = pending_prop_text.take() {
                            if for_obj {
                                if let Some(obj) = pending_obj.as_mut() {
                                    obj.properties.insert(name, val);
                                }
                            } else if in_map_props && closing_depth == 3 {
                                map_properties.insert(name, val);
                            }
                        }
                    }
                    "properties" if scope == ParseScope::MapProperties && closing_depth == 2 => {
                        in_map_props = false;
                        scope = ParseScope::Root;
                    }
                    "data" if scope == ParseScope::TerrainDataCsv => {
                        scope = ParseScope::TerrainLayer;
                    }
                    "data" if scope == ParseScope::ElevationDataCsv => {
                        scope = ParseScope::ElevationLayer;
                    }
                    "data" if scope == ParseScope::RoadsDataCsv => {
                        scope = ParseScope::RoadsLayer;
                    }
                    "data" if scope == ParseScope::TerrainCostDataCsv => {
                        scope = ParseScope::TerrainCostLayer;
                    }
                    "data" if scope == ParseScope::VisualMaterialDataCsv => {
                        scope = ParseScope::VisualMaterialLayer;
                    }
                    "layer" | "objectgroup" => {
                        scope = ParseScope::Root;
                    }
                    "object" => {
                        if let Some(obj) = pending_obj.take() {
                            finalize_object(obj, tile_width_px, tile_height_px, &mut objects)?;
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(TmxError::Xml {
                    source_name: source_name.to_owned(),
                    message: err.to_string(),
                });
            }
            _ => {}
        }
    }

    if !map_seen {
        return Err(TmxError::Xml {
            source_name: source_name.to_owned(),
            message: String::from("missing <map> root element"),
        });
    }
    if !terrain_layer_seen {
        if ground_layer_seen {
            return crate::tmx_classic::parse_classic_tmx_str(xml, source_name, base_dir);
        }
        if ruleset_layer_seen {
            return Err(TmxError::EditorRuleset {
                source_name: source_name.to_owned(),
            });
        }
        return Err(TmxError::MissingLayer { name: "terrain" });
    }

    let tiles = parse_terrain_csv(&terrain_csv, width, height)?;

    let biome = match map_properties.get("biome") {
        Some(raw) => parse_biome_kind(raw)?,
        None => BiomeKind::NeonRidge,
    };
    let map_id = map_properties
        .get("id")
        .cloned()
        .unwrap_or_else(|| source_name.to_owned());
    let map_name = map_properties
        .get("name")
        .cloned()
        .unwrap_or_else(|| map_id.clone());
    let symmetry_check = map_properties
        .get("symmetry_check")
        .cloned()
        .unwrap_or_else(|| String::from("radial_center"));
    let team_layout = map_properties
        .get("team_layout")
        .cloned()
        .unwrap_or_else(|| String::from("1v1"));

    let MapObjects {
        mut spawn_points,
        mut resource_pools,
        mut landmark_props,
        mut authored_starting_units,
        mut authored_unit_meta,
        has_authored_unit_meta,
        mut trees,
        mut tree_source_order,
        has_tree_source_order,
        reveal_tiles,
        reveal_tile_radii,
        raw_triggers,
    } = objects;
    let trigger_refs: Vec<&RawTmxObject> = raw_triggers.iter().collect();
    let mut scenario = parse_trigger_group_objects(&trigger_refs);
    if !reveal_tiles.is_empty() {
        let sc = scenario.get_or_insert_with(MapScenario::default);
        sc.reveal_tiles = reveal_tiles;
        sc.reveal_tile_radii = reveal_tile_radii;
    }
    let category = map_properties
        .get("category")
        .and_then(|s| MapCategory::parse_name(s))
        .or_else(|| {
            scenario
                .as_ref()
                .and_then(|sc| sc.map_type.as_deref())
                .and_then(MapCategory::parse_name)
        })
        .unwrap_or(MapCategory::Skirmish);
    spawn_points.sort_by_key(|s| (s.slot, s.tile));

    let max_players = match map_properties.get("max_players") {
        Some(raw) => raw
            .trim()
            .parse::<u8>()
            .map_err(|_| TmxError::InvalidProperty {
                name: String::from("max_players"),
                value: raw.clone(),
            })?,
        None => u8::try_from(spawn_points.len()).unwrap_or(u8::MAX),
    };

    let naval_capable = match map_properties.get("naval_capable") {
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => true,
            "false" | "0" | "no" => false,
            _ => {
                return Err(TmxError::InvalidProperty {
                    name: String::from("naval_capable"),
                    value: raw.clone(),
                });
            }
        },
        None => tiles
            .iter()
            .any(|&t| matches!(t, TerrainKind::DeepWater | TerrainKind::ShallowWater)),
    };

    let mut map = MapData::new(width, height, TerrainKind::IndustrialFloor)
        .with_name(map_name.clone())
        .with_biome(biome);
    map.tiles = tiles;
    map.validation_issues.extend(duplicate_id_issues);
    // Lossless map start/bounds/duplicate validation (`P28`): preserve raw issues before clipping.
    let mut seen_spawn_slots = std::collections::BTreeSet::new();
    let mut seen_spawn_tiles = std::collections::BTreeSet::new();
    for sp in &spawn_points {
        if !map.in_bounds(sp.tile) {
            map.validation_issues.push(format!(
                "spawn point slot {} at ({}, {}) is out of bounds ({}x{})",
                sp.slot, sp.tile.x, sp.tile.y, width, height
            ));
        }
        if !seen_spawn_slots.insert(sp.slot) {
            map.validation_issues.push(format!(
                "duplicate spawn point slot {} at ({}, {})",
                sp.slot, sp.tile.x, sp.tile.y
            ));
        }
        if !seen_spawn_tiles.insert(sp.tile) {
            map.validation_issues.push(format!(
                "overlapping spawn point center at ({}, {})",
                sp.tile.x, sp.tile.y
            ));
        }
    }
    map.spawns = spawn_points.iter().map(|s| s.tile).collect();
    for pool in &resource_pools {
        if !map.in_bounds(pool.tile) {
            map.validation_issues.push(format!(
                "resource object '{}' at ({}, {}) is out of bounds ({}x{})",
                pool.tier, pool.tile.x, pool.tile.y, width, height
            ));
        } else if map.tile_at(pool.tile) != Some(TerrainKind::ResourceNode) {
            map.validation_issues.push(format!(
                "resource object '{}' at ({}, {}) does not sit on a ResourceNode terrain tile",
                pool.tier, pool.tile.x, pool.tile.y
            ));
        }
    }
    if has_tree_source_order && tree_source_order.len() == trees.len() {
        let mut kept_trees = Vec::with_capacity(trees.len());
        let mut kept_orders = Vec::with_capacity(trees.len());
        for (tree, ord) in trees.into_iter().zip(tree_source_order) {
            if map.in_bounds(map.world_to_tile(tree.pos)) {
                kept_trees.push(tree);
                kept_orders.push(ord);
            }
        }
        trees = kept_trees;
        tree_source_order = kept_orders;
        map.tree_source_order = tree_source_order;
    } else {
        trees.retain(|tree| map.in_bounds(map.world_to_tile(tree.pos)));
    }
    map.trees = trees;
    map.scenario = scenario;
    let is_scenario_map = map
        .scenario
        .as_ref()
        .is_some_and(MapScenario::is_non_skirmish_scenario);
    if let Some(raw_extra) = map_properties
        .get("extra_starting_units")
        .or_else(|| map_properties.get("starting_units"))
    {
        map.extra_starting_units = parse_extra_starting_units_prop(raw_extra);
    }
    if !authored_starting_units.is_empty() {
        let mut seen_cc_tiles = std::collections::BTreeSet::new();
        for (idx, u) in authored_starting_units.iter().enumerate() {
            let is_neutral = authored_unit_meta.get(idx).is_some_and(|m| m.neutral);
            if !map.in_bounds(u.tile) {
                map.validation_issues.push(format!(
                    "starting unit '{}' for slot {} at ({}, {}) is out of bounds ({}x{})",
                    u.unit_type, u.slot, u.tile.x, u.tile.y, width, height
                ));
            }
            if !is_scenario_map && !is_neutral && max_players > 0 && u.slot >= max_players {
                map.validation_issues.push(format!(
                    "starting unit '{}' references slot {} outside max_players {}",
                    u.unit_type, u.slot, max_players
                ));
            }
            if u.is_command_center_marker && !seen_cc_tiles.insert(u.tile) {
                map.validation_issues.push(format!(
                    "duplicate authored command center at ({}, {})",
                    u.tile.x, u.tile.y
                ));
            }
        }
        if has_authored_unit_meta && authored_unit_meta.len() == authored_starting_units.len() {
            let mut kept_units = Vec::with_capacity(authored_starting_units.len());
            let mut kept_meta = Vec::with_capacity(authored_unit_meta.len());
            for (u, m) in authored_starting_units.into_iter().zip(authored_unit_meta) {
                if map.in_bounds(u.tile) {
                    kept_units.push(u);
                    kept_meta.push(m);
                }
            }
            authored_starting_units = kept_units;
            authored_unit_meta = kept_meta;
            map.authored_unit_meta = authored_unit_meta;
        } else {
            authored_starting_units.retain(|u| map.in_bounds(u.tile));
        }
        map.authored_starting_units = authored_starting_units;
    }

    // Ensure every resource pool object is also represented as a ResourceNode tile.
    // Only on an exact `.5` tile boundary tie may an object prefer an already-authored
    // equally-nearest ResourceNode tile rather than stamping a duplicate adjacent node (`P37`).
    let mut new_resource_tiles: Vec<TilePos> = Vec::new();
    for pool in &mut resource_pools {
        if map.tile_at(pool.tile) == Some(TerrainKind::ResourceNode) {
            continue;
        }
        let fx = floor_f64_to_i32(pool.x_tiles).unwrap_or(pool.tile.x);
        let fy = floor_f64_to_i32(pool.y_tiles).unwrap_or(pool.tile.y);
        let x_tie = ((pool.x_tiles - f64::from(fx)) - 0.5).abs() <= 1e-6;
        let y_tie = ((pool.y_tiles - f64::from(fy)) - 0.5).abs() <= 1e-6;
        let mut matched_existing: Option<TilePos> = None;
        let mut tie_count = 0_u32;
        if x_tie || y_tie {
            let xs: &[i32] = if x_tie { &[fx, fx + 1] } else { &[pool.tile.x] };
            let ys: &[i32] = if y_tie { &[fy, fy + 1] } else { &[pool.tile.y] };
            for &cy in ys {
                for &cx in xs {
                    let cand = TilePos::new(cx, cy);
                    if map.tile_at(cand) == Some(TerrainKind::ResourceNode) {
                        matched_existing = Some(cand);
                        tie_count += 1;
                    }
                }
            }
        }
        if tie_count == 1
            && let Some(existing) = matched_existing
        {
            pool.tile = existing;
        } else if map.in_bounds(pool.tile) {
            new_resource_tiles.push(pool.tile);
        }
    }
    for tile in new_resource_tiles {
        map.set_tile(tile, TerrainKind::ResourceNode);
    }
    map.rebuild_resource_nodes();

    if elevation_layer_seen {
        map.elevation = parse_u8_csv(
            &elevation_csv,
            width,
            height,
            "elevation",
            MAX_ELEVATION_TIER,
        )?;
    } else {
        map.derive_default_elevation();
    }

    if roads_layer_seen {
        map.road_mask = parse_u8_csv(&roads_csv, width, height, "roads", MAX_ROAD_MASK)?;
    } else {
        map.road_mask = vec![0; map.tile_count()];
    }

    if terrain_cost_layer_seen {
        map.extra_move_cost = parse_i8_csv(&terrain_cost_csv, width, height, "terrain_cost")?;
    } else {
        map.extra_move_cost = vec![0; map.tile_count()];
    }

    if visual_material_layer_seen {
        map.visual_material = parse_u8_csv(
            &visual_material_csv,
            width,
            height,
            "visual_material",
            TerrainVisualMaterial::MAX_CODE,
        )?;
    }

    if landmarks_group_seen && !landmark_props.is_empty() {
        landmark_props.retain(|p| map.in_bounds(p.tile));
        landmark_props.sort_by_key(|p| {
            (
                p.tile.y,
                p.tile.x,
                p.kind,
                p.variant,
                p.offset_x_q8,
                p.offset_y_q8,
            )
        });
        map.props = landmark_props;
    } else {
        map.synthesize_default_props();
    }

    let content_hash = map.content_hash();
    let metadata = TmxMapMetadata {
        id: map_id,
        name: map_name,
        category,
        biome,
        max_players,
        symmetry_check,
        team_layout,
        naval_capable,
        tile_width_px,
        tile_height_px,
        spawn_points,
        resource_pools,
        properties: map_properties,
    };

    Ok(LoadedMap {
        path: PathBuf::from(source_name),
        map,
        metadata,
        content_hash,
    })
}

/// Validates a [`MapData`] against bounds, spawn count, symmetry (`<= 0.5` tiles),
/// extractor fairness per spawn, and multi-domain [`PathingEngine`] reachability.
///
/// # Errors
/// Returns [`TmxError::UnknownSymmetryMode`] if `symmetry` is not `"radial_center"` or
/// `"mirror_x_pairs"`.
pub fn validate_map_integrity(
    map: &MapData,
    symmetry: &str,
) -> Result<MapValidationReport, TmxError> {
    let spawn_coords: Vec<(f64, f64)> = map
        .spawns
        .iter()
        .map(|s| (f64::from(s.x), f64::from(s.y)))
        .collect();
    let resource_coords: Vec<(f64, f64)> = map
        .resource_nodes
        .iter()
        .map(|r| (f64::from(r.x), f64::from(r.y)))
        .collect();
    run_map_validation(map, symmetry, &spawn_coords, &resource_coords, false)
}

/// Validates a [`LoadedMap`] using its exact sub-tile TMX spawn/resource coordinates,
/// declared `symmetry_check` mode, and multi-domain [`PathingEngine`] connectivity.
///
/// # Errors
/// Returns [`TmxError::UnknownSymmetryMode`] if the map's `symmetry_check` property is invalid.
pub fn validate_loaded_map(loaded: &LoadedMap) -> Result<MapValidationReport, TmxError> {
    let spawn_coords: Vec<(f64, f64)> = loaded
        .metadata
        .spawn_points
        .iter()
        .map(|s| (s.x_tiles, s.y_tiles))
        .collect();
    let resource_coords: Vec<(f64, f64)> = if loaded.metadata.resource_pools.is_empty() {
        loaded
            .map
            .resource_nodes
            .iter()
            .map(|r| (f64::from(r.x), f64::from(r.y)))
            .collect()
    } else {
        loaded
            .metadata
            .resource_pools
            .iter()
            .map(|r| (r.x_tiles, r.y_tiles))
            .collect()
    };

    run_map_validation(
        &loaded.map,
        &loaded.metadata.symmetry_check,
        &spawn_coords,
        &resource_coords,
        true,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "comprehensive map integrity report aggregating bounds, spawn/resource terrain validity, telemetry, and 4-domain pathing checks"
)]
fn run_map_validation(
    map: &MapData,
    symmetry: &str,
    spawn_coords: &[(f64, f64)],
    resource_coords: &[(f64, f64)],
    exact_subtile_coords: bool,
) -> Result<MapValidationReport, TmxError> {
    if symmetry != "radial_center" && symmetry != "mirror_x_pairs" {
        return Err(TmxError::UnknownSymmetryMode {
            mode: symmetry.to_owned(),
        });
    }

    let mut issues = map.validation_issues.clone();
    for au in &map.authored_starting_units {
        if au.is_command_center_marker
            && let Some(terrain) = map.tile_at(au.tile)
            && !is_passable(terrain, MoveDomain::Land)
        {
            issues.push(format!(
                "authored command center '{}' for slot {} rests on illegal terrain {terrain:?} at ({}, {})",
                au.unit_type, au.slot, au.tile.x, au.tile.y
            ));
        }
    }

    if map.width == 0 || map.height == 0 {
        issues.push(format!(
            "map dimensions must be non-zero, found {}x{}",
            map.width, map.height
        ));
    }

    if map.tiles.len() != map.tile_count() {
        issues.push(format!(
            "tile buffer length {} != {}x{}",
            map.tiles.len(),
            map.width,
            map.height
        ));
    }

    let is_scenario = map
        .scenario
        .as_ref()
        .is_some_and(MapScenario::is_non_skirmish_scenario);
    let min_spawns = if is_scenario { 1 } else { 2 };
    if map.spawns.len() < min_spawns {
        issues.push(format!(
            "map requires at least {min_spawns} spawn(s), found {}",
            map.spawns.len()
        ));
    }

    let mut all_spawns_passable = !map.spawns.is_empty();
    for (idx, &spawn) in map.spawns.iter().enumerate() {
        if !map.in_bounds(spawn) {
            all_spawns_passable = false;
            issues.push(format!(
                "spawn {idx} at ({}, {}) is out of bounds",
                spawn.x, spawn.y
            ));
            continue;
        }
        let terrain = map
            .tile_at(spawn)
            .unwrap_or(TerrainKind::MegastructureCliff);
        let spawn_domain = if is_scenario {
            MoveDomain::Hover
        } else {
            MoveDomain::Land
        };
        if !is_passable(terrain, spawn_domain) {
            all_spawns_passable = false;
            issues.push(format!(
                "spawn {idx} at ({}, {}) rests on impassable terrain {terrain:?}",
                spawn.x, spawn.y
            ));
        }
    }

    let mut all_resources_in_bounds = true;
    for (idx, &res) in map.resource_nodes.iter().enumerate() {
        if !map.in_bounds(res) {
            all_resources_in_bounds = false;
            issues.push(format!(
                "resource node {idx} at ({}, {}) is out of bounds",
                res.x, res.y
            ));
            continue;
        }
        let terrain = map.tile_at(res).unwrap_or(TerrainKind::MegastructureCliff);
        if !crate::can_place_structure_terrain(terrain, MoveDomain::Land, true) {
            issues.push(format!(
                "resource node {idx} at ({}, {}) rests on unbuildable terrain {terrain:?}",
                res.x, res.y
            ));
        }
    }

    // Diagnostic symmetry & extractor-distribution telemetry (informational; some skirmish
    // skirmish maps intentionally include organic layouts, asymmetric 2v1 fortresses such as
    // `hercules_bastion`, and distant-pool arenas such as `sandstorm_basin`).
    let max_symmetry_error_tiles = compute_symmetry_error(
        map.width,
        map.height,
        symmetry,
        spawn_coords,
        resource_coords,
        exact_subtile_coords,
    );
    let (min_extractors_per_spawn, max_extractors_per_spawn, max_nearest_extractor_dist_diff_tiles) =
        evaluate_extractor_fairness(map.width, symmetry, spawn_coords, resource_coords);

    // Multi-domain PathingEngine reachability telemetry & playable-map checks.
    let mut pathing = PathingEngine::new(map);
    let land_connected = check_domain_connected(&mut pathing, &map.spawns, MoveDomain::Land);
    let hover_connected = check_domain_connected(&mut pathing, &map.spawns, MoveDomain::Hover);
    let air_connected = check_domain_connected(&mut pathing, &map.spawns, MoveDomain::Air);
    let naval_connected = check_naval_connected(&mut pathing, map);

    // Every skirmish spawn must be able to reach its closest resource pool via Land (catches walled-in/trapped spawns).
    // Non-skirmish campaign/challenge/survival scenarios may start on water/amphibious islands or without land routes.
    if !is_scenario {
        for (idx, &spawn) in map.spawns.iter().enumerate() {
            if let Some(nearest_pool) = find_nearest_tile(spawn, &map.resource_nodes) {
                // A land builder works from the perimeter of the deposit. Routing to
                // its blocked center would incorrectly reject every reachable pool.
                let direct_ok = (-1..=1).any(|dy| {
                    (-1..=1).any(|dx| {
                        let approach = TilePos::new(nearest_pool.x + dx, nearest_pool.y + dy);
                        pathing.is_tile_passable_ext(approach, MoveDomain::Land, false)
                            && (approach == spawn
                                || pathing
                                    .score_candidate_routes(
                                        MoveDomain::Land,
                                        TeamId(0),
                                        spawn,
                                        approach,
                                    )
                                    .iter()
                                    .any(|r| r.policy == RoutePolicy::Direct && r.reachable))
                    })
                });
                if !direct_ok {
                    all_spawns_passable = false;
                    issues.push(format!(
                        "spawn {idx} at ({}, {}) cannot reach its nearest extractor at ({}, {}) via Land",
                        spawn.x, spawn.y, nearest_pool.x, nearest_pool.y
                    ));
                }
            }
        }
    }

    // Opposing spawns must at minimum be Air-connected (allowing Air-only lava
    // divide maps and inland-sea naval maps while rejecting unplayable/disconnected maps).
    // Single-defender survival/scenario maps have only 1 spawn and do not require 2 opposing spawns.
    if map.spawns.len() >= 2 && !air_connected {
        issues.push(String::from("opposing spawns are not Air-connected"));
    }

    let passed = issues.is_empty();
    Ok(MapValidationReport {
        map_name: map.name.clone(),
        width: map.width,
        height: map.height,
        biome: map.biome,
        spawn_count: map.spawns.len(),
        resource_node_count: map.resource_nodes.len(),
        symmetry_mode: symmetry.to_owned(),
        max_symmetry_error_tiles,
        min_extractors_per_spawn,
        max_extractors_per_spawn,
        max_nearest_extractor_dist_diff_tiles,
        land_connected,
        hover_connected,
        naval_connected,
        air_connected,
        all_spawns_passable,
        all_resources_in_bounds,
        passed,
        issues,
    })
}

fn check_domain_connected(
    pathing: &mut PathingEngine,
    spawns: &[TilePos],
    domain: MoveDomain,
) -> bool {
    let Some(&anchor) = spawns.first() else {
        return false;
    };
    for &other in spawns.iter().skip(1) {
        let routes = pathing.score_candidate_routes(domain, TeamId(0), anchor, other);
        let reachable = routes
            .iter()
            .find(|r| r.policy == RoutePolicy::Direct)
            .is_some_and(|r| r.reachable);
        if !reachable {
            return false;
        }
    }
    spawns.len() >= 2
}

fn label_naval_components(map: &MapData, pathing: &PathingEngine) -> (Vec<u32>, Vec<u32>) {
    let width = usize::from(map.width);
    let height = usize::from(map.height);
    let total = width.saturating_mul(height);
    let mut comp_id = vec![0u32; total];
    let mut comp_sizes: Vec<u32> = vec![0];
    let mut stack: Vec<usize> = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let start = y * width + x;
            if comp_id.get(start).copied().unwrap_or(1) != 0 {
                continue;
            }
            let navigable = |x: usize, y: usize| {
                pathing.is_tile_passable_ext(
                    TilePos::new(i32::try_from(x).unwrap_or(0), i32::try_from(y).unwrap_or(0)),
                    MoveDomain::Naval,
                    false,
                )
            };
            if !navigable(x, y) {
                continue;
            }
            let cid = u32::try_from(comp_sizes.len()).unwrap_or(u32::MAX);
            if let Some(slot) = comp_id.get_mut(start) {
                *slot = cid;
            }
            stack.push(start);
            let mut size = 0u32;
            while let Some(idx) = stack.pop() {
                size = size.saturating_add(1);
                let cx = idx % width;
                let cy = idx / width;
                let neighbors = [
                    (cx > 0).then(|| idx - 1),
                    (cx + 1 < width).then(|| idx + 1),
                    (cy > 0).then(|| idx - width),
                    (cy + 1 < height).then(|| idx + width),
                ];
                for nidx in neighbors.into_iter().flatten() {
                    if comp_id.get(nidx).copied().unwrap_or(1) != 0 {
                        continue;
                    }
                    let nx = nidx % width;
                    let ny = nidx / width;
                    if navigable(nx, ny) {
                        if let Some(slot) = comp_id.get_mut(nidx) {
                            *slot = cid;
                        }
                        stack.push(nidx);
                    }
                }
            }
            comp_sizes.push(size);
        }
    }
    (comp_id, comp_sizes)
}

fn check_naval_connected(pathing: &mut PathingEngine, map: &MapData) -> bool {
    if map.spawns.len() < 2 {
        return false;
    }
    let width = usize::from(map.width);
    if width == 0 || map.height == 0 {
        return false;
    }

    // Label 4-connected Naval-passable water bodies so decorative cliff-enclosed
    // puddles closer to a spawn than the shared sea do not falsely break naval checks.
    // Because PathingEngine disallows diagonal corner-cutting, 4-connectivity matches
    // Naval reachability components exactly.
    let (comp_id, comp_sizes) = label_naval_components(map, pathing);

    let mut spawn_seas: Vec<BTreeMap<u32, (i128, TilePos)>> = Vec::with_capacity(map.spawns.len());
    for &spawn in &map.spawns {
        let mut reachable: BTreeMap<u32, (i128, TilePos)> = BTreeMap::new();
        let min_x = spawn.x.saturating_sub(NAVAL_COAST_SEARCH_RADIUS).max(0);
        let max_x = spawn
            .x
            .saturating_add(NAVAL_COAST_SEARCH_RADIUS)
            .min(i32::from(map.width).saturating_sub(1));
        let min_y = spawn.y.saturating_sub(NAVAL_COAST_SEARCH_RADIUS).max(0);
        let max_y = spawn
            .y
            .saturating_add(NAVAL_COAST_SEARCH_RADIUS)
            .min(i32::from(map.height).saturating_sub(1));
        for y in min_y..=max_y {
            let Ok(uy) = usize::try_from(y) else {
                continue;
            };
            for x in min_x..=max_x {
                let Ok(ux) = usize::try_from(x) else {
                    continue;
                };
                let cid = comp_id.get(uy * width + ux).copied().unwrap_or(0);
                if cid == 0 {
                    continue;
                }
                let tile = TilePos::new(x, y);
                let dx = i128::from(x) - i128::from(spawn.x);
                let dy = i128::from(y) - i128::from(spawn.y);
                let dist_sq = dx * dx + dy * dy;
                let replace = match reachable.get(&cid) {
                    None => true,
                    Some(&(best_d, best_t)) => {
                        dist_sq < best_d || (dist_sq == best_d && tile < best_t)
                    }
                };
                if replace {
                    reachable.insert(cid, (dist_sq, tile));
                }
            }
        }
        if reachable.is_empty() {
            return false;
        }
        spawn_seas.push(reachable);
    }

    let Some(first) = spawn_seas.first() else {
        return false;
    };
    let mut best_common: Option<(u32, u32)> = None; // (size, cid)
    for &cid in first.keys() {
        if !spawn_seas.iter().skip(1).all(|m| m.contains_key(&cid)) {
            continue;
        }
        let size = comp_sizes.get(cid as usize).copied().unwrap_or(0);
        let replace = match best_common {
            None => true,
            Some((best_size, best_cid)) => {
                size > best_size || (size == best_size && cid < best_cid)
            }
        };
        if replace {
            best_common = Some((size, cid));
        }
    }

    let Some((_, best_cid)) = best_common else {
        return false;
    };
    let mut coastal_tiles = Vec::with_capacity(spawn_seas.len());
    for seas in &spawn_seas {
        let Some(&(_, tile)) = seas.get(&best_cid) else {
            return false;
        };
        coastal_tiles.push(tile);
    }
    check_domain_connected(pathing, &coastal_tiles, MoveDomain::Naval)
}

fn find_nearest_tile(origin: TilePos, candidates: &[TilePos]) -> Option<TilePos> {
    let mut best: Option<(i128, TilePos)> = None;
    for &c in candidates {
        let dx = i128::from(c.x) - i128::from(origin.x);
        let dy = i128::from(c.y) - i128::from(origin.y);
        let dist_sq = dx * dx + dy * dy;
        let replace = match best {
            None => true,
            Some((best_d, best_t)) => dist_sq < best_d || (dist_sq == best_d && c < best_t),
        };
        if replace {
            best = Some((dist_sq, c));
        }
    }
    best.map(|(_, t)| t)
}

fn compute_symmetry_error(
    width: u16,
    height: u16,
    symmetry: &str,
    spawns: &[(f64, f64)],
    resources: &[(f64, f64)],
    exact_subtile_coords: bool,
) -> f64 {
    if spawns.len() < 2 {
        return f64::INFINITY;
    }
    let cx = f64::from(width) * 0.5;
    let cy = f64::from(height) * 0.5;

    if symmetry == "radial_center" {
        let mut min_d = f64::INFINITY;
        let mut max_d = 0.0_f64;
        let mut sum_d = 0.0_f64;
        for &(x, y) in spawns {
            let d = (x - cx).hypot(y - cy);
            min_d = min_d.min(d);
            max_d = max_d.max(d);
            sum_d += d;
        }
        if exact_subtile_coords {
            max_d - min_d
        } else {
            #[expect(
                clippy::cast_precision_loss,
                reason = "spawn count is <= 10 so exact f64 conversion is lossless"
            )]
            let mean_d = sum_d / (spawns.len() as f64);
            let mut max_dev = 0.0_f64;
            for &(x, y) in spawns {
                let d = (x - cx).hypot(y - cy);
                max_dev = max_dev.max((d - mean_d).abs());
            }
            max_dev
        }
    } else {
        // mirror_x_pairs: every spawn (x, y) must match a mirrored partner at (width - x, y),
        // and every resource pool must either lie on the mirror axis (|x - cx| <= 0.5)
        // or have a mirrored partner at (width - x, y).
        let w = f64::from(width);
        let mut worst = 0.0_f64;
        for &(x, y) in spawns {
            let mx = w - x;
            let best_partner = spawns
                .iter()
                .map(|&(ox, oy)| (ox - mx).hypot(oy - y))
                .fold(f64::INFINITY, f64::min);
            worst = worst.max(best_partner);
        }
        for &(x, y) in resources {
            let axis_dist = (x - cx).abs();
            if axis_dist <= DEFAULT_SYMMETRY_TOLERANCE_TILES {
                worst = worst.max(axis_dist);
            } else {
                let mx = w - x;
                let best_partner = resources
                    .iter()
                    .map(|&(ox, oy)| (ox - mx).hypot(oy - y))
                    .fold(f64::INFINITY, f64::min);
                worst = worst.max(best_partner);
            }
        }
        worst
    }
}

/// Radius (in tiles) defining a spawn's natural/home extractor zone for fairness checks.
const NATURAL_EXTRACTOR_RADIUS_TILES: f64 = 20.0;

fn evaluate_extractor_fairness(
    width: u16,
    symmetry: &str,
    spawns: &[(f64, f64)],
    resources: &[(f64, f64)],
) -> (usize, usize, f64) {
    if spawns.is_empty() || resources.is_empty() {
        return (0, 0, f64::INFINITY);
    }

    // Count natural/home extractors uniquely owned by each spawn (within home zone).
    let mut owned_counts = vec![0_usize; spawns.len()];
    for &(rx, ry) in resources {
        let mut best_dist = f64::INFINITY;
        let mut second_dist = f64::INFINITY;
        let mut best_idx = 0_usize;
        for (idx, &(sx, sy)) in spawns.iter().enumerate() {
            let d = (rx - sx).hypot(ry - sy);
            if d < best_dist {
                second_dist = best_dist;
                best_dist = d;
                best_idx = idx;
            } else if d < second_dist {
                second_dist = d;
            }
        }
        if best_dist <= NATURAL_EXTRACTOR_RADIUS_TILES
            && second_dist - best_dist > 0.75
            && let Some(count) = owned_counts.get_mut(best_idx)
        {
            *count += 1;
        }
    }

    let min_count = owned_counts.iter().copied().min().unwrap_or(0);
    let max_count = owned_counts.iter().copied().max().unwrap_or(0);

    let nearest_dists: Vec<f64> = spawns
        .iter()
        .map(|&(sx, sy)| {
            resources
                .iter()
                .map(|&(rx, ry)| (rx - sx).hypot(ry - sy))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();

    let max_diff = if symmetry == "mirror_x_pairs" {
        let w = f64::from(width);
        let mut worst = 0.0_f64;
        for (i, &(sx, sy)) in spawns.iter().enumerate() {
            let mx = w - sx;
            let partner_idx = spawns
                .iter()
                .enumerate()
                .min_by(|&(_, &(ax, ay)), &(_, &(bx, by))| {
                    let da = (ax - mx).hypot(ay - sy);
                    let db = (bx - mx).hypot(by - sy);
                    da.total_cmp(&db)
                })
                .map_or(i, |(idx, _)| idx);
            let di = nearest_dists.get(i).copied().unwrap_or(0.0);
            let dp = nearest_dists.get(partner_idx).copied().unwrap_or(0.0);
            worst = worst.max((di - dp).abs());
        }
        worst
    } else {
        let min_nearest = nearest_dists.iter().copied().fold(f64::INFINITY, f64::min);
        let max_nearest = nearest_dists.iter().copied().fold(0.0_f64, f64::max);
        max_nearest - min_nearest
    };

    (min_count, max_count, max_diff)
}

fn parse_terrain_csv(csv: &str, width: u16, height: u16) -> Result<Vec<TerrainKind>, TmxError> {
    let expected = usize::from(width).saturating_mul(usize::from(height));
    let mut tiles = Vec::with_capacity(expected);
    for token in csv.split([',', '\n', '\r', ' ', '\t']) {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        let gid = trimmed
            .parse::<u32>()
            .map_err(|_| TmxError::InvalidAttribute {
                element: "data",
                attribute: "csv_gid",
                value: trimmed.to_owned(),
            })?;
        let Some(kind) = gid_to_terrain(gid) else {
            return Err(TmxError::UnknownTileId {
                gid: gid & TILED_GID_MASK,
                tile_index: tiles.len(),
            });
        };
        tiles.push(kind);
    }
    if tiles.len() != expected {
        return Err(TmxError::TileCountMismatch {
            expected,
            found: tiles.len(),
        });
    }
    Ok(tiles)
}

fn parse_u8_csv(
    csv: &str,
    width: u16,
    height: u16,
    layer_name: &'static str,
    max_val: u8,
) -> Result<Vec<u8>, TmxError> {
    let expected = usize::from(width).saturating_mul(usize::from(height));
    let mut values = Vec::with_capacity(expected);
    for token in csv.split([',', '\n', '\r', ' ', '\t']) {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        let raw = trimmed
            .parse::<u32>()
            .map_err(|_| TmxError::InvalidAttribute {
                element: layer_name,
                attribute: "csv_value",
                value: trimmed.to_owned(),
            })?;
        let masked = raw & TILED_GID_MASK;
        if masked > u32::from(max_val) {
            return Err(TmxError::InvalidAttribute {
                element: layer_name,
                attribute: "csv_value",
                value: format!("{masked} (expected 0..={max_val})"),
            });
        }
        values.push(u8::try_from(masked).unwrap_or(max_val));
    }
    if values.len() != expected {
        return Err(TmxError::TileCountMismatch {
            expected,
            found: values.len(),
        });
    }
    Ok(values)
}

fn parse_i8_csv(
    csv: &str,
    width: u16,
    height: u16,
    layer_name: &'static str,
) -> Result<Vec<i8>, TmxError> {
    let expected = usize::from(width) * usize::from(height);
    let mut values = Vec::with_capacity(expected);
    for token in csv.split([',', '\n', '\r', ' ', '\t']) {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = trimmed
            .parse::<i8>()
            .map_err(|_| TmxError::InvalidAttribute {
                element: layer_name,
                attribute: "csv_value",
                value: trimmed.to_owned(),
            })?;
        values.push(val);
    }
    if values.len() != expected {
        return Err(TmxError::TileCountMismatch {
            expected,
            found: values.len(),
        });
    }
    Ok(values)
}

fn start_object(e: &BytesStart<'_>, group: ParseScope) -> Result<PendingObject, TmxError> {
    let name = attr_string(e, "name")?.unwrap_or_default();
    let obj_type = attr_string(e, "type")?
        .or(attr_string(e, "class")?)
        .unwrap_or_default();
    let (x_px, y_px) = if group == ParseScope::TriggersGroup {
        (
            parse_optional_f64(e, "object", "x")?.unwrap_or(0.0),
            parse_optional_f64(e, "object", "y")?.unwrap_or(0.0),
        )
    } else {
        (
            parse_required_f64(e, "object", "x")?,
            parse_required_f64(e, "object", "y")?,
        )
    };
    let gid = attr_string(e, "gid")?.and_then(|s| s.trim().parse::<u32>().ok());
    let width_px = parse_optional_f64(e, "object", "width")?.unwrap_or(0.0);
    let height_px = parse_optional_f64(e, "object", "height")?.unwrap_or(0.0);
    let rotation_deg = parse_optional_f64(e, "object", "rotation")?;
    Ok(PendingObject {
        group,
        name,
        obj_type,
        gid,
        x_px,
        y_px,
        width_px,
        height_px,
        rotation_deg,
        properties: BTreeMap::new(),
    })
}

impl PendingObject {
    fn unit_type(&self) -> &str {
        self.properties
            .get("unit")
            .map(String::as_str)
            .filter(|s| !s.trim().is_empty())
            .or_else(|| (!self.obj_type.trim().is_empty()).then_some(self.obj_type.as_str()))
            .unwrap_or(&self.name)
            .trim()
    }
}

fn parse_tree(
    obj: &PendingObject,
    x_tiles: f64,
    y_tiles: f64,
) -> Result<MapTreePlacement, TmxError> {
    // Trunk centers are already pixel points. Rounding to integer tiles would
    // shift each centered trunk into the next cell on both axes.
    let coordinate =
        |tiles: f64| round_f64_to_i32(tiles * f64::from(Fixed::SCALE)).map(Fixed::from_raw);
    let pos = Vec2Fx::new(coordinate(x_tiles)?, coordinate(y_tiles)?);

    let parse_index = |name: &str, raw: &str, max: u8| {
        raw.trim()
            .parse::<u8>()
            .ok()
            .filter(|&index| index <= max)
            .ok_or_else(|| TmxError::InvalidProperty {
                name: name.to_owned(),
                value: raw.to_owned(),
            })
    };
    let kind = obj
        .properties
        .get("tree_type")
        .or_else(|| obj.properties.get("type"))
        .map_or("1", String::as_str);
    let (family, variant) = kind
        .split_once('.')
        .map_or((kind, None), |(family, variant)| (family, Some(variant)));
    let sub_type = obj
        .properties
        .get("sub_type")
        .map(String::as_str)
        .or(variant)
        .map(|raw| parse_index("sub_type", raw, 4))
        .transpose()?;
    Ok(MapTreePlacement {
        pos,
        tree_type: parse_index("tree_type", family, 2)?,
        sub_type,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "parses TMX object groups into strongly typed descriptors"
)]
fn finalize_object(
    obj: PendingObject,
    tile_width_px: u16,
    tile_height_px: u16,
    objects: &mut MapObjects,
) -> Result<(), TmxError> {
    let (horiz_px, vert_px) = if matches!(
        obj.group,
        ParseScope::StartingUnitsGroup | ParseScope::UnitsGroup | ParseScope::TreesGroup
    ) {
        (
            obj.x_px + obj.width_px * 0.5,
            obj.y_px + obj.height_px * 0.5,
        )
    } else {
        (obj.x_px, obj.y_px)
    };
    let x_tiles = horiz_px / f64::from(tile_width_px);
    let y_tiles = vert_px / f64::from(tile_height_px);
    if obj.group == ParseScope::TreesGroup
        || (matches!(
            obj.group,
            ParseScope::StartingUnitsGroup | ParseScope::UnitsGroup
        ) && obj.unit_type().eq_ignore_ascii_case("tree"))
    {
        objects.trees.push(parse_tree(&obj, x_tiles, y_tiles)?);
        let ord = obj
            .properties
            .get("source_order")
            .and_then(|v| v.trim().parse::<u32>().ok());
        if let Some(o) = ord {
            objects.has_tree_source_order = true;
            objects.tree_source_order.push(o);
        } else {
            objects
                .tree_source_order
                .push(u32::try_from(objects.trees.len().saturating_sub(1)).unwrap_or(u32::MAX));
        }
        return Ok(());
    }
    let tile = TilePos::new(round_f64_to_i32(x_tiles)?, round_f64_to_i32(y_tiles)?);

    match obj.group {
        ParseScope::SpawnsGroup => {
            let default_slot =
                u8::try_from(objects.spawn_points.len().saturating_add(1)).unwrap_or(u8::MAX);
            let slot = match obj.properties.get("slot") {
                Some(raw) => raw
                    .trim()
                    .parse::<u8>()
                    .map_err(|_| TmxError::InvalidProperty {
                        name: String::from("slot"),
                        value: raw.clone(),
                    })?,
                None => default_slot,
            };
            let team = match obj.properties.get("team") {
                Some(raw) => raw
                    .trim()
                    .parse::<u8>()
                    .map_err(|_| TmxError::InvalidProperty {
                        name: String::from("team"),
                        value: raw.clone(),
                    })?,
                None => ((slot.saturating_sub(1)) % 2) + 1,
            };
            objects.spawn_points.push(SpawnPoint {
                slot,
                team,
                tile,
                x_tiles,
                y_tiles,
            });
        }
        ParseScope::ResourcesGroup => {
            let tier = obj.properties.get("tier").cloned().unwrap_or_else(|| {
                if obj.name.is_empty() {
                    String::from("natural")
                } else {
                    obj.name
                }
            });
            objects.resource_pools.push(ResourcePoolMeta {
                tile,
                x_tiles,
                y_tiles,
                tier,
            });
        }
        ParseScope::LandmarksGroup => {
            let raw_kind = obj
                .properties
                .get("kind")
                .map(String::as_str)
                .filter(|s| !s.trim().is_empty())
                .or_else(|| (!obj.obj_type.trim().is_empty()).then_some(obj.obj_type.as_str()))
                .unwrap_or(obj.name.as_str());
            let Some(kind) = MapPropKind::parse_name(raw_kind) else {
                return Err(TmxError::InvalidProperty {
                    name: String::from("kind"),
                    value: raw_kind.to_owned(),
                });
            };
            let floor_x = floor_f64_to_i32(x_tiles)?;
            let floor_y = floor_f64_to_i32(y_tiles)?;
            let prop_tile = TilePos::new(floor_x, floor_y);
            let fallback_sub_x = quantize_subtile_offset(x_tiles - (f64::from(floor_x) + 0.5));
            let fallback_sub_y = quantize_subtile_offset(y_tiles - (f64::from(floor_y) + 0.5));

            let horiz_q8 = match obj.properties.get("offset_x_q8") {
                Some(raw) => raw
                    .trim()
                    .parse::<i8>()
                    .map_err(|_| TmxError::InvalidProperty {
                        name: String::from("offset_x_q8"),
                        value: raw.clone(),
                    })?,
                None => fallback_sub_x,
            };
            let vert_q8 = match obj.properties.get("offset_y_q8") {
                Some(raw) => raw
                    .trim()
                    .parse::<i8>()
                    .map_err(|_| TmxError::InvalidProperty {
                        name: String::from("offset_y_q8"),
                        value: raw.clone(),
                    })?,
                None => fallback_sub_y,
            };
            let scale_pct = match obj.properties.get("scale_pct") {
                Some(raw) => raw
                    .trim()
                    .parse::<u8>()
                    .map_err(|_| TmxError::InvalidProperty {
                        name: String::from("scale_pct"),
                        value: raw.clone(),
                    })?
                    .clamp(40, 250),
                None => 100,
            };
            let variant = match obj.properties.get("variant") {
                Some(raw) => raw
                    .trim()
                    .parse::<u8>()
                    .map_err(|_| TmxError::InvalidProperty {
                        name: String::from("variant"),
                        value: raw.clone(),
                    })?,
                None => 0,
            };
            objects.landmark_props.push(MapProp {
                tile: prop_tile,
                offset_x_q8: horiz_q8,
                offset_y_q8: vert_q8,
                kind,
                scale_pct,
                variant,
            });
        }
        ParseScope::StartingUnitsGroup | ParseScope::UnitsGroup => {
            let team_raw = obj
                .properties
                .get("team")
                .or_else(|| obj.properties.get("slot"))
                .map(|raw| {
                    let s = raw.trim();
                    if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("neutral") {
                        Ok(-1)
                    } else {
                        s.parse::<i32>().map_err(|_| TmxError::InvalidProperty {
                            name: String::from("slot"),
                            value: raw.clone(),
                        })
                    }
                })
                .transpose()?
                .unwrap_or(0);
            let neutral = team_raw < 0
                || obj
                    .properties
                    .get("neutral")
                    .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1");
            let slot = if neutral {
                0
            } else {
                u8::try_from(team_raw).map_err(|_| TmxError::InvalidProperty {
                    name: String::from("slot"),
                    value: team_raw.to_string(),
                })?
            };
            let raw_unit_type = obj.unit_type();
            if raw_unit_type.is_empty() {
                return Err(TmxError::InvalidProperty {
                    name: String::from("unit"),
                    value: String::new(),
                });
            }
            let unit_type = canonicalize_unit_marker_slug(raw_unit_type);
            let is_builder_marker = obj
                .properties
                .get("is_builder")
                .map_or(unit_type == "builder", |v| {
                    v.eq_ignore_ascii_case("true") || v == "1"
                });
            let is_command_center_marker = obj
                .properties
                .get("is_command_center")
                .map_or(unit_type == "command_center", |v| {
                    v.eq_ignore_ascii_case("true") || v == "1"
                });
            #[expect(
                clippy::cast_possible_truncation,
                reason = "rotation degrees fit cleanly in i16"
            )]
            let rotation_deg = obj
                .properties
                .get("rotation_deg")
                .and_then(|v| v.trim().parse::<i16>().ok())
                .or_else(|| {
                    obj.rotation_deg
                        .map(|r| r.round().clamp(-360.0, 360.0) as i16)
                });
            let exact_pos = if obj.group == ParseScope::UnitsGroup
                || obj.properties.contains_key("exact_pos")
            {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "tile coordinates fit in f32"
                )]
                Some(Vec2Fx::new(
                    crate::map::fixed_from_f32(x_tiles as f32),
                    crate::map::fixed_from_f32(y_tiles as f32),
                ))
            } else {
                None
            };
            let source_order = obj
                .properties
                .get("source_order")
                .and_then(|v| v.trim().parse::<u32>().ok());
            let parse_opt_bool = |key: &str| -> Option<bool> {
                obj.properties.get(key).and_then(|v| {
                    let s = v.trim();
                    if s.eq_ignore_ascii_case("true") || s == "1" {
                        Some(true)
                    } else if s.eq_ignore_ascii_case("false") || s == "0" {
                        Some(false)
                    } else {
                        None
                    }
                })
            };
            let (inferred_submerged, inferred_deployed, inferred_landed) =
                infer_initial_unit_form(raw_unit_type);
            let initial_submerged = parse_opt_bool("initial_submerged").or(inferred_submerged);
            let initial_deployed = parse_opt_bool("initial_deployed").or(inferred_deployed);
            let initial_landed = parse_opt_bool("initial_landed").or(inferred_landed);
            let random_rotate = parse_opt_bool("randomRotate")
                .or_else(|| parse_opt_bool("random_rotate"))
                .unwrap_or(false);
            if neutral
                || rotation_deg.is_some()
                || exact_pos.is_some()
                || source_order.is_some()
                || initial_submerged.is_some()
                || initial_deployed.is_some()
                || initial_landed.is_some()
                || random_rotate
            {
                objects.has_authored_unit_meta = true;
            }
            objects.authored_starting_units.push(AuthoredStartingUnit {
                slot,
                unit_type,
                tile,
                is_builder_marker,
                is_command_center_marker,
            });
            objects.authored_unit_meta.push(AuthoredUnitMeta {
                neutral,
                rotation_deg,
                exact_pos,
                source_order: source_order.unwrap_or_else(|| {
                    u32::try_from(objects.authored_starting_units.len().saturating_sub(1))
                        .unwrap_or(u32::MAX)
                }),
                initial_submerged,
                initial_deployed,
                initial_landed,
                random_rotate,
            });
        }
        ParseScope::RevealTilesGroup => {
            let radius = prop_ci(&obj.properties, "radius")
                .or_else(|| prop_ci(&obj.properties, "showFog"))
                .and_then(|v| v.trim().parse::<u8>().ok())
                .filter(|&r| r > 0)
                .unwrap_or(10);
            objects.reveal_tiles.push(tile);
            objects.reveal_tile_radii.push(radius);
        }
        ParseScope::TriggersGroup => {
            objects.raw_triggers.push(RawTmxObject {
                group_name: String::from("triggers"),
                name: obj.name,
                obj_type: obj.obj_type,
                gid: obj.gid,
                x_px: obj.x_px,
                y_px: obj.y_px,
                width_px: obj.width_px,
                height_px: obj.height_px,
                rotation_deg: obj.rotation_deg,
                properties: obj.properties,
            });
        }
        _ => {}
    }
    Ok(())
}

fn prop_ci<'a>(props: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    props.get(key).map(String::as_str).or_else(|| {
        props
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
    })
}

fn prop_bool(props: &BTreeMap<String, String>, key: &str) -> bool {
    prop_ci(props, key).is_some_and(|v| v.trim().eq_ignore_ascii_case("true") || v.trim() == "1")
}

fn prop_csv_ids(props: &BTreeMap<String, String>, keys: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for key in keys {
        if let Some(raw) = prop_ci(props, key) {
            for part in raw.split(',') {
                let t = part.trim();
                if !t.is_empty() && !out.iter().any(|e: &String| e.eq_ignore_ascii_case(t)) {
                    out.push(t.to_owned());
                }
            }
        }
    }
    out
}

/// Parses all objects inside `<objectgroup name="triggers">` (shared by native CSV and Tiled TMX loaders).
#[expect(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    reason = "converts TMX trigger pixel coordinates and dispatches all scenario object roles cleanly"
)]
pub(crate) fn parse_trigger_group_objects(objs: &[&RawTmxObject]) -> Option<MapScenario> {
    if objs.is_empty() {
        return None;
    }
    let mut scenario: Option<MapScenario> = None;
    let mut seen_trigger_ids: BTreeMap<String, u32> = BTreeMap::new();

    for obj in objs {
        let name_lower = obj.name.trim().to_ascii_lowercase();
        let type_lower = obj.obj_type.trim().to_ascii_lowercase();
        let rect = ScenarioRect {
            x_px: obj.x_px as f32,
            y_px: obj.y_px as f32,
            width_px: obj.width_px as f32,
            height_px: obj.height_px as f32,
        };

        let is_map_info = name_lower == "map_info" || type_lower == "map_info";
        let is_attack_point =
            name_lower == "attack_point" || (name_lower.is_empty() && type_lower == "attack_point");
        let is_team_info = type_lower == "team_info" || name_lower == "team_info";
        let is_camera_start = name_lower == "camera_start" || type_lower == "camera_start";

        if is_map_info {
            let sc = scenario.get_or_insert_with(MapScenario::default);
            if let Some(kind) = prop_ci(&obj.properties, "type") {
                let trimmed = kind.trim();
                if !trimmed.is_empty() {
                    sc.map_type = Some(trimmed.to_owned());
                }
            }
            if let Some(classic) = prop_ci(&obj.properties, "survivalWavesClassic") {
                sc.survival_waves_classic = classic.trim().eq_ignore_ascii_case("true");
            }
            if let Some(script) = prop_ci(&obj.properties, "survivalWaves")
                && !script.trim().is_empty()
            {
                sc.survival_waves = Some(script.to_owned());
            }
            if let Some(win) = prop_ci(&obj.properties, "winCondition") {
                let trimmed = win.trim();
                if !trimmed.is_empty() {
                    sc.win_condition = Some(trimmed.to_owned());
                }
            }
            if let Some(lose) = prop_ci(&obj.properties, "loseCondition") {
                let trimmed = lose.trim();
                if !trimmed.is_empty() {
                    sc.lose_condition = Some(trimmed.to_owned());
                }
            }
            if let Some(intro) = prop_ci(&obj.properties, "introText") {
                let normalized = intro.replace("\\n", "\n");
                if !normalized.trim().is_empty() {
                    sc.intro_text = Some(normalized);
                }
            }
            if let Some(share_fog) = prop_ci(&obj.properties, "shareFogWithAllies") {
                sc.share_fog_with_allies = share_fog.trim().eq_ignore_ascii_case("true");
            }
            if let Some(fog) = prop_ci(&obj.properties, "fog") {
                let trimmed = fog.trim();
                if !trimmed.is_empty() {
                    sc.fog_mode = Some(trimmed.to_owned());
                }
            }
            if let Some(music) = prop_ci(&obj.properties, "startWithMusic") {
                let trimmed = music.trim();
                if !trimmed.is_empty() {
                    sc.start_with_music = Some(trimmed.to_owned());
                }
            }
            continue;
        }

        if is_attack_point {
            let sc = scenario.get_or_insert_with(MapScenario::default);
            sc.attack_points.push([obj.x_px as f32, obj.y_px as f32]);
            continue;
        }

        if is_camera_start {
            let sc = scenario.get_or_insert_with(MapScenario::default);
            sc.camera_start = Some([obj.x_px as f32, obj.y_px as f32]);
            if let Some(zoom) = prop_ci(&obj.properties, "zoomTo")
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|z| z.is_finite() && *z > 0.0)
            {
                sc.camera_start_zoom = Some(zoom);
            }
            continue;
        }

        if is_team_info {
            if let Some(raw_team) = prop_ci(&obj.properties, "team")
                && let Ok(parsed_team) = raw_team.trim().parse::<i32>()
                && let Ok(team) = u8::try_from(parsed_team)
                && team < 255
            {
                let sc = scenario.get_or_insert_with(MapScenario::default);
                let credits =
                    prop_ci(&obj.properties, "credits").and_then(|v| v.trim().parse::<i32>().ok());
                let ally_group = prop_ci(&obj.properties, "allyGroup")
                    .or_else(|| prop_ci(&obj.properties, "ally_group"))
                    .and_then(|v| v.trim().parse::<u8>().ok());
                let ai_mode = prop_ci(&obj.properties, "ai")
                    .or_else(|| prop_ci(&obj.properties, "ai_mode"))
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(ToOwned::to_owned);
                let lock_ai_difficulty = prop_ci(&obj.properties, "lockAiDifficulty")
                    .or_else(|| prop_ci(&obj.properties, "lock_ai_difficulty"))
                    .and_then(|v| v.trim().parse::<i32>().ok());
                let disabled_ai = obj.properties.iter().any(|(k, v)| {
                    (k.eq_ignore_ascii_case("disabledAI") || k.eq_ignore_ascii_case("disabled_ai"))
                        && !v.trim().eq_ignore_ascii_case("false")
                });
                let basic_ai = obj.properties.iter().any(|(k, v)| {
                    (k.eq_ignore_ascii_case("basicAI") || k.eq_ignore_ascii_case("basic_ai"))
                        && !v.trim().eq_ignore_ascii_case("false")
                });
                sc.team_info.push(ScenarioTeamInfo {
                    team,
                    credits,
                    ally_group,
                    ai_mode,
                    lock_ai_difficulty,
                    disabled_ai,
                    basic_ai,
                });
            }
            continue;
        }

        if type_lower == "point" {
            let sc = scenario.get_or_insert_with(MapScenario::default);
            sc.points.push(ScenarioPoint {
                name: obj.name.trim().to_owned(),
                x_px: obj.x_px as f32,
                y_px: obj.y_px as f32,
            });
            continue;
        }

        if type_lower == "rotate" {
            if let Some(dir_val) = prop_ci(&obj.properties, "dir")
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
            {
                let sc = scenario.get_or_insert_with(MapScenario::default);
                sc.setup_actions.push(ScenarioSetupAction::Rotate {
                    rect,
                    dir_deg_bits: dir_val.to_bits(),
                });
            }
            continue;
        }

        if type_lower == "fall" {
            let sc = scenario.get_or_insert_with(MapScenario::default);
            sc.setup_actions.push(ScenarioSetupAction::Fall { rect });
            continue;
        }

        if type_lower == "set_team" {
            if let Some(team) =
                prop_ci(&obj.properties, "team").and_then(|v| v.trim().parse::<i16>().ok())
            {
                let sc = scenario.get_or_insert_with(MapScenario::default);
                sc.setup_actions
                    .push(ScenarioSetupAction::SetTeam { rect, team });
            }
            continue;
        }

        if type_lower == "ai_allow_full_use" {
            let sc = scenario.get_or_insert_with(MapScenario::default);
            let team = prop_ci(&obj.properties, "team").and_then(|v| v.trim().parse::<i16>().ok());
            sc.setup_actions
                .push(ScenarioSetupAction::AiAllowFullUse { rect, team });
            continue;
        }

        if type_lower == "disable_unit_ai" {
            let sc = scenario.get_or_insert_with(MapScenario::default);
            sc.setup_actions
                .push(ScenarioSetupAction::DisableUnitAi { rect });
            continue;
        }

        if type_lower == "camera_pan" {
            continue;
        }

        // Typed runtime trigger dispatch.
        let kind = match type_lower.as_str() {
            "objective" => ScenarioTriggerKind::Objective {
                text: prop_ci(&obj.properties, "text")
                    .unwrap_or(&obj.name)
                    .replace("\\n", "\n"),
            },
            "move" | "attackmove" => ScenarioTriggerKind::Move {
                target: prop_ci(&obj.properties, "target")
                    .unwrap_or_default()
                    .trim()
                    .to_owned(),
                unload: obj.properties.iter().any(|(k, v)| {
                    k.eq_ignore_ascii_case("unload") && !v.trim().eq_ignore_ascii_case("false")
                }),
                only_if_empty: obj.properties.iter().any(|(k, v)| {
                    k.eq_ignore_ascii_case("onlyIfEmpty") && !v.trim().eq_ignore_ascii_case("false")
                }),
                attack_move: type_lower == "attackmove",
            },
            "changecredits" | "credits" => ScenarioTriggerKind::ChangeCredits {
                add: prop_ci(&obj.properties, "add").and_then(|v| v.trim().parse::<i32>().ok()),
                set: prop_ci(&obj.properties, "set").and_then(|v| v.trim().parse::<i32>().ok()),
            },
            "teamtags" => ScenarioTriggerKind::TeamTags {
                add: prop_csv_ids(&obj.properties, &["addTeamTags"]),
                remove: prop_csv_ids(&obj.properties, &["removeTeamTags"]),
            },
            "unitadd" => ScenarioTriggerKind::UnitAdd {
                spawn_units: prop_ci(&obj.properties, "spawnUnits")
                    .map(crate::scenario::parse_spawn_units_spec)
                    .unwrap_or_default(),
            },
            "unitremove" => ScenarioTriggerKind::UnitRemove {
                only_if_empty: obj.properties.iter().any(|(k, v)| {
                    k.eq_ignore_ascii_case("onlyIfEmpty") && !v.trim().eq_ignore_ascii_case("false")
                }),
            },
            "maptext" => {
                let offset_x = prop_ci(&obj.properties, "textOffsetX")
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .unwrap_or(0.0);
                let offset_y = prop_ci(&obj.properties, "textOffsetY")
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .unwrap_or(0.0);
                ScenarioTriggerKind::MapText {
                    text: prop_ci(&obj.properties, "text")
                        .unwrap_or_default()
                        .replace("\\n", "\n"),
                    style: prop_ci(&obj.properties, "style")
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned),
                    text_color: prop_ci(&obj.properties, "textColor")
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned),
                    offset_x_bits: offset_x.to_bits(),
                    offset_y_bits: offset_y.to_bits(),
                }
            }
            "movecamera" => ScenarioTriggerKind::MoveCamera,
            "unitdetect" => {
                let max_units =
                    prop_ci(&obj.properties, "maxUnits").and_then(|v| v.trim().parse::<i32>().ok());
                let default_min = i32::from(max_units.is_none());
                let min_units = prop_ci(&obj.properties, "minUnits")
                    .and_then(|v| v.trim().parse::<i32>().ok())
                    .unwrap_or(default_min);
                let unit_type = prop_ci(&obj.properties, "unitType")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(canonicalize_unit_marker_slug);
                ScenarioTriggerKind::UnitDetect(UnitDetectFilter {
                    min_units,
                    max_units,
                    unit_type,
                    only_buildings: prop_bool(&obj.properties, "onlyBuildings"),
                    only_main_buildings: prop_bool(&obj.properties, "onlyMainBuildings"),
                    only_on_resource_pool: prop_bool(&obj.properties, "onlyOnResourcePool"),
                    only_idle: prop_bool(&obj.properties, "onlyIdle"),
                    only_empty_queue: prop_bool(&obj.properties, "onlyEmptyQueue"),
                    only_builders: prop_bool(&obj.properties, "onlyBuilders"),
                    only_tech_level: prop_ci(&obj.properties, "onlyTechLevel")
                        .and_then(|v| v.trim().parse::<i32>().ok())
                        .unwrap_or(-1),
                    only_attack: prop_bool(&obj.properties, "onlyAttack"),
                    only_attack_air: prop_bool(&obj.properties, "onlyAttackAir"),
                    only_if_empty: prop_bool(&obj.properties, "onlyIfEmpty"),
                    only_with_tag: prop_ci(&obj.properties, "onlyWithTag")
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned),
                    include_incomplete: prop_bool(&obj.properties, "includeIncomplete"),
                })
            }
            "teamtagdetect" => ScenarioTriggerKind::TeamTagDetect {
                team_tag: prop_ci(&obj.properties, "teamTag")
                    .unwrap_or_default()
                    .trim()
                    .to_owned(),
            },
            "teamdefeattech" => ScenarioTriggerKind::TeamDefeatTech,
            "basic" => ScenarioTriggerKind::Basic,
            "win" => ScenarioTriggerKind::Win,
            "lose" => ScenarioTriggerKind::Lose,
            "info" => ScenarioTriggerKind::Info,
            _ => continue,
        };

        let base_id = prop_ci(&obj.properties, "id")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| obj.name.trim());
        let id = if base_id.is_empty() {
            type_lower.clone()
        } else {
            base_id.to_owned()
        };
        let key_ci = id.to_ascii_lowercase();
        let count_entry = seen_trigger_ids.entry(key_ci).or_insert(0);
        let unique_id = if *count_entry == 0 {
            id.clone()
        } else {
            format!("{id}_{}", *count_entry)
        };
        *count_entry = count_entry.saturating_add(1);

        let sc = scenario.get_or_insert_with(MapScenario::default);
        sc.triggers.push(ScenarioTriggerDef {
            id,
            unique_id,
            name: obj.name.clone(),
            kind,
            rect,
            team: prop_ci(&obj.properties, "team").and_then(|v| v.trim().parse::<i16>().ok()),
            delay_ms: prop_ci(&obj.properties, "delay")
                .and_then(crate::scenario::parse_trigger_time_ms),
            warmup_ms: prop_ci(&obj.properties, "warmup")
                .and_then(crate::scenario::parse_trigger_time_ms),
            repeat_delay_ms: prop_ci(&obj.properties, "repeatDelay")
                .and_then(crate::scenario::parse_trigger_time_ms),
            repeat_count: prop_ci(&obj.properties, "repeatCount")
                .and_then(|v| v.trim().parse::<i32>().ok()),
            reset_activation_after_ms: prop_ci(&obj.properties, "resetActivationAfter")
                .and_then(crate::scenario::parse_trigger_time_ms),
            all_to_activate: prop_bool(&obj.properties, "allToActivate"),
            activated_by: prop_csv_ids(&obj.properties, &["activatedBy", "whenActivatedIds"]),
            also_activate: prop_csv_ids(&obj.properties, &["activateIds", "alsoActivate"]),
            deactivated_by: prop_csv_ids(&obj.properties, &["deactivatedBy"]),
            global_message: prop_ci(&obj.properties, "globalMessage")
                .map(|s| s.replace("\\n", "\n"))
                .filter(|s| !s.trim().is_empty()),
            global_message_delay_per_char: prop_ci(&obj.properties, "globalMessage_delayPerChar")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned),
            show_on_map: prop_bool(&obj.properties, "showOnMap"),
        });
    }

    scenario
}

fn floor_f64_to_i32(val: f64) -> Result<i32, TmxError> {
    if !val.is_finite() || val < f64::from(i32::MIN) || val > f64::from(i32::MAX) {
        return Err(TmxError::InvalidAttribute {
            element: "object",
            attribute: "coord",
            value: val.to_string(),
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "val is explicitly checked to be finite and within [i32::MIN, i32::MAX]"
    )]
    Ok(val.floor() as i32)
}

fn quantize_subtile_offset(delta_tiles: f64) -> i8 {
    let clamped = (delta_tiles * 256.0).round().clamp(-128.0, 127.0);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped strictly into [-128.0, 127.0]"
    )]
    {
        clamped as i8
    }
}

fn round_f64_to_i32(val: f64) -> Result<i32, TmxError> {
    if !val.is_finite() || val < f64::from(i32::MIN) || val > f64::from(i32::MAX) {
        return Err(TmxError::InvalidAttribute {
            element: "object",
            attribute: "coord",
            value: val.to_string(),
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "val is explicitly checked to be finite and within [i32::MIN, i32::MAX]"
    )]
    Ok(val.round() as i32)
}

fn attr_string(e: &BytesStart<'_>, target: &'static str) -> Result<Option<String>, TmxError> {
    for attr_res in e.attributes() {
        let attr = attr_res.map_err(|err| TmxError::Xml {
            source_name: String::from("tmx_attr"),
            message: err.to_string(),
        })?;
        if attr.key.as_ref() == target {
            let val = attr
                .normalized_value(XmlVersion::Implicit1_0)
                .map_err(|err| TmxError::Xml {
                    source_name: String::from("tmx_attr"),
                    message: err.to_string(),
                })?;
            return Ok(Some(val.into_owned()));
        }
    }
    Ok(None)
}

fn parse_required_u16(
    e: &BytesStart<'_>,
    element: &'static str,
    attribute: &'static str,
) -> Result<u16, TmxError> {
    let raw =
        attr_string(e, attribute)?.ok_or(TmxError::MissingAttribute { element, attribute })?;
    raw.trim()
        .parse::<u16>()
        .map_err(|_| TmxError::InvalidAttribute {
            element,
            attribute,
            value: raw,
        })
}

fn parse_optional_u16(
    e: &BytesStart<'_>,
    element: &'static str,
    attribute: &'static str,
) -> Result<Option<u16>, TmxError> {
    let Some(raw) = attr_string(e, attribute)? else {
        return Ok(None);
    };
    let val = raw
        .trim()
        .parse::<u16>()
        .map_err(|_| TmxError::InvalidAttribute {
            element,
            attribute,
            value: raw,
        })?;
    Ok(Some(val))
}

fn parse_optional_f64(
    e: &BytesStart<'_>,
    element: &'static str,
    attribute: &'static str,
) -> Result<Option<f64>, TmxError> {
    let Some(raw) = attr_string(e, attribute)? else {
        return Ok(None);
    };
    let val = raw
        .trim()
        .parse::<f64>()
        .map_err(|_| TmxError::InvalidAttribute {
            element,
            attribute,
            value: raw.clone(),
        })?;
    if !val.is_finite() {
        return Err(TmxError::InvalidAttribute {
            element,
            attribute,
            value: raw,
        });
    }
    Ok(Some(val))
}

fn parse_required_f64(
    e: &BytesStart<'_>,
    element: &'static str,
    attribute: &'static str,
) -> Result<f64, TmxError> {
    let raw =
        attr_string(e, attribute)?.ok_or(TmxError::MissingAttribute { element, attribute })?;
    let val = raw
        .trim()
        .parse::<f64>()
        .map_err(|_| TmxError::InvalidAttribute {
            element,
            attribute,
            value: raw.clone(),
        })?;
    if !val.is_finite() {
        return Err(TmxError::InvalidAttribute {
            element,
            attribute,
            value: raw,
        });
    }
    Ok(val)
}

fn parse_property_kv(e: &BytesStart<'_>) -> Result<Option<(String, String)>, TmxError> {
    let Some(name) = attr_string(e, "name")? else {
        return Ok(None);
    };
    let value = attr_string(e, "value")?.unwrap_or_default();
    Ok(Some((name, value)))
}

/// Infers initial `(submerged, deployed, landed)` form flags from a classic TMX unit marker slug.
#[must_use]
pub(crate) fn infer_initial_unit_form(raw: &str) -> (Option<bool>, Option<bool>, Option<bool>) {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("core:")
        .or_else(|| trimmed.strip_prefix("CORE:"))
        .unwrap_or(trimmed);
    let key: String = stripped
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match key.as_str() {
        "nautilussubmarine" => (Some(true), None, None),
        "nautilussubmarinesurface" => (Some(false), None, None),
        "mechbunkerdeployed" => (None, Some(true), None),
        "experimentalgunshiplanded" => (None, Some(true), Some(true)),
        _ => (None, None, None),
    }
}

/// Canonicalizes a TMX/survival unit marker slug (including classic camelCase spellings) into a
/// Rusty Warfare `code_name`.
pub(crate) fn canonicalize_unit_marker_slug(raw: &str) -> String {
    normalize_starting_unit_slug(raw)
}

#[expect(
    clippy::too_many_lines,
    reason = "single authoritative classic-slug alias table shared by TMX, scenario, and survival resolvers"
)]
fn normalize_unqualified_starting_unit_slug(raw: &str) -> String {
    let trimmed = raw.trim();
    let lower: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let compact: String = lower.chars().filter(|&c| c != '_').collect();
    let mapped = match compact.as_str() {
        // Factories & Structures
        "commandcenter" => Some("command_center"),
        "seafactory" => Some("sea_factory_t1"),
        "seafactoryt2" => Some("sea_factory_t2"),
        "landfactory" => Some("land_factory_t1"),
        "landfactoryt2" => Some("land_factory_t2"),
        "airfactory" => Some("air_factory_t1"),
        "airfactoryt2" => Some("air_factory_t2"),
        "mechfactory" => Some("mech_factory_t1"),
        "mechfactoryt2" => Some("mech_factory_t2"),
        "experimentallandfactory" | "experimentalfactory" => Some("experimental_factory"),
        "extractor" | "extractort1" => Some("extractor_t1"),
        "extractort2" => Some("extractor_t2"),
        "extractort3" => Some("extractor_t3"),
        "extractort3overclocked" | "extractoroverclocked" => Some("extractor_overclocked"),
        "extractort3reinforced" | "extractorreinforced" => Some("extractor_reinforced"),
        "fabricator" | "fabricatort1" => Some("fabricator_t1"),
        "fabricatort2" => Some("fabricator_t2"),
        "fabricatort3" => Some("fabricator_t3"),
        "turret" | "cturrett1" => Some("turret_t1"),
        "cturrett2gun" | "turrett2" => Some("turret_t2"),
        "cturrett3gun" | "turrett3" => Some("turret_t3"),
        "turretartillery" | "artilleryturret" | "cturrett1artillery" => Some("artillery_turret_t1"),
        "cturrett2artillery" | "artilleryturrett2" => Some("artillery_turret_t2"),
        "cturrett1lightning" | "lightningturret" => Some("lightning_turret_t1"),
        "cturrett2lightning" | "lightningturrett2" => Some("lightning_turret_t2"),
        "cturrett2flame" | "flameturret" => Some("flame_turret"),
        "antiairturret" | "cantiairturret" => Some("aa_turret_t1"),
        "cantiairturrett2" | "antiairturrett2" => Some("aa_turret_t2"),
        "cantiairturrett3" | "antiairturrett3" => Some("aa_turret_t3"),
        "antiairturretflak" | "flakturret" => Some("flak_turret"),
        "laserdefence" | "laserdefense" | "laserdefencet1" | "laserdefenset1" => {
            Some("laser_defense_t1")
        }
        "laserdefencet2" | "laserdefenset2" => Some("laser_defense_t2"),
        "outpostt1" | "watchtower" | "watchtowert1" => Some("watch_tower_t1"),
        "outpostt2" | "watchtowert2" => Some("watch_tower_t2"),
        "repairbay" => Some("repair_bay"),
        "supplydepot" => Some("supply_depot"),
        "supplydepott2" => Some("supply_depot_t2"),
        "laboratory" => Some("laboratory"),
        "wallv" => Some("wall_v"),
        "nukelaucher" | "nukelauncher" | "nukelauncherc" | "nukesilo" => Some("nuke_launcher"),
        "antinukelaucher" | "antinukelauncher" | "antinukelauncherc" | "antinuke"
        | "antinukedefense" => Some("anti_nuke_defense"),

        // Land, Hover & Builders
        "ctank" => Some("tank"),
        "combatengineer" => Some("combat_engineer"),
        "mechengineer" => Some("mech_engineer"),
        "hovercraft" | "landingcraft" => Some("landing_craft"),
        "heavytank" => Some("heavy_tank"),
        "heavyhovertank" => Some("heavy_hovertank"),
        "plasmatank" => Some("plasma_tank"),
        "cartillery" => Some("artillery"),
        "heavyartillery" => Some("heavy_artillery"),
        "lasertank" | "clasertank" => Some("laser_tank"),
        "mamothtank" | "mammothtank" | "cmammothtank" => Some("mammoth_tank"),
        "megatank" => Some("mega_tank"),
        "tankdestroyer" => Some("tank_destroyer"),
        "missiletank" | "aamissiletank" | "antiairtank" => Some("aa_missile_tank"),
        "robotcrab" | "robotcrabwater" => Some("robot_crab"),

        // Mechs
        "mechgun" | "basicmech" => Some("basic_mech"),
        "mechbunker" | "mechbunkerdeployed" | "mobileturret" => Some("mobile_turret"),
        "mechartillery" | "artillerymech" => Some("artillery_mech"),
        "mechantiair" | "antiairmech" | "mechmissile" => Some("anti_air_mech"),
        "mechheavyantiair" | "heavyantiairmech" | "mechheavymissile" => Some("heavy_anti_air_mech"),
        "mechminigun" | "minigunmech" => Some("minigun_mech"),
        "mechlightning" | "teslamech" => Some("tesla_mech"),
        "mechplasma" | "plasmamech" | "mechlaser" => Some("plasma_mech"),
        "mechflame" | "flamemech" => Some("flame_mech"),
        "flyingmech" | "mechflying" | "mechflyinglanded" | "mechflyingtakeoff" => {
            Some("flying_mech")
        }

        // Air
        "chelicopter" => Some("helicopter"),
        "airship" | "cinterceptor" | "airinterceptor" => Some("interceptor"),
        "lightgunship" => Some("light_gunship"),
        "missileairship" => Some("missile_airship"),
        "amphibiousjet" | "camphibiousjet" => Some("amphibious_jet"),
        "heavyinterceptor" => Some("heavy_interceptor"),
        "aabeamgunship" => Some("aa_beam_gunship"),
        "firebee" => Some("fire_bee"),
        "spydrone" => Some("spy_drone"),

        // Naval
        "buildership" => Some("builder_ship"),
        "missileship" | "scoutship" => Some("missile_ship"),
        "heavybattleship" => Some("heavy_battleship"),
        "heavymissileship" => Some("heavy_missile_ship"),
        "heavyaaship" => Some("heavy_aa_ship"),
        "attacksubmarine" => Some("attack_submarine"),
        "heavysub" | "heavysubmarine" => Some("heavy_sub"),
        "lightsub" | "underwaterprobe" => Some("underwater_probe"),
        "nautilussubmarine" | "nautilussubmarinesurface" | "nautilussubmarineland" => {
            Some("nautilus")
        }
        "experiementalcarrier" | "experimentalcarrier" => Some("carrier"),

        // Experimentals
        "experimentaldropship" | "flyingfortress" => Some("flying_fortress"),
        "experimentalhovertank" | "shieldedhovertank" => Some("shielded_hovertank"),
        "experimentaltank" | "cexperimentaltank" => Some("experimental_tank"),
        "experimentalspider" => Some("experimental_spider"),
        "modularspider" => Some("modular_spider"),
        "experimentalgunship" | "experimentalgunshiplanded" | "supporthovertank" => {
            Some("support_hovertank")
        }

        // Bugs & Pickups
        "bugmelee" => Some("bug_melee"),
        "bugmeleesmall" => Some("bug_melee_small"),
        "bugmeleelarge" => Some("bug_melee_large"),
        "bugmeleet31" => Some("bug_melee_t31"),
        "bugranged" => Some("bug_ranged"),
        "bugrangedt2" => Some("bug_ranged_t2"),
        "bugfly" => Some("bug_fly"),
        "bugbee" => Some("bug_bee"),
        "bugwasp" => Some("bug_wasp"),
        "bugspore" => Some("bug_spore"),
        "bugnest" => Some("bug_nest"),
        "bugturret" => Some("bug_turret"),
        "bugextractor" => Some("bug_extractor"),
        "bugextractort2" => Some("bug_extractor_t2"),
        "buggenerator" => Some("bug_generator"),
        "buggeneratort2" => Some("bug_generator_t2"),
        "buggeneratorn" => Some("bug_generator_n"),
        "buggeneratornt2" => Some("bug_generator_n_t2"),
        "bugpickup" => Some("bug_pickup"),
        "creditscrates" => Some("credits_crates"),
        "crystalmid" => Some("crystal_mid"),
        _ => None,
    };
    if let Some(canonical) = mapped {
        return String::from(canonical);
    }
    if trimmed.contains('_') {
        trimmed.to_ascii_lowercase()
    } else {
        lower
    }
}

fn normalize_starting_unit_slug(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some((ns, local)) = trimmed.split_once(':') {
        let ns_clean = ns.trim().to_ascii_lowercase();
        let local_clean = if ns_clean == "core" {
            normalize_unqualified_starting_unit_slug(local)
        } else {
            local.trim().to_ascii_lowercase()
        };
        return format!("{ns_clean}:{local_clean}");
    }
    normalize_unqualified_starting_unit_slug(trimmed)
}

fn parse_extra_starting_units_prop(raw: &str) -> Vec<(String, u16)> {
    let mut out = Vec::new();
    for part in raw.split([',', ';']) {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        let (slug, count) = if let Some((left, right)) = token.rsplit_once([':', '=']) {
            if let Ok(c) = right.trim().parse::<u16>() {
                (left.trim(), c)
            } else if let Ok(c) = left.trim().parse::<u16>() {
                (right.trim(), c)
            } else {
                (token, 1)
            }
        } else {
            let mut ws = token.split_whitespace();
            match (ws.next(), ws.next()) {
                (Some(a), Some(b)) => {
                    if let Ok(c) = a.trim_end_matches('x').parse::<u16>() {
                        (b, c)
                    } else if let Ok(c) = b.trim_start_matches('x').parse::<u16>() {
                        (a, c)
                    } else {
                        (a, 1)
                    }
                }
                (Some(a), None) => (a, 1),
                _ => continue,
            }
        };
        if count > 0 && !slug.is_empty() {
            out.push((normalize_starting_unit_slug(slug), count));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_navigable_bridges_join_the_seas() {
        for lava in [false, true] {
            let mut map = MapData::new(7, 3, TerrainKind::IndustrialFloor);
            for x in 0..7 {
                map.set_tile(TilePos::new(x, 1), TerrainKind::DeepWater);
            }
            map.set_tile(TilePos::new(3, 1), TerrainKind::Bridge);
            if lava {
                map.set_tile(TilePos::new(3, 0), TerrainKind::MoltenSlag);
            }
            let pathing = PathingEngine::new(&map);
            let (labels, sizes) = label_naval_components(&map, &pathing);
            assert_eq!(labels[7] == labels[13], !lava);
            assert_eq!(labels[10] == 0, lava);
            assert_eq!(sizes[1], if lava { 3 } else { 7 });
        }
    }

    const MINI_TMX: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" renderorder="right-down" width="12" height="8" tilewidth="20" tileheight="20">
  <properties>
    <property name="id" value="mini_arena"/>
    <property name="name" value="Mini Arena"/>
    <property name="biome" value="NeonRidge"/>
    <property name="max_players" value="2"/>
    <property name="symmetry_check" value="mirror_x_pairs"/>
    <property name="naval_capable" value="false"/>
  </properties>
  <layer id="1" name="terrain" width="12" height="8">
    <data encoding="csv">
1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,5,5,1,1,1,1,1,
1,9,1,1,1,1,1,1,1,1,1,9,
1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,
1,9,1,1,1,1,1,1,1,1,1,9,
1,1,1,1,1,5,5,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1
    </data>
  </layer>
  <objectgroup id="2" name="spawns">
    <object id="1" name="spawn_1" x="40" y="80">
      <properties>
        <property name="slot" value="1"/>
        <property name="team" value="1"/>
      </properties>
    </object>
    <object id="2" name="spawn_2" x="200" y="80">
      <properties>
        <property name="slot" value="2"/>
        <property name="team" value="2"/>
      </properties>
    </object>
  </objectgroup>
  <objectgroup id="3" name="resources">
    <object id="3" name="res_1" x="20" y="40">
      <properties><property name="tier" value="natural"/></properties>
    </object>
    <object id="4" name="res_2" x="20" y="100">
      <properties><property name="tier" value="natural"/></properties>
    </object>
    <object id="5" name="res_3" x="220" y="40">
      <properties><property name="tier" value="natural"/></properties>
    </object>
    <object id="6" name="res_4" x="220" y="100">
      <properties><property name="tier" value="natural"/></properties>
    </object>
  </objectgroup>
</map>"#;

    #[test]
    fn parses_and_validates_mini_tmx_map() {
        let loaded = parse_tmx_str(MINI_TMX, "mini_arena").unwrap();
        assert_eq!(loaded.map.width, 12);
        assert_eq!(loaded.map.height, 8);
        assert_eq!(loaded.map.biome, BiomeKind::NeonRidge);
        assert_eq!(loaded.metadata.max_players, 2);
        assert_eq!(loaded.map.spawns.len(), 2);
        assert_eq!(loaded.map.resource_nodes.len(), 4);

        let report = validate_loaded_map(&loaded).unwrap();
        assert!(report.passed, "unexpected issues: {:?}", report.issues);
        assert!(report.land_connected);
        assert!(report.hover_connected);
        assert!(report.air_connected);
        assert_eq!(report.min_extractors_per_spawn, 2);
        assert_eq!(report.max_extractors_per_spawn, 2);
    }

    #[test]
    fn rejects_invalid_gid_and_missing_terrain() {
        let bad = r#"<map width="2" height="2" tilewidth="20" tileheight="20">
            <layer name="terrain" width="2" height="2"><data encoding="csv">1,2,99,1</data></layer>
        </map>"#;
        assert!(matches!(
            parse_tmx_str(bad, "bad"),
            Err(TmxError::UnknownTileId { gid: 99, .. })
        ));

        let no_layer = r#"<map width="2" height="2" tilewidth="20" tileheight="20"></map>"#;
        assert!(matches!(
            parse_tmx_str(no_layer, "no_layer"),
            Err(TmxError::MissingLayer { name: "terrain" })
        ));
    }

    #[test]
    fn parses_optional_elevation_roads_and_landmarks_layers() {
        let hd_tmx = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" renderorder="right-down" width="4" height="3" tilewidth="20" tileheight="20">
  <properties>
    <property name="id" value="hd_test"/>
    <property name="biome" value="NeonRidge"/>
  </properties>
  <layer id="1" name="terrain" width="4" height="3">
    <data encoding="csv">
3,4,2,1,
4,2,1,5,
1,8,1,5
    </data>
  </layer>
  <layer id="2" name="elevation" width="4" height="3">
    <data encoding="csv">
0,1,2,3,
1,2,3,4,
3,3,3,5
    </data>
  </layer>
  <layer id="3" name="roads" width="4" height="3">
    <data encoding="csv">
0,0,0,1,
0,0,1,0,
2,2,2,0
    </data>
  </layer>
  <objectgroup id="4" name="landmarks">
    <object id="10" name="pine_1" type="pine_tree" x="70" y="10">
      <properties>
        <property name="scale_pct" value="115"/>
        <property name="variant" value="2"/>
      </properties>
    </object>
    <object id="11" name="peak_1" x="75" y="50">
      <properties>
        <property name="kind" value="mountain_peak"/>
        <property name="scale_pct" value="130"/>
      </properties>
    </object>
  </objectgroup>
</map>"#;

        let loaded = parse_tmx_str(hd_tmx, "hd_test").unwrap();
        assert_eq!(
            loaded.map.elevation,
            vec![0, 1, 2, 3, 1, 2, 3, 4, 3, 3, 3, 5]
        );
        assert_eq!(
            loaded.map.road_mask,
            vec![0, 0, 0, 1, 0, 0, 1, 0, 2, 2, 2, 0]
        );
        assert_eq!(loaded.map.props.len(), 2);
        assert_eq!(loaded.map.props[0].kind, MapPropKind::PineTree);
        assert_eq!(loaded.map.props[0].tile, TilePos::new(3, 0));
        assert_eq!(loaded.map.props[0].offset_x_q8, 0);
        assert_eq!(loaded.map.props[0].offset_y_q8, 0);
        assert_eq!(loaded.map.props[0].scale_pct, 115);
        assert_eq!(loaded.map.props[0].variant, 2);
        assert_eq!(loaded.map.props[1].kind, MapPropKind::MountainPeak);
        assert_eq!(loaded.map.props[1].tile, TilePos::new(3, 2));
        assert_eq!(loaded.map.props[1].scale_pct, 130);
    }

    #[test]
    fn legacy_tmx_without_hd_layers_synthesizes_elevation_and_deterministic_props() {
        let a = parse_tmx_str(MINI_TMX, "mini_arena").unwrap();
        let b = parse_tmx_str(MINI_TMX, "mini_arena").unwrap();
        assert_eq!(a.map.elevation.len(), a.map.tile_count());
        assert_eq!(a.map.road_mask.len(), a.map.tile_count());
        assert!(a.map.road_mask.iter().all(|&r| r == 0));
        assert_eq!(a.map.elevation_at(TilePos::new(5, 1)), Some(4));
        assert_eq!(a.map.elevation_at(TilePos::new(0, 0)), Some(3));
        assert_eq!(a.map.props, b.map.props);
    }

    #[test]
    fn rejects_broken_spawns_unbuildable_resources_and_trapped_spawns() {
        // 1. Spawn resting on DeepWater or MoltenSlag must fail validation.
        let mut water_spawn = MapData::flat_industrial(16, 16);
        assert!(water_spawn.set_tile(TilePos::new(2, 2), TerrainKind::DeepWater));
        water_spawn.spawns = vec![TilePos::new(2, 2), TilePos::new(13, 13)];
        let rep = validate_map_integrity(&water_spawn, "radial_center").unwrap();
        assert!(!rep.passed, "spawn on DeepWater must fail validation");
        assert!(!rep.all_spawns_passable);

        // 2. Resource node resting on MoltenSlag must fail validation.
        let mut lava_res = MapData::flat_industrial(16, 16);
        lava_res.spawns = vec![TilePos::new(2, 2), TilePos::new(13, 13)];
        assert!(lava_res.set_tile(TilePos::new(4, 2), TerrainKind::MoltenSlag));
        lava_res.resource_nodes = vec![TilePos::new(4, 2)];
        let rep = validate_map_integrity(&lava_res, "radial_center").unwrap();
        assert!(!rep.passed, "resource on MoltenSlag must fail validation");

        // 3. Fewer than 2 spawns must fail validation.
        let mut single_spawn = MapData::flat_industrial(16, 16);
        single_spawn.spawns = vec![TilePos::new(4, 4)];
        let rep = validate_map_integrity(&single_spawn, "radial_center").unwrap();
        assert!(!rep.passed, "single-spawn map must fail validation");

        // 4. Spawn walled in by cliffs unable to reach its nearest resource must fail validation.
        let mut trapped = MapData::flat_industrial(16, 16);
        trapped.spawns = vec![TilePos::new(2, 2), TilePos::new(13, 13)];
        trapped.resource_nodes = vec![TilePos::new(8, 8)];
        for dx in -1..=1 {
            for dy in -1..=1 {
                if dx != 0 || dy != 0 {
                    assert!(trapped.set_tile(
                        TilePos::new(2 + dx, 2 + dy),
                        TerrainKind::MegastructureCliff
                    ));
                }
            }
        }
        let rep = validate_map_integrity(&trapped, "radial_center").unwrap();
        assert!(
            !rep.passed && !rep.all_spawns_passable,
            "walled-in spawn unable to reach nearest resource must fail validation"
        );
    }

    #[test]
    fn normalizes_classic_airship_and_scoutship_unit_aliases() {
        assert_eq!(normalize_starting_unit_slug("airShip"), "interceptor");
        assert_eq!(normalize_starting_unit_slug("airship"), "interceptor");
        assert_eq!(
            normalize_starting_unit_slug("core:airShip"),
            "core:interceptor"
        );
        assert_eq!(normalize_starting_unit_slug("gunShip"), "gunship");
        assert_eq!(normalize_starting_unit_slug("scoutShip"), "missile_ship");
        assert_eq!(normalize_starting_unit_slug("scoutship"), "missile_ship");
        assert_eq!(
            normalize_starting_unit_slug("core:scoutShip"),
            "core:missile_ship"
        );
        assert_eq!(normalize_starting_unit_slug("gunBoat"), "gunboat");
    }
}
