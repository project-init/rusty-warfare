//! Deterministic tile map representation for simulation and pathfinding.
//!
//! Coordinates use pure-integer `Q16.16` [`Fixed`] world space mapped cleanly to
//! discrete [`TilePos`] cells via [`MapData::tile_size`] (default `Fixed::ONE`,
//! i.e. `1.0` world unit per tile, matching [`rw_types::UnitProto`] ranges and radii).

use rw_types::{
    BiomeKind, Fixed, StartingUnitsPreset, TerrainKind, TerrainVisualMaterial, TilePos, Vec2Fx,
    WinCondition,
};
use serde::{Deserialize, Serialize};

/// Playable map category used for catalog discovery, validation, and UI filtering.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum MapCategory {
    /// Standard multiplayer / AI skirmish map (`maps/*.tmx`).
    #[default]
    Skirmish,
    /// Wave-defense survival map (`maps/survival/*.tmx`).
    Survival,
    /// Pre-built asymmetric tactical challenge map (`maps/challenge/*.tmx`).
    Challenge,
    /// Scripted campaign mission (`maps/campaign/*.tmx`).
    Campaign,
}

impl MapCategory {
    /// Returns the canonical lowercase string slug for this category.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Skirmish => "skirmish",
            Self::Survival => "survival",
            Self::Challenge => "challenge",
            Self::Campaign => "campaign",
        }
    }

    /// Parses a case-insensitive map category or `map_info.type` string.
    #[must_use]
    pub fn parse_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "skirmish" => Some(Self::Skirmish),
            "survival" => Some(Self::Survival),
            "challenge" => Some(Self::Challenge),
            "campaign" | "mission" | "normal" => Some(Self::Campaign),
            _ => None,
        }
    }
}

impl std::fmt::Display for MapCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Default world-space width/height of a single map tile (`1.0` world unit).
pub const DEFAULT_TILE_SIZE: Fixed = Fixed::ONE;

/// Maximum valid terrain elevation tier (`0` = deep water .. `5` = mountain ridge/peak).
pub const MAX_ELEVATION_TIER: u8 = 5;

/// Maximum valid road mask value (`0` = none, `1` = dirt path, `2` = paved road / concrete pad).
pub const MAX_ROAD_MASK: u8 = 2;

/// Visual-only deterministic map landmark prop archetype rendered on top of terrain.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MapPropKind {
    /// Tall evergreen conifer tree (grassland, alpine, snow forests).
    PineTree = 0,
    /// Full leafy deciduous canopy tree (temperate meadows & river valleys).
    BroadleafTree = 1,
    /// Coastal tropical palm tree (sandy beaches, islands, desert oases).
    PalmTree = 2,
    /// Charred / dead skeletal tree (volcanic calderas, swamps, crater edges).
    DeadTree = 3,
    /// Rounded mossy or weathered boulder.
    Boulder = 4,
    /// Jagged multi-faceted rocky outcrop along ridges and coasts.
    RockOutcrop = 5,
    /// Dramatic 3D-shaded mountain summit / craggy alpine peak on high cliffs.
    MountainPeak = 6,
    /// Recessed artillery / meteor impact crater decal.
    Crater = 7,
    /// Weathered broken industrial concrete ruin wall.
    RuinWall = 8,
    /// Fortified low-profile concrete bunker relic near chokes.
    ConcreteBunker = 9,
    /// Structural bridge support piling / pier alongside bridge spans.
    BridgePiling = 10,
    /// Clustered wetland cattails / marsh reeds in bogs and riverbanks.
    MarshReeds = 11,
    /// Translucent crystalline glacial ice spire in alpine/snow biomes.
    IceSpire = 12,
    /// Glowing volcanic fumarole / magma vent along caldera ledges.
    LavaVent = 13,
    /// Wind-sculpted snowdrift ridge on frozen plains.
    SnowDrift = 14,
}

impl MapPropKind {
    /// Total number of distinct [`MapPropKind`] variants (`15`).
    pub const COUNT: usize = 15;

    /// Returns the compact discriminant code (`0..=14`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Converts a numeric discriminant (`0..=14`) into a [`MapPropKind`].
    #[must_use]
    pub const fn from_u8(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::PineTree),
            1 => Some(Self::BroadleafTree),
            2 => Some(Self::PalmTree),
            3 => Some(Self::DeadTree),
            4 => Some(Self::Boulder),
            5 => Some(Self::RockOutcrop),
            6 => Some(Self::MountainPeak),
            7 => Some(Self::Crater),
            8 => Some(Self::RuinWall),
            9 => Some(Self::ConcreteBunker),
            10 => Some(Self::BridgePiling),
            11 => Some(Self::MarshReeds),
            12 => Some(Self::IceSpire),
            13 => Some(Self::LavaVent),
            14 => Some(Self::SnowDrift),
            _ => None,
        }
    }

    /// Returns the canonical `snake_case` TMX identifier for this prop kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PineTree => "pine_tree",
            Self::BroadleafTree => "broadleaf_tree",
            Self::PalmTree => "palm_tree",
            Self::DeadTree => "dead_tree",
            Self::Boulder => "boulder",
            Self::RockOutcrop => "rock_outcrop",
            Self::MountainPeak => "mountain_peak",
            Self::Crater => "crater",
            Self::RuinWall => "ruin_wall",
            Self::ConcreteBunker => "concrete_bunker",
            Self::BridgePiling => "bridge_piling",
            Self::MarshReeds => "marsh_reeds",
            Self::IceSpire => "ice_spire",
            Self::LavaVent => "lava_vent",
            Self::SnowDrift => "snow_drift",
        }
    }

    /// Parses a case- and separator-insensitive TMX landmark kind name.
    #[must_use]
    pub fn parse_name(raw: &str) -> Option<Self> {
        let normalized: String = raw
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match normalized.as_str() {
            "pinetree" | "pine" | "conifer" | "spruce" => Some(Self::PineTree),
            "broadleaftree" | "broadleaf" | "oak" | "tree" | "foresttree" => {
                Some(Self::BroadleafTree)
            }
            "palmtree" | "palm" => Some(Self::PalmTree),
            "deadtree" | "charredtree" | "witheredtree" => Some(Self::DeadTree),
            "boulder" | "rock" | "stone" => Some(Self::Boulder),
            "rockoutcrop" | "outcrop" | "crag" => Some(Self::RockOutcrop),
            "mountainpeak" | "mountain" | "peak" | "summit" => Some(Self::MountainPeak),
            "crater" | "shellcrater" => Some(Self::Crater),
            "ruinwall" | "ruin" | "ruins" => Some(Self::RuinWall),
            "concretebunker" | "bunker" => Some(Self::ConcreteBunker),
            "bridgepiling" | "piling" | "pier" => Some(Self::BridgePiling),
            "marshreeds" | "reeds" | "cattails" | "lilypads" => Some(Self::MarshReeds),
            "icespire" | "glacierspire" | "icecrystal" => Some(Self::IceSpire),
            "lavavent" | "fumarole" | "magmavent" => Some(Self::LavaVent),
            "snowdrift" | "drift" => Some(Self::SnowDrift),
            _ => None,
        }
    }
}

/// Deterministic visual-only battlefield landmark prop (does not alter unit pathing).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct MapProp {
    /// Host map tile coordinate.
    pub tile: TilePos,
    /// Sub-tile horizontal offset from tile center in `1/256` tile increments (`-128..=127`).
    pub offset_x_q8: i8,
    /// Sub-tile vertical offset from tile center in `1/256` tile increments (`-128..=127`).
    pub offset_y_q8: i8,
    /// Landmark visual archetype.
    pub kind: MapPropKind,
    /// Scale percentage (`100` = default 1.0x size).
    pub scale_pct: u8,
    /// Deterministic visual variation index (`0..=255`).
    pub variant: u8,
}

/// Initial placement of a destructible tree, independent of decorative [`MapProp`]s.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct MapTreePlacement {
    /// World-space center of the trunk.
    pub pos: Vec2Fx,
    /// Tree family (`0` = palm, `1` = deciduous, `2` = snow).
    pub tree_type: u8,
    /// Authored variant (`0..=4`). `None` leaves the variant to the simulation.
    pub sub_type: Option<u8>,
}

/// Map-authored starting unit placement for a specific player slot (`0..N-1`).
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct AuthoredStartingUnit {
    /// Zero-indexed map player slot (`0..N-1`).
    pub slot: u8,
    /// Canonical unit prototype `code_name` (e.g. `"command_center"`, `"builder"`, `"sea_factory_t1"`).
    pub unit_type: String,
    /// Authored map tile coordinate.
    pub tile: TilePos,
    /// Marks this unit as a primary builder candidate for starting-preset replacement.
    pub is_builder_marker: bool,
    /// Marks this unit as a primary Command Center candidate for starting-preset replacement.
    pub is_command_center_marker: bool,
}

/// Extended per-placement metadata aligned 1:1 with [`MapData::authored_starting_units`]
/// when present (preserving neutral ownership, exact sub-tile centers, rotation, and source order).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct AuthoredUnitMeta {
    /// `true` when the authored unit belongs to neutral team (`-1`) rather than a player slot.
    #[serde(default)]
    pub neutral: bool,
    /// Optional initial facing angle in degrees (`0..360` or signed TMX degrees).
    #[serde(default)]
    pub rotation_deg: Option<i16>,
    /// Optional exact sub-tile world coordinate (for `UnitObjects` rectangles/points).
    #[serde(default)]
    pub exact_pos: Option<Vec2Fx>,
    /// Monotonic authored creation order across layers and row-major scan (`Items` -> `Units` -> `UnitObjects`).
    #[serde(default)]
    pub source_order: u32,
    /// Optional initial submerged form override (`Some(true)` = submerged, `Some(false)` = surfaced).
    #[serde(default)]
    pub initial_submerged: Option<bool>,
    /// Optional initial deployed state override (`Some(true)` = spawned deployed).
    #[serde(default)]
    pub initial_deployed: Option<bool>,
    /// Optional initial landed state override (`Some(true)` = spawned landed on ground).
    #[serde(default)]
    pub initial_landed: Option<bool>,
    /// Whether this authored unit requested a deterministic random initial heading (`randomRotate`).
    #[serde(default)]
    pub random_rotate: bool,
}

/// Per-team scenario metadata parsed from `<objectgroup name="triggers">` `team_info` objects.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ScenarioTeamInfo {
    /// Zero-based team/slot index (`0..=254`).
    pub team: u8,
    /// Optional starting credit override for this team.
    #[serde(default)]
    pub credits: Option<i32>,
    /// Optional alliance group override (`allyGroup`).
    #[serde(default)]
    pub ally_group: Option<u8>,
    /// Optional AI behavior identifier (e.g. `"survival"`).
    #[serde(default)]
    pub ai_mode: Option<String>,
    /// Optional locked AI difficulty tier (`lockAiDifficulty`).
    #[serde(default)]
    pub lock_ai_difficulty: Option<i32>,
    /// When `true`, disables skirmish AI decision-making for this seat (`disabledAI`).
    #[serde(default)]
    pub disabled_ai: bool,
    /// When `true`, requests basic/minimal AI behavior (`basicAI`).
    #[serde(default)]
    pub basic_ai: bool,
}

/// Axis-aligned rectangle in TMX pixel coordinates used by spatial scenario triggers and setup actions.
#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
pub struct ScenarioRect {
    /// Left X coordinate in TMX pixels.
    pub x_px: f32,
    /// Top Y coordinate in TMX pixels.
    pub y_px: f32,
    /// Width in TMX pixels (`0.0` for point objects).
    pub width_px: f32,
    /// Height in TMX pixels (`0.0` for point objects).
    pub height_px: f32,
}

/// Lossily converts a finite `f32` world coordinate to `Q16.16` [`Fixed`].
#[must_use]
pub(crate) fn fixed_from_f32(val: f32) -> Fixed {
    if !val.is_finite() {
        return Fixed::ZERO;
    }
    let scaled = (f64::from(val) * f64::from(Fixed::SCALE))
        .round()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX));
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped strictly into [i32::MIN, i32::MAX]"
    )]
    Fixed::from_raw(scaled as i32)
}

impl ScenarioRect {
    /// Returns the rectangle center in world units given the map's pixel size per tile (typically `20.0`).
    #[must_use]
    pub fn center_world(self, tile_px: f32) -> Vec2Fx {
        let scale = if tile_px > 0.0 { tile_px } else { 20.0 };
        let cx = (self.x_px + self.width_px * 0.5) / scale;
        let cy = (self.y_px + self.height_px * 0.5) / scale;
        Vec2Fx::new(fixed_from_f32(cx), fixed_from_f32(cy))
    }

    /// Returns `true` when `pos` (in world tile units) lies inside this rectangle.
    /// Matches half-open `[min_x, max_x) x [min_y, max_y)` integer-pixel containment;
    /// zero-width or zero-height rectangles never contain any point (`P2SC-051`).
    #[must_use]
    pub fn contains_world(self, pos: Vec2Fx, tile_px: f32) -> bool {
        if self.width_px <= 0.0 || self.height_px <= 0.0 {
            return false;
        }
        let scale = if tile_px > 0.0 { tile_px } else { 20.0 };
        let px = (pos.x.to_f32() * scale).trunc();
        let py = (pos.y.to_f32() * scale).trunc();
        let min_x = self.x_px.min(self.x_px + self.width_px);
        let max_x = self.x_px.max(self.x_px + self.width_px);
        let min_y = self.y_px.min(self.y_px + self.height_px);
        let max_y = self.y_px.max(self.y_px + self.height_px);
        px >= min_x && px < max_x && py >= min_y && py < max_y
    }
}

impl PartialEq for ScenarioRect {
    fn eq(&self, other: &Self) -> bool {
        self.x_px.to_bits() == other.x_px.to_bits()
            && self.y_px.to_bits() == other.y_px.to_bits()
            && self.width_px.to_bits() == other.width_px.to_bits()
            && self.height_px.to_bits() == other.height_px.to_bits()
    }
}

impl Eq for ScenarioRect {}

/// Named waypoint target in `<objectgroup name="triggers">` (`type="point"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScenarioPoint {
    /// Case-insensitive target name referenced by `move` triggers.
    pub name: String,
    /// X coordinate in TMX pixels.
    pub x_px: f32,
    /// Y coordinate in TMX pixels.
    pub y_px: f32,
}

impl PartialEq for ScenarioPoint {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.x_px.to_bits() == other.x_px.to_bits()
            && self.y_px.to_bits() == other.y_px.to_bits()
    }
}

impl Eq for ScenarioPoint {}

/// Tick-0 one-shot spatial setup action parsed from `<objectgroup name="triggers">`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ScenarioSetupAction {
    /// Rotates all non-building units in `rect` to `dir_deg` degrees.
    Rotate {
        /// Spatial filter rectangle.
        rect: ScenarioRect,
        /// Target heading in degrees (stored as raw `f32` bits for exact determinism).
        dir_deg_bits: u32,
    },
    /// Triggers falling/air-drop entry state on units inside `rect`.
    Fall {
        /// Spatial filter rectangle.
        rect: ScenarioRect,
    },
    /// Reassigns all units inside `rect` to `team` (`-1` = neutral, `0..` = seat index).
    SetTeam {
        /// Spatial filter rectangle.
        rect: ScenarioRect,
        /// Target team/seat index (`-1` = neutral).
        team: i16,
    },
    /// Grants AI full tactical control over units inside `rect`.
    AiAllowFullUse {
        /// Spatial filter rectangle.
        rect: ScenarioRect,
        /// Optional team scope filter.
        team: Option<i16>,
    },
    /// Disables unit-level AI for units inside `rect`.
    DisableUnitAi {
        /// Spatial filter rectangle.
        rect: ScenarioRect,
    },
}

/// Single unit spawn specification inside a `unitAdd` trigger's `spawnUnits` list.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors independent spawnUnits boolean modifiers verbatim"
)]
pub struct TriggerSpawnSpec {
    /// Canonical or raw unit code name (e.g. `"amphibious_jet"`, `"flare_10s"`).
    pub unit_type: String,
    /// Number of instances to spawn (`>= 1`).
    pub count: u16,
    /// Whether units spawn airborne/falling (`(falling=true)`).
    #[serde(default)]
    pub falling: bool,
    /// Spawn directly on `NEUTRAL_TEAM` (`neutralTeam=true`).
    #[serde(default)]
    pub neutral_team: bool,
    /// Fixed X offset in TMX pixels (`offsetX`, stored as `f32::to_bits`).
    #[serde(default)]
    pub offset_x_px_bits: u32,
    /// Fixed Y offset in TMX pixels (`offsetY`, stored as `f32::to_bits`).
    #[serde(default)]
    pub offset_y_px_bits: u32,
    /// Initial altitude offset in TMX pixels (`offsetHeight`, stored as `f32::to_bits`).
    #[serde(default)]
    pub offset_height_px_bits: u32,
    /// Random scatter radius in TMX pixels (`offsetRandomXY`, stored as `f32::to_bits`).
    #[serde(default)]
    pub offset_random_xy_px_bits: u32,
    /// Heading offset in degrees (`offsetDir`, stored as `f32::to_bits`).
    #[serde(default)]
    pub offset_dir_deg_bits: Option<u32>,
    /// Optional spawn probability in `0.0..=1.0` (`spawnChance`, stored as `f32::to_bits`).
    #[serde(default)]
    pub spawn_chance_bits: Option<u32>,
    /// Optional tech level override (`techLevel`).
    #[serde(default)]
    pub tech_level: Option<u8>,
    /// Align spawned position to tile grid (`gridAlign=true`).
    #[serde(default)]
    pub grid_align: bool,
    /// Force initial facing to 0 degrees (`alwayStartDirAtZero=true`).
    #[serde(default)]
    pub always_start_dir_at_zero: bool,
}

/// Filter predicate for a `unitDetect` scenario trigger.
#[expect(
    clippy::struct_excessive_bools,
    reason = "unitDetect predicate models independent orthogonal TMX filter flags"
)]
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct UnitDetectFilter {
    /// Minimum matching unit count (defaults to `1`, or `0` when `max_units` is specified).
    pub min_units: i32,
    /// Optional inclusive maximum matching unit count.
    #[serde(default)]
    pub max_units: Option<i32>,
    /// Optional canonical unit type filter (`unitType`).
    #[serde(default)]
    pub unit_type: Option<String>,
    /// Require units to be structures (`onlyBuildings`).
    #[serde(default)]
    pub only_buildings: bool,
    /// Require units to be main buildings (`onlyMainBuildings`).
    #[serde(default)]
    pub only_main_buildings: bool,
    /// Require units to be resource-pool structures such as extractors (`onlyOnResourcePool`).
    #[serde(default)]
    pub only_on_resource_pool: bool,
    /// Require units to be idle (`onlyIdle`).
    #[serde(default)]
    pub only_idle: bool,
    /// Require units to have an empty production queue (`onlyEmptyQueue`).
    #[serde(default)]
    pub only_empty_queue: bool,
    /// Require units to be builders (`onlyBuilders`).
    #[serde(default)]
    pub only_builders: bool,
    /// Optional tech-level filter (`onlyTechLevel`, `-1` = disabled).
    #[serde(default = "default_neg_one")]
    pub only_tech_level: i32,
    /// Require units to have offensive weapons (`onlyAttack`).
    #[serde(default)]
    pub only_attack: bool,
    /// Require units to be able to attack air targets (`onlyAttackAir`).
    #[serde(default)]
    pub only_attack_air: bool,
    /// Require transports to have zero embarked cargo (`onlyIfEmpty`).
    #[serde(default)]
    pub only_if_empty: bool,
    /// Optional tag filter (`onlyWithTag`).
    #[serde(default)]
    pub only_with_tag: Option<String>,
    /// Include under-construction units (`includeIncomplete`).
    #[serde(default)]
    pub include_incomplete: bool,
}

const fn default_neg_one() -> i32 {
    -1
}

/// Typed action/predicate kind for a [`ScenarioTriggerDef`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ScenarioTriggerKind {
    /// Required mission objective (`type="objective"`).
    Objective {
        /// Objective description text.
        text: String,
    },
    /// Issues move (or attack-move) orders to matching units in the trigger rect (`type="move"` / `"attackMove"`).
    Move {
        /// Named [`ScenarioPoint`] target.
        target: String,
        /// Unload transports at destination (`unload`).
        #[serde(default)]
        unload: bool,
        /// Match only empty transports (`onlyIfEmpty`).
        #[serde(default)]
        only_if_empty: bool,
        /// Issue `AttackMove` instead of plain `Move`.
        #[serde(default)]
        attack_move: bool,
    },
    /// Modifies a team's credits (`type="changeCredits"` / `"credits"`).
    ChangeCredits {
        /// Additive credit delta (`add`).
        #[serde(default)]
        add: Option<i32>,
        /// Absolute credit override (`set`).
        #[serde(default)]
        set: Option<i32>,
    },
    /// Adds or removes custom scenario tags on a team (`type="teamTags"`).
    TeamTags {
        /// Tags to add (`addTeamTags`).
        #[serde(default)]
        add: Vec<String>,
        /// Tags to remove (`removeTeamTags`).
        #[serde(default)]
        remove: Vec<String>,
    },
    /// Spawns reinforcement units or flare markers at the trigger center (`type="unitAdd"`).
    UnitAdd {
        /// Parsed spawn entries from `spawnUnits`.
        spawn_units: Vec<TriggerSpawnSpec>,
    },
    /// Removes matching units inside the trigger rectangle (`type="unitRemove"`).
    UnitRemove {
        /// Only remove transports whose cargo hold is empty (`onlyIfEmpty`).
        #[serde(default)]
        only_if_empty: bool,
    },
    /// World-anchored hint/label text active while triggered (`type="mapText"`).
    MapText {
        /// Displayed text content.
        text: String,
        /// Optional presentation style (e.g. `"arrow"`).
        #[serde(default)]
        style: Option<String>,
        /// Optional color string.
        #[serde(default)]
        text_color: Option<String>,
        /// X offset in pixels (`f32` bits).
        #[serde(default)]
        offset_x_bits: u32,
        /// Y offset in pixels (`f32` bits).
        #[serde(default)]
        offset_y_bits: u32,
    },
    /// Pans the camera to the trigger center (`type="moveCamera"`).
    MoveCamera,
    /// Spatial unit-count detector trigger (`type="unitDetect"`).
    UnitDetect(UnitDetectFilter),
    /// Team tag predicate trigger (`type="teamTagDetect"`).
    TeamTagDetect {
        /// Required tag on `team`.
        team_tag: String,
    },
    /// Fires when the specified team has no remaining production/tech structures (`type="teamDefeatTech"`).
    TeamDefeatTech,
    /// Basic timer/relay trigger (`type="basic"`).
    Basic,
    /// Explicit victory trigger (`type="win"`).
    Win,
    /// Explicit defeat trigger (`type="lose"`).
    Lose,
    /// Non-executing instructional/editor annotation (`type="info"`).
    Info,
}

/// Complete typed scenario trigger definition parsed from `<objectgroup name="triggers">`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ScenarioTriggerDef {
    /// Authored trigger ID (from `id` property, falling back to object `name`).
    pub id: String,
    /// Disambiguated unique ID preserving duplicate authored names (`id`, `id_1`, `id_2`, ...).
    pub unique_id: String,
    /// Raw TMX object name.
    pub name: String,
    /// Typed trigger kind and payload.
    pub kind: ScenarioTriggerKind,
    /// Trigger spatial rectangle in TMX pixels.
    pub rect: ScenarioRect,
    /// Optional team/seat scope (`-1` = neutral, `0..` = seat index, `None` = any).
    #[serde(default)]
    pub team: Option<i16>,
    /// Optional initial activation delay in milliseconds (`delay`).
    #[serde(default)]
    pub delay_ms: Option<i32>,
    /// Optional sustained-condition warmup duration in milliseconds (`warmup`).
    #[serde(default)]
    pub warmup_ms: Option<i32>,
    /// Optional repeat interval in milliseconds (`repeatDelay`).
    #[serde(default)]
    pub repeat_delay_ms: Option<i32>,
    /// Optional maximum repeat executions (`repeatCount`).
    #[serde(default)]
    pub repeat_count: Option<i32>,
    /// Optional auto-reset delay in milliseconds (`resetActivationAfter`).
    #[serde(default)]
    pub reset_activation_after_ms: Option<i32>,
    /// Require ALL `activated_by` and predicates simultaneously (`allToActivate`).
    #[serde(default)]
    pub all_to_activate: bool,
    /// Upstream trigger IDs that activate this trigger (`activatedBy` / `whenActivatedIds`).
    #[serde(default)]
    pub activated_by: Vec<String>,
    /// Downstream trigger IDs activated by this trigger (`activateIds` / `alsoActivate`).
    #[serde(default)]
    pub also_activate: Vec<String>,
    /// Trigger IDs that deactivate this trigger (`deactivatedBy`).
    #[serde(default)]
    pub deactivated_by: Vec<String>,
    /// Optional global banner message shown upon activation (`globalMessage`).
    #[serde(default)]
    pub global_message: Option<String>,
    /// Optional typewriter pacing hint (`globalMessage_delayPerChar`).
    #[serde(default)]
    pub global_message_delay_per_char: Option<String>,
    /// Emit a minimap alert ping at the trigger center upon activation (`showOnMap`).
    #[serde(default)]
    pub show_on_map: bool,
}

impl Default for ScenarioTriggerDef {
    fn default() -> Self {
        Self {
            id: String::new(),
            unique_id: String::new(),
            name: String::new(),
            kind: ScenarioTriggerKind::Basic,
            rect: ScenarioRect::default(),
            team: None,
            delay_ms: None,
            warmup_ms: None,
            repeat_delay_ms: None,
            repeat_count: None,
            reset_activation_after_ms: None,
            all_to_activate: false,
            activated_by: Vec::new(),
            also_activate: Vec::new(),
            deactivated_by: Vec::new(),
            global_message: None,
            global_message_delay_per_char: None,
            show_on_map: false,
        }
    }
}

/// Optional map scenario and survival trigger configuration parsed from `<objectgroup name="triggers">`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MapScenario {
    /// Scenario map type from `map_info.type` (e.g. `"survival"`, `"skirmish"`, `"mission"`, `"challenge"`).
    #[serde(default)]
    pub map_type: Option<String>,
    /// Whether classic survival wave progression is enabled (`map_info.survivalWavesClassic`).
    #[serde(default)]
    pub survival_waves_classic: bool,
    /// Optional custom multi-line survival wave script (`map_info.survivalWaves`).
    #[serde(default)]
    pub survival_waves: Option<String>,
    /// Optional win condition string (`map_info.winCondition`).
    #[serde(default)]
    pub win_condition: Option<String>,
    /// Optional lose condition string (`map_info.loseCondition`).
    #[serde(default)]
    pub lose_condition: Option<String>,
    /// Optional briefing/intro text (`map_info.introText`).
    #[serde(default)]
    pub intro_text: Option<String>,
    /// Whether allied players share fog-of-war (`map_info.shareFogWithAllies`).
    #[serde(default)]
    pub share_fog_with_allies: bool,
    /// Wave arrival / attack spawn points in TMX pixel coordinates (`[x_px, y_px]`).
    #[serde(default)]
    pub attack_points: Vec<[f32; 2]>,
    /// Per-team scenario overrides from `team_info` objects.
    #[serde(default)]
    pub team_info: Vec<ScenarioTeamInfo>,
    /// Optional initial camera target in TMX pixel coordinates (`[x_px, y_px]`).
    #[serde(default)]
    pub camera_start: Option<[f32; 2]>,
    /// Optional initial camera zoom factor (`camera_start.zoomTo`).
    #[serde(default)]
    pub camera_start_zoom: Option<f32>,
    /// Optional initial music track override (`map_info.startWithMusic`).
    #[serde(default)]
    pub start_with_music: Option<String>,
    /// Optional fog mode override (`map_info.fog`: `"map"`, `"none"`, `"los"`).
    #[serde(default)]
    pub fog_mode: Option<String>,
    /// Tiles initially revealed out of fog (`showFog` tile property).
    #[serde(default)]
    pub reveal_tiles: Vec<TilePos>,
    /// Per-tile authored reveal radius in tiles aligned 1:1 with `reveal_tiles` (`showFog` value; default `10`).
    #[serde(default)]
    pub reveal_tile_radii: Vec<u8>,
    /// Named waypoint targets (`type="point"`).
    #[serde(default)]
    pub points: Vec<ScenarioPoint>,
    /// Tick-0 spatial setup actions (`rotate`, `fall`, `set_team`, `ai_allow_full_use`, `disable_unit_ai`).
    #[serde(default)]
    pub setup_actions: Vec<ScenarioSetupAction>,
    /// Typed runtime scenario triggers in authored order.
    #[serde(default)]
    pub triggers: Vec<ScenarioTriggerDef>,
}

impl MapScenario {
    /// Returns `true` when this scenario declares `type = "survival"`.
    #[must_use]
    pub fn is_survival(&self) -> bool {
        self.map_type
            .as_deref()
            .is_some_and(|kind| kind.trim().eq_ignore_ascii_case("survival"))
    }

    /// Returns `true` when this scenario declares a campaign mission or challenge mode.
    #[must_use]
    pub fn is_campaign_or_challenge(&self) -> bool {
        self.map_type.as_deref().is_some_and(|kind| {
            let k = kind.trim();
            k.eq_ignore_ascii_case("mission")
                || k.eq_ignore_ascii_case("campaign")
                || k.eq_ignore_ascii_case("challenge")
        })
    }

    /// Returns `true` when this scenario is a non-skirmish scripted/survival/challenge map.
    #[must_use]
    pub fn is_non_skirmish_scenario(&self) -> bool {
        self.is_survival() || self.is_campaign_or_challenge()
    }
}

impl PartialEq for MapScenario {
    fn eq(&self, other: &Self) -> bool {
        self.map_type == other.map_type
            && self.survival_waves_classic == other.survival_waves_classic
            && self.survival_waves == other.survival_waves
            && self.win_condition == other.win_condition
            && self.lose_condition == other.lose_condition
            && self.intro_text == other.intro_text
            && self.share_fog_with_allies == other.share_fog_with_allies
            && self.team_info == other.team_info
            && self.fog_mode == other.fog_mode
            && self.reveal_tiles == other.reveal_tiles
            && self.reveal_tile_radii == other.reveal_tile_radii
            && self.start_with_music == other.start_with_music
            && match (self.camera_start_zoom, other.camera_start_zoom) {
                (Some(a), Some(b)) => a.to_bits() == b.to_bits(),
                (None, None) => true,
                _ => false,
            }
            && self.points == other.points
            && self.setup_actions == other.setup_actions
            && self.triggers == other.triggers
            && self.attack_points.len() == other.attack_points.len()
            && self
                .attack_points
                .iter()
                .zip(&other.attack_points)
                .all(|(a, b)| a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits())
            && match (self.camera_start, other.camera_start) {
                (Some(a), Some(b)) => {
                    a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits()
                }
                (None, None) => true,
                _ => false,
            }
    }
}

impl Eq for MapScenario {}

/// Immutable or map-editor-constructed deterministic tile grid for [`crate::SimWorld`]
/// and [`crate::pathing::PathingEngine`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MapData {
    /// Stable map identifier or display name.
    pub name: String,
    /// Map width in tiles (`>= 1`).
    pub width: u16,
    /// Map height in tiles (`>= 1`).
    pub height: u16,
    /// World units per tile (`Fixed::ONE` by default).
    pub tile_size: Fixed,
    /// Row-major terrain grid (`index = y * width + x`), length `width * height`.
    pub tiles: Vec<TerrainKind>,
    /// Row-major visual elevation tier (`0` = deep water, `1` = shallow/coast,
    /// `2` = beach/lowland, `3` = main plain, `4` = highland plateau, `5` = mountain ridge/peak).
    pub elevation: Vec<u8>,
    /// Row-major visual road/pad overlay (`0` = none, `1` = dirt path, `2` = paved road / concrete pad).
    pub road_mask: Vec<u8>,
    /// Row-major extra pathfinding terrain cost (`0` = none, `40` = small rock, `-1` = impassable).
    #[serde(default)]
    pub extra_move_cost: Vec<i8>,
    /// Optional per-tile `block-buildings` mask parsed from `Items`/`Objects` (`P2SC-023`).
    #[serde(default)]
    pub block_buildings: Vec<bool>,
    /// Optional row-major visual material override (`TerrainVisualMaterial` discriminant `0..=4`),
    /// driving GPU, software, and minimap presentation independently of movement masks (`MAP-007`).
    #[serde(default)]
    pub visual_material: Vec<u8>,
    /// Deterministic visual landmark props (trees, boulders, peaks, craters, ruins, vents, etc.).
    pub props: Vec<MapProp>,
    /// Team/player spawn tile locations.
    pub spawns: Vec<TilePos>,
    /// Resource extraction node tile locations (kept in sync with `TerrainKind::ResourceNode`).
    pub resource_nodes: Vec<TilePos>,
    /// Visual biome metadata.
    pub biome: BiomeKind,
    /// Optional map-authored extra starting units spawned per team at match start
    /// (parsed from `.tmx` `extra_starting_units` property, e.g. Beach Landing / Nuclear War).
    pub extra_starting_units: Vec<(String, u16)>,
    /// Exact map-authored starting unit placements per player slot (parsed from `.tmx`
    /// `<objectgroup name="starting_units">`).
    pub authored_starting_units: Vec<AuthoredStartingUnit>,
    /// Optional per-entry extended metadata aligned 1:1 with `authored_starting_units`.
    #[serde(default)]
    pub authored_unit_meta: Vec<AuthoredUnitMeta>,
    /// Destructible trees in authored spawn order.
    #[serde(default)]
    pub trees: Vec<MapTreePlacement>,
    /// Optional authored creation ordinals aligned 1:1 with `trees`.
    #[serde(default)]
    pub tree_source_order: Vec<u32>,
    /// Optional map scenario metadata parsed from `<objectgroup name="triggers">`.
    #[serde(default)]
    pub scenario: Option<MapScenario>,
    /// Non-serialized structural validation diagnostics preserved from lossless map loading (`P28`).
    #[serde(skip)]
    pub validation_issues: Vec<String>,
}

impl MapData {
    /// Victory conditions evaluate the requested opening without changing it.
    #[must_use]
    pub const fn starting_preset_for_rule(
        &self,
        preset: StartingUnitsPreset,
        _rule: WinCondition,
    ) -> StartingUnitsPreset {
        preset
    }

    /// Creates a new map filled uniformly with `fill` using [`DEFAULT_TILE_SIZE`].
    #[must_use]
    pub fn new(width: u16, height: u16, fill: TerrainKind) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let total = usize::from(w).saturating_mul(usize::from(h));
        let mut resource_nodes = Vec::new();
        if fill == TerrainKind::ResourceNode {
            resource_nodes.reserve(total);
            for y in 0..i32::from(h) {
                for x in 0..i32::from(w) {
                    resource_nodes.push(TilePos::new(x, y));
                }
            }
        }
        let default_elev = default_elevation_for_terrain(fill);
        Self {
            name: String::from("unnamed_map"),
            width: w,
            height: h,
            tile_size: DEFAULT_TILE_SIZE,
            tiles: vec![fill; total],
            elevation: vec![default_elev; total],
            road_mask: vec![0; total],
            extra_move_cost: vec![0; total],
            block_buildings: Vec::new(),
            visual_material: Vec::new(),
            props: Vec::new(),
            spawns: Vec::new(),
            resource_nodes,
            biome: BiomeKind::NeonRidge,
            extra_starting_units: Vec::new(),
            authored_starting_units: Vec::new(),
            authored_unit_meta: Vec::new(),
            trees: Vec::new(),
            tree_source_order: Vec::new(),
            scenario: None,
            validation_issues: Vec::new(),
        }
    }

    /// Creates a flat industrial-floor map of size `width x height`.
    #[must_use]
    pub fn flat_industrial(width: u16, height: u16) -> Self {
        Self::new(width, height, TerrainKind::IndustrialFloor)
    }

    /// Overrides the world-space `tile_size` (clamped to at least `Fixed::EPSILON`).
    #[must_use]
    pub fn with_tile_size(mut self, tile_size: Fixed) -> Self {
        self.tile_size = if tile_size > Fixed::ZERO {
            tile_size
        } else {
            DEFAULT_TILE_SIZE
        };
        self
    }

    /// Sets the map name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Sets the map biome.
    #[must_use]
    pub const fn with_biome(mut self, biome: BiomeKind) -> Self {
        self.biome = biome;
        self
    }

    /// Width as `usize`.
    #[must_use]
    pub const fn width_usize(&self) -> usize {
        self.width as usize
    }

    /// Height as `usize`.
    #[must_use]
    pub const fn height_usize(&self) -> usize {
        self.height as usize
    }

    /// Total number of tiles (`width * height`).
    #[must_use]
    pub const fn tile_count(&self) -> usize {
        (self.width as usize).saturating_mul(self.height as usize)
    }

    /// Returns `true` if `tile` lies inside `[0, width) x [0, height)`.
    #[must_use]
    pub const fn in_bounds(&self, tile: TilePos) -> bool {
        tile.x >= 0 && tile.y >= 0 && tile.x < self.width as i32 && tile.y < self.height as i32
    }

    /// Converts an in-bounds [`TilePos`] into its row-major slice index.
    #[must_use]
    pub const fn tile_index(&self, tile: TilePos) -> Option<usize> {
        if !self.in_bounds(tile) {
            return None;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "in_bounds guarantees tile.x >= 0 and tile.y >= 0"
        )]
        let idx = (tile.y as usize) * (self.width as usize) + (tile.x as usize);
        Some(idx)
    }

    /// Returns the terrain kind at `tile`, or `None` if out of bounds.
    #[must_use]
    pub fn tile_at(&self, tile: TilePos) -> Option<TerrainKind> {
        let idx = self.tile_index(tile)?;
        self.tiles.get(idx).copied()
    }

    /// Returns the extra pathfinding terrain cost at `tile` (`0` if absent or out of bounds).
    #[must_use]
    pub fn extra_move_cost_at(&self, tile: TilePos) -> i8 {
        self.tile_index(tile)
            .and_then(|idx| self.extra_move_cost.get(idx).copied())
            .unwrap_or(0)
    }

    /// Returns the per-cell visual material override at `tile` ([`TerrainVisualMaterial::Default`] if unset).
    #[must_use]
    pub fn visual_material_at(&self, tile: TilePos) -> TerrainVisualMaterial {
        self.tile_index(tile)
            .and_then(|idx| self.visual_material.get(idx).copied())
            .map_or(
                TerrainVisualMaterial::Default,
                TerrainVisualMaterial::from_u8,
            )
    }

    /// Sets the per-cell visual material override at `tile`, allocating the grid lazily on first non-default write.
    pub fn set_visual_material(&mut self, tile: TilePos, material: TerrainVisualMaterial) -> bool {
        let Some(idx) = self.tile_index(tile) else {
            return false;
        };
        if self.visual_material.is_empty() && material == TerrainVisualMaterial::Default {
            return true;
        }
        if self.visual_material.len() < self.tiles.len() {
            self.visual_material.resize(self.tiles.len(), 0);
        }
        if let Some(slot) = self.visual_material.get_mut(idx) {
            *slot = material.as_u8();
            true
        } else {
            false
        }
    }

    /// Sets the extra pathfinding terrain cost at `tile` (`0` normal, positive surcharge, `-1` blocked).
    pub fn set_extra_move_cost(&mut self, tile: TilePos, cost: i8) -> bool {
        let Some(idx) = self.tile_index(tile) else {
            return false;
        };
        if self.extra_move_cost.len() < self.tiles.len() {
            self.extra_move_cost.resize(self.tiles.len(), 0);
        }
        if let Some(slot) = self.extra_move_cost.get_mut(idx) {
            *slot = cost;
            true
        } else {
            false
        }
    }

    /// Mutates a single tile if in bounds, keeping `resource_nodes` and default `elevation` synchronized.
    pub fn set_tile(&mut self, tile: TilePos, kind: TerrainKind) -> bool {
        let Some(idx) = self.tile_index(tile) else {
            return false;
        };
        if let Some(slot) = self.tiles.get_mut(idx) {
            let prev = *slot;
            *slot = kind;
            if let Some(elev_slot) = self.elevation.get_mut(idx) {
                *elev_slot = default_elevation_for_terrain(kind);
            }
            if prev != TerrainKind::ResourceNode && kind == TerrainKind::ResourceNode {
                if !self.resource_nodes.contains(&tile) {
                    self.resource_nodes.push(tile);
                    self.resource_nodes.sort();
                }
            } else if prev == TerrainKind::ResourceNode && kind != TerrainKind::ResourceNode {
                self.resource_nodes.retain(|&p| p != tile);
            }
            true
        } else {
            false
        }
    }

    /// Returns the visual elevation tier (`0..=5`) at `tile`, or `None` if out of bounds.
    #[must_use]
    pub fn elevation_at(&self, tile: TilePos) -> Option<u8> {
        let idx = self.tile_index(tile)?;
        self.elevation.get(idx).copied().or_else(|| {
            self.tiles
                .get(idx)
                .copied()
                .map(default_elevation_for_terrain)
        })
    }

    /// Sets the visual elevation tier (`0..=5`) at `tile` if in bounds.
    pub fn set_elevation(&mut self, tile: TilePos, level: u8) -> bool {
        let Some(idx) = self.tile_index(tile) else {
            return false;
        };
        if self.elevation.len() != self.tile_count() {
            self.elevation = derive_default_elevation(self.width, self.height, &self.tiles);
        }
        if let Some(slot) = self.elevation.get_mut(idx) {
            *slot = level.min(MAX_ELEVATION_TIER);
            true
        } else {
            false
        }
    }

    /// Returns the road mask (`0` = none, `1` = dirt path, `2` = paved road) at `tile`.
    #[must_use]
    pub fn road_at(&self, tile: TilePos) -> Option<u8> {
        let idx = self.tile_index(tile)?;
        Some(self.road_mask.get(idx).copied().unwrap_or(0))
    }

    /// Sets the visual road mask (`0..=2`) at `tile` if in bounds.
    pub fn set_road(&mut self, tile: TilePos, road: u8) -> bool {
        let Some(idx) = self.tile_index(tile) else {
            return false;
        };
        if self.road_mask.len() != self.tile_count() {
            self.road_mask.resize(self.tile_count(), 0);
        }
        if let Some(slot) = self.road_mask.get_mut(idx) {
            *slot = road.min(MAX_ROAD_MASK);
            true
        } else {
            false
        }
    }

    /// Recomputes `elevation` deterministically from `tiles` (promoting interior cliff cells to peak tier `5`).
    pub fn derive_default_elevation(&mut self) {
        self.elevation = derive_default_elevation(self.width, self.height, &self.tiles);
    }

    /// Deterministically synthesizes natural biome-appropriate landmark props as a fallback
    /// when a `.tmx` map omits `<objectgroup name="landmarks">`.
    pub fn synthesize_default_props(&mut self) {
        if self.elevation.len() != self.tile_count() {
            self.derive_default_elevation();
        }
        if self.road_mask.len() != self.tile_count() {
            self.road_mask.resize(self.tile_count(), 0);
        }
        self.props = synthesize_default_props(
            self.width,
            self.height,
            self.biome,
            &self.tiles,
            &self.elevation,
            &self.road_mask,
            &self.spawns,
            &self.resource_nodes,
        );
        if !self.trees.is_empty() {
            self.props.retain(|p| {
                !matches!(
                    p.kind,
                    MapPropKind::PineTree
                        | MapPropKind::BroadleafTree
                        | MapPropKind::PalmTree
                        | MapPropKind::DeadTree
                )
            });
        }
    }

    /// Rebuilds the sorted `resource_nodes` list from the `tiles` grid.
    pub fn rebuild_resource_nodes(&mut self) {
        self.resource_nodes.clear();
        for y in 0..i32::from(self.height) {
            for x in 0..i32::from(self.width) {
                let tile = TilePos::new(x, y);
                if self.tile_at(tile) == Some(TerrainKind::ResourceNode) {
                    self.resource_nodes.push(tile);
                }
            }
        }
    }

    /// Maps a world-space point into its containing [`TilePos`].
    #[inline]
    #[must_use]
    pub const fn world_to_tile(&self, pos: Vec2Fx) -> TilePos {
        if self.tile_size.to_raw() == Fixed::ONE.to_raw() {
            TilePos::new(pos.x.to_int_floor(), pos.y.to_int_floor())
        } else {
            TilePos::from_world(pos, self.tile_size)
        }
    }

    /// Clamps a [`TilePos`] into `[0, width - 1] x [0, height - 1]`.
    #[must_use]
    pub const fn clamp_tile(&self, tile: TilePos) -> TilePos {
        let max_x = (self.width as i32).saturating_sub(1);
        let max_y = (self.height as i32).saturating_sub(1);
        let cx = if tile.x < 0 {
            0
        } else if tile.x > max_x {
            max_x
        } else {
            tile.x
        };
        let cy = if tile.y < 0 {
            0
        } else if tile.y > max_y {
            max_y
        } else {
            tile.y
        };
        TilePos::new(cx, cy)
    }

    /// Maps a [`TilePos`] to its world-space center coordinate.
    #[must_use]
    pub const fn tile_to_world_center(&self, tile: TilePos) -> Vec2Fx {
        tile.to_world_center(self.tile_size)
    }

    /// World-space map width (`width * tile_size`).
    #[must_use]
    pub const fn world_width(&self) -> Fixed {
        Fixed::from_i32_saturating(self.width as i32).saturating_mul(self.tile_size)
    }

    /// World-space map height (`height * tile_size`).
    #[must_use]
    pub const fn world_height(&self) -> Fixed {
        Fixed::from_i32_saturating(self.height as i32).saturating_mul(self.tile_size)
    }

    /// Clamps a world-space coordinate strictly inside the map boundary.
    #[must_use]
    pub const fn clamp_world_pos(&self, pos: Vec2Fx) -> Vec2Fx {
        let max_x = self.world_width().saturating_sub(Fixed::EPSILON);
        let max_y = self.world_height().saturating_sub(Fixed::EPSILON);
        let x = if pos.x.to_raw() < 0 {
            Fixed::ZERO
        } else if pos.x.to_raw() > max_x.to_raw() {
            max_x
        } else {
            pos.x
        };
        let y = if pos.y.to_raw() < 0 {
            Fixed::ZERO
        } else if pos.y.to_raw() > max_y.to_raw() {
            max_y
        } else {
            pos.y
        };
        Vec2Fx::new(x, y)
    }

    /// Computes a canonical BLAKE3 digest of this map's dimensions, scale, terrain, biome,
    /// elevation, authored unit metadata, tree order, and gameplay placements (`P2SC-002`).
    #[must_use]
    pub fn content_hash(&self) -> [u8; 32] {
        let mut hasher = self.content_hash_base();
        hasher.update(b"rw-map-biome-v1");
        hasher.update(&[self.biome as u8]);
        hasher.update(b"rw-map-elevation-v1");
        hasher.update(
            &u32::try_from(self.elevation.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        hasher.update(&self.elevation);
        if !self.authored_unit_meta.is_empty() {
            hasher.update(b"rw-map-authored-meta-v1");
            hasher.update(
                &u32::try_from(self.authored_unit_meta.len())
                    .unwrap_or(u32::MAX)
                    .to_le_bytes(),
            );
            for meta in &self.authored_unit_meta {
                hasher.update(&[
                    u8::from(meta.neutral),
                    u8::from(meta.random_rotate),
                    meta.initial_submerged.map_or(2, u8::from),
                    meta.initial_deployed.map_or(2, u8::from),
                    meta.initial_landed.map_or(2, u8::from),
                ]);
                match meta.rotation_deg {
                    Some(deg) => {
                        hasher.update(&[1]);
                        hasher.update(&deg.to_le_bytes());
                    }
                    None => {
                        hasher.update(&[0]);
                    }
                }
                match meta.exact_pos {
                    Some(pos) => {
                        hasher.update(&[1]);
                        hasher.update(&pos.x.to_raw().to_le_bytes());
                        hasher.update(&pos.y.to_raw().to_le_bytes());
                    }
                    None => {
                        hasher.update(&[0]);
                    }
                }
                hasher.update(&meta.source_order.to_le_bytes());
            }
        }
        if !self.tree_source_order.is_empty() {
            hasher.update(b"rw-map-tree-order-v1");
            hasher.update(
                &u32::try_from(self.tree_source_order.len())
                    .unwrap_or(u32::MAX)
                    .to_le_bytes(),
            );
            for &ord in &self.tree_source_order {
                hasher.update(&ord.to_le_bytes());
            }
        }
        if self.block_buildings.iter().any(|&b| b) {
            hasher.update(b"rw-map-block-buildings-v1");
            hasher.update(
                &u32::try_from(self.block_buildings.len())
                    .unwrap_or(u32::MAX)
                    .to_le_bytes(),
            );
            for &b in &self.block_buildings {
                hasher.update(&[u8::from(b)]);
            }
        }
        *hasher.finalize().as_bytes()
    }

    fn content_hash_base(&self) -> blake3::Hasher {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"rw-map-data-v1");
        hasher.update(&self.width.to_le_bytes());
        hasher.update(&self.height.to_le_bytes());
        hasher.update(&self.tile_size.to_raw().to_le_bytes());
        for &tile in &self.tiles {
            hasher.update(&[terrain_discriminant(tile)]);
        }
        for spawn in &self.spawns {
            hasher.update(&spawn.x.to_le_bytes());
            hasher.update(&spawn.y.to_le_bytes());
        }
        if !self.extra_starting_units.is_empty() {
            hasher.update(b"rw-map-extra-units-v1");
            for (slug, count) in &self.extra_starting_units {
                hasher.update(&u32::try_from(slug.len()).unwrap_or(u32::MAX).to_le_bytes());
                hasher.update(slug.as_bytes());
                hasher.update(&count.to_le_bytes());
            }
        }
        if !self.authored_starting_units.is_empty() {
            hasher.update(b"rw-map-authored-units-v1");
            for unit in &self.authored_starting_units {
                hasher.update(&[
                    unit.slot,
                    u8::from(unit.is_builder_marker),
                    u8::from(unit.is_command_center_marker),
                ]);
                hasher.update(
                    &u32::try_from(unit.unit_type.len())
                        .unwrap_or(u32::MAX)
                        .to_le_bytes(),
                );
                hasher.update(unit.unit_type.as_bytes());
                hasher.update(&unit.tile.x.to_le_bytes());
                hasher.update(&unit.tile.y.to_le_bytes());
            }
        }
        if !self.trees.is_empty() {
            hasher.update(b"rw-map-trees-v1");
            for tree in &self.trees {
                hasher.update(&tree.pos.x.to_raw().to_le_bytes());
                hasher.update(&tree.pos.y.to_raw().to_le_bytes());
                hasher.update(&[tree.tree_type, tree.sub_type.unwrap_or(u8::MAX)]);
            }
        }
        if self.extra_move_cost.iter().any(|&c| c != 0) {
            hasher.update(b"rw-map-extra-move-cost-v1");
            for &cost in &self.extra_move_cost {
                hasher.update(&[cost.cast_unsigned()]);
            }
        }
        if let Some(scenario) = &self.scenario {
            hash_scenario(&mut hasher, scenario);
        }
        hasher
    }

    /// Computes the baseline flat-land elevation on this map from [`TerrainKind::IndustrialFloor`]
    /// tiles (defaulting to [`default_elevation_for_terrain`] on `IndustrialFloor` = `3`
    /// so sandy/coastal `AshSand` tiles at elevation `2` never drag down the baseline and grant
    /// flat grass a bogus high-ground sight bonus).
    #[must_use]
    pub fn min_land_elevation(&self) -> u8 {
        let mut min_elev = u8::MAX;
        for (idx, &kind) in self.tiles.iter().enumerate() {
            if kind == TerrainKind::IndustrialFloor {
                let elev = self
                    .elevation
                    .get(idx)
                    .copied()
                    .unwrap_or_else(|| default_elevation_for_terrain(kind));
                if elev < min_elev {
                    min_elev = elev;
                }
            }
        }
        let default_flat = default_elevation_for_terrain(TerrainKind::IndustrialFloor);
        if min_elev == u8::MAX {
            default_flat
        } else {
            min_elev.max(default_flat)
        }
    }
}

/// Deterministically classifies every `TerrainKind::Bridge` connected component as either a
/// water bridge (`true` — adjacent to `DeepWater`/`ShallowWater` and NOT adjacent to `MoltenSlag`,
/// allowing `MoveDomain::Naval` vessels to pass underneath) or a lava/land bridge (`false`).
#[must_use]
pub fn compute_water_bridge_mask(width: u16, height: u16, tiles: &[TerrainKind]) -> Vec<bool> {
    let w = usize::from(width.max(1));
    let h = usize::from(height.max(1));
    let total = w.saturating_mul(h);
    let mut water_bridge = vec![false; total];
    let mut visited = vec![false; total];
    let mut queue = std::collections::VecDeque::new();
    let mut component = Vec::new();

    for start in 0..total {
        if visited.get(start).copied().unwrap_or(true)
            || tiles.get(start).copied() != Some(TerrainKind::Bridge)
        {
            continue;
        }
        visited[start] = true;
        queue.clear();
        component.clear();
        queue.push_back(start);

        let mut touches_water = false;
        let mut touches_lava = false;

        while let Some(idx) = queue.pop_front() {
            component.push(idx);
            let x = idx % w;
            let y = idx / w;
            let neighbors = [
                (x > 0).then(|| idx - 1),
                (x + 1 < w).then(|| idx + 1),
                (y > 0).then(|| idx - w),
                (y + 1 < h).then(|| idx + w),
            ];
            for n_idx in neighbors.into_iter().flatten() {
                match tiles.get(n_idx).copied() {
                    Some(TerrainKind::Bridge) => {
                        if let Some(vis) = visited.get_mut(n_idx)
                            && !*vis
                        {
                            *vis = true;
                            queue.push_back(n_idx);
                        }
                    }
                    Some(TerrainKind::DeepWater | TerrainKind::ShallowWater) => {
                        touches_water = true;
                    }
                    Some(TerrainKind::MoltenSlag) => {
                        touches_lava = true;
                    }
                    _ => {}
                }
            }
        }

        if touches_water && !touches_lava {
            for &idx in &component {
                if let Some(slot) = water_bridge.get_mut(idx) {
                    *slot = true;
                }
            }
        }
    }

    water_bridge
}

#[expect(
    clippy::too_many_lines,
    reason = "hashes all typed scenario metadata, team overrides, setup actions, and trigger definitions deterministically"
)]
fn hash_scenario(hasher: &mut blake3::Hasher, scenario: &MapScenario) {
    hasher.update(b"rw-map-scenario-v1");
    hash_opt_str(hasher, scenario.map_type.as_deref());
    hasher.update(&[
        u8::from(scenario.survival_waves_classic),
        u8::from(scenario.share_fog_with_allies),
    ]);
    hash_opt_str(hasher, scenario.survival_waves.as_deref());
    hash_opt_str(hasher, scenario.win_condition.as_deref());
    hash_opt_str(hasher, scenario.lose_condition.as_deref());
    hash_opt_str(hasher, scenario.intro_text.as_deref());
    hasher.update(
        &u32::try_from(scenario.attack_points.len())
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    for pt in &scenario.attack_points {
        hasher.update(&pt[0].to_bits().to_le_bytes());
        hasher.update(&pt[1].to_bits().to_le_bytes());
    }
    hasher.update(
        &u32::try_from(scenario.team_info.len())
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    for ti in &scenario.team_info {
        hasher.update(&[ti.team]);
        match ti.credits {
            Some(c) => {
                hasher.update(&[1]);
                hasher.update(&c.to_le_bytes());
            }
            None => {
                hasher.update(&[0]);
            }
        }
        match ti.ally_group {
            Some(g) => {
                hasher.update(&[1, g]);
            }
            None => {
                hasher.update(&[0]);
            }
        }
        hash_opt_str(hasher, ti.ai_mode.as_deref());
        match ti.lock_ai_difficulty {
            Some(d) => {
                hasher.update(&[1]);
                hasher.update(&d.to_le_bytes());
            }
            None => {
                hasher.update(&[0]);
            }
        }
    }
    match scenario.camera_start {
        Some(cam) => {
            hasher.update(&[1]);
            hasher.update(&cam[0].to_bits().to_le_bytes());
            hasher.update(&cam[1].to_bits().to_le_bytes());
        }
        None => {
            hasher.update(&[0]);
        }
    }
    let has_extended = scenario.fog_mode.is_some()
        || !scenario.reveal_tiles.is_empty()
        || !scenario.reveal_tile_radii.is_empty()
        || scenario.camera_start_zoom.is_some()
        || scenario.start_with_music.is_some()
        || !scenario.points.is_empty()
        || !scenario.setup_actions.is_empty()
        || !scenario.triggers.is_empty()
        || scenario
            .team_info
            .iter()
            .any(|ti| ti.disabled_ai || ti.basic_ai);
    if has_extended {
        hasher.update(b"rw-map-scenario-ext-v2");
        hash_opt_str(hasher, scenario.fog_mode.as_deref());
        for ti in &scenario.team_info {
            hasher.update(&[u8::from(ti.disabled_ai), u8::from(ti.basic_ai)]);
        }
        hasher.update(
            &u32::try_from(scenario.reveal_tiles.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for tile in &scenario.reveal_tiles {
            hasher.update(&tile.x.to_le_bytes());
            hasher.update(&tile.y.to_le_bytes());
        }
        if !scenario.reveal_tile_radii.is_empty() {
            hasher.update(b"rw-reveal-radii-v1");
            hasher.update(
                &u32::try_from(scenario.reveal_tile_radii.len())
                    .unwrap_or(u32::MAX)
                    .to_le_bytes(),
            );
            hasher.update(&scenario.reveal_tile_radii);
        }
        if let Some(zoom) = scenario.camera_start_zoom {
            hasher.update(b"rw-cam-zoom-v1");
            hasher.update(&zoom.to_bits().to_le_bytes());
        }
        if scenario.start_with_music.is_some() {
            hasher.update(b"rw-start-music-v1");
            hash_opt_str(hasher, scenario.start_with_music.as_deref());
        }
        hasher.update(
            &u32::try_from(scenario.points.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for pt in &scenario.points {
            hash_opt_str(hasher, Some(pt.name.as_str()));
            hasher.update(&pt.x_px.to_bits().to_le_bytes());
            hasher.update(&pt.y_px.to_bits().to_le_bytes());
        }
        hash_setup_actions(hasher, &scenario.setup_actions);
        hash_triggers(hasher, &scenario.triggers);
    }
}

fn hash_scenario_rect(hasher: &mut blake3::Hasher, rect: ScenarioRect) {
    hasher.update(&rect.x_px.to_bits().to_le_bytes());
    hasher.update(&rect.y_px.to_bits().to_le_bytes());
    hasher.update(&rect.width_px.to_bits().to_le_bytes());
    hasher.update(&rect.height_px.to_bits().to_le_bytes());
}

fn hash_setup_actions(hasher: &mut blake3::Hasher, actions: &[ScenarioSetupAction]) {
    hasher.update(
        &u32::try_from(actions.len())
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    for action in actions {
        match *action {
            ScenarioSetupAction::Rotate { rect, dir_deg_bits } => {
                hasher.update(&[0]);
                hash_scenario_rect(hasher, rect);
                hasher.update(&dir_deg_bits.to_le_bytes());
            }
            ScenarioSetupAction::Fall { rect } => {
                hasher.update(&[1]);
                hash_scenario_rect(hasher, rect);
            }
            ScenarioSetupAction::SetTeam { rect, team } => {
                hasher.update(&[2]);
                hash_scenario_rect(hasher, rect);
                hasher.update(&team.to_le_bytes());
            }
            ScenarioSetupAction::AiAllowFullUse { rect, team } => {
                hasher.update(&[3]);
                hash_scenario_rect(hasher, rect);
                match team {
                    Some(t) => {
                        hasher.update(&[1]);
                        hasher.update(&t.to_le_bytes());
                    }
                    None => {
                        hasher.update(&[0]);
                    }
                }
            }
            ScenarioSetupAction::DisableUnitAi { rect } => {
                hasher.update(&[4]);
                hash_scenario_rect(hasher, rect);
            }
        }
    }
}

fn hash_opt_i16(hasher: &mut blake3::Hasher, val: Option<i16>) {
    match val {
        Some(v) => {
            hasher.update(&[1]);
            hasher.update(&v.to_le_bytes());
        }
        None => {
            hasher.update(&[0]);
        }
    }
}

fn hash_opt_i32(hasher: &mut blake3::Hasher, val: Option<i32>) {
    match val {
        Some(v) => {
            hasher.update(&[1]);
            hasher.update(&v.to_le_bytes());
        }
        None => {
            hasher.update(&[0]);
        }
    }
}

fn hash_str_slice(hasher: &mut blake3::Hasher, items: &[String]) {
    hasher.update(&u32::try_from(items.len()).unwrap_or(u32::MAX).to_le_bytes());
    for s in items {
        hash_opt_str(hasher, Some(s.as_str()));
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "canonically hashes every ScenarioTriggerDef and ScenarioTriggerKind field into BLAKE3"
)]
fn hash_triggers(hasher: &mut blake3::Hasher, triggers: &[ScenarioTriggerDef]) {
    hasher.update(
        &u32::try_from(triggers.len())
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    for trig in triggers {
        hash_opt_str(hasher, Some(trig.id.as_str()));
        hash_opt_str(hasher, Some(trig.unique_id.as_str()));
        hash_opt_str(hasher, Some(trig.name.as_str()));
        hash_scenario_rect(hasher, trig.rect);
        hash_opt_i16(hasher, trig.team);
        hash_opt_i32(hasher, trig.delay_ms);
        hash_opt_i32(hasher, trig.warmup_ms);
        hash_opt_i32(hasher, trig.repeat_delay_ms);
        hash_opt_i32(hasher, trig.repeat_count);
        hash_opt_i32(hasher, trig.reset_activation_after_ms);
        hasher.update(&[u8::from(trig.all_to_activate), u8::from(trig.show_on_map)]);
        hash_str_slice(hasher, &trig.activated_by);
        hash_str_slice(hasher, &trig.also_activate);
        hash_str_slice(hasher, &trig.deactivated_by);
        hash_opt_str(hasher, trig.global_message.as_deref());
        hash_opt_str(hasher, trig.global_message_delay_per_char.as_deref());
        match &trig.kind {
            ScenarioTriggerKind::Basic => {
                hasher.update(&[0]);
            }
            ScenarioTriggerKind::Objective { text } => {
                hasher.update(&[1]);
                hash_opt_str(hasher, Some(text.as_str()));
            }
            ScenarioTriggerKind::UnitDetect(f) => {
                hasher.update(&[2]);
                hasher.update(&f.min_units.to_le_bytes());
                hash_opt_i32(hasher, f.max_units);
                hash_opt_str(hasher, f.unit_type.as_deref());
                hasher.update(&[
                    u8::from(f.only_buildings),
                    u8::from(f.only_main_buildings),
                    u8::from(f.only_on_resource_pool),
                    u8::from(f.only_idle),
                    u8::from(f.only_empty_queue),
                    u8::from(f.only_builders),
                    u8::from(f.only_attack),
                    u8::from(f.only_attack_air),
                    u8::from(f.only_if_empty),
                    u8::from(f.include_incomplete),
                ]);
                hasher.update(&f.only_tech_level.to_le_bytes());
                hash_opt_str(hasher, f.only_with_tag.as_deref());
            }
            ScenarioTriggerKind::UnitAdd { spawn_units } => {
                hasher.update(&[3]);
                hasher.update(
                    &u32::try_from(spawn_units.len())
                        .unwrap_or(u32::MAX)
                        .to_le_bytes(),
                );
                for sp in spawn_units {
                    hash_opt_str(hasher, Some(sp.unit_type.as_str()));
                    hasher.update(&sp.count.to_le_bytes());
                    hasher.update(&[
                        u8::from(sp.falling),
                        u8::from(sp.neutral_team),
                        u8::from(sp.grid_align),
                        u8::from(sp.always_start_dir_at_zero),
                        sp.tech_level.unwrap_or(0),
                        u8::from(sp.tech_level.is_some()),
                    ]);
                    hasher.update(&sp.offset_x_px_bits.to_le_bytes());
                    hasher.update(&sp.offset_y_px_bits.to_le_bytes());
                    hasher.update(&sp.offset_height_px_bits.to_le_bytes());
                    hasher.update(&sp.offset_random_xy_px_bits.to_le_bytes());
                    hasher.update(&sp.offset_dir_deg_bits.unwrap_or(0).to_le_bytes());
                    hasher.update(&sp.spawn_chance_bits.unwrap_or(0).to_le_bytes());
                }
            }
            ScenarioTriggerKind::UnitRemove { only_if_empty } => {
                hasher.update(&[4, u8::from(*only_if_empty)]);
            }
            ScenarioTriggerKind::Move {
                target,
                unload,
                only_if_empty,
                attack_move,
            } => {
                hasher.update(&[
                    5,
                    u8::from(*attack_move),
                    u8::from(*unload),
                    u8::from(*only_if_empty),
                ]);
                hash_opt_str(hasher, Some(target.as_str()));
            }
            ScenarioTriggerKind::ChangeCredits { add, set } => {
                hasher.update(&[6]);
                hash_opt_i32(hasher, *add);
                hash_opt_i32(hasher, *set);
            }
            ScenarioTriggerKind::TeamTags { add, remove } => {
                hasher.update(&[7]);
                hash_str_slice(hasher, add);
                hash_str_slice(hasher, remove);
            }
            ScenarioTriggerKind::TeamTagDetect { team_tag } => {
                hasher.update(&[8]);
                hash_opt_str(hasher, Some(team_tag.as_str()));
            }
            ScenarioTriggerKind::TeamDefeatTech => {
                hasher.update(&[9]);
            }
            ScenarioTriggerKind::MapText {
                text,
                style,
                text_color,
                offset_x_bits,
                offset_y_bits,
            } => {
                hasher.update(&[10]);
                hash_opt_str(hasher, Some(text.as_str()));
                hash_opt_str(hasher, style.as_deref());
                hash_opt_str(hasher, text_color.as_deref());
                hasher.update(&offset_x_bits.to_le_bytes());
                hasher.update(&offset_y_bits.to_le_bytes());
            }
            ScenarioTriggerKind::MoveCamera => {
                hasher.update(&[11]);
            }
            ScenarioTriggerKind::Win => {
                hasher.update(&[12]);
            }
            ScenarioTriggerKind::Lose => {
                hasher.update(&[13]);
            }
            ScenarioTriggerKind::Info => {
                hasher.update(&[14]);
            }
        }
    }
}

fn hash_opt_str(hasher: &mut blake3::Hasher, value: Option<&str>) {
    match value {
        Some(text) => {
            hasher.update(&[1]);
            hasher.update(&u32::try_from(text.len()).unwrap_or(u32::MAX).to_le_bytes());
            hasher.update(text.as_bytes());
        }
        None => {
            hasher.update(&[0]);
        }
    }
}

const fn terrain_discriminant(kind: TerrainKind) -> u8 {
    match kind {
        TerrainKind::IndustrialFloor => 0,
        TerrainKind::AshSand => 1,
        TerrainKind::DeepWater => 2,
        TerrainKind::ShallowWater => 3,
        TerrainKind::MegastructureCliff => 4,
        TerrainKind::MoltenSlag => 5,
        TerrainKind::AcidSwamp => 6,
        TerrainKind::Bridge => 7,
        TerrainKind::ResourceNode => 8,
    }
}

/// Maps a single [`TerrainKind`] to its baseline visual elevation tier (`0..=5`).
#[must_use]
pub const fn default_elevation_for_terrain(kind: TerrainKind) -> u8 {
    match kind {
        TerrainKind::DeepWater | TerrainKind::MoltenSlag => 0,
        TerrainKind::ShallowWater | TerrainKind::AcidSwamp => 1,
        TerrainKind::AshSand => 2,
        TerrainKind::IndustrialFloor | TerrainKind::Bridge | TerrainKind::ResourceNode => 3,
        TerrainKind::MegastructureCliff => 4,
    }
}

/// Derives a multi-tier visual elevation grid (`0..=4`) purely from `tiles`.
///
/// `MegastructureCliff` tiles default to tier `4` (climbable by `OVER_CLIFF` units, matching
/// `large-cliff`), reserving tier `5` strictly for explicitly authored unclimbable
/// `large-rock` / `block-land` cells.
#[must_use]
pub fn derive_default_elevation(width: u16, height: u16, tiles: &[TerrainKind]) -> Vec<u8> {
    let w = usize::from(width.max(1));
    let h = usize::from(height.max(1));
    let total = w.saturating_mul(h);
    let mut out = vec![3_u8; total];

    for (idx, slot) in out.iter_mut().enumerate() {
        if let Some(&kind) = tiles.get(idx) {
            *slot = default_elevation_for_terrain(kind);
        }
    }
    out
}

const fn biome_seed(biome: BiomeKind) -> u64 {
    match biome {
        BiomeKind::NeonRidge => 0x1A2B_3C4D,
        BiomeKind::AshDesert => 0x2B3C_4D5E,
        BiomeKind::SlagCaldera => 0x3C4D_5E6F,
        BiomeKind::AcidWetlands => 0x4D5E_6F70,
        BiomeKind::DarkArchipelago => 0x5E6F_7081,
        BiomeKind::ToxicHighlands => 0x6F70_8192,
    }
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

const fn hash_tile(x: u32, y: u32, salt: u64) -> u64 {
    let key = ((x as u64) << 32) ^ (y as u64) ^ salt;
    splitmix64(key)
}

/// Pure-integer deterministic coarse cluster value in `0..=255` over `4x4` tile cells.
fn cluster_noise_u8(x: u32, y: u32, salt: u64) -> u8 {
    let cx = x / 4;
    let cy = y / 4;
    let fx = x % 4;
    let fy = y % 4;
    let v00 = (hash_tile(cx, cy, salt) & 0xFF) as u32;
    let v10 = (hash_tile(cx + 1, cy, salt) & 0xFF) as u32;
    let v01 = (hash_tile(cx, cy + 1, salt) & 0xFF) as u32;
    let v11 = (hash_tile(cx + 1, cy + 1, salt) & 0xFF) as u32;
    let top = v00 * (4 - fx) + v10 * fx;
    let bot = v01 * (4 - fx) + v11 * fx;
    let blended = (top * (4 - fy) + bot * fy) / 16;
    u8::try_from(blended.min(255)).unwrap_or(255)
}

fn near_any_tile(x: i32, y: i32, list: &[TilePos], chebyshev_radius: i32) -> bool {
    let radius = i64::from(chebyshev_radius);
    list.iter().any(|p| {
        let dx = (i64::from(x) - i64::from(p.x)).abs();
        let dy = (i64::from(y) - i64::from(p.y)).abs();
        dx.max(dy) <= radius
    })
}

fn has_adjacent_terrain(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    tiles: &[TerrainKind],
    target: TerrainKind,
) -> bool {
    let idx = y * w + x;
    (x > 0 && tiles.get(idx - 1) == Some(&target))
        || (x + 1 < w && tiles.get(idx + 1) == Some(&target))
        || (y > 0 && tiles.get(idx - w) == Some(&target))
        || (y + 1 < h && tiles.get(idx + w) == Some(&target))
}

/// Deterministically synthesizes natural biome landmarks when a map omits authored props.
///
/// Uses pure integer hashing only (zero floating-point or non-deterministic collections) and
/// strictly avoids spawn clearings (`radius 3`), resource nodes (`radius 1`), roads, and bridges.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "pure deterministic synthesis helper taking explicit map slices"
)]
#[expect(
    clippy::too_many_lines,
    reason = "biome-specific landmark synthesis covering all 6 biomes and 15 prop kinds"
)]
pub fn synthesize_default_props(
    width: u16,
    height: u16,
    biome: BiomeKind,
    tiles: &[TerrainKind],
    elevation: &[u8],
    road_mask: &[u8],
    spawns: &[TilePos],
    resource_nodes: &[TilePos],
) -> Vec<MapProp> {
    let w = usize::from(width.max(1));
    let h = usize::from(height.max(1));
    let salt = biome_seed(biome) ^ (u64::from(width) << 16) ^ u64::from(height);
    let max_props = ((w.saturating_mul(h)) / 14).clamp(24, 600);
    let mut props = Vec::with_capacity(max_props.min(256));

    for y in 0..h {
        for x in 0..w {
            if props.len() >= max_props {
                break;
            }
            let idx = y * w + x;
            let Some(&kind) = tiles.get(idx) else {
                continue;
            };
            if road_mask.get(idx).copied().unwrap_or(0) > 0 {
                continue;
            }
            let xi = i32::try_from(x).unwrap_or(0);
            let yi = i32::try_from(y).unwrap_or(0);
            if near_any_tile(xi, yi, spawns, 3) || near_any_tile(xi, yi, resource_nodes, 1) {
                continue;
            }

            let xu = u32::try_from(x).unwrap_or(0);
            let yu = u32::try_from(y).unwrap_or(0);
            let hval = hash_tile(xu, yu, salt);
            let roll = (hval & 0xFF) as u8;
            let variant = ((hval >> 8) & 0x03) as u8;
            let scale_delta = ((hval >> 10) & 0x1F) as u8; // 0..=31
            let sub_horiz_raw = (((hval >> 16) & 0x7F) as i16) - 64; // -64..=63
            let sub_vert_raw = (((hval >> 24) & 0x7F) as i16) - 64;
            let offset_x_q8 = i8::try_from(sub_horiz_raw).unwrap_or(0);
            let sub_y_q8 = i8::try_from(sub_vert_raw).unwrap_or(0);
            let elev = elevation
                .get(idx)
                .copied()
                .unwrap_or_else(|| default_elevation_for_terrain(kind));
            let grove = cluster_noise_u8(xu, yu, salt ^ 0xA5A5_5A5A);

            let chosen: Option<(MapPropKind, u8)> = match kind {
                TerrainKind::MegastructureCliff => {
                    let is_interior_cliff = x > 0
                        && x + 1 < w
                        && y > 0
                        && y + 1 < h
                        && tiles.get(idx - 1) == Some(&TerrainKind::MegastructureCliff)
                        && tiles.get(idx + 1) == Some(&TerrainKind::MegastructureCliff)
                        && tiles.get(idx - w) == Some(&TerrainKind::MegastructureCliff)
                        && tiles.get(idx + w) == Some(&TerrainKind::MegastructureCliff);
                    if (elev >= 5 || (elev >= 4 && is_interior_cliff)) && roll < 52 {
                        Some((MapPropKind::MountainPeak, 98 + scale_delta))
                    } else if roll < 30 {
                        let pkind = if biome == BiomeKind::ToxicHighlands && (hval & 0x1000) != 0 {
                            MapPropKind::IceSpire
                        } else {
                            MapPropKind::RockOutcrop
                        };
                        Some((pkind, 88 + scale_delta))
                    } else {
                        None
                    }
                }
                TerrainKind::AcidSwamp => {
                    if roll < 44 {
                        Some((MapPropKind::MarshReeds, 86 + scale_delta))
                    } else if roll < 52 {
                        Some((MapPropKind::DeadTree, 84 + scale_delta))
                    } else {
                        None
                    }
                }
                TerrainKind::ShallowWater => {
                    if has_adjacent_terrain(x, y, w, h, tiles, TerrainKind::Bridge) && roll < 72 {
                        Some((MapPropKind::BridgePiling, 90 + (scale_delta / 2)))
                    } else if biome == BiomeKind::AcidWetlands && roll < 26 {
                        Some((MapPropKind::MarshReeds, 84 + scale_delta))
                    } else {
                        None
                    }
                }
                TerrainKind::AshSand => match biome {
                    BiomeKind::DarkArchipelago | BiomeKind::NeonRidge => {
                        if has_adjacent_terrain(x, y, w, h, tiles, TerrainKind::ShallowWater)
                            && roll < 32
                        {
                            Some((MapPropKind::PalmTree, 86 + scale_delta))
                        } else if roll < 10 {
                            Some((MapPropKind::Boulder, 80 + scale_delta))
                        } else {
                            None
                        }
                    }
                    BiomeKind::AshDesert => {
                        if roll < 18 {
                            Some((MapPropKind::RockOutcrop, 84 + scale_delta))
                        } else if roll < 24 {
                            Some((MapPropKind::Crater, 86 + scale_delta))
                        } else {
                            None
                        }
                    }
                    BiomeKind::SlagCaldera => {
                        if has_adjacent_terrain(x, y, w, h, tiles, TerrainKind::MoltenSlag)
                            && roll < 42
                        {
                            Some((MapPropKind::LavaVent, 88 + scale_delta))
                        } else if roll < 18 {
                            Some((MapPropKind::DeadTree, 82 + scale_delta))
                        } else {
                            None
                        }
                    }
                    BiomeKind::ToxicHighlands => {
                        if roll < 26 {
                            Some((MapPropKind::SnowDrift, 86 + scale_delta))
                        } else if roll < 36 {
                            Some((MapPropKind::IceSpire, 84 + scale_delta))
                        } else {
                            None
                        }
                    }
                    BiomeKind::AcidWetlands => {
                        if roll < 22 {
                            Some((MapPropKind::DeadTree, 84 + scale_delta))
                        } else {
                            None
                        }
                    }
                },
                TerrainKind::IndustrialFloor => {
                    let near_cliff =
                        has_adjacent_terrain(x, y, w, h, tiles, TerrainKind::MegastructureCliff);
                    let near_lava =
                        has_adjacent_terrain(x, y, w, h, tiles, TerrainKind::MoltenSlag);
                    match biome {
                        BiomeKind::NeonRidge => {
                            if (grove > 158 && roll < 58) || (near_cliff && roll < 42) {
                                let tree = if (hval & 0x2000) != 0 {
                                    MapPropKind::PineTree
                                } else {
                                    MapPropKind::BroadleafTree
                                };
                                Some((tree, 88 + scale_delta))
                            } else if roll < 7 {
                                Some((MapPropKind::Boulder, 78 + scale_delta))
                            } else if roll == 8 {
                                Some((MapPropKind::Crater, 88 + scale_delta))
                            } else {
                                None
                            }
                        }
                        BiomeKind::DarkArchipelago => {
                            if grove > 162 && roll < 50 {
                                let tree = if (hval & 0x2000) != 0 {
                                    MapPropKind::PalmTree
                                } else {
                                    MapPropKind::BroadleafTree
                                };
                                Some((tree, 88 + scale_delta))
                            } else if near_cliff && roll < 28 {
                                Some((MapPropKind::Boulder, 82 + scale_delta))
                            } else {
                                None
                            }
                        }
                        BiomeKind::AshDesert => {
                            if near_cliff && roll < 28 {
                                Some((MapPropKind::RockOutcrop, 86 + scale_delta))
                            } else if grove > 188 && roll < 24 {
                                Some((MapPropKind::Boulder, 80 + scale_delta))
                            } else if roll == 12 {
                                Some((MapPropKind::RuinWall, 92 + (scale_delta / 2)))
                            } else if roll == 13 {
                                Some((MapPropKind::Crater, 88 + scale_delta))
                            } else {
                                None
                            }
                        }
                        BiomeKind::SlagCaldera => {
                            if near_lava && roll < 40 {
                                Some((MapPropKind::LavaVent, 88 + scale_delta))
                            } else if grove > 175 && roll < 32 {
                                Some((MapPropKind::DeadTree, 84 + scale_delta))
                            } else if near_cliff && roll < 28 {
                                Some((MapPropKind::RockOutcrop, 86 + scale_delta))
                            } else {
                                None
                            }
                        }
                        BiomeKind::AcidWetlands => {
                            if grove > 164 && roll < 46 {
                                let pkind = if (hval & 0x2000) != 0 {
                                    MapPropKind::BroadleafTree
                                } else {
                                    MapPropKind::DeadTree
                                };
                                Some((pkind, 86 + scale_delta))
                            } else if roll < 10 {
                                Some((MapPropKind::Boulder, 80 + scale_delta))
                            } else {
                                None
                            }
                        }
                        BiomeKind::ToxicHighlands => {
                            if (grove > 164 && roll < 48) || (near_cliff && roll < 34) {
                                Some((MapPropKind::PineTree, 86 + scale_delta))
                            } else if roll < 12 {
                                Some((MapPropKind::SnowDrift, 88 + scale_delta))
                            } else if roll == 14 {
                                Some((MapPropKind::IceSpire, 88 + scale_delta))
                            } else {
                                None
                            }
                        }
                    }
                }
                TerrainKind::DeepWater
                | TerrainKind::MoltenSlag
                | TerrainKind::Bridge
                | TerrainKind::ResourceNode => None,
            };

            if let Some((prop_kind, scale_pct)) = chosen {
                props.push(MapProp {
                    tile: TilePos::new(xi, yi),
                    offset_x_q8,
                    offset_y_q8: sub_y_q8,
                    kind: prop_kind,
                    scale_pct,
                    variant,
                });
            }
        }
    }

    props
}
