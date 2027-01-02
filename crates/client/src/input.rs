//! Full desktop PC RTS input controller: keyboard shortcuts,
//! mouse controls, context-sensitive right-click, 0 ms Smart-Pathing, Alt+RightClick /
//! double-right-click direct override, double/triple-click selection, Shift-queue-5x factory
//! production, control groups, build placement ghost, chat, and overlays.

#[path = "keybinds.rs"]
pub mod keybinds;

use std::collections::{BTreeMap, BTreeSet};

use rw_render::{Camera2D, RenderGhostRoute};
use rw_sim::{
    EXTRACTOR_SNAP_RADIUS_TILES, FogState, SimCommand, SimWorld, StructureFootprint, UnitOrder,
    UnitRole, UnitState, UnitVisibility,
};
use rw_types::{
    AbilityId, Fixed, Formation, MoveDomain, OrderId, PingKind, PlayerCommand, PlayerId, RallyMode,
    RoutePolicy, Stance, TeamId, TerrainKind, TilePos, UnitId, UnitTypeId, Vec2Fx,
};

use crate::adapters::SmartPathBridge;
use crate::audio::{SfxCue, SynthAudioEngine};
use crate::state::{MouseOrdersMode, MousePlacementMode};

pub use keybinds::{
    CANONICAL_MOUSE_BINDINGS, ControlsPreset, KeyAction, KeyBindingPair, KeyChord, KeyCode,
    KeyModifiers, KeybindCategory, KeybindConfig, KeybindDocRow, MouseBinding,
};

/// Canonical effect identifier for the action panel.
pub(crate) fn ability_effect(ability: &rw_types::AbilityProto) -> &str {
    ability.effect_kind().as_str()
}

/// Minimum zoom (pixels per world unit) — full Strategic Zoom.
pub const MIN_CAMERA_ZOOM: f32 = 3.0;
/// Maximum close-up tactical zoom (pixels per world unit).
pub const MAX_CAMERA_ZOOM: f32 = 52.0;

/// Supported single-player / sandbox simulation speed presets (`+` / `-` keys).
pub const GAME_SPEED_PRESETS: [f32; 5] = [0.5, 1.0, 1.5, 2.0, 4.0];

/// Default batch quantity queued by `Shift + Click` on a factory production button.
pub const SHIFT_QUEUE_BATCH_COUNT: u16 = 5;
/// Batch quantity queued by `Ctrl + Click` on a factory production button.
pub const CTRL_QUEUE_BATCH_COUNT: u16 = 10;
/// Maximum structures placed in a single drag-line placement gesture (29 structures).
pub const MAX_BUILD_DRAG_STRUCTURES: usize = 29;
/// Minimum Right-Mouse-Button drag distance (in world tiles) to activate Line Formation facing.
pub const FORMATION_DRAG_MIN_TILES: f32 = 1.5;
/// Minimum Left-Mouse-Button drag distance in logical screen pixels to start a box-selection.
pub const BOX_DRAG_MIN_SCREEN_PX: f32 = 6.0;
/// Pixels per world tile used for UI click/selection hit radius parity (`P1-25`).
pub const PICK_PX_PER_TILE: f32 = 20.0;
/// Maximum number of active team pings retained simultaneously (`[M-3]`).
pub const MAX_TEAM_PINGS: usize = 32;
/// Maximum number of active Smart-Pathing ghost routes retained simultaneously (`[M-3]`).
pub const MAX_ACTIVE_GHOST_ROUTES: usize = 64;
/// Minimum Right-Mouse-Button drag distance in logical screen pixels to activate Line Formation.
pub const FORMATION_DRAG_MIN_SCREEN_PX: f32 = 24.0;
/// Area radius (in world tiles) scanned by Area Repair (`R`) and Area Reclaim (`E`).
pub const AREA_ORDER_RADIUS_TILES: f32 = 6.0;
/// Maximum number of visible queued waypoints retained per unit.
const MAX_WAYPOINT_CHAIN_LEN: usize = 32;

/// Maximum click interval (seconds) for double/triple left-click selection.
const MULTI_CLICK_WINDOW_SECS: f64 = 0.40;
/// Maximum tap interval (seconds) for double-tap control group camera centering (`700ms`).
pub const CONTROL_GROUP_DOUBLE_TAP_WINDOW_SECS: f64 = 0.70;
/// Exclusive desktop double-click limits, in input time and unscaled logical pixels.
const DOUBLE_RIGHT_CLICK_WINDOW_SECS: f64 = 30.0 / 60.0;
const DOUBLE_RIGHT_CLICK_RADIUS_PX: f32 = 10.0;

/// Active view tab inside the Post-Match Victory / Defeat / Draw statistics overlay.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum OutcomeViewTab {
    /// Tabular kill/loss & credits breakdown.
    #[default]
    Summary,
    /// Passive income per second time-series chart.
    Income,
    /// Live mobile army credit valuation chart.
    ArmyValue,
    /// Live structures credit valuation chart.
    BuildingValue,
    /// Combined army + building valuation chart.
    TotalValue,
}

impl OutcomeViewTab {
    /// Ordered tabs for the post-game stats screen.
    pub const ALL: [Self; 5] = [
        Self::Summary,
        Self::Income,
        Self::ArmyValue,
        Self::BuildingValue,
        Self::TotalValue,
    ];

    /// Plain-English tab label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Summary => "Summary",
            Self::Income => "Income",
            Self::ArmyValue => "Army Value",
            Self::BuildingValue => "Building Value",
            Self::TotalValue => "Total Value",
        }
    }
}

/// Active category tab inside the Sandbox Editor right-hand toolbar.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum SandboxCategoryTab {
    /// All editor-visible units and structures.
    #[default]
    All,
    /// Land, Hover, and Amphibious mobile units.
    Land,
    /// Air units.
    Air,
    /// Naval & Submarine units.
    Sea,
    /// Structures & Defenses.
    Buildings,
    /// Experimental units and structures.
    Exp,
    /// Editor-visible units exclusive to the sandbox.
    Sandbox,
    /// Live battlefield cursor tools (Clone x50, Delete, Kill, Finish Queue, Drop Nuke, Freeze AI).
    Actions,
}

impl SandboxCategoryTab {
    /// Ordered category tabs shown in the Sandbox toolbar.
    pub const ALL: [Self; 8] = [
        Self::All,
        Self::Land,
        Self::Air,
        Self::Sea,
        Self::Buildings,
        Self::Exp,
        Self::Sandbox,
        Self::Actions,
    ];

    /// Compact tab label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Land => "Land",
            Self::Air => "Air",
            Self::Sea => "Sea",
            Self::Buildings => "Buildings",
            Self::Exp => "Exp",
            Self::Sandbox => "Sandbox",
            Self::Actions => "Actions",
        }
    }
}

/// Cursor-targeted Sandbox Editor action tool.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SandboxCursorTool {
    /// Clone unit under cursor `x50` times (`sandbox_clone_at`).
    Clone50,
    /// Silently delete units within radius of cursor (`sandbox_delete_at`).
    Delete,
    /// Kill units within radius of cursor with death VFX (`sandbox_kill_at`).
    Kill,
    /// Instantly finish construction/upgrades/queues at cursor (`sandbox_finish_queue_at`).
    FinishQueue,
    /// Immediately detonate a strategic nuke at cursor (`sandbox_drop_nuke`).
    DropNuke,
    /// Reassign units at cursor to the active Sandbox team (`sandbox_set_unit_team_at`).
    ChangeTeam,
}

impl SandboxCursorTool {
    /// Concise banner caption when this Sandbox tool is armed.
    #[must_use]
    pub const fn banner_label(self) -> &'static str {
        match self {
            Self::Clone50 => "SANDBOX CLONE x50 [LMB TARGET | RMB/ESC CANCEL]",
            Self::Delete => "SANDBOX DELETE [LMB AREA | RMB/ESC CANCEL]",
            Self::Kill => "SANDBOX KILL [LMB AREA | RMB/ESC CANCEL]",
            Self::FinishQueue => "SANDBOX FINISH QUEUE [LMB AREA | RMB/ESC CANCEL]",
            Self::DropNuke => "SANDBOX DROP NUKE [LMB DETONATE | RMB/ESC CANCEL]",
            Self::ChangeTeam => "SANDBOX CHANGE UNIT TEAM [LMB AREA | RMB/ESC CANCEL]",
        }
    }
}

/// Category filter for the searchable Help / Unit Encyclopedia modal.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum UnitEncyclopediaCategory {
    /// All 121 registered units & structures.
    #[default]
    All,
    /// Land, Hover, and Amphibious mobile units.
    Land,
    /// Air mobile units.
    Air,
    /// Naval & Submarine mobile units.
    Sea,
    /// Structures & Defenses.
    Buildings,
    /// Tier-4 Experimentals.
    Exp,
    /// Sandbox-exclusive units.
    Sandbox,
}

impl UnitEncyclopediaCategory {
    /// Ordered category filter tabs.
    pub const ALL: [Self; 7] = [
        Self::All,
        Self::Land,
        Self::Air,
        Self::Sea,
        Self::Buildings,
        Self::Exp,
        Self::Sandbox,
    ];

    /// Plain-English filter label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Land => "Land",
            Self::Air => "Air",
            Self::Sea => "Sea",
            Self::Buildings => "Buildings",
            Self::Exp => "Experimental",
            Self::Sandbox => "Sandbox",
        }
    }
}

/// Active modal cursor command mode in the RTS viewport.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum CommandMode {
    /// Default contextual left-select / right-order cursor.
    #[default]
    Normal,
    /// `A`: Attack-Move toward clicked coordinate.
    AttackMove,
    /// `P`: Patrol between unit position and clicked coordinate.
    Patrol,
    /// `G`: Guard clicked friendly unit.
    Guard,
    /// `B`: Place selected structure type with neon green/magenta ghost preview.
    BuildPlacement(UnitTypeId),
    /// `R`: Repair clicked friendly unit/structure or assist incomplete building.
    Repair,
    /// `E`: Reclaim wreckage or structure at clicked point.
    Reclaim,
    /// `L`: Load selected units into clicked transport.
    LoadTransport,
    /// `X` / `K`: Unload selected transport at clicked landing zone.
    UnloadTransport,
    /// `N`: Launch strategic thermonuclear warhead at clicked coordinate.
    NukeTarget,
    /// `Y`: Set factory rally point (`Move`, `AttackMove`, `Patrol`) or rally onto a friendly unit.
    SetRally,
    /// Targeted unit special ability (`Q` / `F` or HUD ability tile).
    AbilityTarget(AbilityId),
    /// `Ctrl+P` / `Ctrl+M`: Place a team tactical ping on the battlefield or minimap.
    TeamPing,
    /// Sandbox Editor: click map to spawn selected unit at cursor (`RMB`/`Esc` cancels).
    SandboxPlaceUnit(UnitTypeId),
    /// Sandbox Editor: click map to execute cursor action (Clone x50, Delete, Kill, Nuke, etc.).
    SandboxTool(SandboxCursorTool),
}

impl CommandMode {
    /// Concise HUD indicator label when a modal targeting cursor is active.
    #[must_use]
    pub const fn banner_label(self) -> Option<&'static str> {
        match self {
            Self::Normal => None,
            Self::AttackMove => Some("ATTACK-MOVE [LMB TARGET | SHIFT QUEUE | RMB/ESC CANCEL]"),
            Self::Patrol => Some("PATROL [LMB WAYPOINT | SHIFT QUEUE | RMB/ESC CANCEL]"),
            Self::Guard => Some("GUARD [LMB FRIENDLY | SHIFT QUEUE | RMB/ESC CANCEL]"),
            Self::BuildPlacement(_) => {
                Some("BUILD PLACEMENT [APPLY TO PLACE | SHIFT QUEUE | CANCEL/ESC]")
            }
            Self::Repair => Some("REPAIR / ASSIST [LMB FRIENDLY | SHIFT QUEUE | RMB/ESC CANCEL]"),
            Self::Reclaim => Some("RECLAIM [LMB WRECK/TARGET | SHIFT QUEUE | RMB/ESC CANCEL]"),
            Self::LoadTransport => {
                Some("LOAD TRANSPORT [LMB TRANSPORT | SHIFT QUEUE | RMB/ESC CANCEL]")
            }
            Self::UnloadTransport => {
                Some("UNLOAD DROPZONE [LMB ZONE | SHIFT QUEUE | RMB/ESC CANCEL]")
            }
            Self::NukeTarget => Some("THERMONUCLEAR TARGETING [LMB LAUNCH | RMB/ESC CANCEL]"),
            Self::SetRally => Some("SET RALLY [LMB GROUND OR FRIENDLY UNIT | RMB/ESC CANCEL]"),
            Self::AbilityTarget(_) => Some("ABILITY TARGET [LMB TARGET | RMB/ESC CANCEL]"),
            Self::TeamPing => Some("TEAM PING [LMB LOCATION | RMB/ESC CANCEL]"),
            Self::SandboxPlaceUnit(_) => {
                Some("SANDBOX PLACE UNIT [LMB PLACE AT CURSOR | RMB/ESC CANCEL]")
            }
            Self::SandboxTool(tool) => Some(tool.banner_label()),
        }
    }
}

/// Domain filter used by `Ctrl+Shift+L` / `F5`, `Ctrl+Shift+F` / `F6`, `Ctrl+Shift+N` / `F7`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum DomainSelectionFilter {
    /// Land, Hover, and Amphibious combat units.
    Land,
    /// Air combat units.
    Air,
    /// Naval surface and Submarine combat units.
    Naval,
}

/// Active sub-tab in the bottom-right Build/Production grid for dual build+produce units
/// (e.g. `combat_engineer`, `mech_engineer`, `nautilus`, `carrier`, `modular_spider`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum BuildGridTab {
    /// Structure construction menu (`can_build`).
    #[default]
    Build,
    /// Unit production menu (`can_produce`).
    Produce,
    /// Unit special abilities & Modular Spider module installers (`abilities`).
    Abilities,
}

/// Live build-placement ghost preview evaluated against map terrain, occupancy, and affordability.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct BuildGhostPreview {
    /// Structure prototype being placed.
    pub structure_type: UnitTypeId,
    /// Hovered grid tile.
    pub tile: TilePos,
    /// `true` renders glowing neon acid-green; `false` renders hot magenta invalid footprint.
    pub valid: bool,
    /// Human-readable reason when `valid == false` (terrain, occupied, insufficient credits, etc.).
    pub invalid_reason: Option<&'static str>,
}

impl BuildGhostPreview {
    /// Returns [`Self::invalid_reason`] formatted in clean plain-English casing for HUD badges
    /// and tactical toasts (normalizing `"UNEXPLORED TERRITORY"` to `"Unexplored territory"`).
    #[must_use]
    pub fn display_invalid_reason(&self) -> Option<&'static str> {
        self.invalid_reason.map(|reason| {
            if reason == "UNEXPLORED TERRITORY" {
                "Unexplored territory"
            } else {
                reason
            }
        })
    }
}

/// Fog-fair validity state for a single grid cell inside a build-placement footprint preview.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BuildCellState {
    /// Cell is passable/buildable and clear of known blocking structures.
    Valid,
    /// Cell is out of map bounds, unbuildable terrain, or blocked by a known structure/blueprint.
    Blocked,
    /// Cell lies in unexplored Fog-of-War shroud (never probes underlying terrain or enemies).
    Unexplored,
}

/// Per-cell placement evaluation entry across a structure's `construction_footprint`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct BuildFootprintCell {
    /// Grid tile coordinate.
    pub tile: TilePos,
    /// `true` when this cell is part of the solid `structure_footprint`; `false` when it is
    /// extra construction clearance padding (`construction_footprint \ structure_footprint`).
    pub is_occupied: bool,
    /// Fog-fair cell status.
    pub state: BuildCellState,
}

/// Collects deduplicated friendly queued [`UnitOrder::BuildBlueprint`] placements for `team`
/// (strictly team-local — NEVER inspects enemy orders!).
///
/// Any builder listed in `ignore_builders` is skipped (used when non-`Shift` placement will
/// replace those builders' current orders).
#[must_use]
pub fn collect_friendly_queued_blueprints(
    world: &SimWorld,
    team: TeamId,
    ignore_builders: Option<&[UnitId]>,
) -> Vec<(UnitTypeId, TilePos)> {
    let mut seen: BTreeSet<(u16, i32, i32)> = BTreeSet::new();
    let mut out = Vec::new();
    for u in world.units().dense_slice() {
        if u.team != team || u.is_embarked() {
            continue;
        }
        if ignore_builders.is_some_and(|ignored| ignored.contains(&u.id)) {
            continue;
        }
        let orders = std::iter::once(&u.order).chain(u.order_queue.iter());
        for ord in orders {
            if let UnitOrder::BuildBlueprint {
                structure_type,
                tile,
                ..
            } = *ord
                && seen.insert((structure_type.0, tile.x, tile.y))
            {
                out.push((structure_type, tile));
            }
        }
    }
    out
}

/// Evaluates every cell in `world.construction_footprint(structure_type, tile)` for per-cell
/// green/red/unexplored HUD rendering, strictly respecting Fog of War and matching
/// [`SimWorld::can_place_structure_for_team`] 1-for-1.
#[must_use]
pub fn evaluate_build_ghost_cells(
    world: &SimWorld,
    viewer_team: TeamId,
    reveal_all: bool,
    structure_type: UnitTypeId,
    tile: TilePos,
    queued_blueprints: &[(UnitTypeId, TilePos)],
) -> Vec<BuildFootprintCell> {
    evaluate_build_ghost_cells_with_fog(
        world,
        viewer_team,
        reveal_all,
        false,
        structure_type,
        tile,
        queued_blueprints,
    )
}

/// Fog-override variant of [`evaluate_build_ghost_cells`] honoring paused Sandbox
/// `suppress_sim_reveal_all` (`P2CU-099`, `RC5443`).
#[must_use]
pub fn evaluate_build_ghost_cells_with_fog(
    world: &SimWorld,
    viewer_team: TeamId,
    reveal_all: bool,
    suppress_sim_reveal_all: bool,
    structure_type: UnitTypeId,
    tile: TilePos,
    queued_blueprints: &[(UnitTypeId, TilePos)],
) -> Vec<BuildFootprintCell> {
    evaluate_build_ghost_cells_for_viewer(
        world,
        viewer_team,
        None,
        reveal_all,
        suppress_sim_reveal_all,
        structure_type,
        tile,
        queued_blueprints,
    )
}

/// Full-viewer variant of [`evaluate_build_ghost_cells_with_fog`] honoring isolated per-player
/// Fog of War (`!world.shares_fog_with_allies()`) when `viewer_player` is supplied (`P3CU-002`).
#[must_use]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn evaluate_build_ghost_cells_for_viewer(
    world: &SimWorld,
    viewer_team: TeamId,
    viewer_player: Option<PlayerId>,
    reveal_all: bool,
    suppress_sim_reveal_all: bool,
    structure_type: UnitTypeId,
    tile: TilePos,
    queued_blueprints: &[(UnitTypeId, TilePos)],
) -> Vec<BuildFootprintCell> {
    let map = world.map();
    let occupied = world.structure_footprint(structure_type, tile);
    let reserved = world.construction_footprint(structure_type, tile);
    let proto = world.registry().unit(structure_type);
    let profile = world.unit_profile(structure_type);
    let incoming_domain = proto.map_or(MoveDomain::Land, |p| p.move_domain);
    let requires_node = profile.requires_resource_node;
    let effective_reveal = reveal_all
        || world.config().effective_fog_mode() == rw_types::FogMode::None
        || (!suppress_sim_reveal_all && world.fog().is_reveal_all(viewer_team));
    let isolated_player = (!effective_reveal && !world.shares_fog_with_allies())
        .then_some(viewer_player)
        .flatten();
    let fog_snap = if !effective_reveal && suppress_sim_reveal_all && isolated_player.is_none() {
        world.fog().team_fog_snapshot(viewer_team)
    } else {
        None
    };
    let tile_state = |t: TilePos| -> FogState {
        if effective_reveal {
            return FogState::Visible;
        }
        if let Some(vp) = isolated_player {
            return world.player_fog_tile_state(vp, t);
        }
        if let Some(tf) = fog_snap.as_ref() {
            if t.x < 0 || t.y < 0 || t.x >= i32::from(map.width) || t.y >= i32::from(map.height) {
                return FogState::Unexplored;
            }
            #[allow(clippy::cast_sign_loss)]
            let idx = (t.y as usize) * usize::from(map.width) + (t.x as usize);
            let bit_word = idx / 64;
            let bit = 1_u64 << (idx % 64);
            if tf.visible.get(bit_word).is_some_and(|w| (w & bit) != 0) {
                return FogState::Visible;
            }
            if world.fog().is_terrain_revealed()
                || tf.explored.get(bit_word).is_some_and(|w| (w & bit) != 0)
            {
                return FogState::Explored;
            }
            return FogState::Unexplored;
        }
        world.fog().tile_state(viewer_team, t)
    };

    let blocking_rects: Vec<StructureFootprint> = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| {
            if !world.occupies_grid(u) {
                return false;
            }
            if !is_unit_visible_to_viewer(
                world,
                u,
                viewer_team,
                viewer_player,
                reveal_all,
                suppress_sim_reveal_all,
            ) {
                return false;
            }
            true
        })
        .map(|u| {
            let layout = world.structure_layout(u.unit_type);
            let anchor = world.structure_anchor(u);
            if requires_node {
                layout.occupied(anchor)
            } else {
                layout.blocking(anchor, incoming_domain)
            }
        })
        .chain(
            (!effective_reveal)
                .then(|| world.fog().remembered_structures(viewer_team))
                .into_iter()
                .flatten()
                .filter(|r| tile_state(r.tile) == FogState::Explored)
                .map(|r| {
                    let layout = world.structure_layout(r.unit_type);
                    if requires_node {
                        layout.occupied(r.tile)
                    } else {
                        layout.blocking(r.tile, incoming_domain)
                    }
                }),
        )
        .chain(queued_blueprints.iter().map(|&(bp_ty, bp_tile)| {
            // P2CU-116: Match `SimWorld::has_overlapping_queued_blueprint` (`occupied`/`blocking`).
            let layout = world.structure_layout(bp_ty);
            if requires_node {
                layout.occupied(bp_tile)
            } else {
                layout.blocking(bp_tile, incoming_domain)
            }
        }))
        .collect();

    let mut cells = Vec::new();
    for cell_tile in reserved.tiles() {
        let is_occupied = occupied.contains(cell_tile);
        let state = if !map.in_bounds(cell_tile) {
            BuildCellState::Blocked
        } else if !effective_reveal && tile_state(cell_tile) == FogState::Unexplored {
            BuildCellState::Unexplored
        } else {
            let terrain_ok = crate::adapters::validate_build_tile_for_domain(
                map,
                cell_tile,
                requires_node,
                incoming_domain,
            );
            if !terrain_ok || blocking_rects.iter().any(|r| r.contains(cell_tile)) {
                BuildCellState::Blocked
            } else {
                BuildCellState::Valid
            }
        };
        cells.push(BuildFootprintCell {
            tile: cell_tile,
            is_occupied,
            state,
        });
    }
    cells
}

/// Computes the exact expected credit refund for cancelling construction on incomplete structure `u`.
#[must_use]
fn estimate_cancel_construction_refund(world: &SimWorld, u: &UnitState) -> i32 {
    let paid = if u.paid_cost > 0 {
        u.paid_cost
    } else {
        world.unit_profile(u.unit_type).cumulative_cost
    };
    paid.max(0)
}

/// Active team tactical ping shown on both minimap and viewport.
#[derive(Clone, Debug, PartialEq)]
pub struct TeamPing {
    /// World coordinate of the ping.
    pub world_pos: [f32; 2],
    /// Pinging team.
    pub team: TeamId,
    /// Remaining lifetime in seconds.
    pub ttl_secs: f32,
    /// Short tactical caption (`"PING"`, `"ATTACK"`, `"DEFEND"`).
    pub label: String,
}

/// Transient in-game tactical chat message submitted via `Enter`.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatEntry {
    /// Sender callsign.
    pub sender: String,
    /// Message text.
    pub text: String,
    /// Remaining display lifetime in seconds.
    pub ttl_secs: f32,
}

/// Transient HUD toast displayed when Smart-Pathing refines a route (or when direct override bypasses it).
#[derive(Clone, Debug, PartialEq)]
pub struct TacticalToast {
    /// Display text (e.g. `"FLANK: avoiding AA zone"`).
    pub text: String,
    /// `true` for smart flank / info (cyan), `false` for direct override / warning (magenta).
    pub is_smart_flank: bool,
    /// Remaining lifetime in seconds.
    pub ttl_secs: f32,
}

/// Order kind associated with a visible client-side waypoint chain node.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum WaypointKind {
    /// Standard movement or line-formation waypoint.
    Move,
    /// Attack-move waypoint (`A`).
    AttackMove,
    /// Patrol loop waypoint (`P`).
    Patrol,
    /// Repair / assist construction target (`R`).
    Repair,
    /// Reclaim wreckage / structure point (`E`).
    Reclaim,
    /// Queued construction site (`B`).
    Build,
}

/// A single world-space waypoint in a unit's visible `Shift`-chained order queue.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct WaypointNode {
    /// Fixed-point world coordinate of the waypoint.
    pub pos: Vec2Fx,
    /// Kind of order at this waypoint (drives overlay line/node color).
    pub kind: WaypointKind,
}

pub use rw_net::replay::PendingAreaOrder;

/// Active ghost route entry tracked with a fade timer.
#[derive(Clone, Debug, PartialEq)]
pub struct TimedGhostRoute {
    /// Bound order ID.
    pub order_id: OrderId,
    /// Renderer ghost route descriptor.
    pub route: RenderGhostRoute,
    /// Remaining display lifetime in seconds.
    pub ttl_secs: f32,
}

/// Result of dispatching a right-click order (for UI feedback and test assertions).
#[derive(Clone, Debug, PartialEq)]
pub struct MoveDispatchReport {
    /// Optimistically assigned `OrderId`.
    pub order_id: OrderId,
    /// Whether `force_direct` (`Alt+RightClick` or double-right-click) bypassed Smart-Pathing.
    pub forced_direct: bool,
    /// Whether Smart-Pathing emitted a `RefineRoute` flank adjustment.
    pub route_refined: bool,
    /// Optional tactical tooltip string.
    pub tooltip: Option<String>,
    /// Deterministic simulation commands generated (0ms optimistic move + optional `RefineRoute`).
    pub commands: Vec<SimCommand>,
}

/// Outcome of handling a single keyboard press through [`RtsInputController::dispatch_key_press`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "single-keypress dispatch flags for pause, camera jump, ping, quick-save, audio, UI hide, and pause menu"
)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KeyDispatchOutcome {
    /// Deterministic simulation commands emitted immediately (e.g. `Stop`, `Upgrade`, `SetStance`).
    pub commands: Vec<SimCommand>,
    /// Matched customizable [`KeyAction`], if any.
    pub matched_action: Option<KeyAction>,
    /// Zero-based Right-Sidebar command-card slot (`0..10`) triggered by `CommandSlot1..=10` (`Z..L`).
    pub command_slot: Option<usize>,
    /// Whether the caller should toggle match/replay pause.
    pub toggle_pause: bool,
    /// Signed speed adjustment step (`+1` speed up, `-1` slow down, `0` unchanged).
    pub speed_delta: i8,
    /// Control group slot `0..=9` acted upon, if any.
    pub control_group_slot: Option<usize>,
    /// Whether the camera was centered/jumped by this key press.
    pub centered_camera: bool,
    /// Whether `Ctrl+Space` notification history cycling was requested (`runner.jump_to_next_notification()`).
    pub jump_notification: bool,
    /// Whether a tactical ping mode/drop was requested.
    pub ping_requested: bool,
    /// Whether the `Esc` / `F10` in-game pause menu was opened or closed by this key press.
    pub toggled_pause_menu: bool,
    /// Whether `Ctrl+S` Quick Save (`saves/quicksave.rws`) was triggered.
    pub quick_save: bool,
    /// Whether `Ctrl+N` Next Music Track was triggered.
    pub next_music_track: bool,
    /// Whether `Ctrl+Shift+I` Sandbox Invincible toggle was triggered.
    pub toggle_sandbox_invincible: bool,
    /// Whether `Ctrl+H` / `Ctrl+Shift+H` / `Esc` toggled HUD visibility.
    pub toggle_hide_ui: bool,
    /// Whether `Ctrl+Shift+Alt+S` (`Some(false)`) or `Ctrl+Shift+Alt+D` (`Some(true)`) screenshot was requested.
    pub capture_screenshot: Option<bool>,
}

/// Desktop RTS input state machine managing camera, selection, control groups, keybinds, and orders.
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent HUD overlay, chat, and build-menu visibility flags"
)]
#[derive(Clone, Debug)]
pub struct RtsInputController {
    /// Active 2D camera transform.
    pub camera: Camera2D,
    /// Local controlled player slot.
    pub local_player: PlayerId,
    /// Local controlled alliance team.
    pub local_team: TeamId,
    /// Customizable PC keybind profile with desktop RTS defaults.
    pub keybinds: KeybindConfig,
    /// Currently selected live unit handles.
    pub selected: BTreeSet<UnitId>,
    /// Currently hovered unit under pointer.
    pub hovered: Option<UnitId>,
    /// Active command mode (`Normal`, `AttackMove`, `BuildPlacement`, `NukeTarget`, etc.).
    pub mode: CommandMode,
    /// Optional Sandbox paused fog override (`Some(true)` = reveal all immediately while paused,
    /// `Some(false)` = enforce fog immediately while paused ignoring pending reveal, `None` = normal;
    /// `RC5443`).
    pub sandbox_fog_override: Option<bool>,
    /// Number of Patrol legs placed during the current Patrol targeting session.
    pub patrol_points_placed: u32,
    /// Ten control groups `0..=9` (`Ctrl+N` assign, `Shift+N` append, `N` recall, `2x N` center).
    pub control_groups: [Vec<UnitId>; 10],
    /// Four saved camera location bookmarks (`Ctrl+F5..F8` save, `Shift+F5..F8` recall).
    pub camera_bookmarks: [Option<[f32; 2]>; 4],
    /// Drag box-selection origin in world coordinates (`Some` while dragging).
    pub box_drag_start_world: Option<[f32; 2]>,
    /// Current drag box-selection endpoint in world coordinates.
    pub box_drag_end_world: Option<[f32; 2]>,
    /// Drag box-selection origin in logical screen pixels (for zoom-invariant drag thresholding).
    pub box_drag_start_screen: Option<[f32; 2]>,
    /// Right-mouse-button drag origin in world coordinates (`Some` while RMB held).
    pub rmb_drag_start_world: Option<[f32; 2]>,
    /// Current right-mouse-button drag endpoint in world coordinates.
    pub rmb_drag_end_world: Option<[f32; 2]>,
    /// Right-mouse-button drag origin in logical screen pixels (for zoom-invariant formation drags).
    pub rmb_drag_start_screen: Option<[f32; 2]>,
    /// Active Replay viewer context `Some((viewer_team, reveal_all))` (`None` outside Replay mode).
    pub replay_viewer: Option<(TeamId, bool)>,
    /// Tracks whether an `egui` `TextEdit` was focused on the previous frame (prevents `Escape`
    /// unfocus from leaking into `CancelOrClear` on the same frame).
    pub was_text_edit_focused: bool,
    /// Live RMB-drag line-formation preview target slots (when drag >= `1.5` tiles).
    pub formation_drag_preview: Option<Vec<Vec2Fx>>,
    /// Perpendicular facing angle (radians) for the active RMB-drag line formation preview.
    pub formation_drag_facing_rad: Option<f32>,
    /// Current build placement ghost preview when `mode == BuildPlacement(_)`.
    pub build_ghost: Option<BuildGhostPreview>,
    /// Drag-line build placement start position in world space (`Some` while dragging in `BuildPlacement`).
    pub build_drag_start_world: Option<[f32; 2]>,
    /// Drag-line build placement current end position in world space.
    pub build_drag_end_world: Option<[f32; 2]>,
    /// Live multi-structure preview slots generated along an active drag-line placement gesture.
    pub build_drag_ghosts: Vec<BuildGhostPreview>,
    /// Selected rally mode applied when issuing factory rallies (`Move`, `AttackMove`, `Patrol`).
    pub active_rally_mode: RallyMode,
    /// Active click-to-rebind capture target `(action, is_secondary)` inside the in-game `F1` modal.
    pub pending_rebind: Option<(KeyAction, bool)>,
    /// Visible per-unit waypoint chains (`Shift`-chained Move, Attack-Move, Patrol, Build, Repair, Reclaim).
    pub unit_waypoint_chains: BTreeMap<UnitId, Vec<WaypointNode>>,
    /// Follow-up targets queued for area Repair (`R`) / area Reclaim (`E`) once current task finishes.
    pub pending_area_orders: BTreeMap<UnitId, Vec<PendingAreaOrder>>,
    /// Per-builder tick guard preventing `tick_waypoints_and_area_orders` from popping and
    /// overwriting queued targets while a dispatched command is in flight across lockstep delay.
    area_order_inflight_until: BTreeMap<UnitId, rw_types::Tick>,
    /// Per-unit countdown guard preventing `advance_waypoints` from wiping newly recorded waypoints
    /// before pre-step / lockstep orders execute on `SimWorld` (`P2CU-057`).
    waypoint_inflight_ticks: BTreeMap<UnitId, u16>,
    /// Smart box-selection preference: prioritize combat units when box-selecting mixed squads (`UI-031`).
    pub smart_selection: bool,
    /// Show bottom-left selected-unit subgroup list (`UI-031`).
    pub show_selected_unit_list: bool,
    /// Show player chat log during Replay playback (`UI-031`).
    pub show_replay_chat: bool,
    /// Show zoomed-out strategic icons (`UI-031`).
    pub show_strategic_icons: bool,
    /// Set by `ClientApp` when an external in-game lifecycle modal (Named Save, In-Match Load,
    /// Leave Live Match) is active so RTS hotkeys and `Tab` focus behave identically (`P2CU-044`).
    pub external_modal_blocking: bool,
    /// Set for one frame when an external in-game lifecycle modal already consumed `Escape`
    /// so `draw_in_game_hud` never double-handles `Escape` on the same frame (`P2CU-044`).
    pub external_escape_consumed: bool,
    /// Active focused unit type when cycling mixed selections with `Tab` / `Shift+Tab`.
    pub active_subgroup_type: Option<UnitTypeId>,
    /// Monotonic order ID generator for `0 ms` optimistic move + `RefineRoute` binding.
    next_order_id: u64,
    /// Latest local order ID issued per unit so stale async Loop 4 refinements (e.g., arriving
    /// after `Alt+RightClick` / double-right-click `force_direct` or `Stop`) are strictly dropped.
    latest_order_by_unit: BTreeMap<UnitId, OrderId>,
    /// Units associated with each active ghost route order ID so overrides prune stale ghosts.
    ghost_route_units: BTreeMap<OrderId, Vec<UnitId>>,
    /// Last left-click timestamp, unit, and click streak (`1` single, `2` on-screen, `3` map-wide).
    last_left_click: Option<(f64, UnitId, u8)>,
    /// Time and logical screen position of the last ground order.
    last_right_click: Option<(f64, [f32; 2])>,
    /// Desktop input time at button down, independent of simulation speed.
    rmb_press_secs: Option<f64>,
    pub(crate) ui_scale: f32,
    /// Per-group last recall timestamp (integer milliseconds) for strict `< 700 ms` double-tap
    /// camera centering.
    last_group_tap_ms: [Option<i64>; 10],
    /// Selection history shared by the nearest-unit keyboard actions.
    cycle_visits: BTreeSet<UnitId>,
    /// Last recorded tactical alert/ping world location for `Ctrl+Space` jump-to-event.
    pub last_event_world_pos: Option<[f32; 2]>,
    /// Single-player / sandbox simulation speed multiplier (`+` / `-`).
    pub game_speed_multiplier: f32,
    /// Active timed Smart-Pathing ghost flank routes.
    pub active_ghost_routes: Vec<TimedGhostRoute>,
    /// Active team pings.
    pub pings: Vec<TeamPing>,
    /// Active tactical HUD toast.
    pub toast: Option<TacticalToast>,
    /// Whether `F3` Mod & Perf Profiler Overlay is currently visible.
    pub show_profiler_overlay: bool,
    /// Whether `F1` Cyberpunk Keybinds Cheat-Sheet Overlay is currently visible.
    pub show_keybinds_overlay: bool,
    /// Whether the `Esc` / `F10` In-Game Pause Menu overlay is currently open.
    pub show_pause_menu: bool,
    /// Whether the Pause Menu `"Surrender"` confirmation dialog is currently open.
    pub confirm_surrender_modal: bool,
    /// When `true`, closing the `F1` Keybinds overlay returns cleanly to the Pause Menu.
    pub return_to_pause_after_keybinds: bool,
    /// Whether the in-game quick Settings modal (opened from the Pause Menu) is visible.
    pub show_in_game_settings: bool,
    /// Whether the Pause Menu Players List sub-panel is currently open.
    pub show_players_panel: bool,
    /// Whether the in-game Help / Unit Encyclopedia modal is currently open.
    pub show_help_modal: bool,
    /// Search query inside the in-game Help / Unit Encyclopedia modal.
    pub help_search_query: String,
    /// Active category filter inside the in-game Help / Unit Encyclopedia modal.
    pub help_category: UnitEncyclopediaCategory,
    /// Selected unit prototype inside the in-game Help / Unit Encyclopedia modal.
    pub help_selected_unit: Option<UnitTypeId>,
    /// Whether persistent Hide UI mode (`Ctrl+Shift+H` or Pause -> Hide Interface) is active.
    pub hide_ui: bool,
    /// Whether temporary Hide UI mode (`Ctrl+H`) is active (RW 3.0s auto-restore timer).
    pub hide_ui_temp: bool,
    /// Remaining seconds before temporary Hide UI (`Ctrl+H`) auto-restores (`3.0s` = `180`t).
    pub hide_ui_temp_remaining_secs: f32,
    /// Whether the 11-type Tactical Ping selector palette is currently open.
    pub show_ping_palette: bool,
    /// Active Modular Spider slot index (`0..6`) selected in the Right Sidebar.
    pub selected_modular_slot: u8,
    /// Fixed caster and socket for an explicitly selected Blink card.
    pub blink_binding: Option<(UnitId, u8)>,
    /// Active tab on the Post-Match Victory / Defeat screen (`Summary` or one of 4 charts).
    pub outcome_tab: OutcomeViewTab,
    /// Post-Match chart scale mode (`false` = Absolute, `true` = Relative `%`).
    pub outcome_relative: bool,
    /// Post-Match chart grouping (`false` = Players, `true` = Teams).
    pub outcome_group_by_team: bool,
    /// Active category tab in the Sandbox Editor right-hand panel.
    pub sandbox_tab: SandboxCategoryTab,
    /// Active Sandbox invincible-units toggle state (`Ctrl+Shift+I`).
    pub sandbox_invincible: bool,
    /// Synced desktop mouse orders mode (`ClientSettings::mouse_orders`).
    pub mouse_orders: MouseOrdersMode,
    /// Synced desktop mouse build placement mode (`ClientSettings::mouse_placement`).
    pub mouse_placement: MousePlacementMode,
    /// Synced quick-rally preference (`ClientSettings::quick_rally`).
    pub quick_rally: bool,
    /// Synced double-right-click attack-move preference (`ClientSettings::double_click_attack_move`).
    pub double_click_attack_move: bool,
    /// Enable the optional six-stance keyboard action.
    pub enable_stance_cycle_hotkey: bool,
    /// Synced keyboard/wheel scroll speed multiplier (`0.2..=4.0`).
    pub scroll_speed: f32,
    /// Synced screen-edge mouse scroll speed multiplier (`0.0..=4.0`).
    pub edge_scroll_speed: f32,
    /// Synced live FPS HUD pill visibility (`ClientSettings::show_fps`).
    pub show_fps: bool,
    /// Synced War Log feed visibility (`ClientSettings::show_war_log`).
    pub show_war_log: bool,
    /// Synced in-game player chat visibility (`ClientSettings::show_player_chat`).
    pub show_player_chat: bool,
    /// Synced battlefield map ping visibility (`ClientSettings::show_map_pings_on_battlefield`).
    pub show_map_pings_on_battlefield: bool,
    /// Synced minimap ping visibility (`ClientSettings::show_map_pings_on_minimap`).
    pub show_map_pings_on_minimap: bool,
    /// Synced minimap ally/enemy color mode (`ClientSettings::minimap_ally_colors`).
    pub minimap_ally_colors: bool,
    /// Saved `runner.paused` state prior to opening `F1` Keybinds so closing `F1` restores pause cleanly.
    pub pause_before_keybinds: Option<bool>,
    /// Saved `runner.paused` state prior to opening the `Esc` Pause Menu so opening F1 / resuming
    /// restores manual pause state cleanly.
    pub pause_before_menu: Option<bool>,
    /// Transient feedback message displayed inside the `F1` Keybinds overlay after a rebind
    /// conflict swap or reserved `0..9` digit rejection.
    pub rebind_status_msg: Option<String>,
    /// Active tab (`Build` vs `Produce` vs `Abilities`) for dual-capability builders/fabricators.
    pub build_grid_tab: BuildGridTab,
    /// Current zero-based page in the paginated build/production command card.
    pub build_grid_page: usize,
    /// Last focused `(unit_type, tab)` tracked to auto-reset `build_grid_page` on context switches.
    pub last_build_grid_key: Option<(UnitTypeId, BuildGridTab)>,
    /// Whether allied players on the same `TeamId` share unit selection & command control.
    pub shared_control: bool,
    /// Explicit read-only observer override for 0-human AI-vs-AI Skirmish matches (where
    /// `local_player` points at an AI slot rather than [`rw_types::PlayerControl::Observer`]).
    pub observer_override: bool,
    /// Pan keys temporarily suppressed until release because they just fired a selection order
    /// (works dynamically for both `RW Arrows` and `WASD Camera` presets plus custom rebinds!).
    pub suppressed_pan_keys: BTreeSet<KeyCode>,
    /// Whether the `Enter` / `T` / `Shift+Enter` / `Y` in-game tactical chat input bar is active.
    pub chat_open: bool,
    /// `true` for Team Chat (`[TEAM]`), `false` for All Chat (`[ALL]`).
    pub chat_team_only: bool,
    /// Current text typed into the in-game chat bar.
    pub chat_draft: String,
    /// Recent submitted tactical chat messages.
    pub chat_log: Vec<ChatEntry>,
}

impl RtsInputController {
    /// Initializes a new [`RtsInputController`] centered on `start_center` with RW PC defaults.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn new(local_player: PlayerId, local_team: TeamId, start_center: [f32; 2]) -> Self {
        Self {
            camera: Camera2D::new(start_center, 22.0),
            local_player,
            local_team,
            keybinds: KeybindConfig::rusted_warfare_defaults(),
            selected: BTreeSet::new(),
            hovered: None,
            mode: CommandMode::Normal,
            sandbox_fog_override: None,
            patrol_points_placed: 0,
            control_groups: std::array::from_fn(|_| Vec::new()),
            camera_bookmarks: [None; 4],
            box_drag_start_world: None,
            box_drag_end_world: None,
            box_drag_start_screen: None,
            rmb_drag_start_world: None,
            rmb_drag_end_world: None,
            rmb_drag_start_screen: None,
            replay_viewer: None,
            was_text_edit_focused: false,
            formation_drag_preview: None,
            formation_drag_facing_rad: None,
            build_ghost: None,
            build_drag_start_world: None,
            build_drag_end_world: None,
            build_drag_ghosts: Vec::new(),
            active_rally_mode: RallyMode::Move,
            pending_rebind: None,
            unit_waypoint_chains: BTreeMap::new(),
            pending_area_orders: BTreeMap::new(),
            area_order_inflight_until: BTreeMap::new(),
            waypoint_inflight_ticks: BTreeMap::new(),
            smart_selection: true,
            show_selected_unit_list: true,
            show_replay_chat: true,
            show_strategic_icons: true,
            external_modal_blocking: false,
            external_escape_consumed: false,
            active_subgroup_type: None,
            next_order_id: 1,
            latest_order_by_unit: BTreeMap::new(),
            ghost_route_units: BTreeMap::new(),
            last_left_click: None,
            last_right_click: None,
            rmb_press_secs: None,
            ui_scale: 1.0,
            last_group_tap_ms: [None; 10],
            cycle_visits: BTreeSet::new(),
            last_event_world_pos: None,
            game_speed_multiplier: 1.0,
            active_ghost_routes: Vec::new(),
            pings: Vec::new(),
            toast: None,
            show_profiler_overlay: false,
            show_keybinds_overlay: false,
            show_pause_menu: false,
            confirm_surrender_modal: false,
            return_to_pause_after_keybinds: false,
            show_in_game_settings: false,
            show_players_panel: false,
            show_help_modal: false,
            help_search_query: String::new(),
            help_category: UnitEncyclopediaCategory::All,
            help_selected_unit: None,
            hide_ui: false,
            hide_ui_temp: false,
            hide_ui_temp_remaining_secs: 0.0,
            show_ping_palette: false,
            selected_modular_slot: 0,
            blink_binding: None,
            outcome_tab: OutcomeViewTab::Summary,
            outcome_relative: false,
            outcome_group_by_team: false,
            sandbox_tab: SandboxCategoryTab::All,
            sandbox_invincible: false,
            mouse_orders: MouseOrdersMode::Auto,
            mouse_placement: MousePlacementMode::LeftApplyRightCancel,
            quick_rally: true,
            double_click_attack_move: true,
            enable_stance_cycle_hotkey: false,
            scroll_speed: 1.0,
            edge_scroll_speed: 1.0,
            show_fps: false,
            show_war_log: true,
            show_player_chat: true,
            show_map_pings_on_battlefield: true,
            show_map_pings_on_minimap: true,
            minimap_ally_colors: true,
            pause_before_keybinds: None,
            pause_before_menu: None,
            rebind_status_msg: None,
            build_grid_tab: BuildGridTab::Build,
            build_grid_page: 0,
            last_build_grid_key: None,
            shared_control: false,
            observer_override: false,
            suppressed_pan_keys: BTreeSet::new(),
            chat_open: false,
            chat_team_only: false,
            chat_draft: String::new(),
            chat_log: Vec::new(),
        }
    }

    /// Synchronizes desktop UI, mouse, and camera preferences from [`crate::state::ClientSettings`].
    pub fn sync_from_settings(&mut self, settings: &crate::state::ClientSettings) {
        self.mouse_orders = settings.mouse_orders;
        self.mouse_placement = settings.mouse_placement;
        self.quick_rally = settings.quick_rally;
        self.double_click_attack_move = settings.double_click_attack_move;
        self.ui_scale = settings.ui_scale_factor();
        self.enable_stance_cycle_hotkey = settings.enable_stance_cycle_hotkey;
        self.scroll_speed = settings.scroll_speed.clamp(0.2, 4.0);
        self.edge_scroll_speed = settings.edge_scroll_speed.clamp(0.0, 4.0);
        self.show_fps = settings.show_fps;
        self.show_war_log = settings.show_war_log;
        self.show_player_chat = settings.show_player_chat;
        self.show_map_pings_on_battlefield = settings.show_map_pings_on_battlefield;
        self.show_map_pings_on_minimap = settings.show_map_pings_on_minimap;
        self.minimap_ally_colors = settings.minimap_ally_colors;
        self.smart_selection = settings.smart_selection;
        self.show_selected_unit_list = settings.show_selected_unit_list;
        self.show_replay_chat = settings.show_replay_chat;
        self.show_strategic_icons = settings.show_strategic_icons;
        self.camera.strategic_zoom_threshold = if settings.show_strategic_icons {
            rw_render::DEFAULT_STRATEGIC_ZOOM_THRESHOLD
        } else {
            0.0
        };
    }

    /// Returns `true` when either persistent or temporary Hide UI mode is active.
    #[must_use]
    pub const fn is_ui_hidden(&self) -> bool {
        self.hide_ui || self.hide_ui_temp
    }

    /// Pans the camera smoothly by `world_delta` and clamps inside map bounds.
    pub fn pan_camera(&mut self, world_delta: [f32; 2], map_width: f32, map_height: f32) {
        self.camera.center[0] =
            (self.camera.center[0] + world_delta[0]).clamp(0.0, map_width.max(1.0));
        self.camera.center[1] =
            (self.camera.center[1] + world_delta[1]).clamp(0.0, map_height.max(1.0));
    }

    /// Pans the camera from directional key states (`WASD` and/or `Arrow` keys).
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn pan_with_held_keys(
        &mut self,
        up: bool,
        down: bool,
        left: bool,
        right: bool,
        dt_secs: f32,
        map_width: f32,
        map_height: f32,
    ) {
        let speed_mult = if self.scroll_speed.is_finite() {
            self.scroll_speed.clamp(0.2, 4.0)
        } else {
            1.0
        };
        let dt = if dt_secs.is_finite() {
            dt_secs.clamp(0.0, 0.05)
        } else {
            0.0
        };
        if dt <= 0.0 {
            return;
        }
        let pan_speed = (480.0 * speed_mult / self.camera.safe_zoom()) * dt;
        let mut dx = 0.0_f32;
        let mut dy = 0.0_f32;
        if up {
            dy -= 1.0;
        }
        if down {
            dy += 1.0;
        }
        if left {
            dx -= 1.0;
        }
        if right {
            dx += 1.0;
        }
        let mag = dx.hypot(dy);
        if mag > 0.0 {
            let scale = pan_speed / mag;
            self.pan_camera([dx * scale, dy * scale], map_width, map_height);
        }
    }

    /// Smoothly zooms the camera toward `scroll_steps` (positive = zoom in, negative = zoom out
    /// all the way into Strategic Zoom).
    pub fn zoom_camera(&mut self, scroll_steps: f32) {
        let factor = 1.14_f32.powf(scroll_steps);
        self.camera.zoom = (self.camera.zoom * factor).clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM);
    }

    /// Smoothly zooms the camera toward `scroll_steps` anchored at `battlefield_screen_pos`
    /// inside `battlefield_viewport`, keeping the world tile under the cursor pinned in place.
    pub fn zoom_camera_at_screen_pos(
        &mut self,
        scroll_steps: f32,
        battlefield_screen_pos: [f32; 2],
        battlefield_viewport: [f32; 2],
        map_width: f32,
        map_height: f32,
    ) {
        let before = self
            .camera
            .screen_to_world(battlefield_screen_pos, battlefield_viewport);
        self.zoom_camera(scroll_steps);
        let after = self
            .camera
            .screen_to_world(battlefield_screen_pos, battlefield_viewport);
        let dx = before[0] - after[0];
        let dy = before[1] - after[1];
        if dx.is_finite() && dy.is_finite() && (dx.abs() > 1e-5 || dy.abs() > 1e-5) {
            self.pan_camera([dx, dy], map_width, map_height);
        }
    }

    /// Applies keyboard zoom (`PageUp`/`]` in, `PageDown`/`[` out) smoothly over `dt_secs`.
    pub fn zoom_with_keys(&mut self, zoom_in: bool, zoom_out: bool, dt_secs: f32) {
        let dt = dt_secs.clamp(0.001, 0.05);
        let step = 12.0 * dt;
        if zoom_in && !zoom_out {
            self.zoom_camera(step);
        } else if zoom_out && !zoom_in {
            self.zoom_camera(-step);
        }
    }

    /// Jumps the camera directly to a world position (used by minimap click/drag & double-tap group).
    pub fn jump_camera_to(&mut self, world_pos: [f32; 2], map_width: f32, map_height: f32) {
        self.camera.center[0] = world_pos[0].clamp(0.0, map_width.max(1.0));
        self.camera.center[1] = world_pos[1].clamp(0.0, map_height.max(1.0));
    }

    /// Records the latest tactical alert/event coordinate for `Space` jump-to-event.
    pub const fn record_tactical_event(&mut self, world_pos: [f32; 2]) {
        self.last_event_world_pos = Some(world_pos);
    }

    /// Steps the single-player / sandbox simulation speed preset up or down (`+` / `-`).
    pub fn step_game_speed(&mut self, delta_steps: i8) -> f32 {
        let cur_idx = GAME_SPEED_PRESETS
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (*a - self.game_speed_multiplier).abs();
                let db = (*b - self.game_speed_multiplier).abs();
                da.total_cmp(&db)
            })
            .map_or(1, |(i, _)| i);
        let next_idx = match delta_steps.cmp(&0) {
            std::cmp::Ordering::Greater => (cur_idx + 1).min(GAME_SPEED_PRESETS.len() - 1),
            std::cmp::Ordering::Less => cur_idx.saturating_sub(1),
            std::cmp::Ordering::Equal => cur_idx,
        };
        let next = GAME_SPEED_PRESETS[next_idx];
        self.game_speed_multiplier = next;
        self.toast = Some(TacticalToast {
            text: format!("Game speed: {next:.1}x"),
            is_smart_flank: true,
            ttl_secs: 2.0,
        });
        next
    }

    /// Removes dead, embarked, or non-controllable/fog-hidden units from active selection,
    /// prunes dead/non-friendly entries from control groups, and cleans up stale waypoints/caches.
    pub fn prune_dead_units(&mut self, world: &SimWorld) {
        let local_player = self.local_player;
        let local_team = self.local_team;
        let shared_control = self.shared_control;
        let observer_override = self.observer_override;
        let replay_viewer = self.replay_viewer;
        let local_is_observer = self.is_local_observer(world);
        self.selected.retain(|&id| {
            world.unit(id).is_some_and(|u| {
                if u.is_embarked() {
                    return false;
                }
                if local_is_observer {
                    return true;
                }
                if let Some((viewer_team, reveal_all)) = replay_viewer {
                    is_unit_visible_to_viewer(world, u, viewer_team, None, reveal_all, false)
                } else {
                    belongs_to_local_control_for(
                        world,
                        local_player,
                        local_team,
                        shared_control,
                        observer_override,
                        u,
                    )
                }
            })
        });
        for group in &mut self.control_groups {
            group.retain(|&id| {
                world.unit(id).is_some_and(|u| {
                    belongs_to_local_control_for(
                        world,
                        local_player,
                        local_team,
                        shared_control,
                        observer_override,
                        u,
                    )
                })
            });
        }
        self.unit_waypoint_chains
            .retain(|&id, _| world.unit(id).is_some());
        self.pending_area_orders
            .retain(|&id, _| world.unit(id).is_some());
        self.area_order_inflight_until
            .retain(|&id, _| world.unit(id).is_some());
        self.waypoint_inflight_ticks
            .retain(|&id, _| world.unit(id).is_some());
        self.latest_order_by_unit
            .retain(|&id, _| world.unit(id).is_some());
        self.cycle_visits.retain(|&id| world.unit(id).is_some());
        // P2CU-059: Prune dead/unselected `blink_binding` or clear whenever leaving `AbilityTarget`.
        if let Some((owner, _slot)) = self.blink_binding
            && (!matches!(self.mode, CommandMode::AbilityTarget(_))
                || world.unit(owner).is_none()
                || !self.selected.contains(&owner))
        {
            self.blink_binding = None;
        }
        if let Some(sub) = self.active_subgroup_type
            && !self
                .selected
                .iter()
                .any(|&id| world.unit(id).is_some_and(|u| u.unit_type == sub))
        {
            self.active_subgroup_type = self
                .selected
                .iter()
                .next()
                .and_then(|&id| world.unit(id).map(|u| u.unit_type));
        }
        if let Some(h) = self.hovered
            && world.unit(h).is_none()
        {
            self.hovered = None;
        }
    }

    /// Advances visible waypoint chains (pruning completed front nodes) and dispatches any queued
    /// area-repair / area-reclaim follow-up orders once a builder becomes idle.
    pub fn tick_waypoints_and_area_orders(&mut self, world: &SimWorld) -> Vec<SimCommand> {
        let mut cmds = Vec::new();
        self.advance_waypoints(world);
        let cur_tick = world.tick();
        let inflight_ticks = u64::from(rw_types::DEFAULT_INPUT_DELAY_TICKS).saturating_add(4);
        // Dispatch next queued area-repair or area-reclaim target for idle builders
        let builder_ids: Vec<UnitId> = self.pending_area_orders.keys().copied().collect();
        for bid in builder_ids {
            let Some(u) = world.unit(bid) else {
                self.pending_area_orders.remove(&bid);
                self.area_order_inflight_until.remove(&bid);
                continue;
            };
            if !self.belongs_to_local_control(world, u) {
                self.pending_area_orders.remove(&bid);
                self.area_order_inflight_until.remove(&bid);
                continue;
            }
            if !matches!(u.order, UnitOrder::Idle) {
                // Builder picked up its dispatched order; clear any in-flight guard immediately.
                self.area_order_inflight_until.remove(&bid);
                continue;
            }
            if self
                .area_order_inflight_until
                .get(&bid)
                .is_some_and(|&until| cur_tick < until)
            {
                // Previous area-order command is still in flight across MP lockstep delay.
                continue;
            }
            let Some(queue) = self.pending_area_orders.get_mut(&bid) else {
                continue;
            };
            let mut dispatched = false;
            while let Some(next_order) = queue.first().copied() {
                queue.remove(0);
                match next_order {
                    PendingAreaOrder::Repair(target) => {
                        if let Some(t) = world.unit(target)
                            && t.team == self.local_team
                            && (t.under_construction || t.hp < t.max_hp)
                        {
                            cmds.push(SimCommand::Player {
                                player: self.local_player,
                                command: PlayerCommand::Repair {
                                    builders: vec![bid],
                                    target,
                                },
                            });
                            dispatched = true;
                            break;
                        }
                    }
                    PendingAreaOrder::Wreck(id) => {
                        if let Some(wreck) = world.wrecks().get(id)
                            && wreck.remaining_credits > 0
                        {
                            cmds.push(SimCommand::Player {
                                player: self.local_player,
                                command: PlayerCommand::ReclaimTarget {
                                    builders: vec![bid],
                                    target_wreck: Some(id),
                                    target_unit: None,
                                    queued: false,
                                },
                            });
                            dispatched = true;
                            break;
                        }
                    }
                    PendingAreaOrder::Reclaim(point) => {
                        let still_has_wreck = world.wrecks().dense_slice().iter().any(|w| {
                            if w.remaining_credits <= 0 {
                                return false;
                            }
                            let dx = w.pos.x.to_f32() - point.x.to_f32();
                            let dy = w.pos.y.to_f32() - point.y.to_f32();
                            dx * dx + dy * dy <= 2.25
                        });
                        if still_has_wreck {
                            cmds.push(SimCommand::Player {
                                player: self.local_player,
                                command: PlayerCommand::Reclaim {
                                    builders: vec![bid],
                                    point,
                                },
                            });
                            dispatched = true;
                            break;
                        }
                    }
                }
            }
            if dispatched {
                self.area_order_inflight_until
                    .insert(bid, cur_tick.advancing(inflight_ticks));
            }
            if queue.is_empty() {
                self.pending_area_orders.remove(&bid);
            }
        }
        cmds
    }

    fn advance_waypoints(&mut self, world: &SimWorld) {
        let mut finished_chains = Vec::new();

        for (&uid, chain) in &mut self.unit_waypoint_chains {
            let Some(u) = world.unit(uid) else {
                finished_chains.push(uid);
                continue;
            };
            if !matches!(u.order, UnitOrder::Idle) {
                self.waypoint_inflight_ticks.remove(&uid);
            }
            let inflight = match self.waypoint_inflight_ticks.get_mut(&uid) {
                Some(rem) if *rem > 0 => {
                    *rem = rem.saturating_sub(1);
                    true
                }
                _ => {
                    self.waypoint_inflight_ticks.remove(&uid);
                    false
                }
            };
            while let Some(front) = chain.first() {
                let dx = u.pos.x.to_f32() - front.pos.x.to_f32();
                let dy = u.pos.y.to_f32() - front.pos.y.to_f32();
                let arrived = match front.kind {
                    WaypointKind::Patrol => false,
                    WaypointKind::Repair | WaypointKind::Reclaim | WaypointKind::Build => {
                        !inflight
                            && matches!(u.order, UnitOrder::Idle)
                            && (dx * dx + dy * dy) <= 16.0
                    }
                    WaypointKind::Move | WaypointKind::AttackMove => (dx * dx + dy * dy) <= 1.44,
                };
                if arrived {
                    chain.remove(0);
                } else {
                    break;
                }
            }
            if !inflight
                && matches!(u.order, UnitOrder::Idle)
                && self.pending_area_orders.get(&uid).is_none_or(Vec::is_empty)
            {
                chain.clear();
            }
            if chain.is_empty() {
                finished_chains.push(uid);
            }
        }
        for uid in finished_chains {
            self.unit_waypoint_chains.remove(&uid);
            self.waypoint_inflight_ticks.remove(&uid);
        }
    }

    /// Advances visual lifetimes on ghost routes, pings, chat log, and tactical toasts.
    pub fn tick_timers(&mut self, dt_secs: f32) {
        for gr in &mut self.active_ghost_routes {
            gr.ttl_secs -= dt_secs;
        }
        self.active_ghost_routes.retain(|g| g.ttl_secs > 0.0);
        if self.active_ghost_routes.len() > MAX_ACTIVE_GHOST_ROUTES {
            let excess = self.active_ghost_routes.len() - MAX_ACTIVE_GHOST_ROUTES;
            self.active_ghost_routes.drain(0..excess);
        }
        let live_ghost_orders: BTreeSet<OrderId> = self
            .active_ghost_routes
            .iter()
            .map(|g| g.order_id)
            .collect();
        self.ghost_route_units
            .retain(|oid, _| live_ghost_orders.contains(oid));

        for ping in &mut self.pings {
            ping.ttl_secs -= dt_secs;
        }
        self.pings.retain(|p| p.ttl_secs > 0.0);
        if self.pings.len() > MAX_TEAM_PINGS {
            let excess = self.pings.len() - MAX_TEAM_PINGS;
            self.pings.drain(0..excess);
        }

        for entry in &mut self.chat_log {
            entry.ttl_secs -= dt_secs;
        }
        self.chat_log.retain(|c| c.ttl_secs > 0.0);

        if let Some(t) = &mut self.toast {
            t.ttl_secs -= dt_secs;
            if t.ttl_secs <= 0.0 {
                self.toast = None;
            }
        }

        if self.hide_ui_temp {
            self.hide_ui_temp_remaining_secs -= dt_secs;
            if self.hide_ui_temp_remaining_secs <= 0.0 {
                self.hide_ui_temp = false;
                self.hide_ui_temp_remaining_secs = 0.0;
            }
        }
    }

    /// Submits the current [`Self::chat_draft`] into [`Self::chat_log`] and closes the chat input.
    pub fn submit_chat_draft(&mut self, sender: &str) -> Option<ChatEntry> {
        let trimmed = self.chat_draft.trim().to_owned();
        self.chat_draft.clear();
        self.chat_open = false;
        if trimmed.is_empty() {
            return None;
        }
        Some(self.push_chat_message(sender, trimmed))
    }

    /// Appends an incoming or local tactical chat entry into [`Self::chat_log`], keeping the
    /// latest `8` lines visible on the HUD.
    pub fn push_chat_message(
        &mut self,
        sender: impl Into<String>,
        text: impl Into<String>,
    ) -> ChatEntry {
        let entry = ChatEntry {
            sender: sender.into(),
            text: text.into(),
            ttl_secs: 12.0,
        };
        self.chat_log.push(entry.clone());
        if self.chat_log.len() > 8 {
            let overflow = self.chat_log.len() - 8;
            self.chat_log.drain(0..overflow);
        }
        entry
    }

    /// Returns the active drag selection box `[min_x, min_y, max_x, max_y]` in world space.
    #[must_use]
    pub fn selection_box_world(&self) -> Option<[f32; 4]> {
        let a = self.box_drag_start_world?;
        let b = self.box_drag_end_world?;
        Some([
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[0].max(b[0]),
            a[1].max(b[1]),
        ])
    }

    /// Sets the explicit read-only observer override (used for 0-human AI-vs-AI skirmishes where
    /// `local_player` is an AI slot rather than [`rw_types::PlayerControl::Observer`]).
    pub fn set_observer_override(&mut self, enabled: bool) {
        self.observer_override = enabled;
    }

    /// Returns `true` when [`Self::observer_override`] is active OR [`Self::local_player`] is
    /// configured as a read-only [`rw_types::PlayerControl::Observer`] in `world.config().players`.
    #[must_use]
    pub fn is_local_observer(&self, world: &SimWorld) -> bool {
        self.observer_override
            || world.config().players.iter().any(|slot| {
                slot.id == self.local_player && slot.control == rw_types::PlayerControl::Observer
            })
    }

    /// Returns `true` if `u` belongs to the local commander's controllable team/owner
    /// (allowing embarked units so control groups preserve passengers while inside transports).
    #[must_use]
    pub fn belongs_to_local_control(&self, world: &SimWorld, u: &UnitState) -> bool {
        belongs_to_local_control_for(
            world,
            self.local_player,
            self.local_team,
            self.shared_control,
            self.observer_override,
            u,
        )
    }

    /// Returns `true` if the local commander is permitted to select and command `u`.
    ///
    /// Honors [`Self::shared_control`]: when disabled in multi-player allied matches sharing one
    /// [`TeamId`], restricts control to units owned by [`Self::local_player`]; when enabled (or
    /// when solo on the team), allows full team control. Always returns `false` for `Observer`s.
    #[must_use]
    pub fn can_control_unit(&self, world: &SimWorld, u: &UnitState) -> bool {
        if u.is_embarked() {
            return false;
        }
        self.belongs_to_local_control(world, u)
    }

    /// Resolves `(is_omni, suppress_sim_reveal_all)` honoring Replay observer, paused Sandbox fog
    /// toggles, and explicit omniscience.
    ///
    /// Never returns `is_omni = true` merely because `FogMode::None` — cloaked/stealth enemies
    /// without a detector remain hidden and unpickable unless explicit omniscience is active.
    #[must_use]
    pub fn effective_fog_flags(&self, world: &SimWorld) -> (bool, bool) {
        if let Some((_, replay_reveal)) = self.replay_viewer {
            return (replay_reveal, false);
        }
        match self.sandbox_fog_override {
            Some(true) => (true, false),
            Some(false) => (false, true),
            None => (
                self.is_local_observer(world)
                    || world.fog().is_explicit_reveal_all(self.local_team),
                false,
            ),
        }
    }

    /// Returns the active viewer [`PlayerId`] for per-player isolated fog evaluation,
    /// or `None` in Replay, Observer, or cross-team Sandbox inspection modes.
    #[must_use]
    pub fn active_viewer_player(&self, world: &SimWorld) -> Option<PlayerId> {
        if self.replay_viewer.is_some() || self.is_local_observer(world) {
            return None;
        }
        let player_matches_team = world
            .config()
            .players
            .iter()
            .find(|p| p.id == self.local_player)
            .is_none_or(|p| p.team == self.local_team);
        player_matches_team.then_some(self.local_player)
    }

    /// Returns the camera's zoom multiplier relative to nominal `20 px/tile` (`1.0`).
    #[must_use]
    pub fn cursor_zoom_scale(&self) -> f32 {
        let z = self.camera.zoom / PICK_PX_PER_TILE;
        if z.is_finite() && z > 0.0 {
            z.max(0.05)
        } else {
            1.0
        }
    }

    #[must_use]
    fn find_enemy_at_world(&self, world: &SimWorld, world_pos: [f32; 2]) -> Option<EnemyPick> {
        let (is_omni, suppress_reveal) = self.effective_fog_flags(world);
        pick_enemy_for_player(
            world,
            world_pos,
            self.local_team,
            self.active_viewer_player(world),
            is_omni,
            suppress_reveal,
            self.cursor_zoom_scale(),
        )
    }

    #[must_use]
    fn find_friendly_unit_at_world(&self, world: &SimWorld, world_pos: [f32; 2]) -> Option<UnitId> {
        let (is_omni, suppress_reveal) = self.effective_fog_flags(world);
        find_visible_unit_at_world_for_player(
            world,
            world_pos,
            self.local_team,
            self.active_viewer_player(world),
            is_omni,
            suppress_reveal,
            Some(self.local_team),
            self.cursor_zoom_scale(),
            Some(&self.selected),
        )
    }

    #[must_use]
    fn find_visible_unit_at_world(&self, world: &SimWorld, world_pos: [f32; 2]) -> Option<UnitId> {
        let (is_omni, suppress_reveal) = self.effective_fog_flags(world);
        let viewer_team = self.replay_viewer.map_or(self.local_team, |(t, _)| t);
        find_visible_unit_at_world_for_player(
            world,
            world_pos,
            viewer_team,
            self.active_viewer_player(world),
            is_omni,
            suppress_reveal,
            None,
            self.cursor_zoom_scale(),
            Some(&self.selected),
        )
    }

    /// matches).
    #[must_use]
    pub fn can_select_unit(&self, world: &SimWorld, u: &UnitState) -> bool {
        if u.is_embarked() {
            return false;
        }
        if self.is_local_observer(world) {
            return true;
        }
        if let Some((viewer, reveal_all)) = self.replay_viewer {
            return is_unit_visible_to_viewer(world, u, viewer, None, reveal_all, false);
        }
        if !self.can_control_unit(world, u) {
            return false;
        }
        if !world.shares_fog_with_allies() && u.owner != self.local_player {
            let (is_omni, suppress_reveal) = self.effective_fog_flags(world);
            return is_unit_visible_to_viewer(
                world,
                u,
                self.local_team,
                self.active_viewer_player(world),
                is_omni,
                suppress_reveal,
            );
        }
        true
    }

    /// Handles a left-click in world space, supporting:
    /// - Single select
    /// - **`Shift + Click`** add/remove toggle (never triggers multi-click select-all)
    /// - **`Ctrl + Click`** select all same unit type across the entire map
    /// - **Double-click** select all same unit type visible on screen
    /// - **Triple-click** select all same unit type across the entire map
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn left_click_select_with_mods(
        &mut self,
        world: &SimWorld,
        world_pos: [f32; 2],
        viewport: [f32; 2],
        shift_held: bool,
        ctrl_held: bool,
        now_secs: f64,
        audio: &mut SynthAudioEngine,
    ) {
        let picked = find_selectable_unit_at_world(self, world, world_pos);
        let Some(unit_id) = picked else {
            if !shift_held {
                self.selected.clear();
                self.active_subgroup_type = None;
                self.build_grid_page = 0;
            }
            self.last_left_click = None;
            return;
        };
        self.build_grid_page = 0;

        if ctrl_held {
            // Ctrl+LMB -> select ALL selectable same-team units of the same type across the entire map!
            if let Some(clicked_unit) = world.unit(unit_id) {
                let target_type = clicked_unit.unit_type;
                let target_team = clicked_unit.team;
                if !shift_held {
                    self.selected.clear();
                }
                for u in world.units().dense_slice() {
                    if self.can_select_unit(world, u)
                        && u.unit_type == target_type
                        && u.team == target_team
                    {
                        self.selected.insert(u.id);
                    }
                }
                self.active_subgroup_type = Some(target_type);
            }
            self.last_left_click = Some((now_secs, unit_id, 3));
            audio.trigger(SfxCue::UnitSelect);
            return;
        }

        // Shift+LMB strictly toggles membership and NEVER advances double/triple-click streak!
        if shift_held {
            if self.selected.remove(&unit_id) {
                let removed_type = world.unit(unit_id).map(|u| u.unit_type);
                if self.selected.is_empty() {
                    self.active_subgroup_type = None;
                } else if self.active_subgroup_type == removed_type
                    && !self
                        .selected
                        .iter()
                        .any(|&id| world.unit(id).map(|u| u.unit_type) == removed_type)
                {
                    self.active_subgroup_type =
                        self.selection_subgroups(world).first().map(|(ty, _)| *ty);
                }
            } else {
                self.selected.insert(unit_id);
                self.active_subgroup_type = world.unit(unit_id).map(|u| u.unit_type);
            }
            self.last_left_click = None;
            audio.trigger(SfxCue::UnitSelect);
            return;
        }

        let next_streak = match self.last_left_click {
            Some((t, prev_id, prev_streak))
                if prev_id == unit_id && (now_secs - t) <= MULTI_CLICK_WINDOW_SECS =>
            {
                if prev_streak >= 3 { 1 } else { prev_streak + 1 }
            }
            _ => 1,
        };

        match next_streak {
            2 => {
                // Double-click -> select all selectable units of same type & team visible on screen
                if let Some(clicked_unit) = world.unit(unit_id) {
                    let target_type = clicked_unit.unit_type;
                    let target_team = clicked_unit.team;
                    let bounds = self.camera.visible_world_bounds(viewport);
                    self.selected.clear();
                    for u in world.units().dense_slice() {
                        if self.can_select_unit(world, u)
                            && u.unit_type == target_type
                            && u.team == target_team
                        {
                            let px = u.pos.x.to_f32();
                            let py = u.pos.y.to_f32();
                            if px >= bounds[0]
                                && px <= bounds[2]
                                && py >= bounds[1]
                                && py <= bounds[3]
                            {
                                self.selected.insert(u.id);
                            }
                        }
                    }
                    self.active_subgroup_type = Some(target_type);
                }
                self.last_left_click = Some((now_secs, unit_id, 2));
            }
            3 => {
                // Triple-click -> select all selectable units of same type & team across ENTIRE map
                if let Some(clicked_unit) = world.unit(unit_id) {
                    let target_type = clicked_unit.unit_type;
                    let target_team = clicked_unit.team;
                    self.selected.clear();
                    for u in world.units().dense_slice() {
                        if self.can_select_unit(world, u)
                            && u.unit_type == target_type
                            && u.team == target_team
                        {
                            self.selected.insert(u.id);
                        }
                    }
                    self.active_subgroup_type = Some(target_type);
                }
                self.last_left_click = None;
            }
            _ => {
                self.selected.clear();
                self.selected.insert(unit_id);
                self.active_subgroup_type = world.unit(unit_id).map(|u| u.unit_type);
                self.last_left_click = Some((now_secs, unit_id, 1));
            }
        }
        audio.trigger(SfxCue::UnitSelect);
    }

    /// Handles a left-click in world space (delegating to [`Self::left_click_select_with_mods`]
    /// with `ctrl_held = false`).
    pub fn left_click_select(
        &mut self,
        world: &SimWorld,
        world_pos: [f32; 2],
        viewport: [f32; 2],
        shift_held: bool,
        now_secs: f64,
        audio: &mut SynthAudioEngine,
    ) {
        self.left_click_select_with_mods(
            world, world_pos, viewport, shift_held, false, now_secs, audio,
        );
    }

    /// Selects every live controllable friendly unit of `target_type` across the entire map (used by
    /// **Triple-Click** and **`Ctrl+E`**).
    pub fn select_all_same_type_on_map(
        &mut self,
        world: &SimWorld,
        target_type: UnitTypeId,
        shift_held: bool,
    ) -> usize {
        if !shift_held {
            self.selected.clear();
        }
        let mut count = 0_usize;
        let viewer_team = self.replay_viewer.map_or(self.local_team, |(t, _)| t);
        let is_observer = self.is_local_observer(world);
        for u in world.units().dense_slice() {
            if self.can_select_unit(world, u)
                && (is_observer || u.team == viewer_team)
                && u.unit_type == target_type
            {
                self.selected.insert(u.id);
                count += 1;
            }
        }
        if count > 0 {
            self.active_subgroup_type = Some(target_type);
        } else if !shift_held {
            self.active_subgroup_type = None;
        }
        self.build_grid_page = 0;
        count
    }

    fn find_controllable_command_center(&self, world: &SimWorld) -> Option<(UnitId, [f32; 2])> {
        world
            .units()
            .dense_slice()
            .iter()
            .find(|u| {
                self.can_select_unit(world, u)
                    && u.team == self.local_team
                    && world.unit_profile(u.unit_type).role == UnitRole::CommandCenter
            })
            .map(|u| (u.id, [u.pos.x.to_f32(), u.pos.y.to_f32()]))
    }

    /// Selects all living uncarried local-player Command Centers (`Ctrl+C`), cancelling any
    /// active targeting mode and clearing prior selection even if none exist.
    pub fn select_command_center(&mut self, world: &SimWorld, center_camera: bool) -> bool {
        self.mode = CommandMode::Normal;
        self.patrol_points_placed = 0;
        self.build_ghost = None;
        self.blink_binding = None;
        self.cancel_build_drag();
        self.selected.clear();
        let mut first_pos: Option<[f32; 2]> = None;
        for u in world.units().dense_slice() {
            if u.owner == self.local_player
                && !u.is_embarked()
                && u.is_alive_hp()
                && self.can_control_unit(world, u)
                && world.unit_profile(u.unit_type).role == UnitRole::CommandCenter
            {
                if first_pos.is_none() {
                    first_pos = Some([u.pos.x.to_f32(), u.pos.y.to_f32()]);
                }
                self.selected.insert(u.id);
            }
        }
        self.active_subgroup_type = self
            .selected
            .iter()
            .next()
            .and_then(|&id| world.unit(id).map(|u| u.unit_type));
        self.build_grid_page = 0;
        let Some(pos) = first_pos else {
            return false;
        };
        if center_camera {
            let map = world.map();
            self.jump_camera_to(pos, map.world_width().to_f32(), map.world_height().to_f32());
        }
        true
    }

    /// Centers the camera on the local commander's Command Center (`H` / `Home`) without altering selection.
    pub fn center_on_command_center(&mut self, world: &SimWorld) -> bool {
        let Some((_, pos)) = self
            .find_controllable_command_center(world)
            .or_else(|| find_command_center(world, self.local_team))
        else {
            return false;
        };
        let map = world.map();
        self.jump_camera_to(pos, map.world_width().to_f32(), map.world_height().to_f32());
        true
    }

    /// Centers the camera on the centroid of currently selected units (`C`).
    pub fn center_on_selected(&mut self, world: &SimWorld) -> bool {
        let Some(center) = centroid_of_units(world, self.selected.iter().copied()) else {
            return false;
        };
        let map = world.map();
        self.jump_camera_to(
            center,
            map.world_width().to_f32(),
            map.world_height().to_f32(),
        );
        true
    }

    /// Jumps camera to last recorded tactical event (`Space`), falling back to selected units,
    /// and finally to the Command Center.
    pub fn jump_to_last_event_or_selection(&mut self, world: &SimWorld) -> bool {
        let map = world.map();
        let mw = map.world_width().to_f32();
        let mh = map.world_height().to_f32();
        if let Some(ev_pos) = self.last_event_world_pos {
            self.jump_camera_to(ev_pos, mw, mh);
            return true;
        }
        if self.center_on_selected(world) {
            return true;
        }
        self.center_on_command_center(world)
    }

    fn cycle_units(
        &mut self,
        world: &SimWorld,
        center_camera: bool,
        prefer_idle: bool,
        eligible: impl Fn(&UnitState) -> bool,
    ) -> Option<UnitId> {
        let local_player = self.local_player;
        let local_team = self.local_team;
        let shared_control = self.shared_control;
        let observer_override = self.observer_override;
        let candidate = |u: &UnitState| {
            belongs_to_local_control_for(
                world,
                local_player,
                local_team,
                shared_control,
                observer_override,
                u,
            ) && u.is_alive_hp()
                && !u.is_embarked()
                && eligible(u)
        };
        let current = self
            .selected
            .iter()
            .next()
            .copied()
            .filter(|_| self.selected.len() == 1)
            .filter(|&id| world.unit(id).is_some_and(candidate));
        if let Some(id) = current {
            self.cycle_visits.insert(id);
        } else {
            self.cycle_visits.clear();
        }
        let center = vec2_from_f32(self.camera.center);
        let closest = |visited: &BTreeSet<UnitId>| {
            world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| candidate(u) && !visited.contains(&u.id))
                .min_by_key(|u| {
                    (
                        prefer_idle && !matches!(u.order, UnitOrder::Idle),
                        u.pos.distance_sq_raw(center),
                        u.creation_seq,
                    )
                })
        };
        let chosen = closest(&self.cycle_visits).or_else(|| {
            self.cycle_visits.clear();
            self.cycle_visits.extend(current);
            closest(&self.cycle_visits)
        })?;
        self.cycle_visits.insert(chosen.id);
        self.selected.clear();
        self.selected.insert(chosen.id);
        self.active_subgroup_type = Some(chosen.unit_type);
        self.build_grid_page = 0;
        if center_camera {
            let map = world.map();
            self.jump_camera_to(
                [chosen.pos.x.to_f32(), chosen.pos.y.to_f32()],
                map.world_width().to_f32(),
                map.world_height().to_f32(),
            );
        }
        Some(chosen.id)
    }

    /// Prefer idle builders, then any eligible unvisited builder.
    pub fn select_next_idle_builder(
        &mut self,
        world: &SimWorld,
        center_camera: bool,
    ) -> Option<UnitId> {
        self.cycle_units(world, center_camera, true, |u| {
            crate::stock::CATALOG.builder(world, u, true)
        })
    }

    /// Select the nearest unvisited resource extractor.
    pub fn select_next_extractor(
        &mut self,
        world: &SimWorld,
        center_camera: bool,
    ) -> Option<UnitId> {
        self.cycle_units(world, center_camera, false, |u| {
            let profile = world.unit_profile(u.unit_type);
            u.is_structure
                && (matches!(profile.role, UnitRole::Extractor { .. })
                    || profile.requires_resource_node)
        })
    }

    /// The built-in fabricator shortcut excludes the stock replacement units.
    pub fn select_next_upgradable_fabricator(
        &mut self,
        world: &SimWorld,
        center_camera: bool,
    ) -> Option<UnitId> {
        self.cycle_units(world, center_camera, false, |u| {
            world
                .registry()
                .unit(u.unit_type)
                .is_some_and(|p| p.code_name == "fabricator")
                && !world.unit_profile(u.unit_type).upgrade_to.is_empty()
        })
    }

    /// Cycle land factories, including foundations.
    pub fn select_next_land_factory(
        &mut self,
        world: &SimWorld,
        center_camera: bool,
    ) -> Option<UnitId> {
        self.cycle_units(world, center_camera, false, |u| {
            u.is_structure
                && world
                    .registry()
                    .unit(u.unit_type)
                    .is_some_and(|p| crate::stock::CATALOG.land_factories.contains(&p.code_name))
        })
    }

    /// Cycle air factories, including foundations.
    pub fn select_next_air_factory(
        &mut self,
        world: &SimWorld,
        center_camera: bool,
    ) -> Option<UnitId> {
        self.cycle_units(world, center_camera, false, |u| {
            u.is_structure
                && world
                    .registry()
                    .unit(u.unit_type)
                    .is_some_and(|p| crate::stock::CATALOG.air_factories.contains(&p.code_name))
        })
    }

    /// Selects all friendly builders / engineers across the entire map (`F8`).
    pub fn select_all_builders(&mut self, world: &SimWorld) -> usize {
        self.selected.clear();
        for u in world.units().dense_slice() {
            if !self.can_select_unit(world, u) || u.team != self.local_team || u.is_structure {
                continue;
            }
            let profile = world.unit_profile(u.unit_type);
            if profile.can_build_structures
                && (profile.role == UnitRole::Builder || profile.build_power > 0)
            {
                self.selected.insert(u.id);
            }
        }
        self.active_subgroup_type = self
            .selected
            .iter()
            .next()
            .and_then(|&id| world.unit(id).map(|u| u.unit_type));
        self.build_grid_page = 0;
        self.selected.len()
    }

    /// Selects all friendly completed production factories across the entire map (`F9`),
    /// excluding incomplete under-construction sites.
    pub fn select_all_factories(&mut self, world: &SimWorld) -> usize {
        self.selected.clear();
        for u in world.units().dense_slice() {
            if !self.can_select_unit(world, u)
                || u.team != self.local_team
                || !u.is_structure
                || u.under_construction
            {
                continue;
            }
            let profile = world.unit_profile(u.unit_type);
            if matches!(profile.role, UnitRole::Factory | UnitRole::CommandCenter)
                || !profile.can_produce.is_empty()
            {
                self.selected.insert(u.id);
            }
        }
        self.active_subgroup_type = self
            .selected
            .iter()
            .next()
            .and_then(|&id| world.unit(id).map(|u| u.unit_type));
        self.build_grid_page = 0;
        self.selected.len()
    }

    /// Selects all friendly mobile combat units across the entire map (`Ctrl+A`), excluding
    /// immobile structures and pure builder/engineer units, and cancelling active targeting mode.
    pub fn select_all_combat_units(&mut self, world: &SimWorld) -> usize {
        self.mode = CommandMode::Normal;
        self.patrol_points_placed = 0;
        self.build_ghost = None;
        self.blink_binding = None;
        self.cancel_build_drag();
        self.selected.clear();
        for u in world.units().dense_slice() {
            if u.owner != self.local_player
                || !self.can_control_unit(world, u)
                || !u.is_alive_hp()
                || u.is_structure
                || crate::stock::CATALOG.builder(world, u, false)
                || world
                    .registry()
                    .unit(u.unit_type)
                    .is_none_or(|p| p.weapons.is_empty())
            {
                continue;
            }
            self.selected.insert(u.id);
        }
        self.active_subgroup_type = self
            .selected
            .iter()
            .next()
            .and_then(|&id| world.unit(id).map(|u| u.unit_type));
        self.build_grid_page = 0;
        self.selected.len()
    }

    /// Selects all friendly combat units belonging to a specific locomotion domain
    /// (`Land` = Land/Hover/Amphibious, `Air` = Air, `Naval` = Naval/Submarine).
    pub fn select_combat_units_by_domain(
        &mut self,
        world: &SimWorld,
        filter: DomainSelectionFilter,
    ) -> usize {
        self.mode = CommandMode::Normal;
        self.patrol_points_placed = 0;
        self.build_ghost = None;
        self.cancel_build_drag();
        self.selected.clear();
        for u in world.units().dense_slice() {
            if !self.can_select_unit(world, u) || u.team != self.local_team || u.is_structure {
                continue;
            }
            let prof = world.unit_profile(u.unit_type);
            if prof.role == UnitRole::Builder {
                continue;
            }
            let is_armed = world
                .registry()
                .unit(u.unit_type)
                .is_some_and(|p| !p.weapons.is_empty())
                || u.modular_has_weapon();
            if !is_armed {
                continue;
            }
            let matches_domain = match filter {
                DomainSelectionFilter::Land => matches!(
                    u.move_domain,
                    MoveDomain::Land | MoveDomain::Hover | MoveDomain::Amphibious
                ),
                DomainSelectionFilter::Air => matches!(u.move_domain, MoveDomain::Air),
                DomainSelectionFilter::Naval => matches!(u.move_domain, MoveDomain::Naval),
            };
            if matches_domain {
                self.selected.insert(u.id);
            }
        }
        self.active_subgroup_type = self
            .selected
            .iter()
            .next()
            .and_then(|&id| world.unit(id).map(|u| u.unit_type));
        self.build_grid_page = 0;
        self.selected.len()
    }

    /// Returns all distinct unit types in the current selection with their live unit handles,
    /// ordered deterministically by [`UnitTypeId`].
    #[must_use]
    pub fn selection_subgroups(&self, world: &SimWorld) -> Vec<(UnitTypeId, Vec<UnitId>)> {
        let mut by_type: BTreeMap<UnitTypeId, Vec<UnitId>> = BTreeMap::new();
        for &id in &self.selected {
            if let Some(u) = world.unit(id) {
                by_type.entry(u.unit_type).or_default().push(id);
            }
        }
        by_type.into_iter().collect()
    }

    /// Returns the primary focused selected unit (preferring [`Self::active_subgroup_type`]).
    #[must_use]
    pub fn primary_selected_unit(&self, world: &SimWorld) -> Option<UnitId> {
        if let Some(sub) = self.active_subgroup_type
            && let Some(&id) = self
                .selected
                .iter()
                .find(|&&id| world.unit(id).is_some_and(|u| u.unit_type == sub))
        {
            return Some(id);
        }
        self.selected
            .iter()
            .copied()
            .find(|&id| world.unit(id).is_some())
    }

    /// Cycles [`Self::active_subgroup_type`] forward (`Tab`) or backward (`Shift+Tab`) through
    /// distinct unit types in the current selection.
    pub fn cycle_selection_subgroup_dir(
        &mut self,
        world: &SimWorld,
        reverse: bool,
    ) -> Option<UnitTypeId> {
        let distinct: Vec<UnitTypeId> = self
            .selection_subgroups(world)
            .into_iter()
            .map(|(ty, _)| ty)
            .collect();
        if distinct.is_empty() {
            self.active_subgroup_type = None;
            return None;
        }
        let next = match self.active_subgroup_type {
            Some(cur) => {
                let idx = distinct.iter().position(|&t| t == cur).unwrap_or(0);
                if reverse {
                    distinct[(idx + distinct.len() - 1) % distinct.len()]
                } else {
                    distinct[(idx + 1) % distinct.len()]
                }
            }
            None => {
                if reverse {
                    distinct[distinct.len() - 1]
                } else {
                    distinct[0]
                }
            }
        };
        self.active_subgroup_type = Some(next);
        self.build_grid_page = 0;
        Some(next)
    }

    /// Cycles [`Self::active_subgroup_type`] forward through distinct unit types (`Tab`).
    pub fn cycle_selection_subgroup(&mut self, world: &SimWorld) -> Option<UnitTypeId> {
        self.cycle_selection_subgroup_dir(world, false)
    }

    /// Isolates a single unit type within the current selection (clicking a subgroup chip).
    pub fn isolate_subgroup(&mut self, world: &SimWorld, unit_type: UnitTypeId) -> usize {
        self.selected
            .retain(|&id| world.unit(id).is_some_and(|u| u.unit_type == unit_type));
        self.active_subgroup_type = if self.selected.is_empty() {
            None
        } else {
            Some(unit_type)
        };
        self.build_grid_page = 0;
        self.selected.len()
    }

    /// Removes all units of `unit_type` from the current selection (`Shift+Click` subgroup chip).
    pub fn remove_subgroup(&mut self, world: &SimWorld, unit_type: UnitTypeId) -> usize {
        self.selected
            .retain(|&id| world.unit(id).is_some_and(|u| u.unit_type != unit_type));
        if self.active_subgroup_type == Some(unit_type) {
            self.active_subgroup_type = self.selection_subgroups(world).first().map(|(ty, _)| *ty);
        }
        self.build_grid_page = 0;
        self.selected.len()
    }

    /// Completes a drag box-selection over `[min_x, min_y, max_x, max_y]` in world space.
    ///
    /// Prioritizes mobile combat units over static structures; holding `Ctrl` (`ctrl_held`)
    /// includes structures alongside mobile units.
    pub fn finish_box_select_with_mods(
        &mut self,
        world: &SimWorld,
        rect_world: [f32; 4],
        shift_held: bool,
        ctrl_held: bool,
        audio: &mut SynthAudioEngine,
    ) -> usize {
        self.box_drag_start_world = None;
        self.box_drag_end_world = None;
        self.box_drag_start_screen = None;

        let [min_x, min_y, max_x, max_y] = [
            rect_world[0].min(rect_world[2]),
            rect_world[1].min(rect_world[3]),
            rect_world[0].max(rect_world[2]),
            rect_world[1].max(rect_world[3]),
        ];

        let mut mobile = Vec::new();
        let mut structures = Vec::new();
        for u in world.units().dense_slice() {
            if !self.can_select_unit(world, u) {
                continue;
            }
            let px = u.pos.x.to_f32();
            let vis_py = u.pos.y.to_f32() - unit_visual_y_offset(world, u);
            if px >= min_x && px <= max_x && vis_py >= min_y && vis_py <= max_y {
                if u.is_structure {
                    structures.push(u.id);
                } else {
                    mobile.push(u.id);
                }
            }
        }

        if !shift_held {
            self.selected.clear();
        }
        let chosen = if ctrl_held {
            mobile.extend(structures);
            mobile
        } else if mobile.is_empty() {
            structures
        } else if self.smart_selection {
            // UI-031 (`smart_selection`): When a box selects both armed combat units and unarmed
            // builders/transports, prioritize combat units cleanly.
            let combat: Vec<UnitId> = mobile
                .iter()
                .copied()
                .filter(|&id| {
                    world.unit(id).is_some_and(|u| {
                        !crate::stock::CATALOG.builder(world, u, false)
                            && (world
                                .registry()
                                .unit(u.unit_type)
                                .is_some_and(|p| !p.weapons.is_empty())
                                || u.modular_has_weapon())
                    })
                })
                .collect();
            if combat.is_empty() { mobile } else { combat }
        } else {
            mobile
        };
        let count = chosen.len();
        for id in chosen {
            self.selected.insert(id);
        }
        if count > 0 || !shift_held {
            self.active_subgroup_type = self.selection_subgroups(world).first().map(|(ty, _)| *ty);
        }
        self.build_grid_page = 0;
        if count > 0 {
            audio.trigger(SfxCue::UnitSelect);
        }
        count
    }

    /// Completes a drag box-selection over `[min_x, min_y, max_x, max_y]` in world space.
    ///
    /// Prioritizes mobile combat units if any lie inside the box (exact RW / PC RTS convention),
    /// otherwise selects structures in the box.
    pub fn finish_box_select(
        &mut self,
        world: &SimWorld,
        rect_world: [f32; 4],
        shift_held: bool,
        audio: &mut SynthAudioEngine,
    ) -> usize {
        self.finish_box_select_with_mods(world, rect_world, shift_held, false, audio)
    }

    /// Assigns the current selection to control group `slot` (`0..=9`, `Ctrl+0..9`).
    pub fn assign_control_group(&mut self, slot: usize) {
        if let Some(group) = self.control_groups.get_mut(slot) {
            *group = self.selected.iter().copied().collect();
        }
    }

    /// Appends the current selection into control group `slot` (`0..=9`, `Shift+0..9`) without duplicates.
    pub fn append_control_group(&mut self, slot: usize) {
        if let Some(group) = self.control_groups.get_mut(slot) {
            for &id in &self.selected {
                if !group.contains(&id) {
                    group.push(id);
                }
            }
        }
    }

    /// Steals/moves the current selection into control group `slot` (`Alt+0..9`):
    /// assigns selection to `slot` AND automatically removes those units from every other group.
    pub fn steal_control_group(&mut self, slot: usize) {
        if slot >= self.control_groups.len() {
            return;
        }
        for (idx, group) in self.control_groups.iter_mut().enumerate() {
            if idx != slot {
                group.retain(|id| !self.selected.contains(id));
            }
        }
        self.control_groups[slot] = self.selected.iter().copied().collect();
        if !self.selected.is_empty() {
            self.toast = Some(TacticalToast {
                text: format!("Group {slot}: moved {} unit(s)", self.selected.len()),
                is_smart_flank: true,
                ttl_secs: 2.0,
            });
        }
    }

    /// Clears control group `slot` (`0..=9`, `Ctrl+Alt+0..9`) completely, returning the removed count.
    pub fn clear_control_group(&mut self, slot: usize) -> usize {
        let Some(group) = self.control_groups.get_mut(slot) else {
            return 0;
        };
        let removed = group.len();
        group.clear();
        self.toast = Some(TacticalToast {
            text: format!("Cleared control group {slot}"),
            is_smart_flank: false,
            ttl_secs: 2.0,
        });
        removed
    }

    /// Removes all currently selected units from EVERY control group (`0..=9`, `Alt+U`).
    ///
    /// Returns the number of group memberships removed.
    pub fn ungroup_selected(&mut self) -> usize {
        if self.selected.is_empty() {
            return 0;
        }
        let mut removed = 0_usize;
        for group in &mut self.control_groups {
            let before = group.len();
            group.retain(|id| !self.selected.contains(id));
            removed += before.saturating_sub(group.len());
        }
        if removed > 0 {
            self.toast = Some(TacticalToast {
                text: format!("Ungrouped {removed} selection entry(ies)"),
                is_smart_flank: true,
                ttl_secs: 2.0,
            });
        }
        removed
    }

    /// Returns all control group slots (`0..=9`) containing `id`.
    #[must_use]
    pub fn unit_control_groups(&self, id: UnitId) -> Vec<usize> {
        let mut slots = Vec::new();
        for slot in [1, 2, 3, 4, 5, 6, 7, 8, 9, 0] {
            if self.control_groups[slot].contains(&id) {
                slots.push(slot);
            }
        }
        slots
    }

    /// Returns the primary control group slot (`1..=9`, then `0`) containing `id`, if any.
    #[must_use]
    pub fn unit_primary_control_group(&self, id: UnitId) -> Option<usize> {
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
            .into_iter()
            .find(|&slot| self.control_groups[slot].contains(&id))
    }

    /// Returns all control group slots (`1..=9`, `0`) that contain at least one selected unit.
    #[must_use]
    pub fn selected_control_groups(&self) -> Vec<usize> {
        let mut slots = Vec::new();
        for slot in [1, 2, 3, 4, 5, 6, 7, 8, 9, 0] {
            if self.control_groups[slot]
                .iter()
                .any(|id| self.selected.contains(id))
            {
                slots.push(slot);
            }
        }
        slots
    }

    /// Recalls control group `slot` (`0..=9`), pruning dead/non-owned units, clearing the current
    /// selection even when the group is empty, excluding embarked
    /// passengers from active selection, and centering on the last qualifying member in group
    /// order when `center_camera` is true.
    pub fn recall_control_group(
        &mut self,
        slot: usize,
        world: &SimWorld,
        center_camera: bool,
    ) -> usize {
        if slot >= self.control_groups.len() {
            return 0;
        }
        let retained: Vec<UnitId> = self.control_groups[slot]
            .iter()
            .copied()
            .filter(|&id| {
                world
                    .unit(id)
                    .is_some_and(|u| self.belongs_to_local_control(world, u))
            })
            .collect();
        self.control_groups[slot] = retained;
        self.selected.clear();
        self.active_subgroup_type = None;
        self.build_grid_page = 0;

        let mut last_qualifying_pos: Option<[f32; 2]> = None;
        for &id in &self.control_groups[slot] {
            if let Some(u) = world.unit(id)
                && !u.is_embarked()
                && self.can_select_unit(world, u)
            {
                self.selected.insert(id);
                last_qualifying_pos = Some([u.pos.x.to_f32(), u.pos.y.to_f32()]);
            }
        }
        if self.selected.is_empty() {
            return 0;
        }
        self.active_subgroup_type = self.selection_subgroups(world).first().map(|(ty, _)| *ty);
        if center_camera && let Some(pos) = last_qualifying_pos {
            let map = world.map();
            self.jump_camera_to(pos, map.world_width().to_f32(), map.world_height().to_f32());
        }
        self.selected.len()
    }

    /// Adds all live non-embarked units in control group `slot` (`0..=9`) into the current
    /// selection WITHOUT clearing existing selected units (`Shift+1..0` semantics).
    pub fn add_control_group_to_selection(&mut self, slot: usize, world: &SimWorld) -> usize {
        if slot >= self.control_groups.len() {
            return self.selected.len();
        }
        let retained: Vec<UnitId> = self.control_groups[slot]
            .iter()
            .copied()
            .filter(|&id| {
                world
                    .unit(id)
                    .is_some_and(|u| self.belongs_to_local_control(world, u))
            })
            .collect();
        self.control_groups[slot] = retained;
        for &id in &self.control_groups[slot] {
            if world.unit(id).is_some_and(|u| !u.is_embarked()) {
                self.selected.insert(id);
            }
        }
        if self.active_subgroup_type.is_none() {
            self.active_subgroup_type = self.selection_subgroups(world).first().map(|(ty, _)| *ty);
        }
        self.selected.len()
    }

    /// Handles pressing digit key `0..=9` for control groups:
    /// - **`Ctrl + Alt + N`** -> clear group `N` completely
    /// - **`Ctrl + Shift + N`** -> append current selection into group `N`
    /// - **`Ctrl + N`** -> assign selection to group `N`
    /// - **`Shift + N`** -> union/add control group `N` into the current selection (without clearing!)
    /// - **`Alt + N`** -> steal/move selection to group `N` (removing from all other groups)
    /// - **`N`** -> clear selection and recall group `N` (empty group leaves selection cleared)
    /// - **Double-tap `N`** (per-group strict `< 0.70s` / `< 700 ms`) -> recall group `N` AND center
    ///   camera on the last qualifying member in group order!
    ///
    /// Returns `(selected_or_group_count, camera_centered)`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn press_control_group_key(
        &mut self,
        slot: usize,
        world: &SimWorld,
        ctrl_held: bool,
        shift_held: bool,
        alt_held: bool,
        now_secs: f64,
    ) -> (usize, bool) {
        #[allow(clippy::cast_possible_truncation)]
        let now_ms = (now_secs * 1000.0).round() as i64;
        #[allow(clippy::cast_possible_truncation)]
        let window_ms = (CONTROL_GROUP_DOUBLE_TAP_WINDOW_SECS * 1000.0).round() as i64;
        if ctrl_held && alt_held {
            let _ = self.clear_control_group(slot);
            if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
                *ts = None;
            }
            return (0, false);
        }
        if ctrl_held && shift_held {
            self.append_control_group(slot);
            if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
                *ts = None;
            }
            return (self.control_groups.get(slot).map_or(0, Vec::len), false);
        }
        if ctrl_held {
            self.assign_control_group(slot);
            if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
                *ts = None;
            }
            return (self.selected.len(), false);
        }
        if shift_held {
            if self.mode != CommandMode::Normal {
                self.mode = CommandMode::Normal;
                self.build_ghost = None;
                self.cancel_build_drag();
            }
            let total_selected = self.add_control_group_to_selection(slot, world);
            if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
                *ts = Some(now_ms);
            }
            return (total_selected, false);
        }
        if alt_held {
            self.steal_control_group(slot);
            if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
                *ts = None;
            }
            return (self.selected.len(), false);
        }
        if self.mode != CommandMode::Normal {
            self.mode = CommandMode::Normal;
            self.build_ghost = None;
            self.cancel_build_drag();
        }
        let is_double_tap = self
            .last_group_tap_ms
            .get(slot)
            .and_then(|&t| t)
            .is_some_and(|prev_ms| {
                let dt = now_ms.saturating_sub(prev_ms);
                (0..window_ms).contains(&dt)
            });
        let count = self.recall_control_group(slot, world, is_double_tap);
        if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
            *ts = Some(now_ms);
        }
        (count, is_double_tap && count > 0)
    }

    /// Executes an explicit [`crate::input::keybinds::ControlGroupOp`] on `slot` (`0..=9`), covering all
    /// `UI-028` modifier combinations orthogonally without conflating `Shift` and `Ctrl+Shift`
    /// (`P2CU-053`).
    pub fn press_control_group_op(
        &mut self,
        slot: usize,
        op: crate::input::keybinds::ControlGroupOp,
        world: &SimWorld,
        now_secs: f64,
    ) -> (usize, bool) {
        use crate::input::keybinds::ControlGroupOp;
        #[allow(clippy::cast_possible_truncation)]
        let now_ms = (now_secs * 1000.0).round() as i64;
        #[allow(clippy::cast_possible_truncation)]
        let window_ms = (CONTROL_GROUP_DOUBLE_TAP_WINDOW_SECS * 1000.0).round() as i64;
        match op {
            ControlGroupOp::Clear => {
                let _ = self.clear_control_group(slot);
                if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
                    *ts = None;
                }
                (0, false)
            }
            ControlGroupOp::AppendToGroup => {
                self.append_control_group(slot);
                if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
                    *ts = None;
                }
                (self.control_groups.get(slot).map_or(0, Vec::len), false)
            }
            ControlGroupOp::Assign => {
                self.assign_control_group(slot);
                if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
                    *ts = None;
                }
                (self.selected.len(), false)
            }
            ControlGroupOp::AddToSelection => {
                if self.mode != CommandMode::Normal {
                    self.mode = CommandMode::Normal;
                    self.build_ghost = None;
                    self.cancel_build_drag();
                }
                let total_selected = self.add_control_group_to_selection(slot, world);
                if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
                    *ts = None;
                }
                (total_selected, false)
            }
            ControlGroupOp::StealMove => {
                self.steal_control_group(slot);
                if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
                    *ts = None;
                }
                (self.selected.len(), false)
            }
            ControlGroupOp::Recall => {
                if self.mode != CommandMode::Normal {
                    self.mode = CommandMode::Normal;
                    self.build_ghost = None;
                    self.cancel_build_drag();
                }
                let is_double_tap = self
                    .last_group_tap_ms
                    .get(slot)
                    .and_then(|&t| t)
                    .is_some_and(|prev_ms| {
                        let dt = now_ms.saturating_sub(prev_ms);
                        (0..window_ms).contains(&dt)
                    });
                let count = self.recall_control_group(slot, world, is_double_tap);
                if let Some(ts) = self.last_group_tap_ms.get_mut(slot) {
                    *ts = Some(now_ms);
                }
                (count, is_double_tap && count > 0)
            }
        }
    }

    /// Returns all currently selected friendly factories eligible to admit queued production
    /// (completed factories and real worker-placed construction sites) capable of producing `unit_type`.
    #[must_use]
    pub fn compatible_selected_factories(
        &self,
        world: &SimWorld,
        unit_type: UnitTypeId,
    ) -> Vec<UnitId> {
        let mut factories = Vec::new();
        for &id in &self.selected {
            let Some(u) = world.unit(id) else {
                continue;
            };
            if !self.can_control_unit(world, u) || !world.can_admit_queued_work(u) {
                continue;
            }
            let profile = world.unit_profile(u.unit_type);
            let is_producer = matches!(profile.role, UnitRole::Factory | UnitRole::CommandCenter)
                || !profile.can_produce.is_empty();
            if !is_producer {
                continue;
            }
            if !profile.can_produce.contains(&unit_type) {
                continue;
            }
            factories.push(id);
        }
        factories
    }

    /// Load-balances factory unit production across ALL selected compatible factories
    /// (**shortest queue first!**) with desktop PC RTS batch shortcuts:
    /// - Normal click -> `1` unit queued at the factory with the shortest queue
    /// - **`Shift + Click`** -> **`5`** units load-balanced across selected factories
    /// - **`Ctrl + Click`** -> **`10`** units load-balanced across selected factories
    #[must_use]
    pub fn queue_factory_production(
        &self,
        world: &SimWorld,
        unit_type: UnitTypeId,
        shift_held: bool,
        ctrl_held: bool,
    ) -> Vec<SimCommand> {
        self.queue_factory_production_with_credit_delta(
            world,
            unit_type,
            shift_held,
            ctrl_held,
            |_| 0,
        )
    }

    /// Same as [`Self::queue_factory_production`], adding a per-owner projected credit delta
    /// (e.g. from same-tick pending cancellations not yet stepped in `SimWorld`).
    #[must_use]
    pub fn queue_factory_production_with_credit_delta(
        &self,
        world: &SimWorld,
        unit_type: UnitTypeId,
        shift_held: bool,
        ctrl_held: bool,
        credit_delta_for_owner: impl Fn(PlayerId) -> i32,
    ) -> Vec<SimCommand> {
        let Some(product) = world.registry().unit(unit_type) else {
            return Vec::new();
        };
        let profile = world.unit_profile(unit_type);
        if profile.is_structure
            || profile.tech_level > world.max_tech_level()
            || (profile.sandbox_only && !world.is_sandbox())
            || (profile.starter_unit_only && !world.can_produce_starter_units())
        {
            return Vec::new();
        }
        let total_to_queue: u16 = if ctrl_held {
            CTRL_QUEUE_BATCH_COUNT
        } else if shift_held {
            SHIFT_QUEUE_BATCH_COUNT
        } else {
            1
        };
        let mut remaining = BTreeMap::new();
        let mut loads: Vec<_> = self
            .compatible_selected_factories(world, unit_type)
            .into_iter()
            .filter_map(|id| {
                let factory = world.unit(id)?;
                let owner = factory.owner;
                remaining.entry(owner).or_insert_with(|| {
                    let cap = world
                        .config()
                        .unit_cap_per_team
                        .saturating_sub(world.player_unit_and_queue_count(owner));
                    let avail_credits = world
                        .player_credits(owner)
                        .saturating_add(credit_delta_for_owner(owner));
                    let budget = avail_credits
                        .checked_div(product.cost_credits)
                        .map_or(u32::MAX, |n| n.max(0).cast_unsigned());
                    cap.min(budget)
                });
                Some((id, factory.production_queue.len(), 0_u16, owner))
            })
            .collect();
        for _ in 0..total_to_queue {
            let Some(best) = loads
                .iter_mut()
                .filter(|(_, len, _, owner)| {
                    *len < rw_sim::MAX_PRODUCTION_QUEUE && remaining[owner] > 0
                })
                .min_by_key(|(id, len, ..)| (*len, *id))
            else {
                break;
            };
            best.1 += 1;
            best.2 += 1;
            if let Some(room) = remaining.get_mut(&best.3) {
                *room -= 1;
            }
        }

        let mut cmds = Vec::new();
        for (factory, _final_len, count, _) in loads {
            if count > 0 {
                cmds.push(SimCommand::Player {
                    player: self.local_player,
                    command: PlayerCommand::QueueProduction {
                        factory,
                        unit_type,
                        count,
                    },
                });
            }
        }
        cmds
    }

    /// Cancels queued production of `unit_type` across ALL selected factories cleanly
    /// (**longest queue first**), identifying the concrete action rather than a filtered slot index:
    /// - Normal `RMB` -> cancel `1`
    /// - `Shift + RMB` -> cancel up to `5`
    /// - `Ctrl + RMB` -> cancel up to `10`
    #[must_use]
    pub fn cancel_factory_production(
        &self,
        world: &SimWorld,
        unit_type: UnitTypeId,
        shift_held: bool,
        ctrl_held: bool,
    ) -> Vec<SimCommand> {
        let total_to_cancel = usize::from(if ctrl_held {
            CTRL_QUEUE_BATCH_COUNT
        } else if shift_held {
            SHIFT_QUEUE_BATCH_COUNT
        } else {
            1
        });

        let mut queues: Vec<(UnitId, Vec<UnitTypeId>)> = Vec::new();
        for &id in &self.selected {
            let Some(u) = world.unit(id) else {
                continue;
            };
            if !self.can_control_unit(world, u) || u.production_queue.is_empty() {
                continue;
            }
            let items: Vec<UnitTypeId> = u
                .production_queue
                .iter()
                .filter(|item| !item.is_upgrade)
                .map(|item| item.unit_type)
                .collect();
            if !items.is_empty() {
                queues.push((id, items));
            }
        }

        let mut cmds = Vec::new();
        for _ in 0..total_to_cancel {
            // Pick factory with longest remaining queue containing `unit_type`
            let best_idx = queues
                .iter()
                .enumerate()
                .filter(|(_, (_, items))| items.contains(&unit_type))
                .max_by_key(|(_, (id, items))| (items.len(), *id))
                .map(|(idx, _)| idx);
            let Some(idx) = best_idx else {
                break;
            };
            let (fac_id, items) = &mut queues[idx];
            if let Some(pos) = items.iter().rposition(|&ty| ty == unit_type) {
                items.remove(pos);
                cmds.push(SimCommand::Player {
                    player: self.local_player,
                    command: PlayerCommand::CancelWorkAction {
                        factory: *fac_id,
                        action: rw_types::CancelWorkTarget::ProduceUnit(unit_type),
                    },
                });
            }
        }
        cmds
    }

    /// Clears any active drag-line structure placement gesture without changing [`Self::mode`].
    pub fn cancel_build_drag(&mut self) {
        self.build_drag_start_world = None;
        self.build_drag_end_world = None;
        self.build_drag_ghosts.clear();
    }

    /// Returns all currently selected controllable mobile builders capable of constructing `structure_type`.
    #[must_use]
    pub fn selected_capable_builders(
        &self,
        world: &SimWorld,
        structure_type: UnitTypeId,
    ) -> Vec<UnitId> {
        self.selected
            .iter()
            .copied()
            .filter(|&id| {
                world.unit(id).is_some_and(|u| {
                    !u.is_structure
                        && !u.under_construction
                        && !u.is_embarked()
                        && self.can_control_unit(world, u)
                        && world.build_action(u.unit_type, structure_type)
                            == Some(rw_sim::work::BuildAction::Place)
                })
            })
            .collect()
    }

    /// Evaluates a single structure placement candidate with exact `SimWorld` boundary parity,
    /// strict Fog-of-War honesty, friendly queued-blueprint collision checking, and optional
    /// drag-line prior slots.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn evaluate_build_ghost_candidate(
        &self,
        world: &SimWorld,
        structure_type: UnitTypeId,
        raw_tile: TilePos,
        nukes_enabled: bool,
        shift_held: bool,
        force_deferred_credits: bool,
        capable_builders: &[UnitId],
        queued_blueprints: &[(UnitTypeId, TilePos)],
    ) -> BuildGhostPreview {
        let proto = world.registry().unit(structure_type);
        let profile = world.unit_profile(structure_type);

        let is_nuke_related = profile.nuke_spec.is_some() || profile.anti_nuke_spec.is_some();
        let requires_node = profile.requires_resource_node;
        let incoming_domain = proto.map_or(MoveDomain::Land, |p| p.move_domain);
        let is_naval = incoming_domain == MoveDomain::Naval;
        let cost_credits = profile.cumulative_cost;
        let (reveal_flag, suppress_sim_reveal) = self.effective_fog_flags(world);
        let reveal_all =
            reveal_flag || world.config().effective_fog_mode() == rw_types::FogMode::None;
        let isolated_player = (!reveal_all && !world.shares_fog_with_allies())
            .then(|| self.active_viewer_player(world))
            .flatten();
        let suppressed_fog_snap = if !reveal_all && suppress_sim_reveal && isolated_player.is_none()
        {
            world.fog().team_fog_snapshot(self.local_team)
        } else {
            None
        };
        let tile_fog_at = |t: TilePos| -> FogState {
            if reveal_all {
                FogState::Visible
            } else if let Some(vp) = isolated_player {
                world.player_fog_tile_state(vp, t)
            } else if let Some(tf) = suppressed_fog_snap.as_ref() {
                let map = world.map();
                if t.x < 0 || t.y < 0 || t.x >= i32::from(map.width) || t.y >= i32::from(map.height)
                {
                    return FogState::Unexplored;
                }
                let idx = usize::try_from(t.y).unwrap_or(0) * usize::from(map.width)
                    + usize::try_from(t.x).unwrap_or(0);
                let word_idx = idx / 64;
                let mask = 1_u64 << (idx % 64);
                if tf.visible.get(word_idx).copied().unwrap_or(0) & mask != 0 {
                    FogState::Visible
                } else if world.fog().is_terrain_revealed()
                    || tf.explored.get(word_idx).copied().unwrap_or(0) & mask != 0
                {
                    FogState::Explored
                } else {
                    FogState::Unexplored
                }
            } else {
                world.fog().tile_state(self.local_team, t)
            }
        };
        let placement_fog_at = |cand: TilePos| -> FogState {
            if reveal_all {
                return FogState::Visible;
            }
            if suppressed_fog_snap.is_none() && isolated_player.is_none() {
                return world.placement_fog(self.local_team, structure_type, cand);
            }
            let area = world.construction_footprint(structure_type, cand);
            let mut state = FogState::Visible;
            for t in area.tiles() {
                match tile_fog_at(t) {
                    FogState::Unexplored => return FogState::Unexplored,
                    FogState::Explored => state = FogState::Explored,
                    FogState::Visible => {}
                }
            }
            state
        };

        let raw_tile_fog = placement_fog_at(raw_tile);

        let overlaps_queued = |cand_tile: TilePos| -> bool {
            if queued_blueprints.is_empty() {
                return false;
            }
            let cand_cfp = world.construction_footprint(structure_type, cand_tile);
            queued_blueprints.iter().any(|&(bp_ty, bp_tile)| {
                let bp_layout = world.structure_layout(bp_ty);
                let bp_fp = if requires_node {
                    bp_layout.occupied(bp_tile)
                } else {
                    bp_layout.blocking(bp_tile, incoming_domain)
                };
                cand_cfp.overlaps(bp_fp)
            })
        };

        let remembered_rects: Vec<StructureFootprint> = if reveal_all {
            Vec::new()
        } else {
            world
                .fog()
                .remembered_structures(self.local_team)
                .filter(|r| tile_fog_at(r.tile) == FogState::Explored)
                .map(|r| {
                    let layout = world.structure_layout(r.unit_type);
                    if requires_node {
                        layout.occupied(r.tile)
                    } else {
                        layout.blocking(r.tile, incoming_domain)
                    }
                })
                .collect()
        };
        let overlaps_remembered = |cand_tile: TilePos| -> bool {
            if remembered_rects.is_empty() {
                return false;
            }
            let cand_cfp = world.construction_footprint(structure_type, cand_tile);
            remembered_rects.iter().any(|r| cand_cfp.overlaps(*r))
        };

        // P2CU-056: Decouple `replace_existing_orders` (`!shift_held`) from `force_deferred_credits`
        // so non-Shift drag slots #2..#29 and extractor snaps still ignore the builders' own
        // soon-to-be-replaced blueprints!
        let ignore_builders: &[UnitId] = if shift_held { &[] } else { capable_builders };
        // Fog-fair Extractor snap (3-tile search radius):
        // delegates to `SimWorld::snap_resource_node_tile` (strictly NEVER probing Unexplored
        // shroud!) and skips deposits already claimed by friendly queued blueprints / drag slots
        // or visually remembered fog-ghost structures on Explored tiles.
        let mut tile = raw_tile;
        let mut tile_fog = raw_tile_fog;
        if requires_node && raw_tile_fog != FogState::Unexplored {
            let raw_ok = world.can_place_structure_for_team_ignoring_builders(
                self.local_team,
                structure_type,
                raw_tile,
                ignore_builders,
            ) && !overlaps_queued(raw_tile)
                && !overlaps_remembered(raw_tile);
            if !raw_ok {
                let snapped = if queued_blueprints.is_empty()
                    && remembered_rects.is_empty()
                    && suppressed_fog_snap.is_none()
                    && isolated_player.is_none()
                    && ignore_builders.is_empty()
                {
                    world.snap_resource_node_tile(self.local_team, structure_type, raw_tile)
                } else {
                    let map = world.map();
                    let mut best: Option<(TilePos, i32)> = None;
                    for dx in -EXTRACTOR_SNAP_RADIUS_TILES..=EXTRACTOR_SNAP_RADIUS_TILES {
                        for dy in -EXTRACTOR_SNAP_RADIUS_TILES..=EXTRACTOR_SNAP_RADIUS_TILES {
                            let cand = TilePos::new(
                                raw_tile.x.saturating_add(dx),
                                raw_tile.y.saturating_add(dy),
                            );
                            if map.tile_at(cand) != Some(TerrainKind::ResourceNode) {
                                continue;
                            }
                            if !reveal_all && tile_fog_at(cand) == FogState::Unexplored {
                                continue;
                            }
                            if overlaps_queued(cand)
                                || overlaps_remembered(cand)
                                || !world.can_place_structure_for_team_ignoring_builders(
                                    self.local_team,
                                    structure_type,
                                    cand,
                                    ignore_builders,
                                )
                            {
                                continue;
                            }
                            let dist_sq =
                                dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy));
                            if best.is_none_or(|(_, prev_sq)| dist_sq < prev_sq) {
                                best = Some((cand, dist_sq));
                            }
                        }
                    }
                    best.map(|(t, _)| t)
                };
                if let Some(snapped_tile) = snapped {
                    tile = snapped_tile;
                    tile_fog = placement_fog_at(snapped_tile);
                }
            }
        }

        let map = world.map();
        let reserved = world.construction_footprint(structure_type, tile);
        let has_out_of_bounds = reserved.tiles().any(|t| !map.in_bounds(t));
        let all_terrain_valid = !has_out_of_bounds
            && if requires_node {
                crate::adapters::validate_build_tile_for_domain(map, tile, true, incoming_domain)
            } else {
                reserved.tiles().all(|t| {
                    crate::adapters::validate_build_tile_for_domain(map, t, false, incoming_domain)
                })
            };
        let is_sandbox_only_blocked = profile.sandbox_only && !world.is_sandbox();
        // P2CU-055 (`SC-040`): Scope Command Center uniqueness to acting builder owners (so 2v2
        // / Co-op allies can rebuild their own lost CC even while a teammate has one).
        let acting_owners: BTreeSet<PlayerId> = capable_builders
            .iter()
            .filter_map(|&bid| world.unit(bid).map(|b| b.owner))
            .collect();
        let is_cc_duplicate = profile.role == UnitRole::CommandCenter
            && !world.is_sandbox()
            && if acting_owners.is_empty() {
                world.units().dense_slice().iter().any(|u| {
                    u.owner == self.local_player
                        && !u.is_embarked()
                        && world.unit_profile(u.unit_type).role == UnitRole::CommandCenter
                })
            } else {
                acting_owners.iter().all(|&owner| {
                    world.units().dense_slice().iter().any(|u| {
                        u.owner == owner
                            && !u.is_embarked()
                            && world.unit_profile(u.unit_type).role == UnitRole::CommandCenter
                    })
                })
            };

        let mut invalid_reason = None;
        let immobile_out_of_range = !capable_builders.is_empty()
            && capable_builders.iter().all(|&bid| {
                world
                    .unit(bid)
                    .is_some_and(|b| !world.immobile_builder_in_range(b, structure_type, tile))
            });
        let nukes_effectively_allowed =
            nukes_enabled && world.nukes_allowed() && world.config().nukes_enabled;
        if is_nuke_related && !nukes_effectively_allowed {
            invalid_reason = Some("Nukes disabled in match rules");
        } else if is_sandbox_only_blocked {
            invalid_reason = Some("Sandbox-only structure");
        } else if is_cc_duplicate {
            invalid_reason = Some("Only one Command Center allowed");
        } else if tile_fog == FogState::Unexplored {
            // Strictly refuse terrain/resource-node/shoreline/occupancy probing on unexplored
            // shroud so sweeping a build ghost never map-hacks hidden pools or coasts!
            invalid_reason = Some("UNEXPLORED TERRITORY");
        } else if has_out_of_bounds {
            invalid_reason = Some("Out of map bounds");
        } else if immobile_out_of_range {
            invalid_reason = Some("Out of build range");
        } else if !profile.is_structure {
            if !self.selected.is_empty() && capable_builders.is_empty() {
                invalid_reason = Some("No capable builder selected");
            } else if !capable_builders.iter().any(|&bid| {
                world.can_place_build_target_ignoring_builders(
                    bid,
                    structure_type,
                    tile,
                    ignore_builders,
                )
            }) {
                invalid_reason = Some("Invalid terrain: cannot construct here");
            }
        } else if !all_terrain_valid {
            invalid_reason = Some(if requires_node {
                "Must place on Resource Node"
            } else if is_naval {
                "Must place on water"
            } else {
                "Invalid terrain: cannot construct here"
            });
        } else if overlaps_queued(tile) {
            invalid_reason = Some("Site occupied: queued blueprint");
        } else if overlaps_remembered(tile)
            || !world.can_place_structure_for_team_ignoring_builders(
                self.local_team,
                structure_type,
                tile,
                ignore_builders,
            )
        {
            // Matches `SimWorld::can_place_structure_for_team` + `evaluate_build_ghost_cells`:
            // blocks overlapping visible structures and visually remembered fog-ghost structures
            // on Explored tiles while auto-clearing wrecks and ignoring non-blocking mobile units.
            invalid_reason = Some("Site occupied: blocked by structure");
        } else if !self.selected.is_empty() && capable_builders.is_empty() {
            invalid_reason = Some("No capable builder selected");
        }
        if invalid_reason.is_none() {
            // Mirror `SimWorld` deferred-blueprint rules: `Explored` tiles and `Shift`-queued
            // blueprints on busy builders don't spend credits until the builder begins work.
            // Applies equally to structures AND `!profile.is_structure` nano-built units (`[C-1]`).
            // Under shared control, `rw-sim` deducts structure cost from the acting builder's
            // owner (`b.owner`), not the issuing player (`self.local_player`).
            let all_builders_busy = !capable_builders.is_empty()
                && capable_builders.iter().all(|&id| {
                    world
                        .unit(id)
                        .is_some_and(|b| !matches!(b.order, UnitOrder::Idle))
                });
            let defer_credits = force_deferred_credits
                || tile_fog != FogState::Visible
                || (shift_held && all_builders_busy);
            let payer_can_afford = if capable_builders.is_empty() {
                world.player_credits(self.local_player) >= cost_credits
            } else {
                capable_builders.iter().any(|&bid| {
                    world
                        .unit(bid)
                        .is_some_and(|b| world.player_credits(b.owner) >= cost_credits)
                })
            };
            if !defer_credits && !payer_can_afford {
                invalid_reason = Some("Insufficient credits");
            }
        }

        BuildGhostPreview {
            structure_type,
            tile,
            valid: invalid_reason.is_none(),
            invalid_reason,
        }
    }

    /// Updates the live green/magenta build placement ghost preview for `world_pos`.
    pub fn update_build_ghost(&mut self, world: &SimWorld, world_pos: [f32; 2]) {
        self.update_build_ghost_with_rules(world, world_pos, true);
    }

    /// Updates the live green/magenta build placement ghost preview for `world_pos`, validating
    /// terrain/resource-node/naval compatibility, structure occupancy, cumulative credit cost,
    /// and match nuke rules (exact `SimWorld` placement parity).
    pub fn update_build_ghost_with_rules(
        &mut self,
        world: &SimWorld,
        world_pos: [f32; 2],
        nukes_enabled: bool,
    ) {
        self.update_build_ghost_with_rules_and_shift(world, world_pos, nukes_enabled, false);
    }

    /// Updates the live green/magenta build placement ghost preview for `world_pos`, allowing
    /// `Shift`-queued deferred blueprints when builders are busy or targeting `Explored` fog.
    pub fn update_build_ghost_with_rules_and_shift(
        &mut self,
        world: &SimWorld,
        world_pos: [f32; 2],
        nukes_enabled: bool,
        shift_held: bool,
    ) {
        let CommandMode::BuildPlacement(structure_type) = self.mode else {
            self.build_ghost = None;
            self.cancel_build_drag();
            return;
        };
        let pos_fx = vec2_from_f32(world_pos);
        let raw_tile = world.map().world_to_tile(pos_fx);
        let capable_builders = self.selected_capable_builders(world, structure_type);
        let ignore_builders = (!shift_held).then_some(capable_builders.as_slice());
        let queued_blueprints =
            collect_friendly_queued_blueprints(world, self.local_team, ignore_builders);

        self.build_ghost = Some(self.evaluate_build_ghost_candidate(
            world,
            structure_type,
            raw_tile,
            nukes_enabled,
            shift_held,
            false,
            &capable_builders,
            &queued_blueprints,
        ));
    }

    /// Computes non-overlapping snapped structure slots along a drag line from `start_world` to
    /// `end_world` using the `0.5t` ray-marching drag-placement algorithm,
    /// capped at [`MAX_BUILD_DRAG_STRUCTURES`] (`29`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn compute_build_drag_line(
        &self,
        world: &SimWorld,
        structure_type: UnitTypeId,
        start_world: [f32; 2],
        end_world: [f32; 2],
        nukes_enabled: bool,
        shift_held: bool,
    ) -> Vec<BuildGhostPreview> {
        let map = world.map();
        let ts = map.tile_size.to_f32().max(0.01);
        let layout = world.structure_layout(structure_type);
        let profile = world.unit_profile(structure_type);
        let capable_builders = self.selected_capable_builders(world, structure_type);
        let ignore_builders = (!shift_held).then_some(capable_builders.as_slice());
        let mut queued_blueprints =
            collect_friendly_queued_blueprints(world, self.local_team, ignore_builders);

        let start_tile = map.world_to_tile(vec2_from_f32(start_world));
        let first = self.evaluate_build_ghost_candidate(
            world,
            structure_type,
            start_tile,
            nukes_enabled,
            shift_held,
            false,
            &capable_builders,
            &queued_blueprints,
        );

        let dx = end_world[0] - start_world[0];
        let dy = end_world[1] - start_world[1];
        let drag_dist = dx.hypot(dy);
        let is_unique_cc = profile.role == UnitRole::CommandCenter && !world.is_sandbox();
        if drag_dist < ts * 0.5 || is_unique_cc {
            return vec![first];
        }

        let mut results = Vec::new();
        let mut accepted_tiles: Vec<TilePos> = Vec::new();
        let mut accepted_construction: Vec<StructureFootprint> = Vec::new();
        if first.valid {
            accepted_tiles.push(first.tile);
            accepted_construction.push(layout.construction(first.tile));
            queued_blueprints.push((structure_type, first.tile));
            results.push(first);
        }

        // March from the first snapped anchor's world origin along the drag ray in exact `0.5t`
        // steps, subtracting `(origin_offset)` before snapping so odd, even (`2x2`), and
        // rectangular (`2x1` `wall_v`, `3x4` `sea_factory`) structures pack cleanly edge-to-edge.
        let p0_fx = world.structure_position(structure_type, first.tile);
        let p0 = [p0_fx.x.to_f32(), p0_fx.y.to_f32()];
        let offset = [
            f32::from(layout.origin_half_tiles[0]) * 0.5 * ts,
            f32::from(layout.origin_half_tiles[1]) * 0.5 * ts,
        ];
        let dir_x = dx / drag_dist;
        let dir_y = dy / drag_dist;
        let step = (ts * 0.5).max(0.25);
        // P2CU-116: Guard non-finite / huge drags with a bounded integer step loop.
        if !drag_dist.is_finite() || !dir_x.is_finite() || !dir_y.is_finite() {
            return if results.is_empty() {
                vec![first]
            } else {
                results
            };
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let max_steps = (((drag_dist + step * 0.25) / step).floor().max(0.0) as usize).min(2_048);
        for step_idx in 1..=max_steps {
            if results.len() >= MAX_BUILD_DRAG_STRUCTURES {
                break;
            }
            #[allow(clippy::cast_precision_loss)]
            let d = step_idx as f32 * step;
            let sample_x = p0[0] + dir_x * d;
            let sample_y = p0[1] + dir_y * d;
            #[allow(clippy::cast_possible_truncation)]
            let cand_tile = if profile.requires_resource_node {
                map.world_to_tile(vec2_from_f32([sample_x, sample_y]))
            } else {
                TilePos::new(
                    ((sample_x - offset[0]) / ts + 0.5).floor() as i32,
                    ((sample_y - offset[1]) / ts + 0.5).floor() as i32,
                )
            };

            if accepted_tiles.contains(&cand_tile) {
                continue;
            }
            if !profile.requires_resource_node {
                let cand_cfp = layout.construction(cand_tile);
                if accepted_construction.iter().any(|b| cand_cfp.overlaps(*b)) {
                    continue;
                }
            }
            let force_deferred = !results.is_empty();
            let ghost = self.evaluate_build_ghost_candidate(
                world,
                structure_type,
                cand_tile,
                nukes_enabled,
                shift_held,
                force_deferred,
                &capable_builders,
                &queued_blueprints,
            );
            if ghost.valid && !accepted_tiles.contains(&ghost.tile) {
                accepted_tiles.push(ghost.tile);
                accepted_construction.push(layout.construction(ghost.tile));
                queued_blueprints.push((structure_type, ghost.tile));
                results.push(ghost);
            }
        }

        if results.is_empty() {
            vec![first]
        } else {
            results
        }
    }

    /// Starts a drag-line structure placement gesture at `world_pos`.
    pub fn begin_build_drag(
        &mut self,
        world: &SimWorld,
        world_pos: [f32; 2],
        nukes_enabled: bool,
        shift_held: bool,
    ) {
        let CommandMode::BuildPlacement(structure_type) = self.mode else {
            self.cancel_build_drag();
            return;
        };
        self.build_drag_start_world = Some(world_pos);
        self.build_drag_end_world = Some(world_pos);
        self.build_drag_ghosts = self.compute_build_drag_line(
            world,
            structure_type,
            world_pos,
            world_pos,
            nukes_enabled,
            shift_held,
        );
        self.build_ghost = self.build_drag_ghosts.last().copied();
    }

    /// Updates an in-progress drag-line structure placement gesture to `world_pos`.
    pub fn update_build_drag(
        &mut self,
        world: &SimWorld,
        world_pos: [f32; 2],
        nukes_enabled: bool,
        shift_held: bool,
    ) {
        let (CommandMode::BuildPlacement(structure_type), Some(start)) =
            (self.mode, self.build_drag_start_world)
        else {
            self.cancel_build_drag();
            return;
        };
        self.build_drag_end_world = Some(world_pos);
        self.build_drag_ghosts = self.compute_build_drag_line(
            world,
            structure_type,
            start,
            world_pos,
            nukes_enabled,
            shift_held,
        );
        self.build_ghost = self.build_drag_ghosts.last().copied();
    }

    /// Finishes an active drag-line structure placement gesture, emitting deterministic
    /// [`PlayerCommand::BuildStructure`] orders for every valid snapped slot cleanly edge-to-edge.
    #[must_use]
    pub fn finish_build_drag(
        &mut self,
        world: &SimWorld,
        world_pos: [f32; 2],
        shift_held: bool,
        nukes_enabled: bool,
        audio: &mut SynthAudioEngine,
    ) -> Vec<SimCommand> {
        let Some(start) = self.build_drag_start_world.take() else {
            self.cancel_build_drag();
            return Vec::new();
        };
        self.build_drag_end_world = None;
        self.build_drag_ghosts.clear();

        if self.is_local_observer(world) {
            self.mode = CommandMode::Normal;
            self.build_ghost = None;
            return Vec::new();
        }
        let CommandMode::BuildPlacement(structure_type) = self.mode else {
            return Vec::new();
        };

        let slots = self.compute_build_drag_line(
            world,
            structure_type,
            start,
            world_pos,
            nukes_enabled,
            shift_held,
        );
        if slots.len() <= 1 {
            // P2CU-001 [CRITICAL]: Use `tile_to_world_center(g.tile)` instead of
            // `structure_position(g.structure_type, g.tile)` so all 16 `origin_half_tiles = [2, 2]`
            // structures never round-trip into `(tile.x + 1, tile.y + 1)` SE!
            let confirm_pos = slots.first().filter(|g| g.valid).map_or(start, |g| {
                let p = world.map().tile_to_world_center(g.tile);
                [p.x.to_f32(), p.y.to_f32()]
            });
            return self.confirm_modal_command_with_rules(
                world,
                confirm_pos,
                shift_held,
                nukes_enabled,
                audio,
            );
        }

        let builders = self.selected_capable_builders(world, structure_type);
        if builders.is_empty() {
            self.toast = Some(TacticalToast {
                text: String::from("No capable builder selected"),
                is_smart_flank: false,
                ttl_secs: 2.5,
            });
            audio.trigger(SfxCue::ErrorAlert);
            return Vec::new();
        }

        let mut out = Vec::new();
        for (idx, ghost) in slots.iter().filter(|g| g.valid).enumerate() {
            let queued = shift_held || idx > 0;
            let site_pos = world.structure_position(ghost.structure_type, ghost.tile);
            self.record_unit_waypoints(
                &builders,
                WaypointNode {
                    pos: site_pos,
                    kind: WaypointKind::Build,
                },
                queued,
            );
            out.push(SimCommand::Player {
                player: self.local_player,
                command: PlayerCommand::BuildStructure {
                    builders: builders.clone(),
                    structure_type,
                    tile: ghost.tile,
                    queued,
                },
            });
        }

        if out.is_empty() {
            if let Some(first) = slots.first() {
                self.toast = Some(TacticalToast {
                    text: String::from(
                        first
                            .display_invalid_reason()
                            .unwrap_or("Invalid terrain: cannot construct here"),
                    ),
                    is_smart_flank: false,
                    ttl_secs: 2.5,
                });
            }
            audio.trigger(SfxCue::ErrorAlert);
            return out;
        }

        if out.len() > 1 {
            let name = world
                .registry()
                .unit(structure_type)
                .map_or("structure", |p| p.display_name.as_str());
            let short_name = name.split(['—', '–']).next().unwrap_or(name).trim();
            self.toast = Some(TacticalToast {
                text: format!("Queued {}× {short_name}", out.len()),
                is_smart_flank: true,
                ttl_secs: 2.0,
            });
        }
        audio.trigger(SfxCue::BuildConfirm);
        if !shift_held {
            self.mode = CommandMode::Normal;
            self.build_ghost = None;
        }
        out
    }

    /// Issues an immediate `S` (Stop) command for all selected friendly units, preserving active
    /// Patrol targeting mode (resetting its point counter) while clearing other modal modes.
    #[must_use]
    pub fn issue_stop(&mut self) -> Option<SimCommand> {
        if self.mode == CommandMode::Patrol {
            self.patrol_points_placed = 0;
        } else {
            self.mode = CommandMode::Normal;
            self.patrol_points_placed = 0;
        }
        self.build_ghost = None;
        self.blink_binding = None;
        self.cancel_build_drag();
        self.cancel_rmb_drag();
        if self.selected.is_empty() {
            return None;
        }
        let units: Vec<UnitId> = self.selected.iter().copied().collect();
        self.clear_unit_waypoints(&units);
        let cancel_oid = self.alloc_order_id();
        self.record_unit_order_id(&units, cancel_oid);
        self.prune_ghost_routes_for_units(&units, cancel_oid);
        Some(SimCommand::Player {
            player: self.local_player,
            command: PlayerCommand::Stop { units },
        })
    }

    /// Records the latest authoritative local order ID for `units`.
    pub fn record_unit_order_id(&mut self, units: &[UnitId], order_id: OrderId) {
        for &uid in units {
            self.latest_order_by_unit.insert(uid, order_id);
        }
    }

    /// Returns `true` when `order_id` has been superseded by a newer order on ANY unit in `units`
    /// (preventing stale async Loop 4 `RefineRoute` / `SetFormation` / toast / ghost overrides).
    #[must_use]
    pub fn is_order_stale_for_units(&self, order_id: OrderId, units: &[UnitId]) -> bool {
        units.iter().any(|uid| {
            self.latest_order_by_unit
                .get(uid)
                .is_some_and(|&latest| latest.0 > order_id.0)
        })
    }

    /// Tracks unit membership of an active ghost route so subsequent overrides prune it cleanly.
    pub fn track_ghost_route_units(&mut self, order_id: OrderId, units: Vec<UnitId>) {
        if !units.is_empty() {
            self.ghost_route_units.insert(order_id, units);
        }
    }

    /// Removes any active ghost routes belonging to orders older than `new_order_id` that overlap `units`.
    pub fn prune_ghost_routes_for_units(&mut self, units: &[UnitId], new_order_id: OrderId) {
        if units.is_empty() {
            return;
        }
        let superseded: BTreeSet<OrderId> = self
            .ghost_route_units
            .iter()
            .filter_map(|(&oid, ghost_units)| {
                (oid.0 < new_order_id.0 && ghost_units.iter().any(|u| units.contains(u)))
                    .then_some(oid)
            })
            .collect();
        if !superseded.is_empty() {
            self.active_ghost_routes
                .retain(|g| !superseded.contains(&g.order_id));
            for oid in superseded {
                self.ghost_route_units.remove(&oid);
            }
        }
    }

    /// Keyboard/HUD engagement stance cycler (`O`), reading `primary_selected_unit` and emitting
    /// a visible [`TacticalToast`] naming the newly selected stance.
    #[must_use]
    pub fn cycle_stance(&mut self, world: &SimWorld) -> Option<SimCommand> {
        let first = self.primary_selected_unit(world)?;
        let cur = world.unit(first)?.stance;
        let next = match cur {
            Stance::Aggressive => Stance::Defensive,
            Stance::Defensive => Stance::HoldPosition,
            Stance::HoldPosition => Stance::HoldFire,
            Stance::HoldFire => Stance::Scout,
            Stance::Scout => Stance::ReturnFire,
            Stance::ReturnFire => Stance::Aggressive,
        };
        let units: Vec<UnitId> = self
            .selected
            .iter()
            .copied()
            .filter(|&id| {
                world
                    .unit(id)
                    .is_some_and(|u| self.can_control_unit(world, u))
            })
            .collect();
        if units.is_empty() {
            return None;
        }
        self.toast = Some(TacticalToast {
            text: format!("Stance: {}", stance_display_label(next)),
            is_smart_flank: true,
            ttl_secs: 2.0,
        });
        Some(SimCommand::Player {
            player: self.local_player,
            command: PlayerCommand::SetStance {
                units,
                stance: next,
            },
        })
    }

    /// HUD squad formation cycler for selected mobile units, cycling
    /// `Default -> TanksFront -> SpreadAntiSplash -> TightColumn -> Default`
    /// and emitting [`PlayerCommand::SetFormation`] plus a visible [`TacticalToast`].
    #[must_use]
    pub fn cycle_formation(&mut self, world: &SimWorld) -> Option<SimCommand> {
        let units: Vec<UnitId> = self
            .selected
            .iter()
            .copied()
            .filter(|&id| {
                world.unit(id).is_some_and(|u| {
                    !u.is_structure && !u.is_embarked() && self.can_control_unit(world, u)
                })
            })
            .collect();
        let primary = self
            .primary_selected_unit(world)
            .filter(|id| units.contains(id))
            .or_else(|| units.first().copied())?;
        let cur = world.unit(primary)?.formation;
        let next = match cur {
            Formation::Default => Formation::TanksFront,
            Formation::TanksFront => Formation::SpreadAntiSplash,
            Formation::SpreadAntiSplash => Formation::TightColumn,
            Formation::TightColumn => Formation::Default,
        };
        self.toast = Some(TacticalToast {
            text: format!("Formation: {}", formation_display_label(next)),
            is_smart_flank: true,
            ttl_secs: 2.0,
        });
        Some(SimCommand::Player {
            player: self.local_player,
            command: PlayerCommand::SetFormation {
                units,
                formation: next,
            },
        })
    }

    /// Sandbox action helper: emits [`SimCommand::SandboxSetHealth`] for every currently
    /// selected unit, scaling HP (and shield when `max_shield > 0`) to `percent` (`1..=100`).
    #[must_use]
    pub fn issue_sandbox_set_health_selected(
        &mut self,
        world: &SimWorld,
        percent: u8,
    ) -> Vec<SimCommand> {
        let pct = i64::from(percent.clamp(1, 100));
        let mut cmds = Vec::new();
        for &id in &self.selected {
            let Some(u) = world.unit(id) else {
                continue;
            };
            let max_hp = u.max_hp.max(1);
            let hp = i32::try_from((i64::from(max_hp) * pct) / 100)
                .unwrap_or(max_hp)
                .clamp(1, max_hp);
            let shield = (u.max_shield > 0).then(|| {
                i32::try_from((i64::from(u.max_shield) * pct) / 100)
                    .unwrap_or(u.max_shield)
                    .clamp(0, u.max_shield)
            });
            cmds.push(SimCommand::SandboxSetHealth {
                unit: u.id,
                hp,
                shield,
            });
        }
        let text = if cmds.is_empty() {
            String::from("Sandbox: Select units to adjust health")
        } else if pct >= 100 {
            format!("Sandbox: Restored health to 100% on {} unit(s)", cmds.len())
        } else {
            format!("Sandbox: Set health to {pct}% on {} unit(s)", cmds.len())
        };
        self.toast = Some(TacticalToast {
            text,
            is_smart_flank: true,
            ttl_secs: 2.5,
        });
        cmds
    }

    /// Sandbox action helper: emits [`SimCommand::SandboxStockpileOrdnance`] for selected
    /// ordnance-capable units (Nuke Silo, Anti-Nuke Launcher, or Modular Spider with an
    /// installed Anti-Nuke slot), falling back to all ordnance-capable units owned by
    /// `active_team` when none are selected.
    #[must_use]
    pub fn issue_sandbox_stockpile_ordnance(
        &mut self,
        world: &SimWorld,
        active_team: TeamId,
        count: u16,
    ) -> Vec<SimCommand> {
        let count = count.max(1);
        let is_ordnance_capable = |u: &UnitState| {
            let profile = world.unit_profile(u.unit_type);
            profile.nuke_spec.is_some()
                || profile.anti_nuke_spec.is_some()
                || u.modular_has_anti_nuke
        };

        let mut targets: Vec<UnitId> = self
            .selected
            .iter()
            .copied()
            .filter(|&id| world.unit(id).is_some_and(is_ordnance_capable))
            .collect();

        if targets.is_empty() {
            targets = world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| u.team == active_team && is_ordnance_capable(u))
                .map(|u| u.id)
                .collect();
            targets.sort_unstable();
        }

        let cmds: Vec<SimCommand> = targets
            .into_iter()
            .map(|unit| SimCommand::SandboxStockpileOrdnance { unit, count })
            .collect();

        let text = if cmds.is_empty() {
            String::from("Sandbox: No Nuke Silo or Anti-Nuke found")
        } else {
            format!(
                "Sandbox: Stockpiled +{count} ordnance on {} unit(s)",
                cmds.len()
            )
        };
        self.toast = Some(TacticalToast {
            text,
            is_smart_flank: true,
            ttl_secs: 2.5,
        });
        cmds
    }

    /// Triggers an immediate upgrade (`U`) on selected units with one upgrade branch.
    /// The mobile Bug Generator and buildings both declare `UnitSimProfile::upgrade_to`.
    ///
    /// When a structure has multiple upgrade branches (e.g. `turret_t1` -> T2 / Flame / Artillery),
    /// calling `U` displays an explicit HUD toast instructing the player to pick the desired branch
    /// tile in the command card instead of silently picking `.first()`.
    #[must_use]
    pub fn issue_upgrade_selected(&mut self, world: &SimWorld) -> Vec<SimCommand> {
        let mut cmds = Vec::new();
        let mut branching_names: Vec<String> = Vec::new();
        let max_tech = world.max_tech_level();
        for &id in &self.selected {
            let Some(u) = world.unit(id) else {
                continue;
            };
            if u.upgrade.is_some()
                || !world.can_admit_queued_work(u)
                || !self.can_control_unit(world, u)
            {
                continue;
            }
            let targets: Vec<UnitTypeId> = world
                .unit_profile(u.unit_type)
                .upgrade_to
                .iter()
                .copied()
                .filter(|&t| {
                    let tp = world.unit_profile(t);
                    tp.tech_level <= max_tech && (!tp.sandbox_only || world.is_sandbox())
                })
                .collect();
            if targets.len() == 1 {
                let target_type = targets[0];
                let cost = world
                    .registry()
                    .unit(target_type)
                    .map_or(0, |p| p.cost_credits.max(0));
                if world.player_credits(u.owner) < cost {
                    continue;
                }
                cmds.push(SimCommand::Player {
                    player: self.local_player,
                    command: PlayerCommand::UpgradeStructure {
                        structure: id,
                        target_type,
                    },
                });
            } else if targets.len() > 1 && branching_names.is_empty() {
                for &t in &targets {
                    let label = world
                        .registry()
                        .unit(t)
                        .map_or_else(|| format!("T{}", t.0), |p| p.display_name.clone());
                    branching_names.push(label);
                }
            }
        }
        if cmds.is_empty() && !branching_names.is_empty() {
            self.toast = Some(TacticalToast {
                text: format!("Select upgrade branch: {}", branching_names.join(" / ")),
                is_smart_flank: true,
                ttl_secs: 3.0,
            });
        }
        cmds
    }

    /// Triggers a specific upgrade branch (`target_type`) on compatible selected units.
    #[must_use]
    pub fn issue_upgrade_selected_to(
        &self,
        world: &SimWorld,
        target_type: UnitTypeId,
    ) -> Vec<SimCommand> {
        let max_tech = world.max_tech_level();
        let tp = world.unit_profile(target_type);
        if tp.tech_level > max_tech || (tp.sandbox_only && !world.is_sandbox()) {
            return Vec::new();
        }
        let cost = world
            .registry()
            .unit(target_type)
            .map_or(0, |p| p.cost_credits.max(0));
        let mut cmds = Vec::new();
        for &id in &self.selected {
            let Some(u) = world.unit(id) else {
                continue;
            };
            if u.upgrade.is_some()
                || !world.can_admit_queued_work(u)
                || !self.can_control_unit(world, u)
                || world.player_credits(u.owner) < cost
            {
                continue;
            }
            if world
                .unit_profile(u.unit_type)
                .upgrade_to
                .contains(&target_type)
            {
                cmds.push(SimCommand::Player {
                    player: self.local_player,
                    command: PlayerCommand::UpgradeStructure {
                        structure: id,
                        target_type,
                    },
                });
            }
        }
        cmds
    }

    /// Sells selected friendly structures (`V`), or strictly reverts eligible branched structures
    /// (`Shift+V`) when `prefer_revert` is `true` — NEVER falling back to selling non-revertible,
    /// under-construction, or already-upgrading/reverting structures!
    #[must_use]
    pub fn issue_sell_or_revert_selected(
        &mut self,
        world: &SimWorld,
        prefer_revert: bool,
    ) -> Vec<SimCommand> {
        let mut cmds = Vec::new();
        let mut total_refund = 0_i32;
        let mut any_combat_denial = false;
        for &id in &self.selected {
            let Some(u) = world.unit(id) else {
                continue;
            };
            if !u.is_structure || !self.can_control_unit(world, u) {
                continue;
            }
            let prof = world.unit_profile(u.unit_type);
            if prefer_revert {
                if prof.revert_to.is_some() && !u.under_construction && u.upgrade.is_none() {
                    cmds.push(SimCommand::Player {
                        player: self.local_player,
                        command: PlayerCommand::RevertStructure { structure: id },
                    });
                }
            } else if prof.role != UnitRole::CommandCenter {
                let (refund, combat_denial) = world.sale_quote(u);
                total_refund = total_refund.saturating_add(refund);
                any_combat_denial |= combat_denial;
                cmds.push(SimCommand::Player {
                    player: self.local_player,
                    command: PlayerCommand::SellStructure { structure: id },
                });
            }
        }
        if !cmds.is_empty() {
            self.toast = Some(TacticalToast {
                text: if prefer_revert {
                    format!("Reverting {} structure(s)", cmds.len())
                } else if any_combat_denial && total_refund == 0 {
                    format!("Selling {} structure(s) (+$0 — combat damaged)", cmds.len())
                } else {
                    format!("Selling {} structure(s) (+${total_refund})", cmds.len())
                },
                is_smart_flank: false,
                ttl_secs: 2.0,
            });
        }
        cmds
    }

    /// Cancels active construction (`CancelConstruction`), in-progress upgrade (`CancelUpgrade`),
    /// or the newest cancelable entry in `u.work_queue` / `u.production_queue` (`CancelWorkAction`,
    /// covering unit production, structure upgrades, Nukes, Anti-Nukes, Blink installation, and
    /// Bug Bee self-destruct) on selected controllable units (`Delete`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn issue_cancel_action_selected(&mut self, world: &SimWorld) -> Vec<SimCommand> {
        let mut cmds = Vec::new();
        let mut total_refund = 0_i32;
        for &id in &self.selected {
            let Some(u) = world.unit(id) else {
                continue;
            };
            if !self.can_control_unit(world, u) {
                continue;
            }
            let newest_work = u.work_queue.iter().rev().find_map(|item| {
                if !item.cancelable {
                    return None;
                }
                let target = match item.kind {
                    rw_sim::ActionWorkKind::ProduceUnit {
                        unit_type,
                        is_upgrade: false,
                    } => rw_types::CancelWorkTarget::ProduceUnit(unit_type),
                    rw_sim::ActionWorkKind::ProduceUnit {
                        unit_type,
                        is_upgrade: true,
                    } => rw_types::CancelWorkTarget::Upgrade(unit_type),
                    rw_sim::ActionWorkKind::BuildNuke => rw_types::CancelWorkTarget::BuildNuke,
                    rw_sim::ActionWorkKind::BuildAntiNuke => {
                        rw_types::CancelWorkTarget::BuildAntiNuke
                    }
                    rw_sim::ActionWorkKind::InstallBlink => {
                        rw_types::CancelWorkTarget::BlinkUpgrade
                    }
                    rw_sim::ActionWorkKind::BugBeeExplode { .. } => {
                        rw_types::CancelWorkTarget::BeeExplode
                    }
                    rw_sim::ActionWorkKind::LaunchNuke { .. } => {
                        rw_types::CancelWorkTarget::LaunchNuke
                    }
                    rw_sim::ActionWorkKind::DeployConvert { .. } => {
                        rw_types::CancelWorkTarget::DeployConvert
                    }
                    rw_sim::ActionWorkKind::TransformConvert { .. } => {
                        rw_types::CancelWorkTarget::TransformConvert
                    }
                    rw_sim::ActionWorkKind::NautilusSubmerge { .. } => {
                        rw_types::CancelWorkTarget::NautilusSubmerge
                    }
                    rw_sim::ActionWorkKind::CastBlink { .. } => {
                        rw_types::CancelWorkTarget::CastBlink
                    }
                    rw_sim::ActionWorkKind::LaunchScoutPod { .. } => {
                        rw_types::CancelWorkTarget::LaunchScoutPod
                    }
                };
                Some((target, item.paid_credits.max(0)))
            });
            // Preserve clean distinction on construction sites: cancel queued work items
            // (production, upgrades, ordnance) in LIFO order first while the site survives;
            // only cancel the structure's construction once its queue is empty.
            if u.is_structure
                && let Some(upg) = u.upgrade
                && newest_work.is_none_or(|(action, _)| {
                    matches!(action, rw_types::CancelWorkTarget::Upgrade(_))
                })
            {
                total_refund = total_refund.saturating_add(upg.paid_credits.max(0));
                cmds.push(SimCommand::Player {
                    player: self.local_player,
                    command: PlayerCommand::CancelUpgrade { structure: id },
                });
            } else if let Some((action, refund)) = newest_work {
                total_refund = total_refund.saturating_add(refund);
                cmds.push(SimCommand::Player {
                    player: self.local_player,
                    command: PlayerCommand::CancelWorkAction {
                        factory: id,
                        action,
                    },
                });
            } else if u.work_queue.is_empty()
                && let Some(last_item) = u.production_queue.last()
            {
                let unit_cost = if last_item.paid_credits > 0 {
                    last_item.paid_credits
                } else {
                    world
                        .registry()
                        .unit(last_item.unit_type)
                        .map_or(0, |p| p.cost_credits)
                };
                total_refund = total_refund.saturating_add(unit_cost.max(0));
                let action = if last_item.is_upgrade {
                    rw_types::CancelWorkTarget::Upgrade(last_item.unit_type)
                } else {
                    rw_types::CancelWorkTarget::ProduceUnit(last_item.unit_type)
                };
                cmds.push(SimCommand::Player {
                    player: self.local_player,
                    command: PlayerCommand::CancelWorkAction {
                        factory: id,
                        action,
                    },
                });
            } else if u.under_construction {
                total_refund =
                    total_refund.saturating_add(estimate_cancel_construction_refund(world, u));
                cmds.push(SimCommand::Player {
                    player: self.local_player,
                    command: PlayerCommand::CancelConstruction { structure: id },
                });
            }
        }
        if !cmds.is_empty() {
            self.toast = Some(TacticalToast {
                text: if total_refund > 0 {
                    format!("Cancelled {} action(s) (+${total_refund})", cmds.len())
                } else {
                    format!("Cancelled {} action(s)", cmds.len())
                },
                is_smart_flank: true,
                ttl_secs: 1.8,
            });
        }
        cmds
    }

    /// Starts independent immediate/moving unloading (`PlayerCommand::UnloadTransportNow`) on all
    /// selected loaded transports WITHOUT clearing their navigation waypoints.
    #[must_use]
    pub fn issue_unload_transport_now(&mut self, world: &SimWorld) -> Vec<SimCommand> {
        let transports: Vec<UnitId> = self
            .selected
            .iter()
            .copied()
            .filter(|&id| {
                world.unit(id).is_some_and(|u| {
                    self.can_control_unit(world, u)
                        && !u.is_embarked()
                        && !u.under_construction
                        && world.unit_profile(u.unit_type).transport_capacity > 0
                        && !u.passengers.is_empty()
                        && !u.unloading_active
                })
            })
            .collect();
        if transports.is_empty() {
            return Vec::new();
        }
        self.toast = Some(TacticalToast {
            text: format!("Unloading {} transport(s)", transports.len()),
            is_smart_flank: true,
            ttl_secs: 1.8,
        });
        vec![SimCommand::Player {
            player: self.local_player,
            command: PlayerCommand::UnloadTransportNow { transports },
        }]
    }

    /// Cancels active unloading (`PlayerCommand::CancelUnloadTransport`) on all selected
    /// unloading transports WITHOUT clearing their navigation waypoints.
    #[must_use]
    pub fn issue_cancel_unload_transport(&mut self, world: &SimWorld) -> Vec<SimCommand> {
        let transports: Vec<UnitId> = self
            .selected
            .iter()
            .copied()
            .filter(|&id| {
                world.unit(id).is_some_and(|u| {
                    self.can_control_unit(world, u)
                        && !u.is_embarked()
                        && world.unit_profile(u.unit_type).transport_capacity > 0
                        && (u.unloading_active || matches!(u.order, UnitOrder::UnloadAt { .. }))
                })
            })
            .collect();
        if transports.is_empty() {
            return Vec::new();
        }
        self.toast = Some(TacticalToast {
            text: format!("Cancelled unload on {} transport(s)", transports.len()),
            is_smart_flank: true,
            ttl_secs: 1.8,
        });
        vec![SimCommand::Player {
            player: self.local_player,
            command: PlayerCommand::CancelUnloadTransport { transports },
        }]
    }

    /// Toggles submerge/surface (`Z`) ONLY for selected surfaceable submarines
    /// (`can_submerge && !submerged_only`), inspecting live `submerge_target` and queued
    /// Nautilus dive/surface work so mid-transition toggles reverse cleanly.
    #[must_use]
    pub fn issue_toggle_submerge(&mut self, world: &SimWorld) -> Vec<SimCommand> {
        let mut subs = Vec::new();
        let mut any_surfaced = false;
        for &id in &self.selected {
            let Some(u) = world.unit(id) else {
                continue;
            };
            if !self.can_control_unit(world, u) {
                continue;
            }
            let prof = world.unit_profile(u.unit_type);
            let pending_nautilus_dive = u
                .work_queue
                .iter()
                .any(|w| matches!(w.kind, rw_sim::ActionWorkKind::NautilusSubmerge { .. }));
            if prof.can_submerge
                && !prof.submerged_only
                && (pending_nautilus_dive || world.can_toggle_submerge(id))
            {
                if !effective_submerge_intent(u) {
                    any_surfaced = true;
                }
                subs.push(id);
            }
        }
        if subs.is_empty() {
            return Vec::new();
        }
        let target_submerged = any_surfaced;
        self.toast = Some(TacticalToast {
            text: if target_submerged {
                format!("Submerging {} vessel(s)", subs.len())
            } else {
                format!("Surfacing {} vessel(s)", subs.len())
            },
            is_smart_flank: true,
            ttl_secs: 1.8,
        });
        vec![SimCommand::Player {
            player: self.local_player,
            command: PlayerCommand::SetSubmerged {
                units: subs,
                submerged: target_submerged,
            },
        }]
    }

    /// Tests whether an effect or legacy ability ID belongs on the Q/F hotkeys.
    #[must_use]
    pub fn is_active_combat_ability_code(code_name: &str) -> bool {
        let tail = code_name.rsplit_once(':').map_or(code_name, |(_, t)| t);
        !matches!(
            tail,
            "" | "module_install"
                | "module_upgrade"
                | "module_reclaim"
                | "install_blink"
                | "launch_nuke"
                | "gunship_install_blink"
                | "modular_reclaim_slot"
                | "modular_install_small_gun"
                | "modular_upgrade_small_gun_t2"
                | "modular_install_turret"
                | "modular_upgrade_turret_t2"
                | "modular_install_artillery"
                | "modular_install_lightning"
                | "modular_install_aa_turret"
                | "modular_upgrade_aa_turret_t2"
                | "modular_upgrade_aa_flak"
                | "modular_install_fabricator"
                | "modular_upgrade_fabricator_t2"
                | "modular_install_shield_gen"
                | "modular_install_laser_defense"
                | "modular_install_anti_nuke"
                | "modular_install_speed"
                | "modular_install_blink"
        )
    }

    /// Check whether the declared effect is unlocked on this unit.
    #[must_use]
    pub fn is_ability_available_on_unit(unit: &UnitState, effect: &str) -> bool {
        use rw_types::AbilityEffect as E;
        match E::parse(effect) {
            E::Unavailable => false,
            E::Blink => unit.modular_has_blink || unit.has_blink_upgrade,
            E::InstallBlink => !unit.has_blink_upgrade && unit.blink_install_ticks == 0,
            E::BugBeeExplode => unit.bee_explode_ticks == 0 && !unit.turrets.is_empty(),
            E::CancelAfterburner => unit.afterburner_ticks > 0,
            E::Afterburner => unit.afterburner_ticks == 0,
            _ => true,
        }
    }

    /// World-aware ability eligibility check delegating Modular Spider Blink availability
    /// (including installing Blink sockets, cooldowns, queued Blink, and target range/passability)
    /// directly to `SimWorld`.
    #[must_use]
    pub fn is_ability_available_in_world(
        world: &SimWorld,
        unit: &UnitState,
        ability: &rw_types::AbilityProto,
        target: Option<Vec2Fx>,
    ) -> bool {
        world
            .action_availability(unit.id, ability.id, target, None)
            .available()
    }

    /// Whether this cast requires a ground or unit target.
    #[must_use]
    pub fn ability_requires_target(world: &SimWorld, ability_id: AbilityId) -> bool {
        world
            .ability(ability_id)
            .is_some_and(rw_types::AbilityProto::requires_target)
    }

    /// Activates `ability_id` for all selected units that possess it: enters
    /// [`CommandMode::AbilityTarget`] if the ability needs a target coordinate, or emits
    /// `PlayerCommand::UseAbility` immediately for self-cast / install abilities.
    pub fn trigger_ability(
        &mut self,
        world: &SimWorld,
        ability_id: AbilityId,
        audio: &mut SynthAudioEngine,
    ) -> Vec<SimCommand> {
        let Some(ab_proto) = world.ability(ability_id) else {
            return Vec::new();
        };
        let casters: Vec<UnitId> = self
            .selected
            .iter()
            .copied()
            .filter(|&id| {
                world.unit(id).is_some_and(|u| {
                    self.can_control_unit(world, u)
                        && !u.under_construction
                        && world
                            .unit_abilities(u.unit_type)
                            .any(|ab| ab.id == ability_id)
                        && Self::is_ability_available_in_world(world, u, ab_proto, None)
                })
            })
            .collect();
        if casters.is_empty() {
            return Vec::new();
        }
        if Self::ability_requires_target(world, ability_id) {
            self.blink_binding = None;
            self.build_ghost = None;
            self.cancel_build_drag();
            self.patrol_points_placed = 0;
            self.mode = CommandMode::AbilityTarget(ability_id);
            audio.trigger(SfxCue::UiClick);
            return Vec::new();
        }
        let ab_name = world.ability(ability_id).map_or_else(
            || String::from("Ability"),
            |a| {
                let tail = a
                    .code_name
                    .rsplit_once(':')
                    .map_or(a.code_name.as_str(), |(_, t)| t);
                tail.split('_')
                    .filter(|s| !s.is_empty())
                    .map(|w| {
                        let mut chars = w.chars();
                        match chars.next() {
                            Some(first) => {
                                format!("{}{}", first.to_ascii_uppercase(), chars.as_str())
                            }
                            None => String::new(),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            },
        );
        self.toast = Some(TacticalToast {
            text: format!("Activated: {ab_name}"),
            is_smart_flank: true,
            ttl_secs: 2.0,
        });
        audio.trigger(SfxCue::BuildConfirm);
        vec![SimCommand::Player {
            player: self.local_player,
            command: PlayerCommand::UseAbility {
                units: casters,
                ability: ability_id,
                target_point: None,
                target_unit: None,
            },
        }]
    }

    /// Dedicated orders do not occupy an ability hotkey, even when declared first.
    pub(crate) fn card_abilities<'a>(
        world: &'a SimWorld,
        unit: &'a UnitState,
    ) -> impl Iterator<Item = (usize, &'a rw_types::AbilityProto)> + 'a {
        let profile = world.unit_profile(unit.unit_type);
        world
            .unit_abilities(unit.unit_type)
            .enumerate()
            .filter(move |(_, ability)| {
                use rw_types::AbilityEffect as E;
                let dedicated = match ability.effect_kind() {
                    E::LaunchNuke => profile.nuke_spec.is_some(),
                    E::SubmergeToggle => profile.can_submerge && !profile.submerged_only,
                    E::Revert => profile.revert_to.is_some(),
                    _ => false,
                };
                !dedicated
                    && world.action_availability(unit.id, ability.id, None, None)
                        != rw_sim::ActionAvailability::Hidden
            })
    }

    /// Triggers the `slot_idx`-th active combat/tactical ability of the focused selected unit (`Q`/`F`).
    ///
    /// Strictly excludes passive/install/upgrade/reclaim abilities (`modular_install_*`,
    /// `modular_upgrade_*`, `modular_reclaim_slot`, `gunship_install_blink`) and verifies live
    /// unlock flags (`modular_has_blink`, `has_blink_upgrade`, `afterburner_ticks`) so `Q`/`F`
    /// reliably casts Blink/Deploy/Afterburner without misfiring upgrades.
    pub fn trigger_ability_slot(
        &mut self,
        world: &SimWorld,
        slot_idx: usize,
        audio: &mut SynthAudioEngine,
    ) -> Vec<SimCommand> {
        let Some(primary_id) = self.primary_selected_unit(world) else {
            return Vec::new();
        };
        let Some(primary_unit) = world.unit(primary_id) else {
            return Vec::new();
        };
        if !self.can_control_unit(world, primary_unit) || primary_unit.under_construction {
            return Vec::new();
        }
        let Some(chosen) = Self::card_abilities(world, primary_unit)
            .filter(|(_, ab)| Self::is_active_combat_ability_code(ability_effect(ab)))
            .nth(slot_idx)
            .map(|(_, ab)| ab.id)
        else {
            return Vec::new();
        };
        self.trigger_ability(world, chosen, audio)
    }

    /// Cycles [`Self::active_rally_mode`] (`Move` -> `AttackMove` -> `Patrol` -> `Move`).
    pub const fn cycle_rally_mode(&mut self) -> RallyMode {
        self.active_rally_mode = match self.active_rally_mode {
            RallyMode::Move => RallyMode::AttackMove,
            RallyMode::AttackMove => RallyMode::Patrol,
            RallyMode::Patrol => RallyMode::Move,
        };
        self.active_rally_mode
    }

    /// Emits a deterministic lockstep-synced [`PlayerCommand::TeamPing`] while also adding an
    /// immediate local visual ping & recording the tactical event coordinate for `Space`.
    #[must_use]
    pub fn emit_synced_team_ping(
        &mut self,
        world_pos: [f32; 2],
        kind: PingKind,
        label: &str,
        audio: &mut SynthAudioEngine,
    ) -> SimCommand {
        self.add_team_ping(world_pos, label, audio);
        SimCommand::Player {
            player: self.local_player,
            command: PlayerCommand::TeamPing {
                point: vec2_from_f32(world_pos),
                kind,
            },
        }
    }

    fn suppress_pan_if_bound(&mut self, key: KeyCode) {
        if self.keybinds.is_camera_pan_chord(key, KeyModifiers::NONE) {
            self.suppressed_pan_keys.insert(key);
        }
    }

    /// Dispatches a single GUI-independent key press through [`Self::keybinds`].
    ///
    /// Shared by both the live `egui` HUD and automated headless parity tests so every single
    /// shortcut has a single canonical source of truth.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn dispatch_key_press(
        &mut self,
        world: &SimWorld,
        key: KeyCode,
        mods: KeyModifiers,
        now_secs: f64,
        nukes_enabled: bool,
        audio: &mut SynthAudioEngine,
    ) -> KeyDispatchOutcome {
        let mut out = KeyDispatchOutcome::default();
        let is_observer = self.is_local_observer(world);

        // 1. Control groups 0..=9 (honoring customizable number-row / numpad / modifier settings, `UI-028`)
        if let Some((slot, op)) = self.keybinds.match_control_group_op(key, mods) {
            let (_count, centered) = self.press_control_group_op(slot, op, world, now_secs);
            self.build_grid_page = 0;
            out.control_group_slot = Some(slot);
            out.centered_camera = centered;
            audio.trigger(SfxCue::UnitSelect);
            return out;
        }

        // 1b. Camera location bookmarks 1..=4 (Ctrl+F5..F8 save, Shift+F5..F8 recall)
        if let Some(bm_slot) = match key {
            KeyCode::F5 => Some(0),
            KeyCode::F6 => Some(1),
            KeyCode::F7 => Some(2),
            KeyCode::F8 => Some(3),
            _ => None,
        } {
            if mods.ctrl && !mods.shift && !mods.alt {
                let _ = self.save_camera_bookmark(bm_slot);
                self.toast = Some(TacticalToast {
                    text: format!("Saved camera bookmark {}", bm_slot + 1),
                    is_smart_flank: false,
                    ttl_secs: 2.0,
                });
                audio.trigger(SfxCue::UiClick);
                return out;
            }
            if mods.shift && !mods.ctrl && !mods.alt {
                if self.recall_camera_bookmark(bm_slot) {
                    out.centered_camera = true;
                    audio.trigger(SfxCue::UiClick);
                } else {
                    self.toast = Some(TacticalToast {
                        text: format!(
                            "Camera bookmark {} is empty (press Ctrl+F{} to save)",
                            bm_slot + 1,
                            bm_slot + 5
                        ),
                        is_smart_flank: false,
                        ttl_secs: 2.2,
                    });
                    audio.trigger(SfxCue::ErrorAlert);
                }
                return out;
            }
        }

        // 2. System & Overlays (checked first so Pause/F1/F3/Esc/Enter work universally)
        if self
            .keybinds
            .matches_press(KeyAction::ToggleKeybindsOverlay, key, mods)
        {
            if self.show_help_modal {
                return out;
            }
            let closing = self.show_keybinds_overlay;
            self.show_keybinds_overlay = !closing;
            if closing {
                self.pending_rebind = None;
                if self.return_to_pause_after_keybinds {
                    self.return_to_pause_after_keybinds = false;
                    self.show_pause_menu = true;
                }
            }
            out.matched_action = Some(KeyAction::ToggleKeybindsOverlay);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::ToggleProfilerOverlay, key, mods)
        {
            self.show_profiler_overlay = !self.show_profiler_overlay;
            out.matched_action = Some(KeyAction::ToggleProfilerOverlay);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::ToggleTeamChat, key, mods)
        {
            self.chat_team_only = true;
            self.chat_open = !self.chat_open;
            if self.chat_open {
                // Auto-unhide HUD when opening chat so Hide UI + Chat can NEVER deadlock input!
                self.hide_ui = false;
                self.hide_ui_temp = false;
                self.hide_ui_temp_remaining_secs = 0.0;
            }
            out.matched_action = Some(KeyAction::ToggleTeamChat);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::ToggleChat, key, mods)
        {
            self.chat_team_only = false;
            self.chat_open = !self.chat_open;
            if self.chat_open {
                // Auto-unhide HUD when opening chat so Hide UI + Chat can NEVER deadlock input!
                self.hide_ui = false;
                self.hide_ui_temp = false;
                self.hide_ui_temp_remaining_secs = 0.0;
            }
            out.matched_action = Some(KeyAction::ToggleChat);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::HideUiTemp, key, mods)
        {
            if self.hide_ui || self.hide_ui_temp {
                self.hide_ui = false;
                self.hide_ui_temp = false;
                self.hide_ui_temp_remaining_secs = 0.0;
            } else {
                self.hide_ui_temp = true;
                self.hide_ui_temp_remaining_secs = 3.0;
            }
            out.matched_action = Some(KeyAction::HideUiTemp);
            out.toggle_hide_ui = true;
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::ToggleHideUi, key, mods)
        {
            self.hide_ui = !self.hide_ui;
            self.hide_ui_temp = false;
            self.hide_ui_temp_remaining_secs = 0.0;
            out.matched_action = Some(KeyAction::ToggleHideUi);
            out.toggle_hide_ui = true;
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self.keybinds.matches_press(KeyAction::QuickSave, key, mods) {
            if is_observer {
                return out;
            }
            out.matched_action = Some(KeyAction::QuickSave);
            out.quick_save = true;
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::NextMusicTrack, key, mods)
        {
            out.matched_action = Some(KeyAction::NextMusicTrack);
            out.next_music_track = true;
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::SandboxToggleInvincible, key, mods)
        {
            if is_observer {
                return out;
            }
            out.matched_action = Some(KeyAction::SandboxToggleInvincible);
            out.toggle_sandbox_invincible = true;
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::CaptureHiResScreenshot, key, mods)
        {
            out.matched_action = Some(KeyAction::CaptureHiResScreenshot);
            out.capture_screenshot = Some(true);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::CaptureScreenshot, key, mods)
        {
            out.matched_action = Some(KeyAction::CaptureScreenshot);
            out.capture_screenshot = Some(false);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::CancelOrClear, key, mods)
        {
            if key == KeyCode::F10 {
                let opening = !self.show_pause_menu;
                self.show_pause_menu = opening;
                self.confirm_surrender_modal = false;
                self.return_to_pause_after_keybinds = false;
                self.show_in_game_settings = false;
                self.show_players_panel = false;
                self.show_help_modal = false;
                self.show_keybinds_overlay = false;
                self.pending_rebind = None;
                self.chat_open = false;
                self.show_ping_palette = false;
                if opening {
                    self.hide_ui = false;
                    self.hide_ui_temp = false;
                    self.hide_ui_temp_remaining_secs = 0.0;
                }
                out.toggled_pause_menu = true;
            } else if self.hide_ui || self.hide_ui_temp {
                self.hide_ui = false;
                self.hide_ui_temp = false;
                self.hide_ui_temp_remaining_secs = 0.0;
                out.toggle_hide_ui = true;
            } else if self.show_ping_palette {
                self.show_ping_palette = false;
            } else if self.chat_open {
                self.chat_open = false;
                self.chat_draft.clear();
            } else if self.show_help_modal {
                self.show_help_modal = false;
            } else if self.show_keybinds_overlay {
                self.show_keybinds_overlay = false;
                self.pending_rebind = None;
                if self.return_to_pause_after_keybinds {
                    self.return_to_pause_after_keybinds = false;
                    self.show_pause_menu = true;
                }
            } else if self.show_in_game_settings {
                self.show_in_game_settings = false;
            } else if self.show_players_panel {
                self.show_players_panel = false;
            } else if self.confirm_surrender_modal {
                self.confirm_surrender_modal = false;
            } else if self.show_pause_menu {
                self.show_pause_menu = false;
                out.toggled_pause_menu = true;
            } else if self.mode != CommandMode::Normal {
                self.mode = CommandMode::Normal;
                self.build_ghost = None;
                self.cancel_build_drag();
            } else if !self.selected.is_empty() {
                self.selected.clear();
                self.active_subgroup_type = None;
                self.build_grid_page = 0;
            } else {
                self.show_pause_menu = true;
                out.toggled_pause_menu = true;
            }
            out.matched_action = Some(KeyAction::CancelOrClear);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::TogglePause, key, mods)
        {
            out.matched_action = Some(KeyAction::TogglePause);
            out.toggle_pause = true;
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self.keybinds.matches_press(KeyAction::SpeedUp, key, mods) {
            out.matched_action = Some(KeyAction::SpeedUp);
            out.speed_delta = 1;
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self.keybinds.matches_press(KeyAction::SpeedDown, key, mods) {
            out.matched_action = Some(KeyAction::SpeedDown);
            out.speed_delta = -1;
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self.keybinds.matches_press(KeyAction::MapPing, key, mods) {
            if is_observer {
                return out;
            }
            self.mode = CommandMode::TeamPing;
            out.matched_action = Some(KeyAction::MapPing);
            out.ping_requested = true;
            audio.trigger(SfxCue::UiClick);
            return out;
        }

        // 3. Selection hotkeys (modifier chords checked before plain order letters)
        if self
            .keybinds
            .matches_press(KeyAction::SelectCommandCenter, key, mods)
        {
            out.centered_camera = self.select_command_center(world, true);
            out.matched_action = Some(KeyAction::SelectCommandCenter);
            audio.trigger(SfxCue::UnitSelect);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::SelectIdleBuilder, key, mods)
        {
            let found = self.select_next_idle_builder(world, true);
            out.centered_camera = found.is_some();
            out.matched_action = Some(KeyAction::SelectIdleBuilder);
            if found.is_some() {
                audio.trigger(SfxCue::UnitSelect);
            }
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::CycleExtractors, key, mods)
        {
            let found = self.select_next_extractor(world, true);
            out.centered_camera = found.is_some();
            out.matched_action = Some(KeyAction::CycleExtractors);
            if found.is_some() {
                audio.trigger(SfxCue::UnitSelect);
            }
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::CycleFabricators, key, mods)
        {
            let found = self.select_next_upgradable_fabricator(world, true);
            out.centered_camera = found.is_some();
            out.matched_action = Some(KeyAction::CycleFabricators);
            if found.is_some() {
                audio.trigger(SfxCue::UnitSelect);
            }
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::CycleLandFactories, key, mods)
        {
            let found = self.select_next_land_factory(world, true);
            out.centered_camera = found.is_some();
            out.matched_action = Some(KeyAction::CycleLandFactories);
            if found.is_some() {
                audio.trigger(SfxCue::UnitSelect);
            }
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::CycleAirFactories, key, mods)
        {
            let found = self.select_next_air_factory(world, true);
            out.centered_camera = found.is_some();
            out.matched_action = Some(KeyAction::CycleAirFactories);
            if found.is_some() {
                audio.trigger(SfxCue::UnitSelect);
            }
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::SelectAllCombatUnits, key, mods)
        {
            let _ = self.select_all_combat_units(world);
            out.matched_action = Some(KeyAction::SelectAllCombatUnits);
            audio.trigger(SfxCue::UnitSelect);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::SelectAllSameTypeOnMap, key, mods)
        {
            if let Some(target_type) = self.active_subgroup_type.or_else(|| {
                self.selected
                    .iter()
                    .next()
                    .and_then(|&id| world.unit(id).map(|u| u.unit_type))
            }) {
                let _ = self.select_all_same_type_on_map(world, target_type, false);
                audio.trigger(SfxCue::UnitSelect);
            }
            out.matched_action = Some(KeyAction::SelectAllSameTypeOnMap);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::SelectAllLandUnits, key, mods)
        {
            let _ = self.select_combat_units_by_domain(world, DomainSelectionFilter::Land);
            out.matched_action = Some(KeyAction::SelectAllLandUnits);
            audio.trigger(SfxCue::UnitSelect);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::SelectAllAirUnits, key, mods)
        {
            let _ = self.select_combat_units_by_domain(world, DomainSelectionFilter::Air);
            out.matched_action = Some(KeyAction::SelectAllAirUnits);
            audio.trigger(SfxCue::UnitSelect);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::SelectAllNavalUnits, key, mods)
        {
            let _ = self.select_combat_units_by_domain(world, DomainSelectionFilter::Naval);
            out.matched_action = Some(KeyAction::SelectAllNavalUnits);
            audio.trigger(SfxCue::UnitSelect);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::SelectAllBuilders, key, mods)
        {
            let _ = self.select_all_builders(world);
            out.matched_action = Some(KeyAction::SelectAllBuilders);
            audio.trigger(SfxCue::UnitSelect);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::SelectAllFactories, key, mods)
        {
            let _ = self.select_all_factories(world);
            out.matched_action = Some(KeyAction::SelectAllFactories);
            audio.trigger(SfxCue::UnitSelect);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::CycleSelectionSubgroupReverse, key, mods)
        {
            let _ = self.cycle_selection_subgroup_dir(world, true);
            out.matched_action = Some(KeyAction::CycleSelectionSubgroupReverse);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::CycleSelectionSubgroup, key, mods)
        {
            let _ = self.cycle_selection_subgroup(world);
            out.matched_action = Some(KeyAction::CycleSelectionSubgroup);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::UngroupSelected, key, mods)
        {
            let _ = self.ungroup_selected();
            out.matched_action = Some(KeyAction::UngroupSelected);
            audio.trigger(SfxCue::UiClick);
            return out;
        }

        // 4. Camera Jump / Center shortcuts
        if self
            .keybinds
            .matches_press(KeyAction::CenterCommandCenter, key, mods)
        {
            out.centered_camera = self.center_on_command_center(world);
            out.matched_action = Some(KeyAction::CenterCommandCenter);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::DeselectAll, key, mods)
        {
            self.selected.clear();
            self.active_subgroup_type = None;
            self.build_grid_page = 0;
            if self.mode != CommandMode::Normal {
                self.mode = CommandMode::Normal;
                self.build_ghost = None;
                self.cancel_build_drag();
            }
            out.matched_action = Some(KeyAction::DeselectAll);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::JumpToLastEvent, key, mods)
        {
            out.jump_notification = true;
            out.centered_camera = self.jump_to_last_event_or_selection(world);
            out.matched_action = Some(KeyAction::JumpToLastEvent);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::CenterOnSelected, key, mods)
        {
            out.centered_camera = self.center_on_selected(world);
            out.matched_action = Some(KeyAction::CenterOnSelected);
            return out;
        }

        // Read-only Spectators / Observers can pan, inspect, and chat, but NEVER dispatch gameplay
        // unit orders, builds, abilities, or command-card slots!
        if is_observer {
            return out;
        }

        // 5. Tactical Command Hotkeys (guarded on capable selected units; Shift pass-through on queueables)
        let has_mobile = self.selected.iter().any(|&id| {
            world
                .unit(id)
                .is_some_and(|u| !u.is_structure && self.can_control_unit(world, u))
        });
        // P2CU-121: AttackMove requires at least one selected unit that is BOTH mobile AND armed.
        let has_mobile_attacker = self.selected.iter().any(|&id| {
            world.unit(id).is_some_and(|u| {
                !u.is_structure
                    && self.can_control_unit(world, u)
                    && (world
                        .registry()
                        .unit(u.unit_type)
                        .is_some_and(|p| !p.weapons.is_empty())
                        || u.modular_has_weapon())
            })
        });
        if self
            .keybinds
            .matches_queueable_order_press(KeyAction::AttackMove, key, mods)
            && has_mobile_attacker
        {
            self.suppress_pan_if_bound(key);
            self.mode = CommandMode::AttackMove;
            self.patrol_points_placed = 0;
            self.build_ghost = None;
            self.cancel_build_drag();
            out.matched_action = Some(KeyAction::AttackMove);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        let has_controllable = self.selected.iter().any(|&id| {
            world
                .unit(id)
                .is_some_and(|u| self.can_control_unit(world, u))
        });
        if self.keybinds.matches_press(KeyAction::Stop, key, mods) && has_controllable {
            self.suppress_pan_if_bound(key);
            if let Some(cmd) = self.issue_stop() {
                out.commands.push(cmd);
            }
            out.matched_action = Some(KeyAction::Stop);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_queueable_order_press(KeyAction::Patrol, key, mods)
            && has_mobile
        {
            self.suppress_pan_if_bound(key);
            self.mode = CommandMode::Patrol;
            self.patrol_points_placed = 0;
            out.matched_action = Some(KeyAction::Patrol);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_queueable_order_press(KeyAction::Guard, key, mods)
            && has_mobile
        {
            self.suppress_pan_if_bound(key);
            self.mode = CommandMode::Guard;
            out.matched_action = Some(KeyAction::Guard);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        let has_repairer = self.selected.iter().any(|&id| {
            world.unit(id).is_some_and(|u| {
                if !self.can_control_unit(world, u) {
                    return false;
                }
                let p = world.unit_profile(u.unit_type);
                p.repair_per_sec > Fixed::ZERO || p.build_power > 0
            })
        });
        if self
            .keybinds
            .matches_queueable_order_press(KeyAction::Repair, key, mods)
            && has_repairer
        {
            self.suppress_pan_if_bound(key);
            self.mode = CommandMode::Repair;
            out.matched_action = Some(KeyAction::Repair);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        let has_reclaimer = self.selected.iter().any(|&id| {
            world
                .unit(id)
                .is_some_and(|u| self.can_control_unit(world, u) && world.can_reclaim_actor(u))
        });
        if self
            .keybinds
            .matches_queueable_order_press(KeyAction::Reclaim, key, mods)
            && has_reclaimer
        {
            self.suppress_pan_if_bound(key);
            self.mode = CommandMode::Reclaim;
            out.matched_action = Some(KeyAction::Reclaim);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self.keybinds.matches_press(KeyAction::Upgrade, key, mods) {
            self.suppress_pan_if_bound(key);
            out.commands = self.issue_upgrade_selected(world);
            out.matched_action = Some(KeyAction::Upgrade);
            if !out.commands.is_empty() {
                audio.trigger(SfxCue::BuildConfirm);
            }
            return out;
        }
        let exact_sell = self
            .keybinds
            .matches_press(KeyAction::SellStructure, key, mods);
        let shift_revert = !exact_sell
            && mods.shift
            && !self.keybinds.has_exact_binding(key, mods)
            && self.keybinds.matches_press(
                KeyAction::SellStructure,
                key,
                KeyModifiers {
                    shift: false,
                    ..mods
                },
            );
        if exact_sell || shift_revert {
            self.suppress_pan_if_bound(key);
            out.commands = self.issue_sell_or_revert_selected(world, shift_revert);
            out.matched_action = Some(KeyAction::SellStructure);
            if !out.commands.is_empty() {
                audio.trigger(SfxCue::UiClick);
            }
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::CancelAction, key, mods)
        {
            self.suppress_pan_if_bound(key);
            out.commands = self.issue_cancel_action_selected(world);
            out.matched_action = Some(KeyAction::CancelAction);
            if !out.commands.is_empty() {
                audio.trigger(SfxCue::UiClick);
            }
            return out;
        }
        let has_producer = self.selected.iter().any(|&id| {
            world.unit(id).is_some_and(|u| {
                if !self.can_control_unit(world, u) {
                    return false;
                }
                let p = world.unit_profile(u.unit_type);
                matches!(p.role, UnitRole::Factory | UnitRole::CommandCenter)
                    || !p.can_produce.is_empty()
            })
        });
        if self.keybinds.matches_press(KeyAction::SetRally, key, mods) && has_producer {
            self.suppress_pan_if_bound(key);
            self.mode = CommandMode::SetRally;
            out.matched_action = Some(KeyAction::SetRally);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::ToggleSubmerge, key, mods)
        {
            self.suppress_pan_if_bound(key);
            out.commands = self.issue_toggle_submerge(world);
            out.matched_action = Some(KeyAction::ToggleSubmerge);
            if !out.commands.is_empty() {
                audio.trigger(SfxCue::UiClick);
            }
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::UseAbility1, key, mods)
        {
            self.suppress_pan_if_bound(key);
            out.commands = self.trigger_ability_slot(world, 0, audio);
            out.matched_action = Some(KeyAction::UseAbility1);
            return out;
        }
        if self
            .keybinds
            .matches_press(KeyAction::UseAbility2, key, mods)
        {
            self.suppress_pan_if_bound(key);
            out.commands = self.trigger_ability_slot(world, 1, audio);
            out.matched_action = Some(KeyAction::UseAbility2);
            return out;
        }
        let has_loadable = self.selected.iter().any(|&id| {
            world.unit(id).is_some_and(|u| {
                let prof = world.unit_profile(u.unit_type);
                !u.is_structure
                    && self.can_control_unit(world, u)
                    && prof.transport_capacity == 0
                    && prof.transport_slot_cost > 0
            })
        });
        if self
            .keybinds
            .matches_queueable_order_press(KeyAction::LoadTransport, key, mods)
            && has_loadable
        {
            self.suppress_pan_if_bound(key);
            self.mode = CommandMode::LoadTransport;
            out.matched_action = Some(KeyAction::LoadTransport);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        let has_transport = self.selected.iter().any(|&id| {
            world.unit(id).is_some_and(|u| {
                self.can_control_unit(world, u)
                    && world.unit_profile(u.unit_type).transport_capacity > 0
            })
        });
        if self
            .keybinds
            .matches_queueable_order_press(KeyAction::UnloadTransport, key, mods)
            && has_transport
        {
            self.suppress_pan_if_bound(key);
            if self.mode == CommandMode::UnloadTransport {
                // Second press of UnloadTransport triggers immediate/moving unload (or cancels
                // an active unload) without requiring pixel-sniping or wiping waypoints (`[H-1]`).
                let cancel_cmds = self.issue_cancel_unload_transport(world);
                if cancel_cmds.is_empty() {
                    out.commands = self.issue_unload_transport_now(world);
                } else {
                    out.commands = cancel_cmds;
                }
                self.mode = CommandMode::Normal;
            } else {
                self.mode = CommandMode::UnloadTransport;
            }
            out.matched_action = Some(KeyAction::UnloadTransport);
            audio.trigger(SfxCue::UiClick);
            return out;
        }
        let has_armed_nuke_silo = self.selected.iter().any(|&id| {
            world.unit(id).is_some_and(|u| {
                self.can_control_unit(world, u)
                    && !u.under_construction
                    && u.stored_nukes > 0
                    && world.unit_profile(u.unit_type).nuke_spec.is_some()
            })
        });
        if self
            .keybinds
            .matches_press(KeyAction::LaunchNuke, key, mods)
            && nukes_enabled
            && world.nukes_allowed()
            && world.config().nukes_enabled
            && has_armed_nuke_silo
        {
            self.suppress_pan_if_bound(key);
            self.mode = CommandMode::NukeTarget;
            out.matched_action = Some(KeyAction::LaunchNuke);
            audio.trigger(SfxCue::NukeWarning);
            return out;
        }
        if self
            .keybinds
            .matches_queueable_order_press(KeyAction::OpenBuildMenu, key, mods)
        {
            if matches!(self.mode, CommandMode::BuildPlacement(_)) {
                self.suppress_pan_if_bound(key);
                self.mode = CommandMode::Normal;
                self.build_ghost = None;
                self.cancel_build_drag();
                out.matched_action = Some(KeyAction::OpenBuildMenu);
                audio.trigger(SfxCue::UiClick);
                return out;
            }
            let max_tech = world.max_tech_level();
            let nukes_ok = nukes_enabled && world.nukes_allowed() && world.config().nukes_enabled;
            let pick_build_for = |u: &UnitState| -> Option<UnitTypeId> {
                if u.is_structure || u.under_construction || !self.can_control_unit(world, u) {
                    return None;
                }
                let p = world.unit_profile(u.unit_type);
                if !p.can_build_structures || p.is_structure || p.role == UnitRole::RepairBay {
                    return None;
                }
                let is_builder =
                    !p.can_build.is_empty() || p.build_power > 0 || p.role == UnitRole::Builder;
                if !is_builder {
                    return None;
                }
                p.can_build.iter().copied().find(|&st| {
                    let sp = world.unit_profile(st);
                    sp.is_structure
                        && sp.tech_level <= max_tech
                        && (!sp.sandbox_only || world.is_sandbox())
                        && (nukes_ok || (sp.nuke_spec.is_none() && sp.anti_nuke_spec.is_none()))
                })
            };
            let preferred = self
                .primary_selected_unit(world)
                .and_then(|id| world.unit(id))
                .and_then(pick_build_for)
                .or_else(|| {
                    self.selected
                        .iter()
                        .filter_map(|&id| world.unit(id))
                        .find_map(pick_build_for)
                });
            if let Some(structure_type) = preferred {
                self.suppress_pan_if_bound(key);
                self.build_grid_tab = BuildGridTab::Build;
                self.build_grid_page = 0;
                self.mode = CommandMode::BuildPlacement(structure_type);
                out.matched_action = Some(KeyAction::OpenBuildMenu);
                audio.trigger(SfxCue::UiClick);
                return out;
            }
        }

        // 6. Command-Card Slot Hotkeys 1..10 (`Z, X, C, V, B, N, M, J, K, L`)
        if !self.selected.is_empty() {
            for (slot_idx, &slot_action) in KeyAction::COMMAND_SLOTS.iter().enumerate() {
                if self
                    .keybinds
                    .matches_command_slot_press(slot_action, key, mods)
                {
                    self.suppress_pan_if_bound(key);
                    out.matched_action = Some(slot_action);
                    out.command_slot = Some(slot_idx);
                    return out;
                }
            }
        }

        // A custom binding shared with a command slot must leave the card usable.
        let has_armed_structure = self.selected.iter().any(|&id| {
            world.unit(id).is_some_and(|u| {
                u.is_structure
                    && self.can_control_unit(world, u)
                    && (world
                        .registry()
                        .unit(u.unit_type)
                        .is_some_and(|p| !p.weapons.is_empty())
                        || u.modular_has_weapon())
            })
        });
        if self.enable_stance_cycle_hotkey
            && (has_mobile || has_armed_structure)
            && self
                .keybinds
                .matches_press(KeyAction::CycleStance, key, mods)
        {
            self.suppress_pan_if_bound(key);
            if let Some(cmd) = self.cycle_stance(world) {
                out.commands.push(cmd);
            }
            out.matched_action = Some(KeyAction::CycleStance);
            audio.trigger(SfxCue::UiClick);
        }

        out
    }

    /// Handles a left-click when a modal command mode (`A`, `P`, `G`, `B`, `R`, `E`, `L`, `X`, `N`, `Ping`) is active.
    #[allow(clippy::too_many_lines)]
    pub fn confirm_modal_command(
        &mut self,
        world: &SimWorld,
        world_pos: [f32; 2],
        shift_held: bool,
        audio: &mut SynthAudioEngine,
    ) -> Vec<SimCommand> {
        self.confirm_modal_command_with_rules(world, world_pos, shift_held, true, audio)
    }

    /// Handles a left-click when a modal command mode is active, enforcing match rules (`nukes_enabled`).
    #[allow(clippy::too_many_lines)]
    pub fn confirm_modal_command_with_rules(
        &mut self,
        world: &SimWorld,
        world_pos: [f32; 2],
        shift_held: bool,
        nukes_enabled: bool,
        audio: &mut SynthAudioEngine,
    ) -> Vec<SimCommand> {
        if self.is_local_observer(world) {
            self.mode = CommandMode::Normal;
            self.build_ghost = None;
            self.cancel_build_drag();
            return Vec::new();
        }
        let dest_fx = vec2_from_f32(world_pos);
        let units: Vec<UnitId> = self.selected.iter().copied().collect();
        let mut out = Vec::new();

        match self.mode {
            CommandMode::Normal
            | CommandMode::SandboxPlaceUnit(_)
            | CommandMode::SandboxTool(_) => {}
            CommandMode::AttackMove => {
                if !units.is_empty() {
                    let order_id = self.alloc_order_id();
                    let appending_busy = shift_held
                        && units.iter().any(|&id| {
                            world
                                .unit(id)
                                .is_some_and(|u| !matches!(u.order, UnitOrder::Idle))
                        });
                    if !appending_busy {
                        self.record_unit_order_id(&units, order_id);
                        self.prune_ghost_routes_for_units(&units, order_id);
                    }
                    self.record_unit_waypoints_with_near_replace(
                        &units,
                        WaypointNode {
                            pos: dest_fx,
                            kind: WaypointKind::AttackMove,
                        },
                        shift_held,
                        shift_held,
                    );
                    out.push(SimCommand::Player {
                        player: self.local_player,
                        command: if shift_held {
                            PlayerCommand::DesktopMove {
                                order_id,
                                units,
                                destination: dest_fx,
                                policy: RoutePolicy::Direct,
                                formation: Formation::Default,
                                attack_move: true,
                                queued: true,
                                replace_near_tail: true,
                            }
                        } else {
                            PlayerCommand::AttackMove {
                                order_id,
                                units,
                                destination: dest_fx,
                                policy: RoutePolicy::Direct,
                                queued: false,
                            }
                        },
                    });
                    audio.trigger(SfxCue::MoveConfirm);
                }
            }
            CommandMode::Patrol => {
                if !units.is_empty() {
                    let queued = shift_held || self.patrol_points_placed > 0;
                    if !queued {
                        let oid = self.alloc_order_id();
                        self.record_unit_order_id(&units, oid);
                        self.prune_ghost_routes_for_units(&units, oid);
                    }
                    self.patrol_points_placed = self.patrol_points_placed.saturating_add(1);
                    self.record_unit_waypoints(
                        &units,
                        WaypointNode {
                            pos: dest_fx,
                            kind: WaypointKind::Patrol,
                        },
                        queued,
                    );
                    out.push(SimCommand::Player {
                        player: self.local_player,
                        command: PlayerCommand::Patrol {
                            units,
                            destination: dest_fx,
                            queued,
                        },
                    });
                    audio.trigger(SfxCue::MoveConfirm);
                }
                return out;
            }
            CommandMode::Guard => {
                if let Some(target) = self.find_visible_unit_at_world(world, world_pos) {
                    let guards: Vec<UnitId> =
                        units.into_iter().filter(|&id| id != target).collect();
                    if !guards.is_empty() {
                        if !shift_held {
                            self.clear_unit_waypoints(&guards);
                            let oid = self.alloc_order_id();
                            self.record_unit_order_id(&guards, oid);
                            self.prune_ghost_routes_for_units(&guards, oid);
                        }
                        out.push(SimCommand::Player {
                            player: self.local_player,
                            command: if shift_held {
                                PlayerCommand::GuardQueued {
                                    units: guards,
                                    target,
                                    queued: true,
                                }
                            } else {
                                PlayerCommand::Guard {
                                    units: guards,
                                    target,
                                }
                            },
                        });
                        audio.trigger(SfxCue::MoveConfirm);
                        if !shift_held {
                            self.mode = CommandMode::Normal;
                            self.build_ghost = None;
                            self.cancel_build_drag();
                        }
                    }
                }
                return out;
            }
            CommandMode::BuildPlacement(structure_type) => {
                self.update_build_ghost_with_rules_and_shift(
                    world,
                    world_pos,
                    nukes_enabled,
                    shift_held,
                );
                if let Some(ghost) = self.build_ghost {
                    if ghost.valid {
                        let builders = self.selected_capable_builders(world, structure_type);
                        if builders.is_empty() {
                            self.toast = Some(TacticalToast {
                                text: String::from("No capable builder selected"),
                                is_smart_flank: false,
                                ttl_secs: 2.5,
                            });
                            audio.trigger(SfxCue::ErrorAlert);
                            return out;
                        }
                        if !shift_held {
                            let oid = self.alloc_order_id();
                            self.record_unit_order_id(&builders, oid);
                            self.prune_ghost_routes_for_units(&builders, oid);
                        }
                        let site_pos = world.structure_position(ghost.structure_type, ghost.tile);
                        self.record_unit_waypoints(
                            &builders,
                            WaypointNode {
                                pos: site_pos,
                                kind: WaypointKind::Build,
                            },
                            shift_held,
                        );
                        out.push(SimCommand::Player {
                            player: self.local_player,
                            command: PlayerCommand::BuildStructure {
                                builders,
                                structure_type,
                                tile: ghost.tile,
                                queued: shift_held,
                            },
                        });
                        audio.trigger(SfxCue::BuildConfirm);
                    } else {
                        self.toast = Some(TacticalToast {
                            text: String::from(
                                ghost
                                    .display_invalid_reason()
                                    .unwrap_or("Invalid terrain: cannot construct here"),
                            ),
                            is_smart_flank: false,
                            ttl_secs: 2.5,
                        });
                        audio.trigger(SfxCue::ErrorAlert);
                        return out;
                    }
                }
            }
            CommandMode::Repair => {
                let repair_builders: Vec<UnitId> = units
                    .into_iter()
                    .filter(|&id| {
                        world.unit(id).is_some_and(|u| {
                            if !self.can_control_unit(world, u) || u.under_construction {
                                return false;
                            }
                            let prof = world.unit_profile(u.unit_type);
                            prof.repair_per_sec > rw_types::Fixed::ZERO
                                || prof
                                    .deployed_repair_per_sec
                                    .is_some_and(|r| r > rw_types::Fixed::ZERO)
                                || prof.build_power > 0
                                || prof.role == UnitRole::RepairBay
                        })
                    })
                    .collect();
                if repair_builders.is_empty() {
                    return out;
                }
                {
                    let mut targets = find_damaged_allies_in_area(
                        world,
                        world_pos,
                        AREA_ORDER_RADIUS_TILES,
                        self.local_team,
                    );
                    if let Some(direct) = self.find_friendly_unit_at_world(world, world_pos)
                        && let Some(u) = world.unit(direct)
                    {
                        if let Some(pos_idx) = targets.iter().position(|(id, _)| *id == direct) {
                            let item = targets.remove(pos_idx);
                            targets.insert(0, item);
                        } else {
                            targets.insert(0, (direct, u.pos));
                        }
                    }
                    // Filter to targets actually repairable by at least one builder (excluding self-repair).
                    targets.retain(|&(tid, _)| {
                        world.unit(tid).is_some_and(|t| {
                            repair_builders.iter().any(|&bid| {
                                bid != tid
                                    && world
                                        .unit(bid)
                                        .is_some_and(|b| world.can_repair_target(b, t))
                            })
                        })
                    });
                    if targets.is_empty() {
                        // P2CU-119: Stay armed on empty ground / no repairable targets.
                        return out;
                    }
                    if !shift_held {
                        self.clear_unit_waypoints(&repair_builders);
                        let oid = self.alloc_order_id();
                        self.record_unit_order_id(&repair_builders, oid);
                        self.prune_ghost_routes_for_units(&repair_builders, oid);
                    }
                    let target_count = targets.len();
                    if repair_builders.len() >= target_count {
                        for (t_idx, &(tid, tpos)) in targets.iter().enumerate() {
                            let assigned: Vec<UnitId> = repair_builders
                                .iter()
                                .enumerate()
                                .filter(|&(u_idx, &uid)| {
                                    uid != tid && u_idx % target_count == t_idx
                                })
                                .map(|(_, &uid)| uid)
                                .collect();
                            if assigned.is_empty() {
                                continue;
                            }
                            self.record_unit_waypoints(
                                &assigned,
                                WaypointNode {
                                    pos: tpos,
                                    kind: WaypointKind::Repair,
                                },
                                shift_held,
                            );
                            out.push(SimCommand::Player {
                                player: self.local_player,
                                command: if shift_held {
                                    PlayerCommand::RepairQueued {
                                        builders: assigned,
                                        target: tid,
                                        queued: true,
                                    }
                                } else {
                                    PlayerCommand::Repair {
                                        builders: assigned,
                                        target: tid,
                                    }
                                },
                            });
                        }
                    } else {
                        let mut per_builder: Vec<(UnitId, Vec<(UnitId, Vec2Fx)>)> = repair_builders
                            .iter()
                            .map(|&bid| (bid, Vec::new()))
                            .collect();
                        for (t_idx, &target) in targets.iter().enumerate() {
                            let slot = t_idx % repair_builders.len();
                            if per_builder[slot].0 != target.0 {
                                per_builder[slot].1.push(target);
                            }
                        }
                        for (bid, list) in per_builder {
                            for (step_idx, (tid, tpos)) in list.into_iter().enumerate() {
                                let queued = shift_held || step_idx > 0;
                                self.record_unit_waypoints(
                                    &[bid],
                                    WaypointNode {
                                        pos: tpos,
                                        kind: WaypointKind::Repair,
                                    },
                                    queued,
                                );
                                out.push(SimCommand::Player {
                                    player: self.local_player,
                                    command: if queued {
                                        PlayerCommand::RepairQueued {
                                            builders: vec![bid],
                                            target: tid,
                                            queued: true,
                                        }
                                    } else {
                                        PlayerCommand::Repair {
                                            builders: vec![bid],
                                            target: tid,
                                        }
                                    },
                                });
                            }
                        }
                    }
                    if target_count > 1 {
                        self.toast = Some(TacticalToast {
                            text: format!("Area repair: {target_count} targets"),
                            is_smart_flank: true,
                            ttl_secs: 2.2,
                        });
                    }
                    audio.trigger(SfxCue::BuildConfirm);
                }
            }
            CommandMode::Reclaim => {
                let reclaimers: Vec<UnitId> = units
                    .into_iter()
                    .filter(|&id| {
                        world.unit(id).is_some_and(|u| {
                            self.can_control_unit(world, u) && world.can_reclaim_actor(u)
                        })
                    })
                    .collect();
                if reclaimers.is_empty() {
                    return out;
                }
                let direct_unit =
                    self.find_visible_unit_at_world(world, world_pos)
                        .and_then(|uid| {
                            let u = world.unit(uid)?;
                            // P2CU-060: Delegate direct unit reclaim strictly to `world.can_reclaim_unit`.
                            let valid_for_any = reclaimers.iter().any(|&bid| {
                                bid != uid
                                    && world.unit(bid).is_some_and(|b| {
                                        world.can_reclaim_unit(b, u)
                                            && (u.team == rw_sim::world::NEUTRAL_TEAM
                                                || self.can_control_unit(world, u))
                                    })
                            });
                            valid_for_any.then_some((uid, u.pos))
                        });
                // P2CU-060: Only builders with `can_reclaim && build_power > 0` can salvage wrecks
                // (excludes repair-only units like `support_hovertank` and `repair_bay`).
                let wreck_reclaimers: Vec<UnitId> = reclaimers
                    .iter()
                    .copied()
                    .filter(|&id| {
                        world.unit(id).is_some_and(|u| {
                            let prof = world.unit_profile(u.unit_type);
                            prof.can_reclaim && prof.build_power > 0
                        })
                    })
                    .collect();
                let (is_omni, suppress_reveal) = self.effective_fog_flags(world);
                let wrecks = if wreck_reclaimers.is_empty() {
                    Vec::new()
                } else {
                    visible_wrecks_in_area_with_fog_for_player(
                        world,
                        world_pos,
                        AREA_ORDER_RADIUS_TILES,
                        self.local_team,
                        self.active_viewer_player(world),
                        is_omni,
                        suppress_reveal,
                    )
                };
                if direct_unit.is_none() && wrecks.is_empty() {
                    // Empty ground or ineligible mobile target leaves Reclaim armed and
                    // preserves every selected builder's existing route.
                    return out;
                }
                if let Some((uid, upos)) = direct_unit {
                    if !shift_held {
                        self.clear_unit_waypoints(&reclaimers);
                        let oid = self.alloc_order_id();
                        self.record_unit_order_id(&reclaimers, oid);
                        self.prune_ghost_routes_for_units(&reclaimers, oid);
                    }
                    self.record_unit_waypoints(
                        &reclaimers,
                        WaypointNode {
                            pos: upos,
                            kind: WaypointKind::Reclaim,
                        },
                        shift_held,
                    );
                    out.push(SimCommand::Player {
                        player: self.local_player,
                        command: PlayerCommand::ReclaimTarget {
                            builders: reclaimers,
                            target_wreck: None,
                            target_unit: Some(uid),
                            queued: shift_held,
                        },
                    });
                } else {
                    if !shift_held {
                        self.clear_unit_waypoints(&wreck_reclaimers);
                        let oid = self.alloc_order_id();
                        self.record_unit_order_id(&wreck_reclaimers, oid);
                        self.prune_ghost_routes_for_units(&wreck_reclaimers, oid);
                    }
                    let wreck_count = wrecks.len();
                    if wreck_reclaimers.len() >= wreck_count {
                        for (w_idx, &(wid, wpos)) in wrecks.iter().enumerate() {
                            let assigned: Vec<UnitId> = wreck_reclaimers
                                .iter()
                                .enumerate()
                                .filter(|(u_idx, _)| u_idx % wreck_count == w_idx)
                                .map(|(_, &uid)| uid)
                                .collect();
                            if !assigned.is_empty() {
                                self.record_unit_waypoints(
                                    &assigned,
                                    WaypointNode {
                                        pos: wpos,
                                        kind: WaypointKind::Reclaim,
                                    },
                                    shift_held,
                                );
                                out.push(SimCommand::Player {
                                    player: self.local_player,
                                    command: PlayerCommand::ReclaimTarget {
                                        builders: assigned,
                                        target_wreck: Some(wid),
                                        target_unit: None,
                                        queued: shift_held,
                                    },
                                });
                            }
                        }
                    } else {
                        let mut per_reclaimer: Vec<(UnitId, Vec<(rw_sim::WreckId, Vec2Fx)>)> =
                            wreck_reclaimers
                                .iter()
                                .map(|&bid| (bid, Vec::new()))
                                .collect();
                        for (w_idx, &(wid, wpos)) in wrecks.iter().enumerate() {
                            per_reclaimer[w_idx % wreck_reclaimers.len()]
                                .1
                                .push((wid, wpos));
                        }
                        for (bid, list) in per_reclaimer {
                            for (step_idx, (wid, wpos)) in list.into_iter().enumerate() {
                                let queued = shift_held || step_idx > 0;
                                self.record_unit_waypoints(
                                    &[bid],
                                    WaypointNode {
                                        pos: wpos,
                                        kind: WaypointKind::Reclaim,
                                    },
                                    queued,
                                );
                                out.push(SimCommand::Player {
                                    player: self.local_player,
                                    command: PlayerCommand::ReclaimTarget {
                                        builders: vec![bid],
                                        target_wreck: Some(wid),
                                        target_unit: None,
                                        queued,
                                    },
                                });
                            }
                        }
                    }
                    if wreck_count > 1 {
                        self.toast = Some(TacticalToast {
                            text: format!("Area reclaim: {wreck_count} wrecks"),
                            is_smart_flank: true,
                            ttl_secs: 2.2,
                        });
                    }
                }
                audio.trigger(SfxCue::MoveConfirm);
            }
            CommandMode::LoadTransport => {
                let mut issued_load = false;
                if let Some(target_id) = self.find_friendly_unit_at_world(world, world_pos) {
                    let has_valid_passenger = units.iter().copied().any(|id| {
                        id != target_id && world.can_transport_unit(target_id, id, false)
                    });
                    if has_valid_passenger {
                        let order_units: Vec<UnitId> = units
                            .iter()
                            .copied()
                            .filter(|&id| id != target_id)
                            .collect();
                        if !shift_held {
                            self.clear_unit_waypoints(&order_units);
                            let oid = self.alloc_order_id();
                            self.record_unit_order_id(&order_units, oid);
                            self.prune_ghost_routes_for_units(&order_units, oid);
                        }
                        out.push(SimCommand::Player {
                            player: self.local_player,
                            command: if shift_held {
                                PlayerCommand::LoadTransportQueued {
                                    transport: target_id,
                                    passengers: order_units,
                                    queued: true,
                                }
                            } else {
                                PlayerCommand::LoadTransport {
                                    transport: target_id,
                                    passengers: order_units,
                                }
                            },
                        });
                        audio.trigger(SfxCue::MoveConfirm);
                        issued_load = true;
                    }
                }
                if !issued_load {
                    // P2CU-119: Stay armed on miss instead of exiting LoadTransport mode.
                    return out;
                }
            }
            CommandMode::UnloadTransport => {
                let all_transports: Vec<UnitId> = units
                    .into_iter()
                    .filter(|&id| {
                        world.unit(id).is_some_and(|u| {
                            self.can_control_unit(world, u)
                                && world.unit_profile(u.unit_type).transport_capacity > 0
                        })
                    })
                    .collect();
                let loaded_transports: Vec<UnitId> = all_transports
                    .iter()
                    .copied()
                    .filter(|&id| world.unit(id).is_some_and(|u| !u.passengers.is_empty()))
                    .collect();
                // P2CU-119: On `Shift+Unload`, include empty transports too (they may have a
                // queued pickup leg ahead of this unload!).
                let targets = if shift_held || loaded_transports.is_empty() {
                    all_transports
                } else {
                    loaded_transports
                };
                if !targets.is_empty() {
                    if !shift_held {
                        // Preserve navigation waypoints for moving transports receiving an
                        // in-place/moving unload click within 0.5 tiles (`[H-1]`).
                        let cleared_targets: Vec<UnitId> = targets
                            .iter()
                            .copied()
                            .filter(|&tid| {
                                world.unit(tid).is_none_or(|u| {
                                    if matches!(u.order, UnitOrder::Idle) {
                                        return true;
                                    }
                                    let dx = u.pos.x.to_f32() - world_pos[0];
                                    let dy = u.pos.y.to_f32() - world_pos[1];
                                    dx * dx + dy * dy > 0.25
                                })
                            })
                            .collect();
                        if !cleared_targets.is_empty() {
                            self.clear_unit_waypoints(&cleared_targets);
                            let oid = self.alloc_order_id();
                            self.record_unit_order_id(&cleared_targets, oid);
                            self.prune_ghost_routes_for_units(&cleared_targets, oid);
                        }
                    }
                    for transport in targets {
                        out.push(SimCommand::Player {
                            player: self.local_player,
                            command: if shift_held {
                                PlayerCommand::UnloadTransportQueued {
                                    transport,
                                    destination: dest_fx,
                                    queued: true,
                                }
                            } else {
                                PlayerCommand::UnloadTransport {
                                    transport,
                                    destination: dest_fx,
                                }
                            },
                        });
                    }
                    audio.trigger(SfxCue::MoveConfirm);
                }
            }
            CommandMode::NukeTarget => {
                if !nukes_enabled || !world.nukes_allowed() || !world.config().nukes_enabled {
                    self.mode = CommandMode::Normal;
                    return out;
                }
                // Select the first armed, in-range silo with strictly fewer pending launches than
                // the previous candidate, stopping at the first non-improving candidate.
                let mut chosen: Option<(UnitId, usize)> = None;
                let mut first_armed_silo: Option<(UnitId, UnitTypeId, Vec2Fx)> = None;
                for &id in &units {
                    let Some(u) = world.unit(id) else {
                        continue;
                    };
                    if !self.can_control_unit(world, u)
                        || u.under_construction
                        || u.stored_nukes == 0
                        || world.unit_profile(u.unit_type).nuke_spec.is_none()
                    {
                        continue;
                    }
                    if first_armed_silo.is_none() {
                        first_armed_silo = Some((id, u.unit_type, u.pos));
                    }
                    if !world.can_launch_nuke_at(id, dest_fx) {
                        continue;
                    }
                    let pending = u
                        .work_queue
                        .iter()
                        .filter(|w| {
                            matches!(w.kind, rw_sim::actions::ActionWorkKind::LaunchNuke { .. })
                        })
                        .count()
                        + usize::from(u.pending_nuke_launch.is_some());
                    match chosen {
                        None => chosen = Some((id, pending)),
                        Some((_, best)) if pending < best => chosen = Some((id, pending)),
                        Some(_) => break,
                    }
                }
                if let Some((silo, _)) = chosen {
                    out.push(SimCommand::Player {
                        player: self.local_player,
                        command: PlayerCommand::LaunchNuke {
                            silo,
                            target: dest_fx,
                        },
                    });
                    self.record_tactical_event(world_pos);
                    audio.trigger(SfxCue::NukeWarning);
                    self.toast = Some(TacticalToast {
                        text: String::from("Strategic nuclear launch detected"),
                        is_smart_flank: false,
                        ttl_secs: 4.0,
                    });
                } else if let Some((_, silo_ty, silo_pos)) = first_armed_silo {
                    let msg = if let Some((min_px, max_px_opt)) =
                        world.nuke_launch_range_bounds_px(silo_ty)
                    {
                        let dx = (dest_fx.x - silo_pos.x).to_f32() * 20.0_f32;
                        let dy = (dest_fx.y - silo_pos.y).to_f32() * 20.0_f32;
                        let dist_sq = dx * dx + dy * dy;
                        if min_px > 0.0_f32 && dist_sq < min_px * min_px {
                            format!(
                                "Nuclear target too close (minimum {:.0} px / {:.1}t)",
                                min_px,
                                min_px / 20.0_f32
                            )
                        } else if let Some(max_px) = max_px_opt {
                            format!(
                                "Nuclear target out of range (maximum {:.0} px / {:.1}t)",
                                max_px,
                                max_px / 20.0_f32
                            )
                        } else {
                            String::from("Nuclear target out of launch range")
                        }
                    } else {
                        String::from("Nuclear target out of launch range")
                    };
                    audio.trigger(SfxCue::ErrorAlert);
                    self.toast = Some(TacticalToast {
                        text: msg,
                        is_smart_flank: false,
                        ttl_secs: 2.5,
                    });
                    return out;
                }
            }
            CommandMode::SetRally => {
                let factories: Vec<UnitId> = units
                    .into_iter()
                    .filter(|&id| {
                        world.unit(id).is_some_and(|u| {
                            if !self.can_control_unit(world, u) {
                                return false;
                            }
                            let p = world.unit_profile(u.unit_type);
                            matches!(p.role, UnitRole::Factory | UnitRole::CommandCenter)
                                || !p.can_produce.is_empty()
                        })
                    })
                    .collect();
                if !factories.is_empty() {
                    let ally_target = self.find_friendly_unit_at_world(world, world_pos);
                    for factory in factories {
                        if let Some(target) = ally_target
                            && target != factory
                        {
                            out.push(SimCommand::Player {
                                player: self.local_player,
                                command: PlayerCommand::SetRallyTarget { factory, target },
                            });
                        } else if self.active_rally_mode != RallyMode::Move {
                            out.push(SimCommand::Player {
                                player: self.local_player,
                                command: PlayerCommand::SetRallyMode {
                                    factory,
                                    destination: dest_fx,
                                    mode: self.active_rally_mode,
                                },
                            });
                        } else {
                            out.push(SimCommand::Player {
                                player: self.local_player,
                                command: PlayerCommand::SetRally {
                                    factory,
                                    destination: dest_fx,
                                },
                            });
                        }
                    }
                    audio.trigger(SfxCue::MoveConfirm);
                }
            }
            CommandMode::AbilityTarget(ability_id) => {
                if let Some(ab_proto) = world.ability(ability_id) {
                    let binding = self.blink_binding;
                    let mut any_eligible_caster = false;
                    let mut casters: Vec<_> = units
                        .into_iter()
                        .filter(|&id| {
                            if binding.is_some_and(|(owner, _)| owner != id)
                                || !world
                                    .unit(id)
                                    .is_some_and(|u| self.can_control_unit(world, u))
                            {
                                return false;
                            }
                            let slot = binding.map(|(_, s)| s);
                            any_eligible_caster |= world
                                .action_availability(id, ability_id, None, slot)
                                .available();
                            world.action_availability(id, ability_id, Some(dest_fx), slot)
                                == rw_sim::ActionAvailability::Valid
                        })
                        .collect();
                    if !casters.is_empty() {
                        if ab_proto.effect_kind() == rw_types::AbilityEffect::Blink {
                            casters.sort_unstable();
                            casters.truncate(1);
                        }
                        let command = if let Some((spider, slot)) = binding {
                            PlayerCommand::BlinkFromSlot {
                                spider,
                                slot,
                                destination: dest_fx,
                            }
                        } else {
                            PlayerCommand::UseAbility {
                                units: casters,
                                ability: ability_id,
                                target_point: Some(dest_fx),
                                target_unit: self.find_visible_unit_at_world(world, world_pos),
                            }
                        };
                        out.push(SimCommand::Player {
                            player: self.local_player,
                            command,
                        });
                        audio.trigger(SfxCue::BuildConfirm);
                    } else if any_eligible_caster {
                        audio.trigger(SfxCue::ErrorAlert);
                        self.toast = Some(TacticalToast {
                            text: String::from("Ability target out of range or blocked"),
                            is_smart_flank: false,
                            ttl_secs: 2.2,
                        });
                        return out;
                    }
                }
            }
            CommandMode::TeamPing => {
                out.push(self.emit_synced_team_ping(
                    world_pos,
                    PingKind::Alert,
                    "TACTICAL PING",
                    audio,
                ));
            }
        }

        if !shift_held {
            self.mode = CommandMode::Normal;
            self.build_ghost = None;
            self.cancel_build_drag();
        }
        out
    }

    /// Context-Sensitive Right-Click handler implementing desktop PC RTS behavior:
    /// - Active modal mode -> cancels modal mode
    /// - Factory/Structure selected -> `SetRally` (`Shift+RMB` chains rally waypoints)
    /// - Right-click enemy -> `AttackTarget` (`Shift` queues)
    /// - Right-click damaged ally / incomplete friendly building (with builders) -> `Repair` / assist
    /// - Right-click friendly transport (with mobile units) -> `LoadTransport`
    /// - Right-click battlefield wreck (with reclaim-capable builders) -> `Reclaim`
    /// - Right-click ground -> move, double-click to attack-move, or `Alt+RMB` for direct movement.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn right_click_order(
        &mut self,
        world: &mut SimWorld,
        path_bridge: &mut SmartPathBridge,
        world_pos: [f32; 2],
        shift_held: bool,
        alt_held: bool,
        now_secs: f64,
        audio: &mut SynthAudioEngine,
    ) -> MoveDispatchReport {
        let screen_pos = self.order_screen_pos(world_pos);
        self.right_click_order_at(
            world,
            path_bridge,
            world_pos,
            screen_pos,
            shift_held,
            alt_held,
            now_secs,
            audio,
        )
    }

    // Without a viewport, measure each click relative to the camera center.
    // The constant screen offset cancels when comparing positions.
    fn order_screen_pos(&self, world_pos: [f32; 2]) -> [f32; 2] {
        let mut camera = self.camera;
        if !camera.zoom.is_finite() || camera.zoom <= 0.0 {
            camera.zoom = 1.0;
        }
        camera.world_to_screen(world_pos, [0.0; 2])
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn right_click_order_at(
        &mut self,
        world: &mut SimWorld,
        path_bridge: &mut SmartPathBridge,
        world_pos: [f32; 2],
        screen_pos: [f32; 2],
        shift_held: bool,
        alt_held: bool,
        now_secs: f64,
        audio: &mut SynthAudioEngine,
    ) -> MoveDispatchReport {
        // 0. Right-click cancels any modal targeting mode first (and blocks Observers cleanly)
        if self.mode != CommandMode::Normal || self.is_local_observer(world) {
            self.mode = CommandMode::Normal;
            self.build_ghost = None;
            self.cancel_build_drag();
            return MoveDispatchReport {
                order_id: OrderId(0),
                forced_direct: false,
                route_refined: false,
                tooltip: None,
                commands: Vec::new(),
            };
        }

        let units: Vec<UnitId> = self.selected.iter().copied().collect();
        if units.is_empty() {
            return MoveDispatchReport {
                order_id: OrderId(0),
                forced_direct: false,
                route_refined: false,
                tooltip: None,
                commands: Vec::new(),
            };
        }

        if self.is_local_observer(world) {
            self.mode = CommandMode::Normal;
            self.build_ghost = None;
            return MoveDispatchReport {
                order_id: OrderId(0),
                forced_direct: false,
                route_refined: false,
                tooltip: None,
                commands: Vec::new(),
            };
        }
        let dest_fx = vec2_from_f32(world_pos);

        // 1. Only structures selected:
        //    - If clicking an enemy and any selected structure is armed (e.g. turret / artillery /
        //      AA turret), emit AttackTarget instead of a bogus Rally Point!
        //    - Otherwise restrict SetRally strictly to actual producers (factories / Command Center).
        let all_structures = units
            .iter()
            .all(|&id| world.unit(id).is_some_and(|u| u.is_structure));
        if all_structures {
            let any_armed_structure = units.iter().any(|&id| {
                world.unit(id).is_some_and(|u| {
                    world
                        .registry()
                        .unit(u.unit_type)
                        .is_some_and(|p| !p.weapons.is_empty())
                })
            });
            if any_armed_structure
                && let Some(enemy_id) = self.find_enemy_at_world(world, world_pos)
            {
                let armed_units: Vec<UnitId> = units
                    .iter()
                    .copied()
                    .filter(|&id| {
                        world.unit(id).is_some_and(|u| {
                            world
                                .registry()
                                .unit(u.unit_type)
                                .is_some_and(|p| !p.weapons.is_empty())
                        })
                    })
                    .collect();
                if !shift_held {
                    self.clear_unit_waypoints(&armed_units);
                    let order_id = self.alloc_order_id();
                    self.record_unit_order_id(&armed_units, order_id);
                    self.prune_ghost_routes_for_units(&armed_units, order_id);
                    path_bridge.cancel_orders_for_units(order_id, &armed_units, false);
                }
                audio.trigger(SfxCue::MoveConfirm);
                return MoveDispatchReport {
                    order_id: OrderId(0),
                    forced_direct: false,
                    route_refined: false,
                    tooltip: None,
                    commands: vec![SimCommand::Player {
                        player: self.local_player,
                        command: enemy_id.command(armed_units, shift_held),
                    }],
                };
            }

            // P2CU-060: Handle contextual RepairBay repair/assist inside `all_structures`
            // BEFORE quick-rally early return!
            if let Some(ally_id) = self.find_friendly_unit_at_world(world, world_pos)
                && let Some(ally) = world.unit(ally_id)
                && (ally.under_construction || ally.hp < ally.max_hp)
            {
                let repair_bays: Vec<UnitId> = units
                    .iter()
                    .copied()
                    .filter(|&id| {
                        id != ally_id
                            && world
                                .unit(id)
                                .is_some_and(|u| world.can_repair_target(u, ally))
                    })
                    .collect();
                if !repair_bays.is_empty() {
                    let tip = if ally.under_construction {
                        String::from("ASSISTING CONSTRUCTION")
                    } else {
                        String::from("REPAIRING ALLY")
                    };
                    audio.trigger(SfxCue::BuildConfirm);
                    return MoveDispatchReport {
                        order_id: OrderId(0),
                        forced_direct: false,
                        route_refined: false,
                        tooltip: Some(tip),
                        commands: vec![SimCommand::Player {
                            player: self.local_player,
                            command: if shift_held {
                                PlayerCommand::RepairQueued {
                                    builders: repair_bays,
                                    target: ally_id,
                                    queued: true,
                                }
                            } else {
                                PlayerCommand::Repair {
                                    builders: repair_bays,
                                    target: ally_id,
                                }
                            },
                        }],
                    };
                }
            }

            if !self.quick_rally {
                return MoveDispatchReport {
                    order_id: OrderId(0),
                    forced_direct: false,
                    route_refined: false,
                    tooltip: None,
                    commands: Vec::new(),
                };
            }
            let producers: Vec<UnitId> = units
                .iter()
                .copied()
                .filter(|&id| {
                    world.unit(id).is_some_and(|u| {
                        let p = world.unit_profile(u.unit_type);
                        matches!(p.role, UnitRole::Factory | UnitRole::CommandCenter)
                            || !p.can_produce.is_empty()
                    })
                })
                .collect();
            if producers.is_empty() {
                return MoveDispatchReport {
                    order_id: OrderId(0),
                    forced_direct: false,
                    route_refined: false,
                    tooltip: None,
                    commands: Vec::new(),
                };
            }
            let ally_target = self.find_friendly_unit_at_world(world, world_pos);
            let mut cmds = Vec::with_capacity(producers.len());
            let mut targeted_entity = false;
            for factory in producers {
                if let Some(target) = ally_target
                    && target != factory
                {
                    targeted_entity = true;
                    cmds.push(SimCommand::Player {
                        player: self.local_player,
                        command: PlayerCommand::SetRallyTarget { factory, target },
                    });
                } else if self.active_rally_mode != RallyMode::Move {
                    cmds.push(SimCommand::Player {
                        player: self.local_player,
                        command: PlayerCommand::SetRallyMode {
                            factory,
                            destination: dest_fx,
                            mode: self.active_rally_mode,
                        },
                    });
                } else {
                    cmds.push(SimCommand::Player {
                        player: self.local_player,
                        command: PlayerCommand::SetRally {
                            factory,
                            destination: dest_fx,
                        },
                    });
                }
            }
            let tip = if targeted_entity {
                String::from("RALLY TARGET SET (GUARD / LOAD)")
            } else {
                match self.active_rally_mode {
                    RallyMode::Move => String::from("RALLY POINT SET"),
                    RallyMode::AttackMove => String::from("RALLY ATTACK-MOVE SET"),
                    RallyMode::Patrol => String::from("RALLY PATROL SET"),
                }
            };
            audio.trigger(SfxCue::MoveConfirm);
            return MoveDispatchReport {
                order_id: OrderId(0),
                forced_direct: false,
                route_refined: false,
                tooltip: Some(tip),
                commands: cmds,
            };
        }

        // 2. Right-click Enemy unit or structure -> AttackTarget
        // SA023/ECX005: Only emit contextual AttackTarget when at least one selected unit can
        // engage (has weapons/turrets); unarmed builders fall through cleanly to movement/reclaim.
        if let Some(enemy_id) = self.find_enemy_at_world(world, world_pos) {
            let attackers: Vec<UnitId> = units
                .iter()
                .copied()
                .filter(|&id| {
                    world.unit(id).is_some_and(|u| {
                        !u.turrets.is_empty() || !world.unit_profile(u.unit_type).turrets.is_empty()
                    })
                })
                .collect();
            if !attackers.is_empty() {
                if !shift_held {
                    // P2CU-061: Fence waypoints/ghosts/Smart-Pathing strictly for `&attackers`
                    // so unarmed builders in the selection don't lose their active routes!
                    self.clear_unit_waypoints(&attackers);
                    let order_id = self.alloc_order_id();
                    self.record_unit_order_id(&attackers, order_id);
                    self.prune_ghost_routes_for_units(&attackers, order_id);
                    path_bridge.cancel_orders_for_units(order_id, &attackers, false);
                }
                audio.trigger(SfxCue::MoveConfirm);
                return MoveDispatchReport {
                    order_id: OrderId(0),
                    forced_direct: false,
                    route_refined: false,
                    tooltip: None,
                    commands: vec![SimCommand::Player {
                        player: self.local_player,
                        command: enemy_id.command(attackers, shift_held),
                    }],
                };
            }
        }

        // 3 & 4. Right-click Friendly unit/structure -> Repair/Assist OR Load Transport
        if let Some(ally_id) = self.find_friendly_unit_at_world(world, world_pos)
            && let Some(ally) = world.unit(ally_id)
        {
            let ally_needs_repair_or_build = ally.under_construction || ally.hp < ally.max_hp;
            let ally_is_transport = world.unit_profile(ally.unit_type).transport_capacity > 0;
            let other_selected: Vec<UnitId> =
                units.iter().copied().filter(|&id| id != ally_id).collect();

            // SA021/ECX003 & SA022/ECX004: Use authoritative `world.can_repair_target` and only
            // emit contextual Repair when EVERY selected unit (other than the target) can repair
            // it — and on a damaged transport, if any selected builder is already repairing it,
            // fall through to LoadTransport so mixed squads and second-click builders can board.
            let repair_builders: Vec<UnitId> = other_selected
                .iter()
                .copied()
                .filter(|&id| {
                    world
                        .unit(id)
                        .is_some_and(|u| world.can_repair_target(u, ally))
                })
                .collect();
            let all_can_repair =
                !repair_builders.is_empty() && repair_builders.len() == other_selected.len();
            let already_repairing_transport = ally_is_transport
                && repair_builders.iter().any(|&id| {
                    world.unit(id).is_some_and(|u| {
                        matches!(u.order, rw_sim::UnitOrder::Repair { target } if target == ally_id)
                    })
                });

            if ally_needs_repair_or_build && all_can_repair && !already_repairing_transport {
                if !shift_held {
                    self.clear_unit_waypoints(&repair_builders);
                    let order_id = self.alloc_order_id();
                    self.record_unit_order_id(&repair_builders, order_id);
                    self.prune_ghost_routes_for_units(&repair_builders, order_id);
                    path_bridge.cancel_orders_for_units(order_id, &repair_builders, false);
                }
                let tip = if ally.under_construction {
                    String::from("ASSISTING CONSTRUCTION")
                } else {
                    String::from("REPAIRING ALLY")
                };
                audio.trigger(SfxCue::BuildConfirm);
                return MoveDispatchReport {
                    order_id: OrderId(0),
                    forced_direct: false,
                    route_refined: false,
                    tooltip: Some(tip),
                    commands: vec![SimCommand::Player {
                        player: self.local_player,
                        command: if shift_held {
                            PlayerCommand::RepairQueued {
                                builders: repair_builders,
                                target: ally_id,
                                queued: true,
                            }
                        } else {
                            PlayerCommand::Repair {
                                builders: repair_builders,
                                target: ally_id,
                            }
                        },
                    }],
                };
            }

            if ally_is_transport {
                let has_valid_passenger = units
                    .iter()
                    .copied()
                    .any(|id| id != ally_id && world.can_transport_unit(ally_id, id, false));
                if has_valid_passenger {
                    let order_units: Vec<UnitId> =
                        units.iter().copied().filter(|&id| id != ally_id).collect();
                    if !shift_held {
                        self.clear_unit_waypoints(&order_units);
                        let order_id = self.alloc_order_id();
                        self.record_unit_order_id(&order_units, order_id);
                        self.prune_ghost_routes_for_units(&order_units, order_id);
                        path_bridge.cancel_orders_for_units(order_id, &order_units, false);
                    }
                    audio.trigger(SfxCue::MoveConfirm);
                    return MoveDispatchReport {
                        order_id: OrderId(0),
                        forced_direct: false,
                        route_refined: false,
                        tooltip: Some(String::from("BOARDING TRANSPORT")),
                        commands: vec![SimCommand::Player {
                            player: self.local_player,
                            command: if shift_held {
                                PlayerCommand::LoadTransportQueued {
                                    transport: ally_id,
                                    passengers: order_units,
                                    queued: true,
                                }
                            } else {
                                PlayerCommand::LoadTransport {
                                    transport: ally_id,
                                    passengers: order_units,
                                }
                            },
                        }],
                    };
                }
            }

            let has_pickup_carrier = units
                .iter()
                .copied()
                .any(|id| id != ally_id && world.can_transport_unit(id, ally_id, false));
            if has_pickup_carrier {
                let order_units: Vec<UnitId> =
                    units.iter().copied().filter(|&id| id != ally_id).collect();
                if !shift_held {
                    self.clear_unit_waypoints(&order_units);
                    let order_id = self.alloc_order_id();
                    self.record_unit_order_id(&order_units, order_id);
                    self.prune_ghost_routes_for_units(&order_units, order_id);
                    path_bridge.cancel_orders_for_units(order_id, &order_units, false);
                }
                audio.trigger(SfxCue::MoveConfirm);
                return MoveDispatchReport {
                    order_id: OrderId(0),
                    forced_direct: false,
                    route_refined: false,
                    tooltip: Some(String::from("PICKING UP PASSENGER")),
                    commands: vec![SimCommand::Player {
                        player: self.local_player,
                        command: PlayerCommand::PickupPassenger {
                            transports: order_units,
                            passenger: ally_id,
                            queued: shift_held,
                        },
                    }],
                };
            }
        }

        // 5. Right-click Wreckage with reclaim-capable builders -> ReclaimTarget
        let (is_omni, suppress_reveal) = self.effective_fog_flags(world);
        if let Some((wreck_id, _wreck_pos)) = find_wreck_handle_at_world_with_fog_for_player(
            world,
            world_pos,
            self.local_team,
            self.active_viewer_player(world),
            is_omni,
            suppress_reveal,
        ) {
            let reclaimers: Vec<UnitId> = units
                .iter()
                .copied()
                .filter(|&id| {
                    world.unit(id).is_some_and(|u| {
                        let prof = world.unit_profile(u.unit_type);
                        world.can_reclaim_actor(u) && prof.can_reclaim && prof.build_power > 0
                    })
                })
                .collect();
            if !reclaimers.is_empty() {
                if !shift_held {
                    self.clear_unit_waypoints(&reclaimers);
                    let order_id = self.alloc_order_id();
                    self.record_unit_order_id(&reclaimers, order_id);
                    self.prune_ghost_routes_for_units(&reclaimers, order_id);
                    path_bridge.cancel_orders_for_units(order_id, &reclaimers, false);
                }
                audio.trigger(SfxCue::BuildConfirm);
                return MoveDispatchReport {
                    order_id: OrderId(0),
                    forced_direct: false,
                    route_refined: false,
                    tooltip: Some(String::from("RECLAIMING WRECKAGE")),
                    commands: vec![SimCommand::Player {
                        player: self.local_player,
                        command: PlayerCommand::ReclaimTarget {
                            builders: reclaimers,
                            target_wreck: Some(wreck_id),
                            target_unit: None,
                            queued: shift_held,
                        },
                    }],
                };
            }
        }

        // Compare the two pointer positions as seen at each press, even across pans and zooms.
        let is_double_right = self.last_right_click.is_some_and(|(t, prev)| {
            let dx = prev[0] - screen_pos[0];
            let dy = prev[1] - screen_pos[1];
            let radius = DOUBLE_RIGHT_CLICK_RADIUS_PX * self.ui_scale;
            (0.0..DOUBLE_RIGHT_CLICK_WINDOW_SECS).contains(&(now_secs - t))
                && dx * dx + dy * dy < radius * radius
        });
        self.last_right_click = Some((now_secs, screen_pos));
        let force_direct = alt_held || (is_double_right && !self.double_click_attack_move);

        let mobile_units: Vec<UnitId> = units
            .into_iter()
            .filter(|&id| world.unit(id).is_some_and(|u| !u.is_structure))
            .collect();
        if mobile_units.is_empty() {
            return MoveDispatchReport {
                order_id: OrderId(0),
                forced_direct: force_direct,
                route_refined: false,
                tooltip: None,
                commands: Vec::new(),
            };
        }

        if is_double_right
            && !alt_held
            && self.double_click_attack_move
            && mobile_units.iter().any(|&id| {
                world.unit(id).is_some_and(|u| {
                    self.can_control_unit(world, u)
                        && (world
                            .registry()
                            .unit(u.unit_type)
                            .is_some_and(|p| !p.weapons.is_empty())
                            || u.modular_has_weapon())
                })
            })
        {
            let order_id = self.alloc_order_id();
            if !shift_held {
                self.record_unit_order_id(&mobile_units, order_id);
                self.prune_ghost_routes_for_units(&mobile_units, order_id);
                path_bridge.cancel_orders_for_units(order_id, &mobile_units, true);
            }
            self.record_unit_waypoints_with_near_replace(
                &mobile_units,
                WaypointNode {
                    pos: dest_fx,
                    kind: WaypointKind::AttackMove,
                },
                shift_held,
                shift_held,
            );
            let tip = String::from("Attack-Move (double-click)");
            self.toast = Some(TacticalToast {
                text: tip.clone(),
                is_smart_flank: true,
                ttl_secs: 2.0,
            });
            audio.trigger(SfxCue::MoveConfirm);
            return MoveDispatchReport {
                order_id,
                forced_direct: false,
                route_refined: false,
                tooltip: Some(tip),
                commands: vec![SimCommand::Player {
                    player: self.local_player,
                    command: if shift_held {
                        PlayerCommand::DesktopMove {
                            order_id,
                            units: mobile_units,
                            destination: dest_fx,
                            policy: RoutePolicy::Direct,
                            formation: Formation::Default,
                            attack_move: true,
                            queued: true,
                            replace_near_tail: true,
                        }
                    } else {
                        PlayerCommand::AttackMove {
                            order_id,
                            units: mobile_units,
                            destination: dest_fx,
                            policy: RoutePolicy::Direct,
                            queued: false,
                        }
                    },
                }],
            };
        }

        let order_id = self.alloc_order_id();
        let appending_to_busy = shift_held
            && mobile_units.iter().any(|&id| {
                world
                    .unit(id)
                    .is_some_and(|u| !matches!(u.order, UnitOrder::Idle))
            });
        if !appending_to_busy {
            self.record_unit_order_id(&mobile_units, order_id);
        }
        let (origin, domain) = compute_squad_centroid_and_domain(world, &mobile_units);

        // 0 ms optimistic dispatch!
        self.record_unit_waypoints_with_near_replace(
            &mobile_units,
            WaypointNode {
                pos: dest_fx,
                kind: WaypointKind::Move,
            },
            shift_held,
            shift_held,
        );
        if force_direct {
            let move_cmd = if shift_held {
                // SA029/SA005: Persist explicit `ForcedDirect` on queued Shift+Alt-RMB legs too
                // without overwriting protection of earlier legs.
                SimCommand::Player {
                    player: self.local_player,
                    command: PlayerCommand::DesktopMove {
                        order_id,
                        units: mobile_units.clone(),
                        destination: dest_fx,
                        policy: RoutePolicy::ForcedDirect,
                        formation: Formation::Default,
                        attack_move: false,
                        queued: true,
                        replace_near_tail: true,
                    },
                }
            } else {
                // Fence SmartPathAdvisor + local ghost routes immediately so no refinement can
                // overwrite this direct override with a stale flank route!
                self.prune_ghost_routes_for_units(&mobile_units, order_id);
                path_bridge
                    .dispatch_smart_move_ext(
                        world,
                        self.local_team,
                        self.local_player,
                        order_id,
                        &mobile_units,
                        domain,
                        origin,
                        dest_fx,
                        true,
                        false,
                        is_double_right,
                    )
                    .move_cmd
            };
            let tip = String::from("Direct move, threat avoidance off");
            self.toast = Some(TacticalToast {
                text: tip.clone(),
                is_smart_flank: false,
                ttl_secs: 2.2,
            });
            audio.trigger(SfxCue::DirectOverride);
            return MoveDispatchReport {
                order_id,
                forced_direct: true,
                route_refined: false,
                tooltip: Some(tip),
                commands: vec![move_cmd],
            };
        }

        audio.trigger(SfxCue::MoveConfirm);

        // Desktop Shift+RMB always carries O09 near-tail replacement provenance (`replace_near_tail`)
        // through lockstep and replays, even when an earlier move was issued earlier this frame.
        // RC3302: When all selected mobile units are currently idle, register the new order in
        // `SmartPathBridge` so a completed earlier move never vetoes transit ambush refinements
        // on the new leg.
        if shift_held {
            let all_idle = mobile_units.iter().all(|&uid| {
                world
                    .unit(uid)
                    .is_none_or(|u| matches!(u.order, rw_sim::UnitOrder::Idle))
            });
            let (policy, refinements, route_refined) = if all_idle {
                let dispatch = path_bridge.dispatch_smart_move_ext(
                    world,
                    self.local_team,
                    self.local_player,
                    order_id,
                    &mobile_units,
                    domain,
                    origin,
                    dest_fx,
                    false,
                    false,
                    is_double_right,
                );
                let pol = match &dispatch.move_cmd {
                    SimCommand::MoveSquad { policy, .. } => *policy,
                    _ if path_bridge.enable_human_smart_pathing => RoutePolicy::SafeFlank,
                    _ => RoutePolicy::Direct,
                };
                (pol, dispatch.refinements, dispatch.refinement_dispatched)
            } else {
                let pol = if path_bridge.enable_human_smart_pathing {
                    RoutePolicy::SafeFlank
                } else {
                    RoutePolicy::Direct
                };
                (pol, Vec::new(), false)
            };
            let mut commands = vec![SimCommand::Player {
                player: self.local_player,
                command: PlayerCommand::DesktopMove {
                    order_id,
                    units: mobile_units.clone(),
                    destination: dest_fx,
                    policy,
                    formation: Formation::Default,
                    attack_move: false,
                    queued: true,
                    replace_near_tail: true,
                },
            }];
            for refined in refinements {
                let (ref_order_id, ref_units) = match &refined.command {
                    SimCommand::RefineRoute {
                        order_id: oid,
                        units: ref_u,
                        ..
                    } => (*oid, ref_u.clone()),
                    _ => (order_id, mobile_units.clone()),
                };
                if self.is_order_stale_for_units(ref_order_id, &ref_units) {
                    continue;
                }
                commands.push(refined.command);
                if let Some(form_cmd) = refined.formation_cmd {
                    commands.push(form_cmd);
                }
                self.track_ghost_route_units(ref_order_id, ref_units);
                self.push_ghost_route(TimedGhostRoute {
                    order_id: ref_order_id,
                    route: refined.ghost_route,
                    ttl_secs: 4.0,
                });
            }
            return MoveDispatchReport {
                order_id,
                forced_direct: false,
                route_refined,
                tooltip: None,
                commands,
            };
        }

        // Consult deterministic Smart-Pathing advisor -> 0 ms optimistic `SafeFlank` (when direct
        // corridor is threatened) or `Direct` (when safe), plus seamless `RefineRoute` + neon ghost!
        let dispatch = path_bridge.dispatch_smart_move_ext(
            world,
            self.local_team,
            self.local_player,
            order_id,
            &mobile_units,
            domain,
            origin,
            dest_fx,
            false,
            shift_held,
            is_double_right,
        );
        let mut commands = vec![dispatch.move_cmd];
        let refinements = dispatch.refinements;
        if !refinements.is_empty() {
            let mut last_tip: Option<String> = None;
            for refinement in refinements {
                let (ref_order_id, ref_units) = match &refinement.command {
                    SimCommand::RefineRoute {
                        order_id: oid,
                        units: ref_u,
                        ..
                    } => (*oid, ref_u.clone()),
                    _ => (order_id, mobile_units.clone()),
                };
                if self.is_order_stale_for_units(ref_order_id, &ref_units) {
                    continue;
                }
                commands.push(refinement.command);
                if let Some(fcmd) = refinement.formation_cmd {
                    commands.push(fcmd);
                }
                self.track_ghost_route_units(ref_order_id, ref_units);
                self.push_ghost_route(TimedGhostRoute {
                    order_id: ref_order_id,
                    route: refinement.ghost_route,
                    ttl_secs: 6.0,
                });
                last_tip = Some(refinement.tooltip);
            }
            if let Some(tip) = last_tip {
                self.toast = Some(TacticalToast {
                    text: tip.clone(),
                    is_smart_flank: true,
                    ttl_secs: 3.5,
                });
                audio.trigger(SfxCue::SmartFlankChime);
                return MoveDispatchReport {
                    order_id,
                    forced_direct: false,
                    route_refined: true,
                    tooltip: Some(tip),
                    commands,
                };
            }
        }

        MoveDispatchReport {
            order_id,
            forced_direct: false,
            route_refined: false,
            tooltip: None,
            commands,
        }
    }

    /// Begins tracking a Right-Mouse-Button drag for Line Formation facing.
    pub fn begin_rmb_drag(&mut self, world_pos: [f32; 2]) {
        self.rmb_drag_start_world = Some(world_pos);
        self.rmb_drag_end_world = Some(world_pos);
        self.rmb_drag_start_screen = None;
        self.rmb_press_secs = None;
        self.formation_drag_preview = None;
        self.formation_drag_facing_rad = None;
    }

    /// Begins tracking an RMB drag recording both world and logical screen-pixel origin.
    pub fn begin_rmb_drag_screen(&mut self, world_pos: [f32; 2], screen_pos: [f32; 2]) {
        self.begin_rmb_drag(world_pos);
        self.rmb_drag_start_screen = Some(screen_pos);
    }

    pub(crate) fn begin_rmb_press(
        &mut self,
        world_pos: [f32; 2],
        screen_pos: [f32; 2],
        now_secs: f64,
    ) {
        self.begin_rmb_drag_screen(world_pos, screen_pos);
        self.rmb_press_secs = Some(now_secs);
    }

    /// Records the reference timestamp and screen position for a new world press so a
    /// subsequent plain order within `< 500 ms` and `< 10 * ui_scale` screen pixels promotes
    /// consistently even after confirming a modal command.
    pub fn record_world_press_history(&mut self, now_secs: f64, screen_pos: [f32; 2]) {
        self.last_right_click = Some((now_secs, screen_pos));
    }

    /// Cancels active drag states and transient click timers when the application window loses
    /// focus (`Alt+Tab` / OS focus switch) so box-selection or formation drags can never stick.
    pub fn on_focus_lost(&mut self) {
        self.box_drag_start_world = None;
        self.box_drag_end_world = None;
        self.box_drag_start_screen = None;
        self.cancel_build_drag();
        self.cancel_rmb_drag();
        self.last_left_click = None;
        self.last_right_click = None;
        self.last_group_tap_ms = [None; 10];
        self.suppressed_pan_keys.clear();
    }

    /// Saves the current camera center into camera bookmark slot `0..4`.
    pub fn save_camera_bookmark(&mut self, slot: usize) -> bool {
        let Some(entry) = self.camera_bookmarks.get_mut(slot) else {
            return false;
        };
        *entry = Some(self.camera.center);
        true
    }

    /// Jumps the camera to a previously saved camera bookmark slot `0..4`.
    pub fn recall_camera_bookmark(&mut self, slot: usize) -> bool {
        let Some(Some(center)) = self.camera_bookmarks.get(slot).copied() else {
            return false;
        };
        self.camera.center = center;
        true
    }

    /// Cancels any active RMB-drag line formation preview.
    pub fn cancel_rmb_drag(&mut self) {
        self.rmb_drag_start_world = None;
        self.rmb_drag_end_world = None;
        self.rmb_drag_start_screen = None;
        self.rmb_press_secs = None;
        self.formation_drag_preview = None;
        self.formation_drag_facing_rad = None;
    }

    /// Updates the live RMB-drag line formation preview (`formation_drag_preview`) while dragging.
    pub fn update_rmb_drag(&mut self, world: &SimWorld, world_pos: [f32; 2]) {
        self.update_rmb_drag_with_screen(world, world_pos, None);
    }

    /// Updates the live RMB-drag line formation preview requiring both `>= 24 px` screen drag
    /// (when screen coords are provided) and `>= 1.5` world tiles, clamping all ranks to map bounds.
    pub fn update_rmb_drag_with_screen(
        &mut self,
        world: &SimWorld,
        world_pos: [f32; 2],
        screen_pos: Option<[f32; 2]>,
    ) {
        let Some(start) = self.rmb_drag_start_world else {
            return;
        };
        self.rmb_drag_end_world = Some(world_pos);
        if self.mode != CommandMode::Normal || self.is_local_observer(world) {
            self.formation_drag_preview = None;
            self.formation_drag_facing_rad = None;
            return;
        }
        let dist = (world_pos[0] - start[0]).hypot(world_pos[1] - start[1]);
        let screen_ok = match (self.rmb_drag_start_screen, screen_pos) {
            (Some(ss), Some(se)) => {
                (se[0] - ss[0]).hypot(se[1] - ss[1]) >= FORMATION_DRAG_MIN_SCREEN_PX
            }
            _ => true,
        };
        if dist < FORMATION_DRAG_MIN_TILES || !screen_ok {
            self.formation_drag_preview = None;
            self.formation_drag_facing_rad = None;
            return;
        }
        let mobile_count = self
            .selected
            .iter()
            .filter(|&&id| {
                world
                    .unit(id)
                    .is_some_and(|u| !u.is_structure && self.can_control_unit(world, u))
            })
            .count();
        if mobile_count == 0 {
            self.formation_drag_preview = None;
            self.formation_drag_facing_rad = None;
            return;
        }
        let map_w = world.map().world_width().to_f32();
        let map_h = world.map().world_height().to_f32();
        let (slots, facing) =
            compute_line_formation_slots_clamped(start, world_pos, mobile_count, map_w, map_h);
        self.formation_drag_preview = Some(slots);
        self.formation_drag_facing_rad = Some(facing);
    }

    /// Completes a Right-Mouse-Button drag.
    ///
    /// - If dragged `>= 1.5` tiles in `CommandMode::Normal` with mobile units selected:
    ///   dispatches evenly spaced per-unit Line Formation move commands along the drag line
    ///   (sorted by projection along the line to prevent criss-crossing!).
    /// - Otherwise (`< 1.5` tiles): delegates seamlessly to [`Self::right_click_order`],
    ///   preserving 0 ms Smart-Pathing, `Alt+RMB` / double-RMB direct override, attack,
    ///   repair, reclaim, transport boarding, and factory rally!
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn finish_rmb_drag(
        &mut self,
        world: &mut SimWorld,
        path_bridge: &mut SmartPathBridge,
        end_world: [f32; 2],
        shift_held: bool,
        alt_held: bool,
        now_secs: f64,
        audio: &mut SynthAudioEngine,
    ) -> MoveDispatchReport {
        self.finish_rmb_drag_with_screen(
            world,
            path_bridge,
            end_world,
            None,
            shift_held,
            alt_held,
            now_secs,
            audio,
        )
    }

    /// Completes a Right-Mouse-Button drag enforcing both screen-pixel (`>= 24 px`) and world-tile
    /// (`>= 1.5 tiles`) thresholds so jitter at Strategic Zoom never hijacks RMB attacks.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn finish_rmb_drag_with_screen(
        &mut self,
        world: &mut SimWorld,
        path_bridge: &mut SmartPathBridge,
        end_world: [f32; 2],
        end_screen: Option<[f32; 2]>,
        shift_held: bool,
        alt_held: bool,
        now_secs: f64,
        audio: &mut SynthAudioEngine,
    ) -> MoveDispatchReport {
        let start = self.rmb_drag_start_world.unwrap_or(end_world);
        let start_screen = self.rmb_drag_start_screen;
        let press_secs = self.rmb_press_secs.unwrap_or(now_secs);
        self.cancel_rmb_drag();

        let dx = end_world[0] - start[0];
        let dy = end_world[1] - start[1];
        let dist = dx.hypot(dy);
        let screen_ok = match (start_screen, end_screen) {
            (Some(ss), Some(se)) => {
                (se[0] - ss[0]).hypot(se[1] - ss[1]) >= FORMATION_DRAG_MIN_SCREEN_PX
            }
            _ => true,
        };
        let mut mobile_units: Vec<UnitId> =
            if dist >= FORMATION_DRAG_MIN_TILES && screen_ok && self.mode == CommandMode::Normal {
                self.selected
                    .iter()
                    .copied()
                    .filter(|&id| {
                        world
                            .unit(id)
                            .is_some_and(|u| !u.is_structure && self.can_control_unit(world, u))
                    })
                    .collect()
            } else {
                Vec::new()
            };
        if mobile_units.is_empty() {
            // Stationary hold beyond 30 frame units (0.5 s) skips the release order cleanly.
            if now_secs - press_secs > (30.0 / 60.0) + 1e-6 {
                return MoveDispatchReport {
                    order_id: OrderId(0),
                    forced_direct: false,
                    route_refined: false,
                    tooltip: None,
                    commands: Vec::new(),
                };
            }
            let screen = start_screen
                .or(end_screen)
                .unwrap_or_else(|| self.order_screen_pos(start));
            return self.right_click_order_at(
                world,
                path_bridge,
                end_world,
                screen,
                shift_held,
                alt_held,
                press_secs,
                audio,
            );
        }

        // Sort mobile units along the drag axis so squads spread cleanly without crossing paths
        let dir_x = dx / dist.max(0.001);
        let dir_y = dy / dist.max(0.001);
        mobile_units.sort_by(|a, b| {
            let pa = world.unit(*a).map_or(0.0_f32, |u| {
                u.pos.x.to_f32() * dir_x + u.pos.y.to_f32() * dir_y
            });
            let pb = world.unit(*b).map_or(0.0_f32, |u| {
                u.pos.x.to_f32() * dir_x + u.pos.y.to_f32() * dir_y
            });
            pa.total_cmp(&pb).then_with(|| a.cmp(b))
        });

        let map_w = world.map().world_width().to_f32();
        let map_h = world.map().world_height().to_f32();
        let (slots, _facing) = compute_line_formation_slots_clamped(
            start,
            end_world,
            mobile_units.len(),
            map_w,
            map_h,
        );
        let first_order_id = self.alloc_order_id();
        let mut commands = Vec::with_capacity(mobile_units.len());

        let formation_policy = if alt_held {
            RoutePolicy::ForcedDirect
        } else {
            RoutePolicy::Direct
        };
        for (idx, (&uid, &slot_pos)) in mobile_units.iter().zip(slots.iter()).enumerate() {
            let order_id = if idx == 0 {
                first_order_id
            } else {
                self.alloc_order_id()
            };
            let appending_busy = shift_held
                && world
                    .unit(uid)
                    .is_some_and(|u| !matches!(u.order, UnitOrder::Idle));
            if !appending_busy {
                self.record_unit_order_id(&[uid], order_id);
                self.prune_ghost_routes_for_units(&[uid], order_id);
                path_bridge.cancel_orders_for_units(order_id, &[uid], true);
            }
            self.record_unit_waypoints(
                &[uid],
                WaypointNode {
                    pos: slot_pos,
                    kind: WaypointKind::Move,
                },
                shift_held,
            );
            commands.push(SimCommand::Player {
                player: self.local_player,
                command: PlayerCommand::MoveSquad {
                    order_id,
                    units: vec![uid],
                    destination: slot_pos,
                    policy: formation_policy,
                    formation: Formation::Default,
                    queued: shift_held,
                },
            });
        }

        let tip = format!("Line formation: {} unit(s)", mobile_units.len());
        self.toast = Some(TacticalToast {
            text: tip.clone(),
            is_smart_flank: true,
            ttl_secs: 2.0,
        });
        audio.trigger(SfxCue::MoveConfirm);

        MoveDispatchReport {
            order_id: first_order_id,
            forced_direct: alt_held,
            route_refined: false,
            tooltip: Some(tip),
            commands,
        }
    }

    /// Records a visible waypoint node for each unit in `units` (`queued == false` replaces chain).
    pub fn record_unit_waypoints(&mut self, units: &[UnitId], node: WaypointNode, queued: bool) {
        self.record_unit_waypoints_with_near_replace(units, node, queued, false);
    }

    /// Records a visible waypoint node with optional O09 desktop `±3 px` Move/AttackMove tail
    /// replacement mirroring the simulation queue.
    pub fn record_unit_waypoints_with_near_replace(
        &mut self,
        units: &[UnitId],
        node: WaypointNode,
        queued: bool,
        replace_near_tail: bool,
    ) {
        let inflight_ticks = u16::try_from(rw_types::DEFAULT_INPUT_DELAY_TICKS)
            .unwrap_or(6)
            .saturating_add(4);
        for &uid in units {
            self.waypoint_inflight_ticks.insert(uid, inflight_ticks);
            if !queued {
                self.pending_area_orders.remove(&uid);
                self.area_order_inflight_until.remove(&uid);
            }
            let chain = self.unit_waypoint_chains.entry(uid).or_default();
            if !queued {
                chain.clear();
            } else if replace_near_tail
                && matches!(node.kind, WaypointKind::Move | WaypointKind::AttackMove)
                && let Some(last) = chain.last()
                && matches!(last.kind, WaypointKind::Move | WaypointKind::AttackMove)
                && SimWorld::should_replace_near_tail(last.pos, node.pos)
            {
                chain.pop();
                chain.push(node);
                continue;
            }
            if chain.len() < MAX_WAYPOINT_CHAIN_LEN {
                chain.push(node);
            }
        }
    }

    /// Clears visible waypoint chains and pending area orders for `units`.
    pub fn clear_unit_waypoints(&mut self, units: &[UnitId]) {
        for &uid in units {
            self.unit_waypoint_chains.remove(&uid);
            self.pending_area_orders.remove(&uid);
            self.area_order_inflight_until.remove(&uid);
            self.waypoint_inflight_ticks.remove(&uid);
        }
    }

    /// Places a visible team ping on the battlefield and minimap (also updates `last_event_world_pos`).
    pub fn add_team_ping(
        &mut self,
        world_pos: [f32; 2],
        label: &str,
        audio: &mut SynthAudioEngine,
    ) {
        if self.pings.len() >= MAX_TEAM_PINGS {
            let excess = self.pings.len() + 1 - MAX_TEAM_PINGS;
            self.pings.drain(0..excess);
        }
        self.pings.push(TeamPing {
            world_pos,
            team: self.local_team,
            ttl_secs: 6.0,
            label: label.to_owned(),
        });
        self.record_tactical_event(world_pos);
        audio.trigger(SfxCue::TeamPing);
    }

    /// Appends a timed Smart-Pathing ghost route while enforcing [`MAX_ACTIVE_GHOST_ROUTES`].
    pub fn push_ghost_route(&mut self, route: TimedGhostRoute) {
        if self.active_ghost_routes.len() >= MAX_ACTIVE_GHOST_ROUTES {
            let excess = self.active_ghost_routes.len() + 1 - MAX_ACTIVE_GHOST_ROUTES;
            self.active_ghost_routes.drain(0..excess);
        }
        self.active_ghost_routes.push(route);
    }

    /// Seeds `next_order_id` strictly above any live or queued order IDs belonging to
    /// `self.local_player` in `world` (`SA031`/`AIZ031`) so save loads never collide.
    pub fn seed_next_order_id_from_world(&mut self, world: &SimWorld) {
        let local_prefix = u64::from(self.local_player.0);
        let mut max_seq = self.next_order_id.saturating_sub(1);
        let mut observe = |oid: OrderId| {
            let prefix = oid.0 >> 48;
            let seq = oid.0 & ((1_u64 << 48) - 1);
            if prefix == local_prefix || prefix == 0 {
                max_seq = max_seq.max(seq);
            }
        };
        for u in world.units().dense_slice() {
            if let Some(oid) = u.active_order_id {
                observe(oid);
            }
            for queued in &u.order_queue {
                if let rw_sim::UnitOrder::Move {
                    order_id: Some(oid),
                    ..
                }
                | rw_sim::UnitOrder::AttackMove {
                    order_id: Some(oid),
                    ..
                } = queued
                {
                    observe(*oid);
                }
            }
        }
        self.next_order_id = max_seq.saturating_add(1).max(1);
    }

    /// Allocates a player-scoped monotonic [`OrderId`] (`SA004`/`AIZ018`) so independent
    /// controllers in multiplayer/shared-control never emit colliding order IDs.
    fn alloc_order_id(&mut self) -> OrderId {
        let seq = self.next_order_id & ((1_u64 << 48) - 1);
        self.next_order_id = self.next_order_id.saturating_add(1);
        OrderId((u64::from(self.local_player.0) << 48) | seq)
    }
}

/// Converts a `[f32; 2]` world coordinate to pure-integer `Q16.16` [`Vec2Fx`].
#[must_use]
pub fn vec2_from_f32(pos: [f32; 2]) -> Vec2Fx {
    Vec2Fx::new(fixed_from_f32(pos[0]), fixed_from_f32(pos[1]))
}

#[must_use]
fn fixed_from_f32(v: f32) -> Fixed {
    if !v.is_finite() {
        return Fixed::ZERO;
    }
    let clamped = (f64::from(v) * 65_536.0).clamp(f64::from(i32::MIN), f64::from(i32::MAX));
    #[allow(clippy::cast_possible_truncation)]
    Fixed::from_raw(clamped.round() as i32)
}

/// Returns the concise human-readable label for an engagement [`Stance`].
#[must_use]
pub const fn stance_display_label(stance: Stance) -> &'static str {
    match stance {
        Stance::Aggressive => "Aggressive",
        Stance::Defensive => "Defensive",
        Stance::HoldPosition => "Hold Position",
        Stance::HoldFire => "Hold Fire",
        Stance::Scout => "Scout",
        Stance::ReturnFire => "Return Fire",
    }
}

/// Returns the concise human-readable label for a squad [`Formation`].
#[must_use]
pub const fn formation_display_label(formation: Formation) -> &'static str {
    match formation {
        Formation::Default => "Default",
        Formation::TanksFront => "Tanks Front",
        Formation::SpreadAntiSplash => "Spread",
        Formation::TightColumn => "Column",
    }
}

/// Returns whether a diveable unit is currently submerged OR actively diving / queued to dive
/// (`[M-2]` — prevents mid-dive toggles from re-emitting `SetSubmerged { submerged: true }`).
#[must_use]
pub(crate) fn effective_submerge_intent(u: &UnitState) -> bool {
    if let Some(target) = u.work_queue.iter().rev().find_map(|item| match item.kind {
        rw_sim::ActionWorkKind::NautilusSubmerge { target_submerged } => Some(target_submerged),
        _ => None,
    }) {
        return target;
    }
    u.submerge_target
}

#[derive(Clone, Copy)]
struct PickHit {
    dist_sq: f32,
}

/// Computes the UI click/selection reach radius in world pixels (`20 px/tile`) for `u` under
/// `zoom_scale` (`camera.zoom / 20.0`), `selected`, and `hostile` context (`P1-25`).
#[must_use]
pub fn cursor_pick_reach_px(
    world: &SimWorld,
    u: &rw_sim::UnitState,
    zoom_scale: f32,
    selected: bool,
    hostile: bool,
) -> f32 {
    let pre_scale_radius_px = world
        .registry()
        .unit(u.unit_type)
        .map_or(u.radius, |p| p.radius)
        .to_f32()
        * PICK_PX_PER_TILE;
    let base_px = world
        .unit_profile(u.unit_type)
        .ui_target_radius_px()
        .unwrap_or_else(|| pre_scale_radius_px.max(6.0));
    let zoom = if zoom_scale.is_finite() && zoom_scale > 0.0 {
        zoom_scale
    } else {
        1.0
    };
    let sel_pad = if selected { 5.0 } else { 10.0 } / zoom;
    let hostile_pad = if hostile { 5.0 } else { 0.0 } / zoom;
    base_px + sel_pad + hostile_pad
}

/// Visual vertical screen-space lift (in world tiles, subtracted from `u.pos.y`) applied to
/// airborne units by `rw-render` (`rendered_altitude * 0.35`, matching `world.rs` + `batch.rs`).
#[must_use]
pub fn unit_visual_y_offset(world: &SimWorld, u: &rw_sim::UnitState) -> f32 {
    let alt = world
        .unit_profile(u.unit_type)
        .rendered_altitude(u.altitude)
        .to_f32();
    if alt.is_finite() && alt > 0.0 {
        alt * 0.35
    } else {
        0.0
    }
}

/// Returns hit classification if `point` lies strictly inside `u`'s lifted visual target circle
/// `(u.pos.x, u.pos.y - unit_visual_y_offset(world, u))` (`P1-25`, `P3CU-001`).
fn cursor_pick_hit(
    world: &SimWorld,
    u: &rw_sim::UnitState,
    point: [f32; 2],
    zoom_scale: f32,
    selected: bool,
    hostile: bool,
) -> Option<PickHit> {
    let horiz_px = (u.pos.x.to_f32() - point[0]) * PICK_PX_PER_TILE;
    let vert_px =
        ((u.pos.y.to_f32() - unit_visual_y_offset(world, u)) - point[1]) * PICK_PX_PER_TILE;
    let dist_sq_px = horiz_px * horiz_px + vert_px * vert_px;
    let reach_px = cursor_pick_reach_px(world, u, zoom_scale, selected, hostile);
    (dist_sq_px < reach_px * reach_px).then_some(PickHit {
        dist_sq: dist_sq_px,
    })
}

#[inline]
fn is_better_pick(hit: PickHit, best: Option<(UnitId, PickHit)>) -> bool {
    best.is_none_or(|(_, cur)| hit.dist_sq < cur.dist_sq)
}

/// Finds the closest live selectable unit at `world_pos` (honoring `can_select_unit`, camera
/// zoom, selection state, allegiance padding, Replay Fog-of-War perspective, and airborne lift).
fn find_selectable_unit_at_world(
    input: &RtsInputController,
    world: &SimWorld,
    world_pos: [f32; 2],
) -> Option<UnitId> {
    let zoom_scale = input.cursor_zoom_scale();
    let mut best: Option<(UnitId, PickHit)> = None;
    for u in world.units().dense_slice() {
        if !input.can_select_unit(world, u) {
            continue;
        }
        let selected = input.selected.contains(&u.id);
        let hostile = SimWorld::are_teams_hostile(input.local_team, u.team);
        if let Some(hit) = cursor_pick_hit(world, u, world_pos, zoom_scale, selected, hostile)
            && is_better_pick(hit, best)
        {
            best = Some((u.id, hit));
        }
    }
    best.map(|(id, _)| id)
}

/// Finds the closest live unit at `world_pos` visible to `viewer_team` (respecting Fog of War,
/// stealth cloak, submarine submerge visibility, and airborne lift), optionally filtered by
/// `team_filter`.
#[must_use]
pub fn find_visible_unit_at_world(
    world: &SimWorld,
    world_pos: [f32; 2],
    viewer_team: TeamId,
    reveal_all: bool,
    team_filter: Option<TeamId>,
) -> Option<UnitId> {
    find_visible_unit_at_world_with_options(
        world,
        world_pos,
        viewer_team,
        reveal_all,
        false,
        team_filter,
    )
}

/// Finds the closest live unit at `world_pos` visible to `viewer_team`, honoring paused
/// Sandbox fog enforcement (`suppress_sim_reveal_all`, `V06`).
#[must_use]
pub fn find_visible_unit_at_world_with_options(
    world: &SimWorld,
    world_pos: [f32; 2],
    viewer_team: TeamId,
    reveal_all: bool,
    suppress_sim_reveal_all: bool,
    team_filter: Option<TeamId>,
) -> Option<UnitId> {
    find_visible_unit_at_world_with_context(
        world,
        world_pos,
        viewer_team,
        reveal_all,
        suppress_sim_reveal_all,
        team_filter,
        1.0,
        None,
    )
}

/// Unified unit visibility evaluator matching `snapshot_bridge.rs`:
/// - Honors explicit omniscience (`is_omni` or `!suppress_sim_reveal_all && is_explicit_reveal_all`),
///   NEVER treating `FogMode::None` as omniscience (stealth units without a detector stay hidden!).
/// - Enforces isolated per-player fog via `unit_visibility_for_player` /
///   `unit_visibility_for_player_ignoring_reveal_all` whenever `!world.shares_fog_with_allies()`
///   and `viewer_player` is `Some`.
#[must_use]
pub(crate) fn is_unit_visible_to_viewer(
    world: &SimWorld,
    u: &UnitState,
    viewer_team: TeamId,
    viewer_player: Option<PlayerId>,
    is_omni: bool,
    suppress_sim_reveal_all: bool,
) -> bool {
    if u.is_embarked() {
        return false;
    }
    let sim_explicit_reveal =
        !suppress_sim_reveal_all && world.fog().is_explicit_reveal_all(viewer_team);
    if is_omni || sim_explicit_reveal {
        return true;
    }
    if !world.shares_fog_with_allies()
        && let Some(vp) = viewer_player
    {
        if u.owner == vp {
            return true;
        }
        let vis = if suppress_sim_reveal_all {
            world.unit_visibility_for_player_ignoring_reveal_all(vp, u.id)
        } else {
            world.unit_visibility_for_player(vp, u.id)
        };
        return vis == UnitVisibility::Visible;
    }
    if u.team == viewer_team {
        return true;
    }
    let vis = if suppress_sim_reveal_all {
        world.unit_visibility_ignoring_reveal_all(viewer_team, u.id)
    } else {
        world.unit_visibility(viewer_team, u.id)
    };
    vis == UnitVisibility::Visible
}

/// Finds the closest live visible unit at `world_pos` with explicit camera `zoom_scale` and
/// active `selected` set (`P1-25`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn find_visible_unit_at_world_with_context(
    world: &SimWorld,
    world_pos: [f32; 2],
    viewer_team: TeamId,
    reveal_all: bool,
    suppress_sim_reveal_all: bool,
    team_filter: Option<TeamId>,
    zoom_scale: f32,
    selected_set: Option<&BTreeSet<UnitId>>,
) -> Option<UnitId> {
    find_visible_unit_at_world_for_player(
        world,
        world_pos,
        viewer_team,
        None,
        reveal_all,
        suppress_sim_reveal_all,
        team_filter,
        zoom_scale,
        selected_set,
    )
}

/// Finds the closest live visible unit at `world_pos` for `viewer_team` / `viewer_player`
/// using the exact same visibility rules as `snapshot_bridge.rs`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn find_visible_unit_at_world_for_player(
    world: &SimWorld,
    world_pos: [f32; 2],
    viewer_team: TeamId,
    viewer_player: Option<PlayerId>,
    is_omni: bool,
    suppress_sim_reveal_all: bool,
    team_filter: Option<TeamId>,
    zoom_scale: f32,
    selected_set: Option<&BTreeSet<UnitId>>,
) -> Option<UnitId> {
    let mut best: Option<(UnitId, PickHit)> = None;
    for u in world.units().dense_slice() {
        if u.is_embarked() {
            continue;
        }
        if let Some(t) = team_filter
            && u.team != t
        {
            continue;
        }
        if !is_unit_visible_to_viewer(
            world,
            u,
            viewer_team,
            viewer_player,
            is_omni,
            suppress_sim_reveal_all,
        ) {
            continue;
        }
        let selected = selected_set.is_some_and(|s| s.contains(&u.id));
        let hostile = SimWorld::are_teams_hostile(viewer_team, u.team);
        if let Some(hit) = cursor_pick_hit(world, u, world_pos, zoom_scale, selected, hostile)
            && is_better_pick(hit, best)
        {
            best = Some((u.id, hit));
        }
    }
    best.map(|(id, _)| id)
}

/// Finds the closest live unit at `world_pos`, optionally filtered by `team_filter`, using
/// explicit camera `zoom_scale` (`camera.zoom / 20.0`) and active `selected_set` for
/// friendly/non-hostile cursor reach padding (`P1-25`).
#[must_use]
pub fn find_unit_at_world_with_context(
    world: &SimWorld,
    world_pos: [f32; 2],
    team_filter: Option<TeamId>,
    zoom_scale: f32,
    selected_set: Option<&BTreeSet<UnitId>>,
) -> Option<UnitId> {
    let mut best: Option<(UnitId, PickHit)> = None;
    for u in world.units().dense_slice() {
        if u.is_embarked() {
            continue;
        }
        if let Some(t) = team_filter
            && u.team != t
        {
            continue;
        }
        let selected = selected_set.is_some_and(|s| s.contains(&u.id));
        if let Some(hit) = cursor_pick_hit(world, u, world_pos, zoom_scale, selected, false)
            && is_better_pick(hit, best)
        {
            best = Some((u.id, hit));
        }
    }
    best.map(|(id, _)| id)
}

/// Finds the closest live unit at `world_pos`, optionally filtered by `team_filter`.
#[must_use]
pub fn find_unit_at_world(
    world: &SimWorld,
    world_pos: [f32; 2],
    team_filter: Option<TeamId>,
) -> Option<UnitId> {
    find_unit_at_world_with_context(world, world_pos, team_filter, 1.0, None)
}

/// Finds the closest hostile unit at `world_pos` that is actually visible to `friendly_team`
/// (never targets fog-hidden, radar-only, cloaked, or undetected submerged enemies).
#[must_use]
pub fn find_enemy_at_world(
    world: &SimWorld,
    world_pos: [f32; 2],
    friendly_team: TeamId,
) -> Option<UnitId> {
    find_enemy_at_world_with_options(world, world_pos, friendly_team, false, false)
}

/// Finds the closest hostile unit at `world_pos` honoring paused Sandbox fog overrides (`RC5443`).
#[must_use]
pub fn find_enemy_at_world_with_options(
    world: &SimWorld,
    world_pos: [f32; 2],
    friendly_team: TeamId,
    reveal_all: bool,
    suppress_sim_reveal_all: bool,
) -> Option<UnitId> {
    find_enemy_at_world_with_zoom(
        world,
        world_pos,
        friendly_team,
        reveal_all,
        suppress_sim_reveal_all,
        1.0,
    )
}

/// Finds the closest hostile visible unit at `world_pos` using explicit `zoom_scale` (`P1-25`).
#[must_use]
pub fn find_enemy_at_world_with_zoom(
    world: &SimWorld,
    world_pos: [f32; 2],
    friendly_team: TeamId,
    reveal_all: bool,
    suppress_sim_reveal_all: bool,
    zoom_scale: f32,
) -> Option<UnitId> {
    pick_enemy(
        world,
        world_pos,
        friendly_team,
        reveal_all,
        suppress_sim_reveal_all,
        zoom_scale,
    )
    .map(|hit| hit.target)
}

/// Finds the closest hostile unit at `world_pos` visible to `(friendly_team, viewer_player)`
/// under the exact same visibility rules as `snapshot_bridge.rs`.
#[must_use]
pub fn find_enemy_at_world_for_player(
    world: &SimWorld,
    world_pos: [f32; 2],
    friendly_team: TeamId,
    viewer_player: Option<PlayerId>,
    is_omni: bool,
    suppress_sim_reveal_all: bool,
    zoom_scale: f32,
) -> Option<UnitId> {
    pick_enemy_for_player(
        world,
        world_pos,
        friendly_team,
        viewer_player,
        is_omni,
        suppress_sim_reveal_all,
        zoom_scale,
    )
    .map(|hit| hit.target)
}

struct EnemyPick {
    target: UnitId,
    socket: Option<(u8, u32)>,
}

impl EnemyPick {
    fn command(self, units: Vec<UnitId>, queued: bool) -> PlayerCommand {
        let target = self.target;
        if let Some((slot, generation)) = self.socket {
            PlayerCommand::AttackAttachment {
                units,
                target,
                slot,
                generation,
                queued,
            }
        } else {
            PlayerCommand::AttackTarget {
                units,
                target,
                queued,
            }
        }
    }
}

fn pick_enemy(
    world: &SimWorld,
    world_pos: [f32; 2],
    friendly_team: TeamId,
    reveal_all: bool,
    suppress_sim_reveal_all: bool,
    zoom_scale: f32,
) -> Option<EnemyPick> {
    pick_enemy_for_player(
        world,
        world_pos,
        friendly_team,
        None,
        reveal_all,
        suppress_sim_reveal_all,
        zoom_scale,
    )
}

fn pick_enemy_for_player(
    world: &SimWorld,
    world_pos: [f32; 2],
    friendly_team: TeamId,
    viewer_player: Option<PlayerId>,
    is_omni: bool,
    suppress_sim_reveal_all: bool,
    zoom_scale: f32,
) -> Option<EnemyPick> {
    let sim_explicit_reveal =
        !suppress_sim_reveal_all && world.fog().is_explicit_reveal_all(friendly_team);
    let effective_omni = is_omni || sim_explicit_reveal;
    let isolated_player = (!effective_omni && !world.shares_fog_with_allies())
        .then_some(viewer_player)
        .flatten();
    let mut socket = None;
    let mut best: Option<(UnitId, PickHit)> = None;
    for u in world.units().dense_slice() {
        // SA019/ECX002: Exclude friendly, allied, and neutral deposits (`TeamId::NEUTRAL`).
        if u.is_embarked() || !SimWorld::are_teams_hostile(friendly_team, u.team) {
            continue;
        }
        if !is_unit_visible_to_viewer(
            world,
            u,
            friendly_team,
            viewer_player,
            is_omni,
            suppress_sim_reveal_all,
        ) {
            continue;
        }
        if let Some(hit) = cursor_pick_hit(world, u, world_pos, zoom_scale, false, true)
            && is_better_pick(hit, best)
        {
            best = Some((u.id, hit));
            socket = None;
        }
        let safe_zoom = if zoom_scale.is_finite() && zoom_scale > 0.0 {
            zoom_scale.max(0.05)
        } else {
            1.0
        };
        for (slot, attachment) in (0u8..).zip(&u.attachments) {
            let p = if effective_omni {
                u.modular_slot_world_pos(usize::from(slot))
            } else if let Some(vp) = isolated_player {
                let pos = u.modular_slot_world_pos(usize::from(slot));
                let tile = world.map().world_to_tile(pos);
                let shroud_off = world.config().effective_fog_mode() == rw_types::FogMode::None;
                if !shroud_off && world.player_fog_tile_state(vp, tile) != FogState::Visible {
                    continue;
                }
                pos
            } else if suppress_sim_reveal_all {
                let pos = u.modular_slot_world_pos(usize::from(slot));
                let shroud_off = world.config().effective_fog_mode() == rw_types::FogMode::None;
                if !shroud_off {
                    let map = world.map();
                    let tile = map.world_to_tile(pos);
                    let visible = world
                        .fog()
                        .team_fog_snapshot(friendly_team)
                        .is_some_and(|tf| {
                            if tile.x < 0
                                || tile.y < 0
                                || tile.x >= i32::from(map.width)
                                || tile.y >= i32::from(map.height)
                            {
                                return false;
                            }
                            #[allow(clippy::cast_sign_loss)]
                            let idx =
                                (tile.y as usize) * usize::from(map.width) + (tile.x as usize);
                            let bit_word = idx / 64;
                            let mask = 1_u64 << (idx % 64);
                            tf.visible.get(bit_word).copied().unwrap_or(0) & mask != 0
                        });
                    if !visible {
                        continue;
                    }
                }
                pos
            } else if let Some(p) =
                world.attachment_target(friendly_team, u.id, slot, attachment.generation)
            {
                p
            } else {
                continue;
            };
            let dx = (p.x.to_f32() - world_pos[0]) * PICK_PX_PER_TILE;
            let dy =
                (p.y.to_f32() - unit_visual_y_offset(world, u) - world_pos[1]) * PICK_PX_PER_TILE;
            let hit = PickHit {
                dist_sq: dx * dx + dy * dy,
            };
            let reach = 10.0 + 10.0 / safe_zoom;
            if hit.dist_sq < reach * reach && is_better_pick(hit, best) {
                best = Some((u.id, hit));
                socket = Some((slot, attachment.generation));
            }
        }
    }
    best.map(|(target, _)| EnemyPick { target, socket })
}

/// Computes evenly spaced Line Formation target slots along `[start, end]` and the perpendicular
/// facing angle (in radians) for RMB-drag deployment.
///
/// For large squads dragged across a narrow line, wraps cleanly into rear ranks spaced behind the
/// front line along `-facing` so units never stack onto a single point.
#[must_use]
pub fn compute_line_formation_slots(
    start: [f32; 2],
    end: [f32; 2],
    unit_count: usize,
) -> (Vec<Vec2Fx>, f32) {
    if unit_count == 0 {
        return (Vec::new(), 0.0);
    }
    let dx = end[0] - start[0];
    let dy = end[1] - start[1];
    let len = dx.hypot(dy).max(0.001);
    let ux = dx / len;
    let uy = dy / len;
    // Perpendicular facing normal (left-to-right drag faces North / -Y)
    let nx = uy;
    let ny = -ux;
    let facing_rad = ny.atan2(nx);

    if unit_count == 1 {
        let mid = [
            f32::midpoint(start[0], end[0]),
            f32::midpoint(start[1], end[1]),
        ];
        return (vec![vec2_from_f32(mid)], facing_rad);
    }

    #[allow(clippy::cast_precision_loss)]
    let raw_spacing = len / (unit_count - 1) as f32;
    let mut slots = Vec::with_capacity(unit_count);

    if raw_spacing >= 0.9 {
        // Crisp single-rank line from start to end
        #[allow(clippy::cast_precision_loss)]
        let denom = (unit_count - 1) as f32;
        for i in 0..unit_count {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f32 / denom;
            slots.push(vec2_from_f32([start[0] + dx * t, start[1] + dy * t]));
        }
    } else {
        // Multi-rank fallback behind the front line when dragging many units across a short line
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let per_row = ((len / 1.1).floor() as usize).max(2);
        let row_depth = 1.6_f32;
        for i in 0..unit_count {
            let row = i / per_row;
            let col = i % per_row;
            let row_count = (unit_count - row * per_row).min(per_row);
            #[allow(clippy::cast_precision_loss)]
            let t = if row_count <= 1 {
                0.5
            } else {
                col as f32 / (row_count - 1) as f32
            };
            #[allow(clippy::cast_precision_loss)]
            let back = row as f32 * row_depth;
            let px = start[0] + dx * t - nx * back;
            let py = start[1] + dy * t - ny * back;
            slots.push(vec2_from_f32([px, py]));
        }
    }

    (slots, facing_rad)
}

/// Computes evenly spaced Line Formation target slots and clamps every slot (including multi-rank
/// rear rows near map borders) strictly inside `[0.0, map_w) x [0.0, map_h)`.
#[must_use]
pub fn compute_line_formation_slots_clamped(
    start: [f32; 2],
    end: [f32; 2],
    unit_count: usize,
    map_w: f32,
    map_h: f32,
) -> (Vec<Vec2Fx>, f32) {
    let (slots, facing) = compute_line_formation_slots(start, end, unit_count);
    let max_x = (map_w - 0.25).max(0.25);
    let max_y = (map_h - 0.25).max(0.25);
    let min_x = 0.25_f32.min(max_x);
    let min_y = 0.25_f32.min(max_y);
    let clamped = slots
        .into_iter()
        .map(|s| {
            let x = s.x.to_f32().clamp(min_x, max_x);
            let y = s.y.to_f32().clamp(min_y, max_y);
            vec2_from_f32([x, y])
        })
        .collect();
    (clamped, facing)
}

/// Finds all damaged friendly units or incomplete friendly structures within `radius` tiles of `center`,
/// ordered nearest-first (deterministic tie-break by [`UnitId`]).
#[must_use]
pub fn find_damaged_allies_in_area(
    world: &SimWorld,
    center: [f32; 2],
    radius: f32,
    team: TeamId,
) -> Vec<(UnitId, Vec2Fx)> {
    let r2 = radius * radius;
    let mut found: Vec<(UnitId, Vec2Fx, f32)> = Vec::new();
    for u in world.units().dense_slice() {
        if u.team != team || u.is_embarked() {
            continue;
        }
        if !(u.under_construction || u.hp < u.max_hp) {
            continue;
        }
        let dx = u.pos.x.to_f32() - center[0];
        let dy = u.pos.y.to_f32() - center[1];
        let d2 = dx * dx + dy * dy;
        if d2 <= r2 {
            found.push((u.id, u.pos, d2));
        }
    }
    found.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
    found.into_iter().map(|(id, pos, _)| (id, pos)).collect()
}

/// Finds all reclaimable battlefield wrecks within `radius` tiles of `center` that are
/// currently visible to `team` (never snaps builders to wrecks hidden under shroud/fog),
/// ordered nearest-first.
#[must_use]
pub fn find_wrecks_in_area(
    world: &SimWorld,
    center: [f32; 2],
    radius: f32,
    team: TeamId,
) -> Vec<Vec2Fx> {
    visible_wrecks_in_area(world, center, radius, team)
        .into_iter()
        .map(|(_, pos)| pos)
        .collect()
}

fn visible_wrecks_in_area(
    world: &SimWorld,
    center: [f32; 2],
    radius: f32,
    team: TeamId,
) -> Vec<(rw_sim::WreckId, Vec2Fx)> {
    visible_wrecks_in_area_with_fog(
        world,
        center,
        radius,
        team,
        world.fog().is_reveal_all(team),
        false,
    )
}

fn visible_wrecks_in_area_with_fog(
    world: &SimWorld,
    center: [f32; 2],
    radius: f32,
    team: TeamId,
    reveal_all: bool,
    suppress_reveal: bool,
) -> Vec<(rw_sim::WreckId, Vec2Fx)> {
    visible_wrecks_in_area_with_fog_for_player(
        world,
        center,
        radius,
        team,
        None,
        reveal_all,
        suppress_reveal,
    )
}

fn visible_wrecks_in_area_with_fog_for_player(
    world: &SimWorld,
    center: [f32; 2],
    radius: f32,
    team: TeamId,
    viewer_player: Option<PlayerId>,
    is_omni: bool,
    suppress_reveal: bool,
) -> Vec<(rw_sim::WreckId, Vec2Fx)> {
    if !radius.is_finite() || radius < 0.0 {
        return Vec::new();
    }
    let r2 = radius * radius;
    let shroud_disabled = is_omni
        || (!suppress_reveal && world.fog().is_explicit_reveal_all(team))
        || world.config().effective_fog_mode() == rw_types::FogMode::None;
    let isolated_player = (!shroud_disabled && !world.shares_fog_with_allies())
        .then_some(viewer_player)
        .flatten();
    let fog_snap = (!shroud_disabled && suppress_reveal && isolated_player.is_none())
        .then(|| world.fog().team_fog_snapshot(team))
        .flatten();
    let map = world.map();
    let mut found = Vec::new();
    for w in world.wrecks().dense_slice() {
        if w.remaining_credits <= 0 || w.decay_ticks == 0 {
            continue;
        }
        let wtile = map.world_to_tile(w.pos);
        if !shroud_disabled {
            let visible = if let Some(vp) = isolated_player {
                world.player_fog_tile_state(vp, wtile) == FogState::Visible
            } else if let Some(tf) = fog_snap.as_ref() {
                if wtile.x >= 0
                    && wtile.y >= 0
                    && wtile.x < i32::from(map.width)
                    && wtile.y < i32::from(map.height)
                {
                    #[allow(clippy::cast_sign_loss)]
                    let idx = (wtile.y as usize) * usize::from(map.width) + (wtile.x as usize);
                    let bit_word = idx / 64;
                    let bit = 1_u64 << (idx % 64);
                    tf.visible
                        .get(bit_word)
                        .is_some_and(|bits| (bits & bit) != 0)
                } else {
                    false
                }
            } else {
                world.fog().tile_state(team, wtile) == FogState::Visible
            };
            if !visible {
                continue;
            }
        }
        let dx = w.pos.x.to_f32() - center[0];
        let dy = w.pos.y.to_f32() - center[1];
        let d2 = dx * dx + dy * dy;
        if d2 <= r2 {
            found.push((w.pos, d2, w.id));
        }
    }
    found.sort_by(|a, b| {
        a.1.total_cmp(&b.1)
            .then_with(|| a.0.x.cmp(&b.0.x))
            .then_with(|| a.0.y.cmp(&b.0.y))
    });
    found.into_iter().map(|(pos, _, id)| (id, pos)).collect()
}

/// Finds the closest reclaimable battlefield wreck handle & position near `world_pos` that is
/// currently visible to `team` (never leaks hidden wrecks in unexplored or dark-shroud tiles).
#[must_use]
pub fn find_wreck_handle_at_world(
    world: &SimWorld,
    world_pos: [f32; 2],
    team: TeamId,
) -> Option<(rw_sim::WreckId, Vec2Fx)> {
    find_wreck_handle_at_world_with_fog(
        world,
        world_pos,
        team,
        world.fog().is_explicit_reveal_all(team),
        false,
    )
}

fn find_wreck_handle_at_world_with_fog(
    world: &SimWorld,
    world_pos: [f32; 2],
    team: TeamId,
    reveal_all: bool,
    suppress_reveal: bool,
) -> Option<(rw_sim::WreckId, Vec2Fx)> {
    visible_wrecks_in_area_with_fog(world, world_pos, 1.6, team, reveal_all, suppress_reveal)
        .into_iter()
        .next()
}

fn find_wreck_handle_at_world_with_fog_for_player(
    world: &SimWorld,
    world_pos: [f32; 2],
    team: TeamId,
    viewer_player: Option<PlayerId>,
    is_omni: bool,
    suppress_reveal: bool,
) -> Option<(rw_sim::WreckId, Vec2Fx)> {
    visible_wrecks_in_area_with_fog_for_player(
        world,
        world_pos,
        1.6,
        team,
        viewer_player,
        is_omni,
        suppress_reveal,
    )
    .into_iter()
    .next()
}

/// Finds the closest reclaimable battlefield wreck near `world_pos` that is currently visible
/// to `team` (never leaks hidden wrecks in unexplored or dark-shroud tiles).
#[must_use]
pub fn find_wreck_at_world(world: &SimWorld, world_pos: [f32; 2], team: TeamId) -> Option<Vec2Fx> {
    find_wreck_handle_at_world(world, world_pos, team).map(|(_, pos)| pos)
}

/// Finds the local team's Command Center handle and world position.
#[must_use]
fn find_command_center(world: &SimWorld, team: TeamId) -> Option<(UnitId, [f32; 2])> {
    world
        .units()
        .dense_slice()
        .iter()
        .find(|u| {
            u.team == team
                && !u.is_embarked()
                && world.unit_profile(u.unit_type).role == UnitRole::CommandCenter
        })
        .map(|u| (u.id, [u.pos.x.to_f32(), u.pos.y.to_f32()]))
}

#[must_use]
fn centroid_of_units(world: &SimWorld, ids: impl IntoIterator<Item = UnitId>) -> Option<[f32; 2]> {
    let (mut sx, mut sy, mut n) = (0.0_f32, 0.0_f32, 0_u32);
    for id in ids {
        if let Some(u) = world.unit(id) {
            sx += u.pos.x.to_f32();
            sy += u.pos.y.to_f32();
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    Some([sx / n as f32, sy / n as f32])
}

fn compute_squad_centroid_and_domain(world: &SimWorld, units: &[UnitId]) -> (Vec2Fx, MoveDomain) {
    let mut sx = 0.0_f32;
    let mut sy = 0.0_f32;
    let mut count = 0_u32;
    let mut domain = MoveDomain::Land;
    for &id in units {
        if let Some(u) = world.unit(id) {
            if count == 0 {
                domain = u.move_domain;
            }
            sx += u.pos.x.to_f32();
            sy += u.pos.y.to_f32();
            count += 1;
        }
    }
    if count == 0 {
        return (Vec2Fx::ZERO, domain);
    }
    #[allow(clippy::cast_precision_loss)]
    (
        vec2_from_f32([sx / count as f32, sy / count as f32]),
        domain,
    )
}

fn belongs_to_local_control_for(
    world: &SimWorld,
    local_player: PlayerId,
    local_team: TeamId,
    shared_control: bool,
    observer_override: bool,
    u: &UnitState,
) -> bool {
    if observer_override
        || world.has_surrendered(local_player)
        || (!world.is_sandbox() && world.is_team_eliminated(local_team))
        || world.config().players.iter().any(|slot| {
            slot.id == local_player && slot.control == rw_types::PlayerControl::Observer
        })
    {
        return false;
    }
    if u.team != local_team {
        return false;
    }
    if shared_control {
        return u.owner == local_player || !world.is_player_share_opt_out(u.owner);
    }
    let same_team_slots = world
        .config()
        .players
        .iter()
        .filter(|slot| slot.team == local_team)
        .count();
    if same_team_slots <= 1 {
        return true;
    }
    u.owner == local_player
}

#[cfg(test)]
mod socket_tests {
    use super::*;
    #[test]
    fn uba001_012_014_socket_picking_visibility_and_deployed_hud_cadence() {
        let mods = crate::adapters::ModBridge::load_from_dir(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"),
        );
        let reg = mods.active_registry();
        let mut cfg = rw_types::MatchConfig::default_skirmish(101, "socket");
        cfg.starting_credits = 50_000;
        cfg.set_fog_mode(rw_types::FogMode::Los);
        let mut world = SimWorld::with_world(
            rw_sim::MapData::flat_industrial(90, 90),
            reg.clone(),
            101,
            2,
            cfg,
        );
        let spider = world
            .spawn_unit(
                TeamId(1),
                reg.unit_by_code_name("modular_spider").unwrap().id,
                Vec2Fx::from_ints(40, 40),
            )
            .unwrap();
        world.step(&[SimCommand::ModularSlotAction {
            team: TeamId(1),
            spider,
            slot_index: 5,
            action: rw_types::ModularSlotAction::Install(rw_types::ModularSlotKind::ShieldGen),
        }]);
        world.step_ticks(1200);
        let u = world.unit(spider).unwrap();
        let center = u.modular_slot_world_pos(5);
        let point = [center.x.to_f32(), center.y.to_f32() - u.altitude.to_f32()];
        let generation = u.attachments[5].generation;
        assert!(pick_enemy(&world, point, TeamId(0), false, false, 1.).is_none());
        let mut overlays = crate::snapshot_bridge::ClientOverlayData::default();
        overlays.selected_units.insert(spider);
        let snap = crate::snapshot_bridge::build_render_snapshot(
            &world,
            TeamId(0),
            rw_render::Camera2D::new([40., 40.], 20.),
            rw_render::RenderQuality::High,
            1.,
            &overlays,
        );
        assert!(!snap.units.iter().any(|u| u.id == spider));
        assert_eq!(snap.range_rings.len(), 0);
        let turret = world
            .spawn_unit(
                TeamId(0),
                reg.unit_by_code_name("mobile_turret").unwrap().id,
                Vec2Fx::from_ints(45, 40),
            )
            .unwrap();
        world.step_ticks(10);
        let pick = pick_enemy(&world, point, TeamId(0), false, false, 1.).unwrap();
        assert_eq!((pick.target, pick.socket), (spider, Some((5, generation))));
        let u = world.unit_mut(turret).unwrap();
        let mobile = crate::hud::format_live_unit_attack_info(&reg, u, 0).unwrap();
        u.is_deployed = true;
        let deployed = crate::hud::format_live_unit_attack_info(&reg, u, 0).unwrap();
        assert!(mobile.0.contains("/1.2s") && deployed.0.contains("/0.8s"));
        assert!((deployed.2 / mobile.2 - 1.4).abs() < 0.001);
        let defense = reg.unit_by_code_name("anti_nuke_defense").unwrap().id;
        assert_eq!(crate::hud::estimate_unit_dps(&reg, defense), 0.);
    }
}
