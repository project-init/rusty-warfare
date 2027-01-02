//! Decoupled `60 Hz` deterministic simulation runner with `144 Hz+` snapshot interpolation,
//! live `rw-modding::LuauRuntime` hooks (`step_with_hooks`), live `rw-ai` native AI
//! (`AiCommander`, Loop 4 `SmartPathAdvisor`, Loop 5 `MicroAssist`), real `.rwr`
//! `ReplayRecorder` capture, live serverless `rw-net` P2P `LockstepSession` integration,
//! Sandbox live controls, deterministic `.rwr` Replay playback, and `F3` perf metrics.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use rw_ai::{AiCommander, AiDifficulty, MicroAssist};
use rw_modding::{LoadedModPack, ModProfilerStats};
use rw_net::replay::{CommandAuthority, ReplayTimeline};
use rw_net::{
    DesyncReport, LockstepSession, MatchSave, ReplayCommand, ReplayFile, ReplayPlayer,
    ReplayRecorder,
};
use rw_render::{
    FrameStats, PreparedFrame, RenderFormationPreview, RenderQuality, RenderRallyLine,
    RenderSnapshot, RenderThreatZone, RenderWaypointChain, SharedMapStatic, active_unit_atlas,
    interpolate_snapshots_into, prepare_frame_with_shared_map,
};
use rw_sim::{FogState, ModularSlotAction, RallyMode, SimCommand, SimWorld, unit_ids};
use rw_types::{
    BakedRegistry, CYBERPUNK_HUD, DEFAULT_INPUT_DELAY_TICKS, FogMode, Formation, MatchConfig,
    MoveDomain, OrderId, PingKind, PlayerCommand, PlayerControl, PlayerId, ProjectileKind, RectFx,
    Rgba8, RoutePolicy, SIM_TICK_HZ, StampedCommand, TeamId, TerrainKind, Tick, TilePos, UnitId,
    UnitTypeId, Vec2Fx, WeaponId,
};

use crate::adapters::{
    MapCatalogEntry, NetBridge, ReplayArchive, SPECTATOR_CHAT_TEAM, SmartPathBridge,
    read_process_rss_mb_opt, resolve_unit_type,
};
use crate::audio::{SfxCue, SynthAudioEngine};
use crate::input::{
    CommandMode, RtsInputController, TacticalToast, TimedGhostRoute, WaypointKind, WaypointNode,
    vec2_from_f32,
};
use crate::mod_sink::ClientModSink;
use crate::snapshot_bridge::{
    ClientOverlayData, FogTemporalSmoother, StaticMapBuffers, build_render_snapshot_reusing_static,
    build_render_snapshot_with_presentation, clone_snapshot_reusing_static,
    collect_overlay_range_rings_for_viewer, static_map_content_hash,
};
use crate::state::GameModeKind;

/// Fixed deterministic simulation timestep (`1 / 60 s`).
pub const SIM_STEP_SECS: f64 = 1.0 / (SIM_TICK_HZ as f64);

/// Interval in `60 Hz` ticks between periodic post-game timeline chart samples (`5.0 s`).
pub const TIMELINE_SAMPLE_INTERVAL_TICKS: u64 = 300;
/// Hard cap on stored post-game timeline samples (`<= 720` points).
pub const MAX_TIMELINE_SAMPLES: usize = 720;
/// Maximum number of War Log entries retained in the ring buffer.
pub const MAX_WAR_LOG_ENTRIES: usize = 64;
/// Per-sector damage alert cooldown in `60 Hz` ticks (`3.0 s`) to prevent War Log spam.
pub const WAR_LOG_DAMAGE_COOLDOWN_TICKS: u64 = 180;
/// Spatial coalescing radius in world tiles for nearby matching War Log events
/// (coalescing radius: `300 px` = `15` tiles).
pub const WAR_LOG_COALESCE_RADIUS_TILES: f32 = 15.0;
/// Temporal coalescing window for non-damage War Log events (`5 s` = `300` ticks).
pub const WAR_LOG_COALESCE_TICKS: u64 = 300;
/// Temporal coalescing window for damage War Log events (`20 s` = `1200` ticks).
pub const WAR_LOG_DAMAGE_COALESCE_TICKS: u64 = 1_200;
/// On-screen War Log entry visibility lifetime (`20 s` = `1200` ticks).
pub const WAR_LOG_VISIBLE_LIFETIME_TICKS: u64 = 1_200;
/// Maximum tactical pings permitted per sliding window (`4` pings per `5 s` anti-spam guard).
pub const PING_RATE_LIMIT_MAX: usize = 4;
/// Sliding window duration in simulation ticks for tactical ping anti-spam (`5 s` = `300` ticks).
pub const PING_RATE_LIMIT_WINDOW_TICKS: u64 = 300;
/// Maximum number of recent tactical alert locations retained for `Ctrl+Space` jump cycling.
pub const MAX_NOTIFICATION_JUMP_HISTORY: usize = 32;
/// Maximum number of retained rich in-game chat messages.
pub const MAX_CHAT_HISTORY: usize = 128;
/// Duration in seconds over which the trailing damage HP bar decays to current HP.
const TRAILING_HP_DECAY_SECS: f32 = 0.8;
/// Stall duration threshold before surfacing a `"Waiting for P#..."` lockstep banner.
const LOCKSTEP_STALL_THRESHOLD: Duration = Duration::from_secs(2);
/// Cadence in `60 Hz` ticks (`0.5 s`) for Loop 4 in-flight transit ambush checks.
const PATH_AMBUSH_CHECK_INTERVAL_TICKS: u64 = 30;
/// Cadence in `60 Hz` ticks (`3.0 s`) for pruning dead unit entries from Loop 4 `SmartPathAdvisor`.
const PATH_PRUNE_STATE_INTERVAL_TICKS: u64 = 180;

/// Global airborne strategic missile indicator (`Nuke` / `AntiNuke`) rendered on the minimap
/// regardless of Fog of War (global nuke alert behavior), exposing
/// ONLY live missile world position, kind, and launching team — never leaking the silo's exact
/// target coordinate!
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AirborneStrategicDot {
    /// Current live world-space position of the airborne missile.
    pub pos: [f32; 2],
    /// Strategic projectile class (`ProjectileKind::Nuke` or `ProjectileKind::AntiNuke`).
    pub kind: ProjectileKind,
    /// Launching team identifier.
    pub team: TeamId,
}

type CollectedSavePending = (Vec<(Tick, Vec<ReplayCommand>)>, Vec<(Tick, Vec<bool>)>, u32);

static MATCH_GEN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_match_gen_seq() -> u64 {
    MATCH_GEN_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Computes the next faster simulation speed using adaptive step sizing:
/// `±0.25` below `2x`, `±0.5` for `2..6x`, `±2.0` for `6..16x`, `±4.0` above `16x`,
/// snapping cleanly to `1.0x` and stepping `0.1x -> 0.25x` out of Sandbox slow-motion.
#[must_use]
pub fn rw_step_speed_faster(current: f32, max_speed: f32) -> f32 {
    let cur = if current.is_finite() { current } else { 1.0 };
    let cap = if max_speed.is_finite() && max_speed > 0.0 {
        max_speed
    } else {
        1.0
    };
    if cur >= cap - 1e-4 {
        return cap;
    }
    let raw_next = if cur < 0.25 - 1e-4 {
        0.25
    } else {
        let step = if cur < 2.0 - 1e-4 {
            0.25
        } else if cur < 6.0 - 1e-4 {
            0.5
        } else if cur < 16.0 - 1e-4 {
            2.0
        } else {
            4.0
        };
        ((cur + step) * 100.0).round() / 100.0
    };
    let snapped = if (cur < 1.0 - 1e-4 && raw_next > 1.0 + 1e-4) || (raw_next - 1.0).abs() < 0.12 {
        1.0
    } else {
        raw_next
    };
    snapped.min(cap)
}

/// Computes the next slower simulation speed using adaptive step sizing:
/// `±0.25` strictly below `2x`, `±0.5` for `2..6x`, `±2.0` for `6..16x`, `±4.0` at or above `16x`,
/// snapping cleanly to `1.0x` and stepping `0.25x -> 0.1x` when `min_speed <= 0.1` (Sandbox).
#[must_use]
pub fn rw_step_speed_slower(current: f32, min_speed: f32) -> f32 {
    let cur = if current.is_finite() { current } else { 1.0 };
    let floor = if min_speed.is_finite() && min_speed > 0.0 {
        min_speed
    } else {
        0.25
    };
    if cur <= floor + 1e-4 {
        return floor;
    }
    let raw_next = if cur <= 0.25 + 1e-4 {
        floor
    } else {
        let step = if cur < 2.0 - 1e-4 {
            0.25
        } else if cur < 6.0 - 1e-4 {
            0.5
        } else if cur < 16.0 - 1e-4 {
            2.0
        } else {
            4.0
        };
        ((cur - step) * 100.0).round() / 100.0
    };
    let snapped = if (cur > 1.0 + 1e-4 && raw_next < 1.0 - 1e-4) || (raw_next - 1.0).abs() < 0.12 {
        1.0
    } else {
        raw_next
    };
    snapped.max(floor)
}

/// Sandbox Panel live controls state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SandboxPanelState {
    /// Selected unit prototype to spawn from `BakedRegistry`.
    pub selected_unit_type: UnitTypeId,
    /// Number of units to spawn per click (`1..=10`).
    pub spawn_count: u16,
    /// Active team being controlled & granted credits (`0..=9`).
    pub active_team: TeamId,
    /// When `true`, all structures under construction finish instantly each tick.
    pub instant_build: bool,
    /// When `true`, fog-of-war shroud is disabled for inspection.
    pub fog_disabled: bool,
    /// Filter query for searching `BakedRegistry` prototypes.
    pub unit_filter: String,
}

impl Default for SandboxPanelState {
    fn default() -> Self {
        Self {
            selected_unit_type: unit_ids::TANK,
            spawn_count: 1,
            active_team: TeamId(0),
            instant_build: false,
            fog_disabled: true,
            unit_filter: String::new(),
        }
    }
}

/// Deterministic `.rwr` replay playback controls state.
#[derive(Clone, Debug)]
pub struct ReplayPlaybackState {
    /// Canonical replay driver bound to the runner's world.
    timeline: Option<ReplayTimeline>,
    /// Fatal replay error. Playback stays stopped until a fresh start.
    pub error: Option<String>,
    /// Legacy integer playback speed multiplier (`1..=64`, kept synced with [`Self::speed_f32`]).
    pub speed_multiplier: u8,
    /// Continuous replay playback speed multiplier (`0.25x..=64.0x`).
    pub speed_f32: f32,
    /// Last synchronized `speed_multiplier` value to detect direct external `u8` mutations.
    last_u8_speed: u8,
    /// Whether replay playback is paused.
    pub paused: bool,
    /// Observer fog-of-war reveal toggle.
    pub observer_reveal_fog: bool,
    /// Active team perspective when viewing Fog-of-War in Replay mode (`!observer_reveal_fog`).
    pub observer_team: TeamId,
    /// Source map entry retained for deterministic timeline scrubbing/restarts.
    source_map: Option<MapCatalogEntry>,
    /// Source registry retained for deterministic timeline scrubbing/restarts.
    source_registry: Option<Arc<BakedRegistry>>,
    /// Source loaded mod pack retained so backward timeline scrubbing re-attaches Luau hooks.
    source_mod_pack: Option<Arc<LoadedModPack>>,
    /// Preview target tick while the user is actively dragging the replay timeline slider (`[M-7]`).
    pub scrub_preview_tick: Option<u64>,
    /// Coalesced non-drag seek target tick (`UI-017`) applied cleanly on the next frame/step.
    pub pending_seek_tick: Option<u64>,
}

impl Default for ReplayPlaybackState {
    fn default() -> Self {
        Self {
            timeline: None,
            error: None,
            speed_multiplier: 1,
            speed_f32: 1.0,
            last_u8_speed: 1,
            paused: false,
            observer_reveal_fog: true,
            observer_team: TeamId(0),
            source_map: None,
            source_registry: None,
            source_mod_pack: None,
            scrub_preview_tick: None,
            pending_seek_tick: None,
        }
    }
}

impl ReplayPlaybackState {
    /// Sets integer playback speed clamped cleanly to `1..=64` (preserving `[1, 2, 4, 8, 16, 32, 64]`).
    pub fn set_speed(&mut self, speed: u8) {
        let clamped = speed.clamp(1, 64);
        self.speed_multiplier = clamped;
        self.speed_f32 = f32::from(clamped);
        self.last_u8_speed = clamped;
    }

    /// Sets continuous replay playback speed clamped to `0.25x..=64.0x`.
    pub fn set_speed_f32(&mut self, speed: f32) {
        let clamped = if speed.is_finite() {
            speed.clamp(0.25, 64.0)
        } else {
            1.0
        };
        self.speed_f32 = clamped;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let u8_val = clamped.round().clamp(1.0, 64.0) as u8;
        self.speed_multiplier = u8_val;
        self.last_u8_speed = u8_val;
    }

    /// Synchronizes `speed_f32` if external UI directly mutated `speed_multiplier`.
    pub fn sync_external_u8_speed(&mut self) -> f32 {
        if self.speed_multiplier != self.last_u8_speed {
            let clamped = self.speed_multiplier.clamp(1, 64);
            self.speed_multiplier = clamped;
            self.speed_f32 = f32::from(clamped);
            self.last_u8_speed = clamped;
        }
        self.speed_f32.clamp(0.25, 64.0)
    }

    /// Toggles replay play/pause state.
    pub const fn toggle_pause(&mut self) {
        self.paused = !self.paused;
    }
}

/// Per-team economic & military valuation metrics sampled for the 4 post-game charts
/// (`Income`, `Army Value`, `Building Value`, `Total Value`) and live in-game Leaderboard.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct TeamTimelineMetrics {
    /// Passive credit income per second.
    pub income_per_sec: f32,
    /// Total credit valuation of all live non-structure units owned by this team.
    pub army_value: u64,
    /// Total cumulative credit valuation of all live structures owned by this team.
    pub building_value: u64,
    /// Combined valuation (`army_value + building_value`).
    pub total_value: u64,
    /// Current credit balance in team treasury.
    pub credits: i64,
}

/// Time-series match telemetry sample captured every `300` ticks (`5s`), at tick `0`, and at match end.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MatchTimelineSample {
    /// Simulation tick when this sample was recorded.
    pub tick: u64,
    /// Elapsed match seconds (`tick / 60.0`).
    pub elapsed_secs: f32,
    /// Per-team metrics keyed deterministically by [`TeamId`].
    pub teams: BTreeMap<TeamId, TeamTimelineMetrics>,
}

/// Per-player time-series telemetry sample synchronized 1:1 with [`MatchTimelineSample`] so
/// Post-Game Charts (`Players` vs `Teams` toggle) genuinely separate allied players in 2v2+.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayerTimelineSample {
    /// Simulation tick when this sample was recorded.
    pub tick: u64,
    /// Elapsed match seconds (`tick / 60.0`).
    pub elapsed_secs: f32,
    /// Per-player metrics keyed deterministically by [`PlayerId`].
    pub players: BTreeMap<PlayerId, TeamTimelineMetrics>,
}

/// Live in-game Leaderboard metric selector.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum LeaderboardMetric {
    /// Leaderboard hidden.
    #[default]
    None,
    /// Passive credit income per second.
    Income,
    /// Total credit value of live mobile army units.
    ArmyValue,
    /// Total cumulative credit value of live structures.
    BuildingValue,
    /// Combined army + building valuation.
    TotalValue,
    /// Current treasury credits.
    Credits,
}

impl LeaderboardMetric {
    /// Ordered list of all selectable leaderboard metrics.
    pub const ALL: [Self; 6] = [
        Self::None,
        Self::Income,
        Self::ArmyValue,
        Self::BuildingValue,
        Self::TotalValue,
        Self::Credits,
    ];

    /// Short human-readable label for HUD menus and headers.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "Off",
            Self::Income => "Income",
            Self::ArmyValue => "Army Value",
            Self::BuildingValue => "Building Value",
            Self::TotalValue => "Total Value",
            Self::Credits => "Credits",
        }
    }

    /// Advances to the next metric in [`Self::ALL`].
    #[must_use]
    pub const fn cycle_next(self) -> Self {
        match self {
            Self::None => Self::Income,
            Self::Income => Self::ArmyValue,
            Self::ArmyValue => Self::BuildingValue,
            Self::BuildingValue => Self::TotalValue,
            Self::TotalValue => Self::Credits,
            Self::Credits => Self::None,
        }
    }
}

/// Ranked row returned by [`MatchRunner::leaderboard_rows`].
#[derive(Clone, Debug, PartialEq)]
pub struct LeaderboardRow {
    /// Alliance team identifier.
    pub team: TeamId,
    /// Display callsign or team label.
    pub label: String,
    /// Palette slot index (`0..10`).
    pub color_index: u8,
    /// Primary ranked integer value for the requested [`LeaderboardMetric`].
    pub value: i64,
    /// Full valuation snapshot for this player or grouped team.
    pub metrics: TeamTimelineMetrics,
    /// Whether this team has been eliminated.
    pub eliminated: bool,
}

/// Category of an entry in the War Log ticker feed.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum WarLogKind {
    /// A factory finished producing a mobile unit.
    UnitCreated,
    /// A structure finished construction.
    BuildingComplete,
    /// A structure finished upgrading to a higher tier/branch.
    UpgradeComplete,
    /// Friendly mobile unit(s) took combat damage.
    UnitDamaged,
    /// Friendly base structure took combat damage.
    BaseDamaged,
    /// Strategic nuclear launch or detonation alert.
    NukeAlert,
    /// Tactical ping dropped on the battlefield/minimap.
    Ping,
}

impl WarLogKind {
    /// Short HUD prefix tag for War Log rendering.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::UnitCreated => "UNIT",
            Self::BuildingComplete => "BUILD",
            Self::UpgradeComplete => "UPGRADE",
            Self::UnitDamaged => "COMBAT",
            Self::BaseDamaged => "BASE",
            Self::NukeAlert => "NUKE",
            Self::Ping => "PING",
        }
    }

    /// Cyberpunk accent color for this War Log category.
    #[must_use]
    pub const fn accent_color(self) -> Rgba8 {
        match self {
            Self::UnitCreated | Self::Ping => CYBERPUNK_HUD.accent_cyan,
            Self::BuildingComplete | Self::UpgradeComplete => CYBERPUNK_HUD.accent_acid,
            Self::UnitDamaged => CYBERPUNK_HUD.accent_amber,
            Self::BaseDamaged | Self::NukeAlert => CYBERPUNK_HUD.accent_magenta,
        }
    }
}

/// Single event entry recorded in the War Log ring buffer (`<= 64` entries).
#[derive(Clone, Debug, PartialEq)]
pub struct WarLogEntry {
    /// Deterministic simulation tick when this event occurred.
    pub tick: u64,
    /// Elapsed match seconds (`tick / 60`).
    pub elapsed_secs: u64,
    /// Event category.
    pub kind: WarLogKind,
    /// Un-suffixed base message used for spatial/temporal coalescing.
    pub base_text: String,
    /// Human-readable alert message (includes `(xN)` suffix when coalesced `count > 1`).
    pub text: String,
    /// Number of coalesced matching events represented by this row (`>= 1`).
    pub count: u32,
    /// Optional click-to-jump / `Ctrl+Space` world coordinate.
    pub world_pos: Option<[f32; 2]>,
}

impl WarLogEntry {
    /// Formats [`Self::elapsed_secs`] as `MM:SS` (or `HH:MM:SS` once `>= 1 h`).
    #[must_use]
    pub fn formatted_timestamp(&self) -> String {
        format_elapsed_timestamp(self.elapsed_secs)
    }
}

/// All 11 tactical ping categories selectable in the Ping Palette.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum TacticalPingKind {
    /// General tactical attention ping.
    #[default]
    Normal,
    /// Coordinate assault on location.
    Attack,
    /// Reinforce or defend location.
    Defend,
    /// Warn of or request nuclear strike.
    Nuke,
    /// Request structure or expansion build here.
    Build,
    /// Request upgrade / tech transition here.
    Upgrade,
    /// Affirmative acknowledgement.
    Ok,
    /// Negative / cancel acknowledgement.
    No,
    /// Positive morale / celebration ping.
    Happy,
    /// Distress / setback ping.
    Sad,
    /// Fall back / retreat ping.
    Retreat,
}

impl TacticalPingKind {
    /// All 11 tactical ping kinds in canonical palette order.
    pub const ALL: [Self; 11] = [
        Self::Normal,
        Self::Attack,
        Self::Defend,
        Self::Nuke,
        Self::Build,
        Self::Upgrade,
        Self::Ok,
        Self::No,
        Self::Happy,
        Self::Sad,
        Self::Retreat,
    ];

    /// Display label rendered on the ping wheel, battlefield banner, and War Log.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Normal => "Ping",
            Self::Attack => "Attack",
            Self::Defend => "Defend",
            Self::Nuke => "Nuke",
            Self::Build => "Build",
            Self::Upgrade => "Upgrade",
            Self::Ok => "OK",
            Self::No => "No",
            Self::Happy => "Happy",
            Self::Sad => "Sad",
            Self::Retreat => "Retreat",
        }
    }

    /// Accent color for battlefield markers, minimap rings, and ping palette buttons.
    #[must_use]
    pub const fn accent_color(self) -> Rgba8 {
        match self {
            Self::Normal => CYBERPUNK_HUD.accent_cyan,
            Self::Attack | Self::Nuke => CYBERPUNK_HUD.accent_magenta,
            Self::Defend => Rgba8::from_rgb(0x45, 0xB8, 0xFF),
            Self::Build | Self::Upgrade => CYBERPUNK_HUD.accent_amber,
            Self::Ok | Self::Happy => CYBERPUNK_HUD.accent_acid,
            Self::No | Self::Sad => Rgba8::from_rgb(0xFF, 0x6B, 0x6B),
            Self::Retreat => Rgba8::from_rgb(0xFF, 0xA8, 0x38),
        }
    }

    /// Maps this 11-kind tactical ping 1:1 onto deterministic lockstep [`PingKind`].
    #[must_use]
    pub const fn to_sim_ping_kind(self) -> PingKind {
        match self {
            Self::Normal => PingKind::Alert,
            Self::Attack => PingKind::Attack,
            Self::Defend => PingKind::Defend,
            Self::Build => PingKind::Build,
            Self::Upgrade => PingKind::Upgrade,
            Self::Ok => PingKind::Ok,
            Self::No => PingKind::No,
            Self::Happy => PingKind::Happy,
            Self::Sad => PingKind::Sad,
            Self::Retreat => PingKind::Retreat,
            Self::Nuke => PingKind::Nuke,
        }
    }

    /// Lifts a deterministic lockstep [`PingKind`] 1:1 back into its exact [`TacticalPingKind`].
    #[must_use]
    pub const fn from_sim_ping_kind(kind: PingKind) -> Self {
        match kind {
            PingKind::Alert => Self::Normal,
            PingKind::Attack => Self::Attack,
            PingKind::Defend => Self::Defend,
            PingKind::Build => Self::Build,
            PingKind::Upgrade => Self::Upgrade,
            PingKind::Ok => Self::Ok,
            PingKind::No => Self::No,
            PingKind::Happy => Self::Happy,
            PingKind::Sad => Self::Sad,
            PingKind::Retreat => Self::Retreat,
            PingKind::Nuke => Self::Nuke,
        }
    }

    /// Maps this ping category onto its corresponding minimap alert ring style.
    #[must_use]
    pub const fn alert_style(self) -> MinimapAlertStyle {
        match self {
            Self::Nuke => MinimapAlertStyle::Nuke,
            Self::Defend => MinimapAlertStyle::Base,
            Self::Attack | Self::Retreat => MinimapAlertStyle::Unit,
            Self::Normal
            | Self::Build
            | Self::Upgrade
            | Self::Ok
            | Self::No
            | Self::Happy
            | Self::Sad => MinimapAlertStyle::Message,
        }
    }
}

/// Four distinct minimap expanding alert ring styles (`Base`, `Unit`, `Nuke`, `Message`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum MinimapAlertStyle {
    /// Base structure under attack (crimson pulsing double-ring).
    Base,
    /// Combat unit engagement alert (amber tactical ring).
    Unit,
    /// Nuclear launch / detonation emergency alert (high-contrast magenta shock ring).
    Nuke,
    /// Teammate ping / tactical message ring (neon cyan ring).
    #[default]
    Message,
}

impl MinimapAlertStyle {
    /// Short label for debug / UI legend rendering.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Base => "Base",
            Self::Unit => "Unit",
            Self::Nuke => "Nuke",
            Self::Message => "Message",
        }
    }

    /// Distinctive accent color for minimap ring drawing.
    #[must_use]
    pub const fn accent_color(self) -> Rgba8 {
        match self {
            Self::Base => Rgba8::from_rgb(0xFF, 0x36, 0x52),
            Self::Unit => CYBERPUNK_HUD.accent_amber,
            Self::Nuke => CYBERPUNK_HUD.accent_magenta,
            Self::Message => CYBERPUNK_HUD.accent_cyan,
        }
    }
}

/// Active tactical ping or minimap alert ring tracked by [`MatchRunner`].
#[derive(Clone, Debug, PartialEq)]
pub struct TacticalPing {
    /// World-space coordinate of the ping or alert.
    pub world_pos: [f32; 2],
    /// Originating or alerted team.
    pub team: TeamId,
    /// Remaining lifetime in seconds.
    pub ttl_secs: f32,
    /// Short HUD/minimap caption.
    pub label: String,
    /// Specific tactical ping category (one of 11 ping kinds).
    pub ping_kind: TacticalPingKind,
    /// Minimap expanding ring style (`Base`, `Unit`, `Nuke`, `Message`).
    pub alert_style: MinimapAlertStyle,
}

/// Rich in-game chat message carrying team/all channel scoping and match-clock timestamp.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatMessage {
    /// Sender callsign.
    pub sender: String,
    /// Sender alliance team.
    pub team: TeamId,
    /// `true` for Team-only chat (`[TEAM]`), `false` for All chat (`[ALL]`).
    pub team_only: bool,
    /// Elapsed match seconds when this message was posted.
    pub elapsed_secs: u64,
    /// Message text.
    pub text: String,
    /// Remaining overlay fade visibility lifetime in seconds.
    pub ttl_secs: f32,
}

impl ChatMessage {
    /// Formats [`Self::elapsed_secs`] as `HH:MM:SS` (chat timestamps).
    #[must_use]
    pub fn formatted_timestamp(&self) -> String {
        let hrs = self.elapsed_secs / 3_600;
        let mins = (self.elapsed_secs % 3_600) / 60;
        let secs = self.elapsed_secs % 60;
        format!("{hrs:02}:{mins:02}:{secs:02}")
    }
}

fn format_elapsed_timestamp(elapsed_secs: u64) -> String {
    let hrs = elapsed_secs / 3_600;
    let mins = (elapsed_secs % 3_600) / 60;
    let secs = elapsed_secs % 60;
    if hrs > 0 {
        format!("{hrs:02}:{mins:02}:{secs:02}")
    } else {
        format!("{mins:02}:{secs:02}")
    }
}

pub use rw_net::transport::TeamMatchStats;

/// Immutable statistics captured immediately after the first terminal simulation step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchResultSummary {
    /// First tick displaying this result.
    pub tick: Tick,
    /// Elapsed simulation time, excluding pauses and network stalls.
    pub elapsed_secs: u64,
    /// Winning alliance, absent for a draw or early elimination.
    pub winner: Option<TeamId>,
    /// Eliminated alliances.
    pub defeated: BTreeSet<TeamId>,
    /// Final counters by alliance.
    pub teams: BTreeMap<TeamId, TeamMatchStats>,
    /// Final counters by commander, excluding spectators.
    pub players: BTreeMap<PlayerId, TeamMatchStats>,
}

impl MatchResultSummary {
    /// Formats the result time independently of the live clock.
    #[must_use]
    pub fn clock(&self) -> String {
        format!(
            "{:02}:{:02}",
            self.elapsed_secs / 60,
            self.elapsed_secs % 60
        )
    }
}

/// Terminal match outcome driving the Post-Match Victory / Defeat Stats Screen.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum MatchOutcome {
    /// Local commander's team defeated all enemy forces.
    Victory {
        /// Winning team identifier.
        winner_team: TeamId,
    },
    /// Local commander's team was eliminated or surrendered.
    Defeat {
        /// Winning opposing team identifier, if one remains.
        winner_team: Option<TeamId>,
    },
    /// Match ended in a draw / stalemate (authoritative `SimWorld::is_draw()`).
    Draw,
}

impl MatchOutcome {
    /// Formats the post-match banner `(title, subtitle)` accounting for Observer/Spectator mode
    /// so Observers see neutral `"Match Complete"` / `"Match Complete — Team N Wins"` instead of
    /// Victory/Defeat.
    #[must_use]
    pub fn banner_text(self, is_observer: bool) -> (&'static str, String) {
        if is_observer {
            return match self {
                Self::Victory { winner_team }
                | Self::Defeat {
                    winner_team: Some(winner_team),
                } => (
                    "Match Complete",
                    format!("Match Complete — Team {} Wins", winner_team.0 + 1),
                ),
                Self::Defeat { winner_team: None } => {
                    ("Match Complete", String::from("Match Complete"))
                }
                Self::Draw => ("Draw", String::from("Match ended in a draw")),
            };
        }
        match self {
            Self::Victory { winner_team } => (
                "Victory",
                format!(
                    "Team {} wins — all hostile forces defeated",
                    winner_team.0 + 1
                ),
            ),
            Self::Defeat { winner_team } => (
                "Defeat",
                winner_team.map_or_else(
                    || String::from("Your forces have been defeated"),
                    |wt| format!("Team {} wins the match", wt.0 + 1),
                ),
            ),
            Self::Draw => ("Draw", String::from("Match ended in a draw")),
        }
    }
}

/// Live client & simulation telemetry surfaced in the `F3` Mod & Perf Profiler Overlay.
#[derive(Clone, Debug, Default)]
pub struct PerfMetrics {
    /// Smoothed presentation frame rate.
    pub fps: f32,
    /// Latest simulation tick duration in milliseconds.
    pub sim_tick_ms: f32,
    /// Latest `rw-render` draw call & VRAM stats.
    pub frame_stats: FrameStats,
    /// Process resident RAM (`VmRSS`) in megabytes (`0.0` when unavailable).
    pub ram_mb: f32,
    /// Process resident RAM (`VmRSS`) in megabytes (`None` on platforms without `/proc/self/status`).
    pub ram_mb_opt: Option<f32>,
    /// Per-mod Luau execution profiler table `(mod_id, stats)`.
    pub mod_profiler: Vec<(String, ModProfilerStats)>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CastTimes {
    pub blink: u16,
    pub install: u16,
    pub transform: u16,
    pub bee_explode: u16,
    pub scout_bot: u16,
}

impl CastTimes {
    pub fn progress(remaining: u16, total: u16) -> f32 {
        f32::from(total.saturating_sub(remaining)) / f32::from(total.max(1))
    }
}

/// Outcome of attempting to dispatch a tactical team ping (`UI-023`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PingDispatchResult {
    /// Ping was accepted and broadcast deterministically.
    Dispatched,
    /// Blocked because both Battlefield and Minimap ping displays are disabled in Settings.
    BlockedHiddenBySettings,
    /// Blocked because the local viewer is an observer or watching a replay.
    BlockedObserverOrReplay,
    /// Blocked by the anti-spam rate limiter (`> 4` pings within `5 s`).
    RateLimited,
}

/// Per-seat live status shown in the in-game Players List (`UI-034`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SeatLiveStatus {
    /// Match observer / spectator seat.
    Observing,
    /// Player conceded personally while teammates may still be fighting.
    Conceded,
    /// Disconnected human seat taken over by AI.
    DisconnectedAiTakeover,
    /// Disconnected human seat awaiting reconnect or host action.
    Disconnected,
    /// Seat's team has been eliminated.
    Defeated,
    /// Seat is actively participating.
    Active,
}

impl SeatLiveStatus {
    /// Concise display badge text for Players List rows.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Observing => "Observing",
            Self::Conceded => "Surrendered",
            Self::DisconnectedAiTakeover => "AI Takeover",
            Self::Disconnected => "Disconnected",
            Self::Defeated => "Defeated",
            Self::Active => "Active",
        }
    }
}

/// Self-contained match runner driving a `60 Hz` `SimWorld` and producing interpolated `RenderSnapshot`s.
#[expect(
    clippy::struct_excessive_bools,
    reason = "match runner tracks independent pause, menu background, nuke, and shared-control flags"
)]
#[derive(Debug)]
pub struct MatchRunner {
    /// Active deterministic `60 Hz` simulation kernel.
    pub world: SimWorld,
    /// Current gameplay mode (`Skirmish`, `Sandbox`, `Multiplayer`, `Replay`).
    pub mode: GameModeKind,
    /// Whether this match is the Main Menu animated background skirmish.
    pub is_menu_background: bool,
    /// Desktop PC RTS input & camera controller.
    pub input: RtsInputController,
    /// Sandbox panel state.
    pub sandbox: SandboxPanelState,
    /// Replay playback state.
    pub replay: ReplayPlaybackState,
    /// Live deterministic `.rwr` recorder active for all non-replay matches.
    pub recorder: Option<ReplayRecorder>,
    /// Live sandboxed Luau mod event sink executing `mods/core/scripts/*.luau` via `step_with_hooks`.
    pub mod_sink: Option<ClientModSink>,
    /// Live `AiCommander` (Loops 1–3) instances driving every `PlayerControl::Ai` slot.
    pub ai_commanders: Vec<AiCommander>,
    /// Parallel team IDs matching [`Self::ai_commanders`] 1:1 for per-tick `set_frozen` sync.
    ai_commander_teams: Vec<TeamId>,
    /// Parallel player IDs matching [`Self::ai_commanders`] 1:1 for Host MP lockstep AI turns.
    ai_commander_players: Vec<PlayerId>,
    /// Per-AI queued commands produced by Host `AiCommander`s awaiting lockstep turn emission.
    pending_ai_commands: BTreeMap<PlayerId, Vec<SimCommand>>,
    /// Preserved per-player [`AiDifficulty`] mapping (so mid-match `.rws` saves always serialize
    /// exact per-slot tiers).
    ai_difficulties: BTreeMap<PlayerId, AiDifficulty>,
    /// Optional Loop 5 human off-screen/idle self-preservation assistant.
    pub micro_assist: Option<MicroAssist>,
    /// `true` for 0-human AI-vs-AI Skirmish observer matches (full map vision + read-only camera).
    local_is_observer: bool,
    /// Active desktop UI scale factor (`0.75..=1.5`, decoupled from battlefield camera zoom).
    ui_scale: f32,
    /// Timestamp when multiplayer lockstep began waiting on remote peers for the current tick.
    lockstep_wait_since: Option<(Tick, Instant)>,
    /// Labels of missing remote peers (e.g. `["P2"]`) while lockstep is waiting.
    lockstep_waiting_peer_labels: Vec<String>,
    /// Last simulation tick when Loop 4 in-flight transit ambush checks ran.
    last_path_ambush_check_tick: u64,
    /// Last simulation tick when dead unit entries were pruned from Loop 4 `SmartPathAdvisor`.
    last_path_prune_tick: u64,
    /// Cached map resource node tiles fed to `AiCommander` Loop 1.
    resource_nodes: Vec<TilePos>,
    /// Monotonic command sequence counter for `.rwr` recording.
    replay_seq: u32,
    /// Last known viewport dimensions (for Loop 5 off-screen bounding rect).
    pub last_viewport: [f32; 2],
    /// Queued commands to dispatch on the next `60 Hz` tick.
    pub pending_commands: Vec<SimCommand>,
    /// Set by [`Self::apply_state_resync`] so the next frame resets any stale `SmartPathBridge`
    /// async refinements before draining (`RC3267`).
    path_bridge_needs_reset: bool,
    /// Accepted orders from a save, paired with each order's `respect_fog` admission policy.
    /// Keep the original stamps and policy flags until execution or re-save.
    scheduled_commands: BTreeMap<Tick, Vec<(ReplayCommand, bool)>>,
    /// Canonical Tick(0) starting-force `SandboxSpawnUnit` commands executed & recorded on Tick(0)
    /// (empty in Replay mode so `.rwr` replays supply their own Tick(0) spawns without doubling!).
    pending_starting_force_cmds: Vec<SimCommand>,
    /// Planning failures are terminal for this instance, independent of pause state.
    pub(crate) start_error: Option<String>,
    /// Previous tick snapshot (for `interpolate_snapshots_into`).
    pub prev_snapshot: RenderSnapshot,
    /// Immutable static-map identity hash for `prev_snapshot`'s static map buffers.
    prev_snapshot_map_hash: [u8; 32],
    /// Current tick snapshot (for `interpolate_snapshots_into`).
    pub curr_snapshot: RenderSnapshot,
    /// Immutable static-map identity hash for `curr_snapshot`'s static map buffers.
    curr_snapshot_map_hash: [u8; 32],
    /// Immutable static-map identity hash for `self.world.map()`.
    world_map_hash: [u8; 32],
    /// Immutable `Arc`-shared static map geometry + precomputed terrain fingerprint (`RND-006`).
    shared_map_static: SharedMapStatic,
    /// Client-side temporal exponential fog smoother (`60–144 FPS` smooth shroud transitions).
    pub fog_smoother: FogTemporalSmoother,
    /// Per-viewer remembered felled trees (`(viewer_team, isolated_player) -> (tree_id -> fall_angle_deg)`)
    /// observed while their tiles were `FogState::Visible` (`P4CU-004`).
    remembered_felled_trees: BTreeMap<(TeamId, Option<PlayerId>), BTreeMap<u32, i16>>,
    /// Fixed-timestep accumulator in seconds.
    pub accumulator_secs: f64,
    /// Current interpolation alpha `[0.0, 1.0)`.
    pub sim_alpha: f32,
    /// Continuous animation clock in seconds (phase-reduced from `presentation_time_secs`).
    pub time_secs: f32,
    /// Double-precision presentation time accumulator preventing long-session `f32` drift (`T2-L3`).
    presentation_time_secs: f64,
    /// Pause toggle (Skirmish/Sandbox pause).
    pub paused: bool,
    /// Standalone threat rings shown on the tactical overlay.
    pub threat_zones: Vec<RenderThreatZone>,
    /// Live performance metrics for `F3` overlay.
    pub perf: PerfMetrics,
    /// Whether tactical nukes are enabled for this match.
    pub nukes_enabled: bool,
    /// Whether allied shared unit control is enabled.
    pub shared_control: bool,
    /// Cached map name for HUD display.
    pub map_name: String,
    /// Cached map BLAKE3 digest for `.rwr` recording.
    pub map_hash: [u8; 32],
    /// Live synced per-unit visible waypoint chains exposed for renderer & HUD overlays.
    pub active_waypoints: BTreeMap<UnitId, Vec<WaypointNode>>,
    /// Per-team live match statistics (`units_built`, `units_lost`, `total_credits_earned`).
    pub team_stats: BTreeMap<TeamId, TeamMatchStats>,
    /// First terminal result, retained when Continue dismisses the modal.
    pub result_summary: Option<MatchResultSummary>,
    player_stats: BTreeMap<PlayerId, TeamMatchStats>,
    prev_player_credits: BTreeMap<PlayerId, i32>,
    stat_owners: BTreeMap<UnitId, PlayerId>,
    dead_stat_owners: std::collections::VecDeque<(Tick, UnitId)>,
    cast_times: BTreeMap<UnitId, CastTimes>,
    pause_request: Option<bool>,
    shared_pause_at: Option<Tick>,
    surrender_requested: bool,
    /// Host-confirmed votes and eligible commanders on the local team.
    pub surrender_prompt: Option<(u8, u8)>,
    endgame_requested: bool,
    /// Terminal match outcome (`Some(Victory | Defeat)`) once the match concludes.
    pub match_outcome: Option<MatchOutcome>,
    /// Whether the player dismissed the Victory/Defeat modal to inspect the battlefield.
    pub outcome_dismissed: bool,
    /// Whether the local player explicitly surrendered.
    local_surrendered: bool,
    authority: CommandAuthority,
    /// Active multiplayer disconnect / desync warning banner rendered in the HUD.
    pub mp_disconnect_banner: Option<String>,
    /// Whether the HUD disconnect banner should offer a live 1-click Reconnect button.
    pub can_reconnect_mp: bool,
    /// Whether a mid-match reconnect handshake/resync is currently in flight.
    pub reconnecting_mp: bool,
    /// Whether the Host disconnect banner should offer a "DROP OFFLINE PEER & RESUME" button.
    pub can_drop_offline_mp: bool,
    /// Highest simulation tick for which this peer already emitted a local lockstep turn.
    last_sent_lockstep_tick: Option<Tick>,
    /// Tracks whether this multiplayer match previously had a live P2P connection.
    was_p2p_connected: bool,
    /// Latest Loop 5 `MicroAssist` enabled preference (synced across background evaluations).
    micro_assist_enabled: bool,
    /// Non-blocking background Loop 5 `MicroAssist` sweep channel.
    micro_bg_rx: Option<MicroBgReceiver>,
    /// Bounded snapshots captured while `micro_bg_rx` is in flight (oldest evicted on overflow so
    /// Loop 5 always inspects the freshest tactical state!).
    pending_micro_snaps: VecDeque<rw_sim::WorldRenderSnapshot>,
    /// Smoothed live combat intensity `[0.0, 1.0]` driving the adaptive cyberpunk music synth.
    combat_intensity: f32,
    /// Explicit local player callsign override (e.g. `NetBridge::callsign` in Multiplayer).
    pub local_callsign: Option<String>,
    /// Outgoing typed in-game chats `(team, team_only, text)` queued for `NetBridge::send_in_game_chat`.
    pub pending_outgoing_typed_chats: Vec<(TeamId, bool, String)>,
    /// Rich in-game chat message log with team/all channel flags and match-clock timestamps.
    pub chat_messages: Vec<ChatMessage>,
    /// Time-series samples (`<= 720`) powering the 4 post-game telemetry charts.
    pub timeline_samples: Vec<MatchTimelineSample>,
    /// Per-player time-series samples (`<= 720`, synced 1:1 with [`Self::timeline_samples`])
    /// powering distinct per-player curves in allied 2v2+ Post-Game Charts.
    pub player_timeline_samples: Vec<PlayerTimelineSample>,
    /// Initial match configuration captured prior to Sandbox 10-team padding (for accurate Rematch).
    initial_match_config: MatchConfig,
    /// Active metric displayed on the live in-game Leaderboard widget.
    pub leaderboard_metric: LeaderboardMetric,
    /// Whether the live Leaderboard groups allied players by [`TeamId`].
    pub leaderboard_group_by_team: bool,
    /// Ring buffer (`<= 64`) of timestamped War Log tactical alerts and completions.
    pub war_log: VecDeque<WarLogEntry>,
    /// Sector-keyed `(sector_x, sector_y, is_base) -> last_tick` cooldown map for damage War Log alerts.
    war_log_damage_cooldowns: BTreeMap<(i32, i32, bool), u64>,
    /// Recent alert/ping world positions cycled by `Ctrl+Space` ([`Self::jump_to_next_notification`]).
    pub notification_jump_history: Vec<[f32; 2]>,
    /// Current cycling cursor into [`Self::notification_jump_history`] (`0` = newest alert).
    notification_jump_cursor: usize,
    /// Active rich tactical pings and minimap alert rings (`Base`, `Unit`, `Nuke`, `Message`).
    pub tactical_pings: Vec<TacticalPing>,
    /// Active ping type selected in the 11-ping tactical palette.
    pub selected_ping_kind: TacticalPingKind,
    /// Recent local tactical ping simulation ticks for anti-spam rate limiting (`<= 4` per `5 s`).
    recent_ping_ticks: VecDeque<u64>,
    /// Tracks whether the one-time muted-chat notice has already been shown this session
    /// (reset whenever `input.show_player_chat` is re-enabled).
    muted_chat_warning_shown: bool,
    /// Tracks whether the one-time notice about hidden incoming pings has been shown (`UI-023`).
    hidden_incoming_ping_warned: bool,
    /// Disconnected multiplayer human seats (for Players List status accuracy, `UI-034`).
    pub disconnected_players: BTreeSet<PlayerId>,
    /// Disconnected multiplayer human seats currently driven by host AI takeover (`UI-034`).
    pub ai_takeover_players: BTreeSet<PlayerId>,
    /// Smoothly decaying trailing HP fractions per recently damaged unit (`show_hp_changes`).
    pub trailing_hp: BTreeMap<UnitId, f32>,
    /// Last observed HP fraction per live unit used to detect damage drops cleanly.
    prev_hp_frac: BTreeMap<UnitId, f32>,
    /// Always render unit HP bars even at 100% HP (`ClientSettings::always_show_hp`).
    pub always_show_hp_bars: bool,
    /// Render decaying trailing HP damage bars (`ClientSettings::show_hp_changes`).
    pub show_hp_changes: bool,
    /// Render unit waypoint chains on the battlefield (`ClientSettings::show_unit_waypoints`).
    pub show_unit_waypoints: bool,
    /// Pending desktop screenshot capture request (`Some(false)` normal, `Some(true)` 2x hi-res).
    pending_screenshot: Option<bool>,
    /// Set to `true` when the Multiplayer Host broadcasts `NetMessage::ReturnToBattleroom`.
    pub return_to_battleroom_requested: bool,
    /// Viewer-local presentation memory: transport occupancy (`D20`) and seen shells (`V13`).
    pub viewer_presentation: rw_render::ViewerPresentation,
    /// Monotonic generation ID for fog smoother context snapping (`P2CU-067`).
    match_gen: u64,
    /// Last applied scenario camera target sequence (`P2SC-003`).
    last_scenario_camera_seq: u64,
    /// Number of scenario triggered messages already surfaced to War Log / HUD (`P2SC-003`).
    last_scenario_message_count: usize,
}

type MicroBgPayload = (MicroAssist, Vec<SimCommand>, Vec<TacticalToast>);
type MicroBgReceiver = mpsc::Receiver<MicroBgPayload>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Presentation {
    Seek,
    EventsOnly,
    Snapshot,
}

/// Fog-gated audio event emitted by a single simulation tick.
#[derive(Copy, Clone, Debug)]
enum StepAudioEvent {
    Cue(SfxCue, Option<[f32; 2]>),
    WeaponFire { weapon: WeaponId, pos: [f32; 2] },
}

impl MatchRunner {
    /// Launches a real playable Skirmish, Sandbox, or Multiplayer match on `map_entry`.
    #[must_use]
    pub fn start_match(
        map_entry: &MapCatalogEntry,
        registry: Arc<BakedRegistry>,
        config: MatchConfig,
        mode: GameModeKind,
        quality: RenderQuality,
        nukes_enabled: bool,
        shared_control: bool,
    ) -> Self {
        Self::start_match_with_mode(
            map_entry,
            registry,
            config,
            mode,
            quality,
            nukes_enabled,
            shared_control,
            None,
        )
    }

    /// Launches a real playable Skirmish, Sandbox, or Multiplayer match on `map_entry`,
    /// applying optional [`rw_modding::GameModeProto`] survival wave roster overrides (`DA-005`)
    /// before capturing the initial Tick(0) replay checkpoint.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    #[must_use]
    pub fn start_match_with_mode(
        map_entry: &MapCatalogEntry,
        registry: Arc<BakedRegistry>,
        mut config: MatchConfig,
        mode: GameModeKind,
        quality: RenderQuality,
        nukes_enabled: bool,
        shared_control: bool,
        game_mode_proto: Option<&rw_modding::GameModeProto>,
    ) -> Self {
        let nukes_enabled = crate::state::effective_nukes(nukes_enabled, config.mode_rules);
        config.nukes_enabled = nukes_enabled;
        config.shared_control = shared_control;
        config.unit_cap_per_team = config.effective_unit_cap();
        if mode == GameModeKind::Sandbox {
            config
                .mode_rules
                .get_or_insert_with(Default::default)
                .is_sandbox = true;
        }
        let initial_match_config = config.clone();
        let starting_force_players = config.players.clone();
        if mode == GameModeKind::Sandbox {
            // Only participants receive an opening preset. Editor-only teams are
            // appended afterwards and have no opening assignment in the save.
            for slot in &starting_force_players {
                if slot.control != PlayerControl::Observer {
                    config
                        .player_starting_units
                        .entry(slot.id.0)
                        .or_insert(config.starting_units);
                }
            }
            // Ensure all 10 Sandbox teams (T0..T9) are declared in `config.players` so
            // `rw_net::replay::build_sim_world` initializes the exact same 10-team economy & fog
            // grids during cross-crate `.rwr` verification!
            let mut next_pid = config
                .players
                .iter()
                .map(|p| p.id.0.saturating_add(1))
                .max()
                .unwrap_or(0);
            for t in 0_u8..10 {
                if !config.players.iter().any(|p| p.team == TeamId(t)) {
                    config.players.push(rw_types::PlayerSlot {
                        id: PlayerId(next_pid),
                        team: TeamId(t),
                        name: format!("Sandbox T{t}"),
                        control: PlayerControl::Human,
                        color_index: t,
                    });
                    next_pid = next_pid.saturating_add(1);
                }
            }
        }
        let team_count = config
            .players
            .iter()
            .map(|p| p.team.0.saturating_add(1))
            .max()
            .unwrap_or(2)
            .max(2);

        let has_human_slot = starting_force_players
            .iter()
            .any(|slot| slot.control == PlayerControl::Human);
        let local_is_observer = mode == GameModeKind::Skirmish && !has_human_slot;

        let local_slot_pos = config
            .players
            .iter()
            .position(|slot| slot.control == PlayerControl::Human)
            .unwrap_or(0);
        let local_player = config
            .players
            .get(local_slot_pos)
            .map_or(PlayerId(0), |slot| slot.id);
        let local_team = config
            .players
            .get(local_slot_pos)
            .map_or(TeamId(0), |slot| slot.team);
        let local_spawn_idx = starting_force_players
            .iter()
            .filter(|slot| slot.control != PlayerControl::Observer)
            .position(|slot| slot.id == local_player)
            .unwrap_or(0);
        let fog_of_war = config.effective_fog_mode() != FogMode::None;
        let seed = config.seed;
        let reg_hash = registry.content_hash;
        let mod_hashes: Vec<(String, [u8; 32])> = registry
            .mods
            .iter()
            .map(|m| (m.mod_id.clone(), m.content_hash))
            .collect();

        let mut world = SimWorld::with_world(
            map_entry.map.clone(),
            registry,
            seed,
            team_count,
            config.clone(),
        );
        if let Some(gm) = game_mode_proto {
            world
                .configure_survival_rosters(gm.survival_normal_roster(), gm.survival_boss_roster());
        }

        let resource_nodes = collect_resource_nodes(&map_entry.map);

        // Record the clean unseeded Tick(0) checkpoint (matching `rw-net` / `rw-headless`
        // `build_sim_world`) and queue starting forces as canonical Tick(0) `SandboxSpawnUnit`
        // commands so `.rwr` replays are 100% cross-crate compatible! In Replay mode, NEVER
        // seed starting forces (the `.rwr` archive supplies its own Tick(0) spawns).
        let mut start_error: Option<String> = None;
        let (recorder, pending_starting_force_cmds) = if mode == GameModeKind::Replay {
            (None, Vec::new())
        } else {
            let mut rec = ReplayRecorder::new(
                world.config().clone(),
                map_entry.content_hash,
                reg_hash,
                mod_hashes,
                60,
            );
            rec.record_checkpoint(world.checksums());
            let combatant_slots: Vec<rw_types::PlayerSlot> = starting_force_players
                .iter()
                .filter(|slot| slot.control != PlayerControl::Observer)
                .cloned()
                .collect();
            let mut starting_cmds = if combatant_slots.is_empty() {
                start_error = Some("Open at least one player or computer seat.".to_owned());
                Vec::new()
            } else {
                world
                    .plan_match_starting_unit_commands_for_players(&combatant_slots, None)
                    .unwrap_or_else(|err| {
                        start_error = Some(err.to_string());
                        Vec::new()
                    })
            };
            if mode == GameModeKind::Sandbox {
                // Queue canonical Tick(0) SandboxRevealFog so `SimWorld::fog().is_reveal_all`
                // matches `sandbox.fog_disabled == true` immediately on Tick(0) and records in `.rwr`.
                starting_cmds.push(SimCommand::SandboxRevealFog {
                    team: local_team,
                    enabled: true,
                });
            }
            (Some(rec), starting_cmds)
        };

        let start_center = map_entry
            .map
            .spawns
            .get(local_spawn_idx)
            .or_else(|| map_entry.map.spawns.first())
            .map_or_else(
                || {
                    [
                        map_entry.map.world_width().to_f32() * 0.5,
                        map_entry.map.world_height().to_f32() * 0.5,
                    ]
                },
                |sp| {
                    let c = map_entry.map.tile_to_world_center(*sp);
                    [c.x.to_f32(), c.y.to_f32()]
                },
            );

        let mut input = RtsInputController::new(local_player, local_team, start_center);
        input.shared_control = shared_control;
        input.set_observer_override(local_is_observer);
        let sandbox = SandboxPanelState {
            active_team: local_team,
            fog_disabled: mode == GameModeKind::Sandbox || !fog_of_war,
            ..SandboxPanelState::default()
        };

        let mut player_stats = BTreeMap::new();
        let mut prev_player_credits = BTreeMap::new();
        let mut team_stats = BTreeMap::new();
        let players_snapshot = world.config().players.clone();
        for slot in &players_snapshot {
            if slot.control == PlayerControl::Observer {
                continue;
            }
            let credits = world.player_credits(slot.id);
            player_stats.insert(
                slot.id,
                TeamMatchStats {
                    team: slot.team,
                    name: slot.name.clone(),
                    total_credits_earned: i64::from(credits.max(0)),
                    ..TeamMatchStats::default()
                },
            );
            prev_player_credits.insert(slot.id, credits);
            let team_entry = team_stats
                .entry(slot.team)
                .or_insert_with(|| TeamMatchStats {
                    team: slot.team,
                    name: format_team_stats_name(&players_snapshot, slot.team),
                    total_credits_earned: 0,
                    ..TeamMatchStats::default()
                });
            team_entry.total_credits_earned = team_entry
                .total_credits_earned
                .saturating_add(i64::from(credits.max(0)));
        }

        let match_gen = next_match_gen_seq();
        let overlays = ClientOverlayData {
            viewer_player: Some(local_player),
            reveal_all_fog: local_is_observer
                || (mode == GameModeKind::Sandbox && sandbox.fog_disabled),
            ..ClientOverlayData::default()
        };
        let mut viewer_presentation = rw_render::ViewerPresentation::default();
        let mut initial_snap = build_render_snapshot_with_presentation(
            &world,
            local_team,
            input.camera,
            quality,
            0.0,
            &overlays,
            Some(&mut viewer_presentation),
        );
        let mut fog_smoother = FogTemporalSmoother::new();
        fog_smoother.update_for_context(initial_snap.fog.as_ref(), 0.0, (local_team.0, match_gen));
        fog_smoother.copy_into(
            initial_snap.fog.as_ref().map_or(0, |f| f.cells.len()),
            &mut initial_snap.fog_smooth,
        );
        let initial_scen_cam_seq = world.scenario_camera_target().map_or(0, |(_, seq)| seq);
        let initial_scen_msg_count = world.scenario_triggered_messages().len();

        let world_map_hash = static_map_content_hash(world.map());
        let shared_map_static = initial_snap.extract_shared_map();
        let ram_mb_opt = read_process_rss_mb_opt();
        let mut runner = Self {
            world,
            mode,
            is_menu_background: false,
            input,
            sandbox,
            replay: ReplayPlaybackState::default(),
            recorder,
            mod_sink: None,
            ai_commanders: Vec::new(),
            ai_commander_teams: Vec::new(),
            ai_commander_players: Vec::new(),
            pending_ai_commands: BTreeMap::new(),
            ai_difficulties: BTreeMap::new(),
            micro_assist: None,
            local_is_observer,
            ui_scale: 1.0,
            lockstep_wait_since: None,
            lockstep_waiting_peer_labels: Vec::new(),
            last_path_ambush_check_tick: 0,
            last_path_prune_tick: 0,
            resource_nodes,
            replay_seq: 1,
            last_viewport: [1280.0, 720.0],
            pending_commands: Vec::new(),
            path_bridge_needs_reset: false,
            scheduled_commands: BTreeMap::new(),
            pending_starting_force_cmds,
            start_error: None,
            prev_snapshot: initial_snap.clone(),
            prev_snapshot_map_hash: world_map_hash,
            curr_snapshot: initial_snap,
            curr_snapshot_map_hash: world_map_hash,
            world_map_hash,
            shared_map_static,
            fog_smoother,
            remembered_felled_trees: BTreeMap::new(),
            accumulator_secs: 0.0,
            sim_alpha: 0.0,
            time_secs: 0.0,
            presentation_time_secs: 0.0,
            paused: false,
            threat_zones: Vec::new(),
            perf: PerfMetrics {
                fps: 144.0,
                ram_mb: ram_mb_opt.unwrap_or(0.0),
                ram_mb_opt,
                ..PerfMetrics::default()
            },
            nukes_enabled,
            shared_control,
            map_name: map_entry.name.clone(),
            map_hash: map_entry.content_hash,
            active_waypoints: BTreeMap::new(),
            team_stats,
            player_stats,
            prev_player_credits,
            stat_owners: BTreeMap::new(),
            dead_stat_owners: std::collections::VecDeque::new(),
            cast_times: BTreeMap::new(),
            result_summary: None,
            pause_request: None,
            shared_pause_at: None,
            surrender_requested: false,
            surrender_prompt: None,
            endgame_requested: false,
            match_outcome: None,
            outcome_dismissed: false,
            local_surrendered: false,
            authority: CommandAuthority::default(),
            mp_disconnect_banner: None,
            can_reconnect_mp: false,
            reconnecting_mp: false,
            can_drop_offline_mp: false,
            last_sent_lockstep_tick: None,
            was_p2p_connected: false,
            micro_assist_enabled: false,
            micro_bg_rx: None,
            pending_micro_snaps: VecDeque::new(),
            combat_intensity: 0.0,
            local_callsign: None,
            pending_outgoing_typed_chats: Vec::new(),
            chat_messages: Vec::new(),
            timeline_samples: Vec::new(),
            player_timeline_samples: Vec::new(),
            initial_match_config,
            leaderboard_metric: LeaderboardMetric::None,
            leaderboard_group_by_team: false,
            war_log: VecDeque::new(),
            war_log_damage_cooldowns: BTreeMap::new(),
            notification_jump_history: Vec::new(),
            notification_jump_cursor: 0,
            tactical_pings: Vec::new(),
            selected_ping_kind: TacticalPingKind::Normal,
            recent_ping_ticks: VecDeque::new(),
            muted_chat_warning_shown: false,
            hidden_incoming_ping_warned: false,
            disconnected_players: BTreeSet::new(),
            ai_takeover_players: BTreeSet::new(),
            trailing_hp: BTreeMap::new(),
            prev_hp_frac: BTreeMap::new(),
            always_show_hp_bars: true,
            show_hp_changes: true,
            show_unit_waypoints: true,
            pending_screenshot: None,
            return_to_battleroom_requested: false,
            viewer_presentation,
            match_gen,
            last_scenario_camera_seq: initial_scen_cam_seq,
            last_scenario_message_count: initial_scen_msg_count,
        };
        if let Some(err) = start_error {
            runner.report_start_error(err);
        }
        runner.record_timeline_sample_now();
        runner
    }

    fn restore_setup_seats(cfg: &mut MatchConfig, mode: GameModeKind) {
        if mode == GameModeKind::Sandbox {
            // Earlier desktop saves recorded the real setup's per-player income
            // choices but could omit default opening presets.
            let seats = &cfg.player_starting_units;
            let incomes = &cfg.player_income_multiplier_pct;
            if !seats.is_empty() || !incomes.is_empty() {
                cfg.players.retain(|slot| {
                    slot.control == PlayerControl::Observer
                        || seats.contains_key(&slot.id.0)
                        || incomes.contains_key(&slot.id.0)
                });
            }
        }
    }

    fn report_start_error(&mut self, err: String) {
        tracing::error!("Cannot start match: {err}");
        self.start_error = Some(err.clone());
        self.paused = true;
        self.pending_starting_force_cmds.clear();
        self.input.toast = Some(TacticalToast {
            text: err,
            is_smart_flank: false,
            ttl_secs: 12.0,
        });
    }

    /// Resolves the local commander's display callsign from explicit override (MP `NetBridge::callsign`),
    /// active [`MatchConfig`] player slot name, or a slot-based fallback.
    #[must_use]
    pub fn local_player_callsign(&self) -> String {
        if let Some(name) = &self.local_callsign
            && !name.trim().is_empty()
        {
            return name.clone();
        }
        if let Some(slot) = self
            .world
            .config()
            .players
            .iter()
            .find(|p| p.id == self.input.local_player)
            && !slot.name.trim().is_empty()
        {
            return slot.name.clone();
        }
        format!("Commander P{}", self.input.local_player.0 + 1)
    }

    fn sync_tick0_recorder_header(&mut self) {
        if self.world.tick() == Tick::ZERO && self.recorder.is_some() {
            let reg = self.world.registry();
            let mod_hashes: Vec<(String, [u8; 32])> = reg
                .mods
                .iter()
                .map(|m| (m.mod_id.clone(), m.content_hash))
                .collect();
            let mut rec = ReplayRecorder::new(
                self.world.config().clone(),
                self.map_hash,
                reg.content_hash,
                mod_hashes,
                60,
            );
            rec.record_checkpoint(self.world.checksums());
            self.recorder = Some(rec);
        }
    }

    /// Attaches a deterministic [`ClientModSink`] (`LuauRuntime`) so `mods/core/scripts/*.luau`
    /// executes on every `60 Hz` tick via [`SimWorld::step_with_hooks`].
    pub fn attach_mod_sink(&mut self, sink: Option<ClientModSink>) {
        if let Some(ref s) = sink {
            let cap = s.tech_level_cap();
            if self.world.max_tech_level() != cap {
                self.world.set_max_tech_level(cap);
                // Keep the Tick(0) recorder header & initial checkpoint synchronized with
                // `world.config().mode_rules.tech_level_cap` so `.rwr`/`.rws` verification matches!
                self.sync_tick0_recorder_header();
            }
        }
        self.mod_sink = sink;
        self.refresh_mod_profiler();
    }

    /// Resolve occupied map starts without changing the authenticated command owner or
    /// resolving custom definitions on vacant interior map positions.
    pub(crate) fn apply_lobby_starts(&mut self, net: &NetBridge) {
        let assigned = net.assigned_starts_map();
        let mut used: std::collections::BTreeSet<u8> = assigned.values().copied().collect();
        let mut seated: Vec<(u8, rw_types::PlayerSlot)> = Vec::new();
        for player in self
            .world
            .config()
            .players
            .iter()
            .filter(|p| p.control != PlayerControl::Observer)
        {
            let start = if let Some(&slot) = assigned.get(&player.id) {
                slot
            } else {
                let mut free_slot = 0_u8;
                while used.contains(&free_slot) {
                    free_slot = free_slot.saturating_add(1);
                }
                used.insert(free_slot);
                free_slot
            };
            seated.push((start, player.clone()));
        }
        seated.sort_by_key(|(start, _)| *start);
        match self
            .world
            .plan_match_starting_unit_commands_for_seated_players(&seated)
        {
            Ok(commands) => {
                self.pending_starting_force_cmds = commands;
            }
            Err(err) => {
                self.report_start_error(err.to_string());
            }
        }
    }

    /// Retains the active [`LoadedModPack`] for Replay mode so backward timeline scrubbing
    /// deterministically re-attaches Luau mod hooks.
    pub fn attach_replay_mod_pack(&mut self, pack: Option<Arc<LoadedModPack>>) {
        self.replay.source_mod_pack = pack;
    }

    /// Instantiates real [`AiCommander`] brains (Loops 1–3, defaulting to [`AiDifficulty::Medium`])
    /// for every `PlayerControl::Ai` slot and Loop 5 [`MicroAssist`] for local Skirmish.
    pub fn attach_ai(&mut self) {
        self.attach_ai_with_difficulties(&BTreeMap::new());
    }

    /// Clears all local `AiCommander` instances (used when transitioning into an MP Guest role
    /// where the Host is authoritative for AI turns).
    pub fn clear_local_ai_commanders(&mut self) {
        self.ai_commanders.clear();
        self.ai_commander_teams.clear();
        self.ai_commander_players.clear();
        self.pending_ai_commands.clear();
    }

    /// Instantiates real [`AiCommander`] brains (Loops 1–3) with explicit per-player zero-cheat
    /// [`AiDifficulty`] tiers and Loop 5 [`MicroAssist`] for Skirmish, Sandbox & Host Multiplayer
    /// (Host-side MP AI commands route through Host-relayed `LockstepTurn`s; disabled on MP Guests,
    /// Replay, and Main Menu background).
    ///
    /// Uses [`SimWorld::active_ai_actors`] so BOTH lobby AI slots AND authored scenario non-human
    /// owners (preserving sparse IDs, resolved alliances, `disabledAI`, `lockAiDifficulty`, and
    /// excluding dedicated Survival wave controllers) receive live commanders.
    pub fn attach_ai_with_difficulties(&mut self, difficulties: &BTreeMap<PlayerId, AiDifficulty>) {
        self.ai_commanders.clear();
        self.ai_commander_teams.clear();
        self.ai_commander_players.clear();
        self.pending_ai_commands.clear();
        self.ai_difficulties.clear();
        self.micro_bg_rx = None;
        self.pending_micro_snaps.clear();
        let nukes_enabled = self.world.config().nukes_enabled && self.world.nukes_allowed();
        // RC3062: Derive starter-unit permission strictly from the world's authoritative rule so
        // sandbox copies of skirmish matches obey the world rule regardless of saved AI blobs.
        let allow_starter_units = self.world.can_produce_starter_units();
        let run_local_ai = !self.is_menu_background
            && match self.mode {
                GameModeKind::Skirmish | GameModeKind::Sandbox => true,
                // In Multiplayer, ONLY the Host (`PlayerId(0)`) ticks `AiCommander` and emits
                // deterministic `LockstepTurn`s for every active AI actor!
                GameModeKind::Multiplayer => self.input.local_player == PlayerId(0),
                GameModeKind::Replay => false,
            };
        if run_local_ai {
            let active_actors = self.world.active_ai_actors();
            let mut requested: Vec<(PlayerId, rw_sim::ScenarioAiDifficulty)> =
                Vec::with_capacity(active_actors.len() + difficulties.len());
            for actor in &active_actors {
                let req = difficulties
                    .get(&actor.player)
                    .copied()
                    .unwrap_or(AiDifficulty::Medium);
                requested.push((actor.player, ai_difficulty_to_scenario(req)));
            }
            for (&pid, &diff) in difficulties {
                if !active_actors.iter().any(|a| a.player == pid) {
                    requested.push((pid, ai_difficulty_to_scenario(diff)));
                }
            }

            // Resolve authoritative locked tiers and apply economy multipliers BEFORE
            // creating commanders. At Tick(0), also keep the replay header synchronized when
            // `player_income_multiplier_pct` changes.
            let resolved_map: BTreeMap<PlayerId, AiDifficulty> = if self.world.tick() == Tick::ZERO
            {
                let prev_mults = self.world.config().player_income_multiplier_pct.clone();
                let resolved = self
                    .world
                    .resolve_and_apply_locked_ai_difficulties(&requested);
                if self.world.config().player_income_multiplier_pct != prev_mults {
                    self.sync_tick0_recorder_header();
                }
                resolved
                    .into_iter()
                    .map(|(pid, d)| (pid, scenario_to_ai_difficulty(d)))
                    .collect()
            } else {
                active_actors
                    .iter()
                    .map(|actor| {
                        let eff = actor.locked_ai_difficulty.map_or_else(
                            || {
                                difficulties
                                    .get(&actor.player)
                                    .copied()
                                    .unwrap_or(AiDifficulty::Medium)
                            },
                            scenario_to_ai_difficulty,
                        );
                        (actor.player, eff)
                    })
                    .collect()
            };

            for actor in active_actors {
                let diff = resolved_map
                    .get(&actor.player)
                    .copied()
                    .unwrap_or(AiDifficulty::Medium);
                self.ai_difficulties.insert(actor.player, diff);
                let mut commander = AiCommander::new(actor.team, actor.player)
                    .with_difficulty(diff)
                    .with_nukes_enabled(nukes_enabled)
                    .with_allow_starter_units(allow_starter_units);
                commander.set_frozen(
                    self.world.is_ai_frozen(actor.team) || self.authority.conceded(actor.player),
                );
                self.ai_commanders.push(commander);
                self.ai_commander_teams.push(actor.team);
                self.ai_commander_players.push(actor.player);
            }
        }
        self.micro_assist = if !self.is_menu_background
            && self.mode != GameModeKind::Replay
            && !self.is_local_observer()
        {
            Some(
                MicroAssist::new(self.input.local_team, self.micro_assist_enabled)
                    .with_owner(self.input.local_player),
            )
        } else {
            None
        };
    }

    /// Attaches a Host-driven [`AiCommander`] mid-match to take over an offline human player's
    /// slot (or restore a saved authored scenario actor) without discarding existing units or bases.
    pub fn attach_ai_takeover_for_player(
        &mut self,
        player: PlayerId,
        difficulty: AiDifficulty,
    ) -> bool {
        if self.ai_commander_players.contains(&player)
            || self.world.scenario_ai_disabled_for(player)
        {
            return false;
        }
        let team = self
            .world
            .config()
            .players
            .iter()
            .find(|slot| slot.id == player)
            .map(|slot| slot.team)
            .or_else(|| {
                self.world
                    .resolved_ai_actors()
                    .into_iter()
                    .find(|a| a.player == player)
                    .map(|a| a.team)
            })
            .unwrap_or(TeamId(player.0));
        let effective_difficulty = self
            .world
            .scenario_locked_ai_difficulty(player)
            .map_or(difficulty, |raw| {
                scenario_to_ai_difficulty(rw_sim::ScenarioAiDifficulty::from_lock_level(raw))
            });
        let nukes_enabled = self.world.config().nukes_enabled && self.world.nukes_allowed();
        // RC3062: Derive starter-unit permission strictly from the world's authoritative rule so
        // sandbox copies of skirmish matches obey the world rule regardless of saved AI blobs.
        let allow_starter_units = self.world.can_produce_starter_units();
        let mut commander = AiCommander::new(team, player)
            .with_difficulty(effective_difficulty)
            .with_nukes_enabled(nukes_enabled)
            .with_allow_starter_units(allow_starter_units);
        commander.set_frozen(self.world.is_ai_frozen(team) || self.authority.conceded(player));
        self.ai_difficulties.insert(player, effective_difficulty);
        self.ai_commanders.push(commander);
        self.ai_commander_teams.push(team);
        self.ai_commander_players.push(player);
        if self
            .world
            .config()
            .players
            .iter()
            .any(|slot| slot.id == player && slot.control == PlayerControl::Human)
        {
            self.ai_takeover_players.insert(player);
            self.disconnected_players.remove(&player);
        }
        true
    }

    /// Validates the complete set of serialized [`rw_ai::AiCommanderState`] blobs against the
    /// reconstructed simulation world BEFORE any AI commander state is installed or auto-attached.
    ///
    /// Rejects duplicate `PlayerId`s, unassigned or non-AI/observer/disabled players, malformed
    /// JSON payloads, and `(team, player)` identity mismatches while preserving both lobby AI
    /// slots, human AI-takeover seats, and authored scenario AI actors.
    ///
    /// # Errors
    /// Returns a human-readable error string if any entry in `states` is invalid.
    pub fn validate_saved_ai_commander_states(
        &self,
        states: &[(PlayerId, Vec<u8>)],
    ) -> Result<Vec<(PlayerId, TeamId, rw_ai::AiCommanderState)>, String> {
        let mut seen = BTreeSet::new();
        let active_actors = self.world.active_ai_actors();
        let mut decoded = Vec::with_capacity(states.len());
        for (pid, blob) in states {
            if !seen.insert(*pid) {
                return Err(format!(
                    "Duplicate saved AI state entry for player {}",
                    pid.0
                ));
            }
            if self.world.scenario_ai_disabled_for(*pid) {
                return Err(format!(
                    "Saved AI state references scenario-disabled player {}",
                    pid.0
                ));
            }
            let expected_team = active_actors
                .iter()
                .find(|a| a.player == *pid)
                .map(|a| a.team)
                .or_else(|| {
                    self.world
                        .config()
                        .players
                        .iter()
                        .find(|s| s.id == *pid && s.control == PlayerControl::Human)
                        .map(|s| s.team)
                })
                .ok_or_else(|| {
                    format!(
                        "Saved AI state references unassigned or non-AI player {}",
                        pid.0
                    )
                })?;
            let state: rw_ai::AiCommanderState = serde_json::from_slice(blob).map_err(|err| {
                format!(
                    "Failed to restore saved AI state for player {}: {err}",
                    pid.0
                )
            })?;
            if state.team != expected_team || state.player != *pid {
                return Err(format!(
                    "Failed to restore saved AI state for player {}: AI commander state identity mismatch: expected (team={}, player={}), got (team={}, player={})",
                    pid.0, expected_team.0, pid.0, state.team.0, state.player.0
                ));
            }
            decoded.push((*pid, expected_team, state));
        }
        Ok(decoded)
    }

    /// Restores serialized [`rw_ai::AiCommanderState`] blobs onto attached AI commanders so
    /// loaded `.rws` saves and mid-match resyncs continue seamlessly from saved decision timers,
    /// intel, and build state. Also auto-attaches AI-takeover human slots and authored scenario
    /// AI actors present in `states` when not running as a Multiplayer guest.
    ///
    /// # Errors
    /// Returns an error if any saved AI state blob is duplicated, references an unassigned player,
    /// or fails strict decoding (`AIP021`/`SA045`), aborting before any AI state is installed.
    pub fn restore_saved_ai_commander_states(
        &mut self,
        states: &[(PlayerId, Vec<u8>)],
    ) -> Result<(), String> {
        if states.is_empty() {
            return Ok(());
        }
        let decoded = self.validate_saved_ai_commander_states(states)?;
        // Auto-attach any AI-takeover slots or authored scenario AI actors on Host (`PlayerId(0)`)
        // or non-MP modes even when the match started with 0 configured AI lobby seats.
        let allow_auto_attach =
            self.mode != GameModeKind::Multiplayer || self.input.local_player == PlayerId(0);
        let mut auto_attached_without_override = Vec::new();
        if allow_auto_attach {
            for (pid, _, state) in &decoded {
                if !self.ai_commander_players.contains(pid) {
                    let explicit_diff = self.ai_difficulties.get(pid).copied();
                    let diff = explicit_diff.unwrap_or(state.difficulty);
                    if self.attach_ai_takeover_for_player(*pid, diff) && explicit_diff.is_none() {
                        auto_attached_without_override.push(*pid);
                    }
                }
            }
        }
        let mut decoded_by_player: BTreeMap<PlayerId, rw_ai::AiCommanderState> = decoded
            .into_iter()
            .map(|(pid, _, state)| (pid, state))
            .collect();
        for (commander, &player_id) in self
            .ai_commanders
            .iter_mut()
            .zip(self.ai_commander_players.iter())
        {
            if let Some(state) = decoded_by_player.remove(&player_id) {
                commander.try_restore_state(state).map_err(|err| {
                    format!(
                        "Failed to restore saved AI state for player {}: {err}",
                        player_id.0
                    )
                })?;
                // Always preserve map-authored `lockAiDifficulty` on resume.
                if let Some(raw_lock) = self.world.scenario_locked_ai_difficulty(player_id) {
                    let locked_diff = scenario_to_ai_difficulty(
                        rw_sim::ScenarioAiDifficulty::from_lock_level(raw_lock),
                    );
                    commander.set_difficulty(locked_diff);
                    self.ai_difficulties.insert(player_id, locked_diff);
                } else if auto_attached_without_override.contains(&player_id) {
                    // AIP019/SA043: Preserve the deserialized takeover difficulty when no explicit
                    // difficulty override existed for that human takeover slot.
                    self.ai_difficulties
                        .insert(player_id, commander.difficulty());
                } else if let Some(&diff) = self.ai_difficulties.get(&player_id) {
                    commander.set_difficulty(diff);
                }
                commander.set_nukes_enabled(self.nukes_enabled);
                commander.set_allow_starter_units(self.world.can_produce_starter_units());
            }
        }
        self.sync_ai_frozen_flags();
        Ok(())
    }

    /// Returns the active UI scale factor (`0.75..=1.5`, decoupled from battlefield camera zoom).
    #[must_use]
    pub const fn ui_scale_factor(&self) -> f32 {
        self.ui_scale
    }

    /// Updates the cached desktop UI scale factor (`0.75..=1.5`) used for HUD coordinate mapping.
    pub fn set_ui_scale_factor(&mut self, scale: f32) {
        self.ui_scale = crate::app::sanitize_ui_scale(scale);
    }

    /// Returns the formatted post-match banner `(title, subtitle)` accounting for Observer mode
    /// (`"Match Complete — Team N Wins"` instead of Victory/Defeat).
    #[must_use]
    pub fn outcome_banner_text(&self) -> Option<(&'static str, String)> {
        self.match_outcome
            .map(|outcome| outcome.banner_text(self.is_local_observer()))
    }

    /// Returns all currently airborne strategic missiles (`ProjectileKind::Nuke` & `AntiNuke`)
    /// globally regardless of Fog of War (global nuke alert behavior)
    /// for minimap dot rendering without leaking the launcher's target tile.
    #[must_use]
    pub fn airborne_strategic_minimap_dots(&self) -> Vec<AirborneStrategicDot> {
        self.world
            .projectiles()
            .dense_slice()
            .iter()
            .filter(|p| matches!(p.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke))
            .map(|p| AirborneStrategicDot {
                pos: [p.pos.x.to_f32(), p.pos.y.to_f32()],
                kind: p.kind,
                team: p.team,
            })
            .collect()
    }

    /// Returns a concise stall diagnostic (e.g. `"Waiting for P2..."`) when multiplayer lockstep
    /// has waited `> 2 s` on one or more remote peers before QUIC idle timeout.
    #[must_use]
    pub fn waiting_for_peer_label(&self) -> Option<String> {
        self.waiting_for_peer_label_at(Instant::now())
    }

    /// Deterministic clock-injected helper for [`Self::waiting_for_peer_label`].
    #[must_use]
    pub fn waiting_for_peer_label_at(&self, now: Instant) -> Option<String> {
        if self.mode != GameModeKind::Multiplayer || self.paused {
            return None;
        }
        let (_, since) = self.lockstep_wait_since?;
        if now.saturating_duration_since(since) < LOCKSTEP_STALL_THRESHOLD {
            return None;
        }
        if self.lockstep_waiting_peer_labels.is_empty() {
            Some(String::from("Waiting for remote peer..."))
        } else {
            Some(format!(
                "Waiting for {}...",
                self.lockstep_waiting_peer_labels.join(", ")
            ))
        }
    }

    /// Returns the authoritative initial [`MatchConfig`] for the active match (prior to Sandbox
    /// 10-team padding), suitable for accurate Rematch after loading `.rws` saves or `.rwr` replays.
    #[must_use]
    pub const fn active_match_config(&self) -> &MatchConfig {
        &self.initial_match_config
    }

    /// Returns the active map identifier (`MatchConfig::map_id`) for the running match.
    #[must_use]
    pub fn active_map_id(&self) -> &str {
        &self.initial_match_config.map_id
    }

    /// Builds a fresh rematch [`MatchConfig`] cloned from [`Self::active_match_config`] with `next_seed`.
    #[must_use]
    pub fn rematch_config(&self, next_seed: u64) -> MatchConfig {
        let mut cfg = self.initial_match_config.clone();
        cfg.seed = next_seed;
        cfg
    }

    /// Returns the active per-player [`AiDifficulty`] mapping configured for this match.
    #[must_use]
    pub const fn ai_difficulties(&self) -> &BTreeMap<PlayerId, AiDifficulty> {
        &self.ai_difficulties
    }

    /// Returns the ordered [`PlayerId`] list matching [`Self::ai_commanders`] 1:1.
    #[must_use]
    pub fn ai_commander_players(&self) -> &[PlayerId] {
        &self.ai_commander_players
    }

    /// Returns each active AI commander's `stock_tactics` flag keyed by authoritative [`PlayerId`] (`P4CU-006`).
    #[must_use]
    pub fn ai_stock_tactics_by_player(&self) -> BTreeMap<PlayerId, bool> {
        self.ai_commander_players
            .iter()
            .copied()
            .zip(self.ai_commanders.iter().map(AiCommander::stock_tactics))
            .collect()
    }

    /// Applies per-player `stock_tactics` flags by matching each commander's authoritative [`PlayerId`] (`P4CU-006`).
    pub fn apply_ai_stock_tactics_by_player(&mut self, tactics: &BTreeMap<PlayerId, bool>) {
        for (pid, commander) in self
            .ai_commander_players
            .iter()
            .copied()
            .zip(self.ai_commanders.iter_mut())
        {
            if let Some(&enabled) = tactics.get(&pid) {
                commander.set_stock_tactics(enabled);
            }
        }
    }

    /// Returns the ordered [`TeamId`] list matching [`Self::ai_commanders`] 1:1.
    #[must_use]
    pub fn ai_commander_teams(&self) -> &[TeamId] {
        &self.ai_commander_teams
    }

    /// Applies multi-turret mount configurations from loaded mods onto the active [`SimWorld`].
    pub fn apply_mod_turrets(
        &mut self,
        turrets: &BTreeMap<UnitTypeId, Vec<rw_types::TurretProto>>,
    ) {
        if !turrets.is_empty() {
            self.world.apply_unit_turrets(turrets);
        }
    }

    /// Applies a data reload without replacing the running script VM. The optional sink
    /// can initialize an unseeded runner before its first step.
    ///
    /// # Errors
    /// Rejects changes that would invalidate live handles or cannot be recorded.
    pub fn apply_hot_reload(
        &mut self,
        registry: Arc<BakedRegistry>,
        mut sink: Option<ClientModSink>,
    ) -> Result<(), String> {
        let previous = self.world.registry();
        if previous == registry.as_ref() {
            return Ok(());
        }
        if matches!(self.mode, GameModeKind::Replay | GameModeKind::Multiplayer) {
            return Err("Cannot reload during playback or multiplayer".into());
        }
        // IDs can outlive the unit that created them (orders, cargo, upgrades, projectiles,
        // cooldowns and script-local handles). Require a stable layout across the entire
        // registry, including slot order, so no reference needs translation.
        // Before the first hook runs, new IDs may also be appended without affecting
        // earlier script lookups. Existing IDs must retain their meaning even at tick zero.
        let compatible_len =
            |old, new| old == new || (old < new && self.world.tick() == Tick::ZERO);
        let units_match = compatible_len(previous.units.len(), registry.units.len())
            && previous.units.iter().zip(&registry.units).all(|(a, b)| {
                a.id == b.id
                    && a.code_name == b.code_name
                    && a.move_domain == b.move_domain
                    && a.weapons == b.weapons
                    && a.abilities == b.abilities
                    && a.traits == b.traits
            });
        let weapons_match = compatible_len(previous.weapons.len(), registry.weapons.len())
            && previous
                .weapons
                .iter()
                .zip(&registry.weapons)
                .all(|(a, b)| a.id == b.id && a.code_name == b.code_name && a.kind == b.kind);
        let abilities_match = compatible_len(previous.abilities.len(), registry.abilities.len())
            && previous
                .abilities
                .iter()
                .zip(&registry.abilities)
                .all(|(a, b)| {
                    a.id == b.id
                        && a.code_name == b.code_name
                        && a.effect == b.effect
                        && a.transform_target == b.transform_target
                });
        if !(units_match && weapons_match && abilities_match) {
            return Err("Prototype or slot changes require a new match".into());
        }
        let Some(recorder) = &mut self.recorder else {
            return Err("No active match recorder".into());
        };
        if !recorder.can_record_registry_transition() {
            return Err("Recording has reached its registry transition limit".into());
        }
        if self.mod_sink.is_none()
            && let Some(candidate) = &mut sink
        {
            if self.world.tick() != Tick::ZERO {
                return Err("Starting scripts mid-match requires a new match".into());
            }
            candidate.reseed_game_mode(&self.world.config().game_mode)?;
            self.mod_sink = sink;
        }
        recorder.record_registry_transition(self.world.tick(), previous, &registry);
        self.world.swap_registry(registry);
        self.refresh_mod_profiler();
        Ok(())
    }

    /// Launches a live animated cyberpunk skirmish battle for the Main Menu background.
    #[must_use]
    pub fn start_menu_background(
        map_entry: &MapCatalogEntry,
        registry: Arc<BakedRegistry>,
        quality: RenderQuality,
    ) -> Self {
        let mut cfg = MatchConfig::default_skirmish(0x2077_BEEF, &map_entry.id);
        cfg.biome = map_entry.biome;
        cfg.set_fog_mode(FogMode::None);
        let mut runner = Self::start_match(
            map_entry,
            registry,
            cfg,
            GameModeKind::Skirmish,
            quality,
            true,
            false,
        );
        runner.is_menu_background = true;
        runner.sandbox.fog_disabled = true;

        // Populate dramatic live cyberpunk clash in the center of the arena
        let cx = map_entry.map.world_width().to_f32() * 0.5;
        let cy = map_entry.map.world_height().to_f32() * 0.5;
        runner.input.camera.center = [cx, cy];
        runner.input.camera.zoom = 24.0;

        let reg = runner.world.registry().clone();
        let heavy_tank = resolve_unit_type(&reg, &["heavy_tank"], unit_ids::HEAVY_TANK);
        let tank = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
        let mech = resolve_unit_type(
            &reg,
            &["tesla_mech", "lightning_mech", "basic_mech"],
            unit_ids::LIGHTNING_MECH,
        );
        let gunship = resolve_unit_type(&reg, &["gunship", "light_gunship"], unit_ids::GUNSHIP);
        let aa_turret = resolve_unit_type(
            &reg,
            &["aa_turret_t1", "anti_air_turret_t1", "aa_turret"],
            unit_ids::AA_TURRET,
        );

        let mut cyan_units = Vec::new();
        let mut mag_units = Vec::new();
        for i in 0_i32..4 {
            #[allow(clippy::cast_precision_loss)]
            let y = cy - 4.5 + i as f32 * 3.0;
            if let Some(id) = runner.world.spawn_unit(
                TeamId(0),
                if i % 2 == 0 { heavy_tank } else { tank },
                vec2_from_f32([cx - 10.0, y]),
            ) {
                cyan_units.push(id);
            }
            if let Some(id) = runner.world.spawn_unit(
                TeamId(1),
                if i % 2 == 0 { heavy_tank } else { mech },
                vec2_from_f32([cx + 10.0, y]),
            ) {
                mag_units.push(id);
            }
        }
        let _ = runner
            .world
            .spawn_unit(TeamId(0), gunship, vec2_from_f32([cx - 8.0, cy - 6.0]));
        let _ = runner
            .world
            .spawn_unit(TeamId(1), aa_turret, vec2_from_f32([cx + 6.0, cy - 2.0]));

        runner.pending_commands.push(SimCommand::MoveSquad {
            team: TeamId(0),
            order_id: OrderId(100),
            squad_id: None,
            units: cyan_units,
            destination: vec2_from_f32([cx + 4.0, cy]),
            policy: RoutePolicy::SafeFlank,
            formation: Formation::TanksFront,
            queued: false,
        });
        runner.pending_commands.push(SimCommand::MoveSquad {
            team: TeamId(1),
            order_id: OrderId(101),
            squad_id: None,
            units: mag_units,
            destination: vec2_from_f32([cx - 4.0, cy]),
            policy: RoutePolicy::Direct,
            formation: Formation::TanksFront,
            queued: false,
        });

        // Step a few ticks so turrets aim & combat starts smoothly on frame 1
        for _ in 0..8 {
            runner.step_single_tick(quality);
        }
        runner
    }

    /// Launches a deterministic `.rwr` Replay Player session from `archive`.
    #[must_use]
    pub fn start_replay(
        map_entry: &MapCatalogEntry,
        registry: Arc<BakedRegistry>,
        archive: ReplayArchive,
        quality: RenderQuality,
    ) -> Self {
        Self::start_replay_with_pack(
            map_entry,
            registry,
            archive.into_net_replay_file(),
            None,
            quality,
        )
    }

    pub(crate) fn start_replay_with_pack(
        map_entry: &MapCatalogEntry,
        registry: Arc<BakedRegistry>,
        file: ReplayFile,
        pack: Option<Arc<LoadedModPack>>,
        quality: RenderQuality,
    ) -> Self {
        let cfg = &file.header.config;
        let mut runner = Self::start_match(
            map_entry,
            Arc::clone(&registry),
            cfg.clone(),
            GameModeKind::Replay,
            quality,
            cfg.nukes_enabled,
            cfg.shared_control,
        );
        let mode = pack.as_ref().and_then(|pack| {
            rw_modding::GameModeProto::find(&pack.game_modes, &cfg.game_mode).cloned()
        });
        if let Some(pack) = &pack {
            match ClientModSink::from_mod_pack_with_game_mode(
                pack,
                file.header.seed,
                &cfg.game_mode,
            ) {
                Ok(sink) => runner.attach_mod_sink(Some(sink)),
                Err(err) => {
                    runner.stop_replay(err);
                    return runner;
                }
            }
        }
        let playback = ReplayPlayer::with_assets_and_mode(
            file,
            Some(map_entry.map.clone()),
            Some(Arc::clone(&registry)),
            mode,
        )
        .and_then(ReplayPlayer::into_timeline);
        match playback {
            Ok((world, timeline)) => {
                runner.world = world;
                runner.world_map_hash = static_map_content_hash(runner.world.map());
                runner.replay = ReplayPlaybackState {
                    timeline: Some(timeline),
                    observer_team: runner.input.local_team,
                    source_map: Some(map_entry.clone()),
                    source_registry: Some(registry),
                    source_mod_pack: pack,
                    ..ReplayPlaybackState::default()
                };
                runner.snap_fog_smoother();
                runner.refresh_snapshot_now(quality);
                runner.shared_map_static = runner.curr_snapshot.extract_shared_map();
            }
            Err(err) => runner.stop_replay(err.to_string()),
        }
        runner
    }

    fn stop_replay(&mut self, error: String) {
        tracing::error!(%error, "Replay stopped");
        self.replay.error = Some(error);
        self.replay.paused = true;
    }

    /// Exports the live recorded match as a [`ReplayArchive`] (suitable for `.rwr` saving or playback).
    #[must_use]
    pub fn export_replay_archive(&self) -> ReplayArchive {
        if let Some(rec) = &self.recorder {
            let rwr = rec.snapshot_world(&self.world);
            return ReplayArchive::from_net_replay_file(&rwr);
        }
        if let Some(timeline) = &self.replay.timeline {
            return ReplayArchive::from_net_replay_file(timeline.replay());
        }
        ReplayArchive {
            history: crate::adapters::ReplayHistory::default(),
            version: rw_net::REPLAY_FORMAT_VERSION,
            seed: self.world.config().seed,
            map_id: self.world.config().map_id.clone(),
            map_hash: self.map_hash,
            biome: self.world.config().biome,
            total_ticks: self.world.tick().0,
            mod_registry_hash: self.world.registry().content_hash,
            mod_hashes: self
                .world
                .registry()
                .mods
                .iter()
                .map(|m| (m.mod_id.clone(), m.content_hash))
                .collect(),
            config: Some(self.world.config().clone()),
            commands: Vec::new(),
            tick_frames: Vec::new(),
            checkpoints: vec![self.world.checksums()],
        }
    }

    /// Saves the live match's recorded `.rwr` replay archive cleanly to `path`.
    ///
    /// # Errors
    /// Returns an error string if serialization or filesystem I/O fails.
    pub fn save_replay_to_path(&self, path: &Path) -> Result<u64, String> {
        let recording = self.recording_for_save()?;
        recording.save_to_path(path).map_err(|e| e.to_string())?;
        Ok(recording.header.total_ticks)
    }

    pub(crate) fn recording_for_save(&self) -> Result<ReplayFile, String> {
        if let Some(error) = &self.replay.error {
            return Err(error.clone());
        }
        Ok(self.recorder.as_ref().map_or_else(
            || self.export_replay_archive().into_net_replay_file(),
            |rec| rec.snapshot_world(&self.world),
        ))
    }

    /// Saves a real deterministic `.rws` [`MatchSave`] snapshot cleanly to `path`.
    ///
    /// # Errors
    /// Returns an error string if the match has no live recorder history (e.g. replay playback),
    /// failed to start, or if serialization/filesystem I/O fails.
    pub fn save_match_save_to_path(&self, path: &Path, save_name: &str) -> Result<u64, String> {
        if let Some(error) = &self.start_error {
            return Err(format!("Match could not start: {error}"));
        }
        let save = self.capture_match_save(save_name)?;
        save.save_to_path(path).map_err(|e| e.to_string())?;
        Ok(self.world.tick().0)
    }

    fn restore_sandbox_flags_from_save(&mut self, save: &MatchSave) {
        self.sandbox.instant_build = save.sandbox_instant_build;
        let world_revealed = self.world.fog().is_reveal_all(self.input.local_team)
            || self.world.config().effective_fog_mode() == FogMode::None;
        let cur_tick = self.world.tick();
        let mut pending_reveal: Option<bool> = None;
        let mut pending_invincible: Option<bool> = None;
        for (t, cmds) in &save.pending_commands {
            if *t < cur_tick {
                continue;
            }
            for cmd in cmds {
                match cmd {
                    ReplayCommand::SandboxRevealFog { team, enabled }
                        if *team == self.input.local_team =>
                    {
                        pending_reveal = Some(*enabled);
                    }
                    ReplayCommand::SandboxSetInvincible { team, enabled }
                        if team.is_none_or(|tm| tm == self.input.local_team) =>
                    {
                        pending_invincible = Some(*enabled);
                    }
                    _ => {}
                }
            }
        }
        self.sandbox.fog_disabled = pending_reveal.unwrap_or(world_revealed);
        self.input.sandbox_invincible = pending_invincible
            .unwrap_or_else(|| self.world.is_team_invincible(self.input.local_team));
        self.input.sandbox_fog_override =
            (self.mode == GameModeKind::Sandbox).then_some(self.sandbox.fog_disabled);
    }

    /// Computes the projected net credit delta for `owner` from unsent commands already queued
    /// in `self.pending_commands` (including production, construction, upgrades, ordnance,
    /// modular slot installs/upgrades, abilities, and cancellations) so immediate rebuys before
    /// the next simulation step spend pending refunds and upfront costs accurately (`[M-5]`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn projected_credit_delta(&self, owner: PlayerId) -> i32 {
        let mut delta = 0_i32;
        let mut canceled_prod_slots: BTreeSet<(UnitId, u16)> = BTreeSet::new();
        let mut canceled_work_indices: BTreeSet<(UnitId, usize)> = BTreeSet::new();
        let mut canceled_upgrades: BTreeSet<UnitId> = BTreeSet::new();
        let mut canceled_constructions: BTreeSet<UnitId> = BTreeSet::new();
        let mut sold_structures: BTreeSet<UnitId> = BTreeSet::new();
        for cmd in &self.pending_commands {
            match cmd {
                SimCommand::UpgradeStructure {
                    structure,
                    target_type,
                    ..
                } => {
                    if let Some(u) = self.world.unit(*structure)
                        && u.owner == owner
                        && let Some(target_proto) = self.world.registry().unit(*target_type)
                    {
                        delta = delta.saturating_sub(target_proto.cost_credits.max(0));
                    }
                }
                SimCommand::CancelUpgrade { structure, .. } => {
                    if canceled_upgrades.insert(*structure)
                        && let Some(u) = self.world.unit(*structure)
                        && u.owner == owner
                        && let Some(upg) = u.upgrade
                    {
                        delta = delta.saturating_add(upg.paid_credits.max(0));
                    }
                }
                SimCommand::CancelConstruction { structure, .. } => {
                    if canceled_constructions.insert(*structure)
                        && let Some(u) = self.world.unit(*structure)
                        && u.owner == owner
                        && u.under_construction
                    {
                        let paid = if u.paid_cost > 0 {
                            u.paid_cost
                        } else {
                            self.world.unit_profile(u.unit_type).cumulative_cost
                        }
                        .max(0);
                        let queued_paid: i32 = if u.work_queue.is_empty() {
                            u.production_queue.iter().fold(0_i32, |acc, item| {
                                acc.saturating_add(item.paid_credits.max(0))
                            })
                        } else {
                            u.work_queue
                                .iter()
                                .filter(|w| w.payer == owner)
                                .fold(0_i32, |acc, w| acc.saturating_add(w.paid_credits.max(0)))
                        };
                        delta = delta.saturating_add(paid).saturating_add(queued_paid);
                    }
                }
                SimCommand::SellStructure { team, structure } => {
                    if sold_structures.insert(*structure)
                        && let Some(u) = self.world.unit(*structure)
                        && u.is_structure
                        && u.team == *team
                        && u.team != rw_sim::world::NEUTRAL_TEAM
                    {
                        delta =
                            delta.saturating_add(self.projected_sell_refund_for_player(u, owner));
                    }
                }
                SimCommand::QueueNukeMissile { silo, count, .. } => {
                    if let Some(u) = self.world.unit(*silo)
                        && u.owner == owner
                        && let Some(spec) = self.world.unit_profile(u.unit_type).nuke_spec
                    {
                        delta = delta.saturating_sub(
                            spec.missile_cost.max(0).saturating_mul(i32::from(*count)),
                        );
                    }
                }
                SimCommand::QueueAntiNuke {
                    launcher, count, ..
                } => {
                    if let Some(u) = self.world.unit(*launcher)
                        && u.owner == owner
                        && let Some(spec) = self
                            .world
                            .unit_profile(u.unit_type)
                            .anti_nuke_spec
                            .or_else(|| {
                                u.modular_has_anti_nuke
                                    .then_some(rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC)
                            })
                    {
                        delta = delta.saturating_sub(
                            spec.interceptor_cost
                                .max(0)
                                .saturating_mul(i32::from(*count)),
                        );
                    }
                }
                SimCommand::ModularSlotAction {
                    spider,
                    slot_index,
                    action,
                    ..
                } => {
                    if let Some(u) = self.world.unit(*spider)
                        && u.owner == owner
                    {
                        match *action {
                            ModularSlotAction::Install(kind) => {
                                let cost = self
                                    .world
                                    .modular_ability_cost(u.unit_type, kind, false)
                                    .unwrap_or_else(|| kind.cost());
                                delta = delta.saturating_sub(cost.max(0));
                            }
                            ModularSlotAction::Upgrade(kind) => {
                                let cost = self
                                    .world
                                    .modular_ability_cost(u.unit_type, kind, true)
                                    .unwrap_or_else(|| kind.cost());
                                delta = delta.saturating_sub(cost.max(0));
                            }
                            ModularSlotAction::BuildInterceptor => {
                                delta = delta.saturating_sub(
                                    rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC
                                        .interceptor_cost
                                        .max(0),
                                );
                            }
                            ModularSlotAction::Cancel
                            | ModularSlotAction::CancelKind(
                                rw_types::ModularSlotCancelKind::Upgrade(_),
                            ) => {
                                if let Some(q) = self.world.modular_slot_action_quote(
                                    *spider,
                                    *slot_index,
                                    *action,
                                ) {
                                    delta = delta.saturating_add(q.refund.max(0));
                                }
                            }
                            ModularSlotAction::CancelKind(
                                rw_types::ModularSlotCancelKind::BuildInterceptor,
                            ) => {
                                delta = delta.saturating_add(
                                    rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC
                                        .interceptor_cost
                                        .max(0),
                                );
                            }
                            _ => {}
                        }
                    }
                }
                SimCommand::Player { player, command } => match command {
                    PlayerCommand::QueueProduction {
                        factory,
                        unit_type,
                        count,
                    } => {
                        if let Some(u) = self.world.unit(*factory)
                            && u.owner == owner
                            && let Some(proto) = self.world.registry().unit(*unit_type)
                        {
                            delta = delta.saturating_sub(
                                proto.cost_credits.max(0).saturating_mul(i32::from(*count)),
                            );
                        }
                    }
                    PlayerCommand::BuildStructure {
                        builders,
                        structure_type,
                        queued,
                        ..
                    } => {
                        if !*queued
                            && let Some(first_builder) =
                                builders.iter().find_map(|&bid| self.world.unit(bid))
                            && first_builder.owner == owner
                        {
                            let cost = self.world.unit_profile(*structure_type).cumulative_cost;
                            delta = delta.saturating_sub(cost.max(0));
                        }
                    }
                    PlayerCommand::UpgradeStructure {
                        structure,
                        target_type,
                    } => {
                        if let Some(u) = self.world.unit(*structure)
                            && u.owner == owner
                            && let Some(target_proto) = self.world.registry().unit(*target_type)
                        {
                            delta = delta.saturating_sub(target_proto.cost_credits.max(0));
                        }
                    }
                    PlayerCommand::QueueNukeMissile { silo, count } => {
                        if let Some(u) = self.world.unit(*silo)
                            && u.owner == owner
                            && let Some(spec) = self.world.unit_profile(u.unit_type).nuke_spec
                        {
                            delta = delta.saturating_sub(
                                spec.missile_cost.max(0).saturating_mul(i32::from(*count)),
                            );
                        }
                    }
                    PlayerCommand::QueueAntiNuke { launcher, count } => {
                        if let Some(u) = self.world.unit(*launcher)
                            && u.owner == owner
                            && let Some(spec) = self
                                .world
                                .unit_profile(u.unit_type)
                                .anti_nuke_spec
                                .or_else(|| {
                                    u.modular_has_anti_nuke
                                        .then_some(rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC)
                                })
                        {
                            delta = delta.saturating_sub(
                                spec.interceptor_cost
                                    .max(0)
                                    .saturating_mul(i32::from(*count)),
                            );
                        }
                    }
                    PlayerCommand::ModularSlotAction {
                        unit,
                        slot_index,
                        action,
                    } => {
                        if let Some(u) = self.world.unit(*unit)
                            && u.owner == owner
                        {
                            match *action {
                                ModularSlotAction::Install(kind) => {
                                    let cost = self
                                        .world
                                        .modular_ability_cost(u.unit_type, kind, false)
                                        .unwrap_or_else(|| kind.cost());
                                    delta = delta.saturating_sub(cost.max(0));
                                }
                                ModularSlotAction::Upgrade(kind) => {
                                    let cost = self
                                        .world
                                        .modular_ability_cost(u.unit_type, kind, true)
                                        .unwrap_or_else(|| kind.cost());
                                    delta = delta.saturating_sub(cost.max(0));
                                }
                                ModularSlotAction::BuildInterceptor => {
                                    delta = delta.saturating_sub(
                                        rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC
                                            .interceptor_cost
                                            .max(0),
                                    );
                                }
                                ModularSlotAction::Cancel
                                | ModularSlotAction::CancelKind(
                                    rw_types::ModularSlotCancelKind::Upgrade(_),
                                ) => {
                                    if let Some(q) = self.world.modular_slot_action_quote(
                                        *unit,
                                        *slot_index,
                                        *action,
                                    ) {
                                        delta = delta.saturating_add(q.refund.max(0));
                                    }
                                }
                                ModularSlotAction::CancelKind(
                                    rw_types::ModularSlotCancelKind::BuildInterceptor,
                                ) => {
                                    delta = delta.saturating_add(
                                        rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC
                                            .interceptor_cost
                                            .max(0),
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    PlayerCommand::UseAbility { units, ability, .. } => {
                        if let Some(ab) = self.world.ability(*ability)
                            && ab.energy_cost > 0
                        {
                            let caster_count = units
                                .iter()
                                .filter(|&&uid| {
                                    self.world.unit(uid).is_some_and(|u| u.owner == owner)
                                })
                                .count();
                            let count_i32 = i32::try_from(caster_count).unwrap_or(i32::MAX);
                            delta = delta.saturating_sub(ab.energy_cost.saturating_mul(count_i32));
                        }
                    }
                    PlayerCommand::CancelProduction {
                        factory,
                        slot_index,
                    } => {
                        if canceled_prod_slots.insert((*factory, *slot_index))
                            && let Some(u) = self.world.unit(*factory)
                            && u.owner == owner
                        {
                            let idx = usize::from(*slot_index);
                            let refund = u
                                .work_queue
                                .get(idx)
                                .map(|w| w.paid_credits)
                                .or_else(|| u.production_queue.get(idx).map(|p| p.paid_credits))
                                .unwrap_or(0);
                            delta = delta.saturating_add(refund.max(0));
                        }
                    }
                    PlayerCommand::CancelWorkAction { factory, action } => {
                        if let Some(u) = self.world.unit(*factory)
                            && u.owner == owner
                        {
                            let revert_target = self
                                .world
                                .unit_profile(u.unit_type)
                                .revert_to
                                .map(|(b, _)| b);
                            if let Some((w_idx, w)) =
                                u.work_queue.iter().enumerate().rev().find(|(i, w)| {
                                    !canceled_work_indices.contains(&(*factory, *i))
                                        && w.cancelable
                                        && rw_sim::actions::cancel_work_matches_for(
                                            *action,
                                            &w.kind,
                                            revert_target,
                                        )
                                })
                            {
                                canceled_work_indices.insert((*factory, w_idx));
                                delta = delta.saturating_add(w.paid_credits.max(0));
                            }
                        }
                    }
                    PlayerCommand::CancelUpgrade { structure } => {
                        if canceled_upgrades.insert(*structure)
                            && let Some(u) = self.world.unit(*structure)
                            && u.owner == owner
                            && let Some(upg) = u.upgrade
                        {
                            delta = delta.saturating_add(upg.paid_credits.max(0));
                        }
                    }
                    PlayerCommand::CancelConstruction { structure } => {
                        if canceled_constructions.insert(*structure)
                            && let Some(u) = self.world.unit(*structure)
                            && u.owner == owner
                            && u.under_construction
                        {
                            let paid = if u.paid_cost > 0 {
                                u.paid_cost
                            } else {
                                self.world.unit_profile(u.unit_type).cumulative_cost
                            }
                            .max(0);
                            let queued_paid: i32 = if u.work_queue.is_empty() {
                                u.production_queue.iter().fold(0_i32, |acc, item| {
                                    acc.saturating_add(item.paid_credits.max(0))
                                })
                            } else {
                                u.work_queue
                                    .iter()
                                    .filter(|w| w.payer == owner)
                                    .fold(0_i32, |acc, w| acc.saturating_add(w.paid_credits.max(0)))
                            };
                            delta = delta.saturating_add(paid).saturating_add(queued_paid);
                        }
                    }
                    PlayerCommand::SellStructure { structure } => {
                        let cmd_team = self
                            .world
                            .config()
                            .players
                            .iter()
                            .find(|p| p.id == *player)
                            .map_or(TeamId(player.0), |p| p.team);
                        if sold_structures.insert(*structure)
                            && let Some(u) = self.world.unit(*structure)
                            && u.is_structure
                            && u.team == cmd_team
                            && u.team != rw_sim::world::NEUTRAL_TEAM
                        {
                            delta = delta
                                .saturating_add(self.projected_sell_refund_for_player(u, owner));
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        delta
    }

    /// Computes `player`'s authoritative expected credit refund if `u` is sold via `SellStructure`,
    /// delegating directly to [`SimWorld::sale_quote`] (50% default, 0% combat-denied, plus
    /// per-payer queued upfront refunds, `P3CU-003`).
    fn projected_sell_refund_for_player(&self, u: &rw_sim::UnitState, player: PlayerId) -> i32 {
        if !u.is_structure {
            return 0;
        }
        if u.owner == player {
            let other_payer_queued: i32 = u
                .work_queue
                .iter()
                .filter(|w| w.payer != player)
                .fold(0_i32, |acc, w| acc.saturating_add(w.paid_credits.max(0)));
            let (total_refund, _) = self.world.sale_quote(u);
            total_refund.saturating_sub(other_payer_queued).max(0)
        } else {
            u.work_queue
                .iter()
                .filter(|w| w.payer == player)
                .fold(0_i32, |acc, w| acc.saturating_add(w.paid_credits.max(0)))
        }
    }

    /// Resumes a saved `.rws` [`MatchSave`] into a playable [`MatchRunner`].
    ///
    /// # Errors
    /// Returns an error string if world reconstruction or checksum verification fails.
    pub fn from_match_save(
        save: &MatchSave,
        map_entry: &MapCatalogEntry,
        registry: Arc<BakedRegistry>,
        mod_sink: Option<ClientModSink>,
        unit_turrets: &BTreeMap<UnitTypeId, Vec<rw_types::TurretProto>>,
        quality: RenderQuality,
    ) -> Result<Self, String> {
        Self::from_match_save_with_mode(
            save,
            map_entry,
            registry,
            mod_sink,
            unit_turrets,
            quality,
            None,
        )
    }

    /// Resumes a saved `.rws` [`MatchSave`] into a playable [`MatchRunner`], applying optional
    /// [`rw_modding::GameModeProto`] survival roster overrides (`DA-005`).
    ///
    /// # Errors
    /// Returns an error string if world reconstruction or checksum verification fails.
    pub fn from_match_save_with_mode(
        save: &MatchSave,
        map_entry: &MapCatalogEntry,
        registry: Arc<BakedRegistry>,
        mod_sink: Option<ClientModSink>,
        unit_turrets: &BTreeMap<UnitTypeId, Vec<rw_types::TurretProto>>,
        quality: RenderQuality,
        game_mode_proto: Option<&rw_modding::GameModeProto>,
    ) -> Result<Self, String> {
        Self::from_match_save_with_mode_and_sandbox(
            save,
            map_entry,
            registry,
            mod_sink,
            unit_turrets,
            quality,
            game_mode_proto,
            false,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "internal helper preserving public from_match_save_with_mode signature while supporting edit_sandbox_copy"
    )]
    pub(crate) fn from_match_save_with_mode_and_sandbox(
        save: &MatchSave,
        map_entry: &MapCatalogEntry,
        registry: Arc<BakedRegistry>,
        mut mod_sink: Option<ClientModSink>,
        _unit_turrets: &BTreeMap<UnitTypeId, Vec<rw_types::TurretProto>>,
        quality: RenderQuality,
        game_mode_proto: Option<&rw_modding::GameModeProto>,
        force_sandbox_copy: bool,
    ) -> Result<Self, String> {
        let mut cfg = save.replay.header.config.clone();
        let nukes_enabled = cfg.nukes_enabled;
        let mode = if force_sandbox_copy
            || save.is_sandbox
            || cfg.mode_rules.is_some_and(|rules| rules.is_sandbox)
        {
            GameModeKind::Sandbox
        } else {
            GameModeKind::Skirmish
        };
        Self::restore_setup_seats(&mut cfg, mode);
        let shared_control = save.shared_control;
        let mut runner = Self::start_match_with_mode(
            map_entry,
            Arc::clone(&registry),
            cfg,
            mode,
            quality,
            nukes_enabled,
            shared_control,
            game_mode_proto,
        );
        if save.expected_checksum.tick == Tick::ZERO
            && let Some(error) = &runner.start_error
        {
            return Err(format!("Save launch failed: {error}"));
        }
        if let Some(view) = &save.view
            && runner.world.config().players.iter().any(|p| {
                p.id == view.player && p.team == view.team && p.control == PlayerControl::Human
            })
        {
            runner.input.local_player = view.player;
            runner.input.local_team = view.team;
        }
        let recorder = runner.reconstruct_history(
            save,
            map_entry,
            registry,
            &mut mod_sink,
            game_mode_proto,
        )?;
        runner.validate_saved_ai_commander_states(&save.ai_commander_states)?;
        runner.nukes_enabled = runner.world.config().nukes_enabled && runner.world.nukes_allowed();
        runner.mod_sink = mod_sink;
        runner.shared_control = shared_control;
        runner.input.shared_control = shared_control;
        runner.local_is_observer = mode == GameModeKind::Skirmish
            && !runner
                .world
                .config()
                .players
                .iter()
                .any(|p| p.control == PlayerControl::Human);
        runner.input.set_observer_override(runner.local_is_observer);
        // Saved tick-0 matches carry their exact opening commands (or an explicit
        // empty setup) in `save.pending_commands`; never synthesize a duplicate or
        // unrecorded opening on restore.
        runner.start_error = None;
        runner.pending_starting_force_cmds.clear();
        if mode == GameModeKind::Sandbox {
            runner.restore_sandbox_flags_from_save(save);
        }
        runner.install_continuation(save, recorder);
        if let Some(view) = &save.view
            && runner.world.config().players.iter().any(|p| {
                p.id == view.player
                    && p.team == view.team
                    && p.control != PlayerControl::Observer
                    && (mode == GameModeKind::Sandbox || p.control == PlayerControl::Human)
            })
        {
            runner.input.local_team = view.team;
            runner.input.local_player = view.player;
            runner.sandbox.active_team = view.team;
            if view.center.iter().all(|c| c.is_finite()) && view.zoom.is_finite() {
                let map = runner.world.map();
                runner.input.jump_camera_to(
                    view.center,
                    map.world_width().to_f32(),
                    map.world_height().to_f32(),
                );
                runner.input.camera.zoom = view
                    .zoom
                    .clamp(crate::input::MIN_CAMERA_ZOOM, crate::input::MAX_CAMERA_ZOOM);
            }
            runner.input.control_groups.clone_from(&view.groups);
            runner
                .input
                .pending_area_orders
                .clone_from(&view.area_orders);
            runner.input.prune_dead_units(&runner.world);
        }
        runner.input.seed_next_order_id_from_world(&runner.world);
        runner.sync_ai_frozen_flags();
        runner.restore_personal_outcome(
            save.view
                .as_ref()
                .is_some_and(|v| v.player == runner.input.local_player && v.outcome_dismissed),
        );
        runner.refresh_mod_profiler();
        runner.snap_fog_smoother();
        runner.refresh_snapshot_now(quality);
        runner.shared_map_static = runner.curr_snapshot.extract_shared_map();
        Ok(runner)
    }

    /// Deterministically seeks the active replay to `target_tick` (supports scrub forward & backward
    /// across arbitrary replay lengths, stepping `SimWorld` silently and building ONLY ONE
    /// [`RenderSnapshot`] at the target tick for zero UI freeze!).
    #[allow(clippy::too_many_lines)]
    pub fn scrub_replay_to_tick(&mut self, target_tick: u64, quality: RenderQuality) {
        if self.mode != GameModeKind::Replay {
            return;
        }
        let clamped = target_tick.min(self.replay_total_ticks());
        if clamped < self.world.tick().0 {
            let Some(file) = self.replay.timeline.as_ref().map(|t| t.replay().clone()) else {
                return;
            };
            // Rebuild deterministically from seed and replay forward
            let Some(map_entry) = self.replay.source_map.clone() else {
                return;
            };
            let Some(registry) = self.replay.source_registry.clone() else {
                return;
            };
            let prev_speed_f32 = self.replay.sync_external_u8_speed();
            let prev_paused = self.replay.paused;
            let prev_fog = self.replay.observer_reveal_fog;
            let prev_observer_team = self.replay.observer_team;
            let prev_cam = self.input.camera;
            let prev_keybinds = self.input.keybinds.clone();
            let prev_mod_pack = self.replay.source_mod_pack.clone();
            // Preserve all HUD, mouse, camera, and display preferences across backward replay scrub!
            let prev_mouse_orders = self.input.mouse_orders;
            let prev_mouse_placement = self.input.mouse_placement;
            let prev_quick_rally = self.input.quick_rally;
            let prev_double_click_attack_move = self.input.double_click_attack_move;
            let prev_scroll_speed = self.input.scroll_speed;
            let prev_edge_scroll_speed = self.input.edge_scroll_speed;
            let prev_show_fps = self.input.show_fps;
            let prev_show_war_log = self.input.show_war_log;
            let prev_show_player_chat = self.input.show_player_chat;
            let prev_show_pings_world = self.input.show_map_pings_on_battlefield;
            let prev_show_pings_minimap = self.input.show_map_pings_on_minimap;
            let prev_minimap_ally_colors = self.input.minimap_ally_colors;
            let prev_show_profiler = self.input.show_profiler_overlay;
            let prev_hide_ui = self.input.hide_ui;
            let prev_always_hp = self.always_show_hp_bars;
            let prev_show_hp_changes = self.show_hp_changes;
            let prev_show_waypoints = self.show_unit_waypoints;
            let prev_lb_metric = self.leaderboard_metric;
            let prev_lb_group = self.leaderboard_group_by_team;
            let prev_viewport = self.last_viewport;
            let prev_ui_scale = self.ui_scale;
            let prev_callsign = self.local_callsign.clone();
            let prev_bookmarks = self.input.camera_bookmarks;
            let prev_smart_selection = self.input.smart_selection;
            let prev_show_selected_unit_list = self.input.show_selected_unit_list;
            let prev_show_replay_chat = self.input.show_replay_chat;
            let prev_show_strategic_icons = self.input.show_strategic_icons;
            *self =
                Self::start_replay_with_pack(&map_entry, registry, file, prev_mod_pack, quality);
            if self.replay.error.is_some() {
                return;
            }
            self.replay.set_speed_f32(prev_speed_f32);
            self.replay.paused = prev_paused;
            self.replay.observer_reveal_fog = prev_fog;
            self.replay.observer_team = prev_observer_team;
            self.input.camera = prev_cam;
            self.input.keybinds = prev_keybinds;
            self.input.mouse_orders = prev_mouse_orders;
            self.input.mouse_placement = prev_mouse_placement;
            self.input.quick_rally = prev_quick_rally;
            self.input.double_click_attack_move = prev_double_click_attack_move;
            self.input.scroll_speed = prev_scroll_speed;
            self.input.edge_scroll_speed = prev_edge_scroll_speed;
            self.input.camera_bookmarks = prev_bookmarks;
            self.input.smart_selection = prev_smart_selection;
            self.input.show_selected_unit_list = prev_show_selected_unit_list;
            self.input.show_replay_chat = prev_show_replay_chat;
            self.input.show_strategic_icons = prev_show_strategic_icons;
            self.input.show_fps = prev_show_fps;
            self.input.show_war_log = prev_show_war_log;
            self.input.show_player_chat = prev_show_player_chat;
            self.input.show_map_pings_on_battlefield = prev_show_pings_world;
            self.input.show_map_pings_on_minimap = prev_show_pings_minimap;
            self.input.minimap_ally_colors = prev_minimap_ally_colors;
            self.input.show_profiler_overlay = prev_show_profiler;
            self.input.hide_ui = prev_hide_ui;
            self.always_show_hp_bars = prev_always_hp;
            self.show_hp_changes = prev_show_hp_changes;
            self.show_unit_waypoints = prev_show_waypoints;
            self.leaderboard_metric = prev_lb_metric;
            self.leaderboard_group_by_team = prev_lb_group;
            self.last_viewport = prev_viewport;
            self.ui_scale = prev_ui_scale;
            self.local_callsign = prev_callsign;
        }

        let empty_force_direct = BTreeSet::new();
        let steps = clamped.saturating_sub(self.world.tick().0);
        for _ in 0..steps {
            if self.replay.error.is_some() {
                break;
            }
            let _ = self.step_single_tick_internal(
                quality,
                None,
                false,
                Presentation::Seek,
                &empty_force_direct,
            );
        }
        self.remembered_felled_trees.clear();
        self.reset_replay_view();
        self.snap_fog_smoother();
        self.refresh_snapshot_now(quality);
        self.sim_alpha = 1.0;
    }

    /// Restarts the current replay cleanly from tick `0`.
    pub fn restart_replay(&mut self, quality: RenderQuality) {
        self.replay.pending_seek_tick = None;
        self.scrub_replay_to_tick(0, quality);
    }

    /// Returns `true` when replay playback has reached the final recorded tick (`UI-017`).
    #[must_use]
    pub fn replay_at_end(&self) -> bool {
        self.mode == GameModeKind::Replay
            && self.replay_total_ticks() > 0
            && self.world.tick().0 >= self.replay_total_ticks()
    }

    /// Plays/pauses replay playback, or restarts cleanly from tick `0` and resumes when already
    /// stopped at the end of the recording (`UI-017`).
    pub fn toggle_replay_play_or_restart(&mut self, quality: RenderQuality) {
        if self.mode != GameModeKind::Replay {
            return;
        }
        if self.replay_at_end() {
            self.restart_replay(quality);
            self.replay.paused = false;
        } else {
            self.replay.paused = !self.replay.paused;
        }
    }

    /// Queues a coalesced replay seek target (`UI-017`) applied on the next pump without
    /// stacking multiple synchronous seeks in one interaction frame.
    pub fn queue_replay_seek(&mut self, target_tick: u64) {
        if self.mode == GameModeKind::Replay {
            self.replay.pending_seek_tick = Some(target_tick.min(self.replay_total_ticks()));
        }
    }

    /// Applies any coalesced pending replay seek target cleanly (`UI-017`).
    pub fn flush_pending_replay_seek(&mut self, quality: RenderQuality) {
        if let Some(target) = self.replay.pending_seek_tick.take() {
            self.scrub_replay_to_tick(target, quality);
        }
    }

    /// Queues a deterministic [`SimCommand`] for execution on the next `60 Hz` tick.
    ///
    /// Observer players (`PlayerControl::Observer`) in non-Sandbox modes are strictly prevented
    /// from queueing gameplay orders.
    pub fn enqueue_command(&mut self, cmd: SimCommand) {
        if self.mode != GameModeKind::Sandbox && self.is_local_observer() {
            return;
        }
        if self.accept_local_order(&cmd) {
            self.queue_local_order(cmd);
            self.sync_active_waypoints();
        }
    }

    /// Queues multiple [`SimCommand`] values.
    ///
    /// Observer players (`PlayerControl::Observer`) in non-Sandbox modes are strictly prevented
    /// from queueing gameplay orders.
    pub fn enqueue_commands(&mut self, cmds: impl IntoIterator<Item = SimCommand>) {
        if self.mode != GameModeKind::Sandbox && self.is_local_observer() {
            return;
        }
        for cmd in cmds {
            if self.accept_local_order(&cmd) {
                self.queue_local_order(cmd);
            }
        }
        self.sync_active_waypoints();
    }

    // Bind local team-form orders before they can be saved, delayed or recorded.
    // Guessing the issuer from the first selected unit loses allied permissions.
    fn queue_local_order(&mut self, cmd: SimCommand) {
        if matches!(&cmd, SimCommand::RepairQueued {team,..} | SimCommand::ReclaimQueued {team,..}
            | SimCommand::LoadTransportQueued {team,..} | SimCommand::UnloadTransportQueued {team,..}
            | SimCommand::GuardQueued {team,..} | SimCommand::RefineRoute {team,..}
            | SimCommand::UpgradeStructure {team,..} | SimCommand::MoveSquad {team,..}
            if *team == self.input.local_team)
        {
            if let Some(command) = sim_cmd_to_lockstep_player_cmd(cmd) {
                self.pending_commands.push(SimCommand::Player {
                    player: self.input.local_player,
                    command,
                });
            }
        } else {
            self.pending_commands.push(cmd);
        }
    }

    fn accept_local_order(&self, cmd: &SimCommand) -> bool {
        if self.local_surrendered && self.mode != GameModeKind::Sandbox {
            return false;
        }
        if self.mode != GameModeKind::Sandbox {
            return true;
        }
        let team = match cmd {
            SimCommand::SandboxSpawnUnit {
                team,
                owner: Some(id),
                ..
            } => {
                return self.world.config().players.iter().any(|p| {
                    p.id == *id && p.team == *team && p.control != PlayerControl::Observer
                });
            }
            SimCommand::SandboxSpawnUnit { team, .. }
            | SimCommand::SandboxGrantCredits { team, .. }
            | SimCommand::SandboxSetTeam { new_team: team, .. }
            | SimCommand::SandboxSetUnitTeamAt { new_team: team, .. }
            | SimCommand::SandboxRevealFog { team, .. }
            | SimCommand::SandboxDropNuke { team, .. }
            | SimCommand::SandboxSetInvincible {
                team: Some(team), ..
            }
            | SimCommand::SandboxSetFreezeAi {
                team: Some(team), ..
            } => *team,
            _ => return true,
        };
        participant(&self.world, team).is_some()
    }

    /// Synchronizes [`Self::active_waypoints`] from [`RtsInputController::unit_waypoint_chains`].
    pub fn sync_active_waypoints(&mut self) {
        self.active_waypoints
            .clone_from(&self.input.unit_waypoint_chains);
    }

    /// Returns the active RMB-drag line-formation preview slots, if dragging `>= 1.5` tiles.
    #[must_use]
    pub fn formation_drag_preview(&self) -> Option<&[Vec2Fx]> {
        self.input.formation_drag_preview.as_deref()
    }

    /// Returns per-team match statistics ordered deterministically by [`TeamId`].
    #[must_use]
    pub fn ordered_team_stats(&self) -> Vec<&TeamMatchStats> {
        self.result_summary
            .as_ref()
            .map_or(&self.team_stats, |s| &s.teams)
            .values()
            .collect()
    }

    /// Resync carries the executed prefix. Each peer retains its own unstamped orders and view.
    ///
    /// P2CU-026: At `Tick::ZERO`, preserve Tick-0 starting-force spawn commands so a lobby/tick-0
    /// resync never strips opening units on the Guest while Host spawns them!
    pub(crate) fn capture_resync(&self, name: &str) -> Result<MatchSave, String> {
        let mut save = self.capture_match_save(name)?;
        save.view = None;
        let save =
            if self.world.tick() == Tick::ZERO && !self.pending_starting_force_cmds.is_empty() {
                let mut seq_cursor = self.replay_seq;
                let opening: Vec<ReplayCommand> = self
                    .pending_starting_force_cmds
                    .iter()
                    .filter(|c| matches!(c, SimCommand::SandboxSpawnUnit { .. }))
                    .map(|c| sim_cmd_to_replay_cmd(Tick::ZERO, c, &self.world, &mut seq_cursor))
                    .collect();
                if opening.is_empty() {
                    save.with_pending_commands_and_fog(Vec::new(), Vec::new())
                        .with_next_sequence(self.replay_seq)
                } else {
                    let opening_fog = vec![false; opening.len()];
                    save.with_pending_commands_and_fog(
                        vec![(Tick::ZERO, opening)],
                        vec![(Tick::ZERO, opening_fog)],
                    )
                    .with_next_sequence(seq_cursor)
                }
            } else {
                save.with_pending_commands_and_fog(Vec::new(), Vec::new())
                    .with_next_sequence(self.replay_seq)
            };
        Ok(save)
    }

    fn collect_pending_save_commands(&self) -> CollectedSavePending {
        let cur_tick = self.world.tick();
        let mut seq_cursor = self.replay_seq;
        let mut opening_replay_cmds: Vec<(ReplayCommand, bool)> = if cur_tick == Tick::ZERO {
            self.pending_starting_force_cmds
                .iter()
                .map(|c| {
                    (
                        sim_cmd_to_replay_cmd(cur_tick, c, &self.world, &mut seq_cursor),
                        false,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut pending_by_tick: BTreeMap<Tick, Vec<(ReplayCommand, bool)>> = self
            .scheduled_commands
            .iter()
            .filter(|&(&tick, cmds)| tick >= cur_tick && !cmds.is_empty())
            .map(|(&tick, cmds)| (tick, cmds.clone()))
            .collect();
        if !opening_replay_cmds.is_empty() {
            let entry = pending_by_tick.entry(cur_tick).or_default();
            opening_replay_cmds.append(entry);
            *entry = opening_replay_cmds;
        }
        let trailing: Vec<(ReplayCommand, bool)> = self
            .pending_commands
            .iter()
            .chain(self.pending_ai_commands.values().flatten())
            .map(|c| {
                (
                    sim_cmd_to_replay_cmd(cur_tick, c, &self.world, &mut seq_cursor),
                    false,
                )
            })
            .collect();
        if !trailing.is_empty() {
            pending_by_tick
                .entry(cur_tick)
                .or_default()
                .extend(trailing);
        }
        let mut pending_commands = Vec::with_capacity(pending_by_tick.len());
        let mut pending_respect_fog = Vec::with_capacity(pending_by_tick.len());
        for (tick, entries) in pending_by_tick {
            if entries.is_empty() {
                continue;
            }
            let (cmds, flags): (Vec<ReplayCommand>, Vec<bool>) = entries.into_iter().unzip();
            pending_commands.push((tick, cmds));
            pending_respect_fog.push((tick, flags));
        }
        (pending_commands, pending_respect_fog, seq_cursor)
    }

    /// Captures a deterministic [`MatchSave`] from the live match recorder & simulation world,
    /// persisting exact per-slot AI difficulty tiers so `.rws` resume never downgrades AI slots.
    ///
    /// # Errors
    /// Returns an error string when no live recorder history is present (e.g. replay playback)
    /// rather than fabricating an empty-history recorder (`P1-27`).
    pub fn capture_match_save(&self, save_name: &str) -> Result<MatchSave, String> {
        let Some(rec) = &self.recorder else {
            return Err(String::from(
                "Cannot save match without live recorder history (unsupported in replay mode)",
            ));
        };
        let cfg = self.world.config();
        let ai_difficulties: Vec<u8> = cfg
            .players
            .iter()
            .map(|slot| {
                if slot.control == PlayerControl::Ai
                    || self.ai_difficulties.contains_key(&slot.id)
                    || self.ai_commander_players.contains(&slot.id)
                {
                    let diff = self
                        .ai_difficulties
                        .get(&slot.id)
                        .copied()
                        .or_else(|| {
                            self.ai_commander_players
                                .iter()
                                .position(|&pid| pid == slot.id)
                                .and_then(|idx| self.ai_commanders.get(idx))
                                .map(AiCommander::difficulty)
                        })
                        .unwrap_or(AiDifficulty::Medium);
                    ai_difficulty_to_code(diff)
                } else {
                    ai_difficulty_to_code(AiDifficulty::Medium)
                }
            })
            .collect();

        let mut save = MatchSave::capture(save_name, rec, &self.world);
        let ai_commander_states: Vec<(PlayerId, Vec<u8>)> = self
            .ai_commanders
            .iter()
            .zip(self.ai_commander_players.iter())
            .filter_map(|(cmdr, &pid)| cmdr.to_state_bytes().ok().map(|blob| (pid, blob)))
            .collect();
        let (pending_commands, pending_respect_fog, seq_cursor) =
            self.collect_pending_save_commands();
        save.view = Some(rw_net::replay::SavedView {
            player: self.input.local_player,
            team: self.input.local_team,
            center: self.input.camera.center,
            zoom: self.input.camera.zoom,
            groups: self.input.control_groups.clone(),
            area_orders: self.input.pending_area_orders.clone(),
            outcome_dismissed: self.outcome_dismissed,
        });
        Ok(save
            .with_ai_difficulties(ai_difficulties)
            .with_shared_control(self.shared_control)
            .with_sandbox(self.mode == GameModeKind::Sandbox)
            .with_sandbox_instant_build(
                self.mode == GameModeKind::Sandbox && self.sandbox.instant_build,
            )
            .with_starting_units(cfg.starting_units)
            .with_revealed_map(cfg.revealed_map)
            .with_pending_commands_and_fog(pending_commands, pending_respect_fog)
            .with_next_sequence(seq_cursor)
            .with_ai_commander_states(ai_commander_states))
    }

    /// Synchronizes desktop visual settings (`always_show_hp`, `show_hp_changes`,
    /// `show_unit_waypoints`) onto the runner for live snapshot overlay injection.
    pub fn sync_visual_settings(
        &mut self,
        always_show_hp: bool,
        show_hp_changes: bool,
        show_unit_waypoints: bool,
    ) {
        self.always_show_hp_bars = always_show_hp;
        self.show_hp_changes = show_hp_changes;
        self.show_unit_waypoints = show_unit_waypoints;
        if !show_hp_changes {
            self.trailing_hp.clear();
        }
    }

    /// Requests a desktop RGBA PNG screenshot capture on the next rendered frame (`Ctrl+Shift+Alt+S`
    /// normal resolution, `Ctrl+Shift+Alt+D` 2x hi-res).
    pub const fn request_screenshot(&mut self, hi_res: bool) {
        self.pending_screenshot = Some(hi_res);
    }

    /// Consumes any pending screenshot request (`Some(false)` normal, `Some(true)` 2x hi-res).
    pub const fn take_screenshot_requested(&mut self) -> Option<bool> {
        self.pending_screenshot.take()
    }

    /// Consumes any pending Host `ReturnToBattleroom` request received over Multiplayer.
    pub const fn take_return_to_battleroom_requested(&mut self) -> bool {
        let was = self.return_to_battleroom_requested;
        self.return_to_battleroom_requested = false;
        was
    }

    /// Synchronizes `SimWorld::is_ai_frozen(team)` into every attached [`AiCommander`]
    /// using [`AiCommander::set_frozen_at`] so repeated samples within a single tick never
    /// double-count frozen stock AI clocks.
    pub fn sync_ai_frozen_flags(&mut self) {
        let tick = self.world.tick();
        for ((commander, &team), &player) in self
            .ai_commanders
            .iter_mut()
            .zip(self.ai_commander_teams.iter())
            .zip(&self.ai_commander_players)
        {
            commander.set_frozen_at(
                tick,
                self.world.is_ai_frozen(team)
                    || self.authority.conceded(player)
                    || self.world.scenario_ai_disabled_for(player),
            );
        }
    }

    /// Returns the accumulated `f64` presentation clock in seconds (`T2-L3`).
    #[must_use]
    pub const fn presentation_time_secs(&self) -> f64 {
        self.presentation_time_secs
    }

    /// Returns `true` if the local commander has already surrendered in this match.
    #[must_use]
    pub const fn is_local_surrendered(&self) -> bool {
        self.local_surrendered
    }

    /// Returns `true` when the local client is read-only across HUD command surfaces
    /// (Replay playback, Observer/Spectator, or post-surrender non-Sandbox play, `P2CU-036`).
    #[must_use]
    pub fn is_local_read_only(&self) -> bool {
        self.mode == GameModeKind::Replay
            || self.is_local_observer()
            || (self.local_surrendered && self.mode != GameModeKind::Sandbox)
    }

    /// Updates local observer override status (e.g. when rejoining an active MP match as spectator).
    pub(crate) const fn set_local_observer(&mut self, observer: bool) {
        self.local_is_observer = observer;
    }

    /// Returns the valid `(min_speed, max_speed)` bounds for the current [`GameModeKind`].
    #[must_use]
    pub const fn game_speed_bounds(&self) -> (f32, f32) {
        match self.mode {
            GameModeKind::Sandbox => (0.1, 5.0),
            GameModeKind::Skirmish => (0.25, 5.0),
            GameModeKind::Replay => (0.25, 64.0),
            GameModeKind::Multiplayer => (1.0, 1.0),
        }
    }

    /// Returns the active simulation speed multiplier for the current mode.
    #[must_use]
    pub fn current_game_speed(&self) -> f32 {
        let (min_s, max_s) = self.game_speed_bounds();
        match self.mode {
            GameModeKind::Replay => self.replay.speed_f32.clamp(min_s, max_s),
            GameModeKind::Skirmish | GameModeKind::Sandbox => {
                self.input.game_speed_multiplier.clamp(min_s, max_s)
            }
            GameModeKind::Multiplayer => 1.0,
        }
    }

    /// Sets the active simulation speed clamped cleanly to the current mode's bounds.
    pub fn set_game_speed(&mut self, speed: f32) -> f32 {
        let (min_s, max_s) = self.game_speed_bounds();
        let clamped = if speed.is_finite() {
            speed.clamp(min_s, max_s)
        } else {
            1.0
        };
        match self.mode {
            GameModeKind::Replay => {
                self.replay.set_speed_f32(clamped);
            }
            GameModeKind::Skirmish | GameModeKind::Sandbox => {
                self.input.game_speed_multiplier = clamped;
            }
            GameModeKind::Multiplayer => {
                self.input.game_speed_multiplier = 1.0;
                return 1.0;
            }
        }
        self.input.toast = Some(TacticalToast {
            text: format!("Game speed: {clamped:.2}x"),
            is_smart_flank: true,
            ttl_secs: 2.0,
        });
        clamped
    }

    /// Steps simulation speed faster using adaptive steps (`0.1x..=5.0x` Sandbox,
    /// `0.25x..=5.0x` Skirmish, `0.25x..=64.0x` Replay, snap-to-`1.0x`).
    pub fn step_game_speed_faster(&mut self) -> f32 {
        if self.mode == GameModeKind::Replay {
            let _ = self.replay.sync_external_u8_speed();
        }
        let (_, max_s) = self.game_speed_bounds();
        let next = rw_step_speed_faster(self.current_game_speed(), max_s);
        self.set_game_speed(next)
    }

    /// Steps simulation speed slower using adaptive steps (`0.1x..=5.0x` Sandbox,
    /// `0.25x..=5.0x` Skirmish, `0.25x..=64.0x` Replay, snap-to-`1.0x`).
    pub fn step_game_speed_slower(&mut self) -> f32 {
        if self.mode == GameModeKind::Replay {
            let _ = self.replay.sync_external_u8_speed();
        }
        let (min_s, _) = self.game_speed_bounds();
        let next = rw_step_speed_slower(self.current_game_speed(), min_s);
        self.set_game_speed(next)
    }

    /// Appends a timestamped entry to the War Log ring buffer (`<= 64` entries), coalescing
    /// nearby matching events (`15`-tile radius, `5 s`
    /// window for build/unit/upgrade/ping or `20 s` window for damage alerts) and recording
    /// `world_pos` into [`Self::notification_jump_history`] when present.
    pub fn push_war_log(
        &mut self,
        kind: WarLogKind,
        text: impl Into<String>,
        world_pos: Option<[f32; 2]>,
    ) {
        let tick = self.world.tick().0;
        let elapsed_secs = tick / u64::from(SIM_TICK_HZ);
        let base_text = text.into();
        let coalesce_window = match kind {
            WarLogKind::BaseDamaged | WarLogKind::UnitDamaged => WAR_LOG_DAMAGE_COALESCE_TICKS,
            _ => WAR_LOG_COALESCE_TICKS,
        };
        if let Some(existing) = self.war_log.iter_mut().rev().find(|entry| {
            kind != WarLogKind::NukeAlert
                && entry.kind == kind
                && entry.base_text == base_text
                && tick.saturating_sub(entry.tick) <= coalesce_window
                && match (entry.world_pos, world_pos) {
                    (Some(a), Some(b)) => {
                        (a[0] - b[0]).hypot(a[1] - b[1]) <= WAR_LOG_COALESCE_RADIUS_TILES
                    }
                    (None, None) => true,
                    _ => false,
                }
        }) {
            existing.count = existing.count.saturating_add(1);
            existing.tick = tick;
            existing.elapsed_secs = elapsed_secs;
            existing.world_pos = world_pos.or(existing.world_pos);
            existing.text = format!("{} (x{})", existing.base_text, existing.count);
        } else {
            if self.war_log.len() >= MAX_WAR_LOG_ENTRIES {
                let _ = self.war_log.pop_front();
            }
            self.war_log.push_back(WarLogEntry {
                tick,
                elapsed_secs,
                kind,
                base_text: base_text.clone(),
                text: base_text,
                count: 1,
                world_pos,
            });
        }
        if let Some(pos) = world_pos {
            self.record_notification_jump(pos);
            self.input.record_tactical_event(pos);
        }
    }

    /// Records `world_pos` at the head of [`Self::notification_jump_history`] for `Ctrl+Space` cycling.
    pub fn record_notification_jump(&mut self, world_pos: [f32; 2]) {
        if let Some(&last) = self.notification_jump_history.last()
            && (last[0] - world_pos[0]).hypot(last[1] - world_pos[1]) <= 4.0
        {
            if let Some(slot) = self.notification_jump_history.last_mut() {
                *slot = world_pos;
            }
            self.notification_jump_cursor = 0;
            return;
        }
        if self.notification_jump_history.len() >= MAX_NOTIFICATION_JUMP_HISTORY {
            self.notification_jump_history.remove(0);
        }
        self.notification_jump_history.push(world_pos);
        self.notification_jump_cursor = 0;
    }

    /// Cycles the camera through recent tactical alert locations (`Ctrl+Space` Go to Notification).
    /// Returns `true` if the camera jumped to a recorded alert coordinate.
    pub fn jump_to_next_notification(&mut self) -> bool {
        let map_w = self.world.map().world_width().to_f32();
        let map_h = self.world.map().world_height().to_f32();
        let len = self.notification_jump_history.len();
        if len == 0 {
            if let Some(pos) = self.input.last_event_world_pos {
                self.input.jump_camera_to(pos, map_w, map_h);
                return true;
            }
            return false;
        }
        let offset = self.notification_jump_cursor % len;
        let idx = len - 1 - offset;
        let pos = self.notification_jump_history[idx];
        self.input.jump_camera_to(pos, map_w, map_h);
        self.notification_jump_cursor = (offset + 1) % len;
        true
    }

    /// Returns `true` when the local player is allowed to emit a tactical ping without tripping
    /// visibility or anti-spam guards (`UI-023`).
    #[must_use]
    pub fn can_emit_tactical_ping(&self) -> bool {
        if self.mode == GameModeKind::Replay || self.is_local_observer() {
            return false;
        }
        if !self.input.show_map_pings_on_battlefield && !self.input.show_map_pings_on_minimap {
            return false;
        }
        let now_tick = self.world.tick().0;
        let recent = self
            .recent_ping_ticks
            .iter()
            .filter(|&&t| now_tick.saturating_sub(t) < PING_RATE_LIMIT_WINDOW_TICKS)
            .count();
        recent < PING_RATE_LIMIT_MAX
    }

    /// Emits a tactical ping of any of the 11 [`TacticalPingKind`]s, broadcasting
    /// deterministically over lockstep (`SimCommand::TeamPing`) and recording a minimap ring & War Log entry.
    ///
    /// Blocked when both Battlefield & Minimap ping displays are disabled in Settings (`UI-023`),
    /// for Replay viewers, Multiplayer Observers, and excessive rapid spam (`> 4` pings within `5 s`).
    pub fn emit_tactical_ping(
        &mut self,
        world_pos: [f32; 2],
        ping_kind: TacticalPingKind,
    ) -> PingDispatchResult {
        if self.mode == GameModeKind::Replay || self.is_local_observer() {
            return PingDispatchResult::BlockedObserverOrReplay;
        }
        if !self.input.show_map_pings_on_battlefield && !self.input.show_map_pings_on_minimap {
            self.input.toast = Some(TacticalToast {
                text: String::from(
                    "Map pings are disabled — enable Battlefield or Minimap Pings in Settings.",
                ),
                is_smart_flank: false,
                ttl_secs: 3.0,
            });
            return PingDispatchResult::BlockedHiddenBySettings;
        }
        let now_tick = self.world.tick().0;
        while let Some(&oldest) = self.recent_ping_ticks.front() {
            if now_tick.saturating_sub(oldest) >= PING_RATE_LIMIT_WINDOW_TICKS {
                let _ = self.recent_ping_ticks.pop_front();
            } else {
                break;
            }
        }
        if self.recent_ping_ticks.len() >= PING_RATE_LIMIT_MAX {
            self.input.toast = Some(TacticalToast {
                text: String::from("Ping rate-limited — wait a moment before pinging again."),
                is_smart_flank: false,
                ttl_secs: 2.0,
            });
            return PingDispatchResult::RateLimited;
        }
        self.recent_ping_ticks.push_back(now_tick);
        let team = self.input.local_team;
        let label = ping_kind.label().to_owned();
        let alert_style = ping_kind.alert_style();
        self.tactical_pings.push(TacticalPing {
            world_pos,
            team,
            ttl_secs: 6.0,
            label: label.clone(),
            ping_kind,
            alert_style,
        });
        if self.tactical_pings.len() > 32 {
            self.tactical_pings.remove(0);
        }
        self.input.pings.push(crate::input::TeamPing {
            world_pos,
            team,
            ttl_secs: 6.0,
            label: label.clone(),
        });
        self.pending_commands.push(SimCommand::TeamPing {
            team,
            player: self.input.local_player,
            point: vec2_from_f32(world_pos),
            kind: ping_kind.to_sim_ping_kind(),
        });
        self.push_war_log(WarLogKind::Ping, format!("Ping ({label})"), Some(world_pos));
        PingDispatchResult::Dispatched
    }

    /// Pushes a styled minimap alert ring (`Base`, `Unit`, `Nuke`, or `Message`) with spatial deduplication.
    pub fn push_minimap_alert(
        &mut self,
        world_pos: [f32; 2],
        team: TeamId,
        alert_style: MinimapAlertStyle,
        label: impl Into<String>,
    ) {
        let already_recent = self.tactical_pings.iter().any(|existing| {
            alert_style != MinimapAlertStyle::Nuke
                && existing.team == team
                && existing.alert_style == alert_style
                && existing.ttl_secs > 3.5
                && (existing.world_pos[0] - world_pos[0])
                    .hypot(existing.world_pos[1] - world_pos[1])
                    <= 6.0
        });
        if already_recent {
            return;
        }
        let ping_kind = match alert_style {
            MinimapAlertStyle::Nuke => TacticalPingKind::Nuke,
            MinimapAlertStyle::Base => TacticalPingKind::Defend,
            MinimapAlertStyle::Unit => TacticalPingKind::Attack,
            MinimapAlertStyle::Message => TacticalPingKind::Normal,
        };
        self.tactical_pings.push(TacticalPing {
            world_pos,
            team,
            ttl_secs: 5.5,
            label: label.into(),
            ping_kind,
            alert_style,
        });
        if self.tactical_pings.len() > 32 {
            self.tactical_pings.remove(0);
        }
    }

    /// Records an incoming remote player chat message, firing the one-time muted-chat
    /// notice when `input.show_player_chat == false`.
    pub fn receive_remote_chat_message(
        &mut self,
        sender: impl Into<String>,
        team: TeamId,
        team_only: bool,
        text: impl Into<String>,
    ) {
        if self.input.show_player_chat {
            self.muted_chat_warning_shown = false;
        } else if !self.muted_chat_warning_shown {
            self.muted_chat_warning_shown = true;
            let notice = String::from(
                "A player sent a chat message, but in-game chat is muted in Settings.",
            );
            self.input.toast = Some(TacticalToast {
                text: notice,
                is_smart_flank: false,
                ttl_secs: 5.0,
            });
        }
        let sender = sender.into();
        let text = text.into();
        self.push_chat_message_typed(sender, team, team_only, text);
    }

    /// Appends a legacy All-chat message to [`Self::chat_messages`] and mirrors to `input.chat_log`.
    pub fn push_chat_message(&mut self, sender: impl Into<String>, text: impl Into<String>) {
        self.push_chat_message_typed(sender, self.input.local_team, false, text);
    }

    /// Appends a channel-scoped (`team_only`) timestamped [`ChatMessage`] to [`Self::chat_messages`]
    /// and mirrors a formatted line into `input.chat_log` for backward-compatible HUD rendering.
    pub fn push_chat_message_typed(
        &mut self,
        sender: impl Into<String>,
        team: TeamId,
        team_only: bool,
        text: impl Into<String>,
    ) {
        let raw_text = text.into();
        let trimmed = raw_text.trim();
        if trimmed.is_empty() {
            return;
        }
        let sender_name = sender.into();
        let elapsed_secs = self.world.tick().0 / u64::from(SIM_TICK_HZ);
        if self.chat_messages.len() >= MAX_CHAT_HISTORY {
            self.chat_messages.remove(0);
        }
        self.chat_messages.push(ChatMessage {
            sender: sender_name.clone(),
            team,
            team_only,
            elapsed_secs,
            text: trimmed.to_owned(),
            ttl_secs: 12.0,
        });
        let legacy_text = if team_only {
            if team == SPECTATOR_CHAT_TEAM {
                format!("[SPEC] {trimmed}")
            } else {
                format!("[TEAM] {trimmed}")
            }
        } else {
            trimmed.to_owned()
        };
        self.input.push_chat_message(sender_name, legacy_text);
    }

    /// Queues an outgoing local chat message (`team_only = true` for Team Chat, `false` for All Chat),
    /// displaying it immediately and relaying over `NetBridge::send_in_game_chat` in Multiplayer.
    ///
    /// Spectator `team_only` messages are tagged with [`SPECTATOR_CHAT_TEAM`] so they stay
    /// private to spectators and never leak into a combatant team's channel.
    pub fn queue_outgoing_chat(&mut self, team_only: bool, text: impl Into<String>) {
        let raw = text.into();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        let sender = self.local_player_callsign();
        let team = if team_only && self.is_local_observer() {
            SPECTATOR_CHAT_TEAM
        } else {
            self.input.local_team
        };
        let lower = trimmed.to_ascii_lowercase();
        if self.mode == GameModeKind::Multiplayer {
            match lower.as_str() {
                "-surrender" => return self.trigger_surrender(),
                "-pause" => return self.toggle_pause(),
                "-unpause" => return self.request_shared_pause(false),
                "-endgame" => {
                    if self.input.local_player == PlayerId(0) {
                        self.endgame_requested = true;
                    } else {
                        self.notice("Only the host can end the game");
                    }
                    return;
                }
                _ => {}
            }
        }
        if matches!(
            lower.as_str(),
            "-share off" | "-share on" | "/share off" | "/share on"
        ) {
            let opt_out = lower.ends_with("off");
            if let Err(reason) = self.set_local_share_control_allowed(!opt_out) {
                self.notice(reason);
            }
            return;
        }
        self.push_chat_message_typed(sender, team, team_only, trimmed);
        if self.mode == GameModeKind::Multiplayer {
            self.pending_outgoing_typed_chats
                .push((team, team_only, trimmed.to_owned()));
        }
    }

    /// Returns `Some(reason)` when the local player cannot toggle personal allied unit sharing (`UI-022`).
    #[must_use]
    pub fn share_control_disabled_reason(&self) -> Option<&'static str> {
        if self.mode == GameModeKind::Replay {
            return Some("Unavailable during replay playback.");
        }
        if self.is_local_observer() {
            return Some("Spectators and observers do not own units.");
        }
        if !self.world.config().shared_control {
            return Some("Shared Control is disabled in match rules.");
        }
        if self.local_surrendered || self.world.has_surrendered(self.input.local_player) {
            return Some("Unavailable after surrendering.");
        }
        None
    }

    /// Returns `true` when allies are currently permitted to command the local player's units (`UI-022`).
    #[must_use]
    pub fn is_local_share_control_allowed(&self) -> bool {
        self.world.config().shared_control
            && !self.world.is_player_share_opt_out(self.input.local_player)
    }

    /// Updates the local player's personal `"Allow allies to control my units"` preference (`UI-022`).
    ///
    /// # Errors
    /// Returns a human-readable disabled reason when shared control cannot be toggled.
    pub fn set_local_share_control_allowed(&mut self, allowed: bool) -> Result<(), &'static str> {
        if let Some(reason) = self.share_control_disabled_reason() {
            return Err(reason);
        }
        let opt_out = !allowed;
        self.enqueue_command(SimCommand::Player {
            player: self.input.local_player,
            command: PlayerCommand::SetShareOptOut { opt_out },
        });
        let notice = if opt_out {
            "Shared unit control opted out (-share off): allies cannot command your units."
        } else {
            "Shared unit control re-enabled (-share on): allies may command your units when Shared Control is active."
        };
        self.push_chat_message_typed("SYSTEM", self.input.local_team, true, notice);
        Ok(())
    }

    /// Derives accurate per-seat status for the Players List from observer, personal concession,
    /// disconnect/AI-takeover, and team elimination state (`UI-034`).
    #[must_use]
    pub fn seat_live_status(&self, slot: &rw_types::PlayerSlot) -> SeatLiveStatus {
        if slot.control == PlayerControl::Observer {
            return SeatLiveStatus::Observing;
        }
        let personal_conceded = (slot.id == self.input.local_player && self.local_surrendered)
            || self.world.has_surrendered(slot.id)
            || self.authority.conceded(slot.id);
        if personal_conceded {
            return SeatLiveStatus::Conceded;
        }
        if self.ai_takeover_players.contains(&slot.id) {
            return SeatLiveStatus::DisconnectedAiTakeover;
        }
        if self.disconnected_players.contains(&slot.id) {
            return SeatLiveStatus::Disconnected;
        }
        if self.world.is_team_eliminated(slot.team) {
            return SeatLiveStatus::Defeated;
        }
        SeatLiveStatus::Active
    }

    /// Returns `true` when the post-match/personal-defeat Results screen must redact enemy teams
    /// and players under the same live Fog-of-War policy as the live leaderboard (`UI-002`).
    /// Once the match concludes with a final winner or draw, full results unlock.
    #[must_use]
    pub fn should_redact_outcome_enemies(&self) -> bool {
        if self.world.is_match_over()
            || self.world.is_defeat()
            || matches!(
                self.match_outcome,
                Some(
                    MatchOutcome::Victory { .. }
                        | MatchOutcome::Draw
                        | MatchOutcome::Defeat {
                            winner_team: Some(_)
                        }
                )
            )
        {
            return false;
        }
        self.is_leaderboard_fow_redacted()
    }

    /// Returns viewer-filtered summary rows paired with their authoritative [`PlayerId`] (when
    /// per-player stats are available) for the Results screen (`UI-001`, `UI-002`, `P4CU-005`),
    /// always excluding neutral (`TeamId(255)`) and redacting enemy rows while live fogged play
    /// continues without observer reveal. Complete internal records remain untouched.
    #[must_use]
    pub fn visible_outcome_rows_with_players(&self) -> Vec<(Option<PlayerId>, &TeamMatchStats)> {
        let redact = self.should_redact_outcome_enemies();
        let viewer = self.active_viewer_team();
        let all_rows: Vec<(Option<PlayerId>, &TeamMatchStats)> =
            self.result_summary.as_ref().map_or_else(
                || {
                    if self.player_stats.is_empty() {
                        self.ordered_team_stats()
                            .into_iter()
                            .map(|st| (None, st))
                            .collect()
                    } else {
                        self.player_stats
                            .iter()
                            .map(|(&pid, st)| (Some(pid), st))
                            .collect()
                    }
                },
                |s| {
                    if s.players.is_empty() {
                        s.teams.values().map(|st| (None, st)).collect()
                    } else {
                        s.players.iter().map(|(&pid, st)| (Some(pid), st)).collect()
                    }
                },
            );
        all_rows
            .into_iter()
            .filter(|(_, st)| {
                !crate::theme::is_neutral_team(st.team) && (!redact || st.team == viewer)
            })
            .collect()
    }

    /// Returns viewer-filtered summary rows for the Results screen (`UI-001`, `UI-002`),
    /// always excluding neutral (`TeamId(255)`) and redacting enemy rows while live fogged play
    /// continues without observer reveal. Complete internal records remain untouched.
    #[must_use]
    pub fn visible_outcome_rows(&self) -> Vec<&TeamMatchStats> {
        self.visible_outcome_rows_with_players()
            .into_iter()
            .map(|(_, st)| st)
            .collect()
    }

    /// Returns `true` when the live in-game Leaderboard must redact enemy teams to prevent a
    /// Fog-of-War information cheat (`V08`: stays redacted after personal surrender in an active
    /// fogged team match while an ally remains alive).
    #[must_use]
    pub fn is_leaderboard_fow_redacted(&self) -> bool {
        !self.is_observer_reveal_all() && self.world.config().effective_fog_mode() != FogMode::None
    }

    /// Computes live ranked rows for the in-game Leaderboard widget.
    ///
    /// In active Fog-of-War matches (`is_leaderboard_fow_redacted() == true`), strictly filters out
    /// enemy teams so hidden enemy credits, income, army value, and building value never leak!
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn leaderboard_rows(
        &self,
        metric: LeaderboardMetric,
        group_by_team: bool,
    ) -> Vec<LeaderboardRow> {
        if metric == LeaderboardMetric::None {
            return Vec::new();
        }
        let redact_enemies = self.is_leaderboard_fow_redacted();
        let viewer_team = self.active_viewer_team();
        let team_metrics = self.compute_current_team_metrics();
        let select_val = |m: TeamTimelineMetrics| -> i64 {
            match metric {
                LeaderboardMetric::None => 0,
                LeaderboardMetric::Income => {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        m.income_per_sec.round() as i64
                    }
                }
                LeaderboardMetric::ArmyValue => i64::try_from(m.army_value).unwrap_or(i64::MAX),
                LeaderboardMetric::BuildingValue => {
                    i64::try_from(m.building_value).unwrap_or(i64::MAX)
                }
                LeaderboardMetric::TotalValue => i64::try_from(m.total_value).unwrap_or(i64::MAX),
                LeaderboardMetric::Credits => m.credits,
            }
        };

        let mut rows = Vec::new();
        let cfg = self.world.config();

        if group_by_team {
            let mut team_names: BTreeMap<TeamId, Vec<String>> = BTreeMap::new();
            for slot in &cfg.players {
                if slot.control == PlayerControl::Observer {
                    continue;
                }
                if redact_enemies && slot.team != viewer_team {
                    continue;
                }
                if self.mode == GameModeKind::Sandbox
                    && slot.team != self.sandbox.active_team
                    && slot.team != self.input.local_team
                    && slot.team.0 >= 2
                    && team_metrics
                        .get(&slot.team)
                        .is_none_or(|m| m.total_value == 0)
                {
                    continue;
                }
                team_names
                    .entry(slot.team)
                    .or_default()
                    .push(slot.name.clone());
            }
            for (team, metrics) in &team_metrics {
                if redact_enemies && *team != viewer_team {
                    continue;
                }
                if self.mode == GameModeKind::Sandbox
                    && *team != self.sandbox.active_team
                    && *team != self.input.local_team
                    && team.0 >= 2
                    && metrics.total_value == 0
                {
                    continue;
                }
                let label = match team_names.get(team) {
                    Some(names) if names.len() == 1 => names[0].clone(),
                    Some(names) if !names.is_empty() => {
                        format!("Team {} ({})", team.0 + 1, names.join(" + "))
                    }
                    _ => format!("Team {}", team.0 + 1),
                };
                rows.push(LeaderboardRow {
                    team: *team,
                    label,
                    color_index: cfg.team_color_index(*team),
                    value: select_val(*metrics),
                    metrics: *metrics,
                    eliminated: self.world.is_team_eliminated(*team),
                });
            }
        } else {
            let player_metrics = self.compute_current_player_metrics();
            for slot in &cfg.players {
                if slot.control == PlayerControl::Observer {
                    continue;
                }
                if redact_enemies && slot.team != viewer_team {
                    continue;
                }
                let team_m = team_metrics.get(&slot.team).copied().unwrap_or_default();
                if self.mode == GameModeKind::Sandbox
                    && slot.team != self.sandbox.active_team
                    && slot.team != self.input.local_team
                    && slot.team.0 >= 2
                    && team_m.total_value == 0
                {
                    continue;
                }
                let metrics = player_metrics.get(&slot.id).copied().unwrap_or(team_m);
                rows.push(LeaderboardRow {
                    team: slot.team,
                    label: slot.name.clone(),
                    color_index: slot.color_index,
                    value: select_val(metrics),
                    metrics,
                    eliminated: self.world.is_team_eliminated(slot.team),
                });
            }
        }

        rows.sort_by(|a, b| {
            b.value
                .cmp(&a.value)
                .then_with(|| a.team.0.cmp(&b.team.0))
                .then_with(|| a.label.cmp(&b.label))
        });
        rows
    }

    /// Sandbox helper: kills all units within `radius` tiles of `pos` (with normal death VFX/nukes).
    pub fn sandbox_kill_at(&mut self, pos: [f32; 2], radius: f32) {
        self.enqueue_command(SimCommand::SandboxKillAt {
            pos: vec2_from_f32(pos),
            radius: vec2_from_f32([radius.max(0.0), 0.0]).x,
        });
    }

    /// Sandbox helper: silently deletes all units within `radius` tiles of `pos` (no explosions/wrecks).
    pub fn sandbox_delete_at(&mut self, pos: [f32; 2], radius: f32) {
        self.enqueue_command(SimCommand::SandboxDeleteAt {
            pos: vec2_from_f32(pos),
            radius: vec2_from_f32([radius.max(0.0), 0.0]).x,
        });
    }

    /// Sandbox helper: clones the unit nearest `pos` `count` times for the same team.
    pub fn sandbox_clone_at(&mut self, pos: [f32; 2], count: u16) {
        self.enqueue_command(SimCommand::SandboxCloneAt {
            pos: vec2_from_f32(pos),
            count: count.max(1),
        });
    }

    /// Sandbox helper: instantly finishes construction, upgrades, and production queues within `radius`.
    pub fn sandbox_finish_queue_at(&mut self, pos: [f32; 2], radius: f32) {
        self.enqueue_command(SimCommand::SandboxFinishQueueAt {
            pos: vec2_from_f32(pos),
            radius: vec2_from_f32([radius.max(0.0), 0.0]).x,
        });
    }

    /// Sandbox helper: immediately detonates a tactical nuke at `pos` attributed to `team`.
    pub fn sandbox_drop_nuke(&mut self, pos: [f32; 2], team: TeamId) {
        self.enqueue_command(SimCommand::SandboxDropNuke {
            pos: vec2_from_f32(pos),
            team,
        });
    }

    /// Sandbox helper: toggles god-mode invincibility for `team` (`None` = all teams).
    pub fn sandbox_set_invincible(&mut self, team: Option<TeamId>, enabled: bool) {
        self.enqueue_command(SimCommand::SandboxSetInvincible { team, enabled });
    }

    /// Sandbox helper: freezes AI execution for `team` (`None` = all teams) for `ticks` (`0` = unfreeze).
    pub fn sandbox_set_freeze_ai(&mut self, team: Option<TeamId>, ticks: u32) {
        self.enqueue_command(SimCommand::SandboxSetFreezeAi { team, ticks });
    }

    /// Sandbox helper: transfers all units within `radius` tiles of `pos` to `new_team`.
    pub fn sandbox_set_unit_team_at(&mut self, pos: [f32; 2], radius: f32, new_team: TeamId) {
        self.enqueue_command(SimCommand::SandboxSetUnitTeamAt {
            pos: vec2_from_f32(pos),
            radius: vec2_from_f32([radius.max(0.0), 0.0]).x,
            new_team,
        });
    }

    /// Queues an install, upgrade, or reclaim operation on a Modular Spider mounting slot (`0..6`).
    pub fn queue_modular_slot_action(
        &mut self,
        spider: UnitId,
        slot_index: u8,
        action: ModularSlotAction,
    ) {
        let team = self
            .world
            .unit(spider)
            .map_or(self.input.local_team, |u| u.team);
        self.enqueue_command(SimCommand::ModularSlotAction {
            team,
            spider,
            slot_index,
            action,
        });
    }

    fn unit_credit_value(&self, u: &rw_sim::UnitState) -> u64 {
        let base = self.world.unit_profile(u.unit_type).declared_price();
        let mut total = u64::try_from(base).unwrap_or(0);
        for slot in &u.modular_slots {
            if slot.is_occupied() {
                let scost = u64::try_from(slot.paid_cost.max(slot.kind.cost()).max(0)).unwrap_or(0);
                total = total.saturating_add(scost);
            }
        }
        total
    }

    fn compute_current_team_metrics(&self) -> BTreeMap<TeamId, TeamTimelineMetrics> {
        let mut teams: BTreeMap<TeamId, TeamTimelineMetrics> = BTreeMap::new();
        for slot in &self.world.config().players {
            if slot.control != PlayerControl::Observer {
                teams.entry(slot.team).or_default();
            }
        }
        for &team in self.team_stats.keys() {
            teams.entry(team).or_default();
        }
        for u in self.world.units().dense_slice() {
            if crate::theme::is_neutral_team(u.team) || crate::theme::is_neutral_player(u.owner) {
                continue;
            }
            let val = self.unit_credit_value(u);
            let entry = teams.entry(u.team).or_default();
            if u.is_structure {
                entry.building_value = entry.building_value.saturating_add(val);
            } else {
                entry.army_value = entry.army_value.saturating_add(val);
            }
        }
        for (&team, entry) in &mut teams {
            entry.total_value = entry.army_value.saturating_add(entry.building_value);
            #[allow(clippy::cast_precision_loss)]
            {
                entry.income_per_sec = self.world.team_income_per_sec(team) as f32;
            }
            entry.credits = i64::from(self.world.team_credits(team));
        }
        teams
    }

    /// Computes current per-player valuation & passive income metrics (separating allied players
    /// on the same [`TeamId`] by owned units, structures, and income generators).
    #[must_use]
    pub fn compute_current_player_metrics(&self) -> BTreeMap<PlayerId, TeamTimelineMetrics> {
        let cfg = self.world.config();
        let mut players: BTreeMap<PlayerId, TeamTimelineMetrics> = BTreeMap::new();
        for slot in &cfg.players {
            if slot.control != PlayerControl::Observer {
                players.entry(slot.id).or_default();
            }
        }
        for u in self.world.units().dense_slice() {
            if crate::theme::is_neutral_team(u.team) || crate::theme::is_neutral_player(u.owner) {
                continue;
            }
            let val = self.unit_credit_value(u);
            let entry = players.entry(u.owner).or_default();
            if u.is_structure {
                entry.building_value = entry.building_value.saturating_add(val);
            } else {
                entry.army_value = entry.army_value.saturating_add(val);
            }
        }
        for (&pid, entry) in &mut players {
            entry.total_value = entry.army_value.saturating_add(entry.building_value);
            #[allow(clippy::cast_precision_loss)]
            {
                entry.income_per_sec = self.world.player_income_per_sec(pid) as f32;
            }
            entry.credits = i64::from(self.world.player_credits(pid));
        }
        players
    }

    /// Returns the per-player timeline series synchronized 1:1 with [`Self::timeline_samples`].
    #[must_use]
    pub fn player_timeline_samples(&self) -> &[PlayerTimelineSample] {
        &self.player_timeline_samples
    }

    /// Returns per-player valuation metrics at timeline sample index `sample_idx`, if present.
    #[must_use]
    pub fn timeline_player_metrics_at(
        &self,
        sample_idx: usize,
    ) -> Option<&BTreeMap<PlayerId, TeamTimelineMetrics>> {
        self.player_timeline_samples
            .get(sample_idx)
            .map(|s| &s.players)
    }

    /// Returns sorted distinct [`PlayerId`]s recorded across [`Self::player_timeline_samples`].
    #[must_use]
    pub fn timeline_player_ids(&self) -> Vec<PlayerId> {
        let mut ids: Vec<PlayerId> = self
            .player_timeline_samples
            .iter()
            .flat_map(|s| s.players.keys().copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    fn record_timeline_sample_now(&mut self) {
        let tick = self.world.tick().0;
        #[allow(clippy::cast_precision_loss)]
        let elapsed_secs = tick as f32 / (SIM_TICK_HZ as f32);
        let teams = self.compute_current_team_metrics();
        let players = self.compute_current_player_metrics();
        if let Some(last) = self.timeline_samples.last_mut()
            && last.tick == tick
        {
            last.elapsed_secs = elapsed_secs;
            last.teams = teams;
            if let Some(last_p) = self.player_timeline_samples.last_mut()
                && last_p.tick == tick
            {
                last_p.elapsed_secs = elapsed_secs;
                last_p.players = players;
            }
            return;
        }
        if self.timeline_samples.len() >= MAX_TIMELINE_SAMPLES {
            // Preserve tick 0 + evenly decimated historical samples so len stays strictly <= 720.
            let mut compacted = Vec::with_capacity(MAX_TIMELINE_SAMPLES / 2 + 2);
            for (idx, sample) in self.timeline_samples.drain(..).enumerate() {
                if idx == 0 || idx % 2 == 0 {
                    compacted.push(sample);
                }
            }
            self.timeline_samples = compacted;

            let mut compacted_players = Vec::with_capacity(MAX_TIMELINE_SAMPLES / 2 + 2);
            for (idx, sample) in self.player_timeline_samples.drain(..).enumerate() {
                if idx == 0 || idx % 2 == 0 {
                    compacted_players.push(sample);
                }
            }
            self.player_timeline_samples = compacted_players;
        }
        self.timeline_samples.push(MatchTimelineSample {
            tick,
            elapsed_secs,
            teams,
        });
        self.player_timeline_samples.push(PlayerTimelineSample {
            tick,
            elapsed_secs,
            players,
        });
    }

    fn update_trailing_hp(&mut self, dt_secs: f32) {
        let step_decay = (dt_secs.max(0.0)) / TRAILING_HP_DECAY_SECS;
        let mut visible_ids = BTreeSet::new();
        for u in self.world.units().dense_slice() {
            // P2CU-083: Strictly track only currently visible units so hidden enemy damage under
            // fog never leaks a trailing HP bar when the unit later enters vision.
            if self.effective_unit_visibility(u.id) != rw_sim::UnitVisibility::Visible {
                continue;
            }
            visible_ids.insert(u.id);
            #[allow(clippy::cast_precision_loss)]
            let max_hp = u.max_hp.max(1) as f32;
            #[allow(clippy::cast_precision_loss)]
            let curr_frac = (u.hp.max(0) as f32 / max_hp).clamp(0.0, 1.0);
            let prev_frac = self
                .prev_hp_frac
                .insert(u.id, curr_frac)
                .unwrap_or(curr_frac);
            if !self.show_hp_changes {
                continue;
            }
            if curr_frac < prev_frac - 1e-4 {
                let trail = self
                    .trailing_hp
                    .get(&u.id)
                    .copied()
                    .unwrap_or(prev_frac)
                    .max(prev_frac);
                self.trailing_hp.insert(u.id, trail);
            } else if let Some(trail) = self.trailing_hp.get_mut(&u.id) {
                let next = (*trail - step_decay).max(curr_frac);
                if next <= curr_frac + 1e-3 {
                    self.trailing_hp.remove(&u.id);
                } else {
                    *trail = next;
                }
            }
        }
        self.prev_hp_frac.retain(|id, _| visible_ids.contains(id));
        if self.show_hp_changes {
            self.trailing_hp.retain(|id, _| visible_ids.contains(id));
        } else {
            self.trailing_hp.clear();
        }
    }

    fn is_unit_type_experimental(&self, unit_type: UnitTypeId) -> bool {
        let profile = self.world.unit_profile(unit_type);
        !profile.is_structure
            && self
                .world
                .registry()
                .unit(unit_type)
                .is_some_and(is_experimental)
    }

    fn is_pos_visible_for(
        &self,
        viewer_team: TeamId,
        viewer_player: Option<PlayerId>,
        shroud_disabled: bool,
        pos: Vec2Fx,
    ) -> bool {
        if shroud_disabled {
            return true;
        }
        let tile = self.world.map().world_to_tile(pos);
        if !self.world.shares_fog_with_allies()
            && let Some(vp) = viewer_player
        {
            return self.world.player_fog_tile_state(vp, tile) == FogState::Visible;
        }
        self.world.fog().tile_state(viewer_team, tile) == FogState::Visible
    }

    #[allow(clippy::too_many_arguments)]
    fn is_stealth_audible_for(
        &self,
        viewer_team: TeamId,
        viewer_player: Option<PlayerId>,
        observer_reveal_all: bool,
        shroud_disabled: bool,
        actor_team: TeamId,
        actor_owner: Option<PlayerId>,
        actor_stealth: bool,
        pos: Vec2Fx,
    ) -> bool {
        if observer_reveal_all {
            return true;
        }
        let isolated_player = (!self.world.shares_fog_with_allies())
            .then_some(viewer_player)
            .flatten();
        if let Some(vp) = isolated_player {
            if actor_owner == Some(vp) {
                return true;
            }
            if actor_stealth {
                return crate::snapshot_bridge::is_tile_stealth_detected_for_player(
                    &self.world,
                    viewer_team,
                    vp,
                    pos,
                );
            }
            return self.is_pos_visible_for(viewer_team, Some(vp), shroud_disabled, pos);
        }
        if actor_team == viewer_team {
            return true;
        }
        if actor_stealth {
            let tile = self.world.map().world_to_tile(pos);
            return self.world.fog().is_tile_stealth_detected(viewer_team, tile);
        }
        self.is_pos_visible_for(viewer_team, None, shroud_disabled, pos)
    }

    /// Resets lockstep turn tracking and drops any in-flight async `MicroAssist` threads after
    /// an authoritative Host resync or peer drop so stale pre-resync orders can never fire!
    pub fn clear_lockstep_resync_state(&mut self) {
        self.last_sent_lockstep_tick = None;
        self.accumulator_secs = 0.0;
        self.lockstep_wait_since = None;
        self.lockstep_waiting_peer_labels.clear();
        self.cancel_inflight_async_micro();
    }

    fn push_pending_micro_snap(&mut self, snap: rw_sim::WorldRenderSnapshot) {
        const MAX_PENDING_MICRO_SNAPS: usize = 8;
        if self.pending_micro_snaps.len() >= MAX_PENDING_MICRO_SNAPS {
            let _ = self.pending_micro_snaps.pop_front();
        }
        self.pending_micro_snaps.push_back(snap);
    }

    pub(crate) fn cancel_inflight_async_micro(&mut self) {
        let micro_was_inflight = self.micro_bg_rx.take().is_some();
        self.pending_micro_snaps.clear();
        if micro_was_inflight
            && self.micro_assist.is_none()
            && !self.is_menu_background
            && self.mode != GameModeKind::Replay
            && !self.is_local_observer()
        {
            let micro = MicroAssist::new(self.input.local_team, self.micro_assist_enabled)
                .with_owner(self.input.local_player);
            self.micro_assist = Some(micro);
        }
    }

    fn apply_disconnect_if_pending(
        &mut self,
        net_bridge: &mut NetBridge,
        audio: &mut SynthAudioEngine,
        check_connection_loss: bool,
    ) -> bool {
        let has_priority_banner = self
            .mp_disconnect_banner
            .as_deref()
            .is_some_and(|b| b.starts_with("Desync detected"));
        let disconnect_reason = net_bridge.take_disconnect_reason().or_else(|| {
            (check_connection_loss
                && self.was_p2p_connected
                && !net_bridge.is_p2p_connected()
                && !has_priority_banner)
                .then(|| String::from("REMOTE PEER DISCONNECTED — P2P lockstep paused."))
        });
        let Some(reason) = disconnect_reason else {
            return false;
        };
        if !has_priority_banner {
            self.mp_disconnect_banner = Some(reason.clone());
            self.input.toast = Some(TacticalToast {
                text: reason,
                is_smart_flank: false,
                ttl_secs: 10.0,
            });
            audio.trigger(SfxCue::ErrorAlert);
        }
        self.paused = true;
        self.lockstep_wait_since = None;
        self.lockstep_waiting_peer_labels.clear();
        self.can_reconnect_mp =
            self.mode == GameModeKind::Multiplayer && net_bridge.can_reconnect_mid_match();
        self.can_drop_offline_mp =
            net_bridge.is_host && !net_bridge.offline_roster_players().is_empty();
        net_bridge.update_surrender(&self.world);
        self.surrender_prompt = net_bridge.surrender_prompt();
        true
    }

    fn apply_desync_report(&mut self, report: &DesyncReport, audio: &mut SynthAudioEngine) {
        let banner = format_desync_diagnostic(report);
        self.mp_disconnect_banner = Some(banner.clone());
        self.input.toast = Some(TacticalToast {
            text: banner,
            is_smart_flank: false,
            ttl_secs: 12.0,
        });
        audio.trigger(SfxCue::ErrorAlert);
        self.paused = true;
        self.lockstep_wait_since = None;
        self.lockstep_waiting_peer_labels.clear();
    }

    /// Marks whether this match has an active P2P peer connection (used after Host drops last offline peer).
    pub fn set_was_p2p_connected(&mut self, connected: bool) {
        self.was_p2p_connected = connected;
    }

    fn notice(&mut self, message: &str) {
        self.input.toast = Some(TacticalToast {
            text: message.to_owned(),
            is_smart_flank: false,
            ttl_secs: 3.5,
        });
    }

    /// Describes the actual state of the clock while the local menu is visible.
    #[must_use]
    pub fn menu_title(&self) -> &'static str {
        if self.mode == GameModeKind::Multiplayer
            && (self.mp_disconnect_banner.is_some() || self.waiting_for_peer_label().is_some())
        {
            "Waiting for Player..."
        } else if self.clock_paused() {
            "Game Paused"
        } else {
            "Match Menu"
        }
    }

    /// True only for an intentional pause, independently of a network stall.
    #[must_use]
    pub fn clock_paused(&self) -> bool {
        if self.start_error.is_some() {
            return true;
        }
        match self.mode {
            GameModeKind::Replay => self.replay.paused,
            GameModeKind::Multiplayer => {
                self.shared_pause_at.is_some_and(|t| self.world.tick() >= t)
            }
            _ => self.paused,
        }
    }

    fn request_shared_pause(&mut self, paused: bool) {
        if self.input.local_player == PlayerId(0) {
            self.pause_request = Some(paused);
        } else {
            self.notice("Only the host can change pause state");
        }
    }

    /// Handles the keyboard and HUD pause controls through the same permission check.
    pub fn toggle_pause(&mut self) {
        if self.start_error.is_some() {
            return;
        }
        match self.mode {
            GameModeKind::Replay => self.replay.toggle_pause(),
            GameModeKind::Multiplayer => self.request_shared_pause(
                !self.pause_request.unwrap_or(self.shared_pause_at.is_some()),
            ),
            _ => {
                self.paused = !self.paused;
                self.notice(if self.paused {
                    "Match paused (orders remain queueable)"
                } else {
                    "Match resumed"
                });
            }
        }
    }

    fn sync_match_controls(&mut self, net: &mut NetBridge) {
        if std::mem::take(&mut self.endgame_requested) && net.is_host && net.match_active {
            net.send_return_to_battleroom();
        }
        if let Some(paused) = self.pause_request.take()
            && let Err(reason) = net.set_shared_pause(paused, self.world.tick())
        {
            self.notice(reason);
        }
        if std::mem::take(&mut self.surrender_requested) && !net.vote_surrender() {
            self.notice("Cannot surrender before launch or as a spectator");
        }
        net.update_surrender(&self.world);
        self.surrender_prompt = net.surrender_prompt();
        self.shared_pause_at = net.pause_at();
        if self.clock_paused() {
            self.lockstep_wait_since = None;
            self.accumulator_secs = 0.0;
        }
    }

    /// Sends the counters that cannot be reconstructed from current unit balances alone.
    pub(crate) fn send_resync_stats(&self, net: &NetBridge) {
        net.send_statistics(
            self.world.tick(),
            self.result_summary.as_ref().map(|s| s.tick),
            &self.team_stats,
            &self.player_stats,
        );
    }

    pub(crate) fn restore_resync_stats(&mut self, net: &mut NetBridge) {
        if let Some(rw_net::NetMessage::MatchStatistics {
            tick,
            result,
            teams,
            players,
        }) = net.take_statistics()
            && tick == self.world.tick()
        {
            self.team_stats = teams;
            self.player_stats = players;
            if let Some(result_tick) = result {
                self.detect_outcome();
                self.freeze_result(result_tick);
            }
        }
    }

    /// In multiplayer only the host may turn a vote into a recorded surrender.
    pub fn trigger_surrender(&mut self) {
        if self.is_local_observer()
            || self.local_surrendered
            || self.match_outcome.is_some()
            || self.mode == GameModeKind::Replay
        {
            return;
        }
        if self.mode == GameModeKind::Multiplayer {
            self.surrender_requested = true;
            self.input.show_pause_menu = false;
            return;
        }
        self.input.show_pause_menu = false;
        self.input.show_in_game_settings = false;
        self.input.show_keybinds_overlay = false;
        self.pending_commands.push(SimCommand::Player {
            player: self.input.local_player,
            command: PlayerCommand::Surrender,
        });
        // A local game has no transport barrier. Execute the confirmed command
        // even when the modal paused the clock, then show that step's result.
        self.step_single_tick(self.curr_snapshot.quality);
    }

    /// Explicitly sets a terminal [`MatchOutcome`] (for Victory/Defeat stats display & tests).
    pub fn force_match_outcome(&mut self, outcome: MatchOutcome) {
        self.input.show_pause_menu = false;
        self.input.show_in_game_settings = false;
        self.input.show_keybinds_overlay = false;
        self.match_outcome = Some(outcome);
        self.freeze_result(self.world.tick());
        self.outcome_dismissed = false;
        self.record_timeline_sample_now();
    }

    /// Advances the decoupled `60 Hz` accumulator by wall-clock `dt_secs` and updates interpolation.
    pub fn advance(
        &mut self,
        dt_secs: f64,
        quality: RenderQuality,
        path_bridge: &mut SmartPathBridge,
        audio: &mut SynthAudioEngine,
    ) {
        self.advance_with_net(dt_secs, quality, path_bridge, audio, None);
    }

    /// Advances the decoupled `60 Hz` simulation with full live wiring:
    /// - Deterministic Loop 4 `SmartPathAdvisor` refinement polling
    /// - Live `AiCommander` (Loops 1–3) + Loop 5 `MicroAssist`
    /// - Live `ClientModSink` (`LuauRuntime`) hooks via `SimWorld::step_with_hooks`
    /// - Optional live `NetBridge` QUIC `LockstepSession` turn exchange in Multiplayer mode
    /// - Procedural cyberpunk synth SFX triggered from live combat `TickEvents`
    #[allow(clippy::too_many_lines)]
    pub fn advance_with_net(
        &mut self,
        dt_secs: f64,
        quality: RenderQuality,
        path_bridge: &mut SmartPathBridge,
        audio: &mut SynthAudioEngine,
        mut net: Option<&mut NetBridge>,
    ) {
        let clamped_dt = dt_secs.clamp(0.0, 0.1);
        if clamped_dt > 0.0 {
            #[allow(clippy::cast_possible_truncation)]
            let instant_fps = (1.0 / clamped_dt) as f32;
            self.perf.fps = self.perf.fps * 0.9 + instant_fps * 0.1;
        }
        #[allow(clippy::cast_possible_truncation)]
        let dt_f32 = clamped_dt as f32;
        self.presentation_time_secs += clamped_dt;
        #[allow(clippy::cast_possible_truncation)]
        {
            self.time_secs = (self.presentation_time_secs % 3_600.0) as f32;
        }
        self.input.set_observer_override(self.is_local_observer());
        self.input.tick_timers(dt_f32);
        for ping in &mut self.tactical_pings {
            ping.ttl_secs -= dt_f32;
        }
        self.tactical_pings.retain(|p| p.ttl_secs > 0.0);
        for msg in &mut self.chat_messages {
            if msg.ttl_secs > 0.0 {
                msg.ttl_secs = (msg.ttl_secs - dt_f32).max(0.0);
            }
        }
        self.update_trailing_hp(dt_f32);

        // Drain any completed non-blocking background Loop 5 MicroAssist sweep
        if let Some(rx) = &self.micro_bg_rx {
            match rx.try_recv() {
                Ok((mut micro, cmds, toasts)) => {
                    micro.set_enabled(self.micro_assist_enabled);
                    micro.set_perspective(self.input.local_team, Some(self.input.local_player));
                    for missed in std::mem::take(&mut self.pending_micro_snaps) {
                        micro.observe_damage_tick(&missed);
                    }
                    self.micro_assist = Some(micro);
                    // SA026/AIY020 & SA027/AIY021: Only accept async MicroAssist retreats if
                    // Auto-Micro is still enabled, AND revalidate every unit against live world
                    // state so stale retreats never overwrite newer player or ForcedDirect orders.
                    if self.micro_assist_enabled && !self.local_surrendered {
                        let validated: Vec<SimCommand> = cmds
                            .into_iter()
                            .filter_map(|cmd| self.revalidate_micro_command(cmd))
                            .collect();
                        if !validated.is_empty() {
                            self.enqueue_commands(validated);
                            if let Some(toast) = toasts.into_iter().last() {
                                self.input.toast = Some(toast);
                            }
                        }
                    }
                    self.micro_bg_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.micro_bg_rx = None;
                    self.pending_micro_snaps.clear();
                    // AIY019: Recover cleanly on worker disconnect by re-instantiating MicroAssist.
                    if self.micro_assist.is_none() {
                        self.micro_assist = Some(
                            MicroAssist::new(self.input.local_team, self.micro_assist_enabled)
                                .with_owner(self.input.local_player),
                        );
                    }
                }
            }
        }

        // RC3267: Discard stale pre-resync SmartPathBridge advice before draining refinements.
        if self.path_bridge_needs_reset {
            path_bridge.reset_for_new_match();
            self.path_bridge_needs_reset = false;
        }
        // Poll Loop 4 SmartPathAdvisor refinements cleanly on every frame (0 ms UI hitch!),
        // strictly fencing away any stale refinement superseded by `force_direct` / `Stop` / newer order!
        for refined in path_bridge.poll_async_refinements() {
            let order_id = refined.order_id;
            let ref_units: Vec<UnitId> = match &refined.cmd {
                SimCommand::RefineRoute { units, .. } => units.clone(),
                _ => Vec::new(),
            };
            if self.input.is_order_stale_for_units(order_id, &ref_units) {
                let _ = path_bridge.take_order_meta(order_id);
                continue;
            }
            let fallback_unit_info = ref_units
                .first()
                .and_then(|&id| self.world.unit(id))
                .map(|u| (u.pos, u.move_domain));
            let (origin, destination, domain) =
                path_bridge.take_order_meta(order_id).unwrap_or_else(|| {
                    let fallback_origin = fallback_unit_info
                        .map(|(p, _)| p)
                        .or_else(|| refined.ghost_waypoints.first().copied())
                        .unwrap_or(Vec2Fx::ZERO);
                    let fallback_dest = refined
                        .ghost_waypoints
                        .last()
                        .copied()
                        .unwrap_or(fallback_origin);
                    let fallback_domain = fallback_unit_info.map_or(MoveDomain::Land, |(_, d)| d);
                    (fallback_origin, fallback_dest, fallback_domain)
                });
            let smart = path_bridge.convert_async_refinement(refined, origin, destination, domain);
            if self.local_surrendered
                || !ref_units.iter().any(|&id| {
                    self.world
                        .unit(id)
                        .is_some_and(|u| self.input.belongs_to_local_control(&self.world, u))
                })
            {
                continue;
            }
            for cmd in std::iter::once(smart.command).chain(smart.formation_cmd) {
                if let Some(command) = sim_cmd_to_lockstep_player_cmd(cmd) {
                    self.pending_commands.push(SimCommand::Player {
                        player: self.input.local_player,
                        command,
                    });
                }
            }
            self.input.track_ghost_route_units(order_id, ref_units);
            self.input.push_ghost_route(TimedGhostRoute {
                order_id,
                route: smart.ghost_route,
                ttl_secs: 4.0,
            });
            self.input.toast = Some(TacticalToast {
                text: format!("{} (conf {:.2})", smart.tooltip, smart.confidence),
                is_smart_flank: true,
                ttl_secs: 3.5,
            });
            audio.trigger(SfxCue::SmartFlankChime);
        }

        // Sync Loop 5 MicroAssist runtime toggle and local owner with live HUD/Settings config.
        // SA027/AIY021: Disabling Auto-Micro discards in-flight worker sweeps and unapplied
        // automatic Retreat commands immediately (even while paused).
        let was_micro_enabled = self.micro_assist_enabled;
        self.micro_assist_enabled = path_bridge.enable_offscreen_self_preservation;
        if was_micro_enabled && !self.micro_assist_enabled {
            if self.micro_bg_rx.take().is_some() && self.micro_assist.is_none() {
                self.micro_assist = Some(
                    MicroAssist::new(self.input.local_team, false)
                        .with_owner(self.input.local_player),
                );
            }
            self.pending_micro_snaps.clear();
            self.pending_commands.retain(|cmd| {
                !matches!(
                    cmd,
                    SimCommand::MoveSquad {
                        policy: rw_types::RoutePolicy::Retreat,
                        ..
                    } | SimCommand::Player {
                        command: rw_types::PlayerCommand::MoveSquad {
                            policy: rw_types::RoutePolicy::Retreat,
                            ..
                        },
                        ..
                    }
                )
            });
        }
        if let Some(micro) = &mut self.micro_assist {
            micro.set_enabled(self.micro_assist_enabled);
            micro.set_perspective(self.input.local_team, Some(self.input.local_player));
        }

        // Drain live serverless P2P QUIC / LAN / Nostr network events, auto-serve Host resyncs,
        // relay in-game chat, handle permanent drops, and surface disconnects cleanly
        let mut just_sent_resync = false;
        if let Some(net_bridge) = net.as_deref_mut() {
            if self.mode == GameModeKind::Multiplayer && !net_bridge.is_host {
                // Guests NEVER run local `AiCommander` brains in Multiplayer (Host is authoritative).
                self.ai_commanders.clear();
                self.ai_commander_teams.clear();
                self.ai_commander_players.clear();
                self.pending_ai_commands.clear();
            }
            if self.mode == GameModeKind::Multiplayer {
                for (team, team_only, text) in
                    std::mem::take(&mut self.pending_outgoing_typed_chats)
                {
                    net_bridge.send_in_game_chat(team, team_only, &text);
                }
            }
            net_bridge.poll_network_events();
            if self.mode == GameModeKind::Multiplayer {
                self.sync_match_controls(net_bridge);
                let incoming_typed = net_bridge.drain_in_game_chat();
                let mut got_chat = false;
                for (sender, team, team_only, text) in incoming_typed {
                    if team_only
                        && (team == SPECTATOR_CHAT_TEAM && !self.is_observer_reveal_all()
                            || (team != SPECTATOR_CHAT_TEAM
                                && team != self.input.local_team
                                && !self.is_observer_reveal_all()))
                    {
                        continue;
                    }
                    self.receive_remote_chat_message(sender, team, team_only, text);
                    got_chat = true;
                }
                if got_chat {
                    audio.trigger(SfxCue::UiClick);
                }
                if let Some(report) = net_bridge.take_pending_desync_report() {
                    self.apply_desync_report(&report, audio);
                }
                if net_bridge.take_return_to_battleroom() {
                    self.return_to_battleroom_requested = true;
                    return;
                }
                if net_bridge.is_host && net_bridge.take_pending_host_all_guests_kicked() {
                    self.was_p2p_connected = false;
                    self.clear_lockstep_resync_state();
                    self.mp_disconnect_banner = None;
                    self.can_drop_offline_mp = false;
                    self.paused = false;
                    self.input.toast = Some(TacticalToast {
                        text: String::from("All remote players removed — continuing match locally"),
                        is_smart_flank: true,
                        ttl_secs: 4.5,
                    });
                }
            }
            if net_bridge.is_p2p_connected() {
                self.was_p2p_connected = true;
            }
            self.can_reconnect_mp =
                self.mode == GameModeKind::Multiplayer && net_bridge.can_reconnect_mid_match();
            self.reconnecting_mp =
                self.mode == GameModeKind::Multiplayer && net_bridge.reconnect_in_progress;
            self.can_drop_offline_mp = self.mode == GameModeKind::Multiplayer
                && net_bridge.is_host
                && !net_bridge.offline_roster_players().is_empty();
            // P2CU-027 (`UI-034`): Keep `disconnected_players` and `ai_takeover_players` synced
            // from live multiplayer roster state so Players List accurately reflects offline & AI
            // taken-over human seats on both Host and Guests.
            if self.mode == GameModeKind::Multiplayer {
                let offline_ids: BTreeSet<PlayerId> = net_bridge
                    .offline_roster_players()
                    .into_iter()
                    .map(|(pid, _)| pid)
                    .collect();
                self.disconnected_players = offline_ids;
                let human_slots: BTreeSet<PlayerId> = self
                    .world
                    .config()
                    .players
                    .iter()
                    .filter(|s| s.control == PlayerControl::Human)
                    .map(|s| s.id)
                    .collect();
                for entry in &net_bridge.roster {
                    if human_slots.contains(&entry.player) && entry.is_ai() {
                        self.ai_takeover_players.insert(entry.player);
                        self.disconnected_players.remove(&entry.player);
                    }
                }
            }

            if self.mode == GameModeKind::Multiplayer {
                // Guest-side handling of Host-authoritative `PeerDisconnectedAtTick` permanent drops:
                // stay paused until the follow-up `StateResyncEpoch` completes via `apply_state_resync`.
                let dropped_notices = net_bridge.take_pending_dropped_players();
                if !dropped_notices.is_empty() {
                    let still_offline = net_bridge.offline_roster_players();
                    let dropped_list: Vec<String> = dropped_notices
                        .iter()
                        .map(|(pid, tick, _)| format!("P{}@t{}", pid.0 + 1, tick.0))
                        .collect();
                    self.paused = true;
                    self.last_sent_lockstep_tick = None;
                    self.accumulator_secs = 0.0;
                    if still_offline.is_empty() {
                        let msg = format!(
                            "HOST DROPPED OFFLINE PEER(S) {} — awaiting StateResync...",
                            dropped_list.join(", ")
                        );
                        self.mp_disconnect_banner = Some(msg.clone());
                        self.input.toast = Some(TacticalToast {
                            text: msg,
                            is_smart_flank: true,
                            ttl_secs: 4.5,
                        });
                        audio.trigger(SfxCue::BuildConfirm);
                    } else {
                        let waiting: Vec<String> = still_offline
                            .iter()
                            .map(|(pid, name)| format!("P{} ({name})", pid.0 + 1))
                            .collect();
                        self.mp_disconnect_banner = Some(format!(
                            "PEER(S) {} DROPPED — STILL WAITING ON OFFLINE PEER(S): {}",
                            dropped_list.join(", "),
                            waiting.join(", ")
                        ));
                    }
                }

                // Host auto-handles active-match `kick_player` by broadcasting an aligned
                // `StateResyncEpoch` to all surviving connected peers so lockstep never stalls!
                if net_bridge.is_host && net_bridge.take_pending_kick_resync() {
                    // Build resync `players` from ALL remaining `net_bridge.roster` entries
                    // (connected humans + still-offline humans + Host-authoritative Lobby AI slots)
                    // matching reconnect resync below so kicking an online peer while another peer
                    // is offline NEVER drops the offline peer or prematurely unpauses!
                    let mut players: Vec<PlayerId> =
                        net_bridge.roster.iter().map(|entry| entry.player).collect();
                    if !players.contains(&net_bridge.local_player_slot) {
                        players.push(net_bridge.local_player_slot);
                    }
                    players.sort();
                    players.dedup();
                    // P2CU-028: Only send MatchStatistics after capture_resync + to_bytes succeed,
                    // and surface any failure instead of silently swallowing it.
                    let kick_resync_res = self
                        .capture_resync("kick-resync")
                        .and_then(|save| {
                            save.to_bytes()
                                .map(|bytes| (save, bytes))
                                .map_err(|e| e.to_string())
                        })
                        .and_then(|(save, save_bytes)| {
                            let authority = CommandAuthority::from_recording(&save.replay);
                            let delay = net_bridge.lockstep_session.as_ref().map_or(
                                DEFAULT_INPUT_DELAY_TICKS,
                                LockstepSession::input_delay_ticks,
                            );
                            let cur_tick = self.world.tick();
                            self.send_resync_stats(net_bridge);
                            net_bridge.broadcast_state_resync_to_all_with_authority(
                                cur_tick, save_bytes, players, delay, authority,
                            )
                        });
                    match kick_resync_res {
                        Ok(_) => {
                            self.clear_lockstep_resync_state();
                            just_sent_resync = true;
                        }
                        Err(err) => {
                            tracing::error!(error = %err, "kick resync broadcast failed");
                            let banner = format!("Host kick resync failed: {err}");
                            self.mp_disconnect_banner = Some(banner.clone());
                            self.input.toast = Some(TacticalToast {
                                text: banner,
                                is_smart_flank: false,
                                ttl_secs: 6.0,
                            });
                            audio.trigger(SfxCue::ErrorAlert);
                        }
                    }
                }

                // Host auto-handles validated mid-match `AuthenticatedReconnectRequest`s by
                // broadcasting `MatchSave` `StateResyncEpoch` to ALL connected peers!
                let resync_reqs = net_bridge.take_pending_resync_requests();
                for (req_player, _peer_id, req_name) in resync_reqs {
                    // Build active players from live `net_bridge.roster` (connected humans +
                    // still-offline humans + Host-authoritative Lobby AI slots — matching the
                    // exact LockstepSession roster with zero deadlocks!).
                    let mut players: Vec<PlayerId> =
                        net_bridge.roster.iter().map(|entry| entry.player).collect();
                    if !players.contains(&req_player) {
                        continue;
                    }
                    players.sort();
                    players.dedup();
                    let cur_tick = self.world.tick();
                    let reconnect_res = self
                        .capture_resync("reconnect-resync")
                        .and_then(|save| {
                            save.to_bytes()
                                .map(|bytes| (save, bytes))
                                .map_err(|e| e.to_string())
                        })
                        .and_then(|(save, save_bytes)| {
                            let authority = CommandAuthority::from_recording(&save.replay);
                            let delay = net_bridge.lockstep_session.as_ref().map_or(
                                DEFAULT_INPUT_DELAY_TICKS,
                                LockstepSession::input_delay_ticks,
                            );
                            self.send_resync_stats(net_bridge);
                            net_bridge.send_state_resync_with_authority(
                                req_player, cur_tick, save_bytes, players, delay, authority,
                            )
                        });
                    match reconnect_res {
                        Ok(()) => {
                            self.clear_lockstep_resync_state();
                            just_sent_resync = true;
                            let still_offline = net_bridge.offline_roster_players();
                            self.can_drop_offline_mp =
                                net_bridge.is_host && !still_offline.is_empty();
                            if still_offline.is_empty() {
                                self.mp_disconnect_banner = None;
                                self.paused = false;
                                self.input.toast = Some(TacticalToast {
                                    text: format!(
                                        "PEER P{} ({req_name}) RECONNECTED — StateResync broadcast at tick {}",
                                        req_player.0 + 1,
                                        cur_tick.0
                                    ),
                                    is_smart_flank: true,
                                    ttl_secs: 4.5,
                                });
                            } else {
                                // 3+p partial reconnect: ANOTHER peer is STILL offline! Stay
                                // paused with an explicit banner instead of silently deadlocking!
                                let waiting: Vec<String> = still_offline
                                    .iter()
                                    .map(|(pid, name)| format!("P{} ({name})", pid.0 + 1))
                                    .collect();
                                let banner = format!(
                                    "PEER P{} ({req_name}) RECONNECTED — STILL WAITING ON OFFLINE PEER(S): {}",
                                    req_player.0 + 1,
                                    waiting.join(", ")
                                );
                                self.paused = true;
                                self.mp_disconnect_banner = Some(banner.clone());
                                self.input.toast = Some(TacticalToast {
                                    text: banner,
                                    is_smart_flank: false,
                                    ttl_secs: 6.0,
                                });
                            }
                            audio.trigger(SfxCue::BuildConfirm);
                        }
                        Err(err) => {
                            tracing::error!(
                                player = req_player.0,
                                error = %err,
                                "reconnect resync broadcast failed"
                            );
                            let banner = format!(
                                "Reconnect resync for P{} ({req_name}) failed: {err}",
                                req_player.0 + 1
                            );
                            self.mp_disconnect_banner = Some(banner.clone());
                            self.input.toast = Some(TacticalToast {
                                text: banner,
                                is_smart_flank: false,
                                ttl_secs: 6.0,
                            });
                            audio.trigger(SfxCue::ErrorAlert);
                        }
                    }
                }

                let _ = self.apply_disconnect_if_pending(net_bridge, audio, true);
            }
        }

        let is_paused = match self.mode {
            GameModeKind::Replay => self.replay.paused,
            _ => self.paused,
        };
        if is_paused || self.clock_paused() || just_sent_resync {
            self.combat_intensity = (self.combat_intensity - dt_f32 * 0.6).max(0.0);
            audio.set_combat_intensity(self.combat_intensity);
            self.fog_smoother.update_for_context(
                self.curr_snapshot.fog.as_ref(),
                dt_f32,
                (self.active_viewer_team().0, self.match_gen),
            );
            return;
        }

        let speed_mult = match self.mode {
            GameModeKind::Replay => f64::from(self.replay.sync_external_u8_speed()),
            GameModeKind::Sandbox if !self.is_menu_background => {
                f64::from(self.input.game_speed_multiplier.clamp(0.1, 5.0))
            }
            GameModeKind::Skirmish if !self.is_menu_background => {
                f64::from(self.input.game_speed_multiplier.clamp(0.25, 5.0))
            }
            _ => 1.0,
        };
        self.accumulator_secs += clamped_dt * speed_mult;

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let max_steps_per_frame = match self.mode {
            GameModeKind::Replay => ((speed_mult.ceil() as usize) * 2).clamp(4, 128),
            _ if speed_mult > 1.0 => 20,
            _ => 4,
        };
        let force_direct_orders = path_bridge.active_force_direct_orders();
        let frame_budget_start = Instant::now();
        let frame_step_budget = Duration::from_millis(14);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let planned_steps = ((self.accumulator_secs / SIM_STEP_SECS).floor().max(0.0) as usize)
            .min(max_steps_per_frame);
        let mut steps = 0_usize;
        let mut replay_reached_end = false;
        let mut built_snapshot_this_frame = false;
        let mut hit_budget = false;
        while self.accumulator_secs >= SIM_STEP_SECS && steps < max_steps_per_frame {
            if steps >= 1 && frame_budget_start.elapsed() >= frame_step_budget {
                hit_budget = true;
                break;
            }
            if self.mode == GameModeKind::Replay
                && (self.replay.error.is_some() || self.world.tick().0 >= self.replay_total_ticks())
            {
                self.replay.paused = true;
                self.accumulator_secs = 0.0;
                let same_map = self.prev_snapshot_map_hash == self.curr_snapshot_map_hash;
                clone_snapshot_reusing_static(
                    &self.curr_snapshot,
                    &mut self.prev_snapshot,
                    same_map,
                );
                self.prev_snapshot_map_hash = self.curr_snapshot_map_hash;
                replay_reached_end = true;
                break;
            }

            if self.clock_paused() {
                self.accumulator_secs = 0.0;
                break;
            }
            // Live serverless P2P lockstep pacing when connected to a real remote QUIC peer!
            let mut explicit_lockstep_cmds: Option<Vec<SimCommand>> = None;
            let p2p_lockstep_active = self.mode == GameModeKind::Multiplayer
                && net.as_deref().is_some_and(NetBridge::is_p2p_connected);
            if p2p_lockstep_active && let Some(net_bridge) = net.as_deref_mut() {
                let cur_tick = self.world.tick();
                // Emit local (and Host-authoritative Lobby AI) lockstep turns ONCE per `cur_tick`
                // so waiting on a remote peer at 144 Hz never overwrites already-scheduled turns!
                if self.last_sent_lockstep_tick != Some(cur_tick) {
                    let is_observer = self.is_local_observer() || self.local_surrendered;
                    let mut local_player_cmds = Vec::new();
                    for cmd in std::mem::take(&mut self.pending_commands) {
                        if !is_observer && let Some(pcmd) = sim_cmd_to_lockstep_player_cmd(cmd) {
                            local_player_cmds.push(pcmd);
                        }
                    }
                    let mut ai_player_cmds: BTreeMap<PlayerId, Vec<PlayerCommand>> =
                        BTreeMap::new();
                    if net_bridge.is_host {
                        for (ai_pid, ai_sim_cmds) in std::mem::take(&mut self.pending_ai_commands) {
                            let converted: Vec<PlayerCommand> = ai_sim_cmds
                                .into_iter()
                                .filter_map(sim_cmd_to_lockstep_player_cmd)
                                .collect();
                            if !converted.is_empty() {
                                ai_player_cmds.entry(ai_pid).or_default().extend(converted);
                            }
                        }
                    } else {
                        self.pending_ai_commands.clear();
                    }
                    let local_cs = if cur_tick.0 > 0 && cur_tick.0.is_multiple_of(60) {
                        Some(self.world.checksums())
                    } else {
                        None
                    };
                    if net_bridge
                        .send_local_and_ai_lockstep_turns(
                            cur_tick,
                            local_player_cmds,
                            ai_player_cmds,
                            local_cs,
                        )
                        .is_some()
                    {
                        self.last_sent_lockstep_tick = Some(cur_tick);
                    }
                    if let Some(report) = net_bridge.take_pending_desync_report() {
                        self.apply_desync_report(&report, audio);
                        break;
                    }
                }

                match net_bridge.try_pop_ready_lockstep_commands(cur_tick) {
                    Ok(Some(ready_stamped)) => {
                        self.lockstep_wait_since = None;
                        self.lockstep_waiting_peer_labels.clear();
                        if let Some(report) = net_bridge.take_pending_desync_report() {
                            self.apply_desync_report(&report, audio);
                            break;
                        }
                        net_bridge.record_player_orders(&self.world, &ready_stamped);
                        // Only the host decision frame can authorize concessions.
                        let mut cmds: Vec<_> = ready_stamped
                            .into_iter()
                            .filter(|cmd| {
                                !matches!(cmd.command, PlayerCommand::Surrender)
                                    && (self.shared_control
                                        || !matches!(
                                            cmd.command,
                                            PlayerCommand::SetShareOptOut { .. }
                                        ))
                                    && !self.world.is_player_observer(cmd.player)
                            })
                            .map(SimCommand::from)
                            .collect();
                        cmds.extend(net_bridge.take_concessions(cur_tick).into_iter().map(
                            |player| SimCommand::Player {
                                player,
                                command: PlayerCommand::Surrender,
                            },
                        ));
                        explicit_lockstep_cmds = Some(cmds);
                    }
                    Ok(None) => {
                        if let Some(report) = net_bridge.take_pending_desync_report() {
                            self.apply_desync_report(&report, audio);
                            break;
                        }
                        // Check if peer disconnected during poll inside try_pop_ready_lockstep_commands
                        if !self.apply_disconnect_if_pending(net_bridge, audio, false) {
                            let now_wait = Instant::now();
                            match self.lockstep_wait_since {
                                Some((t, _)) if t == cur_tick => {}
                                _ => self.lockstep_wait_since = Some((cur_tick, now_wait)),
                            }
                            self.lockstep_waiting_peer_labels =
                                net_bridge.missing_lockstep_peer_labels(cur_tick);
                        }
                        // Waiting on remote peer's QUIC turn for `cur_tick` — keep any newly
                        // queued `self.pending_commands` buffered for the next un-sent tick!
                        break;
                    }
                    Err(desync_msg) => {
                        if let Some(report) = net_bridge.take_pending_desync_report() {
                            self.apply_desync_report(&report, audio);
                        } else {
                            self.mp_disconnect_banner = Some(desync_msg.clone());
                            self.input.toast = Some(TacticalToast {
                                text: desync_msg,
                                is_smart_flank: false,
                                ttl_secs: 12.0,
                            });
                            audio.trigger(SfxCue::ErrorAlert);
                            self.paused = true;
                            self.lockstep_wait_since = None;
                            self.lockstep_waiting_peer_labels.clear();
                        }
                        break;
                    }
                }
            } else if !self.pending_ai_commands.is_empty() {
                // Solo Host + AI (no remote human QUIC peer): execute Host AI commands locally.
                for (_, ai_sim_cmds) in std::mem::take(&mut self.pending_ai_commands) {
                    self.pending_commands.extend(ai_sim_cmds);
                }
            }

            if self.mode == GameModeKind::Multiplayer
                && !p2p_lockstep_active
                && let Some(bridge) = net.as_deref_mut()
            {
                let unsent = bridge.take_local_handoff();
                if !unsent.is_empty() {
                    self.pending_commands.splice(..0, unsent);
                }
                for player in bridge.take_concessions(self.world.tick()) {
                    self.pending_commands.push(SimCommand::Player {
                        player,
                        command: PlayerCommand::Surrender,
                    });
                }
            }
            // During high-speed multi-step playback (`4x..64x` replays / fast-forward), skip
            // intermediate full terrain/fog `RenderSnapshot` rebuilds and build ONLY on the final
            // 1-2 ticks needed for smooth interpolation!
            let build_snapshot = planned_steps <= 2 || steps + 2 >= planned_steps;
            let step_audio = self.step_single_tick_internal(
                quality,
                explicit_lockstep_cmds,
                true,
                if build_snapshot {
                    Presentation::Snapshot
                } else {
                    Presentation::EventsOnly
                },
                &force_direct_orders,
            );
            let mut disconnected_during_step = false;
            if self.mode == GameModeKind::Multiplayer
                && let Some(bridge) = net.as_deref_mut()
            {
                bridge.update_surrender(&self.world);
                self.surrender_prompt = bridge.surrender_prompt();
                disconnected_during_step = self.apply_disconnect_if_pending(bridge, audio, true);
            }
            built_snapshot_this_frame |= build_snapshot;
            {
                let audible_radius =
                    ((self.last_viewport[0] / self.input.camera.zoom.max(4.0)) * 0.65).max(16.0);
                for ev in step_audio {
                    // Budget repetitive combat sounds independently of discrete team alerts.
                    if !build_snapshot
                        && steps != 0
                        && matches!(
                            ev,
                            StepAudioEvent::WeaponFire { .. }
                                | StepAudioEvent::Cue(SfxCue::Explosion, _)
                        )
                    {
                        continue;
                    }
                    match ev {
                        StepAudioEvent::Cue(cue, Some(world_pos)) => {
                            audio.play_spatial(
                                cue,
                                world_pos,
                                self.input.camera.center,
                                audible_radius,
                            );
                        }
                        StepAudioEvent::Cue(cue, None) => {
                            audio.trigger(cue);
                        }
                        StepAudioEvent::WeaponFire { weapon, pos } => {
                            audio.play_weapon_spatial(
                                weapon,
                                pos,
                                self.input.camera.center,
                                audible_radius,
                            );
                        }
                    }
                }
            }
            audio.set_combat_intensity(self.combat_intensity);
            steps += 1;
            if disconnected_during_step {
                self.accumulator_secs = 0.0;
                break;
            }
            self.accumulator_secs -= SIM_STEP_SECS;
        }

        if steps > 0 && !built_snapshot_this_frame {
            self.refresh_snapshot_now(quality);
        }
        // Periodically check active local moving squads for newly revealed Fog-of-War transit
        // ambushes and prune dead unit/order entries from Loop 4 `SmartPathAdvisor`.
        if steps > 0
            && !self.is_menu_background
            && self.mode != GameModeKind::Replay
            && !self.is_local_observer()
            && !self.local_surrendered
        {
            let now_tick = self.world.tick();
            if now_tick.0.saturating_sub(self.last_path_ambush_check_tick)
                >= PATH_AMBUSH_CHECK_INTERVAL_TICKS
            {
                self.last_path_ambush_check_tick = now_tick.0;
                let _ = path_bridge.check_transit_ambushes(
                    &mut self.world,
                    self.input.local_team,
                    self.input.local_player,
                );
            }
            if now_tick.0.saturating_sub(self.last_path_prune_tick)
                >= PATH_PRUNE_STATE_INTERVAL_TICKS
            {
                self.last_path_prune_tick = now_tick.0;
                let live_units: BTreeSet<UnitId> = self
                    .world
                    .units()
                    .dense_slice()
                    .iter()
                    .map(|u| u.id)
                    .collect();
                path_bridge.prune_stale_state(now_tick, &live_units);
            }
        }
        // Prevent accumulator spiral-of-death when hitting step cap or 14 ms wall-clock budget
        // (e.g. dropping back from `64x` replay fast-forward to `1x`).
        if (hit_budget || steps >= max_steps_per_frame) && self.accumulator_secs > SIM_STEP_SECS {
            self.accumulator_secs = SIM_STEP_SECS;
        }

        #[allow(clippy::cast_possible_truncation)]
        {
            self.sim_alpha = if replay_reached_end {
                1.0
            } else {
                (self.accumulator_secs / SIM_STEP_SECS).clamp(0.0, 1.0) as f32
            };
        }
        self.fog_smoother
            .update(self.curr_snapshot.fog.as_ref(), dt_f32);
    }

    /// Executes exactly one deterministic `60 Hz` simulation tick and refreshes snapshots.
    pub fn step_single_tick(&mut self, quality: RenderQuality) {
        let empty_force_direct = BTreeSet::new();
        let _ = self.step_single_tick_internal(
            quality,
            None,
            false,
            Presentation::Snapshot,
            &empty_force_direct,
        );
    }

    #[allow(clippy::too_many_lines)]
    fn step_single_tick_internal(
        &mut self,
        quality: RenderQuality,
        explicit_lockstep_cmds: Option<Vec<SimCommand>>,
        allow_async_ai: bool,
        presentation: Presentation,
        force_direct_orders: &BTreeSet<OrderId>,
    ) -> Vec<StepAudioEvent> {
        if self.start_error.is_some() {
            return Vec::new();
        }
        let tick_start = Instant::now();
        let cur_tick = self.world.tick();

        if self.mode == GameModeKind::Replay && self.replay.error.is_some() {
            return Vec::new();
        }

        // Sync Sandbox AI freeze state into every attached `AiCommander` every tick.
        self.sync_ai_frozen_flags();

        // Drive live AiCommander (Loops 1–3) on each commander's exact difficulty cadence
        // (`AiCommander::is_due_at`) across Skirmish, Sandbox, and Host Multiplayer, plus Loop 5
        // MicroAssist damage observation on EVERY tick.
        let ai_due = matches!(
            self.mode,
            GameModeKind::Skirmish | GameModeKind::Sandbox | GameModeKind::Multiplayer
        ) && !self.is_menu_background
            && cur_tick.0 > 0
            && self
                .ai_commanders
                .iter()
                .any(|c| !c.is_frozen() && c.is_due_at(cur_tick));

        let micro_active = !self.local_surrendered
            && !self.is_menu_background
            && self.mode != GameModeKind::Replay
            && !self.is_local_observer()
            && cur_tick.0 > 0
            && (self
                .micro_assist
                .as_ref()
                .is_some_and(MicroAssist::is_enabled)
                || (self.micro_bg_rx.is_some() && self.micro_assist_enabled));

        let shared_snap = (ai_due || micro_active).then(|| {
            let mut snap = self.world.snapshot();
            // Ensure every attached authored scenario AI commander (e.g. sparse owners
            // 1, 2, 4 on `challenge_1v3_island` or owners 1, 3 on `campaign_m10_carrier_group`)
            // has a `PlayerSnapshot` entry so `AiCommander` sees its live credits, income, and cap.
            for (&pid, &tid) in self
                .ai_commander_players
                .iter()
                .zip(self.ai_commander_teams.iter())
            {
                if snap
                    .players
                    .iter()
                    .any(|p| p.player == pid && p.team == tid)
                {
                    continue;
                }
                let structure_count = u32::try_from(
                    self.world
                        .units()
                        .dense_slice()
                        .iter()
                        .filter(|u| u.owner == pid && !u.is_embarked() && u.is_structure)
                        .count(),
                )
                .unwrap_or(u32::MAX);
                snap.players.push(rw_sim::PlayerSnapshot {
                    player: pid,
                    team: tid,
                    credits: self.world.player_credits(pid),
                    income_per_sec: self.world.player_income_per_sec(pid),
                    unit_count: self.world.player_unit_count(pid),
                    structure_count,
                    unit_and_queue_count: self.world.player_unit_and_queue_count(pid),
                });
            }
            snap
        });

        // 1. Loop 5 MicroAssist: lightweight synchronous `observe_damage_tick` runs on EVERY tick
        //    even while `ai_bg_rx` is busy, and sweep evaluation runs on its own `micro_bg_rx`!
        if let Some(snap) = &shared_snap
            && micro_active
        {
            if let Some(micro) = &mut self.micro_assist {
                micro.observe_damage_tick(snap);
                if micro.is_sweep_due_at(cur_tick) && self.micro_bg_rx.is_none() {
                    let reg = self.world.registry().clone();
                    let bounds = self.input.camera.visible_world_bounds(self.last_viewport);
                    let vp_rect = RectFx::from_corners(
                        vec2_from_f32([bounds[0], bounds[1]]),
                        vec2_from_f32([bounds[2], bounds[3]]),
                    );
                    if allow_async_ai {
                        if let Some(mut micro_owned) = self.micro_assist.take() {
                            let micro_snap = snap.clone();
                            let map_clone = self.world.map().clone();
                            let fd_orders = force_direct_orders.clone();
                            let (tx, rx) = mpsc::channel();
                            self.micro_bg_rx = Some(rx);
                            let _ = std::thread::Builder::new()
                                .name(String::from("rw-micro-step"))
                                .spawn(move || {
                                    let mut out_cmds = Vec::new();
                                    let mut out_toasts = Vec::new();
                                    for act in micro_owned.evaluate_with_map(
                                        &micro_snap,
                                        &reg,
                                        Some(vp_rect),
                                        &fd_orders,
                                        Some(&map_clone),
                                    ) {
                                        out_cmds.push(act.cmd);
                                        out_toasts.push(TacticalToast {
                                            text: act.reason,
                                            is_smart_flank: true,
                                            ttl_secs: 3.0,
                                        });
                                    }
                                    let _ = tx.send((micro_owned, out_cmds, out_toasts));
                                });
                        }
                    } else {
                        let actions = micro.evaluate_with_map(
                            snap,
                            &reg,
                            Some(vp_rect),
                            force_direct_orders,
                            Some(self.world.map()),
                        );
                        for act in actions {
                            self.pending_commands.push(act.cmd);
                            self.input.toast = Some(TacticalToast {
                                text: act.reason,
                                is_smart_flank: true,
                                ttl_secs: 3.0,
                            });
                        }
                    }
                }
            } else if self.micro_bg_rx.is_some() {
                self.push_pending_micro_snap(snap.clone());
            }
        }

        // 2. Loops 1–3 synchronous native AiCommander evaluation on exact scheduled ticks
        if let Some(snap) = shared_snap
            && ai_due
        {
            for (idx, commander) in self.ai_commanders.iter_mut().enumerate() {
                let ai_pid = self
                    .ai_commander_players
                    .get(idx)
                    .copied()
                    .unwrap_or(PlayerId(1));
                let ai_cmds =
                    commander.tick_with_world(&snap, &self.world, &self.resource_nodes, false);
                if self.mode == GameModeKind::Multiplayer {
                    self.pending_ai_commands
                        .entry(ai_pid)
                        .or_default()
                        .extend(ai_cmds);
                } else {
                    self.pending_commands.extend(ai_cmds);
                }
            }
        }

        // Sandbox instant-build support: auto-complete structures under construction AND upgrades
        if self.mode == GameModeKind::Sandbox && self.sandbox.instant_build {
            let unfinished: Vec<_> = self
                .world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| u.under_construction || u.upgrade.is_some())
                .map(|u| u.id)
                .collect();
            for id in unfinished {
                self.pending_commands
                    .push(SimCommand::SandboxCompleteConstruction { unit: id });
            }
        }

        // Advance client-side area repair/reclaim chains for idle builders (skip in Replay & Observer)
        if self.mode != GameModeKind::Replay && !self.is_local_observer() && !self.local_surrendered
        {
            let area_followups = self.input.tick_waypoints_and_area_orders(&self.world);
            self.pending_commands.extend(area_followups);
        }

        let sink = self
            .mod_sink
            .as_mut()
            .map(|s| s as &mut dyn rw_sim::ModEventSink);
        let events = if self.mode == GameModeKind::Replay {
            let Some(timeline) = &mut self.replay.timeline else {
                return Vec::new();
            };
            match timeline.step(&mut self.world, sink) {
                Ok(Some(events)) => events,
                Ok(None) => {
                    self.replay.paused = true;
                    return Vec::new();
                }
                Err(report) => {
                    self.stop_replay(format!(
                        "Replay checksum mismatch at tick {}: {}",
                        report.tick.0,
                        report.diverged_subsystems.join(", ")
                    ));
                    return Vec::new();
                }
            }
        } else {
            let local = explicit_lockstep_cmds
                .unwrap_or_else(|| std::mem::take(&mut self.pending_commands));
            let mut commands = if cur_tick == Tick::ZERO {
                std::mem::take(&mut self.pending_starting_force_cmds)
            } else {
                Vec::new()
            };
            let mut recorded = Vec::new();
            if self.recorder.is_some() {
                recorded.extend(commands.iter().map(|c| {
                    sim_cmd_to_replay_cmd(cur_tick, c, &self.world, &mut self.replay_seq)
                }));
            }
            let pre_queued_due = self.world.pending_commands().get(&cur_tick).cloned();
            let scheduled_due = self.scheduled_commands.remove(&cur_tick);
            if pre_queued_due.is_some() || scheduled_due.is_some() {
                enum QueuedBatchItem {
                    PreQueued(StampedCommand),
                    ScheduledEnqueue(ReplayCommand, bool),
                }
                // `SimWorld::step_with_hooks` drains `pending_commands` (including newly queued
                // `EnqueuePending` commands for `cur_tick`) in canonical `(player, sequence)`
                // order BEFORE executing direct `sim_cmds`. Evaluate admission in that exact
                // execution order and dispatch admitted `EnqueuePending` entries through
                // `world.queue_command` so desktop, MCP, and `.rwr`/`.rws` replay stay identical.
                let mut enq_items: Vec<(PlayerId, u32, u8, usize, QueuedBatchItem)> = Vec::new();
                if let Some(pre_queued) = pre_queued_due {
                    for (idx, sc) in pre_queued.into_iter().enumerate() {
                        enq_items.push((
                            sc.player,
                            sc.sequence,
                            0,
                            idx,
                            QueuedBatchItem::PreQueued(sc),
                        ));
                    }
                }
                let mut direct_items: Vec<(ReplayCommand, bool)> = Vec::new();
                if let Some(due) = scheduled_due {
                    for (orig_idx, (entry, respect_fog)) in due.into_iter().enumerate() {
                        if let ReplayCommand::EnqueuePending(sc) = &entry {
                            enq_items.push((
                                sc.player,
                                sc.sequence,
                                1,
                                orig_idx,
                                QueuedBatchItem::ScheduledEnqueue(entry, respect_fog),
                            ));
                        } else {
                            direct_items.push((entry, respect_fog));
                        }
                    }
                }
                enq_items.sort_by_key(|(player, seq, tier, idx, _)| (*player, *seq, *tier, *idx));

                let mut fog_state = rw_net::replay::FogAdmissionState::new();
                for (_, _, _, _, item) in enq_items {
                    match item {
                        QueuedBatchItem::PreQueued(sc) => {
                            let replay_entry = ReplayCommand::EnqueuePending(sc);
                            let mut command = replay_entry.to_sim_command();
                            if self.authority.admit(&self.world, &mut command) {
                                fog_state.record_admitted_command(&self.world, &replay_entry);
                            }
                        }
                        QueuedBatchItem::ScheduledEnqueue(entry, respect_fog) => {
                            if let ReplayCommand::EnqueuePending(sc) = &entry
                                && sc.tick != cur_tick
                            {
                                continue;
                            }
                            let mut command = entry.to_sim_command();
                            if self.authority.admit_with_fog_state(
                                &self.world,
                                &mut fog_state,
                                &entry,
                                &mut command,
                                respect_fog,
                            ) && let ReplayCommand::EnqueuePending(orig) = entry
                            {
                                let queued_sc = if let SimCommand::Player {
                                    command: admitted_cmd,
                                    ..
                                } = command
                                {
                                    StampedCommand {
                                        command: admitted_cmd,
                                        ..orig
                                    }
                                } else {
                                    orig
                                };
                                let _ = self.world.queue_command(queued_sc.clone());
                                recorded.push(ReplayCommand::EnqueuePending(queued_sc));
                            }
                        }
                    }
                }
                for (entry, respect_fog) in direct_items {
                    if let ReplayCommand::Stamped(sc) = &entry
                        && sc.tick != cur_tick
                    {
                        continue;
                    }
                    let mut command = entry.to_sim_command();
                    if self.authority.admit_with_fog_state(
                        &self.world,
                        &mut fog_state,
                        &entry,
                        &mut command,
                        respect_fog,
                    ) {
                        commands.push(command);
                        recorded.push(entry);
                    }
                }
            }
            for mut cmd in local {
                if !self.authority.admit(&self.world, &mut cmd) {
                    continue;
                }
                if self.recorder.is_some() {
                    recorded.push(sim_cmd_to_replay_cmd(
                        cur_tick,
                        &cmd,
                        &self.world,
                        &mut self.replay_seq,
                    ));
                }
                commands.push(cmd);
            }
            self.local_surrendered = self.authority.conceded(self.input.local_player);
            let events = self.world.step_with_hooks(&commands, sink);
            if let Some(rec) = &mut self.recorder {
                let cp = rec
                    .checkpoint_due(self.world.tick())
                    .then(|| self.world.checksums());
                rec.record_tick(cur_tick, &recorded, cp);
            }
            events
        };
        self.sync_ai_frozen_flags();
        self.sync_sandbox_alliance();
        self.record_step_stats(&events);
        #[allow(clippy::cast_possible_truncation)]
        self.update_trailing_hp(SIM_STEP_SECS as f32);

        // A seek is silent. Ordinary catch-up ticks still deliver every discrete event.
        if presentation == Presentation::Seek {
            return Vec::new();
        }

        // Collect strictly fog-of-war gated spatialized procedural synth audio cues & update
        // adaptive combat intensity (hidden enemy combat in shroud NEVER leaks audio!).
        let viewer_team = self.active_viewer_team();
        let observer_reveal_all = self.is_observer_reveal_all();
        let shroud_disabled = self.effective_reveal_all_fog();
        let isolated_player = (!observer_reveal_all && !self.world.shares_fog_with_allies())
            .then(|| self.active_viewer_player())
            .flatten();

        let mut cues: Vec<StepAudioEvent> = Vec::new();
        let mut nuke_warned_this_tick = false;

        // Notifications carry text only. Launch locations come from typed shots.
        for notif in &events.notifications {
            if notif.team.is_some_and(|t| t != viewer_team) && !observer_reveal_all {
                continue;
            }
            let banner_text = if notif.title.trim().is_empty() {
                notif.message.clone()
            } else if notif.message.trim().is_empty() {
                notif.title.clone()
            } else {
                format!("{}: {}", notif.title, notif.message)
            };
            self.input.toast = Some(TacticalToast {
                text: banner_text,
                is_smart_flank: notif.severity < 2,
                ttl_secs: if notif.severity >= 2 { 5.0 } else { 3.5 },
            });
            if notif.severity >= 2 && !events.shots.iter().any(|s| s.kind == ProjectileKind::Nuke) {
                cues.push(StepAudioEvent::Cue(SfxCue::ErrorAlert, None));
            }
        }

        // Deliver synchronized pings even when the terrain snapshot is deferred.
        {
            let local_echo = self.mode != GameModeKind::Replay;
            for ping in &events.pings {
                if ping.team != viewer_team && !observer_reveal_all {
                    continue;
                }
                let ppos = [ping.point.x.to_f32(), ping.point.y.to_f32()];
                self.input.record_tactical_event(ppos);
                let already_recent = local_echo
                    && ping.player == self.input.local_player
                    && self.input.pings.iter().any(|existing| {
                        existing.team == ping.team
                            && existing.ttl_secs > 4.5
                            && (existing.world_pos[0] - ppos[0])
                                .hypot(existing.world_pos[1] - ppos[1])
                                <= 2.0
                    });
                if !already_recent {
                    let rich_kind = TacticalPingKind::from_sim_ping_kind(ping.kind);
                    let label = match ping.kind {
                        PingKind::Alert => "TACTICAL PING",
                        PingKind::Attack => "ATTACK HERE",
                        PingKind::Defend => "DEFEND HERE",
                        PingKind::Build => "BUILD HERE",
                        PingKind::Upgrade => "UPGRADE HERE",
                        PingKind::Ok => "OK",
                        PingKind::No => "NO",
                        PingKind::Happy => "HAPPY",
                        PingKind::Sad => "SAD",
                        PingKind::Retreat => "RETREAT",
                        PingKind::Nuke => "NUKE HERE",
                    };
                    self.input.pings.push(crate::input::TeamPing {
                        world_pos: ppos,
                        team: ping.team,
                        ttl_secs: 6.0,
                        label: label.to_owned(),
                    });
                    self.tactical_pings.push(TacticalPing {
                        world_pos: ppos,
                        team: ping.team,
                        ttl_secs: 6.0,
                        label: label.to_owned(),
                        ping_kind: rich_kind,
                        alert_style: rich_kind.alert_style(),
                    });
                    if self.tactical_pings.len() > 32 {
                        self.tactical_pings.remove(0);
                    }
                    self.push_war_log(WarLogKind::Ping, label, Some(ppos));
                    if !self.input.show_map_pings_on_battlefield
                        && !self.input.show_map_pings_on_minimap
                    {
                        if !self.hidden_incoming_ping_warned {
                            self.hidden_incoming_ping_warned = true;
                            self.input.toast = Some(TacticalToast {
                                text: String::from(
                                    "Received a team ping, but Battlefield and Minimap pings are off in Settings.",
                                ),
                                is_smart_flank: false,
                                ttl_secs: 4.5,
                            });
                        }
                    } else {
                        self.hidden_incoming_ping_warned = false;
                        cues.push(StepAudioEvent::Cue(SfxCue::TeamPing, Some(ppos)));
                    }
                }
            }
        }

        // Record `Space` / `Ctrl+Space` tactical event, audio cue, & War Log entry on friendly production/construction completion
        let mut played_prod_cue = false;
        for prod in &events.production_completed {
            if prod.team == viewer_team
                && let Some(u) = self.world.unit(prod.unit)
                && isolated_player.is_none_or(|vp| {
                    u.owner == vp
                        || self.is_pos_visible_for(viewer_team, Some(vp), shroud_disabled, u.pos)
                })
            {
                let pos = [u.pos.x.to_f32(), u.pos.y.to_f32()];
                self.input.record_tactical_event(pos);
                let unit_label = self
                    .world
                    .registry()
                    .unit(prod.unit_type)
                    .map_or_else(|| String::from("Unit"), |p| p.display_name.clone());
                let (kind, msg) = if prod.is_upgrade {
                    (
                        WarLogKind::UpgradeComplete,
                        format!("{unit_label} upgraded"),
                    )
                } else if prod.producer != prod.unit {
                    (WarLogKind::UnitCreated, format!("{unit_label} ready"))
                } else {
                    (WarLogKind::BuildingComplete, format!("{unit_label} built"))
                };
                self.push_war_log(kind, msg, Some(pos));
                if !played_prod_cue {
                    cues.push(StepAudioEvent::Cue(SfxCue::BuildConfirm, Some(pos)));
                    played_prod_cue = true;
                }
            }
        }

        // Record `Space` / `Ctrl+Space` tactical event, rate-limited War Log (`180t`/sector),
        // and styled Base/Unit minimap alert rings when friendly forces take combat damage.
        let mut recorded_space_dmg = false;
        let now_tick = self.world.tick().0;
        for dmg in &events.damages {
            if (dmg.hull_damage > 0 || dmg.shield_damage > 0)
                && let Some(u) = self.world.unit(dmg.target)
                && u.team == viewer_team
                && isolated_player.is_none_or(|vp| u.owner == vp)
            {
                let pos = [u.pos.x.to_f32(), u.pos.y.to_f32()];
                let is_base = u.is_structure;
                if dmg.hull_damage > 0 && !recorded_space_dmg {
                    self.input.record_tactical_event(pos);
                    recorded_space_dmg = true;
                }
                #[allow(clippy::cast_possible_truncation)]
                let sector_key = (
                    (pos[0] / 12.0).floor() as i32,
                    (pos[1] / 12.0).floor() as i32,
                    is_base,
                );
                let allowed = self
                    .war_log_damage_cooldowns
                    .get(&sector_key)
                    .is_none_or(|&last| {
                        now_tick.saturating_sub(last) >= WAR_LOG_DAMAGE_COOLDOWN_TICKS
                    });
                if allowed {
                    self.war_log_damage_cooldowns.insert(sector_key, now_tick);
                    let unit_label = self
                        .world
                        .registry()
                        .unit(u.unit_type)
                        .map_or_else(|| String::from("Unit"), |p| p.display_name.clone());
                    if is_base {
                        self.push_war_log(
                            WarLogKind::BaseDamaged,
                            format!("{unit_label} under attack!"),
                            Some(pos),
                        );
                        self.push_minimap_alert(
                            pos,
                            viewer_team,
                            MinimapAlertStyle::Base,
                            "BASE UNDER ATTACK",
                        );
                        cues.push(StepAudioEvent::Cue(SfxCue::TeamPing, Some(pos)));
                    } else {
                        self.push_war_log(
                            WarLogKind::UnitDamaged,
                            format!("{unit_label} taking fire!"),
                            Some(pos),
                        );
                        self.push_minimap_alert(
                            pos,
                            viewer_team,
                            MinimapAlertStyle::Unit,
                            "UNIT UNDER ATTACK",
                        );
                    }
                }
            }
        }

        let mut visible_nukes = 0_usize;
        for det in &events.nuke_detonations {
            if (isolated_player.is_none() && det.team == viewer_team)
                || self.is_pos_visible_for(viewer_team, isolated_player, shroud_disabled, det.pos)
            {
                let dpos = [det.pos.x.to_f32(), det.pos.y.to_f32()];
                self.input.record_tactical_event(dpos);
                self.push_war_log(WarLogKind::NukeAlert, "Nuclear detonation!", Some(dpos));
                self.push_minimap_alert(
                    dpos,
                    viewer_team,
                    MinimapAlertStyle::Nuke,
                    "NUCLEAR IMPACT",
                );
                if visible_nukes < 2 {
                    cues.push(StepAudioEvent::Cue(SfxCue::NukeWarning, Some(dpos)));
                }
                visible_nukes += 1;
            }
        }
        let mut visible_deaths = 0_usize;
        for death in &events.deaths {
            if death.team == viewer_team
                && (isolated_player.is_none()
                    || self.is_pos_visible_for(
                        viewer_team,
                        isolated_player,
                        shroud_disabled,
                        death.pos,
                    ))
            {
                let dpos = [death.pos.x.to_f32(), death.pos.y.to_f32()];
                self.input.record_tactical_event(dpos);
                // P2CU-135: Emit War Log + minimap alert when a friendly unit/building is destroyed
                // in 1 hit (so `events.damages` could not look up the dead unit post-step).
                let is_base = self.world.unit_profile(death.unit_type).is_structure;
                #[allow(clippy::cast_possible_truncation)]
                let sector_key = (
                    (dpos[0] / 12.0).floor() as i32,
                    (dpos[1] / 12.0).floor() as i32,
                    is_base,
                );
                let allowed = self
                    .war_log_damage_cooldowns
                    .get(&sector_key)
                    .is_none_or(|&last| {
                        now_tick.saturating_sub(last) >= WAR_LOG_DAMAGE_COOLDOWN_TICKS
                    });
                if allowed {
                    self.war_log_damage_cooldowns.insert(sector_key, now_tick);
                    let unit_label = self
                        .world
                        .registry()
                        .unit(death.unit_type)
                        .map_or_else(|| String::from("Unit"), |p| p.display_name.clone());
                    if is_base {
                        self.push_war_log(
                            WarLogKind::BaseDamaged,
                            format!("{unit_label} destroyed!"),
                            Some(dpos),
                        );
                        self.push_minimap_alert(
                            dpos,
                            viewer_team,
                            MinimapAlertStyle::Base,
                            "BASE DESTROYED",
                        );
                        cues.push(StepAudioEvent::Cue(SfxCue::TeamPing, Some(dpos)));
                    } else {
                        self.push_war_log(
                            WarLogKind::UnitDamaged,
                            format!("{unit_label} lost!"),
                            Some(dpos),
                        );
                        self.push_minimap_alert(
                            dpos,
                            viewer_team,
                            MinimapAlertStyle::Unit,
                            "UNIT LOST",
                        );
                    }
                }
            }
            if self.is_stealth_audible_for(
                viewer_team,
                isolated_player,
                observer_reveal_all,
                shroud_disabled,
                death.team,
                None,
                death.actor_stealth,
                death.pos,
            ) {
                if visible_deaths < 3 {
                    cues.push(StepAudioEvent::Cue(
                        SfxCue::Explosion,
                        Some([death.pos.x.to_f32(), death.pos.y.to_f32()]),
                    ));
                }
                visible_deaths += 1;
            }
        }
        // P2SC-003: Surface deterministic SimWorld scenario camera targets and triggered messages.
        if presentation == Presentation::Snapshot {
            if self.mode != GameModeKind::Replay
                && let Some((cam_target, cam_seq)) = self.world.scenario_camera_target()
                && cam_seq > self.last_scenario_camera_seq
            {
                self.last_scenario_camera_seq = cam_seq;
                let map = self.world.map();
                self.input.jump_camera_to(
                    [cam_target.x.to_f32(), cam_target.y.to_f32()],
                    map.world_width().to_f32(),
                    map.world_height().to_f32(),
                );
            }
            let triggered_msgs: Vec<String> = {
                let all_msgs = self.world.scenario_triggered_messages();
                if all_msgs.len() > self.last_scenario_message_count {
                    let slice = all_msgs[self.last_scenario_message_count..].to_vec();
                    self.last_scenario_message_count = all_msgs.len();
                    slice
                } else {
                    Vec::new()
                }
            };
            for msg in triggered_msgs {
                self.push_war_log(WarLogKind::Ping, msg.clone(), None);
                self.receive_remote_chat_message(
                    String::from("Scenario"),
                    viewer_team,
                    false,
                    msg.clone(),
                );
                self.input.toast = Some(TacticalToast {
                    text: msg,
                    is_smart_flank: true,
                    ttl_secs: 6.0,
                });
            }
        }
        let mut visible_shots = 0_usize;
        for shot in &events.shots {
            let shooter_owner = self.world.unit(shot.shooter).map(|u| u.owner);
            if shot.kind == ProjectileKind::Nuke {
                let nuke_jump = self.safe_nuke_jump_pos(
                    viewer_team,
                    isolated_player,
                    shroud_disabled,
                    Some(shot.actor_team),
                    shooter_owner,
                    Some(shot.origin),
                    Some(shot.target_pos),
                );
                if let Some(jump_pos) = nuke_jump {
                    self.push_minimap_alert(
                        jump_pos,
                        viewer_team,
                        MinimapAlertStyle::Nuke,
                        "NUCLEAR LAUNCH",
                    );
                }
                self.push_war_log(WarLogKind::NukeAlert, "Nuclear launch detected!", nuke_jump);
                if !nuke_warned_this_tick {
                    cues.push(StepAudioEvent::Cue(SfxCue::NukeWarning, None));
                    nuke_warned_this_tick = true;
                    if self.input.toast.is_none() {
                        self.input.toast = Some(TacticalToast {
                            text: String::from("Strategic warning: Nuclear launch detected"),
                            is_smart_flank: false,
                            ttl_secs: 5.0,
                        });
                    }
                }
            }
            let audio_anchor = if shot.actor_stealth {
                shot.shooter_pos
            } else {
                shot.origin
            };
            if self.is_stealth_audible_for(
                viewer_team,
                isolated_player,
                observer_reveal_all,
                shroud_disabled,
                shot.actor_team,
                shooter_owner,
                shot.actor_stealth,
                audio_anchor,
            ) {
                if visible_shots < 2 {
                    cues.push(StepAudioEvent::WeaponFire {
                        weapon: shot.weapon,
                        pos: [shot.origin.x.to_f32(), shot.origin.y.to_f32()],
                    });
                }
                visible_shots += 1;
            }
        }

        // Update smoothed adaptive combat intensity [0.0, 1.0] strictly from visible combat events
        #[allow(clippy::cast_precision_loss)]
        let instant_combat = (visible_shots as f32 * 0.14
            + visible_deaths as f32 * 0.35
            + visible_nukes as f32 * 1.0)
            .clamp(0.0, 1.0);
        if instant_combat > self.combat_intensity {
            self.combat_intensity =
                (self.combat_intensity + (instant_combat - self.combat_intensity) * 0.12).min(1.0);
        } else {
            self.combat_intensity = (self.combat_intensity * 0.992).max(0.0);
        }

        self.input.prune_dead_units(&self.world);
        self.input.seed_next_order_id_from_world(&self.world);
        self.sync_active_waypoints();

        if presentation == Presentation::Snapshot {
            // P3CU-007: Recycle the 5 immutable static map Vecs from `prev_snapshot` into the new
            // `curr_snapshot` in O(1) (0 heap allocations, 0 terrain/prop cloning at 60 Hz!),
            // strictly gated on immutable static-map identity.
            let recycled_map_hash = self.prev_snapshot_map_hash;
            let recycled_static =
                StaticMapBuffers::take_from(&mut self.prev_snapshot, recycled_map_hash);
            self.prev_snapshot = std::mem::take(&mut self.curr_snapshot);
            self.prev_snapshot_map_hash = self.curr_snapshot_map_hash;
            self.update_remembered_felled_trees();
            let overlays = self.build_overlay_data();
            let viewer_team = self.active_viewer_team();
            let same_map = recycled_map_hash == self.world_map_hash;
            self.curr_snapshot = build_render_snapshot_reusing_static(
                &self.world,
                viewer_team,
                self.input.camera,
                quality,
                self.time_secs,
                &overlays,
                Some(&mut self.viewer_presentation),
                recycled_static,
                self.world_map_hash,
                same_map,
            );
            self.curr_snapshot_map_hash = self.world_map_hash;
            #[allow(clippy::cast_possible_truncation)]
            self.fog_smoother.update_for_context(
                self.curr_snapshot.fog.as_ref(),
                SIM_STEP_SECS as f32,
                (viewer_team.0, self.match_gen),
            );
            let fog_len = self.curr_snapshot.fog.as_ref().map_or(0, |f| f.cells.len());
            self.fog_smoother
                .copy_into(fog_len, &mut self.curr_snapshot.fog_smooth);
        }

        #[allow(clippy::cast_possible_truncation)]
        let tick_ms = tick_start.elapsed().as_secs_f64() as f32 * 1_000.0;
        self.perf.sim_tick_ms = self.perf.sim_tick_ms * 0.8 + tick_ms * 0.2;
        if self.world.tick().0.is_multiple_of(30) {
            let ram_mb_opt = read_process_rss_mb_opt();
            self.perf.ram_mb_opt = ram_mb_opt;
            self.perf.ram_mb = ram_mb_opt.unwrap_or(0.0);
            self.refresh_mod_profiler();
        }
        cues
    }

    fn refresh_mod_profiler(&mut self) {
        if let Some(sink) = &self.mod_sink {
            self.perf.mod_profiler = sink.profiler_stats();
        }
    }

    /// Returns the immutable `Arc`-shared static map geometry and precomputed terrain fingerprint
    /// for zero-copy `144 Hz` rendering (`RND-006`).
    #[must_use]
    pub const fn shared_map_static(&self) -> &SharedMapStatic {
        &self.shared_map_static
    }

    /// Prepares a [`PreparedFrame`] reusing [`Self::shared_map_static`] to skip per-frame
    /// terrain re-hashing on unchanged maps (`RND-006`).
    #[must_use]
    pub fn prepare_render_frame(
        &self,
        snapshot: &RenderSnapshot,
        width: u32,
        height: u32,
    ) -> PreparedFrame {
        let atlas = active_unit_atlas();
        prepare_frame_with_shared_map(snapshot, &self.shared_map_static, &atlas, width, height)
    }

    /// Smoothly interpolates the current `144 Hz+` display frame directly into reusable buffer
    /// `out`, eliminating per-frame static map deep clones (`RND-006`) while refreshing live
    /// selection, hover, and control-group overlays even while paused.
    pub fn interpolated_snapshot_into(&self, quality: RenderQuality, out: &mut RenderSnapshot) {
        interpolate_snapshots_into(
            &self.prev_snapshot,
            &self.curr_snapshot,
            self.sim_alpha,
            out,
        );
        let hide_tactical = self.input.is_ui_hidden();
        out.camera = self.input.camera;
        out.quality = quality;
        out.time_secs = self.time_secs;
        if hide_tactical {
            out.selection_box = None;
            out.formation_preview = None;
            out.waypoint_chains.clear();
            out.rally_lines.clear();
            out.ghost_routes.clear();
            out.threat_zones.clear();
            out.range_rings.clear();
            out.always_show_hp_bars = false;
            out.show_unit_waypoints = false;
        } else {
            out.selection_box = self.input.selection_box_world();
            out.formation_preview = self.build_render_formation_preview();
            out.waypoint_chains = self.build_render_waypoint_chains();
            out.rally_lines = self.build_render_rally_lines();
            out.ghost_routes.clear();
            out.ghost_routes.extend(
                self.input
                    .active_ghost_routes
                    .iter()
                    .map(|g| g.route.clone()),
            );
            out.threat_zones.clone_from(&self.threat_zones);
            let build_ghost_range = self
                .input
                .build_drag_ghosts
                .last()
                .copied()
                .or(self.input.build_ghost)
                .map(|ghost| {
                    let center = self
                        .world
                        .structure_position(ghost.structure_type, ghost.tile);
                    (ghost.structure_type, [center.x.to_f32(), center.y.to_f32()])
                });
            let suppress_sim_reveal_all =
                self.mode == GameModeKind::Sandbox && !self.sandbox.fog_disabled;
            out.range_rings = collect_overlay_range_rings_for_viewer(
                &self.world,
                self.world.registry(),
                self.active_viewer_team(),
                self.active_viewer_player(),
                self.is_observer_reveal_all(),
                suppress_sim_reveal_all,
                &self.input.selected,
                build_ghost_range,
            );
            out.always_show_hp_bars = self.always_show_hp_bars;
            out.show_unit_waypoints = self.show_unit_waypoints;
        }
        let fog_len = out.fog.as_ref().map_or(0, |f| f.cells.len());
        self.fog_smoother.copy_into(fog_len, &mut out.fog_smooth);
        // Keep selection/hover/group brackets & trailing HP live immediately even while paused
        // (suppressed uniformly when HUD/tactical overlays are hidden, `UI-024`).
        for u in &mut out.units {
            if hide_tactical {
                u.selected = false;
                u.hovered = false;
                u.control_group = None;
                u.trailing_hp_frac = None;
            } else {
                u.selected = self.input.selected.contains(&u.id);
                u.hovered = self.input.hovered == Some(u.id);
                u.control_group = if u.selected {
                    self.input
                        .unit_primary_control_group(u.id)
                        .and_then(|s| u8::try_from(s).ok())
                } else {
                    None
                };
                u.trailing_hp_frac = if self.show_hp_changes {
                    self.trailing_hp.get(&u.id).copied()
                } else {
                    None
                };
            }
        }
    }

    /// Produces a smoothly interpolated [`RenderSnapshot`] for the current display frame (`144 Hz+`),
    /// refreshing live selection, hover, and control-group overlays even while paused.
    #[must_use]
    pub fn interpolated_snapshot(&self, quality: RenderQuality) -> RenderSnapshot {
        let mut snap = RenderSnapshot::default();
        self.interpolated_snapshot_into(quality, &mut snap);
        snap
    }

    /// Returns the team currently viewed by the local camera & HUD.
    #[must_use]
    pub fn active_viewer_team(&self) -> TeamId {
        match self.mode {
            GameModeKind::Sandbox => self.sandbox.active_team,
            GameModeKind::Replay => self.replay.observer_team,
            _ => self.input.local_team,
        }
    }

    /// Returns `true` when the local player slot is configured as `PlayerControl::Observer`
    /// OR this is a 0-human AI-vs-AI Skirmish observer match.
    #[must_use]
    pub fn is_local_observer(&self) -> bool {
        self.local_is_observer
            || self
                .world
                .config()
                .players
                .iter()
                .any(|p| p.id == self.input.local_player && p.control == PlayerControl::Observer)
    }

    /// Returns `true` when the client has unrestricted observer/post-match vision (revealing both
    /// shroud and cloaked enemies — Multiplayer `PlayerControl::Observer`, Sandbox fog off, Replay
    /// `ALL`, Menu background, or post-match Victory/Defeat/Draw inspection). In allied 2v2+ matches
    /// where the local player surrendered while an allied teammate is still active, enemy fog
    /// remains enforced until team elimination or match end.
    #[must_use]
    pub fn is_observer_reveal_all(&self) -> bool {
        if self.mode == GameModeKind::Replay {
            return self.replay.observer_reveal_fog;
        }
        let locally_surrendered =
            self.local_surrendered || self.world.has_surrendered(self.input.local_player);
        let has_active_ally_teammate = locally_surrendered
            && !self.world.is_match_over()
            && !self.world.is_team_eliminated(self.input.local_team)
            && self
                .world
                .config()
                .players
                .iter()
                .any(|p| p.team == self.input.local_team && p.id != self.input.local_player);
        let match_concluded = self.world.is_match_over()
            || matches!(
                self.match_outcome,
                Some(
                    MatchOutcome::Victory { .. }
                        | MatchOutcome::Draw
                        | MatchOutcome::Defeat {
                            winner_team: Some(_)
                        }
                )
            );
        self.is_local_observer()
            || (self.match_outcome.is_some() && match_concluded && !has_active_ally_teammate)
            || self.is_menu_background
            || (self.mode == GameModeKind::Sandbox && self.sandbox.fog_disabled)
    }

    /// Returns `true` when Sandbox fog enforcement is enabled while paused, overriding any
    /// still-pending `SimCommand::SandboxRevealFog { enabled: false }` (`V06`).
    #[must_use]
    pub fn suppress_sim_reveal_all(&self) -> bool {
        self.mode == GameModeKind::Sandbox && !self.sandbox.fog_disabled
    }

    /// Unified client visibility resolver shared by scene rendering, minimap, hover, and picking
    /// for the active viewer.
    #[must_use]
    pub fn effective_unit_visibility(&self, target_id: UnitId) -> rw_sim::UnitVisibility {
        let Some(u) = self.world.unit(target_id) else {
            return rw_sim::UnitVisibility::Hidden;
        };
        if u.is_embarked() {
            return rw_sim::UnitVisibility::Hidden;
        }
        let viewer = self.active_viewer_team();
        let suppress = self.suppress_sim_reveal_all();
        let sim_explicit_reveal = !suppress && self.world.fog().is_explicit_reveal_all(viewer);
        if self.is_observer_reveal_all() || sim_explicit_reveal {
            return rw_sim::UnitVisibility::Visible;
        }
        if !self.world.shares_fog_with_allies()
            && let Some(vp) = self.active_viewer_player()
        {
            if u.owner == vp {
                return rw_sim::UnitVisibility::Visible;
            }
            return if suppress {
                self.world
                    .unit_visibility_for_player_ignoring_reveal_all(vp, target_id)
            } else {
                self.world.unit_visibility_for_player(vp, target_id)
            };
        }
        if u.team == viewer {
            return rw_sim::UnitVisibility::Visible;
        }
        if suppress {
            self.world
                .unit_visibility_ignoring_reveal_all(viewer, target_id)
        } else {
            self.world.unit_visibility(viewer, target_id)
        }
    }

    /// Returns `true` when shroud is fully lifted for the active viewer (observer/post-match
    /// reveal, `FogMode::None`, or `SandboxRevealFog` active for the viewer team).
    #[must_use]
    pub fn effective_reveal_all_fog(&self) -> bool {
        if self.mode == GameModeKind::Sandbox && !self.sandbox.fog_disabled {
            return self.world.config().effective_fog_mode() == FogMode::None;
        }
        self.is_observer_reveal_all()
            || self.world.config().effective_fog_mode() == FogMode::None
            || self.world.fog().is_reveal_all(self.active_viewer_team())
    }

    /// Returns `true` when the active Sandbox match has underlying Fog-of-War rules enabled
    /// (`FogMode::Regular` or `FogMode::Los`) so toggling shroud On/Off is physically possible (`UI-020`).
    #[must_use]
    pub fn sandbox_fog_toggle_available(&self) -> bool {
        self.world.config().effective_fog_mode() != FogMode::None
    }

    /// Toggles Sandbox fog-of-war shroud immediately (even while paused) and queues the
    /// authoritative [`SimCommand::SandboxRevealFog`] for deterministic `.rwr` recording.
    ///
    /// When the match was launched with `FogMode::None`, keeps `sandbox.fog_disabled = true`
    /// so the UI never claims fog is On while the battlefield remains fully revealed (`UI-020`).
    pub fn set_sandbox_fog_disabled(&mut self, disabled: bool, quality: RenderQuality) {
        if !self.sandbox_fog_toggle_available() {
            self.sandbox.fog_disabled = true;
            self.input.sandbox_fog_override = (self.mode == GameModeKind::Sandbox).then_some(true);
            return;
        }
        self.sandbox.fog_disabled = disabled;
        self.input.sandbox_fog_override =
            (self.mode == GameModeKind::Sandbox).then_some(self.sandbox.fog_disabled);
        self.input.hovered = None;
        self.pending_commands.push(SimCommand::SandboxRevealFog {
            team: self.sandbox.active_team,
            enabled: disabled,
        });
        self.snap_fog_smoother();
        self.refresh_snapshot_now(quality);
    }

    /// Returns sorted distinct teams participating in this match (used by Replay perspective switcher).
    #[must_use]
    pub fn participating_teams(&self) -> Vec<TeamId> {
        let mut teams: Vec<TeamId> = self
            .world
            .config()
            .players
            .iter()
            .filter(|p| p.control != PlayerControl::Observer)
            .map(|p| p.team)
            .collect();
        teams.sort_by_key(|t| t.0);
        teams.dedup();
        teams
    }

    /// Switches Replay perspective between `None` (`ALL` full reveal) and `Some(team)` (authentic
    /// Fog-of-War perspective for `team`), syncing local input team, clearing stale selection,
    /// snapping temporal fog, and refreshing snapshots.
    pub fn set_replay_perspective(&mut self, team: Option<TeamId>, quality: RenderQuality) {
        self.replay.observer_reveal_fog = team.is_none();
        if let Some(t) = team {
            self.replay.observer_team = t;
        }
        self.reset_replay_view();
        self.snap_fog_smoother();
        self.refresh_snapshot_now(quality);
    }

    fn reset_replay_view(&mut self) {
        let team = self.replay.observer_team;
        self.input.local_team = team;
        self.input.local_player = participant(&self.world, team).unwrap_or(PlayerId(u8::MAX));
        self.input.replay_viewer = Some((team, self.replay.observer_reveal_fog));
        self.input.on_focus_lost();
        self.input.selected.clear();
        self.input.hovered = None;
        self.input.active_subgroup_type = None;
        self.input.control_groups = Default::default();
        self.input.camera_bookmarks = Default::default();
        self.input.pings.clear();
        self.input.toast = None;
        self.input.chat_log.clear();
        self.input.last_event_world_pos = None;
        self.input.active_ghost_routes.clear();
        self.input.unit_waypoint_chains.clear();
        self.input.pending_area_orders.clear();
        self.active_waypoints.clear();
        self.tactical_pings.clear();
        self.chat_messages.clear();
        self.notification_jump_history.clear();
        self.notification_jump_cursor = 0;
        self.war_log.clear();
        self.war_log_damage_cooldowns.clear();
        self.trailing_hp.clear();
        self.prev_hp_frac.clear();
        self.viewer_presentation = rw_render::ViewerPresentation::default();
        self.combat_intensity = 0.;
    }

    /// Revalidates an asynchronously produced `MicroAssist` retreat command against live world
    /// state (`SA026`/`AIY020`) so stale worker results never overwrite newer player orders,
    /// `ForcedDirect` moves, or wrong-team units after a perspective switch.
    fn revalidate_micro_command(&self, cmd: SimCommand) -> Option<SimCommand> {
        let local_player = self.input.local_player;
        let local_team = self.input.local_team;
        let unit_ok = |uid: UnitId| -> bool {
            let Some(u) = self.world.unit(uid) else {
                return false;
            };
            if u.team != local_team
                || u.owner != local_player
                || u.is_embarked()
                || u.is_deployed
                || matches!(
                    u.stance,
                    rw_types::Stance::HoldFire | rw_types::Stance::ReturnFire
                )
            {
                return false;
            }
            match &u.order {
                rw_sim::UnitOrder::Idle => true,
                rw_sim::UnitOrder::Move { policy, .. }
                | rw_sim::UnitOrder::AttackMove { policy, .. } => !policy.is_forced_direct(),
                _ => false,
            }
        };
        match cmd {
            SimCommand::MoveSquad {
                team,
                order_id,
                squad_id,
                units,
                destination,
                policy,
                formation,
                queued,
            } => {
                if team != local_team {
                    return None;
                }
                let live: Vec<UnitId> = units.into_iter().filter(|&id| unit_ok(id)).collect();
                (!live.is_empty()).then_some(SimCommand::MoveSquad {
                    team,
                    order_id,
                    squad_id,
                    units: live,
                    destination,
                    policy,
                    formation,
                    queued,
                })
            }
            other => Some(other),
        }
    }

    /// Marks the temporal fog smoother to snap instantaneously on the next fog update.
    pub const fn snap_fog_smoother(&mut self) {
        self.fog_smoother.reset();
    }

    /// Computes a fog-safe Spacebar tactical jump coordinate for a nuclear launch event:
    /// - Friendly launches or full-reveal observers may jump to `target_pos` (or `origin`).
    /// - Enemy launches under fog ONLY record `target_pos` or `origin` if that tile is actively
    ///   [`FogState::Visible`] (never leaking an exact fogged aim coordinate via Spacebar!).
    #[allow(clippy::too_many_arguments)]
    fn safe_nuke_jump_pos(
        &self,
        viewer_team: TeamId,
        viewer_player: Option<PlayerId>,
        shroud_disabled: bool,
        launcher_team: Option<TeamId>,
        launcher_owner: Option<PlayerId>,
        origin: Option<Vec2Fx>,
        target_pos: Option<Vec2Fx>,
    ) -> Option<[f32; 2]> {
        let isolated_player = (!self.world.shares_fog_with_allies())
            .then_some(viewer_player)
            .flatten();
        let is_own_launch = if let Some(vp) = isolated_player {
            launcher_owner == Some(vp)
        } else {
            launcher_team == Some(viewer_team)
        };
        if shroud_disabled || is_own_launch {
            return target_pos.or(origin).map(|p| [p.x.to_f32(), p.y.to_f32()]);
        }
        if let Some(tp) = target_pos
            && self.is_pos_visible_for(viewer_team, isolated_player, false, tp)
        {
            return Some([tp.x.to_f32(), tp.y.to_f32()]);
        }
        if let Some(orig) = origin
            && self.is_pos_visible_for(viewer_team, isolated_player, false, orig)
        {
            return Some([orig.x.to_f32(), orig.y.to_f32()]);
        }
        None
    }

    /// Switches active Sandbox team, clears stale selection/control groups/command state, syncs
    /// input controller & fog reveal toggle, and refreshes the snapshot immediately.
    pub fn set_sandbox_team(&mut self, team: TeamId) {
        if let Some(player) = participant(&self.world, team) {
            self.select_sandbox_player(team, player);
        }
    }

    fn sync_sandbox_alliance(&mut self) {
        if self.mode != GameModeKind::Sandbox {
            return;
        }
        let Some(team) = self
            .world
            .config()
            .players
            .iter()
            .find(|p| p.id == self.input.local_player)
            .map(|p| p.team)
        else {
            return;
        };
        if team == self.sandbox.active_team && team == self.input.local_team {
            return;
        }
        self.sandbox.active_team = team;
        self.input.local_team = team;
        self.cancel_inflight_async_micro();
        if let Some(micro) = &mut self.micro_assist {
            micro.set_perspective(team, Some(self.input.local_player));
        }
        self.snap_fog_smoother();
    }

    pub(crate) fn select_sandbox_player(&mut self, team: TeamId, player: PlayerId) {
        self.sandbox.active_team = team;
        self.input.pending_area_orders.clear();
        self.input.unit_waypoint_chains.clear();
        self.input.local_team = team;
        self.input.local_player = player;
        self.input.selected.clear();
        self.input.hovered = None;
        for group in &mut self.input.control_groups {
            group.clear();
        }
        self.input.active_subgroup_type = None;
        self.input.mode = CommandMode::Normal;
        self.input.build_ghost = None;
        self.input.cancel_build_drag();
        self.cancel_inflight_async_micro();
        if let Some(micro) = &mut self.micro_assist {
            micro.set_perspective(team, Some(self.input.local_player));
        }
        self.snap_fog_smoother();
        self.pending_commands.push(SimCommand::SandboxRevealFog {
            team,
            enabled: self.sandbox.fog_disabled,
        });
        self.refresh_snapshot_now(self.curr_snapshot.quality);
    }

    /// Formats the match clock as `MM:SS` from deterministic `60 Hz` ticks.
    #[must_use]
    pub fn formatted_match_timer(&self) -> String {
        let total_secs = self.world.tick().0 / u64::from(SIM_TICK_HZ);
        let mins = total_secs / 60;
        let secs = total_secs % 60;
        format!("{mins:02}:{secs:02}")
    }

    /// Returns the active viewer's [`PlayerId`] when inspecting their own live player slot
    /// (returns `None` in Replay, Observer, or Sandbox cross-team inspection modes).
    #[must_use]
    pub fn active_viewer_player(&self) -> Option<PlayerId> {
        if self.mode == GameModeKind::Replay || self.is_local_observer() {
            return None;
        }
        let viewer_team = self.active_viewer_team();
        if viewer_team == self.input.local_team {
            Some(self.input.local_player)
        } else {
            None
        }
    }

    /// Counts live mobile units including passengers and structures owned by `player`.
    #[must_use]
    pub fn player_unit_counts(&self, player: PlayerId) -> (u32, u32) {
        let mut mobile = 0_u32;
        let mut structures = 0_u32;
        for u in self.world.units().dense_slice() {
            if u.owner == player {
                if u.is_structure {
                    structures += 1;
                } else {
                    mobile += 1;
                }
            }
        }
        (mobile, structures)
    }

    /// Computes passive income per second for `player` directly in O(N).
    #[must_use]
    pub fn player_income_per_sec(&self, player: PlayerId) -> i32 {
        self.world.player_income_per_sec(player)
    }

    /// Counts live units and structures for `team`.
    #[must_use]
    pub fn team_unit_counts(&self, team: TeamId) -> (u32, u32) {
        let mut mobile = 0_u32;
        let mut structures = 0_u32;
        for u in self.world.units().dense_slice() {
            if u.team == team {
                if u.is_structure {
                    structures += 1;
                } else {
                    mobile += 1;
                }
            }
        }
        (mobile, structures)
    }

    /// Computes passive income per second for `team` directly in O(N) without cloning a snapshot.
    #[must_use]
    pub fn team_income_per_sec(&self, team: TeamId) -> i32 {
        self.world.team_income_per_sec(team)
    }

    /// Returns replay total ticks (`0` if not in replay mode).
    #[must_use]
    pub fn replay_total_ticks(&self) -> u64 {
        self.replay
            .timeline
            .as_ref()
            .map_or(0, |timeline| timeline.replay().header.total_ticks)
    }

    /// Restores this match runner bit-identically from a [`MatchSave`] received over
    /// [`rw_net::NetMessage::StateResyncEpoch`], re-attaching deterministic Luau mod hooks so the
    /// reconnecting peer matches the Host's BLAKE3 `SimChecksums` 100% before resuming lockstep.
    ///
    /// # Errors
    /// Returns an error string if world reconstruction fails or the restored BLAKE3 checksum
    /// diverges from `save.expected_checksum`.
    pub fn apply_state_resync(
        &mut self,
        save: &MatchSave,
        map_entry: &MapCatalogEntry,
        registry: &Arc<BakedRegistry>,
        mod_sink: Option<ClientModSink>,
        quality: RenderQuality,
    ) -> Result<Tick, String> {
        self.apply_state_resync_with_mode(save, map_entry, registry, mod_sink, quality, None)
    }

    /// Restores this match runner bit-identically from a [`MatchSave`] received over
    /// [`rw_net::NetMessage::StateResyncEpoch`], applying optional [`rw_modding::GameModeProto`]
    /// survival roster overrides (`DA-005`).
    ///
    /// # Errors
    /// Returns an error string if world reconstruction fails or the restored BLAKE3 checksum
    /// diverges from `save.expected_checksum`.
    #[expect(
        clippy::too_many_lines,
        reason = "isolated resync validation, world replacement, continuation setup, and rule sync"
    )]
    pub fn apply_state_resync_with_mode(
        &mut self,
        save: &MatchSave,
        map_entry: &MapCatalogEntry,
        registry: &Arc<BakedRegistry>,
        mut mod_sink: Option<ClientModSink>,
        quality: RenderQuality,
        game_mode_proto: Option<&rw_modding::GameModeProto>,
    ) -> Result<Tick, String> {
        // Rebuild in isolation. A rejected checkpoint must leave the running peer intact.
        let mut restored = Self::start_match_with_mode(
            map_entry,
            Arc::clone(registry),
            save.replay.header.config.clone(),
            self.mode,
            quality,
            save.replay.header.config.nukes_enabled,
            save.shared_control,
            game_mode_proto,
        );
        restored.input.local_player = self.input.local_player;
        restored.input.local_team = self.input.local_team;
        restored.local_is_observer = self.local_is_observer;
        let recorder = restored.reconstruct_history(
            save,
            map_entry,
            Arc::clone(registry),
            &mut mod_sink,
            game_mode_proto,
        )?;
        // Validate the complete saved AI commander set upfront BEFORE mutating `self` so any
        // duplicate, unassigned, or malformed AI blob leaves the running peer completely intact.
        restored.validate_saved_ai_commander_states(&save.ai_commander_states)?;
        let target_tick = restored.world.tick();
        let restored_tick_zero = target_tick == Tick::ZERO;
        self.world = restored.world;
        self.world_map_hash = restored.world_map_hash;
        self.prev_snapshot = restored.prev_snapshot;
        self.prev_snapshot_map_hash = restored.prev_snapshot_map_hash;
        self.curr_snapshot = restored.curr_snapshot;
        self.curr_snapshot_map_hash = restored.curr_snapshot_map_hash;
        self.shared_map_static = restored.shared_map_static;
        self.initial_match_config = restored.initial_match_config;
        self.map_name = restored.map_name;
        self.map_hash = restored.map_hash;
        self.team_stats = restored.team_stats;
        self.player_stats = restored.player_stats;
        self.stat_owners = restored.stat_owners;
        self.dead_stat_owners = restored.dead_stat_owners;
        self.cast_times = restored.cast_times;
        self.viewer_presentation = rw_render::ViewerPresentation::default();
        self.prev_player_credits = restored.prev_player_credits;
        self.timeline_samples = restored.timeline_samples;
        self.player_timeline_samples = restored.player_timeline_samples;
        self.last_scenario_camera_seq = self
            .world
            .scenario_camera_target()
            .map_or(0, |(_, seq)| seq);
        self.last_scenario_message_count = self.world.scenario_triggered_messages().len();
        self.mod_sink = mod_sink;
        self.cancel_inflight_async_micro();
        // RC3267/RC3268: Discard stale pre-resync SmartPathBridge route refinements already
        // drained into `pending_commands` while preserving ordinary unsent local player orders,
        // and schedule an immediate `SmartPathBridge` reset before the next async drain.
        self.pending_commands.retain(|cmd| {
            !matches!(
                cmd,
                SimCommand::RefineRoute { .. }
                    | SimCommand::Player {
                        command: PlayerCommand::RefineRoute { .. },
                        ..
                    }
            )
        });
        self.path_bridge_needs_reset = true;
        self.install_continuation(save, recorder);
        self.pending_starting_force_cmds.clear();
        if self.mode == GameModeKind::Multiplayer && restored_tick_zero {
            // P2CU-026: Live Multiplayer clears `scheduled_commands` on resync so only lockstep
            // frames run in the new epoch; preserve genuine Tick-0 opening-force spawns carried
            // by a Host Tick-0 resync while keeping arbitrary or fog-restricted orders out of
            // the opening queue (non-Multiplayer modes keep all orders strictly in
            // `scheduled_commands` with their exact `respect_fog` policy and no duplication).
            let (mut resumed, _) = save.resume_commands_with_fog();
            if let Some(tick0) = resumed.remove(&Tick::ZERO) {
                self.pending_starting_force_cmds = tick0
                    .into_iter()
                    .filter(|(cmd, respect_fog)| {
                        !*respect_fog
                            && matches!(
                                cmd,
                                ReplayCommand::SandboxSpawnUnit { .. }
                                    | ReplayCommand::SandboxSpawnUnitOwned { .. }
                            )
                    })
                    .map(|(cmd, _)| cmd.to_sim_command())
                    .collect();
            }
        }
        // Re-sync match rules, observer flag, AI commander state, and transient UI/outcome/HP state!
        self.shared_control = save.shared_control;
        self.input.shared_control = self.shared_control;
        self.nukes_enabled = self.world.config().nukes_enabled && self.world.nukes_allowed();
        self.local_is_observer = match self.mode {
            GameModeKind::Skirmish => !self
                .world
                .config()
                .players
                .iter()
                .any(|p| p.control == PlayerControl::Human),
            GameModeKind::Multiplayer => self.world.is_player_observer(self.input.local_player),
            GameModeKind::Sandbox | GameModeKind::Replay => false,
        };
        self.input.set_observer_override(self.is_local_observer());
        let saved_diffs = resolve_save_ai_difficulties(save);
        for (pid, diff) in saved_diffs {
            self.ai_difficulties.insert(pid, diff);
        }
        self.restore_saved_ai_commander_states(&save.ai_commander_states)?;
        self.sync_ai_frozen_flags();
        self.match_outcome = restored.match_outcome;
        self.result_summary = restored.result_summary;
        self.outcome_dismissed = false;
        self.trailing_hp.clear();
        self.prev_hp_frac.clear();
        self.war_log_damage_cooldowns.clear();
        self.lockstep_wait_since = None;
        self.lockstep_waiting_peer_labels.clear();
        self.last_path_ambush_check_tick = target_tick.0;
        self.last_path_prune_tick = target_tick.0;

        self.input.prune_dead_units(&self.world);
        self.input.seed_next_order_id_from_world(&self.world);
        self.input.unit_waypoint_chains.clear();
        self.input.active_ghost_routes.clear();
        self.active_waypoints.clear();
        self.input.mode = crate::input::CommandMode::Normal;
        self.input.build_ghost = None;
        self.input.on_focus_lost();
        self.restore_personal_outcome(false);
        self.last_sent_lockstep_tick = None;
        self.mp_disconnect_banner = None;
        self.can_reconnect_mp = false;
        self.reconnecting_mp = false;
        self.was_p2p_connected = true;
        self.paused = false;
        self.accumulator_secs = 0.0;
        self.refresh_mod_profiler();
        self.remembered_felled_trees.clear();
        self.snap_fog_smoother();
        self.refresh_snapshot_now(quality);
        self.shared_map_static = self.curr_snapshot.extract_shared_map();
        Ok(target_tick)
    }

    /// Restore through the same verified event stream used for playback. Sampling
    /// during this single pass preserves spent income, casualties and graph compaction.
    #[allow(clippy::too_many_lines)]
    fn reconstruct_history(
        &mut self,
        save: &MatchSave,
        map: &MapCatalogEntry,
        registry: Arc<BakedRegistry>,
        sink: &mut Option<ClientModSink>,
        game_mode_proto: Option<&rw_modding::GameModeProto>,
    ) -> Result<ReplayRecorder, String> {
        let mut replay = save.replay.clone();
        if replay.header.total_ticks != save.expected_checksum.tick.0 {
            return Err("Save checkpoint does not match the recorded duration".into());
        }
        if replay.checkpoints.last() != Some(&save.expected_checksum) {
            replay.checkpoints.push(save.expected_checksum);
        }
        let player = ReplayPlayer::with_assets_and_mode(
            replay,
            Some(map.map.clone()),
            Some(registry),
            game_mode_proto.cloned(),
        )
        .map_err(|e| format!("Save load failed: {e}"))?;
        let (world, mut timeline) = player
            .into_timeline()
            .map_err(|e| format!("Save load failed: {e}"))?;
        // An allied commander can concede while teammates keep playing.
        // Freeze their local chart at the same boundary as in live play.
        let concession = timeline.replay().frames.iter().find(|frame| {
            frame.commands.iter().any(|cmd| matches!(cmd,
                ReplayCommand::Stamped(StampedCommand { player, command: PlayerCommand::Surrender, .. })
                if *player == self.input.local_player))
        }).map(|frame| frame.tick);
        self.world = world;
        self.world_map_hash = static_map_content_hash(self.world.map());
        // Re-seed starting credits stats from the reconstructed world so saved initial
        // credits/overrides match the authoritative simulation.
        self.team_stats.clear();
        self.player_stats.clear();
        self.prev_player_credits.clear();
        let players_snapshot = self.world.config().players.clone();
        for slot in &players_snapshot {
            if slot.control == PlayerControl::Observer {
                continue;
            }
            let credits = self.world.player_credits(slot.id);
            self.player_stats.insert(
                slot.id,
                TeamMatchStats {
                    team: slot.team,
                    name: slot.name.clone(),
                    total_credits_earned: i64::from(credits.max(0)),
                    ..TeamMatchStats::default()
                },
            );
            self.prev_player_credits.insert(slot.id, credits);
            let team_entry = self
                .team_stats
                .entry(slot.team)
                .or_insert_with(|| TeamMatchStats {
                    team: slot.team,
                    name: format_team_stats_name(&players_snapshot, slot.team),
                    total_credits_earned: 0,
                    ..TeamMatchStats::default()
                });
            team_entry.total_credits_earned = team_entry
                .total_credits_earned
                .saturating_add(i64::from(credits.max(0)));
        }
        self.timeline_samples.clear();
        self.player_timeline_samples.clear();
        self.record_timeline_sample_now();
        while let Some(events) = timeline
            .step(
                &mut self.world,
                sink.as_mut().map(|s| s as &mut dyn rw_sim::ModEventSink),
            )
            .map_err(|report| {
                format!(
                    "Save checksum mismatch at tick {}: {}",
                    report.tick.0,
                    report.diverged_subsystems.join(", ")
                )
            })?
        {
            self.local_surrendered |= concession == Some(events.tick);
            self.sync_sandbox_alliance();
            self.record_step_stats(&events);
        }
        let actual_world_pending: Vec<StampedCommand> = self
            .world
            .pending_commands()
            .values()
            .flat_map(|cmds| cmds.iter().cloned())
            .collect();
        if actual_world_pending != save.world_pending_commands {
            return Err(format!(
                "Save load failed: restored world pending_commands ({}) do not match saved world_pending_commands ({})",
                actual_world_pending.len(),
                save.world_pending_commands.len()
            ));
        }
        let actual = self.world.checksums();
        if let Some(report) = rw_net::compare_checksums(
            save.expected_checksum.tick,
            PlayerId(0),
            save.expected_checksum,
            PlayerId(1),
            actual,
        ) {
            return Err(format!(
                "Save checksum mismatch at tick {}: {}",
                report.tick.0,
                report.diverged_subsystems.join(", ")
            ));
        }
        save.resume_recorder(&self.world).map_err(|e| e.to_string())
    }

    fn install_continuation(&mut self, save: &MatchSave, recorder: ReplayRecorder) {
        self.recorder = Some(recorder);
        self.authority = CommandAuthority::from_recording(&save.replay);
        if self.mode != GameModeKind::Multiplayer {
            self.pending_commands.clear();
            self.pending_ai_commands.clear();
        }
        (self.scheduled_commands, self.replay_seq) = save.resume_commands_with_fog();
        // Live lockstep peers receive only acknowledged commands through their new epoch.
        if self.mode == GameModeKind::Multiplayer {
            self.scheduled_commands.clear();
        }
    }

    /// Refreshes `curr_snapshot` immediately after UI/sandbox state mutations.
    pub fn refresh_snapshot_now(&mut self, quality: RenderQuality) {
        self.update_remembered_felled_trees();
        let overlays = self.build_overlay_data();
        let viewer_team = self.active_viewer_team();
        let curr_same_map = self.curr_snapshot_map_hash == self.world_map_hash;
        let recycled_static =
            StaticMapBuffers::take_from(&mut self.curr_snapshot, self.curr_snapshot_map_hash);
        self.curr_snapshot = build_render_snapshot_reusing_static(
            &self.world,
            viewer_team,
            self.input.camera,
            quality,
            self.time_secs,
            &overlays,
            Some(&mut self.viewer_presentation),
            recycled_static,
            self.world_map_hash,
            curr_same_map,
        );
        self.curr_snapshot_map_hash = self.world_map_hash;
        self.fog_smoother.update_for_context(
            self.curr_snapshot.fog.as_ref(),
            0.0,
            (viewer_team.0, self.match_gen),
        );
        let fog_len = self.curr_snapshot.fog.as_ref().map_or(0, |f| f.cells.len());
        self.fog_smoother
            .copy_into(fog_len, &mut self.curr_snapshot.fog_smooth);
        let prev_same_map = self.prev_snapshot_map_hash == self.curr_snapshot_map_hash;
        clone_snapshot_reusing_static(&self.curr_snapshot, &mut self.prev_snapshot, prev_same_map);
        self.prev_snapshot_map_hash = self.curr_snapshot_map_hash;
    }

    fn restore_personal_outcome(&mut self, dismissed: bool) {
        self.local_surrendered = self.authority.conceded(self.input.local_player);
        if self.match_outcome.is_some() {
            self.outcome_dismissed = dismissed;
            return;
        }
        if self.world.is_defeat() && self.mode != GameModeKind::Sandbox {
            self.match_outcome = Some(MatchOutcome::Defeat {
                winner_team: self.world.winner_team(),
            });
            self.freeze_result(self.world.tick());
            self.outcome_dismissed = dismissed;
            return;
        }
        if self.local_surrendered && !self.is_local_observer() && self.mode != GameModeKind::Sandbox
        {
            self.match_outcome = Some(MatchOutcome::Defeat {
                winner_team: self.world.winner_team(),
            });
            self.freeze_result(self.world.tick());
            self.outcome_dismissed = dismissed;
        }
    }

    fn freeze_result(&mut self, tick: Tick) {
        if self.result_summary.is_some() {
            return;
        }
        let winner = match self.match_outcome {
            Some(MatchOutcome::Victory { winner_team }) => Some(winner_team),
            Some(MatchOutcome::Defeat { winner_team }) => winner_team,
            _ => None,
        };
        self.result_summary = Some(MatchResultSummary {
            tick,
            elapsed_secs: tick.0 / u64::from(SIM_TICK_HZ),
            winner,
            defeated: self
                .team_stats
                .keys()
                .copied()
                .filter(|&t| self.world.is_team_eliminated(t))
                .collect(),
            teams: self.team_stats.clone(),
            players: self.player_stats.clone(),
        });
        self.surrender_prompt = None;
    }

    fn count_stat(
        &mut self,
        team: TeamId,
        unit: Option<UnitId>,
        update: impl Fn(&mut TeamMatchStats),
    ) {
        if team == rw_sim::world::NEUTRAL_TEAM {
            return;
        }
        update(
            self.team_stats
                .entry(team)
                .or_insert_with(|| TeamMatchStats {
                    name: format!("Team {}", u16::from(team.0) + 1),
                    team,
                    ..TeamMatchStats::default()
                }),
        );
        if let Some(owner) = unit.and_then(|id| self.stat_owners.get(&id))
            && let Some(row) = self.player_stats.get_mut(owner)
        {
            update(row);
        }
    }

    fn record_cast_times(&mut self, events: &rw_sim::TickEvents) {
        use rw_types::AbilityEffect as Effect;
        for death in &events.deaths {
            self.cast_times.remove(&death.unit);
        }
        for cast in &events.abilities {
            let Some(unit) = self.world.unit(cast.caster) else {
                continue;
            };
            // The first update has already run. A modular hull receives the
            // forwarded request one update later, with its timer still full.
            match cast.parameters.effect {
                Effect::Blink => {
                    let started = self.world.unit_profile(unit.unit_type).max_module_slots == 0;
                    self.cast_times.entry(unit.id).or_default().blink =
                        unit.blink_cast_ticks.saturating_add(u16::from(started));
                }
                Effect::InstallBlink => {
                    self.cast_times.entry(unit.id).or_default().install =
                        unit.blink_install_ticks.saturating_add(1);
                }
                Effect::Transform => {
                    self.cast_times.entry(unit.id).or_default().transform =
                        unit.transform_ticks.saturating_add(1);
                }
                Effect::BugBeeExplode => {
                    self.cast_times.entry(unit.id).or_default().bee_explode =
                        unit.bee_explode_ticks.saturating_add(1);
                }
                Effect::SpawnPods => {
                    self.cast_times.entry(unit.id).or_default().scout_bot =
                        unit.scout_bot_cast_ticks.saturating_add(1);
                }
                _ => {}
            }
        }
    }

    pub(crate) fn cast_times(&self, unit: UnitId) -> CastTimes {
        self.cast_times.get(&unit).copied().unwrap_or_default()
    }

    fn record_step_stats(&mut self, events: &rw_sim::TickEvents) {
        self.record_cast_times(events);
        let had_outcome_before = self.result_summary.is_some();
        self.update_match_stats_and_outcome(events);
        let post_tick = self.world.tick().0;
        if post_tick == 1
            && self
                .timeline_samples
                .first()
                .is_some_and(|first| first.tick == 0)
        {
            let refreshed = self.compute_current_team_metrics();
            let refreshed_players = self.compute_current_player_metrics();
            if let Some(first) = self.timeline_samples.first_mut() {
                first.teams = refreshed;
            }
            if let Some(first_p) = self.player_timeline_samples.first_mut()
                && first_p.tick == 0
            {
                first_p.players = refreshed_players;
            }
        }
        let outcome_just_set = !had_outcome_before && self.match_outcome.is_some();
        if outcome_just_set {
            self.freeze_result(self.world.tick());
        }
        if outcome_just_set
            || (!had_outcome_before
                && post_tick > 0
                && post_tick.is_multiple_of(TIMELINE_SAMPLE_INTERVAL_TICKS))
        {
            self.record_timeline_sample_now();
        }
    }

    /// Records categorized gross credit earnings emitted at the authoritative simulation source.
    /// Spending, transfers, and refunds never affect `total_credits_earned`, and player earnings
    /// always sum cleanly to team earnings.
    fn record_earnings(&mut self, events: &rw_sim::TickEvents) {
        for earning in &events.credit_earnings {
            let amount = i64::from(earning.amount.max(0));
            if amount == 0 {
                continue;
            }
            if let Some(stat) = self.player_stats.get_mut(&earning.player) {
                stat.total_credits_earned = stat.total_credits_earned.saturating_add(amount);
            }
            if let Some(team) = self.team_stats.get_mut(&earning.team) {
                team.total_credits_earned = team.total_credits_earned.saturating_add(amount);
            }
        }
        for &id in self.player_stats.keys() {
            self.prev_player_credits
                .insert(id, self.world.player_credits(id));
        }
    }

    fn update_match_stats_and_outcome(&mut self, events: &rw_sim::TickEvents) {
        const STAT_OWNER_EVICT_GRACE_TICKS: u64 = 600;
        let cur_tick = self.world.tick();
        if self.result_summary.is_some() {
            return;
        }
        for id in events
            .spawned
            .iter()
            .map(|e| e.unit)
            .chain(events.captures.iter().map(|e| e.unit))
        {
            if let Some(unit) = self.world.unit(id)
                && unit.team != rw_sim::world::NEUTRAL_TEAM
            {
                self.stat_owners.insert(id, unit.owner);
            }
        }
        for prod in &events.production_completed {
            self.count_stat(prod.team, Some(prod.unit), |st| {
                st.units_built = st.units_built.saturating_add(1);
            });
        }
        for death in &events.deaths {
            self.dead_stat_owners.push_back((cur_tick, death.unit));
            // Exclude neutral props/crates (`TeamId(255)`) from participant statistics (`T2-M9`).
            if death.team == rw_sim::world::NEUTRAL_TEAM {
                continue;
            }
            let building = self.world.unit_profile(death.unit_type).is_structure;
            let experimental = self.is_unit_type_experimental(death.unit_type);
            self.count_stat(death.team, Some(death.unit), |st| {
                let lost = if building {
                    &mut st.buildings_lost
                } else if experimental {
                    &mut st.experimentals_lost
                } else {
                    &mut st.units_lost
                };
                *lost = lost.saturating_add(1);
            });
            let killer_team = death.killer_team.or_else(|| {
                death
                    .killer
                    .and_then(|id| self.world.unit(id).map(|u| u.team))
            });
            if let Some(team) = killer_team
                && team != death.team
                && team != rw_sim::world::NEUTRAL_TEAM
            {
                self.count_stat(team, death.killer, |st| {
                    st.enemies_destroyed = st.enemies_destroyed.saturating_add(1);
                    let kills = if building {
                        &mut st.buildings_killed
                    } else if experimental {
                        &mut st.experimentals_killed
                    } else {
                        &mut st.units_killed
                    };
                    *kills = kills.saturating_add(1);
                });
            }
        }
        // Handles include a generation. Retain the last owner across a safe projectile-flight
        // grace window (600 ticks = 10 s), then evict so `stat_owners` stays bounded (`[M-3]`).
        while let Some(&(dead_tick, dead_id)) = self.dead_stat_owners.front() {
            if cur_tick.0.saturating_sub(dead_tick.0) < STAT_OWNER_EVICT_GRACE_TICKS {
                break;
            }
            self.dead_stat_owners.pop_front();
            if self.world.unit(dead_id).is_none() {
                self.stat_owners.remove(&dead_id);
            }
        }
        self.record_earnings(events);
        self.detect_outcome();
    }

    fn detect_outcome(&mut self) {
        if self.is_menu_background
            || !matches!(
                self.mode,
                GameModeKind::Skirmish | GameModeKind::Multiplayer
            )
            || self.match_outcome.is_some()
            || self.world.tick().0 == 0
        {
            return;
        }

        let local_team = self.input.local_team;
        // Honor authoritative deterministic `SimWorld` victory / draw / elimination rules first
        // (`AllFactoriesAndBuilders`, `CommandCenterOnly`, `Annihilation`, `CustomScript`).
        if self.world.is_draw() {
            self.input.show_pause_menu = false;
            self.input.show_in_game_settings = false;
            self.input.show_keybinds_overlay = false;
            self.match_outcome = Some(MatchOutcome::Draw);
            self.outcome_dismissed = false;
            return;
        }
        if let Some(winner) = self.world.winner_team() {
            self.input.show_pause_menu = false;
            self.input.show_in_game_settings = false;
            self.input.show_keybinds_overlay = false;
            self.match_outcome = Some(if self.is_local_observer() || winner == local_team {
                MatchOutcome::Victory {
                    winner_team: winner,
                }
            } else {
                MatchOutcome::Defeat {
                    winner_team: Some(winner),
                }
            });
            self.outcome_dismissed = false;
            return;
        }
        if self.world.is_defeat()
            || (!self.is_local_observer()
                && (self.local_surrendered || self.world.is_team_eliminated(local_team)))
        {
            let winner_team = self.world.winner_team();
            self.input.show_pause_menu = false;
            self.input.show_in_game_settings = false;
            self.input.show_keybinds_overlay = false;
            self.match_outcome = Some(MatchOutcome::Defeat { winner_team });
            self.outcome_dismissed = false;
        }
    }

    fn build_render_formation_preview(&self) -> Option<RenderFormationPreview> {
        let slots = self.input.formation_drag_preview.as_ref()?;
        if slots.is_empty() {
            return None;
        }
        Some(RenderFormationPreview {
            slots: slots.iter().map(|p| [p.x.to_f32(), p.y.to_f32()]).collect(),
            facing_angle: self.input.formation_drag_facing_rad.unwrap_or(0.0),
            color: CYBERPUNK_HUD.accent_cyan,
        })
    }

    fn build_render_rally_lines(&self) -> Vec<RenderRallyLine> {
        let viewer = self.active_viewer_team();
        // P2CU-003 / P3CU-002: Never expose enemy rally lines under `FogMode::None`, and under
        // isolated per-player fog (`!shares_fog_with_allies`), never auto-reveal an ally's target!
        let is_omni = self.is_observer_reveal_all();
        let isolated_player = (!is_omni && !self.world.shares_fog_with_allies())
            .then(|| self.active_viewer_player())
            .flatten();
        let mut lines = Vec::new();
        for &uid in &self.input.selected {
            let Some(unit_state) = self.world.unit(uid) else {
                continue;
            };
            if !is_omni && unit_state.team != viewer {
                continue;
            }
            let from = [unit_state.pos.x.to_f32(), unit_state.pos.y.to_f32()];
            if let Some(target_id) = unit_state.rally_target
                && let Some(target_unit) = self.world.unit(target_id)
                && (is_omni
                    || (isolated_player.is_none() && target_unit.team == viewer)
                    || self.effective_unit_visibility(target_id) == rw_sim::UnitVisibility::Visible)
            {
                lines.push(RenderRallyLine {
                    from,
                    to: [target_unit.pos.x.to_f32(), target_unit.pos.y.to_f32()],
                    color: CYBERPUNK_HUD.accent_acid,
                });
            } else if let Some((rally, rally_mode)) = unit_state.rally_point {
                let rally_color = match rally_mode {
                    RallyMode::Move => CYBERPUNK_HUD.accent_cyan,
                    RallyMode::AttackMove => CYBERPUNK_HUD.accent_magenta,
                    RallyMode::Patrol => CYBERPUNK_HUD.accent_amber,
                };
                lines.push(RenderRallyLine {
                    from,
                    to: [rally.x.to_f32(), rally.y.to_f32()],
                    color: rally_color,
                });
            }
        }
        lines
    }

    fn build_render_waypoint_chains(&self) -> Vec<RenderWaypointChain> {
        let viewer = self.active_viewer_team();
        // P2CU-003: Never expose enemy Shift waypoint chains under `FogMode::None`!
        let is_omni = self.is_observer_reveal_all();
        let mut chains = Vec::new();
        for &uid in &self.input.selected {
            let Some(u) = self.world.unit(uid) else {
                continue;
            };
            if !is_omni && u.team != viewer {
                continue;
            }
            if let Some(nodes) = self.active_waypoints.get(&uid)
                && !nodes.is_empty()
            {
                let mut points = Vec::with_capacity(nodes.len() + 1);
                points.push([u.pos.x.to_f32(), u.pos.y.to_f32()]);
                for wp in nodes {
                    points.push([wp.pos.x.to_f32(), wp.pos.y.to_f32()]);
                }
                let primary_kind = nodes[0].kind;
                let (color, is_attack, is_patrol) = match primary_kind {
                    WaypointKind::AttackMove => (CYBERPUNK_HUD.accent_magenta, true, false),
                    WaypointKind::Patrol => (CYBERPUNK_HUD.accent_amber, false, true),
                    WaypointKind::Repair => (CYBERPUNK_HUD.accent_acid, false, false),
                    WaypointKind::Reclaim | WaypointKind::Build => {
                        (CYBERPUNK_HUD.accent_amber, false, false)
                    }
                    WaypointKind::Move => (CYBERPUNK_HUD.accent_cyan, false, false),
                };
                chains.push(RenderWaypointChain {
                    points,
                    color,
                    is_attack,
                    is_patrol,
                });
            } else {
                let sim_wps = self.world.unit_waypoint_chain(uid);
                if !sim_wps.is_empty() {
                    let mut points = Vec::with_capacity(sim_wps.len() + 1);
                    points.push([u.pos.x.to_f32(), u.pos.y.to_f32()]);
                    for wp in sim_wps {
                        points.push([wp.x.to_f32(), wp.y.to_f32()]);
                    }
                    chains.push(RenderWaypointChain {
                        points,
                        color: CYBERPUNK_HUD.accent_cyan,
                        is_attack: false,
                        is_patrol: false,
                    });
                }
            }
        }
        chains
    }

    fn update_remembered_felled_trees(&mut self) {
        let observer_reveal_all = self.is_observer_reveal_all();
        let suppress_sim_reveal_all =
            self.mode == GameModeKind::Sandbox && !self.sandbox.fog_disabled;
        let sim_explicit_reveal = !suppress_sim_reveal_all
            && self
                .world
                .fog()
                .is_explicit_reveal_all(self.active_viewer_team());
        let is_omni = observer_reveal_all || sim_explicit_reveal;
        let shroud_disabled =
            is_omni || self.world.config().effective_fog_mode() == rw_types::FogMode::None;
        if shroud_disabled {
            return;
        }
        let viewer_team = self.active_viewer_team();
        let isolated_player = (!self.world.shares_fog_with_allies())
            .then(|| self.active_viewer_player())
            .flatten();
        let map = self.world.map();
        let entry = self
            .remembered_felled_trees
            .entry((viewer_team, isolated_player))
            .or_default();
        for t in self.world.trees() {
            if !t.felled {
                continue;
            }
            let tile = map.world_to_tile(t.pos);
            let visible = if let Some(vp) = isolated_player {
                self.world.player_fog_tile_state(vp, tile) == FogState::Visible
            } else {
                self.world.fog().tile_state(viewer_team, tile) == FogState::Visible
            };
            if visible {
                entry.insert(t.id, t.fall_angle_deg);
            }
        }
    }

    fn build_overlay_data(&self) -> ClientOverlayData {
        let reveal_all_fog = self.is_observer_reveal_all();
        let suppress_sim_reveal_all =
            self.mode == GameModeKind::Sandbox && !self.sandbox.fog_disabled;
        let viewer_team = self.active_viewer_team();
        let isolated_player = (!reveal_all_fog && !self.world.shares_fog_with_allies())
            .then(|| self.active_viewer_player())
            .flatten();
        let remembered_felled_trees = self
            .remembered_felled_trees
            .get(&(viewer_team, isolated_player))
            .cloned()
            .unwrap_or_default();
        let mut unit_control_groups = BTreeMap::new();
        for &uid in &self.input.selected {
            if let Some(slot) = self.input.unit_primary_control_group(uid) {
                unit_control_groups.insert(uid, u8::try_from(slot).unwrap_or(0));
            }
        }
        let build_ghost_range = self
            .input
            .build_drag_ghosts
            .last()
            .copied()
            .or(self.input.build_ghost)
            .map(|ghost| {
                let center = self
                    .world
                    .structure_position(ghost.structure_type, ghost.tile);
                (ghost.structure_type, [center.x.to_f32(), center.y.to_f32()])
            });
        ClientOverlayData {
            selected_units: self.input.selected.clone(),
            selected_socket: self
                .input
                .primary_selected_unit(&self.world)
                .map(|id| (id, self.input.selected_modular_slot)),
            hovered_unit: self.input.hovered,
            selection_box_world: self.input.selection_box_world(),
            ghost_routes: self
                .input
                .active_ghost_routes
                .iter()
                .map(|g| g.route.clone())
                .collect(),
            waypoint_chains: self.build_render_waypoint_chains(),
            formation_preview: self.build_render_formation_preview(),
            unit_control_groups,
            threat_zones: self.threat_zones.clone(),
            viewer_player: self.active_viewer_player(),
            reveal_all_fog,
            suppress_sim_reveal_all,
            build_ghost_range,
            always_show_hp_bars: self.always_show_hp_bars,
            show_unit_waypoints: self.show_unit_waypoints,
            trailing_hp: if self.show_hp_changes {
                self.trailing_hp.clone()
            } else {
                BTreeMap::new()
            },
            remembered_felled_trees,
        }
    }
}

/// Converts any gameplay [`SimCommand`] into a canonical lockstep [`PlayerCommand`] so
/// every multiplayer order (squad moves, route refinements, upgrades, nukes, repairs, rallies)
/// is transmitted deterministically across P2P QUIC turns.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive SimCommand -> PlayerCommand conversion table"
)]
fn sim_cmd_to_lockstep_player_cmd(cmd: SimCommand) -> Option<PlayerCommand> {
    match cmd {
        SimCommand::Player { command, .. } => Some(command),
        SimCommand::MoveSquad {
            order_id,
            units,
            destination,
            policy,
            formation,
            queued,
            ..
        } => Some(PlayerCommand::MoveSquad {
            order_id,
            units,
            destination,
            policy,
            formation,
            queued,
        }),
        SimCommand::RefineRoute {
            order_id,
            units,
            waypoints,
            policy,
            ..
        } => Some(PlayerCommand::RefineRoute {
            order_id,
            units,
            waypoints,
            policy,
        }),
        SimCommand::UpgradeStructure {
            structure,
            target_type,
            ..
        } => Some(PlayerCommand::UpgradeStructure {
            structure,
            target_type,
        }),
        SimCommand::RevertStructure { structure, .. } => {
            Some(PlayerCommand::RevertStructure { structure })
        }
        SimCommand::SellStructure { structure, .. } => {
            Some(PlayerCommand::SellStructure { structure })
        }
        SimCommand::CancelUpgrade { structure, .. } => {
            Some(PlayerCommand::CancelUpgrade { structure })
        }
        SimCommand::CancelConstruction { structure, .. } => {
            Some(PlayerCommand::CancelConstruction { structure })
        }
        SimCommand::QueueNukeMissile { silo, count, .. } => {
            Some(PlayerCommand::QueueNukeMissile { silo, count })
        }
        SimCommand::QueueAntiNuke {
            launcher, count, ..
        } => Some(PlayerCommand::QueueAntiNuke { launcher, count }),
        SimCommand::SetSubmerged {
            units, submerged, ..
        } => Some(PlayerCommand::SetSubmerged { units, submerged }),
        SimCommand::RepairQueued {
            builders,
            target,
            queued,
            ..
        } => Some(PlayerCommand::RepairQueued {
            builders,
            target,
            queued,
        }),
        SimCommand::ReclaimQueued {
            builders,
            point,
            queued,
            ..
        } => Some(PlayerCommand::ReclaimQueued {
            builders,
            point,
            queued,
        }),
        SimCommand::SetRallyMode {
            factory,
            destination,
            mode,
            ..
        } => Some(PlayerCommand::SetRallyMode {
            factory,
            destination,
            mode,
        }),
        SimCommand::SetRallyTarget {
            factory, target, ..
        } => Some(PlayerCommand::SetRallyTarget { factory, target }),
        SimCommand::TeamPing { point, kind, .. } => Some(PlayerCommand::TeamPing { point, kind }),
        SimCommand::GuardQueued {
            units,
            target,
            queued,
            ..
        } => Some(PlayerCommand::GuardQueued {
            units,
            target,
            queued,
        }),
        SimCommand::LoadTransportQueued {
            transport,
            passengers,
            queued,
            ..
        } => Some(PlayerCommand::LoadTransportQueued {
            transport,
            passengers,
            queued,
        }),
        SimCommand::UnloadTransportQueued {
            transport,
            destination,
            queued,
            ..
        } => Some(PlayerCommand::UnloadTransportQueued {
            transport,
            destination,
            queued,
        }),
        SimCommand::ModularSlotAction {
            spider,
            slot_index,
            action,
            ..
        } => Some(PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index,
            action,
        }),
        SimCommand::AiDirectiveUpdate { directive, .. } => {
            Some(PlayerCommand::AiDirectiveUpdate { directive })
        }
        SimCommand::SandboxSpawnUnit { .. }
        | SimCommand::SandboxDestroyUnit { .. }
        | SimCommand::SandboxGrantCredits { .. }
        | SimCommand::SandboxSetTeam { .. }
        | SimCommand::SandboxRevealFog { .. }
        | SimCommand::SandboxSetHealth { .. }
        | SimCommand::SandboxCompleteConstruction { .. }
        | SimCommand::SandboxStockpileOrdnance { .. }
        | SimCommand::SandboxKillAt { .. }
        | SimCommand::SandboxDeleteAt { .. }
        | SimCommand::SandboxCloneAt { .. }
        | SimCommand::SandboxFinishQueueAt { .. }
        | SimCommand::SandboxDropNuke { .. }
        | SimCommand::SandboxSetInvincible { .. }
        | SimCommand::SandboxSetFreezeAi { .. }
        | SimCommand::SandboxBrush { .. }
        | SimCommand::SandboxCycleAlliance { .. }
        | SimCommand::SandboxSetUnitTeamAt { .. } => None,
    }
}

fn participant(world: &SimWorld, team: TeamId) -> Option<PlayerId> {
    world
        .config()
        .players
        .iter()
        .find(|p| p.team == team && p.control != PlayerControl::Observer)
        .map(|p| p.id)
}

#[allow(clippy::too_many_lines)]
fn sim_cmd_to_replay_cmd(
    tick: Tick,
    cmd: &SimCommand,
    _world: &SimWorld,
    next_seq: &mut u32,
) -> ReplayCommand {
    match cmd {
        SimCommand::Player { player, command } => {
            let seq = *next_seq;
            *next_seq = next_seq.saturating_add(1);
            ReplayCommand::Stamped(StampedCommand {
                tick,
                player: *player,
                sequence: seq,
                command: command.clone(),
            })
        }
        SimCommand::MoveSquad {
            team,
            order_id,
            squad_id,
            units,
            destination,
            policy,
            formation,
            queued,
        } => ReplayCommand::MoveSquad {
            team: *team,
            order_id: *order_id,
            squad_id: *squad_id,
            units: units.clone(),
            destination: *destination,
            policy: *policy,
            formation: *formation,
            queued: *queued,
        },
        SimCommand::RefineRoute {
            team,
            order_id,
            units,
            waypoints,
            policy,
        } => ReplayCommand::RefineRoute {
            team: *team,
            order_id: *order_id,
            units: units.clone(),
            waypoints: waypoints.clone(),
            policy: *policy,
        },
        SimCommand::UpgradeStructure {
            team,
            structure,
            target_type,
        } => ReplayCommand::UpgradeStructure {
            team: *team,
            structure: *structure,
            target_type: *target_type,
        },
        SimCommand::RevertStructure { team, structure } => ReplayCommand::RevertStructure {
            team: *team,
            structure: *structure,
        },
        SimCommand::SellStructure { team, structure } => ReplayCommand::SellStructure {
            team: *team,
            structure: *structure,
        },
        SimCommand::CancelUpgrade { team, structure } => ReplayCommand::CancelUpgrade {
            team: *team,
            structure: *structure,
        },
        SimCommand::CancelConstruction { team, structure } => ReplayCommand::CancelConstruction {
            team: *team,
            structure: *structure,
        },
        SimCommand::RepairQueued {
            team,
            builders,
            target,
            queued,
        } => ReplayCommand::RepairQueued {
            team: *team,
            builders: builders.clone(),
            target: *target,
            queued: *queued,
        },
        SimCommand::ReclaimQueued {
            team,
            builders,
            point,
            queued,
        } => ReplayCommand::ReclaimQueued {
            team: *team,
            builders: builders.clone(),
            point: *point,
            queued: *queued,
        },
        SimCommand::SetRallyMode {
            team,
            factory,
            destination,
            mode,
        } => ReplayCommand::SetRallyMode {
            team: *team,
            factory: *factory,
            destination: *destination,
            mode: match mode {
                RallyMode::Move => 0,
                RallyMode::AttackMove => 1,
                RallyMode::Patrol => 2,
            },
        },
        SimCommand::SetRallyTarget {
            team,
            factory,
            target,
        } => ReplayCommand::SetRallyTarget {
            team: *team,
            factory: *factory,
            target: *target,
        },
        SimCommand::TeamPing {
            player,
            point,
            kind,
            ..
        } => {
            let seq = *next_seq;
            *next_seq = next_seq.saturating_add(1);
            ReplayCommand::Stamped(StampedCommand {
                tick,
                player: *player,
                sequence: seq,
                command: PlayerCommand::TeamPing {
                    point: *point,
                    kind: *kind,
                },
            })
        }
        SimCommand::GuardQueued {
            team,
            units,
            target,
            queued,
        } => ReplayCommand::GuardQueued {
            team: *team,
            units: units.clone(),
            target: *target,
            queued: *queued,
        },
        SimCommand::LoadTransportQueued {
            team,
            transport,
            passengers,
            queued,
        } => ReplayCommand::LoadTransportQueued {
            team: *team,
            transport: *transport,
            passengers: passengers.clone(),
            queued: *queued,
        },
        SimCommand::UnloadTransportQueued {
            team,
            transport,
            destination,
            queued,
        } => ReplayCommand::UnloadTransportQueued {
            team: *team,
            transport: *transport,
            destination: *destination,
            queued: *queued,
        },
        SimCommand::QueueNukeMissile { team, silo, count } => ReplayCommand::QueueNukeMissile {
            team: *team,
            silo: *silo,
            count: *count,
        },
        SimCommand::QueueAntiNuke {
            team,
            launcher,
            count,
        } => ReplayCommand::QueueAntiNuke {
            team: *team,
            launcher: *launcher,
            count: *count,
        },
        SimCommand::SetSubmerged {
            team,
            units,
            submerged,
        } => ReplayCommand::SetSubmerged {
            team: *team,
            units: units.clone(),
            submerged: *submerged,
        },
        SimCommand::AiDirectiveUpdate { team, directive } => ReplayCommand::AiDirectiveUpdate {
            team: *team,
            posture: directive.posture,
            target_priority: directive.target_priority,
            attack_sector: directive.attack_sector,
            defend_sector: directive.defend_sector,
            preferred_domain: directive.preferred_domain,
            updated_tick: directive.updated_tick,
        },
        SimCommand::SandboxDestroyUnit { unit } => {
            ReplayCommand::SandboxDestroyUnit { unit: *unit }
        }
        SimCommand::SandboxGrantCredits { team, delta } => ReplayCommand::SandboxGrantCredits {
            team: *team,
            delta: *delta,
        },
        SimCommand::SandboxSetTeam { unit, new_team } => ReplayCommand::SandboxSetTeam {
            unit: *unit,
            new_team: *new_team,
        },
        SimCommand::SandboxRevealFog { team, enabled } => ReplayCommand::SandboxRevealFog {
            team: *team,
            enabled: *enabled,
        },
        SimCommand::SandboxSetHealth { unit, hp, shield } => ReplayCommand::SandboxSetHealth {
            unit: *unit,
            hp: *hp,
            shield: *shield,
        },
        SimCommand::SandboxCompleteConstruction { unit } => {
            ReplayCommand::SandboxCompleteConstruction { unit: *unit }
        }
        SimCommand::SandboxStockpileOrdnance { unit, count } => {
            ReplayCommand::SandboxStockpileOrdnance {
                unit: *unit,
                count: *count,
            }
        }
        SimCommand::SandboxSpawnUnit { .. }
        | SimCommand::ModularSlotAction { .. }
        | SimCommand::SandboxKillAt { .. }
        | SimCommand::SandboxDeleteAt { .. }
        | SimCommand::SandboxCloneAt { .. }
        | SimCommand::SandboxFinishQueueAt { .. }
        | SimCommand::SandboxDropNuke { .. }
        | SimCommand::SandboxSetInvincible { .. }
        | SimCommand::SandboxSetFreezeAi { .. }
        | SimCommand::SandboxBrush { .. }
        | SimCommand::SandboxCycleAlliance { .. }
        | SimCommand::SandboxSetUnitTeamAt { .. } => {
            ReplayCommand::from_sim_command(tick, PlayerId(0), 0, cmd)
        }
    }
}

fn is_experimental(proto: &rw_types::UnitProto) -> bool {
    crate::stock::CATALOG
        .experimental
        .contains(&proto.code_name)
        || proto
            .traits
            .role
            .as_deref()
            .is_some_and(|r| r.eq_ignore_ascii_case("experimental"))
}

fn collect_resource_nodes(map: &rw_sim::MapData) -> Vec<TilePos> {
    let mut nodes = Vec::new();
    for y in 0..i32::from(map.height) {
        for x in 0..i32::from(map.width) {
            let pos = TilePos::new(x, y);
            if map.tile_at(pos) == Some(TerrainKind::ResourceNode) {
                nodes.push(pos);
            }
        }
    }
    nodes
}

fn format_team_stats_name(players: &[rw_types::PlayerSlot], team: TeamId) -> String {
    let mut names: Vec<&str> = Vec::new();
    for slot in players {
        if slot.team == team && slot.control != PlayerControl::Observer {
            let trimmed = slot.name.trim();
            if !trimmed.is_empty() && !names.contains(&trimmed) {
                names.push(trimmed);
            }
        }
    }
    match names.len() {
        0 => format!("Team {}", team.0 + 1),
        1 => names[0].to_owned(),
        _ => format!("Team {} ({})", team.0 + 1, names.join(", ")),
    }
}

fn format_desync_diagnostic(report: &DesyncReport) -> String {
    let subsystems = if report.diverged_subsystems.is_empty() {
        String::from("Overall")
    } else {
        report
            .diverged_subsystems
            .iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "Desync detected at tick {} (subsystems: {subsystems}) — match paused",
        report.tick.0
    )
}

/// Encodes [`AiDifficulty`] into its stable compact `u8` tier code (`0..=5`) for `.rws` saves.
#[must_use]
pub const fn ai_difficulty_to_code(difficulty: AiDifficulty) -> u8 {
    match difficulty {
        AiDifficulty::VeryEasy => 0,
        AiDifficulty::Easy => 1,
        AiDifficulty::Medium => 2,
        AiDifficulty::Hard => 3,
        AiDifficulty::VeryHard => 4,
        AiDifficulty::Impossible => 5,
    }
}

/// Decodes a compact `u8` tier code (`0..=5`) back into [`AiDifficulty`], defaulting safely to
/// [`AiDifficulty::Medium`] for any unrecognized code.
#[must_use]
pub const fn ai_difficulty_from_code(code: u8) -> AiDifficulty {
    match code {
        0 => AiDifficulty::VeryEasy,
        1 => AiDifficulty::Easy,
        3 => AiDifficulty::Hard,
        4 => AiDifficulty::VeryHard,
        5 => AiDifficulty::Impossible,
        _ => AiDifficulty::Medium,
    }
}

/// Maps `rw_ai::AiDifficulty` to `rw_sim::ScenarioAiDifficulty`.
#[must_use]
pub const fn ai_difficulty_to_scenario(diff: AiDifficulty) -> rw_sim::ScenarioAiDifficulty {
    match diff {
        AiDifficulty::VeryEasy => rw_sim::ScenarioAiDifficulty::VeryEasy,
        AiDifficulty::Easy => rw_sim::ScenarioAiDifficulty::Easy,
        AiDifficulty::Medium => rw_sim::ScenarioAiDifficulty::Medium,
        AiDifficulty::Hard => rw_sim::ScenarioAiDifficulty::Hard,
        AiDifficulty::VeryHard => rw_sim::ScenarioAiDifficulty::VeryHard,
        AiDifficulty::Impossible => rw_sim::ScenarioAiDifficulty::Impossible,
    }
}

/// Maps `rw_sim::ScenarioAiDifficulty` to `rw_ai::AiDifficulty`.
#[must_use]
pub const fn scenario_to_ai_difficulty(diff: rw_sim::ScenarioAiDifficulty) -> AiDifficulty {
    match diff {
        rw_sim::ScenarioAiDifficulty::VeryEasy => AiDifficulty::VeryEasy,
        rw_sim::ScenarioAiDifficulty::Easy => AiDifficulty::Easy,
        rw_sim::ScenarioAiDifficulty::Medium => AiDifficulty::Medium,
        rw_sim::ScenarioAiDifficulty::Hard => AiDifficulty::Hard,
        rw_sim::ScenarioAiDifficulty::VeryHard => AiDifficulty::VeryHard,
        rw_sim::ScenarioAiDifficulty::Impossible => AiDifficulty::Impossible,
    }
}

/// Resolves exact per-player [`AiDifficulty`] settings from a loaded [`MatchSave`]:
/// uses persisted `save.ai_difficulties` aligned with `replay.header.config.players`, and decodes
/// [`rw_ai::AiCommanderState::difficulty`] from `save.ai_commander_states` for authored scenario
/// AI actors and takeovers without inferring tiers from income multipliers.
#[must_use]
pub fn resolve_save_ai_difficulties(save: &MatchSave) -> BTreeMap<PlayerId, AiDifficulty> {
    let cfg = &save.replay.header.config;
    let mut decoded_state_diffs: BTreeMap<PlayerId, AiDifficulty> = BTreeMap::new();
    for (pid, blob) in &save.ai_commander_states {
        if decoded_state_diffs.contains_key(pid) {
            continue;
        }
        if let Ok(state) = serde_json::from_slice::<rw_ai::AiCommanderState>(blob)
            && state.player == *pid
        {
            decoded_state_diffs.insert(*pid, state.difficulty);
        }
    }
    let mut map = BTreeMap::new();
    for (idx, slot) in cfg.players.iter().enumerate() {
        let is_ai_takeover = decoded_state_diffs.contains_key(&slot.id);
        if slot.control != PlayerControl::Ai && !is_ai_takeover {
            continue;
        }
        let difficulty = save
            .ai_difficulties
            .get(idx)
            .copied()
            .map(ai_difficulty_from_code)
            .or_else(|| decoded_state_diffs.get(&slot.id).copied())
            .unwrap_or(AiDifficulty::Medium);
        map.insert(slot.id, difficulty);
    }
    for (pid, diff) in decoded_state_diffs {
        map.entry(pid).or_insert(diff);
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{ModBridge, build_tactical_arena};
    use crate::input::BuildGhostPreview;
    use rw_types::{BiomeKind, PlayerSlot, StartingUnitsPreset};

    fn test_registry() -> Arc<BakedRegistry> {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("mods");
        let mods = ModBridge::load_from_dir(&mods_dir);
        mods.active_registry()
    }

    fn test_arena(players: u8) -> MapCatalogEntry {
        build_tactical_arena(
            "w14_runner_arena",
            "W14 Runner Arena",
            BiomeKind::NeonRidge,
            64,
            64,
            players,
        )
    }

    #[test]
    fn blink_progress_tracks_the_duration_of_the_executing_action() {
        let map = test_arena(2);
        let registry = test_registry();
        let mut cfg = MatchConfig::default_skirmish(87, &map.id);
        cfg.starting_credits = 100_000;
        let mut runner = MatchRunner::start_match(
            &map,
            Arc::clone(&registry),
            cfg,
            GameModeKind::Sandbox,
            RenderQuality::High,
            true,
            false,
        );
        let ty = registry
            .unit_by_code_name("core:support_hovertank")
            .unwrap()
            .id;
        let unit = runner
            .world
            .spawn_unit(TeamId(0), ty, Vec2Fx::from_ints(15, 15))
            .unwrap();
        let action = |name, target_point| SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![unit],
                ability: registry.ability_by_code_name(name).unwrap().id,
                target_point,
                target_unit: None,
            },
        };
        let install = runner
            .world
            .step(&[action("core:gunship_install_blink", None)]);
        runner.record_cast_times(&install);
        let duration = runner.cast_times(unit).install;
        // Fractional work is accumulated until the completion threshold is passed.
        assert_eq!(duration, 1001);
        for _ in 1..duration {
            runner.world.step(&[]);
        }
        let cast = runner.world.step(&[action(
            "core:gunship_blink",
            Some(Vec2Fx::from_ints(25, 15)),
        )]);
        runner.record_cast_times(&cast);
        let total = runner.cast_times(unit).blink;
        assert_eq!(total, 70);
        let remaining = runner.world.unit(unit).unwrap().blink_cast_ticks;
        assert_eq!(remaining, 69);
        assert!((CastTimes::progress(remaining, total) - 1.0 / 70.0).abs() < f32::EPSILON);
        for _ in 1..35 {
            runner.world.step(&[]);
        }
        let remaining = runner.world.unit(unit).unwrap().blink_cast_ticks;
        assert!((CastTimes::progress(remaining, total) - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn reinforced_extractor_scores_its_declared_price_for_team_and_owner() {
        let reg = test_registry();
        let ty = reg
            .unit_by_code_name("core:extractor_reinforced")
            .unwrap()
            .id;
        let map = test_arena(2);
        let mut runner = MatchRunner::start_match(
            &map,
            reg,
            MatchConfig::default_skirmish(24, &map.id),
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        let profile = runner.world.unit_profile(ty);
        assert_eq!(profile.cumulative_cost, 9_100);
        assert_eq!(profile.wreck_credit_value, 3_185);
        let team = TeamId(0);
        let player = PlayerId(0);
        let before_team = runner.compute_current_team_metrics()[&team].building_value;
        let before_player = runner.compute_current_player_metrics()[&player].total_value;
        runner
            .world
            .spawn_unit_for_player(player, ty, Vec2Fx::from_ints(12, 12))
            .unwrap();
        assert_eq!(
            runner.compute_current_team_metrics()[&team].building_value,
            before_team + 10_100
        );
        assert_eq!(
            runner.compute_current_player_metrics()[&player].total_value,
            before_player + 10_100
        );
    }

    #[test]
    fn hq_victory_preserves_selected_preset_in_save_and_rematch() {
        let reg = test_registry();
        let cc = resolve_unit_type(&reg, &["command_center"], unit_ids::COMMAND_CENTER);
        for authored in [false, true] {
            let mut map = test_arena(2);
            if authored {
                map.map
                    .extra_starting_units
                    .push(("core:command_center".into(), 1));
            }
            let mut cfg = MatchConfig::default_skirmish(22022, &map.id);
            cfg.win_condition = rw_types::WinCondition::CommandCenterOnly;
            cfg.game_mode = "hq_assassination".into();
            cfg.starting_units = StartingUnitsPreset::ThreeEngineersNoCc;
            let mut runner = MatchRunner::start_match(
                &map,
                Arc::clone(&reg),
                cfg,
                GameModeKind::Skirmish,
                RenderQuality::High,
                true,
                false,
            );
            runner.step_single_tick(RenderQuality::High);
            if authored {
                assert!(!runner.world.is_match_over());
                for team in [TeamId(0), TeamId(1)] {
                    assert_eq!(
                        runner
                            .world
                            .units()
                            .dense_slice()
                            .iter()
                            .filter(|u| u.team == team && u.unit_type == cc)
                            .count(),
                        1
                    );
                }
            }
            let expected = StartingUnitsPreset::ThreeEngineersNoCc;
            assert_eq!(
                runner
                    .capture_match_save("HQ opening")
                    .expect("capture save")
                    .starting_units,
                expected
            );
            assert_eq!(runner.rematch_config(101).starting_units, expected);
        }
    }

    #[test]
    fn w14_sandbox_initial_fog_reveal_and_paused_toggle() {
        let reg = test_registry();
        let map = test_arena(2);
        let mut cfg = MatchConfig::default_skirmish(1401, &map.id);
        cfg.set_fog_mode(FogMode::Los);

        let mut runner = MatchRunner::start_match(
            &map,
            reg,
            cfg,
            GameModeKind::Sandbox,
            RenderQuality::High,
            true,
            false,
        );
        assert!(runner.sandbox.fog_disabled);
        assert!(runner.curr_snapshot.fog.is_none());

        runner.step_single_tick(RenderQuality::High);
        assert!(
            runner.world.fog().is_reveal_all(TeamId(0)),
            "Sandbox Tick 0 must synchronize SimWorld::fog().is_reveal_all(local_team) = true"
        );
        assert!(runner.curr_snapshot.fog.is_none());

        // Toggle FOG: OFF -> ON while PAUSED -> shroud must render immediately without stepping!
        runner.paused = true;
        runner.set_sandbox_fog_disabled(false, RenderQuality::High);
        assert!(!runner.effective_reveal_all_fog());
        assert!(
            runner.curr_snapshot.fog.is_some(),
            "Toggling Sandbox FOG: ON while paused must immediately render fog shroud"
        );
    }

    #[test]
    fn w14_tick_zero_rws_save_preserves_forces_sandbox_shared_control_and_stats() {
        let reg = test_registry();
        let map = test_arena(2);
        let cfg = MatchConfig::default_skirmish(1402, &map.id);

        let runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Sandbox,
            RenderQuality::High,
            true,
            true,
        );
        assert_eq!(runner.world.tick(), Tick::ZERO);
        let save0 = runner
            .capture_match_save("tick0-sandbox")
            .expect("capture save0");
        assert!(save0.is_sandbox);
        assert!(save0.shared_control);

        let mut restored0 = MatchRunner::from_match_save(
            &save0,
            &map,
            Arc::clone(&reg),
            None,
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("restore tick-0 sandbox save");
        assert_eq!(restored0.mode, GameModeKind::Sandbox);
        assert!(restored0.shared_control);
        assert!(restored0.input.shared_control);

        // Stepping Tick 0 after restoring a Tick-0 save MUST spawn starting forces (not 0 units!)
        restored0.step_single_tick(RenderQuality::High);
        assert!(
            restored0.world.units().dense_slice().len() >= 4,
            "Tick-0 save must preserve pending_starting_force_cmds; got {} units",
            restored0.world.units().dense_slice().len()
        );

        // Mid-match save/load must re-sync prev_team_credits so total_credits_earned doesn't spike
        for _ in 0..30 {
            restored0.step_single_tick(RenderQuality::High);
        }
        let mid_save = restored0
            .capture_match_save("tick30-sandbox")
            .expect("capture mid_save");
        let mut mid_restored = MatchRunner::from_match_save(
            &mid_save,
            &map,
            reg,
            None,
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("restore tick-30 save");
        let earned_before = mid_restored
            .team_stats
            .get(&TeamId(0))
            .map_or(0, |s| s.total_credits_earned);
        mid_restored.step_single_tick(RenderQuality::High);
        let earned_after = mid_restored
            .team_stats
            .get(&TeamId(0))
            .map_or(0, |s| s.total_credits_earned);
        assert!(
            earned_after - earned_before < 500,
            "prev_team_credits re-sync must prevent starting-credits spike on resume: delta={}",
            earned_after - earned_before
        );
    }

    #[test]
    fn w14_sandbox_team_switch_instant_upgrade_and_replay_perspective() {
        let reg = test_registry();
        let map = test_arena(2);
        let cfg = MatchConfig::default_skirmish(1403, &map.id);
        let mut runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Sandbox,
            RenderQuality::High,
            true,
            false,
        );
        runner.step_single_tick(RenderQuality::High);

        let t0_unit = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.team == TeamId(0))
            .expect("t0 unit")
            .id;
        runner.input.selected.insert(t0_unit);
        runner.input.control_groups[1].push(t0_unit);
        runner.input.active_subgroup_type = Some(unit_ids::TANK);
        runner.input.mode = CommandMode::AttackMove;
        runner.input.build_ghost = Some(BuildGhostPreview {
            structure_type: unit_ids::EXTRACTOR_T1,
            tile: TilePos::new(10, 10),
            valid: true,
            invalid_reason: None,
        });

        runner.set_sandbox_team(TeamId(1));
        assert_eq!(runner.input.local_team, TeamId(1));
        assert!(runner.input.selected.is_empty());
        assert_eq!(runner.input.control_groups[1].len(), 0);
        assert!(runner.input.active_subgroup_type.is_none());
        assert_eq!(runner.input.mode, CommandMode::Normal);
        assert!(runner.input.build_ghost.is_none());

        // Sandbox instant_build completes upgrades too
        let ext_t1 =
            resolve_unit_type(&reg, &["extractor_t1", "extractor"], unit_ids::EXTRACTOR_T1);
        let ext_t2 = resolve_unit_type(&reg, &["extractor_t2"], UnitTypeId(1));
        if let Some(ext_id) =
            runner
                .world
                .spawn_unit(TeamId(1), ext_t1, vec2_from_f32([20.0, 20.0]))
        {
            runner.enqueue_command(SimCommand::SandboxGrantCredits {
                team: TeamId(1),
                delta: 50_000,
            });
            runner.enqueue_command(SimCommand::UpgradeStructure {
                team: TeamId(1),
                structure: ext_id,
                target_type: ext_t2,
            });
            runner.sandbox.instant_build = true;
            for _ in 0..4 {
                runner.step_single_tick(RenderQuality::High);
            }
            if let Some(u) = runner.world.unit(ext_id) {
                assert!(
                    u.upgrade.is_none(),
                    "Sandbox instant_build must complete active structure upgrades"
                );
            }
        }

        // Replay perspective switcher updates input.local_team and clears stale selection
        let demo = ReplayArchive::sample_demo_for_map(&map, &reg);
        let mut replay = MatchRunner::start_replay(&map, reg, demo, RenderQuality::High);
        replay.step_single_tick(RenderQuality::High);
        let any_uid = replay.world.units().dense_slice()[0].id;
        replay.input.selected.insert(any_uid);
        replay.set_replay_perspective(Some(TeamId(1)), RenderQuality::High);
        assert_eq!(replay.input.local_team, TeamId(1));
        assert!(replay.input.selected.is_empty());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w14_allied_2v2_surrender_keeps_fog_and_sim_waypoints_rally_replay_end() {
        let reg = test_registry();
        let map = test_arena(4);
        let mut cfg = MatchConfig::default_skirmish(1404, &map.id);
        cfg.set_fog_mode(FogMode::Los);
        cfg.players = vec![
            PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("P1"),
                control: PlayerControl::Human,
                color_index: 0,
            },
            PlayerSlot {
                id: PlayerId(1),
                team: TeamId(0),
                name: String::from("Ally"),
                control: PlayerControl::Human,
                color_index: 1,
            },
            PlayerSlot {
                id: PlayerId(2),
                team: TeamId(1),
                name: String::from("Enemy1"),
                control: PlayerControl::Ai,
                color_index: 2,
            },
            PlayerSlot {
                id: PlayerId(3),
                team: TeamId(1),
                name: String::from("Enemy2"),
                control: PlayerControl::Ai,
                color_index: 3,
            },
        ];

        let mut runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        runner.step_single_tick(RenderQuality::High);
        runner.step_single_tick(RenderQuality::High);

        // Sim-side waypoint fallback in interpolated_snapshot when active_waypoints is empty
        let tank_id = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.team == TeamId(0) && !u.is_structure)
            .expect("t0 mobile unit")
            .id;
        runner.enqueue_command(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(99),
                units: vec![tank_id],
                destination: vec2_from_f32([40.0, 40.0]),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        });
        runner.step_single_tick(RenderQuality::High);
        runner.active_waypoints.clear();
        runner.input.selected.clear();
        runner.input.selected.insert(tank_id);
        let snap_wp = runner.interpolated_snapshot(RenderQuality::High);
        assert!(
            !snap_wp.waypoint_chains.is_empty(),
            "interpolated_snapshot must fall back to world.unit_waypoint_chain when active_waypoints is empty"
        );

        // Paused rally_lines rebuild dynamically from input.selected
        let fac_id = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.team == TeamId(0) && u.is_structure)
            .expect("t0 structure")
            .id;
        runner.enqueue_command(SimCommand::SetRallyMode {
            team: TeamId(0),
            factory: fac_id,
            destination: vec2_from_f32([35.0, 35.0]),
            mode: RallyMode::AttackMove,
        });
        runner.step_single_tick(RenderQuality::High);
        runner.paused = true;
        runner.input.selected.clear();
        assert_eq!(
            runner
                .interpolated_snapshot(RenderQuality::High)
                .rally_lines
                .len(),
            0
        );
        runner.input.selected.insert(fac_id);
        assert_eq!(
            runner
                .interpolated_snapshot(RenderQuality::High)
                .rally_lines
                .len(),
            1,
            "Selecting a factory with rally while paused must rebuild rally_lines immediately"
        );

        // Surrendering in 2v2 while allied teammate P1 on Team 0 is still active must NOT lift enemy fog!
        runner.paused = false;
        runner.trigger_surrender();
        assert!(
            !runner.is_observer_reveal_all(),
            "Allied 2v2 surrender must keep enemy fog enforced while teammate is alive"
        );

        // Replay end must snap prev_snapshot = curr_snapshot and sim_alpha = 1.0 (not T-1!)
        let mut short_demo = ReplayArchive::sample_demo_for_map(&map, &reg);
        short_demo.total_ticks = 3;
        short_demo
            .tick_frames
            .retain(|frame| frame.tick.0 < short_demo.total_ticks);
        short_demo
            .commands
            .retain(|cmd| cmd.tick.0 < short_demo.total_ticks);
        let mut replay = MatchRunner::start_replay(&map, reg, short_demo, RenderQuality::High);
        let mut path_bridge = SmartPathBridge::new(true, false);
        let mut audio = SynthAudioEngine::default();
        for _ in 0..10 {
            replay.advance(
                1.0 / 60.0,
                RenderQuality::High,
                &mut path_bridge,
                &mut audio,
            );
        }
        assert!(replay.replay.paused);
        assert_eq!(replay.world.tick().0, 3);
        assert!((replay.sim_alpha - 1.0).abs() < 1e-6);
        assert_eq!(replay.prev_snapshot.tick, replay.curr_snapshot.tick);
    }

    #[test]
    fn w15_adaptive_game_speeds_sandbox_sp_and_replay_64x() {
        // Exact adaptive stepping table: ±0.25 (<2x), ±0.5 (2..6x), ±2 (6..16x), ±4 (>16x), snap 1.0x
        assert!((rw_step_speed_faster(0.1, 5.0) - 0.25).abs() < 1e-4);
        assert!((rw_step_speed_faster(0.75, 5.0) - 1.0).abs() < 1e-4);
        assert!((rw_step_speed_faster(0.95, 5.0) - 1.0).abs() < 1e-4);
        assert!((rw_step_speed_faster(1.75, 5.0) - 2.0).abs() < 1e-4);
        assert!((rw_step_speed_faster(2.0, 5.0) - 2.5).abs() < 1e-4);
        assert!((rw_step_speed_faster(4.5, 5.0) - 5.0).abs() < 1e-4);
        assert!((rw_step_speed_faster(5.0, 5.0) - 5.0).abs() < 1e-4);

        assert!((rw_step_speed_faster(6.0, 64.0) - 8.0).abs() < 1e-4);
        assert!((rw_step_speed_faster(14.0, 64.0) - 16.0).abs() < 1e-4);
        assert!((rw_step_speed_faster(16.0, 64.0) - 20.0).abs() < 1e-4);
        assert!((rw_step_speed_faster(60.0, 64.0) - 64.0).abs() < 1e-4);

        assert!((rw_step_speed_slower(64.0, 0.25) - 60.0).abs() < 1e-4);
        assert!((rw_step_speed_slower(16.0, 0.25) - 12.0).abs() < 1e-4);
        assert!((rw_step_speed_slower(14.0, 0.25) - 12.0).abs() < 1e-4);
        assert!((rw_step_speed_slower(6.0, 0.25) - 4.0).abs() < 1e-4);
        assert!((rw_step_speed_slower(5.5, 0.25) - 5.0).abs() < 1e-4);
        assert!((rw_step_speed_slower(2.0, 0.25) - 1.5).abs() < 1e-4);
        assert!((rw_step_speed_slower(1.75, 0.25) - 1.5).abs() < 1e-4);
        assert!((rw_step_speed_slower(1.25, 0.25) - 1.0).abs() < 1e-4);
        assert!((rw_step_speed_slower(0.25, 0.1) - 0.1).abs() < 1e-4);
        assert!((rw_step_speed_slower(0.25, 0.25) - 0.25).abs() < 1e-4);

        let reg = test_registry();
        let map = test_arena(2);
        let cfg = MatchConfig::default_skirmish(1510, &map.id);

        // Sandbox supports 0.1x..=5.0x
        let mut sb = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg.clone(),
            GameModeKind::Sandbox,
            RenderQuality::High,
            true,
            false,
        );
        sb.set_game_speed(0.25);
        assert!((sb.step_game_speed_slower() - 0.1).abs() < 1e-4);
        assert!((sb.step_game_speed_faster() - 0.25).abs() < 1e-4);
        sb.set_game_speed(10.0);
        assert!((sb.current_game_speed() - 5.0).abs() < 1e-4);

        // Skirmish caps at 0.25x..=5.0x
        let mut sp = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        sp.set_game_speed(0.1);
        assert!((sp.current_game_speed() - 0.25).abs() < 1e-4);
        sp.set_game_speed(8.0);
        assert!((sp.current_game_speed() - 5.0).abs() < 1e-4);

        // Replay supports up to 64.0x
        let demo = ReplayArchive::sample_demo_for_map(&map, &reg);
        let mut rp = MatchRunner::start_replay(&map, reg, demo, RenderQuality::High);
        rp.set_game_speed(60.0);
        assert!((rp.step_game_speed_faster() - 64.0).abs() < 1e-4);
        assert_eq!(rp.replay.speed_multiplier, 64);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w15_timeline_charts_leaderboard_kill_breakdown_and_war_log() {
        let reg = test_registry();
        let map = test_arena(2);
        let mut cfg = MatchConfig::default_skirmish(1511, &map.id);
        cfg.starting_units = StartingUnitsPreset::SmallArmy;
        let mut runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        // Tick 0 sample already present
        assert_eq!(runner.timeline_samples.len(), 1);
        assert_eq!(runner.timeline_samples[0].tick, 0);

        for _ in 0..301 {
            runner.step_single_tick(RenderQuality::High);
        }
        assert!(
            runner.timeline_samples.len() >= 2,
            "expected tick 0 + tick 300 timeline samples, got {}",
            runner.timeline_samples.len()
        );
        assert_eq!(runner.timeline_samples[1].tick, 300);
        let t0_metrics = runner.timeline_samples[1]
            .teams
            .get(&TeamId(0))
            .expect("team 0 metrics");
        assert!(t0_metrics.army_value > 0);
        assert!(t0_metrics.building_value > 0);
        assert_eq!(
            t0_metrics.total_value,
            t0_metrics.army_value + t0_metrics.building_value
        );

        // Leaderboard returns empty for None; under active FoW, enemy team is strictly redacted!
        assert_eq!(
            runner.leaderboard_rows(LeaderboardMetric::None, false),
            Vec::<LeaderboardRow>::new()
        );
        assert!(runner.is_leaderboard_fow_redacted());
        let fow_rows = runner.leaderboard_rows(LeaderboardMetric::TotalValue, false);
        assert_eq!(
            fow_rows.len(),
            1,
            "active FoW live leaderboard must redact enemy teams"
        );
        assert_eq!(fow_rows[0].team, TeamId(0));
        let fow_grouped = runner.leaderboard_rows(LeaderboardMetric::Income, true);
        assert_eq!(fow_grouped.len(), 1);

        // Once the match ends (post-game inspection), all teams appear sorted descending
        runner.match_outcome = Some(MatchOutcome::Victory {
            winner_team: TeamId(0),
        });
        assert!(!runner.is_leaderboard_fow_redacted());
        let rows = runner.leaderboard_rows(LeaderboardMetric::TotalValue, false);
        assert_eq!(rows.len(), 2);
        assert!(rows[0].value >= rows[1].value);
        let grouped = runner.leaderboard_rows(LeaderboardMetric::Income, true);
        assert_eq!(grouped.len(), 2);
        runner.match_outcome = None;

        // Verify <= 720 sample cap under synthetic long-match sampling
        for i in 0..800_u64 {
            runner.timeline_samples.push(MatchTimelineSample {
                tick: 600 + i * 300,
                #[allow(clippy::cast_precision_loss)]
                elapsed_secs: (600 + i * 300) as f32 / 60.0,
                teams: BTreeMap::new(),
            });
            if runner.timeline_samples.len() >= MAX_TIMELINE_SAMPLES {
                runner.record_timeline_sample_now();
            }
        }
        assert!(
            runner.timeline_samples.len() <= MAX_TIMELINE_SAMPLES,
            "timeline samples must never exceed {MAX_TIMELINE_SAMPLES}"
        );

        // Verify War Log ring buffer cap (<= 64) + Ctrl+Space notification jump cycling
        for i in 0..80_u32 {
            #[allow(clippy::cast_precision_loss)]
            let pos = [10.0 + (i % 10) as f32 * 5.0, 12.0 + (i / 10) as f32 * 5.0];
            runner.push_war_log(WarLogKind::UnitCreated, format!("Unit #{i}"), Some(pos));
        }
        assert_eq!(runner.war_log.len(), MAX_WAR_LOG_ENTRIES);
        assert!(runner.jump_to_next_notification());
        let first_jump = runner.input.camera.center;
        assert!(runner.jump_to_next_notification());
        let second_jump = runner.input.camera.center;
        assert_ne!(
            first_jump, second_jump,
            "Ctrl+Space notification cycling must step through distinct alert positions"
        );

        // Verify kill/loss split (units vs buildings vs experimentals)
        let spider_ty = resolve_unit_type(&reg, &["experimental_spider"], unit_ids::HEAVY_TANK);
        let exp_id = runner
            .world
            .spawn_unit(TeamId(1), spider_ty, vec2_from_f32([20.0, 20.0]))
            .expect("spawn enemy experimental");
        let enemy_cc = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.team == TeamId(1) && u.is_structure)
            .expect("enemy cc")
            .id;
        let regular_id = runner
            .world
            .spawn_unit(
                TeamId(1),
                resolve_unit_type(&reg, &["tank"], unit_ids::TANK),
                vec2_from_f32([24.0, 20.0]),
            )
            .expect("spawn enemy tank");
        runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: regular_id });
        runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: exp_id });
        runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: enemy_cc });
        runner.step_single_tick(RenderQuality::High);
        let t1_stats = runner.team_stats.get(&TeamId(1)).expect("t1 stats");
        assert!(t1_stats.buildings_lost >= 1);
        assert!(t1_stats.experimentals_lost >= 1);
        assert_eq!(t1_stats.units_lost, 1);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w15_pings_chat_trailing_hp_starting_presets_freeze_ai_and_sandbox_helpers() {
        let reg = test_registry();
        let mut map = test_arena(2);
        map.map.extra_starting_units.push((String::from("tank"), 2));

        // 1. StartingUnitsPreset::ThreeEngineersNoCc + revealed_map + extra_starting_units + MatchSave
        let mut cfg = MatchConfig::default_skirmish(1512, &map.id);
        cfg.set_fog_mode(FogMode::Los);
        cfg.starting_credits = 0;
        cfg.starting_units = StartingUnitsPreset::ThreeEngineersNoCc;
        cfg.revealed_map = true;
        let mut runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        runner.step_single_tick(RenderQuality::High);
        assert_eq!(runner.world.team_credits(TeamId(0)), 0);
        let cc_ty = resolve_unit_type(&reg, &["command_center"], unit_ids::COMMAND_CENTER);
        let eng_ty = resolve_unit_type(&reg, &["combat_engineer"], unit_ids::BUILDER);
        let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
        let t0_units: Vec<_> = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.team == TeamId(0))
            .collect();
        assert!(
            !t0_units.iter().any(|u| u.unit_type == cc_ty),
            "ThreeEngineersNoCc must NOT spawn a Command Center"
        );
        assert_eq!(
            t0_units.iter().filter(|u| u.unit_type == eng_ty).count(),
            3,
            "ThreeEngineersNoCc must spawn 3 combat engineers"
        );
        assert_eq!(
            t0_units.iter().filter(|u| u.unit_type == tank_ty).count(),
            2,
            "MapData.extra_starting_units must spawn 2 extra tanks per team"
        );
        let damaged_uid = t0_units[0].id;
        let orig_max_hp = t0_units[0].max_hp;
        // revealed_map pre-explores distant tiles even under FogMode::Los
        assert_ne!(
            runner
                .world
                .fog()
                .tile_state(TeamId(0), TilePos::new(60, 60)),
            FogState::Unexplored
        );

        let save = runner
            .capture_match_save("w15-preset-save")
            .expect("capture save");
        assert_eq!(save.starting_units, StartingUnitsPreset::ThreeEngineersNoCc);
        assert!(save.revealed_map);

        // 2. 11 Tactical Ping kinds + 4 Minimap Alert styles + typed team/all chat timestamps
        assert_eq!(TacticalPingKind::ALL.len(), 11);
        runner.emit_tactical_ping([18.0, 22.0], TacticalPingKind::Retreat);
        assert!(
            runner
                .tactical_pings
                .iter()
                .any(|p| p.ping_kind == TacticalPingKind::Retreat)
        );
        runner.push_minimap_alert([24.0, 24.0], TeamId(0), MinimapAlertStyle::Base, "BASE");
        assert!(
            runner
                .tactical_pings
                .iter()
                .any(|p| p.alert_style == MinimapAlertStyle::Base)
        );
        runner.push_chat_message_typed("Commander", TeamId(0), true, "Hold north ridge");
        runner.push_chat_message("Ally", "GG");
        assert_eq!(runner.chat_messages.len(), 2);
        assert!(runner.chat_messages[0].team_only);
        assert!(!runner.chat_messages[1].team_only);
        assert_eq!(runner.chat_messages[0].formatted_timestamp().len(), 8);

        // 3. Trailing HP bar detects damage drop and decays smoothly
        runner.sync_visual_settings(true, true, true);
        runner.step_single_tick(RenderQuality::High);
        runner.enqueue_command(SimCommand::SandboxSetHealth {
            unit: damaged_uid,
            hp: (orig_max_hp / 2).max(1),
            shield: None,
        });
        runner.step_single_tick(RenderQuality::High);
        let initial_trail = runner
            .trailing_hp
            .get(&damaged_uid)
            .copied()
            .expect("trailing_hp recorded on damage");
        assert!(initial_trail > 0.75);
        runner.update_trailing_hp(0.35);
        let decayed_trail = runner.trailing_hp.get(&damaged_uid).copied().unwrap_or(0.0);
        assert!(
            decayed_trail < initial_trail,
            "trailing_hp must decay toward current HP ({initial_trail} -> {decayed_trail})"
        );

        // 4. AiCommander::set_frozen synced every tick from world.is_ai_frozen(team)
        runner.attach_ai();
        assert!(!runner.ai_commanders.is_empty());
        assert!(!runner.ai_commanders[0].is_frozen());
        runner.sandbox_set_freeze_ai(Some(TeamId(1)), 120);
        runner.step_single_tick(RenderQuality::High);
        assert!(runner.world.is_ai_frozen(TeamId(1)));
        assert!(
            runner.ai_commanders[0].is_frozen(),
            "AiCommander must sync frozen flag from SimWorld::is_ai_frozen every tick"
        );

        // 5. All new Sandbox & Modular Spider helpers enqueue real SimCommands
        runner.sandbox_set_invincible(Some(TeamId(0)), true);
        runner.sandbox_clone_at([15.0, 15.0], 1);
        runner.sandbox_finish_queue_at([15.0, 15.0], 6.0);
        runner.sandbox_set_unit_team_at([15.0, 15.0], 4.0, TeamId(0));
        runner.sandbox_drop_nuke([40.0, 40.0], TeamId(0));
        runner.sandbox_kill_at([40.0, 40.0], 2.0);
        runner.sandbox_delete_at([45.0, 45.0], 2.0);
        let spider_ty = resolve_unit_type(&reg, &["modular_spider"], unit_ids::HEAVY_TANK);
        let spider_id = runner
            .world
            .spawn_unit(TeamId(0), spider_ty, vec2_from_f32([20.0, 30.0]))
            .expect("spawn modular spider");
        runner.queue_modular_slot_action(
            spider_id,
            0,
            ModularSlotAction::Install(rw_sim::ModularSlotKind::SmallGun),
        );
        assert_eq!(runner.pending_commands.len(), 8);
        runner.step_single_tick(RenderQuality::High);
        assert!(runner.world.is_team_invincible(TeamId(0)));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w16_observer_all_11_pings_experimentals_war_log_mutual_kill_and_player_charts() {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let mods = crate::adapters::ModBridge::load_from_dir(&mods_dir);
        let reg = mods.active_registry();
        let map = build_tactical_arena("w16_sys", "W16 Sys", BiomeKind::NeonRidge, 64, 64, 4);

        // 1. All 11 TacticalPingKinds roundtrip 1:1 with rw_types::PingKind (zero collapsing to 4!)
        let mut seen_sim_kinds = BTreeSet::new();
        for &kind in &TacticalPingKind::ALL {
            let sim_kind = kind.to_sim_ping_kind();
            assert!(
                seen_sim_kinds.insert(sim_kind),
                "duplicate PingKind mapping for {kind:?}"
            );
            assert_eq!(TacticalPingKind::from_sim_ping_kind(sim_kind), kind);
        }
        assert_eq!(seen_sim_kinds.len(), 11);

        // 2. is_unit_type_experimental: excludes experimental_factory, matches all 8 core experimentals
        let mut cfg = MatchConfig::default_skirmish(1601, &map.id);
        cfg.players = vec![
            rw_types::PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("Ally1"),
                control: PlayerControl::Human,
                color_index: 0,
            },
            rw_types::PlayerSlot {
                id: PlayerId(1),
                team: TeamId(0),
                name: String::from("Ally2"),
                control: PlayerControl::Human,
                color_index: 1,
            },
            rw_types::PlayerSlot {
                id: PlayerId(2),
                team: TeamId(1),
                name: String::from("EnemyAI"),
                control: PlayerControl::Ai,
                color_index: 2,
            },
            rw_types::PlayerSlot {
                id: PlayerId(3),
                team: TeamId(0),
                name: String::from("SpecObs"),
                control: PlayerControl::Observer,
                color_index: 3,
            },
        ];
        let mut runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Multiplayer,
            RenderQuality::High,
            true,
            true,
        );
        let exp_factory_ty =
            resolve_unit_type(&reg, &["experimental_factory"], unit_ids::LAND_FACTORY);
        assert!(
            !runner.is_unit_type_experimental(exp_factory_ty),
            "experimental_factory structure must NEVER be counted as an experimental unit"
        );
        for slug in [
            "experimental_tank",
            "experimental_spider",
            "modular_spider",
            "flying_fortress",
            "nautilus",
            "shielded_hovertank",
            "support_hovertank",
            "fire_bee",
        ] {
            let uty = reg
                .units
                .iter()
                .find(|u| u.code_name == slug || u.code_name.ends_with(&format!(":{slug}")))
                .map_or_else(|| panic!("missing core experimental {slug}"), |u| u.id);
            assert!(
                runner.is_unit_type_experimental(uty),
                "core experimental '{slug}' must return true from is_unit_type_experimental"
            );
        }

        // 3. Per-PlayerId timeline series separates allied players P0 & P1 on TeamId(0)
        runner.step_single_tick(RenderQuality::High);
        let baseline_metrics = runner.compute_current_player_metrics();
        let initial_p0_army = baseline_metrics
            .get(&PlayerId(0))
            .expect("P0 before")
            .army_value;
        let initial_p1_army = baseline_metrics
            .get(&PlayerId(1))
            .expect("P1 before")
            .army_value;
        let heavy_ty = resolve_unit_type(&reg, &["heavy_tank"], unit_ids::HEAVY_TANK);
        let p0_tank = runner
            .world
            .spawn_unit_for_player(PlayerId(0), heavy_ty, vec2_from_f32([12.0, 20.0]))
            .expect("spawn p0 tank");
        let _p1_tank1 = runner
            .world
            .spawn_unit_for_player(PlayerId(1), heavy_ty, vec2_from_f32([14.0, 20.0]))
            .expect("spawn p1 tank 1");
        let _p1_tank2 = runner
            .world
            .spawn_unit_for_player(PlayerId(1), heavy_ty, vec2_from_f32([16.0, 20.0]))
            .expect("spawn p1 tank 2");
        let pm = runner.compute_current_player_metrics();
        let m0 = pm.get(&PlayerId(0)).expect("P0 player metrics");
        let m1 = pm.get(&PlayerId(1)).expect("P1 player metrics");
        let p0_delta = m0.army_value.saturating_sub(initial_p0_army);
        let p1_delta = m1.army_value.saturating_sub(initial_p1_army);
        assert!(
            p0_delta > 0 && p1_delta == p0_delta * 2,
            "allied player P1 (2 heavy tanks) delta must be 2x P0 (1 heavy tank) delta ({p1_delta} vs {p0_delta})"
        );
        assert_eq!(
            runner.player_timeline_samples.len(),
            runner.timeline_samples.len()
        );

        // 4. Observer vision + command/ping blocking
        runner.input.local_player = PlayerId(3);
        runner.input.local_team = TeamId(0);
        assert!(runner.is_local_observer());
        assert!(
            runner.is_observer_reveal_all(),
            "Observer player must reveal entire battlefield"
        );
        let before_cmds = runner.pending_commands.len();
        runner.emit_tactical_ping([20.0, 20.0], TacticalPingKind::Nuke);
        runner.enqueue_command(SimCommand::SellStructure {
            team: TeamId(0),
            structure: p0_tank,
        });
        assert_eq!(
            runner.pending_commands.len(),
            before_cmds,
            "Observer player must NOT be able to enqueue commands or pings"
        );
        // Restore human local player for remaining checks
        runner.input.local_player = PlayerId(0);

        // 5. War Log is_upgrade distinction + TeamMatchStats mutual-kill credit via killer_team
        let mut fake_events = rw_sim::TickEvents::default();
        let extractor_ty = resolve_unit_type(&reg, &["extractor_t1"], unit_ids::EXTRACTOR_T1);
        let extractor_t2_ty = resolve_unit_type(&reg, &["extractor_t2"], unit_ids::EXTRACTOR_T2);
        let ext_id = runner
            .world
            .spawn_unit(TeamId(0), extractor_ty, vec2_from_f32([18.0, 18.0]))
            .expect("spawn extractor");
        // Real upgrade via UpgradeStructure + SandboxFinishQueueAt verifies WarLogKind::UpgradeComplete
        let _ = runner.world.step(&[SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 50_000,
        }]);
        runner.war_log.clear();
        runner.enqueue_command(SimCommand::UpgradeStructure {
            team: TeamId(0),
            structure: ext_id,
            target_type: extractor_t2_ty,
        });
        runner.step_single_tick(RenderQuality::High);
        runner.enqueue_command(SimCommand::SandboxFinishQueueAt {
            pos: vec2_from_f32([18.0, 18.0]),
            radius: rw_types::Fixed::from_int(4),
        });
        runner.step_single_tick(RenderQuality::High);
        assert!(
            runner
                .war_log
                .iter()
                .any(|e| e.kind == WarLogKind::UpgradeComplete && e.text.contains("upgraded")),
            "actual building upgrade must emit WarLogKind::UpgradeComplete with 'upgraded', got: {:?}",
            runner.war_log
        );
        // Real newly constructed building verifies WarLogKind::BuildingComplete ("built", NOT "upgraded")
        let builder_ty = resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER);
        let land_factory_ty = resolve_unit_type(&reg, &["land_factory_t1"], unit_ids::LAND_FACTORY);
        let open_tile = (4_i32..60)
            .flat_map(|y| (4_i32..60).map(move |x| TilePos::new(x, y)))
            .find(|&t| {
                runner
                    .world
                    .can_place_structure_for_team(TeamId(0), land_factory_ty, t)
            })
            .expect("open buildable land tile");
        #[allow(clippy::cast_precision_loss)]
        let site_x = open_tile.x as f32 + 0.5;
        #[allow(clippy::cast_precision_loss)]
        let site_y = open_tile.y as f32 + 0.5;
        let builder_pos = vec2_from_f32([site_x - 2.0, site_y]);
        let builder_id = runner
            .world
            .spawn_unit(TeamId(0), builder_ty, builder_pos)
            .expect("spawn builder");
        runner.war_log.clear();
        runner.enqueue_command(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder_id],
                structure_type: land_factory_ty,
                tile: open_tile,
                queued: false,
            },
        });
        for _ in 0..10 {
            runner.step_single_tick(RenderQuality::High);
            if runner
                .world
                .units()
                .dense_slice()
                .iter()
                .any(|u| u.unit_type == land_factory_ty && u.under_construction)
            {
                break;
            }
        }
        runner.enqueue_command(SimCommand::SandboxFinishQueueAt {
            pos: vec2_from_f32([site_x, site_y]),
            radius: rw_types::Fixed::from_int(6),
        });
        runner.step_single_tick(RenderQuality::High);
        assert!(
            runner
                .war_log
                .iter()
                .any(|e| e.kind == WarLogKind::BuildingComplete && e.text.contains("built")),
            "newly built structure must emit WarLogKind::BuildingComplete ('built'), got: {:?}",
            runner.war_log
        );
        assert!(
            !runner
                .war_log
                .iter()
                .any(|e| e.kind == WarLogKind::UpgradeComplete),
            "newly built structure must NEVER be logged as UpgradeComplete: {:?}",
            runner.war_log
        );
        fake_events.deaths.push(rw_sim::UnitDeathEvent {
            unit: ext_id,
            unit_type: extractor_ty,
            team: TeamId(0),
            pos: vec2_from_f32([18.0, 18.0]),
            killer: Some(UnitId::new(9999, 99)), // dead/non-existent killer unit!
            killer_team: Some(TeamId(1)),
            actor_stealth: false,
        });
        runner.update_match_stats_and_outcome(&fake_events);
        let t1_stats = runner.team_stats.get(&TeamId(1)).expect("t1 stats");
        assert_eq!(
            t1_stats.buildings_killed, 1,
            "TeamMatchStats must credit killer_team even when killer unit already died"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w16_mp_sandbox_ai_modular_replay_roundtrip_64x_budget_and_scrub_prefs() {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let mods = crate::adapters::ModBridge::load_from_dir(&mods_dir);
        let reg = mods.active_registry();
        let map = build_tactical_arena("w16_rt", "W16 RT", BiomeKind::NeonRidge, 64, 64, 2);

        // 1. Sandbox AI attaches & MP Host attaches AI (while MP Guest does NOT)
        let sb_cfg = MatchConfig::default_skirmish(1610, &map.id);
        let mut sb_runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            sb_cfg,
            GameModeKind::Sandbox,
            RenderQuality::High,
            true,
            false,
        );
        sb_runner.attach_ai();
        assert!(
            !sb_runner.ai_commanders.is_empty(),
            "Sandbox mode must attach AiCommander for AI slots"
        );
        assert_eq!(sb_runner.active_match_config().players.len(), 2);
        assert_eq!(sb_runner.active_map_id(), map.id);
        assert_eq!(sb_runner.rematch_config(9999).seed, 9999);

        let mp_cfg = MatchConfig::default_skirmish(1611, &map.id);
        let mut host_mp = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            mp_cfg.clone(),
            GameModeKind::Multiplayer,
            RenderQuality::High,
            true,
            false,
        );
        host_mp.input.local_player = PlayerId(0);
        host_mp.attach_ai();
        assert!(
            !host_mp.ai_commanders.is_empty(),
            "MP Host must attach AiCommander for Lobby AI slots"
        );
        let mut guest_mp = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            mp_cfg,
            GameModeKind::Multiplayer,
            RenderQuality::High,
            true,
            false,
        );
        guest_mp.input.local_player = PlayerId(1);
        guest_mp.attach_ai();
        assert!(
            guest_mp.ai_commanders.is_empty(),
            "MP Guest must NOT run local AiCommander"
        );

        // 2. ModularSlotAction converts to PlayerCommand::ModularSlotAction & all 9 new
        //    ReplayCommands round-trip through .rws MatchSave with ZERO DesyncDetected
        //    AND restore sandbox_invincible!
        let spider_ty = resolve_unit_type(&reg, &["modular_spider"], unit_ids::HEAVY_TANK);
        let lockstep_cmd = sim_cmd_to_lockstep_player_cmd(SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider: UnitId::new(1, 1),
            slot_index: 2,
            action: ModularSlotAction::Install(rw_sim::ModularSlotKind::LaserDefense),
        });
        assert!(matches!(
            lockstep_cmd,
            Some(PlayerCommand::ModularSlotAction { slot_index: 2, .. })
        ));

        sb_runner.step_single_tick(RenderQuality::High);
        sb_runner.enqueue_command(SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 200_000,
        });
        sb_runner.enqueue_command(SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: spider_ty,
            pos: vec2_from_f32([20.0, 20.0]),
            count: 1,
        });
        sb_runner.step_single_tick(RenderQuality::High);
        let spider_id = sb_runner
            .world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.unit_type == spider_ty)
            .expect("spawned spider")
            .id;
        sb_runner.queue_modular_slot_action(
            spider_id,
            0,
            ModularSlotAction::Install(rw_sim::ModularSlotKind::SmallGun),
        );
        sb_runner.sandbox_set_invincible(None, true);
        sb_runner.sandbox_set_freeze_ai(Some(TeamId(1)), 120);
        sb_runner.sandbox_clone_at([20.0, 20.0], 1);
        sb_runner.sandbox_finish_queue_at([20.0, 20.0], 5.0);
        sb_runner.sandbox_drop_nuke([50.0, 50.0], TeamId(0));
        sb_runner.sandbox_kill_at([55.0, 55.0], 2.0);
        sb_runner.sandbox_delete_at([56.0, 56.0], 2.0);
        sb_runner.sandbox_set_unit_team_at([57.0, 57.0], 2.0, TeamId(0));
        for _ in 0..3 {
            sb_runner.step_single_tick(RenderQuality::High);
        }

        let save = sb_runner
            .capture_match_save("w16-modular-sandbox")
            .expect("capture save");
        let restored = MatchRunner::from_match_save(
            &save,
            &map,
            Arc::clone(&reg),
            None,
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("MatchSave with ModularSlotAction + all 8 Sandbox* cmds must restore cleanly without DesyncDetected");
        assert_eq!(restored.world.checksums(), sb_runner.world.checksums());
        assert!(
            restored.input.sandbox_invincible,
            "from_match_save must sync sandbox_invincible from restored world"
        );

        // 3. 64x Replay frame budget & accumulator clamp + backward scrub UI pref preservation
        let archive = sb_runner.export_replay_archive();
        let mut rep =
            MatchRunner::start_replay(&map, Arc::clone(&reg), archive, RenderQuality::High);
        rep.input.show_fps = true;
        rep.input.minimap_ally_colors = true;
        rep.input.mouse_orders = crate::state::MouseOrdersMode::LeftActionRightSelect;
        rep.always_show_hp_bars = true;
        rep.leaderboard_metric = LeaderboardMetric::TotalValue;

        let mut path_bridge = crate::adapters::SmartPathBridge::new(true, false);
        let mut audio = SynthAudioEngine::default();
        rep.replay.set_speed(64);
        rep.advance_with_net(0.1, RenderQuality::High, &mut path_bridge, &mut audio, None);
        assert!(
            rep.accumulator_secs <= SIM_STEP_SECS + 1e-6,
            "64x replay step must clamp accumulator to <= 1 tick (got {})",
            rep.accumulator_secs
        );

        // Scrub forward then backward -> HUD/input prefs must survive backward scrub!
        rep.scrub_replay_to_tick(4, RenderQuality::High);
        rep.scrub_replay_to_tick(1, RenderQuality::High);
        assert!(rep.input.show_fps, "backward scrub must preserve show_fps");
        assert!(
            rep.input.minimap_ally_colors,
            "backward scrub must preserve minimap_ally_colors"
        );
        assert_eq!(
            rep.input.mouse_orders,
            crate::state::MouseOrdersMode::LeftActionRightSelect
        );
        assert!(rep.always_show_hp_bars);
        assert_eq!(rep.leaderboard_metric, LeaderboardMetric::TotalValue);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w17_canonical_starting_forces_observer_2v2_tick0_sandbox_resync_and_hot_reload() {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let mod_bridge = ModBridge::load_from_dir(&mods_dir);
        let reg = mod_bridge.active_registry();
        let builder_ty = resolve_unit_type(&reg, &["builder"], rw_sim::unit_ids::BUILDER);
        let cc_ty = resolve_unit_type(&reg, &["command_center"], rw_sim::unit_ids::COMMAND_CENTER);

        // 1. Canonical starting forces: Default (1 CC + 1 builder), dune_arena extra (+2 builders = 3),
        //    nuclear_war extra (+1 builder = 2), Observer skipped before `.enumerate()`, allied `owner` stamped!
        let mut map = test_arena(4);
        map.map.extra_starting_units = vec![(String::from("builder"), 2)];
        let mut cfg = MatchConfig::default_skirmish(1701, &map.id);
        cfg.shared_control = false;
        cfg.players = vec![
            PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("SpecFirst"),
                control: PlayerControl::Observer,
                color_index: 9,
            },
            PlayerSlot {
                id: PlayerId(1),
                team: TeamId(0),
                name: String::from("Alice"),
                control: PlayerControl::Human,
                color_index: 0,
            },
            PlayerSlot {
                id: PlayerId(2),
                team: TeamId(0),
                name: String::from("Bob"),
                control: PlayerControl::Human,
                color_index: 1,
            },
            PlayerSlot {
                id: PlayerId(3),
                team: TeamId(1),
                name: String::from("EnemyAI"),
                control: PlayerControl::Ai,
                color_index: 2,
            },
        ];
        let mut runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        // 2v2 multi-player team_stats label lists BOTH allied callsigns!
        let t0_stats = runner.team_stats.get(&TeamId(0)).expect("Team 0 stats");
        assert_eq!(t0_stats.name, "Team 1 (Alice, Bob)");

        runner.step_single_tick(RenderQuality::High);
        let alice_units: Vec<_> = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.owner == PlayerId(1))
            .collect();
        let bob_units: Vec<_> = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.owner == PlayerId(2))
            .collect();
        let spec_units: Vec<_> = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.owner == PlayerId(0))
            .collect();
        assert!(spec_units.is_empty(), "Observer slot must spawn 0 units");
        assert_eq!(
            alice_units.iter().filter(|u| u.unit_type == cc_ty).count(),
            1
        );
        assert_eq!(
            alice_units
                .iter()
                .filter(|u| u.unit_type == builder_ty)
                .count(),
            3,
            "Default (1 builder) + extra_starting_units builder:2 must yield exactly 3 builders"
        );
        assert_eq!(
            bob_units
                .iter()
                .filter(|u| u.unit_type == builder_ty)
                .count(),
            3,
            "Allied human player must own its own 3 starting builders when shared_control=false"
        );
        // `nuclear_war` style extra builder:1 -> 2 builders total
        let mut nuke_map = test_arena(2);
        nuke_map.map.extra_starting_units = vec![(String::from("builder"), 1)];
        let mut nuke_runner = MatchRunner::start_match(
            &nuke_map,
            Arc::clone(&reg),
            MatchConfig::default_skirmish(1702, &nuke_map.id),
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        nuke_runner.step_single_tick(RenderQuality::High);
        assert_eq!(
            nuke_runner
                .world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| u.team == TeamId(0) && u.unit_type == builder_ty)
                .count(),
            2
        );

        // 2. 0-human AI-vs-AI Skirmish -> local Observer mode + neutral outcome banner text
        let ai_map = test_arena(2);
        let mut ai_cfg = MatchConfig::default_skirmish(1703, &ai_map.id);
        ai_cfg.players = vec![
            PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("AI-Red"),
                control: PlayerControl::Ai,
                color_index: 0,
            },
            PlayerSlot {
                id: PlayerId(1),
                team: TeamId(1),
                name: String::from("AI-Blue"),
                control: PlayerControl::Ai,
                color_index: 1,
            },
        ];
        let mut ai_runner = MatchRunner::start_match(
            &ai_map,
            Arc::clone(&reg),
            ai_cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        assert!(
            ai_runner.is_local_observer(),
            "0-human AI-vs-AI Skirmish must enter Observer mode"
        );
        assert!(ai_runner.is_observer_reveal_all());
        ai_runner.match_outcome = Some(MatchOutcome::Victory {
            winner_team: TeamId(1),
        });
        assert_eq!(
            ai_runner.outcome_banner_text(),
            Some((
                "Match Complete",
                String::from("Match Complete — Team 2 Wins")
            ))
        );
        assert_eq!(
            MatchOutcome::Draw.banner_text(true),
            ("Draw", String::from("Match ended in a draw"))
        );

        // 3. Tick-0 Sandbox MatchSave must NOT spawn 16 ghost units on synthetic Sandbox T2..T9 slots!
        let sb_map = test_arena(2);
        let sb_runner = MatchRunner::start_match(
            &sb_map,
            Arc::clone(&reg),
            MatchConfig::default_skirmish(1704, &sb_map.id),
            GameModeKind::Sandbox,
            RenderQuality::High,
            true,
            true,
        );
        let tick0_save = sb_runner
            .capture_match_save("tick0-sandbox")
            .expect("capture tick0_save");
        let mut sb_restored = MatchRunner::from_match_save(
            &tick0_save,
            &sb_map,
            Arc::clone(&reg),
            None,
            &BTreeMap::new(),
            RenderQuality::High,
        )
        .expect("Tick-0 Sandbox save restores cleanly");
        sb_restored.step_single_tick(RenderQuality::High);
        let ghost_teams_count = sb_restored
            .world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.team.0 >= 2)
            .count();
        assert_eq!(
            ghost_teams_count, 0,
            "Tick-0 Sandbox save must NOT spawn ghost units on synthetic Sandbox T2..T9 slots"
        );

        // 4. `apply_state_resync` cancels stale async channels, resets outcome/surrender/HP, re-syncs rules
        let mut resync_runner = MatchRunner::start_match(
            &sb_map,
            Arc::clone(&reg),
            MatchConfig::default_skirmish(1705, &sb_map.id),
            GameModeKind::Multiplayer,
            RenderQuality::High,
            true,
            false,
        );
        resync_runner.step_single_tick(RenderQuality::High);
        let mut resync_save = resync_runner
            .capture_match_save("resync-epoch")
            .expect("capture resync_save");
        resync_save.shared_control = true;
        resync_save.replay.header.config.shared_control = true;
        resync_save.replay.header.config.nukes_enabled = false;
        let (_micro_tx, micro_rx) = mpsc::channel();
        resync_runner.micro_bg_rx = Some(micro_rx);
        resync_runner.match_outcome = Some(MatchOutcome::Defeat {
            winner_team: Some(TeamId(1)),
        });
        resync_runner.outcome_dismissed = true;
        resync_runner.local_surrendered = true;
        resync_runner.trailing_hp.insert(UnitId::new(1, 1), 0.5);
        resync_runner.prev_hp_frac.insert(UnitId::new(1, 1), 0.5);

        resync_runner
            .apply_state_resync(&resync_save, &sb_map, &reg, None, RenderQuality::High)
            .expect("apply_state_resync succeeds");
        assert!(resync_runner.micro_bg_rx.is_none());
        assert!(resync_runner.match_outcome.is_none());
        assert!(!resync_runner.outcome_dismissed);
        assert!(!resync_runner.local_surrendered);
        assert!(resync_runner.trailing_hp.is_empty());
        assert!(resync_runner.prev_hp_frac.is_empty());
        assert!(resync_runner.shared_control);
        assert!(!resync_runner.nukes_enabled);

        // 5. `apply_hot_reload` updates registry, preserves `mode_active`, and updates recorder mod hash
        let mut hr_cfg = MatchConfig::default_skirmish(1706, &sb_map.id);
        hr_cfg.game_mode = String::from("income_wars");
        let mut hr_runner = MatchRunner::start_match(
            &sb_map,
            Arc::clone(&reg),
            hr_cfg,
            GameModeKind::Sandbox,
            RenderQuality::High,
            true,
            true,
        );
        hr_runner.attach_mod_sink(mod_bridge.build_match_mod_sink_for_mode(1706, "income_wars"));
        hr_runner.step_single_tick(RenderQuality::High);
        let mut updated_reg = (*reg).clone();
        updated_reg.content_hash = [0x99; 32];
        let new_sink = ClientModSink::from_mod_pack_with_game_mode(
            mod_bridge.mod_pack().expect("loaded core mod pack"),
            1706,
            "standard_skirmish",
        )
        .ok();
        hr_runner
            .apply_hot_reload(Arc::new(updated_reg), new_sink)
            .expect("compatible reload");
        assert_eq!(
            hr_runner
                .mod_sink
                .as_ref()
                .and_then(ClientModSink::game_mode_active)
                .as_deref(),
            Some("income_wars"),
            "apply_hot_reload must preserve the live game mode"
        );
        let hr_archive = hr_runner.export_replay_archive();
        assert_eq!(hr_archive.mod_registry_hash, [0x99; 32]);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w17_desync_pause_last_kick_wait_label_menu_bg_leaderboard_warlog_nuke_dots_and_directive() {
        let reg = test_registry();
        let map = test_arena(2);

        // 1. `start_menu_background` launches animated fog-free clash
        let bg = MatchRunner::start_menu_background(&map, Arc::clone(&reg), RenderQuality::High);
        assert!(bg.is_menu_background);
        assert!(bg.sandbox.fog_disabled);
        assert!(bg.world.units().dense_slice().len() >= 10);

        // 2. `LeaderboardMetric` exhaustive checks (`ArmyValue`, `BuildingValue`, `Credits`) &
        //    `WarLogKind::{UnitDamaged, BaseDamaged}`
        assert_eq!(LeaderboardMetric::ALL.len(), 6);
        assert_eq!(LeaderboardMetric::ArmyValue.label(), "Army Value");
        assert_eq!(LeaderboardMetric::BuildingValue.label(), "Building Value");
        assert_eq!(LeaderboardMetric::Credits.label(), "Credits");
        assert_eq!(
            LeaderboardMetric::ArmyValue.cycle_next(),
            LeaderboardMetric::BuildingValue
        );
        assert_eq!(
            LeaderboardMetric::BuildingValue.cycle_next(),
            LeaderboardMetric::TotalValue
        );
        assert_eq!(
            LeaderboardMetric::Credits.cycle_next(),
            LeaderboardMetric::None
        );
        assert_eq!(WarLogKind::UnitDamaged.label(), "COMBAT");
        assert_eq!(WarLogKind::BaseDamaged.label(), "BASE");

        let mut runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            MatchConfig::default_skirmish(1710, &map.id),
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        runner.step_single_tick(RenderQuality::High);
        assert_ne!(
            runner.leaderboard_rows(LeaderboardMetric::ArmyValue, true),
            Vec::new()
        );
        assert_ne!(
            runner.leaderboard_rows(LeaderboardMetric::BuildingValue, true),
            Vec::new()
        );
        assert_ne!(
            runner.leaderboard_rows(LeaderboardMetric::Credits, true),
            Vec::new()
        );

        // Trigger UnitDamaged and BaseDamaged war_log alerts cleanly
        let friendly_cc = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.team == TeamId(0) && u.is_structure)
            .expect("friendly CC")
            .id;
        let tank_ty = resolve_unit_type(&reg, &["tank"], rw_sim::unit_ids::TANK);
        let friendly_tank = runner
            .world
            .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([20.0, 20.0]))
            .expect("friendly tank");
        let enemy_tank = runner
            .world
            .spawn_unit(TeamId(1), tank_ty, vec2_from_f32([22.0, 20.0]))
            .expect("enemy tank");
        let heavy_tank_ty =
            resolve_unit_type(&reg, &["heavy_tank", "tank"], rw_sim::unit_ids::HEAVY_TANK);
        let enemy_near_cc = runner
            .world
            .spawn_unit(
                TeamId(1),
                heavy_tank_ty,
                runner.world.unit(friendly_cc).expect("cc").pos + vec2_from_f32([4.0, 0.0]),
            )
            .expect("enemy near CC");
        runner.enqueue_command(SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::AttackTarget {
                units: vec![enemy_near_cc],
                target: friendly_cc,
                queued: false,
            },
        });
        let _ = (friendly_tank, enemy_tank, enemy_near_cc);
        for _ in 0..90 {
            runner.step_single_tick(RenderQuality::High);
            let has_unit = runner
                .war_log
                .iter()
                .any(|e| e.kind == WarLogKind::UnitDamaged);
            let has_base = runner
                .war_log
                .iter()
                .any(|e| e.kind == WarLogKind::BaseDamaged);
            if has_unit && has_base {
                break;
            }
        }
        assert!(
            runner
                .war_log
                .iter()
                .any(|e| e.kind == WarLogKind::UnitDamaged),
            "combat damage to friendly mobile unit must emit WarLogKind::UnitDamaged"
        );
        assert!(
            runner
                .war_log
                .iter()
                .any(|e| e.kind == WarLogKind::BaseDamaged),
            "combat damage to friendly structure must emit WarLogKind::BaseDamaged"
        );

        // 3. `airborne_strategic_minimap_dots` exposes airborne Nuke globally ignoring fog!
        let mut fog_cfg = MatchConfig::default_skirmish(1711, &map.id);
        fog_cfg.set_fog_mode(FogMode::Los);
        let mut nuke_runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            fog_cfg,
            GameModeKind::Sandbox,
            RenderQuality::High,
            true,
            false,
        );
        nuke_runner.set_sandbox_fog_disabled(false, RenderQuality::High);
        let silo_ty = resolve_unit_type(
            &reg,
            &["nuke_launcher", "nuke_silo"],
            rw_sim::unit_ids::NUKE_SILO,
        );
        let silo_id = nuke_runner
            .world
            .spawn_unit(TeamId(1), silo_ty, vec2_from_f32([56.0, 56.0]))
            .expect("spawn enemy nuke_launcher");
        nuke_runner.enqueue_command(SimCommand::SandboxGrantCredits {
            team: TeamId(1),
            delta: 100_000,
        });
        nuke_runner.enqueue_command(SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::QueueNukeMissile {
                silo: silo_id,
                count: 1,
            },
        });
        nuke_runner.step_single_tick(RenderQuality::High);
        nuke_runner.sandbox_finish_queue_at([56.0, 56.0], 6.0);
        nuke_runner.step_single_tick(RenderQuality::High);
        nuke_runner.enqueue_command(SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::LaunchNuke {
                silo: silo_id,
                target: vec2_from_f32([10.0, 10.0]),
            },
        });
        // A silo preparing its shot must not reveal a projectile before release.
        for _ in 0..209 {
            nuke_runner.step_single_tick(RenderQuality::High);
        }
        assert_eq!(nuke_runner.airborne_strategic_minimap_dots().len(), 0);
        nuke_runner.step_single_tick(RenderQuality::High);
        let dots = nuke_runner.airborne_strategic_minimap_dots();
        assert!(
            dots.iter()
                .any(|d| d.kind == ProjectileKind::Nuke && d.team == TeamId(1)),
            "airborne enemy Nuke must appear in airborne_strategic_minimap_dots even under LoS fog"
        );

        // 4. `sim_cmd_to_lockstep_player_cmd` maps `AiDirectiveUpdate` & `attach_ai_with_difficulties`
        //    sets `allow_starter_units` on `experimental_wars`!
        let dir = rw_types::AiDirective {
            posture: rw_types::AiPosture::AllIn,
            target_priority: rw_types::TargetPriority::HighestThreat,
            attack_sector: Some(TilePos::new(32, 32)),
            defend_sector: None,
            preferred_domain: Some(MoveDomain::Land),
            updated_tick: Tick(120),
        };
        assert_eq!(
            sim_cmd_to_lockstep_player_cmd(SimCommand::AiDirectiveUpdate {
                team: TeamId(0),
                directive: dir.clone(),
            }),
            Some(PlayerCommand::AiDirectiveUpdate { directive: dir })
        );
        let mut exp_cfg = MatchConfig::default_skirmish(1712, &map.id);
        exp_cfg.game_mode = String::from("experimental_wars");
        let mut exp_runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            exp_cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        exp_runner.attach_ai();
        assert_eq!(exp_runner.ai_commanders.len(), 1);

        // 5. `waiting_for_peer_label_at` (< 2s -> None, >= 2s -> Some("Waiting for ..."))
        let mut mp_runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            MatchConfig::default_skirmish(1713, &map.id),
            GameModeKind::Multiplayer,
            RenderQuality::High,
            true,
            false,
        );
        let t0 = Instant::now();
        mp_runner.lockstep_wait_since = Some((Tick(10), t0));
        mp_runner.lockstep_waiting_peer_labels = vec![String::from("P2")];
        assert!(
            mp_runner
                .waiting_for_peer_label_at(t0 + Duration::from_millis(1_500))
                .is_none()
        );
        assert_eq!(
            mp_runner
                .waiting_for_peer_label_at(t0 + Duration::from_millis(2_200))
                .as_deref(),
            Some("Waiting for P2...")
        );

        // 6. Bilateral desync pause/banner/SFX + last-Guest kick clears `was_p2p_connected` cleanly!
        let mut net = NetBridge::new(Vec::new(), &map, reg.content_hash);
        mp_runner.was_p2p_connected = true;
        let report = DesyncReport {
            tick: Tick(42),
            peer_a: PlayerId(0),
            peer_b: PlayerId(1),
            checksum_a: rw_types::SimChecksums::default(),
            checksum_b: rw_types::SimChecksums::default(),
            diverged_subsystems: vec!["units"],
        };
        net.set_test_desync_report(report);
        let mut path_bridge = SmartPathBridge::new(true, false);
        let mut audio = SynthAudioEngine::default();
        mp_runner.advance_with_net(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
            Some(&mut net),
        );
        assert!(mp_runner.paused, "desync must immediately pause the match");
        assert!(
            mp_runner
                .mp_disconnect_banner
                .as_deref()
                .is_some_and(|b| b.contains("tick 42") && b.contains("units")),
            "desync must populate mp_disconnect_banner with tick & subsystem diagnostic"
        );

        // Last-Guest kicked -> clears `was_p2p_connected` without showing disconnect soft-lock!
        mp_runner.paused = false;
        mp_runner.mp_disconnect_banner = None;
        mp_runner.was_p2p_connected = true;
        net.is_host = true;
        net.set_test_host_all_guests_kicked(true);
        mp_runner.advance_with_net(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
            Some(&mut net),
        );
        assert!(
            !mp_runner.was_p2p_connected,
            "kicking final human guest must clear was_p2p_connected so Host never soft-locks"
        );
        assert!(
            mp_runner.mp_disconnect_banner.is_none(),
            "intentional last-guest kick must NOT trap Host in a disconnect banner"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w18_loop5_pending_micro_snaps_coalesces_and_kick_resync_keeps_offline_peer() {
        let reg = test_registry();
        let map = test_arena(4);

        // 1. `pending_micro_snaps` coalesces by evicting the oldest snapshot when full
        //    so Loop 5 ALWAYS inspects the 8 freshest tactical ticks instead of dropping new ticks!
        let mut runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            MatchConfig::default_skirmish(1820, &map.id),
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        for t in 1_u64..=12 {
            let mut s = runner.world.snapshot();
            s.tick = Tick(t);
            runner.push_pending_micro_snap(s);
        }
        assert_eq!(runner.pending_micro_snaps.len(), 8);
        let kept_ticks: Vec<u64> = runner
            .pending_micro_snaps
            .iter()
            .map(|s| s.tick.0)
            .collect();
        assert_eq!(
            kept_ticks,
            vec![5, 6, 7, 8, 9, 10, 11, 12],
            "queue overflow must evict oldest snapshots and retain the 8 newest in chronological order"
        );

        // 2. [Net P1-7] 4-player match with offline P2: kicking online P3 builds kick-resync
        //    `players` from ALL remaining `net_bridge.roster` entries so surviving Guest P1
        //    receives P2 in `resync.players` and stays paused waiting on offline P2!
        let mod_hash = reg.content_hash;
        let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
        host.stun_enabled = false;
        let ticket = host
            .host_room(rw_types::P2pMode::DirectTicket, &map, mod_hash)
            .expect("host 4p room");

        let mut g1 = NetBridge::new(Vec::new(), &map, mod_hash);
        g1.stun_enabled = false;
        g1.connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g1 connects");

        let mut g2 = NetBridge::new(Vec::new(), &map, mod_hash);
        g2.stun_enabled = false;
        g2.connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g2 connects");

        let mut g3 = NetBridge::new(Vec::new(), &map, mod_hash);
        g3.stun_enabled = false;
        g3.connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(3))
            .expect("g3 connects");

        for _ in 0..120 {
            host.poll_network_events();
            g1.poll_network_events();
            g2.poll_network_events();
            g3.poll_network_events();
            if host.connected_peer_count() == 3
                && g1.roster.len() == 4
                && g2.roster.len() == 4
                && g3.roster.len() == 4
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let g1_pid = g1.local_player_slot;
        let g2_pid = g2.local_player_slot;
        let g3_pid = g3.local_player_slot;
        host.send_start_match(1821, map.id.clone());
        g1.set_match_active(true);
        host.ensure_lockstep_session_for_players(&[PlayerId(0), g1_pid, g2_pid, g3_pid]);
        g1.ensure_lockstep_session_for_players(&[PlayerId(0), g1_pid, g2_pid, g3_pid]);

        let mut mp_runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            MatchConfig::default_skirmish(1821, &map.id),
            GameModeKind::Multiplayer,
            RenderQuality::High,
            true,
            false,
        );
        mp_runner.was_p2p_connected = true;

        // G2 disconnects temporarily -> Host pauses waiting on offline G2.
        g2.close_room();
        for _ in 0..100 {
            host.poll_network_events();
            g1.poll_network_events();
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
                .any(|(pid, _)| *pid == g2_pid)
        );

        // Host kicks online G3 while G2 is offline -> `advance_with_net` broadcasts kick resync
        // including ALL remaining roster players (`[P0, g1_pid, g2_pid]`).
        host.kick_player(g3_pid, "kick online g3");
        let mut path_bridge = SmartPathBridge::new(true, false);
        let mut audio = SynthAudioEngine::default();
        mp_runner.advance_with_net(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
            Some(&mut host),
        );

        let mut received_resync = None;
        for _ in 0..100 {
            host.poll_network_events();
            g1.poll_network_events();
            if let Some(resync) = g1.take_pending_state_resync() {
                received_resync = Some(resync);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let resync =
            received_resync.expect("surviving online guest G1 must receive kick StateResyncEpoch");
        assert!(
            resync.players.contains(&g2_pid),
            "kick resync players {:?} must retain offline peer {:?}",
            resync.players,
            g2_pid
        );
        assert!(
            !resync.players.contains(&g3_pid),
            "kick resync players {:?} must exclude kicked peer {:?}",
            resync.players,
            g3_pid
        );
        let still_offline = g1.offline_roster_players_for(&resync.players);
        assert!(
            still_offline.iter().any(|(pid, _)| *pid == g2_pid),
            "G1 must still see offline G2 in resync roster so it never prematurely unpauses"
        );

        host.close_room();
        g1.close_room();
        g3.close_room();
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn p3cu_003_sell_structure_credit_projection_matches_authoritative_sale_quote() {
        let reg = Arc::new(rw_sim::default_cyberpunk_registry());
        let map = crate::adapters::build_tactical_arena(
            "p3cu003_sell_arena",
            "P3CU-003 Sell Arena",
            BiomeKind::NeonRidge,
            64,
            64,
            2,
        );
        let cfg = MatchConfig::default_skirmish(3003, &map.id);
        let mut runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        let fac_ty = resolve_unit_type(&reg, &["land_factory"], rw_sim::unit_ids::LAND_FACTORY);
        let tank_ty = resolve_unit_type(&reg, &["tank"], rw_sim::unit_ids::TANK);
        let fac_cost = runner.world.unit_profile(fac_ty).cumulative_cost;
        assert!(fac_cost >= 500, "land_factory must have positive cost");

        let f1 = runner
            .world
            .spawn_unit(TeamId(0), fac_ty, Vec2Fx::from_ints(12, 12))
            .expect("spawn factory 1");
        let f2 = runner
            .world
            .spawn_unit(TeamId(0), fac_ty, Vec2Fx::from_ints(20, 12))
            .expect("spawn factory 2");
        runner.step_single_tick(RenderQuality::High);

        // 1. Completed structure projects authoritative `sale_quote` (50% default, NOT 80%)
        let (expected_quote, denied) = runner.world.sale_quote(runner.world.unit(f1).unwrap());
        assert!(!denied);
        assert_eq!(
            expected_quote,
            (fac_cost * 50) / 100,
            "default completed sell quote must be 50%"
        );
        runner.enqueue_command(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SellStructure { structure: f1 },
        });
        assert_eq!(
            runner.projected_credit_delta(PlayerId(0)),
            expected_quote,
            "PlayerCommand::SellStructure projection must equal SimWorld::sale_quote (not 80%)"
        );
        runner.pending_commands.clear();

        // Also check direct SimCommand::SellStructure
        runner.enqueue_command(SimCommand::SellStructure {
            team: TeamId(0),
            structure: f1,
        });
        assert_eq!(
            runner.projected_credit_delta(PlayerId(0)),
            expected_quote,
            "SimCommand::SellStructure projection must equal SimWorld::sale_quote"
        );
        runner.pending_commands.clear();

        // 2. Combat-denied structure (<50% HP, recently damaged within 100 ticks) projects $0 base
        let now_tick = runner.world.tick().0;
        {
            let u = runner.world.unit_mut(f2).unwrap();
            u.hp = (u.max_hp / 4).max(1);
            u.last_damaged_tick = Some(now_tick);
        }
        let (denied_quote, is_denied) = runner.world.sale_quote(runner.world.unit(f2).unwrap());
        assert!(is_denied);
        assert_eq!(denied_quote, 0);
        runner.enqueue_command(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SellStructure { structure: f2 },
        });
        assert_eq!(
            runner.projected_credit_delta(PlayerId(0)),
            0,
            "combat-denied structure must project $0 base refund"
        );
        runner.pending_commands.clear();

        // 3. Structure with prepaid production queue includes queued upfront refund
        let tank_cost = reg.unit(tank_ty).expect("tank proto").cost_credits;
        runner
            .world
            .set_player_credits(PlayerId(0), tank_cost + 500);
        runner.enqueue_command(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: f1,
                unit_type: tank_ty,
                count: 1,
            },
        });
        runner.step_single_tick(RenderQuality::High);
        let (with_queue_quote, _) = runner.world.sale_quote(runner.world.unit(f1).unwrap());
        assert_eq!(with_queue_quote, expected_quote + tank_cost);
        runner.enqueue_command(SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SellStructure { structure: f1 },
        });
        assert_eq!(
            runner.projected_credit_delta(PlayerId(0)),
            with_queue_quote,
            "SellStructure projection must include prepaid production queue refund"
        );
    }

    #[test]
    fn p3cu_007_step_single_tick_recycles_static_map_buffers_without_reallocation() {
        let reg = Arc::new(rw_sim::default_cyberpunk_registry());
        let map = crate::adapters::build_tactical_arena(
            "p3cu007_recycle_arena",
            "P3CU-007 Recycle Arena",
            BiomeKind::SlagCaldera,
            64,
            64,
            2,
        );
        let cfg = MatchConfig::default_skirmish(3007, &map.id);
        let mut runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        let curr_ptr_0 = runner.curr_snapshot.terrain.as_ptr();
        let prev_ptr_0 = runner.prev_snapshot.terrain.as_ptr();
        let curr_props_ptr_0 = runner.curr_snapshot.props.as_ptr();
        let prev_props_ptr_0 = runner.prev_snapshot.props.as_ptr();
        assert_ne!(curr_ptr_0, prev_ptr_0);

        // Step 1: prev receives curr_0's buffer; curr receives recycled prev_0's buffer (ZERO realloc!)
        runner.step_single_tick(RenderQuality::High);
        assert_eq!(runner.prev_snapshot.terrain.as_ptr(), curr_ptr_0);
        assert_eq!(runner.curr_snapshot.terrain.as_ptr(), prev_ptr_0);
        assert_eq!(runner.prev_snapshot.props.as_ptr(), curr_props_ptr_0);
        assert_eq!(runner.curr_snapshot.props.as_ptr(), prev_props_ptr_0);

        // Step 2: pointers swap back identically — ZERO heap allocation across 60 Hz ticks!
        runner.step_single_tick(RenderQuality::High);
        assert_eq!(runner.curr_snapshot.terrain.as_ptr(), curr_ptr_0);
        assert_eq!(runner.prev_snapshot.terrain.as_ptr(), prev_ptr_0);
        assert_eq!(runner.curr_snapshot.props.as_ptr(), curr_props_ptr_0);
        assert_eq!(runner.prev_snapshot.props.as_ptr(), prev_props_ptr_0);

        // PreparedFrame with SharedMapStatic matches standalone prepare_frame pixel-for-pixel
        let interp = runner.interpolated_snapshot(RenderQuality::High);
        let frame_shared = runner.prepare_render_frame(&interp, 640, 360);
        let frame_direct = rw_render::prepare_frame(&interp, 640, 360);
        assert_eq!(
            frame_shared.terrain_fingerprint,
            frame_direct.terrain_fingerprint
        );
        assert_eq!(frame_shared.instances.len(), frame_direct.instances.len());
        assert_eq!(frame_shared.draw_calls, frame_direct.draw_calls);
    }

    #[test]
    fn static_buffer_reuse_rejects_mismatched_map_identity_even_with_equal_shape() {
        let reg = Arc::new(rw_sim::default_cyberpunk_registry());
        let map_a = crate::adapters::build_tactical_arena(
            "map_identity_unit_a",
            "Map Identity Unit A",
            BiomeKind::SlagCaldera,
            64,
            64,
            2,
        );
        let mut map_b = map_a.clone();
        map_b.id = "map_identity_unit_b".into();
        map_b.name = "Map Identity Unit B".into();
        let tile_idx = 137_usize;
        let replacement_tile = if map_a.map.tiles[tile_idx] == rw_types::TerrainKind::DeepWater {
            rw_types::TerrainKind::IndustrialFloor
        } else {
            rw_types::TerrainKind::DeepWater
        };
        map_b.map.tiles[tile_idx] = replacement_tile;
        map_b.map.elevation[tile_idx] = 4;
        map_b.content_hash = map_b.map.content_hash();

        let hash_a = static_map_content_hash(&map_a.map);
        let hash_b = static_map_content_hash(&map_b.map);
        assert_ne!(hash_a, hash_b);

        // Even when only visual metadata (`road_mask`, `visual_material`, or `props`) changes on a
        // same-shape map, `static_map_content_hash` must distinguish the maps.
        let mut map_c = map_a.clone();
        map_c.map.road_mask[tile_idx] = map_c.map.road_mask[tile_idx].wrapping_add(1);
        assert_ne!(hash_a, static_map_content_hash(&map_c.map));

        let mut runner_a = MatchRunner::start_match(
            &map_a,
            Arc::clone(&reg),
            MatchConfig::default_skirmish(3030, &map_a.id),
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        let runner_b = MatchRunner::start_match(
            &map_b,
            Arc::clone(&reg),
            MatchConfig::default_skirmish(3030, &map_b.id),
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );

        // Recycled buffers tagged with map A must NOT match map B even though all lengths match.
        let recycled_a = StaticMapBuffers::take_from(&mut runner_a.prev_snapshot, hash_a);
        assert!(!recycled_a.matches_map(
            runner_b.world.map(),
            runner_b.curr_snapshot.tile_size,
            hash_b,
        ));
        let overlays = ClientOverlayData::default();
        let rebuilt = build_render_snapshot_reusing_static(
            &runner_b.world,
            TeamId(0),
            runner_b.input.camera,
            RenderQuality::High,
            0.0,
            &overlays,
            None,
            recycled_a,
            hash_b,
            false,
        );
        assert_eq!(rebuilt.terrain[tile_idx], replacement_tile);
        assert_eq!(rebuilt.elevation[tile_idx], 4);

        // `clone_snapshot_reusing_static(..., same_map = false)` must overwrite stale static arrays.
        let mut dst = runner_a.curr_snapshot.clone();
        assert_ne!(dst.terrain[tile_idx], replacement_tile);
        clone_snapshot_reusing_static(&rebuilt, &mut dst, false);
        assert_eq!(dst.terrain[tile_idx], replacement_tile);
        assert_eq!(dst.elevation[tile_idx], 4);
    }
}
