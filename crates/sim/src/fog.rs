//! Per-team deterministic Fog of War, Shroud, Radar, Stealth Detection, Fog Memory,
//! and temporary shooter-reveal state.
//!
//! Each team owns packed `u64` bitsets (`explored`, `visible`, `radar`, `stealth_detect`)
//! updated via horizontal word-span OR masks so `5,000`-unit vision refreshes remain sub-ms.

use std::collections::BTreeMap;

use rw_types::{Fixed, FogMode, ProjectileKind, TeamId, Tick, TilePos, UnitId, UnitTypeId, Vec2Fx};

use crate::arena::UnitArena;
use crate::map::MapData;
use crate::snapshot::{ProjectileSnapshot, TeamFogSnapshot, WorldRenderSnapshot};
use crate::unit::UnitState;

/// Sensor extensions are available only on completed units in tactical matches.
/// Both flat and height-aware sight passes use these ranges.
pub(crate) fn sensor_ranges(
    elevation_tactics: bool,
    unit: &UnitState,
    profile: &crate::specs::UnitSimProfile,
) -> (Fixed, Fixed) {
    if elevation_tactics && !unit.under_construction {
        (profile.radar_range, profile.detects_stealth_range)
    } else {
        (Fixed::ZERO, Fixed::ZERO)
    }
}

/// Duration in `60 Hz` ticks (`105` ticks = `1.75 s`) that firing from inside fog reveals
/// a non-stealth shooter to the victim's team.
pub const REVEAL_ON_FIRE_TICKS: u64 = 105;

/// Mini-reveal tile radius stamped into `visible` around a non-stealth unit firing from fog.
const SHOOTER_REVEAL_MINI_RADIUS_TILES: i32 = 2;

// The LOS timer starts at 150 on map load and resets after exceeding 260.
const LOS_CYCLE: u64 = 261;
const FIRST_LOS_RESET: u64 = LOS_CYCLE - 150 - 1;

/// Fog-of-war visibility classification for a map tile.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum FogState {
    /// Never seen by this team (shroud).
    #[default]
    Unexplored,
    /// Previously revealed terrain, currently outside active vision.
    Explored,
    /// Actively observed by a friendly unit or structure.
    Visible,
}

/// Visibility classification of a specific enemy unit relative to a viewing team.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum UnitVisibility {
    /// Completely unseen (in shroud, fog, or cloaked/submerged outside detector range).
    #[default]
    Hidden,
    /// Detected as an unidentified radar signature outside direct sight.
    RadarBlip,
    /// Directly observed and targetable.
    Visible,
}

/// Deterministic last-seen enemy structure remembered in a team's Fog of War ("fog memory").
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RememberedStructure {
    /// Last observed structure prototype ID.
    pub unit_type: UnitTypeId,
    /// Last observed owning enemy team.
    pub team: TeamId,
    /// Map grid tile coordinate of the structure.
    pub tile: TilePos,
    /// Last observed world-space center position.
    pub world_pos: Vec2Fx,
    /// Approximate structure tile footprint diameter (`1..=8`).
    pub footprint_tiles: u8,
    /// `true` if the structure had completed construction (`!under_construction`) when last observed.
    pub is_complete: bool,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct TeamFog {
    explored: Vec<u64>,
    visible: Vec<u64>,
    /// Direct sight persists indefinitely in Regular mode and until the next LOS sweep
    /// in flat LOS mode. Temporary shooter reveals stay in the dynamic layer.
    retained_visible: Vec<u64>,
    radar: Vec<u64>,
    stealth_detect: Vec<u64>,
    reveal_all: bool,
    remembered_structures: BTreeMap<TilePos, RememberedStructure>,
    /// Per-team tile deduplication scratch grid used for shooter-reveal mini-bubbles and
    /// flat-map interior observer pruning (`0` = no observer, `1..=65535` = max sight radius).
    #[serde(skip)]
    scratch_sight: Vec<u16>,
    /// Reusable flat-map observer queue `(obs_col_raw, obs_row_raw, sight_tiles)` for O(1)
    /// interior culling without discarding fractional tile offsets.
    #[serde(skip)]
    scratch_flat_obs: Vec<(i32, i32, i32)>,
    /// Dirty tile indices in `scratch_sight` to reset in O(dirty) after each flat-map flush.
    #[serde(skip)]
    scratch_dirty_flat_tiles: Vec<usize>,
    /// Reusable bitset tracking already-stamped observer indices during burst flat-fog flushes.
    #[serde(skip)]
    scratch_stamped: Vec<u64>,
    /// `O(1)` direct-indexed mirror of `shooter_reveals[team]` keyed by `UnitId::index`.
    #[serde(skip)]
    shooter_reveal_fast: Vec<(u32, Tick)>,
    /// Set if two distinct generations of the same `UnitId::index` ever coexisted in `shooter_reveals`.
    #[serde(skip)]
    shooter_fast_collision: bool,
}

impl TeamFog {
    fn new(word_count: usize, total_tiles: usize, retain_sight: bool, reveal_all: bool) -> Self {
        Self {
            explored: vec![0; word_count],
            visible: vec![0; word_count],
            retained_visible: if retain_sight {
                vec![0; word_count]
            } else {
                Vec::new()
            },
            radar: vec![0; word_count],
            stealth_detect: vec![0; word_count],
            reveal_all,
            remembered_structures: BTreeMap::new(),
            scratch_sight: vec![0; total_tiles],
            scratch_flat_obs: Vec::new(),
            scratch_dirty_flat_tiles: Vec::new(),
            scratch_stamped: Vec::new(),
            shooter_reveal_fast: Vec::new(),
            shooter_fast_collision: false,
        }
    }

    fn clear_dynamic(&mut self) {
        self.visible.fill(0);
        self.radar.fill(0);
        self.stealth_detect.fill(0);
    }

    fn retain_visible(&mut self) {
        for (rv, &v) in self.retained_visible.iter_mut().zip(self.visible.iter()) {
            *rv |= v;
        }
    }
}

/// Temporary circular area fog revealer (e.g. nuclear impact `15 t` / `360 t` revealer).
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TempAreaReveal {
    /// Center world-space position.
    pub pos: Vec2Fx,
    /// Reveal radius in map tiles.
    pub radius_tiles: i32,
    /// Simulation tick when this temporary revealer expires.
    pub expiry_tick: Tick,
    /// Optional owning player who triggered this temporary reveal (routes temporary reveals
    /// to the intended viewer when `share_fog_with_allies == false`).
    pub viewer_player: Option<rw_types::PlayerId>,
}

/// Deterministic per-team fog, shroud, radar, stealth-detection, fog-memory, and shooter-reveal grid.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FogOfWar {
    width: usize,
    height: usize,
    tile_size: Fixed,
    mode: FogMode,
    /// `true` when `MatchConfig::revealed_map` pre-reveals terrain geometry (`Explored`) without
    /// granting unit visibility or marking per-team `explored` tiles as visited.
    terrain_revealed: bool,
    teams: Vec<TeamFog>,
    /// Reusable deduplication buffer (`u16` max ground radius stamped per tile) for fast 5k-unit updates.
    #[serde(skip)]
    scratch_max_ground_sight: Vec<u16>,
    /// Separate air deduplication buffer (`u16` max air radius per tile) so ground units on the same
    /// tile never suppress an air unit's over-cliff vision.
    #[serde(skip)]
    scratch_max_air_sight: Vec<u16>,
    /// Precomputed LOS occluder height (`0` for flat/low terrain, `elevation` for `MegastructureCliff`
    /// and elevated plateaus strictly above `map.min_land_elevation()`).
    #[serde(skip)]
    cliff_heights: Vec<u8>,
    /// Fast-path flag: `true` if the map contains any cliff or elevated-plateau LOS occluders.
    has_cliffs: bool,
    /// Last sight stamp per arena slot. Generation distinguishes a new occupant of a reused slot.
    last_sight_stamps: Vec<Option<(u32, TeamId, TilePos, i32)>>,
    /// Per-team deterministic temporary reveal deadlines (`shooter_unit_id -> expiry_tick`)
    /// granted when a non-stealth enemy unit fires at `team`'s unit from inside fog.
    shooter_reveals: Vec<BTreeMap<UnitId, Tick>>,
    /// Conservative lower bound on all active `shooter_reveals` expiry ticks (`u64::MAX` when empty).
    min_shooter_expiry: Tick,
    /// Reusable scratch buffer for pruning stale `(team_idx, shooter_id)` reveal pairs without per-tick allocation.
    #[serde(skip)]
    scratch_stale_shooters: Vec<(usize, UnitId)>,
    /// Reusable scratch buffer tracking tiles touched during shooter-reveal deduplication.
    #[serde(skip)]
    scratch_dirty_shooter_tiles: Vec<usize>,
    /// Per-team temporary circular area revealers (e.g. nuke impact `15 t` / `6.0 s` revealer).
    temp_area_reveals: Vec<Vec<TempAreaReveal>>,
    /// Current simulation tick synchronized by `SimWorld` for shooter-reveal expiry checks.
    current_tick: Tick,
    /// Generation-stamped tile marker for O(1) `sync_remembered_structures` lookup (`SC-022`/`EM-015`).
    #[serde(skip)]
    remembered_seen_gen: Vec<u32>,
    /// Monotonic generation counter for `remembered_seen_gen`.
    #[serde(skip)]
    remembered_gen_counter: u32,
    /// Reusable scratch list of stale remembered structure tiles.
    #[serde(skip)]
    scratch_stale_remembered: Vec<TilePos>,
    /// Optional per-player isolated fog grids allocated only when a scenario explicitly disables
    /// ally fog sharing (`MapScenario::share_fog_with_allies == false`, `SC-042`).
    isolated_player_fog: BTreeMap<rw_types::PlayerId, TeamFog>,
    /// Per-player deterministic temporary shooter reveal deadlines (`victim_player -> (shooter -> expiry)`)
    /// used when `share_fog_with_allies == false` so fire reveals only to the targeted seat (`P4SC-004`).
    #[serde(default)]
    isolated_shooter_reveals: BTreeMap<rw_types::PlayerId, BTreeMap<UnitId, Tick>>,
}

impl FogOfWar {
    /// Creates a new [`FogOfWar`] matching `map` for `team_count` teams
    /// (`enabled == true` selects [`FogMode::Los`], `false` selects [`FogMode::None`]).
    #[must_use]
    pub fn new(map: &MapData, team_count: u8, enabled: bool) -> Self {
        let mode = if enabled { FogMode::Los } else { FogMode::None };
        Self::with_mode(map, team_count, mode)
    }

    /// Creates a new [`FogOfWar`] matching `map` for `team_count` teams under explicit [`FogMode`].
    #[must_use]
    pub fn with_mode(map: &MapData, team_count: u8, mode: FogMode) -> Self {
        Self::with_elevation_tactics(map, team_count, mode, true)
    }

    /// Flat matches skip both the cliff height grid and tile-based sight deduplication.
    pub(crate) fn with_elevation_tactics(
        map: &MapData,
        team_count: u8,
        mode: FogMode,
        elevation_tactics: bool,
    ) -> Self {
        let width = map.width_usize();
        let height = map.height_usize();
        let total_tiles = width.saturating_mul(height);
        let word_count = total_tiles.div_ceil(64).max(1);
        let count = usize::from(team_count.max(1));
        let retain_sight = mode != FogMode::None;
        let mut teams = Vec::with_capacity(count);
        for _ in 0..count {
            // Keep `reveal_all = false` even in `FogMode::None` so stealth cloaking still requires
            // detector coverage unless `SandboxRevealFog` (`set_reveal_all`) is explicitly active.
            teams.push(TeamFog::new(word_count, total_tiles, retain_sight, false));
        }

        let (cliff_heights, has_cliffs) = if elevation_tactics {
            build_cliff_heights(map, total_tiles)
        } else {
            (Vec::new(), false)
        };

        Self {
            width,
            height,
            tile_size: map.tile_size,
            mode,
            terrain_revealed: false,
            teams,
            scratch_max_ground_sight: vec![0; total_tiles],
            scratch_max_air_sight: vec![0; total_tiles],
            cliff_heights,
            has_cliffs,
            last_sight_stamps: Vec::new(),
            shooter_reveals: vec![BTreeMap::new(); count],
            min_shooter_expiry: Tick(u64::MAX),
            scratch_stale_shooters: Vec::new(),
            scratch_dirty_shooter_tiles: Vec::new(),
            temp_area_reveals: vec![Vec::new(); count],
            current_tick: Tick::ZERO,
            remembered_seen_gen: vec![0; total_tiles],
            remembered_gen_counter: 0,
            scratch_stale_remembered: Vec::new(),
            isolated_player_fog: BTreeMap::new(),
            isolated_shooter_reveals: BTreeMap::new(),
        }
    }

    pub(crate) fn ensure_team_count(&mut self, count: usize) {
        let tiles = self.width * self.height;
        while self.teams.len() < count {
            self.teams.push(TeamFog::new(
                tiles.div_ceil(64).max(1),
                tiles,
                self.mode != FogMode::None,
                false,
            ));
            self.shooter_reveals.push(BTreeMap::new());
            self.temp_area_reveals.push(Vec::new());
        }
    }

    /// Returns the active 3-way [`FogMode`] (`None`, `Regular`, or `Los`).
    #[must_use]
    pub const fn mode(&self) -> FogMode {
        self.mode
    }

    /// Returns whether fog-of-war enforcement is globally enabled (`mode != FogMode::None`).
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        !matches!(self.mode, FogMode::None)
    }

    /// Toggles full map reveal for `team` (used by Sandbox mode or spectator slots).
    pub fn set_reveal_all(&mut self, team: TeamId, reveal: bool) {
        if let Some(tf) = self.teams.get_mut(usize::from(team.0)) {
            tf.reveal_all = reveal;
        }
    }

    /// Returns `true` if terrain geometry is pre-revealed across the entire map (`revealed_map`).
    #[must_use]
    pub const fn is_terrain_revealed(&self) -> bool {
        self.terrain_revealed
    }

    /// Toggles pre-revealed terrain (`revealed_map`) without altering per-team visited fog bitsets.
    pub const fn set_terrain_revealed(&mut self, revealed: bool) {
        self.terrain_revealed = revealed;
    }

    /// Adds a temporary circular fog revealer for `team` (e.g. `15 t` / `360 t` nuke impact reveal)
    /// and immediately stamps it into both `visible` and `explored`.
    pub fn add_temp_area_reveal(
        &mut self,
        team: TeamId,
        pos: Vec2Fx,
        radius_tiles: i32,
        duration_ticks: u64,
        current_tick: Tick,
    ) {
        self.add_temp_area_reveal_for_viewer(
            team,
            None,
            pos,
            radius_tiles,
            duration_ticks,
            current_tick,
        );
    }

    /// Registers a temporary circular area fog revealer routed to `team` and, when isolated
    /// per-player fog is active, to the intended `viewer_player` (or all isolated grids on `team`
    /// if `viewer_player` is `None`).
    pub fn add_temp_area_reveal_for_viewer(
        &mut self,
        team: TeamId,
        viewer_player: Option<rw_types::PlayerId>,
        pos: Vec2Fx,
        radius_tiles: i32,
        duration_ticks: u64,
        current_tick: Tick,
    ) {
        self.current_tick = current_tick;
        let team_idx = usize::from(team.0);
        if radius_tiles <= 0 || duration_ticks == 0 || team_idx >= self.teams.len() {
            return;
        }
        let expiry_tick = Tick(current_tick.0.saturating_add(duration_ticks));
        if let Some(list) = self.temp_area_reveals.get_mut(team_idx) {
            list.push(TempAreaReveal {
                pos,
                radius_tiles,
                expiry_tick,
                viewer_player,
            });
        }
        let center = self.world_to_tile(pos);
        let is_regular = self.mode == FogMode::Regular;
        let use_radial = !self.has_cliffs;
        let tile_size = self.tile_size;
        let w = self.width;
        let h = self.height;
        if let Some(tf) = self.teams.get_mut(team_idx) {
            Self::stamp_temp_area_into_grid(
                tf,
                w,
                h,
                tile_size,
                is_regular,
                use_radial,
                pos,
                center,
                radius_tiles,
            );
        }
        if let Some(player) = viewer_player
            && let Some(tf) = self.isolated_player_fog.get_mut(&player)
        {
            Self::stamp_temp_area_into_grid(
                tf,
                w,
                h,
                tile_size,
                is_regular,
                use_radial,
                pos,
                center,
                radius_tiles,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stamp_temp_area_into_grid(
        tf: &mut TeamFog,
        w: usize,
        h: usize,
        tile_size: Fixed,
        is_regular: bool,
        use_radial: bool,
        pos: Vec2Fx,
        center: TilePos,
        radius_tiles: i32,
    ) {
        if use_radial {
            stamp_radial_fog_flat(
                &mut tf.visible,
                &mut tf.explored,
                w,
                h,
                pos,
                tile_size,
                radius_tiles,
            );
            if is_regular {
                stamp_radial_fog_flat(
                    &mut tf.retained_visible,
                    &mut tf.explored,
                    w,
                    h,
                    pos,
                    tile_size,
                    radius_tiles,
                );
            }
        } else {
            stamp_circle_two(
                &mut tf.visible,
                &mut tf.explored,
                w,
                h,
                center,
                radius_tiles,
            );
            if is_regular {
                stamp_circle_two(
                    &mut tf.retained_visible,
                    &mut tf.explored,
                    w,
                    h,
                    center,
                    radius_tiles,
                );
            }
        }
    }

    /// Returns `true` if any team has an active temporary circular area revealer.
    #[must_use]
    pub fn has_any_temp_area_reveals(&self) -> bool {
        self.temp_area_reveals.iter().any(|list| !list.is_empty())
    }

    /// Returns `true` if any temporary circular area revealer has expired (`expiry_tick < current_tick`).
    #[must_use]
    pub fn has_expired_temp_area_reveals(&self, current_tick: Tick) -> bool {
        self.temp_area_reveals
            .iter()
            .any(|list| list.iter().any(|rev| rev.expiry_tick < current_tick))
    }

    /// Prunes expired temporary circular area revealers (`expiry_tick < current_tick`), keeping
    /// revealers with remaining time `0` (`expiry_tick == current_tick`) alive for one final tick.
    pub fn prune_expired_temp_area_reveals(&mut self, current_tick: Tick) -> bool {
        self.current_tick = current_tick;
        let mut removed = false;
        for list in &mut self.temp_area_reveals {
            let before = list.len();
            list.retain(|rev| rev.expiry_tick >= current_tick);
            if list.len() != before {
                removed = true;
            }
        }
        removed
    }

    /// Re-stamps all active temporary circular area revealers into `visible` and `explored`.
    pub fn stamp_temp_area_reveals(&mut self, current_tick: Tick) {
        self.current_tick = current_tick;
        let w = self.width;
        let h = self.height;
        let tile_size = self.tile_size;
        let is_regular = self.mode == FogMode::Regular;
        let use_radial = !self.has_cliffs;
        for (team_idx, list) in self.temp_area_reveals.iter().enumerate() {
            let Some(tf) = self.teams.get_mut(team_idx) else {
                continue;
            };
            for rev in list {
                if rev.expiry_tick >= current_tick {
                    if use_radial {
                        stamp_radial_fog_flat(
                            &mut tf.visible,
                            &mut tf.explored,
                            w,
                            h,
                            rev.pos,
                            tile_size,
                            rev.radius_tiles,
                        );
                        if is_regular {
                            stamp_radial_fog_flat(
                                &mut tf.retained_visible,
                                &mut tf.explored,
                                w,
                                h,
                                rev.pos,
                                tile_size,
                                rev.radius_tiles,
                            );
                        }
                    } else {
                        let center = if tile_size.to_raw() == Fixed::ONE.to_raw() {
                            TilePos::new(rev.pos.x.to_int_floor(), rev.pos.y.to_int_floor())
                        } else {
                            TilePos::from_world(rev.pos, tile_size)
                        };
                        stamp_circle_two(
                            &mut tf.visible,
                            &mut tf.explored,
                            w,
                            h,
                            center,
                            rev.radius_tiles,
                        );
                        if is_regular {
                            stamp_circle_two(
                                &mut tf.retained_visible,
                                &mut tf.explored,
                                w,
                                h,
                                center,
                                rev.radius_tiles,
                            );
                        }
                    }
                }
            }
        }
    }

    /// Returns `true` if `team` has explicit omniscient reveal (`SandboxRevealFog` / observer),
    /// independent of terrain fog mode (`FogMode::None`).
    #[must_use]
    pub fn is_explicit_reveal_all(&self, team: TeamId) -> bool {
        self.teams
            .get(usize::from(team.0))
            .is_some_and(|tf| tf.reveal_all)
    }

    /// Returns `true` if `team` currently has full map reveal enabled
    /// (`FogMode::None` OR `SandboxRevealFog` active for `team`).
    #[must_use]
    pub fn is_reveal_all(&self, team: TeamId) -> bool {
        matches!(self.mode, FogMode::None) || self.is_explicit_reveal_all(team)
    }

    /// Synchronizes the current simulation tick used to evaluate temporary shooter reveals.
    pub const fn set_current_tick(&mut self, tick: Tick) {
        self.current_tick = tick;
    }

    /// Clears any cached sight-crossing stamp for `unit_id` (e.g. on embark, unload,
    /// team transfer, or removal) so a later revisit to the same tile cannot skip a cast.
    pub(crate) fn clear_unit_sight_stamp(&mut self, unit_id: UnitId) {
        if let Some(slot) = self.last_sight_stamps.get_mut(unit_id.index as usize) {
            *slot = None;
        }
    }

    /// Clears dynamic `visible`, `radar`, and `stealth_detect` layers for all teams before stamping.
    pub fn begin_refresh(&mut self) {
        self.last_sight_stamps.clear();
        for tf in &mut self.teams {
            tf.clear_dynamic();
        }
    }

    pub(crate) const fn tracks_tile_crossings(&self) -> bool {
        !self.has_cliffs && self.is_enabled()
    }

    pub(crate) fn los_reset_due(&self, tick: Tick) -> bool {
        self.tracks_tile_crossings()
            && self.mode == FogMode::Los
            && tick.0 % LOS_CYCLE == FIRST_LOS_RESET
    }

    /// Refresh sensors and temporary reveals independently of the observer sight cycle.
    pub(crate) fn begin_world_refresh(&mut self, reset_los: bool) {
        if !self.tracks_tile_crossings() {
            self.begin_refresh();
            return;
        }
        if reset_los {
            self.last_sight_stamps.clear();
        }
        for tf in &mut self.teams {
            if reset_los {
                tf.retained_visible.fill(0);
            }
            tf.visible.copy_from_slice(&tf.retained_visible);
            tf.radar.fill(0);
            tf.stealth_detect.fill(0);
        }
    }

    /// Returns whether this map contains any cliff or elevated-plateau LOS occluders.
    #[must_use]
    pub const fn has_cliffs(&self) -> bool {
        self.has_cliffs
    }

    /// Returns whether any team or isolated player currently tracks an active temporary shooter reveal.
    #[must_use]
    pub fn has_any_shooter_reveals(&self) -> bool {
        self.shooter_reveals.iter().any(|map| !map.is_empty())
            || self.has_any_isolated_shooter_reveals()
    }

    /// Returns whether any isolated player currently tracks an active temporary shooter reveal.
    #[must_use]
    pub fn has_any_isolated_shooter_reveals(&self) -> bool {
        self.isolated_shooter_reveals
            .values()
            .any(|map| !map.is_empty())
    }

    /// Returns whether any team currently tracks remembered enemy structures ("fog memory").
    #[must_use]
    pub fn has_any_remembered_structures(&self) -> bool {
        self.teams
            .iter()
            .any(|tf| !tf.remembered_structures.is_empty())
    }

    /// Clears the per-team air and ground deduplication scratch buffers before stamping one team's vision.
    pub fn reset_sight_dedup(&mut self) {
        self.scratch_max_ground_sight.fill(0);
        if self.has_cliffs {
            self.scratch_max_air_sight.fill(0);
        }
    }

    /// Records a brief temporary reveal (`REVEAL_ON_FIRE_TICKS = 105` / `1.75 s`) of a non-stealth
    /// `shooter` to `victim_team` and stamps an immediate mini-reveal bubble into `visible`.
    pub fn record_shooter_reveal(
        &mut self,
        victim_team: TeamId,
        shooter: UnitId,
        shooter_pos: Vec2Fx,
        current_tick: Tick,
    ) {
        self.record_shooter_reveal_timer(victim_team, shooter, current_tick);
        self.stamp_temp_visible_circle(victim_team, shooter_pos, SHOOTER_REVEAL_MINI_RADIUS_TILES);
    }

    /// Records or extends a temporary fire-reveal timer without immediately stamping the
    /// `visible` bitset (used when the shooter's tile is already visible on this tick so
    /// temporary-vision overlaps still keep the shooter revealed for `REVEAL_ON_FIRE_TICKS`).
    pub fn record_shooter_reveal_timer(
        &mut self,
        victim_team: TeamId,
        shooter: UnitId,
        current_tick: Tick,
    ) {
        self.current_tick = current_tick;
        let team_idx = usize::from(victim_team.0);
        let expiry = Tick(current_tick.0.saturating_add(REVEAL_ON_FIRE_TICKS));
        if let Some(map) = self.shooter_reveals.get_mut(team_idx) {
            let mut final_expiry = expiry;
            map.entry(shooter)
                .and_modify(|existing| {
                    if expiry > *existing {
                        *existing = expiry;
                    }
                    final_expiry = *existing;
                })
                .or_insert(expiry);
            if final_expiry < self.min_shooter_expiry {
                self.min_shooter_expiry = final_expiry;
            }
            if let Some(tf) = self.teams.get_mut(team_idx)
                && !tf.shooter_fast_collision
            {
                let idx = shooter.index as usize;
                if idx >= tf.shooter_reveal_fast.len() {
                    tf.shooter_reveal_fast.resize(idx + 1, (0, Tick::ZERO));
                }
                let slot = &mut tf.shooter_reveal_fast[idx];
                if slot.1 != Tick::ZERO && slot.0 != shooter.generation {
                    tf.shooter_fast_collision = true;
                } else {
                    *slot = (shooter.generation, final_expiry);
                }
            }
        }
    }

    /// Stamps a temporary visibility circle into `visible` ONLY (without marking `explored`).
    pub fn stamp_temp_visible_circle(&mut self, team: TeamId, pos: Vec2Fx, radius_tiles: i32) {
        let center = self.world_to_tile(pos);
        let Some(tf) = self.teams.get_mut(usize::from(team.0)) else {
            return;
        };
        stamp_circle_one(
            &mut tf.visible,
            self.width,
            self.height,
            center,
            radius_tiles,
        );
    }

    /// Records a temporary shooter reveal strictly for `victim_player` when `share_fog_with_allies == false`
    /// and stamps an immediate mini-reveal bubble into that player's isolated `visible` grid (`P4SC-004`).
    pub fn record_isolated_shooter_reveal(
        &mut self,
        victim_player: rw_types::PlayerId,
        shooter: UnitId,
        shooter_pos: Vec2Fx,
        current_tick: Tick,
    ) {
        self.record_isolated_shooter_reveal_timer(victim_player, shooter, current_tick);
        let total_tiles = self.width.saturating_mul(self.height);
        let word_count = total_tiles.div_ceil(64).max(1);
        let retain_sight = self.mode != FogMode::None;
        let center = self.world_to_tile(shooter_pos);
        let tf = self
            .isolated_player_fog
            .entry(victim_player)
            .or_insert_with(|| TeamFog::new(word_count, total_tiles, retain_sight, false));
        stamp_circle_one(
            &mut tf.visible,
            self.width,
            self.height,
            center,
            SHOOTER_REVEAL_MINI_RADIUS_TILES,
        );
    }

    /// Records or extends a temporary fire-reveal timer strictly for `victim_player` without
    /// stamping a mini-bubble (used when `shooter`'s tile is already visible to `victim_player`).
    pub fn record_isolated_shooter_reveal_timer(
        &mut self,
        victim_player: rw_types::PlayerId,
        shooter: UnitId,
        current_tick: Tick,
    ) {
        self.current_tick = current_tick;
        let expiry = Tick(current_tick.0.saturating_add(REVEAL_ON_FIRE_TICKS));
        let map = self
            .isolated_shooter_reveals
            .entry(victim_player)
            .or_default();
        let mut final_expiry = expiry;
        map.entry(shooter)
            .and_modify(|existing| {
                if expiry > *existing {
                    *existing = expiry;
                }
                final_expiry = *existing;
            })
            .or_insert(expiry);
        if final_expiry < self.min_shooter_expiry {
            self.min_shooter_expiry = final_expiry;
        }
    }

    /// Returns `true` if `shooter` currently has an active fire-reveal timer for isolated `viewer`.
    #[inline]
    #[must_use]
    pub fn is_isolated_player_shooter_revealed(
        &self,
        viewer: rw_types::PlayerId,
        shooter: UnitId,
    ) -> bool {
        self.isolated_shooter_reveals
            .get(&viewer)
            .and_then(|map| map.get(&shooter))
            .is_some_and(|&expiry| expiry > self.current_tick)
    }

    /// Returns `true` if any recorded shooter reveal expires at or before `current_tick`.
    #[must_use]
    pub fn has_expired_shooter_reveals(&self, current_tick: Tick) -> bool {
        if self.min_shooter_expiry > current_tick {
            return false;
        }
        self.shooter_reveals
            .iter()
            .any(|map| map.values().any(|&expiry| expiry <= current_tick))
            || self
                .isolated_shooter_reveals
                .values()
                .any(|map| map.values().any(|&expiry| expiry <= current_tick))
    }

    /// Prunes all expired shooter reveals (`expiry <= current_tick`) deterministically.
    ///
    /// Returns `true` if at least one entry was removed.
    pub fn prune_expired_shooter_reveals(&mut self, current_tick: Tick) -> bool {
        self.current_tick = current_tick;
        if self.min_shooter_expiry > current_tick {
            return false;
        }
        let mut removed_any = false;
        let mut next_min = Tick(u64::MAX);
        for (team_idx, map) in self.shooter_reveals.iter_mut().enumerate() {
            let before = map.len();
            let tf = self.teams.get_mut(team_idx);
            if let Some(tf) = tf {
                map.retain(|&uid, &mut expiry| {
                    if expiry > current_tick {
                        if expiry < next_min {
                            next_min = expiry;
                        }
                        true
                    } else {
                        if !tf.shooter_fast_collision
                            && let Some(slot) = tf.shooter_reveal_fast.get_mut(uid.index as usize)
                            && slot.0 == uid.generation
                        {
                            *slot = (0, Tick::ZERO);
                        }
                        false
                    }
                });
                if map.is_empty() && tf.shooter_fast_collision {
                    tf.shooter_reveal_fast.fill((0, Tick::ZERO));
                    tf.shooter_fast_collision = false;
                }
            } else {
                map.retain(|_, &mut expiry| {
                    if expiry > current_tick {
                        if expiry < next_min {
                            next_min = expiry;
                        }
                        true
                    } else {
                        false
                    }
                });
            }
            if map.len() != before {
                removed_any = true;
            }
        }
        for map in self.isolated_shooter_reveals.values_mut() {
            let before = map.len();
            map.retain(|_, &mut expiry| {
                if expiry > current_tick {
                    if expiry < next_min {
                        next_min = expiry;
                    }
                    true
                } else {
                    false
                }
            });
            if map.len() != before {
                removed_any = true;
            }
        }
        self.isolated_shooter_reveals
            .retain(|_, map| !map.is_empty());
        self.min_shooter_expiry = next_min;
        removed_any
    }

    /// Removes `shooter` from a single viewer team's temporary shooter-reveal map (`PXV034`).
    fn remove_shooter_reveal_for_team(&mut self, team_idx: usize, shooter: UnitId) -> bool {
        let Some(map) = self.shooter_reveals.get_mut(team_idx) else {
            return false;
        };
        if map.remove(&shooter).is_some() {
            if let Some(tf) = self.teams.get_mut(team_idx) {
                if !tf.shooter_fast_collision
                    && let Some(slot) = tf.shooter_reveal_fast.get_mut(shooter.index as usize)
                    && slot.0 == shooter.generation
                {
                    *slot = (0, Tick::ZERO);
                }
                if map.is_empty() && tf.shooter_fast_collision {
                    tf.shooter_fast_collision = false;
                    tf.shooter_reveal_fast.fill((0, Tick::ZERO));
                }
            }
            return true;
        }
        false
    }

    /// Removes `shooter` from every team's temporary shooter-reveal map (e.g. on death/embark).
    ///
    /// Returns `true` if at least one reveal entry was actually removed.
    pub fn remove_shooter_reveal(&mut self, shooter: UnitId) -> bool {
        let mut removed = false;
        for (team_idx, map) in self.shooter_reveals.iter_mut().enumerate() {
            if map.remove(&shooter).is_some() {
                removed = true;
                if let Some(tf) = self.teams.get_mut(team_idx) {
                    if !tf.shooter_fast_collision
                        && let Some(slot) = tf.shooter_reveal_fast.get_mut(shooter.index as usize)
                        && slot.0 == shooter.generation
                    {
                        *slot = (0, Tick::ZERO);
                    }
                    if map.is_empty() && tf.shooter_fast_collision {
                        tf.shooter_reveal_fast.fill((0, Tick::ZERO));
                        tf.shooter_fast_collision = false;
                    }
                }
            }
        }
        for map in self.isolated_shooter_reveals.values_mut() {
            if map.remove(&shooter).is_some() {
                removed = true;
            }
        }
        self.isolated_shooter_reveals
            .retain(|_, map| !map.is_empty());
        removed
    }

    /// Builds a `32x32` (`4x4`-tile) visibility bitmask (`[u64; 16]`, 1 bit per spatial cell)
    /// for `viewer` on `128x128` unit-tile `FogMode::Los` maps, covering active direct sight,
    /// stealth detection, and active shooter reveals. Returns `false` when conservative full
    /// cell scanning is required (non-128 map, `reveal_all`, or `FogMode::None`/`Regular`).
    pub(crate) fn build_visible_4x4_mask(
        &self,
        viewer: TeamId,
        units: &UnitArena<UnitState>,
        out: &mut [u64; 16],
    ) -> bool {
        if self.mode != FogMode::Los
            || self.width != 128
            || self.height != 128
            || self.tile_size.to_raw() != Fixed::ONE.to_raw()
        {
            return false;
        }
        let team_idx = usize::from(viewer.0);
        let Some(tf) = self.teams.get(team_idx) else {
            return false;
        };
        if tf.reveal_all || tf.visible.len() < 256 || tf.stealth_detect.len() < 256 {
            return false;
        }
        *out = [0_u64; 16];
        let vis = &tf.visible;
        let det = &tf.stealth_detect;
        for row in 0..32_usize {
            let base = row * 8;
            let lo = (vis[base] | det[base])
                | (vis[base + 2] | det[base + 2])
                | (vis[base + 4] | det[base + 4])
                | (vis[base + 6] | det[base + 6]);
            let hi = (vis[base + 1] | det[base + 1])
                | (vis[base + 3] | det[base + 3])
                | (vis[base + 5] | det[base + 5])
                | (vis[base + 7] | det[base + 7]);
            let mut row_bits = 0_u32;
            if lo != 0 {
                for c in 0..16_usize {
                    if ((lo >> (c * 4)) & 0xF) != 0 {
                        row_bits |= 1_u32 << c;
                    }
                }
            }
            if hi != 0 {
                for c in 0..16_usize {
                    if ((hi >> (c * 4)) & 0xF) != 0 {
                        row_bits |= 1_u32 << (16 + c);
                    }
                }
            }
            let word_idx = row >> 1;
            let shift = (row & 1) * 32;
            out[word_idx] |= u64::from(row_bits) << shift;
        }
        if let Some(map) = self.shooter_reveals.get(team_idx) {
            for (&uid, &expiry) in map {
                if expiry > self.current_tick
                    && let Some(u) = units.get(uid)
                {
                    #[expect(clippy::cast_sign_loss, reason = "clamped to [0, 127] before shift")]
                    let cx = (u.pos.x.to_int_floor().clamp(0, 127) >> 2) as usize;
                    #[expect(clippy::cast_sign_loss, reason = "clamped to [0, 127] before shift")]
                    let cy = (u.pos.y.to_int_floor().clamp(0, 127) >> 2) as usize;
                    let cell = cy * 32 + cx;
                    out[cell >> 6] |= 1_u64 << (cell & 63);
                }
            }
        }
        true
    }

    /// Returns `true` if `shooter` currently has an active fire-reveal timer for `viewer`.
    #[inline]
    #[must_use]
    pub fn is_shooter_revealed(&self, viewer: TeamId, shooter: UnitId) -> bool {
        let team_idx = usize::from(viewer.0);
        let Some(tf) = self.teams.get(team_idx) else {
            return false;
        };
        if !tf.shooter_fast_collision {
            return tf
                .shooter_reveal_fast
                .get(shooter.index as usize)
                .is_some_and(|&(gen_id, expiry)| {
                    gen_id == shooter.generation && expiry > self.current_tick
                });
        }
        self.shooter_reveals
            .get(team_idx)
            .and_then(|map| map.get(&shooter))
            .is_some_and(|&expiry| expiry > self.current_tick)
    }

    /// Queues an observer on a flat (non-cliff) map for exact fractional-tile radial falloff
    /// stamping with interior culling.
    #[inline]
    pub(crate) fn queue_flat_observer(
        &mut self,
        unit: &UnitState,
        sight_range: Fixed,
        radar_range: Fixed,
        stealth_detect_range: Fixed,
    ) {
        let team_idx = usize::from(unit.team.0);
        let pos = unit.pos;
        let w = self.width;
        let h = self.height;
        let tile_size = self.tile_size;
        let center = self.world_to_tile(pos);
        let sight_tiles = range_to_tiles(sight_range, tile_size);
        let radar_tiles = range_to_tiles(radar_range, tile_size);
        let detect_tiles = range_to_tiles(stealth_detect_range, tile_size);
        // Crossings trigger a new stamp, but the radial falloff uses the full fractional
        // position at that instant. A sensor refresh within the tile must not widen it.
        let stamp = if self.tracks_tile_crossings() {
            let idx = unit.id.index as usize;
            if self.last_sight_stamps.len() <= idx {
                self.last_sight_stamps.resize(idx + 1, None);
            }
            let key = (unit.id.generation, unit.team, center, sight_tiles);
            self.last_sight_stamps[idx].replace(key) != Some(key)
        } else {
            true
        };
        let Some(tf) = self.teams.get_mut(team_idx) else {
            return;
        };

        if stamp && sight_tiles > 0 {
            let (obs_col_raw, obs_row_raw) = if tile_size.to_raw() == Fixed::ONE.to_raw() {
                (pos.x.to_raw(), pos.y.to_raw())
            } else {
                (
                    pos.x.saturating_div(tile_size).to_raw(),
                    pos.y.saturating_div(tile_size).to_raw(),
                )
            };
            let cur_r = u16::try_from(sight_tiles).unwrap_or(u16::MAX);
            if let (Ok(cx), Ok(cy)) = (
                usize::try_from(obs_col_raw >> 16),
                usize::try_from(obs_row_raw >> 16),
            ) && cx < w
                && cy < h
                && sight_tiles <= i32::from(u16::MAX)
            {
                let tile_idx = cy * w + cx;
                if let Some(slot) = tf.scratch_sight.get_mut(tile_idx) {
                    if *slot == 0 {
                        tf.scratch_dirty_flat_tiles.push(tile_idx);
                    }
                    if cur_r > *slot {
                        *slot = cur_r;
                    }
                }
                tf.scratch_flat_obs
                    .push((obs_col_raw, obs_row_raw, sight_tiles));
            } else {
                let _ = stamp_radial_fog_flat_raw(
                    &mut tf.visible,
                    &mut tf.explored,
                    w,
                    h,
                    i64::from(obs_col_raw),
                    i64::from(obs_row_raw),
                    sight_tiles,
                );
            }
        }
        if radar_tiles > 0 {
            stamp_circle_one(&mut tf.radar, w, h, center, radar_tiles);
        }
        if detect_tiles > 0 {
            stamp_circle_one(&mut tf.stealth_detect, w, h, center, detect_tiles);
        }
    }

    /// Stamps all queued flat-map observers via exact radial falloff, ordering burst flushes
    /// (`>= 512` observers) coarse-grid + perimeter first so interior circles hit the exact radial
    /// bit-envelope early-out, then retains sight before temporary reveals are applied.
    #[expect(
        clippy::too_many_lines,
        reason = "two-stage burst ordering for large flat-fog LOS resets with exact radial coverage early-out"
    )]
    pub(crate) fn flush_flat_observers_to_visible_and_explored(&mut self) {
        let w = self.width;
        let h = self.height;
        let retain_sight = self.mode == FogMode::Regular || self.tracks_tile_crossings();

        for tf in &mut self.teams {
            let obs_len = tf.scratch_flat_obs.len();
            if obs_len > 0 {
                if obs_len >= 512 {
                    let word_count = obs_len.div_ceil(64);
                    tf.scratch_stamped.resize(word_count, 0);
                    tf.scratch_stamped.fill(0);
                    // Clear dirty tiles in `scratch_sight` so Stage 2 can reuse it as an exact
                    // per-tile covered-radius cache (`tile_covered_r[tile_idx]`).
                    for &tile_idx in &tf.scratch_dirty_flat_tiles {
                        if let Some(slot) = tf.scratch_sight.get_mut(tile_idx) {
                            *slot = 0;
                        }
                    }

                    if w <= 256 && h <= 256 {
                        const NONE_IDX: u32 = u32::MAX;
                        let mut row_min_reach = [i64::MAX; 256];
                        let mut row_min_idx = [NONE_IDX; 256];
                        let mut row_max_reach = [i64::MIN; 256];
                        let mut row_max_idx = [NONE_IDX; 256];
                        let mut col_min_reach = [i64::MAX; 256];
                        let mut col_min_idx = [NONE_IDX; 256];
                        let mut col_max_reach = [i64::MIN; 256];
                        let mut col_max_idx = [NONE_IDX; 256];
                        let mut coarse_idx = [NONE_IDX; 256];
                        let mut coarse_r = [0_i32; 256];
                        let coarse_shift: usize = if w <= 128 && h <= 128 { 3 } else { 4 };
                        let mut first_row = 256_usize;
                        let mut last_row = 0_usize;
                        let mut first_col = 256_usize;
                        let mut last_col = 0_usize;

                        for (idx, &(obs_col_raw, obs_row_raw, cur_r)) in
                            tf.scratch_flat_obs.iter().enumerate()
                        {
                            let Ok(idx_u32) = u32::try_from(idx) else {
                                continue;
                            };
                            let clamped_x = (obs_col_raw >> 16).clamp(0, 255);
                            let clamped_y = (obs_row_raw >> 16).clamp(0, 255);
                            #[expect(
                                clippy::cast_sign_loss,
                                reason = "clamped_x and clamped_y are clamped to 0..=255"
                            )]
                            let (cx, cy) = (clamped_x as usize, clamped_y as usize);
                            let r_raw = i64::from(cur_r) << 16;
                            let col_lo = i64::from(obs_col_raw) - r_raw;
                            let col_hi = i64::from(obs_col_raw) + r_raw;
                            let row_lo = i64::from(obs_row_raw) - r_raw;
                            let row_hi = i64::from(obs_row_raw) + r_raw;

                            if cy < first_row {
                                first_row = cy;
                            }
                            if cy > last_row {
                                last_row = cy;
                            }
                            if cx < first_col {
                                first_col = cx;
                            }
                            if cx > last_col {
                                last_col = cx;
                            }

                            if col_lo < row_min_reach[cy] {
                                row_min_reach[cy] = col_lo;
                                row_min_idx[cy] = idx_u32;
                            }
                            if col_hi > row_max_reach[cy] {
                                row_max_reach[cy] = col_hi;
                                row_max_idx[cy] = idx_u32;
                            }
                            if row_lo < col_min_reach[cx] {
                                col_min_reach[cx] = row_lo;
                                col_min_idx[cx] = idx_u32;
                            }
                            if row_hi > col_max_reach[cx] {
                                col_max_reach[cx] = row_hi;
                                col_max_idx[cx] = idx_u32;
                            }

                            let cell = ((cy >> coarse_shift) << 4) | (cx >> coarse_shift);
                            if coarse_idx[cell] == NONE_IDX || cur_r > coarse_r[cell] {
                                coarse_idx[cell] = idx_u32;
                                coarse_r[cell] = cur_r;
                            }
                        }

                        let mut stamp_once = |idx_u32: u32| {
                            if idx_u32 == NONE_IDX {
                                return;
                            }
                            let idx = idx_u32 as usize;
                            let word = idx >> 6;
                            let bit = 1_u64 << (idx & 63);
                            if (tf.scratch_stamped[word] & bit) != 0 {
                                return;
                            }
                            tf.scratch_stamped[word] |= bit;
                            let (obs_col_raw, obs_row_raw, cur_r) = tf.scratch_flat_obs[idx];
                            let tile_idx_opt = if obs_col_raw >= 0
                                && obs_row_raw >= 0
                                && cur_r > 0
                                && cur_r <= i32::from(u16::MAX)
                            {
                                #[expect(
                                    clippy::cast_sign_loss,
                                    reason = "obs_col_raw and obs_row_raw are checked >= 0"
                                )]
                                let (cx, cy) =
                                    ((obs_col_raw >> 16) as usize, (obs_row_raw >> 16) as usize);
                                (cx < w && cy < h).then_some(cy * w + cx)
                            } else {
                                None
                            };
                            if let Some(tile_idx) = tile_idx_opt
                                && let Some(&cov_r) = tf.scratch_sight.get(tile_idx)
                                && i32::from(cov_r) >= cur_r
                            {
                                return;
                            }
                            let superset_covered = stamp_radial_fog_flat_raw(
                                &mut tf.visible,
                                &mut tf.explored,
                                w,
                                h,
                                i64::from(obs_col_raw),
                                i64::from(obs_row_raw),
                                cur_r,
                            );
                            if superset_covered
                                && let Some(tile_idx) = tile_idx_opt
                                && let Some(slot) = tf.scratch_sight.get_mut(tile_idx)
                                && let Ok(r_u16) = u16::try_from(cur_r)
                                && r_u16 > *slot
                            {
                                *slot = r_u16;
                            }
                        };

                        // Stage 1a: Stamp coarse 16x16 interior anchors + stride-8 perimeter anchors.
                        for &idx_u32 in &coarse_idx {
                            stamp_once(idx_u32);
                        }
                        if first_row <= last_row {
                            stamp_once(row_min_idx[first_row]);
                            stamp_once(row_max_idx[first_row]);
                            stamp_once(row_min_idx[last_row]);
                            stamp_once(row_max_idx[last_row]);
                            let mut r = first_row;
                            while r <= last_row {
                                stamp_once(row_min_idx[r]);
                                stamp_once(row_max_idx[r]);
                                r += 8;
                            }
                        }
                        if first_col <= last_col {
                            stamp_once(col_min_idx[first_col]);
                            stamp_once(col_max_idx[first_col]);
                            stamp_once(col_min_idx[last_col]);
                            stamp_once(col_max_idx[last_col]);
                            let mut c = first_col;
                            while c <= last_col {
                                stamp_once(col_min_idx[c]);
                                stamp_once(col_max_idx[c]);
                                c += 8;
                            }
                        }

                        // Stage 1b: Stamp remaining extreme-reach perimeter observers.
                        if first_row <= last_row {
                            for r in first_row..=last_row {
                                stamp_once(row_min_idx[r]);
                                stamp_once(row_max_idx[r]);
                            }
                        }
                        if first_col <= last_col {
                            for c in first_col..=last_col {
                                stamp_once(col_min_idx[c]);
                                stamp_once(col_max_idx[c]);
                            }
                        }
                    } else {
                        let mut idx = 0_usize;
                        while idx < obs_len {
                            tf.scratch_stamped[idx >> 6] |= 1_u64 << (idx & 63);
                            let (obs_col_raw, obs_row_raw, cur_r) = tf.scratch_flat_obs[idx];
                            let _ = stamp_radial_fog_flat_raw(
                                &mut tf.visible,
                                &mut tf.explored,
                                w,
                                h,
                                i64::from(obs_col_raw),
                                i64::from(obs_row_raw),
                                cur_r,
                            );
                            idx += 8;
                        }
                    }

                    // Stage 2: Remaining observers — O(1) per-tile covered-radius cache skips
                    // observers on tiles whose unit-square radial superset is already verified 1.
                    for (idx, &(obs_col_raw, obs_row_raw, cur_r)) in
                        tf.scratch_flat_obs.iter().enumerate()
                    {
                        if (tf.scratch_stamped[idx >> 6] & (1_u64 << (idx & 63))) != 0 {
                            continue;
                        }
                        let tile_idx_opt = if obs_col_raw >= 0
                            && obs_row_raw >= 0
                            && cur_r > 0
                            && cur_r <= i32::from(u16::MAX)
                        {
                            #[expect(
                                clippy::cast_sign_loss,
                                reason = "obs_col_raw and obs_row_raw are checked >= 0"
                            )]
                            let (cx, cy) =
                                ((obs_col_raw >> 16) as usize, (obs_row_raw >> 16) as usize);
                            (cx < w && cy < h).then_some(cy * w + cx)
                        } else {
                            None
                        };
                        if let Some(tile_idx) = tile_idx_opt
                            && let Some(&cov_r) = tf.scratch_sight.get(tile_idx)
                            && i32::from(cov_r) >= cur_r
                        {
                            continue;
                        }
                        let superset_covered = stamp_radial_fog_flat_raw(
                            &mut tf.visible,
                            &mut tf.explored,
                            w,
                            h,
                            i64::from(obs_col_raw),
                            i64::from(obs_row_raw),
                            cur_r,
                        );
                        if superset_covered
                            && let Some(tile_idx) = tile_idx_opt
                            && let Some(slot) = tf.scratch_sight.get_mut(tile_idx)
                            && let Ok(r_u16) = u16::try_from(cur_r)
                            && r_u16 > *slot
                        {
                            *slot = r_u16;
                        }
                    }
                } else {
                    for &(obs_col_raw, obs_row_raw, cur_r) in &tf.scratch_flat_obs {
                        let tile_col = obs_col_raw >> 16;
                        let tile_row = obs_row_raw >> 16;
                        let req_r = u16::try_from(cur_r.saturating_add(2)).unwrap_or(u16::MAX);
                        if cur_r >= 6
                            && cur_r <= i32::from(u16::MAX - 2)
                            && ((tile_col & 1) != 0 || (tile_row & 1) != 0)
                            && let (Ok(cx), Ok(cy)) =
                                (usize::try_from(tile_col), usize::try_from(tile_row))
                        {
                            let x0 = if (cx & 1) == 0 {
                                cx.checked_sub(2)
                            } else {
                                cx.checked_sub(1)
                            };
                            let x1 = if (cx & 1) == 0 { cx + 2 } else { cx + 1 };
                            let y0 = if (cy & 1) == 0 {
                                cy.checked_sub(2)
                            } else {
                                cy.checked_sub(1)
                            };
                            let y1 = if (cy & 1) == 0 { cy + 2 } else { cy + 1 };
                            if let (Some(x0), Some(y0)) = (x0, y0)
                                && x1 < w
                                && y1 < h
                                && tf.scratch_sight[y0 * w + x0] >= req_r
                                && tf.scratch_sight[y0 * w + x1] >= req_r
                                && tf.scratch_sight[y1 * w + x0] >= req_r
                                && tf.scratch_sight[y1 * w + x1] >= req_r
                            {
                                continue;
                            }
                        }
                        let _ = stamp_radial_fog_flat_raw(
                            &mut tf.visible,
                            &mut tf.explored,
                            w,
                            h,
                            i64::from(obs_col_raw),
                            i64::from(obs_row_raw),
                            cur_r,
                        );
                    }
                }
                tf.scratch_flat_obs.clear();
                for &tile_idx in &tf.scratch_dirty_flat_tiles {
                    if let Some(slot) = tf.scratch_sight.get_mut(tile_idx) {
                        *slot = 0;
                    }
                }
                tf.scratch_dirty_flat_tiles.clear();
            }
            if retain_sight {
                tf.retain_visible();
            }
        }
    }

    /// Re-stamps all active temporary shooter-reveal mini-bubbles directly without per-tick
    /// `Vec<UnitId>` allocations, deduplicating identical tile centers and pruning dead/stealth entries.
    pub(crate) fn restamp_active_shooter_reveals(&mut self, units: &UnitArena<UnitState>) {
        let w = self.width;
        let h = self.height;
        let tile_size = self.tile_size;
        let current_tick = self.current_tick;
        let mini_r = SHOOTER_REVEAL_MINI_RADIUS_TILES;
        let team_count = self.teams.len();
        self.scratch_stale_shooters.clear();

        for team_idx in 0..team_count {
            let Ok(tb) = u8::try_from(team_idx) else {
                continue;
            };
            let team = TeamId(tb);
            let Some(map) = self.shooter_reveals.get(team_idx) else {
                continue;
            };
            if map.is_empty() {
                continue;
            }
            let Some(tf) = self.teams.get_mut(team_idx) else {
                continue;
            };
            self.scratch_dirty_shooter_tiles.clear();
            for (&shooter_id, &expiry) in map {
                if expiry <= current_tick {
                    continue;
                }
                if let Some(shooter) = units.get(shooter_id)
                    && !shooter.is_embarked()
                    && !shooter.is_stealth
                    && shooter.team != team
                {
                    let center = if tile_size.to_raw() == Fixed::ONE.to_raw() {
                        TilePos::new(shooter.pos.x.to_int_floor(), shooter.pos.y.to_int_floor())
                    } else {
                        TilePos::from_world(shooter.pos, tile_size)
                    };
                    if let (Ok(cx), Ok(cy)) = (usize::try_from(center.x), usize::try_from(center.y))
                        && cx < w
                        && cy < h
                    {
                        let tile_idx = cy * w + cx;
                        if let Some(mark) = tf.scratch_sight.get_mut(tile_idx) {
                            if *mark != 0 {
                                continue;
                            }
                            *mark = 1;
                            self.scratch_dirty_shooter_tiles.push(tile_idx);
                        }
                    }
                    stamp_circle_one(&mut tf.visible, w, h, center, mini_r);
                } else {
                    self.scratch_stale_shooters.push((team_idx, shooter_id));
                }
            }
            for &tile_idx in &self.scratch_dirty_shooter_tiles {
                if let Some(mark) = tf.scratch_sight.get_mut(tile_idx) {
                    *mark = 0;
                }
            }
        }

        if !self.scratch_stale_shooters.is_empty() {
            let stale = core::mem::take(&mut self.scratch_stale_shooters);
            for &(team_idx, shooter_id) in &stale {
                let _ = self.remove_shooter_reveal_for_team(team_idx, shooter_id);
            }
            self.scratch_stale_shooters = stale;
            self.scratch_stale_shooters.clear();
        }
    }

    /// Synchronizes `team`'s remembered enemy structure map ("fog memory") against all enemy
    /// structures currently observed as [`UnitVisibility::Visible`].
    ///
    /// Any previously remembered tile that is currently [`FogState::Visible`] and no longer
    /// occupied by a visible enemy structure is invalidated; currently visible enemy structures
    /// are inserted or refreshed in place.
    pub fn sync_remembered_structures(
        &mut self,
        team: TeamId,
        visible_enemy_structures: &[RememberedStructure],
    ) {
        let team_idx = usize::from(team.0);
        if team_idx >= self.teams.len() {
            return;
        }
        if !self.teams[team_idx].remembered_structures.is_empty() {
            let next_gen = self.remembered_gen_counter.wrapping_add(1);
            let active_gen = if next_gen == 0 {
                self.remembered_seen_gen.fill(0);
                1
            } else {
                next_gen
            };
            self.remembered_gen_counter = active_gen;
            let w = self.width;
            let h = self.height;
            for entry in visible_enemy_structures {
                if let (Ok(tx), Ok(ty)) =
                    (usize::try_from(entry.tile.x), usize::try_from(entry.tile.y))
                    && tx < w
                    && ty < h
                {
                    let idx = ty * w + tx;
                    if let Some(slot) = self.remembered_seen_gen.get_mut(idx) {
                        *slot = active_gen;
                    }
                }
            }
            let tile_size = self.tile_size;
            let mut stale = std::mem::take(&mut self.scratch_stale_remembered);
            stale.clear();
            for (&tile, rem) in &self.teams[team_idx].remembered_structures {
                let center_tile = TilePos::from_world(rem.world_pos, tile_size);
                let observed = self.tile_state(team, tile) == FogState::Visible
                    || self.tile_state(team, center_tile) == FogState::Visible;
                if observed {
                    let seen = match (usize::try_from(tile.x), usize::try_from(tile.y)) {
                        (Ok(tx), Ok(ty)) if tx < w && ty < h => {
                            self.remembered_seen_gen.get(ty * w + tx).copied() == Some(active_gen)
                        }
                        _ => visible_enemy_structures.iter().any(|s| s.tile == tile),
                    };
                    if !seen {
                        stale.push(tile);
                    }
                }
            }
            let tf = &mut self.teams[team_idx];
            for &tile in &stale {
                let _ = tf.remembered_structures.remove(&tile);
            }
            self.scratch_stale_remembered = stale;
        }
        let tf = &mut self.teams[team_idx];
        for entry in visible_enemy_structures {
            tf.remembered_structures.insert(entry.tile, entry.clone());
        }
    }

    /// Re-allocates skipped ephemeral scratch buffers and rebuilds derived cliff/shooter tables
    /// after deserializing a [`FogOfWar`] snapshot (`P2SC-048`).
    pub(crate) fn rehydrate_scratch_after_deserialize(&mut self, map: &MapData) {
        let total_tiles = self.width.saturating_mul(self.height);
        self.scratch_max_ground_sight.resize(total_tiles, 0);
        self.scratch_max_ground_sight.fill(0);
        self.scratch_max_air_sight.resize(total_tiles, 0);
        self.scratch_max_air_sight.fill(0);
        self.remembered_seen_gen.resize(total_tiles, 0);
        self.remembered_seen_gen.fill(0);
        self.remembered_gen_counter = 0;
        self.scratch_stale_shooters.clear();
        self.scratch_dirty_shooter_tiles.clear();
        self.scratch_stale_remembered.clear();
        if self.has_cliffs {
            let (cliffs, _) = build_cliff_heights(map, total_tiles);
            self.cliff_heights = cliffs;
        } else {
            self.cliff_heights.clear();
        }
        for (team_idx, tf) in self.teams.iter_mut().enumerate() {
            tf.scratch_sight.resize(total_tiles, 0);
            tf.scratch_sight.fill(0);
            tf.scratch_flat_obs.clear();
            tf.scratch_dirty_flat_tiles.clear();
            tf.scratch_stamped.clear();
            tf.shooter_reveal_fast.clear();
            tf.shooter_fast_collision = false;
            if let Some(map_rev) = self.shooter_reveals.get(team_idx) {
                for (&uid, &expiry) in map_rev {
                    let slot = uid.index as usize;
                    if tf.shooter_reveal_fast.len() <= slot {
                        tf.shooter_reveal_fast.resize(slot + 1, (0, Tick(0)));
                    }
                    let existing = tf.shooter_reveal_fast[slot];
                    if existing.1.0 > 0 && existing.0 != uid.generation {
                        tf.shooter_fast_collision = true;
                    }
                    tf.shooter_reveal_fast[slot] = (uid.generation, expiry);
                }
            }
        }
        for tf in self.isolated_player_fog.values_mut() {
            tf.scratch_sight.resize(total_tiles, 0);
            tf.scratch_sight.fill(0);
            tf.scratch_flat_obs.clear();
            tf.scratch_dirty_flat_tiles.clear();
            tf.scratch_stamped.clear();
        }
    }

    /// Promotes `visible` bits into `retained_visible` once per team under `FogMode::Regular` (`P2SC-047`).
    pub(crate) fn finish_regular_retain(&mut self) {
        if self.mode != FogMode::Regular {
            return;
        }
        for tf in &mut self.teams {
            tf.retain_visible();
        }
    }

    /// Resets dynamic per-player isolated fog grids for scenarios with `share_fog_with_allies == false` (`SC-042`, `P2SC-015`, `P3SC-005`).
    pub(crate) fn begin_isolated_player_refresh(&mut self, reset_los: bool) {
        let tracks_crossings = self.tracks_tile_crossings();
        let is_regular = self.mode == FogMode::Regular;
        for tf in self.isolated_player_fog.values_mut() {
            if tracks_crossings {
                if reset_los && !is_regular {
                    tf.retained_visible.fill(0);
                }
                tf.visible.copy_from_slice(&tf.retained_visible);
                tf.radar.fill(0);
                tf.stealth_detect.fill(0);
            } else {
                tf.clear_dynamic();
                if reset_los && !is_regular {
                    tf.retained_visible.fill(0);
                }
            }
        }
    }

    /// Stamps one observer's full sight (with cliff LOS + `range_to_tiles`), radar, and stealth-detect
    /// circles into an isolated per-player fog grid (`SC-042`, `P2SC-015`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stamp_isolated_player_observer_full(
        &mut self,
        player: rw_types::PlayerId,
        pos: Vec2Fx,
        sight_range: Fixed,
        radar_range: Fixed,
        stealth_detect_range: Fixed,
        observer_elevation: u8,
        is_air: bool,
    ) {
        let total_tiles = self.width.saturating_mul(self.height);
        let word_count = total_tiles.div_ceil(64).max(1);
        let retain_sight = self.mode != FogMode::None;
        let has_cliffs = self.has_cliffs;
        let use_radial = !has_cliffs;
        let sight_tiles = range_to_tiles(sight_range, self.tile_size);
        let radar_tiles = range_to_tiles(radar_range, self.tile_size);
        let detect_tiles = range_to_tiles(stealth_detect_range, self.tile_size);
        let w = self.width;
        let h = self.height;
        let tile_size = self.tile_size;
        let center = self.world_to_tile(pos);
        let tf = self
            .isolated_player_fog
            .entry(player)
            .or_insert_with(|| TeamFog::new(word_count, total_tiles, retain_sight, false));
        if sight_tiles > 0 {
            if use_radial {
                stamp_radial_fog_flat(
                    &mut tf.visible,
                    &mut tf.explored,
                    w,
                    h,
                    pos,
                    tile_size,
                    sight_tiles,
                );
            } else if is_air || !has_cliffs {
                stamp_circle_two(&mut tf.visible, &mut tf.explored, w, h, center, sight_tiles);
            } else {
                stamp_circle_two_with_cliff_los(
                    &mut tf.visible,
                    &mut tf.explored,
                    &self.cliff_heights,
                    w,
                    h,
                    center,
                    sight_tiles,
                    observer_elevation,
                );
            }
        }
        if radar_tiles > 0 {
            stamp_circle_one(&mut tf.radar, w, h, center, radar_tiles);
        }
        if detect_tiles > 0 {
            stamp_circle_one(&mut tf.stealth_detect, w, h, center, detect_tiles);
        }
    }

    /// Finalizes isolated per-player fog retention once per player after all observers are stamped (`P2SC-015`, `P3SC-005`).
    pub(crate) fn finish_isolated_player_refresh(&mut self) {
        if self.mode == FogMode::Regular
            || (self.mode == FogMode::Los && self.tracks_tile_crossings())
        {
            for tf in self.isolated_player_fog.values_mut() {
                tf.retain_visible();
            }
        }
    }

    /// Re-stamps active temporary circular area revealers into isolated per-player fog grids,
    /// routing each reveal to its intended `viewer_player` (or all players on `team` when unset).
    pub(crate) fn stamp_temp_area_reveals_isolated(
        &mut self,
        current_tick: Tick,
        player_teams: &BTreeMap<rw_types::PlayerId, TeamId>,
    ) {
        self.current_tick = current_tick;
        let w = self.width;
        let h = self.height;
        let total_tiles = w.saturating_mul(h);
        let word_count = total_tiles.div_ceil(64).max(1);
        let retain_sight = self.mode != FogMode::None;
        let tile_size = self.tile_size;
        let is_regular = self.mode == FogMode::Regular;
        let use_radial = !self.has_cliffs;
        for (team_idx, list) in self.temp_area_reveals.iter().enumerate() {
            let Ok(tb) = u8::try_from(team_idx) else {
                continue;
            };
            let team = TeamId(tb);
            for rev in list {
                if rev.expiry_tick < current_tick {
                    continue;
                }
                let center = if tile_size.to_raw() == Fixed::ONE.to_raw() {
                    TilePos::new(rev.pos.x.to_int_floor(), rev.pos.y.to_int_floor())
                } else {
                    TilePos::from_world(rev.pos, tile_size)
                };
                if let Some(player) = rev.viewer_player {
                    let tf = self.isolated_player_fog.entry(player).or_insert_with(|| {
                        TeamFog::new(word_count, total_tiles, retain_sight, false)
                    });
                    Self::stamp_temp_area_into_grid(
                        tf,
                        w,
                        h,
                        tile_size,
                        is_regular,
                        use_radial,
                        rev.pos,
                        center,
                        rev.radius_tiles,
                    );
                } else {
                    for (&pid, &pt) in player_teams {
                        if pt != team {
                            continue;
                        }
                        let tf = self.isolated_player_fog.entry(pid).or_insert_with(|| {
                            TeamFog::new(word_count, total_tiles, retain_sight, false)
                        });
                        Self::stamp_temp_area_into_grid(
                            tf,
                            w,
                            h,
                            tile_size,
                            is_regular,
                            use_radial,
                            rev.pos,
                            center,
                            rev.radius_tiles,
                        );
                    }
                }
            }
        }
    }

    /// Re-stamps active temporary shooter-reveal mini-bubbles onto each targeted seat's isolated
    /// fog grid without baking them into `retained_visible` or leaking to allied seats (`P4SC-004`).
    pub(crate) fn restamp_active_shooter_reveals_isolated(
        &mut self,
        units: &UnitArena<UnitState>,
        player_teams: &BTreeMap<rw_types::PlayerId, TeamId>,
    ) {
        let w = self.width;
        let h = self.height;
        let total_tiles = w.saturating_mul(h);
        let word_count = total_tiles.div_ceil(64).max(1);
        let retain_sight = self.mode != FogMode::None;
        let tile_size = self.tile_size;
        let current_tick = self.current_tick;
        let mini_r = SHOOTER_REVEAL_MINI_RADIUS_TILES;
        let mut stale: Vec<(rw_types::PlayerId, UnitId)> = Vec::new();

        for (&victim_player, map) in &self.isolated_shooter_reveals {
            if map.is_empty() {
                continue;
            }
            let victim_team = player_teams.get(&victim_player).copied();
            let tf = self
                .isolated_player_fog
                .entry(victim_player)
                .or_insert_with(|| TeamFog::new(word_count, total_tiles, retain_sight, false));
            self.scratch_dirty_shooter_tiles.clear();
            for (&shooter_id, &expiry) in map {
                if expiry <= current_tick {
                    continue;
                }
                if let Some(shooter) = units.get(shooter_id)
                    && !shooter.is_embarked()
                    && !shooter.is_stealth
                    && victim_team.is_none_or(|vt| shooter.team != vt)
                {
                    let center = if tile_size.to_raw() == Fixed::ONE.to_raw() {
                        TilePos::new(shooter.pos.x.to_int_floor(), shooter.pos.y.to_int_floor())
                    } else {
                        TilePos::from_world(shooter.pos, tile_size)
                    };
                    if let (Ok(cx), Ok(cy)) = (usize::try_from(center.x), usize::try_from(center.y))
                        && cx < w
                        && cy < h
                    {
                        let tile_idx = cy * w + cx;
                        if let Some(mark) = tf.scratch_sight.get_mut(tile_idx) {
                            if *mark != 0 {
                                continue;
                            }
                            *mark = 1;
                            self.scratch_dirty_shooter_tiles.push(tile_idx);
                        }
                    }
                    stamp_circle_one(&mut tf.visible, w, h, center, mini_r);
                } else {
                    stale.push((victim_player, shooter_id));
                }
            }
            for &tile_idx in &self.scratch_dirty_shooter_tiles {
                if let Some(mark) = tf.scratch_sight.get_mut(tile_idx) {
                    *mark = 0;
                }
            }
        }

        if !stale.is_empty() {
            for (victim_player, shooter_id) in stale {
                if let Some(map) = self.isolated_shooter_reveals.get_mut(&victim_player) {
                    let _ = map.remove(&shooter_id);
                }
            }
            self.isolated_shooter_reveals
                .retain(|_, map| !map.is_empty());
        }
    }

    /// Queries unit visibility for an isolated player grid using the canonical unit-visibility
    /// evaluator shared with team-level queries.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub(crate) fn isolated_player_unit_visibility_inner(
        &self,
        player: rw_types::PlayerId,
        team: TeamId,
        target_id: Option<UnitId>,
        target_pos: Vec2Fx,
        is_stealth: bool,
        is_submerged: bool,
        ignore_reveal_all: bool,
    ) -> UnitVisibility {
        let explicit_reveal_all = self.is_explicit_reveal_all(team);
        if !ignore_reveal_all && explicit_reveal_all {
            return UnitVisibility::Visible;
        }
        if let Some(tf) = self.isolated_player_fog.get(&player) {
            return self.evaluate_unit_visibility_against_mask(
                ShooterRevealScope::Player(player),
                tf,
                !ignore_reveal_all && explicit_reveal_all,
                target_id,
                target_pos,
                is_stealth,
                is_submerged,
            );
        }
        let tile = self.world_to_tile(target_pos);
        if self.bit_index(tile).is_none() {
            return UnitVisibility::Hidden;
        }
        if is_stealth {
            UnitVisibility::Hidden
        } else if self.mode == FogMode::None
            || target_id.is_some_and(|uid| self.is_isolated_player_shooter_revealed(player, uid))
        {
            UnitVisibility::Visible
        } else {
            UnitVisibility::Hidden
        }
    }

    /// Queries an isolated per-player fog tile state when `share_fog_with_allies == false` (`SC-042`).
    #[must_use]
    pub(crate) fn isolated_player_tile_state(
        &self,
        player: rw_types::PlayerId,
        team: TeamId,
        tile: TilePos,
    ) -> FogState {
        if self.is_reveal_all(team) {
            return FogState::Visible;
        }
        let Some(tf) = self.isolated_player_fog.get(&player) else {
            return if self.terrain_revealed {
                FogState::Explored
            } else {
                FogState::Unexplored
            };
        };
        let (Ok(x), Ok(y)) = (usize::try_from(tile.x), usize::try_from(tile.y)) else {
            return FogState::Unexplored;
        };
        if x >= self.width || y >= self.height {
            return FogState::Unexplored;
        }
        let idx = y * self.width + x;
        let word = idx >> 6;
        let mask = 1_u64 << (idx & 63);
        let use_retained = self.mode == FogMode::Regular
            || (self.mode == FogMode::Los && self.tracks_tile_crossings());
        if tf.visible.get(word).is_some_and(|w| (w & mask) != 0)
            || (use_retained
                && tf
                    .retained_visible
                    .get(word)
                    .is_some_and(|w| (w & mask) != 0))
        {
            FogState::Visible
        } else if self.terrain_revealed || tf.explored.get(word).is_some_and(|w| (w & mask) != 0) {
            FogState::Explored
        } else {
            FogState::Unexplored
        }
    }

    /// Iterates over all remembered enemy structures ("fog memory") for `team` in deterministic
    /// [`TilePos`] order.
    pub fn remembered_structures(
        &self,
        team: TeamId,
    ) -> impl Iterator<Item = &RememberedStructure> {
        self.teams
            .get(usize::from(team.0))
            .into_iter()
            .flat_map(|tf| tf.remembered_structures.values())
    }

    /// Stamps an observer's sight ring directly from exact binary32 world pixel coordinates
    /// `(px_x, px_y)` using the stock `px * (1.0f32 / 20.0f32)` conversion (`V03`).
    pub fn stamp_observer_px(&mut self, team: TeamId, px_x: f32, px_y: f32, sight_tiles: i32) {
        let Some(tf) = self.teams.get_mut(usize::from(team.0)) else {
            return;
        };
        let inv_tile = 1.0_f32 / (self.tile_size.to_f32() * 20.0_f32);
        let fx = px_x * inv_tile;
        let fy = px_y * inv_tile;
        let _ = stamp_radial_fog_flat_f32(
            &mut tf.visible,
            &mut tf.explored,
            self.width,
            self.height,
            fx,
            fy,
            sight_tiles,
        );
        if self.mode == FogMode::Regular {
            tf.retain_visible();
        }
    }

    /// Stamps a unit's vision, optional radar, and optional stealth-detector circles for `team`
    /// without cliff LOS occlusion (air units or direct test stamping).
    pub fn stamp_observer(
        &mut self,
        team: TeamId,
        pos: Vec2Fx,
        sight_range: Fixed,
        radar_range: Fixed,
        stealth_detect_range: Fixed,
    ) {
        self.stamp_observer_with_los(
            team,
            pos,
            sight_range,
            radar_range,
            stealth_detect_range,
            u8::MAX,
            true,
        );
    }

    /// Stamps a unit's vision with deterministic integer cliff/plateau LOS occlusion for non-air
    /// observers (occluders with elevation strictly greater than `observer_elevation` block sight
    /// behind them).
    #[allow(clippy::too_many_arguments)]
    pub fn stamp_observer_with_los(
        &mut self,
        team: TeamId,
        pos: Vec2Fx,
        sight_range: Fixed,
        radar_range: Fixed,
        stealth_detect_range: Fixed,
        observer_elevation: u8,
        is_air: bool,
    ) {
        let team_idx = usize::from(team.0);
        if team_idx >= self.teams.len() {
            return;
        }

        let center = self.world_to_tile(pos);
        let sight_tiles = range_to_tiles(sight_range, self.tile_size);
        let radar_tiles = range_to_tiles(radar_range, self.tile_size);
        let detect_tiles = range_to_tiles(stealth_detect_range, self.tile_size);

        // Deduplicate sight circles centered on the exact same tile on cliff maps using separate
        // air and ground scratch buffers so ground units NEVER suppress an air unit's over-cliff
        // vision. On flat maps (`!has_cliffs`), exact fractional world coordinates determine the
        // radial falloff boundary, so every observer stamps directly.
        let mut stamp_sight = sight_tiles > 0;
        let cur_r = u16::try_from(sight_tiles).unwrap_or(u16::MAX);
        if stamp_sight
            && self.has_cliffs
            && sight_tiles <= i32::from(u16::MAX)
            && let (Ok(cx), Ok(cy)) = (usize::try_from(center.x), usize::try_from(center.y))
            && cx < self.width
            && cy < self.height
        {
            let tile_idx = cy * self.width + cx;
            if is_air {
                if let Some(prev_air_r) = self.scratch_max_air_sight.get_mut(tile_idx) {
                    if *prev_air_r >= cur_r {
                        stamp_sight = false;
                    } else {
                        *prev_air_r = cur_r;
                    }
                }
            } else {
                let prev_air_r = self
                    .scratch_max_air_sight
                    .get(tile_idx)
                    .copied()
                    .unwrap_or(0);
                if let Some(prev_ground_r) = self.scratch_max_ground_sight.get_mut(tile_idx) {
                    if prev_air_r >= cur_r || *prev_ground_r >= cur_r {
                        stamp_sight = false;
                    } else {
                        *prev_ground_r = cur_r;
                    }
                }
            }
        }

        let is_regular = self.mode == FogMode::Regular;
        let has_cliffs = self.has_cliffs;
        let tile_size = self.tile_size;
        let Some(tf) = self.teams.get_mut(team_idx) else {
            return;
        };
        let w = self.width;
        let h = self.height;

        if stamp_sight {
            if !has_cliffs {
                stamp_radial_fog_flat(
                    &mut tf.visible,
                    &mut tf.explored,
                    w,
                    h,
                    pos,
                    tile_size,
                    sight_tiles,
                );
                if is_regular {
                    stamp_radial_fog_flat(
                        &mut tf.retained_visible,
                        &mut tf.explored,
                        w,
                        h,
                        pos,
                        tile_size,
                        sight_tiles,
                    );
                }
            } else if is_air {
                stamp_circle_two(&mut tf.visible, &mut tf.explored, w, h, center, sight_tiles);
            } else {
                // P2SC-047: On cliff maps, defer `tf.retain_visible()` to a single
                // `finish_regular_retain()` sweep per team instead of O(W*H/64) per unit.
                stamp_circle_two_with_cliff_los(
                    &mut tf.visible,
                    &mut tf.explored,
                    &self.cliff_heights,
                    w,
                    h,
                    center,
                    sight_tiles,
                    observer_elevation,
                );
            }
        }
        if radar_tiles > 0 {
            stamp_circle_one(&mut tf.radar, w, h, center, radar_tiles);
        }
        if detect_tiles > 0 {
            stamp_circle_one(&mut tf.stealth_detect, w, h, center, detect_tiles);
        }
    }

    /// Returns the [`FogState`] of `tile` for `team` according to [`Self::mode`].
    #[must_use]
    pub fn tile_state(&self, team: TeamId, tile: TilePos) -> FogState {
        if self.mode == FogMode::None {
            return FogState::Visible;
        }
        let Some(bit) = self.bit_index(tile) else {
            return FogState::Unexplored;
        };
        let Some(tf) = self.teams.get(usize::from(team.0)) else {
            return FogState::Unexplored;
        };
        match self.mode {
            FogMode::None => FogState::Visible,
            FogMode::Regular => {
                if tf.reveal_all || get_bit(&tf.visible, bit) || get_bit(&tf.retained_visible, bit)
                {
                    FogState::Visible
                } else if self.terrain_revealed || get_bit(&tf.explored, bit) {
                    FogState::Explored
                } else {
                    FogState::Unexplored
                }
            }
            FogMode::Los => {
                if tf.reveal_all || get_bit(&tf.visible, bit) {
                    FogState::Visible
                } else if self.terrain_revealed || get_bit(&tf.explored, bit) {
                    FogState::Explored
                } else {
                    FogState::Unexplored
                }
            }
        }
    }

    /// Returns `true` if `tile` is currently visible to `team`.
    #[must_use]
    pub fn is_tile_visible(&self, team: TeamId, tile: TilePos) -> bool {
        self.tile_state(team, tile) == FogState::Visible
    }

    /// Returns `true` if `tile` is covered by `team`'s radar.
    #[must_use]
    pub fn is_tile_radar_covered(&self, team: TeamId, tile: TilePos) -> bool {
        let Some(bit) = self.bit_index(tile) else {
            return false;
        };
        let Some(tf) = self.teams.get(usize::from(team.0)) else {
            return false;
        };
        tf.reveal_all || get_bit(&tf.radar, bit)
    }

    /// Returns `true` if `tile` is covered by `team`'s stealth/submerged detector.
    #[must_use]
    pub fn is_tile_stealth_detected(&self, team: TeamId, tile: TilePos) -> bool {
        let Some(bit) = self.bit_index(tile) else {
            return false;
        };
        let Some(tf) = self.teams.get(usize::from(team.0)) else {
            return false;
        };
        tf.reveal_all || get_bit(&tf.stealth_detect, bit)
    }

    /// Evaluates whether `viewer` can see a target unit at `target_pos` with stealth/submerge flags.
    #[must_use]
    pub fn unit_visibility(
        &self,
        viewer: TeamId,
        target_team: TeamId,
        target_pos: Vec2Fx,
        is_stealth: bool,
        is_submerged: bool,
    ) -> UnitVisibility {
        self.unit_visibility_inner(
            viewer,
            None,
            target_team,
            target_pos,
            is_stealth,
            is_submerged,
            false,
        )
    }

    /// Evaluates whether `viewer` can see `target_id` at `target_pos`, including temporary
    /// shooter-on-fire reveals for non-stealth units.
    #[must_use]
    pub fn unit_visibility_with_id(
        &self,
        viewer: TeamId,
        target_id: UnitId,
        target_team: TeamId,
        target_pos: Vec2Fx,
        is_stealth: bool,
        is_submerged: bool,
    ) -> UnitVisibility {
        self.unit_visibility_inner(
            viewer,
            Some(target_id),
            target_team,
            target_pos,
            is_stealth,
            is_submerged,
            false,
        )
    }

    /// Evaluates whether `viewer` can see `target_id` using raw stamped masks while ignoring
    /// any pending `SandboxRevealFog` (`reveal_all`) override (`V06`/`P05`/`V14`).
    #[must_use]
    pub fn unit_visibility_ignoring_reveal_all(
        &self,
        viewer: TeamId,
        target_id: UnitId,
        target_team: TeamId,
        target_pos: Vec2Fx,
        is_stealth: bool,
        is_submerged: bool,
    ) -> UnitVisibility {
        self.unit_visibility_inner(
            viewer,
            Some(target_id),
            target_team,
            target_pos,
            is_stealth,
            is_submerged,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn unit_visibility_inner(
        &self,
        viewer: TeamId,
        target_id: Option<UnitId>,
        target_team: TeamId,
        target_pos: Vec2Fx,
        is_stealth: bool,
        is_submerged: bool,
        ignore_reveal_all: bool,
    ) -> UnitVisibility {
        if viewer == target_team {
            return UnitVisibility::Visible;
        }
        let Some(tf) = self.teams.get(usize::from(viewer.0)) else {
            return UnitVisibility::Hidden;
        };
        self.evaluate_unit_visibility_against_mask(
            ShooterRevealScope::Team(viewer),
            tf,
            !ignore_reveal_all && tf.reveal_all,
            target_id,
            target_pos,
            is_stealth,
            is_submerged,
        )
    }

    /// Canonical unit-visibility evaluator shared by team and isolated-player fog queries
    /// Cleanly separates explicit omniscient reveal (`apply_explicit_reveal_all`),
    /// shroud mode (`None`/`Los`/`Regular`), stealth detection, and submergence.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_unit_visibility_against_mask(
        &self,
        scope: ShooterRevealScope,
        tf: &TeamFog,
        apply_explicit_reveal_all: bool,
        target_id: Option<UnitId>,
        target_pos: Vec2Fx,
        is_stealth: bool,
        is_submerged: bool,
    ) -> UnitVisibility {
        if apply_explicit_reveal_all {
            return UnitVisibility::Visible;
        }
        let tile = self.world_to_tile(target_pos);
        let Some(bit) = self.bit_index(tile) else {
            return UnitVisibility::Hidden;
        };

        // `is_stealth` strictly requires active stealth detection
        // (even in `FogMode::None`/`Regular` and even while firing!).
        if is_stealth {
            if get_bit(&tf.stealth_detect, bit) {
                return UnitVisibility::Visible;
            }
            return UnitVisibility::Hidden;
        }

        // Non-stealth units (including submerged subs inside direct sight) are Visible if fog is
        // disabled, the tile is actively visible, the tile is explored in `FogMode::Regular`, or
        // the shooter is temporarily revealed from firing into the viewer's team/seat.
        if self.mode == FogMode::None
            || get_bit(&tf.visible, bit)
            || (self.mode == FogMode::Regular && get_bit(&tf.retained_visible, bit))
            || target_id.is_some_and(|uid| match scope {
                ShooterRevealScope::Team(viewer) => self.is_shooter_revealed(viewer, uid),
                ShooterRevealScope::Player(viewer) => {
                    self.is_isolated_player_shooter_revealed(viewer, uid)
                }
            })
        {
            UnitVisibility::Visible
        } else if !is_submerged && get_bit(&tf.radar, bit) {
            // Submerged submarines are visible inside normal direct sight, NOT pinged across land
            // by surface Watch Tower radar outside direct sight!
            UnitVisibility::RadarBlip
        } else {
            UnitVisibility::Hidden
        }
    }

    /// Exports a complete [`crate::TeamFogSnapshot`] (including `reveal_all`, `fog_mode`,
    /// `stealth_detect`, and `remembered_structures`) for `team`.
    #[must_use]
    pub fn team_fog_snapshot(&self, team: TeamId) -> Option<crate::TeamFogSnapshot> {
        let tf = self.teams.get(usize::from(team.0))?;
        let visible = if self.mode == FogMode::Regular {
            tf.retained_visible
                .iter()
                .zip(tf.visible.iter())
                .map(|(&rv, &v)| rv | v)
                .collect()
        } else {
            tf.visible.clone()
        };
        let explored = if self.terrain_revealed {
            let total_bits = self.width.saturating_mul(self.height);
            let full_words = total_bits / 64;
            let rem_bits = total_bits % 64;
            let mut all = vec![0_u64; tf.explored.len()];
            for word in all.iter_mut().take(full_words) {
                *word = u64::MAX;
            }
            if rem_bits > 0
                && let Some(last) = all.get_mut(full_words)
            {
                *last = (1_u64 << rem_bits) - 1;
            }
            all
        } else {
            tf.explored.clone()
        };
        Some(crate::TeamFogSnapshot {
            team,
            reveal_all: self.is_reveal_all(team),
            explicit_reveal_all: tf.reveal_all,
            fog_mode: self.mode,
            explored,
            visible,
            radar: tf.radar.clone(),
            stealth_detect: tf.stealth_detect.clone(),
            remembered_structures: tf.remembered_structures.values().cloned().collect(),
        })
    }

    /// Deterministic BLAKE3 digest of all team fog bitsets, mode, remembered structures, and active reveals.
    #[must_use]
    pub fn blake3_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"rw-fog-v2");
        let mode_tag = match self.mode {
            FogMode::None => 0_u8,
            FogMode::Regular => 1_u8,
            FogMode::Los => 2_u8,
        };
        hasher.update(&[mode_tag, u8::from(self.terrain_revealed)]);
        for (team_idx, tf) in self.teams.iter().enumerate() {
            hasher.update(&[u8::from(tf.reveal_all)]);
            for &w in &tf.explored {
                hasher.update(&w.to_le_bytes());
            }
            for &w in &tf.visible {
                hasher.update(&w.to_le_bytes());
            }
            for &w in &tf.retained_visible {
                hasher.update(&w.to_le_bytes());
            }
            for &w in &tf.radar {
                hasher.update(&w.to_le_bytes());
            }
            for &w in &tf.stealth_detect {
                hasher.update(&w.to_le_bytes());
            }
            let remembered_count = u64::try_from(tf.remembered_structures.len()).unwrap_or(0);
            hasher.update(&remembered_count.to_le_bytes());
            for rem in tf.remembered_structures.values() {
                hasher.update(&rem.unit_type.0.to_le_bytes());
                hasher.update(&[rem.team.0, rem.footprint_tiles, u8::from(rem.is_complete)]);
                hasher.update(&rem.tile.x.to_le_bytes());
                hasher.update(&rem.tile.y.to_le_bytes());
                hasher.update(&rem.world_pos.x.to_raw().to_le_bytes());
                hasher.update(&rem.world_pos.y.to_raw().to_le_bytes());
            }
            if let Some(reveals) = self.shooter_reveals.get(team_idx) {
                let reveal_count = u64::try_from(reveals.len()).unwrap_or(0);
                hasher.update(&reveal_count.to_le_bytes());
                for (&uid, &expiry) in reveals {
                    hasher.update(&uid.index.to_le_bytes());
                    hasher.update(&uid.generation.to_le_bytes());
                    hasher.update(&expiry.0.to_le_bytes());
                }
            }
            if let Some(area_reveals) = self.temp_area_reveals.get(team_idx) {
                let area_count = u64::try_from(area_reveals.len()).unwrap_or(0);
                hasher.update(&area_count.to_le_bytes());
                for rev in area_reveals {
                    hasher.update(&rev.pos.x.to_raw().to_le_bytes());
                    hasher.update(&rev.pos.y.to_raw().to_le_bytes());
                    hasher.update(&rev.radius_tiles.to_le_bytes());
                    hasher.update(&rev.expiry_tick.0.to_le_bytes());
                    if let Some(vp) = rev.viewer_player {
                        hasher.update(&[1, vp.0]);
                    }
                }
            }
        }
        if self.tracks_tile_crossings() && self.last_sight_stamps.iter().any(Option::is_some) {
            hasher.update(b"sight-stamps-v1");
            for (slot_idx, stamp) in self.last_sight_stamps.iter().enumerate() {
                if let Some((generation, team, tile, sight_tiles)) = stamp {
                    let idx_u32 = u32::try_from(slot_idx).unwrap_or(u32::MAX);
                    hasher.update(&idx_u32.to_le_bytes());
                    hasher.update(&generation.to_le_bytes());
                    hasher.update(&[team.0]);
                    hasher.update(&tile.x.to_le_bytes());
                    hasher.update(&tile.y.to_le_bytes());
                    hasher.update(&sight_tiles.to_le_bytes());
                }
            }
        }
        if !self.isolated_player_fog.is_empty() {
            self.hash_isolated_player_fog(&mut hasher);
        }
        if !self.isolated_shooter_reveals.is_empty() {
            hasher.update(b"isolated-shooter-reveals-v1");
            for (&pid, reveals) in &self.isolated_shooter_reveals {
                hasher.update(&[pid.0]);
                let reveal_count = u64::try_from(reveals.len()).unwrap_or(0);
                hasher.update(&reveal_count.to_le_bytes());
                for (&uid, &expiry) in reveals {
                    hasher.update(&uid.index.to_le_bytes());
                    hasher.update(&uid.generation.to_le_bytes());
                    hasher.update(&expiry.0.to_le_bytes());
                }
            }
        }
        *hasher.finalize().as_bytes()
    }

    fn hash_isolated_player_fog(&self, hasher: &mut blake3::Hasher) {
        hasher.update(b"isolated-player-fog-v1");
        for (&pid, tf) in &self.isolated_player_fog {
            hasher.update(&[pid.0]);
            for &w in &tf.explored {
                hasher.update(&w.to_le_bytes());
            }
            for &w in &tf.visible {
                hasher.update(&w.to_le_bytes());
            }
            for &w in &tf.retained_visible {
                hasher.update(&w.to_le_bytes());
            }
            for &w in &tf.radar {
                hasher.update(&w.to_le_bytes());
            }
            for &w in &tf.stealth_detect {
                hasher.update(&w.to_le_bytes());
            }
        }
    }

    #[inline]
    const fn world_to_tile(&self, pos: Vec2Fx) -> TilePos {
        if self.tile_size.to_raw() == Fixed::ONE.to_raw() {
            TilePos::new(pos.x.to_int_floor(), pos.y.to_int_floor())
        } else {
            TilePos::from_world(pos, self.tile_size)
        }
    }

    fn bit_index(&self, tile: TilePos) -> Option<usize> {
        if tile.x < 0 || tile.y < 0 {
            return None;
        }
        #[expect(clippy::cast_sign_loss, reason = "checked >= 0")]
        let x = tile.x as usize;
        #[expect(clippy::cast_sign_loss, reason = "checked >= 0")]
        let y = tile.y as usize;
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(y * self.width + x)
    }
}

#[inline]
fn range_to_tiles(range: Fixed, tile_size: Fixed) -> i32 {
    if range.to_raw() <= 0 || tile_size.to_raw() <= 0 {
        return 0;
    }
    if tile_size.to_raw() == Fixed::ONE.to_raw() {
        return range.to_int_round().clamp(0, i32::from(u16::MAX));
    }
    range
        .saturating_div(tile_size)
        .to_int_round()
        .clamp(0, i32::from(u16::MAX))
}

#[inline]
fn get_bit(words: &[u64], bit: usize) -> bool {
    let word = bit >> 6;
    let offset = bit & 63;
    words.get(word).is_some_and(|w| ((w >> offset) & 1) != 0)
}

/// Computes horizontal half-span `dx` for row offset `dy` in a smooth vision circle
/// satisfying `(dx * 100)^2 + (dy * 100)^2 <= (radius * 100 + 35)^2`, eliminating 1-tile cardinal spikes.
#[inline]
fn smooth_circle_dx(radius: i32, dy: i32) -> Option<i32> {
    let r_scaled = i64::from(radius).saturating_mul(100).saturating_add(35);
    let row_scaled = i64::from(dy).saturating_mul(100);
    let rem = r_scaled
        .saturating_mul(r_scaled)
        .saturating_sub(row_scaled.saturating_mul(row_scaled));
    if rem < 0 {
        return None;
    }
    #[expect(clippy::cast_sign_loss, reason = "rem >= 0 checked above")]
    let span_scaled = (rem as u64).isqrt();
    Some(i32::try_from(span_scaled / 100).unwrap_or(0))
}

/// Returns `true` when every bit in inclusive `[start_bit, end_bit]` is already `1` in `words`.
#[inline]
fn bit_span_all_set(words: &[u64], start_bit: usize, end_bit: usize) -> bool {
    if start_bit > end_bit {
        return true;
    }
    let start_word = start_bit >> 6;
    let end_word = end_bit >> 6;
    let start_off = start_bit & 63;
    let end_off = end_bit & 63;

    if start_word == end_word {
        let mask = (!0_u64 << start_off) & (!0_u64 >> (63 - end_off));
        return words.get(start_word).is_some_and(|&v| (v & mask) == mask);
    }

    let first_mask = !0_u64 << start_off;
    if words
        .get(start_word)
        .is_none_or(|&v| (v & first_mask) != first_mask)
    {
        return false;
    }
    for w in (start_word + 1)..end_word {
        if words.get(w).copied().unwrap_or(0) != u64::MAX {
            return false;
        }
    }
    let last_mask = !0_u64 >> (63 - end_off);
    words
        .get(end_word)
        .is_some_and(|&v| (v & last_mask) == last_mask)
}

/// Returns `true` when every bit in inclusive `[start_bit, end_bit]` is already `1`
/// in both `a` and `b`.
#[inline]
fn both_bit_spans_all_set(a: &[u64], b: &[u64], start_bit: usize, end_bit: usize) -> bool {
    bit_span_all_set(a, start_bit, end_bit) && bit_span_all_set(b, start_bit, end_bit)
}

/// Maximum sight radius supported by the compile-time radial envelope LUTs.
const RADIAL_LUT_MAX_R: usize = 40;

/// Compile-time tight radial superset half-spans `dx` (`-1` = row outside disc) for `explored`
/// (`d^2 <= R^2`) and `visible` (`d^2 <= (R^2 + (R - 3)^2) / 2 + 1`).
const RADIAL_EXPLORED_DX: [[i8; RADIAL_LUT_MAX_R + 1]; RADIAL_LUT_MAX_R + 1] =
    build_radial_envelope_lut(false);
const RADIAL_VISIBLE_DX: [[i8; RADIAL_LUT_MAX_R + 1]; RADIAL_LUT_MAX_R + 1] =
    build_radial_envelope_lut(true);

#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    reason = "r, ady, and dx are bounded by RADIAL_LUT_MAX_R (40) and fit in i8"
)]
const fn build_radial_envelope_lut(
    visible_only: bool,
) -> [[i8; RADIAL_LUT_MAX_R + 1]; RADIAL_LUT_MAX_R + 1] {
    let mut table = [[-1_i8; RADIAL_LUT_MAX_R + 1]; RADIAL_LUT_MAX_R + 1];
    let mut r = 2_usize;
    while r <= RADIAL_LUT_MAX_R {
        let r_i = r as i64;
        let ir = r_i - 3;
        let limit_sq = if visible_only {
            i64::midpoint(r_i * r_i, ir * ir) + 1
        } else {
            r_i * r_i
        };
        let mut ady = 0_usize;
        while ady <= r {
            let dy_sq = (ady as i64) * (ady as i64);
            if dy_sq <= limit_sq {
                let mut dx = r_i - 1;
                while dx > 0 && dx * dx + dy_sq > limit_sq {
                    dx -= 1;
                }
                table[r][ady] = dx as i8;
            }
            ady += 1;
        }
        r += 1;
    }
    table
}

/// Sets inclusive bit range `[start_bit, end_bit]` inside `words` using word-level OR masks.
#[inline]
fn set_bit_span(words: &mut [u64], start_bit: usize, end_bit: usize) {
    if start_bit > end_bit {
        return;
    }
    let start_word = start_bit >> 6;
    let end_word = end_bit >> 6;
    let start_off = start_bit & 63;
    let end_off = end_bit & 63;

    if start_word == end_word {
        let mask = (!0_u64 << start_off) & (!0_u64 >> (63 - end_off));
        if let Some(w) = words.get_mut(start_word) {
            *w |= mask;
        }
        return;
    }

    if let Some(w) = words.get_mut(start_word) {
        *w |= !0_u64 << start_off;
    }
    for word_idx in (start_word + 1)..end_word {
        if let Some(w) = words.get_mut(word_idx) {
            *w = !0_u64;
        }
    }
    if let Some(w) = words.get_mut(end_word) {
        *w |= !0_u64 >> (63 - end_off);
    }
}

/// Precomputed horizontal half-spans `dx` for `smooth_circle_dx(r, abs_dy)` for `r in 0..=32`.
const CIRCLE_DX_LUT_MAX_R: usize = 32;
const CIRCLE_DX_LUT: [[i8; CIRCLE_DX_LUT_MAX_R + 1]; CIRCLE_DX_LUT_MAX_R + 1] =
    build_circle_dx_lut();

#[expect(
    clippy::cast_possible_wrap,
    reason = "r and abs_dy are bounded by CIRCLE_DX_LUT_MAX_R (32)"
)]
const fn build_circle_dx_lut() -> [[i8; CIRCLE_DX_LUT_MAX_R + 1]; CIRCLE_DX_LUT_MAX_R + 1] {
    let mut table = [[0_i8; CIRCLE_DX_LUT_MAX_R + 1]; CIRCLE_DX_LUT_MAX_R + 1];
    let mut r = 1_usize;
    while r <= CIRCLE_DX_LUT_MAX_R {
        let r_scaled = (r as i64) * 100 + 35;
        let limit = r_scaled * r_scaled;
        let mut dx = r as i64;
        let mut abs_dy = 0_usize;
        while abs_dy <= r {
            let row_scaled = (abs_dy as i64) * 100;
            let rem = limit - row_scaled * row_scaled;
            if rem < 0 {
                break;
            }
            while dx > 0 {
                let dx_scaled = dx * 100;
                if dx_scaled * dx_scaled <= rem {
                    break;
                }
                dx -= 1;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "dx <= r <= 32 always fits in i8"
            )]
            {
                table[r][abs_dy] = dx as i8;
            }
            abs_dy += 1;
        }
        r += 1;
    }
    table
}

fn stamp_circle_run_one(
    target: &mut [u64],
    width: usize,
    height: usize,
    cy: i32,
    run_x0: i32,
    run_x1: i32,
    radius: i32,
) {
    if radius <= 0 || width == 0 || height == 0 {
        return;
    }
    let max_x = i32::try_from(width.saturating_sub(1)).unwrap_or(i32::MAX);
    let max_y = i32::try_from(height.saturating_sub(1)).unwrap_or(i32::MAX);

    if let Ok(r_u) = usize::try_from(radius)
        && r_u <= CIRCLE_DX_LUT_MAX_R
    {
        let lut_row = &CIRCLE_DX_LUT[r_u];
        for (abs_dy_u, &dx_i8) in lut_row.iter().enumerate().take(r_u + 1) {
            let dx = i32::from(dx_i8);
            let abs_dy = i32::try_from(abs_dy_u).unwrap_or(0);
            let x0 = run_x0.saturating_sub(dx).max(0);
            let x1 = run_x1.saturating_add(dx).min(max_x);
            if x0 > x1 {
                continue;
            }
            #[expect(clippy::cast_sign_loss, reason = "x0 and x1 are clamped >= 0")]
            let (x0_u, x1_u) = (x0 as usize, x1 as usize);

            let y_top = cy.saturating_sub(abs_dy);
            if (0..=max_y).contains(&y_top) {
                #[expect(clippy::cast_sign_loss, reason = "y_top is checked >= 0")]
                let row_base = (y_top as usize) * width;
                set_bit_span(target, row_base + x0_u, row_base + x1_u);
            }
            if abs_dy > 0 {
                let y_bot = cy.saturating_add(abs_dy);
                if (0..=max_y).contains(&y_bot) {
                    #[expect(clippy::cast_sign_loss, reason = "y_bot is checked >= 0")]
                    let row_base = (y_bot as usize) * width;
                    set_bit_span(target, row_base + x0_u, row_base + x1_u);
                }
            }
        }
        return;
    }

    let r_scaled = i64::from(radius).saturating_mul(100).saturating_add(35);
    let limit = r_scaled.saturating_mul(r_scaled);
    let mut dx = radius;
    for abs_dy in 0..=radius {
        let row_scaled = i64::from(abs_dy).saturating_mul(100);
        let rem = limit.saturating_sub(row_scaled.saturating_mul(row_scaled));
        if rem < 0 {
            break;
        }
        while dx > 0 {
            let dx_scaled = i64::from(dx).saturating_mul(100);
            if dx_scaled.saturating_mul(dx_scaled) <= rem {
                break;
            }
            dx -= 1;
        }
        let x0 = run_x0.saturating_sub(dx).max(0);
        let x1 = run_x1.saturating_add(dx).min(max_x);
        if x0 > x1 {
            continue;
        }
        #[expect(clippy::cast_sign_loss, reason = "x0 and x1 are clamped >= 0")]
        let (x0_u, x1_u) = (x0 as usize, x1 as usize);

        let y_top = cy.saturating_sub(abs_dy);
        if (0..=max_y).contains(&y_top) {
            #[expect(clippy::cast_sign_loss, reason = "y_top is checked >= 0")]
            let row_base = (y_top as usize) * width;
            set_bit_span(target, row_base + x0_u, row_base + x1_u);
        }
        if abs_dy > 0 {
            let y_bot = cy.saturating_add(abs_dy);
            if (0..=max_y).contains(&y_bot) {
                #[expect(clippy::cast_sign_loss, reason = "y_bot is checked >= 0")]
                let row_base = (y_bot as usize) * width;
                set_bit_span(target, row_base + x0_u, row_base + x1_u);
            }
        }
    }
}

/// Exact binary32 radial fog falloff byte matching the stock sight-ring formula:
/// `I = (R - 3)^2`, `O = R^2`, `k = (1.0 / (O - I)) * 10.0`,
/// `d^2 = (fx - col)^2 + (fy - row)^2`:
/// - `d^2 <= I` => `0` (visible)
/// - `d^2 <= O` => `((d^2 - I) * k) as i32 as u8` (`< 5` visible, `< 10` explored, `>= 10` unexplored)
/// - `d^2 > O`  => `10` (unexplored)
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "exact binary32 sight-ring falloff conversion matching stock arithmetic"
)]
fn radial_fog_byte_f32(
    fx: f32,
    fy: f32,
    col: i32,
    row: i32,
    inner_f: f32,
    outer_f: f32,
    k_f: f32,
) -> u8 {
    let dx = fx - (col as f32);
    let dy = fy - (row as f32);
    let d2 = dx * dx + dy * dy;
    if d2 <= inner_f {
        0
    } else if d2 <= outer_f {
        let raw = (d2 - inner_f) * k_f;
        (raw as i32).clamp(0, 10) as u8
    } else {
        10
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "row and col are clamped to map bounds"
)]
fn tighten_radial_span_f32(
    fx: f32,
    fy: f32,
    row: i32,
    inner_f: f32,
    outer_f: f32,
    k_f: f32,
    max_byte: u8,
    lo: &mut i64,
    hi: &mut i64,
) -> bool {
    while *lo <= *hi {
        if radial_fog_byte_f32(fx, fy, *lo as i32, row, inner_f, outer_f, k_f) < max_byte {
            break;
        }
        *lo += 1;
    }
    while *hi >= *lo {
        if radial_fog_byte_f32(fx, fy, *hi as i32, row, inner_f, outer_f, k_f) < max_byte {
            break;
        }
        *hi -= 1;
    }
    *lo <= *hi
}

/// Stamps flat-terrain radial visibility falloff into `visible` (core where falloff `< 5`) and
/// `explored` (core plus outer fringe where falloff `< 10`) using exact binary32 edge evaluation.
fn stamp_radial_fog_flat(
    visible: &mut [u64],
    explored: &mut [u64],
    width: usize,
    height: usize,
    pos: Vec2Fx,
    tile_size: Fixed,
    radius: i32,
) {
    let (obs_col_raw, obs_row_raw) = if tile_size.to_raw() == Fixed::ONE.to_raw() {
        (i64::from(pos.x.to_raw()), i64::from(pos.y.to_raw()))
    } else {
        (
            i64::from(pos.x.saturating_div(tile_size).to_raw()),
            i64::from(pos.y.saturating_div(tile_size).to_raw()),
        )
    };
    let _ = stamp_radial_fog_flat_raw(
        visible,
        explored,
        width,
        height,
        obs_col_raw,
        obs_row_raw,
        radius,
    );
}

#[inline]
fn row128_span_all_set(words: &[u64], row_w: usize, lo: usize, hi: usize) -> bool {
    if hi < 64 {
        let mask = (!0_u64 << lo) & (!0_u64 >> (63 - hi));
        (words[row_w] & mask) == mask
    } else if lo >= 64 {
        let mask = (!0_u64 << (lo - 64)) & (!0_u64 >> (127 - hi));
        (words[row_w + 1] & mask) == mask
    } else {
        let m0 = !0_u64 << lo;
        let m1 = !0_u64 >> (127 - hi);
        (words[row_w] & m0) == m0 && (words[row_w + 1] & m1) == m1
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "exact binary32 radial fog evaluation for tile coordinates and integer squared radii"
)]
fn stamp_radial_fog_flat_raw(
    visible: &mut [u64],
    explored: &mut [u64],
    width: usize,
    height: usize,
    obs_col_raw: i64,
    obs_row_raw: i64,
    radius: i32,
) -> bool {
    // Preserve binary32 pixel-to-tile coordinate precision (`px * (1.0f32 / 20.0f32)`).
    let raw_col_f = (obs_col_raw as f32) / 65_536.0_f32;
    let raw_row_f = (obs_row_raw as f32) / 65_536.0_f32;
    let fx = (raw_col_f * 20.0_f32) * (1.0_f32 / 20.0_f32);
    let fy = (raw_row_f * 20.0_f32) * (1.0_f32 / 20.0_f32);
    stamp_radial_fog_flat_f32(visible, explored, width, height, fx, fy, radius)
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    reason = "exact binary32 radial fog evaluation with separate explored/visible envelope early-out"
)]
fn stamp_radial_fog_flat_f32(
    visible: &mut [u64],
    explored: &mut [u64],
    width: usize,
    height: usize,
    fx: f32,
    fy: f32,
    radius: i32,
) -> bool {
    if radius <= 0 || width == 0 || height == 0 {
        return false;
    }
    let cx = fx as i32;
    let cy = fy as i32;
    let last_col = i32::try_from(width.saturating_sub(1)).unwrap_or(i32::MAX);
    let last_row = i32::try_from(height.saturating_sub(1)).unwrap_or(i32::MAX);

    if radius == 1 {
        if (0..=last_col).contains(&cx) && (0..=last_row).contains(&cy) {
            #[expect(clippy::cast_sign_loss, reason = "cx and cy checked >= 0")]
            let bit = (cy as usize) * width + (cx as usize);
            set_bit_span(visible, bit, bit);
            set_bit_span(explored, bit, bit);
        }
        return false;
    }

    let bound = radius - 1;
    let min_x = i64::from(cx.saturating_sub(bound).max(0));
    let max_x = i64::from(cx.saturating_add(bound).min(last_col));
    let min_y = cy.saturating_sub(bound).max(0);
    let max_y = cy.saturating_add(bound).min(last_row);
    if min_x > max_x || min_y > max_y {
        return false;
    }

    // Exact early-out: if every tile inside the observer's mathematical `explored` and `visible`
    // radial supersets is already `1`, stamping this observer is a strict no-op.
    let lut_r_opt = if bound >= 2 && fx >= 0.0_f32 && fy >= 0.0_f32 {
        usize::try_from(radius)
            .ok()
            .filter(|&r_u| r_u <= RADIAL_LUT_MAX_R)
    } else {
        None
    };
    let fast_128 = width == 128
        && visible.len() >= height.saturating_mul(2)
        && explored.len() >= height.saturating_mul(2);
    let min_x_i32 = i32::try_from(min_x).unwrap_or(0);
    let max_x_i32 = i32::try_from(max_x).unwrap_or(last_col);

    #[expect(
        clippy::cast_sign_loss,
        reason = "ty, min_x_i32, max_x_i32, and ady_eff are checked non-negative"
    )]
    let row_superset_covered = |vis: &[u64], exp: &[u64], r_u: usize, ty: i32| -> bool {
        let exp_lut = &RADIAL_EXPLORED_DX[r_u];
        let vis_lut = &RADIAL_VISIBLE_DX[r_u];
        let ady_eff = if ty <= cy {
            (cy - ty) as usize
        } else {
            (ty - cy - 1) as usize
        };
        if fast_128 {
            let row_w = (ty as usize) << 1;
            let vis_dx = i32::from(vis_lut[ady_eff]);
            if vis_dx >= 0 {
                let vx_lo = cx.saturating_sub(vis_dx).max(min_x_i32) as usize;
                let vx_hi = cx.saturating_add(vis_dx + 1).min(max_x_i32) as usize;
                if vx_lo <= vx_hi && !row128_span_all_set(vis, row_w, vx_lo, vx_hi) {
                    return false;
                }
            }
            let exp_dx = i32::from(exp_lut[ady_eff]);
            if exp_dx >= 0 {
                let ex_lo = cx.saturating_sub(exp_dx).max(min_x_i32) as usize;
                let ex_hi = cx.saturating_add(exp_dx + 1).min(max_x_i32) as usize;
                if ex_lo <= ex_hi && !row128_span_all_set(exp, row_w, ex_lo, ex_hi) {
                    return false;
                }
            }
            return true;
        }
        let row_base = (ty as usize) * width;
        let exp_dx = i32::from(exp_lut[ady_eff]);
        if exp_dx >= 0 {
            let ex_lo = cx.saturating_sub(exp_dx).max(min_x_i32) as usize;
            let ex_hi = cx.saturating_add(exp_dx + 1).min(max_x_i32) as usize;
            if ex_lo <= ex_hi && !bit_span_all_set(exp, row_base + ex_lo, row_base + ex_hi) {
                return false;
            }
        }
        let vis_dx = i32::from(vis_lut[ady_eff]);
        if vis_dx >= 0 {
            let vx_lo = cx.saturating_sub(vis_dx).max(min_x_i32) as usize;
            let vx_hi = cx.saturating_add(vis_dx + 1).min(max_x_i32) as usize;
            if vx_lo <= vx_hi && !bit_span_all_set(vis, row_base + vx_lo, row_base + vx_hi) {
                return false;
            }
        }
        true
    };

    #[expect(
        clippy::cast_sign_loss,
        reason = "min_x, max_x, min_y, and max_y are checked non-negative"
    )]
    if bound >= 2 {
        if let Some(r_u) = lut_r_opt {
            let center_row = cy.clamp(min_y, max_y);
            if row_superset_covered(visible, explored, r_u, min_y)
                && row_superset_covered(visible, explored, r_u, max_y)
                && row_superset_covered(visible, explored, r_u, center_row)
            {
                let mut all_covered = true;
                for ty in (min_y + 1)..max_y {
                    if ty != center_row && !row_superset_covered(visible, explored, r_u, ty) {
                        all_covered = false;
                        break;
                    }
                }
                if all_covered {
                    return true;
                }
            }
        } else {
            let min_x_u = min_x as usize;
            let max_x_u = max_x as usize;
            let top_base = (min_y as usize) * width;
            let bot_base = (max_y as usize) * width;
            if both_bit_spans_all_set(visible, explored, top_base + min_x_u, top_base + max_x_u)
                && both_bit_spans_all_set(visible, explored, bot_base + min_x_u, bot_base + max_x_u)
            {
                let mut all_covered = true;
                for ty in (min_y + 1)..max_y {
                    let row_base = (ty as usize) * width;
                    if !both_bit_spans_all_set(
                        visible,
                        explored,
                        row_base + min_x_u,
                        row_base + max_x_u,
                    ) {
                        all_covered = false;
                        break;
                    }
                }
                if all_covered {
                    return true;
                }
            }
        }
    }

    let r_i64 = i64::from(radius);
    let inner_r = r_i64 - 3;
    let inner_f = (inner_r * inner_r) as f32;
    let outer_f = (r_i64 * r_i64) as f32;
    let k_f = (1.0_f32 / (outer_f - inner_f)) * 10.0_f32;
    let vis_f = f32::midpoint(inner_f, outer_f) + 1.0_f32;

    let mut scan_half = |start_y: i32, end_y: i32, step_y: i32| {
        let mut ty = start_y;
        loop {
            let dy = fy - (ty as f32);
            let dy2 = dy * dy;
            if dy2 > outer_f {
                break;
            }
            if let Some(r_u) = lut_r_opt
                && row_superset_covered(visible, explored, r_u, ty)
            {
                if ty == end_y {
                    break;
                }
                ty += step_y;
                continue;
            }
            let half_e = (outer_f - dy2).sqrt();
            let mut ex0 = ((fx - half_e) as i64 - 2).max(min_x);
            let mut ex1 = ((fx + half_e) as i64 + 2).min(max_x);
            if !tighten_radial_span_f32(fx, fy, ty, inner_f, outer_f, k_f, 10, &mut ex0, &mut ex1) {
                break;
            }
            #[expect(clippy::cast_sign_loss, reason = "ty is clamped >= 0")]
            let row_base = (ty as usize) * width;
            if let (Ok(ex0_u), Ok(ex1_u)) = (usize::try_from(ex0), usize::try_from(ex1)) {
                set_bit_span(explored, row_base + ex0_u, row_base + ex1_u);
            }
            if dy2 <= vis_f {
                let half_v = (vis_f - dy2).sqrt();
                let mut vx0 = ((fx - half_v) as i64 - 2).max(ex0);
                let mut vx1 = ((fx + half_v) as i64 + 2).min(ex1);
                if tighten_radial_span_f32(fx, fy, ty, inner_f, outer_f, k_f, 5, &mut vx0, &mut vx1)
                    && let (Ok(vx0_u), Ok(vx1_u)) = (usize::try_from(vx0), usize::try_from(vx1))
                {
                    set_bit_span(visible, row_base + vx0_u, row_base + vx1_u);
                }
            }
            if ty == end_y {
                break;
            }
            ty += step_y;
        }
    };

    if cy >= min_y {
        scan_half(cy.min(max_y), min_y, -1);
    }
    if cy.saturating_add(1) <= max_y {
        scan_half(cy.saturating_add(1).max(min_y), max_y, 1);
    }
    false
}

fn stamp_circle_one(target: &mut [u64], width: usize, height: usize, center: TilePos, radius: i32) {
    stamp_circle_run_one(target, width, height, center.y, center.x, center.x, radius);
}

fn stamp_circle_two(
    primary: &mut [u64],
    secondary: &mut [u64],
    width: usize,
    height: usize,
    center: TilePos,
    radius: i32,
) {
    if radius <= 0 || width == 0 || height == 0 {
        return;
    }
    let max_x = i32::try_from(width.saturating_sub(1)).unwrap_or(i32::MAX);
    let max_y = i32::try_from(height.saturating_sub(1)).unwrap_or(i32::MAX);
    let r_scaled = i64::from(radius).saturating_mul(100).saturating_add(35);
    let limit = r_scaled.saturating_mul(r_scaled);
    let mut dx = radius;

    for abs_dy in 0..=radius {
        let row_scaled = i64::from(abs_dy).saturating_mul(100);
        let rem = limit.saturating_sub(row_scaled.saturating_mul(row_scaled));
        if rem < 0 {
            break;
        }
        while dx > 0 {
            let dx_scaled = i64::from(dx).saturating_mul(100);
            if dx_scaled.saturating_mul(dx_scaled) <= rem {
                break;
            }
            dx -= 1;
        }
        let x0 = center.x.saturating_sub(dx).max(0);
        let x1 = center.x.saturating_add(dx).min(max_x);
        if x0 > x1 {
            continue;
        }
        #[expect(clippy::cast_sign_loss, reason = "x0 and x1 are clamped >= 0")]
        let (x0_u, x1_u) = (x0 as usize, x1 as usize);

        let y_top = center.y.saturating_sub(abs_dy);
        if (0..=max_y).contains(&y_top) {
            #[expect(clippy::cast_sign_loss, reason = "y_top is checked >= 0")]
            let row_base = (y_top as usize) * width;
            set_bit_span(primary, row_base + x0_u, row_base + x1_u);
            set_bit_span(secondary, row_base + x0_u, row_base + x1_u);
        }
        if abs_dy > 0 {
            let y_bot = center.y.saturating_add(abs_dy);
            if (0..=max_y).contains(&y_bot) {
                #[expect(clippy::cast_sign_loss, reason = "y_bot is checked >= 0")]
                let row_base = (y_bot as usize) * width;
                set_bit_span(primary, row_base + x0_u, row_base + x1_u);
                set_bit_span(secondary, row_base + x0_u, row_base + x1_u);
            }
        }
    }
}

/// Deterministic integer Bresenham line-of-sight vision stamping with cliff & plateau occlusion.
///
/// Any intermediate `MegastructureCliff` or elevated plateau tile whose elevation strictly exceeds
/// `observer_elev` blocks vision to tiles behind it (the cliff/plateau rim itself remains visible).
/// Diagonal steps require at least one orthogonal neighbor `(cx + sx, cy)` or `(cx, cy + sy)` to be
/// unblocked so vision cannot tunnel through 1-tile diagonal cliff corners.
#[allow(clippy::too_many_arguments)]
fn stamp_circle_two_with_cliff_los(
    primary: &mut [u64],
    secondary: &mut [u64],
    cliff_heights: &[u8],
    width: usize,
    height: usize,
    center: TilePos,
    radius: i32,
    observer_elev: u8,
) {
    if radius <= 0 || width == 0 || height == 0 {
        return;
    }
    let max_x = i32::try_from(width.saturating_sub(1)).unwrap_or(i32::MAX);
    let max_y = i32::try_from(height.saturating_sub(1)).unwrap_or(i32::MAX);
    let min_y = center.y.saturating_sub(radius).max(0);
    let clamped_max_y = center.y.saturating_add(radius).min(max_y);

    for y in min_y..=clamped_max_y {
        let Some(dx) = smooth_circle_dx(radius, y - center.y) else {
            continue;
        };
        let x0 = center.x.saturating_sub(dx).max(0);
        let x1 = center.x.saturating_add(dx).min(max_x);
        if x0 > x1 {
            continue;
        }
        #[expect(clippy::cast_sign_loss, reason = "y is clamped >= 0")]
        let row_base = (y as usize) * width;
        for x in x0..=x1 {
            if has_cliff_los(
                center.x,
                center.y,
                x,
                y,
                cliff_heights,
                width,
                observer_elev,
            ) {
                #[expect(clippy::cast_sign_loss, reason = "x is clamped >= 0")]
                let bit = row_base + (x as usize);
                set_bit_span(primary, bit, bit);
                set_bit_span(secondary, bit, bit);
            }
        }
    }
}

/// Scope used to query temporary fire-reveal eligibility without leaking across isolated seats.
#[derive(Copy, Clone)]
enum ShooterRevealScope {
    Team(TeamId),
    Player(rw_types::PlayerId),
}

/// Builds the derived cliff/plateau LOS occlusion elevation grid shared by initialization
/// (`FogOfWar::with_elevation_tactics`) and snapshot rehydration (`P4SC-001`).
fn build_cliff_heights(map: &MapData, total_tiles: usize) -> (Vec<u8>, bool) {
    let min_land = map.min_land_elevation();
    let mut cliffs = vec![0_u8; total_tiles];
    let mut has_cliffs = false;
    for (idx, (&kind, elev_slot)) in map.tiles.iter().zip(cliffs.iter_mut()).enumerate() {
        let elev = map
            .elevation
            .get(idx)
            .copied()
            .unwrap_or_else(|| crate::map::default_elevation_for_terrain(kind));
        if kind == rw_types::TerrainKind::MegastructureCliff {
            *elev_slot = elev.max(1);
            has_cliffs = true;
        } else if elev > min_land {
            *elev_slot = elev;
            has_cliffs = true;
        }
    }
    (cliffs, has_cliffs)
}

#[inline]
fn is_los_blocked(x: i32, y: i32, cliff_heights: &[u8], width: usize, observer_elev: u8) -> bool {
    if x < 0 || y < 0 {
        return false;
    }
    #[expect(clippy::cast_sign_loss, reason = "checked >= 0")]
    let xu = x as usize;
    if xu >= width {
        return false;
    }
    #[expect(clippy::cast_sign_loss, reason = "checked >= 0")]
    let idx = (y as usize) * width + xu;
    cliff_heights.get(idx).copied().unwrap_or(0) > observer_elev
}

#[inline]
fn has_cliff_los(
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    cliff_heights: &[u8],
    width: usize,
    observer_elev: u8,
) -> bool {
    let manhattan = (x0 - x1).abs().saturating_add((y0 - y1).abs());
    if manhattan <= 1 {
        return true;
    }
    let mut cx = x0;
    let mut cy = y0;
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;

    loop {
        let e2 = err.saturating_mul(2);
        let step_x = e2 >= dy && cx != x1;
        let step_y = e2 <= dx && cy != y1;
        if !step_x && !step_y {
            break;
        }
        if step_x
            && step_y
            && is_los_blocked(cx + sx, cy, cliff_heights, width, observer_elev)
            && is_los_blocked(cx, cy + sy, cliff_heights, width, observer_elev)
        {
            return false;
        }
        if step_x {
            err += dy;
            cx += sx;
        }
        if step_y {
            err += dx;
            cy += sy;
        }
        if cx == x1 && cy == y1 {
            return true;
        }
        if is_los_blocked(cx, cy, cliff_heights, width, observer_elev) {
            return false;
        }
    }
    true
}

/// Evaluates whether an active [`ProjectileSnapshot`] is observable by `viewer_team` using
/// strictly snapshot-only fog bitsets (`visible`, `stealth_detect`) and shooter visibility rules.
///
/// Shared across desktop snapshot bridging (`rw-client`), headless PNG rendering (`rw-headless`),
/// and zero-cheat AI perception (`rw-ai`) so hidden stealth or submerged shooters NEVER
/// leak via beam endpoints or ballistic `prev_pos` origins.
#[must_use]
pub fn is_projectile_visible_in_snapshot(
    snapshot: &WorldRenderSnapshot,
    fog: Option<&TeamFogSnapshot>,
    viewer_team: TeamId,
    proj: &ProjectileSnapshot,
) -> bool {
    is_projectile_visible_in_snapshot_with_seen(snapshot, fog, viewer_team, proj, false)
}

/// Snapshot projectile visibility check with optional prior-draw memory (`V13`).
///
/// When `already_seen` is `true` for an ordinary ballistic projectile, shooter stealth and
/// submergence protections are still enforced while the fog point check is bypassed.
#[must_use]
pub fn is_projectile_visible_in_snapshot_with_seen(
    snapshot: &WorldRenderSnapshot,
    fog: Option<&TeamFogSnapshot>,
    viewer_team: TeamId,
    proj: &ProjectileSnapshot,
    already_seen: bool,
) -> bool {
    if proj.team == viewer_team
        || matches!(proj.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke)
    {
        return true;
    }
    let Some(tf) = fog else {
        return true;
    };
    if tf.explicit_reveal_all {
        return true;
    }

    let bit_for_pos = |pos: Vec2Fx| -> Option<usize> {
        let tile = TilePos::from_world(pos, snapshot.tile_size);
        if tile.x < 0
            || tile.y < 0
            || tile.x >= i32::from(snapshot.map_width)
            || tile.y >= i32::from(snapshot.map_height)
        {
            return None;
        }
        #[expect(clippy::cast_sign_loss, reason = "checked >= 0 and within map bounds")]
        Some((tile.y as usize) * usize::from(snapshot.map_width) + (tile.x as usize))
    };

    // P2SC-049: Only inspect `snapshot.units` when the projectile's shooter was stealth or
    // submerged at launch, avoiding O(P*U) linear scans for ordinary ballistic/beam/missile shots.
    if proj.source_stealth || proj.source_submerged {
        if let Some(shooter) = snapshot.units.iter().find(|u| u.id == proj.source) {
            if shooter.is_stealth {
                let detected =
                    bit_for_pos(shooter.pos).is_some_and(|bit| get_bit(&tf.stealth_detect, bit));
                if !detected {
                    return false;
                }
            } else if shooter.is_submerged && tf.fog_mode != FogMode::None {
                let visible = bit_for_pos(shooter.pos).is_some_and(|bit| get_bit(&tf.visible, bit));
                if !visible {
                    return false;
                }
            }
        } else if proj.source_stealth {
            let detected =
                bit_for_pos(proj.source_pos).is_some_and(|bit| get_bit(&tf.stealth_detect, bit));
            if !detected {
                return false;
            }
        } else if proj.source_submerged && tf.fog_mode != FogMode::None {
            let visible = bit_for_pos(proj.source_pos).is_some_and(|bit| get_bit(&tf.visible, bit));
            if !visible {
                return false;
            }
        }
    }

    if tf.fog_mode == FogMode::None {
        return true;
    }
    if already_seen && proj.kind == ProjectileKind::Ballistic {
        return true;
    }
    let is_beam = matches!(proj.kind, ProjectileKind::Beam | ProjectileKind::InstantHit);
    let pos_vis = bit_for_pos(proj.pos).is_some_and(|bit| get_bit(&tf.visible, bit))
        || bit_for_pos(proj.prev_pos).is_some_and(|bit| get_bit(&tf.visible, bit));
    let target_vis =
        is_beam && bit_for_pos(proj.target_pos).is_some_and(|bit| get_bit(&tf.visible, bit));
    pos_vis || target_vis
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p3sc_005_state_hash_tracks_isolated_player_radar_and_stealth_detect() {
        let map = MapData::flat_industrial(16, 16);
        let mut fog = FogOfWar::new(&map, 2, true);
        fog.mode = FogMode::Los;
        fog.stamp_isolated_player_observer_full(
            rw_types::PlayerId(0),
            Vec2Fx::from_ints(8, 8),
            Fixed::from_int(5),
            Fixed::ZERO,
            Fixed::ZERO,
            1,
            false,
        );
        let base_hash = fog.blake3_hash();

        fog.isolated_player_fog
            .get_mut(&rw_types::PlayerId(0))
            .expect("isolated player fog grid")
            .radar[0] ^= 1;
        let radar_hash = fog.blake3_hash();
        assert_ne!(
            base_hash, radar_hash,
            "P3SC-005: isolated_player_fog radar bit flip must change FogOfWar::blake3_hash"
        );

        fog.isolated_player_fog
            .get_mut(&rw_types::PlayerId(0))
            .expect("isolated player fog grid")
            .stealth_detect[0] ^= 1;
        let detect_hash = fog.blake3_hash();
        assert_ne!(
            radar_hash, detect_hash,
            "P3SC-005: isolated_player_fog stealth_detect bit flip must change FogOfWar::blake3_hash"
        );
    }
}
