//! Optional Human Unit Self-Preservation (`micro_assist.rs`).
//!
//! Opt-in, low-rate deterministic check for fragile idle or off-screen human units
//! (builders, artillery, damaged air units) taking unexpected fire. Emits a safe pull-back
//! [`SimCommand::MoveSquad`] only when explicitly enabled.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::sync::Arc;

use rw_sim::{MapData, SimCommand, UnitSnapshot, WorldRenderSnapshot};
use rw_types::{
    BakedRegistry, BiomeKind, Fixed, Formation, MoveDomain, OrderId, PlayerId, RectFx, RoutePolicy,
    Stance, TeamId, Tick, TilePos, UnitId, Vec2Fx,
};

use crate::commander::RegistryCatalog;
use crate::intel::TeamPerception;

/// Minimum ticks between batched sweeps (`30` ticks = `0.5 s` at `60 Hz`).
pub const MICRO_ASSIST_SWEEP_CADENCE_TICKS: u64 = 30;

/// Per-unit pullback cooldown (`180` ticks = `3 s` at `60 Hz`) to avoid order jitter.
pub const PER_UNIT_PULLBACK_COOLDOWN_TICKS: u64 = 180;

/// Maximum threatened candidates emitted per sweep so 5k-unit battles stay sub-millisecond.
pub const MAX_MICRO_ASSIST_BATCH_CANDIDATES: usize = 16;

/// Hard upper bound on threatened candidates evaluated per sweep (`P4AH-002`) so trapped or
/// surrounded units cannot trigger unbounded reachability BFS probes when `actions.len() < 16`.
const MAX_MICRO_ASSIST_EVAL_CANDIDATES: usize = 32;

/// Maximum safe same-domain ally BFS probes per candidate retreat search.
const MAX_ALLY_BFS_PROBES: usize = 8;

/// Result emitted when self-preservation pulls a fragile human unit out of unexpected fire.
#[derive(Clone, Debug, PartialEq)]
pub struct SelfPreservationAction {
    /// Unit pulled to safety.
    pub unit_id: UnitId,
    /// Deterministic pull-back [`SimCommand::MoveSquad`].
    pub cmd: SimCommand,
    /// Confidence score (`1.0` for deterministic triggers).
    pub confidence: f32,
    /// Short HUD notification string.
    pub reason: String,
}

struct MicroCandidate<'a> {
    unit: &'a UnitSnapshot,
    dmg_taken: i32,
    hp_pct: u8,
    nearest_enemy_sq: u128,
    nearest_enemy_pos: Option<Vec2Fx>,
}

struct EnemySpatialCell {
    min_x: i128,
    max_x: i128,
    min_y: i128,
    max_y: i128,
    /// Deduplicated enemy positions `(pos, min_unit_id)` in deterministic order.
    points: Vec<(Vec2Fx, UnitId)>,
}

impl EnemySpatialCell {
    fn aabb_dist_sq(&self, px: i128, py: i128) -> u128 {
        let dx = if px < self.min_x {
            self.min_x - px
        } else if px > self.max_x {
            px - self.max_x
        } else {
            0
        };
        let dy = if py < self.min_y {
            self.min_y - py
        } else if py > self.max_y {
            py - self.max_y
        } else {
            0
        };
        (dx * dx + dy * dy).unsigned_abs()
    }
}

/// Deterministic coarse spatial grid of visible enemies built once per sweep (`P4AH-002`).
/// Eliminates repeated `O(E)` `isqrt` scans across all friendly structures, mobile allies,
/// and candidates while preserving exact nearest-enemy distances and deterministic tie-breaks.
struct EnemySpatialIndex {
    cells: Vec<EnemySpatialCell>,
}

impl EnemySpatialIndex {
    fn build(enemies: &[&UnitSnapshot], tile_size: Fixed) -> Self {
        if enemies.is_empty() {
            return Self { cells: Vec::new() };
        }
        let cell_raw = i128::from(Fixed::from_int(8).saturating_mul(tile_size).to_raw()).max(1);
        let mut unique_points: BTreeMap<(i32, i32), (Vec2Fx, UnitId)> = BTreeMap::new();
        for &e in enemies {
            let key = (e.pos.x.to_raw(), e.pos.y.to_raw());
            unique_points
                .entry(key)
                .and_modify(|(_, min_id)| {
                    if e.id < *min_id {
                        *min_id = e.id;
                    }
                })
                .or_insert((e.pos, e.id));
        }

        let mut buckets: BTreeMap<(i64, i64), Vec<(Vec2Fx, UnitId)>> = BTreeMap::new();
        for (pos, id) in unique_points.into_values() {
            let cx = i64::try_from(i128::from(pos.x.to_raw()).div_euclid(cell_raw)).unwrap_or(0);
            let cy = i64::try_from(i128::from(pos.y.to_raw()).div_euclid(cell_raw)).unwrap_or(0);
            buckets.entry((cy, cx)).or_default().push((pos, id));
        }

        let mut cells = Vec::with_capacity(buckets.len());
        for points in buckets.into_values() {
            let mut min_x = i128::MAX;
            let mut max_x = i128::MIN;
            let mut min_y = i128::MAX;
            let mut max_y = i128::MIN;
            for &(pos, _) in &points {
                let x = i128::from(pos.x.to_raw());
                let y = i128::from(pos.y.to_raw());
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            cells.push(EnemySpatialCell {
                min_x,
                max_x,
                min_y,
                max_y,
                points,
            });
        }
        Self { cells }
    }

    const fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    fn nearest(&self, pos: Vec2Fx) -> Option<(u128, Vec2Fx, UnitId)> {
        if self.cells.is_empty() {
            return None;
        }
        let px = i128::from(pos.x.to_raw());
        let py = i128::from(pos.y.to_raw());

        let mut closest_idx = 0_usize;
        let mut closest_lb = u128::MAX;
        for (idx, cell) in self.cells.iter().enumerate() {
            let lb = cell.aabb_dist_sq(px, py);
            if lb < closest_lb {
                closest_lb = lb;
                closest_idx = idx;
                if lb == 0 {
                    break;
                }
            }
        }

        let mut best: Option<(u128, UnitId, Vec2Fx)> = None;
        let scan_cell = |cell: &EnemySpatialCell, best: &mut Option<(u128, UnitId, Vec2Fx)>| {
            for &(epos, eid) in &cell.points {
                let dx = i128::from(epos.x.to_raw()) - px;
                let dy = i128::from(epos.y.to_raw()) - py;
                let dsq = (dx * dx + dy * dy).unsigned_abs();
                if best.is_none_or(|(b_sq, b_id, _)| (dsq, eid) < (b_sq, b_id)) {
                    *best = Some((dsq, eid, epos));
                }
            }
        };

        scan_cell(&self.cells[closest_idx], &mut best);
        let mut best_sq = best.map_or(u128::MAX, |(sq, _, _)| sq);
        for (idx, cell) in self.cells.iter().enumerate() {
            if idx == closest_idx {
                continue;
            }
            if cell.aabb_dist_sq(px, py) <= best_sq {
                scan_cell(cell, &mut best);
                best_sq = best.map_or(u128::MAX, |(sq, _, _)| sq);
            }
        }
        best.map(|(sq, id, epos)| (sq, epos, id))
    }

    fn nearest_dist_sq(&self, pos: Vec2Fx) -> u128 {
        self.nearest(pos).map_or(u128::MAX, |(sq, _, _)| sq)
    }
}

const fn domain_slot(domain: MoveDomain) -> usize {
    match domain {
        MoveDomain::Land => 0,
        MoveDomain::Naval => 1,
        MoveDomain::Hover => 2,
        MoveDomain::Amphibious => 3,
        MoveDomain::Air => 4,
    }
}

/// Precomputed per-sweep friendly retreat anchors (`P4AH-002`), sorted once before evaluating
/// candidates so `find_friendly_safe_anchor` never recomputes `O(F × E)` distances per candidate.
struct PrecomputedRetreatAnchors<'a> {
    safe_structs: Vec<(u8, Reverse<u128>, UnitId, &'a UnitSnapshot)>,
    under_fire_structs: Vec<(Reverse<u128>, UnitId, &'a UnitSnapshot)>,
    safe_allies_by_domain: [Vec<(Reverse<u128>, UnitId, &'a UnitSnapshot)>; 5],
}

impl<'a> PrecomputedRetreatAnchors<'a> {
    fn build(
        friendly: &[&'a UnitSnapshot],
        enemy_index: &EnemySpatialIndex,
        catalog: &RegistryCatalog,
        tile_size: Fixed,
    ) -> Self {
        let threat_radius_raw =
            i128::from(Fixed::from_int(16).saturating_mul(tile_size).to_raw()).max(0);
        let threat_radius_sq = (threat_radius_raw * threat_radius_raw).unsigned_abs();

        let mut safe_structs = Vec::new();
        let mut under_fire_structs = Vec::new();
        let mut safe_allies_by_domain: [Vec<(Reverse<u128>, UnitId, &'a UnitSnapshot)>; 5] =
            Default::default();

        for &u in friendly {
            let enemy_dist_sq = enemy_index.nearest_dist_sq(u.pos);
            if u.is_structure {
                if enemy_dist_sq > threat_radius_sq {
                    let role = structure_retreat_role_tier(u, catalog);
                    safe_structs.push((role, Reverse(enemy_dist_sq), u.id, u));
                } else {
                    under_fire_structs.push((Reverse(enemy_dist_sq), u.id, u));
                }
            } else if enemy_dist_sq > threat_radius_sq {
                safe_allies_by_domain[domain_slot(u.move_domain)].push((
                    Reverse(enemy_dist_sq),
                    u.id,
                    u,
                ));
            }
        }

        safe_structs.sort_by_key(|&(role, dist, id, _)| (role, dist, id));
        under_fire_structs.sort_by_key(|&(dist, id, _)| (dist, id));
        for bucket in &mut safe_allies_by_domain {
            bucket.sort_by_key(|&(dist, id, _)| (dist, id));
            bucket.truncate(MAX_ALLY_BFS_PROBES + 1);
        }

        Self {
            safe_structs,
            under_fire_structs,
            safe_allies_by_domain,
        }
    }
}

const PASS_LAND: u8 = 1 << 0;
const PASS_LAND_OVER_CLIFF: u8 = 1 << 1;
const PASS_NAVAL: u8 = 1 << 2;
const PASS_HOVER: u8 = 1 << 3;
const PASS_AMPHIB: u8 = 1 << 4;
const PASS_AMPHIB_OVER_CLIFF: u8 = 1 << 5;

#[derive(Debug)]
struct CachedRetreatTerrain {
    content_hash: [u8; 32],
    width: u16,
    height: u16,
    pass_mask: Vec<u8>,
}

impl CachedRetreatTerrain {
    fn from_map(map: &MapData) -> Self {
        let w = usize::from(map.width);
        let h = usize::from(map.height);
        let bridges = rw_sim::compute_water_bridge_mask(map.width, map.height, &map.tiles);
        let mut pass_mask = vec![0_u8; w.saturating_mul(h)];
        for y in 0..i32::from(map.height) {
            for x in 0..i32::from(map.width) {
                let tile = TilePos::new(x, y);
                let idx = usize::try_from(y)
                    .unwrap_or(0)
                    .saturating_mul(w)
                    .saturating_add(usize::try_from(x).unwrap_or(0));
                let mut bits = 0_u8;
                if rw_sim::pathing::terrain_passable_at(map, tile, MoveDomain::Land, false) {
                    bits |= PASS_LAND;
                }
                if rw_sim::pathing::terrain_passable_at(map, tile, MoveDomain::Land, true) {
                    bits |= PASS_LAND_OVER_CLIFF;
                }
                if rw_sim::pathing::terrain_passable_at(map, tile, MoveDomain::Naval, false)
                    || bridges.get(idx).copied().unwrap_or(false)
                {
                    bits |= PASS_NAVAL;
                }
                if rw_sim::pathing::terrain_passable_at(map, tile, MoveDomain::Hover, false) {
                    bits |= PASS_HOVER;
                }
                if rw_sim::pathing::terrain_passable_at(map, tile, MoveDomain::Amphibious, false) {
                    bits |= PASS_AMPHIB;
                }
                if rw_sim::pathing::terrain_passable_at(map, tile, MoveDomain::Amphibious, true) {
                    bits |= PASS_AMPHIB_OVER_CLIFF;
                }
                if let Some(slot) = pass_mask.get_mut(idx) {
                    *slot = bits;
                }
            }
        }
        Self {
            content_hash: map.content_hash(),
            width: map.width,
            height: map.height,
            pass_mask,
        }
    }

    fn is_passable(&self, tile: TilePos, domain: MoveDomain, over_cliff: bool) -> bool {
        if domain == MoveDomain::Air {
            return true;
        }
        let (Ok(ux), Ok(uy)) = (usize::try_from(tile.x), usize::try_from(tile.y)) else {
            return false;
        };
        let w = usize::from(self.width);
        let h = usize::from(self.height);
        if ux >= w || uy >= h {
            return false;
        }
        let bit = match (domain, over_cliff) {
            (MoveDomain::Land, false) => PASS_LAND,
            (MoveDomain::Land, true) => PASS_LAND_OVER_CLIFF,
            (MoveDomain::Naval, _) => PASS_NAVAL,
            (MoveDomain::Hover, _) => PASS_HOVER,
            (MoveDomain::Amphibious, false) => PASS_AMPHIB,
            (MoveDomain::Amphibious, true) => PASS_AMPHIB_OVER_CLIFF,
            (MoveDomain::Air, _) => return true,
        };
        self.pass_mask
            .get(uy.saturating_mul(w).saturating_add(ux))
            .is_some_and(|&mask| (mask & bit) != 0)
    }
}

struct BlockedSiteBitset {
    width: usize,
    height: usize,
    words: Vec<u64>,
}

impl BlockedSiteBitset {
    fn from_perception(width: u16, height: u16, perception: &TeamPerception<'_>) -> Self {
        let w = usize::from(width);
        let h = usize::from(height);
        let tile_count = w.saturating_mul(h);
        let mut words = vec![0_u64; tile_count.div_ceil(64)];
        for &(layout, anchor) in &perception.known_sites {
            for tile in layout.occupied(anchor).tiles() {
                if let (Ok(ux), Ok(uy)) = (usize::try_from(tile.x), usize::try_from(tile.y))
                    && ux < w
                    && uy < h
                {
                    let idx = uy.saturating_mul(w).saturating_add(ux);
                    if let Some(word) = words.get_mut(idx / 64) {
                        *word |= 1_u64 << (idx % 64);
                    }
                }
            }
        }
        Self {
            width: w,
            height: h,
            words,
        }
    }

    fn is_blocked(&self, tile: TilePos) -> bool {
        let (Ok(ux), Ok(uy)) = (usize::try_from(tile.x), usize::try_from(tile.y)) else {
            return false;
        };
        if ux >= self.width || uy >= self.height {
            return false;
        }
        let idx = uy.saturating_mul(self.width).saturating_add(ux);
        self.words
            .get(idx / 64)
            .is_some_and(|&word| (word & (1_u64 << (idx % 64))) != 0)
    }
}

/// Reusable generation-stamped BFS scratch buffers so [`MicroAssist`] never allocates
/// per-probe `BTreeSet` / `BinaryHeap` containers during retreat reachability checks (`P2AH-014`).
#[derive(Debug, Default)]
struct ReachabilityScratch {
    width: usize,
    height: usize,
    generation: u32,
    visited: Vec<u32>,
    heap: BinaryHeap<Reverse<(u32, i32, i32)>>,
}

impl ReachabilityScratch {
    const fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            generation: 0,
            visited: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }

    fn begin(&mut self, width: u16, height: u16) {
        let w = usize::from(width);
        let h = usize::from(height);
        let needed = w.saturating_mul(h);
        if self.width != w || self.height != h || self.visited.len() != needed {
            self.width = w;
            self.height = h;
            self.visited.clear();
            self.visited.resize(needed, 0);
            self.generation = 1;
        } else {
            self.generation = self.generation.wrapping_add(1);
            if self.generation == 0 {
                self.visited.fill(0);
                self.generation = 1;
            }
        }
        self.heap.clear();
    }

    fn mark_visited(&mut self, x: i32, y: i32) -> bool {
        let (Ok(ux), Ok(uy)) = (usize::try_from(x), usize::try_from(y)) else {
            return false;
        };
        if ux >= self.width || uy >= self.height {
            return false;
        }
        let idx = uy.saturating_mul(self.width).saturating_add(ux);
        let Some(slot) = self.visited.get_mut(idx) else {
            return false;
        };
        if *slot == self.generation {
            return false;
        }
        *slot = self.generation;
        true
    }
}

/// Optional self-preservation assistant for human players.
#[derive(Debug)]
pub struct MicroAssist {
    team: TeamId,
    owner: Option<PlayerId>,
    enabled: bool,
    last_sweep_tick: Option<Tick>,
    prev_hp: BTreeMap<UnitId, i32>,
    /// Cumulative HP damage taken since the previous cadence sweep, so hits landing on
    /// non-cadence ticks (`1..MICRO_ASSIST_SWEEP_CADENCE_TICKS - 1`) are never lost.
    pending_damage: BTreeMap<UnitId, i32>,
    unit_cooldowns: BTreeMap<UnitId, Tick>,
    /// Active player `force_direct` (`Alt+RightClick` / double-right-click) order IDs that
    /// self-preservation must NEVER override — even when those units are off-screen.
    force_direct_orders: BTreeSet<OrderId>,
    /// Cached [`RegistryCatalog`] keyed by deterministic registry fingerprint so sweeps don't
    /// rebuild the full prototype table on every tick.
    cached_catalog: Option<([u8; 32], Arc<RegistryCatalog>)>,
    /// Cached static terrain passability bitmask keyed by `MapData::content_hash()`, avoiding
    /// per-sweep `PathingEngine` allocations on large maps.
    cached_terrain: Option<Arc<CachedRetreatTerrain>>,
    /// Reusable BFS scratch grid for reachability probes (`P2AH-014`).
    reach_scratch: ReachabilityScratch,
    next_order_id: u64,
}

impl MicroAssist {
    /// Creates a new [`MicroAssist`] for `team` with explicit `enabled` state.
    #[must_use]
    pub const fn new(team: TeamId, enabled: bool) -> Self {
        Self {
            team,
            owner: None,
            enabled,
            last_sweep_tick: None,
            prev_hp: BTreeMap::new(),
            pending_damage: BTreeMap::new(),
            unit_cooldowns: BTreeMap::new(),
            force_direct_orders: BTreeSet::new(),
            cached_catalog: None,
            cached_terrain: None,
            reach_scratch: ReachabilityScratch::new(),
            // RC3306: High bit-disjoint namespace so micro-assist order IDs never collide with
            // player `RtsInputController` IDs (starting at 1) or AI commander IDs (100_000+).
            next_order_id: 1_u64 << 60,
        }
    }

    fn terrain_for(&mut self, map: &MapData) -> Arc<CachedRetreatTerrain> {
        let hash = map.content_hash();
        if let Some(ref cached) = self.cached_terrain
            && cached.content_hash == hash
            && cached.width == map.width
            && cached.height == map.height
        {
            return Arc::clone(cached);
        }
        let built = Arc::new(CachedRetreatTerrain::from_map(map));
        self.cached_terrain = Some(Arc::clone(&built));
        built
    }

    fn catalog_for(&mut self, registry: &BakedRegistry) -> Arc<RegistryCatalog> {
        let fp = registry.content_hash;
        if let Some((cached_fp, ref cat)) = self.cached_catalog
            && cached_fp == fp
        {
            return Arc::clone(cat);
        }
        let cat = Arc::new(RegistryCatalog::from_registry(registry));
        self.cached_catalog = Some((fp, Arc::clone(&cat)));
        cat
    }

    /// Scopes Loop 5 self-preservation strictly to units owned by `owner` (recommended in 2v2
    /// allied matches so Loop 5 never issues pullbacks to an allied slot's units).
    #[must_use]
    pub const fn with_owner(mut self, owner: PlayerId) -> Self {
        self.owner = Some(owner);
        self
    }

    /// Updates both team and player ownership when switching sandbox perspective (`AIL018`),
    /// discarding stale HP baselines, damage deltas, and retreat cooldowns from the old team.
    pub fn set_perspective(&mut self, team: TeamId, owner: Option<PlayerId>) {
        if self.team != team || self.owner != owner {
            self.team = team;
            self.owner = owner;
            self.prev_hp.clear();
            self.pending_damage.clear();
            self.unit_cooldowns.clear();
        }
    }

    /// Replaces the tracked set of active `force_direct` [`OrderId`]s (e.g. synced from
    /// [`crate::SmartPathAdvisor::active_force_direct_orders`]).
    pub fn set_force_direct_orders(&mut self, orders: impl IntoIterator<Item = OrderId>) {
        self.force_direct_orders.clear();
        self.force_direct_orders.extend(orders);
    }

    /// Returns whether Loop 5 self-preservation is currently active.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Toggles Loop 5 self-preservation at runtime (wired to HUD Smart Micro Assist toggle).
    /// SA028/AIY004: On disable, clears buffered damage deltas and HP baselines so damage taken
    /// while Auto-Micro was disabled never triggers a spurious retreat on re-enable; on enable,
    /// clears any stale pending damage while preserving any up-to-date HP baseline already
    /// observed at the current tick.
    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled != enabled {
            self.enabled = enabled;
            self.pending_damage.clear();
            if !enabled {
                self.prev_hp.clear();
            }
        }
    }

    /// Returns the number of live friendly units currently tracked for HP delta monitoring.
    #[must_use]
    pub fn tracked_unit_count(&self) -> usize {
        self.prev_hp.len()
    }

    /// Returns the number of live friendly units currently tracked in the pullback cooldown map.
    #[must_use]
    pub fn active_cooldown_count(&self) -> usize {
        self.unit_cooldowns.len()
    }

    /// Returns accumulated inter-sweep HP damage currently buffered for `unit_id`.
    #[must_use]
    pub fn pending_damage_for(&self, unit_id: UnitId) -> i32 {
        self.pending_damage.get(&unit_id).copied().unwrap_or(0)
    }

    /// Returns `true` iff Loop 5 self-preservation is enabled and the cadence sweep is due at `tick`.
    #[must_use]
    pub const fn is_sweep_due_at(&self, tick: Tick) -> bool {
        if !self.enabled || tick.0 == 0 {
            return false;
        }
        match self.last_sweep_tick {
            None => true,
            Some(last) => tick.0.saturating_sub(last.0) >= MICRO_ASSIST_SWEEP_CADENCE_TICKS,
        }
    }

    /// Lightweight, strictly synchronous per-tick HP delta observer (zero HTTP, pure
    /// `O(friendly_units)` scan).
    ///
    /// Call on EVERY simulation tick (even while background AI threads are in flight) so hits
    /// taken and healed/repaired between 30-tick [`Self::evaluate`] sweeps are faithfully
    /// accumulated into `pending_damage`. Calling [`Self::evaluate`] standalone remains fully
    /// supported and idempotent with calling `observe_damage_tick` first on the same tick.
    pub fn observe_damage_tick(&mut self, snapshot: &WorldRenderSnapshot) {
        let mut alive_friendly = BTreeSet::new();
        for unit in &snapshot.units {
            if unit.team == self.team
                && !unit.is_structure
                && self.owner.is_none_or(|owner| unit.owner == owner)
            {
                alive_friendly.insert(unit.id);
                if self.enabled
                    && let Some(&prev) = self.prev_hp.get(&unit.id)
                    && unit.hp < prev
                {
                    let delta = prev.saturating_sub(unit.hp);
                    self.pending_damage
                        .entry(unit.id)
                        .and_modify(|acc| *acc = acc.saturating_add(delta))
                        .or_insert(delta);
                }
                self.prev_hp.insert(unit.id, unit.hp);
            }
        }
        self.prev_hp.retain(|id, _| alive_friendly.contains(id));
        self.pending_damage
            .retain(|id, _| alive_friendly.contains(id));
        self.unit_cooldowns
            .retain(|id, _| alive_friendly.contains(id));
        if !self.enabled {
            self.pending_damage.clear();
        }
    }

    /// Inspects `snapshot` for fragile idle or off-screen human units taking unexpected fire
    /// and returns deterministic pull-back actions.
    ///
    /// Pass `viewport_world = Some(rect)` to restrict automatic pullbacks to units that are either
    /// off-screen or truly idle (`!unit.has_active_order && unit.active_order_id.is_none()`).
    /// Default [`Stance::HoldPosition`] (`onlyInRange`) units are eligible, while explicit ambush/hold
    /// stances ([`Stance::HoldFire`], [`Stance::ReturnFire`]), `unit.is_deployed`, and `force_direct`
    /// orders recorded via [`Self::set_force_direct_orders`] are NEVER overridden.
    pub fn evaluate(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        viewport_world: Option<RectFx>,
    ) -> Vec<SelfPreservationAction> {
        let empty_direct = BTreeSet::new();
        self.evaluate_with_force_direct(snapshot, registry, viewport_world, &empty_direct)
    }

    /// Same as [`Self::evaluate`], additionally honoring a caller-supplied `force_direct_orders`
    /// set (e.g., from [`crate::SmartPathAdvisor::active_force_direct_orders`]) so explicit
    /// `Alt+RightClick` / double-right-click orders are NEVER overridden on-screen OR off-screen.
    pub fn evaluate_with_force_direct(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        viewport_world: Option<RectFx>,
        force_direct_orders: &BTreeSet<OrderId>,
    ) -> Vec<SelfPreservationAction> {
        self.evaluate_with_map(
            snapshot,
            registry,
            viewport_world,
            force_direct_orders,
            None,
        )
    }

    /// Same as [`Self::evaluate_with_force_direct`], additionally accepting optional direct
    /// [`MapData`] terrain access for exact passability and island-connectivity verification
    /// when selecting safe pullback anchors.
    #[expect(
        clippy::too_many_lines,
        reason = "Loop 5 tracks HP deltas, filters fragile offscreen/idle candidates with stance/deploy/force_direct guards, and caps batch to top-16"
    )]
    pub fn evaluate_with_map(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        viewport_world: Option<RectFx>,
        force_direct_orders: &BTreeSet<OrderId>,
        map: Option<&MapData>,
    ) -> Vec<SelfPreservationAction> {
        let now = snapshot.tick;

        // Always update HP tracking even when disabled or called standalone so re-enabling has an
        // accurate baseline, inter-sweep damage is preserved, and dead/missing units are pruned.
        self.observe_damage_tick(snapshot);

        // Skip building or looking up `RegistryCatalog` when disabled, at Tick(0) (matching
        // `is_sweep_due_at(Tick(0)) == false`), off-cadence, or missing team fog (`P2AH-059`)!
        if !self.enabled || now.0 == 0 || !snapshot.fog.iter().any(|f| f.team == self.team) {
            return Vec::new();
        }
        if let Some(last) = self.last_sweep_tick
            && now.0.saturating_sub(last.0) < MICRO_ASSIST_SWEEP_CADENCE_TICKS
        {
            return Vec::new();
        }
        self.last_sweep_tick = Some(now);
        let damaged_now = core::mem::take(&mut self.pending_damage);
        let catalog = self.catalog_for(registry);

        let perception = TeamPerception::from_snapshot_for_micro(snapshot, self.team, registry);
        let enemies = &perception.visible_enemies;
        let tile_size = if snapshot.tile_size > Fixed::ZERO {
            snapshot.tile_size
        } else {
            Fixed::ONE
        };
        let enemy_index = EnemySpatialIndex::build(enemies, tile_size);

        // Enforce final pullback eligibility BEFORE sorting, truncating, or running reachability
        // BFS so ineligible damaged units can never starve fragile builders/artillery out of the
        // top-16 batch and wasted BFS work is avoided.
        let mut candidates: Vec<MicroCandidate<'_>> = Vec::new();
        for &unit in &perception.friendly_units {
            if unit.is_structure {
                continue;
            }
            if self.owner.is_some_and(|owner| unit.owner != owner) {
                continue;
            }
            // Respect explicit ambush/hold stances (`HoldFire`, `ReturnFire`) and deployed siege
            // mode while allowing default `HoldPosition` (`onlyInRange`) units to be
            // protected by smart micro-assist!
            if matches!(unit.stance, Stance::HoldFire | Stance::ReturnFire) || unit.is_deployed {
                continue;
            }
            // Never override units executing an explicit `force_direct` (`Alt+RightClick` /
            // double-right-click) order — on-screen OR off-screen!
            if unit.active_order_id.is_some_and(|oid| {
                self.force_direct_orders.contains(&oid) || force_direct_orders.contains(&oid)
            }) {
                continue;
            }
            if let Some(&cd_tick) = self.unit_cooldowns.get(&unit.id)
                && now.0.saturating_sub(cd_tick.0) < PER_UNIT_PULLBACK_COOLDOWN_TICKS
            {
                continue;
            }

            let is_offscreen = viewport_world.is_none_or(|vp| !vp.contains(unit.pos));
            // Use `unit.has_active_order` so on-screen Build / Repair / Reclaim / AttackTarget /
            // Patrol / Guard orders (whose `active_order_id` is `None`) are NEVER mistaken for idle!
            let is_idle = !unit.has_active_order && unit.active_order_id.is_none();
            if !is_offscreen && !is_idle {
                continue;
            }

            let dmg_taken = damaged_now.get(&unit.id).copied().unwrap_or(0);
            if dmg_taken <= 0 {
                continue;
            }

            let hp_pct = compute_hp_pct(unit.hp, unit.max_hp);
            let is_fragile = is_structurally_fragile(unit, &catalog);
            if !is_fragile && hp_pct > 35 {
                continue;
            }

            let (nearest_enemy_sq, nearest_enemy_pos) = match enemy_index.nearest(unit.pos) {
                Some((sq, epos, _)) => (sq, Some(epos)),
                None => (u128::MAX, None),
            };
            candidates.push(MicroCandidate {
                unit,
                dmg_taken,
                hp_pct,
                nearest_enemy_sq,
                nearest_enemy_pos,
            });
        }

        if candidates.is_empty() {
            return Vec::new();
        }

        // Prioritize the most threatened eligible units first so 5k-unit engagements stay fast.
        candidates.sort_by_key(|c| {
            (
                c.hp_pct,
                Reverse(c.dmg_taken),
                c.nearest_enemy_sq,
                c.unit.id,
            )
        });

        let terrain = map.map(|m| self.terrain_for(m));
        let blocked_sites = BlockedSiteBitset::from_perception(
            snapshot.map_width,
            snapshot.map_height,
            &perception,
        );
        // P4AH-002: Precompute safe structures and safe mobile allies once per sweep instead of
        // repeating `O(F × E)` distance scans inside every candidate iteration.
        let anchors = PrecomputedRetreatAnchors::build(
            &perception.friendly_units,
            &enemy_index,
            &catalog,
            tile_size,
        );

        let mut actions = Vec::new();
        for c in candidates.iter().take(MAX_MICRO_ASSIST_EVAL_CANDIDATES) {
            if actions.len() >= MAX_MICRO_ASSIST_BATCH_CANDIDATES {
                break;
            }
            let Some(safe_anchor) = find_friendly_safe_anchor(
                c.unit,
                c.nearest_enemy_pos,
                c.nearest_enemy_sq,
                &anchors,
                enemy_index.is_empty(),
                &catalog,
                snapshot,
                terrain.as_deref(),
                &blocked_sites,
                &mut self.reach_scratch,
            ) else {
                continue;
            };
            let reason_text = "pulling fragile unit from unexpected fire";
            let order_id = OrderId(self.next_order_id);
            self.next_order_id = self.next_order_id.saturating_add(1);
            self.unit_cooldowns.insert(c.unit.id, now);

            actions.push(SelfPreservationAction {
                unit_id: c.unit.id,
                cmd: SimCommand::MoveSquad {
                    team: self.team,
                    order_id,
                    squad_id: None,
                    units: vec![c.unit.id],
                    destination: safe_anchor,
                    policy: RoutePolicy::Retreat,
                    formation: Formation::SpreadAntiSplash,
                    queued: false,
                },
                confidence: 1.0,
                reason: reason_text.into(),
            });
        }

        actions
    }
}

fn is_structurally_fragile(unit: &UnitSnapshot, catalog: &RegistryCatalog) -> bool {
    let entry = catalog.get(unit.unit_type);
    let is_exp = entry.is_some_and(|e| e.is_experimental);
    if is_exp {
        return false;
    }
    if let Some(entry) = entry {
        if entry.is_builder {
            return true;
        }
        if entry.has_splash && entry.max_range >= Fixed::from_int(12) && unit.max_hp <= 1_200 {
            return true;
        }
    }
    (unit.move_domain == MoveDomain::Air && unit.max_hp <= 1_200) || unit.max_hp <= 500
}

fn compute_hp_pct(hp: i32, max_hp: i32) -> u8 {
    if max_hp <= 0 {
        return 100;
    }
    let num = u64::try_from(hp.max(0)).unwrap_or(0).saturating_mul(100);
    let den = u64::try_from(max_hp).unwrap_or(1).max(1);
    u8::try_from((num / den).min(100)).unwrap_or(100)
}

const fn is_anchor_domain_compatible(unit_domain: MoveDomain, struct_domain: MoveDomain) -> bool {
    match unit_domain {
        MoveDomain::Air | MoveDomain::Hover | MoveDomain::Amphibious => true,
        MoveDomain::Naval => matches!(struct_domain, MoveDomain::Naval),
        MoveDomain::Land => !matches!(struct_domain, MoveDomain::Naval),
    }
}

fn structure_retreat_role_tier(unit: &UnitSnapshot, catalog: &RegistryCatalog) -> u8 {
    let Some(entry) = catalog.get(unit.unit_type) else {
        return 2;
    };
    if entry.is_command_center {
        0
    } else if entry.is_factory || (!entry.is_turret && !entry.is_extractor) {
        1
    } else if entry.is_turret {
        3
    } else {
        2
    }
}

fn is_tile_passable_for_retreat(
    snapshot: &WorldRenderSnapshot,
    terrain: Option<&CachedRetreatTerrain>,
    tile: TilePos,
    domain: MoveDomain,
    over_cliff: bool,
) -> bool {
    let w = i32::from(snapshot.map_width);
    let h = i32::from(snapshot.map_height);
    if tile.x < 1 || tile.y < 1 || tile.x >= w.saturating_sub(1) || tile.y >= h.saturating_sub(1) {
        return false;
    }
    if domain == MoveDomain::Air {
        return true;
    }
    if let Some(grid) = terrain {
        return grid.is_passable(tile, domain, over_cliff);
    }
    if snapshot.elevation.is_empty() {
        return true;
    }
    let (Ok(ux), Ok(uy)) = (usize::try_from(tile.x), usize::try_from(tile.y)) else {
        return false;
    };
    let idx = uy
        .saturating_mul(usize::from(snapshot.map_width))
        .saturating_add(ux);
    let Some(&elev) = snapshot.elevation.get(idx) else {
        return false;
    };
    // `OVER_CLIFF` climbs up to elevation 4 (`large-cliff`), never elevation 5 (`large-rock`).
    if over_cliff && elev == 4 && matches!(domain, MoveDomain::Land | MoveDomain::Amphibious) {
        return true;
    }
    match domain {
        // Elevation 0 = DeepWater/MoltenSlag, 1 = ShallowWater/AcidSwamp, 2 = AshSand, 3 = IndustrialFloor, 4/5 = Cliff.
        MoveDomain::Land => {
            if snapshot.biome == BiomeKind::AcidWetlands {
                (1..=3).contains(&elev)
            } else {
                elev == 2 || elev == 3
            }
        }
        MoveDomain::Naval => {
            if snapshot.biome == BiomeKind::SlagCaldera {
                elev == 1
            } else if snapshot.biome == BiomeKind::AcidWetlands {
                // Elevation 1 is ambiguous with impassable `AcidSwamp` on AcidWetlands; require DeepWater.
                elev == 0
            } else {
                elev <= 1
            }
        }
        MoveDomain::Hover | MoveDomain::Amphibious => {
            if snapshot.biome == BiomeKind::SlagCaldera {
                (1..=3).contains(&elev)
            } else {
                elev <= 3
            }
        }
        MoveDomain::Air => true,
    }
}

/// Verifies terrain passability, known building clearance, AND bounded island connectivity from
/// `start` to within `goal_tol` tiles of `goal` so non-Air units never receive pullback orders
/// across water, lava, cliffs, or impassable building footprints.
#[expect(
    clippy::too_many_arguments,
    reason = "checks bounded island reachability against static terrain and known building obstacles"
)]
fn is_retreat_tile_reachable(
    snapshot: &WorldRenderSnapshot,
    terrain: Option<&CachedRetreatTerrain>,
    blocked_sites: &BlockedSiteBitset,
    scratch: &mut ReachabilityScratch,
    start: TilePos,
    goal: TilePos,
    domain: MoveDomain,
    over_cliff: bool,
    goal_tol: u32,
) -> bool {
    const MAX_EXPANSIONS: usize = 4_096;
    if !is_tile_passable_for_retreat(snapshot, terrain, goal, domain, over_cliff) {
        return false;
    }
    if domain == MoveDomain::Air {
        return true;
    }
    if goal_tol == 0 && blocked_sites.is_blocked(goal) {
        return false;
    }
    if terrain.is_none() && snapshot.elevation.is_empty() {
        return true;
    }
    let chebyshev = |a: TilePos, b: TilePos| -> u32 { a.x.abs_diff(b.x).max(a.y.abs_diff(b.y)) };
    if chebyshev(start, goal) <= goal_tol {
        return true;
    }
    // Bounded greedy best-first search reusing generation-stamped scratch storage (`P2AH-014`).
    scratch.begin(snapshot.map_width, snapshot.map_height);
    if !scratch.mark_visited(start.x, start.y) {
        return false;
    }
    scratch
        .heap
        .push(Reverse((chebyshev(start, goal), start.x, start.y)));

    let mut expanded = 0_usize;
    while let Some(Reverse((_, cx, cy))) = scratch.heap.pop() {
        let cur = TilePos::new(cx, cy);
        if chebyshev(cur, goal) <= goal_tol {
            return true;
        }
        expanded = expanded.saturating_add(1);
        if expanded >= MAX_EXPANSIONS {
            break;
        }
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = cx + dx;
            let ny = cy + dy;
            if !scratch.mark_visited(nx, ny) {
                continue;
            }
            let next = TilePos::new(nx, ny);
            let blocked = blocked_sites.is_blocked(next) && chebyshev(next, goal) > goal_tol;
            if !blocked && is_tile_passable_for_retreat(snapshot, terrain, next, domain, over_cliff)
            {
                scratch.heap.push(Reverse((chebyshev(next, goal), nx, ny)));
            }
        }
    }
    false
}

/// Picks an unblocked, passable perimeter tile near `anchor` for non-Air retreats when the
/// structure's own center tile is blocked by its footprint (`P2AH-059`).
#[expect(
    clippy::too_many_arguments,
    reason = "verifies passable, unblocked, reachable perimeter tile around a friendly structure"
)]
fn structure_perimeter_retreat_pos(
    anchor: &UnitSnapshot,
    unit: &UnitSnapshot,
    tile_size: Fixed,
    snapshot: &WorldRenderSnapshot,
    terrain: Option<&CachedRetreatTerrain>,
    blocked_sites: &BlockedSiteBitset,
    scratch: &mut ReachabilityScratch,
    unit_tile: TilePos,
    over_cliff: bool,
) -> Vec2Fx {
    if unit.move_domain == MoveDomain::Air || (terrain.is_none() && snapshot.elevation.is_empty()) {
        return anchor.pos;
    }
    let anchor_tile = TilePos::from_world(anchor.pos, tile_size);
    if !blocked_sites.is_blocked(anchor_tile) {
        return anchor.pos;
    }
    let mut candidates: Vec<(u64, TilePos)> = Vec::new();
    for radius in 1_i32..=3 {
        candidates.clear();
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx.abs().max(dy.abs()) != radius {
                    continue;
                }
                let cand = TilePos::new(anchor_tile.x + dx, anchor_tile.y + dy);
                if blocked_sites.is_blocked(cand)
                    || !is_tile_passable_for_retreat(
                        snapshot,
                        terrain,
                        cand,
                        unit.move_domain,
                        over_cliff,
                    )
                {
                    continue;
                }
                let du_x = u64::from(cand.x.abs_diff(unit_tile.x));
                let du_y = u64::from(cand.y.abs_diff(unit_tile.y));
                let dist_sq = du_x.saturating_mul(du_x) + du_y.saturating_mul(du_y);
                candidates.push((dist_sq, cand));
            }
        }
        candidates.sort_by_key(|&(dist_sq, cand)| (dist_sq, cand.x, cand.y));
        for &(_, cand) in candidates.iter().take(16) {
            if is_retreat_tile_reachable(
                snapshot,
                terrain,
                blocked_sites,
                scratch,
                unit_tile,
                cand,
                unit.move_domain,
                over_cliff,
                0,
            ) {
                return cand.to_world_center(tile_size);
            }
        }
    }
    anchor.pos
}

/// Selects a domain-compatible, terrain-passable, reachable rear retreat anchor for `unit`:
/// 1. Prefers reachable friendly Command Center / non-turret rear structures compatible with
///    `unit.move_domain` outside immediate enemy fire (`> 16` tiles from any visible enemy).
/// 2. If every reachable structure is under fire, falls through to a reachable safe same-domain
///    ally (`> 16` tiles from enemies) or fans out away from the nearest visible enemy across
///    verified passable, unblocked, reachable tiles.
/// 3. Only falls back to an under-fire structure if no safe anchor or away-from-enemy tile exists
///    and that structure is strictly farther from enemies than `unit.pos`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "evaluates pre-ranked reachable structures, capped same-domain allies, and angled away-from-threat retreat tiles"
)]
fn find_friendly_safe_anchor(
    unit: &UnitSnapshot,
    nearest_enemy_pos: Option<Vec2Fx>,
    cur_enemy_dist_sq: u128,
    anchors: &PrecomputedRetreatAnchors<'_>,
    no_visible_enemies: bool,
    catalog: &RegistryCatalog,
    snapshot: &WorldRenderSnapshot,
    terrain: Option<&CachedRetreatTerrain>,
    blocked_sites: &BlockedSiteBitset,
    scratch: &mut ReachabilityScratch,
) -> Option<Vec2Fx> {
    let tile_size = if snapshot.tile_size > Fixed::ZERO {
        snapshot.tile_size
    } else {
        Fixed::ONE
    };
    let over_cliff = catalog.get(unit.unit_type).is_some_and(|e| e.over_cliff);
    let unit_tile = TilePos::from_world(unit.pos, tile_size);

    // 1. Probe pre-ranked domain-compatible safe rear structures first and stop on the first
    //    reachable one (`P2AH-014`, `P4AH-002`).
    for &(_, _, _, anchor) in &anchors.safe_structs {
        if !is_anchor_domain_compatible(unit.move_domain, anchor.move_domain) {
            continue;
        }
        if is_retreat_tile_reachable(
            snapshot,
            terrain,
            blocked_sites,
            scratch,
            unit_tile,
            TilePos::from_world(anchor.pos, tile_size),
            unit.move_domain,
            over_cliff,
            2,
        ) {
            return Some(structure_perimeter_retreat_pos(
                anchor,
                unit,
                tile_size,
                snapshot,
                terrain,
                blocked_sites,
                scratch,
                unit_tile,
                over_cliff,
            ));
        }
    }

    // 2. Fallback when no safe structure is reachable: probe up to `MAX_ALLY_BFS_PROBES` pre-ranked
    //    safe same-domain allies (`P2AH-014`, `P4AH-002`).
    for &(_, _, ally) in anchors.safe_allies_by_domain[domain_slot(unit.move_domain)]
        .iter()
        .filter(|&&(_, id, _)| id != unit.id)
        .take(MAX_ALLY_BFS_PROBES)
    {
        if is_retreat_tile_reachable(
            snapshot,
            terrain,
            blocked_sites,
            scratch,
            unit_tile,
            TilePos::from_world(ally.pos, tile_size),
            unit.move_domain,
            over_cliff,
            1,
        ) {
            return Some(ally.pos);
        }
    }

    // 3. Fan out away from the nearest visible enemy across verified passable & reachable tiles.
    if let Some(nearest_enemy_pos) = nearest_enemy_pos {
        // Direction rotations (cos, sin) in Q16.16: 0°, ±30°, ±60°, ±90°, ±120°
        const FAN_ROTATIONS: [(i32, i32); 9] = [
            (65_536, 0),        // 0°
            (56_756, 32_768),   // +30°
            (56_756, -32_768),  // -30°
            (32_768, 56_756),   // +60°
            (32_768, -56_756),  // -60°
            (0, 65_536),        // +90°
            (0, -65_536),       // -90°
            (-32_768, 56_756),  // +120°
            (-32_768, -56_756), // -120°
        ];
        let away = unit.pos - nearest_enemy_pos;
        let normalized = away.normalized_or_zero();
        let base_dir = if normalized == Vec2Fx::ZERO {
            Vec2Fx::new(-Fixed::ONE, Fixed::ZERO)
        } else {
            normalized
        };
        let min_bound = Fixed::from_int(2).saturating_mul(tile_size);
        let max_col = i16::try_from(snapshot.map_width.saturating_sub(2))
            .unwrap_or(i16::MAX)
            .max(2);
        let max_row = i16::try_from(snapshot.map_height.saturating_sub(2))
            .unwrap_or(i16::MAX)
            .max(2);
        let max_x = Fixed::from_int(max_col).saturating_mul(tile_size);
        let max_y = Fixed::from_int(max_row).saturating_mul(tile_size);

        let raw_dist_sq = |a: Vec2Fx, b: Vec2Fx| -> u128 {
            let delta_x = i128::from(a.x.to_raw()) - i128::from(b.x.to_raw());
            let delta_y = i128::from(a.y.to_raw()) - i128::from(b.y.to_raw());
            (delta_x * delta_x + delta_y * delta_y).unsigned_abs()
        };
        let cur_dist_sq = raw_dist_sq(unit.pos, nearest_enemy_pos);

        for dist_tiles in [12_i16, 10, 8, 6, 4, 2] {
            let retreat_dist = Fixed::from_int(dist_tiles).saturating_mul(tile_size);
            for (cos_raw, sin_raw) in FAN_ROTATIONS {
                let cos_fx = Fixed::from_raw(cos_raw);
                let sin_fx = Fixed::from_raw(sin_raw);
                let dir = Vec2Fx::new(
                    base_dir.x * cos_fx - base_dir.y * sin_fx,
                    base_dir.x * sin_fx + base_dir.y * cos_fx,
                );
                let raw_dest = unit.pos + dir * retreat_dist;
                let dest = Vec2Fx::new(
                    raw_dest.x.clamp(min_bound, max_x.max(min_bound)),
                    raw_dest.y.clamp(min_bound, max_y.max(min_bound)),
                );
                let dest_dist_sq = raw_dist_sq(dest, nearest_enemy_pos);
                let dest_tile = TilePos::from_world(dest, tile_size);
                if dest_tile != unit_tile
                    && dest_dist_sq > cur_dist_sq
                    && is_retreat_tile_reachable(
                        snapshot,
                        terrain,
                        blocked_sites,
                        scratch,
                        unit_tile,
                        dest_tile,
                        unit.move_domain,
                        over_cliff,
                        0,
                    )
                {
                    return Some(dest);
                }
            }
        }
    }

    // 4. Last resort: only fall back to a reachable under-fire structure if it is strictly
    //    farther from visible enemies than our current position (or when no enemies are visible).
    for &(Reverse(anchor_dist_sq), _, anchor) in &anchors.under_fire_structs {
        if !(no_visible_enemies || anchor_dist_sq > cur_enemy_dist_sq) {
            break;
        }
        if !is_anchor_domain_compatible(unit.move_domain, anchor.move_domain) {
            continue;
        }
        if is_retreat_tile_reachable(
            snapshot,
            terrain,
            blocked_sites,
            scratch,
            unit_tile,
            TilePos::from_world(anchor.pos, tile_size),
            unit.move_domain,
            over_cliff,
            2,
        ) {
            return Some(structure_perimeter_retreat_pos(
                anchor,
                unit,
                tile_size,
                snapshot,
                terrain,
                blocked_sites,
                scratch,
                unit_tile,
                over_cliff,
            ));
        }
    }

    // Never retreat to an unverified blind `(4, 4)` coordinate!
    None
}

#[cfg(test)]
mod role_tests {
    use super::*;

    #[test]
    fn retreat_honors_the_declared_headquarters_role() {
        let mut registry = rw_sim::default_cyberpunk_registry();
        let mut world = rw_sim::SimWorld::new(rw_types::MatchConfig::default()).unwrap();
        for (id, code, role) in [
            (
                rw_sim::unit_ids::COMMAND_CENTER,
                "mod:base",
                "command_center",
            ),
            (
                rw_sim::unit_ids::LAND_FACTORY,
                "other:command_center",
                "factory",
            ),
        ] {
            let proto = registry.units.iter_mut().find(|u| u.id == id).unwrap();
            proto.code_name = code.into();
            proto.traits.role = Some(role.into());
            world
                .spawn_unit(TeamId(0), id, Vec2Fx::from_ints(12, 16))
                .unwrap();
        }
        let catalog = RegistryCatalog::from_registry(&registry);
        let units = world.snapshot().units;
        assert_eq!(structure_retreat_role_tier(&units[0], &catalog), 0);
        assert_eq!(structure_retreat_role_tier(&units[1], &catalog), 1);
    }

    #[test]
    fn p3ah011_structure_perimeter_retreat_pos_checks_other_ring_tiles_when_closest_unreachable() {
        let mut map = rw_sim::MapData::flat_industrial(32, 32);
        // Build an impassable water wall at x = 14 from y = 0..20, with a land bridge at y = 21..31,
        // and place a 1-tile pocket at (13, 10) separated from the unit at (10, 10) ONLY by the
        // wall at x = 11..=12, wait — simpler: make a vertical water moat at x = 14 for all y,
        // EXCEPT open land at y = 14..18 so the east side of the Command Center at (16, 10) is
        // reachable while the west side at (14, 10) is blocked by water and (13, 10) is on the
        // west peninsula — wait: put the unit on the EAST at (20, 10) and block the closest
        // east-facing tile (17, 10) with an impassable cliff pocket, OR put a water pocket around
        // the closest tile (17, 10) so (17, 10) is passable land (an isolated 1-tile island in
        // water!) while (15, 10) on the opposite side of the CC at (16, 10) is reachable land!
        //
        // Layout around CC anchor (16, 10) (1x1 blocked in `blocked_sites`):
        // - Ring 1 closest tile to unit at (22, 10) is (17, 10) (dist_sq = 25).
        // - Surround (17, 10) on N/S/E with Water: (17, 9), (17, 11), (18, 10), and CC is at (16, 10).
        //   Thus (17, 10) is passable land, NOT blocked, closest to (22, 10), yet UNREACHABLE!
        // - Meanwhile (16, 9), (16, 11), (15, 10) on ring 1 are all reachable land around the moat!
        for &(wx, wy) in &[(17, 9), (17, 11), (18, 10)] {
            let _ = map.set_tile(TilePos::new(wx, wy), rw_types::TerrainKind::DeepWater);
        }
        let reg = Arc::new(rw_sim::default_cyberpunk_registry());
        let cfg = rw_types::MatchConfig::default_skirmish(3011, "p3ah011");
        let mut world = rw_sim::SimWorld::with_world(map.clone(), Arc::clone(&reg), 3011, 2, cfg);
        let cc = world
            .spawn_unit(
                TeamId(0),
                rw_sim::unit_ids::COMMAND_CENTER,
                TilePos::new(16, 10).to_world_center(map.tile_size),
            )
            .unwrap();
        let tank = world
            .spawn_unit(
                TeamId(0),
                rw_sim::unit_ids::TANK,
                TilePos::new(22, 10).to_world_center(map.tile_size),
            )
            .unwrap();
        let snap = world.snapshot();
        let anchor_snap = snap.units.iter().find(|u| u.id == cc).unwrap();
        let unit_snap = snap.units.iter().find(|u| u.id == tank).unwrap();

        let terrain = CachedRetreatTerrain::from_map(&map);
        let w = usize::from(snap.map_width);
        let h = usize::from(snap.map_height);
        let mut words = vec![0_u64; w.saturating_mul(h).div_ceil(64)];
        // Mark only the anchor tile (16, 10) as blocked so ring 1 contains both (17, 10)
        // (isolated land island, closest to tank) and (16, 9)/(16, 11)/(15, 10) (reachable).
        let anchor_idx = 10_usize * w + 16_usize;
        words[anchor_idx / 64] |= 1_u64 << (anchor_idx % 64);
        let blocked = BlockedSiteBitset {
            width: w,
            height: h,
            words,
        };
        let mut scratch = ReachabilityScratch::default();

        let retreat_pos = structure_perimeter_retreat_pos(
            anchor_snap,
            unit_snap,
            snap.tile_size,
            &snap,
            Some(&terrain),
            &blocked,
            &mut scratch,
            TilePos::new(22, 10),
            false,
        );
        let retreat_tile = TilePos::from_world(retreat_pos, snap.tile_size);
        assert_ne!(
            retreat_tile,
            TilePos::new(16, 10),
            "P3AH-011: must find a reachable ring-1 perimeter tile instead of falling back to blocked anchor"
        );
        assert_ne!(
            retreat_tile,
            TilePos::new(17, 10),
            "P3AH-011: unreachable closest tile (17, 10) must not be selected"
        );
        assert!(
            retreat_tile.x.abs_diff(16).max(retreat_tile.y.abs_diff(10)) == 1,
            "P3AH-011: expected a reachable ring-1 perimeter tile around (16, 10), got {retreat_tile:?}"
        );
        assert!(
            is_retreat_tile_reachable(
                &snap,
                Some(&terrain),
                &blocked,
                &mut scratch,
                TilePos::new(22, 10),
                retreat_tile,
                unit_snap.move_domain,
                false,
                0,
            ),
            "P3AH-011: selected perimeter tile {retreat_tile:?} must be reachable"
        );
    }
}
