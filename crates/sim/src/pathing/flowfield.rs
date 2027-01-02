//! Bounded-LRU multi-domain deterministic flowfield solver and cache.
//!
//! Each cached [`FlowField`] stores compact per-tile direction indices (`1 byte/tile`)
//! and smooth quantized unit steering vectors (`2 bytes/tile`), keeping 64 cached
//! flowfields under ~3 MB on 128x128 maps and ~12 MB on 256x256 maps.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::OnceLock;

use rw_types::{Fixed, MoveDomain, RoutePolicy, TeamId, TilePos, Vec2Fx};

use crate::fast_math::vec_normalized_or_zero;

use crate::pathing::danger_map::DangerMapStore;
use crate::pathing::{
    BASE_MOVE_COST, IMPASSABLE_COST, NEIGHBOR_VECS_8, NEIGHBORS_8, RETREAT_DANGER_WEIGHT,
    SAFE_FLANK_DANGER_WEIGHT, STAGE_ESCORT_DANGER_WEIGHT, TerrainGrid,
};

/// Sentinel direction value indicating the goal (or staging perimeter) tile.
pub const DIR_GOAL: u8 = 254;
/// Sentinel direction value indicating an unreachable or impassable tile.
pub const DIR_UNREACHABLE: u8 = 255;

/// Default maximum number of cached flowfields in [`FlowFieldCache`].
pub const DEFAULT_FLOWFIELD_CACHE_CAPACITY: usize = 64;

/// Maximum BFS radius used to locate a safe staging perimeter around a threatened goal.
const STAGE_PERIMETER_MAX_RADIUS: u16 = 32;

/// Maximum impassable tiles expanded while searching outward for a passable shoreline boundary
/// (prevents unbounded 68k+ tile ocean floods on 350x350 maps).
const MAX_IMPASSABLE_BFS_EXPANDED: usize = 16_384;

/// Additional Chebyshev rings scanned past the nearest passable shoreline tile so the coastal
/// distance gradient stays smooth without flooding the rest of an ocean.
const MAX_IMPASSABLE_EXTRA_DEPTH_AFTER_SEED: u16 = 6;

/// Deterministic cache key for a compiled flowfield.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct FlowFieldKey {
    /// Locomotion domain.
    pub domain: MoveDomain,
    /// Team whose danger map applies (`TeamId(0)` for team-independent [`RoutePolicy::Direct`]).
    pub team: TeamId,
    /// Target goal tile.
    pub goal: TilePos,
    /// Tactical routing policy.
    pub policy: RoutePolicy,
    /// Whether this flowfield allows climbing `MegastructureCliff` tiles (`elevation <= 4`).
    pub over_cliff: bool,
}

impl FlowFieldKey {
    /// Builds a normalized cache key (collapsing [`RoutePolicy::Direct`] across teams).
    #[must_use]
    pub const fn normalized(
        domain: MoveDomain,
        team: TeamId,
        goal: TilePos,
        policy: RoutePolicy,
    ) -> Self {
        Self::normalized_ext(domain, team, goal, policy, false)
    }

    /// Builds a normalized cache key with explicit `over_cliff` spider traversal flag.
    #[must_use]
    pub const fn normalized_ext(
        domain: MoveDomain,
        team: TeamId,
        goal: TilePos,
        policy: RoutePolicy,
        over_cliff: bool,
    ) -> Self {
        let normalized_policy = if policy.is_direct() {
            RoutePolicy::Direct
        } else {
            policy
        };
        let key_team = match normalized_policy {
            RoutePolicy::Direct | RoutePolicy::ForcedDirect => TeamId(0),
            RoutePolicy::SafeFlank
            | RoutePolicy::StageEscort
            | RoutePolicy::HoldSafe
            | RoutePolicy::Retreat => team,
        };
        let eff_over_cliff = match domain {
            MoveDomain::Air | MoveDomain::Naval => false,
            MoveDomain::Land | MoveDomain::Hover | MoveDomain::Amphibious => over_cliff,
        };
        Self {
            domain,
            team: key_team,
            goal,
            policy: normalized_policy,
            over_cliff: eff_over_cliff,
        }
    }
}

/// Shared first-quadrant lookup table mapping quantized flow vectors `(ax, ay) in 0..=127`
/// to exact `(sample_unit_dir, sample_renorm_unit_dir)` pairs (`256 KiB` total across the
/// process, zero per-tile memory overhead on [`FlowField`]).
fn flow_unit_dir_lut() -> &'static [(Vec2Fx, Vec2Fx)] {
    static LUT: OnceLock<Box<[(Vec2Fx, Vec2Fx)]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![(Vec2Fx::ZERO, Vec2Fx::ZERO); 128 * 128];
        for ax in 0_i32..128 {
            for ay in 0_i32..128 {
                if ax == 0 && ay == 0 {
                    continue;
                }
                let udir = vec_normalized_or_zero(Vec2Fx::new(
                    Fixed::from_raw(ax << 9),
                    Fixed::from_raw(ay << 9),
                ));
                let rdir = vec_normalized_or_zero(udir);
                let idx = usize::try_from(ax).unwrap_or(0) * 128 + usize::try_from(ay).unwrap_or(0);
                table[idx] = (udir, rdir);
            }
        }
        table.into_boxed_slice()
    })
}

#[inline]
fn restore_quadrant_sign(v: Vec2Fx, neg_x: bool, neg_y: bool) -> Vec2Fx {
    Vec2Fx::new(
        if neg_x {
            Fixed::from_raw(v.x.to_raw().wrapping_neg())
        } else {
            v.x
        },
        if neg_y {
            Fixed::from_raw(v.y.to_raw().wrapping_neg())
        } else {
            v.y
        },
    )
}

#[inline]
fn lookup_quantized_flow_pair(v: [i8; 2]) -> (Vec2Fx, Vec2Fx) {
    if v == [0, 0] {
        return (Vec2Fx::ZERO, Vec2Fx::ZERO);
    }
    let ax = v[0].unsigned_abs();
    let ay = v[1].unsigned_abs();
    if ax < 128 && ay < 128 {
        let (udir, rdir) = flow_unit_dir_lut()[usize::from(ax) * 128 + usize::from(ay)];
        let neg_x = v[0] < 0;
        let neg_y = v[1] < 0;
        (
            restore_quadrant_sign(udir, neg_x, neg_y),
            restore_quadrant_sign(rdir, neg_x, neg_y),
        )
    } else {
        let udir = vec_normalized_or_zero(Vec2Fx::new(
            Fixed::from_raw(i32::from(v[0]) << 9),
            Fixed::from_raw(i32::from(v[1]) << 9),
        ));
        (udir, vec_normalized_or_zero(udir))
    }
}

/// Compiled flowfield storing compact per-tile direction bytes (`1 byte/tile`) and smooth
/// quantized steering vectors (`2 bytes/tile`), with zero-sqrt `O(1)` normalized sampling
/// backed by a shared process-wide quadrant LUT.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlowField {
    width: usize,
    height: usize,
    dirs: Vec<u8>,
    flow_xy: Vec<[i8; 2]>,
}

impl FlowField {
    /// Returns the discrete direction byte (`0..8`, [`DIR_GOAL`], or [`DIR_UNREACHABLE`]).
    #[must_use]
    pub fn dir_at(&self, idx: usize) -> u8 {
        self.dirs.get(idx).copied().unwrap_or(DIR_UNREACHABLE)
    }

    /// Returns the smooth quantized steering vector (`[-127, 127]`) at flat `idx`.
    #[must_use]
    pub fn flow_vec_at(&self, idx: usize) -> [i8; 2] {
        self.flow_xy.get(idx).copied().unwrap_or([0, 0])
    }

    /// Samples a normalized `Q16.16` direction vector at flat `idx` (zero if goal or unreachable).
    #[inline]
    #[must_use]
    pub fn sample_unit_dir(&self, idx: usize) -> Vec2Fx {
        lookup_quantized_flow_pair(self.flow_vec_at(idx)).0
    }

    /// Samples `vec_normalized_or_zero(sample_unit_dir(idx))` in `O(1)` without runtime `isqrt`.
    #[inline]
    #[must_use]
    pub(crate) fn sample_renorm_unit_dir(&self, idx: usize) -> Vec2Fx {
        lookup_quantized_flow_pair(self.flow_vec_at(idx)).1
    }

    /// Returns the next tile along the discrete flowfield from `idx`, if reachable and not at goal.
    #[must_use]
    pub fn next_idx(&self, idx: usize) -> Option<usize> {
        let dir = self.dir_at(idx);
        if dir >= 8 || self.width == 0 {
            return None;
        }
        let x = i32::try_from(idx % self.width).ok()?;
        let y = i32::try_from(idx / self.width).ok()?;
        let (dx, dy, _) = *NEIGHBORS_8.get(usize::from(dir))?;
        let nx = usize::try_from(x.checked_add(dx)?).ok()?;
        let ny = usize::try_from(y.checked_add(dy)?).ok()?;
        if nx >= self.width || ny >= self.height {
            return None;
        }
        ny.checked_mul(self.width)?.checked_add(nx)
    }
}

/// Reusable scratch buffers for flowfield Dijkstra so generation allocates zero temporary heaps.
#[derive(Clone, Debug)]
pub struct FlowFieldScratch {
    dist: Vec<u32>,
    heap: BinaryHeap<Reverse<(u32, u32)>>,
    dial_buckets: Vec<Vec<u32>>,
    bfs_queue: VecDeque<(usize, u16)>,
    escape_queue: VecDeque<(usize, u8, u16)>,
    boundary_seeds: Vec<usize>,
    bfs_seen: Vec<u32>,
    bfs_gen: u32,
}

const DIAL_BUCKET_COUNT: usize = 32;
const DIAL_BUCKET_MASK: usize = DIAL_BUCKET_COUNT - 1;

impl FlowFieldScratch {
    /// Allocates scratch arrays sized for `tile_count` tiles.
    #[must_use]
    pub fn new(tile_count: usize) -> Self {
        Self {
            dist: vec![u32::MAX; tile_count],
            heap: BinaryHeap::new(),
            dial_buckets: vec![Vec::new(); DIAL_BUCKET_COUNT],
            bfs_queue: VecDeque::new(),
            escape_queue: VecDeque::new(),
            boundary_seeds: Vec::new(),
            bfs_seen: vec![0; tile_count],
            bfs_gen: 0,
        }
    }

    fn next_bfs_gen(&mut self) -> u32 {
        self.bfs_gen = self.bfs_gen.wrapping_add(1);
        if self.bfs_gen == 0 {
            self.bfs_seen.fill(0);
            self.bfs_gen = 1;
        }
        self.bfs_gen
    }
}

#[derive(Clone, Debug)]
struct CacheEntry {
    field: FlowField,
    last_used: u64,
}

/// Deterministic bounded-LRU cache of compiled [`FlowField`]s backed by compact flat arrays.
///
/// Parallel `keys` (`<= 64` entries, ~1 KB in L1 cache) give sub-10ns squad flowfield hits
/// instead of repeated `BTreeMap` pointer chases while preserving exact deterministic LRU eviction.
#[derive(Clone, Debug)]
pub struct FlowFieldCache {
    max_entries: usize,
    lru_clock: u64,
    recent_pos: [usize; 4],
    recent_len: usize,
    keys: Vec<FlowFieldKey>,
    entries: Vec<CacheEntry>,
    recycled: Vec<FlowField>,
}

const MAX_RECYCLED_FLOWFIELDS: usize = 16;

impl FlowFieldCache {
    /// Creates a bounded LRU cache holding at most `max_entries` compiled flowfields.
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            max_entries: cap,
            lru_clock: 0,
            recent_pos: [0; 4],
            recent_len: 0,
            keys: Vec::with_capacity(cap.min(64)),
            entries: Vec::with_capacity(cap.min(64)),
            recycled: Vec::with_capacity(MAX_RECYCLED_FLOWFIELDS),
        }
    }

    fn recycle_entry(&mut self, entry: CacheEntry) {
        if self.recycled.len() < MAX_RECYCLED_FLOWFIELDS {
            self.recycled.push(entry.field);
        }
    }

    /// Number of currently cached flowfields (`<= capacity()`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the cache has no stored flowfields.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Configured maximum entry capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.max_entries
    }

    /// Invalidates all danger-weighted cached flowfields belonging to `team`.
    ///
    /// Team-independent [`RoutePolicy::Direct`] entries are preserved.
    pub fn invalidate_team_danger_entries(&mut self, team: TeamId) {
        self.recent_len = 0;
        let mut idx = 0;
        while idx < self.keys.len() {
            let key = self.keys[idx];
            if key.policy != RoutePolicy::Direct && key.team == team {
                let _ = self.keys.swap_remove(idx);
                let removed = self.entries.swap_remove(idx);
                self.recycle_entry(removed);
            } else {
                idx += 1;
            }
        }
    }

    /// Invalidates all danger-weighted cached flowfields across every team (`P2CM-020`).
    ///
    /// Team-independent [`RoutePolicy::Direct`] entries are preserved.
    pub fn invalidate_all_danger_entries(&mut self) {
        self.recent_len = 0;
        let mut idx = 0;
        while idx < self.keys.len() {
            if self.keys[idx].policy == RoutePolicy::Direct {
                idx += 1;
            } else {
                let _ = self.keys.swap_remove(idx);
                let removed = self.entries.swap_remove(idx);
                self.recycle_entry(removed);
            }
        }
    }

    /// Invalidates all non-Air cached flowfields when dynamic building obstacles change.
    ///
    /// Air flowfields ignore ground structures and remain cached.
    pub fn invalidate_non_air_entries(&mut self) {
        self.recent_len = 0;
        let mut idx = 0;
        while idx < self.keys.len() {
            if self.keys[idx].domain == MoveDomain::Air {
                idx += 1;
            } else {
                let _ = self.keys.swap_remove(idx);
                let removed = self.entries.swap_remove(idx);
                self.recycle_entry(removed);
            }
        }
    }

    /// Looks up a cached flowfield without modifying LRU timestamps.
    #[must_use]
    pub fn peek(&self, key: &FlowFieldKey) -> Option<&FlowField> {
        let pos = self.keys.iter().position(|k| k == key)?;
        self.entries.get(pos).map(|entry| &entry.field)
    }

    #[inline]
    fn record_recent(&mut self, pos: usize) {
        let len = self.recent_len.min(4);
        for i in 0..len {
            if self.recent_pos[i] == pos {
                if i > 0 {
                    self.recent_pos.copy_within(0..i, 1);
                    self.recent_pos[0] = pos;
                }
                return;
            }
        }
        let shift = len.min(3);
        if shift > 0 {
            self.recent_pos.copy_within(0..shift, 1);
        }
        self.recent_pos[0] = pos;
        self.recent_len = (len + 1).min(4);
    }

    /// Returns a cached flowfield (refreshing its LRU clock) or builds and caches it.
    pub(crate) fn get_or_build(
        &mut self,
        key: FlowFieldKey,
        grid: &TerrainGrid,
        danger: &DangerMapStore,
        scratch: &mut FlowFieldScratch,
    ) -> &FlowField {
        self.lru_clock = self.lru_clock.saturating_add(1);
        let stamp = self.lru_clock;
        let mut hit = None;
        for &rp in &self.recent_pos[..self.recent_len] {
            if self.keys.get(rp).copied() == Some(key) {
                hit = Some(rp);
                break;
            }
        }
        let pos = if let Some(rp) = hit {
            rp
        } else if let Some(found) = self.keys.iter().position(|k| *k == key) {
            self.record_recent(found);
            found
        } else {
            let reuse = if self.entries.len() >= self.max_entries {
                self.evict_oldest().map(|e| e.field)
            } else {
                self.recycled.pop()
            };
            let field = build_flowfield_into(grid, danger, key, scratch, reuse);
            let inserted = self.insert_with_eviction(key, field, stamp);
            self.record_recent(inserted);
            inserted
        };
        let entry = &mut self.entries[pos];
        entry.last_used = stamp;
        &entry.field
    }

    fn evict_oldest(&mut self) -> Option<CacheEntry> {
        self.recent_len = 0;
        let oldest = self
            .keys
            .iter()
            .zip(self.entries.iter())
            .enumerate()
            .min_by_key(|(_, (k, entry))| (entry.last_used, *k))
            .map(|(idx, _)| idx)?;
        let _ = self.keys.swap_remove(oldest);
        Some(self.entries.swap_remove(oldest))
    }

    fn insert_with_eviction(&mut self, key: FlowFieldKey, field: FlowField, stamp: u64) -> usize {
        self.recent_len = 0;
        while self.entries.len() >= self.max_entries {
            if let Some(removed) = self.evict_oldest() {
                self.recycle_entry(removed);
            } else {
                break;
            }
        }
        let pos = self.keys.len();
        self.keys.push(key);
        self.entries.push(CacheEntry {
            field,
            last_used: stamp,
        });
        pos
    }
}

/// Builds a complete deterministic [`FlowField`] via reverse Dijkstra from `key.goal`
/// (or from the safe staging perimeter for [`RoutePolicy::StageEscort`] when `goal` is threatened),
/// reusing buffers from `reuse` when supplied (`P2CM-025`).
#[must_use]
fn build_flowfield_into(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    key: FlowFieldKey,
    scratch: &mut FlowFieldScratch,
    reuse: Option<FlowField>,
) -> FlowField {
    let total = grid.tile_count();
    let (mut dirs, mut flow_xy) = match reuse {
        Some(mut prev) => {
            if prev.dirs.len() == total {
                prev.dirs.fill(DIR_UNREACHABLE);
            } else {
                prev.dirs.clear();
                prev.dirs.resize(total, DIR_UNREACHABLE);
            }
            if prev.flow_xy.len() == total {
                prev.flow_xy.fill([0_i8; 2]);
            } else {
                prev.flow_xy.clear();
                prev.flow_xy.resize(total, [0_i8; 2]);
            }
            (prev.dirs, prev.flow_xy)
        }
        None => (vec![DIR_UNREACHABLE; total], vec![[0_i8; 2]; total]),
    };

    let Some(goal_idx) = grid.tile_index(key.goal) else {
        return FlowField {
            width: grid.width,
            height: grid.height,
            dirs,
            flow_xy,
        };
    };

    if scratch.dist.len() == total {
        scratch.dist.fill(u32::MAX);
    } else {
        scratch.dist.resize(total, u32::MAX);
    }
    scratch.heap.clear();

    if !grid.is_passable_idx_ext(goal_idx, key.domain, key.over_cliff) {
        if !seed_impassable_goal_boundary(grid, danger, key, goal_idx, scratch) {
            return FlowField {
                width: grid.width,
                height: grid.height,
                dirs,
                flow_xy,
            };
        }
        if key.policy == RoutePolicy::StageEscort {
            let all_boundary_threatened = !scratch.boundary_seeds.is_empty()
                && scratch.boundary_seeds.iter().all(|&bidx| {
                    danger.threat_at_idx(key.team, bidx, key.domain, grid.terrain_at_idx(bidx)) > 0
                });
            if all_boundary_threatened {
                for &bidx in &scratch.boundary_seeds {
                    if let Some(slot) = scratch.dist.get_mut(bidx) {
                        *slot = u32::MAX;
                    }
                }
                scratch.heap.clear();
                let seeded = seed_stage_escort_perimeter_from_seeds(
                    grid,
                    danger,
                    key.team,
                    key.domain,
                    key.over_cliff,
                    scratch,
                    &mut dirs,
                );
                if !seeded {
                    let _ = seed_impassable_goal_boundary(grid, danger, key, goal_idx, scratch);
                }
            }
        }
        run_reverse_dijkstra(grid, danger, key, scratch);
        extract_flow_vectors(grid, danger, key, &scratch.dist, &mut dirs, &mut flow_xy);
        for (idx, dslot) in dirs.iter_mut().enumerate() {
            if *dslot == DIR_UNREACHABLE
                && scratch.dist.get(idx).copied().unwrap_or(u32::MAX) != u32::MAX
            {
                *dslot = DIR_GOAL;
                if let Some(v) = flow_xy.get_mut(idx) {
                    *v = [0, 0];
                }
            }
        }
        return FlowField {
            width: grid.width,
            height: grid.height,
            dirs,
            flow_xy,
        };
    }

    seed_flowfield_goals(grid, danger, key, goal_idx, scratch, &mut dirs);
    run_reverse_dijkstra(grid, danger, key, scratch);
    extract_flow_vectors(grid, danger, key, &scratch.dist, &mut dirs, &mut flow_xy);

    FlowField {
        width: grid.width,
        height: grid.height,
        dirs,
        flow_xy,
    }
}

/// Seeds the passable shoreline / edge boundary surrounding an impassable `goal_idx` with
/// Euclidean distance-weighted Dijkstra costs so cross-domain orders (e.g., land builders
/// constructing coastal sea factories or warships attacking coastal HQs) approach the nearest
/// reachable passable tile on their connected component instead of freezing!
fn seed_impassable_goal_boundary(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    key: FlowFieldKey,
    goal_idx: usize,
    scratch: &mut FlowFieldScratch,
) -> bool {
    let w = grid.width;
    let h = grid.height;
    let gx = goal_idx % w;
    let gy = goal_idx / w;
    let epoch = scratch.next_bfs_gen();
    scratch.bfs_queue.clear();
    scratch.boundary_seeds.clear();

    if let Some(seen) = scratch.bfs_seen.get_mut(goal_idx) {
        *seen = epoch;
    }
    scratch.bfs_queue.push_back((goal_idx, 0));

    let mut seeded = false;
    let mut first_seed_depth: Option<u16> = None;
    let mut expanded: usize = 0;
    let danger_weight = policy_danger_weight(key.policy);

    while let Some((cur, depth)) = scratch.bfs_queue.pop_front() {
        if let Some(sd) = first_seed_depth
            && depth > sd.saturating_add(MAX_IMPASSABLE_EXTRA_DEPTH_AFTER_SEED)
        {
            break;
        }
        if expanded >= MAX_IMPASSABLE_BFS_EXPANDED {
            break;
        }
        expanded = expanded.saturating_add(1);
        let cx = cur % w;
        let cy = cur / w;

        for &(dx, dy, _) in &NEIGHBORS_8 {
            let Some((nx, ny)) = offset_coords(cx, cy, dx, dy, w, h) else {
                continue;
            };
            let nidx = ny * w + nx;
            if scratch.bfs_seen.get(nidx).copied().unwrap_or(0) == epoch {
                continue;
            }
            if let Some(seen) = scratch.bfs_seen.get_mut(nidx) {
                *seen = epoch;
            }
            if grid.is_passable_idx_ext(nidx, key.domain, key.over_cliff) {
                let adx = u64::try_from(nx.abs_diff(gx)).unwrap_or(0);
                let ady = u64::try_from(ny.abs_diff(gy)).unwrap_or(0);
                let dist_q4 = adx
                    .saturating_mul(adx)
                    .saturating_add(ady.saturating_mul(ady))
                    .saturating_mul(256)
                    .isqrt();
                let mut seed_cost = u32::try_from(dist_q4.saturating_mul(3))
                    .unwrap_or(u32::MAX / 4)
                    .max(1);
                if danger_weight > 0 {
                    let ter = grid.terrain_at_idx(nidx);
                    let threat = u32::from(danger.threat_at_idx(key.team, nidx, key.domain, ter));
                    seed_cost = seed_cost.saturating_add(threat.saturating_mul(danger_weight));
                }
                if let Some(slot) = scratch.dist.get_mut(nidx)
                    && seed_cost < *slot
                {
                    *slot = seed_cost;
                    if let Ok(n_u32) = u32::try_from(nidx) {
                        scratch.heap.push(Reverse((seed_cost, n_u32)));
                    }
                    scratch.boundary_seeds.push(nidx);
                    seeded = true;
                    if first_seed_depth.is_none() {
                        first_seed_depth = Some(depth);
                    }
                }
            } else {
                scratch.bfs_queue.push_back((nidx, depth.saturating_add(1)));
            }
        }
    }

    seeded
}

fn seed_flowfield_goals(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    key: FlowFieldKey,
    goal_idx: usize,
    scratch: &mut FlowFieldScratch,
    dirs: &mut [u8],
) {
    let mut seeded_perimeter = false;
    if key.policy == RoutePolicy::StageEscort {
        let goal_terrain = grid.terrain_at_idx(goal_idx);
        let goal_threat = danger.threat_at_idx(key.team, goal_idx, key.domain, goal_terrain);
        if goal_threat > 0 {
            scratch.boundary_seeds.clear();
            scratch.boundary_seeds.push(goal_idx);
            seeded_perimeter = seed_stage_escort_perimeter_from_seeds(
                grid,
                danger,
                key.team,
                key.domain,
                key.over_cliff,
                scratch,
                dirs,
            );
        }
    }

    if !seeded_perimeter {
        if let Some(slot) = scratch.dist.get_mut(goal_idx) {
            *slot = 0;
        }
        if let Some(dslot) = dirs.get_mut(goal_idx) {
            *dslot = DIR_GOAL;
        }
        if let Ok(goal_u32) = u32::try_from(goal_idx) {
            scratch.heap.push(Reverse((0, goal_u32)));
        }
    }
}

fn run_reverse_dijkstra(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    key: FlowFieldKey,
    scratch: &mut FlowFieldScratch,
) {
    let danger_weight = policy_danger_weight(key.policy);
    // O(V) Dial's circular bucket queue for Direct flowfields when every step cost is < 32
    // (10 cardinal / 14 diagonal on standard terrain + small extra_move_cost <= 16).
    // Produces a 100% bit-identical `scratch.dist` table with 3-4x lower overhead than BinaryHeap.
    if danger_weight == 0 && (key.domain == MoveDomain::Air || grid.max_extra_move_cost <= 16) {
        run_reverse_dijkstra_dial(grid, key, scratch);
        return;
    }
    let w = grid.width;
    let h = grid.height;

    while let Some(Reverse((cur_dist, v_u32))) = scratch.heap.pop() {
        let v = v_u32 as usize;
        let recorded = scratch.dist.get(v).copied().unwrap_or(u32::MAX);
        if cur_dist > recorded {
            continue;
        }

        let vx = v % w;
        let vy = v / w;
        let v_terrain = grid.terrain_at_idx(v);
        let v_cardinal_cost = grid.step_move_cost_ext(v, key.domain, key.over_cliff, false);
        let v_diag_cost = grid.step_move_cost_ext(v, key.domain, key.over_cliff, true);
        let v_danger_cost = if danger_weight > 0 {
            u32::from(danger.threat_at_idx(key.team, v, key.domain, v_terrain))
                .saturating_mul(danger_weight)
        } else {
            0
        };

        for &(dx, dy, is_diag) in &NEIGHBORS_8 {
            let Some((ux, uy)) = offset_coords(vx, vy, dx, dy, w, h) else {
                continue;
            };
            let u = uy * w + ux;
            if !grid.is_passable_idx_ext(u, key.domain, key.over_cliff) {
                continue;
            }
            if is_diag && key.domain != MoveDomain::Air {
                let c1 = vy * w + ux;
                let c2 = uy * w + vx;
                if !grid.is_passable_idx_ext(c1, key.domain, key.over_cliff)
                    || !grid.is_passable_idx_ext(c2, key.domain, key.over_cliff)
                {
                    continue;
                }
            }

            let terrain_step = if is_diag {
                v_diag_cost
            } else {
                v_cardinal_cost
            };
            let next_dist = cur_dist
                .saturating_add(terrain_step)
                .saturating_add(v_danger_cost)
                .min(u32::MAX - 1);

            let u_dist = scratch.dist.get(u).copied().unwrap_or(u32::MAX);
            if next_dist < u_dist {
                if let Some(slot) = scratch.dist.get_mut(u) {
                    *slot = next_dist;
                }
                if let Ok(u_u32) = u32::try_from(u) {
                    scratch.heap.push(Reverse((next_dist, u_u32)));
                }
            }
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "O(V) Dial circular-bucket Dijkstra for zero-danger flowfields with lazy multi-source seed injection"
)]
fn run_reverse_dijkstra_dial(
    grid: &TerrainGrid,
    key: FlowFieldKey,
    scratch: &mut FlowFieldScratch,
) {
    for b in &mut scratch.dial_buckets {
        b.clear();
    }
    let Some(&Reverse((mut cur_dist, _))) = scratch.heap.peek() else {
        return;
    };
    let mut remaining: usize = 0;
    while let Some(&Reverse((d, _))) = scratch.heap.peek() {
        if d > cur_dist {
            break;
        }
        if let Some(Reverse((sd, v_u32))) = scratch.heap.pop()
            && sd <= scratch.dist[v_u32 as usize]
        {
            scratch.dial_buckets[(sd as usize) & DIAL_BUCKET_MASK].push(v_u32);
            remaining += 1;
        }
    }
    if remaining == 0 && scratch.heap.is_empty() {
        return;
    }

    let w = grid.width;
    let h = grid.height;
    let total = w.saturating_mul(h);
    let w_pow2_mask = w.is_power_of_two().then(|| w - 1);
    let is_air = key.domain == MoveDomain::Air;
    let uniform_step = is_air || grid.max_extra_move_cost == 0;
    let pass_bit = super::domain_pass_bit(key.domain, key.over_cliff);
    let pass_mask = &grid.passable_mask;
    let extra_costs = &grid.extra_move_cost;
    let dist = &mut scratch.dist;
    let buckets = &mut scratch.dial_buckets;
    let pending_seeds = &mut scratch.heap;

    while remaining > 0 || !pending_seeds.is_empty() {
        if remaining == 0 {
            let Some(&Reverse((next_d, _))) = pending_seeds.peek() else {
                break;
            };
            cur_dist = next_d;
            while let Some(&Reverse((d, _))) = pending_seeds.peek() {
                if d > cur_dist {
                    break;
                }
                if let Some(Reverse((sd, v_u32))) = pending_seeds.pop()
                    && sd <= dist[v_u32 as usize]
                {
                    buckets[(sd as usize) & DIAL_BUCKET_MASK].push(v_u32);
                    remaining += 1;
                }
            }
            if remaining == 0 {
                continue;
            }
        }
        // Inject any deferred multi-source seeds whose initial distance matches `cur_dist`
        // so active bucket entries never wrap across the 32-bucket horizon.
        if !pending_seeds.is_empty() {
            while let Some(&Reverse((d, _))) = pending_seeds.peek() {
                if d > cur_dist {
                    break;
                }
                if let Some(Reverse((sd, v_u32))) = pending_seeds.pop()
                    && sd <= dist[v_u32 as usize]
                {
                    buckets[(sd as usize) & DIAL_BUCKET_MASK].push(v_u32);
                    remaining += 1;
                }
            }
        }
        let bucket_idx = (cur_dist as usize) & DIAL_BUCKET_MASK;
        let Some(v_u32) = buckets[bucket_idx].pop() else {
            cur_dist = cur_dist.saturating_add(1);
            continue;
        };
        remaining -= 1;
        let v = v_u32 as usize;
        if cur_dist > dist[v] {
            continue;
        }

        let (v_cardinal_cost, v_diag_cost) = if uniform_step {
            (10_u32, 14_u32)
        } else {
            let ex = extra_costs[v];
            let extra_u32 = if ex > 0 {
                u32::from(ex.cast_unsigned())
            } else {
                0
            };
            (10_u32 + extra_u32, 14_u32 + extra_u32)
        };
        let vx = if let Some(mask) = w_pow2_mask {
            v & mask
        } else {
            v % w
        };
        let has_left = vx > 0;
        let has_right = vx + 1 < w;
        let has_up = v >= w;
        let has_down = v + w < total;

        let card_dist = cur_dist.saturating_add(v_cardinal_cost).min(u32::MAX - 1);
        let diag_dist = cur_dist.saturating_add(v_diag_cost).min(u32::MAX - 1);
        let card_b = (card_dist as usize) & DIAL_BUCKET_MASK;
        let diag_b = (diag_dist as usize) & DIAL_BUCKET_MASK;

        let p_left = has_left && (is_air || (pass_mask[v - 1] & pass_bit) != 0);
        let p_right = has_right && (is_air || (pass_mask[v + 1] & pass_bit) != 0);
        let p_up = has_up && (is_air || (pass_mask[v - w] & pass_bit) != 0);
        let p_down = has_down && (is_air || (pass_mask[v + w] & pass_bit) != 0);

        if p_right {
            let u = v + 1;
            if card_dist < dist[u] {
                dist[u] = card_dist;
                if let Ok(u_u32) = u32::try_from(u) {
                    buckets[card_b].push(u_u32);
                    remaining += 1;
                }
            }
        }
        if p_left {
            let u = v - 1;
            if card_dist < dist[u] {
                dist[u] = card_dist;
                if let Ok(u_u32) = u32::try_from(u) {
                    buckets[card_b].push(u_u32);
                    remaining += 1;
                }
            }
        }
        if p_down {
            let u = v + w;
            if card_dist < dist[u] {
                dist[u] = card_dist;
                if let Ok(u_u32) = u32::try_from(u) {
                    buckets[card_b].push(u_u32);
                    remaining += 1;
                }
            }
        }
        if p_up {
            let u = v - w;
            if card_dist < dist[u] {
                dist[u] = card_dist;
                if let Ok(u_u32) = u32::try_from(u) {
                    buckets[card_b].push(u_u32);
                    remaining += 1;
                }
            }
        }

        if has_right && has_down && (is_air || (p_right && p_down)) {
            let u = v + w + 1;
            if (is_air || (pass_mask[u] & pass_bit) != 0) && diag_dist < dist[u] {
                dist[u] = diag_dist;
                if let Ok(u_u32) = u32::try_from(u) {
                    buckets[diag_b].push(u_u32);
                    remaining += 1;
                }
            }
        }
        if has_left && has_down && (is_air || (p_left && p_down)) {
            let u = v + w - 1;
            if (is_air || (pass_mask[u] & pass_bit) != 0) && diag_dist < dist[u] {
                dist[u] = diag_dist;
                if let Ok(u_u32) = u32::try_from(u) {
                    buckets[diag_b].push(u_u32);
                    remaining += 1;
                }
            }
        }
        if has_right && has_up && (is_air || (p_right && p_up)) {
            let u = v - w + 1;
            if (is_air || (pass_mask[u] & pass_bit) != 0) && diag_dist < dist[u] {
                dist[u] = diag_dist;
                if let Ok(u_u32) = u32::try_from(u) {
                    buckets[diag_b].push(u_u32);
                    remaining += 1;
                }
            }
        }
        if has_left && has_up && (is_air || (p_left && p_up)) {
            let u = v - w - 1;
            if (is_air || (pass_mask[u] & pass_bit) != 0) && diag_dist < dist[u] {
                dist[u] = diag_dist;
                if let Ok(u_u32) = u32::try_from(u) {
                    buckets[diag_b].push(u_u32);
                    remaining += 1;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn seed_stage_escort_perimeter_from_seeds(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    team: TeamId,
    domain: MoveDomain,
    over_cliff: bool,
    scratch: &mut FlowFieldScratch,
    dirs: &mut [u8],
) -> bool {
    let w = grid.width;
    let h = grid.height;
    let epoch = scratch.next_bfs_gen();
    scratch.bfs_queue.clear();

    for &seed_idx in &scratch.boundary_seeds {
        if scratch.bfs_seen.get(seed_idx).copied().unwrap_or(0) == epoch {
            continue;
        }
        if let Some(seen) = scratch.bfs_seen.get_mut(seed_idx) {
            *seen = epoch;
        }
        scratch.bfs_queue.push_back((seed_idx, 0));
    }

    let mut seeded = false;

    // P2CM-048: Do not globally latch `min_safe_depth` across disconnected boundary seeds;
    // safe tiles stop expanding (`continue`), so each island discovers its own perimeter up
    // to `STAGE_PERIMETER_MAX_RADIUS` without stranding farther landmasses.
    while let Some((cur, depth)) = scratch.bfs_queue.pop_front() {
        if depth > STAGE_PERIMETER_MAX_RADIUS {
            continue;
        }

        let terrain = grid.terrain_at_idx(cur);
        let threat = danger.threat_at_idx(team, cur, domain, terrain);
        if threat == 0 {
            if let Some(slot) = scratch.dist.get_mut(cur) {
                *slot = 0;
            }
            if let Some(dslot) = dirs.get_mut(cur) {
                *dslot = DIR_GOAL;
            }
            if let Ok(cur_u32) = u32::try_from(cur) {
                scratch.heap.push(Reverse((0, cur_u32)));
            }
            seeded = true;
            continue;
        }

        let cx = cur % w;
        let cy = cur / w;
        for &(dx, dy, is_diag) in &NEIGHBORS_8 {
            if is_diag {
                continue;
            }
            let Some((nx, ny)) = offset_coords(cx, cy, dx, dy, w, h) else {
                continue;
            };
            let nidx = ny * w + nx;
            if scratch.bfs_seen.get(nidx).copied().unwrap_or(0) == epoch {
                continue;
            }
            if !grid.is_passable_idx_ext(nidx, domain, over_cliff) {
                continue;
            }
            if let Some(seen) = scratch.bfs_seen.get_mut(nidx) {
                *seen = epoch;
            }
            scratch.bfs_queue.push_back((nidx, depth.saturating_add(1)));
        }
    }

    seeded
}

/// Precomputed exact `((ax * 127) / isqrt(ax^2 + ay^2), (ay * 127) / isqrt(ax^2 + ay^2))`
/// lookup table for uniform-cost smooth gradients (`|gx|, |gy| <= 28`), avoiding per-tile
/// `isqrt()` and 64-bit divisions on 100% of uniform-cost tiles.
const SMOOTH_GRAD_LUT: [[(i8, i8); 29]; 29] = build_smooth_grad_lut();

#[expect(
    clippy::cast_possible_truncation,
    reason = "normalized gradient magnitudes <= 127 always fit in i8"
)]
const fn build_smooth_grad_lut() -> [[(i8, i8); 29]; 29] {
    let mut table = [[(0_i8, 0_i8); 29]; 29];
    let mut ax = 0_usize;
    while ax <= 28 {
        let mut ay = 0_usize;
        while ay <= 28 {
            if ax > 0 || ay > 0 {
                let a2 = (ax as u64) * (ax as u64) + (ay as u64) * (ay as u64);
                let mag = a2.isqrt();
                if let (Some(qx), Some(qy)) = (
                    ((ax as u64) * 127).checked_div(mag),
                    ((ay as u64) * 127).checked_div(mag),
                ) {
                    let ix = if qx > 127 { 127 } else { qx as i8 };
                    let iy = if qy > 127 { 127 } else { qy as i8 };
                    table[ax][ay] = (ix, iy);
                }
            }
            ay += 1;
        }
        ax += 1;
    }
    table
}

#[inline]
#[must_use]
fn quantize_smooth_gradient(gx: i64, gy: i64, fallback: [i8; 2]) -> [i8; 2] {
    let horiz = gx.unsigned_abs();
    let vert = gy.unsigned_abs();
    if horiz <= 28 && vert <= 28 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "horiz and vert are checked <= 28"
        )]
        let (mx, my) = SMOOTH_GRAD_LUT[horiz as usize][vert as usize];
        let ix = if gx < 0 { -mx } else { mx };
        let iy = if gy < 0 { -my } else { my };
        return if ix == 0 && iy == 0 {
            fallback
        } else {
            [ix, iy]
        };
    }

    let (qx, qy) = if horiz <= 3_037_000_499 && vert <= 3_037_000_499 {
        let fast_mag = (horiz * horiz + vert * vert).isqrt();
        if fast_mag == 0 {
            return fallback;
        }
        let fast_denom = i64::try_from(fast_mag).unwrap_or(i64::MAX);
        (
            i128::from(gx.saturating_mul(127) / fast_denom),
            i128::from(gy.saturating_mul(127) / fast_denom),
        )
    } else {
        let ax = u128::from(horiz);
        let ay = u128::from(vert);
        let mag = ax
            .saturating_mul(ax)
            .saturating_add(ay.saturating_mul(ay))
            .isqrt();
        if mag == 0 {
            return fallback;
        }
        let mag_i128 = i128::try_from(mag).unwrap_or(i128::MAX);
        (
            (i128::from(gx).saturating_mul(127)) / mag_i128,
            (i128::from(gy).saturating_mul(127)) / mag_i128,
        )
    };

    let ix = i8::try_from(qx.clamp(-127, 127)).unwrap_or(fallback[0]);
    let iy = i8::try_from(qy.clamp(-127, 127)).unwrap_or(fallback[1]);
    if ix == 0 && iy == 0 {
        fallback
    } else {
        [ix, iy]
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "splits interior uniform-cost tiles from border/weighted tiles for zero-division flow extraction"
)]
fn extract_flow_vectors(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    key: FlowFieldKey,
    dist: &[u32],
    dirs: &mut [u8],
    flow_xy: &mut [[i8; 2]],
) {
    let w = grid.width;
    let h = grid.height;
    let domain = key.domain;
    let over_cliff = key.over_cliff;
    let danger_weight = policy_danger_weight(key.policy);
    let is_air = domain == MoveDomain::Air;
    let uniform_cost = danger_weight == 0 && (is_air || grid.max_extra_move_cost == 0);
    let total = w.saturating_mul(h);

    if uniform_cost
        && w >= 2
        && h >= 2
        && dist.len() >= total
        && dirs.len() >= total
        && flow_xy.len() >= total
        && grid.passable_mask.len() >= total
    {
        let pass_bit = super::domain_pass_bit(domain, over_cliff);
        let pass_mask = &grid.passable_mask[..total];
        let dist_s = &dist[..total];
        let dirs_s = &mut dirs[..total];
        let flow_s = &mut flow_xy[..total];

        let extract_border = |x: usize, y: usize, dirs_s: &mut [u8], flow_s: &mut [[i8; 2]]| {
            let idx = y * w + x;
            if dirs_s[idx] == DIR_GOAL {
                return;
            }
            let cur_dist = dist_s[idx];
            if cur_dist == u32::MAX {
                return;
            }
            let mut best_dir: u8 = DIR_UNREACHABLE;
            let mut best_total = cur_dist.saturating_add(1);
            for (dir_i, &(dx, dy, is_diag)) in NEIGHBORS_8.iter().enumerate() {
                let Some((nx, ny)) = offset_coords(x, y, dx, dy, w, h) else {
                    continue;
                };
                let nidx = ny * w + nx;
                if !is_air && (pass_mask[nidx] & pass_bit) == 0 {
                    continue;
                }
                if is_diag && !is_air {
                    let c1 = y * w + nx;
                    let c2 = ny * w + x;
                    if (pass_mask[c1] & pass_bit) == 0 || (pass_mask[c2] & pass_bit) == 0 {
                        continue;
                    }
                }
                let ndist = dist_s[nidx];
                if ndist >= cur_dist {
                    continue;
                }
                let edge_total = ndist.saturating_add(if is_diag { 14 } else { 10 });
                if edge_total < best_total {
                    best_total = edge_total;
                    best_dir = u8::try_from(dir_i).unwrap_or(DIR_UNREACHABLE);
                }
            }
            if best_dir != DIR_UNREACHABLE {
                dirs_s[idx] = best_dir;
                flow_s[idx] = NEIGHBOR_VECS_8[usize::from(best_dir)];
            }
        };

        // Top and bottom border rows (border tiles never smooth).
        for x in 0..w {
            extract_border(x, 0, dirs_s, flow_s);
            extract_border(x, h - 1, dirs_s, flow_s);
        }

        // Interior rows: border left/right edges + zero-bounds-check interior fast loop.
        for y in 1..(h - 1) {
            extract_border(0, y, dirs_s, flow_s);
            extract_border(w - 1, y, dirs_s, flow_s);

            let row = y * w;
            for x in 1..(w - 1) {
                let idx = row + x;
                if dirs_s[idx] == DIR_GOAL {
                    continue;
                }
                let cur_dist = dist_s[idx];
                if cur_dist == u32::MAX {
                    continue;
                }

                let idx_r = idx + 1;
                let idx_l = idx - 1;
                let idx_d = idx + w;
                let idx_u = idx - w;

                let p_r = is_air || (pass_mask[idx_r] & pass_bit) != 0;
                let p_l = is_air || (pass_mask[idx_l] & pass_bit) != 0;
                let p_d = is_air || (pass_mask[idx_d] & pass_bit) != 0;
                let p_u = is_air || (pass_mask[idx_u] & pass_bit) != 0;

                let dr = dist_s[idx_r];
                let dl = dist_s[idx_l];
                let dd = dist_s[idx_d];
                let du = dist_s[idx_u];

                let mut best_dir: u8 = DIR_UNREACHABLE;
                let mut best_total = cur_dist.saturating_add(1);

                if p_r && dr < cur_dist {
                    let et = dr.saturating_add(10);
                    if et < best_total {
                        best_total = et;
                        best_dir = 0;
                    }
                }
                if p_l && dl < cur_dist {
                    let et = dl.saturating_add(10);
                    if et < best_total {
                        best_total = et;
                        best_dir = 1;
                    }
                }
                if p_d && dd < cur_dist {
                    let et = dd.saturating_add(10);
                    if et < best_total {
                        best_total = et;
                        best_dir = 2;
                    }
                }
                if p_u && du < cur_dist {
                    let et = du.saturating_add(10);
                    if et < best_total {
                        best_total = et;
                        best_dir = 3;
                    }
                }
                if is_air || (p_r && p_d) {
                    let nidx = idx_d + 1;
                    if is_air || (pass_mask[nidx] & pass_bit) != 0 {
                        let nd = dist_s[nidx];
                        if nd < cur_dist {
                            let et = nd.saturating_add(14);
                            if et < best_total {
                                best_total = et;
                                best_dir = 4;
                            }
                        }
                    }
                }
                if is_air || (p_l && p_d) {
                    let nidx = idx_d - 1;
                    if is_air || (pass_mask[nidx] & pass_bit) != 0 {
                        let nd = dist_s[nidx];
                        if nd < cur_dist {
                            let et = nd.saturating_add(14);
                            if et < best_total {
                                best_total = et;
                                best_dir = 5;
                            }
                        }
                    }
                }
                if is_air || (p_r && p_u) {
                    let nidx = idx_u + 1;
                    if is_air || (pass_mask[nidx] & pass_bit) != 0 {
                        let nd = dist_s[nidx];
                        if nd < cur_dist {
                            let et = nd.saturating_add(14);
                            if et < best_total {
                                best_total = et;
                                best_dir = 6;
                            }
                        }
                    }
                }
                if is_air || (p_l && p_u) {
                    let nidx = idx_u - 1;
                    if is_air || (pass_mask[nidx] & pass_bit) != 0 {
                        let nd = dist_s[nidx];
                        if nd < cur_dist {
                            let et = nd.saturating_add(14);
                            if et < best_total {
                                best_dir = 7;
                            }
                        }
                    }
                }

                if best_dir == DIR_UNREACHABLE {
                    continue;
                }
                dirs_s[idx] = best_dir;
                let fallback = NEIGHBOR_VECS_8[usize::from(best_dir)];

                // Fused smooth gradient using already-loaded cardinal passability & distances.
                if !(p_l && p_r && p_u && p_d)
                    || (!is_air && (pass_mask[idx] & pass_bit) == 0)
                    || dl == u32::MAX
                    || dr == u32::MAX
                    || du == u32::MAX
                    || dd == u32::MAX
                {
                    flow_s[idx] = fallback;
                    continue;
                }
                let gx = i64::from(dl) - i64::from(dr);
                let gy = i64::from(du) - i64::from(dd);
                if ((fallback[0] != 0 || gy == 0) && gx == 0) || (fallback[1] != 0 && gy == 0) {
                    flow_s[idx] = fallback;
                    continue;
                }
                let dot = gx
                    .saturating_mul(i64::from(fallback[0]))
                    .saturating_add(gy.saturating_mul(i64::from(fallback[1])));
                if dot <= 0 {
                    flow_s[idx] = fallback;
                    continue;
                }
                if gx != 0 && gy != 0 && !is_air {
                    let diag_idx = if gy > 0 {
                        if gx > 0 { idx_d + 1 } else { idx_d - 1 }
                    } else if gx > 0 {
                        idx_u + 1
                    } else {
                        idx_u - 1
                    };
                    if (pass_mask[diag_idx] & pass_bit) == 0 {
                        flow_s[idx] = fallback;
                        continue;
                    }
                }
                flow_s[idx] = quantize_smooth_gradient(gx, gy, fallback);
            }
        }
        return;
    }

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if dirs.get(idx).copied() == Some(DIR_GOAL) {
                continue;
            }
            let cur_dist = dist.get(idx).copied().unwrap_or(u32::MAX);
            if cur_dist == u32::MAX {
                continue;
            }

            let mut best_dir: u8 = DIR_UNREACHABLE;
            let mut best_total = cur_dist.saturating_add(1);

            for (dir_i, &(dx, dy, is_diag)) in NEIGHBORS_8.iter().enumerate() {
                let Some((nx, ny)) = offset_coords(x, y, dx, dy, w, h) else {
                    continue;
                };
                let nidx = ny * w + nx;
                if !grid.is_passable_idx_ext(nidx, domain, over_cliff) {
                    continue;
                }
                if is_diag && domain != MoveDomain::Air {
                    let c1 = y * w + nx;
                    let c2 = ny * w + x;
                    if !grid.is_passable_idx_ext(c1, domain, over_cliff)
                        || !grid.is_passable_idx_ext(c2, domain, over_cliff)
                    {
                        continue;
                    }
                }
                let ndist = dist.get(nidx).copied().unwrap_or(u32::MAX);
                if ndist >= cur_dist {
                    continue;
                }
                let terrain_step = grid.step_move_cost_ext(nidx, domain, over_cliff, is_diag);
                let danger_cost = if danger_weight > 0 {
                    let n_terrain = grid.terrain_at_idx(nidx);
                    u32::from(danger.threat_at_idx(key.team, nidx, domain, n_terrain))
                        .saturating_mul(danger_weight)
                } else {
                    0
                };
                let edge_total = ndist
                    .saturating_add(terrain_step)
                    .saturating_add(danger_cost);
                if edge_total < best_total {
                    best_total = edge_total;
                    best_dir = u8::try_from(dir_i).unwrap_or(DIR_UNREACHABLE);
                }
            }

            if best_dir == DIR_UNREACHABLE {
                continue;
            }

            if let Some(dslot) = dirs.get_mut(idx) {
                *dslot = best_dir;
            }

            let fallback_vec = NEIGHBOR_VECS_8
                .get(usize::from(best_dir))
                .copied()
                .unwrap_or([0, 0]);
            let smooth = compute_smooth_gradient(grid, danger, key, dist, x, y, fallback_vec);
            if let Some(vslot) = flow_xy.get_mut(idx) {
                *vslot = smooth;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[must_use]
fn compute_smooth_gradient(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    key: FlowFieldKey,
    dist: &[u32],
    x: usize,
    y: usize,
    fallback: [i8; 2],
) -> [i8; 2] {
    let w = grid.width;
    let h = grid.height;
    let domain = key.domain;
    let over_cliff = key.over_cliff;
    let danger_weight = policy_danger_weight(key.policy);
    if x == 0 || y == 0 || x + 1 >= w || y + 1 >= h {
        return fallback;
    }

    let center = y * w + x;
    let left = y * w + (x - 1);
    let right = y * w + (x + 1);
    let up = (y - 1) * w + x;
    let down = (y + 1) * w + x;

    // Only smooth across open, uniform-cost, zero-danger neighborhoods so smooth
    // vectors never pull units into walls, extra-cost terrain, or killzones.
    if !grid.is_passable_idx_ext(left, domain, over_cliff)
        || !grid.is_passable_idx_ext(right, domain, over_cliff)
        || !grid.is_passable_idx_ext(up, domain, over_cliff)
        || !grid.is_passable_idx_ext(down, domain, over_cliff)
    {
        return fallback;
    }
    if domain != MoveDomain::Air
        && [center, left, right, up, down]
            .into_iter()
            .any(|c| grid.tile_cost_ext(c, domain, over_cliff) != BASE_MOVE_COST)
    {
        return fallback;
    }
    if danger_weight > 0
        && [center, left, right, up, down]
            .into_iter()
            .any(|c| danger.threat_at_idx(key.team, c, domain, grid.terrain_at_idx(c)) > 0)
    {
        return fallback;
    }

    let dl = dist.get(left).copied().unwrap_or(u32::MAX);
    let dr = dist.get(right).copied().unwrap_or(u32::MAX);
    let du = dist.get(up).copied().unwrap_or(u32::MAX);
    let dd = dist.get(down).copied().unwrap_or(u32::MAX);

    if dl == u32::MAX || dr == u32::MAX || du == u32::MAX || dd == u32::MAX {
        return fallback;
    }

    let gx = i64::from(dl) - i64::from(dr);
    let gy = i64::from(du) - i64::from(dd);
    if gx == 0 && gy == 0 {
        return fallback;
    }

    // Preserve obstacle-skirting detours across symmetry saddles: when Dijkstra chose a
    // diagonal step around a symmetric obstacle (`du == dd` or `dl == dr`), do not collapse
    // the lateral component to zero and steer straight into the center of the obstacle.
    if (fallback[0] != 0 && gx == 0) || (fallback[1] != 0 && gy == 0) {
        return fallback;
    }

    // Ensure gradient agrees with the discrete downhill direction (positive dot product).
    let dot = gx
        .saturating_mul(i64::from(fallback[0]))
        .saturating_add(gy.saturating_mul(i64::from(fallback[1])));
    if dot <= 0 {
        return fallback;
    }

    // Never steer diagonally into a blocked, higher-cost, or threatened diagonal corner.
    if gx != 0 && gy != 0 {
        let diag_x = if gx > 0 { x + 1 } else { x - 1 };
        let diag_y = if gy > 0 { y + 1 } else { y - 1 };
        let diag_idx = diag_y * w + diag_x;
        if domain != MoveDomain::Air
            && (!grid.is_passable_idx_ext(diag_idx, domain, over_cliff)
                || grid.tile_cost_ext(diag_idx, domain, over_cliff) != BASE_MOVE_COST)
        {
            return fallback;
        }
        if danger_weight > 0
            && danger.threat_at_idx(key.team, diag_idx, domain, grid.terrain_at_idx(diag_idx)) > 0
        {
            return fallback;
        }
    }

    quantize_smooth_gradient(gx, gy, fallback)
}

/// Computes local downhill safety escape direction for [`RoutePolicy::HoldSafe`]
/// or downhill danger gradient for [`RoutePolicy::Retreat`].
#[must_use]
pub(crate) fn local_downhill_escape_dir(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    team: TeamId,
    domain: MoveDomain,
    over_cliff: bool,
    start_tile: TilePos,
    scratch: &mut FlowFieldScratch,
) -> Vec2Fx {
    let Some(start_idx) = grid.tile_index(start_tile) else {
        return Vec2Fx::ZERO;
    };
    if !grid.is_passable_idx_ext(start_idx, domain, over_cliff) {
        return Vec2Fx::ZERO;
    }
    let start_threat =
        danger.threat_at_idx(team, start_idx, domain, grid.terrain_at_idx(start_idx));
    if start_threat == 0 {
        return Vec2Fx::ZERO;
    }

    let epoch = scratch.next_bfs_gen();
    if let Some(seen) = scratch.bfs_seen.get_mut(start_idx) {
        *seen = epoch;
    }

    scratch.escape_queue.clear();
    let (mut best_threat, mut best_depth, mut best_first_dir) = seed_escape_ring(
        grid,
        danger,
        team,
        domain,
        over_cliff,
        start_idx,
        start_threat,
        epoch,
        &mut scratch.bfs_seen,
        &mut scratch.escape_queue,
    );

    if best_threat > 0 {
        expand_escape_bfs(
            grid,
            danger,
            team,
            domain,
            over_cliff,
            epoch,
            &mut scratch.bfs_seen,
            &mut scratch.escape_queue,
            &mut best_threat,
            &mut best_depth,
            &mut best_first_dir,
        );
    }

    let Some(dir_u8) = best_first_dir else {
        return Vec2Fx::ZERO;
    };
    let [vx, vy] = NEIGHBOR_VECS_8
        .get(usize::from(dir_u8))
        .copied()
        .unwrap_or([0, 0]);
    Vec2Fx::new(
        Fixed::from_raw(i32::from(vx) << 9),
        Fixed::from_raw(i32::from(vy) << 9),
    )
    .normalized_or_zero()
}

#[allow(clippy::too_many_arguments)]
fn seed_escape_ring(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    team: TeamId,
    domain: MoveDomain,
    over_cliff: bool,
    start_idx: usize,
    start_threat: u16,
    epoch: u32,
    bfs_seen: &mut [u32],
    queue: &mut VecDeque<(usize, u8, u16)>,
) -> (u16, u16, Option<u8>) {
    let w = grid.width;
    let h = grid.height;
    let sx = start_idx % w;
    let sy = start_idx / w;
    let mut best_threat = start_threat;
    let mut best_depth = 0_u16;
    let mut best_first_dir: Option<u8> = None;

    for (dir_i, &(dx, dy, is_diag)) in NEIGHBORS_8.iter().enumerate() {
        let Some((nx, ny)) = offset_coords(sx, sy, dx, dy, w, h) else {
            continue;
        };
        let nidx = ny * w + nx;
        if !grid.is_passable_idx_ext(nidx, domain, over_cliff) {
            continue;
        }
        if is_diag && domain != MoveDomain::Air {
            let c1 = sy * w + nx;
            let c2 = ny * w + sx;
            if !grid.is_passable_idx_ext(c1, domain, over_cliff)
                || !grid.is_passable_idx_ext(c2, domain, over_cliff)
            {
                continue;
            }
        }
        let dir_u8 = u8::try_from(dir_i).unwrap_or(0);
        if let Some(seen) = bfs_seen.get_mut(nidx) {
            *seen = epoch;
        }
        let threat = danger.threat_at_idx(team, nidx, domain, grid.terrain_at_idx(nidx));
        if threat < best_threat || (threat == best_threat && 1 < best_depth) {
            best_threat = threat;
            best_depth = 1;
            best_first_dir = Some(dir_u8);
        }
        if threat > 0 {
            queue.push_back((nidx, dir_u8, 1));
        }
    }
    (best_threat, best_depth, best_first_dir)
}

#[allow(clippy::too_many_arguments)]
fn expand_escape_bfs(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    team: TeamId,
    domain: MoveDomain,
    over_cliff: bool,
    epoch: u32,
    bfs_seen: &mut [u32],
    queue: &mut VecDeque<(usize, u8, u16)>,
    best_threat: &mut u16,
    best_depth: &mut u16,
    best_first_dir: &mut Option<u8>,
) {
    let w = grid.width;
    let h = grid.height;

    while let Some((cur, first_dir, depth)) = queue.pop_front() {
        if depth >= 16 || *best_threat == 0 {
            continue;
        }
        let cx = cur % w;
        let cy = cur / w;
        for &(dx, dy, is_diag) in &NEIGHBORS_8 {
            let Some((nx, ny)) = offset_coords(cx, cy, dx, dy, w, h) else {
                continue;
            };
            let nidx = ny * w + nx;
            if bfs_seen.get(nidx).copied().unwrap_or(0) == epoch
                || !grid.is_passable_idx_ext(nidx, domain, over_cliff)
            {
                continue;
            }
            if is_diag && domain != MoveDomain::Air {
                let c1 = cy * w + nx;
                let c2 = ny * w + cx;
                if !grid.is_passable_idx_ext(c1, domain, over_cliff)
                    || !grid.is_passable_idx_ext(c2, domain, over_cliff)
                {
                    continue;
                }
            }
            if let Some(seen) = bfs_seen.get_mut(nidx) {
                *seen = epoch;
            }
            let next_depth = depth.saturating_add(1);
            let threat = danger.threat_at_idx(team, nidx, domain, grid.terrain_at_idx(nidx));
            if threat < *best_threat || (threat == *best_threat && next_depth < *best_depth) {
                *best_threat = threat;
                *best_depth = next_depth;
                *best_first_dir = Some(first_dir);
            }
            if *best_threat == 0 {
                return;
            }
            queue.push_back((nidx, first_dir, next_depth));
        }
    }
}

/// Scales a unit direction by physical terrain traversal speed ratio
/// (`BASE_MOVE_COST / terrain_speed_cost`), excluding pathfinding preference costs such as
/// `small-rock` (`extra_move_cost`).
#[must_use]
pub(crate) fn apply_terrain_speed_scale(
    dir: Vec2Fx,
    grid: &TerrainGrid,
    tile: TilePos,
    domain: MoveDomain,
    over_cliff: bool,
) -> Vec2Fx {
    if dir == Vec2Fx::ZERO {
        return Vec2Fx::ZERO;
    }
    let Some(idx) = grid.tile_index(tile) else {
        return dir;
    };
    let cost = grid.terrain_speed_cost_ext(idx, domain, over_cliff);
    if cost == IMPASSABLE_COST || cost <= BASE_MOVE_COST {
        dir
    } else {
        let ratio = Fixed::from_ratio(i64::from(BASE_MOVE_COST), i64::from(cost));
        dir.scale(ratio)
    }
}

#[must_use]
const fn policy_danger_weight(policy: RoutePolicy) -> u32 {
    match policy {
        RoutePolicy::Direct | RoutePolicy::ForcedDirect | RoutePolicy::HoldSafe => 0,
        RoutePolicy::SafeFlank => SAFE_FLANK_DANGER_WEIGHT,
        RoutePolicy::StageEscort => STAGE_ESCORT_DANGER_WEIGHT,
        RoutePolicy::Retreat => RETREAT_DANGER_WEIGHT,
    }
}

#[must_use]
pub(crate) fn offset_coords(
    x: usize,
    y: usize,
    dx: i32,
    dy: i32,
    width: usize,
    height: usize,
) -> Option<(usize, usize)> {
    let nx = x.checked_add_signed(isize::try_from(dx).ok()?)?;
    let ny = y.checked_add_signed(isize::try_from(dy).ok()?)?;
    if nx < width && ny < height {
        Some((nx, ny))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flow_dir_lut_is_bit_identical_for_all_i8_vectors() {
        for x in i8::MIN..=i8::MAX {
            for y in i8::MIN..=i8::MAX {
                let (lut_u, lut_r) = lookup_quantized_flow_pair([x, y]);
                let expected_u = if x == 0 && y == 0 {
                    Vec2Fx::ZERO
                } else {
                    vec_normalized_or_zero(Vec2Fx::new(
                        Fixed::from_raw(i32::from(x) << 9),
                        Fixed::from_raw(i32::from(y) << 9),
                    ))
                };
                let expected_r = if x == 0 && y == 0 {
                    Vec2Fx::ZERO
                } else {
                    vec_normalized_or_zero(expected_u)
                };
                assert_eq!(lut_u, expected_u, "unit_dir mismatch for [{x}, {y}]");
                assert_eq!(lut_r, expected_r, "renorm_dir mismatch for [{x}, {y}]");
            }
        }
    }

    #[test]
    fn hold_safe_in_uniform_threat_holds_instead_of_marching_east() {
        let map = crate::map::MapData::flat_industrial(12, 12);
        let grid = TerrainGrid::from_map(&map);
        let mut danger = DangerMapStore::new(12, 12);
        let src = crate::pathing::danger_map::ThreatSource {
            pos: TilePos::new(6, 6),
            radius_tiles: 30,
            ground_dps: 200,
            air_dps: 200,
            naval_dps: 200,
        };
        let _ = danger.update(TeamId(0), &[src], &[]);
        let mut scratch = FlowFieldScratch::new(12 * 12);
        let mut cache = FlowFieldCache::new(4);
        let key = FlowFieldKey::normalized_ext(
            MoveDomain::Land,
            TeamId(0),
            TilePos::new(6, 6),
            RoutePolicy::HoldSafe,
            false,
        );
        let field = cache.get_or_build(key, &grid, &danger, &mut scratch);
        let center_idx = 6 * 12 + 6;
        assert_eq!(
            field.dir_at(center_idx),
            DIR_GOAL,
            "P2CM-047: HoldSafe inside uniform threat must hold instead of marching East"
        );
    }

    #[test]
    fn stage_escort_finds_safe_perimeter_on_disconnected_islands() {
        // Two land islands separated by DeepWater; island A has nearby safe tiles (depth 2)
        // while island B only exits threat at depth 6.
        let mut map = crate::map::MapData::flat_industrial(24, 16);
        for y in 0..16_i32 {
            for x in 10..=12_i32 {
                let _ = map.set_tile(TilePos::new(x, y), rw_types::TerrainKind::DeepWater);
            }
        }
        let grid = TerrainGrid::from_map(&map);
        let mut danger = DangerMapStore::new(24, 16);
        let threat = crate::pathing::danger_map::ThreatSource {
            pos: TilePos::new(14, 8),
            radius_tiles: 5,
            ground_dps: 300,
            air_dps: 300,
            naval_dps: 300,
        };
        let _ = danger.update(TeamId(0), &[threat], &[]);
        let mut scratch = FlowFieldScratch::new(24 * 16);
        let mut cache = FlowFieldCache::new(4);
        let key = FlowFieldKey::normalized_ext(
            MoveDomain::Land,
            TeamId(0),
            TilePos::new(11, 8),
            RoutePolicy::StageEscort,
            false,
        );
        let field = cache.get_or_build(key, &grid, &danger, &mut scratch);
        let island_b_idx = 8 * 24 + 22;
        assert_ne!(
            field.dir_at(island_b_idx),
            DIR_UNREACHABLE,
            "P2CM-048: disconnected island B must still receive a reachable StageEscort perimeter"
        );
    }
}
