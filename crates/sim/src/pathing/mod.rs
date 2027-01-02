//! Multi-domain deterministic flowfield pathing, per-team threat maps, fast tactical route
//! scoring, boids air separation, and squad formation offsets.
//!
//! All arithmetic is pure-integer / `Q16.16` [`Fixed`], `#![forbid(unsafe_code)]`,
//! with zero `HashMap`/`HashSet`/`SystemTime`/`Instant` and bounded LRU memory usage.

pub mod air_steering;
pub mod classic_path;
pub mod danger_map;
pub mod flowfield;
pub mod formations;
mod grid;
pub mod routes;

use std::collections::BTreeMap;

use rw_types::{
    AngleFx, Fixed, Formation, MoveDomain, RoutePolicy, TeamId, TerrainKind, TilePos, Vec2Fx,
};

use crate::MapData;

pub use classic_path::{
    ClassicCostView, ClassicPathRequest, ClassicPathResult, ClassicPathSolver,
    signed_heading_sector,
};
pub use danger_map::ThreatSource;
pub use flowfield::DEFAULT_FLOWFIELD_CACHE_CAPACITY;
pub use routes::RouteCandidate;

/// Sentinel cost returned by [`terrain_move_cost`] for impassable `(terrain, domain)` pairs.
pub const IMPASSABLE_COST: u16 = u16::MAX;

/// Nominal cardinal tile traversal cost (`10` cardinal, `14` diagonal).
pub(crate) const BASE_MOVE_COST: u16 = 10;

/// Danger-map penalty multiplier for [`RoutePolicy::SafeFlank`].
pub(crate) const SAFE_FLANK_DANGER_WEIGHT: u32 = 12;

/// Danger-map penalty multiplier for [`RoutePolicy::StageEscort`].
pub(crate) const STAGE_ESCORT_DANGER_WEIGHT: u32 = 20;

/// Danger-map penalty multiplier for [`RoutePolicy::Retreat`].
pub(crate) const RETREAT_DANGER_WEIGHT: u32 = 24;

/// Canonical 8-neighbor offsets `(dx, dy, is_diagonal)` in deterministic order.
pub(crate) const NEIGHBORS_8: [(i32, i32, bool); 8] = [
    (1, 0, false),
    (-1, 0, false),
    (0, 1, false),
    (0, -1, false),
    (1, 1, true),
    (-1, 1, true),
    (1, -1, true),
    (-1, -1, true),
];

/// Quantized unit steering vectors (`[-127, 127]`) matching [`NEIGHBORS_8`].
pub(crate) const NEIGHBOR_VECS_8: [[i8; 2]; 8] = [
    [127, 0],
    [-127, 0],
    [0, 127],
    [0, -127],
    [90, 90],
    [-90, 90],
    [90, -90],
    [-90, -90],
];

/// Returns `true` if a unit in `domain` can traverse `terrain`.
///
/// Domain passability matrix:
/// - [`MoveDomain::Land`]: `IndustrialFloor`, `AshSand`, `Bridge`, `AcidSwamp`.
/// - [`MoveDomain::Naval`]: `DeepWater`, `ShallowWater` (plus water-bridges via `TerrainGrid`).
/// - [`MoveDomain::Hover`]: all terrain except `MegastructureCliff` and `MoltenSlag`.
/// - [`MoveDomain::Amphibious`]: all terrain except `MegastructureCliff` and `MoltenSlag`.
/// - [`MoveDomain::Air`]: all terrain.
#[must_use]
pub const fn is_passable(terrain: TerrainKind, domain: MoveDomain) -> bool {
    terrain_move_cost(terrain, domain) != IMPASSABLE_COST
}

/// Returns the deterministic integer traversal cost of `terrain` for `domain`
/// (base `10` for normal terrain, higher for slowing hazards, or [`IMPASSABLE_COST`] if blocked).
#[must_use]
pub const fn terrain_move_cost(terrain: TerrainKind, domain: MoveDomain) -> u16 {
    match domain {
        MoveDomain::Land => match terrain {
            TerrainKind::IndustrialFloor
            | TerrainKind::AshSand
            | TerrainKind::Bridge
            | TerrainKind::AcidSwamp => 10,
            TerrainKind::ResourceNode
            | TerrainKind::DeepWater
            | TerrainKind::ShallowWater
            | TerrainKind::MegastructureCliff
            | TerrainKind::MoltenSlag => IMPASSABLE_COST,
        },
        MoveDomain::Naval => match terrain {
            TerrainKind::DeepWater | TerrainKind::ShallowWater => 10,
            TerrainKind::IndustrialFloor
            | TerrainKind::AshSand
            | TerrainKind::MegastructureCliff
            | TerrainKind::MoltenSlag
            | TerrainKind::AcidSwamp
            | TerrainKind::Bridge
            | TerrainKind::ResourceNode => IMPASSABLE_COST,
        },
        MoveDomain::Hover => match terrain {
            TerrainKind::IndustrialFloor
            | TerrainKind::AshSand
            | TerrainKind::Bridge
            | TerrainKind::ResourceNode
            | TerrainKind::ShallowWater
            | TerrainKind::DeepWater
            | TerrainKind::AcidSwamp => 10,
            TerrainKind::MegastructureCliff | TerrainKind::MoltenSlag => IMPASSABLE_COST,
        },
        MoveDomain::Amphibious => match terrain {
            TerrainKind::IndustrialFloor
            | TerrainKind::AshSand
            | TerrainKind::Bridge
            | TerrainKind::ResourceNode
            | TerrainKind::ShallowWater
            | TerrainKind::DeepWater
            | TerrainKind::AcidSwamp => 10,
            TerrainKind::MegastructureCliff | TerrainKind::MoltenSlag => IMPASSABLE_COST,
        },
        MoveDomain::Air => 10,
    }
}

/// Terrain-only test for planning with a map, including the unit's climbing
/// capability. Naval underpasses also require the pathing grid's bridge mask.
#[must_use]
pub fn terrain_passable_at(
    map: &MapData,
    tile: TilePos,
    domain: MoveDomain,
    over_cliff: bool,
) -> bool {
    if domain != MoveDomain::Air && map.extra_move_cost_at(tile) < 0 {
        return false;
    }
    map.tile_at(tile).is_some_and(|terrain| {
        elevation_move_cost(
            terrain,
            map.elevation_at(tile).unwrap_or(4),
            domain,
            over_cliff,
        ) != IMPASSABLE_COST
    })
}

fn elevation_move_cost(
    terrain: TerrainKind,
    elevation: u8,
    domain: MoveDomain,
    over_cliff: bool,
) -> u16 {
    match (terrain, domain) {
        (TerrainKind::MegastructureCliff, MoveDomain::Hover) if elevation <= 3 => 10,
        // `OVER_CLIFF` / `OVER_CLIFF_WATER` climbs `cliff` (`elev <= 2`) and
        // `large-cliff`/`trees` (`elev <= 4`), while `large-rock`/`block-land` (`elev >= 5`)
        // remain impassable (cliff tiles block non-air traversal).
        (
            TerrainKind::MegastructureCliff,
            MoveDomain::Land | MoveDomain::Amphibious | MoveDomain::Hover,
        ) if over_cliff && elevation <= 4 => 10,
        (TerrainKind::ResourceNode, MoveDomain::Land) if over_cliff => 10,
        _ => terrain_move_cost(terrain, domain),
    }
}

/// Internal compact copy of the terrain grid owned by [`PathingEngine`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct TerrainGrid {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) tile_size: Fixed,
    pub(crate) tiles: Vec<TerrainKind>,
    pub(crate) elevation: Vec<u8>,
    pub(crate) road_mask: Option<Vec<u8>>,
    pub(crate) extra_move_cost: Vec<i8>,
    pub(crate) max_extra_move_cost: u8,
    pub(crate) water_bridges: Vec<bool>,
    pub(crate) static_passable_mask: Vec<u8>,
    pub(crate) passable_mask: Vec<u8>,
    pub(crate) blocked_buildings: Vec<bool>,
    pub(crate) scratch_blocked: Vec<bool>,
    pub(crate) has_blocked_buildings: bool,
    pub(crate) static_uniform_passable_mask: u8,
    pub(crate) uniform_passable_mask: u8,
    pub(crate) has_any_bridge: bool,
    pub(crate) blocked_prefix: Box<[Vec<u32>; 8]>,
}

#[inline]
pub(crate) const fn domain_pass_bit(domain: MoveDomain, over_cliff: bool) -> u8 {
    match (domain, over_cliff) {
        (MoveDomain::Land, false) => 1 << 0,
        (MoveDomain::Naval, _) => 1 << 1,
        (MoveDomain::Hover, false) => 1 << 2,
        (MoveDomain::Amphibious, false) => 1 << 3,
        (MoveDomain::Land, true) => 1 << 4,
        (MoveDomain::Amphibious, true) => 1 << 5,
        (MoveDomain::Air, _) => 1 << 6,
        (MoveDomain::Hover, true) => 1 << 7,
    }
}

impl TerrainGrid {
    #[must_use]
    fn from_map(map: &MapData) -> Self {
        let width = usize::from(map.width.max(1));
        let height = usize::from(map.height.max(1));
        let total = width.saturating_mul(height);
        let mut tiles = Vec::with_capacity(total);
        if map.tiles.len() >= total {
            tiles.extend_from_slice(map.tiles.get(..total).unwrap_or(&[]));
        } else {
            tiles.extend_from_slice(&map.tiles);
            tiles.resize(total, TerrainKind::MegastructureCliff);
        }
        let elevation = if map.elevation.len() >= total {
            map.elevation.get(..total).unwrap_or(&[]).to_vec()
        } else {
            crate::map::derive_default_elevation(map.width, map.height, &tiles)
        };
        let road_mask = if map.road_mask.iter().take(total).any(|&r| r != 0) {
            let mut mask = Vec::with_capacity(total);
            if map.road_mask.len() >= total {
                mask.extend_from_slice(map.road_mask.get(..total).unwrap_or(&[]));
            } else {
                mask.extend_from_slice(&map.road_mask);
                mask.resize(total, 0);
            }
            Some(mask)
        } else {
            None
        };
        let mut extra_move_cost = Vec::with_capacity(total);
        if map.extra_move_cost.len() >= total {
            extra_move_cost.extend_from_slice(map.extra_move_cost.get(..total).unwrap_or(&[]));
        } else {
            extra_move_cost.extend_from_slice(&map.extra_move_cost);
            extra_move_cost.resize(total, 0);
        }
        let water_bridges = crate::map::compute_water_bridge_mask(map.width, map.height, &tiles);
        let tile_size = if map.tile_size > Fixed::ZERO {
            map.tile_size
        } else {
            Fixed::ONE
        };
        let max_extra_move_cost = extra_move_cost
            .iter()
            .copied()
            .filter(|&c| c > 0)
            .map(i8::cast_unsigned)
            .max()
            .unwrap_or(0);
        let has_any_bridge = tiles.contains(&TerrainKind::Bridge);
        let mut grid = Self {
            width,
            height,
            tile_size,
            tiles,
            elevation,
            road_mask,
            extra_move_cost,
            max_extra_move_cost,
            water_bridges,
            static_passable_mask: Vec::with_capacity(total),
            passable_mask: Vec::with_capacity(total),
            blocked_buildings: vec![false; total],
            scratch_blocked: vec![false; total],
            has_blocked_buildings: false,
            static_uniform_passable_mask: 0xFF,
            uniform_passable_mask: 0xFF,
            has_any_bridge,
            blocked_prefix: Box::new(core::array::from_fn(|_| Vec::new())),
        };
        let mut uniform = 0xFF_u8;
        for idx in 0..total {
            let mut m = 1_u8 << 6; // Air is always passable
            if grid.tile_cost_ext(idx, MoveDomain::Land, false) != IMPASSABLE_COST {
                m |= 1 << 0;
            }
            if grid.tile_cost_ext(idx, MoveDomain::Naval, false) != IMPASSABLE_COST {
                m |= 1 << 1;
            }
            if grid.tile_cost_ext(idx, MoveDomain::Hover, false) != IMPASSABLE_COST {
                m |= 1 << 2;
            }
            if grid.tile_cost_ext(idx, MoveDomain::Amphibious, false) != IMPASSABLE_COST {
                m |= 1 << 3;
            }
            if grid.tile_cost_ext(idx, MoveDomain::Land, true) != IMPASSABLE_COST {
                m |= 1 << 4;
            }
            if grid.tile_cost_ext(idx, MoveDomain::Amphibious, true) != IMPASSABLE_COST {
                m |= 1 << 5;
            }
            if grid.tile_cost_ext(idx, MoveDomain::Hover, true) != IMPASSABLE_COST {
                m |= 1 << 7;
            }
            grid.static_passable_mask.push(m);
            grid.passable_mask.push(m);
            uniform &= m;
        }
        grid.static_uniform_passable_mask = uniform;
        grid.uniform_passable_mask = uniform;
        grid.rebuild_blocked_prefix();
        grid
    }

    fn rebuild_blocked_prefix(&mut self) {
        let w = self.width;
        let h = self.height;
        let pw = w.saturating_add(1);
        let plen = pw.saturating_mul(h.saturating_add(1));
        for slot in 0..8_usize {
            let bit = 1_u8 << slot;
            if slot == 6 || (self.uniform_passable_mask & bit) != 0 {
                self.blocked_prefix[slot].clear();
                continue;
            }
            let pref = &mut self.blocked_prefix[slot];
            pref.clear();
            pref.resize(plen, 0);
            for y in 0..h {
                let row_base = y * w;
                let prev_row = y * pw;
                let cur_row = (y + 1) * pw;
                let mut row_acc = 0_u32;
                for x in 0..w {
                    row_acc += u32::from((self.passable_mask[row_base + x] & bit) == 0);
                    pref[cur_row + x + 1] = pref[prev_row + x + 1] + row_acc;
                }
            }
        }
    }

    #[must_use]
    pub(crate) const fn tile_count(&self) -> usize {
        self.width.saturating_mul(self.height)
    }

    /// Maps world coordinates to tile coordinates with a zero-division fast path for unit tiles.
    #[inline]
    #[must_use]
    pub(crate) fn world_to_tile(&self, pos: Vec2Fx) -> TilePos {
        if self.tile_size.to_raw() == Fixed::ONE.to_raw() {
            TilePos::new(pos.x.to_int_floor(), pos.y.to_int_floor())
        } else {
            TilePos::from_world(pos, self.tile_size)
        }
    }

    #[must_use]
    pub(crate) fn tile_index(&self, tile: TilePos) -> Option<usize> {
        if tile.x < 0 || tile.y < 0 {
            return None;
        }
        let x = usize::try_from(tile.x).ok()?;
        let y = usize::try_from(tile.y).ok()?;
        if x >= self.width || y >= self.height {
            return None;
        }
        y.checked_mul(self.width)?.checked_add(x)
    }

    #[must_use]
    pub(crate) fn tile_from_idx(&self, idx: usize) -> TilePos {
        if self.width == 0 {
            return TilePos::ZERO;
        }
        let x = i32::try_from(idx % self.width).unwrap_or(0);
        let y = i32::try_from(idx / self.width).unwrap_or(0);
        TilePos::new(x, y)
    }

    #[must_use]
    pub(crate) fn clamp_tile(&self, tile: TilePos) -> TilePos {
        let max_x = i32::try_from(self.width).unwrap_or(1).saturating_sub(1);
        let max_y = i32::try_from(self.height).unwrap_or(1).saturating_sub(1);
        TilePos::new(tile.x.clamp(0, max_x), tile.y.clamp(0, max_y))
    }

    #[must_use]
    pub(crate) fn terrain_at_idx(&self, idx: usize) -> TerrainKind {
        self.tiles
            .get(idx)
            .copied()
            .unwrap_or(TerrainKind::MegastructureCliff)
    }

    /// Physical terrain traversal cost for speed/ETA calculations (excludes non-blocking
    /// pathfinding preference penalties such as `small-rock`).
    #[must_use]
    pub(crate) fn terrain_speed_cost_ext(
        &self,
        idx: usize,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> u16 {
        if domain == MoveDomain::Air {
            return BASE_MOVE_COST;
        }
        let extra = self.extra_move_cost.get(idx).copied().unwrap_or(0);
        if extra < 0 {
            return IMPASSABLE_COST;
        }
        let terrain = self.terrain_at_idx(idx);
        if domain == MoveDomain::Naval
            && terrain == TerrainKind::Bridge
            && self.water_bridges.get(idx).copied().unwrap_or(false)
        {
            return BASE_MOVE_COST;
        }
        elevation_move_cost(
            terrain,
            self.elevation.get(idx).copied().unwrap_or(4),
            domain,
            over_cliff,
        )
    }

    #[must_use]
    pub(crate) fn tile_cost_ext(&self, idx: usize, domain: MoveDomain, over_cliff: bool) -> u16 {
        let base = self.terrain_speed_cost_ext(idx, domain, over_cliff);
        if base == IMPASSABLE_COST || domain == MoveDomain::Air {
            return base;
        }
        let extra = self.extra_move_cost.get(idx).copied().unwrap_or(0);
        if extra > 0 {
            base.saturating_add(u16::from(extra.cast_unsigned()))
        } else {
            base
        }
    }

    /// Pathfinding edge entry cost into `idx` (`10` cardinal / `14` diagonal plus unscaled
    /// positive `extra_move_cost` for non-Air domains).
    #[must_use]
    pub(crate) fn step_move_cost_ext(
        &self,
        idx: usize,
        domain: MoveDomain,
        over_cliff: bool,
        is_diag: bool,
    ) -> u32 {
        let base = u32::from(self.terrain_speed_cost_ext(idx, domain, over_cliff));
        if base == u32::from(IMPASSABLE_COST) {
            return base;
        }
        let move_step = if is_diag {
            (base.saturating_mul(14)) / 10
        } else {
            base
        };
        if domain == MoveDomain::Air {
            return move_step;
        }
        let extra = self.extra_move_cost.get(idx).copied().unwrap_or(0);
        if extra > 0 {
            move_step.saturating_add(u32::from(extra.cast_unsigned()))
        } else {
            move_step
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_terrain_passable_idx_ext(
        &self,
        idx: usize,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        let bit = domain_pass_bit(domain, over_cliff);
        if (self.static_uniform_passable_mask & bit) != 0 {
            return idx < self.static_passable_mask.len();
        }
        self.static_passable_mask
            .get(idx)
            .is_some_and(|&mask| (mask & bit) != 0)
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_passable_idx_ext(
        &self,
        idx: usize,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        let bit = domain_pass_bit(domain, over_cliff);
        if (self.uniform_passable_mask & bit) != 0 {
            return idx < self.passable_mask.len();
        }
        self.passable_mask
            .get(idx)
            .is_some_and(|&mask| (mask & bit) != 0)
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_building_blocked_idx(&self, idx: usize) -> bool {
        self.has_blocked_buildings && self.blocked_buildings.get(idx).copied().unwrap_or(false)
    }

    /// Rebuilds the dynamic building obstacle mask from currently occupied structure footprints.
    /// Returns `true` if any tile's blocked state actually changed.
    pub(crate) fn set_building_obstacles(
        &mut self,
        footprints: &[crate::StructureFootprint],
    ) -> bool {
        if !self.has_blocked_buildings && footprints.is_empty() {
            return false;
        }
        let total = self.passable_mask.len();
        if self.scratch_blocked.len() == total {
            self.scratch_blocked.fill(false);
        } else {
            self.scratch_blocked.clear();
            self.scratch_blocked.resize(total, false);
        }
        let mut any_blocked = false;
        for &fp in footprints {
            for tile in fp.tiles() {
                if let Some(idx) = self.tile_index(tile)
                    && let Some(slot) = self.scratch_blocked.get_mut(idx)
                {
                    *slot = true;
                    any_blocked = true;
                }
            }
        }
        if self.scratch_blocked == self.blocked_buildings {
            return false;
        }
        std::mem::swap(&mut self.blocked_buildings, &mut self.scratch_blocked);
        self.has_blocked_buildings = any_blocked;
        for idx in 0..total {
            self.passable_mask[idx] = if self.blocked_buildings[idx] {
                self.static_passable_mask[idx] & (1 << 6)
            } else {
                self.static_passable_mask[idx]
            };
        }
        self.uniform_passable_mask = if any_blocked {
            self.static_uniform_passable_mask & (1 << 6)
        } else {
            self.static_uniform_passable_mask
        };
        self.rebuild_blocked_prefix();
        true
    }

    #[must_use]
    pub(crate) fn is_water_bridge_idx(&self, idx: usize) -> bool {
        self.water_bridges.get(idx).copied().unwrap_or(false)
    }

    fn hash_into(&self, hasher: &mut blake3::Hasher) {
        let w = u32::try_from(self.width).unwrap_or(0);
        let h = u32::try_from(self.height).unwrap_or(0);
        hasher.update(&w.to_le_bytes());
        hasher.update(&h.to_le_bytes());
        hasher.update(&self.tile_size.to_raw().to_le_bytes());
        for &tile in &self.tiles {
            hasher.update(&[terrain_discriminant(tile)]);
        }
        hasher.update(&self.elevation);
        if let Some(road_mask) = &self.road_mask {
            hasher.update(road_mask);
        } else {
            let zeros = [0_u8; 256];
            let mut remaining = self.tile_count();
            while remaining > 0 {
                let chunk = remaining.min(zeros.len());
                hasher.update(&zeros[..chunk]);
                remaining -= chunk;
            }
        }
        if self.extra_move_cost.iter().any(|&c| c != 0) {
            hasher.update(b"rw-extra-move-cost-v1");
            for &cost in &self.extra_move_cost {
                hasher.update(&[cost.cast_unsigned()]);
            }
        }
        for &bridge in &self.water_bridges {
            hasher.update(&[u8::from(bridge)]);
        }
        if self.has_blocked_buildings {
            hasher.update(b"rw-blocked-buildings-v1");
            for &blocked in &self.blocked_buildings {
                hasher.update(&[u8::from(blocked)]);
            }
        }
    }
}

/// Components of the static passability mask. A diagonal is legal only if
/// both adjacent cardinal steps are legal, so four neighbors suffice.
///
/// Uses `u16` labels (`0` = impassable, `1..=65_534` = landmass ID, `u16::MAX` = overflow
/// sentinel) to halve working-set cache pressure on large obstacle maps (`PERF-5`).
const REGION_OVERFLOW_LABEL: u16 = u16::MAX;

#[derive(Clone, Debug)]
struct Regions {
    labels: Vec<u16>,
    /// Cached approach result for `(origin_region, dest_tile_idx)`:
    /// `None` preserves the caller's exact `goal` (blocked tile within radius 4 of `origin`),
    /// `Some(tile)` snaps to the closest tile on `origin`'s landmass (`PERF-5`).
    approaches: BTreeMap<(u16, usize), (Option<TilePos>, u64)>,
    approach_clock: u64,
}

impl Regions {
    fn build_labels(grid: &TerrainGrid, mask: &[u8], bit: u8) -> Vec<u16> {
        let mut labels = vec![0_u16; grid.tile_count()];
        let mut stack = Vec::new();
        let mut region = 0_u16;
        for start in 0..labels.len() {
            if labels[start] != 0 || mask[start] & bit == 0 {
                continue;
            }
            let label = if region < REGION_OVERFLOW_LABEL - 1 {
                region += 1;
                region
            } else {
                REGION_OVERFLOW_LABEL
            };
            labels[start] = label;
            stack.push(start);
            while let Some(i) = stack.pop() {
                for &(dx, dy, _) in &NEIGHBORS_8[..4] {
                    let Some((x, y)) = flowfield::offset_coords(
                        i % grid.width,
                        i / grid.width,
                        dx,
                        dy,
                        grid.width,
                        grid.height,
                    ) else {
                        continue;
                    };
                    let n = y * grid.width + x;
                    if labels[n] == 0 && mask[n] & bit != 0 {
                        labels[n] = label;
                        stack.push(n);
                    }
                }
            }
        }
        labels
    }

    fn build(grid: &TerrainGrid, bit: u8) -> Self {
        // P2CM-022: Flood strictly over `static_passable_mask` (never dynamic buildings) so
        // walled bases remain one landmass and building changes never trigger O(W*H) rebuilds.
        let labels = Self::build_labels(grid, &grid.static_passable_mask, bit);
        Self {
            labels,
            approaches: BTreeMap::new(),
            approach_clock: 0,
        }
    }
}

/// Deterministic multi-domain pathfinding, threat-map, and tactical route engine.
#[derive(Clone, Debug)]
pub struct PathingEngine {
    grid: TerrainGrid,
    regions: [Option<Regions>; 8],
    dynamic_regions: [Option<Vec<u16>>; 8],
    pub(crate) danger: danger_map::DangerMapStore,
    cache: flowfield::FlowFieldCache,
    ff_scratch: flowfield::FlowFieldScratch,
    route_scratch: routes::RouteScratch,
    // Repeated cursor previews within the same terrain, threat and flow state.
    last_score: Option<(routes::RouteQuery, [RouteCandidate; 4])>,
}

impl PathingEngine {
    /// Creates a new [`PathingEngine`] from `map` with default bounded LRU capacity (`64`).
    #[must_use]
    pub fn new(map: &MapData) -> Self {
        Self::with_cache_capacity(map, DEFAULT_FLOWFIELD_CACHE_CAPACITY)
    }

    /// Creates a new [`PathingEngine`] from `map` with a custom bounded LRU flowfield capacity.
    #[must_use]
    pub fn with_cache_capacity(map: &MapData, max_cache_entries: usize) -> Self {
        let grid = TerrainGrid::from_map(map);
        let tile_count = grid.tile_count();
        let danger = danger_map::DangerMapStore::new(grid.width, grid.height);
        let cache = flowfield::FlowFieldCache::new(max_cache_entries);
        let ff_scratch = flowfield::FlowFieldScratch::new(tile_count);
        let route_scratch = routes::RouteScratch::new(tile_count);
        Self {
            grid,
            regions: std::array::from_fn(|_| None),
            dynamic_regions: std::array::from_fn(|_| None),
            danger,
            cache,
            ff_scratch,
            route_scratch,
            last_score: None,
        }
    }

    /// Precomputes clearance and connectivity once per movement mask, preserving
    /// authored extra terrain costs (`M02`). Use [`ClassicCostView::from_layers`] or
    /// [`Self::classic_cost_view_cached_density`] when dynamic unit density also applies.
    #[must_use]
    pub fn classic_cost_view(&mut self, domain: MoveDomain, over_cliff: bool) -> &ClassicCostView {
        let bit = domain_pass_bit(domain, over_cliff);
        self.route_scratch.static_classic_cost_view(&self.grid, bit)
    }

    /// Reuses the cached static clearance/connectivity view for `(domain, over_cliff)` and
    /// updates dynamic unit-density costs only when `density_stamp` changes (`M02` / `M18`).
    #[must_use]
    pub fn classic_cost_view_cached_density(
        &mut self,
        domain: MoveDomain,
        over_cliff: bool,
        density: &[i8],
        density_stamp: u64,
    ) -> &ClassicCostView {
        let bit = domain_pass_bit(domain, over_cliff);
        let is_air = bit == (1 << 6);
        let view = self
            .route_scratch
            .classic_costs
            .entry(bit)
            .or_insert_with(|| self.grid.classic_cost_view(bit));
        if is_air || density.is_empty() {
            view.apply_unit_density(&[], None);
        } else {
            view.apply_unit_density(density, Some(density_stamp));
        }
        view
    }

    /// Builds a [`ClassicCostView`] combining the map's static terrain costs, dynamic
    /// buildings, and live parked-unit `density` layer (`M02` / `M18`).
    #[must_use]
    pub fn classic_cost_view_with_density(
        &self,
        domain: MoveDomain,
        over_cliff: bool,
        density: &[i8],
    ) -> ClassicCostView {
        let bit = domain_pass_bit(domain, over_cliff);
        self.grid.classic_cost_view_with_density(bit, density)
    }

    /// Returns the authored extra terrain cost at `tile` (`0` normal, `40` small-rock, `-1` blocked).
    #[must_use]
    pub fn extra_move_cost_at(&self, tile: TilePos) -> i8 {
        self.grid
            .tile_index(tile)
            .and_then(|idx| self.grid.extra_move_cost.get(idx).copied())
            .unwrap_or(0)
    }

    /// Returns the number of flowfields currently resident in the bounded LRU cache.
    #[must_use]
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// Returns the configured maximum LRU cache capacity.
    #[must_use]
    pub const fn cache_capacity(&self) -> usize {
        self.cache.capacity()
    }

    /// Invalidates all danger-weighted flowfield cache entries and cached route scores
    /// across all teams (e.g. after restoring `danger` from a snapshot; `P2CM-020`).
    pub fn invalidate_danger_cache(&mut self) {
        self.last_score = None;
        self.cache.invalidate_all_danger_entries();
    }

    /// Replaces the danger-map store atomically and invalidates all danger-weighted caches (`P2CM-020`).
    pub fn replace_danger_maps(&mut self, danger: danger_map::DangerMapStore) {
        self.danger = danger;
        self.invalidate_danger_cache();
    }

    /// Updates `team`'s deterministic danger map from known enemy `threats` and recent
    /// `death_heat`, decaying previous death heat and invalidating danger-weighted cache
    /// entries for `team` only when danger state actually changed (`P2CM-025`).
    pub fn update_danger_map(
        &mut self,
        team: TeamId,
        threats: &[ThreatSource],
        death_heat: &[(TilePos, u16)],
    ) {
        if self.danger.update(team, threats, death_heat) {
            self.last_score = None;
            self.cache.invalidate_team_danger_entries(team);
        }
    }

    /// Returns recent friendly casualty death heat at `tile` for `team` (`0` if out of bounds or none).
    #[must_use]
    pub fn death_heat_at(&self, team: TeamId, tile: TilePos) -> u16 {
        let Some(idx) = self.grid.tile_index(tile) else {
            return 0;
        };
        self.danger.death_heat_at_idx(team, idx)
    }

    /// Returns the stamped danger-map threat value at `tile` for `team` and `domain`
    /// (`0` if out of bounds or none).
    #[must_use]
    pub fn danger_threat_at(&self, team: TeamId, tile: TilePos, domain: MoveDomain) -> u16 {
        let Some(idx) = self.grid.tile_index(tile) else {
            return 0;
        };
        let terrain = self.grid.terrain_at_idx(idx);
        self.danger.threat_at_idx(team, idx, domain, terrain)
    }

    /// Updates the dynamic building obstacle grid from live occupied structure footprints
    /// (building obstacle clearance). Invalidates non-Air flowfields and cost views
    /// only when at least one blocked cell changes (`P2CM-022`: static terrain regions stay intact).
    pub fn set_building_obstacles(&mut self, footprints: &[crate::StructureFootprint]) -> bool {
        if !self.grid.set_building_obstacles(footprints) {
            return false;
        }
        self.dynamic_regions = std::array::from_fn(|_| None);
        self.cache.invalidate_non_air_entries();
        self.route_scratch
            .classic_costs
            .retain(|&bit, _| bit == (1 << 6));
        self.route_scratch
            .static_classic_costs
            .retain(|&bit, _| bit == (1 << 6));
        self.last_score = None;
        true
    }

    /// O(1) exact dynamic connectivity query (`Direct` non-corner-cutting 8-neighbor reachability
    /// is mathematically equivalent to 4-connected components of `passable_mask`).
    ///
    /// Eliminates full-map Dijkstra flowfield builds and `FlowFieldCache` thrashing during
    /// `AttackMove`/`Patrol` aggro reachability checks on obstacle maps.
    #[must_use]
    pub(crate) fn are_tiles_connected_ext(
        &mut self,
        from: TilePos,
        to: TilePos,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> Option<bool> {
        let bit = domain_pass_bit(domain, over_cliff);
        if (self.grid.uniform_passable_mask & bit) != 0 {
            return Some(
                self.grid.tile_index(from).is_some() && self.grid.tile_index(to).is_some(),
            );
        }
        let from_idx = self.grid.tile_index(from)?;
        let to_idx = self.grid.tile_index(to)?;
        if !self.grid.is_passable_idx_ext(to_idx, domain, over_cliff) {
            return Some(false);
        }
        if !self.grid.is_passable_idx_ext(from_idx, domain, over_cliff) {
            return None;
        }
        let slot = (bit.trailing_zeros() as usize).min(7);
        if !self.grid.has_blocked_buildings {
            let grid = &self.grid;
            let regions = self.regions[slot].get_or_insert_with(|| Regions::build(grid, bit));
            let fl = regions.labels[from_idx];
            let tl = regions.labels[to_idx];
            if fl == REGION_OVERFLOW_LABEL || tl == REGION_OVERFLOW_LABEL {
                return None;
            }
            return Some(fl != 0 && fl == tl);
        }
        let grid = &self.grid;
        let labels = self.dynamic_regions[slot]
            .get_or_insert_with(|| Regions::build_labels(grid, &grid.passable_mask, bit));
        let fl = labels[from_idx];
        let tl = labels[to_idx];
        if fl == REGION_OVERFLOW_LABEL || tl == REGION_OVERFLOW_LABEL {
            return None;
        }
        Some(fl != 0 && fl == tl)
    }

    /// Returns `true` if `tile` is currently occupied by a dynamic building obstacle.
    #[inline]
    #[must_use]
    pub fn is_building_blocked(&self, tile: TilePos) -> bool {
        self.grid
            .tile_index(tile)
            .is_some_and(|idx| self.grid.is_building_blocked_idx(idx))
    }

    /// Returns `true` if `tile` is statically passable for `(domain, over_cliff)` ignoring
    /// dynamic building obstacles.
    #[inline]
    #[must_use]
    pub fn is_terrain_passable_ext(
        &self,
        tile: TilePos,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        let bit = domain_pass_bit(domain, over_cliff);
        if (self.grid.static_uniform_passable_mask & bit) != 0 {
            return self.grid.tile_index(tile).is_some();
        }
        self.grid.tile_index(tile).is_some_and(|idx| {
            self.grid
                .is_terrain_passable_idx_ext(idx, domain, over_cliff)
        })
    }

    /// Returns `true` if every in-bounds tile on the map is passable for `(domain, over_cliff)`
    /// (including dynamic building obstacles).
    #[inline]
    #[must_use]
    pub(crate) const fn is_domain_uniformly_passable(
        &self,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        (self.grid.uniform_passable_mask & domain_pass_bit(domain, over_cliff)) != 0
    }

    /// Returns `true` if the static map contains any `TerrainKind::Bridge` tile.
    #[inline]
    #[must_use]
    pub(crate) const fn has_any_bridge(&self) -> bool {
        self.grid.has_any_bridge
    }

    /// Returns `true` if `tile` is a narrow chokepoint for `(domain, over_cliff)` (either
    /// pinched between opposite blocked sides or flanked by at least two blocked cardinal cells).
    #[inline]
    #[must_use]
    pub(crate) fn is_choke_tile(
        &self,
        tile: TilePos,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        if domain == MoveDomain::Air || self.is_domain_uniformly_passable(domain, over_cliff) {
            return false;
        }
        let bit = domain_pass_bit(domain, over_cliff);
        if let Some(idx) = self.grid.tile_index(tile) {
            let width = self.grid.width;
            let height = self.grid.height;
            #[expect(
                clippy::cast_sign_loss,
                reason = "tile_index validated tile.x >= 0 and tile.y >= 0"
            )]
            let (col, row) = (tile.x as usize, tile.y as usize);
            let mask = &self.grid.passable_mask;
            let left = col == 0 || (mask[idx - 1] & bit) == 0;
            let right = col + 1 >= width || (mask[idx + 1] & bit) == 0;
            let up = row == 0 || (mask[idx - width] & bit) == 0;
            let down = row + 1 >= height || (mask[idx + width] & bit) == 0;
            return (left && right)
                || (up && down)
                || (u8::from(left) + u8::from(right) + u8::from(up) + u8::from(down) >= 2);
        }
        let blocked = |dx: i32, dy: i32| {
            !self.is_tile_passable_ext(TilePos::new(tile.x + dx, tile.y + dy), domain, over_cliff)
        };
        let l = blocked(-1, 0);
        let r = blocked(1, 0);
        let u = blocked(0, -1);
        let d = blocked(0, 1);
        (l && r) || (u && d) || (u8::from(l) + u8::from(r) + u8::from(u) + u8::from(d) >= 2)
    }

    /// Returns `true` if every tile (and diagonal corner pair) along the Bresenham grid line
    /// from `start` to `end` is passable for `(domain, over_cliff)`, indexing `passable_mask`
    /// directly without per-step `TilePos -> tile_index` conversions.
    #[inline]
    #[must_use]
    pub(crate) fn is_grid_line_passable_ext(
        &self,
        start: TilePos,
        end: TilePos,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        let bit = domain_pass_bit(domain, over_cliff);
        if domain == MoveDomain::Air || (self.grid.uniform_passable_mask & bit) != 0 {
            return true;
        }
        let Some(mut idx) = self.grid.tile_index(start) else {
            return false;
        };
        let Some(end_idx) = self.grid.tile_index(end) else {
            return false;
        };
        let mask = &self.grid.passable_mask;
        if (mask[end_idx] & bit) == 0 {
            return false;
        }
        if idx == end_idx {
            return true;
        }
        // O(1) 2D blocked-tile prefix sum check: if the entire axis-aligned bounding box
        // `[min(start, end) ..= max(start, end)]` contains zero blocked tiles for `bit`, then
        // every tile and diagonal corner on the Bresenham line is guaranteed passable.
        let slot = (bit.trailing_zeros() as usize).min(7);
        let pref = &self.grid.blocked_prefix[slot];
        if !pref.is_empty() {
            let pw = self.grid.width + 1;
            #[expect(
                clippy::cast_sign_loss,
                reason = "tile_index validated start and end are non-negative and in-bounds"
            )]
            let (x0, x1, y0, y1) = (
                start.x.min(end.x) as usize,
                start.x.max(end.x) as usize + 1,
                start.y.min(end.y) as usize,
                start.y.max(end.y) as usize + 1,
            );
            let blocked = pref[y1 * pw + x1]
                .wrapping_add(pref[y0 * pw + x0])
                .wrapping_sub(pref[y0 * pw + x1])
                .wrapping_sub(pref[y1 * pw + x0]);
            if blocked == 0 {
                return true;
            }
        }
        let w = self.grid.width;
        let mut x = start.x;
        let mut y = start.y;
        let dx = (end.x - start.x).abs();
        let dy = (end.y - start.y).abs();
        let sx: i32 = if start.x < end.x { 1 } else { -1 };
        let sy: i32 = if start.y < end.y { 1 } else { -1 };
        let mut err = dx - dy;

        for _ in 0..=dx.saturating_add(dy).saturating_add(2) {
            if x == end.x && y == end.y {
                return true;
            }
            let e2 = err.saturating_mul(2);
            let step_x = e2 > -dy;
            let step_y = e2 < dx;
            let idx_x = if step_x {
                if sx > 0 { idx + 1 } else { idx - 1 }
            } else {
                idx
            };
            let next_idx = if step_y {
                if sy > 0 { idx_x + w } else { idx_x - w }
            } else {
                idx_x
            };
            if step_x && step_y {
                let idx_y = if sy > 0 { idx + w } else { idx - w };
                if (mask[idx_x] & bit) == 0 || (mask[idx_y] & bit) == 0 {
                    return false;
                }
            }
            if step_x {
                err -= dy;
                x += sx;
            }
            if step_y {
                err += dx;
                y += sy;
            }
            idx = next_idx;
            if (mask[idx] & bit) == 0 {
                return false;
            }
        }
        false
    }

    /// Returns `true` if `tile` is passable for a unit in `domain` with optional `over_cliff`
    /// spider capability (including water-bridge pass-through for `MoveDomain::Naval` and
    /// dynamic building obstacles).
    #[inline]
    #[must_use]
    pub fn is_tile_passable_ext(
        &self,
        tile: TilePos,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        let bit = domain_pass_bit(domain, over_cliff);
        if (self.grid.uniform_passable_mask & bit) != 0 {
            return self.grid.tile_index(tile).is_some();
        }
        self.grid
            .tile_index(tile)
            .is_some_and(|idx| self.grid.is_passable_idx_ext(idx, domain, over_cliff))
    }

    /// Resolve a waypoint on another island (or an impassable mid-ocean / cross-island
    /// goal with no cell of the mover's island within Chebyshev radius `4`) to the closest
    /// cell on the mover's own island (island-reachability invariant).
    /// Nearby blocked goals stay intact so the shoreline flowfield builds a smooth perimeter.
    /// The transient cache has no effect on order data or reachability scores.
    #[expect(
        clippy::too_many_lines,
        reason = "resolves static landmass connectivity with radius-25 column-major local scan and LRU approach cache"
    )]
    pub(crate) fn reachable_waypoint(
        &mut self,
        pos: Vec2Fx,
        goal: Vec2Fx,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> Vec2Fx {
        let grid = &self.grid;
        let bit = domain_pass_bit(domain, over_cliff);
        if grid.static_uniform_passable_mask & bit != 0 {
            return goal;
        }
        let dest = grid.world_to_tile(goal);
        let (Some(from), Some(to)) = (
            grid.tile_index(grid.world_to_tile(pos)),
            grid.tile_index(dest),
        ) else {
            return goal;
        };
        let slot = (bit.trailing_zeros() as usize).min(7);
        let regions = self.regions[slot].get_or_insert_with(|| Regions::build(grid, bit));
        let mut origin = regions.labels[from];
        if origin == 0 {
            let fx = from % grid.width;
            let fy = from / grid.width;
            for &(dx, dy, _) in &NEIGHBORS_8 {
                if let Some((nx, ny)) =
                    flowfield::offset_coords(fx, fy, dx, dy, grid.width, grid.height)
                {
                    let nlabel = regions.labels[ny * grid.width + nx];
                    if nlabel != 0 {
                        origin = nlabel;
                        break;
                    }
                }
            }
        }
        if origin == 0 || origin == REGION_OVERFLOW_LABEL || regions.labels[to] == origin {
            return goal;
        }
        let key = (origin, to);
        if let Some((cached_tile, last_used)) = regions.approaches.get_mut(&key) {
            regions.approach_clock = regions.approach_clock.saturating_add(1);
            *last_used = regions.approach_clock;
            return cached_tile.map_or(goal, |tile| tile.to_world_center(grid.tile_size));
        }
        if regions.labels[to] == 0 {
            // Preserve shoreline/perimeter flowfields for nearby blocked targets (e.g. a
            // building or coastal shore tile directly adjacent to the mover's own island).
            let tx = to % grid.width;
            let ty = to / grid.width;
            let mut near_origin = false;
            'near: for dy in -4..=4_i32 {
                for dx in -4..=4_i32 {
                    if let Some((nx, ny)) =
                        flowfield::offset_coords(tx, ty, dx, dy, grid.width, grid.height)
                        && regions.labels[ny * grid.width + nx] == origin
                    {
                        near_origin = true;
                        break 'near;
                    }
                }
            }
            if near_origin {
                if regions.approaches.len() >= DEFAULT_FLOWFIELD_CACHE_CAPACITY
                    && let Some((&evict_key, _)) = regions
                        .approaches
                        .iter()
                        .min_by_key(|(k, (_, last_used))| (*last_used, **k))
                {
                    regions.approaches.remove(&evict_key);
                }
                regions.approach_clock = regions.approach_clock.saturating_add(1);
                regions
                    .approaches
                    .insert(key, (None, regions.approach_clock));
                return goal;
            }
        }
        // P2CM-022: Column-major local radius-25 search around `dest` before whole-map fallback.
        let tx = to % grid.width;
        let ty = to / grid.width;
        let whole_map = grid.width.max(grid.height);
        let mut best_tile: Option<TilePos> = None;
        for range in [25_usize, whole_map] {
            let x_lo = tx.saturating_sub(range);
            let x_hi = (tx.saturating_add(range)).min(grid.width - 1);
            let y_lo = ty.saturating_sub(range);
            let y_hi = (ty.saturating_add(range)).min(grid.height - 1);
            let mut best: Option<(i64, TilePos)> = None;
            for col in x_lo..=x_hi {
                let col_i = i32::try_from(col).unwrap_or(0);
                let dx = i64::from(col_i - dest.x);
                let dx2 = dx * dx;
                for row in y_lo..=y_hi {
                    if regions.labels[row * grid.width + col] != origin {
                        continue;
                    }
                    let row_i = i32::try_from(row).unwrap_or(0);
                    let dy = i64::from(row_i - dest.y);
                    let d2 = dx2 + dy * dy;
                    if best.is_none_or(|(bd2, _)| d2 < bd2) {
                        best = Some((d2, TilePos::new(col_i, row_i)));
                    }
                }
            }
            if let Some((_, found)) = best {
                best_tile = Some(found);
                break;
            }
        }
        let tile = best_tile.unwrap_or_else(|| grid.tile_from_idx(from));
        if regions.approaches.len() >= DEFAULT_FLOWFIELD_CACHE_CAPACITY
            && let Some((&evict_key, _)) = regions
                .approaches
                .iter()
                .min_by_key(|(k, (_, last_used))| (*last_used, **k))
        {
            regions.approaches.remove(&evict_key);
        }
        regions.approach_clock = regions.approach_clock.saturating_add(1);
        regions
            .approaches
            .insert(key, (Some(tile), regions.approach_clock));
        tile.to_world_center(grid.tile_size)
    }

    /// Returns `true` if `tile` is a water-spanning bridge (`Naval` vessels can sail underneath).
    #[must_use]
    pub fn is_water_bridge_tile(&self, tile: TilePos) -> bool {
        self.grid
            .tile_index(tile)
            .is_some_and(|idx| self.grid.is_water_bridge_idx(idx))
    }

    /// Samples the deterministic `Q16.16` steering velocity vector for a unit at world
    /// position `pos` navigating toward `goal` under `policy`.
    ///
    /// Queries are pure and independent of flowfield LRU residency or call interleaving.
    /// Callers requiring stateful heading-aware waypoint lists should use [`ClassicPathSolver`].
    /// Returns a unit-length vector scaled by terrain speed factor (`<= 1.0`), or
    /// [`Vec2Fx::ZERO`] when already at the destination, safely holding, or unreachable.
    #[must_use]
    pub fn sample_velocity(
        &mut self,
        domain: MoveDomain,
        team: TeamId,
        pos: Vec2Fx,
        goal: TilePos,
        policy: RoutePolicy,
    ) -> Vec2Fx {
        self.sample_velocity_ext(domain, team, pos, goal, policy, false)
    }

    /// Extended [`Self::sample_velocity`] supporting cliff-climbing (`over_cliff`) units such as
    /// `Experimental Spider` and `Modular Spider`.
    #[must_use]
    pub fn sample_velocity_ext(
        &mut self,
        domain: MoveDomain,
        team: TeamId,
        pos: Vec2Fx,
        goal: TilePos,
        policy: RoutePolicy,
        over_cliff: bool,
    ) -> Vec2Fx {
        self.sample_flow_velocity_ext(domain, team, pos, goal, policy, over_cliff)
    }

    /// Pure flowfield steering vector at `pos` toward `goal`, independent of cache residency.
    pub(crate) fn sample_flow_velocity_ext(
        &mut self,
        domain: MoveDomain,
        team: TeamId,
        pos: Vec2Fx,
        goal: TilePos,
        policy: RoutePolicy,
        over_cliff: bool,
    ) -> Vec2Fx {
        let raw_tile = if self.grid.tile_size.to_raw() == Fixed::ONE.to_raw() {
            TilePos::new(pos.x.to_int_floor(), pos.y.to_int_floor())
        } else {
            TilePos::from_world(pos, self.grid.tile_size)
        };
        let tile = self.grid.clamp_tile(raw_tile);

        if policy == RoutePolicy::HoldSafe {
            let dir = flowfield::local_downhill_escape_dir(
                &self.grid,
                &self.danger,
                team,
                domain,
                over_cliff,
                tile,
                &mut self.ff_scratch,
            );
            return flowfield::apply_terrain_speed_scale(dir, &self.grid, tile, domain, over_cliff);
        }

        let Some(tile_idx) = self.grid.tile_index(tile) else {
            return Vec2Fx::ZERO;
        };

        let clamped_goal = self.grid.clamp_tile(goal);
        if let Some(escape) =
            self.escape_building_tile_dir(tile, tile_idx, clamped_goal, domain, over_cliff)
        {
            return escape;
        }
        if tile == clamped_goal && policy != RoutePolicy::StageEscort {
            let center = clamped_goal.to_world_center(self.grid.tile_size);
            let delta = center - pos;
            let arrive_eps = Fixed::from_raw((self.grid.tile_size.to_raw() >> 3).max(1));
            if delta.length() <= arrive_eps {
                return Vec2Fx::ZERO;
            }
            return flowfield::apply_terrain_speed_scale(
                delta.normalized_or_zero(),
                &self.grid,
                tile,
                domain,
                over_cliff,
            );
        }

        let key =
            flowfield::FlowFieldKey::normalized_ext(domain, team, clamped_goal, policy, over_cliff);
        let field = self
            .cache
            .get_or_build(key, &self.grid, &self.danger, &mut self.ff_scratch);
        if field.dir_at(tile_idx) == flowfield::DIR_GOAL {
            return Vec2Fx::ZERO;
        }
        let dir_from_field = field.sample_unit_dir(tile_idx);

        let final_dir = if policy == RoutePolicy::Retreat {
            let tile_threat = self.danger.threat_at_idx(
                team,
                tile_idx,
                domain,
                self.grid.terrain_at_idx(tile_idx),
            );
            if tile_threat > 0 {
                let escape = flowfield::local_downhill_escape_dir(
                    &self.grid,
                    &self.danger,
                    team,
                    domain,
                    over_cliff,
                    tile,
                    &mut self.ff_scratch,
                );
                if escape != Vec2Fx::ZERO && dir_from_field != Vec2Fx::ZERO {
                    (dir_from_field + escape).normalized_or_zero()
                } else if escape != Vec2Fx::ZERO {
                    escape
                } else {
                    dir_from_field
                }
            } else {
                dir_from_field
            }
        } else {
            dir_from_field
        };

        flowfield::apply_terrain_speed_scale(final_dir, &self.grid, tile, domain, over_cliff)
    }

    /// Returns `vec_normalized_or_zero(self.sample_flow_velocity_ext(...))` bit-for-bit identically,
    /// using the flowfield's pre-normalized unit-direction table to eliminate `isqrt` and division
    /// on standard-cost tiles (`cost <= BASE_MOVE_COST`).
    pub(crate) fn sample_flow_unit_dir_ext(
        &mut self,
        domain: MoveDomain,
        team: TeamId,
        pos: Vec2Fx,
        goal: TilePos,
        policy: RoutePolicy,
        over_cliff: bool,
    ) -> Vec2Fx {
        if policy != RoutePolicy::HoldSafe && policy != RoutePolicy::Retreat {
            let raw_tile = if self.grid.tile_size.to_raw() == Fixed::ONE.to_raw() {
                TilePos::new(pos.x.to_int_floor(), pos.y.to_int_floor())
            } else {
                TilePos::from_world(pos, self.grid.tile_size)
            };
            let tile = self.grid.clamp_tile(raw_tile);
            let clamped_goal = self.grid.clamp_tile(goal);
            if tile != clamped_goal
                && let Some(tile_idx) = self.grid.tile_index(tile)
                && (domain == MoveDomain::Air
                    || self.grid.is_passable_idx_ext(tile_idx, domain, over_cliff))
            {
                let cost_ok = domain == MoveDomain::Air || self.grid.max_extra_move_cost == 0 || {
                    let cost = self
                        .grid
                        .terrain_speed_cost_ext(tile_idx, domain, over_cliff);
                    cost == IMPASSABLE_COST || cost <= BASE_MOVE_COST
                };
                if cost_ok {
                    let key = flowfield::FlowFieldKey::normalized_ext(
                        domain,
                        team,
                        clamped_goal,
                        policy,
                        over_cliff,
                    );
                    let field = self.cache.get_or_build(
                        key,
                        &self.grid,
                        &self.danger,
                        &mut self.ff_scratch,
                    );
                    if field.dir_at(tile_idx) == flowfield::DIR_GOAL {
                        return Vec2Fx::ZERO;
                    }
                    return field.sample_renorm_unit_dir(tile_idx);
                }
            }
        }
        let sampled = self.sample_flow_velocity_ext(domain, team, pos, goal, policy, over_cliff);
        if sampled == Vec2Fx::ZERO {
            Vec2Fx::ZERO
        } else {
            crate::fast_math::vec_normalized_or_zero(sampled)
        }
    }

    /// Returns an unblocked escape steering direction when a non-air unit stands inside a
    /// dynamic building footprint (including interior tiles of 3x3 / 5x5 structures).
    #[must_use]
    pub(crate) fn escape_building_dir_at(
        &self,
        pos: Vec2Fx,
        goal: TilePos,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> Option<Vec2Fx> {
        let raw_tile = if self.grid.tile_size.to_raw() == Fixed::ONE.to_raw() {
            TilePos::new(pos.x.to_int_floor(), pos.y.to_int_floor())
        } else {
            TilePos::from_world(pos, self.grid.tile_size)
        };
        let tile = self.grid.clamp_tile(raw_tile);
        let tile_idx = self.grid.tile_index(tile)?;
        let clamped_goal = self.grid.clamp_tile(goal);
        self.escape_building_tile_dir(tile, tile_idx, clamped_goal, domain, over_cliff)
    }

    fn escape_building_tile_dir(
        &self,
        tile: TilePos,
        tile_idx: usize,
        clamped_goal: TilePos,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> Option<Vec2Fx> {
        if domain == MoveDomain::Air || self.grid.is_passable_idx_ext(tile_idx, domain, over_cliff)
        {
            return None;
        }
        let tx = tile_idx % self.grid.width;
        let ty = tile_idx / self.grid.width;
        let mut best_vec: Option<([i8; 2], i64)> = None;
        for (dir_i, &(dx, dy, _)) in NEIGHBORS_8.iter().enumerate() {
            let Some((nx, ny)) =
                flowfield::offset_coords(tx, ty, dx, dy, self.grid.width, self.grid.height)
            else {
                continue;
            };
            let nidx = ny * self.grid.width + nx;
            if !self.grid.is_passable_idx_ext(nidx, domain, over_cliff) {
                continue;
            }
            let gdx = i64::from(i32::try_from(nx).unwrap_or(0) - clamped_goal.x);
            let gdy = i64::from(i32::try_from(ny).unwrap_or(0) - clamped_goal.y);
            let d2 = gdx * gdx + gdy * gdy;
            if best_vec.is_none_or(|(_, bd2)| d2 < bd2) {
                best_vec = Some((NEIGHBOR_VECS_8[dir_i], d2));
            }
        }
        if let Some(([vx, vy], _)) = best_vec {
            let dir = Vec2Fx::new(
                Fixed::from_raw(i32::from(vx) << 9),
                Fixed::from_raw(i32::from(vy) << 9),
            )
            .normalized_or_zero();
            return Some(flowfield::apply_terrain_speed_scale(
                dir, &self.grid, tile, domain, over_cliff,
            ));
        }
        // Interior of a 3x3 or 5x5 building where all immediate 8-neighbors are also blocked:
        // scan outward rings (`r = 2..=6`) for the nearest unblocked passable tile.
        for r in 2..=6_i32 {
            let mut best_target: Option<(i32, i32, i64)> = None;
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx.abs().max(dy.abs()) != r {
                        continue;
                    }
                    let Some((nx, ny)) =
                        flowfield::offset_coords(tx, ty, dx, dy, self.grid.width, self.grid.height)
                    else {
                        continue;
                    };
                    let nidx = ny * self.grid.width + nx;
                    if !self.grid.is_passable_idx_ext(nidx, domain, over_cliff) {
                        continue;
                    }
                    let gdx = i64::from(i32::try_from(nx).unwrap_or(0) - clamped_goal.x);
                    let gdy = i64::from(i32::try_from(ny).unwrap_or(0) - clamped_goal.y);
                    let d2 = gdx * gdx + gdy * gdy;
                    if best_target.is_none_or(|(_, _, bd2)| d2 < bd2) {
                        best_target = Some((dx, dy, d2));
                    }
                }
            }
            if let Some((dx, dy, _)) = best_target {
                let dir = Vec2Fx::new(
                    Fixed::from_i32_saturating(dx),
                    Fixed::from_i32_saturating(dy),
                )
                .normalized_or_zero();
                return Some(flowfield::apply_terrain_speed_scale(
                    dir, &self.grid, tile, domain, over_cliff,
                ));
            }
        }
        None
    }

    /// Evaluates `[Direct, SafeFlank, StageEscort, HoldSafe]` candidate routes from `start`
    /// to `goal` for `crates/ai` in `< 1 ms` on `128x128` maps.
    #[must_use]
    pub fn score_candidate_routes(
        &mut self,
        domain: MoveDomain,
        team: TeamId,
        start: TilePos,
        goal: TilePos,
    ) -> [RouteCandidate; 4] {
        self.score_candidate_routes_ext(domain, team, start, goal, false)
    }

    /// Extended [`Self::score_candidate_routes`] supporting cliff-climbing (`over_cliff`) units.
    #[must_use]
    pub fn score_candidate_routes_ext(
        &mut self,
        domain: MoveDomain,
        team: TeamId,
        start: TilePos,
        goal: TilePos,
        over_cliff: bool,
    ) -> [RouteCandidate; 4] {
        let query = routes::RouteQuery {
            domain,
            team,
            start,
            goal,
            over_cliff,
        };
        if let Some((previous, scores)) = self.last_score
            && query == previous
        {
            return scores;
        }
        let scores = routes::score_candidate_routes(
            &self.grid,
            &self.danger,
            &mut self.route_scratch,
            query,
        );
        self.last_score = Some((query, scores));
        scores
    }

    /// Fast `0 ms` check enabling smart-pathing to skip route refinement when moving across
    /// completely safe territory.
    #[must_use]
    pub fn has_threat_on_direct_path(
        &mut self,
        domain: MoveDomain,
        team: TeamId,
        start: TilePos,
        goal: TilePos,
    ) -> bool {
        self.has_threat_on_direct_path_ext(domain, team, start, goal, false)
    }

    /// Extended [`Self::has_threat_on_direct_path`] supporting cliff-climbing (`over_cliff`) units.
    #[must_use]
    pub fn has_threat_on_direct_path_ext(
        &mut self,
        domain: MoveDomain,
        team: TeamId,
        start: TilePos,
        goal: TilePos,
        over_cliff: bool,
    ) -> bool {
        routes::has_threat_on_direct_path(
            &self.grid,
            &self.danger,
            &mut self.route_scratch,
            routes::RouteQuery {
                domain,
                team,
                start,
                goal,
                over_cliff,
            },
        )
    }

    /// Deterministic boids separation steering for air units.
    #[must_use]
    pub fn air_separation(&self, pos: Vec2Fx, neighbors: &[Vec2Fx], radius: Fixed) -> Vec2Fx {
        let _ = self;
        air_steering::air_separation(pos, neighbors, radius)
    }

    /// Seeded deterministic boids separation steering breaking exact overlaps asymmetrically (`P2CM-053`).
    #[must_use]
    pub(crate) fn air_separation_seeded(
        &self,
        pos: Vec2Fx,
        neighbors: &[Vec2Fx],
        radius: Fixed,
        seed: u32,
    ) -> Vec2Fx {
        let _ = self;
        air_steering::air_separation_seeded(pos, neighbors, radius, seed)
    }

    /// Computes deterministic `Q16.16` squad formation offsets oriented along `heading`.
    #[must_use]
    pub fn compute_formation_offsets(
        count: usize,
        formation: Formation,
        heading: AngleFx,
        spacing: Fixed,
    ) -> Vec<Vec2Fx> {
        formations::compute_formation_offsets(count, formation, heading, spacing)
    }

    /// Computes a canonical cache-independent BLAKE3 digest of terrain, dynamic building
    /// obstacles, and danger-map state.
    #[must_use]
    pub fn blake3_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"rw-pathing-state-v1");
        self.grid.hash_into(&mut hasher);
        self.danger.hash_into(&mut hasher);
        *hasher.finalize().as_bytes()
    }
}

#[must_use]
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

#[cfg(test)]
mod perf5_tests {
    use super::*;

    #[test]
    fn perf5_u16_regions_cache_near_origin_blocked_goal_bit_identically() {
        let mut map = MapData::new(32, 32, TerrainKind::IndustrialFloor);
        // Carve a deep water channel from x = 12..32 so (13, 10) is blocked near origin (10, 10)
        // while (28, 10) is far blocked (> radius 4 from landmass 1).
        for y in 0..32_i32 {
            for x in 12..32_i32 {
                let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        let mut engine = PathingEngine::new(&map);
        let origin = Vec2Fx::from_ints(10, 10);
        let near_blocked = Vec2Fx::new(Fixed::from_ratio(263, 20), Fixed::from_ratio(207, 20));
        let first = engine.reachable_waypoint(origin, near_blocked, MoveDomain::Land, false);
        assert_eq!(
            first, near_blocked,
            "blocked shoreline within radius 4 must preserve exact sub-tile caller goal"
        );
        // Second query hits `regions.approaches` `None` cache entry with identical sub-tile result.
        let second = engine.reachable_waypoint(origin, near_blocked, MoveDomain::Land, false);
        assert_eq!(second, near_blocked);

        // Far blocked goal (> radius 4) snaps to shoreline tile (11, 10) and caches `Some(tile)`.
        let far_blocked = Vec2Fx::from_ints(28, 10);
        let snapped_1 = engine.reachable_waypoint(origin, far_blocked, MoveDomain::Land, false);
        let snapped_2 = engine.reachable_waypoint(origin, far_blocked, MoveDomain::Land, false);
        assert_eq!(snapped_1, snapped_2);
        assert_eq!(
            engine.grid.world_to_tile(snapped_1),
            TilePos::new(11, 10),
            "far blocked target must snap to closest tile on origin's landmass"
        );
    }
}
