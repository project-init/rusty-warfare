//! Connected travel using public terrain and observed footprints only.

use super::{
    BakedRegistry, Fixed, MapData, MoveDomain, TeamPerception, TilePos, UnitSnapshot, Vec2Fx,
    WorldRenderSnapshot, fog_tile_bit, is_tile_build_passable, symmetric_forward_dir,
    symmetric_local_tie_key, tile_dist_sq,
};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

#[derive(Debug, Default)]
pub(crate) struct RouteCache {
    water_bridges: Option<([u8; 32], Arc<Vec<bool>>)>,
    routes: BTreeMap<MoveDomain, (u64, Arc<Routes>)>,
}

impl RouteCache {
    pub fn clear(&mut self) {
        self.water_bridges = None;
        self.routes.clear();
    }

    pub fn water_bridges_for(&mut self, map: &MapData) -> Arc<Vec<bool>> {
        let hash = map.content_hash();
        if let Some((cached_hash, ref mask)) = self.water_bridges
            && cached_hash == hash
        {
            return Arc::clone(mask);
        }
        let mask = Arc::new(rw_sim::compute_water_bridge_mask(
            map.width, map.height, &map.tiles,
        ));
        self.water_bridges = Some((hash, Arc::clone(&mask)));
        mask
    }

    pub fn get(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        map: Option<&MapData>,
        perception: &TeamPerception<'_>,
        domain: MoveDomain,
    ) -> Arc<Routes> {
        let map_hash = map.map(MapData::content_hash);
        let key = route_cache_key(snapshot, map_hash, perception, domain);
        if let Some((cached_key, cached)) = self.routes.get(&domain)
            && *cached_key == key
        {
            return Arc::clone(cached);
        }
        let bridges = if domain == MoveDomain::Naval {
            map.map(|m| self.water_bridges_for(m))
        } else {
            None
        };
        let built = Arc::new(Routes::new_with_bridges(
            snapshot,
            map,
            perception,
            domain,
            bridges.as_deref().map(Vec::as_slice),
        ));
        self.routes.insert(domain, (key, Arc::clone(&built)));
        built
    }
}

fn route_cache_key(
    snapshot: &WorldRenderSnapshot,
    map_hash: Option<[u8; 32]>,
    perception: &TeamPerception<'_>,
    domain: MoveDomain,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, u64::from(snapshot.map_width));
    mix(&mut h, u64::from(snapshot.map_height));
    mix(
        &mut h,
        match domain {
            MoveDomain::Land => 1,
            MoveDomain::Naval => 2,
            MoveDomain::Hover => 3,
            MoveDomain::Amphibious => 4,
            MoveDomain::Air => 5,
        },
    );
    if let Some(hash) = map_hash {
        mix(&mut h, 1);
        for chunk in hash.as_chunks::<8>().0 {
            mix(&mut h, u64::from_le_bytes(*chunk));
        }
    } else {
        mix(&mut h, 0);
        mix(&mut h, snapshot.elevation.len() as u64);
        for &e in &snapshot.elevation {
            mix(&mut h, u64::from(e));
        }
        mix(&mut h, snapshot.road_mask.len() as u64);
        for &r in &snapshot.road_mask {
            mix(&mut h, u64::from(r));
        }
    }
    mix(&mut h, perception.known_sites.len() as u64);
    for &(layout, anchor) in &perception.known_sites {
        let fp = layout.blocking(anchor, domain);
        mix(&mut h, u64::from(fp.min.x.cast_unsigned()));
        mix(&mut h, u64::from(fp.min.y.cast_unsigned()));
        mix(&mut h, u64::from(fp.max.x.cast_unsigned()));
        mix(&mut h, u64::from(fp.max.y.cast_unsigned()));
    }
    h
}

const WATER_BLOCK_SIZE: i32 = 8;

type FiringPointRank = (i64, std::cmp::Reverse<i64>, (i64, i64));

#[derive(Clone, Copy, Debug)]
struct RegionBlock {
    bx: u16,
    by: u16,
    max_clearance: u8,
}

#[derive(Debug)]
struct RegionIndex {
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    coarse_w: usize,
    coarse_bits: Vec<u64>,
    blocks: Vec<RegionBlock>,
}

impl RegionIndex {
    fn has_block(&self, bx: usize, by: usize) -> bool {
        let bit = by.saturating_mul(self.coarse_w).saturating_add(bx);
        self.coarse_bits
            .get(bit >> 6)
            .is_some_and(|w| ((w >> (bit & 63)) & 1) != 0)
    }

    fn block_min_dist_sq(bx: u16, by: u16, map_w: i32, map_h: i32, goal: TilePos) -> i64 {
        let x0 = i32::from(bx).saturating_mul(WATER_BLOCK_SIZE);
        let y0 = i32::from(by).saturating_mul(WATER_BLOCK_SIZE);
        let x1 = (x0 + WATER_BLOCK_SIZE - 1).min(map_w.saturating_sub(1));
        let y1 = (y0 + WATER_BLOCK_SIZE - 1).min(map_h.saturating_sub(1));
        let dx = if goal.x < x0 {
            i64::from(x0 - goal.x)
        } else if goal.x > x1 {
            i64::from(goal.x - x1)
        } else {
            0
        };
        let dy = if goal.y < y0 {
            i64::from(y0 - goal.y)
        } else if goal.y > y1 {
            i64::from(goal.y - y1)
        } else {
            0
        };
        dx * dx + dy * dy
    }
}

/// Pre-extracted naval weapon capabilities for one cohort lead ship (`P4AH-003`) so firing-point
/// evaluation across multiple candidate enemies performs zero heap allocations per enemy.
pub(crate) struct ShipNavalWeapons<'a> {
    margin: i32,
    specs: Vec<ShipWeaponSpec<'a>>,
}

struct ShipWeaponSpec<'a> {
    weapon: &'a rw_types::WeaponProto,
    min_range: Fixed,
    range: Fixed,
    submerged_target_only: bool,
    hits_submerged: bool,
    hits_submerged_only_when_submerged: bool,
}

impl<'a> ShipNavalWeapons<'a> {
    pub fn prepare(ship: &UnitSnapshot, size: Fixed, registry: &'a BakedRegistry) -> Option<Self> {
        let proto = registry.unit(ship.unit_type)?;
        let margin = (proto.radius / size).to_int_floor();
        let mut specs = Vec::with_capacity(proto.weapons.len());
        for &wid in &proto.weapons {
            let Some(weapon) = registry.weapon(wid) else {
                continue;
            };
            let profile = rw_sim::WeaponSimProfile::derive_from_proto(weapon);
            if profile.requires_shooter_submerged && !ship.is_submerged {
                continue;
            }
            let range = if ship.is_submerged {
                proto
                    .traits
                    .submerged_range_override
                    .unwrap_or(profile.effective_range)
            } else {
                profile.effective_range
            };
            specs.push(ShipWeaponSpec {
                weapon,
                min_range: profile.min_range,
                range,
                submerged_target_only: profile.submerged_target_only,
                hits_submerged: profile.hits_submerged,
                hits_submerged_only_when_submerged: profile.hits_submerged_only_when_submerged,
            });
        }
        Some(Self { margin, specs })
    }

    fn weapon_bounds_for_enemy<'b>(
        &'b self,
        ship: &'b UnitSnapshot,
        enemy: &'b UnitSnapshot,
        target_radius: Fixed,
    ) -> impl Iterator<Item = (Fixed, Fixed)> + 'b {
        self.specs.iter().filter_map(move |spec| {
            if !spec.weapon.can_target_domains.contains(&enemy.move_domain)
                || (spec.submerged_target_only && !enemy.is_submerged)
                || (enemy.is_submerged
                    && (!spec.hits_submerged
                        || (spec.hits_submerged_only_when_submerged && !ship.is_submerged)))
            {
                return None;
            }
            Some((
                spec.min_range,
                spec.weapon.reach_from_center(spec.range, target_radius),
            ))
        })
    }
}

#[derive(Debug)]
pub(crate) struct Routes {
    width: u16,
    height: u16,
    labels: Vec<usize>,
    /// Precomputed Chebyshev clearance (max `margin` such that the `(2*margin+1)` square around
    /// each tile stays within the same region), making `clear()` `O(1)` (`P2AH-045`).
    clearance: Vec<u8>,
    regions: Vec<RegionIndex>,
}

impl Routes {
    #[expect(
        clippy::too_many_lines,
        reason = "builds passability mask, Chebyshev clearance transform, and connected regions in one cohesive pass"
    )]
    fn new_with_bridges(
        snapshot: &WorldRenderSnapshot,
        map: Option<&MapData>,
        perception: &TeamPerception<'_>,
        domain: MoveDomain,
        bridges: Option<&[bool]>,
    ) -> Self {
        let width = snapshot.map_width;
        let height = snapshot.map_height;
        let len = usize::from(width) * usize::from(height);
        let mut routes = Self {
            width,
            height,
            labels: vec![0; len],
            clearance: vec![0; len],
            regions: Vec::new(),
        };
        for y in 0..i32::from(height) {
            for x in 0..i32::from(width) {
                let t = TilePos::new(x, y);
                let Some(i) = routes.index(t) else { continue };
                let pass = map.map_or_else(
                    || is_tile_build_passable(snapshot, None, &[], t, domain, false),
                    |m| {
                        rw_sim::pathing::terrain_passable_at(m, t, domain, false)
                            || bridges
                                .and_then(|mask| mask.get(i))
                                .copied()
                                .unwrap_or(false)
                    },
                );
                if pass {
                    routes.labels[i] = usize::MAX;
                }
            }
        }
        for &(layout, anchor) in &perception.known_sites {
            for t in layout.blocking(anchor, domain).tiles() {
                if let Some(i) = routes.index(t) {
                    routes.labels[i] = 0;
                }
            }
        }
        let mut region_count = 0_usize;
        let mut queue = VecDeque::new();
        for i in 0..routes.labels.len() {
            if routes.labels[i] != usize::MAX {
                continue;
            }
            region_count = region_count.saturating_add(1);
            let label = region_count;
            routes.labels[i] = label;
            let w = usize::from(width);
            queue.push_back(TilePos::new(
                i32::try_from(i % w).unwrap_or_default(),
                i32::try_from(i / w).unwrap_or_default(),
            ));
            while let Some(t) = queue.pop_front() {
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let n = TilePos::new(t.x + dx, t.y + dy);
                    if let Some(j) = routes.index(n)
                        && routes.labels[j] == usize::MAX
                    {
                        routes.labels[j] = label;
                        queue.push_back(n);
                    }
                }
            }
        }

        // Precompute exact Chebyshev distance transform (`clearance[i] = max margin` whose full
        // `(2m+1) x (2m+1)` box lies inside the same region) via one O(W*H) multi-source BFS.
        let w = i32::from(width);
        let h = i32::from(height);
        let mut dist = vec![u8::MAX; len];
        let mut bfs: VecDeque<(i32, i32)> = VecDeque::new();
        for y in 0..h {
            for x in 0..w {
                let idx = usize::try_from(y).unwrap_or(0) * usize::from(width)
                    + usize::try_from(x).unwrap_or(0);
                let lbl = routes.labels[idx];
                if lbl == 0 {
                    continue;
                }
                let is_border = x == 0
                    || y == 0
                    || x + 1 == w
                    || y + 1 == h
                    || [
                        (-1, -1),
                        (0, -1),
                        (1, -1),
                        (-1, 0),
                        (1, 0),
                        (-1, 1),
                        (0, 1),
                        (1, 1),
                    ]
                    .iter()
                    .any(|&(dx, dy)| {
                        let nx = x + dx;
                        let ny = y + dy;
                        let nidx = usize::try_from(ny).unwrap_or(0) * usize::from(width)
                            + usize::try_from(nx).unwrap_or(0);
                        routes.labels[nidx] != lbl
                    });
                if is_border {
                    dist[idx] = 0;
                    bfs.push_back((x, y));
                }
            }
        }
        while let Some((x, y)) = bfs.pop_front() {
            let idx = usize::try_from(y).unwrap_or(0) * usize::from(width)
                + usize::try_from(x).unwrap_or(0);
            let cur = dist[idx];
            if cur >= 16 {
                continue;
            }
            let next_d = cur.saturating_add(1);
            let lbl = routes.labels[idx];
            for (dx, dy) in [
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ] {
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || ny < 0 || nx >= w || ny >= h {
                    continue;
                }
                let nidx = usize::try_from(ny).unwrap_or(0) * usize::from(width)
                    + usize::try_from(nx).unwrap_or(0);
                if routes.labels[nidx] == lbl && dist[nidx] > next_d {
                    dist[nidx] = next_d;
                    bfs.push_back((nx, ny));
                }
            }
        }
        for (i, &d) in dist.iter().enumerate() {
            routes.clearance[i] = if routes.labels[i] == 0 {
                0
            } else if d == u8::MAX {
                16
            } else {
                d
            };
        }

        // Build per-region coarse 8x8 tile block indices (`P4AH-003`) so `waypoint` prunes
        // distant ocean blocks early and `firing_point` skips dry blocks in O(1).
        let block_sz = usize::try_from(WATER_BLOCK_SIZE).unwrap_or(8);
        let coarse_w = usize::from(width).div_ceil(block_sz).max(1);
        let coarse_h = usize::from(height).div_ceil(block_sz).max(1);
        let coarse_cells = coarse_w.saturating_mul(coarse_h);
        let coarse_words = coarse_cells.div_ceil(64);
        let mut region_min_x = vec![i32::MAX; region_count];
        let mut region_max_x = vec![i32::MIN; region_count];
        let mut region_min_y = vec![i32::MAX; region_count];
        let mut region_max_y = vec![i32::MIN; region_count];
        let mut region_coarse_bits: Vec<Vec<u64>> = vec![vec![0_u64; coarse_words]; region_count];
        let mut region_block_max_clear: Vec<std::collections::BTreeMap<(u16, u16), u8>> =
            vec![std::collections::BTreeMap::new(); region_count];

        let map_w = usize::from(width);
        for y in 0..usize::from(height) {
            let by = u16::try_from(y / block_sz).unwrap_or(0);
            let yi = i32::try_from(y).unwrap_or(0);
            let row_off = y.saturating_mul(map_w);
            for x in 0..map_w {
                let idx = row_off.saturating_add(x);
                let Some(region) = routes.labels[idx].checked_sub(1) else {
                    continue;
                };
                let xi = i32::try_from(x).unwrap_or(0);
                region_min_x[region] = region_min_x[region].min(xi);
                region_max_x[region] = region_max_x[region].max(xi);
                region_min_y[region] = region_min_y[region].min(yi);
                region_max_y[region] = region_max_y[region].max(yi);
                let bx = u16::try_from(x / block_sz).unwrap_or(0);
                let bit = usize::from(by)
                    .saturating_mul(coarse_w)
                    .saturating_add(usize::from(bx));
                if let Some(word) = region_coarse_bits[region].get_mut(bit >> 6) {
                    *word |= 1_u64 << (bit & 63);
                }
                let clr = routes.clearance[idx];
                region_block_max_clear[region]
                    .entry((by, bx))
                    .and_modify(|prev| {
                        if clr > *prev {
                            *prev = clr;
                        }
                    })
                    .or_insert(clr);
            }
        }

        routes.regions = (0..region_count)
            .map(|r| {
                let blocks = region_block_max_clear[r]
                    .iter()
                    .map(|(&(by, bx), &max_clearance)| RegionBlock {
                        bx,
                        by,
                        max_clearance,
                    })
                    .collect();
                RegionIndex {
                    min_x: region_min_x[r],
                    max_x: region_max_x[r],
                    min_y: region_min_y[r],
                    max_y: region_max_y[r],
                    coarse_w,
                    coarse_bits: std::mem::take(&mut region_coarse_bits[r]),
                    blocks,
                }
            })
            .collect();
        routes
    }

    fn index(&self, t: TilePos) -> Option<usize> {
        let (x, y) = (u16::try_from(t.x).ok()?, u16::try_from(t.y).ok()?);
        (x < self.width && y < self.height)
            .then(|| usize::from(y) * usize::from(self.width) + usize::from(x))
    }

    pub fn region(&self, tile: TilePos) -> Option<usize> {
        self.labels.get(self.index(tile)?)?.checked_sub(1)
    }

    /// Resolves `tile`'s water region directly or snaps shoreline/structure-edge ships to the
    /// nearest navigable water region within Chebyshev radius 2 (`P4AH-007`).
    pub fn nearest_region(&self, tile: TilePos) -> Option<usize> {
        if let Some(r) = self.region(tile) {
            return Some(r);
        }
        for radius in 1..=2_i32 {
            let mut best: Option<(i64, i32, i32, usize)> = None;
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    if dx.abs().max(dy.abs()) != radius {
                        continue;
                    }
                    let cand = TilePos::new(tile.x + dx, tile.y + dy);
                    if let Some(region) = self.region(cand) {
                        let key = (tile_dist_sq(cand, tile), cand.y, cand.x, region);
                        if best.is_none_or(|prev| key < prev) {
                            best = Some(key);
                        }
                    }
                }
            }
            if let Some((_, _, _, region)) = best {
                return Some(region);
            }
        }
        None
    }

    pub fn connected(&self, start: TilePos, goal: TilePos) -> bool {
        self.region(start)
            .is_some_and(|id| self.region(goal) == Some(id))
    }

    fn clear(&self, region: usize, t: TilePos, margin: i32) -> bool {
        let Some(idx) = self.index(t) else {
            return false;
        };
        if self.labels.get(idx).and_then(|l| l.checked_sub(1)) != Some(region) {
            return false;
        }
        if margin <= 0 {
            return true;
        }
        let req = u8::try_from(margin).unwrap_or(u8::MAX);
        if req <= 16 {
            return self.clearance.get(idx).is_some_and(|&c| c >= req);
        }
        (-margin..=margin).all(|y| {
            (-margin..=margin).all(|x| self.region(TilePos::new(t.x + x, t.y + y)) == Some(region))
        })
    }

    pub fn waypoint(
        &self,
        ship: &UnitSnapshot,
        goal: Vec2Fx,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        scout: bool,
        avoid: Option<TilePos>,
    ) -> Option<Vec2Fx> {
        let size = snapshot.tile_size;
        let start = TilePos::from_world(ship.pos, size);
        let region = self.nearest_region(start)?;
        let goal = TilePos::from_world(goal, size);
        let fog = snapshot
            .fog
            .iter()
            .find(|f| f.team == ship.team && !f.reveal_all);
        let margin = (registry.unit(ship.unit_type)?.radius / size).to_int_floor();

        // Fast path: if `goal` itself is clear, not avoided, and satisfies `scout`, distance 0 is optimal.
        if (!scout
            || fog.is_some_and(|f| !fog_tile_bit(&f.explored, self.width, self.height, goal)))
            && avoid.is_none_or(|t| tile_dist_sq(goal, t) > 16)
            && self.clear(region, goal, margin)
        {
            return Some(goal.to_world_center(size));
        }

        let reg = self.regions.get(region)?;
        let req_clearance = u8::try_from(margin.clamp(0, 16)).unwrap_or(16);
        let map_w = i32::from(self.width);
        let map_h = i32::from(self.height);
        let mut ranked_blocks: Vec<(i64, u16, u16)> = reg
            .blocks
            .iter()
            .filter(|b| b.max_clearance >= req_clearance)
            .map(|b| {
                (
                    RegionIndex::block_min_dist_sq(b.bx, b.by, map_w, map_h, goal),
                    b.by,
                    b.bx,
                )
            })
            .collect();
        ranked_blocks.sort_unstable();

        let (dx, dy) = symmetric_forward_dir(start, goal);
        let mut best: Option<(i64, (i64, i64), TilePos)> = None;
        for (block_min_dist, by, bx) in ranked_blocks {
            if best.is_some_and(|(best_dist, _, _)| block_min_dist > best_dist) {
                break;
            }
            let x0 = i32::from(bx).saturating_mul(WATER_BLOCK_SIZE);
            let y0 = i32::from(by).saturating_mul(WATER_BLOCK_SIZE);
            let x1 = (x0 + WATER_BLOCK_SIZE).min(map_w);
            let y1 = (y0 + WATER_BLOCK_SIZE).min(map_h);
            for y in y0..y1 {
                for x in x0..x1 {
                    let tile = TilePos::new(x, y);
                    let dist = tile_dist_sq(tile, goal);
                    if best.is_some_and(|(best_dist, _, _)| dist > best_dist) {
                        continue;
                    }
                    if scout
                        && fog.is_none_or(|f| {
                            fog_tile_bit(&f.explored, self.width, self.height, tile)
                        })
                    {
                        continue;
                    }
                    if avoid.is_some_and(|t| tile_dist_sq(tile, t) <= 16)
                        || !self.clear(region, tile, margin)
                    {
                        continue;
                    }
                    let tie_key = symmetric_local_tie_key(tile, start, dx, dy);
                    if best.is_none_or(|(best_dist, best_tie, _)| {
                        (dist, tie_key) < (best_dist, best_tie)
                    }) {
                        best = Some((dist, tie_key, tile));
                    }
                }
            }
        }
        best.map(|(_, _, t)| t.to_world_center(size))
    }

    pub fn firing_point_prepared(
        &self,
        ship: &UnitSnapshot,
        weapons: &ShipNavalWeapons<'_>,
        enemy: &UnitSnapshot,
        avoid: Option<TilePos>,
        size: Fixed,
        registry: &BakedRegistry,
    ) -> Option<Vec2Fx> {
        let start = TilePos::from_world(ship.pos, size);
        let region = self.nearest_region(start)?;
        let reg = self.regions.get(region)?;
        let target = registry.unit(enemy.unit_type)?;
        let max_reach = weapons
            .weapon_bounds_for_enemy(ship, enemy, target.radius)
            .map(|(_, max)| max)
            .max()?;
        let radius = (max_reach / size).to_int_floor() + 1;
        let center = TilePos::from_world(enemy.pos, size);

        let min_x = (center.x - radius).max(0).max(reg.min_x);
        let max_x = (center.x + radius)
            .min(i32::from(self.width) - 1)
            .min(reg.max_x);
        let min_y = (center.y - radius).max(0).max(reg.min_y);
        let max_y = (center.y + radius)
            .min(i32::from(self.height) - 1)
            .min(reg.max_y);
        if min_x > max_x || min_y > max_y {
            return None;
        }

        let (dx, dy) = symmetric_forward_dir(start, center);
        let margin = weapons.margin;
        let bx0 = usize::try_from(min_x / WATER_BLOCK_SIZE).unwrap_or(0);
        let bx1 = usize::try_from(max_x / WATER_BLOCK_SIZE).unwrap_or(0);
        let by0 = usize::try_from(min_y / WATER_BLOCK_SIZE).unwrap_or(0);
        let by1 = usize::try_from(max_y / WATER_BLOCK_SIZE).unwrap_or(0);

        let mut best: Option<(FiringPointRank, Vec2Fx)> = None;
        for by in by0..=by1 {
            let row_start = i32::try_from(by).unwrap_or(0) * WATER_BLOCK_SIZE;
            let ty0 = row_start.max(min_y);
            let ty1 = (row_start + WATER_BLOCK_SIZE - 1).min(max_y);
            for bx in bx0..=bx1 {
                if !reg.has_block(bx, by) {
                    continue;
                }
                let col_start = i32::try_from(bx).unwrap_or(0) * WATER_BLOCK_SIZE;
                let tx0 = col_start.max(min_x);
                let tx1 = (col_start + WATER_BLOCK_SIZE - 1).min(max_x);
                for y in ty0..=ty1 {
                    for x in tx0..=tx1 {
                        let t = TilePos::new(x, y);
                        let start_dist = tile_dist_sq(t, start);
                        if best.is_some_and(|((best_start, _, _), _)| start_dist > best_start) {
                            continue;
                        }
                        if avoid.is_some_and(|a| tile_dist_sq(t, a) <= 16)
                            || !self.clear(region, t, margin)
                        {
                            continue;
                        }
                        let pt = t.to_world_center(size);
                        let dist = pt.distance(enemy.pos);
                        if !weapons
                            .weapon_bounds_for_enemy(ship, enemy, target.radius)
                            .any(|(min, max)| dist >= min && dist <= max)
                        {
                            continue;
                        }
                        // P2AH-045: Rank firing positions by proximity to `start` (minimizing travel into
                        // hostile coastal defense arcs) while preferring standoff distance from `enemy`
                        // instead of sailing long-range ships into point-blank turret range.
                        let rank = (
                            start_dist,
                            std::cmp::Reverse(tile_dist_sq(t, center)),
                            symmetric_local_tie_key(t, start, dx, dy),
                        );
                        if best.is_none_or(|(prev, _)| rank < prev) {
                            best = Some((rank, pt));
                        }
                    }
                }
            }
        }
        best.map(|(_, point)| point)
    }
}

// Keep failed objectives out of the next search. This also handles movement
// stalls that cannot be predicted from observed terrain (e.g. traffic jams).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Voyages {
    orders: Vec<Voyage>,
    pub idle_fleet: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Voyage {
    id: super::UnitId,
    goal: TilePos,
    best_distance: i64,
    progress: super::Tick,
    #[serde(deserialize_with = "super::deserialize_required_option")]
    avoided: Option<(TilePos, super::Tick)>,
}

impl Voyages {
    pub fn observe(
        &mut self,
        owned: &[&UnitSnapshot],
        snapshot: &WorldRenderSnapshot,
        eff_tick: super::Tick,
    ) {
        self.idle_fleet = false;
        self.orders.retain_mut(|o| {
            let Some(u) = owned.iter().find(|u| u.id == o.id) else {
                return false;
            };
            let distance = tile_dist_sq(TilePos::from_world(u.pos, snapshot.tile_size), o.goal);
            if o.avoided.is_some_and(|(_, expires)| eff_tick >= expires) {
                o.avoided = None;
                o.progress = eff_tick;
            }
            if distance < o.best_distance || distance <= 4 {
                o.best_distance = distance;
                o.progress = eff_tick;
            } else if eff_tick.0.saturating_sub(o.progress.0) >= 600 {
                o.avoided = Some((o.goal, eff_tick.advancing(600)));
                o.progress = eff_tick;
            }
            true
        });
    }

    pub fn avoid(&self, u: &UnitSnapshot) -> Option<TilePos> {
        self.orders
            .iter()
            .find(|o| o.id == u.id)?
            .avoided
            .map(|(tile, _)| tile)
    }

    pub fn order(
        &mut self,
        u: &UnitSnapshot,
        dest: Vec2Fx,
        snapshot: &WorldRenderSnapshot,
        eff_tick: super::Tick,
    ) {
        let goal = TilePos::from_world(dest, snapshot.tile_size);
        let distance = tile_dist_sq(TilePos::from_world(u.pos, snapshot.tile_size), goal);
        if let Some(o) = self.orders.iter_mut().find(|o| o.id == u.id) {
            if o.goal != goal {
                o.goal = goal;
                o.best_distance = distance;
                o.progress = eff_tick;
            }
        } else {
            self.orders.push(Voyage {
                id: u.id,
                goal,
                best_distance: distance,
                progress: eff_tick,
                avoided: None,
            });
        }
    }
}
