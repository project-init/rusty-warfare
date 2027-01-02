//! AI difficulty scaling helpers for [`crate::commander::AiCommander`].
//!
//! Strictly 100% fog-fair (ZERO hidden fog, stealth, submerged, or pathing cheating) and
//! 100% data-driven via [`crate::commander::CatalogEntry`] / [`rw_types::BakedRegistry`]
//! (zero hardcoded unit IDs).

use std::collections::{BTreeMap, VecDeque};

use rw_sim::pathing::{is_passable, terrain_passable_at};
use rw_sim::{
    MapData, ModularSlotAction, ModularSlotKind, SimCommand, UnitSnapshot, WorldRenderSnapshot,
};
use rw_types::{
    AiPosture, BiomeKind, Fixed, MoveDomain, OrderId, PlayerCommand, PlayerId, RoutePolicy,
    TerrainKind, Tick, TilePos, UnitId, UnitTypeId, Vec2Fx,
};

use crate::commander::{CatalogEntry, RegistryCatalog, RouteCache, Voyages};
use crate::intel::{AiDifficulty, TeamPerception};

/// Crisp 4-way Loop 1 tactical structure placement zone (every variant maps to distinct spatial placement).
///
/// Extractors deterministically target resource nodes without consuming a zone slot.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) enum BuildZone {
    /// Forward perimeter facing nearest known enemy (or map center when fogged): turrets, AA, laser defense.
    Frontline,
    /// Inner base core around HQ: production factories and repair bays.
    #[default]
    Core,
    /// Protected backline away from threat/center: fabricators, anti-nuke, nuke silo, experimental factory.
    Rear,
    /// Captured remote extractor outpost (`>= 16` tiles from HQ) or forward proxy anchor.
    Expansion,
}

/// Static terrain geometry profile derived strictly from map tiles / elevation (ZERO enemy peeking).
#[expect(
    clippy::struct_excessive_bools,
    reason = "captures orthogonal static map topology flags (navigable water, water-heavy, land isolation, air-only divide)"
)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct MapWaterProfile {
    /// Percentage of map tiles covered by deep or shallow water (`0..=100`).
    pub water_pct: u8,
    /// `true` ONLY when meaningful water is reachable from home shore AND connects outward
    /// (never true for `0..=4%` puddles or lava-boxed ponds).
    pub has_navigable_water: bool,
    /// `true` if the map has open navigable water requiring Naval/Air/Hover adaptation
    /// (and is NOT an air-only lava/cliff divide without outward navigable ocean).
    pub is_water_heavy: bool,
    /// `true` if `MoveDomain::Land` cannot walk from base anchor to all major land/spawn regions.
    pub land_isolated: bool,
    /// `true` if other map spawns or major land/resource regions are unreachable by BOTH
    /// `MoveDomain::Land` AND `MoveDomain::Hover` (e.g., `MoltenSlag` lava or cliff divides).
    pub air_only_isolated: bool,
}

/// Compact bitset of tiles reachable from a team's base anchor on `MoveDomain::Land`.
#[derive(Clone, Debug)]
pub(crate) struct LandIslandMask {
    pub width: u16,
    pub height: u16,
    bits: Vec<u64>,
    pub reachable_tiles: usize,
}

impl LandIslandMask {
    /// Returns `true` iff `tile` lies on the base's connected `MoveDomain::Land` landmass.
    #[must_use]
    pub fn contains(&self, tile: TilePos) -> bool {
        if tile.x < 0 || tile.y < 0 {
            return false;
        }
        let Ok(ux) = usize::try_from(tile.x) else {
            return false;
        };
        let Ok(uy) = usize::try_from(tile.y) else {
            return false;
        };
        let w = usize::from(self.width);
        let h = usize::from(self.height);
        if ux >= w || uy >= h {
            return false;
        }
        let idx = uy.saturating_mul(w).saturating_add(ux);
        self.bits
            .get(idx / 64)
            .is_some_and(|word| (word & (1_u64 << (idx % 64))) != 0)
    }

    fn set(&mut self, ux: usize, uy: usize) {
        let idx = uy
            .saturating_mul(usize::from(self.width))
            .saturating_add(ux);
        if let Some(word) = self.bits.get_mut(idx / 64) {
            *word |= 1_u64 << (idx % 64);
        }
    }

    fn is_set(&self, ux: usize, uy: usize) -> bool {
        let idx = uy
            .saturating_mul(usize::from(self.width))
            .saturating_add(ux);
        self.bits
            .get(idx / 64)
            .is_some_and(|word| (word & (1_u64 << (idx % 64))) != 0)
    }

    /// Returns the tile inside this reachable mask closest to `target`, breaking equidistant ties
    /// symmetrically in the `(dir_x, dir_y)` local frame anchored at `origin`.
    #[must_use]
    pub fn nearest_tile_to(
        &self,
        target: TilePos,
        origin: TilePos,
        dir_x: i32,
        dir_y: i32,
    ) -> Option<TilePos> {
        if self.contains(target) {
            return Some(target);
        }
        if self.reachable_tiles == 0 || self.width == 0 || self.height == 0 {
            return None;
        }
        let w = usize::from(self.width);
        let total = w.saturating_mul(usize::from(self.height));
        let fwd_x = i64::from(dir_x);
        let fwd_y = i64::from(dir_y);
        let mut best: Option<(i64, (i64, i64), TilePos)> = None;
        for (word_idx, &word_val) in self.bits.iter().enumerate() {
            let mut bits = word_val;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = word_idx.saturating_mul(64).saturating_add(tz);
                if idx >= total {
                    break;
                }
                let tx = i32::try_from(idx % w).unwrap_or(0);
                let ty = i32::try_from(idx / w).unwrap_or(0);
                let cand = TilePos::new(tx, ty);
                let ddx = i64::from(cand.x) - i64::from(target.x);
                let ddy = i64::from(cand.y) - i64::from(target.y);
                let d2 = ddx
                    .saturating_mul(ddx)
                    .saturating_add(ddy.saturating_mul(ddy));
                let rx = i64::from(cand.x) - i64::from(origin.x);
                let ry = i64::from(cand.y) - i64::from(origin.y);
                let tie = (
                    rx.saturating_mul(fwd_x)
                        .saturating_add(ry.saturating_mul(fwd_y)),
                    fwd_x
                        .saturating_mul(ry)
                        .saturating_sub(fwd_y.saturating_mul(rx)),
                );
                if best.is_none_or(|(bd2, btie, _)| d2 < bd2 || (d2 == bd2 && tie < btie)) {
                    best = Some((d2, tie, cand));
                }
            }
        }
        best.map(|(_, _, tile)| tile)
    }
}

/// Analyzes static map terrain geometry plus BOTH `Land` and `Hover` reachability from
/// `base_anchor` (0% fog cheating — strictly static terrain/elevation geometry).
///
/// Returns `(profile, land_island_mask, hover_island_mask)`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "computes Land + Hover connected components, navigable water connectivity, and Air-only lava/cliff divide detection"
)]
pub(crate) fn analyze_map_water_profile(
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    base_anchor: TilePos,
) -> (
    MapWaterProfile,
    Option<LandIslandMask>,
    Option<LandIslandMask>,
) {
    let biome_water = matches!(
        snapshot.biome,
        BiomeKind::DarkArchipelago | BiomeKind::AcidWetlands
    );

    if let Some(m) = map {
        let total = m.tiles.len().max(1);
        let mut water_tiles = 0_usize;
        let mut total_land_tiles = 0_usize;
        for &t in &m.tiles {
            if matches!(t, TerrainKind::DeepWater | TerrainKind::ShallowWater) {
                water_tiles = water_tiles.saturating_add(1);
            } else if is_passable(t, MoveDomain::Land) {
                total_land_tiles = total_land_tiles.saturating_add(1);
            }
        }
        let water_pct =
            u8::try_from((water_tiles.saturating_mul(100) / total).min(100)).unwrap_or(0);

        let land_mask = compute_home_island(m, base_anchor, MoveDomain::Land);
        let hover_mask = compute_home_island(m, base_anchor, MoveDomain::Hover);
        let naval_mask = compute_home_naval_water(m, &land_mask, &hover_mask);
        let naval_coastal_land = compute_naval_coastal_land(m, &naval_mask);

        let w = usize::from(m.width);
        let mut hover_reachable_land = 0_usize;
        for (idx, &t) in m.tiles.iter().enumerate() {
            let ux = idx % w.max(1);
            let uy = idx / w.max(1);
            if hover_mask.is_set(ux, uy) && is_passable(t, MoveDomain::Land) {
                hover_reachable_land = hover_reachable_land.saturating_add(1);
            }
        }
        let home_connected_water = naval_mask.reachable_tiles;

        let center_tile = TilePos::new(i32::from(m.width / 2), i32::from(m.height / 2));
        // AIT009: Guard against tiny maps (`width <= 2 || height <= 2`) so `clamp` never panics.
        let max_x = i32::from(m.width).saturating_sub(2).max(1);
        let max_y = i32::from(m.height).saturating_sub(2).max(1);
        let opp_tile = TilePos::new(
            (i32::from(m.width) - 1 - base_anchor.x).clamp(1, max_x),
            (i32::from(m.height) - 1 - base_anchor.y).clamp(1, max_y),
        );

        // P4AH-004: Strictly inspect static map spawn markers without reading live tick-0
        // `snapshot.active_spawns` so hidden enemy spawn assignments never leak through fog
        // before scouting.
        let active_spawns: &[TilePos] = &m.spawns;

        // SA048/AIT002/004/006/014: Check whether ANY active spawn is unreachable by land or
        // hover before declaring the home landmass `land_isolated` / `air_only_isolated`.
        // Do not suppress `land_isolated` merely because another spawn shares our landmass:
        // on 2v2/3v3/4v4/5v5 dual-island maps, allied teammates share the home island while
        // all enemy spawns lie across water.
        let land_misses_spawn = active_spawns.iter().any(|&sp| {
            has_passable_near(m, sp, MoveDomain::Land, 3) && !mask_contains_near(&land_mask, sp, 3)
        });
        let hover_misses_spawn = active_spawns.iter().any(|&sp| {
            has_passable_near(m, sp, MoveDomain::Hover, 3)
                && !mask_contains_near(&hover_mask, sp, 3)
        });
        let naval_reaches_all_spawns = home_connected_water >= 64
            && !active_spawns.is_empty()
            && active_spawns.iter().all(|&sp| {
                !has_passable_near(m, sp, MoveDomain::Land, 3)
                    || mask_contains_near(&naval_coastal_land, sp, 3)
            });
        let other_spawns_water_reachable = active_spawns
            .iter()
            .filter(|&&sp| {
                let dx = sp.x.abs_diff(base_anchor.x);
                let dy = sp.y.abs_diff(base_anchor.y);
                dx.max(dy) > 10
                    && ((has_passable_near(m, sp, MoveDomain::Hover, 3)
                        && mask_contains_near(&hover_mask, sp, 3))
                        || (home_connected_water >= 64
                            && mask_contains_near(&naval_coastal_land, sp, 3)))
            })
            .count();

        let reaches_far_side_land = land_mask.contains(opp_tile)
            || (land_mask.contains(center_tile)
                && land_mask.reachable_tiles.saturating_mul(100)
                    >= total_land_tiles.max(1).saturating_mul(55));
        let hover_misses_major_land = total_land_tiles > 0
            && hover_reachable_land.saturating_mul(100) < total_land_tiles.saturating_mul(75);
        let naval_covers_major_land = total_land_tiles > 0
            && home_connected_water >= 64
            && naval_coastal_land.reachable_tiles.saturating_mul(100)
                >= total_land_tiles.saturating_mul(75);
        let hover_unreachable_nodes = m
            .resource_nodes
            .iter()
            .filter(|&&rn| {
                has_passable_near(m, rn, MoveDomain::Hover, 1)
                    && !mask_contains_near(&hover_mask, rn, 1)
            })
            .count();
        let hover_misses_major_resources = m.resource_nodes.len() >= 4
            && hover_unreachable_nodes.saturating_mul(100)
                >= m.resource_nodes.len().saturating_mul(25);

        // When map spawns are defined, use exact Land + Hover + Coastal-Naval spawn reachability:
        // - Cliff-rimmed naval archipelagos (`archipelago_eight`, `isle_ring`, `many_islands_large`,
        //   `four_atolls`, etc.) connect ALL spawns via shared ocean (`naval_reaches_all_spawns`).
        // - Optional cliff-topped highland plateaus (`dual_ridge`) connect ALL spawns via Land/Hover.
        // - ALL 6 true Air-only lava/cliff divide maps (`lava_divide`, `interlocked_large`,
        //   `magma_rift`, `lava_bio_grid`, `huge_subdivide`, `enclosed_island`) fail BOTH Hover
        //   and Coastal-Naval spawn reachability!
        let (land_isolated, air_only_isolated) = if active_spawns.len() >= 2 {
            (
                total_land_tiles > 0 && land_misses_spawn,
                hover_misses_spawn && !naval_reaches_all_spawns,
            )
        } else {
            (
                total_land_tiles > 0 && !reaches_far_side_land,
                (hover_misses_major_land || hover_misses_major_resources)
                    && !naval_covers_major_land,
            )
        };

        let home_water_pct =
            u8::try_from((home_connected_water.saturating_mul(100) / total).min(100)).unwrap_or(0);
        let water_connects_outward = if active_spawns.len() >= 2 {
            other_spawns_water_reachable > 0
                && home_connected_water.saturating_mul(100) >= water_tiles.max(1).saturating_mul(40)
        } else {
            home_connected_water.saturating_mul(100) >= water_tiles.max(1).saturating_mul(50)
        };
        // P2AH-050: Decouple `has_navigable_water` from `!air_only_isolated` so cliff-plateau
        // spawns with accessible oceans can still build shipyards, and honor `home_connected_water > 3_000`
        // even on >= 200x200 maps where `home_water_pct < 8`.
        let has_navigable_water = home_connected_water >= 64
            && (home_water_pct >= 8 || home_connected_water > 3_000)
            && water_connects_outward;
        // RC5466: Heavy-sea qualification depends strictly on actual navigable water geometry,
        // never visual map biome.
        let _ = biome_water;
        let is_water_heavy = !air_only_isolated
            && has_navigable_water
            && (home_connected_water > 3_000 || water_pct >= 25 || land_isolated);

        return (
            MapWaterProfile {
                water_pct,
                has_navigable_water,
                is_water_heavy,
                land_isolated,
                air_only_isolated,
            },
            Some(land_mask),
            Some(hover_mask),
        );
    }

    // Fallback when `MapData` wasn't passed: derive from snapshot elevation + biome (strictly static).
    if !snapshot.elevation.is_empty() && snapshot.map_width >= 4 && snapshot.map_height >= 4 {
        let total = snapshot.elevation.len().max(1);
        let is_slag = snapshot.biome == BiomeKind::SlagCaldera;
        let mut water_tiles = 0_usize;
        let mut total_land_tiles = 0_usize;
        for &e in &snapshot.elevation {
            if is_slag {
                if e == 1 {
                    water_tiles = water_tiles.saturating_add(1);
                } else if e == 2 || e == 3 {
                    total_land_tiles = total_land_tiles.saturating_add(1);
                }
            } else if e <= 1 {
                water_tiles = water_tiles.saturating_add(1);
            } else if e == 2 || e == 3 {
                total_land_tiles = total_land_tiles.saturating_add(1);
            }
        }
        let water_pct =
            u8::try_from((water_tiles.saturating_mul(100) / total).min(100)).unwrap_or(0);
        let land_mask = compute_home_island_from_elevation(snapshot, base_anchor, MoveDomain::Land);
        let hover_mask =
            compute_home_island_from_elevation(snapshot, base_anchor, MoveDomain::Hover);
        let w = usize::from(snapshot.map_width).max(1);
        let mut hover_reachable_land = 0_usize;
        let mut home_connected_water = 0_usize;
        for (idx, &e) in snapshot.elevation.iter().enumerate() {
            let ux = idx % w;
            let uy = idx / w;
            if hover_mask.is_set(ux, uy) {
                let is_water_elev = if is_slag { e == 1 } else { e <= 1 };
                if is_water_elev {
                    home_connected_water = home_connected_water.saturating_add(1);
                } else if e == 2 || e == 3 {
                    hover_reachable_land = hover_reachable_land.saturating_add(1);
                }
            }
        }
        let center_tile = TilePos::new(
            i32::from(snapshot.map_width / 2),
            i32::from(snapshot.map_height / 2),
        );
        let opp_tile = TilePos::new(
            (i32::from(snapshot.map_width) - 1 - base_anchor.x)
                .clamp(1, i32::from(snapshot.map_width).saturating_sub(2)),
            (i32::from(snapshot.map_height) - 1 - base_anchor.y)
                .clamp(1, i32::from(snapshot.map_height).saturating_sub(2)),
        );
        let reaches_far_land = land_mask.contains(opp_tile)
            || (land_mask.contains(center_tile)
                && land_mask.reachable_tiles.saturating_mul(100)
                    >= total_land_tiles.max(1).saturating_mul(55));
        let land_isolated = total_land_tiles > 0 && !reaches_far_land;
        let air_only_isolated = total_land_tiles > 0
            && hover_reachable_land.saturating_mul(100) < total_land_tiles.saturating_mul(75);
        let home_water_pct =
            u8::try_from((home_connected_water.saturating_mul(100) / total).min(100)).unwrap_or(0);
        let has_navigable_water = !air_only_isolated
            && home_connected_water >= 64
            && home_water_pct >= 8
            && home_connected_water.saturating_mul(100) >= water_tiles.max(1).saturating_mul(50);
        // RC5466: Heavy-sea qualification depends strictly on actual navigable water geometry,
        // never visual map biome.
        let _ = biome_water;
        let is_water_heavy = !air_only_isolated
            && has_navigable_water
            && (home_connected_water > 3_000 || water_pct >= 25 || land_isolated);
        return (
            MapWaterProfile {
                water_pct,
                has_navigable_water,
                is_water_heavy,
                land_isolated,
                air_only_isolated,
            },
            Some(land_mask),
            Some(hover_mask),
        );
    }

    let water_pct = if biome_water { 50 } else { 0 };
    (
        MapWaterProfile {
            water_pct,
            has_navigable_water: biome_water,
            is_water_heavy: biome_water,
            land_isolated: biome_water,
            air_only_isolated: false,
        },
        None,
        None,
    )
}

pub(crate) fn mask_contains_near(mask: &LandIslandMask, center: TilePos, radius: i32) -> bool {
    if mask.contains(center) {
        return true;
    }
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if mask.contains(TilePos::new(center.x + dx, center.y + dy)) {
                return true;
            }
        }
    }
    false
}

fn has_passable_near(map: &MapData, center: TilePos, domain: MoveDomain, radius: i32) -> bool {
    if terrain_passable_at(map, center, domain, false) {
        return true;
    }
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if terrain_passable_at(
                map,
                TilePos::new(center.x + dx, center.y + dy),
                domain,
                false,
            ) {
                return true;
            }
        }
    }
    false
}

/// Computes the connected `MoveDomain::Naval` ocean component reachable from `land_mask`'s
/// 3-tile coastal builder shoreline (matching `choose_placement_tile`'s shipyard reach) plus any
/// water inside `hover_mask`.
#[must_use]
fn compute_home_naval_water(
    map: &MapData,
    land_mask: &LandIslandMask,
    hover_mask: &LandIslandMask,
) -> LandIslandMask {
    let w = usize::from(map.width);
    let h = usize::from(map.height);
    let words = w.saturating_mul(h).div_ceil(64);
    let mut mask = LandIslandMask {
        width: map.width,
        height: map.height,
        bits: vec![0_u64; words],
        reachable_tiles: 0,
    };
    let bridges = rw_sim::compute_water_bridge_mask(map.width, map.height, &map.tiles);
    let mut queue = VecDeque::with_capacity(1024);

    for uy in 0..h {
        for ux in 0..w {
            let idx = uy.saturating_mul(w).saturating_add(ux);
            let Some(&t) = map.tiles.get(idx) else {
                continue;
            };
            if !is_passable(t, MoveDomain::Naval) && !bridges[idx] {
                continue;
            }
            let near_home = hover_mask.is_set(ux, uy)
                || (-3..=3_isize).any(|dy| {
                    (-3..=3_isize).any(|dx| {
                        if dx * dx + dy * dy > 9 {
                            return false;
                        }
                        let (Some(nx), Some(ny)) =
                            (ux.checked_add_signed(dx), uy.checked_add_signed(dy))
                        else {
                            return false;
                        };
                        nx < w && ny < h && land_mask.is_set(nx, ny)
                    })
                });
            if near_home && !mask.is_set(ux, uy) {
                mask.set(ux, uy);
                mask.reachable_tiles = mask.reachable_tiles.saturating_add(1);
                queue.push_back((ux, uy));
            }
        }
    }

    while let Some((cx, cy)) = queue.pop_front() {
        let neighbors = [
            (cx.wrapping_sub(1), cy),
            (cx + 1, cy),
            (cx, cy.wrapping_sub(1)),
            (cx, cy + 1),
        ];
        for (nx, ny) in neighbors {
            if nx >= w || ny >= h || mask.is_set(nx, ny) {
                continue;
            }
            let idx = ny.saturating_mul(w).saturating_add(nx);
            if bridges[idx]
                || map
                    .tiles
                    .get(idx)
                    .is_some_and(|&k| is_passable(k, MoveDomain::Naval))
            {
                mask.set(nx, ny);
                mask.reachable_tiles = mask.reachable_tiles.saturating_add(1);
                queue.push_back((nx, ny));
            }
        }
    }

    mask
}

/// Computes all `MoveDomain::Land` regions whose shoreline comes within `3` tiles of `naval_mask`
/// (without jumping over `MoltenSlag` lava walls!), verifying true coastal naval connectivity.
#[must_use]
fn compute_naval_coastal_land(map: &MapData, naval_mask: &LandIslandMask) -> LandIslandMask {
    let w = usize::from(map.width);
    let h = usize::from(map.height);
    let words = w.saturating_mul(h).div_ceil(64);
    let mut mask = LandIslandMask {
        width: map.width,
        height: map.height,
        bits: vec![0_u64; words],
        reachable_tiles: 0,
    };
    if naval_mask.reachable_tiles == 0 {
        return mask;
    }
    let mut queue = VecDeque::with_capacity(1024);

    for uy in 0..h {
        for ux in 0..w {
            let idx = uy.saturating_mul(w).saturating_add(ux);
            if !map
                .tiles
                .get(idx)
                .is_some_and(|&k| is_passable(k, MoveDomain::Land))
            {
                continue;
            }
            let touches_water = (-3..=3_isize).any(|dy| {
                (-3..=3_isize).any(|dx| {
                    if dx * dx + dy * dy > 9 {
                        return false;
                    }
                    let (Some(nx), Some(ny)) =
                        (ux.checked_add_signed(dx), uy.checked_add_signed(dy))
                    else {
                        return false;
                    };
                    nx < w && ny < h && naval_mask.is_set(nx, ny)
                })
            });
            if touches_water && !mask.is_set(ux, uy) {
                mask.set(ux, uy);
                mask.reachable_tiles = mask.reachable_tiles.saturating_add(1);
                queue.push_back((ux, uy));
            }
        }
    }

    while let Some((cx, cy)) = queue.pop_front() {
        let neighbors = [
            (cx.wrapping_sub(1), cy),
            (cx + 1, cy),
            (cx, cy.wrapping_sub(1)),
            (cx, cy + 1),
        ];
        for (nx, ny) in neighbors {
            if nx >= w || ny >= h || mask.is_set(nx, ny) {
                continue;
            }
            let idx = ny.saturating_mul(w).saturating_add(nx);
            if map
                .tiles
                .get(idx)
                .is_some_and(|&k| is_passable(k, MoveDomain::Land))
            {
                mask.set(nx, ny);
                mask.reachable_tiles = mask.reachable_tiles.saturating_add(1);
                queue.push_back((nx, ny));
            }
        }
    }

    mask
}

/// Computes the connected component containing `base_anchor` for `domain` (`Land` or `Hover`) via
/// 4-neighbor BFS. For `MoveDomain::Hover`, `is_passable` crosses water while stopping cleanly at
/// `MoltenSlag` lava and `MegastructureCliff`.
#[must_use]
fn compute_home_island(map: &MapData, base_anchor: TilePos, domain: MoveDomain) -> LandIslandMask {
    let w = usize::from(map.width);
    let h = usize::from(map.height);
    let words = w.saturating_mul(h).div_ceil(64);
    let mut mask = LandIslandMask {
        width: map.width,
        height: map.height,
        bits: vec![0_u64; words],
        reachable_tiles: 0,
    };

    // Find nearest passable seed tile around base_anchor (in case base sits on a coast edge).
    let mut seed: Option<TilePos> = None;
    'find_seed: for r in 0..=8_i32 {
        for dy in -r..=r {
            for dx in -r..=r {
                let t = TilePos::new(base_anchor.x + dx, base_anchor.y + dy);
                if terrain_passable_at(map, t, domain, false) {
                    seed = Some(t);
                    break 'find_seed;
                }
            }
        }
    }
    let Some(start) = seed else {
        return mask;
    };
    let (Ok(sx), Ok(sy)) = (usize::try_from(start.x), usize::try_from(start.y)) else {
        return mask;
    };

    let mut queue = VecDeque::with_capacity(1024);
    mask.set(sx, sy);
    mask.reachable_tiles = 1;
    queue.push_back((sx, sy));

    while let Some((cx, cy)) = queue.pop_front() {
        let neighbors = [
            (cx.wrapping_sub(1), cy),
            (cx + 1, cy),
            (cx, cy.wrapping_sub(1)),
            (cx, cy + 1),
        ];
        for (nx, ny) in neighbors {
            if nx >= w || ny >= h || mask.is_set(nx, ny) {
                continue;
            }
            let tile = TilePos::new(
                i32::try_from(nx).unwrap_or_default(),
                i32::try_from(ny).unwrap_or_default(),
            );
            if terrain_passable_at(map, tile, domain, false) {
                mask.set(nx, ny);
                mask.reachable_tiles = mask.reachable_tiles.saturating_add(1);
                queue.push_back((nx, ny));
            }
        }
    }

    mask
}

/// Fallback 4-neighbor island BFS from `snapshot.elevation` + `snapshot.biome` when `MapData` is
/// unavailable (treats `elev == 0` on `SlagCaldera` as `MoltenSlag` lava impassable to Hover!).
#[must_use]
fn compute_home_island_from_elevation(
    snapshot: &WorldRenderSnapshot,
    base_anchor: TilePos,
    domain: MoveDomain,
) -> LandIslandMask {
    let w = usize::from(snapshot.map_width);
    let h = usize::from(snapshot.map_height);
    let words = w.saturating_mul(h).div_ceil(64);
    let mut mask = LandIslandMask {
        width: snapshot.map_width,
        height: snapshot.map_height,
        bits: vec![0_u64; words],
        reachable_tiles: 0,
    };
    let is_slag = snapshot.biome == BiomeKind::SlagCaldera;
    let passable = |elev: u8| -> bool {
        match domain {
            MoveDomain::Land => elev == 2 || elev == 3,
            MoveDomain::Hover | MoveDomain::Amphibious => {
                if is_slag {
                    (1..=3).contains(&elev)
                } else {
                    elev <= 3
                }
            }
            MoveDomain::Naval => {
                if is_slag {
                    elev == 1
                } else {
                    elev <= 1
                }
            }
            MoveDomain::Air => true,
        }
    };

    let mut seed: Option<(usize, usize)> = None;
    'find_seed: for r in 0..=8_i32 {
        for dy in -r..=r {
            for dx in -r..=r {
                let tx = base_anchor.x + dx;
                let ty = base_anchor.y + dy;
                let (Ok(ux), Ok(uy)) = (usize::try_from(tx), usize::try_from(ty)) else {
                    continue;
                };
                if ux >= w || uy >= h {
                    continue;
                }
                let idx = uy.saturating_mul(w).saturating_add(ux);
                if snapshot.elevation.get(idx).is_some_and(|&e| passable(e)) {
                    seed = Some((ux, uy));
                    break 'find_seed;
                }
            }
        }
    }
    let Some((sx, sy)) = seed else {
        return mask;
    };

    let mut queue = VecDeque::with_capacity(1024);
    mask.set(sx, sy);
    mask.reachable_tiles = 1;
    queue.push_back((sx, sy));

    while let Some((cx, cy)) = queue.pop_front() {
        let neighbors = [
            (cx.wrapping_sub(1), cy),
            (cx + 1, cy),
            (cx, cy.wrapping_sub(1)),
            (cx, cy + 1),
        ];
        for (nx, ny) in neighbors {
            if nx >= w || ny >= h || mask.is_set(nx, ny) {
                continue;
            }
            let idx = ny.saturating_mul(w).saturating_add(nx);
            if snapshot.elevation.get(idx).is_some_and(|&e| passable(e)) {
                mask.set(nx, ny);
                mask.reachable_tiles = mask.reachable_tiles.saturating_add(1);
                queue.push_back((nx, ny));
            }
        }
    }

    mask
}

/// High-level factory specialization inferred dynamically from `CatalogEntry` metadata.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) enum FactoryKind {
    Land,
    Air,
    Naval,
    Mech,
    Experimental,
}

/// Classifies a factory prototype dynamically with zero hardcoded unit IDs.
#[must_use]
pub(crate) fn classify_factory(entry: &CatalogEntry, catalog: &RegistryCatalog) -> FactoryKind {
    if entry.is_experimental_factory() {
        return FactoryKind::Experimental;
    }
    if entry.move_domain == MoveDomain::Naval {
        return FactoryKind::Naval;
    }
    let mut air_count = 0_usize;
    let mut naval_count = 0_usize;
    let mut cliff_walkers = 0_usize;
    for &uid in &entry.can_produce {
        if let Some(u) = catalog.get(uid) {
            if u.move_domain == MoveDomain::Air {
                air_count = air_count.saturating_add(1);
            } else if u.move_domain == MoveDomain::Naval {
                naval_count = naval_count.saturating_add(1);
            }
            if u.move_domain == MoveDomain::Land && u.over_cliff {
                cliff_walkers = cliff_walkers.saturating_add(1);
            }
        }
    }
    // P2AH-048: Require a naval majority for land-placed factories so a modded land factory
    // producing a single boat is not misclassified as `FactoryKind::Naval`.
    if naval_count > 0
        && naval_count.saturating_mul(2) >= entry.can_produce.len()
        && naval_count >= air_count
    {
        FactoryKind::Naval
    } else if entry.move_domain == MoveDomain::Air
        || (air_count > 0 && air_count.saturating_mul(2) >= entry.can_produce.len())
    {
        FactoryKind::Air
    } else if cliff_walkers >= 2 {
        FactoryKind::Mech
    } else {
        FactoryKind::Land
    }
}

/// Snapshot of team economy counts and active Loop 3 directive used for role-diverse slotting,
/// saving, and parallel dispatch.
#[derive(Copy, Clone, Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "holds independent economy status flags (nukes, starter units, home threat, outpost anchor)"
)]
pub(crate) struct EconomyStatus {
    pub difficulty: AiDifficulty,
    pub stock_tactics: bool,
    pub posture: AiPosture,
    pub preferred_domain: Option<MoveDomain>,
    pub max_tech_level: u8,
    pub nukes_enabled: bool,
    pub allow_starter_units: bool,
    pub credits: i32,
    pub fractional_credit: bool,
    pub income_per_sec: i32,
    pub extractor_count: usize,
    pub t2_extractor_or_higher_count: usize,
    pub t3_extractor_or_higher_count: usize,
    pub fabricator_count: usize,
    pub total_factory_count: usize,
    pub land_factory_count: usize,
    pub air_factory_count: usize,
    pub naval_factory_count: usize,
    pub mech_factory_count: usize,
    pub exp_factory_count: usize,
    pub t2_factory_count: usize,
    pub air_t2_factory_count: usize,
    pub defense_count: usize,
    pub aa_turrets_near_base: usize,
    pub laser_defense_count: usize,
    pub repair_bay_count: usize,
    pub nuke_silo_count: usize,
    pub anti_nuke_count: usize,
    pub effective_builder_count: usize,
    pub t2_engineer_count: usize,
    pub transport_count: usize,
    pub combat_unit_count: usize,
    pub friendly_aa_count: usize,
    pub land_combat_count: usize,
    pub experimental_unit_count: usize,
    pub unclaimed_node_count: usize,
    pub enemy_air_count: usize,
    pub enemy_nuke_count: usize,
    pub home_under_threat: bool,
    pub has_expansion_outpost: bool,
    pub water_profile: MapWaterProfile,
}

impl EconomyStatus {
    /// Returns `true` iff match rules (`nukes_enabled`) and the active AI profile allow queueing
    /// and launching nukes from pre-existing silos.
    #[must_use]
    pub const fn allows_nukes(self) -> bool {
        self.nukes_enabled && (self.stock_tactics || self.difficulty.uses_nukes())
    }

    /// Returns `true` iff this commander is allowed to construct new Nuke Silos (`P2AH-003`).
    /// Classic stock AI never constructs new nuke silos; it only arms and fires
    /// pre-existing silos.
    #[must_use]
    pub const fn allows_building_nuke_silo(self) -> bool {
        self.nukes_enabled && !self.stock_tactics && self.difficulty.uses_nukes()
    }

    /// Returns `true` iff both match rules (`nukes_enabled`) and `difficulty` allow anti-nuke defense.
    #[must_use]
    pub const fn allows_anti_nuke(self) -> bool {
        self.nukes_enabled
            && !matches!(self.difficulty, AiDifficulty::VeryEasy | AiDifficulty::Easy)
    }

    /// Shared Anti-Nuke build & reserve predicate (`P2AH-025`) so `compute_tech_saving_reserve`
    /// and `pick_next_structure_for_role` never contradict each other on `VeryHard`.
    #[must_use]
    pub const fn wants_anti_nuke_now(self) -> bool {
        if !self.allows_anti_nuke() || self.anti_nuke_count > 0 {
            return false;
        }
        match self.difficulty {
            AiDifficulty::Impossible => self.income_per_sec >= 128 || self.exp_factory_count > 0,
            AiDifficulty::VeryHard => {
                (self.income_per_sec >= 128 || self.exp_factory_count > 0)
                    && (self.enemy_nuke_count > 0
                        || matches!(self.posture, AiPosture::Turtle)
                        || (self.exp_factory_count > 0 && self.experimental_unit_count > 0)
                        || (self.combat_unit_count >= 32
                            && self.income_per_sec >= 180
                            && self.credits >= 28_000))
            }
            AiDifficulty::Hard => {
                self.enemy_nuke_count > 0
                    || self.exp_factory_count > 0
                    || matches!(self.posture, AiPosture::Turtle)
                    || (self.combat_unit_count >= 65 && self.income_per_sec >= 240)
            }
            _ => false,
        }
    }

    /// Stock candidate priority in hundredths, independent of the native savings reserve.
    pub const fn experimental_factory_priority(self) -> u16 {
        if !self.difficulty.allows_experimentals() {
            return 0;
        }
        let (threshold, priority) = match self.exp_factory_count {
            0 => (15_000, 4),
            1 => (55_000, 3),
            _ => return 0,
        };
        if self.credits > threshold || (self.credits == threshold && self.fractional_credit) {
            priority
        } else {
            0
        }
    }

    /// Returns `true` iff the credit and posture check permits building an Experimental Factory now.
    #[must_use]
    pub const fn allows_experimental_factory_now(self) -> bool {
        if self.difficulty.allows_experimentals() {
            return self.experimental_factory_priority() > 0;
        }
        self.difficulty.allows_experimental_factory_in_context(
            self.posture,
            self.credits,
            self.exp_factory_count,
        )
    }

    /// Returns `true` iff this commander should actively save for its 1st Experimental Factory.
    #[must_use]
    pub const fn allows_experimental_factory_milestone(self) -> bool {
        self.exp_factory_count == 0
            && (self.difficulty.allows_experimentals()
                || (matches!(self.difficulty, AiDifficulty::Hard)
                    && matches!(self.posture, AiPosture::TechRush)))
    }

    /// Returns `true` iff this commander may produce experimental superunits right now.
    #[must_use]
    pub const fn allows_experimental_units(self) -> bool {
        self.difficulty.allows_experimental_units_in_context(
            self.posture,
            self.credits,
            self.exp_factory_count > 0,
        )
    }

    /// Effective standard (non-experimental) factory cap, reserving 1 slot for an Experimental
    /// Factory when eligible and preventing `Impossible` (`max_factories == usize::MAX`) from
    /// spamming 100 T1 factories and starving the unit cap.
    #[must_use]
    pub const fn effective_standard_factory_cap(self) -> usize {
        let raw = self.difficulty.max_factories();
        if raw == usize::MAX {
            if self.exp_factory_count > 0 { 10 } else { 8 }
        } else if self.allows_experimental_factory_milestone() {
            raw.saturating_sub(1)
        } else {
            raw
        }
    }

    /// Target autonomous repair bay count for this difficulty (`Medium+`).
    #[must_use]
    pub const fn max_repair_bays(self) -> usize {
        match self.difficulty {
            AiDifficulty::VeryEasy | AiDifficulty::Easy => 0,
            AiDifficulty::Medium | AiDifficulty::Hard => 1,
            AiDifficulty::VeryHard => {
                if self.experimental_unit_count > 0 || self.home_under_threat {
                    2
                } else {
                    1
                }
            }
            AiDifficulty::Impossible => 2,
        }
    }

    /// Target number of T2 engineers (`combat_engineer` / `mech_engineer`) for this difficulty.
    #[must_use]
    pub const fn desired_t2_engineers(self) -> usize {
        match self.difficulty {
            AiDifficulty::VeryEasy | AiDifficulty::Easy => 0,
            AiDifficulty::Medium | AiDifficulty::Hard => 1,
            AiDifficulty::VeryHard | AiDifficulty::Impossible => {
                if self.exp_factory_count > 0
                    && (!self.allows_anti_nuke() || self.anti_nuke_count > 0)
                    && self.experimental_unit_count > 0
                {
                    2
                } else {
                    1
                }
            }
        }
    }

    /// Target defensive turret / laser defense count for this difficulty.
    #[must_use]
    pub const fn max_defenses(self) -> usize {
        match self.difficulty {
            AiDifficulty::VeryEasy => 1,
            AiDifficulty::Easy => 2,
            AiDifficulty::Medium => 4,
            AiDifficulty::Hard => 6,
            AiDifficulty::VeryHard => 10,
            AiDifficulty::Impossible => 14,
        }
    }

    /// Target transport count on water/island and air-only isolated maps (`Medium+`; `P2AH-047`).
    #[must_use]
    pub const fn desired_transports(self) -> usize {
        if matches!(self.difficulty, AiDifficulty::VeryEasy | AiDifficulty::Easy) {
            return 0;
        }
        if self.water_profile.air_only_isolated {
            return if self.air_t2_factory_count > 0
                && (self.land_combat_count >= 1 || self.effective_builder_count >= 2)
            {
                1
            } else {
                0
            };
        }
        if !self.water_profile.is_water_heavy {
            return 0;
        }
        if self.land_combat_count >= 2 { 2 } else { 1 }
    }
}

fn unit_combat_rank(e: &CatalogEntry, credits: i32, difficulty: AiDifficulty) -> i64 {
    let affordable: i64 = if e.cost_credits <= credits { 20_000 } else { 0 };
    let tier_bonus: i64 = if difficulty == AiDifficulty::VeryEasy {
        if e.tech_tier == 1 { 500 } else { 0 }
    } else {
        i64::from(e.tech_tier).saturating_mul(600)
    };
    let effective_dps_x100: i64 = if e.dps_x100 > 0 {
        i64::from(e.dps_x100)
    } else if e.max_module_slots > 0 {
        // Premier customizable experimental (`ModularSpider`) derives firepower from its slots.
        24_000
    } else {
        0
    };
    let power_x100 = effective_dps_x100
        .saturating_mul(80)
        .saturating_add(i64::from(e.max_hp.max(0)).saturating_mul(40));
    let denom = i64::from(e.cost_credits.max(200)).saturating_mul(2);
    let eff = power_x100.saturating_mul(5) / denom;
    let builder_pen: i64 = if e.is_builder { -10_000 } else { 0 };
    affordable
        .saturating_add(tier_bonus)
        .saturating_add(eff)
        .saturating_add(builder_pen)
}

/// Resolves the effective credit cost of installing or upgrading a modular slot on `unit_type`,
/// preferring authored unit abilities over `kind.cost()` (`RC1362`).
fn modular_slot_effective_cost(
    world: Option<&rw_sim::SimWorld>,
    registry: &rw_types::BakedRegistry,
    unit_type: UnitTypeId,
    kind: ModularSlotKind,
    is_upgrade: bool,
) -> i32 {
    use rw_types::AbilityEffect as E;
    if let Some(w) = world {
        return w.modular_slot_cost(unit_type, kind, is_upgrade);
    }
    let expected = match (is_upgrade, kind) {
        (false, ModularSlotKind::SmallGun) => E::ModularInstallSmallGun,
        (false, ModularSlotKind::GunTurret) => E::ModularInstallTurret,
        (false, ModularSlotKind::Artillery) => E::ModularInstallArtillery,
        (false, ModularSlotKind::Lightning) => E::ModularInstallLightning,
        (false, ModularSlotKind::AaTurret) => E::ModularInstallAaTurret,
        (false, ModularSlotKind::Fabricator) => E::ModularInstallFabricator,
        (false, ModularSlotKind::ShieldGen) => E::ModularInstallShieldGen,
        (false, ModularSlotKind::LaserDefense) => E::ModularInstallLaserDefense,
        (false, ModularSlotKind::AntiNuke) => E::ModularInstallAntiNuke,
        (false, ModularSlotKind::Speed) => E::ModularInstallSpeed,
        (false, ModularSlotKind::Blink) => E::ModularInstallBlink,
        (true, ModularSlotKind::SmallGunT2) => E::ModularUpgradeSmallGunT2,
        (true, ModularSlotKind::GunTurretT2) => E::ModularUpgradeTurretT2,
        (true, ModularSlotKind::AaTurretT2) => E::ModularUpgradeAaTurretT2,
        (true, ModularSlotKind::AaFlak) => E::ModularUpgradeAaFlak,
        (true, ModularSlotKind::FabricatorT2) => E::ModularUpgradeFabricatorT2,
        _ => return kind.cost(),
    };
    registry
        .unit(unit_type)
        .and_then(|proto| {
            proto
                .abilities
                .iter()
                .filter_map(|&aid| registry.ability(aid))
                .find(|a| a.effect_kind() == expected)
                .map(|a| a.energy_cost.max(0))
        })
        .unwrap_or_else(|| kind.cost())
}

/// Authored stock AI upgrade probability percentage for Modular Spider empty slot actions (`0.2 * 100`).
pub const MODULAR_SPIDER_EMPTY_SLOT_AI_UPGRADE_PRIORITY: f32 = 20.0;

/// Authored stock AI upgrade probability percentage for Modular Spider anti-nuke actions (`0.4 * 100`).
pub const MODULAR_SPIDER_ANTI_NUKE_AI_UPGRADE_PRIORITY: f32 = 40.0;

/// Context evaluated once per economy pass for stock AI upgrade probability gating.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct StockUpgradeContext {
    /// True when the owning commander currently holds at least `30_000` credits.
    pub wealthy: bool,
    /// Number of completed owned air factories.
    pub air_factory_count: usize,
    /// Number of completed owned T2+ air factories.
    pub t2_air_factory_count: usize,
    /// Number of completed owned extractors that still have an eligible upgrade.
    pub upgradeable_extractor_count: usize,
}

impl StockUpgradeContext {
    /// Derives the stock upgrade gate context from owned friendly units and current credits.
    #[must_use]
    pub fn from_units(credits: i32, friendly: &[&UnitSnapshot], catalog: &RegistryCatalog) -> Self {
        let mut air_factory_count = 0_usize;
        let mut t2_air_factory_count = 0_usize;
        let mut upgradeable_extractor_count = 0_usize;
        for &u in friendly {
            if u.build_progress_pct < 100 {
                continue;
            }
            let Some(entry) = catalog.get(u.unit_type) else {
                continue;
            };
            if entry.is_factory && classify_factory(entry, catalog) == FactoryKind::Air {
                air_factory_count = air_factory_count.saturating_add(1);
                if entry.tech_tier >= 2 {
                    t2_air_factory_count = t2_air_factory_count.saturating_add(1);
                }
            }
            if entry.is_extractor && !entry.upgrade_to.is_empty() {
                upgradeable_extractor_count = upgradeable_extractor_count.saturating_add(1);
            }
        }
        Self {
            wealthy: credits >= 30_000,
            air_factory_count,
            t2_air_factory_count,
            upgradeable_extractor_count,
        }
    }
}

/// Computes the stock AI upgrade acceptance threshold (`None` when explicit priority is `0.0`
/// so callers skip the candidate before consuming an RNG draw).
#[must_use]
pub fn stock_upgrade_threshold(
    priority_pct: Option<f32>,
    is_extractor: bool,
    is_air_factory: bool,
    ctx: StockUpgradeContext,
) -> Option<f32> {
    let (priority, has_explicit) = match priority_pct {
        Some(p) if p.is_finite() && p >= 0.0 => (p, true),
        _ => (6.0_f32, false),
    };
    if priority == 0.0_f32 {
        return None;
    }
    let mut threshold = 100.0_f32 - priority;
    if ctx.wealthy {
        threshold -= 4.0_f32;
    }
    if !has_explicit {
        if is_extractor && ctx.upgradeable_extractor_count > 0 {
            threshold = 50.0_f32;
        }
        if ctx.air_factory_count > 0 && ctx.t2_air_factory_count == 0 {
            threshold = if is_air_factory { 40.0_f32 } else { 99.0_f32 };
        }
    }
    if threshold < 10.0_f32 {
        threshold = 10.0_f32;
    }
    Some(threshold)
}

/// Evaluates the stock AI upgrade probability gate. Skips `0.0` priority before invoking
/// `draw_0_to_99`, and accepts an integer draw strictly greater than the floored threshold.
#[must_use]
pub fn stock_upgrade_gate_accepts(
    priority_pct: Option<f32>,
    is_extractor: bool,
    is_air_factory: bool,
    ctx: StockUpgradeContext,
    draw_0_to_99: impl FnOnce() -> u32,
) -> bool {
    let Some(threshold) = stock_upgrade_threshold(priority_pct, is_extractor, is_air_factory, ctx)
    else {
        return false;
    };
    let roll = draw_0_to_99();
    #[expect(
        clippy::cast_precision_loss,
        reason = "integer draw in 0..100 converts losslessly to f32"
    )]
    let roll_f32 = roll as f32;
    roll_f32 > threshold
}

/// Outfits owned completed `ModularSpider` superunits in Loop 1 via `SimCommand::ModularSlotAction`,
/// respecting `profile.max_module_slots`, `nukes_enabled`, budget, and enemy air threats — installing
/// balanced weapons/AA/LaserDefense/ShieldGen/Speed/Blink/AntiNuke and upgrading T1 -> T2!
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "evaluates balanced ModularSpider slot installation and T1->T2 upgrades respecting budget, threat, and rules"
)]
pub(crate) fn emit_modular_spider_outfitting(
    player: PlayerId,
    difficulty: AiDifficulty,
    nukes_enabled: bool,
    now: Tick,
    owned_friendly: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    registry: &rw_types::BakedRegistry,
    world: Option<&rw_sim::SimWorld>,
    st: EconomyStatus,
    remaining_credits: &mut i32,
    tech_reserve: i32,
    pending_slot_work: &mut BTreeMap<(UnitId, u8), Tick>,
    mut stock_gate: Option<(&mut dyn FnMut() -> u32, StockUpgradeContext)>,
    cmds: &mut Vec<SimCommand>,
) {
    pending_slot_work
        .retain(|&(uid, _), &mut done| done > now && owned_friendly.iter().any(|u| u.id == uid));

    for &unit in owned_friendly {
        if unit.is_structure || unit.build_progress_pct < 100 {
            continue;
        }
        let Some(entry) = catalog.get(unit.unit_type) else {
            continue;
        };
        let max_slots = usize::from(entry.max_module_slots).min(6);
        if max_slots == 0 {
            continue;
        }
        // P2AH-026: Delegate directly to `UnitProto::supports_module` so weaponless modular
        // prototypes (`module_weapon_ids.is_empty()`) never emit rejected weapon installs.
        let unit_proto = registry.unit(unit.unit_type);
        let kind_supported =
            |kind: ModularSlotKind| -> bool { unit_proto.is_some_and(|p| p.supports_module(kind)) };
        let live_unit = world.and_then(|w| w.unit(unit.id));
        let world_clock_ms = world.map_or(0, rw_sim::SimWorld::sim_clock_ms);
        let slot_cost = |kind: ModularSlotKind, is_upgrade: bool| -> i32 {
            modular_slot_effective_cost(world, registry, unit.unit_type, kind, is_upgrade)
        };

        let mut slots = unit.modular_slots;
        let mut installed_this_tick = [false; 6];
        let mut actions_issued = 0_usize;
        let max_actions_per_tick = max_slots;

        // Phase A: Install balanced modules into unoccupied slots (0..max_slots).
        for slot_idx in 0..max_slots {
            if actions_issued >= max_actions_per_tick {
                break;
            }
            if slots[slot_idx].is_occupied() {
                continue;
            }
            if let Some(live) = live_unit
                && live.modular_slot_children[slot_idx].cooldown_until_ms > world_clock_ms
            {
                continue;
            }
            let active_slice = &slots[..max_slots];
            let weapon_count = active_slice.iter().filter(|s| s.kind.is_weapon()).count();
            let aa_count = active_slice
                .iter()
                .filter(|s| s.kind.is_aa_weapon())
                .count();
            let empty_remaining = active_slice.iter().filter(|s| !s.is_occupied()).count();
            let has_artillery = active_slice
                .iter()
                .any(|s| s.kind == ModularSlotKind::Artillery);
            let has_lightning = active_slice
                .iter()
                .any(|s| s.kind == ModularSlotKind::Lightning);
            let has_laser = active_slice
                .iter()
                .any(|s| s.kind == ModularSlotKind::LaserDefense);
            let has_shield = active_slice
                .iter()
                .any(|s| s.kind == ModularSlotKind::ShieldGen);
            let has_speed = active_slice
                .iter()
                .any(|s| s.kind == ModularSlotKind::Speed);
            let has_blink = active_slice
                .iter()
                .any(|s| s.kind == ModularSlotKind::Blink);
            let has_anti_nuke = active_slice
                .iter()
                .any(|s| s.kind == ModularSlotKind::AntiNuke);

            // Arming the first 2 weapon slots bypasses tech_reserve so a spider NEVER charges unarmed!
            let budget = if weapon_count < 2 || st.home_under_threat || *remaining_credits >= 20_000
            {
                *remaining_credits
            } else {
                remaining_credits.saturating_sub(tech_reserve)
            };
            let can_install = |kind: ModularSlotKind| -> bool {
                kind_supported(kind) && budget >= slot_cost(kind, false)
            };

            let chosen: Option<ModularSlotKind> = if weapon_count == 0 {
                if st.enemy_air_count > 0 && can_install(ModularSlotKind::AaTurret) {
                    Some(ModularSlotKind::AaTurret)
                } else if can_install(ModularSlotKind::GunTurret) {
                    Some(ModularSlotKind::GunTurret)
                } else if can_install(ModularSlotKind::SmallGun) {
                    Some(ModularSlotKind::SmallGun)
                } else {
                    None
                }
            } else if aa_count == 0 && max_slots >= 2 {
                if can_install(ModularSlotKind::AaTurret) {
                    Some(ModularSlotKind::AaTurret)
                } else if st.enemy_air_count > 0 && can_install(ModularSlotKind::SmallGun) {
                    Some(ModularSlotKind::SmallGun)
                } else {
                    None
                }
            } else if !has_laser
                && max_slots >= 3
                && difficulty >= AiDifficulty::Medium
                && can_install(ModularSlotKind::LaserDefense)
            {
                Some(ModularSlotKind::LaserDefense)
            } else if weapon_count < 3 && max_slots >= 4 {
                if !has_artillery && can_install(ModularSlotKind::Artillery) {
                    Some(ModularSlotKind::Artillery)
                } else if !has_lightning && can_install(ModularSlotKind::Lightning) {
                    Some(ModularSlotKind::Lightning)
                } else if can_install(ModularSlotKind::GunTurret) {
                    Some(ModularSlotKind::GunTurret)
                } else {
                    None
                }
            } else if nukes_enabled
                && !has_anti_nuke
                && st.anti_nuke_count == 0
                && (difficulty >= AiDifficulty::Hard || st.stock_tactics)
                && max_slots >= 5
                && can_install(ModularSlotKind::AntiNuke)
            {
                Some(ModularSlotKind::AntiNuke)
            } else if !has_shield
                && max_slots >= 4
                && difficulty >= AiDifficulty::Medium
                && can_install(ModularSlotKind::ShieldGen)
            {
                Some(ModularSlotKind::ShieldGen)
            } else if !has_blink
                && max_slots >= 5
                && difficulty >= AiDifficulty::Medium
                && can_install(ModularSlotKind::Blink)
            {
                Some(ModularSlotKind::Blink)
            } else if !has_speed
                && max_slots >= 4
                && difficulty >= AiDifficulty::Medium
                && can_install(ModularSlotKind::Speed)
            {
                Some(ModularSlotKind::Speed)
            } else if empty_remaining == 1
                && !has_blink
                && difficulty >= AiDifficulty::Hard
                && *remaining_credits >= 10_000
                && budget < slot_cost(ModularSlotKind::Blink, false)
            {
                // Keep the final slot briefly open when already close to Blink funding.
                None
            } else if !has_artillery && can_install(ModularSlotKind::Artillery) {
                Some(ModularSlotKind::Artillery)
            } else if !has_lightning && can_install(ModularSlotKind::Lightning) {
                Some(ModularSlotKind::Lightning)
            } else if can_install(ModularSlotKind::GunTurret) {
                Some(ModularSlotKind::GunTurret)
            } else if can_install(ModularSlotKind::SmallGun) {
                Some(ModularSlotKind::SmallGun)
            } else {
                None
            };

            if let Some(kind) = chosen
                && kind_supported(kind)
                && slot_cost(kind, false) <= *remaining_credits
            {
                if let Some((draw, ctx)) = stock_gate.as_mut() {
                    ctx.wealthy = *remaining_credits >= 30_000;
                    let priority = entry
                        .ai_upgrade_priority()
                        .or(Some(MODULAR_SPIDER_EMPTY_SLOT_AI_UPGRADE_PRIORITY));
                    if !stock_upgrade_gate_accepts(priority, false, false, *ctx, &mut **draw) {
                        continue;
                    }
                }
                let cost = slot_cost(kind, false);
                *remaining_credits = remaining_credits.saturating_sub(cost);
                if let Some((_, ctx)) = stock_gate.as_mut() {
                    ctx.wealthy = *remaining_credits >= 30_000;
                }
                slots[slot_idx] = rw_sim::ModularSlotState::installed(kind, cost);
                installed_this_tick[slot_idx] = true;
                actions_issued = actions_issued.saturating_add(1);
                if let Ok(slot_u8) = u8::try_from(slot_idx) {
                    if world.is_none() {
                        pending_slot_work.insert((unit.id, slot_u8), now.advancing(600));
                    }
                    cmds.push(SimCommand::Player {
                        player,
                        command: PlayerCommand::ModularSlotAction {
                            unit: unit.id,
                            slot_index: slot_u8,
                            action: ModularSlotAction::Install(kind),
                        },
                    });
                }
            }
        }

        // Phase B: Upgrade installed T1 modules -> T2 / Flak on Medium+ once spider is armed.
        if difficulty >= AiDifficulty::Medium || st.stock_tactics {
            for (slot_idx, slot) in slots.iter_mut().enumerate().take(max_slots) {
                if actions_issued >= max_actions_per_tick {
                    break;
                }
                // Never upgrade a slot installed on this same tick (keeps snapshot-only
                // `tick_with_map` aligned with `tick_with_world`), and skip incomplete/busy slots.
                if installed_this_tick[slot_idx] {
                    continue;
                }
                let Ok(slot_u8) = u8::try_from(slot_idx) else {
                    continue;
                };
                if let Some(live) = live_unit {
                    if !live.modular_slot_work[slot_idx].completed
                        || !live.modular_slot_children[slot_idx].work_queue.is_empty()
                        || live.modular_slot_children[slot_idx].cooldown_until_ms > world_clock_ms
                    {
                        continue;
                    }
                } else if pending_slot_work.contains_key(&(unit.id, slot_u8)) {
                    // P2AH-026: Prevent snapshot-only (`world == None`) callers from ghost-deducting
                    // in-progress slot installs/upgrades on every economy tick.
                    continue;
                }
                let upgrade_target = match slot.kind {
                    ModularSlotKind::SmallGun => Some(ModularSlotKind::SmallGunT2),
                    ModularSlotKind::AaTurret => {
                        if st.enemy_air_count >= 3 {
                            Some(ModularSlotKind::AaFlak)
                        } else {
                            Some(ModularSlotKind::AaTurretT2)
                        }
                    }
                    ModularSlotKind::GunTurret => Some(ModularSlotKind::GunTurretT2),
                    ModularSlotKind::Fabricator => Some(ModularSlotKind::FabricatorT2),
                    _ => None,
                };
                let Some(target_kind) = upgrade_target.filter(|&k| kind_supported(k)) else {
                    continue;
                };
                let budget = if *remaining_credits >= 25_000 {
                    *remaining_credits
                } else {
                    remaining_credits.saturating_sub(tech_reserve)
                };
                let cost = slot_cost(target_kind, true);
                if cost <= budget && cost <= *remaining_credits {
                    if let Some((draw, ctx)) = stock_gate.as_mut() {
                        ctx.wealthy = *remaining_credits >= 30_000;
                        // P2AH-026: Pass `entry.ai_upgrade_priority()` (honoring `0.0` opt-out).
                        if !stock_upgrade_gate_accepts(
                            entry.ai_upgrade_priority(),
                            false,
                            false,
                            *ctx,
                            &mut **draw,
                        ) {
                            continue;
                        }
                    }
                    *remaining_credits = remaining_credits.saturating_sub(cost);
                    if let Some((_, ctx)) = stock_gate.as_mut() {
                        ctx.wealthy = *remaining_credits >= 30_000;
                    }
                    let total_paid = slot.paid_cost.saturating_add(cost);
                    *slot = rw_sim::ModularSlotState::installed(target_kind, total_paid);
                    actions_issued = actions_issued.saturating_add(1);
                    if world.is_none() {
                        pending_slot_work.insert((unit.id, slot_u8), now.advancing(960));
                    }
                    cmds.push(SimCommand::Player {
                        player,
                        command: PlayerCommand::ModularSlotAction {
                            unit: unit.id,
                            slot_index: slot_u8,
                            action: ModularSlotAction::Upgrade(target_kind),
                        },
                    });
                }
            }
        }
    }
}

/// Emits `QueueNukeMissile` & `QueueAntiNuke` for completed friendly silos and anti-nuke launchers.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "queues ordnance across silos/launchers and ModularSpider anti-nuke modules while tracking pending completions and remaining credits"
)]
pub(crate) fn emit_ordnance_queues(
    player: PlayerId,
    difficulty: AiDifficulty,
    stock_tactics: bool,
    nukes_enabled: bool,
    milestone: TechMilestone,
    awaiting_first_experimental: bool,
    now: Tick,
    friendly: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    world: Option<&rw_sim::SimWorld>,
    remaining_credits: &mut i32,
    pending_nukes: &mut BTreeMap<UnitId, Vec<Tick>>,
    pending_anti_nukes: &mut BTreeMap<UnitId, Vec<Tick>>,
    pending_slot_work: &BTreeMap<(UnitId, u8), Tick>,
    mut stock_gate: Option<(&mut dyn FnMut() -> u32, StockUpgradeContext)>,
    cmds: &mut Vec<SimCommand>,
) {
    // Prune completed or dead ordnance entries.
    pending_nukes.retain(|&uid, ticks| {
        ticks.retain(|&done| done > now);
        !ticks.is_empty() && friendly.iter().any(|u| u.id == uid)
    });
    pending_anti_nukes.retain(|&uid, ticks| {
        ticks.retain(|&done| done > now);
        !ticks.is_empty() && friendly.iter().any(|u| u.id == uid)
    });

    // 1. Queue Nuke Missiles on completed Nuke Silos (`Hard+` in native mode, or any tier in
    //    stock tactics mode when nukes are enabled, target < 2 stored+queued).
    if nukes_enabled && (stock_tactics || difficulty.uses_nukes()) {
        for &u in friendly {
            if u.build_progress_pct < 100 {
                continue;
            }
            let Some(entry) = catalog.get(u.unit_type) else {
                continue;
            };
            let Some(cost) = entry.nuke_missile_cost else {
                continue;
            };
            let cap = 2_u16.min(entry.nuke_max_stored);
            // P2AH-051: Trust authoritative `live.nuke_build_queue` when `world.is_some()` so
            // cancellations or fast producers never leave stale pending timers blocking reloads.
            let queued = if let Some(live) = world.and_then(|w| w.unit(u.id)) {
                live.nuke_build_queue
            } else {
                u16::try_from(pending_nukes.get(&u.id).map_or(0, Vec::len)).unwrap_or(u16::MAX)
            };
            if u.stored_nukes.saturating_add(queued) >= cap || *remaining_credits < cost {
                continue;
            }
            if let Some((draw, ctx)) = stock_gate.as_mut() {
                ctx.wealthy = *remaining_credits >= 30_000;
                if !stock_upgrade_gate_accepts(
                    entry.ai_upgrade_priority(),
                    false,
                    false,
                    *ctx,
                    &mut **draw,
                ) {
                    continue;
                }
            }
            *remaining_credits = remaining_credits.saturating_sub(cost);
            if let Some((_, ctx)) = stock_gate.as_mut() {
                ctx.wealthy = *remaining_credits >= 30_000;
            }
            let list = pending_nukes.entry(u.id).or_default();
            let base = list.last().copied().unwrap_or(now).max(now);
            list.push(base.advancing(u64::from(entry.nuke_build_ticks.max(60))));
            cmds.push(SimCommand::Player {
                player,
                command: PlayerCommand::QueueNukeMissile {
                    silo: u.id,
                    count: 1,
                },
            });
        }
    }

    // 2. Queue Anti-Nuke Interceptors on completed Anti-Nuke Launchers (`Medium+` when nukes enabled,
    //    target < 4 stored+queued).
    // Prioritize static Anti-Nuke defense structures ahead of mobile units carrying interceptors
    // (`nautilus`, `carrier`, `support_hovertank`, and `modular_spider` with AntiNuke module).
    if nukes_enabled && !matches!(difficulty, AiDifficulty::VeryEasy | AiDifficulty::Easy) {
        struct AntiNukeLauncherCandidate<'a> {
            unit: &'a UnitSnapshot,
            is_structure: bool,
            cost: i32,
            max_stored: u16,
            build_ticks: u32,
            priority_pct: Option<f32>,
        }
        let mut launchers: Vec<AntiNukeLauncherCandidate<'_>> = friendly
            .iter()
            .copied()
            .filter(|u| u.build_progress_pct >= 100)
            .filter_map(|u| {
                let e = catalog.get(u.unit_type)?;
                let max_slots = usize::from(e.max_module_slots).min(u.modular_slots.len());
                // P2AH-051: Match `SimWorld::handle_queue_anti_nuke` precedence (`max_slots > 0`
                // routes to completed modular Anti-Nuke slots BEFORE checking innate anti-nuke).
                if max_slots > 0 {
                    let has_ready_anti_nuke_slot = u.modular_slots[..max_slots]
                        .iter()
                        .enumerate()
                        .any(|(s_idx, s)| {
                            if s.kind != ModularSlotKind::AntiNuke {
                                return false;
                            }
                            if let Some(w) = world {
                                w.unit(u.id).is_some_and(|live| {
                                    live.modular_slot_work[s_idx].completed
                                        && !live.modular_slot_children[s_idx].work_queue.iter().any(
                                            |i| i.kind == rw_sim::ModularSlotQueueKind::Reclaim,
                                        )
                                })
                            } else {
                                // P2AH-051: When `world == None`, don't queue interceptors on a
                                // freshly installing AntiNuke slot tracked in `pending_slot_work`.
                                u8::try_from(s_idx).is_ok_and(|slot_u8| {
                                    !pending_slot_work.contains_key(&(u.id, slot_u8))
                                })
                            }
                        });
                    if has_ready_anti_nuke_slot {
                        let spec = rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC;
                        return Some(AntiNukeLauncherCandidate {
                            unit: u,
                            is_structure: e.is_structure,
                            cost: spec.interceptor_cost,
                            max_stored: spec.max_stored,
                            build_ticks: spec.build_ticks,
                            priority_pct: Some(MODULAR_SPIDER_ANTI_NUKE_AI_UPGRADE_PRIORITY),
                        });
                    }
                    return None;
                }
                if let Some(cost) = e.anti_nuke_cost {
                    return Some(AntiNukeLauncherCandidate {
                        unit: u,
                        is_structure: e.is_structure,
                        cost,
                        max_stored: e.anti_nuke_max_stored,
                        build_ticks: e.anti_nuke_build_ticks,
                        priority_pct: e.ai_upgrade_priority(),
                    });
                }
                None
            })
            .collect();
        launchers.sort_by_key(|c| (!c.is_structure, c.unit.id.index));

        for candidate in launchers {
            let (u, cost, max_stored, build_ticks, priority_pct) = (
                candidate.unit,
                candidate.cost,
                candidate.max_stored,
                candidate.build_ticks,
                candidate.priority_pct,
            );
            // Stock 1 interceptor immediately before our 1st Experimental (including while the
            // Experimental Factory is under construction!), 2 interceptors while saving for a
            // Nuke Silo ($45k), and top up to 4 once strategic milestones complete!
            let target_cap: u16 = if awaiting_first_experimental {
                1
            } else {
                match milestone {
                    TechMilestone::FirstExperimentalUnit => 1,
                    TechMilestone::NukeSilo => 2,
                    _ => 4,
                }
            };
            let cap = target_cap.min(max_stored);
            let queued = if let Some(live) = world.and_then(|w| w.unit(u.id)) {
                let modular_queued: u16 = live
                    .modular_slot_children
                    .iter()
                    .map(|c| {
                        u16::try_from(
                            c.work_queue
                                .iter()
                                .filter(|i| {
                                    i.kind == rw_sim::ModularSlotQueueKind::BuildInterceptor
                                })
                                .count(),
                        )
                        .unwrap_or(0)
                    })
                    .sum();
                live.anti_nuke_build_queue.saturating_add(modular_queued)
            } else {
                u16::try_from(pending_anti_nukes.get(&u.id).map_or(0, Vec::len)).unwrap_or(u16::MAX)
            };
            if u.stored_anti_nukes.saturating_add(queued) >= cap || *remaining_credits < cost {
                continue;
            }
            if let Some((draw, ctx)) = stock_gate.as_mut() {
                ctx.wealthy = *remaining_credits >= 30_000;
                if !stock_upgrade_gate_accepts(priority_pct, false, false, *ctx, &mut **draw) {
                    continue;
                }
            }
            *remaining_credits = remaining_credits.saturating_sub(cost);
            if let Some((_, ctx)) = stock_gate.as_mut() {
                ctx.wealthy = *remaining_credits >= 30_000;
            }
            let list = pending_anti_nukes.entry(u.id).or_default();
            let base = list.last().copied().unwrap_or(now).max(now);
            list.push(base.advancing(u64::from(build_ticks.max(60))));
            cmds.push(SimCommand::Player {
                player,
                command: PlayerCommand::QueueAntiNuke {
                    launcher: u.id,
                    count: 1,
                },
            });
        }
    }
}

/// Maximum number of T1 extractors allowed to bypass large tech saving reserves so higher
/// difficulties never freeze on `6` extractors while saving for superstructures.
#[must_use]
pub(crate) const fn extractor_free_cap(difficulty: AiDifficulty) -> usize {
    match difficulty {
        AiDifficulty::VeryEasy => 2,
        AiDifficulty::Easy => 4,
        AiDifficulty::Medium => 6,
        AiDifficulty::Hard => 8,
        AiDifficulty::VeryHard => 10,
        AiDifficulty::Impossible => 12,
    }
}

/// Monotonic minimum standing combat army maintained during high-cost tech saving reserves
/// (`>= 3,500`) so higher tiers never collapse below lower tiers in army power.
#[must_use]
pub(crate) const fn standing_army_floor(difficulty: AiDifficulty) -> usize {
    match difficulty {
        AiDifficulty::VeryEasy => 4,
        AiDifficulty::Easy => 8,
        AiDifficulty::Medium => 14,
        AiDifficulty::Hard => 26,
        AiDifficulty::VeryHard => 32,
        AiDifficulty::Impossible => 40,
    }
}

/// Target early passive Fabricators built once mid-game army & core factories are online
/// so Medium/Hard/VeryHard never finish at `Fab = 0` due to factory queues draining credits below `$2,200`.
#[must_use]
pub(crate) const fn early_fabricator_target(difficulty: AiDifficulty) -> usize {
    match difficulty {
        AiDifficulty::VeryEasy | AiDifficulty::Easy | AiDifficulty::Impossible => 0,
        AiDifficulty::Medium => 1,
        AiDifficulty::Hard => 2,
        AiDifficulty::VeryHard => 3,
    }
}

/// Active critical technology milestone guiding dynamic saving across upgrades, builds, and queues.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum TechMilestone {
    /// No active saving milestone; spend freely.
    None,
    /// Saving for a core Extractor or core Factory (`$700–$1,000`).
    CoreExpansion,
    /// Saving for T1 -> T2 Extractor upgrade (`$1,400`).
    ExtractorUpgrade,
    /// Saving for first T1 -> T2 Factory upgrade (`$2,000`, unlocks T2 engineers!).
    FirstT2Factory,
    /// Saving for first T2 Engineer (`combat_engineer` / `mech_engineer`, `$3,500–$5,000`).
    FirstT2Engineer,
    /// Saving for Experimental Factory (`$11,000`).
    ExperimentalFactory,
    /// Saving for Anti-Nuke Launcher (`$15,000`).
    AntiNukeLauncher,
    /// Saving for first Experimental superunit (`$12,000–$18,000`).
    FirstExperimentalUnit,
    /// Saving for Nuke Silo (`$45,000`).
    NukeSilo,
    /// Saving for the first warhead/interceptor inside a completed empty Nuke Silo or Anti-Nuke Launcher.
    OrdnanceAmmo,
}

/// Computes `(reserve_credits, milestone)` for the next unachieved tech milestone so parallel
/// low-tier production or secondary upgrades never starve expansion, T2 factories, T2 engineers,
/// Experimental Factories, Anti-Nukes, Experimentals, or Nuke Silos.
/// Never starves early defense or active home threats.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "evaluates ordered economic and technology milestones cleanly per difficulty"
)]
pub(crate) fn compute_tech_saving_reserve(
    st: EconomyStatus,
    catalog: &RegistryCatalog,
    all_builders: &[&UnitSnapshot],
    all_completed_producers: &[&UnitSnapshot],
    legal_structures: &[&CatalogEntry],
    upgradable_costs: &[(UnitId, UnitTypeId, i32, u32, u8)],
    empty_ordnance_cost: Option<i32>,
) -> (i32, TechMilestone) {
    if st.home_under_threat || matches!(st.posture, AiPosture::AllIn) {
        return (0, TechMilestone::None);
    }

    // Never leave a freshly completed $15,000 Anti-Nuke Launcher or $45,000 Nuke Silo sitting
    // empty with 0 ammo while 6–14 factories drain the treasury to $200!
    if let Some(cost) = empty_ordnance_cost {
        return (cost, TechMilestone::OrdnanceAmmo);
    }

    let max_tier = st.difficulty.max_tech_tier();
    // Look up direct-build cumulative structure cost across ALL living builders (not just idle
    // ones!) so a builder briefly finishing a nearby task NEVER drops our milestone savings and
    // T2-only engineers reserve full `direct_build_cost`!
    // P2AH-002: Honor `st.max_tech_level` and `max_tier` so AI never locks reserves for
    // structures that `all_buildable` forbids.
    let min_buildable_cost = |pred: &dyn Fn(&CatalogEntry) -> bool| -> Option<i32> {
        catalog
            .buildable_structures()
            .into_iter()
            .filter(|e| {
                e.direct_build_cost > 0
                    && e.tech_level <= st.max_tech_level
                    && e.tech_tier <= max_tier
                    && pred(e)
                    && all_builders.iter().any(|b| {
                        catalog
                            .get(b.unit_type)
                            .is_some_and(|be| be.can_build_structure(e))
                    })
            })
            .map(|e| e.direct_build_cost)
            .min()
    };

    // Look up producible unit cost across ALL completed producers (even while busy building a unit!)
    // so a T2 factory producing a tank NEVER drops our T2 Engineer / Experimental Unit savings!
    // P2AH-002: Honor `st.max_tech_level` and `max_tier` so `max_tech_level = 1` matches NEVER
    // permanently deadlock saving `$3,500` for unproducible T2 engineers!
    let min_producible_cost = |pred: &dyn Fn(&CatalogEntry) -> bool| -> Option<i32> {
        catalog
            .producible_units_ext(st.allow_starter_units)
            .into_iter()
            .filter(|e| {
                e.cost_credits > 0
                    && e.tech_level <= st.max_tech_level
                    && e.tech_tier <= max_tier
                    && pred(e)
                    && all_completed_producers.iter().any(|p| {
                        catalog
                            .get(p.unit_type)
                            .is_some_and(|pe| pe.can_produce_unit_ext(e, st.allow_starter_units))
                    })
            })
            .map(|e| e.cost_credits)
            .min()
    };

    // P2AH-049: On `air_only_isolated` maps, reserve the Air Factory cost (`$1,000`) rather than
    // a trapped Land Factory (`$700`) whenever an Air Factory exists in the catalog.
    let air_only_fac_filter = |e: &CatalogEntry| -> bool {
        e.is_factory
            && !e.is_experimental_factory()
            && (!st.water_profile.air_only_isolated
                || classify_factory(e, catalog) == FactoryKind::Air)
    };

    // Reserve for first factory if none built yet (all difficulties).
    if st.total_factory_count == 0 {
        let cost = legal_structures
            .iter()
            .filter(|e| air_only_fac_filter(e))
            .map(|e| e.direct_build_cost)
            .min()
            .or_else(|| min_buildable_cost(&air_only_fac_filter))
            .or_else(|| {
                legal_structures
                    .iter()
                    .filter(|e| e.is_factory && !e.is_experimental_factory())
                    .map(|e| e.direct_build_cost)
                    .min()
            })
            .or_else(|| min_buildable_cost(&|e| e.is_factory && !e.is_experimental_factory()))
            .unwrap_or(700);
        return (cost, TechMilestone::CoreExpansion);
    }

    if st.difficulty == AiDifficulty::VeryEasy {
        // Reserve for 2nd natural extractor on VeryEasy if unclaimed so cheap tanks don't starve it.
        if st.unclaimed_node_count > 0
            && st.extractor_count < st.difficulty.max_extractors()
            && let Some(cost) = legal_structures
                .iter()
                .filter(|e| e.is_extractor)
                .map(|e| e.direct_build_cost)
                .min()
                .or_else(|| min_buildable_cost(&|e| e.is_extractor))
        {
            return (cost, TechMilestone::CoreExpansion);
        }
        return (0, TechMilestone::None);
    }

    // Core expansion reserve: ensure natural extractors (up to 3 early, then up to 6 on Hard+ once
    // an army is online) & first 2–3 factories aren't starved by 6-factory $350 unit spam!
    let core_ext_target = st.difficulty.max_extractors().min(3);
    let mid_ext_target = match st.difficulty {
        AiDifficulty::VeryEasy => 2,
        AiDifficulty::Easy => 4,
        AiDifficulty::Medium => 5,
        AiDifficulty::Hard | AiDifficulty::VeryHard => 6,
        AiDifficulty::Impossible => 7,
    }
    .min(st.difficulty.max_extractors());
    let need_ext_reserve = st.unclaimed_node_count > 0
        && ((st.extractor_count < core_ext_target && st.combat_unit_count >= 1)
            || (st.extractor_count < mid_ext_target
                && st.combat_unit_count >= 8
                && st.total_factory_count >= 2));
    if need_ext_reserve
        && let Some(cost) = legal_structures
            .iter()
            .filter(|e| e.is_extractor)
            .map(|e| e.direct_build_cost)
            .min()
            .or_else(|| min_buildable_cost(&|e| e.is_extractor))
    {
        return (cost, TechMilestone::CoreExpansion);
    }
    let core_fac_target = match st.difficulty {
        AiDifficulty::VeryEasy => 1,
        AiDifficulty::Easy | AiDifficulty::Medium | AiDifficulty::Hard | AiDifficulty::VeryHard => {
            2
        }
        AiDifficulty::Impossible => 3,
    };
    if st.total_factory_count < core_fac_target
        && st.combat_unit_count >= 2
        && let Some(cost) = legal_structures
            .iter()
            .filter(|e| air_only_fac_filter(e))
            .map(|e| e.direct_build_cost)
            .min()
            .or_else(|| min_buildable_cost(&air_only_fac_filter))
            .or_else(|| {
                legal_structures
                    .iter()
                    .filter(|e| e.is_factory && !e.is_experimental_factory())
                    .map(|e| e.direct_build_cost)
                    .min()
            })
            .or_else(|| min_buildable_cost(&|e| e.is_factory && !e.is_experimental_factory()))
    {
        return (cost, TechMilestone::CoreExpansion);
    }

    // Easy: once 2+ extractors, 2 factories, and 6+ combat units exist, upgrade up to 2 extractors
    // from T1 -> T2 when rich, then spend freely on army!
    if st.difficulty == AiDifficulty::Easy {
        if st.combat_unit_count >= 6
            && st.t2_extractor_or_higher_count < 2
            && let Some(&(_, _, cost, _, _)) = upgradable_costs.iter().find(|x| x.4 == 1)
        {
            return (cost, TechMilestone::ExtractorUpgrade);
        }
        return (0, TechMilestone::None);
    }

    // Milestone 1: Upgrade 1st factory to T2 (`Medium+`), AND ensure `air_factory_t2` on water or
    // air-only maps (unlocking Dropships, Gunships, and Bombers without delay!).
    let need_air_t2 = (st.water_profile.is_water_heavy || st.water_profile.air_only_isolated)
        && st.air_t2_factory_count == 0;
    if (st.t2_factory_count == 0 || need_air_t2)
        && st.combat_unit_count >= 4
        && let Some(&(_, _, cost, _, _)) = upgradable_costs.iter().find(|x| x.4 == 0)
    {
        return (cost, TechMilestone::FirstT2Factory);
    }

    // Milestone 2: Train first T2 Engineer once a T2 factory can produce one (`Medium+`).
    // Ensure Medium/Hard/VeryHard field a solid early combat wave before saving `$3,500–$5,000`
    // for a T2 engineer so early aggression from equal or lower tiers never overruns them.
    let min_army_t2_eng: usize = match st.difficulty {
        AiDifficulty::Medium => 14,
        AiDifficulty::Hard => 12,
        AiDifficulty::VeryHard => 8,
        _ => 2,
    };
    if st.t2_engineer_count == 0
        && st.desired_t2_engineers() > 0
        && st.combat_unit_count >= min_army_t2_eng
        && let Some(cost) = min_producible_cost(&CatalogEntry::is_t2_engineer)
    {
        return (cost, TechMilestone::FirstT2Engineer);
    }

    // Milestone 3 (`Medium+`): Upgrade safe T1 Extractors -> T2, and on `Hard`/`VeryHard`
    // upgrade core T2 Extractors -> T3 (`$4,000` each) once a standing army is online so economy
    // scales sharply across tiers BEFORE expensive late-game superstructures!
    let target_t2_exts: usize = match st.difficulty {
        AiDifficulty::Medium => 2,
        AiDifficulty::Hard => {
            if st.combat_unit_count >= 12 {
                5
            } else {
                2
            }
        }
        AiDifficulty::VeryHard | AiDifficulty::Impossible => 6,
        _ => 0,
    };
    if st.t2_extractor_or_higher_count < target_t2_exts
        && st.combat_unit_count >= 4
        && let Some(&(_, _, cost, _, _)) = upgradable_costs.iter().find(|x| x.4 == 1)
    {
        return (cost, TechMilestone::ExtractorUpgrade);
    }
    let (target_t3_exts, min_army_for_t3_ext): (usize, usize) = match st.difficulty {
        AiDifficulty::Hard => (3, 24),
        AiDifficulty::VeryHard => (4, 20),
        _ => (0, usize::MAX),
    };
    if target_t3_exts > 0
        && st.t3_extractor_or_higher_count < target_t3_exts
        && st.combat_unit_count >= min_army_for_t3_ext
        && let Some(&(_, _, cost, _, _)) = upgradable_costs.iter().find(|x| x.4 == 2)
    {
        return (cost, TechMilestone::ExtractorUpgrade);
    }

    // Milestone 3b (`Medium`/`Hard`): Build early passive Fabricators once mid-game army &
    // extractors are online so continuous factory queues never starve `$2,200` Fabricators.
    let fab_target = early_fabricator_target(st.difficulty);
    let min_army_for_fab: usize = match st.difficulty {
        AiDifficulty::Hard => 36,
        AiDifficulty::Medium | AiDifficulty::VeryHard => 44,
        _ => usize::MAX,
    };
    let vh_post_super_ready = st.difficulty != AiDifficulty::VeryHard
        || (st.exp_factory_count > 0
            && (!st.allows_anti_nuke() || st.anti_nuke_count > 0)
            && st.experimental_unit_count > 0);
    if fab_target > 0
        && st.fabricator_count < fab_target
        && st.combat_unit_count >= min_army_for_fab
        && vh_post_super_ready
        && st.total_factory_count >= 2
        && (st.extractor_count >= 4 || st.unclaimed_node_count == 0)
        && let Some(cost) = min_buildable_cost(&|e| e.is_fabricator)
    {
        return (cost, TechMilestone::CoreExpansion);
    }

    // Save over 15,000 credits for the first Experimental Factory only once
    // the army and T2 extractors can support it. Hard also requires TechRush.
    let min_army_for_exp: usize = match st.difficulty {
        AiDifficulty::Hard => 48,
        AiDifficulty::VeryHard => 24,
        _ => 20,
    };
    let min_t2_ext_for_exp: usize = if st.difficulty == AiDifficulty::VeryHard {
        5
    } else {
        6
    };
    let exp_eco_ready = st.difficulty == AiDifficulty::Impossible
        || (st.combat_unit_count >= min_army_for_exp
            && (st.t2_extractor_or_higher_count >= min_t2_ext_for_exp
                || (st.unclaimed_node_count == 0
                    && st.t2_extractor_or_higher_count >= st.extractor_count.min(4))));
    if st.allows_experimental_factory_milestone()
        && st.total_factory_count >= 2
        && exp_eco_ready
        && let Some(cost) = min_buildable_cost(&CatalogEntry::is_experimental_factory)
    {
        return (cost.max(15_001), TechMilestone::ExperimentalFactory);
    }

    // Milestone 5 (`VeryHard+` or `Hard` with completed Exp Factory): First Experimental superunit!
    // Scope `min_producible_cost` strictly to completed `ExperimentalFactory` producers, honoring
    // `st.max_tech_level`, `max_tier` (`P2AH-002`), and Air-only domain filtering (`P2AH-049`).
    if st.allows_experimental_units()
        && st.exp_factory_count > 0
        && st.experimental_unit_count == 0
        && (st.difficulty == AiDifficulty::Impossible || st.combat_unit_count >= 24)
    {
        let exp_candidates: Vec<&CatalogEntry> = catalog
            .producible_units_ext(st.allow_starter_units)
            .into_iter()
            .filter(|e| {
                e.cost_credits > 0
                    && e.tech_level <= st.max_tech_level
                    && e.tech_tier <= max_tier
                    && !e.is_builder
                    && e.is_experimental
                    && e.is_combat_capable()
                    && all_completed_producers.iter().any(|p| {
                        catalog.get(p.unit_type).is_some_and(|pe| {
                            pe.is_experimental_factory()
                                && pe.can_produce_unit_ext(e, st.allow_starter_units)
                        })
                    })
            })
            .collect();
        let air_filtered_cost = if st.water_profile.air_only_isolated {
            exp_candidates
                .iter()
                .filter(|e| e.move_domain == MoveDomain::Air)
                .map(|e| e.cost_credits)
                .min()
        } else {
            None
        };
        if let Some(cost) =
            air_filtered_cost.or_else(|| exp_candidates.iter().map(|e| e.cost_credits).min())
        {
            return (cost, TechMilestone::FirstExperimentalUnit);
        }
    }

    // Milestone 6 (`P2AH-025`): Shared `wants_anti_nuke_now()` predicate ensures `VeryHard` never
    // locks `$15,000` in reserve while `pick_next_structure_for_role` refuses to build Anti-Nuke.
    if st.wants_anti_nuke_now()
        && let Some(cost) = min_buildable_cost(&|e| e.is_anti_nuke)
    {
        return (cost, TechMilestone::AntiNukeLauncher);
    }

    // Milestone 7 (`Hard+` with nukes enabled + Anti-Nuke + dominant economy/army): Nuke Silo!
    // P2AH-003: Gate on `allows_building_nuke_silo()` so `stock_tactics` (which forbids building
    // new Nuke Silos) NEVER permanently hoards `$45,000` in `TechMilestone::NukeSilo`!
    let exp_ready_or_hard = st.exp_factory_count > 0 || st.difficulty == AiDifficulty::Hard;
    let nuke_ready_for_tier = match st.difficulty {
        AiDifficulty::Impossible => true,
        AiDifficulty::VeryHard => {
            st.income_per_sec >= 420
                && st.combat_unit_count >= 65
                && (st.t3_extractor_or_higher_count >= 6
                    || (st.unclaimed_node_count == 0
                        && st.t3_extractor_or_higher_count >= st.extractor_count.min(3)))
        }
        AiDifficulty::Hard => {
            st.income_per_sec >= 340
                && st.combat_unit_count >= 75
                && st.t3_extractor_or_higher_count >= 6
        }
        _ => false,
    };
    if st.allows_building_nuke_silo()
        && st.nuke_silo_count == 0
        && exp_ready_or_hard
        && st.anti_nuke_count > 0
        && nuke_ready_for_tier
        && let Some(cost) = min_buildable_cost(&|e| e.is_nuke)
    {
        return (cost, TechMilestone::NukeSilo);
    }

    (0, TechMilestone::None)
}

/// Returns prioritized legal structure upgrades `(structure_id, target_type, cost, build_ticks, priority_bucket)`.
///
/// Priority buckets:
/// - `0`: First T1 Factory -> T2 Factory (`Medium+`, unlocks T2 engineers & T2 units!)
/// - `1`: T1 Extractor -> T2 Extractor (`Easy+`)
/// - `2`: T2 Extractor -> T3 Extractor (`Medium+`)
/// - `3`: Additional T1 Factories -> T2 Factories (`Medium+`)
/// - `4`: Fabricators T1 -> T2 -> T3 (`Medium+`)
/// - `5`: T3 Extractor -> Overclocked/Reinforced (`Hard+`)
/// - `6`: Turrets / Laser Defenses / Watch Towers (`Hard+`)
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "classifies factory, extractor, fabricator, and defense upgrade priority buckets across water and air-only maps"
)]
pub(crate) fn find_prioritized_upgrades(
    friendly: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    registry: &rw_types::BakedRegistry,
    upgrading: &BTreeMap<UnitId, Tick>,
    st: EconomyStatus,
    max_tech_level: u8,
) -> Vec<(UnitId, UnitTypeId, i32, u32, u8)> {
    if !st.difficulty.uses_upgrades_and_reclaim() {
        return Vec::new();
    }
    let max_tier = st.difficulty.max_tech_tier();
    let allow_exp = st.allows_experimental_units();
    let any_factory_upgrading = friendly.iter().any(|u| {
        upgrading.contains_key(&u.id) && catalog.get(u.unit_type).is_some_and(|e| e.is_factory)
    });
    let any_air_factory_upgrading = friendly.iter().any(|u| {
        upgrading.contains_key(&u.id)
            && catalog
                .get(u.unit_type)
                .is_some_and(|e| e.is_factory && classify_factory(e, catalog) == FactoryKind::Air)
    });
    let mut out = Vec::new();

    for &unit in friendly {
        if !unit.is_structure || unit.build_progress_pct < 100 || upgrading.contains_key(&unit.id) {
            continue;
        }
        let Some(cur) = catalog.get(unit.unit_type) else {
            continue;
        };
        if cur.upgrade_to.is_empty() {
            continue;
        }

        let legal_targets: Vec<&CatalogEntry> = cur
            .upgrade_to
            .iter()
            .filter_map(|&tid| catalog.get(tid))
            .filter(|next| {
                !next.sandbox_only
                    && !next.starter_unit_only
                    && next.tech_tier <= max_tier
                    && next.tech_level <= max_tech_level
                    && (allow_exp || !next.is_experimental)
                    && next.cost_credits > 0
            })
            .collect();
        if legal_targets.is_empty() {
            continue;
        }

        // P2AH-023: For branching defense structures (`turret_t1` -> `turret_t2`/artillery/
        // lightning/flame; `aa_turret_t1` -> `aa_turret_t2`/flak), deterministically diversify
        // branches (~50% primary `upgrade_to[0]`, ~50% alternates) instead of turning 100% into
        // the cheapest `flame_turret`. For extractors, prefer Overclocked on VeryHard/Impossible.
        let best_target = if cur.is_turret && legal_targets.len() > 1 {
            let primary = legal_targets[0];
            let alts = &legal_targets[1..];
            if st.enemy_air_count >= 3
                && cur.can_target_air
                && let Some(&flak) = alts
                    .iter()
                    .filter(|e| e.can_target_air && e.has_splash && e.cost_credits <= st.credits)
                    .max_by_key(|e| (e.cost_credits, e.id))
                && unit.id.index % 2 == 1
            {
                Some(flak)
            } else if unit.id.index % 2 == 0 {
                Some(primary)
            } else {
                let alt_idx = usize::try_from(unit.id.index / 2).unwrap_or(0) % alts.len();
                Some(alts[alt_idx])
            }
        } else {
            legal_targets.into_iter().min_by_key(|next| {
                let prefer_income: i32 = if st.difficulty >= AiDifficulty::VeryHard {
                    -next.income_per_sec
                } else {
                    0
                };
                (prefer_income, next.cost_credits, next.id)
            })
        };

        let Some(next) = best_target else {
            continue;
        };

        let bucket: u8 = if cur.is_factory && cur.tech_tier == 1 {
            let kind = classify_factory(cur, catalog);
            // Only upgrade our first factory to T2 on Medium+ once we have >= 2 factories or >= 1 extractor
            // (and never stall Easy with T2 factory upgrade when Easy only wants simple T1-T2 eco).
            if matches!(st.difficulty, AiDifficulty::Easy) {
                if st.credits < next.cost_credits.saturating_add(1_200) {
                    continue;
                }
                3
            } else if (st.water_profile.is_water_heavy || st.water_profile.air_only_isolated)
                && kind == FactoryKind::Air
                && st.air_t2_factory_count == 0
                && !any_air_factory_upgrading
                && (st.total_factory_count >= 2 || st.extractor_count >= 1)
            {
                // Keep `air_factory_t1 -> air_factory_t2` in priority bucket 0 on water and
                // air-only maps whenever `air_t2 == 0` so Dropships/Gunships/Bombers aren't delayed!
                0
            } else if st.t2_factory_count == 0
                && !any_factory_upgrading
                && (st.total_factory_count >= 2 || st.extractor_count >= 1)
            {
                // Prefer Air on air-only maps, Land/Naval/Air on water maps, Land on land maps.
                let is_primary_upgrade = if st.water_profile.air_only_isolated {
                    kind == FactoryKind::Air
                } else if st.water_profile.is_water_heavy {
                    matches!(
                        kind,
                        FactoryKind::Land | FactoryKind::Naval | FactoryKind::Air
                    )
                } else {
                    kind == FactoryKind::Land
                };
                if is_primary_upgrade { 0 } else { 3 }
            } else if st.t2_factory_count > 0 {
                if st.water_profile.air_only_isolated && kind != FactoryKind::Air {
                    continue;
                }
                3
            } else {
                continue;
            }
        } else if cur.is_factory && cur.tech_tier >= 2 {
            // P2AH-048: Modded T2 -> T3 factory upgrades belong in factory bucket 3, not bucket 6.
            if st.water_profile.air_only_isolated
                && classify_factory(cur, catalog) != FactoryKind::Air
            {
                continue;
            }
            3
        } else if cur.is_extractor && cur.tech_tier == 1 {
            if st.total_factory_count == 0 {
                continue;
            }
            1
        } else if cur.is_extractor && cur.tech_tier == 2 {
            if matches!(st.difficulty, AiDifficulty::Easy) && !st.stock_tactics {
                continue;
            }
            2
        } else if cur.is_extractor && cur.tech_tier >= 3 {
            // P2AH-027: All stock tiers upgrade T3->T4 extractors and defenses.
            if st.difficulty < AiDifficulty::Hard && !st.stock_tactics {
                continue;
            }
            5
        } else if cur.is_fabricator {
            if st.difficulty < AiDifficulty::Medium && !st.stock_tactics {
                continue;
            }
            4
        } else {
            if st.difficulty < AiDifficulty::Hard && !st.stock_tactics {
                continue;
            }
            6
        };

        // P2AH-051: Derive upgrade duration from `traits.upgrade_rate` when specified, falling back
        // to `build_time_ticks` so `upgrading` timers match real `SimWorld` upgrade durations.
        let build_ticks = registry.unit(next.id).map_or(1_200, |p| {
            if let Some(rate) = p.traits.upgrade_rate
                && rate.is_finite()
                && rate > 0.0
            {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped positive finite upgrade tick estimate fits in u32"
                )]
                let est = (1.0_f64 / f64::from(rate)).ceil().clamp(60.0, 100_000.0) as u32;
                est
            } else {
                p.build_time_ticks.max(60)
            }
        });
        out.push((unit.id, next.id, next.cost_credits, build_ticks, bucket));
    }

    out.sort_by_key(|&(uid, _, cost, _, bucket)| (bucket, cost, uid.index));
    out
}

/// Picks the next highest-priority legal structure for parallel builder dispatch,
/// honoring Grand Strategy `posture`/`preferred_domain`, optional `struct_hint`,
/// experimental thresholds, and per-zone AA turret caps.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "evaluates difficulty-scaled and strategy-driven structure roles cleanly from highest to lowest priority"
)]
pub(crate) fn pick_next_structure_for_role<'a>(
    legal: &[&'a CatalogEntry],
    available_builders: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    st: EconomyStatus,
    remaining_credits: i32,
    tech_reserve: i32,
) -> Option<(&'a CatalogEntry, BuildZone)> {
    if available_builders.is_empty() {
        return None;
    }

    let builder_can = |entry: &CatalogEntry| -> bool {
        available_builders.iter().any(|b| {
            catalog
                .get(b.unit_type)
                .is_some_and(|be| be.can_build_structure(entry))
        })
    };

    let aa_zone_cap = st.difficulty.max_aa_turrets_per_zone();
    let aa_zone = if st.aa_turrets_near_base >= aa_zone_cap && st.has_expansion_outpost {
        BuildZone::Expansion
    } else {
        BuildZone::Frontline
    };

    // 0a. HQ rebuild recovery: if the team lost its Command Center and a builder in this pack is
    //     permitted to rebuild `command_center`, prioritize rebuilding it in `Core` once affordable.
    if let Some(&hq) = legal
        .iter()
        .filter(|e| {
            e.is_command_center && e.direct_build_cost <= remaining_credits && builder_can(e)
        })
        .min_by_key(|e| (e.direct_build_cost, e.id))
    {
        return Some((hq, BuildZone::Core));
    }

    // 0. Strategy-driven CounterAir / Turtle emergency defense response (before surplus expansion!).
    if matches!(st.posture, AiPosture::CounterAir)
        && st.total_factory_count >= 1
        && st.defense_count < st.max_defenses()
        && (st.aa_turrets_near_base < aa_zone_cap || st.has_expansion_outpost)
        && let Some(&aa) = legal
            .iter()
            .filter(|e| {
                e.is_turret
                    && e.can_target_air
                    && e.direct_build_cost <= remaining_credits
                    && builder_can(e)
            })
            .min_by_key(|e| (e.direct_build_cost, e.id))
    {
        return Some((aa, aa_zone));
    }

    // 1. First Extractor OR expanding extractors up to difficulty cap (honor full cap, NO .min(6)!).
    // Claiming an unclaimed $700 resource node ALWAYS pays back quickly — never block it behind
    // $11k–$45k late-game superstructure savings!
    let want_extractor = st.unclaimed_node_count > 0
        && st.extractor_count < st.difficulty.max_extractors()
        && (st.extractor_count == 0 || st.total_factory_count >= 1);
    let ext_free_cap: usize = extractor_free_cap(st.difficulty);
    let ext_budget = if st.extractor_count < ext_free_cap || tech_reserve >= 10_000 {
        remaining_credits
    } else {
        remaining_credits.saturating_sub(tech_reserve)
    };
    if want_extractor
        && let Some(&ext) = legal
            .iter()
            .filter(|e| e.is_extractor && e.direct_build_cost <= ext_budget && builder_can(e))
            .min_by_key(|e| (e.tech_tier, e.direct_build_cost, e.id))
    {
        return Some((ext, BuildZone::Expansion));
    }

    // 2. First Factory (honors topology AND Loop 3 `preferred_domain` / `posture`!).
    if st.total_factory_count == 0 {
        let has_air_fac_in_catalog = catalog
            .buildable_structures()
            .iter()
            .any(|e| e.is_factory && classify_factory(e, catalog) == FactoryKind::Air);
        let first_fac = legal
            .iter()
            .copied()
            .filter(|e| {
                if !e.is_factory
                    || e.is_experimental_factory()
                    || e.direct_build_cost > remaining_credits
                    || !builder_can(e)
                {
                    return false;
                }
                let kind = classify_factory(e, catalog);
                if kind == FactoryKind::Naval && !st.water_profile.has_navigable_water {
                    return false;
                }
                if st.water_profile.air_only_isolated
                    && has_air_fac_in_catalog
                    && kind != FactoryKind::Air
                {
                    return false;
                }
                true
            })
            .min_by_key(|e| {
                let kind = classify_factory(e, catalog);
                let pref: u8 = if st.water_profile.air_only_isolated {
                    match kind {
                        FactoryKind::Air => 0,
                        FactoryKind::Land => 1,
                        FactoryKind::Mech => 2,
                        FactoryKind::Naval => 3,
                        FactoryKind::Experimental => 4,
                    }
                } else if st.water_profile.is_water_heavy {
                    match kind {
                        FactoryKind::Naval => 0,
                        FactoryKind::Air => 1,
                        FactoryKind::Land => 2,
                        FactoryKind::Mech => 3,
                        FactoryKind::Experimental => 4,
                    }
                } else {
                    match kind {
                        FactoryKind::Land => 0,
                        FactoryKind::Mech => 1,
                        FactoryKind::Air => 2,
                        FactoryKind::Naval => 3,
                        FactoryKind::Experimental => 4,
                    }
                };
                let directive_match = u8::from(
                    !st.water_profile.air_only_isolated
                        && (((matches!(st.posture, AiPosture::CounterAir)
                            || st.preferred_domain == Some(MoveDomain::Air))
                            && kind == FactoryKind::Air)
                            || (st.preferred_domain == Some(MoveDomain::Naval)
                                && st.water_profile.has_navigable_water
                                && kind == FactoryKind::Naval)),
                );
                // Invert `directive_match` (0 = matches Loop 3 directive, 1 = default).
                (
                    1 - directive_match,
                    pref,
                    e.tech_tier,
                    e.direct_build_cost,
                    e.id,
                )
            });
        if let Some(fac) = first_fac {
            return Some((fac, BuildZone::Core));
        }
    }

    // 3. Experimental Factory (`VeryHard`/`Impossible` at `> 15k` 1st / `> 55k` 2nd,
    //    or `Hard` ONLY when Loop 3 selects `TechRush` + `> 15k`!) — bypasses reserve and never
    //    blocked by standard `total_factory_count >= max_factories()`!
    if st.allows_experimental_factory_now()
        && st.exp_factory_count < 2
        && st.total_factory_count >= 2
        && let Some(&exp_fac) = legal
            .iter()
            .filter(|e| {
                e.is_experimental_factory()
                    && e.direct_build_cost <= remaining_credits
                    && builder_can(e)
            })
            .min_by_key(|e| (e.direct_build_cost, e.id))
    {
        return Some((exp_fac, BuildZone::Rear));
    }

    // 4. Anti-Nuke Launcher (`P2AH-025`: shared `wants_anti_nuke_now()` matches reserve logic).
    if st.wants_anti_nuke_now()
        && let Some(&anti) = legal
            .iter()
            .filter(|e| {
                e.is_anti_nuke && e.direct_build_cost <= remaining_credits && builder_can(e)
            })
            .min_by_key(|e| (e.direct_build_cost, e.id))
    {
        return Some((anti, BuildZone::Rear));
    }

    // 5. Nuke Silo (`P2AH-003`: gated on `allows_building_nuke_silo()`, never built in stock mode).
    if st.allows_building_nuke_silo()
        && st.nuke_silo_count < 2
        && (st.exp_factory_count > 0
            || (st.difficulty == AiDifficulty::Hard && st.anti_nuke_count > 0)
            || st.credits >= 48_000)
        && let Some(&nuke) = legal
            .iter()
            .filter(|e| e.is_nuke && e.direct_build_cost <= remaining_credits && builder_can(e))
            .min_by_key(|e| (e.direct_build_cost, e.id))
    {
        return Some((nuke, BuildZone::Rear));
    }

    let discretionary = remaining_credits.saturating_sub(tech_reserve);

    // 5b. Turtle posture prioritizes defensive perimeter before extra factories!
    if matches!(st.posture, AiPosture::Turtle)
        && st.defense_count < st.max_defenses()
        && st.total_factory_count >= 1
        && let Some(&def) = legal
            .iter()
            .filter(|e| {
                (e.is_laser_defense || e.is_turret)
                    && e.direct_build_cost <= remaining_credits
                    && builder_can(e)
            })
            .min_by_key(|e| (!e.is_laser_defense, e.tech_tier, e.direct_build_cost, e.id))
    {
        let zone = if st.has_expansion_outpost && st.defense_count >= 3 {
            BuildZone::Expansion
        } else {
            BuildZone::Frontline
        };
        return Some((def, zone));
    }

    // 5c. Early Fabricator on water/air-only island maps where extractor slots are scarce,
    //     or when `early_fabricator_target` / `Boom` requests passive credit scaling!
    let scarce_island_map = st.water_profile.is_water_heavy || st.water_profile.air_only_isolated;
    let fab_target = early_fabricator_target(st.difficulty);
    let fab_budget = if (scarce_island_map && st.extractor_count <= 1 && st.fabricator_count < 2)
        || (fab_target > 0
            && tech_reserve <= 3_000
            && st.fabricator_count < fab_target
            && (st.extractor_count >= 4 || st.unclaimed_node_count == 0)
            && st.total_factory_count >= 2)
        || (matches!(st.posture, AiPosture::Boom)
            && tech_reserve <= 3_000
            && st.extractor_count >= 2
            && st.fabricator_count < 2)
    {
        remaining_credits
    } else {
        discretionary
    };
    if st.fabricator_count < st.difficulty.max_fabricators().min(fab_target.max(2))
        && (st.extractor_count >= 3 || st.unclaimed_node_count == 0)
        && st.total_factory_count >= 2
        && let Some(&fab) = legal
            .iter()
            .filter(|e| e.is_fabricator && e.direct_build_cost <= fab_budget && builder_can(e))
            .min_by_key(|e| (e.tech_tier, e.direct_build_cost, e.id))
    {
        return Some((fab, BuildZone::Rear));
    }

    // 6. Additional Factories up to difficulty's effective standard factory cap (reserving 1 slot
    //    for Experimental Factory and capping Impossible at 8-10 so factories never starve army cap!).
    let std_factory_cap = st.effective_standard_factory_cap();
    let want_more_factories =
        st.total_factory_count < std_factory_cap && (st.extractor_count >= 1 || scarce_island_map);
    if want_more_factories {
        let urgent_air_fac = (st.water_profile.air_only_isolated
            || matches!(st.posture, AiPosture::CounterAir))
            && st.air_factory_count == 0;
        let urgent_water_fac = !st.water_profile.air_only_isolated
            && st.water_profile.is_water_heavy
            && ((st.water_profile.has_navigable_water && st.naval_factory_count == 0)
                || st.air_factory_count == 0);
        let core_target = match st.difficulty {
            AiDifficulty::VeryEasy => 1,
            AiDifficulty::Easy | AiDifficulty::Medium => 2,
            AiDifficulty::Hard => 3,
            AiDifficulty::VeryHard => 4,
            AiDifficulty::Impossible => 5,
        };
        let fac_budget =
            if st.total_factory_count < core_target || urgent_air_fac || urgent_water_fac {
                remaining_credits
            } else {
                discretionary
            };

        let has_air_fac_in_catalog = catalog
            .buildable_structures()
            .iter()
            .any(|e| e.is_factory && classify_factory(e, catalog) == FactoryKind::Air);
        let next_fac = legal
            .iter()
            .copied()
            .filter(|e| {
                if !e.is_factory
                    || e.is_experimental_factory()
                    || e.direct_build_cost > fac_budget
                    || !builder_can(e)
                {
                    return false;
                }
                let kind = classify_factory(e, catalog);
                if kind == FactoryKind::Naval && !st.water_profile.has_navigable_water {
                    return false;
                }
                if st.water_profile.air_only_isolated
                    && has_air_fac_in_catalog
                    && kind != FactoryKind::Air
                {
                    return false;
                }
                true
            })
            .min_by_key(|e| {
                let kind = classify_factory(e, catalog);
                let directive_bonus = u8::from(
                    !st.water_profile.air_only_isolated
                        && ((matches!(st.posture, AiPosture::CounterAir)
                            && kind == FactoryKind::Air)
                            || (matches!(st.posture, AiPosture::CounterNaval)
                                && st.water_profile.has_navigable_water
                                && kind == FactoryKind::Naval)
                            || (st.preferred_domain == Some(MoveDomain::Air)
                                && kind == FactoryKind::Air)
                            || (st.preferred_domain == Some(MoveDomain::Naval)
                                && st.water_profile.has_navigable_water
                                && kind == FactoryKind::Naval)),
                );
                let pref: u8 = if st.water_profile.air_only_isolated {
                    match kind {
                        FactoryKind::Air => 0,
                        FactoryKind::Land => 5,
                        FactoryKind::Mech => 6,
                        FactoryKind::Naval => 7,
                        FactoryKind::Experimental => 8,
                    }
                } else if st.water_profile.is_water_heavy {
                    match kind {
                        FactoryKind::Naval
                            if st.water_profile.has_navigable_water
                                && st.naval_factory_count == 0 =>
                        {
                            0
                        }
                        FactoryKind::Air if st.air_factory_count == 0 => 1,
                        FactoryKind::Land
                            if st.land_factory_count == 0
                                && st.difficulty >= AiDifficulty::Medium =>
                        {
                            2
                        }
                        FactoryKind::Air => 3,
                        FactoryKind::Naval => 4,
                        FactoryKind::Mech => 5,
                        FactoryKind::Land => 6,
                        FactoryKind::Experimental => 7,
                    }
                } else {
                    match kind {
                        FactoryKind::Land if st.land_factory_count == 0 => 0,
                        FactoryKind::Land if st.land_factory_count < 2 => 1,
                        FactoryKind::Air
                            if st.air_factory_count == 0
                                && st.difficulty >= AiDifficulty::Medium =>
                        {
                            2
                        }
                        FactoryKind::Mech
                            if st.mech_factory_count == 0
                                && st.difficulty >= AiDifficulty::Medium =>
                        {
                            3
                        }
                        FactoryKind::Land => 4,
                        FactoryKind::Air => 5,
                        FactoryKind::Mech => 6,
                        FactoryKind::Naval => 7,
                        FactoryKind::Experimental => 8,
                    }
                };
                // Prefer directly building T2 factories when a T2 engineer is available and affordable!
                let prefer_t2 = u8::from(!(e.tech_tier >= 2 && st.t2_engineer_count > 0));
                (
                    1 - directive_bonus,
                    pref,
                    prefer_t2,
                    e.direct_build_cost,
                    e.id,
                )
            });
        if let Some(fac) = next_fac {
            let fac_zone = if st.has_expansion_outpost && st.total_factory_count >= 3 {
                BuildZone::Expansion
            } else {
                BuildZone::Core
            };
            return Some((fac, fac_zone));
        }
    }

    // 7. Fabricators (`Easy+` once extractors established OR scarce island nodes!).
    let fab_budget = if scarce_island_map && st.extractor_count <= 1 && st.fabricator_count < 2 {
        remaining_credits
    } else {
        discretionary
    };
    if st.fabricator_count < st.difficulty.max_fabricators()
        && (st.extractor_count >= 2 || st.unclaimed_node_count == 0)
        && st.total_factory_count >= 1
        && let Some(&fab) = legal
            .iter()
            .filter(|e| e.is_fabricator && e.direct_build_cost <= fab_budget && builder_can(e))
            .min_by_key(|e| (e.tech_tier, e.direct_build_cost, e.id))
    {
        return Some((fab, BuildZone::Rear));
    }

    // 8. Layered Defenses: AA Turret (three or four per zone), Laser Defense,
    //    Frontline/Expansion Turret.
    if st.defense_count < st.max_defenses() && st.total_factory_count >= 1 {
        let def_budget = if st.home_under_threat
            || st.enemy_air_count > 0
            || matches!(st.posture, AiPosture::CounterAir | AiPosture::Turtle)
        {
            remaining_credits
        } else {
            discretionary
        };

        if (st.enemy_air_count > 0 || matches!(st.posture, AiPosture::CounterAir))
            && (st.aa_turrets_near_base < aa_zone_cap || st.has_expansion_outpost)
            && let Some(&aa) = legal
                .iter()
                .filter(|e| {
                    e.is_turret
                        && e.can_target_air
                        && e.direct_build_cost <= def_budget
                        && builder_can(e)
                })
                .min_by_key(|e| (e.direct_build_cost, e.id))
        {
            return Some((aa, aa_zone));
        }

        let want_laser = st.difficulty >= AiDifficulty::Hard
            && st.defense_count >= 1
            && st.laser_defense_count
                < if st.difficulty.prioritizes_anti_nuke_and_defense() {
                    3
                } else {
                    1
                };
        if want_laser
            && let Some(&laser) = legal
                .iter()
                .filter(|e| {
                    e.is_laser_defense && e.direct_build_cost <= def_budget && builder_can(e)
                })
                .min_by_key(|e| (e.tech_tier, e.direct_build_cost, e.id))
        {
            return Some((laser, BuildZone::Frontline));
        }

        let want_repair_bay = st.repair_bay_count < st.max_repair_bays()
            && (st.home_under_threat
                || matches!(st.posture, AiPosture::Turtle)
                || (st.defense_count >= 1
                    && tech_reserve == 0
                    && (!st.difficulty.allows_experimentals() || st.experimental_unit_count > 0)));
        if want_repair_bay
            && let Some(&bay) = legal
                .iter()
                .filter(|e| e.is_repair_bay && e.direct_build_cost <= def_budget && builder_can(e))
                .min_by_key(|e| (e.tech_tier, e.direct_build_cost, e.id))
        {
            let zone = if st.repair_bay_count == 0 {
                BuildZone::Core
            } else {
                BuildZone::Frontline
            };
            return Some((bay, zone));
        }

        if (st.difficulty >= AiDifficulty::Medium || st.home_under_threat)
            && let Some(&turret) = legal
                .iter()
                .filter(|e| e.is_turret && e.direct_build_cost <= def_budget && builder_can(e))
                .min_by_key(|e| (e.tech_tier, e.direct_build_cost, e.id))
        {
            let zone = if st.has_expansion_outpost && st.defense_count >= 2 {
                BuildZone::Expansion
            } else {
                BuildZone::Frontline
            };
            return Some((turret, zone));
        }
    }

    None
}

/// Picks the best legal mobile unit for a specific completed `producer` during parallel production
/// scaling and deterministic economy, honoring Grand Strategy `posture`/`preferred_domain` and
/// optional `unit_hint`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "selects optimal builder, engineer, transport, experimental, T2, or T1 combat unit aligned with Loop 3 and Loop 1"
)]
pub(crate) fn pick_unit_for_producer<'a>(
    producer_entry: &CatalogEntry,
    legal_units: &[&'a CatalogEntry],
    st: EconomyStatus,
    remaining_credits: i32,
    tech_reserve: i32,
    is_primary_queue: bool,
) -> Option<&'a CatalogEntry> {
    let can_make: Vec<&'a CatalogEntry> = legal_units
        .iter()
        .copied()
        .filter(|u| producer_entry.can_produce_unit_ext(u, st.allow_starter_units))
        .collect();
    if can_make.is_empty() {
        return None;
    }

    let is_cc = producer_entry.is_command_center;

    // 1. High-priority T2 Engineer (`combat_engineer` / `mech_engineer`) — bypasses tech_reserve!
    if st.t2_engineer_count < st.desired_t2_engineers()
        && let Some(&t2_eng) = can_make
            .iter()
            .filter(|e| e.is_t2_engineer() && e.cost_credits <= remaining_credits)
            .min_by_key(|e| (e.cost_credits, e.id))
    {
        return Some(t2_eng);
    }

    // 2. Basic builders up to difficulty's `target_builder_count()` (prefer Command Center or Naval Shipyard).
    // Before our first factory is placed, cap builders at 2 so the Command Center can also train
    // an early Hover Scout immediately after the 2nd builder!
    let builder_target = if st.total_factory_count == 0 {
        st.difficulty.target_builder_count().min(2)
    } else {
        st.difficulty.target_builder_count()
    };
    let need_builder = st.effective_builder_count == 0
        || (st.effective_builder_count < builder_target
            && (is_cc
                || st.total_factory_count == 0
                || (st.water_profile.is_water_heavy
                    && producer_entry.move_domain == MoveDomain::Naval)));
    if need_builder
        && let Some(&builder) = can_make
            .iter()
            .filter(|e| e.is_builder && !e.is_t2_engineer() && e.cost_credits <= remaining_credits)
            .min_by_key(|e| (e.cost_credits, e.id))
    {
        return Some(builder);
    }

    // Command Centers only produce builders (above) or a single early hover scout before our
    // combat army is online.
    if is_cc {
        if st.combat_unit_count >= 1
            || st.difficulty == AiDifficulty::VeryEasy && st.total_factory_count > 0
        {
            return None;
        }
        let spendable = if st.total_factory_count == 0 {
            remaining_credits.saturating_sub(700)
        } else {
            remaining_credits
        };
        return can_make
            .iter()
            .copied()
            .filter(|e| !e.is_builder && e.dps_x100 > 0 && e.cost_credits <= spendable)
            .min_by_key(|e| (e.cost_credits, e.id));
    }

    // 3. Dedicated non-experimental transport on water/air-isolated maps (`Medium+`) when we need
    //    amphibious/airlift capacity (`P2AH-047`: exclude `flying_fortress` & `nautilus`).
    if st.transport_count < st.desired_transports()
        && let Some(&tr) = can_make
            .iter()
            .filter(|e| {
                e.is_transport
                    && !e.transport_requires_water
                    && !e.is_experimental
                    && (!st.water_profile.air_only_isolated || e.move_domain == MoveDomain::Air)
                    && e.cost_credits <= remaining_credits
            })
            .min_by_key(|e| (e.cost_credits, e.id))
    {
        return Some(tr);
    }

    // 4. Enforce difficulty's soft combat-unit cap (`VeryEasy: 8`, `Easy: 18`, `Medium: 60`, ...).
    if st.combat_unit_count >= st.difficulty.max_combat_units() {
        return None;
    }

    // 5. Experimental Factory: build our 1st Experimental superunit immediately (pipelining its
    // 5,000-tick build time in parallel with Anti-Nuke/Nuke saving); subsequent Experimentals
    // respect active Anti-Nuke / Nuke Silo milestones, then spam freely once milestones finish!
    // Allows `ModularSpider` (`max_module_slots > 0`) despite `0` base innate weapons!
    // P2AH-049: On `air_only_isolated` maps, filter to reachable Air Experimentals BEFORE
    // checking `cost_credits <= exp_budget` so we save for `flying_fortress` instead of building
    // trapped Land Experimentals.
    if producer_entry.is_experimental_factory() {
        let exp_budget = if st.experimental_unit_count == 0 {
            remaining_credits
        } else {
            remaining_credits.saturating_sub(tech_reserve)
        };
        let has_air_exp = st.water_profile.air_only_isolated
            && can_make.iter().any(|e| {
                !e.is_builder && e.is_combat_capable() && e.move_domain == MoveDomain::Air
            });
        return can_make
            .iter()
            .copied()
            .filter(|e| {
                !e.is_builder
                    && e.is_combat_capable()
                    && (!has_air_exp || e.move_domain == MoveDomain::Air)
                    && e.cost_credits <= exp_budget
            })
            .min_by_key(|e| {
                let domain_pen: u8 = if st.water_profile.air_only_isolated {
                    u8::from(e.move_domain != MoveDomain::Air)
                } else if st.water_profile.is_water_heavy {
                    u8::from(e.move_domain == MoveDomain::Land)
                } else {
                    0
                };
                let prefer_heavy: i32 = if st.experimental_unit_count >= 2 && exp_budget >= 25_000 {
                    -e.cost_credits
                } else {
                    e.cost_credits
                };
                (domain_pen, prefer_heavy, e.id)
            });
    }

    // 6. Standard / T2 Factory combat unit selection respecting `tech_reserve`.
    // Never starve early armies (< 4 units), AND while saving for expensive tech unlocks
    // (`tech_reserve >= 3_500`), maintain a monotonically tier-scaled `standing_army_floor`
    // (`VeryEasy=4 .. Impossible=36`) so `Hard`/`VeryHard` never collapse below `Medium`!
    let floor = standing_army_floor(st.difficulty);
    let max_trickle: i32 = if st.difficulty >= AiDifficulty::Hard {
        1_200
    } else {
        900
    };
    let trickle_cap: i32 = if is_primary_queue
        && st.total_factory_count > 0
        && tech_reserve >= 3_500
        && st.combat_unit_count < floor
        && remaining_credits >= 1_200
    {
        st.income_per_sec
            .saturating_mul(6)
            .clamp(450, max_trickle)
            .min(remaining_credits)
    } else {
        0
    };
    let spendable = if is_primary_queue && st.total_factory_count > 0 && st.combat_unit_count < 4 {
        remaining_credits
    } else {
        remaining_credits
            .saturating_sub(tech_reserve)
            .max(trickle_cap)
    };
    if spendable <= 0 {
        return None;
    }

    // VeryEasy sticks strictly to cheap T1 units.
    if st.difficulty == AiDifficulty::VeryEasy {
        return can_make
            .iter()
            .copied()
            .filter(|e| {
                !e.is_builder
                    && !e.is_pure_transport()
                    && e.dps_x100 > 0
                    && e.cost_credits <= spendable
            })
            .min_by_key(|e| (e.tech_tier, e.cost_credits, e.id));
    }

    // On Air-only lava/cliff divide maps, suppress trapped non-Air combat unit spam once an Air
    // factory exists (unless defending an active home threat!).
    if st.water_profile.air_only_isolated
        && st.air_factory_count > 0
        && !st.home_under_threat
        && !can_make
            .iter()
            .any(|e| !e.is_builder && e.move_domain == MoveDomain::Air)
    {
        return None;
    }

    // AIJ003/AIJ004: On T2+ factories when economy is healthy and we aren't defending an active
    // base threat, avoid burning small credit trickles on cheap T1 spam while saving briefly for
    // a T2 combat unit from that factory!
    if producer_entry.tech_tier >= 2
        && !st.home_under_threat
        && st.combat_unit_count >= 6
        && st.income_per_sec >= 20
        && let Some(min_t2_cost) = can_make
            .iter()
            .filter(|e| {
                e.tech_tier >= 2 && !e.is_builder && !e.is_pure_transport() && e.is_combat_capable()
            })
            .map(|e| e.cost_credits)
            .min()
        && spendable < min_t2_cost
        && remaining_credits.saturating_sub(tech_reserve) < min_t2_cost
    {
        return None;
    }

    // P2AH-024: Fold enemy-air counter scoring into the unified pass (AFTER `air_only_isolated`
    // and T2 saving gates) scaled by existing friendly AA ratio so a single scouted aircraft never
    // locks 100% of all factories into AA-only spam.
    let need_more_aa = matches!(st.posture, AiPosture::CounterAir)
        || (st.enemy_air_count > 0
            && st.friendly_aa_count
                < st.enemy_air_count
                    .saturating_mul(2)
                    .max(st.combat_unit_count / 3)
                    .max(1));

    // Pick best affordable combat unit for this factory's tech tier, map domain, Loop 3 directive,
    // and optional priority `unit_hint`!
    can_make
        .iter()
        .copied()
        .filter(|e| {
            !e.is_builder
                && !e.is_pure_transport()
                && e.is_combat_capable()
                && e.cost_credits <= spendable
        })
        .max_by(|a, b| {
            let score = |e: &CatalogEntry| -> i64 {
                let mut s = unit_combat_rank(e, spendable, st.difficulty);
                // Capped AA counter weight bonus when enemy air threatens and friendly AA is light.
                if need_more_aa && e.can_target_air && e.dps_x100 > 0 {
                    let bonus = if matches!(st.posture, AiPosture::CounterAir) {
                        6_500
                    } else if e.can_target_ground || e.can_target_naval {
                        4_200
                    } else {
                        3_200
                    };
                    s = s.saturating_add(bonus);
                }
                // RC3395: Penalize air-only interceptors when no enemy aircraft are observed and
                // we are not in `CounterAir` posture so Air Factories build ground-attack gunships.
                if e.can_target_air
                    && !e.can_target_ground
                    && !e.can_target_naval
                    && st.enemy_air_count == 0
                    && !matches!(st.posture, AiPosture::CounterAir)
                {
                    s = s.saturating_sub(8_000);
                }
                // On T2 factories, strongly prefer T2 combat units over T1 spam!
                if producer_entry.tech_tier >= 2 && e.tech_tier >= 2 {
                    s = s.saturating_add(3_000);
                }
                // Loop 3 `preferred_domain` alignment
                if st.preferred_domain == Some(e.move_domain) {
                    s = s.saturating_add(1_800);
                }
                // Loop 3 `posture` biases
                match st.posture {
                    AiPosture::CounterNaval
                        if e.can_target_naval || e.move_domain == MoveDomain::Naval =>
                    {
                        s = s.saturating_add(2_400);
                    }
                    AiPosture::TechRush if e.tech_tier >= 2 => {
                        s = s.saturating_add(1_500);
                    }
                    AiPosture::Harass if e.cost_credits <= 900 => {
                        s = s.saturating_add(700);
                    }
                    AiPosture::AllIn | AiPosture::TimingPush if e.dps_x100 >= 2_500 => {
                        s = s.saturating_add(800);
                    }
                    _ => {}
                }
                if st.water_profile.air_only_isolated {
                    if e.move_domain == MoveDomain::Air {
                        s = s.saturating_add(5_000);
                    } else {
                        s = s.saturating_sub(3_000);
                    }
                } else if st.water_profile.is_water_heavy {
                    // On water/island maps, strongly prefer Hover / Amphibious / Air / Naval over land-locked tanks!
                    match e.move_domain {
                        MoveDomain::Air | MoveDomain::Naval => s = s.saturating_add(2_500),
                        MoveDomain::Hover | MoveDomain::Amphibious => s = s.saturating_add(2_000),
                        MoveDomain::Land => {
                            if st.transport_count == 0 {
                                s = s.saturating_sub(2_000);
                            }
                        }
                    }
                }
                s
            };
            score(a)
                .cmp(&score(b))
                .then_with(|| b.cost_credits.cmp(&a.cost_credits))
        })
}

/// Finds a passable `MoveDomain::Land` drop tile near `target_tile` (for `UnloadTransport`),
/// optionally excluding `exclude_island` (e.g., `home_island`) so across-water drops never unload
/// back onto friendly home shores.
#[must_use]
pub(crate) fn find_nearest_land_drop_tile(
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    target_tile: TilePos,
    exclude_island: Option<&LandIslandMask>,
    max_radius: i32,
    accessible: impl Fn(TilePos) -> bool,
) -> Option<TilePos> {
    let is_land = |t: TilePos| -> bool {
        if t.x < 1
            || t.y < 1
            || t.x >= i32::from(snapshot.map_width).saturating_sub(1)
            || t.y >= i32::from(snapshot.map_height).saturating_sub(1)
        {
            return false;
        }
        if !accessible(t) || exclude_island.is_some_and(|mask| mask.contains(t)) {
            return false;
        }
        if let Some(m) = map {
            return terrain_passable_at(m, t, MoveDomain::Land, false);
        }
        if snapshot.elevation.is_empty() {
            return true;
        }
        let (Ok(ux), Ok(uy)) = (usize::try_from(t.x), usize::try_from(t.y)) else {
            return false;
        };
        let idx = uy
            .saturating_mul(usize::from(snapshot.map_width))
            .saturating_add(ux);
        snapshot
            .elevation
            .get(idx)
            .is_some_and(|&e| e == 2 || e == 3)
    };

    if is_land(target_tile) {
        return Some(target_tile);
    }
    // Symmetric local frame oriented from the true geometric map center toward `target_tile`
    // (180-degree invariant on mirrored water/island maps for both even and odd dimensions).
    let map_w = i32::from(snapshot.map_width);
    let map_h = i32::from(snapshot.map_height);
    let dx = target_tile.x.saturating_mul(2) - (map_w - 1);
    let dy = target_tile.y.saturating_mul(2) - (map_h - 1);
    let dir_x = if dx.abs() <= 1 && dy.abs() > 1 {
        0
    } else {
        dx.signum()
    };
    let dir_y = if dy.abs() <= 1 && dx.abs() > 1 {
        0
    } else {
        dy.signum()
    };
    let (fx, fy) = if dir_x == 0 && dir_y == 0 {
        (1_i64, 0_i64)
    } else {
        (i64::from(dir_x), i64::from(dir_y))
    };
    let local_tie = |dx: i32, dy: i32| -> (i64, i64) {
        let rx = i64::from(dx);
        let ry = i64::from(dy);
        let forward = rx.saturating_mul(fx).saturating_add(ry.saturating_mul(fy));
        let lateral = fx.saturating_mul(ry).saturating_sub(fy.saturating_mul(rx));
        (forward, lateral)
    };
    for r in 1..=max_radius {
        let mut best: Option<(i32, (i64, i64), TilePos)> = None;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx.abs() != r && dy.abs() != r {
                    continue;
                }
                let cand = TilePos::new(target_tile.x + dx, target_tile.y + dy);
                if is_land(cand) {
                    let d2 = dx * dx + dy * dy;
                    let tie = local_tie(dx, dy);
                    if best.is_none_or(|(bd2, btie, _)| d2 < bd2 || (d2 == bd2 && tie < btie)) {
                        best = Some((d2, tie, cand));
                    }
                }
            }
        }
        if let Some((_, _, tile)) = best {
            return Some(tile);
        }
    }
    None
}

/// Manages real `LoadTransport` and `UnloadTransport` drops on `Medium+` (100% fog-fair).
///
/// Returns `(emitted_commands, reserved_unit_ids)` where `reserved_unit_ids` contains transports
/// and boarding passengers that must be excluded from combat `AttackMove` / `MoveSquad` orders
/// so active boarding/drop missions are never overwritten!
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "coordinates transport boarding/unloading state machine strictly from fog-fair targets"
)]
pub(crate) fn run_transport_controller(
    player: PlayerId,
    difficulty: AiDifficulty,
    now: Tick,
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    world: Option<&rw_sim::SimWorld>,
    perception: &TeamPerception<'_>,
    owned_friendly: &[&UnitSnapshot],
    base_world: Vec2Fx,
    enemies: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    home_island: Option<&LandIslandMask>,
    water_profile: MapWaterProfile,
    fair_drop_target_world: Option<Vec2Fx>,
    in_attack_grace: bool,
    home_under_threat: bool,
    defenders: &[UnitId],
    route_cache: &mut RouteCache,
    voyages: &mut Voyages,
    loading_transports: &mut BTreeMap<UnitId, (Vec<UnitId>, Tick)>,
    unloading_transports: &mut BTreeMap<UnitId, (Vec2Fx, Tick)>,
    next_order_id: &mut u64,
) -> (Vec<SimCommand>, Vec<UnitId>) {
    let mut cmds = Vec::new();
    let mut reserved = Vec::new();

    if matches!(difficulty, AiDifficulty::VeryEasy | AiDifficulty::Easy) {
        loading_transports.clear();
        unloading_transports.clear();
        return (cmds, reserved);
    }

    let friendly = owned_friendly;

    // Collect completed friendly transports (AIX009: exclude deployed/deploying carriers).
    let transports: Vec<(&UnitSnapshot, &CatalogEntry)> = friendly
        .iter()
        .copied()
        .filter(|u| {
            u.build_progress_pct >= 100
                && !u.is_structure
                && !u.is_deployed
                && world.is_none_or(|w| {
                    w.unit(u.id)
                        .is_some_and(|live| live.deploy_transition_ticks == 0)
                })
        })
        .filter_map(|u| {
            let e = catalog.get(u.unit_type)?;
            if e.is_transport && e.transport_capacity > 0 {
                Some((u, e))
            } else {
                None
            }
        })
        .collect();

    if transports.is_empty() {
        loading_transports.clear();
        unloading_transports.clear();
        return (cmds, reserved);
    }

    // Prune dead transports / finished passengers / timed-out boarding sessions (6s = 360 ticks).
    loading_transports.retain(|&tr_id, (passengers, started)| {
        let Some(&(tr, _)) = transports.iter().find(|(u, _)| u.id == tr_id) else {
            return false;
        };
        passengers.retain(|&pid| friendly.iter().any(|u| u.id == pid));
        if passengers.is_empty() {
            return false;
        }
        let elapsed = now.0.saturating_sub(started.0);
        // Once at least one passenger embarked and either boarding waited >= 180 ticks or no more
        // boarding candidates remain close, transition to unload!
        if tr.passenger_count > 0 && elapsed >= 150 {
            return false;
        }
        elapsed < 360
    });
    unloading_transports.retain(|&tr_id, _| {
        transports
            .iter()
            .any(|(u, _)| u.id == tr_id && u.passenger_count > 0)
    });

    // Determine strictly fog-fair drop destination (nearest to our base, ZERO Team 0 bias!):
    // Priority 1: Nearest visible enemy across water (not on home_island) -> nearest visible enemy
    // Priority 2: Nearest fairly remembered enemy structure/unit (`IntelMemory` on Hard+)
    // Priority 3: `fair_drop_target_world` (directive attack sector / unexplored sector)
    let friendly_ref = base_world;
    let raw_target: Option<Vec2Fx> = enemies
        .iter()
        .copied()
        .filter(|e| {
            home_island
                .is_none_or(|mask| !mask.contains(TilePos::from_world(e.pos, snapshot.tile_size)))
        })
        .min_by_key(|e| (e.pos.distance(friendly_ref).to_raw(), !e.is_structure, e.id))
        .or_else(|| {
            enemies
                .iter()
                .copied()
                .min_by_key(|e| (e.pos.distance(friendly_ref).to_raw(), !e.is_structure, e.id))
        })
        .map(|e| e.pos)
        .or_else(|| {
            if difficulty.uses_intel_memory() {
                perception
                    .remembered_enemies
                    .iter()
                    .filter(|c| c.is_structure)
                    .min_by_key(|c| (c.pos.distance(friendly_ref).to_raw(), c.unit_id))
                    .or_else(|| {
                        perception
                            .remembered_enemies
                            .iter()
                            .min_by_key(|c| (c.pos.distance(friendly_ref).to_raw(), c.unit_id))
                    })
                    .map(|c| c.pos)
            } else {
                None
            }
        })
        .or(fair_drop_target_world);

    let drop_is_across_water = raw_target.is_some_and(|pos| {
        if let Some(mask) = home_island {
            !mask.contains(TilePos::from_world(pos, snapshot.tile_size))
        } else {
            water_profile.is_water_heavy || water_profile.air_only_isolated
        }
    });

    let exclude_for_drop = if drop_is_across_water {
        home_island
    } else {
        None
    };

    let mut landing_regions = None;
    // RC3169: Pre-reserve all passengers already committed to active loading sessions so an
    // earlier carrier in `transports` cannot steal another carrier's boarding Tank.
    for (passengers, _) in loading_transports.values() {
        for &pid in passengers {
            if !reserved.contains(&pid) {
                reserved.push(pid);
            }
        }
    }
    for (tr, tr_entry) in &transports {
        let origin = TilePos::from_world(tr.pos, snapshot.tile_size);
        let air = tr.move_domain == MoveDomain::Air;
        let route = (!air).then(|| route_cache.get(snapshot, map, perception, tr.move_domain));
        // RC3177: Already embarked cross-water ground assaults cannot fall back to a home drop,
        // but on a single connected dry landmass (`!land_isolated && !drop_is_across_water`)
        // excluding `home_island` would exclude the entire map!
        let exclude_for_drop = if !air
            && tr.passenger_count > 0
            && (water_profile.land_isolated || drop_is_across_water)
        {
            home_island
        } else {
            exclude_for_drop
        };
        let avoided = voyages.avoid(tr);
        let can_land = |t: TilePos| {
            avoided.is_none_or(|a| (a.x - t.x).abs() > 4 || (a.y - t.y).abs() > 4)
                && !perception.is_tile_known_blocked(t, snapshot.tile_size)
                && route.as_ref().is_none_or(|r| r.connected(origin, t))
        };
        let prior = unloading_transports
            .get(&tr.id)
            .copied()
            .filter(|&(dest, _)| {
                let t = TilePos::from_world(dest, snapshot.tile_size);
                can_land(t) && exclude_for_drop.is_none_or(|m| !m.contains(t))
            });
        let drop_world = prior.map(|(dest, _)| dest).or_else(|| {
            raw_target
                .into_iter()
                .chain(enemies.iter().map(|e| e.pos))
                .find_map(|pos| {
                    let tile = TilePos::from_world(pos, snapshot.tile_size);
                    // Select the objective's shore first. Another reachable shore
                    // across an impassable divide would strand the passengers.
                    let shore = find_nearest_land_drop_tile(
                        snapshot,
                        map,
                        tile,
                        exclude_for_drop,
                        24,
                        |t| !perception.is_tile_known_blocked(t, snapshot.tile_size),
                    )?;
                    let land = if can_land(shore) {
                        shore
                    } else {
                        let regions = landing_regions.get_or_insert_with(|| {
                            route_cache.get(snapshot, map, perception, MoveDomain::Land)
                        });
                        find_nearest_land_drop_tile(
                            snapshot,
                            map,
                            tile,
                            exclude_for_drop,
                            24,
                            |t| can_land(t) && regions.connected(shore, t),
                        )?
                    };
                    Some(land.to_world_center(snapshot.tile_size))
                })
        });
        if drop_world.is_none() {
            loading_transports.remove(&tr.id);
            unloading_transports.remove(&tr.id);
            if tr.passenger_count > 0 {
                reserved.push(tr.id);
            }
            continue;
        }
        if tr_entry.is_pure_transport() {
            reserved.push(tr.id);
        }

        // Case A: Transport has embarked passengers -> deliver and unload at passable landing zone!
        if tr.passenger_count > 0 {
            // If we're still actively loading remaining passengers and haven't hit capacity yet,
            // give them a short window to finish boarding before taking off.
            if let Some((waiting, _)) = loading_transports.get(&tr.id)
                && !waiting.is_empty()
                && tr.passenger_count < tr_entry.transport_capacity
            {
                reserved.push(tr.id);
                reserved.extend(waiting.iter().copied());
                continue;
            }

            reserved.push(tr.id);
            loading_transports.remove(&tr.id);

            // Check if already flying/moving to an active unload destination, or already hovering
            // directly over it performing vertical landing descent + 30-tick staggered unload.
            let Some(dest) = drop_world else { continue };
            let arrived = tr.pos.distance(dest)
                < Fixed::from_int(4).saturating_mul(snapshot.tile_size)
                && (air
                    || landing_regions
                        .get_or_insert_with(|| {
                            route_cache.get(snapshot, map, perception, MoveDomain::Land)
                        })
                        .connected(origin, TilePos::from_world(dest, snapshot.tile_size)))
                && find_nearest_land_drop_tile(
                    snapshot,
                    map,
                    origin,
                    exclude_for_drop,
                    0,
                    can_land,
                )
                .is_some();
            if prior.is_some_and(|(_, issued)| {
                tr.has_active_order && (tr.is_moving || now.0.saturating_sub(issued.0) < 240)
            }) && !arrived
            {
                continue;
            }
            // A remote unload can turn into a local drop if ground pathing stalls.
            // Keep the cargo aboard until the carrier actually reaches the landing zone.
            if !air && !arrived {
                unloading_transports.insert(tr.id, (dest, now));
                voyages.order(tr, dest, snapshot, now);
                let order_id = OrderId(*next_order_id);
                *next_order_id = next_order_id.saturating_add(1);
                cmds.push(SimCommand::Player {
                    player,
                    command: PlayerCommand::Move {
                        order_id,
                        units: vec![tr.id],
                        destination: dest,
                        policy: RoutePolicy::Direct,
                        queued: false,
                    },
                });
            } else {
                // P2AH-047: Guard hover unload re-issue with tile tolerance & `live.unloading_active`
                // so sub-pixel separation nudges never spam `UnloadTransport` every tick.
                let already_unloading = world
                    .and_then(|w| w.unit(tr.id))
                    .is_some_and(|live| live.unloading_active);
                let half_tile = Fixed::from_ratio(1, 2).saturating_mul(snapshot.tile_size);
                let drifted_from_prior = prior
                    .is_none_or(|(prev_dest, _)| !air && tr.pos.distance(prev_dest) > half_tile);
                if !already_unloading
                    && (!tr.has_active_order || prior.is_none() || drifted_from_prior)
                {
                    let landing = if air { dest } else { tr.pos };
                    unloading_transports.insert(tr.id, (landing, now));
                    cmds.push(SimCommand::Player {
                        player,
                        command: PlayerCommand::UnloadTransport {
                            transport: tr.id,
                            destination: landing,
                        },
                    });
                }
            }
            continue;
        }

        if let Some((waiting, _)) = loading_transports.get(&tr.id) {
            reserved.push(tr.id);
            reserved.extend(waiting.iter().copied());
            // If the transport itself is idle and far from its first waiting passenger, move to meet them!
            if !tr.is_moving
                && let Some(&first_pid) = waiting.first()
                && let Some(p) = friendly.iter().find(|u| u.id == first_pid)
                && tr.pos.distance(p.pos) > Fixed::from_int(4).saturating_mul(snapshot.tile_size)
            {
                let oid = OrderId(*next_order_id);
                *next_order_id = next_order_id.saturating_add(1);
                cmds.push(SimCommand::Player {
                    player,
                    command: PlayerCommand::Move {
                        order_id: oid,
                        units: vec![tr.id],
                        destination: p.pos,
                        policy: RoutePolicy::Direct,
                        queued: false,
                    },
                });
            }
            continue;
        }

        // Case C: Idle empty transport -> pick up eligible home-island units for an across-water drop!
        // AIX015: Never initiate voluntary pickup with water-only amphibious carriers.
        if tr_entry.transport_requires_water {
            continue;
        }
        let Some(drop_dest) = drop_world else {
            continue;
        };
        if !drop_is_across_water || (in_attack_grace && !home_under_threat) {
            continue;
        }
        // Filter pickup candidates strictly to `home_island` when `drop_is_across_water` so empty
        // transports NEVER re-board freshly landed assault tanks on an enemy island!
        // P2AH-047: Also permit ferrying spare builders (when >= 2 builders exist on home island)
        // so the AI can establish off-island expansion bases.
        let home_builder_count = friendly
            .iter()
            .filter(|u| {
                !u.is_structure
                    && u.build_progress_pct >= 100
                    && catalog.get(u.unit_type).is_some_and(|e| e.is_builder)
                    && home_island.is_none_or(|mask| {
                        mask.contains(TilePos::from_world(u.pos, snapshot.tile_size))
                    })
            })
            .count();
        let allow_ferry_builder = home_builder_count >= 2;
        let mut home_candidates: Vec<(&UnitSnapshot, &CatalogEntry)> = friendly
            .iter()
            .copied()
            .filter(|u| {
                u.id != tr.id
                    && !u.is_structure
                    && !u.is_deployed
                    && u.build_progress_pct >= 100
                    && !reserved.contains(&u.id)
                    && !defenders.contains(&u.id)
                    && world.is_none_or(|w| w.can_transport_unit(tr.id, u.id, false))
                    && route.as_ref().is_none_or(|r| {
                        r.connected(origin, TilePos::from_world(u.pos, snapshot.tile_size))
                    })
                    && tr_entry.transport_allowed_domains.contains(&u.move_domain)
                    && catalog.get(u.unit_type).is_some_and(|e| {
                        !e.is_transport
                            && (e.is_combat_capable() || (allow_ferry_builder && e.is_builder))
                            && e.transport_slot_cost <= tr_entry.transport_capacity
                    })
                    && (u.move_domain == MoveDomain::Land || tr_entry.is_pure_transport())
                    && if let Some(mask) = home_island {
                        mask.contains(TilePos::from_world(u.pos, snapshot.tile_size))
                    } else {
                        u.pos.distance(base_world) < u.pos.distance(drop_dest)
                    }
            })
            .filter_map(|u| Some((u, catalog.get(u.unit_type)?)))
            .collect();

        // Prefer Land units closest to the transport (within 32 tiles).
        let pickup_radius = Fixed::from_int(32).saturating_mul(snapshot.tile_size);
        let mut candidates: Vec<(&UnitSnapshot, &CatalogEntry)> = home_candidates
            .iter()
            .copied()
            .filter(|(u, _)| u.pos.distance(tr.pos) <= pickup_radius)
            .collect();
        if candidates.is_empty() {
            // If waiting home-island passengers exist farther away (e.g., transport just finished
            // unloading on an enemy island), shuttle the empty transport back toward home first!
            if !tr.is_moving && !home_candidates.is_empty() {
                home_candidates.sort_by_key(|(u, _)| {
                    (
                        u8::from(u.move_domain != MoveDomain::Land),
                        u.pos.distance(base_world).to_raw(),
                        u.id.index,
                    )
                });
                if let Some((target_home_unit, _)) = home_candidates.first() {
                    let oid = OrderId(*next_order_id);
                    *next_order_id = next_order_id.saturating_add(1);
                    cmds.push(SimCommand::Player {
                        player,
                        command: PlayerCommand::Move {
                            order_id: oid,
                            units: vec![tr.id],
                            destination: target_home_unit.pos,
                            policy: RoutePolicy::Direct,
                            queued: false,
                        },
                    });
                }
            }
            continue;
        }
        candidates.sort_by_key(|(u, _)| {
            let non_land: u8 = u8::from(u.move_domain != MoveDomain::Land);
            (non_land, u.pos.distance(tr.pos).to_raw(), u.id.index)
        });

        let mut passengers = Vec::new();
        let mut used_slots = 0_u16;
        for (u, u_entry) in candidates {
            if used_slots.saturating_add(u_entry.transport_slot_cost) <= tr_entry.transport_capacity
            {
                used_slots = used_slots.saturating_add(u_entry.transport_slot_cost);
                passengers.push(u.id);
            }
            if used_slots >= tr_entry.transport_capacity {
                break;
            }
        }

        if !passengers.is_empty() {
            let pickup_pos = passengers
                .first()
                .and_then(|&pid| friendly.iter().find(|u| u.id == pid))
                .map(|p| p.pos);
            reserved.push(tr.id);
            reserved.extend(passengers.iter().copied());
            loading_transports.insert(tr.id, (passengers.clone(), now));
            cmds.push(SimCommand::Player {
                player,
                command: PlayerCommand::LoadTransport {
                    transport: tr.id,
                    passengers,
                },
            });
            if let Some(p_pos) = pickup_pos
                && tr.pos.distance(p_pos) > Fixed::from_int(4).saturating_mul(snapshot.tile_size)
            {
                let oid = OrderId(*next_order_id);
                *next_order_id = next_order_id.saturating_add(1);
                cmds.push(SimCommand::Player {
                    player,
                    command: PlayerCommand::Move {
                        order_id: oid,
                        units: vec![tr.id],
                        destination: p_pos,
                        policy: RoutePolicy::Direct,
                        queued: false,
                    },
                });
            }
        }
    }

    (cmds, reserved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rw_sim::default_cyberpunk_registry;
    use rw_types::TeamId;

    #[test]
    fn commander_and_movement_agree_on_low_and_high_cliff_corridors() {
        let mut map = MapData::flat_industrial(24, 24);
        let from = TilePos::new(3, 10);
        let to = TilePos::new(18, 10);
        for level in [2, 3, 4, 5] {
            for y in 0..24 {
                let tile = TilePos::new(12, y);
                assert!(map.set_tile(tile, TerrainKind::MegastructureCliff));
                assert!(map.set_elevation(tile, level));
            }
            let physics = rw_sim::PathingEngine::new(&map);
            for domain in [MoveDomain::Land, MoveDomain::Hover, MoveDomain::Amphibious] {
                let wall = TilePos::new(12, 10);
                let mask = compute_home_island(&map, from, domain);
                assert_eq!(
                    mask.contains(to),
                    physics.is_tile_passable_ext(wall, domain, false)
                );
                assert_eq!(
                    terrain_passable_at(&map, wall, domain, true),
                    physics.is_tile_passable_ext(wall, domain, true)
                );
            }
        }
    }

    fn sample_status(difficulty: AiDifficulty) -> EconomyStatus {
        EconomyStatus {
            fractional_credit: false,
            difficulty,
            stock_tactics: false,
            posture: AiPosture::Boom,
            preferred_domain: Some(MoveDomain::Land),
            max_tech_level: 4,
            nukes_enabled: true,
            allow_starter_units: false,
            credits: 5_000,
            income_per_sec: 120,
            extractor_count: 3,
            t2_extractor_or_higher_count: 2,
            t3_extractor_or_higher_count: 0,
            fabricator_count: 0,
            total_factory_count: 2,
            land_factory_count: 2,
            air_factory_count: 0,
            naval_factory_count: 0,
            mech_factory_count: 0,
            exp_factory_count: 0,
            t2_factory_count: 1,
            air_t2_factory_count: 0,
            defense_count: 0,
            aa_turrets_near_base: 0,
            laser_defense_count: 0,
            repair_bay_count: 0,
            nuke_silo_count: 0,
            anti_nuke_count: 0,
            effective_builder_count: 2,
            t2_engineer_count: 1,
            transport_count: 0,
            combat_unit_count: 10,
            friendly_aa_count: 0,
            land_combat_count: 10,
            experimental_unit_count: 0,
            unclaimed_node_count: 3,
            enemy_air_count: 0,
            enemy_nuke_count: 0,
            home_under_threat: false,
            has_expansion_outpost: false,
            water_profile: MapWaterProfile {
                has_navigable_water: false,
                is_water_heavy: false,
                land_isolated: false,
                air_only_isolated: false,
                water_pct: 0,
            },
        }
    }

    #[test]
    fn experimental_weights_respect_strict_fractional_thresholds() {
        for tier in AiDifficulty::ALL {
            let mut st = sample_status(tier);
            for (count, threshold, priority) in [(0, 15_000, 4), (1, 55_000, 3), (2, 55_000, 0)] {
                st.exp_factory_count = count;
                for (whole, fraction, above) in [
                    (threshold - 1, true, false),
                    (threshold, false, false),
                    (threshold, true, true),
                    (threshold + 1, false, true),
                ] {
                    st.credits = whole;
                    st.fractional_credit = fraction;
                    let expected = if above
                        && matches!(tier, AiDifficulty::VeryHard | AiDifficulty::Impossible)
                    {
                        priority
                    } else {
                        0
                    };
                    assert_eq!(st.experimental_factory_priority(), expected);
                }
            }
        }
    }

    #[test]
    fn economy_status_tables_and_rw_experimental_gating_are_exact() {
        for diff in AiDifficulty::ALL {
            let mut st = sample_status(diff);
            assert_eq!(st.allows_nukes(), diff.uses_nukes());
            assert_eq!(
                st.allows_anti_nuke(),
                !matches!(diff, AiDifficulty::VeryEasy | AiDifficulty::Easy)
            );
            st.nukes_enabled = false;
            assert!(!st.allows_nukes());
            assert!(!st.allows_anti_nuke());
            st.nukes_enabled = true;

            assert!(st.max_defenses() >= 1);
            if diff >= AiDifficulty::Medium {
                assert!(st.desired_t2_engineers() >= 1);
            } else {
                assert_eq!(st.desired_t2_engineers(), 0);
            }

            assert_eq!(st.desired_transports(), 0);
            st.water_profile.is_water_heavy = true;
            if diff >= AiDifficulty::Medium {
                assert_eq!(st.desired_transports(), 2);
            } else {
                assert_eq!(st.desired_transports(), 0);
            }
            st.water_profile.air_only_isolated = true;
            assert_eq!(st.desired_transports(), 0);
        }

        // Experimental production requires the right difficulty and credit balance.
        let mut med = sample_status(AiDifficulty::Medium);
        med.credits = 80_000;
        med.posture = AiPosture::TechRush;
        assert!(!med.allows_experimental_factory_now());
        assert!(!med.allows_experimental_factory_milestone());
        assert!(!med.allows_experimental_units());

        let mut hard = sample_status(AiDifficulty::Hard);
        hard.credits = 20_000;
        hard.posture = AiPosture::TimingPush;
        assert!(!hard.allows_experimental_factory_now());
        assert!(!hard.allows_experimental_factory_milestone());
        hard.posture = AiPosture::TechRush;
        assert!(hard.allows_experimental_factory_now());
        assert!(hard.allows_experimental_factory_milestone());
        hard.credits = 15_000;
        assert!(!hard.allows_experimental_factory_now());

        for diff in [AiDifficulty::VeryHard, AiDifficulty::Impossible] {
            let mut st = sample_status(diff);
            st.credits = 15_000;
            assert!(!st.allows_experimental_factory_now());
            st.credits = 15_001;
            assert!(st.allows_experimental_factory_now());
            assert!(st.allows_experimental_factory_milestone());
            st.exp_factory_count = 1;
            assert!(!st.allows_experimental_factory_now());
            assert!(st.allows_experimental_units());
            st.credits = 55_001;
            assert!(st.allows_experimental_factory_now());
            assert_eq!(
                st.effective_standard_factory_cap(),
                if diff == AiDifficulty::Impossible {
                    10
                } else {
                    8
                }
            );
        }
    }

    #[test]
    fn factory_kind_build_zone_and_tech_milestone_variants_all_covered() {
        let mut reg = default_cyberpunk_registry();
        // The minimal registry has unrestricted factories. Give one an explicit air roster
        // and a misleading name to verify specialization follows production capabilities.
        let hangar = reg
            .units
            .iter_mut()
            .find(|u| u.id == rw_sim::unit_ids::AIR_FACTORY)
            .unwrap();
        hangar.code_name = "test:naval_hangar".into();
        hangar.traits.role = Some("factory".into());
        hangar.traits.is_structure = Some(true);
        hangar.traits.can_produce = vec![rw_sim::unit_ids::GUNSHIP];
        let catalog = RegistryCatalog::from_registry(&reg);
        let all_structs = catalog.buildable_structures();
        let mut saw_land = false;
        let mut saw_air = false;
        for entry in &all_structs {
            if entry.is_factory {
                match classify_factory(entry, &catalog) {
                    FactoryKind::Land => saw_land = true,
                    FactoryKind::Air => saw_air = true,
                    FactoryKind::Naval | FactoryKind::Mech | FactoryKind::Experimental => {}
                }
            }
        }
        assert!(
            saw_land && saw_air,
            "expected Land & Air factories in registry"
        );

        let zones = [
            BuildZone::Frontline,
            BuildZone::Core,
            BuildZone::Rear,
            BuildZone::Expansion,
        ];
        assert_eq!(zones.len(), 4);
        assert_ne!(BuildZone::Frontline, BuildZone::Rear);

        let milestones = [
            TechMilestone::None,
            TechMilestone::CoreExpansion,
            TechMilestone::ExtractorUpgrade,
            TechMilestone::FirstT2Factory,
            TechMilestone::FirstT2Engineer,
            TechMilestone::ExperimentalFactory,
            TechMilestone::AntiNukeLauncher,
            TechMilestone::FirstExperimentalUnit,
            TechMilestone::NukeSilo,
            TechMilestone::OrdnanceAmmo,
        ];
        assert_eq!(milestones.len(), 10);

        let mut st = sample_status(AiDifficulty::Hard);
        let (res_ord, m_ord) =
            compute_tech_saving_reserve(st, &catalog, &[], &[], &all_structs, &[], Some(11_000));
        assert_eq!((res_ord, m_ord), (11_000, TechMilestone::OrdnanceAmmo));

        st.posture = AiPosture::AllIn;
        assert_eq!(
            compute_tech_saving_reserve(st, &catalog, &[], &[], &all_structs, &[], Some(11_000)),
            (0, TechMilestone::None)
        );

        st.posture = AiPosture::Boom;
        st.total_factory_count = 0;
        let (_, m_core) =
            compute_tech_saving_reserve(st, &catalog, &[], &[], &all_structs, &[], None);
        assert_eq!(m_core, TechMilestone::CoreExpansion);
    }

    #[test]
    fn pick_propagates_strategy_posture_and_preferred_domain() {
        let reg = default_cyberpunk_registry();
        let catalog = RegistryCatalog::from_registry(&reg);
        let all_structs = catalog.buildable_structures();
        let all_units = catalog.producible_units();

        let mut st = sample_status(AiDifficulty::Hard);
        st.posture = AiPosture::CounterAir;
        st.preferred_domain = Some(MoveDomain::Air);
        st.credits = 10_000;
        st.total_factory_count = 2;
        let aa_entry = all_structs
            .iter()
            .copied()
            .find(|e| e.is_turret && e.can_target_air)
            .expect("CounterAir registry must expose AA turrets");
        let builder_entry = all_units
            .iter()
            .copied()
            .find(|e| e.can_build_structure(aa_entry))
            .expect("a builder capable of constructing AA turrets");
        let builder_snap = UnitSnapshot {
            creation_seq: 1,
            laser_active_ticks: 0,
            id: UnitId::new(10, 0),
            unit_type: builder_entry.id,
            team: TeamId(0),
            owner: PlayerId(0),
            pos: rw_types::Vec2Fx::from_ints(10, 10),
            prev_pos: rw_types::Vec2Fx::from_ints(10, 10),
            vel: rw_types::Vec2Fx::ZERO,
            heading: rw_types::AngleFx::ZERO,
            altitude: Fixed::ZERO,
            hp: 500,
            max_hp: 500,
            shield: 0,
            max_shield: 0,
            build_progress_pct: 100,
            is_structure: false,
            is_stealth: false,
            is_submerged: false,
            is_deployed: false,
            afterburner_active: false,
            is_moving: false,
            move_domain: MoveDomain::Land,
            stance: rw_types::Stance::Aggressive,
            active_order_id: None,
            has_active_order: false,
            turrets: Vec::new(),
            turret_recoil_pct: [0; 6],
            walk_phase_deg: 0,
            rotor_angle_deg: 0,
            shield_hit_flash_pct: 0,
            shield_hit_angle: rw_types::AngleFx::ZERO,
            work_beam_target: None,
            work_beam_kind: 0,
            nuke_charge_pct: 0,
            extractor_pulse_deg: 0,
            stored_nukes: 0,
            stored_anti_nukes: 0,
            passenger_count: 0,
            bank_angle_q8: 0,
            altitude_q8: 0,
            queued_waypoints: Vec::new(),
            kills: 0,
            armour: 0,
            energy: Fixed::ZERO,
            energy_max: Fixed::ZERO,
            modular_slots: [rw_sim::ModularSlotState::empty(); 6],
        };
        assert!(
            all_units
                .iter()
                .any(|e| !e.is_builder && (e.can_target_air || e.move_domain == MoveDomain::Air)),
            "CounterAir/Air domain registry must expose AA or Air units"
        );
        let picked = pick_next_structure_for_role(
            &all_structs,
            &[&builder_snap],
            &catalog,
            st,
            st.credits,
            0,
        );
        assert!(
            picked.is_some_and(|(e, _)| e.is_turret && e.can_target_air),
            "CounterAir posture must prioritize AA turret construction"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies anti-nuke gating across slotting, milestones, picking, desired_t2_engineers, and ordnance queuing"
    )]
    fn nukes_disabled_gates_anti_nuke_slotting_milestones_picking_and_ordnance() {
        let reg = default_cyberpunk_registry();
        let catalog = RegistryCatalog::from_registry(&reg);
        let all_structs = catalog.buildable_structures();
        let anti_entry = all_structs
            .iter()
            .copied()
            .find(|e| e.is_anti_nuke)
            .expect("default registry should include an anti-nuke structure");
        let builder_entry = catalog
            .producible_units()
            .into_iter()
            .find(|e| e.can_build_structure(anti_entry))
            .expect("a builder capable of constructing anti-nuke");
        let builder_snap = UnitSnapshot {
            creation_seq: 1,
            laser_active_ticks: 0,
            id: UnitId::new(10, 0),
            unit_type: builder_entry.id,
            team: TeamId(0),
            owner: PlayerId(0),
            pos: rw_types::Vec2Fx::from_ints(10, 10),
            prev_pos: rw_types::Vec2Fx::from_ints(10, 10),
            vel: rw_types::Vec2Fx::ZERO,
            heading: rw_types::AngleFx::ZERO,
            altitude: Fixed::ZERO,
            hp: 500,
            max_hp: 500,
            shield: 0,
            max_shield: 0,
            build_progress_pct: 100,
            is_structure: false,
            is_stealth: false,
            is_submerged: false,
            is_deployed: false,
            afterburner_active: false,
            is_moving: false,
            move_domain: MoveDomain::Land,
            stance: rw_types::Stance::Aggressive,
            active_order_id: None,
            has_active_order: false,
            turrets: Vec::new(),
            turret_recoil_pct: [0; 6],
            walk_phase_deg: 0,
            rotor_angle_deg: 0,
            shield_hit_flash_pct: 0,
            shield_hit_angle: rw_types::AngleFx::ZERO,
            work_beam_target: None,
            work_beam_kind: 0,
            nuke_charge_pct: 0,
            extractor_pulse_deg: 0,
            stored_nukes: 0,
            stored_anti_nukes: 0,
            passenger_count: 0,
            bank_angle_q8: 0,
            altitude_q8: 0,
            queued_waypoints: Vec::new(),
            kills: 0,
            armour: 0,
            energy: Fixed::ZERO,
            energy_max: Fixed::ZERO,
            modular_slots: [rw_sim::ModularSlotState::empty(); 6],
        };
        let mut anti_snap = builder_snap.clone();
        anti_snap.id = UnitId::new(11, 0);
        anti_snap.unit_type = anti_entry.id;
        anti_snap.is_structure = true;
        anti_snap.stored_anti_nukes = 0;

        for diff in [
            AiDifficulty::Hard,
            AiDifficulty::VeryHard,
            AiDifficulty::Impossible,
        ] {
            let mut st = sample_status(diff);
            st.nukes_enabled = false;
            st.credits = 60_000;
            st.income_per_sec = 400;
            st.exp_factory_count = 1;
            st.experimental_unit_count = 1;
            st.combat_unit_count = 70;
            st.t2_extractor_or_higher_count = 6;
            st.t3_extractor_or_higher_count = 6;
            st.anti_nuke_count = 0;

            assert!(!st.allows_nukes());
            assert!(!st.allows_anti_nuke());
            if matches!(diff, AiDifficulty::VeryHard | AiDifficulty::Impossible) {
                assert_eq!(
                    st.desired_t2_engineers(),
                    2,
                    "VeryHard/Impossible must not stall on anti_nuke_count==0 when nukes disabled"
                );
            }
            let (_, milestone) = compute_tech_saving_reserve(
                st,
                &catalog,
                &[&builder_snap],
                &[],
                &all_structs,
                &[],
                None,
            );
            assert!(
                !matches!(
                    milestone,
                    TechMilestone::AntiNukeLauncher
                        | TechMilestone::NukeSilo
                        | TechMilestone::OrdnanceAmmo
                ),
                "[{diff:?}] nukes_enabled=false must never enter AntiNukeLauncher/NukeSilo/OrdnanceAmmo, got {milestone:?}"
            );
            if let Some((picked, _)) = pick_next_structure_for_role(
                &all_structs,
                &[&builder_snap],
                &catalog,
                st,
                st.credits,
                0,
            ) {
                assert!(
                    !picked.is_anti_nuke && !picked.is_nuke,
                    "[{diff:?}] pick_next_structure_for_role must never pick anti-nuke/nuke when nukes_enabled=false, got {}",
                    picked.code_name
                );
            }

            let mut rem = 60_000;
            let mut pending_nukes = BTreeMap::new();
            let mut pending_anti = BTreeMap::new();
            let empty_slots = BTreeMap::new();
            let mut cmds = Vec::new();
            emit_ordnance_queues(
                PlayerId(0),
                diff,
                false,
                false,
                TechMilestone::None,
                false,
                Tick(1_000),
                &[&anti_snap],
                &catalog,
                None,
                &mut rem,
                &mut pending_nukes,
                &mut pending_anti,
                &empty_slots,
                None,
                &mut cmds,
            );
            assert!(
                cmds.is_empty() && rem == 60_000 && pending_anti.is_empty(),
                "[{diff:?}] emit_ordnance_queues with nukes_enabled=false must emit zero cmds and deduct zero credits: {cmds:?} rem={rem}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds a synthetic ModularSpider snapshot and checks enabled/disabled anti-nuke interceptor queuing"
    )]
    fn modular_spider_with_anti_nuke_slot_queues_interceptors_when_nukes_enabled() {
        let mut reg = default_cyberpunk_registry();
        let spider_id = UnitTypeId(99);
        let mut spider_proto = reg
            .unit(rw_sim::unit_ids::HEAVY_TANK)
            .expect("heavy tank")
            .clone();
        spider_proto.id = spider_id;
        spider_proto.code_name = String::from("core:modular_spider");
        spider_proto.display_name = String::from("Modular Spider");
        spider_proto.traits.max_module_slots = Some(6);
        reg.units.push(spider_proto);
        let catalog = RegistryCatalog::from_registry(&reg);

        let mut spider_snap = UnitSnapshot {
            creation_seq: 1,
            laser_active_ticks: 0,
            id: UnitId::new(77, 0),
            unit_type: spider_id,
            team: TeamId(0),
            owner: PlayerId(0),
            pos: rw_types::Vec2Fx::from_ints(12, 12),
            prev_pos: rw_types::Vec2Fx::from_ints(12, 12),
            vel: rw_types::Vec2Fx::ZERO,
            heading: rw_types::AngleFx::ZERO,
            altitude: Fixed::ZERO,
            hp: 10_000,
            max_hp: 10_000,
            shield: 0,
            max_shield: 0,
            build_progress_pct: 100,
            is_structure: false,
            is_stealth: false,
            is_submerged: false,
            is_deployed: false,
            afterburner_active: false,
            is_moving: false,
            move_domain: MoveDomain::Land,
            stance: rw_types::Stance::Aggressive,
            active_order_id: None,
            has_active_order: false,
            turrets: Vec::new(),
            turret_recoil_pct: [0; 6],
            walk_phase_deg: 0,
            rotor_angle_deg: 0,
            shield_hit_flash_pct: 0,
            shield_hit_angle: rw_types::AngleFx::ZERO,
            work_beam_target: None,
            work_beam_kind: 0,
            nuke_charge_pct: 0,
            extractor_pulse_deg: 0,
            stored_nukes: 0,
            stored_anti_nukes: 0,
            passenger_count: 0,
            bank_angle_q8: 0,
            altitude_q8: 0,
            queued_waypoints: Vec::new(),
            kills: 0,
            armour: 0,
            energy: Fixed::ZERO,
            energy_max: Fixed::ZERO,
            modular_slots: [rw_sim::ModularSlotState::empty(); 6],
        };
        spider_snap.modular_slots[0] = rw_sim::ModularSlotState::installed(
            ModularSlotKind::AntiNuke,
            ModularSlotKind::AntiNuke.cost(),
        );

        let spec = rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC;
        let mut rem = spec.interceptor_cost + 1_000;
        let mut pending_nukes = BTreeMap::new();
        let mut pending_anti = BTreeMap::new();
        let empty_slots = BTreeMap::new();
        let mut cmds = Vec::new();
        emit_ordnance_queues(
            PlayerId(0),
            AiDifficulty::Hard,
            false,
            true,
            TechMilestone::None,
            false,
            Tick(2_000),
            &[&spider_snap],
            &catalog,
            None,
            &mut rem,
            &mut pending_nukes,
            &mut pending_anti,
            &empty_slots,
            None,
            &mut cmds,
        );
        assert_eq!(
            cmds.len(),
            1,
            "modular spider with AntiNuke module must queue an anti-nuke interceptor: {cmds:?}"
        );
        assert!(matches!(
            cmds[0],
            SimCommand::Player {
                command: PlayerCommand::QueueAntiNuke { launcher, count: 1 },
                ..
            } if launcher == spider_snap.id
        ));
        assert_eq!(rem, 1_000);
        assert_eq!(pending_anti.get(&spider_snap.id).map(Vec::len), Some(1));

        // Disabled nukes must emit zero interceptors on the modular spider.
        let mut rem_off = 50_000;
        let mut pending_anti_off = BTreeMap::new();
        let mut cmds_off = Vec::new();
        emit_ordnance_queues(
            PlayerId(0),
            AiDifficulty::Hard,
            false,
            false,
            TechMilestone::None,
            false,
            Tick(2_000),
            &[&spider_snap],
            &catalog,
            None,
            &mut rem_off,
            &mut pending_nukes,
            &mut pending_anti_off,
            &empty_slots,
            None,
            &mut cmds_off,
        );
        assert_eq!(
            cmds_off.len(),
            0,
            "disabled nukes must emit zero cmds: {cmds_off:?}"
        );
        assert_eq!(rem_off, 50_000);
    }
}
