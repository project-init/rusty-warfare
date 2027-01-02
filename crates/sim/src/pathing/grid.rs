//! Precomputed costs for heading-aware searches.

use rw_types::TilePos;

use super::{NEIGHBORS_8, TerrainGrid, flowfield::offset_coords};

/// Row-major costs shared by requests with the same obstacles and movement rules.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DensityStamp {
    Uncached,
    Empty,
    Stamped(u64),
}

#[derive(Clone, Debug)]
pub struct ClassicCostView {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) base_costs: Vec<Option<u16>>,
    pub(super) costs: Vec<Option<u16>>,
    pub(super) clearance_map: Vec<u8>,
    pub(super) connectivity_groups: Vec<i16>,
    pub(super) density_stamp: DensityStamp,
}

impl TerrainGrid {
    pub(super) fn classic_cost_view(&self, bit: u8) -> ClassicCostView {
        self.classic_cost_view_with_density(bit, &[])
    }

    pub(super) fn classic_cost_view_with_density(
        &self,
        bit: u8,
        density: &[i8],
    ) -> ClassicCostView {
        if bit == (1 << 6) {
            let count = self.width.saturating_mul(self.height);
            return ClassicCostView {
                width: self.width,
                height: self.height,
                base_costs: vec![Some(0); count],
                costs: vec![Some(0); count],
                clearance_map: vec![4; count],
                connectivity_groups: vec![1; count],
                density_stamp: DensityStamp::Empty,
            };
        }
        ClassicCostView::build(self.width, self.height, |idx| {
            let terrain_blocked = self.static_passable_mask[idx] & bit == 0;
            let extra = self.extra_move_cost.get(idx).copied().unwrap_or(0);
            let terrain = if terrain_blocked || extra < 0 {
                -1
            } else {
                extra
            };
            let building = -i8::from(self.blocked_buildings[idx]);
            let d = density.get(idx).copied().unwrap_or(0);
            (terrain, building, d)
        })
    }
}

impl ClassicCostView {
    /// Builds a snapshot from three row-major layers of exactly `width * height`
    /// elements each. Negative entries block travel. Only terrain divides islands,
    /// and only terrain and buildings reduce clearance.
    #[must_use]
    pub fn from_layers(
        width: u16,
        height: u16,
        terrain: &[i8],
        buildings: &[i8],
        unit_density: &[i8],
    ) -> Option<Self> {
        let (width, height) = (usize::from(width), usize::from(height));
        let count = width * height;
        if count == 0
            || [terrain, buildings, unit_density]
                .iter()
                .any(|s| s.len() != count)
        {
            return None;
        }
        Some(Self::build(width, height, |i| {
            (terrain[i], buildings[i], unit_density[i])
        }))
    }

    fn build(width: usize, height: usize, mut layers: impl FnMut(usize) -> (i8, i8, i8)) -> Self {
        let count = width * height;
        let mut base_costs = Vec::with_capacity(count);
        let mut costs = Vec::with_capacity(count);
        let mut clearance_map = Vec::with_capacity(count);
        let mut connectivity_groups = Vec::with_capacity(count);
        for idx in 0..count {
            let (terrain, building, density) = layers(idx);
            connectivity_groups.push(-i16::from(terrain < 0));
            clearance_map.push(if terrain < 0 || building < 0 { 0 } else { 4 });
            let base = match (u16::try_from(terrain), u16::try_from(building)) {
                (Ok(t), Ok(b)) => Some(t + b),
                _ => None,
            };
            base_costs.push(base);
            costs.push(match (base, u16::try_from(density)) {
                (Some(tb), Ok(d)) => Some(tb + 10 * d),
                _ => None,
            });
        }
        classic_clearance(width, height, &mut clearance_map);
        classic_connectivity_groups(width, height, &mut connectivity_groups);
        Self {
            width,
            height,
            base_costs,
            costs,
            clearance_map,
            connectivity_groups,
            density_stamp: DensityStamp::Uncached,
        }
    }

    /// Updates dynamic unit-density costs in place without reallocating or recomputing
    /// static clearance/connectivity layers (`M18`).
    ///
    /// `stamp == None` denotes an empty (zero) density layer; `Some(s)` tags a non-empty
    /// layer so even a caller passing stamp `0` with non-empty density is applied cleanly.
    pub(super) fn apply_unit_density(&mut self, density: &[i8], stamp: Option<u64>) {
        let next_stamp = match stamp {
            Some(s) => DensityStamp::Stamped(s),
            None => DensityStamp::Empty,
        };
        if self.density_stamp == next_stamp {
            return;
        }
        for (idx, (&base, cost)) in self
            .base_costs
            .iter()
            .zip(self.costs.iter_mut())
            .enumerate()
        {
            let d = if stamp.is_some() {
                density.get(idx).copied().unwrap_or(0)
            } else {
                0
            };
            *cost = match (base, u16::try_from(d)) {
                (Some(tb), Ok(du)) => Some(tb + 10 * du),
                _ => None,
            };
        }
        self.density_stamp = next_stamp;
    }

    pub(super) fn index(&self, tile: TilePos) -> Option<usize> {
        let x = usize::try_from(tile.x).ok()?;
        let y = usize::try_from(tile.y).ok()?;
        (x < self.width && y < self.height).then(|| y * self.width + x)
    }

    /// Returns the combined non-negative tile cost (`terrain + building + 10 * density`),
    /// or `None` if `tile` is out of bounds or blocked.
    #[must_use]
    pub fn tile_cost(&self, tile: TilePos) -> Option<u16> {
        let idx = self.index(tile)?;
        self.costs.get(idx).copied().flatten()
    }

    /// Returns the precomputed terrain+building clearance at `tile` (`0..=4`), or `0` out of bounds.
    #[must_use]
    pub fn clearance_at(&self, tile: TilePos) -> u8 {
        self.index(tile)
            .and_then(|idx| self.clearance_map.get(idx).copied())
            .unwrap_or(0)
    }

    pub(super) fn tile(&self, idx: usize) -> TilePos {
        TilePos::new(
            i32::try_from(idx % self.width).unwrap_or_default(),
            i32::try_from(idx / self.width).unwrap_or_default(),
        )
    }

    /// Each distance tie goes to the lowest column, then the lowest row.
    fn square(&self, center: usize, radius: usize) -> impl Iterator<Item = usize> {
        let (x, y) = (center % self.width, center / self.width);
        let columns = x.saturating_sub(radius)..=(x + radius).min(self.width - 1);
        let rows = y.saturating_sub(radius)..=(y + radius).min(self.height - 1);
        columns.flat_map(move |col| rows.clone().map(move |row| row * self.width + col))
    }

    pub(super) fn nearest(
        &self,
        center: usize,
        radius: usize,
        accept: impl Fn(usize) -> bool,
    ) -> usize {
        let (x, y) = (center % self.width, center / self.width);
        let whole_map = self.width.max(self.height);
        for range in [radius, whole_map] {
            let best = self
                .square(center, range)
                .filter(|&i| accept(i))
                .min_by_key(|&i| {
                    let dx = (i % self.width).abs_diff(x) as u64;
                    let dy = (i / self.width).abs_diff(y) as u64;
                    dx * dx + dy * dy
                });
            if let Some(idx) = best {
                return idx;
            }
            if range >= whole_map {
                break;
            }
        }
        center
    }

    pub(super) fn resolve_goal(&self, start: usize, mut goal: usize, mut radius: usize) -> usize {
        let groups = &self.connectivity_groups;
        let origin = groups[start];
        if origin != -1 && !self.square(goal, radius).any(|i| groups[i] == origin) {
            goal = self.nearest(goal, 25, |i| groups[i] == origin || groups[i] == 0);
            radius = 0;
        }
        let passable = |i: usize| self.costs[i].is_some();
        if self.square(goal, radius).any(passable) {
            goal
        } else {
            self.nearest(goal, 9, passable)
        }
    }
}

fn classic_clearance(width: usize, height: usize, clearance: &mut [u8]) {
    // Virtual obstacles are at -1 and dimension + 1 on each axis. This
    // leaves two cells of clearance at the right and bottom edges.
    for idx in 0..clearance.len() {
        let (x, y) = (idx % width, idx / width);
        if clearance[idx] != 0 {
            let border = (x + 1).min(y + 1).min(width + 1 - x).min(height + 1 - y);
            clearance[idx] = clearance[idx].min(u8::try_from(border).unwrap_or(4));
            continue;
        }
        for row in y.saturating_sub(3)..=(y + 3).min(height - 1) {
            for col in x.saturating_sub(3)..=(x + 3).min(width - 1) {
                let distance = col.abs_diff(x).max(row.abs_diff(y));
                let cell = &mut clearance[row * width + col];
                *cell = (*cell).min(u8::try_from(distance).unwrap_or(4));
            }
        }
    }
}

fn classic_connectivity_groups(width: usize, height: usize, groups: &mut [i16]) {
    let mut stack = Vec::new();
    let mut id = 0_i16;
    for start in (0..width).flat_map(|x| (0..height).map(move |y| y * width + x)) {
        if groups[start] != 0 {
            continue;
        }
        // Zero denotes an unlabelled tile if the group IDs are exhausted.
        let Some(next) = id.checked_add(1) else { break };
        id = next;
        groups[start] = id;
        stack.push(start);
        while let Some(i) = stack.pop() {
            for &(dx, dy, _) in &NEIGHBORS_8[..4] {
                if let Some((x, y)) = offset_coords(i % width, i / width, dx, dy, width, height) {
                    let neighbor = y * width + x;
                    if groups[neighbor] == 0 {
                        groups[neighbor] = id;
                        stack.push(neighbor);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clearance_uses_asymmetric_borders_and_chebyshev_distance() {
        let empty = [0; 11 * 9];
        let open = ClassicCostView::from_layers(11, 9, &empty, &empty, &empty).unwrap();
        assert_eq!(
            &open.clearance_map[44..55],
            &[1, 2, 3, 4, 4, 4, 4, 4, 4, 3, 2]
        );
        let column: Vec<_> = open.clearance_map[5..]
            .iter()
            .step_by(11)
            .copied()
            .collect();
        assert_eq!(column, [1, 2, 3, 4, 4, 4, 4, 3, 2]);

        let mut buildings = empty;
        buildings[4 * 11 + 5] = -1;
        let view = ClassicCostView::from_layers(11, 9, &empty, &buildings, &empty).unwrap();
        assert_eq!(view.clearance_map[4 * 11 + 5], 0);
        assert_eq!(view.clearance_map[3 * 11 + 4], 1);
        assert_eq!(view.clearance_map[6 * 11 + 7], 2);
        assert_eq!(view.clearance_map[5 * 11 + 8], 3);
    }

    #[test]
    fn connectivity_labels_four_neighbors_in_column_order() {
        let terrain = [0, -1, 0, -1, 0, -1, 0, 0, -1];
        let view = ClassicCostView::from_layers(3, 3, &terrain, &[0; 9], &[0; 9]).unwrap();
        assert_eq!(view.connectivity_groups, [1, -1, 3, -1, 2, -1, 2, 2, -1]);
        assert_eq!(view.resolve_goal(0, 4, 0), 0);
        assert_eq!(view.resolve_goal(0, 4, 1), 4);
    }

    #[test]
    fn density_can_block_travel_without_affecting_clearance_or_connectivity() {
        let empty = [0; 81];
        let mut density = empty;
        density[40] = -1;
        let view = ClassicCostView::from_layers(9, 9, &empty, &empty, &density).unwrap();
        assert_eq!(view.costs[40], None);
        assert_eq!(view.clearance_map[40], 4);
        assert_eq!(view.connectivity_groups[40], 1);
        // The western neighbor wins the four-way tie even though the northern
        // neighbor has a lower row-major index.
        assert_eq!(view.resolve_goal(0, 40, 0), 39);
        assert_eq!(view.resolve_goal(0, 40, 1), 40);
    }

    #[test]
    fn endpoint_repair_expands_to_the_whole_map_only_after_local_search() {
        let mut terrain = [-1; 40];
        terrain[..3].fill(0);
        terrain[39] = 0;
        let buildings = [0; 40];
        let view = ClassicCostView::from_layers(40, 1, &terrain, &buildings, &buildings).unwrap();
        assert_eq!(view.resolve_goal(0, 39, 0), 2);
        let view = ClassicCostView::from_layers(40, 1, &buildings, &terrain, &buildings).unwrap();
        assert_eq!(view.resolve_goal(0, 15, 0), 2);
    }
}
