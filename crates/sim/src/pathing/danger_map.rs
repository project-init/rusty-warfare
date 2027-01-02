//! Per-team deterministic threat and recent-death heat maps.
//!
//! Each team tracks domain-specific enemy DPS envelopes (`ground`, `air`, `naval`)
//! plus decaying `death_heat` from recent friendly casualties. All grids are stored
//! in flat row-major `Vec<u16>` arrays inside a [`BTreeMap`] keyed by [`TeamId`] so
//! iteration order and [`blake3`] digests are 100% deterministic across peers.

use std::collections::BTreeMap;

use rw_types::{MoveDomain, TeamId, TerrainKind, TilePos};

/// Known enemy defensive or offensive threat source stamped into a team's danger map.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct ThreatSource {
    /// Tile position of the enemy threat source.
    pub pos: TilePos,
    /// Effective weapon engagement radius in tiles.
    pub radius_tiles: u16,
    /// Estimated anti-ground DPS inside `radius_tiles`.
    pub ground_dps: u16,
    /// Estimated anti-air DPS inside `radius_tiles`.
    pub air_dps: u16,
    /// Estimated anti-naval DPS inside `radius_tiles`.
    pub naval_dps: u16,
}

/// Per-team flat threat grids (`width * height` cells).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TeamDangerMap {
    width: usize,
    height: usize,
    ground_threat: Vec<u16>,
    air_threat: Vec<u16>,
    naval_threat: Vec<u16>,
    death_heat: Vec<u16>,
    max_ground: u16,
    max_air: u16,
    max_naval: u16,
    max_death_heat: u16,
    /// Transient sparse list of non-zero `death_heat` cell indices (rebuilt on deserialize).
    #[serde(skip)]
    active_death_heat_cells: Vec<usize>,
    /// `true` once `active_death_heat_cells` accurately mirrors all non-zero `death_heat` cells.
    #[serde(skip)]
    death_heat_index_synced: bool,
    /// Inclusive dirty row bounds `(min_row, max_row)` for bounded zeroing of `ground_threat`.
    #[serde(skip)]
    ground_dirty_rows: Option<(usize, usize)>,
    /// Inclusive dirty row bounds `(min_row, max_row)` for bounded zeroing of `air_threat`.
    #[serde(skip)]
    air_dirty_rows: Option<(usize, usize)>,
    /// Inclusive dirty row bounds `(min_row, max_row)` for bounded zeroing of `naval_threat`.
    #[serde(skip)]
    naval_dirty_rows: Option<(usize, usize)>,
}

impl PartialEq for TeamDangerMap {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.ground_threat == other.ground_threat
            && self.air_threat == other.air_threat
            && self.naval_threat == other.naval_threat
            && self.death_heat == other.death_heat
            && self.max_ground == other.max_ground
            && self.max_air == other.max_air
            && self.max_naval == other.max_naval
            && self.max_death_heat == other.max_death_heat
    }
}

impl Eq for TeamDangerMap {}

#[inline]
fn widen_dirty_rows(slot: &mut Option<(usize, usize)>, r0: usize, r1: usize) {
    match slot {
        Some((lo, hi)) => {
            if r0 < *lo {
                *lo = r0;
            }
            if r1 > *hi {
                *hi = r1;
            }
        }
        None => *slot = Some((r0, r1)),
    }
}

impl TeamDangerMap {
    /// Creates an empty zeroed danger map for a `width x height` tile grid.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        let len = width.saturating_mul(height);
        Self {
            width,
            height,
            ground_threat: vec![0; len],
            air_threat: vec![0; len],
            naval_threat: vec![0; len],
            death_heat: vec![0; len],
            max_ground: 0,
            max_air: 0,
            max_naval: 0,
            max_death_heat: 0,
            active_death_heat_cells: Vec::new(),
            death_heat_index_synced: true,
            ground_dirty_rows: None,
            air_dirty_rows: None,
            naval_dirty_rows: None,
        }
    }

    /// Returns `true` if any threat or death heat can affect `domain` on this map.
    #[must_use]
    pub const fn has_any_threat_for_domain(&self, domain: MoveDomain) -> bool {
        if self.max_death_heat > 0 {
            return true;
        }
        match domain {
            MoveDomain::Land => self.max_ground > 0,
            MoveDomain::Air => self.max_air > 0,
            MoveDomain::Naval => self.max_naval > 0,
            MoveDomain::Hover | MoveDomain::Amphibious => self.max_ground > 0 || self.max_naval > 0,
        }
    }

    /// Rebuilds static threat channels from `threats`, decays previous `death_heat`,
    /// and stamps newly observed `death_heat` casualties.
    ///
    /// Returns `true` if any threat or death-heat channel actually changed (skipping zero-work
    /// buffer fills and cache invalidations when both prior and new danger states are empty).
    #[expect(
        clippy::too_many_lines,
        reason = "bounded dirty-row clear, sparse death-heat decay, and threat stamping in one pass"
    )]
    pub fn update(&mut self, threats: &[ThreatSource], death_heat: &[(TilePos, u16)]) -> bool {
        let had_static = self.max_ground > 0 || self.max_air > 0 || self.max_naval > 0;
        let had_heat = self.max_death_heat > 0;
        if !had_static && !had_heat && threats.is_empty() && death_heat.is_empty() {
            return false;
        }
        if self.max_ground > 0 {
            if let Some((r0, r1)) = self.ground_dirty_rows.take() {
                let start = r0.saturating_mul(self.width);
                let end = r1
                    .saturating_add(1)
                    .saturating_mul(self.width)
                    .min(self.ground_threat.len());
                if start < end {
                    self.ground_threat[start..end].fill(0);
                }
            } else {
                self.ground_threat.fill(0);
            }
            self.max_ground = 0;
        }
        if self.max_air > 0 {
            if let Some((r0, r1)) = self.air_dirty_rows.take() {
                let start = r0.saturating_mul(self.width);
                let end = r1
                    .saturating_add(1)
                    .saturating_mul(self.width)
                    .min(self.air_threat.len());
                if start < end {
                    self.air_threat[start..end].fill(0);
                }
            } else {
                self.air_threat.fill(0);
            }
            self.max_air = 0;
        }
        if self.max_naval > 0 {
            if let Some((r0, r1)) = self.naval_dirty_rows.take() {
                let start = r0.saturating_mul(self.width);
                let end = r1
                    .saturating_add(1)
                    .saturating_mul(self.width)
                    .min(self.naval_threat.len());
                if start < end {
                    self.naval_threat[start..end].fill(0);
                }
            } else {
                self.naval_threat.fill(0);
            }
            self.max_naval = 0;
        }

        // Deterministically decay previous death heat by 12.5% (minimum 1 when non-zero).
        let mut max_heat = 0_u16;
        if had_heat {
            if self.death_heat_index_synced {
                let heat_slice = &mut self.death_heat;
                self.active_death_heat_cells.retain(|&idx| {
                    let Some(cell) = heat_slice.get_mut(idx) else {
                        return false;
                    };
                    if *cell == 0 {
                        return false;
                    }
                    let decay = (*cell / 8).max(1);
                    *cell = cell.saturating_sub(decay);
                    if *cell > 0 {
                        if *cell > max_heat {
                            max_heat = *cell;
                        }
                        true
                    } else {
                        false
                    }
                });
            } else {
                self.active_death_heat_cells.clear();
                for (idx, cell) in self.death_heat.iter_mut().enumerate() {
                    if *cell > 0 {
                        let decay = (*cell / 8).max(1);
                        *cell = cell.saturating_sub(decay);
                        if *cell > 0 {
                            self.active_death_heat_cells.push(idx);
                            if *cell > max_heat {
                                max_heat = *cell;
                            }
                        }
                    }
                }
                self.death_heat_index_synced = true;
            }
        } else if !self.death_heat_index_synced {
            self.active_death_heat_cells.clear();
            self.death_heat_index_synced = true;
        }

        // Stamp new death heat with a compact 3x3 splash so routes curve cleanly around ambushes.
        for &(pos, amount) in death_heat {
            if amount == 0 {
                continue;
            }
            let px = i64::from(pos.x);
            let py = i64::from(pos.y);
            self.stamp_death_heat_cell(px, py, amount, &mut max_heat);
            let cardinal = amount / 2;
            if cardinal > 0 {
                self.stamp_death_heat_cell(px - 1, py, cardinal, &mut max_heat);
                self.stamp_death_heat_cell(px + 1, py, cardinal, &mut max_heat);
                self.stamp_death_heat_cell(px, py - 1, cardinal, &mut max_heat);
                self.stamp_death_heat_cell(px, py + 1, cardinal, &mut max_heat);
            }
            let diagonal = amount / 4;
            if diagonal > 0 {
                self.stamp_death_heat_cell(px - 1, py - 1, diagonal, &mut max_heat);
                self.stamp_death_heat_cell(px + 1, py - 1, diagonal, &mut max_heat);
                self.stamp_death_heat_cell(px - 1, py + 1, diagonal, &mut max_heat);
                self.stamp_death_heat_cell(px + 1, py + 1, diagonal, &mut max_heat);
            }
        }
        self.max_death_heat = max_heat;

        // Stamp each threat source with a gentle radial slope inside weapon range
        // (100% at center down to 60% at radius edge) plus a 1-tile 25% soft buffer ring
        // so flanking routes keep a clean margin outside firing arcs and gradient descent
        // always has an unambiguous outward slope.
        for source in threats {
            self.stamp_threat_source(*source);
        }

        had_static
            || had_heat
            || self.max_ground > 0
            || self.max_air > 0
            || self.max_naval > 0
            || self.max_death_heat > 0
    }

    /// Domain-specific total threat score (static DPS threat + recent death heat) at flat `idx`.
    #[must_use]
    pub fn threat_at_idx(&self, idx: usize, domain: MoveDomain, terrain: TerrainKind) -> u16 {
        let Some(&heat) = self.death_heat.get(idx) else {
            return 0;
        };
        let channel = match domain {
            MoveDomain::Land => self.ground_threat.get(idx).copied().unwrap_or(0),
            MoveDomain::Air => self.air_threat.get(idx).copied().unwrap_or(0),
            MoveDomain::Naval => self.naval_threat.get(idx).copied().unwrap_or(0),
            MoveDomain::Hover | MoveDomain::Amphibious => {
                let ground = self.ground_threat.get(idx).copied().unwrap_or(0);
                if matches!(terrain, TerrainKind::DeepWater | TerrainKind::ShallowWater) {
                    let naval = self.naval_threat.get(idx).copied().unwrap_or(0);
                    ground.max(naval)
                } else {
                    ground
                }
            }
        };
        channel.saturating_add(heat)
    }

    /// Anti-air threat channel at flat `idx` (used for `RouteCandidate::aa_exposure`).
    #[must_use]
    pub fn air_threat_at_idx(&self, idx: usize) -> u16 {
        self.air_threat.get(idx).copied().unwrap_or(0)
    }

    /// Recent friendly casualty death heat at flat `idx`.
    #[must_use]
    pub fn death_heat_at_idx(&self, idx: usize) -> u16 {
        self.death_heat.get(idx).copied().unwrap_or(0)
    }

    /// Feeds canonical little-endian bytes of all threat channels into `hasher`.
    pub fn hash_into(&self, hasher: &mut blake3::Hasher) {
        for &v in &self.ground_threat {
            hasher.update(&v.to_le_bytes());
        }
        for &v in &self.air_threat {
            hasher.update(&v.to_le_bytes());
        }
        for &v in &self.naval_threat {
            hasher.update(&v.to_le_bytes());
        }
        for &v in &self.death_heat {
            hasher.update(&v.to_le_bytes());
        }
    }

    fn cell_index(&self, x: i64, y: i64) -> Option<usize> {
        if x < 0 || y < 0 {
            return None;
        }
        let ux = usize::try_from(x).ok()?;
        let uy = usize::try_from(y).ok()?;
        if ux >= self.width || uy >= self.height {
            return None;
        }
        uy.checked_mul(self.width)?.checked_add(ux)
    }

    fn stamp_death_heat_cell(&mut self, x: i64, y: i64, amount: u16, max_heat: &mut u16) {
        if let Some(idx) = self.cell_index(x, y)
            && let Some(slot) = self.death_heat.get_mut(idx)
        {
            if self.death_heat_index_synced && *slot == 0 && amount > 0 {
                self.active_death_heat_cells.push(idx);
            }
            *slot = slot.saturating_add(amount);
            if *slot > *max_heat {
                *max_heat = *slot;
            }
        }
    }

    fn stamp_threat_source(&mut self, source: ThreatSource) {
        if source.ground_dps == 0 && source.air_dps == 0 && source.naval_dps == 0 {
            return;
        }
        let radius = i32::from(source.radius_tiles);
        if radius == 0 {
            if let Some(idx) = self.cell_index(i64::from(source.pos.x), i64::from(source.pos.y)) {
                self.add_threat_at(idx, source.ground_dps, source.air_dps, source.naval_dps);
            }
            return;
        }

        let outer_radius = radius.saturating_add(1);
        let radius_u32 = u32::from(source.radius_tiles);
        let radius_sq = u64::from(radius_u32).saturating_mul(u64::from(radius_u32));
        let outer_u64 = u64::from(radius_u32.saturating_add(1));
        let outer_sq = outer_u64.saturating_mul(outer_u64);

        let x_limit = i32::try_from(self.width)
            .unwrap_or(i32::MAX)
            .saturating_sub(1);
        let y_limit = i32::try_from(self.height)
            .unwrap_or(i32::MAX)
            .saturating_sub(1);

        let col_lo = source.pos.x.saturating_sub(outer_radius).max(0);
        let col_hi = source.pos.x.saturating_add(outer_radius).min(x_limit);
        let row_lo = source.pos.y.saturating_sub(outer_radius).max(0);
        let row_hi = source.pos.y.saturating_add(outer_radius).min(y_limit);

        if col_lo > col_hi || row_lo > row_hi {
            return;
        }

        if radius_u32 <= 64 {
            self.stamp_threat_source_lut(
                source,
                outer_radius,
                radius_u32,
                radius_sq,
                outer_sq,
                col_lo,
                col_hi,
                row_lo,
                row_hi,
            );
            return;
        }

        for row in row_lo..=row_hi {
            let dy = u64::from(row.abs_diff(source.pos.y));
            let dy_sq = dy.saturating_mul(dy);
            let Ok(row_offset) = usize::try_from(row).map(|ry| ry.saturating_mul(self.width))
            else {
                continue;
            };
            for col_i32 in col_lo..=col_hi {
                let dx = u64::from(col_i32.abs_diff(source.pos.x));
                let dist_sq = dx.saturating_mul(dx).saturating_add(dy_sq);
                if dist_sq > outer_sq {
                    continue;
                }

                let weight_pct: u32 = if dist_sq <= radius_sq {
                    let dist = dist_sq.isqrt();
                    let falloff = dist
                        .saturating_mul(40)
                        .checked_div(u64::from(radius_u32))
                        .unwrap_or(0)
                        .min(40);
                    let falloff_u32 = u32::try_from(falloff).unwrap_or(40);
                    100_u32.saturating_sub(falloff_u32)
                } else {
                    25
                };

                let Ok(col) = usize::try_from(col_i32) else {
                    continue;
                };
                let idx = row_offset.saturating_add(col);
                let g = scale_dps(source.ground_dps, weight_pct);
                let a = scale_dps(source.air_dps, weight_pct);
                let n = scale_dps(source.naval_dps, weight_pct);
                self.add_threat_at(idx, g, a, n);
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "fast LUT threat stamping helper receives pre-clamped circle bounds and writes per-channel row slices"
    )]
    fn stamp_threat_source_lut(
        &mut self,
        source: ThreatSource,
        outer_radius: i32,
        radius_u32: u32,
        radius_sq: u64,
        outer_sq: u64,
        col_lo: i32,
        col_hi: i32,
        row_lo: i32,
        row_hi: i32,
    ) {
        let (has_g, has_a, has_n) = (
            source.ground_dps > 0,
            source.air_dps > 0,
            source.naval_dps > 0,
        );
        let [mut g_lut, mut a_lut, mut n_lut] = [[0_u16; 66]; 3];
        let r_u64 = u64::from(radius_u32);
        for dist in 0..=radius_u32 {
            let falloff = u64::from(dist)
                .saturating_mul(40)
                .checked_div(r_u64)
                .unwrap_or(0)
                .min(40);
            let weight_pct = 100_u32.saturating_sub(u32::try_from(falloff).unwrap_or(40));
            let slot = dist as usize;
            if has_g {
                g_lut[slot] = scale_dps(source.ground_dps, weight_pct);
            }
            if has_a {
                a_lut[slot] = scale_dps(source.air_dps, weight_pct);
            }
            if has_n {
                n_lut[slot] = scale_dps(source.naval_dps, weight_pct);
            }
        }
        g_lut[65] = scale_dps(source.ground_dps, 25);
        a_lut[65] = scale_dps(source.air_dps, 25);
        n_lut[65] = scale_dps(source.naval_dps, 25);

        let (mut max_g, mut max_a, mut max_n) = (self.max_ground, self.max_air, self.max_naval);
        let cx = source.pos.x;
        if let (Ok(r0), Ok(r1)) = (usize::try_from(row_lo), usize::try_from(row_hi)) {
            if has_g {
                widen_dirty_rows(&mut self.ground_dirty_rows, r0, r1);
            }
            if has_a {
                widen_dirty_rows(&mut self.air_dirty_rows, r0, r1);
            }
            if has_n {
                widen_dirty_rows(&mut self.naval_dirty_rows, r0, r1);
            }
        }

        let outer_r_idx = usize::try_from(outer_radius).unwrap_or(65).min(65);
        let inner_r_idx = (radius_u32 as usize).min(65);
        let outer_dx_row = &DANGER_CIRCLE_DX_LUT[outer_r_idx];
        let inner_dx_row = &DANGER_CIRCLE_DX_LUT[inner_r_idx];

        let stamp_channel_row = |channel: &mut [u16],
                                 lut: &[u16; 66],
                                 dist_row: &[u8; 66],
                                 row_offset: usize,
                                 r_col_lo: i32,
                                 r_col_hi: i32,
                                 inner_bounds: Option<(i32, i32)>,
                                 max_acc: &mut u16| {
            let (Ok(lo_u), Ok(hi_u)) = (usize::try_from(r_col_lo), usize::try_from(r_col_hi))
            else {
                return;
            };
            let Some(row_slice) = channel.get_mut(row_offset + lo_u..=row_offset + hi_u) else {
                return;
            };
            let outer_val = lut[65];
            let Some((inner_lo, inner_hi)) = inner_bounds else {
                if outer_val > 0 {
                    for slot in row_slice {
                        let v = slot.saturating_add(outer_val);
                        *slot = v;
                        *max_acc = (*max_acc).max(v);
                    }
                }
                return;
            };
            let row_slice_len = row_slice.len();
            let left_outer_n = usize::try_from(inner_lo - r_col_lo).unwrap_or(0);
            if outer_val > 0 && left_outer_n > 0 {
                let left_end = left_outer_n.min(row_slice_len);
                for slot in &mut row_slice[..left_end] {
                    let v = slot.saturating_add(outer_val);
                    *slot = v;
                    *max_acc = (*max_acc).max(v);
                }
            }
            let mut off = left_outer_n;
            let left_hi = cx.saturating_sub(1).min(inner_hi);
            if inner_lo <= left_hi {
                let count = (left_hi - inner_lo + 1).cast_unsigned() as usize;
                let mut dx = (cx.abs_diff(inner_lo) as usize).min(65);
                let end_off = (off + count).min(row_slice.len());
                for slot in &mut row_slice[off..end_off] {
                    let v = slot.saturating_add(lut[usize::from(dist_row[dx])]);
                    *slot = v;
                    *max_acc = (*max_acc).max(v);
                    dx = dx.saturating_sub(1);
                }
                off = end_off;
            }
            let right_lo = cx.max(inner_lo);
            if right_lo <= inner_hi && off < row_slice.len() {
                let start_dx = (right_lo.abs_diff(cx) as usize).min(65);
                let count = (inner_hi - right_lo + 1).cast_unsigned() as usize;
                let n = count
                    .min(row_slice.len() - off)
                    .min(dist_row.len() - start_dx);
                for (slot, &d) in row_slice[off..off + n]
                    .iter_mut()
                    .zip(dist_row[start_dx..start_dx + n].iter())
                {
                    let v = slot.saturating_add(lut[usize::from(d)]);
                    *slot = v;
                    *max_acc = (*max_acc).max(v);
                }
                off += n;
            }
            if outer_val > 0 && off < row_slice.len() {
                for slot in &mut row_slice[off..] {
                    let v = slot.saturating_add(outer_val);
                    *slot = v;
                    *max_acc = (*max_acc).max(v);
                }
            }
        };

        let _ = (radius_sq, outer_sq);
        for row in row_lo..=row_hi {
            let dy_idx = (row.abs_diff(source.pos.y) as usize).min(65);
            let dx_max = i32::from(outer_dx_row[dy_idx]);
            if dx_max < 0 {
                continue;
            }
            let r_col_lo = cx.saturating_sub(dx_max).max(col_lo);
            let r_col_hi = cx.saturating_add(dx_max).min(col_hi);
            if r_col_lo > r_col_hi {
                continue;
            }
            let Ok(row_offset) = usize::try_from(row).map(|ry| ry.saturating_mul(self.width))
            else {
                continue;
            };
            let inner_dx_max = i32::from(inner_dx_row[dy_idx]);
            let inner_bounds = if inner_dx_max >= 0 {
                let inner_lo = cx.saturating_sub(inner_dx_max).max(r_col_lo);
                let inner_hi = cx.saturating_add(inner_dx_max).min(r_col_hi);
                (inner_lo <= inner_hi).then_some((inner_lo, inner_hi))
            } else {
                None
            };
            let dist_row = &DANGER_DIST_LUT[dy_idx];
            if has_g {
                stamp_channel_row(
                    &mut self.ground_threat,
                    &g_lut,
                    dist_row,
                    row_offset,
                    r_col_lo,
                    r_col_hi,
                    inner_bounds,
                    &mut max_g,
                );
            }
            if has_a {
                stamp_channel_row(
                    &mut self.air_threat,
                    &a_lut,
                    dist_row,
                    row_offset,
                    r_col_lo,
                    r_col_hi,
                    inner_bounds,
                    &mut max_a,
                );
            }
            if has_n {
                stamp_channel_row(
                    &mut self.naval_threat,
                    &n_lut,
                    dist_row,
                    row_offset,
                    r_col_lo,
                    r_col_hi,
                    inner_bounds,
                    &mut max_n,
                );
            }
        }
        self.max_ground = max_g;
        self.max_air = max_a;
        self.max_naval = max_n;
    }

    fn add_threat_at(&mut self, idx: usize, ground: u16, air: u16, naval: u16) {
        let row = idx.checked_div(self.width).unwrap_or(0);
        if ground > 0
            && let Some(slot) = self.ground_threat.get_mut(idx)
        {
            widen_dirty_rows(&mut self.ground_dirty_rows, row, row);
            *slot = slot.saturating_add(ground);
            if *slot > self.max_ground {
                self.max_ground = *slot;
            }
        }
        if air > 0
            && let Some(slot) = self.air_threat.get_mut(idx)
        {
            widen_dirty_rows(&mut self.air_dirty_rows, row, row);
            *slot = slot.saturating_add(air);
            if *slot > self.max_air {
                self.max_air = *slot;
            }
        }
        if naval > 0
            && let Some(slot) = self.naval_threat.get_mut(idx)
        {
            widen_dirty_rows(&mut self.naval_dirty_rows, row, row);
            *slot = slot.saturating_add(naval);
            if *slot > self.max_naval {
                self.max_naval = *slot;
            }
        }
    }
}

/// Precomputed `floor(sqrt(dx^2 + dy^2)).min(64)` table for threat circles (`0..=65`).
const DANGER_DIST_LUT: [[u8; 66]; 66] = build_danger_dist_lut();

/// Precomputed `floor(sqrt(r^2 - dy^2))` half-width table for threat circles (`r in 0..=65`),
/// returning `-1` when `dy > r`. Eliminates per-row `isqrt()` inside `stamp_threat_source_lut`.
const DANGER_CIRCLE_DX_LUT: [[i8; 66]; 66] = build_danger_circle_dx_lut();

#[expect(
    clippy::cast_possible_truncation,
    reason = "half-width <= 65 fits losslessly in i8"
)]
const fn build_danger_circle_dx_lut() -> [[i8; 66]; 66] {
    let mut table = [[-1_i8; 66]; 66];
    let mut r = 0_usize;
    while r < 66 {
        let r2 = (r as u64) * (r as u64);
        let mut dy = 0_usize;
        while dy <= r {
            let rem = r2 - (dy as u64) * (dy as u64);
            table[r][dy] = rem.isqrt() as i8;
            dy += 1;
        }
        r += 1;
    }
    table
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped distance <= 64 always fits in u8"
)]
const fn build_danger_dist_lut() -> [[u8; 66]; 66] {
    let mut table = [[0_u8; 66]; 66];
    let mut dy = 0_usize;
    while dy < 66 {
        let mut dx = 0_usize;
        while dx < 66 {
            let d2 = (dx as u64) * (dx as u64) + (dy as u64) * (dy as u64);
            let d = d2.isqrt();
            table[dy][dx] = if d > 64 { 64 } else { d as u8 };
            dx += 1;
        }
        dy += 1;
    }
    table
}

/// Deterministic container of per-team danger maps.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DangerMapStore {
    width: usize,
    height: usize,
    per_team: BTreeMap<TeamId, TeamDangerMap>,
}

impl DangerMapStore {
    /// Creates an empty danger-map store for a `width x height` tile grid.
    #[must_use]
    pub const fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            per_team: BTreeMap::new(),
        }
    }

    /// Updates (or initializes) the danger map for `team`.
    /// Returns `true` if any danger channel changed.
    pub fn update(
        &mut self,
        team: TeamId,
        threats: &[ThreatSource],
        death_heat: &[(TilePos, u16)],
    ) -> bool {
        let width = self.width;
        let height = self.height;
        let entry = self
            .per_team
            .entry(team)
            .or_insert_with(|| TeamDangerMap::new(width, height));
        entry.update(threats, death_heat)
    }

    /// Looks up a team's danger map if it has been updated at least once.
    #[must_use]
    pub fn team(&self, team: TeamId) -> Option<&TeamDangerMap> {
        self.per_team.get(&team)
    }

    /// Returns `true` if `team` has any active threat or death heat relevant to `domain`.
    #[must_use]
    pub fn has_any_threat(&self, team: TeamId, domain: MoveDomain) -> bool {
        self.per_team
            .get(&team)
            .is_some_and(|map| map.has_any_threat_for_domain(domain))
    }

    /// Returns domain-specific threat at flat `idx` for `team` (`0` if none).
    #[must_use]
    pub fn threat_at_idx(
        &self,
        team: TeamId,
        idx: usize,
        domain: MoveDomain,
        terrain: TerrainKind,
    ) -> u16 {
        self.per_team
            .get(&team)
            .map_or(0, |map| map.threat_at_idx(idx, domain, terrain))
    }

    /// Returns anti-air threat at flat `idx` for `team` (`0` if none).
    #[must_use]
    pub fn air_threat_at_idx(&self, team: TeamId, idx: usize) -> u16 {
        self.per_team
            .get(&team)
            .map_or(0, |map| map.air_threat_at_idx(idx))
    }

    /// Returns recent friendly casualty death heat at flat `idx` for `team` (`0` if none).
    #[must_use]
    pub fn death_heat_at_idx(&self, team: TeamId, idx: usize) -> u16 {
        self.per_team
            .get(&team)
            .map_or(0, |map| map.death_heat_at_idx(idx))
    }

    /// Hashes all team danger maps deterministically into `hasher`.
    pub fn hash_into(&self, hasher: &mut blake3::Hasher) {
        let team_count = u32::try_from(self.per_team.len()).unwrap_or(u32::MAX);
        hasher.update(&team_count.to_le_bytes());
        for (&team, map) in &self.per_team {
            hasher.update(&[team.0]);
            map.hash_into(hasher);
        }
    }
}

#[must_use]
fn scale_dps(dps: u16, pct: u32) -> u16 {
    if dps == 0 || pct == 0 {
        return 0;
    }
    let scaled = (u32::from(dps).saturating_mul(pct).saturating_add(50)) / 100;
    let clamped = scaled.max(1).min(u32::from(u16::MAX));
    u16::try_from(clamped).unwrap_or(u16::MAX)
}

#[cfg(test)]
mod tests {
    use rw_types::{MoveDomain, TeamId, TerrainKind, TilePos};

    use super::*;

    #[test]
    fn empty_noop_update_returns_false_and_preserves_hash() {
        let mut store = DangerMapStore::new(16, 16);
        assert!(!store.update(TeamId(0), &[], &[]));
        let mut h1 = blake3::Hasher::new();
        store.hash_into(&mut h1);
        assert!(!store.update(TeamId(0), &[], &[]));
        let mut h2 = blake3::Hasher::new();
        store.hash_into(&mut h2);
        assert_eq!(h1.finalize(), h2.finalize());
    }

    #[test]
    fn large_radius_fallback_and_u16_saturation_behave_safely() {
        let mut store = DangerMapStore::new(96, 96);
        let huge = ThreatSource {
            pos: TilePos::new(48, 48),
            radius_tiles: 70, // > 64 LUT radius
            ground_dps: u16::MAX,
            air_dps: u16::MAX,
            naval_dps: u16::MAX,
        };
        assert!(store.update(TeamId(0), &[huge, huge], &[]));
        let center_idx = 48 * 96 + 48;
        assert_eq!(
            store.threat_at_idx(
                TeamId(0),
                center_idx,
                MoveDomain::Land,
                TerrainKind::IndustrialFloor,
            ),
            u16::MAX,
            "overlapping max threats must saturate cleanly at u16::MAX"
        );
        assert!(
            store.air_threat_at_idx(TeamId(0), 48 * 96 + 90) > 0,
            "radius > 64 fallback must still stamp outer ring tiles"
        );
    }
}
