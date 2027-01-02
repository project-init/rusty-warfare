//! Deterministic `Q16.16` squad formation offset generator.
//!
//! Produces heading-aligned offsets for all four [`Formation`] layouts using pure
//! integer arithmetic (`AngleFx::to_unit_vec` + `Vec2Fx`).

use rw_types::{AngleFx, Fixed, Formation, Vec2Fx};

/// Computes deterministic world-space offsets relative to the squad centroid for `count`
/// units oriented along `heading` with base unit spacing `spacing`.
#[must_use]
pub fn compute_formation_offsets(
    count: usize,
    formation: Formation,
    heading: AngleFx,
    spacing: Fixed,
) -> Vec<Vec2Fx> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 || spacing.to_raw() <= 0 {
        return vec![Vec2Fx::ZERO; count];
    }

    let forward = heading.to_unit_vec();
    let lateral = forward.perp();

    match formation {
        Formation::Default => layout_default_grid(count, forward, lateral, spacing),
        Formation::TanksFront => layout_tanks_front(count, forward, lateral, spacing),
        Formation::SpreadAntiSplash => layout_spread_anti_splash(count, forward, lateral, spacing),
        Formation::TightColumn => layout_tight_column(count, forward, lateral, spacing),
    }
}

#[must_use]
fn ceil_isqrt(n: usize) -> usize {
    let root = n.isqrt();
    if root.saturating_mul(root) < n {
        root.saturating_add(1)
    } else {
        root.max(1)
    }
}

#[must_use]
fn centered_coord(index: usize, span: usize, step: Fixed) -> Fixed {
    // (2 * index - (span - 1)) * step / 2 — truncating division keeps ±symmetry for odd raw steps.
    let twice_idx = i64::try_from(index).unwrap_or(0).saturating_mul(2);
    let span_minus_one = i64::try_from(span.saturating_sub(1)).unwrap_or(0);
    let half_steps = twice_idx.saturating_sub(span_minus_one);
    let raw = (i128::from(half_steps).saturating_mul(i128::from(step.to_raw()))) / 2;
    Fixed::from_raw_clamped_i128(raw)
}

#[must_use]
fn combine_axes(forward: Vec2Fx, lateral: Vec2Fx, fwd: Fixed, lat: Fixed) -> Vec2Fx {
    forward.scale(fwd) + lateral.scale(lat)
}

#[must_use]
fn layout_default_grid(
    count: usize,
    forward: Vec2Fx,
    lateral: Vec2Fx,
    spacing: Fixed,
) -> Vec<Vec2Fx> {
    let cols = ceil_isqrt(count);
    let rows = count.div_ceil(cols);
    let mut offsets = Vec::with_capacity(count);

    for i in 0..count {
        let row = i / cols;
        let col = i % cols;
        let row_len = if row + 1 == rows {
            count - row * cols
        } else {
            cols
        };
        // Row 0 is front (+forward), higher rows trail behind (-forward).
        let fwd = -centered_coord(row, rows, spacing);
        let lat = centered_coord(col, row_len, spacing);
        offsets.push(combine_axes(forward, lateral, fwd, lat));
    }
    offsets
}

#[must_use]
fn layout_tanks_front(
    count: usize,
    forward: Vec2Fx,
    lateral: Vec2Fx,
    spacing: Fixed,
) -> Vec<Vec2Fx> {
    // Wider armored frontline (index 0..front_count) screening narrower support ranks behind.
    let front_cols = ceil_isqrt(count.saturating_mul(2)).clamp(2, count);
    let rear_cols = (front_cols / 2).max(1);
    let rear_count = count.saturating_sub(front_cols);
    let rear_rows = if rear_count == 0 {
        0
    } else {
        rear_count.div_ceil(rear_cols)
    };
    let total_rows = 1_usize.saturating_add(rear_rows);
    let echelon_bump = Fixed::from_raw(spacing.to_raw() >> 2);

    let mut offsets = Vec::with_capacity(count);
    for i in 0..count {
        if i < front_cols {
            let base_fwd = -centered_coord(0, total_rows, spacing);
            let lat = centered_coord(i, front_cols, spacing);
            // Subtle convex screen: center tanks push slightly ahead of flank tanks.
            let center_dist = lat.saturating_abs();
            let half_span = centered_coord(front_cols.saturating_sub(1), front_cols, spacing)
                .saturating_abs()
                .max(Fixed::EPSILON);
            let curve = Fixed::ONE.saturating_sub(center_dist.saturating_div(half_span));
            let fwd = base_fwd.saturating_add(echelon_bump.saturating_mul(curve));
            offsets.push(combine_axes(forward, lateral, fwd, lat));
        } else {
            let rear_idx = i - front_cols;
            let r = rear_idx / rear_cols;
            let c = rear_idx % rear_cols;
            let row_len = if r + 1 == rear_rows {
                rear_count - r * rear_cols
            } else {
                rear_cols
            };
            let fwd = -centered_coord(r + 1, total_rows, spacing);
            let lat = centered_coord(c, row_len, spacing);
            offsets.push(combine_axes(forward, lateral, fwd, lat));
        }
    }
    offsets
}

#[must_use]
fn layout_spread_anti_splash(
    count: usize,
    forward: Vec2Fx,
    lateral: Vec2Fx,
    spacing: Fixed,
) -> Vec<Vec2Fx> {
    // Wide 2x spacing staggered hex-like grid to minimize artillery/nuke splash losses.
    let wide_step = spacing.saturating_mul(Fixed::TWO);
    let cols = ceil_isqrt(count);
    let rows = count.div_ceil(cols);
    let half_stagger = Fixed::from_raw(spacing.to_raw() / 2);
    let mut offsets = Vec::with_capacity(count);

    for i in 0..count {
        let row = i / cols;
        let col = i % cols;
        let row_len = if row + 1 == rows {
            count - row * cols
        } else {
            cols
        };
        let fwd = -centered_coord(row, rows, wide_step);
        let base_lat = centered_coord(col, row_len, wide_step);
        let lat = if rows <= 1 {
            base_lat
        } else if row % 2 == 1 {
            base_lat.saturating_add(half_stagger)
        } else {
            base_lat.saturating_sub(half_stagger)
        };
        offsets.push(combine_axes(forward, lateral, fwd, lat));
    }
    offsets
}

#[must_use]
fn layout_tight_column(
    count: usize,
    forward: Vec2Fx,
    lateral: Vec2Fx,
    spacing: Fixed,
) -> Vec<Vec2Fx> {
    // Narrow 1-to-2-wide bridge/chokepoint column.
    let cols = if count <= 3 { 1 } else { 2 };
    let rows = count.div_ceil(cols);
    let tight_lat_step = Fixed::from_raw_clamped_i64((i64::from(spacing.to_raw()) * 3) / 4);
    let mut offsets = Vec::with_capacity(count);

    for i in 0..count {
        let row = i / cols;
        let col = i % cols;
        let row_len = if row + 1 == rows {
            count - row * cols
        } else {
            cols
        };
        let fwd = -centered_coord(row, rows, spacing);
        let lat = centered_coord(col, row_len, tight_lat_step);
        offsets.push(combine_axes(forward, lateral, fwd, lat));
    }
    offsets
}

#[cfg(test)]
mod tests {
    use rw_types::{AngleFx, Fixed, Formation, Vec2Fx};

    use super::*;

    #[test]
    fn empty_singleton_and_non_positive_spacing_are_well_defined() {
        assert_eq!(
            compute_formation_offsets(0, Formation::Default, AngleFx::ZERO, Fixed::TWO),
            Vec::<Vec2Fx>::new()
        );
        assert_eq!(
            compute_formation_offsets(1, Formation::Default, AngleFx::ZERO, Fixed::TWO),
            vec![Vec2Fx::ZERO]
        );
        let zero_sp =
            compute_formation_offsets(4, Formation::TightColumn, AngleFx::ZERO, Fixed::ZERO);
        assert_eq!(zero_sp.len(), 4);
    }

    #[test]
    fn centered_coord_and_spread_anti_splash_are_symmetric() {
        let odd_step = Fixed::from_raw(3);
        let lo = centered_coord(0, 2, odd_step);
        let hi = centered_coord(1, 2, odd_step);
        assert_eq!(
            lo.to_raw(),
            -hi.to_raw(),
            "P2CM-062: truncating / 2 preserves exact symmetry"
        );

        let spread =
            compute_formation_offsets(4, Formation::SpreadAntiSplash, AngleFx::ZERO, Fixed::TWO);
        let sum_y: i64 = spread.iter().map(|v| i64::from(v.y.to_raw())).sum();
        assert_eq!(
            sum_y, 0,
            "P2CM-062: 2x2 SpreadAntiSplash lateral centroid must be zero"
        );
    }
}
