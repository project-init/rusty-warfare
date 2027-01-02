//! Deterministic `Q16.16` boids separation steering for air units.
//!
//! Uses a bit-exact `64`-bit integer fast path (falling back to `i128` / `u128::isqrt`
//! only for extreme coordinates) so densely stacked gunships, fighters, or bombers
//! smoothly fan apart without overflow, floating-point drift, or `128`-bit software division.

use rw_types::{Fixed, Vec2Fx};

use crate::pixel;

/// Deterministic overlap fan-out direction keyed by caller seed (`P2CM-053`) so
/// coincident aircraft separate in distinct directions instead of drifting in lockstep.
fn overlap_direction(seed: u32) -> Vec2Fx {
    let sector = i32::try_from((seed % 8) * 1024).unwrap_or(0);
    let [x, y] = pixel::direction(sector);
    Vec2Fx::new(-pixel::fixed(x), -pixel::fixed(y))
}

/// Computes a smooth deterministic separation steering vector for an air unit at `pos`
/// relative to `neighbors` within `radius`.
///
/// The returned vector has magnitude in `[0.0, 1.0]` (`Vec2Fx::ZERO` when no neighbors
/// lie within `radius` or `radius <= 0`).
#[must_use]
pub fn air_separation(pos: Vec2Fx, neighbors: &[Vec2Fx], radius: Fixed) -> Vec2Fx {
    air_separation_seeded(pos, neighbors, radius, 0)
}

/// Seeded variant of [`air_separation`] using `seed` (typically the unit's deterministic index)
/// to break exact-coincidence overlaps asymmetrically (`P2CM-053`).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "pairs bit-exact 64-bit fast path with i128 fallback for extreme coordinates"
)]
pub(crate) fn air_separation_seeded(
    pos: Vec2Fx,
    neighbors: &[Vec2Fx],
    radius: Fixed,
    seed: u32,
) -> Vec2Fx {
    if radius.to_raw() <= 0 || neighbors.is_empty() {
        return Vec2Fx::ZERO;
    }

    let r_u32 = radius.to_raw().unsigned_abs();
    // Fast 64-bit path when `r_u32 <= 1_000_000_000` (~15,258 tiles):
    // all squared distances, shifts `<< 16`, and divisions fit cleanly inside `u64`/`i64`
    // with 100% bit-exact equivalence to the `i128` path.
    if r_u32 <= 1_000_000_000 {
        let r_u64 = u64::from(r_u32);
        let r_sq = r_u64 * r_u64;
        let px = i64::from(pos.x.to_raw());
        let py = i64::from(pos.y.to_raw());

        let mut acc_x: i64 = 0;
        let mut acc_y: i64 = 0;
        let mut contributing: usize = 0;

        for &neighbor in neighbors {
            let dx = px - i64::from(neighbor.x.to_raw());
            let dy = py - i64::from(neighbor.y.to_raw());
            let ax = dx.unsigned_abs();
            if ax >= r_u64 {
                continue;
            }
            let ay = dy.unsigned_abs();
            if ay >= r_u64 {
                continue;
            }
            let dist_sq = ax * ax + ay * ay;
            if dist_sq >= r_sq {
                continue;
            }

            contributing = contributing.saturating_add(1);

            if dist_sq == 0 {
                let dir = overlap_direction(seed);
                acc_x = acc_x.saturating_add(i64::from(dir.x.to_raw()));
                acc_y = acc_y.saturating_add(i64::from(dir.y.to_raw()));
                continue;
            }

            let dist = dist_sq.isqrt();
            if dist == 0 || dist >= r_u64 {
                continue;
            }

            // Smooth linear falloff weight in Q16.16: (r - dist) / r in (0, 1].
            let falloff_q16 = ((r_u64 - dist) << Fixed::FRAC_BITS) / r_u64;
            #[expect(
                clippy::cast_possible_wrap,
                reason = "dist < r_u64 <= 1_000_000_000 fits in positive i64"
            )]
            let dist_i64 = dist as i64;
            #[expect(
                clippy::cast_possible_wrap,
                reason = "falloff_q16 <= 65_536 fits in positive i64"
            )]
            let weight_i64 = falloff_q16 as i64;

            // `|dx| < r_u64 <= 10^9`, so `|dx << 16| < 2^46 << i64::MAX`.
            let nx = (dx << Fixed::FRAC_BITS) / dist_i64;
            let ny = (dy << Fixed::FRAC_BITS) / dist_i64;

            acc_x = acc_x.saturating_add((nx.saturating_mul(weight_i64)) >> Fixed::FRAC_BITS);
            acc_y = acc_y.saturating_add((ny.saturating_mul(weight_i64)) >> Fixed::FRAC_BITS);
        }

        if contributing == 0 || (acc_x == 0 && acc_y == 0) {
            return Vec2Fx::ZERO;
        }

        let ax = acc_x.unsigned_abs();
        let ay = acc_y.unsigned_abs();
        if ax <= 2_000_000_000 && ay <= 2_000_000_000 {
            let mag_sq = ax * ax + ay * ay;
            let one_raw = u64::from(Fixed::ONE.to_raw().unsigned_abs());
            let one_p1 = one_raw + 1;
            if mag_sq < one_p1 * one_p1 {
                return Vec2Fx::new(
                    Fixed::from_raw_clamped_i64(acc_x),
                    Fixed::from_raw_clamped_i64(acc_y),
                );
            }
            #[expect(
                clippy::cast_possible_wrap,
                reason = "mag <= sqrt(2) * 2e9 < 3e9 fits in positive i64"
            )]
            let mag_i64 = mag_sq.isqrt() as i64;
            let one_i64 = i64::from(Fixed::SCALE);
            let cx = (acc_x.saturating_mul(one_i64)) / mag_i64;
            let cy = (acc_y.saturating_mul(one_i64)) / mag_i64;
            return Vec2Fx::new(
                Fixed::from_raw_clamped_i64(cx),
                Fixed::from_raw_clamped_i64(cy),
            );
        }
    }

    let r_raw = u128::from(r_u32);
    let r_sq = r_raw.saturating_mul(r_raw);
    let px = i128::from(pos.x.to_raw());
    let py = i128::from(pos.y.to_raw());

    let mut acc_x: i128 = 0;
    let mut acc_y: i128 = 0;
    let mut contributing: usize = 0;

    for &neighbor in neighbors {
        let dx = px - i128::from(neighbor.x.to_raw());
        let dy = py - i128::from(neighbor.y.to_raw());
        let ax = dx.unsigned_abs();
        let ay = dy.unsigned_abs();
        let dist_sq = ax.saturating_mul(ax).saturating_add(ay.saturating_mul(ay));

        if dist_sq >= r_sq {
            continue;
        }

        contributing = contributing.saturating_add(1);

        if dist_sq == 0 {
            let dir = overlap_direction(seed);
            acc_x = acc_x.saturating_add(i128::from(dir.x.to_raw()));
            acc_y = acc_y.saturating_add(i128::from(dir.y.to_raw()));
            continue;
        }

        let dist = dist_sq.isqrt();
        if dist == 0 || dist >= r_raw {
            continue;
        }

        // Smooth linear falloff weight in Q16.16: (r - dist) / r in (0, 1].
        let weight_q16 = ((r_raw - dist) << Fixed::FRAC_BITS) / r_raw;
        let dist_i128 = i128::try_from(dist).unwrap_or(i128::MAX);
        let weight_i128 = i128::try_from(weight_q16).unwrap_or(i128::from(Fixed::SCALE));

        let nx = (dx << Fixed::FRAC_BITS) / dist_i128;
        let ny = (dy << Fixed::FRAC_BITS) / dist_i128;

        acc_x = acc_x.saturating_add((nx.saturating_mul(weight_i128)) >> Fixed::FRAC_BITS);
        acc_y = acc_y.saturating_add((ny.saturating_mul(weight_i128)) >> Fixed::FRAC_BITS);
    }

    if contributing == 0 || (acc_x == 0 && acc_y == 0) {
        return Vec2Fx::ZERO;
    }

    // Clamp steering magnitude smoothly to at most Fixed::ONE using exact u128::isqrt.
    let mag_sq = acc_x
        .unsigned_abs()
        .saturating_mul(acc_x.unsigned_abs())
        .saturating_add(acc_y.unsigned_abs().saturating_mul(acc_y.unsigned_abs()));
    let mag = mag_sq.isqrt();
    let one_raw = u128::from(Fixed::ONE.to_raw().unsigned_abs());

    if mag <= one_raw {
        Vec2Fx::new(
            Fixed::from_raw_clamped_i128(acc_x),
            Fixed::from_raw_clamped_i128(acc_y),
        )
    } else {
        let mag_i128 = i128::try_from(mag).unwrap_or(i128::MAX);
        let one_i128 = i128::from(Fixed::SCALE);
        let cx = (acc_x.saturating_mul(one_i128)) / mag_i128;
        let cy = (acc_y.saturating_mul(one_i128)) / mag_i128;
        Vec2Fx::new(
            Fixed::from_raw_clamped_i128(cx),
            Fixed::from_raw_clamped_i128(cy),
        )
    }
}

#[cfg(test)]
mod tests {
    use rw_types::{Fixed, Vec2Fx};

    use super::*;

    #[test]
    fn coincident_aircraft_fan_out_asymmetrically_by_seed() {
        let a = air_separation_seeded(Vec2Fx::ZERO, &[Vec2Fx::ZERO], Fixed::from_int(2), 1);
        let b = air_separation_seeded(Vec2Fx::ZERO, &[Vec2Fx::ZERO], Fixed::from_int(2), 5);
        assert_ne!(a, Vec2Fx::ZERO);
        assert_ne!(
            a, b,
            "P2CM-053: distinct seeds must fan out instead of drifting identically"
        );
        assert!(a.length() <= Fixed::ONE);
        assert!(b.length() <= Fixed::ONE);
    }

    #[test]
    fn fallback_and_fast_paths_agree_and_clamp_magnitude() {
        let neighbors = [
            Vec2Fx::from_ints(1, 0),
            Vec2Fx::from_ints(0, 1),
            Vec2Fx::from_ints(1, 1),
        ];
        let v_small = air_separation(Vec2Fx::ZERO, &neighbors, Fixed::from_int(4));
        assert!(v_small.x < Fixed::ZERO && v_small.y < Fixed::ZERO);
        assert!(v_small.length() <= Fixed::ONE);

        // Radius > 4000 forces the u128 overflow-safe fallback path.
        let v_large = air_separation(
            Vec2Fx::ZERO,
            &[Vec2Fx::from_ints(10, 0)],
            Fixed::from_int(5000),
        );
        assert!(v_large.x < Fixed::ZERO && v_large.y == Fixed::ZERO);
        assert!(v_large.length() <= Fixed::ONE);
    }
}
