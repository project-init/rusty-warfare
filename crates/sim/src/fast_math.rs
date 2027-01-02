//! Bit-exact `64`-bit integer fast-path math helpers matching `rw_types::Vec2Fx` and `AngleFx`.
//!
//! Every helper produces bit-for-bit identical results to `rw_types` across the full `Q16.16`
//! domain while replacing `u128::isqrt` and software `128`-bit divisions (`__divti3` / `__udivti3`)
//! with native `64`-bit hardware operations and zero-sqrt range comparisons.

use rw_types::{ATAN_LUT, AngleFx, Fixed, Vec2Fx};

/// Bit-exact `64`-bit equivalent of `Fixed::saturating_div` using native `i64` division
/// instead of `i128` software division (`__divti3`).
///
/// Guaranteed never to overflow `i64`: `|(a as i64) << 16| <= 2^47 << i64::MAX`.
#[inline]
#[must_use]
pub const fn fixed_div(a: Fixed, b: Fixed) -> Fixed {
    let ar = a.to_raw();
    let br = b.to_raw();
    if br == 0 {
        return if ar > 0 {
            Fixed::MAX
        } else if ar < 0 {
            Fixed::MIN
        } else {
            Fixed::ZERO
        };
    }
    let quot = ((ar as i64) << Fixed::FRAC_BITS) / (br as i64);
    Fixed::from_raw_clamped_i64(quot)
}

/// Exact squared length in raw `Q32.32` units (`x^2 + y^2`), guaranteed never to overflow `u64`
/// because `|x|, |y| <= 2^31 => x^2 + y^2 <= 2^63 < u64::MAX`.
#[inline]
#[must_use]
pub const fn vec_length_sq_u64(v: Vec2Fx) -> u64 {
    let x = v.x.to_raw().unsigned_abs() as u64;
    let y = v.y.to_raw().unsigned_abs() as u64;
    x * x + y * y
}

/// Bit-exact `u64` floor square root matching `u64::isqrt()` across the entire `u64` domain.
///
/// For `n < 2^52`, `n as f64` is lossless (53-bit IEEE-754 mantissa) and `(n as f64).sqrt()` is
/// accurate to `<= 0.5` ULP (`< 1` integer step), so at most one decrement yields exact
/// `floor(sqrt(n))` using a single hardware `sqrtsd` instruction instead of a software integer
/// division loop.
#[inline(always)]
#[must_use]
#[expect(
    clippy::inline_always,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "guarded n < 2^52 guarantees exact f64 conversion and non-negative integer root < 2^26"
)]
pub(crate) fn fast_isqrt_u64(n: u64) -> u64 {
    if n < (1_u64 << 52) {
        let mut s = (n as f64).sqrt() as u64;
        if s * s > n {
            s -= 1;
        }
        s
    } else {
        n.isqrt()
    }
}

/// Exact Euclidean length in raw `Q16.16` units (`floor(sqrt(x^2 + y^2))`), bit-exact to
/// `Vec2Fx::length_raw_u128`.
#[inline]
#[must_use]
pub fn vec_length_raw_u64(v: Vec2Fx) -> u64 {
    fast_isqrt_u64(vec_length_sq_u64(v))
}

/// Bit-exact `64`-bit equivalent of `Vec2Fx::length`.
#[inline]
#[must_use]
pub fn vec_length(v: Vec2Fx) -> Fixed {
    let r = vec_length_raw_u64(v);
    let max_u64 = i32::MAX as u64;
    if r >= max_u64 {
        Fixed::MAX
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "r < i32::MAX is checked above"
        )]
        Fixed::from_raw(r as i32)
    }
}

/// Exact squared distance in `u64` when both axis deltas fit within `3_037_000_499` (~46,340 tiles).
#[inline]
#[must_use]
pub const fn vec_distance_sq_u64(a: Vec2Fx, b: Vec2Fx) -> Option<u64> {
    let dx = a.x.to_raw().abs_diff(b.x.to_raw());
    let dy = a.y.to_raw().abs_diff(b.y.to_raw());
    if dx <= 3_037_000_499 && dy <= 3_037_000_499 {
        let x = dx as u64;
        let y = dy as u64;
        Some(x * x + y * y)
    } else {
        None
    }
}

/// Bit-exact `64`-bit equivalent of `Vec2Fx::distance` (falling back to `u128` only beyond 46,340 tiles).
#[inline]
#[must_use]
pub fn vec_distance(a: Vec2Fx, b: Vec2Fx) -> Fixed {
    if let Some(d_sq) = vec_distance_sq_u64(a, b) {
        let r = fast_isqrt_u64(d_sq);
        let max_u64 = i32::MAX as u64;
        if r >= max_u64 {
            Fixed::MAX
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "r < i32::MAX is checked above"
            )]
            Fixed::from_raw(r as i32)
        }
    } else {
        a.distance(b)
    }
}

/// Zero-sqrt bit-exact equivalent of `a.distance(b) <= limit`.
///
/// Uses the exact floor-sqrt identity: `floor(sqrt(n)) <= r  <==>  n < (r + 1)^2`.
#[inline]
#[must_use]
pub const fn vec_distance_le(a: Vec2Fx, b: Vec2Fx, limit: Fixed) -> bool {
    let lim_raw = limit.to_raw();
    if lim_raw < 0 {
        return false;
    }
    if lim_raw == i32::MAX {
        return true;
    }
    let r = lim_raw.unsigned_abs();
    let dx = a.x.to_raw().abs_diff(b.x.to_raw());
    let dy = a.y.to_raw().abs_diff(b.y.to_raw());
    if dx > r || dy > r {
        return false;
    }
    let d_sq = (dx as u64) * (dx as u64) + (dy as u64) * (dy as u64);
    let rp1 = (r as u64) + 1;
    d_sq < rp1 * rp1
}

/// Zero-sqrt bit-exact equivalent of `a.distance(b) < limit`.
///
/// Uses the exact floor-sqrt identity: `floor(sqrt(n)) < r  <==>  n < r^2`.
#[inline]
#[must_use]
pub const fn vec_distance_lt(a: Vec2Fx, b: Vec2Fx, limit: Fixed) -> bool {
    let lim_raw = limit.to_raw();
    if lim_raw <= 0 {
        return false;
    }
    let r = lim_raw.unsigned_abs();
    let dx = a.x.to_raw().abs_diff(b.x.to_raw());
    let dy = a.y.to_raw().abs_diff(b.y.to_raw());
    if dx >= r || dy >= r {
        return false;
    }
    let d_sq = (dx as u64) * (dx as u64) + (dy as u64) * (dy as u64);
    let r_u64 = r as u64;
    d_sq < r_u64 * r_u64
}

/// Normalizes `v` given its already-computed exact `len_raw = floor(sqrt(x^2 + y^2)) > 0`.
#[inline]
#[must_use]
pub fn vec_normalized_from_len_u64(v: Vec2Fx, len_raw: u64) -> Vec2Fx {
    if len_raw == 0 {
        return Vec2Fx::ZERO;
    }
    // Below one tile the squared magnitude fits in 32 bits. Use the high
    // half of the word to retain fractional bits through the square root.
    let (magnitude, shift) = if len_raw < (1 << Fixed::FRAC_BITS) {
        let scaled = vec_length_sq_u64(v) << (2 * Fixed::FRAC_BITS);
        (fast_isqrt_u64(scaled), 2 * Fixed::FRAC_BITS)
    } else {
        (len_raw, Fixed::FRAC_BITS)
    };
    #[expect(
        clippy::cast_possible_wrap,
        reason = "len_raw <= sqrt(2) * 2^31 < 2^32, strictly positive in i64"
    )]
    let len_i64 = magnitude as i64;
    let nx = (i64::from(v.x.to_raw()) << shift) / len_i64;
    let ny = (i64::from(v.y.to_raw()) << shift) / len_i64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "|v.x| <= len_raw guarantees |nx|, |ny| <= 65_536"
    )]
    Vec2Fx::new(Fixed::from_raw(nx as i32), Fixed::from_raw(ny as i32))
}

/// Bit-exact `64`-bit equivalent of `Vec2Fx::normalized_or_zero`.
#[inline]
#[must_use]
pub fn vec_normalized_or_zero(v: Vec2Fx) -> Vec2Fx {
    let xr = v.x.to_raw();
    let yr = v.y.to_raw();
    if yr == 0 {
        return match xr.cmp(&0) {
            core::cmp::Ordering::Greater => Vec2Fx::UNIT_X,
            core::cmp::Ordering::Less => Vec2Fx::new(Fixed::NEG_ONE, Fixed::ZERO),
            core::cmp::Ordering::Equal => Vec2Fx::ZERO,
        };
    }
    if xr == 0 {
        return if yr > 0 {
            Vec2Fx::UNIT_Y
        } else {
            Vec2Fx::new(Fixed::ZERO, Fixed::NEG_ONE)
        };
    }
    let len_sq = vec_length_sq_u64(v);
    vec_normalized_from_len_u64(v, fast_isqrt_u64(len_sq))
}

/// Bit-exact `64`-bit equivalent of `Vec2Fx::clamp_length` with zero-sqrt fast path when
/// `v` is already within `max_len`.
#[inline]
#[must_use]
pub fn vec_clamp_length(v: Vec2Fx, max_len: Fixed) -> Vec2Fx {
    let limit_raw = max_len.to_raw();
    if limit_raw <= 0 {
        return Vec2Fx::ZERO;
    }
    let len_sq = vec_length_sq_u64(v);
    if len_sq == 0 {
        return v;
    }
    let bound_u64 = u64::from(limit_raw.unsigned_abs());
    let lim_p1 = bound_u64 + 1;
    // Exact floor-sqrt test: `floor(sqrt(len_sq)) <= bound_u64` iff `len_sq < (bound_u64 + 1)^2`.
    if len_sq < lim_p1 * lim_p1 {
        return v;
    }
    #[expect(
        clippy::cast_possible_wrap,
        reason = "len_raw <= sqrt(2) * 2^31 < 2^32, strictly positive in i64"
    )]
    let len_i64 = fast_isqrt_u64(len_sq) as i64;
    let limit_i64 = i64::from(limit_raw);
    let nx = (i64::from(v.x.to_raw()) * limit_i64) / len_i64;
    let ny = (i64::from(v.y.to_raw()) * limit_i64) / len_i64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "|v.x| <= len_i64 guarantees |nx|, |ny| <= limit_raw <= i32::MAX"
    )]
    Vec2Fx::new(Fixed::from_raw(nx as i32), Fixed::from_raw(ny as i32))
}

/// Bit-exact `64`-bit equivalent of `AngleFx::atan2(y, x)` using native `u64` division
/// instead of `u128` software division (`__udivti3`).
#[inline]
#[must_use]
pub const fn atan2_fx(y: Fixed, x: Fixed) -> AngleFx {
    let xr = x.to_raw();
    let yr = y.to_raw();
    if xr == 0 && yr == 0 {
        return AngleFx::ZERO;
    }
    if yr == 0 {
        return if xr > 0 {
            AngleFx::ZERO
        } else {
            AngleFx::HALF_TURN
        };
    }
    if xr == 0 {
        return if yr > 0 {
            AngleFx::QUARTER_TURN
        } else {
            AngleFx::THREE_QUARTER_TURN
        };
    }

    let ax = xr.unsigned_abs();
    let ay = yr.unsigned_abs();
    let (min_v, max_v, swapped) = if ay <= ax {
        (ay, ax, false)
    } else {
        (ax, ay, true)
    };

    // `min_v <= max_v <= 2^31`, so `(min_v as u64) << 16 <= 2^47 < u64::MAX`.
    let scaled = ((min_v as u64) << 16) / (max_v as u64);
    let idx = (scaled >> 8) as usize;
    let frac = scaled & 255;

    let a = ATAN_LUT[idx] as u64;
    let b = if idx < 256 {
        ATAN_LUT[idx + 1] as u64
    } else {
        a
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "interpolated octant angle lies in [0..=8192]"
    )]
    let octant_angle = (a + (((b - a) * frac) >> 8)) as u16;

    let first_quadrant = if swapped {
        AngleFx::QUARTER_TURN.to_raw() - octant_angle
    } else {
        octant_angle
    };

    let raw = match (xr >= 0, yr >= 0) {
        (true, true) => first_quadrant,
        (false, true) => AngleFx::HALF_TURN.to_raw().wrapping_sub(first_quadrant),
        (false, false) => AngleFx::HALF_TURN.to_raw().wrapping_add(first_quadrant),
        (true, false) => 0_u16.wrapping_sub(first_quadrant),
    };
    AngleFx::from_raw(raw)
}

/// Bit-exact `64`-bit equivalent of `Vec2Fx::angle`.
#[inline]
#[must_use]
pub const fn vec_angle(v: Vec2Fx) -> AngleFx {
    atan2_fx(v.y, v.x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_math_is_bit_identical_to_rw_types_across_extremes() {
        let coords: [i32; 15] = [
            i32::MIN,
            i32::MIN + 1,
            -1_000_000_000,
            -65_536 * 128,
            -65_536,
            -123,
            -1,
            0,
            1,
            123,
            65_536,
            65_536 * 128,
            1_000_000_000,
            i32::MAX - 1,
            i32::MAX,
        ];
        for &x in &coords {
            for &y in &coords {
                let v = Vec2Fx::new(Fixed::from_raw(x), Fixed::from_raw(y));
                assert_eq!(u128::from(vec_length_sq_u64(v)), v.length_sq_raw());
                assert_eq!(u128::from(vec_length_raw_u64(v)), v.length_raw_u128());
                assert_eq!(vec_length(v), v.length());
                assert_eq!(vec_normalized_or_zero(v), v.normalized_or_zero());
                assert_eq!(vec_angle(v), v.angle());
                for &lim in &[
                    i32::MIN,
                    -1,
                    0,
                    1,
                    65_535,
                    65_536,
                    65_536 * 10,
                    i32::MAX - 1,
                    i32::MAX,
                ] {
                    let f = Fixed::from_raw(lim);
                    assert_eq!(vec_clamp_length(v, f), v.clamp_length(f));
                    assert_eq!(
                        fixed_div(Fixed::from_raw(x), f),
                        Fixed::from_raw(x).saturating_div(f)
                    );
                }
            }
        }

        // Test distance & distance_le/lt across wide deltas including saturation boundaries.
        let pts = [
            Vec2Fx::new(Fixed::MIN, Fixed::MIN),
            Vec2Fx::new(Fixed::MIN, Fixed::MAX),
            Vec2Fx::new(Fixed::from_int(-100), Fixed::from_int(50)),
            Vec2Fx::ZERO,
            Vec2Fx::new(Fixed::from_raw(3), Fixed::from_raw(4)),
            Vec2Fx::new(Fixed::from_raw(5), Fixed::from_raw(5)),
            Vec2Fx::new(Fixed::from_int(128), Fixed::from_int(128)),
            Vec2Fx::new(Fixed::MAX, Fixed::MAX),
        ];
        let limits = [
            Fixed::MIN,
            Fixed::from_raw(-1),
            Fixed::ZERO,
            Fixed::from_raw(1),
            Fixed::from_raw(5),
            Fixed::from_raw(7),
            Fixed::ONE,
            Fixed::from_int(10),
            Fixed::from_int(200),
            Fixed::from_raw(i32::MAX - 1),
            Fixed::MAX,
        ];
        for &a in &pts {
            for &b in &pts {
                let d = a.distance(b);
                assert_eq!(vec_distance(a, b), d);
                for &lim in &limits {
                    assert_eq!(vec_distance_le(a, b, lim), d <= lim);
                    assert_eq!(vec_distance_lt(a, b, lim), d < lim);
                }
            }
        }
    }

    #[test]
    fn fast_isqrt_u64_matches_stdlib_isqrt_bit_for_bit() {
        let roots: [u64; 18] = [
            0,
            1,
            2,
            3,
            15,
            255,
            4_096,
            65_535,
            65_536,
            1_000_000,
            16_777_215,
            16_777_216,
            33_554_432,
            67_108_863,
            67_108_864,
            100_000_000,
            u64::from(u32::MAX),
            (1_u64 << 32) - 1,
        ];
        for r in roots {
            let sq = r.saturating_mul(r);
            for n in [
                sq.saturating_sub(2),
                sq.saturating_sub(1),
                sq,
                sq.saturating_add(1),
                sq.saturating_add(2),
            ] {
                assert_eq!(fast_isqrt_u64(n), n.isqrt(), "mismatch at n={n}");
            }
        }
        let boundary = 1_u64 << 52;
        for n in [
            boundary - 2,
            boundary - 1,
            boundary,
            boundary + 1,
            u64::MAX - 1,
            u64::MAX,
        ] {
            assert_eq!(fast_isqrt_u64(n), n.isqrt(), "mismatch at boundary n={n}");
        }
    }
}
