//! Binary32 pixel coordinates and signed angular sectors shared by moving
//! hulls, contact impulses and ground fire.

use rw_types::{AngleFx, Fixed, Vec2Fx};

/// Inline IEEE-754 bit-exact round-half-away-from-zero (`PERF-3`), avoiding out-of-line
/// `roundf` / `truncf` library calls on x86-64 baseline targets.
#[inline(always)]
#[expect(
    clippy::inline_always,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "|x| < 2^23 fits losslessly in i32 and maps back identically to binary32"
)]
pub(crate) fn round_f32(x: f32) -> f32 {
    if x.abs() < 8_388_608.0_f32 {
        (((x + f32::from_bits(0x3eff_ffff).copysign(x)) as i32) as f32).copysign(x)
    } else {
        x
    }
}

/// Inline IEEE-754 bit-exact `x.round() as i32` (`PERF-3`), matching saturating float-to-int
/// conversion across all finite, subnormal, `±Inf`, and `NaN` inputs with zero `roundf` calls.
#[inline(always)]
#[expect(
    clippy::inline_always,
    clippy::cast_possible_truncation,
    reason = "saturating float-to-i32 conversion matches `x.round() as i32` for all f32 values"
)]
pub(crate) fn round_to_i32(x: f32) -> i32 {
    if x.abs() < 8_388_608.0_f32 {
        (x + f32::from_bits(0x3eff_ffff).copysign(x)) as i32
    } else {
        x as i32
    }
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "pixel physics rounds each axis to binary32"
)]
pub(crate) fn scalar(v: Fixed) -> f32 {
    v.to_raw() as f32 / Fixed::SCALE as f32
}

#[inline]
pub(crate) fn pixels(v: Fixed) -> f32 {
    scalar(v) * 20.0
}

/// High-precision `const fn` `(sin, cos)` over `[0, 2*pi]` using 3-part Cody-Waite reduction
/// and degree-17/16 Maclaurin series (accurate to ~53 bits so narrowing to `f32` matches
/// `libm::sincos` bit-for-bit across all 8,192 bins; verified by unit test).
#[expect(
    clippy::cast_possible_truncation,
    reason = "quadrant index for x in [0, 2*pi] lies in 0..=4"
)]
const fn const_sincos_f64(radians: f64) -> (f64, f64) {
    // Exact 3-part IEEE-754 split of pi/2 (33 + 33 + 53 = 119 bits of precision).
    const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
    const PIO2_2: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
    const PIO2_3: f64 = f64::from_bits(0x3ba3_198a_2e03_7073);

    let quad = (radians / std::f64::consts::FRAC_PI_2 + 0.5_f64) as i32;
    let qf = quad as f64;
    let rem = ((radians - qf * PIO2_1) - qf * PIO2_2) - qf * PIO2_3;
    let r2 = rem * rem;

    // Horner evaluation of sin(rem) / rem up to rem^17 / 17! (tail < 1e-19 for |rem| <= pi/4).
    let sin_r = rem
        * (1.0_f64
            + r2 * (-1.0_f64 / 6.0_f64
                + r2 * (1.0_f64 / 120.0_f64
                    + r2 * (-1.0_f64 / 5_040.0_f64
                        + r2 * (1.0_f64 / 362_880.0_f64
                            + r2 * (-1.0_f64 / 39_916_800.0_f64
                                + r2 * (1.0_f64 / 6_227_020_800.0_f64
                                    + r2 * (-1.0_f64 / 1_307_674_368_000.0_f64
                                        + r2 * (1.0_f64 / 355_687_428_096_000.0_f64)))))))));

    // Horner evaluation of cos(rem) up to rem^16 / 16! (tail < 2e-18 for |rem| <= pi/4).
    let cos_r = 1.0_f64
        + r2 * (-0.5_f64
            + r2 * (1.0_f64 / 24.0_f64
                + r2 * (-1.0_f64 / 720.0_f64
                    + r2 * (1.0_f64 / 40_320.0_f64
                        + r2 * (-1.0_f64 / 3_628_800.0_f64
                            + r2 * (1.0_f64 / 479_001_600.0_f64
                                + r2 * (-1.0_f64 / 87_178_291_200.0_f64
                                    + r2 * (1.0_f64 / 20_922_789_888_000.0_f64))))))));

    match quad & 3 {
        0 => (sin_r, cos_r),
        1 => (cos_r, -sin_r),
        2 => (-sin_r, -cos_r),
        _ => (-cos_r, sin_r),
    }
}

/// High-precision `const fn` `atan(t)` over `[0, 1]` using exact reduction around `1.0`
/// (accurate to ~53 bits so narrowing to `f32` matches `libm::atan` bit-for-bit across all
/// 1,025 octant bins; verified by unit test).
const fn const_atan_unit_f64(t: f64) -> f64 {
    let (base, u) = if t > 0.4375_f64 {
        (std::f64::consts::FRAC_PI_4, (t - 1.0_f64) / (t + 1.0_f64))
    } else {
        (0.0_f64, t)
    };
    let u2 = u * u;
    let mut sum = 0.0_f64;
    let mut k = 25_u32;
    loop {
        let denom = (2 * k + 1) as f64;
        let term = if k.is_multiple_of(2) {
            1.0_f64 / denom
        } else {
            -1.0_f64 / denom
        };
        sum = term + u2 * sum;
        if k == 0 {
            break;
        }
        k -= 1;
    }
    base + u * sum
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::large_stack_arrays,
    reason = "compile-time const fn initializes static .rodata LUT identically to libm"
)]
const fn build_direction_lut() -> [[f32; 2]; 8192] {
    let mut lut = [[0.0_f32; 2]; 8192];
    let mut bin = 0_usize;
    while bin < 8192 {
        let bin_f = bin as f32;
        let radians = (bin_f + 0.5_f32) / 8192.0_f32 * std::f32::consts::TAU;
        let (sin, cos) = const_sincos_f64(radians as f64);
        lut[bin] = [cos as f32, sin as f32];
        bin += 1;
    }
    lut
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "compile-time LUT rounds each octant entry to binary32 identically to libm"
)]
const fn build_octant_lut() -> [f32; 1025] {
    let mut lut = [0.0_f32; 1025];
    let mut index = 0_usize;
    while index < 1025 {
        let slope = (index as f64) / 1024.0_f64;
        lut[index] = (const_atan_unit_f64(slope) * (std::f32::consts::PI as f64)
            / std::f64::consts::PI) as f32;
        index += 1;
    }
    lut
}

/// Compile-time precomputed midpoints of all 8,192 signed turns (`cos`, `sin`), eliminating
/// runtime `LazyLock` atomic loads on every direction lookup (`PERF-4`).
static DIRECTION_LUT: [[f32; 2]; 8192] = build_direction_lut();

/// Sample the midpoint of a signed 1/8192 turn. Use the same software
/// trig implementation on all peers, independent of the host math library.
#[inline]
#[expect(
    clippy::cast_sign_loss,
    reason = "two's-complement bitmask modulo 8192 equals rem_euclid(8192) for all i32"
)]
pub(crate) fn direction(index: i32) -> [f32; 2] {
    DIRECTION_LUT[(index as usize) & 8191]
}

// The slope is rounded to the nearest 1/1024 before lookup. Build the
// first octant at compile time, rounding the scaled radians before reflecting them (`PERF-4`).
static OCTANT: [f32; 1025] = build_octant_lut();

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "truncate signed angular samples toward zero"
)]
pub(crate) fn direction_deg(degrees: f32) -> [f32; 2] {
    direction((degrees * 22.755_556_f32) as i32)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "absolute slope lies between zero and one inclusive"
)]
pub(crate) fn bearing_degrees(dx: f32, dy: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    let (x, y) = (dx.abs(), dy.abs());
    let major = x.max(y);
    if major == 0.0 {
        return 0.0;
    }
    let slope = 1024.0 * x.min(y) / major;
    let a = OCTANT[(f64::from(slope) + 0.5) as usize];
    let radians = match (dx >= 0.0, dy >= 0.0, x >= y) {
        (true, true, true) => a,
        (true, true, false) => FRAC_PI_2 - a,
        (true, false, true) => -a,
        (true, false, false) => a - FRAC_PI_2,
        (false, true, true) => PI - a,
        (false, true, false) => a + FRAC_PI_2,
        (false, false, true) => a - PI,
        (false, false, false) => -FRAC_PI_2 - a,
    };
    radians * 57.295_78
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "truncate signed angular samples toward zero"
)]
pub(crate) fn bearing(dx: f32, dy: f32) -> i32 {
    (bearing_degrees(dx, dy) * (8192.0 / 360.0)) as i32
}

/// Preserve the three low bits for turning, truncating before wrapping so
/// signed division by eight selects exactly the same sector as pixel flight.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "one signed turn wraps modulo 65536 into the angle word identically to rem_euclid(65536)"
)]
pub(crate) fn heading_bin(degrees: f32) -> AngleFx {
    let raw = (degrees * (65_536.0 / 360.0)) as i32;
    AngleFx::from_raw(raw as u16)
}

#[inline]
pub(crate) fn fixed(value: f32) -> Fixed {
    Fixed::from_raw(round_to_i32(value * 65_536.0))
}

#[inline]
pub(crate) fn tiles(px: f32) -> Fixed {
    fixed(px / 20.0)
}

#[inline]
pub(crate) fn heading_degrees(delta: Vec2Fx) -> f32 {
    bearing_degrees(pixels(delta.x), pixels(delta.y))
}

#[inline]
pub(crate) fn heading(delta: Vec2Fx) -> AngleFx {
    heading_bin(heading_degrees(delta))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "test verifies saturating f32-to-i32 rounding parity against stdlib f32::round"
    )]
    fn perf3_round_f32_and_round_to_i32_match_stdlib_round_bit_for_bit() {
        let edges: [f32; 34] = [
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x3eff_fffe),
            f32::from_bits(0x3eff_ffff),
            -f32::from_bits(0x3eff_ffff),
            0.5,
            -0.5,
            f32::from_bits(0x3f00_0001),
            -f32::from_bits(0x3f00_0001),
            1.0,
            -1.0,
            f32::from_bits(0x3fbf_ffff),
            -f32::from_bits(0x3fbf_ffff),
            1.5,
            -1.5,
            2.5,
            -2.5,
            3.5,
            -3.5,
            4_194_304.0,
            4_194_304.5,
            4_194_305.0,
            -4_194_304.5,
            8_388_607.5,
            -8_388_607.5,
            8_388_608.0,
            -8_388_608.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for x in edges {
            let expected_f = x.round();
            let actual_f = round_f32(x);
            if expected_f.is_nan() {
                assert!(actual_f.is_nan(), "NaN must remain NaN");
            } else {
                assert_eq!(
                    actual_f.to_bits(),
                    expected_f.to_bits(),
                    "round_f32 mismatch at x={x:?} (bits=0x{:08x})",
                    x.to_bits()
                );
            }
            assert_eq!(
                round_to_i32(x),
                expected_f as i32,
                "round_to_i32 mismatch at x={x:?} (bits=0x{:08x})",
                x.to_bits()
            );
        }

        // Sweep every half-integer boundary across several exponent buckets and sub-ULP neighbors.
        for exp in -2_i32..=23 {
            let base = 2.0_f32.powi(exp);
            for offset in [-2_i32, -1, 0, 1, 2] {
                for sign in [1.0_f32, -1.0_f32] {
                    let bits = base.to_bits().wrapping_add_signed(offset);
                    let x = f32::from_bits(bits) * sign;
                    let expected_f = x.round();
                    assert_eq!(
                        round_f32(x).to_bits(),
                        expected_f.to_bits(),
                        "round_f32 mismatch at exp={exp} offset={offset} x={x:?}"
                    );
                    assert_eq!(
                        round_to_i32(x),
                        expected_f as i32,
                        "round_to_i32 mismatch at exp={exp} offset={offset} x={x:?}"
                    );
                }
            }
        }
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "test checks exact narrowing from libm f64 results to binary32 LUT entries"
    )]
    fn perf4_const_direction_and_octant_luts_match_libm_bit_for_bit() {
        for (bin, &actual) in DIRECTION_LUT.iter().enumerate() {
            let bin_f = f32::from(u16::try_from(bin).unwrap_or_default());
            let radians = (bin_f + 0.5_f32) / 8192.0_f32 * std::f32::consts::TAU;
            let (sin, cos) = libm::sincos(f64::from(radians));
            let expected = [cos as f32, sin as f32];
            assert_eq!(
                [actual[0].to_bits(), actual[1].to_bits()],
                [expected[0].to_bits(), expected[1].to_bits()],
                "DIRECTION_LUT mismatch at bin={bin}"
            );
        }
        for (index, &actual) in OCTANT.iter().enumerate() {
            let slope = f64::from(u16::try_from(index).unwrap_or_default()) / 1024.0_f64;
            let expected =
                (libm::atan(slope) * f64::from(std::f32::consts::PI) / std::f64::consts::PI) as f32;
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "OCTANT mismatch at index={index}"
            );
        }
    }
}
