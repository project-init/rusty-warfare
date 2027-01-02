//! Pure-integer 60 Hz fixed-point simulation math (`Q16.16`).
//!
//! Zero floating-point instructions are used in any [`Fixed`], [`AngleFx`],
//! [`Vec2Fx`], [`TilePos`], or [`RectFx`] arithmetic or geometric operation.
//! Display/render conversion helpers ([`Fixed::to_f32`], [`Fixed::to_f64`])
//! exist exclusively for the client renderer and telemetry export.

use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use serde::{Deserialize, Serialize};

use crate::lut::{ATAN_LUT, SIN_LUT};

/// Fixed deterministic simulation tick rate in Hertz (`60 Hz`, `16.67 ms` step).
///
/// The client interpolates visual transforms smoothly to `144 Hz+` between ticks.
pub const SIM_TICK_HZ: u32 = 60;

/// Nominal duration of one simulation tick in microseconds (`16_667 us`).
pub const SIM_TICK_US: u64 = 1_000_000 / SIM_TICK_HZ as u64;

/// Fixed-point delta time per simulation tick (`1 / 60` in Q16.16 = `1092`).
pub const SIM_DT_FX: Fixed = Fixed::from_raw(Fixed::SCALE / 60);

/// Signed `Q16.16` fixed-point number (`16` integer bits, `16` fractional bits).
///
/// Range: `[-32768.0, 32767.99998474121]`, resolution `1 / 65_536`.
/// All arithmetic uses wider `i64`/`i128` intermediates and saturates cleanly
/// at `[Fixed::MIN, Fixed::MAX]` to prevent overflow panics or wraparound.
#[derive(Copy, Clone, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Fixed(i32);

impl Fixed {
    /// Number of fractional bits.
    pub const FRAC_BITS: u32 = 16;
    /// Raw scale factor (`65_536`).
    pub const SCALE: i32 = 1 << Self::FRAC_BITS;

    /// `0.0`
    pub const ZERO: Self = Self(0);
    /// Smallest positive representable step (`1 / 65_536`).
    pub const EPSILON: Self = Self(1);
    /// `0.5`
    pub const HALF: Self = Self(Self::SCALE / 2);
    /// `1.0`
    pub const ONE: Self = Self(Self::SCALE);
    /// `-1.0`
    pub const NEG_ONE: Self = Self(-Self::SCALE);
    /// `2.0`
    pub const TWO: Self = Self(Self::SCALE * 2);
    /// Minimum representable value (`-32768.0`).
    pub const MIN: Self = Self(i32::MIN);
    /// Maximum representable value (`32767.99998474121`).
    pub const MAX: Self = Self(i32::MAX);
    /// `pi` (`205_887 / 65_536`).
    pub const PI: Self = Self(205_887);
    /// `2 * pi` (`411_775 / 65_536`).
    pub const TAU: Self = Self(411_775);
    /// `pi / 2` (`102_944 / 65_536`).
    pub const FRAC_PI_2: Self = Self(102_944);
    /// `sqrt(2)` (`92_682 / 65_536`).
    pub const SQRT_2: Self = Self(92_682);

    /// Constructs a [`Fixed`] directly from raw `Q16.16` bits.
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    /// Returns the underlying raw `Q16.16` integer representation.
    #[must_use]
    pub const fn to_raw(self) -> i32 {
        self.0
    }

    /// Constructs a [`Fixed`] from a signed `16`-bit integer (lossless).
    #[must_use]
    pub const fn from_int(value: i16) -> Self {
        Self((value as i32) << Self::FRAC_BITS)
    }

    /// Constructs a [`Fixed`] from an `i32`, saturating into `[Fixed::MIN, Fixed::MAX]`.
    #[must_use]
    pub const fn from_i32_saturating(value: i32) -> Self {
        let shifted = (value as i64) << Self::FRAC_BITS;
        Self::from_raw_clamped_i64(shifted)
    }

    /// Constructs a [`Fixed`] from a rational `numerator / denominator` using pure integer math.
    ///
    /// Returns [`Self::ZERO`] when `denominator == 0`.
    #[must_use]
    pub const fn from_ratio(numerator: i64, denominator: i64) -> Self {
        if denominator == 0 {
            return Self::ZERO;
        }
        let scaled = ((numerator as i128) << Self::FRAC_BITS) / (denominator as i128);
        Self::from_raw_clamped_i128(scaled)
    }

    /// Clamps an `i64` raw value into `i32` range.
    #[must_use]
    pub const fn from_raw_clamped_i64(raw: i64) -> Self {
        if raw > i32::MAX as i64 {
            Self::MAX
        } else if raw < i32::MIN as i64 {
            Self::MIN
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "value is explicitly range-checked"
            )]
            Self(raw as i32)
        }
    }

    /// Clamps an `i128` raw value into `i32` range.
    #[must_use]
    pub const fn from_raw_clamped_i128(raw: i128) -> Self {
        if raw > i32::MAX as i128 {
            Self::MAX
        } else if raw < i32::MIN as i128 {
            Self::MIN
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "value is explicitly range-checked"
            )]
            Self(raw as i32)
        }
    }

    /// Clamps a `u128` non-negative raw value into `i32` range.
    #[must_use]
    pub const fn from_raw_clamped_u128(raw: u128) -> Self {
        if raw > i32::MAX as u128 {
            Self::MAX
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "value is explicitly range-checked"
            )]
            Self(raw as i32)
        }
    }

    /// Floor integer part (`floor(self)`).
    #[must_use]
    pub const fn to_int_floor(self) -> i32 {
        self.0 >> Self::FRAC_BITS
    }

    /// Truncated integer part toward zero.
    #[must_use]
    pub const fn to_int_trunc(self) -> i32 {
        self.0 / Self::SCALE
    }

    /// Nearest integer (half away from zero).
    #[must_use]
    pub const fn to_int_round(self) -> i32 {
        let raw = self.0 as i64;
        let half = (Self::SCALE / 2) as i64;
        let adjusted = if raw >= 0 { raw + half } else { raw - half };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "dividing i32 range by 65536 always fits in i32"
        )]
        ((adjusted / (Self::SCALE as i64)) as i32)
    }

    /// Converts to `f32` for **rendering, UI, or telemetry export ONLY**.
    ///
    /// Never call inside deterministic simulation logic.
    #[must_use]
    pub const fn to_f32(self) -> f32 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "render-only conversion from Q16.16"
        )]
        let v = self.0 as f32 / 65_536.0;
        v
    }

    /// Converts to `f64` for **rendering, UI, or telemetry export ONLY**.
    ///
    /// Never call inside deterministic simulation logic.
    #[must_use]
    pub const fn to_f64(self) -> f64 {
        (self.0 as f64) / 65_536.0
    }

    /// Checked addition returning `None` on overflow.
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        match self.0.checked_add(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Checked subtraction returning `None` on overflow.
    #[must_use]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        match self.0.checked_sub(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Checked `Q16.16` multiplication using `i128` intermediates.
    #[must_use]
    pub const fn checked_mul(self, rhs: Self) -> Option<Self> {
        let prod = ((self.0 as i128) * (rhs.0 as i128)) >> Self::FRAC_BITS;
        if prod > i32::MAX as i128 || prod < i32::MIN as i128 {
            None
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "value is explicitly range-checked"
            )]
            Some(Self(prod as i32))
        }
    }

    /// Checked `Q16.16` division using `i128` intermediates.
    #[must_use]
    pub const fn checked_div(self, rhs: Self) -> Option<Self> {
        if rhs.0 == 0 {
            return None;
        }
        let quot = ((self.0 as i128) << Self::FRAC_BITS) / (rhs.0 as i128);
        if quot > i32::MAX as i128 || quot < i32::MIN as i128 {
            None
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "value is explicitly range-checked"
            )]
            Some(Self(quot as i32))
        }
    }

    /// Saturating addition.
    #[must_use]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }

    /// Saturating subtraction.
    #[must_use]
    pub const fn saturating_sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }

    /// Saturating `Q16.16` multiplication using `i128` intermediates.
    #[must_use]
    pub const fn saturating_mul(self, rhs: Self) -> Self {
        let prod = ((self.0 as i128) * (rhs.0 as i128)) >> Self::FRAC_BITS;
        Self::from_raw_clamped_i128(prod)
    }

    /// Saturating `Q16.16` division using `i128` intermediates.
    ///
    /// Dividing by zero saturates to `MAX` (positive numerator), `MIN` (negative), or `ZERO`.
    #[must_use]
    pub const fn saturating_div(self, rhs: Self) -> Self {
        if rhs.0 == 0 {
            return if self.0 > 0 {
                Self::MAX
            } else if self.0 < 0 {
                Self::MIN
            } else {
                Self::ZERO
            };
        }
        let quot = ((self.0 as i128) << Self::FRAC_BITS) / (rhs.0 as i128);
        Self::from_raw_clamped_i128(quot)
    }

    /// Saturating negation (`-Fixed::MIN == Fixed::MAX`).
    #[must_use]
    pub const fn saturating_neg(self) -> Self {
        Self(self.0.saturating_neg())
    }

    /// Saturating absolute value (`abs(Fixed::MIN) == Fixed::MAX`).
    #[must_use]
    pub const fn saturating_abs(self) -> Self {
        Self(self.0.saturating_abs())
    }

    /// Exact integer square root in `Q16.16` using `u128::isqrt`.
    ///
    /// Returns [`Self::ZERO`] for non-positive inputs.
    #[must_use]
    pub const fn sqrt(self) -> Self {
        if self.0 <= 0 {
            return Self::ZERO;
        }
        let shifted = (self.0.unsigned_abs() as u128) << Self::FRAC_BITS;
        Self::from_raw_clamped_u128(shifted.isqrt())
    }

    /// Computes `(self * mul) / div` with full `i128` intermediate precision.
    #[must_use]
    pub const fn mul_div(self, mul: Self, div: Self) -> Self {
        if div.0 == 0 {
            return Self::ZERO;
        }
        let num = (self.0 as i128) * (mul.0 as i128);
        Self::from_raw_clamped_i128(num / (div.0 as i128))
    }

    /// Linear interpolation `self + (other - self) * t` using `i128` intermediates.
    ///
    /// Immune to `i64` overflow even at extreme endpoints (`Fixed::MIN`, `Fixed::MAX`).
    #[must_use]
    pub const fn lerp(self, other: Self, t: Self) -> Self {
        let a = self.0 as i128;
        let b = other.0 as i128;
        let diff = b - a;
        let step = (diff * (t.0 as i128)) >> Self::FRAC_BITS;
        Self::from_raw_clamped_i128(a + step)
    }

    /// Clamps `self` into `[min_val, max_val]`.
    #[must_use]
    pub const fn clamp(self, min_val: Self, max_val: Self) -> Self {
        if self.0 < min_val.0 {
            min_val
        } else if self.0 > max_val.0 {
            max_val
        } else {
            self
        }
    }

    /// Returns the sign of `self` (`-1.0`, `0.0`, or `1.0`).
    #[must_use]
    pub const fn signum(self) -> Self {
        if self.0 > 0 {
            Self::ONE
        } else if self.0 < 0 {
            Self::NEG_ONE
        } else {
            Self::ZERO
        }
    }
}

impl fmt::Debug for Fixed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fixed({:.4} [raw={}])", self.to_f64(), self.0)
    }
}

impl fmt::Display for Fixed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.4}", self.to_f64())
    }
}

impl Add for Fixed {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        self.saturating_add(rhs)
    }
}

impl Sub for Fixed {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        self.saturating_sub(rhs)
    }
}

impl Mul for Fixed {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self::Output {
        self.saturating_mul(rhs)
    }
}

impl Div for Fixed {
    type Output = Self;
    fn div(self, rhs: Self) -> Self::Output {
        self.saturating_div(rhs)
    }
}

impl Neg for Fixed {
    type Output = Self;
    fn neg(self) -> Self::Output {
        self.saturating_neg()
    }
}

impl AddAssign for Fixed {
    fn add_assign(&mut self, rhs: Self) {
        *self = self.saturating_add(rhs);
    }
}

impl SubAssign for Fixed {
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.saturating_sub(rhs);
    }
}

impl MulAssign for Fixed {
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.saturating_mul(rhs);
    }
}

impl DivAssign for Fixed {
    fn div_assign(&mut self, rhs: Self) {
        *self = self.saturating_div(rhs);
    }
}

/// Binary angle measuring `[0, 2*pi)` across `u16` (`0..65_536`).
///
/// Wraps naturally modulo `2^16`:
/// - `0` = `0°` (`+X`)
/// - `16_384` = `90°` (`+Y`)
/// - `32_768` = `180°` (`-X`)
/// - `49_152` = `270°` (`-Y`)
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct AngleFx(u16);

impl AngleFx {
    /// `0°`
    pub const ZERO: Self = Self(0);
    /// `45°`
    pub const EIGHTH_TURN: Self = Self(8_192);
    /// `90°`
    pub const QUARTER_TURN: Self = Self(16_384);
    /// `180°`
    pub const HALF_TURN: Self = Self(32_768);
    /// `270°`
    pub const THREE_QUARTER_TURN: Self = Self(49_152);

    /// Constructs an [`AngleFx`] from raw `u16` binary-angle units.
    #[must_use]
    pub const fn from_raw(raw: u16) -> Self {
        Self(raw)
    }

    /// Returns the raw `u16` binary-angle representation.
    #[must_use]
    pub const fn to_raw(self) -> u16 {
        self.0
    }

    /// Constructs an [`AngleFx`] from whole degrees using pure integer math.
    #[must_use]
    pub const fn from_degrees_int(deg: i32) -> Self {
        let wrapped = deg.rem_euclid(360).unsigned_abs();
        let raw = ((wrapped as u64) * 65_536 + 180) / 360;
        Self((raw & 0xFFFF) as u16)
    }

    /// Computes `sin(self)` via linear interpolation of the `1024`-entry [`SIN_LUT`].
    #[must_use]
    pub const fn sin(self) -> Fixed {
        let idx = (self.0 >> 6) as usize;
        let next = (idx + 1) & 1023;
        let frac = (self.0 & 63) as i64;
        let a = SIN_LUT[idx] as i64;
        let b = SIN_LUT[next] as i64;
        let interp = a + (((b - a) * frac) >> 6);
        Fixed::from_raw_clamped_i64(interp)
    }

    /// Computes `cos(self) = sin(self + 90°)`.
    #[must_use]
    pub const fn cos(self) -> Fixed {
        Self(self.0.wrapping_add(Self::QUARTER_TURN.0)).sin()
    }

    /// Pure-integer `atan2(y, x)` using octant reduction and the `257`-entry [`ATAN_LUT`].
    ///
    /// Handles `Fixed::MIN` without overflow. Returns [`Self::ZERO`] for `(0, 0)`.
    #[must_use]
    pub const fn atan2(y: Fixed, x: Fixed) -> Self {
        let xr = x.to_raw();
        let yr = y.to_raw();
        if xr == 0 && yr == 0 {
            return Self::ZERO;
        }
        if yr == 0 {
            return if xr > 0 { Self::ZERO } else { Self::HALF_TURN };
        }
        if xr == 0 {
            return if yr > 0 {
                Self::QUARTER_TURN
            } else {
                Self::THREE_QUARTER_TURN
            };
        }

        let ax = xr.unsigned_abs();
        let ay = yr.unsigned_abs();
        let (min_v, max_v, swapped) = if ay <= ax {
            (ay, ax, false)
        } else {
            (ax, ay, true)
        };

        // scaled ratio in [0..=65_536] where 256 == 1 step in ATAN_LUT
        let scaled = ((min_v as u128) << 16) / (max_v as u128);
        let idx = (scaled >> 8) as usize;
        let frac = scaled & 255;

        let a = ATAN_LUT[idx] as u128;
        let b = if idx < 256 {
            ATAN_LUT[idx + 1] as u128
        } else {
            a
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "interpolated value is in [0..=8192]"
        )]
        let octant_angle = (a + (((b - a) * frac) >> 8)) as u16;

        let first_quadrant = if swapped {
            Self::QUARTER_TURN.0 - octant_angle
        } else {
            octant_angle
        };

        let raw = match (xr >= 0, yr >= 0) {
            (true, true) => first_quadrant,
            (false, true) => Self::HALF_TURN.0.wrapping_sub(first_quadrant),
            (false, false) => Self::HALF_TURN.0.wrapping_add(first_quadrant),
            (true, false) => 0_u16.wrapping_sub(first_quadrant),
        };
        Self(raw)
    }

    /// Shortest signed angular delta from `self` to `target` in `[-32768, 32767]`.
    #[must_use]
    pub const fn shortest_delta(self, target: Self) -> i16 {
        let diff = target.0.wrapping_sub(self.0);
        i16::from_le_bytes(diff.to_le_bytes())
    }

    /// Advances `self` toward `target` by at most `max_step` binary-angle units.
    #[must_use]
    pub const fn step_toward(self, target: Self, max_step: u16) -> Self {
        let delta = self.shortest_delta(target);
        let mag = delta.unsigned_abs();
        if mag <= max_step {
            target
        } else if delta >= 0 {
            Self(self.0.wrapping_add(max_step))
        } else {
            Self(self.0.wrapping_sub(max_step))
        }
    }

    /// Unit direction vector `(cos(self), sin(self))`.
    #[must_use]
    pub const fn to_unit_vec(self) -> Vec2Fx {
        Vec2Fx::new(self.cos(), self.sin())
    }

    /// Wrapping addition of raw angle offset.
    #[must_use]
    pub const fn wrapping_add(self, rhs: u16) -> Self {
        Self(self.0.wrapping_add(rhs))
    }

    /// Wrapping subtraction of raw angle offset.
    #[must_use]
    pub const fn wrapping_sub(self, rhs: u16) -> Self {
        Self(self.0.wrapping_sub(rhs))
    }

    /// Converts to radians as `f32` for **rendering/UI ONLY**.
    #[must_use]
    pub fn to_radians_f32(self) -> f32 {
        f32::from(self.0) * (core::f32::consts::TAU / 65_536.0)
    }
}

/// Deterministic `2D` fixed-point vector in world space.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Vec2Fx {
    /// Horizontal world coordinate.
    pub x: Fixed,
    /// Vertical world coordinate.
    pub y: Fixed,
}

impl Vec2Fx {
    /// `(0, 0)`
    pub const ZERO: Self = Self::new(Fixed::ZERO, Fixed::ZERO);
    /// `(1, 1)`
    pub const ONE: Self = Self::new(Fixed::ONE, Fixed::ONE);
    /// `(1, 0)`
    pub const UNIT_X: Self = Self::new(Fixed::ONE, Fixed::ZERO);
    /// `(0, 1)`
    pub const UNIT_Y: Self = Self::new(Fixed::ZERO, Fixed::ONE);

    /// Constructs a new `2D` fixed-point vector.
    #[must_use]
    pub const fn new(x: Fixed, y: Fixed) -> Self {
        Self { x, y }
    }

    /// Constructs a `Vec2Fx` from integer coordinates.
    #[must_use]
    pub const fn from_ints(x: i16, y: i16) -> Self {
        Self::new(Fixed::from_int(x), Fixed::from_int(y))
    }

    /// Unit vector pointing along `angle`.
    #[must_use]
    pub const fn from_angle(angle: AngleFx) -> Self {
        angle.to_unit_vec()
    }

    /// Dot product using `i128` intermediates (no `i64` overflow even on `Fixed::MIN`).
    #[must_use]
    pub const fn dot(self, rhs: Self) -> Fixed {
        let prod = (self.x.to_raw() as i128) * (rhs.x.to_raw() as i128)
            + (self.y.to_raw() as i128) * (rhs.y.to_raw() as i128);
        Fixed::from_raw_clamped_i128(prod >> Fixed::FRAC_BITS)
    }

    /// `2D` scalar cross product `self.x * rhs.y - self.y * rhs.x` using `i128` intermediates.
    ///
    /// Immune to `i64` overflow even on `Fixed::MIN`.
    #[must_use]
    pub const fn cross(self, rhs: Self) -> Fixed {
        let prod = (self.x.to_raw() as i128) * (rhs.y.to_raw() as i128)
            - (self.y.to_raw() as i128) * (rhs.x.to_raw() as i128);
        Fixed::from_raw_clamped_i128(prod >> Fixed::FRAC_BITS)
    }

    /// Componentwise linear interpolation using `i128` intermediates.
    #[must_use]
    pub const fn lerp(self, other: Self, t: Fixed) -> Self {
        Self::new(self.x.lerp(other.x, t), self.y.lerp(other.y, t))
    }

    /// Exact squared length in raw `Q32.32` units (`x_raw^2 + y_raw^2`).
    #[must_use]
    pub const fn length_sq_raw(self) -> u128 {
        let x = self.x.to_raw().unsigned_abs() as u128;
        let y = self.y.to_raw().unsigned_abs() as u128;
        x * x + y * y
    }

    /// Exact Euclidean length in raw `Q16.16` units via `u128::isqrt`.
    ///
    /// Preserves true magnitude up to `~46_340.95` even when `length > Fixed::MAX`.
    #[must_use]
    pub const fn length_raw_u128(self) -> u128 {
        self.length_sq_raw().isqrt()
    }

    /// Euclidean length saturated to `Fixed::MAX`.
    #[must_use]
    pub const fn length(self) -> Fixed {
        Fixed::from_raw_clamped_u128(self.length_raw_u128())
    }

    /// Exact distance between `self` and `other` using `i128`/`u128::isqrt`.
    #[must_use]
    pub const fn distance(self, other: Self) -> Fixed {
        let dx = (self.x.to_raw() as i128 - other.x.to_raw() as i128).unsigned_abs();
        let dy = (self.y.to_raw() as i128 - other.y.to_raw() as i128).unsigned_abs();
        Fixed::from_raw_clamped_u128((dx * dx + dy * dy).isqrt())
    }

    /// Exact squared distance in raw `Q32.32` units (useful for zero-sqrt range comparisons).
    #[must_use]
    pub const fn distance_sq_raw(self, other: Self) -> u128 {
        let dx = (self.x.to_raw() as i128 - other.x.to_raw() as i128).unsigned_abs();
        let dy = (self.y.to_raw() as i128 - other.y.to_raw() as i128).unsigned_abs();
        dx * dx + dy * dy
    }

    /// Clamps the vector's length to `max_len` using exact `u128::isqrt`.
    ///
    /// Accurately preserves direction and target length even when the input
    /// vector's true magnitude exceeds `Fixed::MAX`.
    #[must_use]
    pub const fn clamp_length(self, max_len: Fixed) -> Self {
        if max_len.to_raw() <= 0 {
            return Self::ZERO;
        }
        let len_raw = self.length_raw_u128();
        let max_raw = max_len.to_raw().unsigned_abs() as u128;
        if len_raw == 0 || len_raw <= max_raw {
            return self;
        }
        #[expect(
            clippy::cast_possible_wrap,
            reason = "len_raw <= sqrt(2) * 2^31 < 2^32, well within positive i128"
        )]
        let len_i128 = len_raw as i128;
        let max_i128 = max_len.to_raw() as i128;
        let nx = ((self.x.to_raw() as i128) * max_i128) / len_i128;
        let ny = ((self.y.to_raw() as i128) * max_i128) / len_i128;
        Self::new(
            Fixed::from_raw_clamped_i128(nx),
            Fixed::from_raw_clamped_i128(ny),
        )
    }

    /// Returns a unit vector in the same direction via exact `u128::isqrt`,
    /// or [`Self::ZERO`] when `self == Self::ZERO`.
    #[must_use]
    pub const fn normalized_or_zero(self) -> Self {
        let square = self.length_sq_raw();
        if square == 0 {
            return Self::ZERO;
        }
        // Keep at least 16 significant magnitude bits even for sub-unit vectors.
        let extra = if square < (1 << (2 * Fixed::FRAC_BITS)) {
            Fixed::FRAC_BITS
        } else {
            0
        };
        let len_raw = (square << (2 * extra)).isqrt();
        #[expect(
            clippy::cast_possible_wrap,
            reason = "len_raw <= sqrt(2) * 2^31 < 2^32, well within positive i128"
        )]
        let len_i128 = len_raw as i128;
        let nx = ((self.x.to_raw() as i128) << (Fixed::FRAC_BITS + extra)) / len_i128;
        let ny = ((self.y.to_raw() as i128) << (Fixed::FRAC_BITS + extra)) / len_i128;
        Self::new(
            Fixed::from_raw_clamped_i128(nx),
            Fixed::from_raw_clamped_i128(ny),
        )
    }

    /// Scales both components by a [`Fixed`] scalar.
    #[must_use]
    pub const fn scale(self, scalar: Fixed) -> Self {
        Self::new(self.x.saturating_mul(scalar), self.y.saturating_mul(scalar))
    }

    /// Perpendicular vector rotated `+90°` (`(-y, x)`).
    #[must_use]
    pub const fn perp(self) -> Self {
        Self::new(self.y.saturating_neg(), self.x)
    }

    /// Angle of `self` via [`AngleFx::atan2`].
    #[must_use]
    pub const fn angle(self) -> AngleFx {
        AngleFx::atan2(self.y, self.x)
    }

    /// Converts to `[f32; 2]` for **rendering/UI ONLY**.
    #[must_use]
    pub const fn to_f32_array(self) -> [f32; 2] {
        [self.x.to_f32(), self.y.to_f32()]
    }
}

impl Add for Vec2Fx {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl Sub for Vec2Fx {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl Neg for Vec2Fx {
    type Output = Self;
    fn neg(self) -> Self::Output {
        Self::new(-self.x, -self.y)
    }
}

impl Mul<Fixed> for Vec2Fx {
    type Output = Self;
    fn mul(self, rhs: Fixed) -> Self::Output {
        self.scale(rhs)
    }
}

impl AddAssign for Vec2Fx {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl SubAssign for Vec2Fx {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

/// Discrete integer tile coordinate on the simulation grid.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub struct TilePos {
    /// Tile column index.
    pub x: i32,
    /// Tile row index.
    pub y: i32,
}

impl TilePos {
    /// Origin tile `(0, 0)`.
    pub const ZERO: Self = Self { x: 0, y: 0 };

    /// Creates a new [`TilePos`].
    #[must_use]
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    /// Manhattan (`L1`) distance between two tiles.
    #[must_use]
    pub const fn manhattan_distance(self, other: Self) -> u32 {
        self.x
            .abs_diff(other.x)
            .saturating_add(self.y.abs_diff(other.y))
    }

    /// Chebyshev (`L-infinity`) distance between two tiles.
    #[must_use]
    pub const fn chebyshev_distance(self, other: Self) -> u32 {
        let dx = self.x.abs_diff(other.x);
        let dy = self.y.abs_diff(other.y);
        if dx > dy { dx } else { dy }
    }

    /// Converts this tile to the world-space center of a tile with width `tile_size`.
    #[must_use]
    pub const fn to_world_center(self, tile_size: Fixed) -> Vec2Fx {
        let half = Fixed::from_raw(tile_size.to_raw() >> 1);
        let wx = Fixed::from_i32_saturating(self.x)
            .saturating_mul(tile_size)
            .saturating_add(half);
        let wy = Fixed::from_i32_saturating(self.y)
            .saturating_mul(tile_size)
            .saturating_add(half);
        Vec2Fx::new(wx, wy)
    }

    /// Maps a world-space point into its containing tile for a positive `tile_size`.
    #[must_use]
    pub const fn from_world(pos: Vec2Fx, tile_size: Fixed) -> Self {
        if tile_size.to_raw() <= 0 {
            return Self::ZERO;
        }
        let tx = pos.x.saturating_div(tile_size).to_int_floor();
        let ty = pos.y.saturating_div(tile_size).to_int_floor();
        Self { x: tx, y: ty }
    }
}

/// Axis-aligned fixed-point bounding rectangle in world space.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct RectFx {
    /// Minimum `(x, y)` corner.
    pub min: Vec2Fx,
    /// Maximum `(x, y)` corner.
    pub max: Vec2Fx,
}

impl RectFx {
    /// Constructs a normalized rectangle from two arbitrary corners.
    #[must_use]
    pub const fn from_corners(a: Vec2Fx, b: Vec2Fx) -> Self {
        let min_x = if a.x.to_raw() <= b.x.to_raw() {
            a.x
        } else {
            b.x
        };
        let max_x = if a.x.to_raw() >= b.x.to_raw() {
            a.x
        } else {
            b.x
        };
        let min_y = if a.y.to_raw() <= b.y.to_raw() {
            a.y
        } else {
            b.y
        };
        let max_y = if a.y.to_raw() >= b.y.to_raw() {
            a.y
        } else {
            b.y
        };
        Self {
            min: Vec2Fx::new(min_x, min_y),
            max: Vec2Fx::new(max_x, max_y),
        }
    }

    /// Constructs a rectangle from a center point and half-extents.
    #[must_use]
    pub const fn from_center_half_extents(center: Vec2Fx, half_extents: Vec2Fx) -> Self {
        let hx = half_extents.x.saturating_abs();
        let hy = half_extents.y.saturating_abs();
        Self {
            min: Vec2Fx::new(center.x.saturating_sub(hx), center.y.saturating_sub(hy)),
            max: Vec2Fx::new(center.x.saturating_add(hx), center.y.saturating_add(hy)),
        }
    }

    /// Width (`max.x - min.x`).
    #[must_use]
    pub const fn width(self) -> Fixed {
        self.max.x.saturating_sub(self.min.x)
    }

    /// Height (`max.y - min.y`).
    #[must_use]
    pub const fn height(self) -> Fixed {
        self.max.y.saturating_sub(self.min.y)
    }

    /// Geometric midpoint computed via `i128` to avoid overflow.
    #[must_use]
    pub const fn center(self) -> Vec2Fx {
        let cx = (self.min.x.to_raw() as i128 + self.max.x.to_raw() as i128) >> 1;
        let cy = (self.min.y.to_raw() as i128 + self.max.y.to_raw() as i128) >> 1;
        Vec2Fx::new(
            Fixed::from_raw_clamped_i128(cx),
            Fixed::from_raw_clamped_i128(cy),
        )
    }

    /// Returns `true` if `point` lies inside or on the boundary of `self`.
    #[must_use]
    pub const fn contains(self, point: Vec2Fx) -> bool {
        point.x.to_raw() >= self.min.x.to_raw()
            && point.x.to_raw() <= self.max.x.to_raw()
            && point.y.to_raw() >= self.min.y.to_raw()
            && point.y.to_raw() <= self.max.y.to_raw()
    }

    /// Returns `true` if `self` overlaps `other` (including touching edges).
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        self.min.x.to_raw() <= other.max.x.to_raw()
            && self.max.x.to_raw() >= other.min.x.to_raw()
            && self.min.y.to_raw() <= other.max.y.to_raw()
            && self.max.y.to_raw() >= other.min.y.to_raw()
    }

    /// Expands all four sides outward by `margin`.
    #[must_use]
    pub const fn expand(self, margin: Fixed) -> Self {
        Self {
            min: Vec2Fx::new(
                self.min.x.saturating_sub(margin),
                self.min.y.saturating_sub(margin),
            ),
            max: Vec2Fx::new(
                self.max.x.saturating_add(margin),
                self.max.y.saturating_add(margin),
            ),
        }
    }
}
