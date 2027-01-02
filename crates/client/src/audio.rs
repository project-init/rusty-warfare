//! Pure-Rust 48 kHz stereo 32-voice real-time polyphonic cyberpunk software audio mixer
//! with cross-platform output backends (`cpal` on Windows/macOS/Linux `--features native-audio`,
//! single persistent streaming `pw-cat`/`paplay`/`aplay` pipe on default Linux, and graceful
//! silent null sink in headless/CI environments).
//!
//! Features:
//! - True 48 kHz stereo real-time polyphonic mixing (`MAX_MIXER_VOICES = 32`)
//! - Soft-`tanh` master limiter (never clips even during 200-unit firefights)
//! - Per-cue cooldown throttling and priority-based voice stealing
//! - Constant-power stereo panning (`play_at_pan`) and world-space distance attenuation
//! - Continuous procedural dark-cyberpunk ambient + adaptive combat-intensity music synthesizer
//! - Live atomic `master_volume`, `sfx_volume`, `music_volume`, and `combat_intensity` control
//! - `#![forbid(unsafe_code)]`, zero per-cue subprocess spawning, `< 25 ms` streaming latency

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::env;
use std::f32::consts::{FRAC_PI_4, TAU};
use std::fmt;
use std::fs;
#[cfg(target_os = "linux")]
use std::io::Write;
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, mpsc};
#[cfg(any(
    target_os = "linux",
    target_os = "windows",
    target_os = "macos",
    feature = "native-audio"
))]
use std::thread;
#[cfg(any(
    target_os = "linux",
    target_os = "windows",
    target_os = "macos",
    feature = "native-audio"
))]
use std::time::Duration;
use std::time::Instant;

use rw_types::WeaponId;

/// Maximum permitted WAV file size (`4 MiB`) to prevent OOM on malformed or oversized mod assets.
pub const MAX_WAV_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum permitted decoded custom SFX clip duration in seconds (`5 s`).
pub const MAX_CUSTOM_SFX_DURATION_SECS: u32 = 5;

/// Standard native broadcast sample rate (`48 kHz`) for the polyphonic stereo mixer.
pub const MIXER_SAMPLE_RATE_HZ: u32 = 48_000;

/// Maximum simultaneous polyphonic SFX voices mixed in real time.
pub const MAX_MIXER_VOICES: usize = 32;

/// Streaming audio frame chunk duration in milliseconds (`20 ms` = `< 25 ms` latency).
pub const STREAM_FRAME_MS: u32 = 20;

/// Stereo frames per `20 ms` chunk at `48 kHz` (`960` stereo frames = `3,840` s16le bytes).
pub const STREAM_CHUNK_FRAMES: usize =
    ((MIXER_SAMPLE_RATE_HZ as usize) * (STREAM_FRAME_MS as usize)) / 1_000;

/// Distinct cyberpunk SFX cues triggered by client UI and battlefield events.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SfxCue {
    /// Crisp holographic UI button click.
    UiClick,
    /// Unit selection lock-on tone.
    UnitSelect,
    /// Optimistic 0 ms move order confirmation.
    MoveConfirm,
    /// Smart-Pathing flank route refined chime.
    SmartFlankChime,
    /// Alt+RightClick direct override pulse.
    DirectOverride,
    /// Structure placement valid confirm.
    BuildConfirm,
    /// Invalid placement or mod hot-reload error buzz.
    ErrorAlert,
    /// Strategic nuclear launch alarm sweep.
    NukeWarning,
    /// Team minimap ping sonar chirp.
    TeamPing,
    /// Unit weapon discharge laser/cannon transient.
    WeaponFire,
    /// Unit destruction plasma/kinetic detonation thump.
    Explosion,
}

impl SfxCue {
    /// Total number of distinct [`SfxCue`] variants.
    pub const COUNT: usize = 11;

    /// Stable compact index in `0..Self::COUNT` for lock-free cooldown tables.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::UiClick => 0,
            Self::UnitSelect => 1,
            Self::MoveConfirm => 2,
            Self::SmartFlankChime => 3,
            Self::DirectOverride => 4,
            Self::BuildConfirm => 5,
            Self::ErrorAlert => 6,
            Self::NukeWarning => 7,
            Self::TeamPing => 8,
            Self::WeaponFire => 9,
            Self::Explosion => 10,
        }
    }

    /// Voice-stealing priority (`10` = highest, never stolen by low-priority gunfire).
    #[must_use]
    pub const fn priority(self) -> u8 {
        match self {
            Self::NukeWarning => 10,
            Self::ErrorAlert => 8,
            Self::BuildConfirm | Self::SmartFlankChime | Self::TeamPing => 7,
            Self::DirectOverride => 6,
            Self::UiClick | Self::UnitSelect | Self::MoveConfirm => 5,
            Self::Explosion => 4,
            Self::WeaponFire => 2,
        }
    }

    /// Minimum spacing in milliseconds between duplicate spawns of the same cue.
    #[must_use]
    pub const fn cooldown_ms(self) -> u32 {
        match self {
            Self::NukeWarning => 250,
            Self::ErrorAlert | Self::TeamPing => 70,
            Self::SmartFlankChime => 55,
            Self::BuildConfirm | Self::DirectOverride => 45,
            Self::Explosion => 40,
            Self::MoveConfirm | Self::WeaponFire => 35,
            Self::UnitSelect => 30,
            Self::UiClick => 20,
        }
    }

    /// Returns `true` for HUD/UI/interface notification cues scaled by `interface_volume`,
    /// and `false` for battlefield world SFX cues scaled by `sfx_volume`.
    #[must_use]
    pub const fn is_interface_cue(self) -> bool {
        matches!(
            self,
            Self::UiClick
                | Self::UnitSelect
                | Self::MoveConfirm
                | Self::SmartFlankChime
                | Self::DirectOverride
                | Self::BuildConfirm
                | Self::ErrorAlert
                | Self::NukeWarning
                | Self::TeamPing
        )
    }
}

/// Sanitizes a unit-range `[0.0, 1.0]` floating-point parameter, replacing non-finite (`NaN`/`inf`)
/// inputs with `default` so a single poisoned scalar can never silence the mixer.
#[inline]
#[must_use]
pub const fn sanitize_unit(v: f32, default: f32) -> f32 {
    if !v.is_finite() {
        return default;
    }
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

#[inline]
const fn sanitize_range(v: f32, min: f32, max: f32, default: f32) -> f32 {
    if !v.is_finite() {
        return default;
    }
    if v < min {
        min
    } else if v > max {
        max
    } else {
        v
    }
}

/// Computes constant-power stereo `(left, right)` channel gains for `pan` in `[-1.0, 1.0]`.
///
/// - `pan = -1.0` -> `(1.0, 0.0)` (hard left)
/// - `pan =  0.0` -> `(0.7071, 0.7071)` (center, equal power)
/// - `pan = +1.0` -> `(0.0, 1.0)` (hard right)
#[must_use]
pub fn constant_power_pan(pan: f32) -> (f32, f32) {
    let clamped = sanitize_range(pan, -1.0, 1.0, 0.0);
    let angle = (clamped + 1.0) * FRAC_PI_4;
    (angle.cos(), angle.sin())
}

/// Smooth soft-saturation master limiter (`tanh` with `-0.13 dBFS` headroom ceiling),
/// guaranteeing samples strictly remain inside `(-1.0, 1.0)` even in 200-unit firefights.
#[inline]
#[must_use]
pub fn soft_limit(sample: f32) -> f32 {
    if !sample.is_finite() {
        return 0.0;
    }
    sample.tanh() * 0.985
}

/// Computes `(pan, attenuation)` for a world-space sound source relative to the camera center.
///
/// `audible_radius` represents the horizontal world distance corresponding to full stereo spread
/// and gentle distance roll-off (typically ~`1.2x` half-viewport world width).
#[must_use]
pub fn spatial_pan_and_attenuation(
    world_pos: [f32; 2],
    camera_center: [f32; 2],
    audible_radius: f32,
) -> (f32, f32) {
    if !world_pos[0].is_finite()
        || !world_pos[1].is_finite()
        || !camera_center[0].is_finite()
        || !camera_center[1].is_finite()
    {
        return (0.0, 0.0);
    }
    let radius = if audible_radius.is_finite() {
        audible_radius.max(6.0)
    } else {
        24.0
    };
    let dx = world_pos[0] - camera_center[0];
    let dy = world_pos[1] - camera_center[1];
    let pan = sanitize_range(dx / (radius * 0.70), -1.0, 1.0, 0.0);
    let dist_norm = dx.hypot(dy) / radius;
    let attenuation = sanitize_unit(1.0 / (1.0 + dist_norm * dist_norm * 1.25), 0.0);
    (pan, attenuation)
}

/// Decoded, linearly resampled stereo `f32` audio clip (`[-1.0, 1.0]`) ready for real-time mixing.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAudioClip {
    /// Sample rate in Hz at which [`Self::samples`] are stored.
    pub sample_rate_hz: u32,
    /// Interleaved stereo `f32` samples (`[L0, R0, L1, R1, ...]`).
    pub samples: Arc<[f32]>,
}

impl DecodedAudioClip {
    /// Returns the total number of stereo frames contained in this decoded clip.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.samples.len() / 2
    }
}

/// Linearly resamples an interleaved stereo `f32` [`DecodedAudioClip`] from its stored
/// `clip.sample_rate_hz` to `target_sample_rate_hz`, preserving pitch and duration across
/// hardware sample-rate changes (e.g., `48 kHz -> 44.1 kHz` `cpal` hot-plug).
#[must_use]
pub fn resample_decoded_clip(
    clip: &DecodedAudioClip,
    target_sample_rate_hz: u32,
) -> DecodedAudioClip {
    let dst_rate = target_sample_rate_hz.clamp(8_000, 192_000);
    let src_rate = clip.sample_rate_hz.clamp(8_000, 192_000);
    let src_frames = clip.frame_count();
    if src_frames == 0 || src_rate == dst_rate {
        return DecodedAudioClip {
            sample_rate_hz: dst_rate,
            samples: Arc::clone(&clip.samples),
        };
    }

    let max_dst_frames = usize::try_from(
        u64::from(dst_rate).saturating_mul(u64::from(MAX_CUSTOM_SFX_DURATION_SECS)),
    )
    .unwrap_or(240_000)
    .max(1);
    let scaled = ((src_frames as u128)
        .saturating_mul(u128::from(dst_rate))
        .saturating_add(u128::from(src_rate) / 2))
        / u128::from(src_rate);
    let dst_frames = usize::try_from(scaled.max(1))
        .unwrap_or(max_dst_frames)
        .min(max_dst_frames);

    let mut out = Vec::with_capacity(dst_frames.saturating_mul(2));
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let last_src = src_frames.saturating_sub(1);
    for dst_idx in 0..dst_frames {
        #[allow(clippy::cast_precision_loss)]
        let src_pos = (dst_idx as f64) * ratio;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let idx0 = (src_pos.max(0.0) as usize).min(last_src);
        let idx1 = idx0.saturating_add(1).min(last_src);
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let frac = (src_pos - idx0 as f64).clamp(0.0, 1.0) as f32;
        let b0 = idx0.saturating_mul(2);
        let b1 = idx1.saturating_mul(2);
        let l0 = clip.samples.get(b0).copied().unwrap_or(0.0);
        let r0 = clip.samples.get(b0 + 1).copied().unwrap_or(l0);
        let l1 = clip.samples.get(b1).copied().unwrap_or(0.0);
        let r1 = clip.samples.get(b1 + 1).copied().unwrap_or(l1);
        out.push(l0 + (l1 - l0) * frac);
        out.push(r0 + (r1 - r0) * frac);
    }

    DecodedAudioClip {
        sample_rate_hz: dst_rate,
        samples: Arc::from(out),
    }
}

fn resample_clip_map(
    source: &BTreeMap<WeaponId, DecodedAudioClip>,
    target_sample_rate_hz: u32,
) -> BTreeMap<WeaponId, DecodedAudioClip> {
    let dst_rate = target_sample_rate_hz.clamp(8_000, 192_000);
    source
        .iter()
        .map(|(&wid, clip)| (wid, resample_decoded_clip(clip, dst_rate)))
        .collect()
}

/// Microsoft `KSDATAFORMAT_SUBTYPE_PCM` 16-byte GUID (`00000001-0000-0010-8000-00aa00389b71`).
const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Microsoft `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` 16-byte GUID (`00000003-0000-0010-8000-00aa00389b71`).
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum WavEncoding {
    Pcm,
    IeeeFloat,
}

/// Decodes a RIFF/WAVE PCM or IEEE float byte buffer (8/16/24-bit PCM or 32-bit IEEE float,
/// including `WAVE_FORMAT_EXTENSIBLE` with full 16-byte `SubFormat` GUID validation, mono or stereo,
/// any standard sample rate `4_000..=192_000` Hz) into a normalized stereo `f32`
/// [`DecodedAudioClip`] linearly resampled to `target_sample_rate_hz`.
///
/// Strictly `#![forbid(unsafe_code)]`, panic-free, and capped safely at [`MAX_WAV_FILE_BYTES`]
/// (`4 MiB`) and [`MAX_CUSTOM_SFX_DURATION_SECS`] (`5 s`) so broken or oversized mod WAVs can
/// never cause OOM or panics.
///
/// # Errors
/// Returns a descriptive error string if the input exceeds safety caps, lacks valid RIFF/WAVE
/// headers, uses an unsupported codec/channel layout/bit depth, or contains empty/truncated data.
#[allow(clippy::too_many_lines)]
pub fn decode_wav_pcm_bytes(
    bytes: &[u8],
    target_sample_rate_hz: u32,
) -> Result<DecodedAudioClip, String> {
    if bytes.len() > MAX_WAV_FILE_BYTES {
        return Err(format!(
            "WAV file size {} bytes exceeds safety limit ({MAX_WAV_FILE_BYTES} bytes)",
            bytes.len()
        ));
    }
    if bytes.len() < 12 {
        return Err(String::from("WAV too short for RIFF/WAVE header"));
    }
    if bytes.get(0..4) != Some(b"RIFF") || bytes.get(8..12) != Some(b"WAVE") {
        return Err(String::from("invalid WAV header (expected RIFF/WAVE)"));
    }

    let mut fmt_info: Option<(WavEncoding, u16, u32, u16)> = None;
    let mut pcm_data: Option<&[u8]> = None;

    let mut pos: usize = 12;
    while let Some(header) = bytes.get(pos..pos.saturating_add(8)) {
        if header.len() < 8 {
            break;
        }
        let chunk_id = [header[0], header[1], header[2], header[3]];
        let chunk_size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        let Some(data_start) = pos.checked_add(8) else {
            return Err(String::from("WAV chunk offset overflow"));
        };
        let Some(chunk_end) = data_start.checked_add(chunk_size) else {
            return Err(String::from("WAV chunk size overflow"));
        };
        if chunk_end > bytes.len() {
            if &chunk_id == b"fmt " || &chunk_id == b"data" {
                return Err(format!(
                    "truncated WAV '{}' chunk (expected end {chunk_end}, file len {})",
                    String::from_utf8_lossy(&chunk_id),
                    bytes.len()
                ));
            }
            break;
        }
        let Some(chunk_body) = bytes.get(data_start..chunk_end) else {
            return Err(String::from("truncated WAV chunk body"));
        };

        if &chunk_id == b"fmt " {
            if chunk_body.len() < 16 {
                return Err(String::from("WAV 'fmt ' chunk shorter than 16 bytes"));
            }
            let audio_format = u16::from_le_bytes([chunk_body[0], chunk_body[1]]);
            let channels = u16::from_le_bytes([chunk_body[2], chunk_body[3]]);
            let sample_rate =
                u32::from_le_bytes([chunk_body[4], chunk_body[5], chunk_body[6], chunk_body[7]]);
            let bits_per_sample = u16::from_le_bytes([chunk_body[14], chunk_body[15]]);

            let encoding = match audio_format {
                1 => WavEncoding::Pcm,
                3 => WavEncoding::IeeeFloat,
                0xFFFE => {
                    let Some(guid) = chunk_body.get(24..40) else {
                        return Err(String::from(
                            "WAVE_FORMAT_EXTENSIBLE 'fmt ' chunk shorter than 40 bytes",
                        ));
                    };
                    if guid == KSDATAFORMAT_SUBTYPE_PCM {
                        WavEncoding::Pcm
                    } else if guid == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                        WavEncoding::IeeeFloat
                    } else {
                        return Err(String::from(
                            "unsupported WAVE_FORMAT_EXTENSIBLE SubFormat GUID (expected PCM or IEEE_FLOAT)",
                        ));
                    }
                }
                _ => {
                    return Err(format!(
                        "unsupported WAV audio format 0x{audio_format:04X} (only PCM and 32-bit IEEE float supported)"
                    ));
                }
            };
            if channels != 1 && channels != 2 {
                return Err(format!(
                    "unsupported WAV channel count {channels} (only mono/stereo supported)"
                ));
            }
            if !(4_000..=192_000).contains(&sample_rate) {
                return Err(format!(
                    "unsupported WAV sample rate {sample_rate} Hz (expected 4000..=192000 Hz)"
                ));
            }
            match encoding {
                WavEncoding::Pcm => {
                    if !matches!(bits_per_sample, 8 | 16 | 24) {
                        return Err(format!(
                            "unsupported WAV PCM bit depth {bits_per_sample}-bit (only 8/16/24-bit PCM supported)"
                        ));
                    }
                }
                WavEncoding::IeeeFloat => {
                    if bits_per_sample != 32 {
                        return Err(format!(
                            "unsupported WAV IEEE float bit depth {bits_per_sample}-bit (only 32-bit float supported)"
                        ));
                    }
                }
            }
            fmt_info = Some((encoding, channels, sample_rate, bits_per_sample));
        } else if &chunk_id == b"data" && pcm_data.is_none() {
            pcm_data = Some(chunk_body);
        }

        let pad = chunk_size & 1;
        let Some(next_pos) = chunk_end.checked_add(pad) else {
            break;
        };
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }

    let Some((encoding, channels, src_rate, bits_per_sample)) = fmt_info else {
        return Err(String::from("WAV missing required 'fmt ' chunk"));
    };
    let Some(raw_pcm) = pcm_data else {
        return Err(String::from("WAV missing required 'data' chunk"));
    };

    let bytes_per_sample = usize::from(bits_per_sample / 8);
    let frame_stride = bytes_per_sample.saturating_mul(usize::from(channels));
    if frame_stride == 0 {
        return Err(String::from("invalid WAV frame stride"));
    }
    let total_src_frames = raw_pcm.len() / frame_stride;
    if total_src_frames == 0 {
        return Err(String::from("WAV 'data' chunk contains zero PCM frames"));
    }

    let max_src_frames = usize::try_from(
        u64::from(src_rate).saturating_mul(u64::from(MAX_CUSTOM_SFX_DURATION_SECS)),
    )
    .unwrap_or(usize::MAX)
    .max(1);
    let src_frames = total_src_frames.min(max_src_frames);

    let read_sample_at = |byte_offset: usize| -> f32 {
        match (encoding, bits_per_sample) {
            (WavEncoding::Pcm, 8) => raw_pcm
                .get(byte_offset)
                .map_or(0.0, |&b| ((f32::from(b) - 128.0) / 128.0).clamp(-1.0, 1.0)),
            (WavEncoding::Pcm, 16) => {
                match (raw_pcm.get(byte_offset), raw_pcm.get(byte_offset + 1)) {
                    (Some(&lo), Some(&hi)) => {
                        (f32::from(i16::from_le_bytes([lo, hi])) / 32_768.0).clamp(-1.0, 1.0)
                    }
                    _ => 0.0,
                }
            }
            (WavEncoding::Pcm, 24) => {
                if let Some(slice) = raw_pcm.get(byte_offset..byte_offset.saturating_add(3)) {
                    let raw = i32::from_le_bytes([0, slice[0], slice[1], slice[2]]) >> 8;
                    #[allow(clippy::cast_precision_loss)]
                    let norm = (raw as f32) / 8_388_608.0;
                    norm.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            }
            (WavEncoding::IeeeFloat, 32) => {
                if let Some(slice) = raw_pcm.get(byte_offset..byte_offset.saturating_add(4)) {
                    let v = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
                    sanitize_range(v, -1.0, 1.0, 0.0)
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    };
    let read_stereo_frame = |frame_idx: usize| -> (f32, f32) {
        let base = frame_idx.saturating_mul(frame_stride);
        let left = read_sample_at(base);
        let right = if channels == 2 {
            read_sample_at(base.saturating_add(bytes_per_sample))
        } else {
            left
        };
        (left, right)
    };

    let dst_rate = target_sample_rate_hz.clamp(8_000, 192_000);
    let max_dst_frames = usize::try_from(
        u64::from(dst_rate).saturating_mul(u64::from(MAX_CUSTOM_SFX_DURATION_SECS)),
    )
    .unwrap_or(240_000)
    .max(1);

    let dst_frames = if src_rate == dst_rate {
        src_frames.min(max_dst_frames)
    } else {
        let scaled = ((src_frames as u128)
            .saturating_mul(u128::from(dst_rate))
            .saturating_add(u128::from(src_rate) / 2))
            / u128::from(src_rate);
        usize::try_from(scaled.max(1))
            .unwrap_or(max_dst_frames)
            .min(max_dst_frames)
    };

    let mut out = Vec::with_capacity(dst_frames.saturating_mul(2));
    if src_rate == dst_rate {
        for idx in 0..dst_frames {
            let (l, r) = read_stereo_frame(idx);
            out.push(l);
            out.push(r);
        }
    } else {
        let ratio = f64::from(src_rate) / f64::from(dst_rate);
        let last_src = src_frames.saturating_sub(1);
        for dst_idx in 0..dst_frames {
            #[allow(clippy::cast_precision_loss)]
            let src_pos = (dst_idx as f64) * ratio;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let idx0 = (src_pos.max(0.0) as usize).min(last_src);
            let idx1 = idx0.saturating_add(1).min(last_src);
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let frac = (src_pos - idx0 as f64).clamp(0.0, 1.0) as f32;
            let (l0, r0) = read_stereo_frame(idx0);
            let (l1, r1) = read_stereo_frame(idx1);
            out.push(l0 + (l1 - l0) * frac);
            out.push(r0 + (r1 - r0) * frac);
        }
    }

    Ok(DecodedAudioClip {
        sample_rate_hz: dst_rate,
        samples: Arc::from(out),
    })
}

/// Reads and decodes a RIFF/WAVE PCM file from disk into a normalized stereo [`DecodedAudioClip`],
/// enforcing [`MAX_WAV_FILE_BYTES`] before allocating file memory.
///
/// # Errors
/// Returns an error string on I/O failure, oversized file, or invalid WAV payload.
pub fn decode_wav_pcm_file(
    path: &Path,
    target_sample_rate_hz: u32,
) -> Result<DecodedAudioClip, String> {
    let meta = fs::metadata(path).map_err(|err| format!("{}: {err}", path.display()))?;
    if meta.len() > MAX_WAV_FILE_BYTES as u64 {
        return Err(format!(
            "{}: WAV file size {} bytes exceeds safety limit ({MAX_WAV_FILE_BYTES} bytes)",
            path.display(),
            meta.len()
        ));
    }
    let bytes = fs::read(path).map_err(|err| format!("{}: {err}", path.display()))?;
    decode_wav_pcm_bytes(&bytes, target_sample_rate_hz)
        .map_err(|err| format!("{}: {err}", path.display()))
}

#[derive(Clone, Debug)]
struct ActiveVoice {
    cue: SfxCue,
    custom_clip: Option<DecodedAudioClip>,
    sample_idx: u32,
    total_samples: u32,
    phase_a: f32,
    phase_b: f32,
    noise_state: u32,
    lpf_state: f32,
    gain_l: f32,
    gain_r: f32,
    pan_fold: f32,
    priority: u8,
    birth_order: u64,
}

impl ActiveVoice {
    fn new(cue: SfxCue, sample_rate_hz: u32, pan: f32, gain: f32, birth_order: u64) -> Self {
        let duration_ms = cue_duration_ms(cue);
        #[allow(clippy::cast_possible_truncation)]
        let total_samples =
            ((u64::from(sample_rate_hz.max(8_000)) * u64::from(duration_ms)) / 1_000).max(1) as u32;
        let clamped_pan = sanitize_range(pan, -1.0, 1.0, 0.0);
        let (pan_l, pan_r) = constant_power_pan(clamped_pan);
        let scaled_gain = sanitize_range(gain, 0.0, 2.0, 0.0) * cue_base_gain(cue);
        #[allow(clippy::cast_possible_truncation)]
        let seed = ((birth_order as u32)
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223))
            | 1;
        Self {
            cue,
            custom_clip: None,
            sample_idx: 0,
            total_samples,
            phase_a: 0.0,
            phase_b: 0.0,
            noise_state: seed,
            lpf_state: 0.0,
            gain_l: pan_l * scaled_gain,
            gain_r: pan_r * scaled_gain,
            pan_fold: clamped_pan.abs(),
            priority: cue.priority(),
            birth_order,
        }
    }

    fn new_custom_clip(clip: DecodedAudioClip, pan: f32, gain: f32, birth_order: u64) -> Self {
        let total_samples = u32::try_from(clip.frame_count()).unwrap_or(u32::MAX).max(1);
        let clamped_pan = sanitize_range(pan, -1.0, 1.0, 0.0);
        let (pan_l, pan_r) = constant_power_pan(clamped_pan);
        let scaled_gain = sanitize_range(gain, 0.0, 2.0, 0.0) * 0.72;
        Self {
            cue: SfxCue::WeaponFire,
            custom_clip: Some(clip),
            sample_idx: 0,
            total_samples,
            phase_a: 0.0,
            phase_b: 0.0,
            noise_state: 1,
            lpf_state: 0.0,
            gain_l: pan_l * scaled_gain,
            gain_r: pan_r * scaled_gain,
            pan_fold: clamped_pan.abs(),
            priority: SfxCue::WeaponFire.priority().saturating_add(1),
            birth_order,
        }
    }

    #[inline]
    fn is_finished(&self) -> bool {
        self.sample_idx >= self.total_samples
    }

    #[inline]
    fn next_noise(&mut self) -> f32 {
        let mut x = self.noise_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.noise_state = x;
        #[allow(clippy::cast_precision_loss)]
        let norm = (x as f32) / (u32::MAX as f32);
        norm * 2.0 - 1.0
    }

    /// Advances the voice by one sample and returns `(left, right)`.
    #[inline]
    #[allow(clippy::too_many_lines)]
    fn next_stereo_sample(&mut self, inv_sr: f32) -> (f32, f32) {
        if self.sample_idx >= self.total_samples {
            return (0.0, 0.0);
        }
        if let Some(clip) = &self.custom_clip {
            let frame = self.sample_idx as usize;
            self.sample_idx = self.sample_idx.saturating_add(1);
            let base = frame.saturating_mul(2);
            let raw_l = clip.samples.get(base).copied().unwrap_or(0.0);
            let raw_r = clip
                .samples
                .get(base.saturating_add(1))
                .copied()
                .unwrap_or(raw_l);
            let l = if raw_l.is_finite() { raw_l } else { 0.0 };
            let r = if raw_r.is_finite() { raw_r } else { 0.0 };
            // Smoothly fold stereo clips toward mono as |pan| -> 1.0 so hard-left/right
            // spatialization never discards content from the opposite stereo channel, while
            // preserving stereo imaging at center (pan == 0.0).
            let mono = f32::midpoint(l, r);
            let fold = self.pan_fold;
            let folded_l = l + (mono - l) * fold;
            let folded_r = r + (mono - r) * fold;
            return (folded_l * self.gain_l, folded_r * self.gain_r);
        }
        #[allow(clippy::cast_precision_loss)]
        let t = self.sample_idx as f32 / self.total_samples as f32;
        self.sample_idx = self.sample_idx.saturating_add(1);

        let mono = match self.cue {
            SfxCue::UiClick => {
                let freq = 920.0 + 560.0 * t;
                self.phase_a = (self.phase_a + freq * inv_sr).fract();
                self.phase_b = (self.phase_b + freq * 2.0 * inv_sr).fract();
                let env = (1.0 - t).powf(1.8) * (t * 45.0).min(1.0);
                ((self.phase_a * TAU).sin() * 0.72 + (self.phase_b * TAU).sin() * 0.28) * env
            }
            SfxCue::UnitSelect => {
                let freq = if t < 0.45 {
                    640.0 + 220.0 * (t / 0.45)
                } else {
                    880.0 + 180.0 * ((t - 0.45) / 0.55)
                };
                self.phase_a = (self.phase_a + freq * inv_sr).fract();
                let sine = (self.phase_a * TAU).sin();
                let saw = self.phase_a * 2.0 - 1.0;
                let env = (1.0 - t).powf(1.5) * (t * 35.0).min(1.0);
                (sine * 0.80 + saw * 0.20) * env
            }
            SfxCue::MoveConfirm => {
                let freq = 520.0 + 220.0 * t;
                self.phase_a = (self.phase_a + freq * inv_sr).fract();
                self.phase_b = (self.phase_b + freq * 1.5 * inv_sr).fract();
                let pulse = if (0.35..0.50).contains(&t) { 0.45 } else { 1.0 };
                let env = (1.0 - t).powf(1.4) * (t * 30.0).min(1.0) * pulse;
                ((self.phase_a * TAU).sin() * 0.70 + (self.phase_b * TAU).sin() * 0.30) * env
            }
            SfxCue::SmartFlankChime => {
                // Crystalline cyberpunk triad arpeggio (D5 -> A5 -> E6 shimmer)
                let freq = if t < 0.33 {
                    780.0
                } else if t < 0.66 {
                    1_040.0
                } else {
                    1_320.0
                };
                self.phase_a = (self.phase_a + freq * inv_sr).fract();
                self.phase_b = (self.phase_b + freq * 2.005 * inv_sr).fract();
                let mod_sig = (self.phase_b * TAU).sin() * 0.35;
                let carrier = ((self.phase_a * TAU) + mod_sig).sin();
                let env = (1.0 - t).powf(1.25) * (t * 28.0).min(1.0);
                carrier * env
            }
            SfxCue::DirectOverride => {
                let freq = 440.0 - 160.0 * t;
                self.phase_a = (self.phase_a + freq * inv_sr).fract();
                let sine = (self.phase_a * TAU).sin();
                let saw = self.phase_a * 2.0 - 1.0;
                let env = (1.0 - t).powf(1.5) * (t * 35.0).min(1.0);
                (sine * 0.50 + saw * 0.50) * env
            }
            SfxCue::BuildConfirm => {
                let freq = 360.0 + 260.0 * t;
                self.phase_a = (self.phase_a + freq * inv_sr).fract();
                self.phase_b = (self.phase_b + freq * 1.5 * inv_sr).fract();
                let saw = self.phase_a * 2.0 - 1.0;
                let fifth = (self.phase_b * TAU).sin();
                let env = (1.0 - t).powf(1.4) * (t * 25.0).min(1.0);
                (saw * 0.35 + (self.phase_a * TAU).sin() * 0.40 + fifth * 0.25) * env
            }
            SfxCue::ErrorAlert => {
                let freq = 210.0 - 70.0 * t;
                self.phase_a = (self.phase_a + freq * inv_sr).fract();
                self.phase_b = (self.phase_b + (freq * 1.07) * inv_sr).fract();
                let saw_a = self.phase_a * 2.0 - 1.0;
                let saw_b = self.phase_b * 2.0 - 1.0;
                let env = (1.0 - t).powf(1.2) * (t * 40.0).min(1.0);
                (saw_a * 0.55 + saw_b * 0.45) * env
            }
            SfxCue::NukeWarning => {
                // Sweeping nuclear klaxon + sub-bass warning pulse
                let sweep = ((t * 2.0 * TAU).sin() * 0.5 + 0.5) * 620.0 + 240.0;
                self.phase_a = (self.phase_a + sweep * inv_sr).fract();
                self.phase_b = (self.phase_b + 55.0 * inv_sr).fract();
                let siren = (self.phase_a * TAU).sin() * 0.45 + (self.phase_a * 2.0 - 1.0) * 0.35;
                let sub = (self.phase_b * TAU).sin() * 0.45;
                let env = (1.0 - t).powf(0.85) * (t * 18.0).min(1.0);
                (siren + sub) * env
            }
            SfxCue::TeamPing => {
                let freq = 1_120.0 + 440.0 * (1.0 - (1.0 - t).powi(2));
                self.phase_a = (self.phase_a + freq * inv_sr).fract();
                self.phase_b = (self.phase_b + (freq * 0.5) * inv_sr).fract();
                let env = (1.0 - t).powf(1.9) * (t * 40.0).min(1.0);
                ((self.phase_a * TAU).sin() * 0.78 + (self.phase_b * TAU).sin() * 0.22) * env
            }
            SfxCue::WeaponFire => {
                // Punchy plasma/railgun transient: rapid pitch drop + filtered crack
                let freq = 760.0 * (1.0 - t).powf(1.4) + 180.0;
                self.phase_a = (self.phase_a + freq * inv_sr).fract();
                let noise = self.next_noise();
                self.lpf_state += 0.32 * (noise - self.lpf_state);
                let tone = (self.phase_a * TAU).sin() * 0.55 + (self.phase_a * 2.0 - 1.0) * 0.25;
                let crack = self.lpf_state * (1.0 - t).powi(3) * 0.55;
                let env = (1.0 - t).powf(1.7) * (t * 80.0).min(1.0);
                (tone + crack) * env
            }
            SfxCue::Explosion => {
                // Deep kinetic/plasma blast: sub pitch drop + low-passed rumble
                let freq = 185.0 * (1.0 - t).powf(2.0) + 38.0;
                self.phase_a = (self.phase_a + freq * inv_sr).fract();
                let noise = self.next_noise();
                let cutoff = 0.24 * (1.0 - t * 0.75) + 0.03;
                self.lpf_state += cutoff * (noise - self.lpf_state);
                let sub = (self.phase_a * TAU).sin() * 0.65;
                let rumble = self.lpf_state * 0.85;
                let env = (1.0 - t).powf(1.25) * (t * 50.0).min(1.0);
                (sub + rumble) * env
            }
        };

        (mono * self.gain_l, mono * self.gain_r)
    }
}

const fn cue_duration_ms(cue: SfxCue) -> u32 {
    match cue {
        SfxCue::UiClick => 35,
        SfxCue::WeaponFire => 55,
        SfxCue::UnitSelect => 60,
        SfxCue::MoveConfirm => 75,
        SfxCue::DirectOverride => 85,
        SfxCue::TeamPing => 105,
        SfxCue::BuildConfirm => 120,
        SfxCue::SmartFlankChime => 145,
        SfxCue::ErrorAlert => 150,
        SfxCue::Explosion => 240,
        SfxCue::NukeWarning => 420,
    }
}

const fn cue_base_gain(cue: SfxCue) -> f32 {
    match cue {
        SfxCue::WeaponFire => 0.42,
        SfxCue::UiClick => 0.48,
        SfxCue::UnitSelect | SfxCue::MoveConfirm => 0.55,
        SfxCue::DirectOverride | SfxCue::TeamPing | SfxCue::SmartFlankChime => 0.65,
        SfxCue::BuildConfirm | SfxCue::ErrorAlert => 0.70,
        SfxCue::Explosion => 0.78,
        SfxCue::NukeWarning => 0.92,
    }
}

/// Number of procedural cyberpunk dystopian music motifs cycled by `Ctrl+N` ([`SynthAudioEngine::next_music_track`]).
pub const MUSIC_TRACK_COUNT: usize = 4;

#[derive(Copy, Clone, Debug)]
struct MusicTrackMotif {
    name: &'static str,
    bpm: u64,
    drone_a_hz: f32,
    drone_b_hz: f32,
    pad_freqs: [f32; 4],
    arp_pattern: [f32; 8],
    lead_notes: [f32; 8],
}

const MUSIC_TRACKS: [MusicTrackMotif; MUSIC_TRACK_COUNT] = [
    MusicTrackMotif {
        name: "01 // NEON SHADOWS (D Minor)",
        bpm: 120,
        drone_a_hz: 36.71,
        drone_b_hz: 36.96,
        pad_freqs: [73.42, 110.00, 164.81, 174.61],
        arp_pattern: [73.42, 73.42, 87.31, 98.00, 110.00, 98.00, 87.31, 65.41],
        lead_notes: [
            293.66, 349.23, 440.00, 329.63, 293.66, 523.25, 440.00, 392.00,
        ],
    },
    MusicTrackMotif {
        name: "02 // CHROME CITADEL (F Minor)",
        bpm: 128,
        drone_a_hz: 43.65,
        drone_b_hz: 43.92,
        pad_freqs: [87.31, 130.81, 196.00, 207.65],
        arp_pattern: [87.31, 87.31, 103.83, 116.54, 130.81, 116.54, 103.83, 77.78],
        lead_notes: [
            349.23, 415.30, 523.25, 392.00, 349.23, 622.25, 523.25, 466.16,
        ],
    },
    MusicTrackMotif {
        name: "03 // SLAG PROTOCOL (A Minor)",
        bpm: 112,
        drone_a_hz: 55.00,
        drone_b_hz: 55.30,
        pad_freqs: [110.00, 164.81, 246.94, 261.63],
        arp_pattern: [
            110.00, 110.00, 130.81, 146.83, 164.81, 146.83, 130.81, 98.00,
        ],
        lead_notes: [
            440.00, 523.25, 659.25, 493.88, 440.00, 783.99, 659.25, 587.33,
        ],
    },
    MusicTrackMotif {
        name: "04 // CYBERNETIC PULSE (C Minor)",
        bpm: 132,
        drone_a_hz: 32.70,
        drone_b_hz: 32.94,
        pad_freqs: [65.41, 98.00, 146.83, 155.56],
        arp_pattern: [65.41, 65.41, 77.78, 87.31, 98.00, 87.31, 77.78, 58.27],
        lead_notes: [
            261.63, 311.13, 392.00, 293.66, 261.63, 466.16, 392.00, 349.23,
        ],
    },
];

/// Returns the display title of procedural music track `track_index` (mod [`MUSIC_TRACK_COUNT`]).
#[must_use]
pub const fn music_track_title(track_index: u8) -> &'static str {
    MUSIC_TRACKS[(track_index as usize) % MUSIC_TRACK_COUNT].name
}

/// Continuous zero-allocation procedural dark-cyberpunk ambient + adaptive combat music synth.
#[derive(Clone, Debug)]
struct CyberpunkMusicSynth {
    track_index: u8,
    sample_clock: u64,
    drone_a: f32,
    drone_b: f32,
    pad_phases: [f32; 4],
    arp_phase: f32,
    kick_phase: f32,
    lead_phase: f32,
    lpf_pad_l: f32,
    lpf_pad_r: f32,
    lpf_arp: f32,
    lpf_hat: f32,
    noise_state: u32,
    smoothed_intensity: f32,
}

impl Default for CyberpunkMusicSynth {
    fn default() -> Self {
        Self {
            track_index: 0,
            sample_clock: 0,
            drone_a: 0.0,
            drone_b: 0.0,
            pad_phases: [0.0; 4],
            arp_phase: 0.0,
            kick_phase: 0.0,
            lead_phase: 0.0,
            lpf_pad_l: 0.0,
            lpf_pad_r: 0.0,
            lpf_arp: 0.0,
            lpf_hat: 0.0,
            noise_state: 0x2077_CAFE,
            smoothed_intensity: 0.0,
        }
    }
}

impl CyberpunkMusicSynth {
    #[inline]
    fn set_track(&mut self, track_index: u8) {
        let wrapped = track_index % u8::try_from(MUSIC_TRACK_COUNT).unwrap_or(4);
        if self.track_index != wrapped {
            self.track_index = wrapped;
            self.sample_clock = 0;
        }
    }

    #[inline]
    fn next_noise(&mut self) -> f32 {
        let mut x = self.noise_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.noise_state = x;
        #[allow(clippy::cast_precision_loss)]
        let norm = (x as f32) / (u32::MAX as f32);
        norm * 2.0 - 1.0
    }

    /// Synthesizes one stereo pair `(left, right)` of dark-cyberpunk ambient + combat music.
    #[allow(clippy::too_many_lines)]
    #[inline]
    fn next_stereo_sample(
        &mut self,
        sample_rate_hz: u32,
        inv_sr: f32,
        target_intensity: f32,
    ) -> (f32, f32) {
        let motif = &MUSIC_TRACKS[usize::from(self.track_index) % MUSIC_TRACK_COUNT];
        let target = sanitize_unit(target_intensity, 0.0);
        if !self.smoothed_intensity.is_finite() {
            self.smoothed_intensity = 0.0;
        }
        if !self.lpf_pad_l.is_finite() {
            self.lpf_pad_l = 0.0;
        }
        if !self.lpf_pad_r.is_finite() {
            self.lpf_pad_r = 0.0;
        }
        if !self.lpf_arp.is_finite() {
            self.lpf_arp = 0.0;
        }
        if !self.lpf_hat.is_finite() {
            self.lpf_hat = 0.0;
        }
        // Smooth organic ramp: ~1.2s attack into combat, ~3.5s release back to ambient
        let slew = if target > self.smoothed_intensity {
            0.000_025
        } else {
            0.000_008
        };
        self.smoothed_intensity = sanitize_unit(
            self.smoothed_intensity + (target - self.smoothed_intensity) * slew,
            0.0,
        );
        let combat = self.smoothed_intensity;

        #[allow(clippy::cast_precision_loss)]
        let t_secs = self.sample_clock as f32 * inv_sr;
        self.sample_clock = self.sample_clock.saturating_add(1);

        // 1. Sub-bass dystopian drone in active motif key
        self.drone_a = (self.drone_a + motif.drone_a_hz * inv_sr).fract();
        self.drone_b = (self.drone_b + motif.drone_b_hz * inv_sr).fract();
        let drone_lfo = 0.5 + 0.5 * (t_secs * 0.08 * TAU).sin();
        let drone = ((self.drone_a * TAU).sin() * 0.65 + (self.drone_b * TAU).sin() * 0.35)
            * (0.14 + 0.06 * drone_lfo);

        // 2. Wide stereo dark minor-9 ambient pad
        let mut pad_l = 0.0_f32;
        let mut pad_r = 0.0_f32;
        for (idx, &base_hz) in motif.pad_freqs.iter().enumerate() {
            let detune = if idx % 2 == 0 { 0.32 } else { -0.28 };
            self.pad_phases[idx] = (self.pad_phases[idx] + (base_hz + detune) * inv_sr).fract();
            let p = self.pad_phases[idx];
            let wave = (p * TAU).sin() * 0.65 + (p * 2.0 - 1.0) * 0.35;
            if idx % 2 == 0 {
                pad_l += wave * 0.055;
                pad_r += wave * 0.032;
            } else {
                pad_l += wave * 0.032;
                pad_r += wave * 0.055;
            }
        }
        let pad_cutoff = 0.035 + 0.030 * drone_lfo + 0.040 * combat;
        self.lpf_pad_l += pad_cutoff * (pad_l - self.lpf_pad_l);
        self.lpf_pad_r += pad_cutoff * (pad_r - self.lpf_pad_r);

        let mut left = drone + self.lpf_pad_l;
        let mut right = drone + self.lpf_pad_r;

        // 3. Adaptive darksynth combat bass arpeggiator + industrial percussion
        if combat > 0.02 {
            // Sixteenth-note duration: (60 / bpm) / 4 = 15 / bpm seconds
            let step_samples = (u64::from(sample_rate_hz.max(8_000)) * 15) / motif.bpm.max(60);
            let step_samples = step_samples.max(1);
            let step_index_u64 = self.sample_clock / step_samples;
            let step_idx = usize::try_from(step_index_u64 % 64).unwrap_or(0);
            let step_pos_samples = self.sample_clock % step_samples;
            #[allow(clippy::cast_precision_loss)]
            let step_frac = step_pos_samples as f32 / step_samples as f32;

            let arp_hz = motif.arp_pattern[step_idx % motif.arp_pattern.len()];
            self.arp_phase = (self.arp_phase + arp_hz * inv_sr).fract();
            let arp_saw = self.arp_phase * 2.0 - 1.0;
            let arp_env = (1.0 - step_frac).powf(1.8) * (step_frac * 24.0).min(1.0);
            let arp_cutoff = (0.06 + 0.24 * combat).min(0.42);
            self.lpf_arp += arp_cutoff * (arp_saw * arp_env - self.lpf_arp);
            let arp_out = self.lpf_arp * (0.26 * combat);
            let arp_pan = if step_idx.is_multiple_of(2) {
                -0.22
            } else {
                0.22
            };
            let (al, ar) = constant_power_pan(arp_pan);
            left += arp_out * al;
            right += arp_out * ar;

            // Industrial 4-on-the-floor kick pulse on quarter beats (`step_idx % 4 == 0`)
            if combat > 0.15 && step_idx.is_multiple_of(4) {
                let kick_hz = 42.0 + 95.0 * (1.0 - step_frac).powi(3);
                self.kick_phase = (self.kick_phase + kick_hz * inv_sr).fract();
                let kick_env = (1.0 - step_frac).powf(2.4);
                let kick =
                    (self.kick_phase * TAU).sin() * kick_env * 0.28 * ((combat - 0.15) / 0.85);
                left += kick;
                right += kick;
            }

            // Crisp off-beat metallic hi-hat ticks (`step_idx % 2 == 1`)
            if combat > 0.25 && !step_idx.is_multiple_of(2) {
                let raw_noise = self.next_noise();
                let hp = raw_noise - self.lpf_hat;
                self.lpf_hat += 0.35 * (raw_noise - self.lpf_hat);
                let hat_env = (1.0 - step_frac).powi(5);
                let hat = hp * hat_env * 0.09 * ((combat - 0.25) / 0.75);
                left += hat * 0.85;
                right += hat * 1.15;
            }

            // High neon tension lead motif at intense combat (`combat > 0.50`)
            if combat > 0.50 {
                let bar_step = (step_idx / 2) % motif.lead_notes.len();
                let lead_hz = motif.lead_notes[bar_step];
                self.lead_phase = (self.lead_phase + lead_hz * inv_sr).fract();
                let lead_env = (1.0 - step_frac).powf(1.1) * (step_frac * 14.0).min(1.0);
                let lead_wave =
                    (self.lead_phase * TAU).sin() * 0.6 + (self.lead_phase * 2.0 - 1.0) * 0.4;
                let lead_gain = ((combat - 0.50) / 0.50) * 0.11;
                let lead = lead_wave * lead_env * lead_gain;
                left += lead * 0.90;
                right += lead * 1.10;
            }
        }

        (left, right)
    }
}

/// Lock-free atomic audio parameter bank updated directly from the 144 Hz UI thread.
#[derive(Debug)]
struct SharedAudioParams {
    enabled: AtomicBool,
    paused: AtomicBool,
    window_focused: AtomicBool,
    master_volume: AtomicU32,
    sfx_volume: AtomicU32,
    interface_volume: AtomicU32,
    music_volume: AtomicU32,
    combat_intensity: AtomicU32,
    music_track: AtomicU32,
}

impl SharedAudioParams {
    fn new(
        enabled: bool,
        master_volume: f32,
        sfx_volume: f32,
        interface_volume: f32,
        music_volume: f32,
    ) -> Self {
        Self {
            enabled: AtomicBool::new(enabled),
            paused: AtomicBool::new(false),
            window_focused: AtomicBool::new(true),
            master_volume: AtomicU32::new(sanitize_unit(master_volume, 0.65).to_bits()),
            sfx_volume: AtomicU32::new(sanitize_unit(sfx_volume, 0.85).to_bits()),
            interface_volume: AtomicU32::new(sanitize_unit(interface_volume, 0.85).to_bits()),
            music_volume: AtomicU32::new(sanitize_unit(music_volume, 0.45).to_bits()),
            combat_intensity: AtomicU32::new(0.0_f32.to_bits()),
            music_track: AtomicU32::new(0),
        }
    }

    fn store_all(
        &self,
        enabled: bool,
        master_volume: f32,
        sfx_volume: f32,
        interface_volume: f32,
        music_volume: f32,
        combat_intensity: f32,
    ) {
        self.enabled.store(enabled, Ordering::Relaxed);
        self.master_volume.store(
            sanitize_unit(master_volume, 0.65).to_bits(),
            Ordering::Relaxed,
        );
        self.sfx_volume
            .store(sanitize_unit(sfx_volume, 0.85).to_bits(), Ordering::Relaxed);
        self.interface_volume.store(
            sanitize_unit(interface_volume, 0.85).to_bits(),
            Ordering::Relaxed,
        );
        self.music_volume.store(
            sanitize_unit(music_volume, 0.45).to_bits(),
            Ordering::Relaxed,
        );
        self.combat_intensity.store(
            sanitize_unit(combat_intensity, 0.0).to_bits(),
            Ordering::Relaxed,
        );
    }

    fn load_all(&self) -> (bool, f32, f32, f32, f32) {
        let focused = self.window_focused.load(Ordering::Relaxed);
        let paused = self.paused.load(Ordering::Relaxed);
        let enabled = self.enabled.load(Ordering::Relaxed) && focused;
        let sfx = if paused {
            0.0
        } else {
            sanitize_unit(
                f32::from_bits(self.sfx_volume.load(Ordering::Relaxed)),
                0.85,
            )
        };
        let intensity = if paused {
            0.0
        } else {
            sanitize_unit(
                f32::from_bits(self.combat_intensity.load(Ordering::Relaxed)),
                0.0,
            )
        };
        (
            enabled,
            sanitize_unit(
                f32::from_bits(self.master_volume.load(Ordering::Relaxed)),
                0.65,
            ),
            sfx,
            sanitize_unit(
                f32::from_bits(self.music_volume.load(Ordering::Relaxed)),
                0.45,
            ),
            intensity,
        )
    }

    fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }

    fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    fn set_window_focused(&self, focused: bool) {
        self.window_focused.store(focused, Ordering::Relaxed);
    }

    fn is_window_focused(&self) -> bool {
        self.window_focused.load(Ordering::Relaxed)
    }

    fn load_interface_volume(&self) -> f32 {
        sanitize_unit(
            f32::from_bits(self.interface_volume.load(Ordering::Relaxed)),
            0.85,
        )
    }

    fn next_music_track(&self) -> u8 {
        let count = u32::try_from(MUSIC_TRACK_COUNT).unwrap_or(4);
        let prev = self.music_track.fetch_add(1, Ordering::Relaxed);
        u8::try_from((prev.wrapping_add(1)) % count).unwrap_or(0)
    }

    fn load_music_track(&self) -> u8 {
        let count = u32::try_from(MUSIC_TRACK_COUNT).unwrap_or(4);
        u8::try_from(self.music_track.load(Ordering::Relaxed) % count).unwrap_or(0)
    }
}

/// Fixed-capacity stack cooldown table size for custom weapon clips (zero heap alloc on RT thread).
const WEAPON_COOLDOWN_SLOTS: usize = 32;

/// Heap-owning audio clip payload retired from the real-time audio callback to the non-RT
/// supervisor thread so `Arc` refcount drops never call `free()` on the OS audio thread.
#[expect(
    dead_code,
    reason = "fields are held strictly so Arc deallocation executes on the off-RT supervisor thread"
)]
#[derive(Debug)]
enum AudioDropPayload {
    ClipMap(Arc<BTreeMap<WeaponId, DecodedAudioClip>>),
    ClipSamples(Arc<[f32]>),
}

/// Lock-free / non-blocking audio command sent from the UI thread to the active audio thread so
/// UI SFX triggers and pre-built mod clip-table swaps never allocate or contend on the RT callback.
#[derive(Debug)]
enum AudioCommand {
    PlayCue {
        cue: SfxCue,
        pan: f32,
        gain: f32,
    },
    PlayWeapon {
        weapon: WeaponId,
        pan: f32,
        gain: f32,
    },
    SetWeaponClips(Arc<BTreeMap<WeaponId, DecodedAudioClip>>),
}

/// Keep only fresh one-shot requests. Clip updates supersede each other and
/// cannot be dropped by an overflowing cue queue.
#[derive(Debug, Default)]
struct AudioInbox {
    clips: Option<AudioCommand>,
    cues: VecDeque<(Instant, AudioCommand)>,
}

type SharedInbox = Arc<Mutex<AudioInbox>>;

impl AudioInbox {
    fn push(&mut self, cmd: AudioCommand) {
        if matches!(cmd, AudioCommand::SetWeaponClips(_)) {
            self.clips = Some(cmd);
        } else {
            if self.cues.len() >= MAX_MIXER_VOICES * 2 {
                self.cues.pop_front();
            }
            self.cues.push_back((Instant::now(), cmd));
        }
    }

    fn begin_block(
        &mut self,
        mixer: &mut PolyphonicMixer,
        params: &SharedAudioParams,
        drop_tx: Option<&mpsc::SyncSender<AudioDropPayload>>,
    ) {
        // Read parameters after acquiring the inbox, so any admitted cue sees
        // at least the settings published by its sender.
        mixer.apply_parameters(params);
        if let Some(cmd) = self.clips.take() {
            mixer.apply_command(cmd, drop_tx);
        }
        let now = Instant::now();
        while let Some((sent, cmd)) = self.cues.pop_front() {
            if now.duration_since(sent) <= Duration::from_millis(200) {
                mixer.apply_command(cmd, drop_tx);
            }
        }
    }
}

/// Real-time pure-Rust `48 kHz` stereo `32`-voice polyphonic software mixer with soft-`tanh`
/// master limiter, per-cue cooldown/priority throttling, stereo panning, and adaptive cyberpunk
/// ambient + combat music synthesis.
#[derive(Clone, Debug)]
pub struct PolyphonicMixer {
    sample_rate_hz: u32,
    enabled: bool,
    master_volume: f32,
    sfx_volume: f32,
    interface_volume: f32,
    music_volume: f32,
    combat_intensity: f32,
    voices: Vec<ActiveVoice>,
    music: CyberpunkMusicSynth,
    weapon_clips: Arc<BTreeMap<WeaponId, DecodedAudioClip>>,
    source_weapon_clips: Option<Arc<BTreeMap<WeaponId, DecodedAudioClip>>>,
    last_trigger_frame: [Option<u64>; SfxCue::COUNT],
    last_weapon_trigger_slots: [(Option<WeaponId>, u64); WEAPON_COOLDOWN_SLOTS],
    total_frames_mixed: u64,
    next_birth_order: u64,
    peak_level: f32,
    throttled_cues: u64,
}

impl PolyphonicMixer {
    /// Creates a new `PolyphonicMixer` at `sample_rate_hz` (typically [`MIXER_SAMPLE_RATE_HZ`]).
    #[must_use]
    pub fn new(sample_rate_hz: u32) -> Self {
        Self {
            sample_rate_hz: sample_rate_hz.clamp(8_000, 192_000),
            enabled: true,
            master_volume: 0.65,
            sfx_volume: 0.85,
            interface_volume: 0.85,
            music_volume: 0.45,
            combat_intensity: 0.0,
            voices: Vec::with_capacity(MAX_MIXER_VOICES),
            music: CyberpunkMusicSynth::default(),
            weapon_clips: Arc::new(BTreeMap::new()),
            source_weapon_clips: None,
            last_trigger_frame: [None; SfxCue::COUNT],
            last_weapon_trigger_slots: [(None, 0); WEAPON_COOLDOWN_SLOTS],
            total_frames_mixed: 0,
            next_birth_order: 1,
            peak_level: 0.0,
            throttled_cues: 0,
        }
    }

    fn clear_weapon_cooldowns(&mut self) {
        self.last_weapon_trigger_slots.fill((None, 0));
    }

    fn weapon_last_trigger_frame(&self, weapon: WeaponId) -> Option<u64> {
        self.last_weapon_trigger_slots
            .iter()
            .find_map(|&(w, frame)| (w == Some(weapon)).then_some(frame))
    }

    fn record_weapon_trigger_frame(&mut self, weapon: WeaponId, frame: u64) {
        if let Some(slot) = self
            .last_weapon_trigger_slots
            .iter_mut()
            .find(|(w, _)| *w == Some(weapon))
        {
            slot.1 = frame;
            return;
        }
        if let Some(slot) = self
            .last_weapon_trigger_slots
            .iter_mut()
            .find(|(w, _)| w.is_none())
        {
            *slot = (Some(weapon), frame);
            return;
        }
        if let Some(oldest) = self
            .last_weapon_trigger_slots
            .iter_mut()
            .min_by_key(|(_, f)| *f)
        {
            *oldest = (Some(weapon), frame);
        }
    }

    /// Replaces the registered custom mod weapon audio clips atomically (resampling to
    /// [`Self::sample_rate_hz`] if needed while preserving the source clips for future rate changes).
    pub fn set_weapon_clips(&mut self, clips: BTreeMap<WeaponId, DecodedAudioClip>) {
        let source = Arc::new(clips);
        let active = if source
            .values()
            .any(|c| c.sample_rate_hz != self.sample_rate_hz)
        {
            Arc::new(resample_clip_map(&source, self.sample_rate_hz))
        } else {
            Arc::clone(&source)
        };
        self.source_weapon_clips = Some(source);
        self.weapon_clips = active;
        self.clear_weapon_cooldowns();
    }

    /// Registers or replaces a single decoded custom WAV clip for `weapon`.
    pub fn register_weapon_clip(&mut self, weapon: WeaponId, clip: DecodedAudioClip) {
        let resampled = resample_decoded_clip(&clip, self.sample_rate_hz);
        let mut next_source = self
            .source_weapon_clips
            .as_deref()
            .unwrap_or(&self.weapon_clips)
            .clone();
        next_source.insert(weapon, clip);
        let mut next_active = (*self.weapon_clips).clone();
        next_active.insert(weapon, resampled);
        self.source_weapon_clips = Some(Arc::new(next_source));
        self.weapon_clips = Arc::new(next_active);
        for slot in &mut self.last_weapon_trigger_slots {
            if slot.0 == Some(weapon) {
                *slot = (None, 0);
            }
        }
    }

    /// Returns `true` when `weapon` has a registered custom decoded WAV clip.
    #[must_use]
    pub fn has_weapon_clip(&self, weapon: WeaponId) -> bool {
        self.weapon_clips.contains_key(&weapon)
    }

    /// Returns the number of registered custom weapon WAV clips.
    #[must_use]
    pub fn weapon_clip_count(&self) -> usize {
        self.weapon_clips.len()
    }

    /// Returns the active [`DecodedAudioClip`] for `weapon`, if registered.
    #[must_use]
    pub fn weapon_clip(&self, weapon: WeaponId) -> Option<&DecodedAudioClip> {
        self.weapon_clips.get(&weapon)
    }

    /// Updates mixer sample rate (e.g., on `cpal` hardware device hot-plug `48 kHz -> 44.1 kHz`)
    /// and resamples cached weapon WAV clips off the RT callback so mod SFX never pitch-shift!
    pub fn set_sample_rate(&mut self, sample_rate_hz: u32) {
        let new_rate = sample_rate_hz.clamp(8_000, 192_000);
        if self.sample_rate_hz == new_rate {
            return;
        }
        self.sample_rate_hz = new_rate;
        if self.source_weapon_clips.is_none() && !self.weapon_clips.is_empty() {
            self.source_weapon_clips = Some(Arc::clone(&self.weapon_clips));
        }
        if let Some(source) = &self.source_weapon_clips {
            self.weapon_clips = Arc::new(resample_clip_map(source, new_rate));
        }
    }

    /// Updates mixer sample rate and rebuilds active `weapon_clips` from `source_clips` off-RT.
    #[cfg(any(target_os = "windows", target_os = "macos", feature = "native-audio"))]
    fn set_sample_rate_with_sources(
        &mut self,
        sample_rate_hz: u32,
        source_clips: &BTreeMap<WeaponId, DecodedAudioClip>,
    ) {
        let new_rate = sample_rate_hz.clamp(8_000, 192_000);
        self.sample_rate_hz = new_rate;
        if !source_clips.is_empty() {
            let src_arc = Arc::new(source_clips.clone());
            self.weapon_clips = Arc::new(resample_clip_map(&src_arc, new_rate));
            self.source_weapon_clips = Some(src_arc);
        } else if let Some(source) = &self.source_weapon_clips {
            self.weapon_clips = Arc::new(resample_clip_map(source, new_rate));
        } else if !self.weapon_clips.is_empty() {
            let src_arc = Arc::clone(&self.weapon_clips);
            self.weapon_clips = Arc::new(resample_clip_map(&src_arc, new_rate));
            self.source_weapon_clips = Some(src_arc);
        }
    }

    /// Returns the active mixer sample rate in Hz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Live-updates master enable, master volume, SFX volume, and music volume (`[0.0, 1.0]`).
    ///
    /// Keeps `interface_volume` synchronized with `sfx` for backward compatibility; use
    /// [`Self::set_all_volumes`] or [`Self::set_interface_volume`] to control UI cues independently.
    pub const fn set_volumes(&mut self, enabled: bool, master: f32, sfx: f32, music: f32) {
        let clean_sfx = sanitize_unit(sfx, 0.85);
        self.enabled = enabled;
        self.master_volume = sanitize_unit(master, 0.65);
        self.sfx_volume = clean_sfx;
        self.interface_volume = clean_sfx;
        self.music_volume = sanitize_unit(music, 0.45);
    }

    /// Live-updates master enable and independent `master`, world `sfx`, UI `interface`, and `music`
    /// bus volumes (`[0.0, 1.0]`).
    pub const fn set_all_volumes(
        &mut self,
        enabled: bool,
        master: f32,
        sfx: f32,
        interface: f32,
        music: f32,
    ) {
        self.enabled = enabled;
        self.master_volume = sanitize_unit(master, 0.65);
        self.sfx_volume = sanitize_unit(sfx, 0.85);
        self.interface_volume = sanitize_unit(interface, 0.85);
        self.music_volume = sanitize_unit(music, 0.45);
    }

    /// Live-updates the dedicated UI / interface cue volume (`[0.0, 1.0]`) independently of world SFX.
    pub const fn set_interface_volume(&mut self, interface: f32) {
        self.interface_volume = sanitize_unit(interface, 0.85);
    }

    /// Selects the active procedural cyberpunk music motif (`0..MUSIC_TRACK_COUNT`).
    pub fn set_music_track(&mut self, track_index: u8) {
        self.music.set_track(track_index);
    }

    /// Returns the currently active procedural cyberpunk music motif index (`0..MUSIC_TRACK_COUNT`).
    #[must_use]
    pub const fn music_track_index(&self) -> u8 {
        self.music.track_index
    }

    /// Updates adaptive combat intensity `[0.0, 1.0]` driving the darksynth bass & percussion layers.
    pub const fn set_combat_intensity(&mut self, intensity: f32) {
        self.combat_intensity = sanitize_unit(intensity, 0.0);
    }

    fn apply_parameters(&mut self, params: &SharedAudioParams) {
        let (enabled, master, sfx, music, intensity) = params.load_all();
        self.set_all_volumes(enabled, master, sfx, params.load_interface_volume(), music);
        self.set_combat_intensity(intensity);
        self.set_music_track(params.load_music_track());
    }

    fn apply_command(
        &mut self,
        cmd: AudioCommand,
        drop_tx: Option<&mpsc::SyncSender<AudioDropPayload>>,
    ) {
        match cmd {
            AudioCommand::PlayCue { cue, pan, gain } => {
                let _ = self.play_at_pan_gain_with_drop(cue, pan, gain, drop_tx);
            }
            AudioCommand::PlayWeapon { weapon, pan, gain } => {
                let _ = self.play_weapon_at_pan_gain_with_drop(weapon, pan, gain, drop_tx);
            }
            AudioCommand::SetWeaponClips(new_clips) => {
                let old = std::mem::replace(&mut self.weapon_clips, new_clips);
                self.clear_weapon_cooldowns();
                if let Some(tx) = drop_tx {
                    let _ = tx.try_send(AudioDropPayload::ClipMap(old));
                }
            }
        }
    }

    /// Returns the number of currently sounding SFX voices (`0..=MAX_MIXER_VOICES`).
    #[must_use]
    pub const fn active_voice_count(&self) -> usize {
        self.voices.len()
    }

    /// Returns the peak output sample amplitude observed on the most recent mixed block (`0.0..1.0`).
    #[must_use]
    pub const fn peak_level(&self) -> f32 {
        self.peak_level
    }

    /// Returns total cues suppressed by per-cue cooldown or full high-priority voice pool.
    #[must_use]
    pub const fn throttled_cues(&self) -> u64 {
        self.throttled_cues
    }

    /// Triggers `cue` at stereo `pan` (`-1.0` left .. `+1.0` right) with full `1.0` gain.
    ///
    /// Returns `true` if a voice was spawned, or `false` if throttled/muted.
    pub fn play_at_pan(&mut self, cue: SfxCue, pan: f32) -> bool {
        self.play_at_pan_gain(cue, pan, 1.0)
    }

    /// Triggers `cue` at stereo `pan` (`[-1.0, 1.0]`) and distance-attenuated `gain` (`[0.0, 1.5]`),
    /// enforcing per-cue cooldown and 32-voice priority stealing.
    pub fn play_at_pan_gain(&mut self, cue: SfxCue, pan: f32, gain: f32) -> bool {
        self.play_at_pan_gain_with_drop(cue, pan, gain, None)
    }

    fn play_at_pan_gain_with_drop(
        &mut self,
        cue: SfxCue,
        pan: f32,
        gain: f32,
        drop_tx: Option<&mpsc::SyncSender<AudioDropPayload>>,
    ) -> bool {
        let master = sanitize_unit(self.master_volume, 0.65);
        let bus = if cue.is_interface_cue() {
            sanitize_unit(self.interface_volume, 0.85)
        } else {
            sanitize_unit(self.sfx_volume, 0.85)
        };
        if !self.enabled || master <= 0.001 || bus <= 0.001 || !gain.is_finite() || gain <= 0.02 {
            return false;
        }
        let clean_pan = sanitize_range(pan, -1.0, 1.0, 0.0);
        let clean_gain = sanitize_range(gain, 0.0, 2.0, 0.0);

        // Per-cue cooldown throttling (prevents comb-filtering mud in 200-unit firefights)
        let cooldown_frames =
            (u64::from(self.sample_rate_hz) * u64::from(cue.cooldown_ms())) / 1_000;
        let idx = cue.index();
        if let Some(prev_frame) = self.last_trigger_frame[idx]
            && self.total_frames_mixed.saturating_sub(prev_frame) < cooldown_frames
        {
            self.throttled_cues = self.throttled_cues.saturating_add(1);
            return false;
        }

        let voice = ActiveVoice::new(
            cue,
            self.sample_rate_hz,
            clean_pan,
            clean_gain,
            self.next_birth_order,
        );
        self.next_birth_order = self.next_birth_order.saturating_add(1);

        if !self.insert_voice_with_drop(voice, drop_tx) {
            self.throttled_cues = self.throttled_cues.saturating_add(1);
            return false;
        }

        self.last_trigger_frame[idx] = Some(self.total_frames_mixed);
        true
    }

    /// Triggers weapon fire audio for `weapon` at stereo `pan` and `gain`: plays the registered
    /// custom mod WAV clip if available, otherwise falls back cleanly to procedural
    /// [`SfxCue::WeaponFire`].
    ///
    /// Returns `(spawned, used_custom_clip)`.
    pub fn play_weapon_at_pan_gain(
        &mut self,
        weapon: WeaponId,
        pan: f32,
        gain: f32,
    ) -> (bool, bool) {
        self.play_weapon_at_pan_gain_with_drop(weapon, pan, gain, None)
    }

    fn play_weapon_at_pan_gain_with_drop(
        &mut self,
        weapon: WeaponId,
        pan: f32,
        gain: f32,
        drop_tx: Option<&mpsc::SyncSender<AudioDropPayload>>,
    ) -> (bool, bool) {
        let Some(clip) = self.weapon_clips.get(&weapon).cloned() else {
            return (
                self.play_at_pan_gain_with_drop(SfxCue::WeaponFire, pan, gain, drop_tx),
                false,
            );
        };
        let master = sanitize_unit(self.master_volume, 0.65);
        let sfx = sanitize_unit(self.sfx_volume, 0.85);
        if !self.enabled || master <= 0.001 || sfx <= 0.001 || !gain.is_finite() || gain <= 0.02 {
            if let Some(tx) = drop_tx {
                let _ = tx.try_send(AudioDropPayload::ClipSamples(clip.samples));
            }
            return (false, true);
        }
        let clean_pan = sanitize_range(pan, -1.0, 1.0, 0.0);
        let clean_gain = sanitize_range(gain, 0.0, 2.0, 0.0);

        let cooldown_frames =
            (u64::from(self.sample_rate_hz) * u64::from(SfxCue::WeaponFire.cooldown_ms())) / 1_000;
        if let Some(prev_frame) = self.weapon_last_trigger_frame(weapon)
            && self.total_frames_mixed.saturating_sub(prev_frame) < cooldown_frames
        {
            self.throttled_cues = self.throttled_cues.saturating_add(1);
            if let Some(tx) = drop_tx {
                let _ = tx.try_send(AudioDropPayload::ClipSamples(clip.samples));
            }
            return (false, true);
        }

        let voice =
            ActiveVoice::new_custom_clip(clip, clean_pan, clean_gain, self.next_birth_order);
        self.next_birth_order = self.next_birth_order.saturating_add(1);
        if !self.insert_voice_with_drop(voice, drop_tx) {
            self.throttled_cues = self.throttled_cues.saturating_add(1);
            return (false, true);
        }

        self.record_weapon_trigger_frame(weapon, self.total_frames_mixed);
        (true, true)
    }

    fn retire_finished_voices(&mut self, drop_tx: Option<&mpsc::SyncSender<AudioDropPayload>>) {
        let mut idx = 0_usize;
        while idx < self.voices.len() {
            if self.voices[idx].is_finished() {
                let mut finished = self.voices.swap_remove(idx);
                if let Some(clip) = finished.custom_clip.take()
                    && let Some(tx) = drop_tx
                {
                    let _ = tx.try_send(AudioDropPayload::ClipSamples(clip.samples));
                }
            } else {
                idx += 1;
            }
        }
    }

    #[cfg(test)]
    fn insert_voice(&mut self, voice: ActiveVoice) -> bool {
        self.insert_voice_with_drop(voice, None)
    }

    fn insert_voice_with_drop(
        &mut self,
        mut voice: ActiveVoice,
        drop_tx: Option<&mpsc::SyncSender<AudioDropPayload>>,
    ) -> bool {
        self.retire_finished_voices(drop_tx);
        if self.voices.len() < MAX_MIXER_VOICES {
            self.voices.push(voice);
            return true;
        }

        // Voice pool full (32 voices): steal lowest-priority oldest voice if <= incoming priority
        let victim_idx = self
            .voices
            .iter()
            .enumerate()
            .min_by_key(|(_, v)| (v.priority, v.birth_order))
            .map(|(i, _)| i);

        if let Some(idx) = victim_idx
            && self.voices[idx].priority <= voice.priority
        {
            let mut old = std::mem::replace(&mut self.voices[idx], voice);
            if let Some(clip) = old.custom_clip.take()
                && let Some(tx) = drop_tx
            {
                let _ = tx.try_send(AudioDropPayload::ClipSamples(clip.samples));
            }
            return true;
        }
        if let Some(clip) = voice.custom_clip.take()
            && let Some(tx) = drop_tx
        {
            let _ = tx.try_send(AudioDropPayload::ClipSamples(clip.samples));
        }
        false
    }

    /// Mixes interleaved stereo `f32` samples (`[L0, R0, L1, R1, ...]`) into `out_interleaved`.
    ///
    /// Guarantees every written sample is finite and strictly inside `(-1.0, 1.0)` via the
    /// soft-`tanh` master limiter.
    pub fn mix_stereo_frames(&mut self, out_interleaved: &mut [f32]) {
        self.mix_stereo_frames_with_drop(out_interleaved, None);
    }

    fn mix_stereo_frames_with_drop(
        &mut self,
        out_interleaved: &mut [f32],
        drop_tx: Option<&mpsc::SyncSender<AudioDropPayload>>,
    ) {
        let frames = out_interleaved.len() / 2;
        if frames == 0 {
            return;
        }
        if !self.enabled || self.master_volume <= 0.000_5 {
            out_interleaved.fill(0.0);
            self.peak_level = 0.0;
            self.total_frames_mixed = self.total_frames_mixed.saturating_add(frames as u64);
            // Advance voice playheads silently so voices don't freeze indefinitely while muted
            for v in &mut self.voices {
                #[allow(clippy::cast_possible_truncation)]
                let step = frames.min(u32::MAX as usize) as u32;
                v.sample_idx = v.sample_idx.saturating_add(step);
            }
            self.retire_finished_voices(drop_tx);
            return;
        }

        #[allow(clippy::cast_precision_loss)]
        let inv_sr = 1.0_f32 / self.sample_rate_hz.max(8_000) as f32;
        let master = sanitize_unit(self.master_volume, 0.65);
        let sfx_gain = sanitize_unit(self.sfx_volume, 0.85);
        let interface_gain = sanitize_unit(self.interface_volume, 0.85);
        let music_gain = sanitize_unit(self.music_volume, 0.45);
        let intensity = sanitize_unit(self.combat_intensity, 0.0);
        let mut block_peak = 0.0_f32;

        for frame in out_interleaved.as_chunks_mut::<2>().0 {
            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for voice in &mut self.voices {
                let bus_gain = if voice.custom_clip.is_none() && voice.cue.is_interface_cue() {
                    interface_gain
                } else {
                    sfx_gain
                };
                if bus_gain > 0.000_5 {
                    let (vl, vr) = voice.next_stereo_sample(inv_sr);
                    if vl.is_finite() {
                        sum_l += vl * bus_gain;
                    }
                    if vr.is_finite() {
                        sum_r += vr * bus_gain;
                    }
                } else {
                    voice.sample_idx = voice.sample_idx.saturating_add(1);
                }
            }

            if music_gain > 0.000_5 {
                let (ml, mr) =
                    self.music
                        .next_stereo_sample(self.sample_rate_hz, inv_sr, intensity);
                if ml.is_finite() {
                    sum_l += ml * music_gain;
                }
                if mr.is_finite() {
                    sum_r += mr * music_gain;
                }
            }

            if !sum_l.is_finite() {
                sum_l = 0.0;
            }
            if !sum_r.is_finite() {
                sum_r = 0.0;
            }
            let out_l = soft_limit(sum_l * master);
            let out_r = soft_limit(sum_r * master);
            frame[0] = out_l;
            frame[1] = out_r;
            block_peak = block_peak.max(out_l.abs()).max(out_r.abs());
        }

        self.retire_finished_voices(drop_tx);
        self.total_frames_mixed = self.total_frames_mixed.saturating_add(frames as u64);
        self.peak_level = block_peak;
    }

    /// Mixes `frame_count` stereo frames into `scratch_f32` and encodes tight `s16le` stereo bytes
    /// into `out_bytes` (reusing both buffers with zero per-frame allocations).
    pub fn mix_stereo_s16le(
        &mut self,
        frame_count: usize,
        scratch_f32: &mut Vec<f32>,
        out_bytes: &mut Vec<u8>,
    ) {
        let sample_count = frame_count.saturating_mul(2);
        scratch_f32.resize(sample_count, 0.0);
        self.mix_stereo_frames(scratch_f32);

        out_bytes.clear();
        out_bytes.reserve(sample_count.saturating_mul(2));
        for &sample in scratch_f32.iter() {
            #[allow(clippy::cast_possible_truncation)]
            let pcm = (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
            out_bytes.extend_from_slice(&pcm.to_le_bytes());
        }
    }
}

/// Drops cleanly when all clones of [`SynthAudioEngine`] are released, stopping the audio stream
/// and terminating any active Linux streaming child process so a stalled pipe never hangs teardown.
struct AudioBackendGuard {
    shutdown: Arc<AtomicBool>,
    backend_live: Arc<AtomicBool>,
    reconnecting: Arc<AtomicBool>,
    live_sample_rate: Arc<AtomicU32>,
    live_label: Arc<Mutex<Option<String>>>,
    stop_tx: Option<mpsc::Sender<()>>,
    #[cfg(target_os = "linux")]
    kill_child: Option<Arc<Mutex<Option<Child>>>>,
}

impl fmt::Debug for AudioBackendGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioBackendGuard")
            .field("stopped", &self.shutdown.load(Ordering::Relaxed))
            .field("live", &self.backend_live.load(Ordering::Acquire))
            .field("reconnecting", &self.reconnecting.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl Drop for AudioBackendGuard {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        self.backend_live.store(false, Ordering::Release);
        self.reconnecting.store(false, Ordering::Release);
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        #[cfg(target_os = "linux")]
        if let Some(child_slot) = &self.kill_child
            && let Ok(mut guard) = child_slot.lock()
            && let Some(mut child) = guard.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Pure-Rust `48 kHz` stereo `32`-voice polyphonic cyberpunk audio engine with adaptive music
/// and cross-platform output backends (`cpal` native, single persistent Linux stream, or headless null sink).
#[derive(Clone, Debug)]
pub struct SynthAudioEngine {
    /// User toggle for enabling/muting all procedural audio.
    pub enabled: bool,
    /// Master output volume `[0.0, 1.0]`.
    pub master_volume: f32,
    /// World SFX bus volume `[0.0, 1.0]`.
    pub sfx_volume: f32,
    /// Dedicated UI / interface cues bus volume `[0.0, 1.0]`.
    pub interface_volume: f32,
    /// Procedural dark-cyberpunk ambient + adaptive combat music volume `[0.0, 1.0]`.
    pub music_volume: f32,
    /// Adaptive combat intensity `[0.0, 1.0]` driven by live battlefield activity.
    pub combat_intensity: f32,
    /// Output sample rate in Hz (`48_000` by default, or native `cpal` device rate).
    pub sample_rate_hz: u32,
    /// Whether a live hardware/system audio backend is attached (`false` = silent null sink).
    pub backend_available: bool,
    /// Human-readable active backend status displayed in Settings.
    pub backend_label: String,
    /// Counter of synthesized SFX triggers (useful for diagnostics & tests).
    pub played_cues: u64,
    /// Counter of custom mod WAV weapon SFX triggers played.
    pub played_custom_weapon_cues: u64,
    /// Last cue triggered.
    pub last_cue: Option<SfxCue>,
    /// Last weapon ID triggered via [`Self::play_weapon_at_pan_gain`] / [`Self::play_weapon_spatial`].
    pub last_weapon_sfx: Option<WeaponId>,
    /// Lock-free shared volume/intensity parameters read on every audio block.
    params: Arc<SharedAudioParams>,
    /// Shared real-time 32-voice stereo polyphonic mixer.
    mixer: Arc<Mutex<PolyphonicMixer>>,
    /// Non-blocking UI->audio command channel (avoids RT mixer lock contention & silence dropouts).
    cmd_tx: Option<SharedInbox>,
    /// UI-side shadow set of registered custom weapon SFX IDs (queried without locking `mixer`).
    weapon_clip_ids: Arc<Mutex<BTreeSet<WeaponId>>>,
    /// Canonical off-RT decoded custom weapon clips retained for lock-free map swaps and
    /// pitch-preserving resampling across `cpal` hot-plug sample-rate transitions.
    source_weapon_clips: Arc<Mutex<BTreeMap<WeaponId, DecodedAudioClip>>>,
    /// Keeps the live background audio stream alive until all engine handles drop.
    backend_guard: Option<Arc<AudioBackendGuard>>,
}

impl Default for SynthAudioEngine {
    fn default() -> Self {
        let enabled = true;
        let master_volume = 0.65;
        let sfx_volume = 0.85;
        let interface_volume = 0.85;
        let music_volume = 0.45;
        let params = Arc::new(SharedAudioParams::new(
            enabled,
            master_volume,
            sfx_volume,
            interface_volume,
            music_volume,
        ));
        let mut mixer = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        mixer.set_all_volumes(
            enabled,
            master_volume,
            sfx_volume,
            interface_volume,
            music_volume,
        );
        Self {
            enabled,
            master_volume,
            sfx_volume,
            interface_volume,
            music_volume,
            combat_intensity: 0.0,
            sample_rate_hz: MIXER_SAMPLE_RATE_HZ,
            backend_available: false,
            backend_label: String::from("HEADLESS / SILENT NULL SINK (48kHz 32v MIXER)"),
            played_cues: 0,
            played_custom_weapon_cues: 0,
            last_cue: None,
            last_weapon_sfx: None,
            params,
            mixer: Arc::new(Mutex::new(mixer)),
            cmd_tx: None,
            weapon_clip_ids: Arc::new(Mutex::new(BTreeSet::new())),
            source_weapon_clips: Arc::new(Mutex::new(BTreeMap::new())),
            backend_guard: None,
        }
    }
}

impl SynthAudioEngine {
    /// Constructs a desktop 48 kHz stereo polyphonic synth engine with independent
    /// `master_volume`, world `sfx_volume`, UI `interface_volume`, and `music_volume` controls.
    ///
    /// Output backend selection order:
    /// 1. Headless (`RW_HEADLESS_AUDIO_SILENT`): silent null sink (full mixer active).
    /// 2. Windows/macOS (or Linux compiled with `--features native-audio`): native `cpal` stream.
    /// 3. Default Linux desktop: single persistent `pw-cat`/`paplay`/`aplay` continuous 48 kHz
    ///    s16le stereo stream fed `20 ms` frames by one dedicated mixer thread.
    /// 4. No device available: graceful silent null sink with zero panics.
    #[must_use]
    pub fn with_desktop_backend_all_volumes(
        enabled: bool,
        master_volume: f32,
        sfx_volume: f32,
        interface_volume: f32,
        music_volume: f32,
    ) -> Self {
        let mut engine = Self {
            enabled,
            master_volume: sanitize_unit(master_volume, 0.65),
            sfx_volume: sanitize_unit(sfx_volume, 0.85),
            interface_volume: sanitize_unit(interface_volume, 0.85),
            music_volume: sanitize_unit(music_volume, 0.45),
            ..Self::default()
        };
        engine.sync_params();

        if is_audio_silenced_by_env() {
            return engine;
        }

        // Priority 1: Native `cpal` backend (WASAPI / CoreAudio / Linux --features native-audio)
        #[cfg(any(target_os = "windows", target_os = "macos", feature = "native-audio"))]
        if let Some((label, actual_rate, cmd_tx, guard)) = try_start_cpal_backend(
            Arc::clone(&engine.mixer),
            Arc::clone(&engine.params),
            Arc::clone(&engine.source_weapon_clips),
        ) {
            engine.sample_rate_hz = actual_rate;
            engine.backend_available = true;
            engine.backend_label = label;
            engine.cmd_tx = Some(cmd_tx);
            engine.backend_guard = Some(guard);
            return engine;
        }

        // Priority 2: Single persistent streaming PipeWire / PulseAudio / ALSA pipe on Linux
        #[cfg(target_os = "linux")]
        if let Some((label, cmd_tx, guard)) = try_start_linux_persistent_stream(
            engine.sample_rate_hz,
            Arc::clone(&engine.mixer),
            Arc::clone(&engine.params),
        ) {
            engine.backend_available = true;
            engine.backend_label = label;
            engine.cmd_tx = Some(cmd_tx);
            engine.backend_guard = Some(guard);
            return engine;
        }

        engine
    }

    /// Returns `true` when an active OS/hardware streaming backend handle is currently alive.
    #[must_use]
    pub fn has_live_stream(&self) -> bool {
        self.backend_guard
            .as_ref()
            .is_some_and(|g| g.backend_live.load(Ordering::Acquire))
    }

    /// Synchronizes [`Self::backend_available`], [`Self::backend_label`], and [`Self::sample_rate_hz`]
    /// with the live background output stream so device disconnects recover or degrade cleanly.
    pub fn refresh_backend_status(&mut self) {
        let Some(guard) = &self.backend_guard else {
            return;
        };
        let live_rate = guard.live_sample_rate.load(Ordering::Acquire);
        let rate_changed = live_rate >= 8_000 && live_rate != self.sample_rate_hz;
        if live_rate >= 8_000 {
            self.sample_rate_hz = live_rate;
        }
        if guard.backend_live.load(Ordering::Acquire) {
            self.backend_available = true;
            if let Ok(mut lbl) = guard.live_label.lock()
                && let Some(updated) = lbl.take()
            {
                self.backend_label = updated;
            }
            if rate_changed {
                let resampled = self
                    .source_weapon_clips
                    .lock()
                    .ok()
                    .filter(|m| !m.is_empty())
                    .map(|src| Arc::new(resample_clip_map(&src, self.sample_rate_hz)));
                if let Some(arc_map) = resampled {
                    let _ = self.try_send_command(AudioCommand::SetWeaponClips(arc_map));
                }
            }
        } else if guard.reconnecting.load(Ordering::Acquire) {
            self.backend_available = false;
            self.backend_label = String::from("RECONNECTING AUDIO DEVICE... (48kHz 32v MIXER)");
        } else {
            self.backend_available = false;
            self.backend_label = String::from("DISCONNECTED / SILENT NULL SINK (48kHz 32v MIXER)");
            self.backend_guard = None;
            self.cmd_tx = None;
        }
    }

    /// Synchronizes public volume/enable/intensity fields strictly via lock-free atomics into the
    /// running mixer thread — NEVER locks the internal mixer mutex at `144 Hz` (eliminating `cpal`
    /// `try_lock()` dropouts!).
    pub fn sync_params(&self) {
        self.params.store_all(
            self.enabled,
            self.master_volume,
            self.sfx_volume,
            self.interface_volume,
            self.music_volume,
            self.combat_intensity,
        );
    }

    /// Live-updates audio enable + master/SFX/music volumes (`[0.0, 1.0]`) into the running mixer,
    /// preserving the current [`Self::interface_volume`].
    pub fn set_volumes(&mut self, enabled: bool, master: f32, sfx: f32, music: f32) {
        self.enabled = enabled;
        self.master_volume = sanitize_unit(master, 0.65);
        self.sfx_volume = sanitize_unit(sfx, 0.85);
        self.music_volume = sanitize_unit(music, 0.45);
        self.sync_params();
        self.refresh_backend_status();
    }

    /// Live-updates audio enable + independent `master`, world `sfx`, UI `interface`, and `music`
    /// volumes (`[0.0, 1.0]`) into the running mixer.
    pub fn set_all_volumes(
        &mut self,
        enabled: bool,
        master: f32,
        sfx: f32,
        interface: f32,
        music: f32,
    ) {
        self.enabled = enabled;
        self.master_volume = sanitize_unit(master, 0.65);
        self.sfx_volume = sanitize_unit(sfx, 0.85);
        self.interface_volume = sanitize_unit(interface, 0.85);
        self.music_volume = sanitize_unit(music, 0.45);
        self.sync_params();
        self.refresh_backend_status();
    }

    /// Live-updates the dedicated UI / interface volume (`[0.0, 1.0]`) independently of world SFX.
    pub fn set_interface_volume(&mut self, interface: f32) {
        self.interface_volume = sanitize_unit(interface, 0.85);
        self.sync_params();
    }

    /// Cycles the procedural cyberpunk music synthesizer to the next dystopian motif/key (`Ctrl+N`,
    /// lock-free across the active audio thread across [`MUSIC_TRACK_COUNT`] = `4` distinct tracks).
    pub fn next_music_track(&self) {
        let _ = self.params.next_music_track();
    }

    /// Returns the currently selected procedural cyberpunk music track index (`0..MUSIC_TRACK_COUNT`).
    #[must_use]
    pub fn music_track_index(&self) -> u8 {
        self.params.load_music_track()
    }

    /// Returns the human-readable title of the currently active procedural music track.
    #[must_use]
    pub fn current_music_track_name(&self) -> &'static str {
        music_track_title(self.music_track_index())
    }

    /// Live-updates adaptive combat intensity (`0.0` = ambient dark synth, `1.0` = full combat drive).
    pub fn set_combat_intensity(&mut self, intensity: f32) {
        self.combat_intensity = sanitize_unit(intensity, 0.0);
        self.sync_params();
    }

    /// Updates match pause state (`true` ducks battlefield world SFX and drops combat music
    /// intensity to calm ambient while keeping crisp UI/interface clicks audible).
    pub fn set_paused(&self, paused: bool) {
        self.params.set_paused(paused);
    }

    /// Returns `true` when battlefield audio is currently paused.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.params.is_paused()
    }

    /// Updates OS window focus state (`false` cleanly silences backgrounded audio output and
    /// restores immediately on focus regain).
    pub fn set_window_focused(&self, focused: bool) {
        self.params.set_window_focused(focused);
    }

    /// Returns `true` when the desktop window is currently focused.
    #[must_use]
    pub fn is_window_focused(&self) -> bool {
        self.params.is_window_focused()
    }

    fn try_send_command(&self, cmd: AudioCommand) -> Result<(), AudioCommand> {
        let Some(tx_arc) = &self.cmd_tx else {
            return Err(cmd);
        };
        if let Ok(mut inbox) = tx_arc.lock() {
            if matches!(
                cmd,
                AudioCommand::PlayCue { .. } | AudioCommand::PlayWeapon { .. }
            ) && !self.has_live_stream()
            {
                return Ok(());
            }
            inbox.push(cmd);
            Ok(())
        } else {
            Err(cmd)
        }
    }

    /// Triggers a centered procedural synth SFX cue (`pan = 0.0`). Never blocks or panics.
    pub fn trigger(&mut self, cue: SfxCue) {
        self.play_at_pan_gain(cue, 0.0, 1.0);
    }

    /// Triggers a stereo-panned SFX cue (`pan` in `[-1.0, 1.0]`: `-1.0` left, `+1.0` right).
    pub fn play_at_pan(&mut self, cue: SfxCue, pan: f32) {
        self.play_at_pan_gain(cue, pan, 1.0);
    }

    /// Triggers a stereo-panned SFX cue with explicit distance attenuation `gain` (`[0.0, 1.5]`).
    pub fn play_at_pan_gain(&mut self, cue: SfxCue, pan: f32, gain: f32) {
        self.sync_params();
        self.refresh_backend_status();
        let master = sanitize_unit(self.master_volume, 0.65);
        let bus_vol = if cue.is_interface_cue() {
            sanitize_unit(self.interface_volume, 0.85)
        } else {
            sanitize_unit(self.sfx_volume, 0.80)
        };
        if !self.enabled
            || !self.params.is_window_focused()
            || (self.params.is_paused() && !cue.is_interface_cue())
            || master <= 0.001
            || bus_vol <= 0.001
            || !gain.is_finite()
            || gain <= 0.02
        {
            return;
        }
        let clean_pan = sanitize_range(pan, -1.0, 1.0, 0.0);
        let clean_gain = sanitize_range(gain, 0.0, 2.0, 0.0);
        self.played_cues = self.played_cues.saturating_add(1);
        self.last_cue = Some(cue);

        if self
            .try_send_command(AudioCommand::PlayCue {
                cue,
                pan: clean_pan,
                gain: clean_gain,
            })
            .is_ok()
        {
            return;
        }
        if let Ok(mut mixer) = self.mixer.lock() {
            let (enabled, master, sfx, music, intensity) = self.params.load_all();
            let interface = self.params.load_interface_volume();
            let track = self.params.load_music_track();
            mixer.set_all_volumes(enabled, master, sfx, interface, music);
            mixer.set_combat_intensity(intensity);
            mixer.set_music_track(track);
            let _ = mixer.play_at_pan_gain(cue, clean_pan, clean_gain);
        }
    }

    /// Triggers a spatialized world-space SFX cue panned by world X relative to `camera_center`
    /// and attenuated smoothly by world distance.
    pub fn play_spatial(
        &mut self,
        cue: SfxCue,
        world_pos: [f32; 2],
        camera_center: [f32; 2],
        audible_radius: f32,
    ) {
        let (pan, attenuation) =
            spatial_pan_and_attenuation(world_pos, camera_center, audible_radius);
        if !attenuation.is_finite() || attenuation < 0.04 {
            return;
        }
        self.play_at_pan_gain(cue, pan, attenuation);
    }

    /// Decodes and registers all custom mod WAV weapon SFX from `weapon_sfx` at the mixer's active
    /// sample rate, replacing any previously loaded mod weapon clips cleanly.
    ///
    /// Valid clips always install; any corrupt or missing optional WAVs are returned as non-fatal
    /// warnings (`[H-9]`).
    pub fn load_mod_weapon_sfx(&mut self, weapon_sfx: &BTreeMap<WeaponId, PathBuf>) -> Vec<String> {
        let (clips, warnings) = self.decode_weapon_sfx(weapon_sfx);
        if warnings.is_empty() || !clips.is_empty() {
            self.install_weapon_sfx(clips);
        }
        warnings
    }

    pub(crate) fn decode_weapon_sfx(
        &self,
        weapon_sfx: &BTreeMap<WeaponId, PathBuf>,
    ) -> (BTreeMap<WeaponId, DecodedAudioClip>, Vec<String>) {
        let mut decoded = BTreeMap::new();
        let mut warnings = Vec::new();
        for (&weapon_id, path) in weapon_sfx {
            match decode_wav_pcm_file(path, self.sample_rate_hz) {
                Ok(clip) => {
                    decoded.insert(weapon_id, clip);
                }
                Err(err) => {
                    warnings.push(format!("{} ({weapon_id:?}): {err}", path.display()));
                }
            }
        }
        (decoded, warnings)
    }

    pub(crate) fn install_weapon_sfx(&mut self, decoded: BTreeMap<WeaponId, DecodedAudioClip>) {
        if let Ok(mut ids) = self.weapon_clip_ids.lock() {
            *ids = decoded.keys().copied().collect();
        }
        if let Ok(mut src) = self.source_weapon_clips.lock() {
            src.clone_from(&decoded);
        }
        let prebuilt = Arc::new(decoded);
        if let Err(AudioCommand::SetWeaponClips(fallback_clips)) =
            self.try_send_command(AudioCommand::SetWeaponClips(prebuilt))
            && let Ok(mut mixer) = self.mixer.lock()
        {
            mixer.set_weapon_clips((*fallback_clips).clone());
        }
    }

    /// Returns the number of currently registered custom mod weapon WAV clips.
    #[must_use]
    pub fn custom_weapon_sfx_count(&self) -> usize {
        if self.cmd_tx.is_some() {
            return self.weapon_clip_ids.lock().map_or(0, |ids| ids.len());
        }
        self.mixer.lock().map_or(0, |m| m.weapon_clip_count())
    }

    /// Returns `true` if `weapon` currently has a custom decoded mod WAV clip registered.
    #[must_use]
    pub fn has_weapon_sfx(&self, weapon: WeaponId) -> bool {
        if self.cmd_tx.is_some() {
            return self
                .weapon_clip_ids
                .lock()
                .is_ok_and(|ids| ids.contains(&weapon));
        }
        self.mixer.lock().is_ok_and(|m| m.has_weapon_clip(weapon))
    }

    /// Triggers weapon fire audio for `weapon` at stereo `pan` and `gain`, playing the custom mod
    /// WAV clip when registered or falling back seamlessly to procedural [`SfxCue::WeaponFire`].
    ///
    /// Returns `true` if a custom mod WAV clip was dispatched (not throttled/muted).
    pub fn play_weapon_at_pan_gain(&mut self, weapon: WeaponId, pan: f32, gain: f32) -> bool {
        self.sync_params();
        self.refresh_backend_status();
        let master = sanitize_unit(self.master_volume, 0.65);
        let sfx_vol = sanitize_unit(self.sfx_volume, 0.80);
        if !self.enabled
            || !self.params.is_window_focused()
            || self.params.is_paused()
            || master <= 0.001
            || sfx_vol <= 0.001
            || !gain.is_finite()
            || gain <= 0.02
        {
            return false;
        }
        let clean_pan = sanitize_range(pan, -1.0, 1.0, 0.0);
        let clean_gain = sanitize_range(gain, 0.0, 2.0, 0.0);
        self.played_cues = self.played_cues.saturating_add(1);
        self.last_cue = Some(SfxCue::WeaponFire);
        self.last_weapon_sfx = Some(weapon);

        if self
            .try_send_command(AudioCommand::PlayWeapon {
                weapon,
                pan: clean_pan,
                gain: clean_gain,
            })
            .is_ok()
        {
            let has_custom = self
                .weapon_clip_ids
                .lock()
                .is_ok_and(|ids| ids.contains(&weapon));
            if has_custom {
                self.played_custom_weapon_cues = self.played_custom_weapon_cues.saturating_add(1);
            }
            return has_custom;
        }

        let mut played_custom = false;
        if let Ok(mut mixer) = self.mixer.lock() {
            let (enabled, master, sfx, music, intensity) = self.params.load_all();
            let interface = self.params.load_interface_volume();
            let track = self.params.load_music_track();
            mixer.set_all_volumes(enabled, master, sfx, interface, music);
            mixer.set_combat_intensity(intensity);
            mixer.set_music_track(track);
            let (spawned, used_custom) =
                mixer.play_weapon_at_pan_gain(weapon, clean_pan, clean_gain);
            if spawned && used_custom {
                played_custom = true;
            }
        }
        if played_custom {
            self.played_custom_weapon_cues = self.played_custom_weapon_cues.saturating_add(1);
        }
        played_custom
    }

    /// Triggers spatialized world-space weapon fire audio for `weapon`, using its registered
    /// custom mod WAV clip if present or falling back to procedural [`SfxCue::WeaponFire`].
    pub fn play_weapon_spatial(
        &mut self,
        weapon: WeaponId,
        world_pos: [f32; 2],
        camera_center: [f32; 2],
        audible_radius: f32,
    ) {
        let (pan, attenuation) =
            spatial_pan_and_attenuation(world_pos, camera_center, audible_radius);
        if !attenuation.is_finite() || attenuation < 0.04 {
            return;
        }
        let _ = self.play_weapon_at_pan_gain(weapon, pan, attenuation);
    }

    /// Renders interleaved stereo `f32` frames (`[L0, R0, ...]`) synchronously from the live mixer.
    /// Useful for headless metering and unit tests.
    pub fn mix_stereo_frames(&mut self, out_interleaved: &mut [f32]) {
        self.sync_params();
        if let Ok(mut mixer) = self.mixer.lock() {
            let (enabled, master, sfx, music, intensity) = self.params.load_all();
            let interface = self.params.load_interface_volume();
            let track = self.params.load_music_track();
            mixer.set_all_volumes(enabled, master, sfx, interface, music);
            mixer.set_combat_intensity(intensity);
            mixer.set_music_track(track);
            mixer.mix_stereo_frames(out_interleaved);
        }
    }

    /// Returns the number of currently active SFX voices in the polyphonic mixer (`0..=32`).
    #[must_use]
    pub fn active_voice_count(&self) -> usize {
        self.mixer.lock().map_or(0, |m| m.active_voice_count())
    }

    /// Returns the peak mixed output amplitude observed on the latest audio block (`[0.0, 1.0)`).
    #[must_use]
    pub fn peak_level(&self) -> f32 {
        self.mixer.lock().map_or(0.0, |m| m.peak_level())
    }

    /// Returns total cues throttled by cooldown or voice priority rules.
    #[must_use]
    pub fn throttled_cues(&self) -> u64 {
        self.mixer.lock().map_or(0, |m| m.throttled_cues())
    }

    /// Synthesizes mono `f32` PCM samples (`[-1.0, 1.0]`) for `cue` at `self.sample_rate_hz`.
    #[must_use]
    pub fn synthesize_pcm(&self, cue: SfxCue) -> Vec<f32> {
        let mut voice = ActiveVoice::new(cue, self.sample_rate_hz, 0.0, 1.0, 1);
        let count = voice.total_samples as usize;
        let mut out = Vec::with_capacity(count);
        #[allow(clippy::cast_precision_loss)]
        let inv_sr = 1.0_f32 / self.sample_rate_hz.max(8_000) as f32;
        let bus = if cue.is_interface_cue() {
            sanitize_unit(self.interface_volume, 0.85)
        } else {
            sanitize_unit(self.sfx_volume, 0.85)
        };
        let vol = sanitize_unit(self.master_volume, 0.65) * bus;
        for _ in 0..count {
            let (l, r) = voice.next_stereo_sample(inv_sr);
            out.push(soft_limit((l + r) * 0.707_106_77 * vol));
        }
        out
    }
}

fn is_audio_silenced_by_env() -> bool {
    env::var_os("RW_HEADLESS_AUDIO_SILENT").is_some()
}

// ================================================================================================
// Cross-platform native `cpal` backend (Windows WASAPI, macOS CoreAudio, Linux --features native-audio)
// ================================================================================================

#[cfg(any(target_os = "windows", target_os = "macos", feature = "native-audio"))]
fn is_supported_cpal_format(format: cpal::SampleFormat) -> bool {
    matches!(
        format,
        cpal::SampleFormat::F32
            | cpal::SampleFormat::F64
            | cpal::SampleFormat::I16
            | cpal::SampleFormat::U16
            | cpal::SampleFormat::I24
            | cpal::SampleFormat::U24
            | cpal::SampleFormat::I32
            | cpal::SampleFormat::U32
            | cpal::SampleFormat::I8
            | cpal::SampleFormat::U8
    )
}

#[cfg(any(target_os = "windows", target_os = "macos", feature = "native-audio"))]
fn select_cpal_output_config(device: &cpal::Device) -> Option<cpal::SupportedStreamConfig> {
    use cpal::traits::DeviceTrait;

    if let Ok(default_cfg) = device.default_output_config()
        && is_supported_cpal_format(default_cfg.sample_format())
    {
        return Some(default_cfg);
    }
    let ranges = device.supported_output_configs().ok()?;
    let mut best: Option<(u8, cpal::SupportedStreamConfig)> = None;
    for range in ranges {
        let priority = match range.sample_format() {
            cpal::SampleFormat::F32 => 5,
            cpal::SampleFormat::I16 => 4,
            cpal::SampleFormat::I24 => 3,
            cpal::SampleFormat::I32 | cpal::SampleFormat::F64 => 2,
            fmt if is_supported_cpal_format(fmt) => 1,
            _ => continue,
        };
        let candidate = range
            .try_with_sample_rate(MIXER_SAMPLE_RATE_HZ)
            .unwrap_or_else(|| range.with_max_sample_rate());
        let stereo_bonus = u8::from(candidate.channels() == 2);
        let score = priority * 2 + stereo_bonus;
        if best
            .as_ref()
            .is_none_or(|(best_score, _)| score > *best_score)
        {
            best = Some((score, candidate));
        }
    }
    best.map(|(_, cfg)| cfg)
}

#[cfg(any(target_os = "windows", target_os = "macos", feature = "native-audio"))]
#[allow(clippy::too_many_arguments)]
fn build_cpal_typed_stream<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    channels: usize,
    mixer: Arc<Mutex<PolyphonicMixer>>,
    params: Arc<SharedAudioParams>,
    cmd_rx: SharedInbox,
    drop_tx: mpsc::SyncSender<AudioDropPayload>,
    err_tx: mpsc::Sender<String>,
) -> Result<cpal::Stream, cpal::Error>
where
    T: cpal::SizedSample + cpal::FromSample<f32>,
{
    use cpal::OutputCallbackInfo;
    use cpal::traits::DeviceTrait;

    // Pre-allocated fixed scratch buffer: NEVER resized inside the OS RT audio callback!
    let mut stereo_scratch = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
    device.build_output_stream(
        config,
        move |data: &mut [T], _: &OutputCallbackInfo| {
            let ch = channels.max(1);
            let total_frames = data.len() / ch;
            if total_frames == 0 {
                return;
            }
            let mut mixer_guard = mixer.try_lock().ok();
            if let Some(guard) = mixer_guard.as_deref_mut() {
                if let Ok(mut inbox) = cmd_rx.try_lock() {
                    inbox.begin_block(guard, &params, Some(&drop_tx));
                } else {
                    guard.apply_parameters(&params);
                }
            }

            let mut frame_offset = 0_usize;
            while frame_offset < total_frames {
                let chunk_frames = (total_frames - frame_offset).min(STREAM_CHUNK_FRAMES);
                let scratch_slice = &mut stereo_scratch[..chunk_frames * 2];
                if let Some(guard) = mixer_guard.as_deref_mut() {
                    guard.mix_stereo_frames_with_drop(scratch_slice, Some(&drop_tx));
                } else {
                    scratch_slice.fill(0.0);
                }
                let out_start = frame_offset * ch;
                let out_end = (frame_offset + chunk_frames) * ch;
                for (idx, out_frame) in data[out_start..out_end].chunks_exact_mut(ch).enumerate() {
                    let l = scratch_slice[idx * 2];
                    let r = scratch_slice[idx * 2 + 1];
                    match ch {
                        1 => {
                            out_frame[0] = T::from_sample(f32::midpoint(l, r));
                        }
                        2 => {
                            out_frame[0] = T::from_sample(l);
                            out_frame[1] = T::from_sample(r);
                        }
                        _ => {
                            out_frame[0] = T::from_sample(l);
                            out_frame[1] = T::from_sample(r);
                            for slot in &mut out_frame[2..] {
                                *slot = T::from_sample(0.0_f32);
                            }
                        }
                    }
                }
                frame_offset += chunk_frames;
            }
        },
        move |err| {
            tracing::warn!(error = %err, "cpal audio output stream error; signaling recovery");
            let _ = err_tx.send(err.to_string());
        },
        None,
    )
}

#[cfg(any(target_os = "windows", target_os = "macos", feature = "native-audio"))]
#[allow(clippy::too_many_arguments)]
fn open_cpal_output_stream(
    host: &cpal::Host,
    mixer: &Arc<Mutex<PolyphonicMixer>>,
    params: &Arc<SharedAudioParams>,
    source_clips: &Arc<Mutex<BTreeMap<WeaponId, DecodedAudioClip>>>,
    cmd_rx: &SharedInbox,
    drop_tx: &mpsc::SyncSender<AudioDropPayload>,
    event_tx: &mpsc::Sender<String>,
) -> Option<(cpal::Stream, String, u32)> {
    use cpal::traits::{HostTrait, StreamTrait};
    use cpal::{SampleFormat, StreamConfig};

    let device = host.default_output_device()?;
    let supported = select_cpal_output_config(&device)?;
    let sample_format = supported.sample_format();
    let config: StreamConfig = supported.into();
    let device_rate = config.sample_rate.max(8_000);
    let channels = usize::from(config.channels).max(1);

    // Resample cached mod WAV clips off the RT thread before starting the reopened stream
    // so hot-plugging across different hardware sample rates (`48k -> 44.1k`) never pitch-shifts!
    let src_snapshot = source_clips.lock().ok().map(|s| s.clone());
    if let Ok(mut guard) = mixer.lock() {
        if let Some(src) = src_snapshot.as_ref() {
            guard.set_sample_rate_with_sources(device_rate, src);
        } else {
            guard.set_sample_rate(device_rate);
        }
    }

    let m = Arc::clone(mixer);
    let p = Arc::clone(params);
    let rx = Arc::clone(cmd_rx);
    let dtx = drop_tx.clone();
    let etx = event_tx.clone();

    let stream_res = match sample_format {
        SampleFormat::F32 => {
            build_cpal_typed_stream::<f32>(&device, config, channels, m, p, rx, dtx, etx)
        }
        SampleFormat::F64 => {
            build_cpal_typed_stream::<f64>(&device, config, channels, m, p, rx, dtx, etx)
        }
        SampleFormat::I16 => {
            build_cpal_typed_stream::<i16>(&device, config, channels, m, p, rx, dtx, etx)
        }
        SampleFormat::U16 => {
            build_cpal_typed_stream::<u16>(&device, config, channels, m, p, rx, dtx, etx)
        }
        SampleFormat::I24 => {
            build_cpal_typed_stream::<cpal::I24>(&device, config, channels, m, p, rx, dtx, etx)
        }
        SampleFormat::U24 => {
            build_cpal_typed_stream::<cpal::U24>(&device, config, channels, m, p, rx, dtx, etx)
        }
        SampleFormat::I32 => {
            build_cpal_typed_stream::<i32>(&device, config, channels, m, p, rx, dtx, etx)
        }
        SampleFormat::U32 => {
            build_cpal_typed_stream::<u32>(&device, config, channels, m, p, rx, dtx, etx)
        }
        SampleFormat::I8 => {
            build_cpal_typed_stream::<i8>(&device, config, channels, m, p, rx, dtx, etx)
        }
        SampleFormat::U8 => {
            build_cpal_typed_stream::<u8>(&device, config, channels, m, p, rx, dtx, etx)
        }
        _ => return None,
    };

    let stream = stream_res.ok()?;
    if stream.play().is_err() {
        drop(stream);
        return None;
    }
    let host_id = host.id();
    let label = format!("LIVE // cpal {host_id} ({device_rate} Hz, {channels}ch, {sample_format})");
    Some((stream, label, device_rate))
}

#[cfg(any(target_os = "windows", target_os = "macos", feature = "native-audio"))]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_cpal_audio_thread(
    mixer: &Arc<Mutex<PolyphonicMixer>>,
    params: &Arc<SharedAudioParams>,
    source_clips: &Arc<Mutex<BTreeMap<WeaponId, DecodedAudioClip>>>,
    cmd_rx: &SharedInbox,
    thread_shutdown: &AtomicBool,
    thread_live: &AtomicBool,
    thread_reconnecting: &AtomicBool,
    live_sample_rate: &AtomicU32,
    live_label: &Mutex<Option<String>>,
    init_tx: &mpsc::SyncSender<Option<(String, u32)>>,
    stop_rx: &mpsc::Receiver<()>,
) {
    const RECONNECT_BACKOFF_MS: [u64; 5] = [250, 500, 1_000, 1_500, 2_000];
    let fail = || {
        thread_reconnecting.store(false, Ordering::Release);
        thread_live.store(false, Ordering::Release);
        let _ = init_tx.send(None);
    };
    if thread_shutdown.load(Ordering::Acquire) {
        fail();
        return;
    }
    let host = cpal::default_host();
    let (drop_tx, drop_rx) = mpsc::sync_channel::<AudioDropPayload>(256);
    let (event_tx, event_rx) = mpsc::channel::<String>();

    let Some((active_stream, label, device_rate)) = open_cpal_output_stream(
        &host,
        mixer,
        params,
        source_clips,
        cmd_rx,
        &drop_tx,
        &event_tx,
    ) else {
        fail();
        return;
    };
    if thread_shutdown.load(Ordering::Acquire) {
        drop(active_stream);
        fail();
        return;
    }
    live_sample_rate.store(device_rate, Ordering::Release);
    if init_tx.send(Some((label, device_rate))).is_err() {
        drop(active_stream);
        thread_live.store(false, Ordering::Release);
        return;
    }

    // A stop can arrive after disconnection but before a replacement is opened.
    let mut active_stream = Some(active_stream);
    // Supervise the stream: drop old clip tables off the RT thread and recover from device
    // disconnects (USB headset unplug / OS default-device switch) with bounded backoff!
    loop {
        while drop_rx.try_recv().is_ok() {}
        if thread_shutdown.load(Ordering::Acquire) || stop_rx.try_recv().is_ok() {
            break;
        }
        match event_rx.recv_timeout(Duration::from_millis(120)) {
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Ok(reason) => {
                tracing::warn!(
                    error = %reason,
                    "cpal stream invalidated; dropping dead stream and reopening default output device"
                );
                drop(active_stream.take());
                thread_live.store(false, Ordering::Release);
                thread_reconnecting.store(true, Ordering::Release);
                // Only errors use this channel. Shutdown has its own interruptible wait.
                while event_rx.try_recv().is_ok() {}
                let mut stop_seen = false;
                let mut reopened = None;
                for &delay_ms in &RECONNECT_BACKOFF_MS {
                    while drop_rx.try_recv().is_ok() {}
                    if thread_shutdown.load(Ordering::Acquire)
                        || stop_rx
                            .recv_timeout(Duration::from_millis(delay_ms))
                            .is_ok()
                    {
                        stop_seen = true;
                        break;
                    }
                    if let Some(next_stream) = open_cpal_output_stream(
                        &host,
                        mixer,
                        params,
                        source_clips,
                        cmd_rx,
                        &drop_tx,
                        &event_tx,
                    ) {
                        reopened = Some(next_stream);
                        break;
                    }
                }
                if stop_seen || thread_shutdown.load(Ordering::Acquire) {
                    break;
                }
                if let Some((new_stream, new_label, new_rate)) = reopened {
                    active_stream = Some(new_stream);
                    live_sample_rate.store(new_rate, Ordering::Release);
                    if let Ok(mut lbl) = live_label.lock() {
                        *lbl = Some(new_label);
                    }
                    thread_reconnecting.store(false, Ordering::Release);
                    thread_live.store(true, Ordering::Release);
                } else {
                    thread_reconnecting.store(false, Ordering::Release);
                    thread_live.store(false, Ordering::Release);
                    return;
                }
            }
        }
    }
    thread_reconnecting.store(false, Ordering::Release);
    thread_live.store(false, Ordering::Release);
    drop(active_stream);
    while drop_rx.try_recv().is_ok() {}
}

#[cfg(any(target_os = "windows", target_os = "macos", feature = "native-audio"))]
fn try_start_cpal_backend(
    mixer: Arc<Mutex<PolyphonicMixer>>,
    params: Arc<SharedAudioParams>,
    source_clips: Arc<Mutex<BTreeMap<WeaponId, DecodedAudioClip>>>,
) -> Option<(String, u32, SharedInbox, Arc<AudioBackendGuard>)> {
    let shutdown = Arc::new(AtomicBool::new(false));
    let thread_shutdown = Arc::clone(&shutdown);
    let backend_live = Arc::new(AtomicBool::new(true));
    let thread_live = Arc::clone(&backend_live);
    let reconnecting = Arc::new(AtomicBool::new(false));
    let thread_reconnecting = Arc::clone(&reconnecting);
    let live_sample_rate = Arc::new(AtomicU32::new(MIXER_SAMPLE_RATE_HZ));
    let thread_rate = Arc::clone(&live_sample_rate);
    let live_label = Arc::new(Mutex::new(None::<String>));
    let thread_label = Arc::clone(&live_label);
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let (init_tx, init_rx) = mpsc::sync_channel::<Option<(String, u32)>>(1);
    let cmd_tx = SharedInbox::default();
    let shared_cmd_rx = Arc::clone(&cmd_tx);

    let spawn_res = thread::Builder::new()
        .name(String::from("rw-cpal-audio"))
        .spawn(move || {
            run_cpal_audio_thread(
                &mixer,
                &params,
                &source_clips,
                &shared_cmd_rx,
                &thread_shutdown,
                &thread_live,
                &thread_reconnecting,
                &thread_rate,
                &thread_label,
                &init_tx,
                &stop_rx,
            );
        });

    if spawn_res.is_err() {
        backend_live.store(false, Ordering::Release);
        return None;
    }

    if let Ok(Some((label, actual_rate))) = init_rx.recv_timeout(Duration::from_millis(800)) {
        let guard = Arc::new(AudioBackendGuard {
            shutdown,
            backend_live,
            reconnecting,
            live_sample_rate,
            live_label,
            stop_tx: Some(stop_tx),
            #[cfg(target_os = "linux")]
            kill_child: None,
        });
        Some((label, actual_rate, cmd_tx, guard))
    } else {
        shutdown.store(true, Ordering::Release);
        backend_live.store(false, Ordering::Release);
        let _ = stop_tx.send(());
        None
    }
}

// ================================================================================================
// Default Linux persistent streaming pipe backend (ONE persistent process, 20 ms stereo frames)
// ================================================================================================

#[cfg(target_os = "linux")]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum LinuxStreamDriver {
    PwCat,
    Paplay,
    Aplay,
}

#[cfg(target_os = "linux")]
impl LinuxStreamDriver {
    const fn label(self) -> &'static str {
        match self {
            Self::PwCat => "PipeWire stream (pw-cat 48kHz stereo)",
            Self::Paplay => "PulseAudio stream (paplay 48kHz stereo)",
            Self::Aplay => "ALSA stream (aplay 48kHz stereo)",
        }
    }

    fn spawn_persistent(self, sample_rate_hz: u32) -> std::io::Result<Child> {
        let rate = sample_rate_hz.to_string();
        let mut cmd = match self {
            Self::PwCat => {
                let mut c = Command::new("pw-cat");
                c.args([
                    "--playback",
                    "--raw",
                    "--format",
                    "s16",
                    "--rate",
                    &rate,
                    "--channels",
                    "2",
                    "--latency",
                    "20ms",
                    "-",
                ]);
                c
            }
            Self::Paplay => {
                let mut c = Command::new("paplay");
                c.args([
                    "--raw",
                    "--format=s16le",
                    &format!("--rate={rate}"),
                    "--channels=2",
                    "--latency-msec=20",
                ]);
                c
            }
            Self::Aplay => {
                let mut c = Command::new("aplay");
                c.args([
                    "-q",
                    "-t",
                    "raw",
                    "-f",
                    "S16_LE",
                    "-r",
                    &rate,
                    "-c",
                    "2",
                    "--buffer-time=40000",
                ]);
                c
            }
        };
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
    }
}

#[cfg(target_os = "linux")]
fn find_executable_in_path(binary: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| dir.join(binary).is_file())
}

#[cfg(target_os = "linux")]
fn has_pipewire_socket() -> bool {
    let remote = env::var("PIPEWIRE_REMOTE")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| String::from("pipewire-0"));
    if Path::new(&remote).is_absolute() && Path::new(&remote).exists() {
        return true;
    }
    if let Ok(pw_dir) = env::var("PIPEWIRE_RUNTIME_DIR")
        && !pw_dir.is_empty()
        && Path::new(&pw_dir).join(&remote).exists()
    {
        return true;
    }
    env::var("XDG_RUNTIME_DIR").is_ok_and(|dir| Path::new(&dir).join(&remote).exists())
}

#[cfg(target_os = "linux")]
fn has_pulse_session() -> bool {
    if env::var_os("PULSE_SERVER").is_some() {
        return true;
    }
    env::var("XDG_RUNTIME_DIR")
        .is_ok_and(|dir| Path::new(&dir).join("pulse").join("native").exists())
}

#[cfg(target_os = "linux")]
fn has_alsa_devices() -> bool {
    let snd = Path::new("/dev/snd");
    snd.is_dir() && fs::read_dir(snd).is_ok_and(|mut entries| entries.next().is_some())
}

#[cfg(target_os = "linux")]
fn has_live_linux_audio_session() -> bool {
    if is_audio_silenced_by_env() {
        return false;
    }
    let has_display = env::var_os("DISPLAY").is_some() || env::var_os("WAYLAND_DISPLAY").is_some();
    if !has_display {
        return false;
    }
    has_pipewire_socket() || has_pulse_session() || has_alsa_devices()
}

#[cfg(target_os = "linux")]
fn detect_linux_stream_drivers() -> Vec<LinuxStreamDriver> {
    if !has_live_linux_audio_session() {
        return Vec::new();
    }
    let mut candidates = Vec::with_capacity(3);
    if has_pipewire_socket() && find_executable_in_path("pw-cat") {
        candidates.push(LinuxStreamDriver::PwCat);
    }
    if has_pulse_session() && find_executable_in_path("paplay") {
        candidates.push(LinuxStreamDriver::Paplay);
    }
    if has_alsa_devices() && find_executable_in_path("aplay") {
        candidates.push(LinuxStreamDriver::Aplay);
    }
    candidates
}

#[cfg(target_os = "linux")]
struct LinuxAudioPipe {
    blocks: mpsc::SyncSender<Vec<u8>>,
    completed: mpsc::Receiver<Vec<u8>>,
    child_slot: Arc<Mutex<Option<Child>>>,
}

#[cfg(target_os = "linux")]
impl LinuxAudioPipe {
    fn spawn(
        driver: LinuxStreamDriver,
        sample_rate_hz: u32,
        child_slot: Arc<Mutex<Option<Child>>>,
        shutdown: &AtomicBool,
    ) -> Option<Self> {
        let mut child = driver.spawn_persistent(sample_rate_hz).ok()?;
        let Some(mut stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        };
        if shutdown.load(Ordering::Acquire) {
            drop(stdin);
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        if let Ok(mut guard) = child_slot.lock() {
            if let Some(mut old) = guard.replace(child) {
                let _ = old.kill();
                let _ = old.wait();
            }
        } else {
            drop(stdin);
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        // One block in flight. A child can stay alive indefinitely with a full
        // pipe, so the mixer must be able to time out and close that child.
        let (blocks, input) = mpsc::sync_channel::<Vec<u8>>(1);
        let (done, completed) = mpsc::sync_channel(1);
        let mut pipe = Self {
            blocks,
            completed,
            child_slot,
        };
        if thread::Builder::new()
            .name("rw-audio-pipe".into())
            .spawn(move || {
                while let Ok(block) = input.recv() {
                    if stdin.write_all(&block).is_err() || done.send(block).is_err() {
                        break;
                    }
                }
            })
            .is_err()
        {
            pipe.terminate();
            return None;
        }
        Some(pipe)
    }

    fn write_block(&self, pcm: &mut Vec<u8>) -> bool {
        if self.blocks.try_send(std::mem::take(pcm)).is_err() {
            return false;
        }
        let Ok(buffer) = self.completed.recv_timeout(Duration::from_millis(250)) else {
            return false;
        };
        *pcm = buffer;
        true
    }

    fn terminate(&mut self) {
        if let Ok(mut guard) = self.child_slot.lock()
            && let Some(mut child) = guard.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for LinuxAudioPipe {
    fn drop(&mut self) {
        self.terminate();
    }
}

#[cfg(target_os = "linux")]
const MAX_LINUX_PIPE_RESPAWNS: u8 = 3;

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_lines)]
fn try_start_linux_persistent_stream(
    sample_rate_hz: u32,
    mixer: Arc<Mutex<PolyphonicMixer>>,
    params: Arc<SharedAudioParams>,
) -> Option<(String, SharedInbox, Arc<AudioBackendGuard>)> {
    let drivers = detect_linux_stream_drivers();
    if drivers.is_empty() {
        return None;
    }

    let shutdown = Arc::new(AtomicBool::new(false));
    let kill_child = Arc::new(Mutex::new(None::<Child>));

    let mut chosen_idx = None;
    let mut initial_pipe = None;
    for (idx, &cand) in drivers.iter().enumerate() {
        if let Some(pipe) =
            LinuxAudioPipe::spawn(cand, sample_rate_hz, Arc::clone(&kill_child), &shutdown)
        {
            chosen_idx = Some(idx);
            initial_pipe = Some(pipe);
            break;
        }
    }
    let mut driver_idx = chosen_idx?;
    let initial_driver = drivers[driver_idx];
    let pipe_handoff = Arc::new(Mutex::new(initial_pipe));
    let thread_pipe_handoff = Arc::clone(&pipe_handoff);

    let thread_shutdown = Arc::clone(&shutdown);
    let backend_live = Arc::new(AtomicBool::new(true));
    let thread_live = Arc::clone(&backend_live);
    let reconnecting = Arc::new(AtomicBool::new(false));
    let live_sample_rate = Arc::new(AtomicU32::new(sample_rate_hz));
    let live_label = Arc::new(Mutex::new(None::<String>));
    let thread_label = Arc::clone(&live_label);
    let thread_kill_child = Arc::clone(&kill_child);
    let cmd_tx = SharedInbox::default();
    let cmd_rx = Arc::clone(&cmd_tx);
    let thread_reconnecting = Arc::clone(&reconnecting);
    let chunk_frames = ((sample_rate_hz as usize) * (STREAM_FRAME_MS as usize) / 1_000).max(256);
    let chunk_duration = Duration::from_millis(u64::from(STREAM_FRAME_MS));

    let spawn_res = thread::Builder::new()
        .name(String::from("rw-audio-mixer"))
        .spawn(move || {
            let mut active_pipe = thread_pipe_handoff
                .lock()
                .ok()
                .and_then(|mut slot| slot.take());
            let mut scratch_f32 = Vec::<f32>::with_capacity(chunk_frames * 2);
            let mut pcm_bytes = Vec::<u8>::with_capacity(chunk_frames * 4);
            let mut next_deadline = Instant::now();
            let mut consecutive_respawns: u8 = 0;
            let mut healthy_chunks: u32 = 0;
            let max_respawns = MAX_LINUX_PIPE_RESPAWNS
                .saturating_mul(u8::try_from(drivers.len()).unwrap_or(1).max(1));

            while !thread_shutdown.load(Ordering::Acquire) {
                if let Ok(mut guard) = mixer.lock() {
                    if let Ok(mut inbox) = cmd_rx.lock() {
                        inbox.begin_block(&mut guard, &params, None);
                    } else {
                        guard.apply_parameters(&params);
                    }
                    guard.mix_stereo_s16le(chunk_frames, &mut scratch_f32, &mut pcm_bytes);
                } else {
                    pcm_bytes.resize(chunk_frames * 4, 0);
                    pcm_bytes.fill(0);
                }

                let write_ok = active_pipe
                    .as_mut()
                    .is_some_and(|pipe| pipe.write_block(&mut pcm_bytes));
                if write_ok {
                    healthy_chunks = healthy_chunks.saturating_add(1);
                    // Require sustained progress after a reconnect, not just free pipe space.
                    if healthy_chunks >= 50 {
                        thread_live.store(true, Ordering::Release);
                        thread_reconnecting.store(false, Ordering::Release);
                        consecutive_respawns = 0;
                    }
                } else {
                    healthy_chunks = 0;
                    thread_reconnecting.store(true, Ordering::Release);
                    thread_live.store(false, Ordering::Release);
                    if let Ok(mut inbox) = cmd_rx.lock() {
                        inbox.cues.clear();
                    }
                    if let Ok(mut guard) = mixer.lock() {
                        guard.voices.clear();
                    }
                    if let Some(mut broken) = active_pipe.take() {
                        broken.terminate();
                    }
                    if thread_shutdown.load(Ordering::Acquire)
                        || consecutive_respawns >= max_respawns
                        || !has_live_linux_audio_session()
                    {
                        break;
                    }
                    consecutive_respawns = consecutive_respawns.saturating_add(1);
                    thread::sleep(Duration::from_millis(150));
                    if thread_shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    // Rotate through available Linux stream drivers (pw-cat -> paplay -> aplay)
                    driver_idx = (driver_idx + 1) % drivers.len();
                    let next_driver = drivers[driver_idx];
                    active_pipe = LinuxAudioPipe::spawn(
                        next_driver,
                        sample_rate_hz,
                        Arc::clone(&thread_kill_child),
                        &thread_shutdown,
                    );
                    if active_pipe.is_none() {
                        if consecutive_respawns >= max_respawns {
                            break;
                        }
                        continue;
                    }
                    if let Ok(mut lbl) = thread_label.lock() {
                        *lbl = Some(format!("LIVE // {}", next_driver.label()));
                    }
                    next_deadline = Instant::now();
                    continue;
                }

                next_deadline += chunk_duration;
                let now = Instant::now();
                if next_deadline > now {
                    thread::sleep(next_deadline.duration_since(now));
                } else if now.duration_since(next_deadline) > chunk_duration * 4 {
                    next_deadline = now;
                }
            }

            if let Some(mut pipe) = active_pipe.take() {
                pipe.terminate();
            }
            thread_reconnecting.store(false, Ordering::Release);
            thread_live.store(false, Ordering::Release);
        });

    if spawn_res.is_err() {
        backend_live.store(false, Ordering::Release);
        if let Ok(mut slot) = pipe_handoff.lock()
            && let Some(mut leaked) = slot.take()
        {
            leaked.terminate();
        }
        return None;
    }

    let label = format!("LIVE // {}", initial_driver.label());
    let guard = Arc::new(AudioBackendGuard {
        shutdown,
        backend_live,
        reconnecting,
        live_sample_rate,
        live_label,
        stop_tx: None,
        kill_child: Some(kill_child),
    });
    Some((label, cmd_tx, guard))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resumed_block_admits_the_first_new_cue_and_discards_stale_requests() {
        let mut inbox = AudioInbox::default();
        let mut mixer = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        let params = SharedAudioParams::new(true, 1.0, 1.0, 1.0, 0.0);
        params.set_paused(true);
        inbox.begin_block(&mut mixer, &params, None);
        let cue = |cue| AudioCommand::PlayCue {
            cue,
            pan: 0.0,
            gain: 1.0,
        };
        inbox.cues.push_back((
            Instant::now().checked_sub(Duration::from_secs(1)).unwrap(),
            cue(SfxCue::Explosion),
        ));
        params.set_paused(false);
        inbox.push(cue(SfxCue::WeaponFire));
        inbox.begin_block(&mut mixer, &params, None);
        assert_eq!(mixer.voices.len(), 1);
        assert!(inbox.cues.is_empty());
        assert!(mixer.last_trigger_frame[SfxCue::WeaponFire as usize].is_some());
    }

    #[test]
    fn polyphonic_mixer_supports_32_voices_and_never_clips() {
        let mut mixer = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        mixer.set_volumes(true, 1.0, 1.0, 0.85);
        mixer.set_combat_intensity(1.0);

        // Spawn all 32 voices across staggered frames so cooldown allows full saturation
        let cues = [
            SfxCue::Explosion,
            SfxCue::NukeWarning,
            SfxCue::BuildConfirm,
            SfxCue::ErrorAlert,
            SfxCue::SmartFlankChime,
            SfxCue::TeamPing,
            SfxCue::DirectOverride,
            SfxCue::WeaponFire,
        ];
        let mut tiny_step = vec![0.0_f32; 2 * 16];
        let mut spawned = 0_usize;
        for wave in 0..8 {
            for (idx, &cue) in cues.iter().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let pan = -1.0 + (idx as f32 / 7.0) * 2.0;
                if mixer.play_at_pan_gain(cue, pan, 1.4) {
                    spawned += 1;
                }
            }
            // Advance 45 ms so all cooldowns reset while long voices stay active
            for _ in 0..140 {
                mixer.mix_stereo_frames(&mut tiny_step);
            }
            let _ = wave;
        }
        assert!(spawned >= 32, "expected >= 32 cues spawned, got {spawned}");
        assert!(
            mixer.active_voice_count() <= MAX_MIXER_VOICES,
            "voice count {} exceeded MAX_MIXER_VOICES {}",
            mixer.active_voice_count(),
            MAX_MIXER_VOICES
        );

        // Saturate 32 simultaneous high-amplitude voices directly and verify soft-tanh never clips
        let mut stress = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        stress.set_volumes(true, 1.0, 1.0, 1.0);
        stress.set_combat_intensity(1.0);
        for i in 0..40_u64 {
            let cue = if i < 32 {
                SfxCue::Explosion
            } else {
                SfxCue::NukeWarning
            };
            let v = ActiveVoice::new(cue, MIXER_SAMPLE_RATE_HZ, 0.0, 1.5, i + 1);
            let _ = stress.insert_voice(v);
        }
        assert_eq!(stress.active_voice_count(), MAX_MIXER_VOICES);

        let mut buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        stress.mix_stereo_frames(&mut buf);
        let mut max_abs = 0.0_f32;
        for &s in &buf {
            assert!(s.is_finite(), "mixed sample must be finite");
            assert!(
                s.abs() < 1.0,
                "soft-tanh limiter must keep sample strictly inside (-1.0, 1.0), got {s}"
            );
            max_abs = max_abs.max(s.abs());
        }
        assert!(
            max_abs > 0.5,
            "saturated 32-voice mix must be audible, max={max_abs}"
        );
    }

    #[test]
    fn stereo_panning_routes_hard_left_and_hard_right_cleanly() {
        let mut left_mixer = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        left_mixer.set_volumes(true, 1.0, 1.0, 0.0);
        assert!(left_mixer.play_at_pan(SfxCue::SmartFlankChime, -1.0));
        let mut left_buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        left_mixer.mix_stereo_frames(&mut left_buf);
        let energy_l: f32 = left_buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[0] * f[0])
            .sum();
        let energy_r: f32 = left_buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[1] * f[1])
            .sum();
        assert!(energy_l > 0.1, "hard-left cue must have strong L energy");
        assert!(
            energy_r < 1e-6,
            "hard-left cue must have near-zero R energy, got {energy_r}"
        );

        let mut right_mixer = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        right_mixer.set_volumes(true, 1.0, 1.0, 0.0);
        assert!(right_mixer.play_at_pan(SfxCue::SmartFlankChime, 1.0));
        let mut right_buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        right_mixer.mix_stereo_frames(&mut right_buf);
        let right_left_energy: f32 = right_buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[0] * f[0])
            .sum();
        let right_right_energy: f32 = right_buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[1] * f[1])
            .sum();
        assert!(
            right_right_energy > 0.1,
            "hard-right cue must have strong R energy"
        );
        assert!(
            right_left_energy < 1e-6,
            "hard-right cue must have near-zero L energy, got {right_left_energy}"
        );
    }

    #[test]
    fn volume_controls_scale_sfx_music_and_master_independently() {
        // Music-only check (SFX = 0.0, Music > 0.0)
        let mut music_only = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        music_only.set_volumes(true, 0.8, 0.0, 0.7);
        music_only.set_combat_intensity(0.8);
        let mut music_buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 4];
        music_only.mix_stereo_frames(&mut music_buf);
        #[allow(clippy::cast_precision_loss)]
        let music_rms: f32 =
            (music_buf.iter().map(|s| s * s).sum::<f32>() / music_buf.len() as f32).sqrt();
        assert!(
            music_rms > 0.005,
            "adaptive cyberpunk music synth must produce audible signal, rms={music_rms}"
        );

        // Master muted check -> exact silence
        let mut muted = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        muted.set_volumes(true, 0.0, 1.0, 1.0);
        let mut mute_buf = vec![1.0_f32; STREAM_CHUNK_FRAMES * 2];
        muted.mix_stereo_frames(&mut mute_buf);
        assert!(
            mute_buf.iter().all(|&s| s == 0.0),
            "master_volume=0 must render exact silence"
        );

        // Higher sfx_volume produces proportionally stronger SFX energy
        let mut quiet_sfx = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        quiet_sfx.set_volumes(true, 1.0, 0.2, 0.0);
        assert!(quiet_sfx.play_at_pan(SfxCue::BuildConfirm, 0.0));
        let mut q_buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        quiet_sfx.mix_stereo_frames(&mut q_buf);
        let q_energy: f32 = q_buf.iter().map(|s| s * s).sum();

        let mut loud_sfx = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        loud_sfx.set_volumes(true, 1.0, 0.9, 0.0);
        assert!(loud_sfx.play_at_pan(SfxCue::BuildConfirm, 0.0));
        let mut l_buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        loud_sfx.mix_stereo_frames(&mut l_buf);
        let l_energy: f32 = l_buf.iter().map(|s| s * s).sum();

        assert!(
            l_energy > q_energy * 4.0,
            "sfx_volume=0.9 ({l_energy}) must be significantly louder than 0.2 ({q_energy})"
        );
    }

    #[test]
    fn cooldown_throttling_and_spatial_attenuation_work() {
        let mut mixer = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        mixer.set_volumes(true, 1.0, 1.0, 0.0);
        assert!(mixer.play_at_pan(SfxCue::WeaponFire, 0.0));
        // Second trigger on the exact same frame is throttled by cooldown
        assert!(!mixer.play_at_pan(SfxCue::WeaponFire, 0.0));
        assert_eq!(mixer.throttled_cues(), 1);

        let (pan_near, atten_near) = spatial_pan_and_attenuation([10.0, 10.0], [10.0, 10.0], 20.0);
        let (pan_right, atten_far) = spatial_pan_and_attenuation([40.0, 10.0], [10.0, 10.0], 20.0);
        assert!(pan_near.abs() < 0.01);
        assert!(pan_right > 0.9);
        assert!(atten_near > 0.99);
        assert!(atten_far < atten_near * 0.4);
    }

    #[test]
    fn sync_params_and_volume_updates_never_contend_on_mixer_lock() {
        let mut engine = SynthAudioEngine::default();

        // Hold `engine.mixer` lock on the SAME thread: if `sync_params`, `set_volumes`, or
        // `set_combat_intensity` tried to lock `self.mixer`, this would deadlock immediately!
        let mixer_arc = Arc::clone(&engine.mixer);
        {
            let _held = mixer_arc.lock().expect("acquire mixer lock");
            engine.set_volumes(true, 0.42, 0.73, 0.51);
            engine.set_combat_intensity(0.88);
            engine.sync_params();
            let (enabled, master, sfx, music, intensity) = engine.params.load_all();
            assert!(enabled);
            assert!((master - 0.42).abs() < 1e-5);
            assert!((sfx - 0.73).abs() < 1e-5);
            assert!((music - 0.51).abs() < 1e-5);
            assert!((intensity - 0.88).abs() < 1e-5);
        }

        // Once unlocked, mixing picks up the lock-free atomic params cleanly
        let mut buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        engine.mix_stereo_frames(&mut buf);
        assert!(buf.iter().all(|s| s.is_finite() && s.abs() < 1.0));
    }

    #[test]
    fn refresh_backend_status_degrades_cleanly_on_permanent_pipe_loss() {
        let mut engine = SynthAudioEngine::default();
        let live = Arc::new(AtomicBool::new(true));
        engine.backend_available = true;
        engine.backend_label = String::from("LIVE // test stream");
        engine.backend_guard = Some(Arc::new(AudioBackendGuard {
            shutdown: Arc::new(AtomicBool::new(false)),
            backend_live: Arc::clone(&live),
            reconnecting: Arc::new(AtomicBool::new(false)),
            live_sample_rate: Arc::new(AtomicU32::new(MIXER_SAMPLE_RATE_HZ)),
            live_label: Arc::new(Mutex::new(None)),
            stop_tx: None,
            #[cfg(target_os = "linux")]
            kill_child: None,
        }));
        assert!(engine.has_live_stream());

        // Simulate background pipe thread giving up after bounded respawn attempts
        live.store(false, Ordering::Release);
        assert!(!engine.has_live_stream());
        engine.refresh_backend_status();
        assert!(!engine.backend_available);
        assert!(engine.backend_label.contains("DISCONNECTED"));
        assert!(engine.backend_guard.is_none());
    }

    #[test]
    fn mixer_sample_rate_remains_48khz_on_silent_fallback() {
        // Default / fallback engine must retain MIXER_SAMPLE_RATE_HZ (48 kHz) on both engine and
        // inner PolyphonicMixer so failed or timed-out hardware init never pitch-shifts fallback audio.
        let engine = SynthAudioEngine::default();
        assert_eq!(engine.sample_rate_hz, MIXER_SAMPLE_RATE_HZ);
        let inner_rate = engine.mixer.lock().expect("lock mixer").sample_rate_hz;
        assert_eq!(inner_rate, MIXER_SAMPLE_RATE_HZ);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn decode_and_mix_neon_vanguard_rail_fire_wav_and_reject_malformed_bytes() {
        let wav_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/mods/neon_vanguard/assets/rail_fire.wav");
        assert!(
            wav_path.is_file(),
            "missing sample mod WAV at {}",
            wav_path.display()
        );

        let clip = decode_wav_pcm_file(&wav_path, MIXER_SAMPLE_RATE_HZ)
            .expect("rail_fire.wav must decode cleanly");
        assert_eq!(clip.sample_rate_hz, MIXER_SAMPLE_RATE_HZ);
        // 2646 frames @ 22050 Hz linearly resampled to 48000 Hz -> ~5760 stereo frames
        assert!(
            (5_700..=5_820).contains(&clip.frame_count()),
            "unexpected resampled frame count: {}",
            clip.frame_count()
        );
        assert!(clip.samples.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        let raw_peak = clip
            .samples
            .iter()
            .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
        assert!(
            raw_peak > 0.05,
            "decoded rail_fire.wav must be non-silent, peak={raw_peak}"
        );

        // Register via `SynthAudioEngine::load_mod_weapon_sfx` and mix through PolyphonicMixer!
        let rail_weapon = WeaponId(42);
        let fallback_weapon = WeaponId(99);
        let mut sfx_map = BTreeMap::new();
        sfx_map.insert(rail_weapon, wav_path);

        let mut engine = SynthAudioEngine::default();
        engine.set_volumes(true, 1.0, 1.0, 0.0);
        let warnings = engine.load_mod_weapon_sfx(&sfx_map);
        assert!(
            warnings.is_empty(),
            "unexpected decode warnings: {warnings:?}"
        );
        assert_eq!(engine.custom_weapon_sfx_count(), 1);
        let broken = BTreeMap::from([(
            fallback_weapon,
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
        )]);
        let warnings = engine.load_mod_weapon_sfx(&broken);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("WeaponId(99)"));
        assert!(engine.has_weapon_sfx(rail_weapon));
        assert!(!engine.has_weapon_sfx(fallback_weapon));

        // Hard-left panned custom WAV produces strong L stereo PCM and near-zero R
        assert!(engine.play_weapon_at_pan_gain(rail_weapon, -1.0, 1.0));
        assert_eq!(engine.played_custom_weapon_cues, 1);
        assert_eq!(engine.last_weapon_sfx, Some(rail_weapon));

        let mut stereo_buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 4];
        engine.mix_stereo_frames(&mut stereo_buf);
        let energy_l: f32 = stereo_buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[0] * f[0])
            .sum();
        let energy_r: f32 = stereo_buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[1] * f[1])
            .sum();
        assert!(
            energy_l > 0.1,
            "hard-left custom WAV must produce non-silent L stereo PCM, energy_l={energy_l}"
        );
        assert!(
            energy_r < 1e-6,
            "hard-left custom WAV must keep R channel silent, energy_r={energy_r}"
        );
        assert!(stereo_buf.iter().all(|s| s.is_finite() && s.abs() < 1.0));

        // Centered custom WAV produces non-silent energy on BOTH stereo channels
        let mut centered = SynthAudioEngine::default();
        centered.set_volumes(true, 1.0, 1.0, 0.0);
        let _ = centered.load_mod_weapon_sfx(&sfx_map);
        assert!(centered.play_weapon_at_pan_gain(rail_weapon, 0.0, 1.0));
        let mut center_buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 4];
        centered.mix_stereo_frames(&mut center_buf);
        let c_l: f32 = center_buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[0] * f[0])
            .sum();
        let c_r: f32 = center_buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[1] * f[1])
            .sum();
        assert!(
            c_l > 0.05 && c_r > 0.05,
            "centered stereo WAV must fill L & R"
        );

        // Unregistered weapon falls back cleanly to procedural `SfxCue::WeaponFire`
        let mut fb = SynthAudioEngine::default();
        fb.set_volumes(true, 1.0, 1.0, 0.0);
        assert!(!fb.play_weapon_at_pan_gain(fallback_weapon, 0.0, 1.0));
        assert_eq!(fb.played_custom_weapon_cues, 0);
        assert_eq!(fb.played_cues, 1);
        let mut fb_buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        fb.mix_stereo_frames(&mut fb_buf);
        let fb_energy: f32 = fb_buf.iter().map(|s| s * s).sum();
        assert!(
            fb_energy > 0.01,
            "procedural fallback WeaponFire must produce audible PCM"
        );

        // Synthetic 8-bit unsigned stereo WAV at 16 kHz decodes & resamples cleanly
        let mut wav8 = Vec::new();
        let data8: [u8; 8] = [255, 0, 200, 56, 128, 128, 240, 16];
        wav8.extend_from_slice(b"RIFF");
        wav8.extend_from_slice(&u32::try_from(36 + data8.len()).unwrap().to_le_bytes());
        wav8.extend_from_slice(b"WAVE");
        wav8.extend_from_slice(b"fmt ");
        wav8.extend_from_slice(&16_u32.to_le_bytes());
        wav8.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        wav8.extend_from_slice(&2_u16.to_le_bytes()); // stereo
        wav8.extend_from_slice(&16_000_u32.to_le_bytes());
        wav8.extend_from_slice(&32_000_u32.to_le_bytes());
        wav8.extend_from_slice(&2_u16.to_le_bytes());
        wav8.extend_from_slice(&8_u16.to_le_bytes()); // 8-bit unsigned
        wav8.extend_from_slice(b"data");
        wav8.extend_from_slice(&u32::try_from(data8.len()).unwrap().to_le_bytes());
        wav8.extend_from_slice(&data8);
        let clip8 = decode_wav_pcm_bytes(&wav8, MIXER_SAMPLE_RATE_HZ)
            .expect("8-bit stereo WAV must decode");
        assert_eq!(clip8.frame_count(), 12); // 4 frames @ 16kHz -> 12 frames @ 48kHz
        assert!(clip8.samples[0] > 0.9 && clip8.samples[1] < -0.9);

        // Malformed / adversarial WAV byte inputs return graceful Err (zero panics!)
        assert!(decode_wav_pcm_bytes(&[], MIXER_SAMPLE_RATE_HZ).is_err());
        assert!(decode_wav_pcm_bytes(b"NOT_A_WAV_FILE", MIXER_SAMPLE_RATE_HZ).is_err());
        assert!(decode_wav_pcm_bytes(b"RIFF\x24\x00\x00\x00WAVE", MIXER_SAMPLE_RATE_HZ).is_err());
        // Truncated fmt chunk
        assert!(
            decode_wav_pcm_bytes(
                b"RIFF\x20\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00",
                MIXER_SAMPLE_RATE_HZ
            )
            .is_err()
        );
        // Unsupported 8-bit IEEE float format (audio_format = 3 requires 32-bit)
        let mut bad_fmt = wav8.clone();
        bad_fmt[20] = 3;
        assert!(decode_wav_pcm_bytes(&bad_fmt, MIXER_SAMPLE_RATE_HZ).is_err());
        // Unsupported 12-bit PCM depth
        let mut bad_bits = wav8.clone();
        bad_bits[34] = 12;
        assert!(decode_wav_pcm_bytes(&bad_bits, MIXER_SAMPLE_RATE_HZ).is_err());
        // Oversized > 4 MiB payload rejected cleanly
        let oversized = vec![0_u8; MAX_WAV_FILE_BYTES + 16];
        assert!(decode_wav_pcm_bytes(&oversized, MIXER_SAMPLE_RATE_HZ).is_err());
    }

    #[test]
    fn w14_nan_sanitization_never_mutes_music_or_sfx() {
        assert!((sanitize_unit(f32::NAN, 0.5) - 0.5).abs() < 1e-6);
        assert!((sanitize_unit(f32::INFINITY, 0.5) - 0.5).abs() < 1e-6);
        assert!(sanitize_unit(-0.5, 0.5).abs() < 1e-6);
        assert!((sanitize_unit(2.0, 0.5) - 1.0).abs() < 1e-6);

        let (pl, pr) = constant_power_pan(f32::NAN);
        assert!(pl.is_finite() && pr.is_finite() && (pl - pr).abs() < 1e-4);
        let (sp_pan, sp_gain) = spatial_pan_and_attenuation([f32::NAN, 0.0], [0.0, 0.0], f32::NAN);
        assert!(sp_pan.is_finite() && sp_gain.is_finite());

        // Passing NaN / Inf into volumes & combat intensity must keep music + SFX finite & audible
        let mut engine = SynthAudioEngine::default();
        engine.set_volumes(true, f32::NAN, f32::NEG_INFINITY, f32::INFINITY);
        engine.set_combat_intensity(f32::NAN);
        engine.trigger(SfxCue::Explosion);
        let mut buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 4];
        engine.mix_stereo_frames(&mut buf);
        assert!(
            buf.iter().all(|s| s.is_finite()),
            "NaN volumes must never poison mixed stereo output"
        );
        let energy: f32 = buf.iter().map(|s| s * s).sum();
        assert!(
            energy > 0.01,
            "NaN volumes must sanitize to finite audible defaults, energy={energy}"
        );

        // Poisoned custom voice containing NaN/Inf must NOT mute concurrent clean voices or music
        let mut mixer = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        mixer.set_volumes(true, 1.0, 1.0, 0.8);
        let poisoned_clip = DecodedAudioClip {
            sample_rate_hz: MIXER_SAMPLE_RATE_HZ,
            samples: Arc::from(vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]),
        };
        mixer
            .voices
            .push(ActiveVoice::new_custom_clip(poisoned_clip, 0.0, 1.0, 1));
        assert!(mixer.play_at_pan_gain(SfxCue::Explosion, 0.0, 1.0));
        let mut out = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        mixer.mix_stereo_frames(&mut out);
        assert!(
            out.iter().all(|s| s.is_finite()),
            "Single NaN voice must never propagate NaN into stereo output"
        );
        let mix_energy: f32 = out.iter().map(|s| s * s).sum();
        assert!(
            mix_energy > 0.01,
            "Single NaN voice must never mute music or clean SFX, energy={mix_energy}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w14_wav_24bit_pcm_32bit_float_extensible_guid_and_stereo_pan_fold() {
        // 1. 24-bit signed stereo PCM WAV @ 48 kHz
        let mut pcm24_data = Vec::new();
        let pos_full: i32 = 0x007F_FFFF;
        let neg_full: i32 = -0x007F_FFFF;
        for _ in 0..8 {
            pcm24_data.extend_from_slice(&pos_full.to_le_bytes()[0..3]);
            pcm24_data.extend_from_slice(&neg_full.to_le_bytes()[0..3]);
        }
        let mut wav24 = Vec::new();
        wav24.extend_from_slice(b"RIFF");
        wav24.extend_from_slice(&u32::try_from(36 + pcm24_data.len()).unwrap().to_le_bytes());
        wav24.extend_from_slice(b"WAVEfmt ");
        wav24.extend_from_slice(&16_u32.to_le_bytes());
        wav24.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        wav24.extend_from_slice(&2_u16.to_le_bytes()); // stereo
        wav24.extend_from_slice(&MIXER_SAMPLE_RATE_HZ.to_le_bytes());
        wav24.extend_from_slice(&(MIXER_SAMPLE_RATE_HZ * 6).to_le_bytes());
        wav24.extend_from_slice(&6_u16.to_le_bytes());
        wav24.extend_from_slice(&24_u16.to_le_bytes());
        wav24.extend_from_slice(b"data");
        wav24.extend_from_slice(&u32::try_from(pcm24_data.len()).unwrap().to_le_bytes());
        wav24.extend_from_slice(&pcm24_data);
        let clip24 =
            decode_wav_pcm_bytes(&wav24, MIXER_SAMPLE_RATE_HZ).expect("24-bit PCM must decode");
        assert_eq!(clip24.frame_count(), 8);
        assert!(clip24.samples[0] > 0.99 && clip24.samples[1] < -0.99);

        // 2. 32-bit IEEE float mono WAV (`format = 3`) with NaN & >1.0 clamping
        let float_samples = [0.5_f32, -0.5_f32, f32::NAN, 2.5_f32];
        let mut f32_data = Vec::new();
        for s in float_samples {
            f32_data.extend_from_slice(&s.to_le_bytes());
        }
        let mut wav_f32 = Vec::new();
        wav_f32.extend_from_slice(b"RIFF");
        wav_f32.extend_from_slice(&u32::try_from(36 + f32_data.len()).unwrap().to_le_bytes());
        wav_f32.extend_from_slice(b"WAVEfmt ");
        wav_f32.extend_from_slice(&16_u32.to_le_bytes());
        wav_f32.extend_from_slice(&3_u16.to_le_bytes()); // IEEE float
        wav_f32.extend_from_slice(&1_u16.to_le_bytes()); // mono
        wav_f32.extend_from_slice(&MIXER_SAMPLE_RATE_HZ.to_le_bytes());
        wav_f32.extend_from_slice(&(MIXER_SAMPLE_RATE_HZ * 4).to_le_bytes());
        wav_f32.extend_from_slice(&4_u16.to_le_bytes());
        wav_f32.extend_from_slice(&32_u16.to_le_bytes());
        wav_f32.extend_from_slice(b"data");
        wav_f32.extend_from_slice(&u32::try_from(f32_data.len()).unwrap().to_le_bytes());
        wav_f32.extend_from_slice(&f32_data);
        let clip_f32 = decode_wav_pcm_bytes(&wav_f32, MIXER_SAMPLE_RATE_HZ)
            .expect("32-bit IEEE float WAV must decode");
        assert_eq!(clip_f32.frame_count(), 4);
        assert!((clip_f32.samples[0] - 0.5).abs() < 1e-5);
        assert!((clip_f32.samples[2] + 0.5).abs() < 1e-5);
        assert!(clip_f32.samples[4].is_finite() && clip_f32.samples[4].abs() < 1e-6);
        assert!((clip_f32.samples[6] - 1.0).abs() < 1e-5);

        // 3. WAVE_FORMAT_EXTENSIBLE (0xFFFE) full 16-byte GUID validation
        let build_extensible = |guid: [u8; 16], bits: u16, data: &[u8]| -> Vec<u8> {
            let mut wav = Vec::new();
            wav.extend_from_slice(b"RIFF");
            wav.extend_from_slice(&u32::try_from(60 + data.len()).unwrap().to_le_bytes());
            wav.extend_from_slice(b"WAVEfmt ");
            wav.extend_from_slice(&40_u32.to_le_bytes());
            wav.extend_from_slice(&0xFFFE_u16.to_le_bytes());
            wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
            wav.extend_from_slice(&MIXER_SAMPLE_RATE_HZ.to_le_bytes());
            let block_align = bits / 8;
            wav.extend_from_slice(&(MIXER_SAMPLE_RATE_HZ * u32::from(block_align)).to_le_bytes());
            wav.extend_from_slice(&block_align.to_le_bytes());
            wav.extend_from_slice(&bits.to_le_bytes());
            wav.extend_from_slice(&22_u16.to_le_bytes()); // cbSize
            wav.extend_from_slice(&bits.to_le_bytes()); // valid bits
            wav.extend_from_slice(&4_u32.to_le_bytes()); // channel mask
            wav.extend_from_slice(&guid);
            wav.extend_from_slice(b"data");
            wav.extend_from_slice(&u32::try_from(data.len()).unwrap().to_le_bytes());
            wav.extend_from_slice(data);
            wav
        };
        assert!(
            decode_wav_pcm_bytes(
                &build_extensible(KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, 32, &f32_data),
                MIXER_SAMPLE_RATE_HZ
            )
            .is_ok()
        );
        let mut forged_guid = KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
        forged_guid[15] ^= 0xFF;
        assert!(
            decode_wav_pcm_bytes(
                &build_extensible(forged_guid, 32, &f32_data),
                MIXER_SAMPLE_RATE_HZ
            )
            .is_err(),
            "WAVE_FORMAT_EXTENSIBLE with mismatched trailing GUID bytes MUST be rejected"
        );

        // 4. Hard-left spatialized pan of right-only stereo clip folds cleanly into L (never silent!)
        let mut asym_samples = Vec::with_capacity(STREAM_CHUNK_FRAMES * 2);
        for _ in 0..STREAM_CHUNK_FRAMES {
            asym_samples.push(0.0_f32);
            asym_samples.push(0.8_f32);
        }
        let asym_clip = DecodedAudioClip {
            sample_rate_hz: MIXER_SAMPLE_RATE_HZ,
            samples: Arc::from(asym_samples),
        };
        let mut mixer = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        mixer.set_volumes(true, 1.0, 1.0, 0.0);
        mixer
            .voices
            .push(ActiveVoice::new_custom_clip(asym_clip, -1.0, 1.0, 1));
        let mut out = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        mixer.mix_stereo_frames(&mut out);
        let energy_l: f32 = out.as_chunks::<2>().0.iter().map(|f| f[0] * f[0]).sum();
        assert!(
            energy_l > 0.1,
            "Hard-left panned asymmetric stereo WAV must fold right channel into L instead of dropping it, energy_l={energy_l}"
        );
    }

    #[test]
    fn w15_interface_volume_and_music_track_cycling() {
        // 1. Interface cues scale strictly with interface_volume (independent of world sfx_volume)
        let mut ui_only = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        ui_only.set_all_volumes(true, 1.0, 0.0, 0.9, 0.0);
        assert!(ui_only.play_at_pan_gain(SfxCue::BuildConfirm, 0.0, 1.0));
        let mut ui_buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        ui_only.mix_stereo_frames(&mut ui_buf);
        let ui_energy: f32 = ui_buf.iter().map(|s| s * s).sum();
        assert!(
            ui_energy > 0.05,
            "UI cue must remain audible when sfx_volume=0.0 and interface_volume=0.9 (energy={ui_energy})"
        );

        let mut muted_world = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        muted_world.set_all_volumes(true, 1.0, 0.0, 0.9, 0.0);
        assert!(
            !muted_world.play_at_pan_gain(SfxCue::Explosion, 0.0, 1.0),
            "World SFX must be suppressed when sfx_volume=0.0 even if interface_volume=0.9"
        );
        let mut world_buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        muted_world.mix_stereo_frames(&mut world_buf);
        let world_energy: f32 = world_buf.iter().map(|s| s * s).sum();
        assert!(
            world_energy < 1e-6,
            "World SFX must stay silent when sfx_volume=0.0 even if interface_volume=0.9 (energy={world_energy})"
        );

        let mut muted_ui = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
        muted_ui.set_all_volumes(true, 1.0, 0.9, 0.0, 0.0);
        assert!(
            !muted_ui.play_at_pan_gain(SfxCue::UiClick, 0.0, 1.0),
            "UI cue must be suppressed when interface_volume=0.0 even if sfx_volume=0.9"
        );
        assert!(
            muted_ui.play_at_pan_gain(SfxCue::Explosion, 0.0, 1.0),
            "World SFX must still play when interface_volume=0.0 and sfx_volume=0.9"
        );
        let mut world_loud_buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
        muted_ui.mix_stereo_frames(&mut world_loud_buf);
        let world_loud_energy: f32 = world_loud_buf.iter().map(|s| s * s).sum();
        assert!(
            world_loud_energy > 0.05,
            "World SFX must be audible when sfx_volume=0.9 and interface_volume=0.0"
        );

        // 2. next_music_track cycles cleanly across all 4 distinct cyberpunk synth motifs
        let engine = SynthAudioEngine::default();
        assert_eq!(engine.music_track_index(), 0);
        let track_count_u8 = u8::try_from(MUSIC_TRACK_COUNT).unwrap();
        let mut seen_titles = Vec::new();
        for expected in 1..=track_count_u8 {
            engine.next_music_track();
            assert_eq!(engine.music_track_index(), expected % track_count_u8);
            seen_titles.push(engine.current_music_track_name());
        }
        assert_eq!(seen_titles.len(), MUSIC_TRACK_COUNT);

        let mut track_energies = Vec::new();
        for track in 0..track_count_u8 {
            let mut m = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
            m.set_all_volumes(true, 1.0, 0.0, 0.0, 0.85);
            m.set_music_track(track);
            let mut b = vec![0.0_f32; STREAM_CHUNK_FRAMES * 4];
            m.mix_stereo_frames(&mut b);
            let sum: f32 = b.iter().map(|s| s * s).sum();
            assert!(sum > 0.05, "music track {track} must synthesize audio");
            track_energies.push(sum);
        }
        assert!(
            (track_energies[0] - track_energies[1]).abs() > 1e-4
                || (track_energies[1] - track_energies[2]).abs() > 1e-4,
            "distinct cyberpunk music tracks must generate distinct motifs"
        );
    }

    #[test]
    fn w16_hotplug_resampling_and_off_rt_arc_retirement() {
        let wid = WeaponId(77);
        // 100 ms stereo clip at 48_000 Hz = 4_800 stereo frames
        let src_frames = 4_800_usize;
        let mut samples = Vec::with_capacity(src_frames * 2);
        for i in 0..src_frames {
            #[allow(clippy::cast_precision_loss)]
            let s = ((i as f32 / 48_000.0) * 440.0 * TAU).sin() * 0.5;
            samples.push(s);
            samples.push(s);
        }
        let clip_48k = DecodedAudioClip {
            sample_rate_hz: 48_000,
            samples: Arc::from(samples),
        };

        // 1. Hot-plug 48_000 -> 44_100 -> 48_000 resamples clips without pitch shift or drift
        let mut mixer = PolyphonicMixer::new(48_000);
        mixer.register_weapon_clip(wid, clip_48k);
        assert_eq!(
            mixer.weapon_clip(wid).map(DecodedAudioClip::frame_count),
            Some(4_800)
        );

        mixer.set_sample_rate(44_100);
        let at_44k = mixer.weapon_clip(wid).expect("clip at 44.1 kHz");
        assert_eq!(at_44k.sample_rate_hz, 44_100);
        assert_eq!(
            at_44k.frame_count(),
            4_410,
            "100 ms clip resampled to 44.1 kHz must be exactly 4410 frames"
        );

        mixer.set_sample_rate(48_000);
        let back_48k = mixer.weapon_clip(wid).expect("clip back at 48 kHz");
        assert_eq!(back_48k.sample_rate_hz, 48_000);
        assert_eq!(back_48k.frame_count(), 4_800);

        // 2. Lock-free off-RT Arc retirement: replacing an actively playing clip retires both
        //    the old map AND the finished voice's Arc<[f32]> via drop_tx (never dropped on RT!)
        let (drop_tx, drop_rx) = mpsc::sync_channel::<AudioDropPayload>(16);
        let short_samples: Arc<[f32]> = Arc::from(vec![0.4_f32; 64]); // 32 stereo frames
        let weak_samples = Arc::downgrade(&short_samples);
        let mut initial_map = BTreeMap::new();
        initial_map.insert(
            wid,
            DecodedAudioClip {
                sample_rate_hz: 48_000,
                samples: short_samples,
            },
        );
        let map_arc = Arc::new(initial_map);
        mixer.apply_command(AudioCommand::SetWeaponClips(map_arc), Some(&drop_tx));
        // Drain previous map drop
        let _ = drop_rx.try_recv();

        let (spawned, used_custom) =
            mixer.play_weapon_at_pan_gain_with_drop(wid, 0.0, 1.0, Some(&drop_tx));
        assert!(spawned && used_custom);

        // Replace clip map while voice is actively playing
        mixer.apply_command(
            AudioCommand::SetWeaponClips(Arc::new(BTreeMap::new())),
            Some(&drop_tx),
        );
        let retired_map = drop_rx.try_recv().expect("old clip map retired off-RT");
        drop(retired_map);
        // Clip is still alive inside the playing voice!
        assert!(weak_samples.upgrade().is_some());

        // Mix 64 frames -> voice finishes and retires its Arc<[f32]> through drop_tx
        let mut out = vec![0.0_f32; 128];
        mixer.mix_stereo_frames_with_drop(&mut out, Some(&drop_tx));
        assert_eq!(mixer.active_voice_count(), 0);
        // Still alive inside drop_rx (meaning RT callback did NOT drop the final Arc!)
        assert!(
            weak_samples.upgrade().is_some(),
            "last Arc<[f32]> must remain alive until retired on non-RT receiver thread"
        );
        let retired_voice_samples = drop_rx
            .try_recv()
            .expect("finished voice Arc<[f32]> must be sent to drop_tx");
        drop(retired_voice_samples);
        assert!(
            weak_samples.upgrade().is_none(),
            "dropping retired payload on non-RT thread releases the samples cleanly"
        );
    }

    #[test]
    fn w17_sfx_cue_metadata_synthesis_and_resample_decoded_clip_boundaries() {
        // 1. All 11 SfxCue variants (including UnitSelect & MoveConfirm): unique indices,
        //    non-zero priority/cooldown, interface routing, and non-silent synthesis!
        let all_cues = [
            SfxCue::UiClick,
            SfxCue::UnitSelect,
            SfxCue::MoveConfirm,
            SfxCue::SmartFlankChime,
            SfxCue::DirectOverride,
            SfxCue::BuildConfirm,
            SfxCue::ErrorAlert,
            SfxCue::NukeWarning,
            SfxCue::TeamPing,
            SfxCue::WeaponFire,
            SfxCue::Explosion,
        ];
        assert_eq!(all_cues.len(), SfxCue::COUNT);
        assert_eq!(SfxCue::UnitSelect.priority(), 5);
        assert_eq!(SfxCue::MoveConfirm.priority(), 5);
        assert_eq!(SfxCue::UnitSelect.cooldown_ms(), 30);
        assert_eq!(SfxCue::MoveConfirm.cooldown_ms(), 35);
        assert!(SfxCue::UnitSelect.is_interface_cue());
        assert!(SfxCue::MoveConfirm.is_interface_cue());
        assert!(!SfxCue::WeaponFire.is_interface_cue());
        assert!(!SfxCue::Explosion.is_interface_cue());

        let mut seen_indices = std::collections::BTreeSet::new();
        for cue in all_cues {
            assert!(cue.index() < SfxCue::COUNT);
            assert!(seen_indices.insert(cue.index()));
            assert!(cue.priority() >= 2);
            assert!(cue.cooldown_ms() >= 20);
            let mut mixer = PolyphonicMixer::new(MIXER_SAMPLE_RATE_HZ);
            mixer.set_all_volumes(true, 1.0, 1.0, 1.0, 0.0);
            assert!(mixer.play_at_pan_gain(cue, 0.0, 1.0));
            let mut buf = vec![0.0_f32; STREAM_CHUNK_FRAMES * 2];
            mixer.mix_stereo_frames(&mut buf);
            let energy: f32 = buf.iter().map(|s| s * s).sum();
            assert!(
                energy > 1e-4,
                "SfxCue::{cue:?} must synthesize audible stereo PCM (energy={energy})"
            );
        }

        // 2. `resample_decoded_clip`: empty, identity, rate clamping, upsample, downsample, duration cap
        let empty = DecodedAudioClip {
            sample_rate_hz: 48_000,
            samples: Arc::from([]),
        };
        let empty_res = resample_decoded_clip(&empty, 44_100);
        assert_eq!(empty_res.sample_rate_hz, 44_100);
        assert_eq!(empty_res.frame_count(), 0);

        let ramp = DecodedAudioClip {
            sample_rate_hz: 24_000,
            samples: Arc::from(vec![0.0, 0.0, 0.5, -0.5, 1.0, -1.0, 0.5, -0.5]),
        };
        // Identity rate preserves exact Arc samples without distortion
        let same = resample_decoded_clip(&ramp, 24_000);
        assert_eq!(same.sample_rate_hz, 24_000);
        assert_eq!(same.samples.as_ref(), ramp.samples.as_ref());

        // 2x upsample (24k -> 48k): 4 frames -> 8 frames, linear midpoint = 0.25 / -0.25
        let up = resample_decoded_clip(&ramp, 48_000);
        assert_eq!(up.sample_rate_hz, 48_000);
        assert_eq!(up.frame_count(), 8);
        assert!((up.samples[2] - 0.25).abs() < 1e-4);
        assert!((up.samples[3] + 0.25).abs() < 1e-4);

        // 2x downsample (24k -> 12k): 4 frames -> 2 frames
        let down = resample_decoded_clip(&ramp, 12_000);
        assert_eq!(down.sample_rate_hz, 12_000);
        assert_eq!(down.frame_count(), 2);

        // Out-of-bounds sample rates clamp safely into [8_000, 192_000]
        let clamped_low = resample_decoded_clip(&ramp, 0);
        assert_eq!(clamped_low.sample_rate_hz, 8_000);
        assert!(clamped_low.frame_count() >= 1);
        let clamped_high = resample_decoded_clip(&ramp, 1_000_000);
        assert_eq!(clamped_high.sample_rate_hz, 192_000);
        assert_eq!(clamped_high.frame_count(), 32);
    }
}
