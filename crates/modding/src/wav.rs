//! Validation of requested weapon clips before a pack can be activated.
//! Matches the mixer's mono/stereo integer PCM and IEEE float input formats,
//! RIFF framing tolerances, and 5-second truncation warning threshold.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::ModError;

const MAX_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum weapon SFX duration played by the client audio mixer before truncation (`5 s`).
pub(crate) const MAX_WEAPON_SFX_DURATION_SECS: u32 = 5;

/// Metadata returned when validating a WAV asset.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct WavValidation {
    /// `true` when the clip exceeds [`MAX_WEAPON_SFX_DURATION_SECS`] and will be truncated at runtime.
    pub exceeds_max_duration: bool,
    /// Whole seconds of audio (rounded up) for diagnostic reporting.
    pub duration_secs_ceil: u32,
}

pub(crate) fn validate_file(path: &Path) -> Result<WavValidation, ModError> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| file.take(MAX_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|err| ModError::Io {
            path: path.to_owned(),
            message: err.to_string(),
        })?;
    validate(&bytes).map_err(|message| ModError::InvalidValue {
        context: format!("weapon sound '{}'", path.display()),
        message: format!("invalid WAV: {message}"),
    })
}

fn word(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn dword(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn validate(bytes: &[u8]) -> Result<WavValidation, &'static str> {
    if bytes.len() as u64 > MAX_BYTES {
        return Err("file exceeds 4 MiB");
    }
    if bytes.len() < 12 || !bytes.starts_with(b"RIFF") || bytes.get(8..12) != Some(b"WAVE") {
        return Err("expected RIFF/WAVE header");
    }
    let riff_size = dword(bytes, 4) as usize;
    if riff_size < 4 || riff_size > bytes.len() - 8 {
        return Err("RIFF length out of bounds");
    }
    let mut chunks = &bytes[12..8 + riff_size];
    let mut format = None;
    let mut data = None;
    while !chunks.is_empty() {
        let (header, tail) = chunks.split_at_checked(8).ok_or("truncated chunk header")?;
        let size = dword(header, 4) as usize;
        let (body, tail) = tail.split_at_checked(size).ok_or("truncated chunk")?;
        match &header[..4] {
            b"fmt " => {
                if format.is_some() {
                    return Err("duplicate format chunk");
                }
                format = Some(body);
            }
            b"data" => {
                if data.is_some() {
                    return Err("duplicate data chunk");
                }
                data = Some(body);
            }
            _ => {}
        }
        // Tolerate an odd-sized final chunk at EOF without a trailing pad byte (matching audio.rs).
        chunks = if size % 2 == 1 {
            tail.get(1..).unwrap_or(&[])
        } else {
            tail
        };
    }
    let fmt = format
        .filter(|f| f.len() >= 16)
        .ok_or("missing or short format chunk")?;
    let samples = data
        .filter(|d| !d.is_empty())
        .ok_or("missing or empty sample data")?;
    let mut codec = word(fmt, 0);
    if codec == 0xfffe {
        if fmt.len() < 40
            || word(fmt, 16) < 22
            || fmt[26..40] != [0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]
        {
            return Err("invalid extensible format");
        }
        codec = word(fmt, 24);
    }
    let channels = word(fmt, 2);
    let rate = dword(fmt, 4);
    let bits = word(fmt, 14);
    if !matches!((codec, bits), (1, 8 | 16 | 24) | (3, 32)) {
        return Err("expected 8/16/24-bit PCM or 32-bit IEEE float");
    }
    if !(1..=2).contains(&channels) || !(4_000..=192_000).contains(&rate) {
        return Err("expected mono/stereo at 4000..=192000 Hz");
    }
    let stride = channels * (bits / 8);
    if word(fmt, 12) != stride
        || dword(fmt, 8) != rate * u32::from(stride)
        || !samples.len().is_multiple_of(usize::from(stride))
    {
        return Err("inconsistent frame size, byte rate or partial sample");
    }
    if codec == 3
        && samples
            .as_chunks::<4>()
            .0
            .iter()
            .any(|s| !f32::from_bits(dword(s, 0)).is_finite())
    {
        return Err("non-finite float sample");
    }

    let total_frames = (samples.len() / usize::from(stride)) as u64;
    let max_frames = u64::from(rate).saturating_mul(u64::from(MAX_WEAPON_SFX_DURATION_SECS));
    let duration_secs_ceil =
        u32::try_from(total_frames.div_ceil(u64::from(rate))).unwrap_or(u32::MAX);
    Ok(WavValidation {
        exceeds_max_duration: total_frames > max_frames,
        duration_secs_ceil,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct WavSpec<'a> {
        codec: u16,
        channels: u16,
        rate: u32,
        bits: u16,
        samples: &'a [u8],
        extensible_guid: Option<&'a [u8; 16]>,
        trailing_after_riff: &'a [u8],
        omit_odd_eof_pad: bool,
    }

    fn build_wav(spec: &WavSpec<'_>) -> Vec<u8> {
        let stride = spec.channels * (spec.bits / 8);
        let byte_rate = spec.rate * u32::from(stride);
        let mut fmt_body = Vec::new();
        let header_codec = if spec.extensible_guid.is_some() {
            0xFFFE
        } else {
            spec.codec
        };
        fmt_body.extend_from_slice(&header_codec.to_le_bytes());
        fmt_body.extend_from_slice(&spec.channels.to_le_bytes());
        fmt_body.extend_from_slice(&spec.rate.to_le_bytes());
        fmt_body.extend_from_slice(&byte_rate.to_le_bytes());
        fmt_body.extend_from_slice(&stride.to_le_bytes());
        fmt_body.extend_from_slice(&spec.bits.to_le_bytes());
        if let Some(guid) = spec.extensible_guid {
            fmt_body.extend_from_slice(&22_u16.to_le_bytes()); // cbSize
            fmt_body.extend_from_slice(&spec.bits.to_le_bytes()); // wValidBitsPerSample
            fmt_body.extend_from_slice(&0_u32.to_le_bytes()); // dwChannelMask
            fmt_body.extend_from_slice(guid);
        }

        let mut payload = Vec::new();
        payload.extend_from_slice(b"WAVE");
        payload.extend_from_slice(b"fmt ");
        payload.extend_from_slice(&u32::try_from(fmt_body.len()).unwrap().to_le_bytes());
        payload.extend_from_slice(&fmt_body);
        payload.extend_from_slice(b"data");
        payload.extend_from_slice(&u32::try_from(spec.samples.len()).unwrap().to_le_bytes());
        payload.extend_from_slice(spec.samples);
        if spec.samples.len() % 2 == 1 && !spec.omit_odd_eof_pad {
            payload.push(0);
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&payload);
        out.extend_from_slice(spec.trailing_after_riff);
        out
    }

    #[test]
    fn validates_riff_bounds_and_trailing_metadata() {
        let valid = build_wav(&WavSpec {
            codec: 1,
            channels: 1,
            rate: 22_050,
            bits: 16,
            samples: &[0, 0, 1, 0],
            extensible_guid: None,
            trailing_after_riff: &[],
            omit_odd_eof_pad: false,
        });
        assert_eq!(
            validate(&valid),
            Ok(WavValidation {
                exceeds_max_duration: false,
                duration_secs_ceil: 1,
            })
        );

        // Trailing metadata bytes after RIFF size are tolerated (matches client audio.rs).
        let with_trailing = build_wav(&WavSpec {
            codec: 1,
            channels: 1,
            rate: 22_050,
            bits: 16,
            samples: &[0, 0, 1, 0],
            extensible_guid: None,
            trailing_after_riff: b"ID3v2meta",
            omit_odd_eof_pad: false,
        });
        assert!(validate(&with_trailing).is_ok());

        // RIFF size < 4 or > bytes.len() - 8 MUST be rejected.
        let mut too_small_riff = valid.clone();
        too_small_riff[4..8].copy_from_slice(&3_u32.to_le_bytes());
        assert_eq!(validate(&too_small_riff), Err("RIFF length out of bounds"));

        let mut too_large_riff = valid;
        let inflated = u32::try_from(too_large_riff.len()).unwrap();
        too_large_riff[4..8].copy_from_slice(&inflated.to_le_bytes());
        assert_eq!(validate(&too_large_riff), Err("RIFF length out of bounds"));
    }

    #[test]
    fn tolerates_odd_final_chunk_at_eof_without_pad() {
        // 8-bit mono PCM with 3 samples (odd length) at EOF without pad byte.
        let no_pad = build_wav(&WavSpec {
            codec: 1,
            channels: 1,
            rate: 8_000,
            bits: 8,
            samples: &[128, 129, 130],
            extensible_guid: None,
            trailing_after_riff: &[],
            omit_odd_eof_pad: true,
        });
        assert!(validate(&no_pad).is_ok());

        // Same with standard pad byte also succeeds.
        let with_pad = build_wav(&WavSpec {
            codec: 1,
            channels: 1,
            rate: 8_000,
            bits: 8,
            samples: &[128, 129, 130],
            extensible_guid: None,
            trailing_after_riff: &[],
            omit_odd_eof_pad: false,
        });
        assert!(validate(&with_pad).is_ok());
    }

    #[test]
    fn validates_extensible_guid_and_non_finite_float_samples() {
        let pcm_guid: [u8; 16] = [1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113];
        let ext_ok = build_wav(&WavSpec {
            codec: 1,
            channels: 1,
            rate: 22_050,
            bits: 16,
            samples: &[0, 0, 0, 0],
            extensible_guid: Some(&pcm_guid),
            trailing_after_riff: &[],
            omit_odd_eof_pad: false,
        });
        assert!(validate(&ext_ok).is_ok());

        let mut bad_guid = pcm_guid;
        bad_guid[15] ^= 0xFF;
        let ext_bad = build_wav(&WavSpec {
            codec: 1,
            channels: 1,
            rate: 22_050,
            bits: 16,
            samples: &[0, 0, 0, 0],
            extensible_guid: Some(&bad_guid),
            trailing_after_riff: &[],
            omit_odd_eof_pad: false,
        });
        assert_eq!(validate(&ext_bad), Err("invalid extensible format"));

        // Non-finite IEEE 32-bit float sample MUST be rejected.
        let nan_bytes = f32::NAN.to_le_bytes();
        let bad_float = build_wav(&WavSpec {
            codec: 3,
            channels: 1,
            rate: 22_050,
            bits: 32,
            samples: &nan_bytes,
            extensible_guid: None,
            trailing_after_riff: &[],
            omit_odd_eof_pad: false,
        });
        assert_eq!(validate(&bad_float), Err("non-finite float sample"));

        let ok_float = build_wav(&WavSpec {
            codec: 3,
            channels: 1,
            rate: 22_050,
            bits: 32,
            samples: &0.5_f32.to_le_bytes(),
            extensible_guid: None,
            trailing_after_riff: &[],
            omit_odd_eof_pad: false,
        });
        assert!(validate(&ok_float).is_ok());
    }

    #[test]
    fn flags_clips_exceeding_five_second_limit() {
        // 4000 Hz 8-bit mono: 20_000 bytes = exact 5s (no warning), 20_001 bytes = > 5s (warning).
        let exact_samples = vec![128_u8; 20_000];
        let exact_5s = build_wav(&WavSpec {
            codec: 1,
            channels: 1,
            rate: 4_000,
            bits: 8,
            samples: &exact_samples,
            extensible_guid: None,
            trailing_after_riff: &[],
            omit_odd_eof_pad: false,
        });
        assert_eq!(
            validate(&exact_5s),
            Ok(WavValidation {
                exceeds_max_duration: false,
                duration_secs_ceil: 5,
            })
        );

        let over_samples = vec![128_u8; 20_001];
        let over_5s = build_wav(&WavSpec {
            codec: 1,
            channels: 1,
            rate: 4_000,
            bits: 8,
            samples: &over_samples,
            extensible_guid: None,
            trailing_after_riff: &[],
            omit_odd_eof_pad: false,
        });
        assert_eq!(
            validate(&over_5s),
            Ok(WavValidation {
                exceeds_max_duration: true,
                duration_secs_ceil: 6,
            })
        );
    }
}
