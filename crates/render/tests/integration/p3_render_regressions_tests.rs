//! Pass 3 Wave 3.2A regression tests for `rw-render` (`P3NR-008`, `P3NR-011`).

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use rw_render::{
    Camera2D, FogVisibility, RenderFogGrid, RenderSnapshot, RenderUnit, decode_png_to_rgba,
    prepare_frame, render_prepared_to_rgba, render_snapshot_software,
};
use rw_types::{BiomeKind, MoveDomain, TerrainKind, UnitId};

fn crc32_ieee(chunk_type: [u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap();
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32_ieee(chunk_type, data).to_be_bytes());
}

fn build_png(chunks: &[([u8; 4], &[u8])]) -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    for &(ty, data) in chunks {
        push_png_chunk(&mut out, ty, data);
    }
    out
}

/// Minimal valid zlib stored block wrapping `raw` bytes (RFC 1950 + RFC 1951).
fn zlib_store(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(0x78); // CMF: deflate, 32K window
    out.push(0x01); // FLG: FCHECK valid
    let len = u16::try_from(raw.len()).unwrap();
    out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&(!len).to_le_bytes());
    out.extend_from_slice(raw);
    let mut s1 = 1_u32;
    let mut s2 = 0_u32;
    for &b in raw {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    let adler = (s2 << 16) | s1;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

fn assert_all_uniforms_and_instances_finite(prepared: &rw_render::PreparedFrame) {
    let u = &prepared.uniforms;
    for val in u
        .camera
        .iter()
        .chain(&u.viewport_time)
        .chain(&u.map_info)
        .chain(&u.fog_info)
        .chain(&u.hud_accent)
    {
        assert!(val.is_finite(), "non-finite uniform leaked: {u:?}");
    }
    for inst in &prepared.instances {
        for val in inst
            .transform
            .iter()
            .chain(&inst.rot_kind)
            .chain(&inst.color_primary)
            .chain(&inst.color_accent)
            .chain(&inst.params)
        {
            assert!(
                val.is_finite(),
                "non-finite value leaked into GpuInstance: {inst:?}"
            );
        }
    }
}

fn water_lava_swamp_baseline() -> RenderSnapshot {
    let mut terrain = vec![TerrainKind::DeepWater; 16 * 16];
    for y in 0..16 {
        let kind = if y < 8 {
            TerrainKind::MoltenSlag
        } else {
            TerrainKind::AcidSwamp
        };
        terrain[y * 16 + 8..y * 16 + 16].fill(kind);
    }
    RenderSnapshot {
        biome: BiomeKind::NeonRidge,
        camera: Camera2D::new([8.0, 8.0], 18.0),
        map_width: 16,
        map_height: 16,
        tile_size: 1.0,
        time_secs: 0.0,
        terrain,
        fog: Some(RenderFogGrid::filled(16, 16, 1.0, FogVisibility::Visible)),
        ..Default::default()
    }
}

/// `P3NR-008`: Non-finite `snapshot.time_secs`, non-finite/`<= 0` `tile_size`/`cell_size`,
/// and non-finite entity radii/speeds/altitudes must never poison `FrameUniforms`, `GpuInstance`,
/// or CPU/GPU terrain shaders (e.g. black `NaN` water/lava pixels).
#[test]
fn p3nr008_nonfinite_time_tile_size_cell_size_and_inf_radii_never_poison_frame() {
    let baseline = water_lava_swamp_baseline();
    let (baseline_px, _) = render_snapshot_software(&baseline, 96, 96);

    // Ensure baseline water pixels are genuine non-black water colors.
    let water_px = crate::sample_rgba(&baseline_px, 96, 16, 16);
    assert!(
        water_px[2] > 20,
        "baseline water pixel must be visibly lit, got {water_px:?}"
    );

    // 1. Non-finite `time_secs` (NaN, +Inf, -Inf) must match `time_secs = 0.0` bit-for-bit.
    for bad_time in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut snap = baseline.clone();
        snap.time_secs = bad_time;
        let prep = prepare_frame(&snap, 96, 96);
        assert_all_uniforms_and_instances_finite(&prep);
        assert_eq!(prep.uniforms.viewport_time[2], 0.0);
        let (px, _) = render_snapshot_software(&snap, 96, 96);
        assert_eq!(
            px, baseline_px,
            "non-finite time_secs ({bad_time}) must produce identical pixels to time_secs=0.0"
        );
    }

    // 2. Non-finite / <= 0 `tile_size`, `fog.cell_size`, and `+Inf`/`NaN` entity radii/speed/altitude
    //    must keep every uniform and every GpuInstance strictly finite.
    let mut hostile = baseline.clone();
    hostile.time_secs = f32::NAN;
    hostile.tile_size = f32::INFINITY;
    if let Some(fog) = &mut hostile.fog {
        fog.cell_size = f32::INFINITY;
    }
    hostile.units.push(RenderUnit {
        id: UnitId::new(10, 0),
        code_name: "core:tank".to_owned(),
        pos: [8.0, 8.0],
        radius: f32::INFINITY,
        speed: f32::INFINITY,
        altitude: f32::INFINITY,
        selected: true,
        ..Default::default()
    });
    hostile.units.push(RenderUnit {
        id: UnitId::new(11, 0),
        code_name: "core:land_factory_t1".to_owned(),
        pos: [6.0, 6.0],
        radius: f32::INFINITY,
        is_structure: true,
        selected: true,
        ..Default::default()
    });
    hostile.units.push(RenderUnit {
        id: UnitId::new(12, 0),
        code_name: "core:gunship".to_owned(),
        pos: [9.0, 9.0],
        radius: 1.0,
        domain: MoveDomain::Air,
        speed: f32::INFINITY,
        altitude: f32::INFINITY,
        ..Default::default()
    });

    let hostile_prep = prepare_frame(&hostile, 96, 96);
    assert_all_uniforms_and_instances_finite(&hostile_prep);
    assert_eq!(hostile_prep.uniforms.map_info[2], 1.0);
    assert_eq!(hostile_prep.uniforms.fog_info[2], 1.0);
    let (hostile_px, _) = render_snapshot_software(&hostile, 96, 96);
    assert!(
        crate::sample_rgba(&hostile_px, 96, 16, 16)[2] > 20,
        "hostile non-finite snapshot must not poison water pixels black"
    );

    // 3. Also test `tile_size <= 0.0` and `fog.cell_size <= 0.0`.
    let mut zero_tile = baseline.clone();
    zero_tile.tile_size = 0.0;
    if let Some(fog) = &mut zero_tile.fog {
        fog.cell_size = -4.0;
    }
    let zero_prep = prepare_frame(&zero_tile, 96, 96);
    assert_all_uniforms_and_instances_finite(&zero_prep);
    assert_eq!(zero_prep.uniforms.map_info[2], 1.0);
    assert_eq!(zero_prep.uniforms.fog_info[2], 1.0);

    // 4. Directly poisoned `PreparedFrame` uniforms (bypassing `prepare_frame`) must still render
    //    cleanly in `software.rs` without black `NaN` water corruption.
    let mut poisoned_prep = prepare_frame(&baseline, 96, 96);
    poisoned_prep.uniforms.viewport_time[2] = f32::NAN;
    poisoned_prep.uniforms.map_info[2] = f32::INFINITY;
    poisoned_prep.uniforms.fog_info[2] = f32::INFINITY;
    let (poisoned_px, _) = render_prepared_to_rgba(&poisoned_prep);
    assert_eq!(
        poisoned_px, baseline_px,
        "software rasterizer must defensively sanitize NaN time and Inf tile/fog sizes"
    );
}

/// `P3NR-011`: `decode_png_to_rgba` pre-validates PNG chunks before invoking `png::Decoder`,
/// cleanly returning `Err(...)` instead of panicking inside `png 0.18.1` on malformed `PLTE`,
/// invalid `tRNS`, missing `PLTE`, or unrecognized critical chunks.
#[test]
fn p3nr011_decode_png_to_rgba_rejects_malformed_plte_trns_and_critical_chunks_without_panicking() {
    // 1x1 8-bit indexed image IHDR (color_type = 3, bit_depth = 8) + 1x1 scanline [filter=0, idx=0].
    let ihdr_indexed_1x1: [u8; 13] = [
        0, 0, 0, 1, // width = 1
        0, 0, 0, 1, // height = 1
        8, // bit_depth = 8
        3, // color_type = Indexed
        0, 0, 0, // compression, filter, interlace
    ];
    let idat_1x1 = zlib_store(&[0x00, 0x00]);

    // 1. Exact Track 3 reproducer: 4-byte PLTE (not divisible by 3 -> panicked png 0.18.1!).
    for bad_plte in [
        vec![],
        vec![10],
        vec![10, 20],
        vec![10, 20, 30, 40],
        vec![10, 20, 30, 40, 50],
        vec![0xAA; 771], // > 768 bytes (257 entries -> panicked png 0.18.1!)
    ] {
        let png = build_png(&[
            (*b"IHDR", &ihdr_indexed_1x1),
            (*b"PLTE", &bad_plte),
            (*b"IDAT", &idat_1x1),
            (*b"IEND", &[]),
        ]);
        let err = decode_png_to_rgba(&png)
            .expect_err("malformed PLTE length must return Err without panicking");
        assert!(
            err.contains("PLTE"),
            "expected PLTE validation error for len={}, got: {err}",
            bad_plte.len()
        );
    }

    // 2. Indexed PNG missing required PLTE must return clean Err.
    let no_plte = build_png(&[
        (*b"IHDR", &ihdr_indexed_1x1),
        (*b"IDAT", &idat_1x1),
        (*b"IEND", &[]),
    ]);
    assert!(decode_png_to_rgba(&no_plte).is_err());

    // 3. 4-bit grayscale PNG with empty tRNS chunk (`len == 0` -> panicked png 0.18.1 `trns[0]`).
    let ihdr_gray4_1x1: [u8; 13] = [
        0, 0, 0, 1, // width = 1
        0, 0, 0, 1, // height = 1
        4, // bit_depth = 4
        0, // color_type = Grayscale
        0, 0, 0,
    ];
    let bad_gray_trns = build_png(&[
        (*b"IHDR", &ihdr_gray4_1x1),
        (*b"tRNS", &[]),
        (*b"IDAT", &idat_1x1),
        (*b"IEND", &[]),
    ]);
    let err = decode_png_to_rgba(&bad_gray_trns)
        .expect_err("empty grayscale tRNS must return Err without panicking");
    assert!(
        err.contains("tRNS"),
        "expected tRNS validation error, got: {err}"
    );

    // 4. Unrecognized critical chunk (uppercase first byte -> bit 5 == 0) must be rejected.
    let unknown_critical = build_png(&[
        (*b"IHDR", &ihdr_indexed_1x1),
        (*b"PLTE", &[255, 0, 128]),
        (*b"AbCd", &[1, 2, 3]),
        (*b"IDAT", &idat_1x1),
        (*b"IEND", &[]),
    ]);
    let err = decode_png_to_rgba(&unknown_critical)
        .expect_err("unrecognized critical PNG chunk must be rejected");
    assert!(
        err.contains("critical"),
        "expected unrecognized critical chunk error, got: {err}"
    );

    // 5. Valid indexed PNG with valid PLTE + valid tRNS + ancillary chunk decodes cleanly to RGBA.
    let valid_indexed = build_png(&[
        (*b"IHDR", &ihdr_indexed_1x1),
        (*b"PLTE", &[0x12, 0x34, 0x56, 0xAB, 0xCD, 0xEF]),
        (*b"tRNS", &[0x80]),
        (*b"tEXt", b"Comment\0ok"),
        (*b"IDAT", &idat_1x1),
        (*b"IEND", &[]),
    ]);
    let (rgba, w, h) = decode_png_to_rgba(&valid_indexed).expect("valid indexed PNG must decode");
    assert_eq!((w, h), (1, 1));
    assert_eq!(rgba, vec![0x12, 0x34, 0x56, 0x80]);
}
