//! Shared RGBA8 mip generation and software equivalent of the instanced atlas sampler.

use std::sync::OnceLock;

pub(crate) const TILE_SIZE: u32 = 128;
const MIN_TILE: u32 = 8;
pub(crate) const MIP_COUNT: u32 = (TILE_SIZE / MIN_TILE).ilog2() + 1;

pub(crate) const fn resident_bytes(base_bytes: u64) -> u64 {
    let mut bytes = 0;
    let mut level = 0;
    while level < MIP_COUNT {
        bytes += base_bytes >> (level * 2);
        level += 1;
    }
    bytes
}

/// The caller owns level zero. Build the smaller levels only on first use after painting.
#[derive(Clone, Copy)]
pub(crate) struct Atlas<'a> {
    pub dim: u32,
    pub pixels: &'a [u8],
    pub mips: &'a OnceLock<Vec<Vec<u8>>>,
}

impl<'a> Atlas<'a> {
    /// Uploading to a device need not populate the persistent CPU sampling cache.
    pub fn for_each_level(self, mut visit: impl FnMut(u32, &[u8])) {
        visit(0, self.pixels);
        if let Some(levels) = self.mips.get() {
            for level in 1..MIP_COUNT {
                visit(level, &levels[level as usize - 1]);
            }
        } else {
            let mut previous = self.pixels;
            let mut scratch;
            for level in 1..MIP_COUNT {
                scratch = downsample(previous, (self.dim >> (level - 1)) as usize);
                visit(level, &scratch);
                previous = &scratch;
            }
        }
    }

    pub fn level(self, level: u32) -> &'a [u8] {
        if level == 0 {
            return self.pixels;
        }
        let levels = self.mips.get_or_init(|| {
            let mut levels = Vec::new();
            for i in 1..MIP_COUNT {
                let previous = levels.last().map_or(self.pixels, Vec::as_slice);
                levels.push(downsample(previous, (self.dim >> (i - 1)) as usize));
            }
            levels
        });
        &levels[level as usize - 1]
    }

    /// Use the shorter projected side for an isotropic filter independent of sprite rotation.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn sampler(self, screen_pixels: f32) -> TileSampler<'a> {
        let safe_px = if screen_pixels.is_finite() {
            screen_pixels.max(1e-4)
        } else {
            1e-4
        };
        let step = safe_px.recip();
        let lod = (TILE_SIZE as f32 * step)
            .log2()
            .clamp(0., (MIP_COUNT - 1) as f32);
        let fine = lod as u32;
        let coarse = lod.ceil() as u32;
        TileSampler {
            fine: self.level(fine),
            coarse: self.level(coarse),
            blend: lod.fract(),
            grid: (self.dim / TILE_SIZE) as usize,
            tile: (TILE_SIZE >> fine) as usize,
            // One pixel covers at least half a texel of the coarser mip. Match instanced.wgsl.
            inset: step.clamp(1. / TILE_SIZE as f32, 0.5 / MIN_TILE as f32),
        }
    }
}

/// All tile origins and widths are even at each reduction, so every aligned 2×2 box
/// lies entirely in one tile. Average coverage and store straight, coverage-weighted
/// RGB (material masks for units). Transparent texels contribute no color.
fn downsample(pixels: &[u8], dim: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(dim * dim);
    for rows in pixels.as_chunks::<4>().0.chunks_exact(dim * 2) {
        let (top, bottom) = rows.split_at(dim);
        for (a, b) in top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0) {
            let mut rgb = [0_u32; 3];
            let mut coverage = 0;
            for pixel in [a[0], a[1], b[0], b[1]] {
                let alpha = u32::from(pixel[3]);
                coverage += alpha;
                for c in 0..3 {
                    rgb[c] += u32::from(pixel[c]) * alpha;
                }
            }
            if coverage < 2 {
                out.extend_from_slice(&[0; 4]);
            } else {
                // Each weighted mean and the mean alpha are bounded by 255.
                #[allow(clippy::cast_possible_truncation)]
                {
                    out.extend_from_slice(&rgb.map(|v| ((v + coverage / 2) / coverage) as u8));
                    out.push(((coverage + 2) / 4) as u8);
                }
            }
        }
    }
    out
}

pub(crate) struct TileSampler<'a> {
    fine: &'a [u8],
    coarse: &'a [u8],
    blend: f32,
    grid: usize,
    tile: usize,
    inset: f32,
}

impl TileSampler<'_> {
    pub fn sample(&self, index: u8, p: [f32; 2]) -> [f32; 4] {
        if !(p[0].is_finite() && p[1].is_finite()) {
            return [0.0; 4];
        }
        let index = usize::from(index).min(self.grid * self.grid - 1);
        let uv = p.map(|v| (v * 0.5 + 0.5).clamp(self.inset, 1. - self.inset));
        let a = bilinear(self.fine, self.grid, self.tile, index, uv);
        if !self.blend.is_finite() || self.blend <= 0.0 || self.tile <= MIN_TILE as usize {
            return a;
        }
        let b = bilinear(self.coarse, self.grid, self.tile / 2, index, uv);
        std::array::from_fn(|i| a[i] + (b[i] - a[i]) * self.blend)
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn bilinear(pixels: &[u8], grid: usize, tile: usize, index: usize, uv: [f32; 2]) -> [f32; 4] {
    let [x, y] = uv.map(|v| v * tile as f32 - 0.5);
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(tile - 1), (y0 + 1).min(tile - 1));
    let ox = (index % grid) * tile;
    let oy = (index / grid) * tile;
    let read = |x, y| ((oy + y) * (tile * grid) + ox + x) * 4;
    let [nw, ne, sw, se] = [read(x0, y0), read(x1, y0), read(x0, y1), read(x1, y1)];
    std::array::from_fn(|i| {
        let channel = |base: usize| f32::from(pixels[base + i]);
        let top = channel(nw) + (channel(ne) - channel(nw)) * x.fract();
        let bottom = channel(sw) + (channel(se) - channel(sw)) * x.fract();
        (top + (bottom - top) * y.fract()) / 255.
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ATLAS_DIM, PROP_ATLAS_DIM, global_unit_atlas};

    #[test]
    fn isolated_mips_preserve_coverage_and_keep_adjacent_tiles_empty() {
        assert_eq!(MIP_COUNT, 5);
        for dim in [ATLAS_DIM, PROP_ATLAS_DIM] {
            let mut pixels = vec![0_u8; (dim * dim * 4) as usize];
            // Fill the first tile right up to both seams. Hidden magenta must have
            // zero weight in the half-covered blue/green checks at every level.
            for y in 0..TILE_SIZE {
                for x in 0..TILE_SIZE {
                    let offset = ((y * dim + x) * 4) as usize;
                    let color = if (x + y) % 2 == 0 {
                        [0, 128, 255, 255]
                    } else {
                        [255, 0, 255, 0]
                    };
                    pixels[offset..offset + 4].copy_from_slice(&color);
                }
            }
            let atlas = Atlas {
                dim,
                pixels: &pixels,
                mips: &OnceLock::new(),
            };
            let mut bytes = 0;
            for level in 0..MIP_COUNT {
                let side = (dim >> level) as usize;
                let tile = (TILE_SIZE >> level) as usize;
                let mip = atlas.level(level);
                assert_eq!(mip.len(), side * side * 4);
                bytes += mip.len() as u64;
                for (y, row) in mip.as_chunks::<4>().0.chunks_exact(side).enumerate() {
                    let end = if y < tile { tile } else { 0 };
                    assert!(row[end..].iter().all(|p| p[3] == 0));
                    if level != 0 {
                        assert!(row[..end].iter().all(|p| *p == [0, 128, 255, 128]));
                    }
                }
            }
            assert_eq!(bytes, resident_bytes(pixels.len() as u64));
            for size in [200., 96., 48., 21., 10., 4.] {
                let sampler = atlas.sampler(size);
                for neighbor in [1, u8::try_from(dim / TILE_SIZE).unwrap()] {
                    assert_eq!(sampler.sample(neighbor, [-1.1, -1.1])[3].to_bits(), 0);
                }
            }
        }
    }

    #[test]
    fn streaming_and_cached_mips_are_identical() {
        let atlas = crate::PropAtlas::generate();
        let texture = atlas.texture();
        let mut streamed = Vec::new();
        texture.for_each_level(|_, bytes| streamed.push(bytes.to_vec()));
        assert!(texture.mips.get().is_none());
        assert_eq!(streamed.len(), MIP_COUNT as usize);
        for level in 0..MIP_COUNT {
            assert_eq!(streamed[level as usize], texture.level(level));
        }
        texture.for_each_level(|level, bytes| assert_eq!(bytes, streamed[level as usize]));
    }

    #[test]
    fn replacing_a_mod_sprite_invalidates_the_smaller_levels() {
        let mut atlas = global_unit_atlas().clone();
        let name = "custom:probe";
        let tile = atlas
            .register_custom_unit_rgba(name, &[255; 4], 1, 1, None, None)
            .chassis_tile;
        assert!(atlas.texture().sampler(8.).sample(tile, [0.; 2])[3] > 0.99);
        let replacement = atlas.register_custom_unit_rgba(name, &[0; 4], 1, 1, None, None);
        assert_eq!(tile, replacement.chassis_tile);
        assert_eq!(
            atlas.texture().sampler(8.).sample(tile, [0.; 2])[3].to_bits(),
            0
        );
    }

    #[test]
    fn sampler_sanitizes_nan_and_negative_screen_pixels_and_coords() {
        let atlas = global_unit_atlas();
        for bad_px in [f32::NAN, f32::NEG_INFINITY, -10.0, 0.0, f32::INFINITY] {
            let sampler = atlas.texture().sampler(bad_px);
            let px = sampler.sample(0, [0.0, 0.0]);
            assert!(
                px.iter().all(|c| c.is_finite()),
                "non-finite sample for screen_pixels={bad_px}: {px:?}"
            );
            let nan_coord = sampler.sample(0, [f32::NAN, 0.0]);
            assert_eq!(nan_coord, [0.0; 4]);
        }
    }
}
