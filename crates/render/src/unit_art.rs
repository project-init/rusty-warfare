//! Pixel-scale parts for the core fleet. Coordinates are relative to the pivot,
//! +X forward. The three inks are steel value, team paint and powered glass.
//! Scan converting at bake time keeps articulated mounts on the existing atlas.
use crate::unit_atlas::{TILE_SIZE, TileCanvas};

pub(super) type Ink = [u8; 3];
pub(super) const BLACK: Ink = [9, 0, 0];
pub(super) const RUBBER: Ink = [47, 0, 0];
pub(super) const IRON: Ink = [92, 0, 0];
pub(super) const STEEL: Ink = [139, 0, 0];
pub(super) const ALLOY: Ink = [177, 0, 0];
pub(super) const EDGE: Ink = [220, 0, 0];
pub(super) const PAINT: Ink = [128, 193, 0];
pub(super) const STRIPE: Ink = [186, 244, 0];
pub(super) const GLASS: Ink = [36, 0, 134];
pub(super) const LAMP: Ink = [130, 0, 247];
pub(super) const SIDES: [i16; 2] = [-1, 1];

impl TileCanvas {
    /// Convex plate with a black gasket, directional facets and a lightly worn face.
    pub(super) fn panel(&mut self, path: &[(i16, i16)], ink: Ink) {
        self.polygon(path, ink, true);
    }

    pub(super) fn decal(&mut self, path: &[(i16, i16)], ink: Ink) {
        self.polygon(path, ink, false);
    }

    // Coordinates are clipped to -61..=61 before the tile-centre offset.
    #[allow(clippy::cast_sign_loss)]
    fn polygon(&mut self, path: &[(i16, i16)], ink: Ink, bevel: bool) {
        let (top, bottom) = path
            .iter()
            .fold((60, -60), |(lo, hi), &(_, y)| (lo.min(y), hi.max(y)));
        let [value, paint, light] = ink.map(|c| f32::from(c) / 255.);
        let height = f32::from((bottom - top).max(1));
        let mut spans = [(64_i16, -64_i16); 128];
        for (&(x0, y0), &(x1, y1)) in path.iter().zip(path.iter().cycle().skip(1)) {
            let dy = 2 * (i32::from(y1) - i32::from(y0));
            let dx = i32::from(x1) - i32::from(x0);
            for y in y0.min(y1).max(-61)..y0.max(y1).min(61) {
                let x_i32 = i32::from(x0) + ((2 * (i32::from(y) - i32::from(y0)) + 1) * dx) / dy;
                let x = i16::try_from(x_i32.clamp(i32::from(i16::MIN), i32::from(i16::MAX)))
                    .unwrap_or(0);
                let span = &mut spans[(y + 64) as usize];
                span.0 = span.0.min(x);
                span.1 = span.1.max(x);
            }
        }
        for y in top.max(-61)..bottom.min(61) {
            let row = (y + 64) as usize;
            let (left, right) = spans[row];
            for x in left.max(-61)..right.min(61) {
                let mut tone = value;
                let mut tint = paint;
                let mut glow = light;
                if bevel {
                    let leading = (x - left).min(y - top);
                    let trailing = (right - x - 1).min(bottom - y - 1);
                    let edge = leading.min(trailing);
                    let grain = f32::from((x * 67 + y * 109 + x * y * 3).rem_euclid(31)) / 620.;
                    tone += 0.075 - (f32::from(y - top) / height) * 0.12 - grain;
                    if edge == 0 {
                        tone = 0.035;
                        tint = 0.;
                        glow = 0.;
                    } else if trailing <= 2 {
                        tone *= 0.46;
                        tint *= 0.58;
                        glow *= 0.45;
                    } else if leading <= 2 {
                        tone += 0.23;
                        tint *= 0.84;
                    } else if height > 13. && trailing <= 4 {
                        tone -= 0.12;
                        tint *= 0.8;
                    }
                }
                self.buf[row * TILE_SIZE as usize + (x + 64) as usize] =
                    [tone.clamp(0., 1.), tint, glow, 1.];
            }
        }
    }

    pub(super) fn slab(&mut self, x: i16, y: i16, w: i16, h: i16, cut: i16, ink: Ink) {
        let cut = cut.min(w).min(h);
        self.panel(
            &[
                (x - w + cut, y - h),
                (x + w - cut, y - h),
                (x + w, y - h + cut),
                (x + w, y + h - cut),
                (x + w - cut, y + h),
                (x - w + cut, y + h),
                (x - w, y + h - cut),
                (x - w, y - h + cut),
            ],
            ink,
        );
    }
    pub(super) fn mark(&mut self, x: i16, y: i16, w: i16, h: i16, ink: Ink) {
        self.decal(
            &[
                (x - w, y - h),
                (x + w, y - h),
                (x + w, y + h),
                (x - w, y + h),
            ],
            ink,
        );
    }
    pub(super) fn wire(&mut self, a: (i16, i16), b: (i16, i16), width: i16, ink: Ink) {
        let [steel, paint, light] = ink.map(|c| f32::from(c) / 255.);
        self.stroke_line(
            f32::from(a.0) / 60.,
            f32::from(a.1) / 60.,
            f32::from(b.0) / 60.,
            f32::from(b.1) / 60.,
            f32::from(width) / 120.,
            steel,
            paint,
            light,
        );
    }
    pub(super) fn disc(&mut self, x: i16, y: i16, r: i16, ink: Ink) {
        let [steel, paint, light] = ink.map(|c| f32::from(c) / 255.);
        self.fill_circle(
            f32::from(x) / 60.,
            f32::from(y) / 60.,
            f32::from(r) / 60.,
            steel,
            paint,
            light,
        );
    }
    pub(super) fn bearing(&mut self, x: i16, y: i16, r: i16, ink: Ink) {
        self.disc(x, y, r, BLACK);
        self.disc(x, y - 1, r - 2, ALLOY);
        self.disc(x, y, r - 3, IRON);
        self.disc(x, y, (r * 2 / 3).max(2), BLACK);
        self.disc(x, y, (r / 2).max(1), ink);
        if r > 9 {
            self.disc(x - 1, y - 2, r / 4, EDGE);
        }
    }
    pub(super) fn vent(&mut self, x: i16, y: i16, w: i16, h: i16) {
        self.mark(x, y, w, h, BLACK);
        for i in (x - w + 2..x + w - 1).step_by(4) {
            self.mark(i, y, 1, h - 1, IRON);
        }
        self.mark(x, y + h, w, 1, ALLOY);
    }
    pub(super) fn slashes(&mut self, x: i16, y: i16, n: i16, ink: Ink) {
        for i in 0..n {
            let d = x + 6 * i - 3 * n;
            self.decal(
                &[(d, y + 3), (d + 3, y - 3), (d + 6, y - 3), (d + 3, y + 3)],
                ink,
            );
        }
    }
    pub(super) fn cockpit(&mut self, x: i16, y: i16, w: i16, h: i16) {
        self.panel(
            &[
                (x - w, y - h),
                (x + w - 4, y - h),
                (x + w, y),
                (x + w - 4, y + h),
                (x - w, y + h),
            ],
            GLASS,
        );
        self.decal(
            &[
                (x - w + 3, y - h + 2),
                (x + w - 5, y - h + 2),
                (x + w - 3, y),
                (x - w + 5, y),
            ],
            LAMP,
        );
        self.mark(x - w + 3, y, 1, h - 1, BLACK);
        self.mark(x, y - h + 3, w / 3, 1, EDGE);
    }
    pub(super) fn engine(&mut self, x: i16, y: i16, w: i16, h: i16) {
        self.slab(x, y, w, h, 4, IRON);
        self.slab(x + 3, y, w - 3, h, 5, STEEL);
        self.mark(x - w + 1, y, 2, h - 2, BLACK);
        self.mark(x - w + 1, y, 1, h - 3, LAMP);
        self.mark(x + 2, y, w - 5, h / 3, PAINT);
        self.mark(x + 5, y, 1, h / 3, BLACK);
        self.mark(x + w - 4, y, 1, h - 3, EDGE);
    }
    /// Recessed forward-facing bore with a bright arming band and split muzzle.
    pub(super) fn port(&mut self, x: i16, y: i16, half_length: i16) {
        self.slab(x - half_length, y, half_length, 6, 3, IRON);
        self.mark(x - half_length, y - 3, half_length - 3, 1, EDGE);
        self.mark(x - 8, y, 2, 4, STRIPE);
        self.mark(x - 3, y, 3, 5, ALLOY);
        self.mark(x - 2, y, 2, 4, BLACK);
        self.mark(x - 4, y, 1, 3, LAMP);
    }
    pub(super) fn rack(&mut self, x: i16, y: i16, cols: i16, rows: i16) {
        self.slab(x, y, cols * 5 + 2, rows * 5 + 2, 3, IRON);
        for i in 0..cols {
            for j in 0..rows {
                let (a, b) = (x + 10 * i - 5 * (cols - 1), y + 10 * j - 5 * (rows - 1));
                self.mark(a, b, 4, 4, BLACK);
                self.mark(a - 1, b - 1, 2, 2, LAMP);
            }
        }
    }
}
