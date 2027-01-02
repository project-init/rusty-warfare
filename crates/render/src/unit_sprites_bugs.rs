//! Jointed limbs, bright shell panels and faceted resource deposits.
use crate::{
    unit_art::{ALLOY, BLACK, EDGE, GLASS, IRON, LAMP, PAINT, RUBBER, SIDES, STEEL, STRIPE},
    unit_atlas::TileCanvas,
};

pub(super) fn paint_chassis(c: &mut TileCanvas, slug: &str) -> bool {
    match slug {
        "credits_crates" => {
            for (x, y) in [(-23, -24), (23, -24), (0, 20)] {
                c.slab(x, y, 23, 22, 5, STEEL);
                c.slab(x, y, 17, 16, 3, PAINT);
                for s in SIDES {
                    c.mark(x + s * 11, y, 2, 19, BLACK);
                }
                c.mark(x, y, 6, 2, LAMP);
                c.mark(x, y, 2, 7, LAMP);
            }
        }
        "crystal_mid" => {
            c.slab(0, 0, 45, 44, 25, IRON);
            for (x, y, h) in [(-28, 3, 34), (27, -6, 29), (0, 1, 51)] {
                c.panel(
                    &[
                        (x, y - h),
                        (x + 18, y - 9),
                        (x + 14, y + 19),
                        (x, y + h),
                        (x - 17, y + 10),
                        (x - 18, y - 11),
                    ],
                    PAINT,
                );
                c.decal(&[(x, y - h + 5), (x + 14, y - 9), (x, y + h - 6)], GLASS);
                c.wire((x, y - h + 5), (x - 13, y - 9), 5, LAMP);
            }
        }
        "bug_nest" | "bug_extractor" | "bug_extractor_t2" | "bug_generator"
        | "bug_generator_t2" | "bug_turret" => hive(c, slug),
        "ladybug" => {
            legs(c, 44, 0);
            c.disc(23, 0, 19, STEEL);
            c.disc(-8, 0, 33, PAINT);
            c.mark(-7, 0, 32, 2, BLACK);
            for s in SIDES {
                c.disc(32, 9 * s, 4, LAMP);
                for (x, y) in [(-24, 12), (-7, 22), (7, 11)] {
                    c.disc(x, y * s, 6, BLACK);
                }
            }
        }
        "bug_generator_n" | "bug_generator_n_t2" => {
            let tier_two = slug.ends_with("_t2");
            legs(c, 50, 4);
            c.slab(0, 0, 36, 25, 16, PAINT);
            for x in if tier_two {
                &[-21, 0, 21][..]
            } else {
                &[-13, 13][..]
            } {
                c.bearing(*x, 0, 13, LAMP);
            }
        }
        "bug_fly" | "bug_bee" | "bug_pickup" | "bug_wasp" => winged(c, slug),
        "bug_melee_small" => beetle(c, 13, 35),
        "bug_melee" => beetle(c, 18, 43),
        "bug_melee_large" => beetle(c, 24, 49),
        "bug_melee_t31" => {
            beetle(c, 29, 53);
            c.slab(-7, 0, 26, 15, 9, ALLOY);
            c.slashes(-5, 0, 5, GLASS);
        }
        "bug_spore" => {
            legs(c, 41, 0);
            c.disc(-7, 0, 29, PAINT);
            for (x, y) in [(-15, -12), (-15, 12), (4, 0)] {
                c.bearing(x, y, 11, LAMP);
            }
            c.cockpit(23, 0, 10, 14);
        }
        "bug_ranged" | "bug_ranged_t2" => {
            let large = slug.ends_with("_t2");
            legs(c, if large { 52 } else { 42 }, 0);
            c.slab(-9, 0, 33, 24, 14, PAINT);
            for s in SIDES {
                c.bearing(-18, 12 * s, 10, GLASS);
                if large {
                    c.slab(11, s * 24, 20, 7, 5, ALLOY);
                }
            }
            c.slab(21, 0, 29, 13, 9, IRON);
            c.mark(26, 0, 22, 4, LAMP);
        }
        _ => return false,
    }
    true
}

fn legs(c: &mut TileCanvas, reach: i16, offset: i16) {
    for s in SIDES {
        for x in [-1, 0, 1] {
            let knee = (x * 27 + offset, s * (reach - 12));
            let tip = (x * 41 + offset, s * (reach - 6 * x * x));
            c.wire((x * 12, 0), knee, 15, RUBBER);
            c.wire(knee, tip, 10, BLACK);
            c.wire(knee, tip, 5, ALLOY);
            c.disc(knee.0, knee.1, 5, STRIPE);
        }
    }
}

fn beetle(c: &mut TileCanvas, size: i16, reach: i16) {
    legs(c, reach, -4);
    for s in SIDES {
        // Split mandible into two strictly convex polygons so the inner notch stays crisp.
        c.panel(
            &[
                (16, 5 * s),
                (24, (size + 7) * s),
                (48, (size + 4) * s),
                (39, 10 * s),
            ],
            ALLOY,
        );
        c.panel(&[(39, 10 * s), (48, (size + 4) * s), (55, 4 * s)], ALLOY);
        c.disc(47, 12 * s, 4, LAMP);
    }
    c.slab(-5, 0, 36, size, size / 2, PAINT);
    c.slab(15, 0, 14, size + 3, 9, STEEL);
    c.mark(22, 0, 3, size - 4, LAMP);
    c.vent(-18, 0, 11, size - 8);
}

fn winged(c: &mut TileCanvas, slug: &str) {
    let span = if slug == "bug_fly" { 42 } else { 53 };
    for s in SIDES {
        c.panel(
            &[
                (15, s * 6),
                (7, s * span),
                (-16, s * span),
                (-25, s * 34),
                (-10, s * 8),
            ],
            PAINT,
        );
        c.wire((6, s * 11), (-7, s * (span - 6)), 5, EDGE);
        if slug == "bug_wasp" {
            c.panel(
                &[(-8, s * 12), (-38, s * 42), (-48, s * 29), (-24, s * 10)],
                STEEL,
            );
        }
    }
    c.slab(-8, 0, 34, 15, 10, STEEL);
    c.cockpit(25, 0, 12, 14);
    match slug {
        "bug_bee" => c.slashes(-11, 0, 5, LAMP),
        "bug_pickup" => c.slab(-16, 0, 28, 22, 7, PAINT),
        "bug_wasp" => c.mark(-14, 0, 24, 5, GLASS),
        _ => c.bearing(-14, 0, 13, LAMP),
    }
}

fn hive(c: &mut TileCanvas, slug: &str) {
    c.slab(0, 0, 44, 44, 26, RUBBER);
    for s in SIDES {
        for t in SIDES {
            c.slab(s * 27, t * 27, 16, 16, 10, PAINT);
            c.bearing(
                s * 29,
                t * 29,
                9,
                if slug.ends_with("_t2") { LAMP } else { IRON },
            );
        }
    }
    c.disc(0, 0, 29, STEEL);
    match slug {
        "bug_nest" => {
            c.slab(0, 16, 19, 34, 7, IRON);
            c.slashes(0, 37, 5, LAMP);
            for (x, y) in [(-15, -9), (15, -9), (0, -28)] {
                c.bearing(x, y, 15, GLASS);
            }
        }
        "bug_turret" => c.bearing(0, 0, 23, GLASS),
        "bug_extractor" | "bug_extractor_t2" => {
            c.bearing(0, 0, 25, LAMP);
            for s in SIDES {
                c.mark(0, s * 36, 7, 14, STRIPE);
            }
        }
        _ => {
            c.slab(0, 0, 22, 22, 12, PAINT);
            for x in [-10, 0, 10] {
                c.mark(x, 0, 3, 14, LAMP);
            }
        }
    }
}
