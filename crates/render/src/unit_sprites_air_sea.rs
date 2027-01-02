//! Flight decks, hydrofoils, aircraft and superheavy walkers.
use crate::{
    unit_art::{ALLOY, BLACK, EDGE, GLASS, IRON, LAMP, PAINT, RUBBER, SIDES, STEEL, STRIPE},
    unit_atlas::TileCanvas,
    unit_sprites_land::claw,
};

pub(crate) fn paint_air_sea_exp_chassis(c: &mut TileCanvas, slug: &str) -> bool {
    match slug {
        "interceptor" | "heavy_interceptor" | "amphibious_jet" | "spy_drone" | "bomber"
        | "fire_bee" => wing(c, slug),
        "gunship" | "helicopter" | "light_gunship" | "aa_beam_gunship" | "dropship"
        | "flying_fortress" | "missile_airship" => airframe(c, slug),
        "attack_submarine" | "underwater_probe" | "heavy_sub" | "nautilus" => submarine(c, slug),
        "gunboat" | "builder_ship" | "missile_ship" | "heavy_missile_ship" | "heavy_aa_ship"
        | "battleship" | "heavy_battleship" | "carrier" => ship(c, slug),
        "experimental_spider" | "modular_spider" => spider(c, slug == "modular_spider"),
        _ => return false,
    }
    true
}

fn wing(c: &mut TileCanvas, slug: &str) {
    // Sweep, chord and engine spacing define the planform even at strategic zoom.
    let (tip, chord, back, span) = match slug {
        "interceptor" => (-36, 13, -30, 11),
        "heavy_interceptor" => (-22, 21, -42, 19),
        "bomber" => (-26, 25, -46, 26),
        "amphibious_jet" => (18, 17, -42, 20),
        "spy_drone" => (-27, 15, 1, 9),
        _ => (6, 24, -47, 23),
    };
    for s in SIDES {
        c.panel(
            &[(back, 0), (48, 0), (tip + chord, s * 55), (tip, s * 57)],
            STEEL,
        );
        c.panel(
            &[
                (back + 6, s * 6),
                (30, s * 6),
                (tip + chord - 3, s * 48),
                (tip + 3, s * 47),
            ],
            PAINT,
        );
        c.wire((33, s * 9), (tip + chord, s * 53), 3, EDGE);
        c.mark(tip + chord / 2, s * 54, 4, 2, LAMP);
        if slug == "spy_drone" {
            continue;
        }
        if slug == "bomber" {
            c.engine(-17, s * 36, 19, 7);
            c.vent(-22, s * 17, 13, 6);
        } else if slug == "fire_bee" {
            c.bearing(1, s * 38, 14, LAMP);
            c.wire((16, s * 9), (54, s * 14), 6, ALLOY);
            c.mark(49, s * 14, 6, 2, LAMP);
        } else {
            c.panel(
                &[(-19, s * 6), (-50, s * 32), (-55, s * 32), (-39, s * 5)],
                ALLOY,
            );
            c.wire((-45, s * 25), (-35, s * 11), 4, PAINT);
            if slug != "interceptor" {
                c.engine(4, s * 39, 19, 6);
            }
        }
        c.engine(-18, span * s, 24, 8);
        match slug {
            "interceptor" => c.port(39, s * 16, 12),
            "heavy_interceptor" => {
                c.port(49, s * 16, 16);
                c.port(31, s * 29, 12);
            }
            "fire_bee" => {
                c.port(56, s * 14, 15);
                c.rack(14, s * 33, 2, 2);
            }
            "bomber" => {
                // Open ordnance bays with two bright release rails.
                c.slab(-6, s * 16, 27, 7, 4, BLACK);
                for x in [-23, -12, -1, 10] {
                    c.slab(x, 16 * s, 5, 5, 3, STEEL);
                    c.mark(x, 16 * s, 2, 3, LAMP);
                }
                c.mark(-6, 22 * s, 23, 1, STRIPE);
            }
            _ => {}
        }
    }
    if slug == "spy_drone" {
        c.slab(15, 0, 20, 15, 10, IRON);
        c.bearing(21, 0, 14, LAMP);
        c.mark(-4, 0, 3, 6, STRIPE);
    } else {
        c.panel(
            &[
                (-34, -10),
                (23, -12),
                (59, -2),
                (59, 2),
                (23, 12),
                (-34, 10),
            ],
            ALLOY,
        );
        c.panel(&[(-33, -6), (1, -9), (15, 0), (1, 9), (-33, 6)], PAINT);
        c.cockpit(22, 0, 14, 8);
        if slug == "bomber" {
            c.vent(-13, 0, 13, 5);
        }
        if slug == "fire_bee" {
            c.slashes(-10, 0, 4, LAMP);
        }
    }
}

fn airframe(c: &mut TileCanvas, slug: &str) {
    let (w, h) = match slug {
        "helicopter" => (28, 13),
        "light_gunship" => (32, 15),
        "gunship" => (39, 19),
        "dropship" => (39, 21),
        "flying_fortress" => (52, 32),
        "missile_airship" => (50, 20),
        _ => (37, 27),
    };
    if matches!(slug, "helicopter" | "light_gunship" | "gunship") {
        c.panel(&[(-57, -4), (0, -12), (0, 12), (-57, 4)], ALLOY);
        c.slab(-48, 0, 5, 19, 4, PAINT);
        c.mark(-51, 0, 8, 3, IRON);
        c.bearing(-50, 0, 6, LAMP);
    }
    for s in SIDES {
        c.panel(
            &[(-23, s * 6), (19, s * 5), (0, s * 40), (-16, s * 41)],
            IRON,
        );
        match slug {
            "helicopter" => c.engine(-6, s * 19, 15, 7),
            "light_gunship" => {
                c.panel(
                    &[(-41, s * 41), (-20, s * 18), (12, s * 18), (-13, s * 47)],
                    PAINT,
                );
                c.engine(-10, s * 21, 18, 7);
                c.wire((-30, s * 39), (-8, s * 30), 3, LAMP);
            }
            "gunship" => {
                c.slab(-5, s * 37, 32, 17, 7, IRON);
                c.engine(-6, s * 24, 25, 10);
                c.rack(8, s * 41, 3, 2);
                c.bearing(-23, s * 40, 13, STRIPE);
                c.port(36, s * 38, 9);
            }
            "aa_beam_gunship" => {
                c.slab(0, s * 34, 34, 8, 4, PAINT);
                for x in [-22, 24] {
                    c.bearing(x, s * 38, 14, LAMP);
                }
            }
            "missile_airship" => {
                c.engine(-12, s * 28, 36, 11);
                c.slab(-19, s * 42, 25, 17, 10, STEEL);
                c.bearing(-19, s * 42, 16, STRIPE);
                c.bearing(-19, s * 42, 9, LAMP);
                c.rack(20, s * 35, 3, 3);
                c.port(50, s * 26, 10);
                c.port(45, s * 40, 9);
            }
            "flying_fortress" => {
                c.slab(-1, s * 38, 52, 13, 9, ALLOY);
                for x in [-31, 28] {
                    c.slab(x, s * 41, 21, 18, 9, PAINT);
                    c.bearing(x, s * 41, 17, RUBBER);
                    c.bearing(x, s * 41, 11, LAMP);
                }
                c.vent(0, s * 41, 9, 7);
            }
            _ => {
                c.slab(0, s * 33, 14, 16, 6, PAINT);
                c.bearing(0, s * 32, 15, LAMP);
            }
        }
    }
    c.slab(4, 0, w, h, h / 2, ALLOY);
    c.slab(0, 0, w - 5, h - 3, h / 3, PAINT);
    c.vent(14 - w, 0, 8, h - 7);
    c.cockpit(w - 8, 0, 12, h - 5);
    if matches!(slug, "dropship" | "flying_fortress") {
        c.slab(-7, 0, w - 21, h - 6, 5, IRON);
        for y in [-1, 1] {
            c.mark(-7, y * (h - 10), w - 25, 1, STRIPE);
        }
        c.slashes(-6, 0, 4, EDGE);
        if slug == "flying_fortress" {
            c.rack(3, 0, 3, 2);
        }
    } else {
        c.bearing(0, 0, 10, IRON);
    }
}

fn submarine(c: &mut TileCanvas, slug: &str) {
    let (w, h) = match slug {
        "underwater_probe" => (32, 19),
        "attack_submarine" => (54, 15),
        "heavy_sub" => (55, 20),
        _ => (56, 29),
    };
    for s in SIDES {
        c.panel(
            &[
                (-w, 0),
                (-w + 5, s * (h + 16)),
                (-w + 13, s * (h + 15)),
                (-w + 28, 0),
            ],
            PAINT,
        );
        if slug == "nautilus" {
            c.panel(
                &[(-34, s * 13), (31, s * 12), (10, s * 47), (-19, s * 42)],
                STEEL,
            );
            c.engine(-4, s * 42, 24, 10);
        } else if slug != "underwater_probe" {
            c.panel(
                &[
                    (4, s * 9),
                    (11, s * (h + 14)),
                    (20, s * (h + 10)),
                    (23, s * 9),
                ],
                ALLOY,
            );
        }
    }
    c.slab(1, 0, w, h, h - 3, IRON);
    c.slab(5, 0, w - 5, h - 4, h - 6, STEEL);
    for s in SIDES {
        c.wire((14 - w, s * (h - 5)), (w - 12, s * (h - 5)), 5, PAINT);
    }
    if slug == "underwater_probe" {
        c.bearing(11, 0, 15, LAMP);
        c.engine(-24, 0, 14, 9);
    } else {
        c.slab(-4, 0, 14, 8, 6, PAINT);
        c.mark(5, 0, 2, 5, LAMP);
        c.mark(-w + 3, 0, 2, 6, LAMP);
        if slug == "heavy_sub" {
            c.rack(4, 0, 2, 2);
            for s in SIDES {
                c.port(56, 6 * s, 17);
                c.port(45, 18 * s, 13);
            }
        } else if slug == "attack_submarine" {
            for s in SIDES {
                c.port(54, s * 6, 14);
            }
        }
        if slug == "nautilus" {
            c.rack(-27, 0, 2, 3);
            c.bearing(26, 0, 13, LAMP);
        }
    }
}

fn ship(c: &mut TileCanvas, slug: &str) {
    let beam = match slug {
        "gunboat" => 15,
        "builder_ship" => 22,
        "missile_ship" => 20,
        "heavy_missile_ship" => 29,
        "heavy_aa_ship" => 25,
        "battleship" => 21,
        "heavy_battleship" => 28,
        _ => 35,
    };
    for s in SIDES {
        let y = beam * s;
        c.panel(
            &[
                (-54, 0),
                (-54, y - 6 * s),
                (-29, y),
                (20, y),
                (59, 4 * s),
                (59, 0),
            ],
            STEEL,
        );
        c.panel(
            &[
                (-49, y - 6 * s),
                (-27, y - s),
                (13, y - s),
                (45, 9 * s),
                (9, y - 10 * s),
                (-45, y - 12 * s),
            ],
            PAINT,
        );
        c.wire((19, y - s), (53, 6 * s), 2, EDGE);
        c.mark(-53, s * (beam / 2), 2, 3, LAMP);
        match slug {
            "builder_ship" => claw(c, 10, s, 24),
            "missile_ship" => {
                c.panel(
                    &[(-50, s * 12), (-17, s * 13), (8, s * 24), (-43, s * 32)],
                    IRON,
                );
                c.rack(-25, y, 2, 2);
                c.mark(14, y - s * 3, 10, 2, LAMP);
            }
            "heavy_missile_ship" => {
                c.slab(-11, y, 42, 16, 7, PAINT);
                c.rack(-26, y, 4, 2);
                c.rack(10, y, 2, 2);
                c.engine(32, y, 15, 9);
                c.mark(20, s * 41, 7, 2, LAMP);
            }
            "heavy_aa_ship" => c.engine(-10, y, 32, 9),
            "heavy_battleship" => {
                c.rack(-18, y, 2, 2);
                c.bearing(10, y, 9, PAINT);
            }
            "carrier" => c.engine(-17, y, 35, 9),
            _ => c.vent(-38, 6 * s, 10, 5),
        }
    }
    if slug == "carrier" {
        c.slab(1, 0, 55, 27, 6, IRON);
        for y in [-20, 20] {
            c.mark(1, y, 51, 2, ALLOY);
        }
        for x in (-44..51).step_by(14) {
            c.mark(x, -5, 4, 1, EDGE);
        }
        c.slashes(37, 8, 4, STRIPE);
        c.slab(-9, 19, 22, 10, 4, PAINT);
        c.cockpit(1, 19, 9, 7);
    } else {
        c.slab(-9, 0, 18, beam / 2 + 3, 6, ALLOY);
        c.cockpit(2, 0, 8, beam / 2 + 1);
        c.slab(-15, 0, 9, beam / 2, 4, PAINT);
        if slug == "heavy_aa_ship" {
            c.bearing(-14, 0, 12, LAMP);
        } else if slug == "builder_ship" {
            c.mark(-15, 0, 7, 2, EDGE);
            c.mark(-15, 0, 2, 7, EDGE);
        } else if slug == "battleship" {
            c.bearing(33, 0, 10, IRON);
        }
    }
}

fn spider(c: &mut TileCanvas, modular: bool) {
    for s in SIDES {
        // The moving lower links are drawn by SUB_WALKER_LEGS. These are
        // the fixed hip yokes, spaced to match the three alternating pairs.
        for x in [-30, 0, 30] {
            c.wire((x / 2, s * 12), (x, s * 38), 18, RUBBER);
            c.slab(x, s * 35, 11, 12, 6, STEEL);
            c.bearing(x, s * 38, 9, if modular { STRIPE } else { LAMP });
        }
    }
    if modular {
        c.slab(0, 0, 36, 34, 17, PAINT);
        // Recessed hardpoints follow the six mounting offsets on the hex ring.
        for s in SIDES {
            for (x, y) in [(-20, 15 * s), (20, 15 * s), (0, 25 * s)] {
                c.slab(x, y, 10, 10, 6, ALLOY);
                c.bearing(x, y, 9, GLASS);
                c.disc(x, y, 3, LAMP);
            }
        }
        c.bearing(0, 0, 13, LAMP);
    } else {
        c.slab(-20, 0, 25, 30, 14, STEEL);
        c.vent(-30, 0, 8, 17);
        c.slab(9, 0, 26, 29, 13, PAINT);
        c.cockpit(30, 0, 13, 18);
        for s in SIDES {
            c.wire((28, s * 20), (51, s * 13), 6, ALLOY);
        }
    }
}
