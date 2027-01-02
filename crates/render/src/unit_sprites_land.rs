//! Tracked armor, articulated walkers and ground-effect vehicles.
use crate::{
    unit_art::{ALLOY, BLACK, EDGE, GLASS, IRON, LAMP, PAINT, RUBBER, SIDES, STEEL, STRIPE},
    unit_atlas::TileCanvas,
};

pub(crate) fn paint_land_hover_chassis(c: &mut TileCanvas, slug: &str) -> bool {
    match slug {
        "builder" => {
            for s in SIDES {
                for x in [-24, 12] {
                    c.slab(x, s * 29, 15, 10, 5, RUBBER);
                    c.vent(x, s * 30, 10, 6);
                }
                claw(c, 5, s, 23);
            }
            c.slab(-8, 0, 34, 26, 11, STEEL);
            c.slab(-17, 0, 20, 21, 7, PAINT);
            c.vent(-22, 0, 9, 14);
            c.cockpit(12, 0, 10, 16);
            c.slashes(3, 0, 3, BLACK);
        }
        "tank" | "artillery" | "heavy_tank" | "mega_tank" | "tank_destroyer" | "plasma_tank"
        | "laser_tank" | "aa_missile_tank" | "heavy_artillery" | "mammoth_tank"
        | "experimental_tank" => armor(c, slug),
        "basic_mech"
        | "anti_air_mech"
        | "artillery_mech"
        | "mobile_turret"
        | "mech_engineer"
        | "minigun_mech"
        | "tesla_mech"
        | "plasma_mech"
        | "heavy_anti_air_mech"
        | "flame_mech"
        | "flying_mech"
        | "robot_crab" => walker(c, slug),
        "hovertank" | "heavy_hovertank" | "shielded_hovertank" | "support_hovertank"
        | "landing_craft" | "combat_engineer" | "scout" => hover(c, slug),
        _ => return false,
    }
    true
}

pub(super) fn claw(c: &mut TileCanvas, x: i16, s: i16, y: i16) {
    c.wire((x, 15 * s), (x + 27, y * s), 14, BLACK);
    c.wire((x, 15 * s), (x + 27, y * s), 9, ALLOY);
    c.panel(
        &[
            (x + 15, (y - 4) * s),
            (x + 27, (y - 8) * s),
            (x + 49, (y - 10) * s),
            (x + 34, (y + 6) * s),
            (x + 20, (y + 6) * s),
        ],
        PAINT,
    );
    c.wire((x + 34, (y - 6) * s), (x + 46, (y - 9) * s), 4, LAMP);
    c.bearing(x + 23, y * s, 7, EDGE);
}

fn track(canvas: &mut TileCanvas, x: i16, y: i16, w: i16, h: i16) {
    canvas.slab(x, y, w, h, 6, RUBBER);
    for cleat in (x - w + 5..x + w - 3).step_by(7) {
        canvas.mark(cleat, y, 2, h - 2, IRON);
        canvas.mark(cleat + 2, y, 1, h - 2, BLACK);
    }
    canvas.slab(x - 2, y, w - 7, h - 4, 4, STEEL);
    canvas.mark(x - 2, y, w - 10, 2, BLACK);
    canvas.mark(x - 4, y, w - 14, 1, PAINT);
}

fn track_guard(c: &mut TileCanvas, slug: &str, y: i16, s: i16) {
    match slug {
        "tank" => c.slashes(-18, s * 17, 2, EDGE),
        "artillery" => {
            c.wire((-27, y), (-51, y + 9 * s), 9, ALLOY);
            c.slab(-51, y + 9 * s, 5, 10, 3, PAINT);
            c.vent(-20, y, 14, 6);
        }
        "heavy_artillery" => {
            // Broad hydraulic recoil spades and armored magazine sponsons.
            c.wire((-24, y), (-49, 51 * s), 14, IRON);
            c.slab(-49, 47 * s, 10, 12, 3, PAINT);
            c.slashes(-49, 47 * s, 2, BLACK);
            c.slab(-14, y, 23, 16, 6, STEEL);
            for i in [-28, -18, -8, 2] {
                c.slab(i, y, 4, 12, 2, PAINT);
                c.mark(i, y + 8 * s, 2, 3, LAMP);
            }
            c.vent(27, y, 10, 6);
        }
        "tank_destroyer" => {
            c.panel(
                &[
                    (8, 19 * s),
                    (45, 12 * s),
                    (59, 28 * s),
                    (47, 48 * s),
                    (20, 40 * s),
                ],
                PAINT,
            );
            c.panel(
                &[(29, 36 * s), (50, 23 * s), (55, 30 * s), (46, 43 * s)],
                ALLOY,
            );
            c.slashes(30, 29 * s, 3, BLACK);
        }
        "laser_tank" => {
            // Swept radiator fins feed a narrow optical spine.
            c.panel(
                &[(-54, 49 * s), (-46, 22 * s), (19, 25 * s), (-21, 48 * s)],
                IRON,
            );
            for i in 0..4 {
                let x = i * 9 - 45;
                c.wire(
                    (x, 43 * s),
                    (x + 12, 29 * s),
                    5,
                    if i == 3 { LAMP } else { PAINT },
                );
            }
            c.mark(30, y, 11, 2, LAMP);
        }
        "aa_missile_tank" => c.rack(-19, y, 3, 2),
        "plasma_tank" => {
            c.bearing(-16, y, 21, STRIPE);
            c.bearing(-16, y, 13, LAMP);
            c.wire((4, y), (36, y - 8 * s), 5, GLASS);
            c.bearing(28, y - 3 * s, 10, LAMP);
        }
        "mammoth_tank" => {
            c.slab(24, y, 25, 17, 7, PAINT);
            c.slab(-27, y, 22, 16, 7, ALLOY);
            c.vent(-27, y, 15, 10);
            for x in [10, 24, 38] {
                c.slab(x, y, 6, 12, 4, IRON);
                c.mark(x, y, 2, 8, LAMP);
            }
            c.slab(49, 25 * s, 10, 19, 6, STEEL);
            c.mark(53, 25 * s, 2, 11, STRIPE);
        }
        "heavy_tank" => c.slab(16, y, 19, 7, 5, PAINT),
        "mega_tank" => c.rack(-28, y, 3, 2),
        _ => {
            c.slab(0, y, 19, 12, 7, PAINT);
            c.vent(0, y, 11, 6);
            c.rack(-34, y, 2, 2);
        }
    }
}

fn armor(c: &mut TileCanvas, slug: &str) {
    // Track span, shoulder separation, tread gauge and glacis length.
    let (length, span, gauge, bow) = match slug {
        "tank" => (44, 28, 10, 49),
        "artillery" => (46, 22, 8, 41),
        "heavy_tank" => (48, 33, 12, 51),
        "mega_tank" => (51, 35, 13, 48),
        "tank_destroyer" => (51, 27, 9, 57),
        "plasma_tank" => (43, 32, 10, 45),
        "laser_tank" => (46, 28, 10, 56),
        "aa_missile_tank" => (40, 34, 11, 40),
        "heavy_artillery" => (52, 35, 13, 48),
        "mammoth_tank" => (52, 36, 13, 54),
        _ => (55, 40, 12, 56),
    };
    c.slab(-3, 0, length - 1, span, 12, RUBBER);
    for s in SIDES {
        let y = span * s;
        if matches!(slug, "mega_tank" | "mammoth_tank" | "experimental_tank") {
            track(c, -length / 2 - 2, y, length / 2 - 2, gauge);
            track(c, length / 2 + 2, y, length / 2, gauge);
        } else {
            track(c, 0, y, length, gauge);
        }
        c.slab(-length + 9, 17 * s, 10, 9, 3, IRON);
        c.mark(-length + 2, 17 * s, 2, 5, LAMP);
        c.panel(
            &[
                (-25, 0),
                (-36, (span - 4) * s),
                (14, (span - 4) * s),
                (bow, (span - 15) * s),
                (bow, 0),
            ],
            if s < 0 { ALLOY } else { STEEL },
        );
        c.panel(
            &[
                (-16, (span - 5) * s),
                (10, (span - 5) * s),
                (bow - 8, (span - 15) * s),
                (bow - 16, (span - 23) * s),
                (-12, (span - 17) * s),
            ],
            PAINT,
        );
        c.mark(bow - 3, (span - 17) * s, 2, 3, LAMP);
        track_guard(c, slug, y, s);
    }
    c.slab(-length + 13, 0, 13, 14, 4, STEEL);
    c.vent(-length + 11, 0, 8, 10);
    c.bearing(-3, 0, 17, IRON);
    if matches!(slug, "artillery" | "heavy_artillery" | "aa_missile_tank") {
        c.cockpit(bow - 10, 0, 10, 15);
    } else {
        c.wire((bow - 10, -9), (bow - 10, 9), 4, BLACK);
        c.mark(bow - 10, 0, 1, 6, LAMP);
    }
}

fn shoulder(c: &mut TileCanvas, slug: &str, y: i16, s: i16) {
    match slug {
        "mech_engineer" | "robot_crab" => {
            claw(c, 5, s, y.abs());
            if slug == "robot_crab" {
                for x in [-29, 0, 29] {
                    c.slab(x, s * 30, 9, 9, 4, STEEL);
                    c.bearing(x, s * 30, 7, LAMP);
                }
            } else {
                c.engine(-30, y, 16, 11);
            }
        }
        "anti_air_mech" => {
            c.panel(
                &[(-40, s * 10), (16, s * 26), (-12, s * 43), (-37, s * 41)],
                PAINT,
            );
            c.rack(-18, y, 2, 2);
            c.wire((-25, y), (-50, y + 13 * s), 4, EDGE);
        }
        "heavy_anti_air_mech" => {
            c.slab(-9, y, 37, 18, 7, PAINT);
            c.rack(-18, y, 4, 3);
            c.vent(14, y, 8, 11);
            c.slab(32, y, 8, 15, 5, ALLOY);
            c.mark(33, y, 3, 9, LAMP);
        }
        "flame_mech" => {
            c.slab(-19, y, 20, 10, 7, PAINT);
            c.mark(-20, y, 12, 4, LAMP);
            c.mark(-20, y, 2, 8, BLACK);
        }
        "flying_mech" => {
            c.panel(
                &[(-5, s * 10), (19, s * 16), (-21, s * 54), (-39, s * 47)],
                PAINT,
            );
            c.engine(-14, y, 25, 9);
        }
        "tesla_mech" => {
            c.bearing(-14, y, 18, LAMP);
            for d in SIDES {
                c.wire((0, y), (36, y + d * 14), 9, STEEL);
                c.wire((0, y), (36, y + d * 14), 3, LAMP);
                c.bearing(36, y + d * 14, 8, STRIPE);
            }
        }
        "plasma_mech" => {
            c.slab(-22, y, 25, 17, 11, PAINT);
            c.slab(-21, y, 18, 12, 6, GLASS);
            for x in [-30, -20, -10] {
                c.mark(x, y, 3, 9, LAMP);
            }
            c.bearing(18, y, 13, STRIPE);
        }
        "mobile_turret" => {
            for x in [-1, 1] {
                c.wire((x * 15, y - 10 * s), (x * 39, y), 10, STEEL);
                c.slab(x * 39, y, 9, 12, 5, PAINT);
            }
        }
        "artillery_mech" => {
            c.panel(
                &[
                    (-56, s * 23),
                    (-8, s * 22),
                    (21, s * 39),
                    (-41, s * 54),
                    (-56, s * 47),
                ],
                STEEL,
            );
            c.slab(-29, y, 21, 11, 6, PAINT);
            c.slashes(-29, y, 5, BLACK);
            c.bearing(11, y, 10, LAMP);
        }
        "minigun_mech" => {
            c.bearing(-22, y, 19, PAINT);
            c.vent(-22, y, 10, 8);
            c.wire((-3, y), (29, y + 9 * s), 10, IRON);
            for x in [3, 11, 19, 27] {
                c.mark(x, y + (x / 3) * s, 2, 5, STRIPE);
            }
        }
        _ => c.slab(-8, y, 18, 10, 4, PAINT),
    }
}

fn walker(c: &mut TileCanvas, slug: &str) {
    let span = match slug {
        "basic_mech" => 25,
        "anti_air_mech" => 27,
        "mech_engineer" => 32,
        "minigun_mech" | "plasma_mech" => 29,
        "artillery_mech" => 38,
        "tesla_mech" => 36,
        "flame_mech" => 24,
        "robot_crab" => 28,
        "heavy_anti_air_mech" | "mobile_turret" => 39,
        _ => 34,
    };
    for s in SIDES {
        let y = s * span;
        c.slab(-8, y, 25, 12, 7, RUBBER);
        c.slab(12, y, 21, 10, 5, ALLOY);
        c.mark(25, y, 3, 6, PAINT);
        c.wire((-8, y), (3, 0), 17, IRON);
        c.bearing(-8, y, 10, PAINT);
        shoulder(c, slug, y, s);
    }
    c.slab(-7, 0, 28, span - 4, 11, STEEL);
    c.vent(-25, 0, 7, span - 12);
    c.slab(8, 0, 19, span - 7, 10, PAINT);
    c.cockpit(18, 0, 12, 14);
    if slug == "flame_mech" {
        // The paired gauntlets rotate separately around this shared reactor.
        c.bearing(-4, 0, 12, GLASS);
        c.disc(-4, 0, 4, LAMP);
    } else if slug == "mech_engineer" {
        c.mark(-5, 0, 9, 3, EDGE);
        c.mark(-5, 0, 3, 9, EDGE);
    }
}

fn hover(c: &mut TileCanvas, slug: &str) {
    let (span, nose) = match slug {
        "scout" => (24, 58),
        "hovertank" => (30, 50),
        "heavy_hovertank" => (36, 46),
        "landing_craft" => (40, 53),
        "combat_engineer" => (33, 39),
        "support_hovertank" => (40, 42),
        _ => (39, 54),
    };
    for s in SIDES {
        let y = s * span;
        c.panel(
            &[(-42, 0), (-44, y), (4, y + 7 * s), (nose, 9 * s), (nose, 0)],
            STEEL,
        );
        c.panel(
            &[
                (-34, y - 5 * s),
                (-19, y + 9 * s),
                (24, y),
                (nose, 4 * s),
                (10, y - 12 * s),
            ],
            PAINT,
        );
        c.engine(-20, y, 23, 10);
        match slug {
            "scout" => c.wire((-40, 36 * s), (1, y), 5, STRIPE),
            "landing_craft" => c.engine(23, y, 23, 11),
            "combat_engineer" => claw(c, 7, s, 23),
            "shielded_hovertank" => {
                c.panel(
                    &[
                        (-38, y),
                        (30, y - 18 * s),
                        (52, y - 3 * s),
                        (12, y + 15 * s),
                        (-32, y + 17 * s),
                    ],
                    STEEL,
                );
                c.wire((-29, y + 12 * s), (15, y + 10 * s), 4, LAMP);
                for x in [-24, 18] {
                    c.bearing(x, y, 15, LAMP);
                }
            }
            "support_hovertank" => {
                c.slab(-4, y, 45, 14, 7, ALLOY);
                c.slab(8, y, 22, 17, 7, PAINT);
                c.mark(8, y, 12, 4, EDGE);
                c.mark(8, y, 4, 12, EDGE);
                c.vent(-30, y, 10, 8);
                c.mark(36, y, 2, 8, LAMP);
            }
            "heavy_hovertank" => c.bearing(24, y, 12, STRIPE),
            _ => c.mark(17, y, 7, 2, LAMP),
        }
    }
    if slug == "landing_craft" {
        c.slab(4, 0, 51, 27, 5, IRON);
        c.vent(12, 0, 36, 23);
        c.slab(-33, 0, 13, 25, 5, PAINT);
        c.cockpit(-30, 0, 7, 15);
    } else {
        c.panel(
            &[
                (-36, -15),
                (nose - 14, -15),
                (nose, 0),
                (nose - 14, 15),
                (-36, 15),
            ],
            ALLOY,
        );
        c.vent(-23, 0, 9, 11);
        c.cockpit(nose - 19, 0, 12, 11);
    }
}
