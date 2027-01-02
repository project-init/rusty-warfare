//! Industrial districts. Upgrades add machinery inside a fixed, grid-aligned apron.
use crate::{
    unit_art::{ALLOY, BLACK, EDGE, GLASS, IRON, LAMP, PAINT, RUBBER, SIDES, STEEL, STRIPE},
    unit_atlas::TileCanvas,
};

pub(crate) fn paint_building_chassis(c: &mut TileCanvas, slug: &str) -> bool {
    let level = if slug.ends_with("_t3") {
        3
    } else if slug.ends_with("_t2") {
        2
    } else {
        1
    };
    foundation(c, slug);
    match slug {
        "command_center" => {
            c.slab(0, 0, 54, 52, 21, IRON);
            for s in SIDES {
                c.slab(0, s * 42, 30, 13, 7, PAINT);
                c.vent(0, s * 43, 15, 7);
                for x in [-1, 1] {
                    c.slab(39 * x, 32 * s, 16, 18, 7, STEEL);
                    c.slab(41 * x, 34 * s, 10, 13, 5, PAINT);
                    c.mark(41 * x, 43 * s, 6, 2, LAMP);
                }
                c.slashes(45 * s, 0, 3, EDGE);
            }
            c.slab(0, 0, 37, 32, 13, ALLOY);
            c.slab(0, 0, 31, 27, 11, IRON);
            c.bearing(0, 0, 23, STRIPE);
            c.cockpit(26, 0, 8, 14);
        }
        "extractor_t1"
        | "extractor_t2"
        | "extractor_t3"
        | "extractor_reinforced"
        | "extractor_overclocked" => extractor(c, slug, level),
        "fabricator_t1" | "fabricator_t2" | "fabricator_t3" => fabricator(c, level),
        "supply_depot" | "supply_depot_t2" => {
            c.slab(0, 0, 51, 47, 8, IRON);
            if level == 1 {
                for s in SIDES {
                    c.vent(0, s * 36, 33, 6);
                }
            }
            for i in 0..=level {
                let y = 26 * i - 13 * level;
                c.slab(0, y, 44, 13, 4, if i % 2 == 0 { PAINT } else { ALLOY });
                c.vent(-14, y, 19, 8);
                c.mark(13, y, 3, 10, BLACK);
                c.slashes(27, y, 3, BLACK);
            }
            for s in SIDES {
                c.mark(s * 47, 0, 2, 10, LAMP);
            }
        }
        "land_factory_t1"
        | "land_factory_t2"
        | "air_factory_t1"
        | "air_factory_t2"
        | "sea_factory_t1"
        | "sea_factory_t2"
        | "mech_factory_t1"
        | "mech_factory_t2"
        | "experimental_factory" => factory(c, slug, level),
        "turret_t1"
        | "turret_t2"
        | "turret_t3"
        | "aa_turret_t1"
        | "aa_turret_t2"
        | "aa_turret_t3"
        | "artillery_turret_t1"
        | "artillery_turret_t2"
        | "flak_turret"
        | "flame_turret"
        | "lightning_turret_t1"
        | "lightning_turret_t2" => bunker(c, slug, level),
        "watch_tower_t1" | "watch_tower_t2" | "laser_defense_t1" | "laser_defense_t2" => {
            emitter(c, slug, level);
        }
        "repair_bay" | "wall_v" | "nuke_launcher" | "anti_nuke_defense" | "laboratory" => {
            support(c, slug);
        }
        _ => return false,
    }
    true
}

fn foundation(c: &mut TileCanvas, slug: &str) {
    // Leave the center of the dock and the ground between extractor feet open.
    if matches!(
        slug,
        "supply_depot"
            | "supply_depot_t2"
            | "fabricator_t1"
            | "fabricator_t2"
            | "fabricator_t3"
            | "mech_factory_t1"
            | "mech_factory_t2"
            | "experimental_factory"
            | "laboratory"
            | "nuke_launcher"
            | "anti_nuke_defense"
    ) {
        c.slab(0, 0, 60, 60, 9, RUBBER);
        c.slab(0, 0, 57, 57, 10, IRON);
        for s in SIDES {
            c.mark(0, s * 54, 28, 2, BLACK);
            for d in SIDES {
                c.slab(s * 48, d * 48, 8, 8, 4, STEEL);
                c.mark(s * 48, d * 48, 3, 2, LAMP);
            }
        }
    }
}

fn extractor(c: &mut TileCanvas, slug: &str, level: i16) {
    let armored = slug == "extractor_reinforced";
    let hot = slug == "extractor_overclocked";
    let r = if armored || hot { 44 } else { 35 + 3 * level };
    c.slab(0, 0, r, r, r / 2, IRON);
    for s in SIDES {
        for d in SIDES {
            c.wire((s * 12, d * 12), (s * r, d * r), 15, BLACK);
            c.slab(r * s, r * d, if armored { 14 } else { 11 }, 12, 6, PAINT);
            c.mark(r * s, r * d, 5, 2, BLACK);
        }
        if level >= 2 || hot {
            c.slab(0, r * s, 19, 10, 4, STEEL);
            c.vent(0, r * s, 12, 6);
        }
        if level >= 3 || hot || armored {
            c.slab(r * s, 0, 11, 24, 6, if armored { ALLOY } else { PAINT });
            if hot {
                for y in [-14, 0, 14] {
                    c.mark(r * s, y, 7, 4, LAMP);
                }
            } else {
                c.slashes(r * s, 0, 3, BLACK);
            }
        }
    }
    c.bearing(0, 0, r - 3, PAINT);
    c.bearing(0, 0, 15 + level, LAMP);
    for s in SIDES {
        c.mark(s * (r - 8), 0, 4, 2, LAMP);
    }
}

fn fabricator(c: &mut TileCanvas, level: i16) {
    c.slab(0, 0, 46, 30 + level * 7, 10, IRON);
    for s in SIDES {
        c.slab(s * 36, 0, 15, 25 + level * 8, 6, PAINT);
        c.vent(s * 36, 0, 8, 8 + level * 6);
        c.mark(s * 36, s * (19 + level * 8), 8, 2, LAMP);
    }
    for i in 0..level {
        let y = 30 * i - 15 * (level - 1);
        c.slab(0, y, 26, 15, 5, ALLOY);
        c.slab(0, y, 21, 11, 4, RUBBER);
        c.mark(0, y, 17, 5, GLASS);
        c.mark(0, y - 2, 16, 2, LAMP);
        for s in SIDES {
            c.mark(s * 11, y, 2, 9, IRON);
        }
    }
}

fn factory(c: &mut TileCanvas, slug: &str, level: i16) {
    let advanced = level == 2 || slug == "experimental_factory";
    if slug.starts_with("sea") {
        drydock(c, advanced);
        return;
    }
    c.slab(0, 0, 52, 49, 8, IRON);
    c.slab(-36, 0, 17, 50, 8, STEEL);
    c.slab(-34, 0, 11, 28, 5, PAINT);
    c.vent(-34, 0, 7, 20);
    for s in SIDES {
        let y = s * 39;
        c.slab(0, y, 56, 14, 6, if advanced { ALLOY } else { STEEL });
        c.slab(-23, y, 28, 11, 5, PAINT);
        c.slashes(-25, y, 4, BLACK);
        c.mark(25, y, 16, 3, RUBBER);
        c.mark(25, y, 13, 1, LAMP);
        if advanced {
            for x in [-39, 32] {
                c.slab(x, y, 15, 17, 5, PAINT);
                c.vent(x, y, 10, 8);
                c.mark(x, y + 12 * s, 7, 2, EDGE);
            }
        }
    }
    if slug.starts_with("land") {
        c.vent(17, 0, 36, 21);
        for s in SIDES {
            c.mark(16, 14 * s, 34, 4, STEEL);
            c.mark(17, 14 * s, 29, 1, BLACK);
        }
        c.slab(-13, 0, 12, 26, 5, PAINT);
        c.cockpit(-8, 0, 7, 18);
    } else if slug.starts_with("air") {
        c.slab(11, 0, 33, 29, 8, RUBBER);
        c.disc(11, 0, 24, ALLOY);
        c.disc(11, 0, 21, IRON);
        for s in SIDES {
            c.mark(11 + s * 9, 0, 3, 13, EDGE);
        }
        c.mark(11, 0, 8, 3, EDGE);
        for y in [-16, 0, 16] {
            c.mark(46, y, 2, 4, LAMP);
        }
    } else if slug.starts_with("mech") {
        c.slab(11, 0, 31, 27, 8, BLACK);
        for s in SIDES {
            c.slab(11, s * 12, 16, 9, 5, STEEL);
            c.wire((-21, s * 20), (3, s * 9), 7, PAINT);
            c.bearing(4, s * 10, 7, LAMP);
            c.mark(43, s * 14, 3, 8, STRIPE);
        }
    } else {
        c.slab(-3, 0, 36, 33, 13, RUBBER);
        c.bearing(-3, 0, 31, PAINT);
        c.bearing(-3, 0, 18, LAMP);
        for s in SIDES {
            c.rack(s * 42, 0, 2, 3);
        }
    }
}

// A deep, open slipway between long breakwaters. Only the crane arms
// overhang the water. The headhouse spans the full width of the north end.
fn drydock(c: &mut TileCanvas, advanced: bool) {
    c.slab(0, -42, 59, 18, 5, STEEL);
    c.slab(0, -44, 31, 14, 5, PAINT);
    c.cockpit(0, -42, 21, 9);
    for s in SIDES {
        let x = s * 43;
        c.slab(x, 3, 17, 57, 6, IRON);
        c.mark(x - s * 13, 9, 2, 40, BLACK);
        for y in [-17, 9, 35] {
            c.slab(x, y, 11, 12, 4, if advanced { ALLOY } else { STEEL });
            c.vent(x, y, 7, 7);
            c.mark(x - s * 13, y, 2, 5, LAMP);
        }
        c.slab(x, 51, 13, 7, 3, PAINT);
        c.slashes(x, 51, 3, BLACK);
        for y in if advanced { &[-22, 15][..] } else { &[-22][..] } {
            c.wire((x, *y), (s * 14, *y + 11), 12, BLACK);
            c.wire((x, *y), (s * 14, *y + 11), 7, STRIPE);
            c.bearing(x, *y, 12, PAINT);
            c.disc(s * 14, *y + 11, 4, LAMP);
        }
    }
}

fn bunker(c: &mut TileCanvas, slug: &str, tier: i16) {
    let r = 28 + 5 * tier;
    c.slab(
        0,
        0,
        r,
        r,
        if slug.starts_with("aa") { 7 } else { r / 2 },
        IRON,
    );
    for s in SIDES {
        let y = r * s;
        c.slab(0, y, 12 + 5 * tier, 10, 5, PAINT);
        c.mark(0, y, 6 + 3 * tier, 2, BLACK);
        c.mark(0, y, 3 * tier, 1, LAMP);
        if slug.starts_with("artillery") {
            for d in SIDES {
                c.wire((10 * d, s * 14), (d * 42, s * 42), 12, STEEL);
                c.slab(42 * d, 42 * s, 10, 14, 5, PAINT);
                c.slashes(42 * d, 42 * s, 2, BLACK);
            }
        } else if slug.starts_with("aa") {
            for d in SIDES {
                c.rack(s * (r - 4), d * (r - 7), 2, tier);
            }
        } else if slug.starts_with("lightning") {
            c.bearing(s * r, 0, 14, LAMP);
            if tier == 2 {
                for d in SIDES {
                    c.bearing(s * 26, d * 25, 10, STRIPE);
                }
            }
        } else if slug == "flame_turret" {
            c.slab(y, 0, 12, 25, 9, PAINT);
            c.mark(y, 0, 6, 16, GLASS);
            c.mark(y, 0, 8, 3, BLACK);
        } else if slug == "flak_turret" {
            c.slab(s * r, 0, 10, 30, 5, ALLOY);
            for d in SIDES {
                c.bearing(s * r, d * 18, 10, PAINT);
            }
        } else {
            c.slab(s * r, 0, 8, 12 + 4 * tier, 5, STEEL);
            if tier > 1 {
                for d in SIDES {
                    c.slab(s * (r - 9), d * (r - 9), 10, 11, 4, PAINT);
                    c.mark(s * (r - 9), d * (r - 9), 4, 2, BLACK);
                }
            }
        }
    }
    c.bearing(0, 0, r - 3, IRON);
    for s in SIDES {
        c.mark(0, s * (r - 9), 8, 2, STRIPE);
    }
}

// These structures can have no weapon mount in a live snapshot. The emitter belongs to the hull.
fn emitter(c: &mut TileCanvas, slug: &str, tier: i16) {
    let radar = slug.starts_with("watch");
    let r = 22 + 5 * tier;
    for s in SIDES {
        for d in SIDES {
            let (x, y) = if radar { (49, 49) } else { (28, 33) };
            c.wire((0, 0), (x * d, y * s), 12, IRON);
            c.slab(x * d, y * s, 10, 10, 4, PAINT);
            c.mark(x * d, y * s, 3, 2, LAMP);
        }
        if tier > 1 {
            c.engine(0, s * 43, 18, 9);
        }
    }
    c.slab(0, 0, r, r, r / 2, STEEL);
    c.bearing(0, 0, r - 4, PAINT);
    if radar {
        c.slab(0, 0, 9, 28, 5, ALLOY);
        c.mark(0, 0, 3, 22, BLACK);
        c.mark(0, 0, 1, 17, LAMP);
    } else {
        c.bearing(0, 0, 16, LAMP);
        for s in SIDES {
            c.slab(s * 28, 0, 9, 15, 6, PAINT);
            c.mark(s * 28, 0, 2, 9, LAMP);
        }
    }
}

fn support(c: &mut TileCanvas, slug: &str) {
    if slug == "wall_v" {
        c.slab(0, 0, 60, 55, 9, RUBBER);
        for s in SIDES {
            c.slab(0, 34 * s, 60, 22, 7, STEEL);
            c.mark(0, 34 * s, 45, 5, PAINT);
            c.slab(48 * s, 0, 12, 59, 6, IRON);
            c.mark(48 * s, 0, 3, 37, STRIPE);
            c.mark(48 * s, 0, 3, 10, LAMP);
        }
        c.slab(0, 0, 31, 24, 8, ALLOY);
        c.slashes(0, 0, 7, BLACK);
        return;
    }
    c.slab(0, 0, 49, 47, 15, IRON);
    for s in SIDES {
        c.slab(0, 43 * s, 28, 10, 3, PAINT);
        c.slashes(0, s * 43, 5, BLACK);
        c.slab(s * 42, 0, 11, 31, 7, ALLOY);
        c.vent(s * 42, 0, 6, 19);
    }
    match slug {
        "repair_bay" => {
            c.slab(0, 0, 32, 34, 7, STEEL);
            c.slab(0, 0, 26, 26, 9, BLACK);
            c.mark(0, 0, 17, 6, LAMP);
            c.mark(0, 0, 6, 17, LAMP);
            for s in SIDES {
                c.wire((-30, s * 28), (-17, s * 18), 6, STRIPE);
                c.bearing(-26, s * 24, 6, EDGE);
            }
        }
        "nuke_launcher" => {
            c.bearing(0, 0, 35, IRON);
            for s in SIDES {
                c.slab(15 * s, 0, 14, 24, 6, PAINT);
                c.mark(6 * s, 0, 2, 15, LAMP);
                c.slashes(15 * s, 0, 2, BLACK);
            }
        }
        "anti_nuke_defense" => {
            for x in SIDES {
                for y in SIDES {
                    c.bearing(16 * x, 16 * y, 16, LAMP);
                }
            }
        }
        _ => {
            c.bearing(0, 0, 28, LAMP);
            for s in SIDES {
                c.bearing(-24, s * 23, 12, STRIPE);
                c.bearing(24, s * 23, 12, STRIPE);
            }
        }
    }
}
