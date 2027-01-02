//! Rotating weapon assemblies. All pivot at the bearing and point along +X.
//! The muzzle coordinate is shared with the flash and recoil renderer.
use crate::{
    unit_art::{ALLOY, BLACK, EDGE, GLASS, IRON, LAMP, PAINT, RUBBER, SIDES, STEEL, STRIPE},
    unit_atlas::{TileCanvas, TurretArchetype},
};

#[derive(Copy, Clone)]
enum Weapon {
    Cannon,
    Howitzer,
    Rotary,
    Coil,
    Arc,
    Flame,
    Prism,
    Rockets,
    Dish,
    Tool,
    Torpedo,
}

fn profile(arch: TurretArchetype) -> (Weapon, i16, i16, i16, i16) {
    use TurretArchetype as T;
    use Weapon::{Arc, Cannon, Coil, Dish, Flame, Howitzer, Prism, Rockets, Rotary, Tool, Torpedo};
    // Role, barrel count / rack rows, width of breech, muzzle distance, shroud length.
    match arch {
        T::CommandPod => (Coil, 2, 19, 46, 16),
        T::SentryT1 => (Cannon, 1, 18, 50, 17),
        T::SentryT2 => (Cannon, 2, 22, 51, 19),
        T::SentryT3 => (Rotary, 4, 26, 54, 23),
        T::FlameBunker => (Flame, 2, 24, 45, 23),
        T::ArtyTurretT1 => (Howitzer, 1, 20, 56, 24),
        T::ArtyTurretT2 => (Howitzer, 2, 25, 58, 27),
        T::LightningT1 => (Arc, 1, 19, 41, 19),
        T::LightningT2 => (Arc, 2, 25, 45, 23),
        T::AaSamT1 => (Rockets, 2, 19, 46, 15),
        T::AaSamT2 => (Rockets, 3, 23, 47, 18),
        T::AaSamT3 => (Rockets, 4, 28, 50, 21),
        T::FlakDome => (Rotary, 2, 26, 50, 18),
        T::LaserPdT1 => (Prism, 1, 19, 42, 15),
        T::LaserPdT2 => (Prism, 2, 24, 45, 17),
        T::RadarDishT1 => (Dish, 1, 25, 40, 13),
        T::RadarDishT2 => (Dish, 2, 33, 44, 16),
        T::LightTank => (Cannon, 1, 15, 51, 16),
        T::HeavyTank => (Cannon, 2, 21, 54, 22),
        T::PlasmaTank => (Coil, 1, 21, 50, 19),
        T::LaserTank => (Prism, 1, 17, 56, 23),
        T::AaMissileTank => (Rockets, 3, 21, 47, 15),
        T::MobileArty => (Howitzer, 1, 17, 56, 17),
        T::HeavyArty => (Howitzer, 1, 24, 58, 26),
        T::MammothTank => (Arc, 2, 24, 55, 26),
        T::HoverLight => (Coil, 1, 17, 51, 14),
        T::HoverHeavy => (Coil, 2, 20, 52, 18),
        T::HoverShielded => (Prism, 2, 22, 54, 22),
        T::HoverSupport => (Tool, 2, 20, 50, 20),
        T::CombatEngineer => (Tool, 1, 16, 46, 17),
        T::MechBasic => (Cannon, 1, 14, 46, 13),
        T::MechAntiAir => (Rockets, 2, 16, 47, 13),
        T::MechArtillery => (Howitzer, 1, 18, 51, 21),
        T::MechMobileTurret => (Cannon, 2, 23, 52, 20),
        T::MechMinigun => (Rotary, 3, 20, 50, 17),
        T::MechTesla => (Arc, 1, 20, 46, 20),
        T::MechPlasma => (Coil, 2, 18, 50, 17),
        T::MechHeavyAa => (Rockets, 4, 25, 50, 18),
        T::MechFlame | T::MechFlameRight => (Flame, 1, 15, 52, 20),
        T::MechHeavy => (Rotary, 4, 21, 50, 22),
        T::NavalGunboat => (Cannon, 1, 16, 46, 18),
        T::NavalMissile => (Rockets, 2, 18, 47, 21),
        T::NavalBattleship => (Cannon, 2, 18, 52, 17),
        T::NavalHeavyAa => (Rotary, 4, 24, 49, 17),
        T::NavalHeavyBattleship => (Cannon, 3, 22, 55, 19),
        T::NavalHeavyMissile => (Rockets, 4, 26, 50, 22),
        T::ExpTankQuad => (Cannon, 4, 27, 58, 23),
        T::ExpSpiderPlasma => (Coil, 2, 21, 54, 24),
        T::ExpSpiderMortar => (Howitzer, 1, 19, 54, 17),
        T::ModularSpiderCore => (Coil, 1, 26, 52, 25),
        T::FlyingFortressGun => (Cannon, 2, 16, 52, 15),
        T::CarrierDefense => (Prism, 1, 19, 49, 18),
        T::NautilusPod => (Rockets, 2, 22, 46, 20),
        T::GunshipNose => (Rotary, 2, 14, 43, 12),
        T::BeamGunshipPrism => (Prism, 1, 23, 47, 23),
        T::SubDefenseLauncher => (Torpedo, 2, 22, 48, 22),
        T::EngineerTube => (Torpedo, 1, 18, 46, 16),
        T::NautilusTube => (Torpedo, 3, 29, 51, 25),
        T::SupportProjector => (Arc, 2, 25, 50, 14),
        T::LightGunship => (Cannon, 1, 13, 42, 13),
        T::NavalCasemate => (Cannon, 2, 24, 55, 26),
        T::CarrierAa => (Rockets, 4, 31, 49, 15),
        T::SpiderSlot => (Coil, 2, 19, 52, 13),
        T::RobotCrab => (Tool, 2, 16, 46, 14),
        T::FlyingMech => (Coil, 1, 18, 54, 14),
        T::MegaTank => (Cannon, 3, 25, 55, 23),
        T::MegaTankAaPod => (Rockets, 2, 20, 38, 12),
        T::TankDestroyer => (Howitzer, 1, 16, 58, 22),
    }
}
pub(crate) fn paint_turret_sprite(c: &mut TileCanvas, arch: TurretArchetype) {
    use Weapon::{Arc, Dish, Prism, Rockets, Tool};
    let (role, count, half_width, tip, length) = profile(arch);
    c.bearing(0, 0, half_width + 3, IRON);

    c.panel(
        &[
            (-length - 10, 8 - half_width),
            (-length, -half_width),
            (8, -half_width),
            (length, -half_width / 2),
            (length, half_width / 2),
            (8, half_width),
            (-length, half_width),
            (-length - 10, half_width - 8),
        ],
        ALLOY,
    );
    for sign in SIDES {
        let y = sign * (half_width - 4);
        c.slab(-6, y, length - 3, 6, 3, PAINT);
        c.mark(-length + 4, y, 3, 2, EDGE);
    }
    match role {
        Weapon::Torpedo => tubes(c, count, tip, length),
        Rockets => {
            let gap = if count == 1 {
                0
            } else {
                (2 * half_width - 8) / (count - 1)
            };
            for i in 0..count {
                let y = (2 * i - count + 1) * gap / 2;
                c.slab(
                    length,
                    y,
                    tip - length - 4,
                    6,
                    3,
                    if i % 2 == 0 { STEEL } else { IRON },
                );
                c.mark(tip - 12, y, 4, 3, BLACK);
                c.decal(&[(tip - 6, y - 4), (tip, y), (tip - 6, y + 4)], LAMP);
                c.mark(length - 1, y, 2, 4, PAINT);
            }
            c.rack(-length / 2, 0, 2, count);
        }
        Dish => {
            c.wire((-7, 0), (tip, 0), 6, ALLOY);
            for s in SIDES {
                c.panel(
                    &[(-18, 0), (0, half_width * s), (14, half_width * s), (-5, 0)],
                    PAINT,
                );
                c.wire((3, 0), (18, s * half_width), 3, LAMP);
            }
            c.bearing(tip - 6, 0, 8, LAMP);
        }
        Arc | Prism | Tool => {
            let spread = if count == 1 { 10 } else { 16 };
            for s in SIDES {
                let y = s * spread;
                c.panel(
                    &[
                        (2, 0),
                        (8, s * half_width),
                        (tip - 8, y + 4 * s),
                        (tip, y),
                        (tip - 11, y - 5 * s),
                    ],
                    STEEL,
                );
                c.wire((11, y), (tip - 7, y), 4, PAINT);
                if matches!(role, Arc) {
                    c.bearing(tip - 7, y, 8, LAMP);
                } else {
                    c.mark(tip - 8, y, 4, 2, LAMP);
                }
            }
            if matches!(role, Prism) {
                c.slab(tip / 2, 0, tip / 2, 6, 4, GLASS);
                c.mark(tip - 7, 0, 6, 3, LAMP);
            }
            c.bearing(-2, 0, half_width - 5, LAMP);
            if matches!(role, Tool) {
                c.mark(-3, 0, 7, 2, EDGE);
                c.mark(-3, 0, 2, 7, EDGE);
            }
        }
        _ => barrels(c, arch, role, count, half_width, tip, length),
    }

    side_armor(c, arch);
}

fn tubes(c: &mut TileCanvas, count: i16, tip: i16, length: i16) {
    // Flood doors with dark bores, pressure bands and an illuminated arming rail.
    for i in 0..count {
        let y = (2 * i + 1 - count) * 9;
        c.slab(10, y, tip - 10, 9, 5, STEEL);
        c.mark(11, y - 3, 23, 2, EDGE);
        for x in [-9, 22] {
            c.mark(x, y, 3, 8, PAINT);
        }
        c.slab(tip - 6, y, 6, 8, 3, ALLOY);
        c.mark(tip - 4, y, 3, 5, BLACK);
        c.mark(tip - 6, y, 1, 4, LAMP);
    }
    c.bearing(-length, 0, 12, STRIPE);
}

fn side_armor(c: &mut TileCanvas, arch: TurretArchetype) {
    use TurretArchetype as T;
    match arch {
        T::CarrierAa => {
            for side in SIDES {
                c.panel(
                    &[
                        (-34, side * 13),
                        (-16, side * 18),
                        (8, side * 29),
                        (-13, side * 40),
                        (-34, side * 33),
                    ],
                    PAINT,
                );
                c.rack(-18, side * 26, 2, 2);
            }
            c.bearing(-16, 0, 10, LAMP);
        }
        T::NavalCasemate => {
            for s in SIDES {
                c.slab(-7, 24 * s, 25, 7, 5, PAINT);
                c.slashes(-6, 24 * s, 4, EDGE);
            }
            c.vent(-18, 0, 10, 12);
        }
        T::SpiderSlot => {
            for s in SIDES {
                c.wire((-18, 0), (-30, s * 22), 8, STEEL);
                c.bearing(-28, s * 19, 8, STRIPE);
            }
        }
        T::MechHeavy => {
            for s in SIDES {
                c.bearing(-12, s * 22, 12, PAINT);
                c.slashes(10, s * 20, 2, LAMP);
            }
        }
        T::SupportProjector => {
            c.bearing(-12, 0, 20, GLASS);
            c.mark(-12, 0, 11, 3, EDGE);
            c.mark(-12, 0, 3, 11, EDGE);
        }
        _ => {}
    }
}
fn barrels(
    c: &mut TileCanvas,
    arch: TurretArchetype,
    role: Weapon,
    count: i16,
    half_width: i16,
    tip: i16,
    length: i16,
) {
    use Weapon::{Coil, Flame, Howitzer, Rotary};
    let gauge = match role {
        Howitzer => 8,
        Coil | Flame => 6,
        Rotary => 3,
        _ => {
            if count == 1 {
                5
            } else {
                4
            }
        }
    };
    for i in 0..count {
        let y = (2 * i - count + 1) * (half_width - 5) / count;
        c.slab(tip / 2, y, tip / 2, gauge, 2, IRON);
        c.mark(tip / 2, y - 1, tip / 2 - 2, 1, EDGE);
        c.slab(length, y, length / 2 + 3, gauge + 2, 3, STEEL);
        c.mark(
            length,
            y,
            length / 2 - 1,
            2,
            if matches!(role, Coil | Flame) {
                LAMP
            } else {
                BLACK
            },
        );
        c.slab(tip - 5, y, 6, gauge + 1, 2, RUBBER);
        c.mark(tip - 2, y, 1, gauge - 1, LAMP);
        if matches!(role, Flame) {
            c.mark(tip - 5, y, 4, 3, LAMP);
        }
        if matches!(role, Coil | Howitzer) {
            for j in 0..3 {
                c.mark(
                    tip - 13 - j * 5,
                    y,
                    1,
                    gauge + 1,
                    if matches!(role, Coil) { LAMP } else { BLACK },
                );
            }
        }
    }
    if matches!(role, Flame) {
        // Narrow outboard heat shield and fuel feed leave room for the torso.
        let side = if arch == TurretArchetype::MechFlameRight {
            -1
        } else {
            1
        };
        let y = half_width * side;
        c.slab(1, y, length, 5, 3, PAINT);
        c.mark(-7, y, 7, 2, LAMP);
        c.mark(3, y, 2, 4, BLACK);
        c.mark(11, y, 5, 3, STRIPE);
    }
    c.slab(-7, 0, length - 4, half_width - 5, 5, STEEL);
    if matches!(role, Coil) {
        c.bearing(-6, 0, half_width - 6, LAMP);
    } else {
        c.vent(-length + 3, 0, 6, half_width - 9);
        c.mark(-1, 0, 5, half_width - 8, PAINT);
        c.mark(3, 0, 2, half_width - 10, BLACK);
        c.mark(3, -2, 1, 3, LAMP);
    }
}
