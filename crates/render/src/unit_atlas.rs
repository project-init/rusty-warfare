//! Procedural bespoke cyberpunk unit & turret sprite atlas (`2048×2048` RGBA8 with five mip levels).
//!
//! Generates a unique, unmistakable cyberpunk dystopian hull sprite and bespoke rotating
//! turret sprite for EVERY individual unit and building in Rusty Warfare's core roster
//! roster (all 121 `mods/core` entities plus classic aliases/extras) as well as clean
//! deterministic procedural cyberpunk sprites for any custom community-modded unit.
//!
//! ## Channel-Packed Cyberpunk Surface Format (`RGBA8`)
//! Every `128×128` tile in the `16×16` atlas encodes four anti-aliased material channels:
//! - `R`: Metallic armor luminance (`0` = deep panel recess/outline, `0.35` = dark gunmetal,
//!   `0.65` = raised titanium plate, `0.95` = specular bevel highlight).
//! - `G`: Per-instance team neon trim mask (tinted dynamically by the owning team's neon
//!   palette so all 10 teams share one GPU texture atlas!).
//! - `B`: Unit-signature emissive mask (tinted by each unit's signature role glow such as
//!   thermite orange, arc-tesla blue, plasma violet, nano-emerald, or nuclear crimson).
//! - `A`: Smooth anti-aliased silhouette coverage (`2 px` transparent guard border per tile
//!   eliminates bilinear filtering bleed at arbitrary zoom and rotation).

mod portrait;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use rw_types::{
    ChassisSilhouette, MoveDomain, Rgba8, StrategicIcon, UnitProto, UnitTypeId, UnitVisualProto,
};
use tracing::warn;

use crate::atlas::Atlas;
use crate::snapshot::{ChassisShape, RenderUnit};
use crate::unit_sprites_air_sea::paint_air_sea_exp_chassis;
use crate::unit_sprites_buildings::paint_building_chassis;
use crate::unit_sprites_land::paint_land_hover_chassis;
use crate::unit_sprites_turrets::paint_turret_sprite;

/// Side length of the square GPU unit atlas texture in pixels (`2048×2048`).
pub const ATLAS_DIM: u32 = 2_048;
/// Side length of each individual unit/turret tile in pixels (`128×128`).
pub const TILE_SIZE: u32 = crate::atlas::TILE_SIZE;
/// Number of tiles per row and per column (`2048 / 128 = 16`).
pub const TILES_PER_ROW: u32 = ATLAS_DIM / TILE_SIZE;
/// Total number of `128×128` tile slots in the `2048×2048` atlas (`256`).
pub const MAX_ATLAS_TILES: usize = (TILES_PER_ROW as usize) * (TILES_PER_ROW as usize);
/// Base-level size of the `2048×2048` `Rgba8Unorm` unit atlas (`16 MB`).
pub const ATLAS_VRAM_BYTES: u64 = (ATLAS_DIM as u64) * (ATLAS_DIM as u64) * 4;

/// First tile index reserved for bespoke rotating turret sprites.
pub const FIRST_TURRET_TILE: u8 = 121;
/// First tile index reserved for dynamic procedural custom-modded unit sprites.
pub const FIRST_CUSTOM_TILE: u8 = 190;
pub use rw_types::{MAX_MOD_PNG_DECODED_BYTES, MAX_MOD_PNG_DIM, MAX_MOD_PNG_FILE_BYTES};

/// Canonical ordered list of all 121 vanilla `mods/core` unit & building `code_name` slugs.
pub const VANILLA_CORE_UNIT_SLUGS: &[&str] = &[
    // Economy (11)
    "command_center",
    "extractor_t1",
    "extractor_t2",
    "extractor_t3",
    "extractor_reinforced",
    "extractor_overclocked",
    "fabricator_t1",
    "fabricator_t2",
    "fabricator_t3",
    "supply_depot",
    "supply_depot_t2",
    // Factories (9)
    "land_factory_t1",
    "land_factory_t2",
    "air_factory_t1",
    "air_factory_t2",
    "sea_factory_t1",
    "sea_factory_t2",
    "mech_factory_t1",
    "mech_factory_t2",
    "experimental_factory",
    // Static Defenses & Support (21)
    "turret_t1",
    "turret_t2",
    "turret_t3",
    "flame_turret",
    "artillery_turret_t1",
    "artillery_turret_t2",
    "lightning_turret_t1",
    "lightning_turret_t2",
    "aa_turret_t1",
    "aa_turret_t2",
    "aa_turret_t3",
    "flak_turret",
    "laser_defense_t1",
    "laser_defense_t2",
    "repair_bay",
    "watch_tower_t1",
    "watch_tower_t2",
    "nuke_launcher",
    "anti_nuke_defense",
    "laboratory",
    "wall_v",
    // Land T1 (7)
    "builder",
    "tank",
    "artillery",
    "basic_mech",
    "anti_air_mech",
    "artillery_mech",
    "mobile_turret",
    // Land T2 (15)
    "heavy_tank",
    "mega_tank",
    "tank_destroyer",
    "plasma_tank",
    "laser_tank",
    "aa_missile_tank",
    "heavy_artillery",
    "mammoth_tank",
    "mech_engineer",
    "minigun_mech",
    "tesla_mech",
    "plasma_mech",
    "heavy_anti_air_mech",
    "flame_mech",
    "flying_mech",
    // Hover & Amphibious (6)
    "scout",
    "robot_crab",
    "hovertank",
    "landing_craft",
    "heavy_hovertank",
    "combat_engineer",
    // Air (11)
    "light_gunship",
    "interceptor",
    "helicopter",
    "dropship",
    "gunship",
    "heavy_interceptor",
    "spy_drone",
    "amphibious_jet",
    "missile_airship",
    "bomber",
    "aa_beam_gunship",
    // Naval (10)
    "gunboat",
    "underwater_probe",
    "builder_ship",
    "attack_submarine",
    "missile_ship",
    "battleship",
    "heavy_aa_ship",
    "heavy_sub",
    "heavy_battleship",
    "heavy_missile_ship",
    // Experimentals (9)
    "experimental_tank",
    "shielded_hovertank",
    "experimental_spider",
    "modular_spider",
    "support_hovertank",
    "fire_bee",
    "flying_fortress",
    "nautilus",
    "carrier",
    // Classic bugs and resource deposits
    "bug_spore",
    "bug_melee_small",
    "bug_melee",
    "ladybug",
    "bug_fly",
    "bug_pickup",
    "bug_ranged",
    "bug_bee",
    "bug_wasp",
    "bug_melee_large",
    "bug_generator_n",
    "bug_ranged_t2",
    "bug_generator_n_t2",
    "bug_melee_t31",
    "bug_nest",
    "bug_turret",
    "bug_extractor",
    "bug_extractor_t2",
    "bug_generator",
    "bug_generator_t2",
    "credits_crates",
    "crystal_mid",
];

/// Compact handle identifying a bespoke or procedurally synthesized unit entry in [`UnitAtlas`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct UnitVisualId(pub u16);

/// Named bespoke turret sprite archetypes packed into tiles `121..190`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum TurretArchetype {
    CommandPod = 0,
    SentryT1 = 1,
    SentryT2 = 2,
    SentryT3 = 3,
    FlameBunker = 4,
    ArtyTurretT1 = 5,
    ArtyTurretT2 = 6,
    LightningT1 = 7,
    LightningT2 = 8,
    AaSamT1 = 9,
    AaSamT2 = 10,
    AaSamT3 = 11,
    FlakDome = 12,
    LaserPdT1 = 13,
    LaserPdT2 = 14,
    RadarDishT1 = 15,
    RadarDishT2 = 16,
    LightTank = 17,
    HeavyTank = 18,
    PlasmaTank = 19,
    LaserTank = 20,
    AaMissileTank = 21,
    MobileArty = 22,
    HeavyArty = 23,
    MammothTank = 24,
    HoverLight = 25,
    HoverHeavy = 26,
    HoverShielded = 27,
    HoverSupport = 28,
    CombatEngineer = 29,
    MechBasic = 30,
    MechAntiAir = 31,
    MechArtillery = 32,
    MechMobileTurret = 33,
    MechMinigun = 34,
    MechTesla = 35,
    MechPlasma = 36,
    MechHeavyAa = 37,
    MechFlame = 38,
    MechHeavy = 39,
    NavalGunboat = 40,
    NavalMissile = 41,
    NavalBattleship = 42,
    NavalHeavyAa = 43,
    NavalHeavyBattleship = 44,
    NavalHeavyMissile = 45,
    ExpTankQuad = 46,
    ExpSpiderPlasma = 47,
    ExpSpiderMortar = 48,
    ModularSpiderCore = 49,
    FlyingFortressGun = 50,
    CarrierDefense = 51,
    NautilusPod = 52,
    GunshipNose = 53,
    BeamGunshipPrism = 54,
    SubDefenseLauncher = 55,
    RobotCrab = 56,
    FlyingMech = 57,
    MegaTank = 58,
    MegaTankAaPod = 59,
    TankDestroyer = 60,
    MechFlameRight = 61,
    EngineerTube = 62,
    NautilusTube = 63,
    SupportProjector = 64,
    LightGunship = 65,
    NavalCasemate = 66,
    CarrierAa = 67,
    SpiderSlot = 68,
}

impl TurretArchetype {
    /// Total number of bespoke turret tiles baked into the atlas.
    pub const COUNT: usize = Self::SpiderSlot as usize + 1;

    /// Returns the atlas tile index (`121..190`) for this bespoke turret sprite.
    #[must_use]
    pub const fn tile_index(self) -> u8 {
        FIRST_TURRET_TILE + self as u8
    }

    /// Converts an ordinal `0..COUNT` into a [`TurretArchetype`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::CommandPod),
            1 => Some(Self::SentryT1),
            2 => Some(Self::SentryT2),
            3 => Some(Self::SentryT3),
            4 => Some(Self::FlameBunker),
            5 => Some(Self::ArtyTurretT1),
            6 => Some(Self::ArtyTurretT2),
            7 => Some(Self::LightningT1),
            8 => Some(Self::LightningT2),
            9 => Some(Self::AaSamT1),
            10 => Some(Self::AaSamT2),
            11 => Some(Self::AaSamT3),
            12 => Some(Self::FlakDome),
            13 => Some(Self::LaserPdT1),
            14 => Some(Self::LaserPdT2),
            15 => Some(Self::RadarDishT1),
            16 => Some(Self::RadarDishT2),
            17 => Some(Self::LightTank),
            18 => Some(Self::HeavyTank),
            19 => Some(Self::PlasmaTank),
            20 => Some(Self::LaserTank),
            21 => Some(Self::AaMissileTank),
            22 => Some(Self::MobileArty),
            23 => Some(Self::HeavyArty),
            24 => Some(Self::MammothTank),
            25 => Some(Self::HoverLight),
            26 => Some(Self::HoverHeavy),
            27 => Some(Self::HoverShielded),
            28 => Some(Self::HoverSupport),
            29 => Some(Self::CombatEngineer),
            30 => Some(Self::MechBasic),
            31 => Some(Self::MechAntiAir),
            32 => Some(Self::MechArtillery),
            33 => Some(Self::MechMobileTurret),
            34 => Some(Self::MechMinigun),
            35 => Some(Self::MechTesla),
            36 => Some(Self::MechPlasma),
            37 => Some(Self::MechHeavyAa),
            38 => Some(Self::MechFlame),
            39 => Some(Self::MechHeavy),
            40 => Some(Self::NavalGunboat),
            41 => Some(Self::NavalMissile),
            42 => Some(Self::NavalBattleship),
            43 => Some(Self::NavalHeavyAa),
            44 => Some(Self::NavalHeavyBattleship),
            45 => Some(Self::NavalHeavyMissile),
            46 => Some(Self::ExpTankQuad),
            47 => Some(Self::ExpSpiderPlasma),
            48 => Some(Self::ExpSpiderMortar),
            49 => Some(Self::ModularSpiderCore),
            50 => Some(Self::FlyingFortressGun),
            51 => Some(Self::CarrierDefense),
            52 => Some(Self::NautilusPod),
            53 => Some(Self::GunshipNose),
            54 => Some(Self::BeamGunshipPrism),
            55 => Some(Self::SubDefenseLauncher),
            56 => Some(Self::RobotCrab),
            57 => Some(Self::FlyingMech),
            58 => Some(Self::MegaTank),
            59 => Some(Self::MegaTankAaPod),
            60 => Some(Self::TankDestroyer),
            61 => Some(Self::MechFlameRight),
            62 => Some(Self::EngineerTube),
            63 => Some(Self::NautilusTube),
            64 => Some(Self::SupportProjector),
            65 => Some(Self::LightGunship),
            66 => Some(Self::NavalCasemate),
            67 => Some(Self::CarrierAa),
            68 => Some(Self::SpiderSlot),
            _ => None,
        }
    }
}

/// Metadata for a single unit or building baked into [`UnitAtlas`].
#[derive(Clone, Debug, PartialEq)]
pub struct UnitSpriteEntry {
    /// Stable visual handle inside the atlas.
    pub visual_id: UnitVisualId,
    /// Canonical unit `code_name` slug.
    pub code_name: String,
    /// HUD tech tier or special classification (EXP or SBX).
    pub portrait_emblem: &'static str,
    /// Atlas tile index (`0..256`) for the unit hull/building chassis.
    pub chassis_tile: u8,
    /// Optional rotating turret tile index for simulation mount `0`.
    pub turret_tile: Option<u8>,
    /// Optional rotating turret tile index for simulation mount `1`.
    pub secondary_turret_tile: Option<u8>,
    /// Optional rotating turret tile index for simulation mount `2`.
    pub tertiary_turret_tile: Option<u8>,
    /// Optional rotating turret tile index for simulation mount `3`.
    pub quaternary_turret_tile: Option<u8>,
    /// Additional rotating turret tile indices for simulation mounts `>= 4`.
    pub extra_turret_tiles: BTreeMap<usize, u8>,
    /// Named artwork is specific to its declared mount. Holes must remain empty.
    pub named_mounts: bool,
    /// Optional data-driven structure footprint `([width_tiles, height_tiles], [dx_tiles, dy_tiles])`.
    pub(crate) building_rect: Option<([f32; 2], [f32; 2])>,
    /// Unit-specific signature emissive color applied to the `B` channel.
    pub signature_color: Rgba8,
    /// Emissive intensity scalar (`1.0..=1.5`).
    pub emissive_intensity: f32,
    /// Local `+X` barrel tip coordinate (`0.3..=0.92`) for muzzle flash placement.
    pub turret_tip_x: f32,
}

/// Declarative per-slot visual layout aligned 1:1 with `mods/core` simulation turret arrays.
#[derive(Copy, Clone, Debug)]
pub(crate) struct CoreTurretSlot {
    /// Sprite archetype for this mount, or `None` for non-shooting structural pivots (`can_shoot = false`).
    pub archetype: Option<TurretArchetype>,
    /// Resting deck socket offset in units of hull radius (for portraits and coincident sim offsets).
    pub offset: [f32; 2],
    /// Turret sprite half-extent in units of hull radius.
    pub extent: f32,
    /// Resting portrait bearing in radians.
    pub bearing: f32,
    /// Always suppresses surface muzzle flash (underwater-only torpedo/depth-charge tubes).
    pub underwater: bool,
    /// Suppresses surface muzzle flash when `unit.is_submerged` (dual-mode amphibious/sub salvo pods).
    pub underwater_when_submerged: bool,
}

const fn pivot_slot() -> CoreTurretSlot {
    CoreTurretSlot {
        archetype: None,
        offset: [0.0, 0.0],
        extent: 0.0,
        bearing: 0.0,
        underwater: true,
        underwater_when_submerged: false,
    }
}

const fn weapon_slot(
    archetype: TurretArchetype,
    x: f32,
    y: f32,
    extent: f32,
    bearing: f32,
) -> CoreTurretSlot {
    CoreTurretSlot {
        archetype: Some(archetype),
        offset: [x, y],
        extent,
        bearing,
        underwater: false,
        underwater_when_submerged: false,
    }
}

const fn underwater_slot(
    archetype: TurretArchetype,
    x: f32,
    y: f32,
    extent: f32,
    bearing: f32,
) -> CoreTurretSlot {
    CoreTurretSlot {
        archetype: Some(archetype),
        offset: [x, y],
        extent,
        bearing,
        underwater: true,
        underwater_when_submerged: false,
    }
}

const fn submergible_slot(
    archetype: TurretArchetype,
    x: f32,
    y: f32,
    extent: f32,
    bearing: f32,
) -> CoreTurretSlot {
    CoreTurretSlot {
        archetype: Some(archetype),
        offset: [x, y],
        extent,
        bearing,
        underwater: false,
        underwater_when_submerged: true,
    }
}

/// Returns the exact `mods/core` per-slot turret table for multi-turret and pivot-bearing units.
#[allow(clippy::too_many_lines)]
pub(crate) fn core_turret_slots(slug: &str) -> Option<&'static [CoreTurretSlot]> {
    use TurretArchetype as T;
    Some(match slug {
        // 6 slots: [0]=flak_pivot(P), [1]=flak_pod_l, [2]=flak_pod_r,
        //          [3]=antisub_tubes(UW), [4]=starboard_plasma, [5]=port_plasma
        "carrier" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::CarrierAa, -0.62, 0.22, 0.34, -2.85),
                    weapon_slot(T::CarrierAa, -0.62, -0.22, 0.34, -2.85),
                    underwater_slot(T::SubDefenseLauncher, 0.74, 0.0, 0.36, 0.0),
                    weapon_slot(T::CarrierDefense, 0.26, 0.48, 0.44, 0.72),
                    weapon_slot(T::CarrierDefense, 0.26, -0.48, 0.44, -0.72),
                ]
            }
        }
        // 3 slots: [0]=nano_turret(P), [1]=blaster_turret, [2]=torpedo_tube(UW)
        "combat_engineer" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::CombatEngineer, 0.22, 0.0, 0.77, 0.14),
                    underwater_slot(T::EngineerTube, -0.49, 0.0, 0.49, -2.95),
                ]
            }
        }
        // 7 slots: [0]=nano_pivot(P), [1..=6]=surface_salvo_1..6 (torpedoes when submerged)
        "nautilus" => {
            const {
                &[
                    pivot_slot(),
                    submergible_slot(T::NautilusPod, 0.56, 0.30, 0.38, 0.10),
                    submergible_slot(T::NautilusPod, 0.56, -0.30, 0.38, -0.10),
                    submergible_slot(T::NautilusTube, 0.06, 0.36, 0.36, 0.12),
                    submergible_slot(T::NautilusTube, 0.06, -0.36, 0.36, -0.12),
                    submergible_slot(T::NautilusTube, -0.46, 0.30, 0.36, -2.95),
                    submergible_slot(T::NautilusTube, -0.46, -0.30, 0.36, 2.95),
                ]
            }
        }
        // 3 slots: [0]=torso_pivot(P), [1]=left_flamer, [2]=right_flamer
        "flame_mech" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::MechFlame, 0.18, 0.38, 0.62, 0.0),
                    weapon_slot(T::MechFlameRight, 0.18, -0.38, 0.62, 0.0),
                ]
            }
        }
        // 4 slots: [0]=coax_gun, [1]=flak_pivot(P), [2]=flak_right, [3]=flak_left
        "heavy_anti_air_mech" => {
            const {
                &[
                    weapon_slot(T::MechHeavy, 0.36, 0.24, 0.48, 0.26),
                    pivot_slot(),
                    weapon_slot(T::MechHeavyAa, -0.22, 0.38, 0.54, -0.12),
                    weapon_slot(T::MechHeavyAa, -0.22, -0.38, 0.54, 0.12),
                ]
            }
        }
        // 10 slots: [0..=3]=cannon_fl/fr/rl/rr, [4..=7]=base_*(P), [8..=9]=antiair1/2
        "experimental_tank" => {
            const {
                &[
                    weapon_slot(T::ExpTankQuad, 0.48, -0.38, 0.42, 0.10),
                    weapon_slot(T::ExpTankQuad, 0.48, 0.38, 0.42, 0.10),
                    weapon_slot(T::ExpTankQuad, -0.30, -0.38, 0.42, 0.10),
                    weapon_slot(T::ExpTankQuad, -0.30, 0.38, 0.42, 0.10),
                    pivot_slot(),
                    pivot_slot(),
                    pivot_slot(),
                    pivot_slot(),
                    weapon_slot(T::AaSamT2, -0.72, -0.26, 0.34, -2.55),
                    weapon_slot(T::AaSamT2, -0.72, 0.26, 0.34, 2.55),
                ]
            }
        }
        // 5 slots: [0]=fore_main, [1]=aft_main, [2]=torpedo_tubes(UW), [3..=4]=aa_missile_1/2
        "heavy_battleship" => {
            const {
                &[
                    weapon_slot(T::NavalHeavyBattleship, 0.46, 0.0, 0.62, 0.08),
                    weapon_slot(T::NavalCasemate, -0.56, 0.0, 0.56, -2.85),
                    underwater_slot(T::SubDefenseLauncher, 0.0, 0.46, 0.36, 0.24),
                    weapon_slot(T::CarrierAa, -0.20, -0.44, 0.34, -0.60),
                    weapon_slot(T::CarrierAa, 0.22, -0.44, 0.34, 0.60),
                ]
            }
        }
        // 6 slots: [0]=nano_turret(P), [1]=laser_defense(P), [2]=small_laser_1,
        //          [3]=small_laser_2, [4]=main_cannon, [5]=main_cannon_base(P)
        "experimental_spider" => {
            const {
                &[
                    pivot_slot(),
                    pivot_slot(),
                    weapon_slot(T::ExpSpiderPlasma, -0.46, 0.36, 0.42, 0.18),
                    weapon_slot(T::ExpSpiderPlasma, -0.46, -0.36, 0.42, -0.18),
                    weapon_slot(T::ExpSpiderMortar, 0.18, 0.0, 0.68, 0.0),
                    pivot_slot(),
                ]
            }
        }
        // 6 slots: [0]=blink_turret(P), [1]=nano_turret(P), [2]=plasma_left,
        //          [3]=plasma_right, [4]=heavy_main, [5]=anti_nuke_turret(P)
        "support_hovertank" => {
            const {
                &[
                    pivot_slot(),
                    pivot_slot(),
                    weapon_slot(T::SupportProjector, 0.54, -0.34, 0.42, -0.38),
                    weapon_slot(T::SupportProjector, 0.54, 0.34, 0.42, 0.38),
                    weapon_slot(T::HoverSupport, -0.20, 0.0, 0.68, 0.0),
                    pivot_slot(),
                ]
            }
        }
        // 2 slots: [0]=missile_launcher, [1]=torpedo_tube(UW)
        "missile_ship" => {
            const {
                &[
                    weapon_slot(T::NavalMissile, 0.36, 0.0, 0.73, 0.10),
                    underwater_slot(T::SubDefenseLauncher, -0.50, 0.0, 0.49, -2.97),
                ]
            }
        }
        // 2 slots: [0]=fore_turret, [1]=aft_turret
        "battleship" => {
            const {
                &[
                    weapon_slot(T::NavalBattleship, 0.44, 0.0, 0.61, 0.14),
                    weapon_slot(T::NavalBattleship, -0.49, 0.0, 0.61, -2.98),
                ]
            }
        }
        // 4 slots: [0..=3]=bay_1..4
        "heavy_missile_ship" => {
            const {
                &[
                    weapon_slot(T::NavalHeavyMissile, 0.44, -0.26, 0.42, 0.0),
                    weapon_slot(T::NavalHeavyMissile, 0.44, 0.26, 0.42, 0.0),
                    weapon_slot(T::NavalHeavyMissile, -0.20, -0.26, 0.42, 0.0),
                    weapon_slot(T::NavalHeavyMissile, -0.20, 0.26, 0.42, 0.0),
                ]
            }
        }
        // 2 slots: [0]=dorsal_battery, [1]=dorsal_battery_2
        "flying_fortress" => {
            const {
                &[
                    weapon_slot(T::FlyingFortressGun, -0.45, -0.45, 0.56, 0.0),
                    weapon_slot(T::FlyingFortressGun, -0.45, 0.45, 0.56, 0.0),
                ]
            }
        }
        // 2 slots: [0]=main, [1]=secondary (roof AA pod)
        "heavy_tank" => {
            const {
                &[
                    weapon_slot(T::HeavyTank, 0.0, 0.0, 0.90, 0.0),
                    weapon_slot(T::MegaTankAaPod, -0.14, 0.0, 0.52, 0.0),
                ]
            }
        }
        // 2 slots: [0]=main_cannon, [1]=aa_launcher
        "mega_tank" => {
            const {
                &[
                    weapon_slot(T::MegaTank, 0.0, 0.0, 0.90, 0.0),
                    weapon_slot(T::MegaTankAaPod, -0.14, 0.0, 0.52, 0.0),
                ]
            }
        }
        // 3 slots: [0]=pivot(P), [1]=right, [2]=left
        "aa_turret_t2" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::AaSamT2, 0.14, 0.30, 0.58, 0.0),
                    weapon_slot(T::AaSamT2, 0.14, -0.30, 0.58, 0.0),
                ]
            }
        }
        "aa_turret_t3" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::AaSamT3, 0.14, 0.30, 0.58, 0.0),
                    weapon_slot(T::AaSamT3, 0.14, -0.30, 0.58, 0.0),
                ]
            }
        }
        "flak_turret" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::FlakDome, 0.16, 0.30, 0.58, 0.0),
                    weapon_slot(T::FlakDome, 0.16, -0.30, 0.58, 0.0),
                ]
            }
        }
        "aa_missile_tank" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::AaMissileTank, 0.14, 0.30, 0.56, 0.0),
                    weapon_slot(T::AaMissileTank, 0.14, -0.30, 0.56, 0.0),
                ]
            }
        }
        "tesla_mech" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::MechTesla, 0.18, 0.38, 0.56, 0.0),
                    weapon_slot(T::MechTesla, 0.18, -0.38, 0.56, 0.0),
                ]
            }
        }
        "heavy_aa_ship" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::NavalHeavyAa, 0.16, 0.28, 0.52, 0.0),
                    weapon_slot(T::NavalHeavyAa, 0.16, -0.28, 0.52, 0.0),
                ]
            }
        }
        // 2 slots: [0]=pivot(P), [1]=weapon
        "anti_air_mech" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::MechAntiAir, 0.0, 0.0, 0.90, 0.0),
                ]
            }
        }
        "artillery_mech" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::MechArtillery, 0.0, 0.0, 0.90, 0.0),
                ]
            }
        }
        "mobile_turret" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::MechMobileTurret, 0.0, 0.0, 0.90, 0.0),
                ]
            }
        }
        "heavy_artillery" => {
            const { &[pivot_slot(), weapon_slot(T::HeavyArty, 0.0, 0.0, 0.90, 0.0)] }
        }
        "minigun_mech" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::MechMinigun, 0.0, 0.0, 0.90, 0.0),
                ]
            }
        }
        "plasma_mech" => {
            const {
                &[
                    pivot_slot(),
                    weapon_slot(T::MechPlasma, 0.0, 0.0, 0.90, 0.0),
                ]
            }
        }
        // 2 slots: [0]=barrel, [1]=turret_base(P)
        "laser_tank" => const { &[weapon_slot(T::LaserTank, 0.0, 0.0, 0.90, 0.0), pivot_slot()] },
        "mammoth_tank" => {
            const {
                &[
                    weapon_slot(T::MammothTank, 0.0, 0.0, 0.90, 0.0),
                    pivot_slot(),
                ]
            }
        }
        _ => return None,
    })
}

impl UnitSpriteEntry {
    /// Atlas mask for a specific simulated mount, in simulation declaration order.
    #[must_use]
    pub fn turret_at(&self, index: usize) -> Option<u8> {
        match index {
            0 => self.turret_tile,
            1 => self.secondary_turret_tile,
            2 => self.tertiary_turret_tile,
            3 => self.quaternary_turret_tile,
            n => self.extra_turret_tiles.get(&n).copied(),
        }
    }

    /// Sets or clears the atlas turret mask for simulation mount `index` (unlimited slots).
    pub fn set_turret_at(&mut self, index: usize, tile: Option<u8>) {
        match index {
            0 => self.turret_tile = tile,
            1 => self.secondary_turret_tile = tile,
            2 => self.tertiary_turret_tile = tile,
            3 => self.quaternary_turret_tile = tile,
            n => {
                if let Some(t) = tile {
                    self.extra_turret_tiles.insert(n, t);
                } else {
                    self.extra_turret_tiles.remove(&n);
                }
            }
        }
    }

    /// Returns one past the highest configured turret slot index (`0` if turretless).
    #[must_use]
    pub fn turret_slot_span(&self) -> usize {
        if let Some(&max_extra) = self.extra_turret_tiles.keys().next_back() {
            return max_extra.saturating_add(1);
        }
        if self.quaternary_turret_tile.is_some() {
            4
        } else if self.tertiary_turret_tile.is_some() {
            3
        } else if self.secondary_turret_tile.is_some() {
            2
        } else {
            usize::from(self.turret_tile.is_some())
        }
    }

    /// Returns all currently assigned turret tile indices across all slots.
    #[must_use]
    pub fn all_turret_tiles(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + self.extra_turret_tiles.len());
        for tile in [
            self.turret_tile,
            self.secondary_turret_tile,
            self.tertiary_turret_tile,
            self.quaternary_turret_tile,
        ]
        .into_iter()
        .flatten()
        {
            out.push(tile);
        }
        out.extend(self.extra_turret_tiles.values().copied());
        out
    }

    /// Returns `true` when this entry has an explicit multi-turret or pivot-bearing `mods/core`
    /// slot table (so `None` entries are intentional pivots and must not fall back to other slots).
    pub(crate) fn has_explicit_slot_layout(&self) -> bool {
        self.core_slots().is_some()
    }

    /// Returns the `mods/core` slot table for this unit, if any.
    pub(crate) fn core_slots(&self) -> Option<&'static [CoreTurretSlot]> {
        let short = self
            .code_name
            .strip_prefix("core:")
            .unwrap_or(&self.code_name);
        core_turret_slots(short)
    }

    /// Returns the resolved structure footprint `([width_tiles, height_tiles], [dx_tiles, dy_tiles])`.
    pub(crate) fn resolved_building_rect(&self) -> Option<([f32; 2], [f32; 2])> {
        self.building_rect
            .or_else(|| building_rect(&self.code_name))
    }
}

/// Packed RGB helper converting `Rgba8` into an exact 24-bit integer float (`0..16_777_215`).
#[must_use]
pub fn pack_rgb_f32(color: Rgba8) -> f32 {
    let packed = (u32::from(color.r()) << 16) | (u32::from(color.g()) << 8) | u32::from(color.b());
    #[allow(clippy::cast_precision_loss)]
    {
        packed as f32
    }
}

/// Unpacks a 24-bit RGB integer float produced by [`pack_rgb_f32`] into normalized `[r, g, b]`.
#[must_use]
pub fn unpack_rgb_f32(packed: f32) -> [f32; 3] {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let v = packed.clamp(0.0, 16_777_215.0).round() as u32;
    let r = f32::from(((v >> 16) & 0xFF) as u8) / 255.0;
    let g = f32::from(((v >> 8) & 0xFF) as u8) / 255.0;
    let b = f32::from((v & 0xFF) as u8) / 255.0;
    [r, g, b]
}

/// Shared procedural `2048×2048` RGBA8 unit & turret sprite atlas with tile-isolated mipmaps.
#[derive(Clone, Debug)]
pub struct UnitAtlas {
    /// Tight row-major `RGBA8` pixels (`2048 * 2048 * 4 = 16_777_216` bytes).
    pub pixels: Vec<u8>,
    mips: OnceLock<Vec<Vec<u8>>>,
    /// All registered unit sprite entries (121 core + any synthesized modded units).
    pub entries: Vec<UnitSpriteEntry>,
    /// Fast lookup from normalized unit `code_name` slug to index in `entries`.
    by_slug: HashMap<String, usize>,
    /// Next available tile index for dynamic custom-modded unit sprites (`190..256`).
    next_custom_tile: u16,
    /// Monotonic atlas generation bumped on every custom sprite registration or mod reload.
    generation: u64,
}

static GLOBAL_ATLAS: OnceLock<Arc<UnitAtlas>> = OnceLock::new();
static ACTIVE_ATLAS: OnceLock<RwLock<Arc<UnitAtlas>>> = OnceLock::new();
static NEXT_ATLAS_GENERATION: AtomicU64 = AtomicU64::new(1);

fn active_atlas_lock() -> &'static RwLock<Arc<UnitAtlas>> {
    ACTIVE_ATLAS.get_or_init(|| RwLock::new(Arc::clone(default_atlas())))
}

fn next_atlas_generation() -> u64 {
    loop {
        let generation = NEXT_ATLAS_GENERATION.fetch_add(1, Ordering::Relaxed);
        if generation != 0 && generation != u64::MAX {
            return generation;
        }
    }
}

fn is_valid_rgba_buffer(rgba: &[u8], width: u32, height: u32) -> bool {
    if width == 0 || height == 0 {
        return false;
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .is_some_and(|needed| rgba.len() >= needed)
}

fn path_ends_with_normalized(path: &Path, relative: &str) -> bool {
    let rel_parts: Vec<&str> = relative
        .split(['/', '\\'])
        .filter(|c| !c.is_empty() && *c != ".")
        .collect();
    if rel_parts.is_empty() {
        return false;
    }
    let path_str = path.to_string_lossy();
    let path_parts: Vec<&str> = path_str
        .split(['/', '\\'])
        .filter(|c| !c.is_empty() && *c != ".")
        .collect();
    path_parts.len() >= rel_parts.len()
        && path_parts[path_parts.len() - rel_parts.len()..] == rel_parts[..]
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum CustomTileRole {
    Chassis,
    Turret,
}

/// Returns a reference to the startup-generated default cyberpunk [`UnitAtlas`].
///
/// For dynamic mod-reloaded custom PNG sprites, prefer [`active_unit_atlas`].
#[must_use]
pub fn global_unit_atlas() -> &'static UnitAtlas {
    default_atlas()
}

fn default_atlas() -> &'static Arc<UnitAtlas> {
    GLOBAL_ATLAS.get_or_init(|| Arc::new(UnitAtlas::generate_default()))
}

/// Returns a shared handle to the currently active [`UnitAtlas`] (including any loaded
/// community mod PNG hull/turret sprites and procedural modded units).
#[must_use]
pub fn active_unit_atlas() -> Arc<UnitAtlas> {
    let lock = active_atlas_lock();
    match lock.read() {
        Ok(guard) => Arc::clone(&guard),
        Err(poisoned) => Arc::clone(&poisoned.into_inner()),
    }
}

/// Returns the monotonic generation counter of the currently active [`UnitAtlas`].
///
/// Cache holders (GPU renderer & `egui` HUD thumbnail caches) invalidate and re-upload
/// whenever this value changes.
#[must_use]
pub fn active_unit_atlas_generation() -> u64 {
    active_unit_atlas().generation()
}

/// Replaces the active [`UnitAtlas`] with a fresh default vanilla atlas and bumps its generation.
#[must_use]
pub fn reset_active_unit_atlas() -> Arc<UnitAtlas> {
    let mut atlas = UnitAtlas::generate_default();
    atlas.generation = next_atlas_generation();
    store_active_atlas(atlas)
}

/// Rebuilds the active [`UnitAtlas`] from the vanilla base plus raw `RGBA8` custom hull and
/// turret sprites `(code_name, rgba_bytes, width, height)`, bumping [`active_unit_atlas_generation`].
#[must_use]
pub fn reload_unit_atlas_with_mods(
    custom_sprites: &[(String, Vec<u8>, u32, u32)],
    custom_turrets: &[(String, Vec<u8>, u32, u32)],
) -> Arc<UnitAtlas> {
    let mut atlas = UnitAtlas::generate_default();

    let mut turret_map: HashMap<String, (&[u8], u32, u32)> =
        HashMap::with_capacity(custom_turrets.len() * 2);
    for (slug, rgba, w, h) in custom_turrets {
        let key = normalize_slug(slug);
        if key.is_empty() || *w == 0 || *h == 0 {
            continue;
        }
        turret_map.insert(key.clone(), (rgba.as_slice(), *w, *h));
        if let Some(tail) = strip_core_prefix(&key) {
            turret_map
                .entry(tail.to_owned())
                .or_insert((rgba.as_slice(), *w, *h));
        }
    }

    let mut applied_turret_slugs: HashSet<String> = HashSet::new();
    for (slug, rgba, w, h) in custom_sprites {
        let key = normalize_slug(slug);
        if key.is_empty() || *w == 0 || *h == 0 {
            continue;
        }
        let turret = turret_map
            .get(&key)
            .copied()
            .or_else(|| strip_core_prefix(&key).and_then(|tail| turret_map.get(tail).copied()));
        if turret.is_some() {
            applied_turret_slugs.insert(key.clone());
            if let Some(tail) = strip_core_prefix(&key) {
                applied_turret_slugs.insert(tail.to_owned());
            }
        }
        let _ = atlas.register_custom_unit_rgba(&key, rgba, *w, *h, turret, None);
    }

    for (slug, rgba, w, h) in custom_turrets {
        let key = normalize_slug(slug);
        if key.is_empty()
            || *w == 0
            || *h == 0
            || applied_turret_slugs.contains(&key)
            || strip_core_prefix(&key).is_some_and(|tail| applied_turret_slugs.contains(tail))
        {
            continue;
        }
        if atlas
            .register_custom_turret_rgba(&key, rgba, *w, *h)
            .is_none()
        {
            warn!(
                slug = %key,
                "skipping orphan custom turret sprite with no matching unit entry in UnitAtlas"
            );
        }
    }

    atlas.generation = next_atlas_generation();
    store_active_atlas(atlas)
}

/// Compatibility loader for resolved paths without mount names. When the registry
/// declares turret images, match their relative paths against the validated paths.
/// Units with no declared sprite names retain positional registration.
#[must_use]
pub fn reload_unit_atlas_from_registry(
    units: &[UnitProto],
    unit_sprite_paths: &[(UnitTypeId, PathBuf)],
    turret_sprite_paths: &[(UnitTypeId, PathBuf)],
) -> (Arc<UnitAtlas>, Vec<String>) {
    let mut warnings = Vec::new();
    let hulls = unit_sprite_paths
        .iter()
        .map(|(id, path)| (*id, path.as_path()))
        .collect();
    let mut slots = BTreeMap::new();
    for unit in units {
        let paths = turret_sprite_paths
            .iter()
            .filter(|(id, _)| *id == unit.id)
            .map(|(_, p)| p.as_path());
        if unit
            .traits
            .turrets
            .iter()
            .any(|t| t.turret_sprite.is_some())
        {
            for (slot, mount) in unit.traits.turrets.iter().enumerate() {
                let Some(relative) = &mount.turret_sprite else {
                    continue;
                };
                let mut matches = paths
                    .clone()
                    .filter(|p| path_ends_with_normalized(p, relative));
                if let Some(path) = matches.next()
                    && matches.all(|other| other == path)
                {
                    slots.insert((unit.id, slot), path);
                } else {
                    warnings.push(format!(
                        "missing or ambiguous sprite for '{}' mount '{}'",
                        unit.code_name, mount.name
                    ));
                }
            }
        } else {
            for (slot, path) in paths.enumerate() {
                slots.insert((unit.id, slot), path);
            }
        }
    }
    let atlas = build_atlas(units, &hulls, &slots, &mut warnings);
    (store_active_atlas(atlas), warnings)
}

/// Builds a match-local atlas from the validated sprite maps of a loaded pack.
/// Never changes the desktop atlas. Keep the handle with that pack, including
/// during replay, and report the returned non-fatal diagnostics to its owner.
#[must_use]
pub fn build_unit_atlas_from_registry(
    units: &[UnitProto],
    hull_paths: &BTreeMap<UnitTypeId, PathBuf>,
    turret_paths: &BTreeMap<(UnitTypeId, String), PathBuf>,
) -> (Arc<UnitAtlas>, Vec<String>) {
    let mut warnings = Vec::new();
    let hulls = hull_paths
        .iter()
        .map(|(id, path)| (*id, path.as_path()))
        .collect();
    let mut slots = BTreeMap::new();
    let by_id: HashMap<_, _> = units.iter().map(|u| (u.id, u)).collect();
    for ((id, name), path) in turret_paths {
        let Some(unit) = by_id.get(id) else {
            warnings.push(format!("unknown unit {id:?} for turret '{name}'"));
            continue;
        };
        let mut indices = unit
            .traits
            .turrets
            .iter()
            .enumerate()
            .filter(|(_, t)| t.name == *name);
        if let (Some((index, _)), None) = (indices.next(), indices.next()) {
            slots.insert((*id, index), path.as_path());
        } else {
            warnings.push(format!(
                "unknown or ambiguous mount '{name}' for '{}'",
                unit.code_name
            ));
        }
    }
    (
        Arc::new(build_atlas(units, &hulls, &slots, &mut warnings)),
        warnings,
    )
}

/// Publishes a new desktop atlas from a pack's validated, named sprite maps.
#[must_use]
pub fn reload_unit_atlas_from_named_sprites(
    units: &[UnitProto],
    hull_paths: &BTreeMap<UnitTypeId, PathBuf>,
    turret_paths: &BTreeMap<(UnitTypeId, String), PathBuf>,
) -> (Arc<UnitAtlas>, Vec<String>) {
    let (atlas, warnings) = build_unit_atlas_from_registry(units, hull_paths, turret_paths);
    (publish_atlas(atlas), warnings)
}

fn build_atlas(
    units: &[UnitProto],
    hulls: &HashMap<UnitTypeId, &Path>,
    slots: &BTreeMap<(UnitTypeId, usize), &Path>,
    warnings: &mut Vec<String>,
) -> UnitAtlas {
    let mut atlas = UnitAtlas::generate_default();
    for unit in units {
        let name = &unit.code_name;
        let is_new_custom_unit = atlas.entry_by_slug(name).is_none();
        if let Some(path) = hulls.get(&unit.id) {
            match load_png_file_to_rgba(path) {
                Ok((rgba, w, h)) => {
                    atlas.register_custom_unit_rgba(name, &rgba, w, h, None, Some(&unit.visual));
                }
                Err(err) => warnings.push(format!(
                    "failed to load unit sprite '{}' for '{name}': {err}",
                    path.display()
                )),
            }
        }
        let mounts = slots.range((unit.id, 0)..=(unit.id, usize::MAX));
        let has_named_mounts = !unit.traits.turrets.is_empty() && mounts.clone().next().is_some();
        if atlas.entry_by_slug(name).is_none() {
            let needs_procedural_turret = !unit.traits.turrets.is_empty()
                && (!has_named_mounts || slots.contains_key(&(unit.id, 0)));
            atlas.register_custom_unit_with_turret(name, &unit.visual, needs_procedural_turret);
        }
        let Some(index) = atlas.entry_index(name) else {
            continue;
        };
        let entry = &mut atlas.entries[index];
        entry.portrait_emblem = portrait::registry_emblem(unit, entry.portrait_emblem);
        entry.building_rect = building_rect_from_proto(unit, entry.building_rect);
        entry.named_mounts = has_named_mounts;
        // Only clear the auto-synthesized procedural fallback turret on brand-new custom units
        // that supply named mount PNGs for slots >= 1 without a slot 0 PNG. Vanilla units whose
        // hull PNG was overridden keep their vanilla primary turret intact!
        if is_new_custom_unit && entry.named_mounts && !slots.contains_key(&(unit.id, 0)) {
            entry.turret_tile = None;
        }
        for (&(_, slot), path) in mounts {
            match load_png_file_to_rgba(path) {
                Ok((pixels, w, h)) => {
                    atlas.register_turret_at(name, slot, &pixels, w, h);
                }
                Err(err) => warnings.push(format!(
                    "failed to load turret sprite '{}' for '{name}' slot {slot}: {err}",
                    path.display()
                )),
            }
        }
    }
    atlas.generation = next_atlas_generation();
    atlas
}

fn store_active_atlas(atlas: UnitAtlas) -> Arc<UnitAtlas> {
    publish_atlas(Arc::new(atlas))
}

fn publish_atlas(arc: Arc<UnitAtlas>) -> Arc<UnitAtlas> {
    let lock = ACTIVE_ATLAS.get_or_init(|| RwLock::new(Arc::clone(&arc)));
    *lock
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::clone(&arc);
    arc
}

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn validate_png_dims(width: u32, height: u32) -> Result<usize, String> {
    if width == 0 || height == 0 {
        return Err("PNG image has zero width or height".to_owned());
    }
    if width > MAX_MOD_PNG_DIM || height > MAX_MOD_PNG_DIM {
        return Err(format!(
            "PNG dimensions {width}x{height} exceed maximum {MAX_MOD_PNG_DIM}x{MAX_MOD_PNG_DIM}"
        ));
    }
    let expected_rgba = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "PNG image dimensions overflow RGBA buffer size".to_owned())?;
    if expected_rgba > MAX_MOD_PNG_DECODED_BYTES {
        return Err(format!(
            "PNG decoded RGBA size {expected_rgba} bytes exceeds maximum {MAX_MOD_PNG_DECODED_BYTES} bytes (16 MiB)"
        ));
    }
    Ok(expected_rgba)
}

fn parse_png_ihdr(data: &[u8]) -> Result<(u8, u8), String> {
    if data.len() != 13 {
        return Err(format!(
            "invalid PNG: IHDR chunk length {} must be 13",
            data.len()
        ));
    }
    let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    let _ = validate_png_dims(width, height)?;
    let (bit_depth, color_type, compression, filter, interlace) =
        (data[8], data[9], data[10], data[11], data[12]);
    let valid_combo = matches!(
        (color_type, bit_depth),
        (0, 1 | 2 | 4 | 8 | 16) | (2 | 4 | 6, 8 | 16) | (3, 1 | 2 | 4 | 8)
    );
    if !valid_combo {
        return Err(format!(
            "invalid PNG: unsupported color type {color_type} and bit depth {bit_depth}"
        ));
    }
    if compression != 0 || filter != 0 || interlace > 1 {
        return Err(
            "invalid PNG: unsupported IHDR compression, filter, or interlace method".to_owned(),
        );
    }
    Ok((color_type, bit_depth))
}

fn validate_png_plte(
    data: &[u8],
    color_type: u8,
    bit_depth: u8,
    seen_plte: bool,
    seen_idat: bool,
) -> Result<usize, String> {
    if color_type == 0 || color_type == 4 {
        return Err("invalid PNG: PLTE chunk is forbidden for grayscale images".to_owned());
    }
    if seen_plte || seen_idat {
        return Err("invalid PNG: duplicate or misordered PLTE chunk".to_owned());
    }
    if data.is_empty() || data.len() > 768 || !data.len().is_multiple_of(3) {
        return Err(format!(
            "invalid PNG: PLTE chunk length {} must be 3..=768 and divisible by 3",
            data.len()
        ));
    }
    let entries = data.len() / 3;
    if color_type == 3 {
        let max_entries = 1_usize << u32::from(bit_depth);
        if entries > max_entries {
            return Err(format!(
                "invalid PNG: PLTE entry count {entries} exceeds bit depth capacity ({max_entries})"
            ));
        }
    }
    Ok(entries)
}

fn validate_png_trns(
    data: &[u8],
    color_type: u8,
    plte_entries: Option<usize>,
    seen_trns: bool,
    seen_idat: bool,
) -> Result<(), String> {
    if seen_trns || seen_idat {
        return Err("invalid PNG: duplicate or misordered tRNS chunk".to_owned());
    }
    match color_type {
        0 if data.len() != 2 => Err(format!(
            "invalid PNG: grayscale tRNS chunk length {} must be 2",
            data.len()
        )),
        2 if data.len() != 6 => Err(format!(
            "invalid PNG: RGB tRNS chunk length {} must be 6",
            data.len()
        )),
        3 => {
            let Some(entries) = plte_entries else {
                return Err("invalid PNG: indexed tRNS chunk precedes PLTE".to_owned());
            };
            if data.len() > entries {
                return Err(format!(
                    "invalid PNG: indexed tRNS length {} exceeds PLTE entries ({entries})",
                    data.len()
                ));
            }
            Ok(())
        }
        4 | 6 => Err("invalid PNG: tRNS chunk is forbidden for alpha color types".to_owned()),
        _ => Ok(()),
    }
}

/// Pre-validates PNG chunk framing, `IHDR`, `PLTE`, `tRNS`, `IDAT` ordering, `IEND`, and
/// PNG spec §5.4 unrecognized critical chunks before invoking `png::Decoder`, preventing
/// upstream `png 0.18.1` palette/transparency slice panics (e.g. non-multiple-of-3 or `> 768`
/// `PLTE`, empty grayscale `tRNS`) on untrusted mod sprites.
fn prevalidate_png_chunks(png_bytes: &[u8]) -> Result<(), String> {
    let Some(mut rest) = png_bytes.strip_prefix(&PNG_SIGNATURE) else {
        return Err("invalid PNG header: missing 8-byte PNG signature".to_owned());
    };
    let (mut ihdr, mut plte_entries) = (None, None);
    let (mut seen_trns, mut seen_idat, mut idat_finished, mut seen_iend) =
        (false, false, false, false);

    while !rest.is_empty() {
        if seen_iend {
            return Err("invalid PNG: trailing data after IEND chunk".to_owned());
        }
        let (header, after_header) = rest
            .split_at_checked(8)
            .ok_or_else(|| "invalid PNG: truncated chunk header".to_owned())?;
        let chunk_len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        if chunk_len > 0x7FFF_FFFF {
            return Err("invalid PNG: chunk length exceeds specification limit".to_owned());
        }
        let chunk_type = &header[4..8];
        let (data, after_data) = after_header
            .split_at_checked(chunk_len as usize)
            .ok_or_else(|| "invalid PNG: truncated chunk data".to_owned())?;
        let (_, tail) = after_data
            .split_at_checked(4)
            .ok_or_else(|| "invalid PNG: truncated chunk CRC".to_owned())?;

        if let Some((color_type, bit_depth)) = ihdr {
            if seen_idat && chunk_type != b"IDAT" {
                idat_finished = true;
            }
            match chunk_type {
                b"IHDR" => return Err("invalid PNG: duplicate IHDR chunk".to_owned()),
                b"PLTE" => {
                    plte_entries = Some(validate_png_plte(
                        data,
                        color_type,
                        bit_depth,
                        plte_entries.is_some(),
                        seen_idat,
                    )?);
                }
                b"tRNS" => {
                    validate_png_trns(data, color_type, plte_entries, seen_trns, seen_idat)?;
                    seen_trns = true;
                }
                b"IDAT" => {
                    if idat_finished {
                        return Err("invalid PNG: non-consecutive IDAT chunks".to_owned());
                    }
                    seen_idat = true;
                }
                b"IEND" => {
                    if !data.is_empty() {
                        return Err("invalid PNG: IEND chunk must be empty".to_owned());
                    }
                    seen_iend = true;
                }
                _ if (chunk_type[0] & 0x20) == 0 => {
                    return Err(format!(
                        "invalid PNG: unrecognized critical chunk {:?}",
                        String::from_utf8_lossy(chunk_type)
                    ));
                }
                _ => {}
            }
        } else {
            if chunk_type != b"IHDR" {
                return Err("invalid PNG: first chunk must be IHDR".to_owned());
            }
            ihdr = Some(parse_png_ihdr(data)?);
        }
        rest = tail;
    }

    let Some((color_type, _)) = ihdr else {
        return Err("invalid PNG: missing IHDR chunk".to_owned());
    };
    if color_type == 3 && plte_entries.is_none() {
        return Err("invalid PNG: indexed image missing required PLTE chunk".to_owned());
    }
    if !seen_idat {
        return Err("invalid PNG: missing IDAT image data".to_owned());
    }
    if !seen_iend {
        return Err("invalid PNG: missing IEND chunk".to_owned());
    }
    Ok(())
}

/// Decodes an in-memory PNG image into tight `RGBA8` pixels `(rgba, width, height)`.
///
/// Supports `RGBA`, `RGB`, `Grayscale`, `GrayscaleAlpha`, `Indexed` palette, and `16`-bit PNGs.
/// Enforces strict size and dimension caps ([`MAX_MOD_PNG_FILE_BYTES`], [`MAX_MOD_PNG_DIM`],
/// [`MAX_MOD_PNG_DECODED_BYTES`]) and pre-validates PNG chunks before allocating decode buffers
/// to prevent PNG decompression bomb OOM crashes or decoder panics from untrusted community mods.
///
/// # Errors
/// Returns a descriptive error string if the PNG header, dimensions, memory footprint, or frame
/// data are invalid or exceed safety limits.
pub fn decode_png_to_rgba(png_bytes: &[u8]) -> Result<(Vec<u8>, u32, u32), String> {
    if (png_bytes.len() as u64) > MAX_MOD_PNG_FILE_BYTES {
        return Err(format!(
            "PNG payload size {} bytes exceeds maximum {} bytes (8 MiB)",
            png_bytes.len(),
            MAX_MOD_PNG_FILE_BYTES
        ));
    }
    prevalidate_png_chunks(png_bytes)?;
    let limits = png::Limits {
        bytes: MAX_MOD_PNG_DECODED_BYTES.saturating_add(1024 * 1024),
    };
    let mut decoder = png::Decoder::new_with_limits(Cursor::new(png_bytes), limits);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|err| format!("invalid PNG header: {err}"))?;
    if let Some(palette) = reader.info().palette.as_deref()
        && (palette.is_empty() || palette.len() > 768 || !palette.len().is_multiple_of(3))
    {
        return Err(format!(
            "invalid PNG: PLTE palette length {} must be 3..=768 and divisible by 3",
            palette.len()
        ));
    }
    let _ = validate_png_dims(reader.info().width, reader.info().height)?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| "PNG image dimensions overflow output buffer size".to_owned())?;
    if buf_size > MAX_MOD_PNG_DECODED_BYTES {
        return Err(format!(
            "PNG output buffer size {buf_size} bytes exceeds maximum {MAX_MOD_PNG_DECODED_BYTES} bytes (16 MiB)"
        ));
    }
    let mut raw = vec![0_u8; buf_size];
    let info = reader
        .next_frame(&mut raw)
        .map_err(|err| format!("failed to decode PNG frame: {err}"))?;
    let (w, h) = (info.width, info.height);
    let rgba_len = validate_png_dims(w, h)?;
    let src = &raw[..info.buffer_size()];
    let mut rgba = Vec::with_capacity(rgba_len);

    match info.color_type {
        png::ColorType::Rgba => {
            rgba.extend_from_slice(src);
        }
        png::ColorType::Rgb => {
            for px in src.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for px in src.as_chunks::<2>().0 {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        png::ColorType::Grayscale => {
            for &g in src {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        png::ColorType::Indexed => {
            return Err("unexpected unexpanded indexed PNG".to_owned());
        }
    }

    if rgba.len() < rgba_len {
        return Err("decoded PNG pixel buffer shorter than width * height * 4".to_owned());
    }
    rgba.truncate(rgba_len);
    Ok((rgba, w, h))
}

/// Reads and decodes a PNG file from disk into tight `RGBA8` pixels `(rgba, width, height)`.
///
/// Enforces the hard byte limit (`<=` [`MAX_MOD_PNG_FILE_BYTES`]) on the open file handle using
/// [`Read::take`] so concurrent file growth (TOCTOU) or FIFO/special-file streams can never bypass
/// the memory bound.
///
/// # Errors
/// Returns a descriptive error string on filesystem I/O, size-limit, or PNG decode failure.
pub fn load_png_file_to_rgba(path: &Path) -> Result<(Vec<u8>, u32, u32), String> {
    let file = std::fs::File::open(path)
        .map_err(|err| format!("failed to open '{}': {err}", path.display()))?;
    if let Ok(meta) = file.metadata()
        && meta.is_file()
        && meta.len() > MAX_MOD_PNG_FILE_BYTES
    {
        return Err(format!(
            "PNG sprite '{}' size {} bytes exceeds maximum {} bytes (8 MiB)",
            path.display(),
            meta.len(),
            MAX_MOD_PNG_FILE_BYTES
        ));
    }
    let max_bytes = usize::try_from(MAX_MOD_PNG_FILE_BYTES).unwrap_or(usize::MAX);
    let mut bytes = Vec::new();
    file.take(MAX_MOD_PNG_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|err| format!("failed to read '{}': {err}", path.display()))?;
    if bytes.len() > max_bytes {
        return Err(format!(
            "PNG sprite '{}' exceeds maximum {} bytes (8 MiB)",
            path.display(),
            MAX_MOD_PNG_FILE_BYTES
        ));
    }
    decode_png_to_rgba(&bytes)
}

fn normalize_slug(code_name: &str) -> String {
    code_name.trim().to_ascii_lowercase()
}

/// Strips only the canonical `"core:"` namespace prefix.
///
/// Community mod namespaces (e.g. `"my_mod:tank"`) are preserved so they never collide with or
/// overwrite vanilla `"core:tank"` / `"tank"` entries.
fn strip_core_prefix(normalized_key: &str) -> Option<&str> {
    normalized_key.strip_prefix("core:")
}

impl UnitAtlas {
    /// Procedurally generates the complete bespoke cyberpunk unit & turret atlas (`< 100 ms`).
    #[must_use]
    pub fn generate_default() -> Self {
        let mut atlas = Self {
            pixels: vec![0_u8; (ATLAS_DIM as usize) * (ATLAS_DIM as usize) * 4],
            mips: OnceLock::new(),
            entries: Vec::with_capacity(VANILLA_CORE_UNIT_SLUGS.len()),
            by_slug: HashMap::with_capacity(128),
            next_custom_tile: u16::from(FIRST_CUSTOM_TILE),
            generation: 0,
        };

        // 1. Paint all 121 core unit & building hulls into tiles 0..121.
        let mut canvas = TileCanvas::new();
        for (idx, &slug) in VANILLA_CORE_UNIT_SLUGS.iter().enumerate() {
            let tile_idx = u8::try_from(idx).unwrap_or(0);
            let spec = vanilla_unit_spec(slug);
            canvas.clear();
            paint_vanilla_chassis(&mut canvas, slug);
            canvas.apply_cyberpunk_bevel_and_outline();
            atlas.blit_tile(tile_idx, &canvas);

            let entry_idx = atlas.entries.len();
            let mut entry = UnitSpriteEntry {
                visual_id: UnitVisualId(u16::try_from(entry_idx).unwrap_or(0)),
                code_name: slug.to_owned(),
                portrait_emblem: portrait::core_emblem(slug),
                chassis_tile: tile_idx,
                turret_tile: spec.primary_turret.map(TurretArchetype::tile_index),
                secondary_turret_tile: spec.secondary_turret.map(TurretArchetype::tile_index),
                tertiary_turret_tile: None,
                quaternary_turret_tile: None,
                extra_turret_tiles: BTreeMap::new(),
                named_mounts: false,
                building_rect: building_rect(slug),
                signature_color: spec.signature_color,
                emissive_intensity: spec.emissive_intensity,
                turret_tip_x: spec.turret_tip_x,
            };
            if let Some(slots) = core_turret_slots(slug) {
                entry.turret_tile = None;
                entry.secondary_turret_tile = None;
                for (slot_idx, slot) in slots.iter().enumerate() {
                    entry.set_turret_at(slot_idx, slot.archetype.map(TurretArchetype::tile_index));
                }
            }
            atlas.entries.push(entry);
            atlas.by_slug.insert(slug.to_owned(), entry_idx);
        }

        // Register clean canonical aliases for alternate community/wiki slugs.
        for &(alias, canonical) in &[
            ("laser_defense", "laser_defense_t1"),
            ("heavy_hover_tank", "heavy_hovertank"),
            ("experimental_land_factory", "experimental_factory"),
            ("experimental_dropship", "flying_fortress"),
            ("experimentaldropship", "flying_fortress"),
            ("turret_flamethrower", "flame_turret"),
            ("turret_artillery", "artillery_turret_t1"),
            ("turret_lightning", "lightning_turret_t1"),
            ("command", "command_center"),
            ("aircraft_carrier", "carrier"),
            ("robot_crab_water", "robot_crab"),
            ("robotcrab", "robot_crab"),
            ("robotcrabwater", "robot_crab"),
            ("mech_flying", "flying_mech"),
            ("mech_flying_landed", "flying_mech"),
            ("mech_flying_takeoff", "flying_mech"),
            ("mechflyinglanded", "flying_mech"),
            ("mechflyingtakeoff", "flying_mech"),
            ("megatank", "mega_tank"),
            ("tankdestroyer", "tank_destroyer"),
            ("supplydepot", "supply_depot"),
            ("supplydepott2", "supply_depot_t2"),
            ("wall", "wall_v"),
            ("cyber_wall", "wall_v"),
        ] {
            if let Some(&target_idx) = atlas.by_slug.get(canonical) {
                atlas.by_slug.insert(alias.to_owned(), target_idx);
            }
        }

        // 2. Paint all bespoke rotating cyberpunk weapon turrets into tiles 121..190.
        for idx in 0..TurretArchetype::COUNT {
            if let Some(arch) = TurretArchetype::from_index(idx) {
                canvas.clear();
                paint_turret_sprite(&mut canvas, arch);
                canvas.apply_cyberpunk_bevel_and_outline();
                atlas.blit_tile(arch.tile_index(), &canvas);
            }
        }

        atlas
    }

    /// Returns the monotonic generation counter of this atlas instance.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the number of distinct bespoke unit entries baked into this atlas.
    #[must_use]
    pub fn unique_unit_count(&self) -> usize {
        self.entries.len()
    }

    /// Looks up a unit sprite entry by exact `code_name` slug (case-insensitive), automatically
    /// stripping only the canonical `"core:"` namespace prefix when an exact key is absent so
    /// community mod slugs such as `"my_mod:tank"` never collide with vanilla `"core:tank"`.
    #[must_use]
    pub fn entry_by_slug(&self, code_name: &str) -> Option<&UnitSpriteEntry> {
        self.entries.get(self.entry_index(code_name)?)
    }

    fn entry_index(&self, code_name: &str) -> Option<usize> {
        let key = normalize_slug(code_name);
        self.by_slug
            .get(&key)
            .or_else(|| self.by_slug.get(strip_core_prefix(&key)?))
            .copied()
    }

    /// Resolves a [`RenderUnit`] (with optional explicit `code_name` slug or embedded
    /// [`RenderUnit::code_name`]) to its best matching [`UnitSpriteEntry`] in the atlas.
    #[must_use]
    pub fn resolve_unit(&self, code_name: Option<&str>, unit: &RenderUnit) -> &UnitSpriteEntry {
        let effective_slug = code_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let embedded = unit.code_name.trim();
                (!embedded.is_empty()).then_some(embedded)
            });

        if let Some(slug) = effective_slug {
            if let Some(entry) = self.entry_by_slug(slug) {
                return entry;
            }
            // Deterministic fallback into the bespoke roster by slug hash + archetype
            // if a modded slug was not pre-registered via `register_custom_unit`.
            let normalized = slug.rsplit_once(':').map_or(slug, |(_, tail)| tail);
            let fallback_slug = deterministic_fallback_slug(normalized, unit);
            if let Some(entry) = self.entry_by_slug(fallback_slug) {
                return entry;
            }
        }

        let inferred = infer_slug_from_render_unit(unit);
        self.entry_by_slug(inferred)
            .or_else(|| self.entries.first())
            .unwrap_or_else(|| &self.entries[0])
    }

    /// Resolves a [`ChassisShape`] (for wrecks or legacy callers) to a chassis tile index.
    #[must_use]
    pub fn resolve_chassis_tile(&self, shape: ChassisShape) -> u8 {
        self.chassis_entry(shape).map_or(0, |e| e.chassis_tile)
    }

    pub(crate) fn chassis_entry(&self, shape: ChassisShape) -> Option<&UnitSpriteEntry> {
        let slug = match shape {
            ChassisShape::Tank => "tank",
            ChassisShape::HeavyTank => "heavy_tank",
            ChassisShape::Spider => "experimental_spider",
            ChassisShape::Artillery => "artillery",
            ChassisShape::Builder => "builder",
            ChassisShape::Hovercraft => "hovertank",
            ChassisShape::NavalShip => "battleship",
            ChassisShape::Submarine => "attack_submarine",
            ChassisShape::Fighter => "interceptor",
            ChassisShape::Gunship => "gunship",
            ChassisShape::Bomber => "bomber",
            ChassisShape::Transport => "dropship",
            ChassisShape::Factory => "land_factory_t1",
            ChassisShape::Extractor => "extractor_t1",
            ChassisShape::Turret => "turret_t1",
            ChassisShape::NukeSilo => "nuke_launcher",
            ChassisShape::Experimental => "experimental_tank",
        };
        self.entry_by_slug(slug)
    }

    /// Deterministically synthesizes and registers a unique procedural cyberpunk hull + turret
    /// sprite pair for any custom community-modded unit based on its `code_name` and
    /// [`UnitVisualProto`].
    ///
    /// Returns the newly registered (or already cached) [`UnitSpriteEntry`].
    pub fn register_custom_unit(
        &mut self,
        code_name: &str,
        visual: &UnitVisualProto,
    ) -> UnitSpriteEntry {
        self.register_custom_unit_with_turret(code_name, visual, true)
    }

    fn register_custom_unit_with_turret(
        &mut self,
        code_name: &str,
        visual: &UnitVisualProto,
        has_turret: bool,
    ) -> UnitSpriteEntry {
        let key = normalize_slug(code_name);
        if let Some(idx) = self.entry_index(&key)
            && let Some(existing) = self.entries.get(idx)
        {
            return existing.clone();
        }

        let hash = fnv1a_64(key.as_bytes());
        let (chassis_tile, chassis_writable) =
            self.allocate_custom_tile_avoiding(&key, &[], CustomTileRole::Chassis);
        let mut canvas = TileCanvas::new();
        if chassis_writable {
            paint_custom_procedural_chassis(&mut canvas, hash, visual);
            canvas.apply_cyberpunk_bevel_and_outline();
            self.blit_tile(chassis_tile, &canvas);
        }

        let turret_tile = if has_turret {
            let (turret, turret_writable) = self.allocate_custom_tile_avoiding(
                &format!("{key}#turret"),
                &[chassis_tile],
                CustomTileRole::Turret,
            );
            if turret_writable {
                canvas.clear();
                paint_custom_procedural_turret(&mut canvas, hash, visual);
                canvas.apply_cyberpunk_bevel_and_outline();
                self.blit_tile(turret, &canvas);
            }
            Some(turret)
        } else {
            None
        };

        let entry_idx = self.entries.len();
        let entry = UnitSpriteEntry {
            visual_id: UnitVisualId(u16::try_from(entry_idx).unwrap_or(0)),
            code_name: key.clone(),
            portrait_emblem: "T1",
            chassis_tile,
            turret_tile,
            secondary_turret_tile: None,
            tertiary_turret_tile: None,
            quaternary_turret_tile: None,
            extra_turret_tiles: BTreeMap::new(),
            named_mounts: false,
            building_rect: None,
            signature_color: visual.neon_accent,
            emissive_intensity: visual.emissive_intensity.to_f32().clamp(0.85, 1.55),
            turret_tip_x: 0.78,
        };
        self.entries.push(entry.clone());
        self.by_slug.insert(key.clone(), entry_idx);
        if let Some((_, tail)) = key.rsplit_once(':') {
            self.by_slug.entry(tail.to_owned()).or_insert(entry_idx);
        }
        self.generation = next_atlas_generation();
        entry
    }

    fn is_tile_exclusively_owned(&self, tile: u8, owner_idx: usize) -> bool {
        if tile < FIRST_CUSTOM_TILE {
            return false;
        }
        !self.entries.iter().enumerate().any(|(idx, entry)| {
            idx != owner_idx
                && (entry.chassis_tile == tile || entry.all_turret_tiles().contains(&tile))
        })
    }

    /// Allocates a custom tile from `[FIRST_CUSTOM_TILE..MAX_ATLAS_TILES)`.
    ///
    /// Returns `(tile, true)` when a fresh unused slot is granted (safe to paint), or
    /// `(tile, false)` when the custom pool is exhausted so callers reuse an existing custom tile
    /// read-only without overwriting any live custom unit's pixels.
    fn allocate_custom_tile_avoiding(
        &mut self,
        seed_key: &str,
        avoid: &[u8],
        role: CustomTileRole,
    ) -> (u8, bool) {
        while usize::from(self.next_custom_tile) < MAX_ATLAS_TILES {
            let t = u8::try_from(self.next_custom_tile).unwrap_or(FIRST_CUSTOM_TILE);
            self.next_custom_tile = self.next_custom_tile.saturating_add(1);
            if !avoid.contains(&t) {
                return (t, true);
            }
        }
        let span = (MAX_ATLAS_TILES.saturating_sub(usize::from(FIRST_CUSTOM_TILE))).max(1);
        let mut preferred = Vec::new();
        for entry in &self.entries {
            match role {
                CustomTileRole::Chassis => {
                    let t = entry.chassis_tile;
                    if t >= FIRST_CUSTOM_TILE && !avoid.contains(&t) && !preferred.contains(&t) {
                        preferred.push(t);
                    }
                }
                CustomTileRole::Turret => {
                    for t in entry.all_turret_tiles() {
                        if t >= FIRST_CUSTOM_TILE && !avoid.contains(&t) && !preferred.contains(&t)
                        {
                            preferred.push(t);
                        }
                    }
                }
            }
        }
        let hash = fnv1a_64(seed_key.as_bytes());
        let chosen = if preferred.is_empty() {
            let span_u64 = u64::try_from(span).unwrap_or(1);
            let base_offset = usize::try_from(hash % span_u64).unwrap_or(0);
            let mut fallback = u8::try_from(usize::from(FIRST_CUSTOM_TILE) + base_offset)
                .unwrap_or(FIRST_CUSTOM_TILE);
            for step in 0..span {
                let candidate =
                    u8::try_from(usize::from(FIRST_CUSTOM_TILE) + ((base_offset + step) % span))
                        .unwrap_or(FIRST_CUSTOM_TILE);
                if !avoid.contains(&candidate) {
                    fallback = candidate;
                    break;
                }
            }
            fallback
        } else {
            let idx = usize::try_from(hash % (preferred.len() as u64)).unwrap_or(0);
            preferred[idx]
        };
        warn!(
            seed_key,
            fallback_tile = chosen,
            pool_start = FIRST_CUSTOM_TILE,
            pool_tiles = span,
            "UnitAtlas custom mod tile pool exhausted; reusing existing custom tile read-only without overwriting live units"
        );
        (chosen, false)
    }

    /// Registers (or overrides) a unit's hull sprite and optional primary turret sprite from raw
    /// `RGBA8` pixel buffers (e.g. decoded from a community mod PNG), converting them cleanly into
    /// the channel-packed cyberpunk metallic + team-neon atlas format and bumping `generation`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn register_custom_unit_rgba(
        &mut self,
        code_name: &str,
        hull_rgba: &[u8],
        hull_w: u32,
        hull_h: u32,
        turret_rgba: Option<(&[u8], u32, u32)>,
        visual: Option<&UnitVisualProto>,
    ) -> UnitSpriteEntry {
        let key = normalize_slug(code_name);
        let existing_idx = self.entry_index(&key);
        if !is_valid_rgba_buffer(hull_rgba, hull_w, hull_h) {
            warn!(
                slug = %key,
                hull_w,
                hull_h,
                buf_len = hull_rgba.len(),
                "ignoring invalid or truncated custom hull RGBA buffer"
            );
            if let Some(idx) = existing_idx
                && let Some(existing) = self.entries.get(idx)
            {
                return existing.clone();
            }
            return self.entries[0].clone();
        }

        let existing_turret_tile = existing_idx
            .and_then(|idx| self.entries.get(idx))
            .and_then(|e| e.turret_tile);
        let existing_all_turrets = existing_idx
            .and_then(|idx| self.entries.get(idx))
            .map(UnitSpriteEntry::all_turret_tiles)
            .unwrap_or_default();
        let hull_avoid = existing_all_turrets.as_slice();

        let existing_chassis_tile = existing_idx.and_then(|idx| {
            let t = self.entries.get(idx)?.chassis_tile;
            (self.is_tile_exclusively_owned(t, idx) && !hull_avoid.contains(&t)).then_some(t)
        });
        let (chassis_tile, chassis_writable) = match existing_chassis_tile {
            Some(t) => (t, true),
            None => self.allocate_custom_tile_avoiding(&key, hull_avoid, CustomTileRole::Chassis),
        };

        let mut canvas = TileCanvas::new();
        if chassis_writable {
            canvas.blit_custom_rgba(hull_rgba, hull_w, hull_h);
            canvas.apply_cyberpunk_bevel_and_outline();
            self.blit_tile(chassis_tile, &canvas);
        }

        let turret_tile = if let Some((t_rgba, tw, th)) = turret_rgba {
            if is_valid_rgba_buffer(t_rgba, tw, th) {
                let mut turret_avoid = vec![chassis_tile];
                if let Some(existing) = existing_idx.and_then(|idx| self.entries.get(idx)) {
                    for slot_idx in 1..existing.turret_slot_span() {
                        if let Some(t) = existing.turret_at(slot_idx) {
                            turret_avoid.push(t);
                        }
                    }
                }
                let reusable_turret = existing_idx.and_then(|idx| {
                    let t = existing_turret_tile?;
                    (self.is_tile_exclusively_owned(t, idx) && !turret_avoid.contains(&t))
                        .then_some(t)
                });
                let (tile, turret_writable) = match reusable_turret {
                    Some(t) => (t, true),
                    None => self.allocate_custom_tile_avoiding(
                        &format!("{key}#turret"),
                        &turret_avoid,
                        CustomTileRole::Turret,
                    ),
                };
                if turret_writable {
                    canvas.clear();
                    canvas.blit_custom_rgba(t_rgba, tw, th);
                    canvas.apply_cyberpunk_bevel_and_outline();
                    self.blit_tile(tile, &canvas);
                }
                Some(tile)
            } else {
                warn!(
                    slug = %key,
                    turret_w = tw,
                    turret_h = th,
                    buf_len = t_rgba.len(),
                    "ignoring invalid or truncated custom turret RGBA buffer"
                );
                existing_turret_tile
            }
        } else {
            existing_turret_tile
        };

        let signature_color = visual.map_or_else(
            || {
                existing_idx
                    .and_then(|idx| self.entries.get(idx))
                    .map_or(Rgba8::from_rgb(0x00, 0xF0, 0xFF), |e| e.signature_color)
            },
            |v| v.neon_accent,
        );
        let emissive_intensity = visual.map_or_else(
            || {
                existing_idx
                    .and_then(|idx| self.entries.get(idx))
                    .map_or(1.25, |e| e.emissive_intensity)
            },
            |v| v.emissive_intensity.to_f32().clamp(0.85, 1.55),
        );

        let entry = if let Some(idx) = existing_idx
            && let Some(slot) = self.entries.get_mut(idx)
        {
            slot.chassis_tile = chassis_tile;
            slot.turret_tile = turret_tile;
            slot.signature_color = signature_color;
            slot.emissive_intensity = emissive_intensity;
            let updated = slot.clone();
            self.by_slug.insert(key, idx);
            updated
        } else {
            let entry_idx = self.entries.len();
            let created = UnitSpriteEntry {
                visual_id: UnitVisualId(u16::try_from(entry_idx).unwrap_or(0)),
                code_name: key.clone(),
                portrait_emblem: "T1",
                chassis_tile,
                turret_tile,
                secondary_turret_tile: None,
                tertiary_turret_tile: None,
                quaternary_turret_tile: None,
                extra_turret_tiles: BTreeMap::new(),
                named_mounts: false,
                building_rect: None,
                signature_color,
                emissive_intensity,
                turret_tip_x: 0.78,
            };
            self.entries.push(created.clone());
            self.by_slug.insert(key.clone(), entry_idx);
            if let Some((_, tail)) = key.rsplit_once(':') {
                self.by_slug.entry(tail.to_owned()).or_insert(entry_idx);
            }
            created
        };

        self.generation = next_atlas_generation();
        entry
    }

    /// Registers or overrides the primary rotating turret sprite for an existing unit entry from
    /// raw `RGBA8` pixels. Returns the allocated turret tile index if the unit exists.
    pub fn register_custom_turret_rgba(
        &mut self,
        code_name: &str,
        turret_rgba: &[u8],
        w: u32,
        h: u32,
    ) -> Option<u8> {
        self.register_turret_at(code_name, 0, turret_rgba, w, h)
    }

    /// Registers or overrides the secondary rotating turret sprite for an existing unit entry.
    pub fn register_custom_secondary_turret_rgba(
        &mut self,
        code_name: &str,
        turret_rgba: &[u8],
        w: u32,
        h: u32,
    ) -> Option<u8> {
        self.register_turret_at(code_name, 1, turret_rgba, w, h)
    }

    fn register_turret_at(
        &mut self,
        code_name: &str,
        slot: usize,
        pixels: &[u8],
        w: u32,
        h: u32,
    ) -> Option<u8> {
        if !is_valid_rgba_buffer(pixels, w, h) {
            warn!(
                slug = %code_name,
                slot,
                w,
                h,
                buf_len = pixels.len(),
                "ignoring invalid or truncated custom turret RGBA buffer"
            );
            return None;
        }
        let index = self.entry_index(code_name)?;
        let entry = &self.entries[index];
        let mut avoid = vec![entry.chassis_tile];
        for i in 0..entry.turret_slot_span() {
            if i != slot
                && let Some(t) = entry.turret_at(i)
            {
                avoid.push(t);
            }
        }
        let reusable_tile = entry
            .turret_at(slot)
            .filter(|&t| self.is_tile_exclusively_owned(t, index) && !avoid.contains(&t));
        let (tile, writable) = match reusable_tile {
            Some(t) => (t, true),
            None => self.allocate_custom_tile_avoiding(
                &format!("{code_name}#turret{slot}"),
                &avoid,
                CustomTileRole::Turret,
            ),
        };
        if writable {
            let mut canvas = TileCanvas::new();
            canvas.blit_custom_rgba(pixels, w, h);
            canvas.apply_cyberpunk_bevel_and_outline();
            self.blit_tile(tile, &canvas);
        }
        let entry = &mut self.entries[index];
        entry.set_turret_at(slot, Some(tile));
        self.generation = next_atlas_generation();
        Some(tile)
    }

    /// Returns `true` when `code_name` resolves directly to a registered atlas entry
    /// (without falling back to a default silhouette).
    #[must_use]
    pub fn has_unit_slug(&self, code_name: &str) -> bool {
        self.entry_by_slug(code_name).is_some()
    }

    /// Composites a crisp CPU `RGBA8` (`size × size`) HUD sprite thumbnail for `code_name`.
    ///
    /// Layers the hull and all configured mounts over a pixel-aligned gunmetal frame.
    /// Only the sprite and its shadows are supersampled, keeping the emblem sharp for
    /// `egui::ColorImage::from_rgba_unmultiplied([size, size], &rgba)`.
    /// Unknown slugs render a neutral missing-art silhouette rather than an unrelated unit.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn compose_unit_thumbnail_rgba(
        &self,
        code_name: &str,
        team_rgb: [u8; 3],
        size: u32,
    ) -> Vec<u8> {
        let dim = size.clamp(1, 512) as usize;
        let mut out = vec![0_u8; dim * dim * 4];
        let Some(entry) = self.entry_by_slug(code_name) else {
            return compose_missing_portrait_rgba(team_rgb, dim);
        };

        let team_f = [
            f32::from(team_rgb[0]) / 255.0,
            f32::from(team_rgb[1]) / 255.0,
            f32::from(team_rgb[2]) / 255.0,
        ];
        let sig_arr = entry.signature_color.to_f32_array();
        let sig_f = [sig_arr[0], sig_arr[1], sig_arr[2]];
        let hull_gunmetal = [0.11_f32, 0.14, 0.20];
        let turret_gunmetal = [0.14_f32, 0.19, 0.26];
        let emissive = entry.emissive_intensity.clamp(0.90, 1.50);

        let is_building = is_building_slug(&entry.code_name);
        let hull_ang: f32 = if is_building { 0.0 } else { -0.52 };
        let turret_ang: f32 = if is_building { -0.42 } else { -0.34 };
        let (h_sin, h_cos) = hull_ang.sin_cos();

        #[allow(clippy::cast_precision_loss)]
        let inv_dim = 1.0 / (dim as f32);
        let sub_offsets: [(f32, f32); 4] = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];
        // Reserve the top-left corner for the emblem. Square buildings need more
        // headroom than angled vehicles. Apply the same translation to every mount.
        let sprite_inv_scale = match entry.code_name.as_str() {
            // The extended outriggers and wing tips span the diagonal of the tile.
            "heavy_artillery" | "flying_fortress" => 1.50_f32,
            _ => 1.34_f32,
        };
        let center_y = if is_building { 2. / 24. } else { 0. };
        let ([w, h], _) = entry.resolved_building_rect().unwrap_or(([1.; 2], [0.; 2]));
        let scale_x = sprite_inv_scale * w.max(h) / w;
        let scale_y = sprite_inv_scale * w.max(h) / h;
        let slot_span = entry.turret_slot_span();
        let core_slots = entry.core_slots();
        let mut layers = Vec::with_capacity(slot_span);
        // Paint lower-index primary mounts last so coaxial pods do not hide main barrels.
        for i in (0..slot_span).rev() {
            let Some(tile) = entry.turret_at(i) else {
                continue;
            };
            // Keep `modular_spider`'s 6 hex sockets clearly visible around its compact central hub.
            if entry.code_name == "modular_spider" {
                if i > 0 {
                    continue;
                }
                let (sin, cos) = turret_ang.sin_cos();
                layers.push((tile, 0.0, 0.0, sprite_inv_scale / 0.44, sin, cos));
                continue;
            }
            let ([x, y], size, angle) = if let Some(socket) = core_slots.and_then(|s| s.get(i)) {
                (
                    socket.offset.map(|v| v / 1.28),
                    socket.extent / 1.28,
                    hull_ang + socket.bearing,
                )
            } else if i == 0 {
                ([0., 0.], 0.90, turret_ang)
            } else {
                ([-0.24, 0.], 0.72, turret_ang)
            };
            let cx = (x * h_cos - y * h_sin) / sprite_inv_scale;
            let cy = (x * h_sin + y * h_cos) / sprite_inv_scale;
            let (sin, cos) = angle.sin_cos();
            layers.push((tile, cx, cy, sprite_inv_scale / size, sin, cos));
        }

        for py in 0..dim {
            for px in 0..dim {
                let Some(backing) =
                    portrait::backing(px, py, dim, team_f, sig_f, entry.portrait_emblem)
                else {
                    continue;
                };
                let mut rgb = [0.; 3];

                for &(ox, oy) in &sub_offsets {
                    #[allow(clippy::cast_precision_loss)]
                    let nx = ((px as f32 + ox) * inv_dim) * 2.0 - 1.0;
                    #[allow(clippy::cast_precision_loss)]
                    let ny = ((py as f32 + oy) * inv_dim) * 2.0 - 1.0 - center_y;
                    let mut col = backing;

                    // Soft directional SE hull shadow for depth pop.
                    let spx = (nx - 0.065) * scale_x;
                    let spy = (ny - 0.085) * scale_y;
                    let sh_local = [spx * h_cos + spy * h_sin, -spx * h_sin + spy * h_cos];
                    if sh_local[0].abs() <= 0.98 && sh_local[1].abs() <= 0.98 {
                        let sh_a =
                            self.sample_tile_bilinear(entry.chassis_tile, sh_local)[3] * 0.52;
                        if sh_a > 0.01 {
                            col = [
                                col[0] * (1.0 - sh_a),
                                col[1] * (1.0 - sh_a),
                                col[2] * (1.0 - sh_a),
                            ];
                        }
                    }

                    // Primary hull silhouette.
                    let hx = nx * scale_x;
                    let hy = ny * scale_y;
                    let hull_local = [hx * h_cos + hy * h_sin, -hx * h_sin + hy * h_cos];
                    if hull_local[0].abs() <= 0.99 && hull_local[1].abs() <= 0.99 {
                        let tex = self.sample_tile_bilinear(entry.chassis_tile, hull_local);
                        if tex[3] > 0.015 {
                            let shaded =
                                shade_thumb_metallic(hull_gunmetal, team_f, sig_f, tex, emissive);
                            let a = tex[3].clamp(0.0, 1.0);
                            col = [
                                col[0] * (1.0 - a) + shaded[0] * a,
                                col[1] * (1.0 - a) + shaded[1] * a,
                                col[2] * (1.0 - a) + shaded[2] * a,
                            ];
                        }
                    }

                    for &(tile, cx, cy, scale, sin, cos) in &layers {
                        let x = (nx - cx) * scale;
                        let y = (ny - cy) * scale;
                        let local = [x * cos + y * sin, -x * sin + y * cos];
                        if local[0].abs().max(local[1].abs()) > 1.1 {
                            continue;
                        }
                        let shadow = [
                            local[0] - 0.055 * cos - 0.07 * sin,
                            local[1] + 0.055 * sin - 0.07 * cos,
                        ];
                        let shade = self.sample_tile_bilinear(tile, shadow)[3] * 0.4;
                        let tex = self.sample_tile_bilinear(tile, local);
                        let metal = shade_thumb_metallic(turret_gunmetal, team_f, sig_f, tex, 1.24);
                        for k in 0..3 {
                            col[k] = col[k] * (1. - shade) * (1. - tex[3]) + metal[k] * tex[3];
                        }
                    }

                    for i in 0..3 {
                        rgb[i] += col[i] * 0.25;
                    }
                }

                let dst = (py * dim + px) * 4;
                out[dst..dst + 3].copy_from_slice(&rgb.map(f32_to_u8));
                out[dst + 3] = 255;
            }
        }

        out
    }

    /// Extracts the tight `128×128` `RGBA8` pixel buffer of a single tile for inspection/hashing.
    #[must_use]
    pub fn extract_tile_rgba(&self, tile_idx: u8) -> Vec<u8> {
        let col = u32::from(tile_idx) % TILES_PER_ROW;
        let row = u32::from(tile_idx) / TILES_PER_ROW;
        let origin_x = (col * TILE_SIZE) as usize;
        let origin_y = (row * TILE_SIZE) as usize;
        let stride = (ATLAS_DIM as usize) * 4;
        let row_bytes = (TILE_SIZE as usize) * 4;
        let mut out = Vec::with_capacity((TILE_SIZE as usize) * row_bytes);
        for y in 0..(TILE_SIZE as usize) {
            let start = (origin_y + y) * stride + origin_x * 4;
            let end = start + row_bytes;
            if let Some(slice) = self.pixels.get(start..end) {
                out.extend_from_slice(slice);
            }
        }
        out
    }

    pub(crate) fn texture(&self) -> Atlas<'_> {
        Atlas {
            dim: ATLAS_DIM,
            pixels: &self.pixels,
            mips: &self.mips,
        }
    }

    /// Bilinearly sample the original tile at normalized local coordinates in `[-1, 1]`.
    #[must_use]
    pub fn sample_tile_bilinear(&self, tile_idx: u8, local_p: [f32; 2]) -> [f32; 4] {
        self.texture().sampler(128.).sample(tile_idx, local_p)
    }

    fn blit_tile(&mut self, tile_idx: u8, canvas: &TileCanvas) {
        self.mips.take();
        let col = u32::from(tile_idx) % TILES_PER_ROW;
        let row = u32::from(tile_idx) / TILES_PER_ROW;
        let origin_x = (col * TILE_SIZE) as usize;
        let origin_y = (row * TILE_SIZE) as usize;
        let stride = (ATLAS_DIM as usize) * 4;
        let ts = TILE_SIZE as usize;

        for y in 0..ts {
            let dst_row = (origin_y + y) * stride + origin_x * 4;
            let src_row = y * ts;
            for x in 0..ts {
                let px = canvas.buf[src_row + x];
                let dst = dst_row + x * 4;
                if dst + 3 < self.pixels.len() {
                    self.pixels[dst] = f32_to_u8(px[0]);
                    self.pixels[dst + 1] = f32_to_u8(px[1]);
                    self.pixels[dst + 2] = f32_to_u8(px[2]);
                    self.pixels[dst + 3] = f32_to_u8(px[3]);
                }
            }
        }
    }
}

/// Renders a neutral dark-graphite missing-art silhouette when a unit slug is absent from
/// [`UnitAtlas`], avoiding misleading fallback to an unrelated core unit's sprite (`UI-042`).
fn compose_missing_portrait_rgba(team_rgb: [u8; 3], dim: usize) -> Vec<u8> {
    let mut out = vec![0_u8; dim * dim * 4];
    #[allow(clippy::cast_precision_loss)]
    let inv_dim = 1.0 / (dim.max(1) as f32);
    for py in 0..dim {
        for px in 0..dim {
            let idx = (py * dim + px) * 4;
            let border = px == 0 || py == 0 || px + 1 == dim || py + 1 == dim;
            let inner_border = px == 1 || py == 1 || px + 2 == dim || py + 2 == dim;
            #[allow(clippy::cast_precision_loss)]
            let nx = ((px as f32 + 0.5) * inv_dim) * 2.0 - 1.0;
            #[allow(clippy::cast_precision_loss)]
            let ny = ((py as f32 + 0.5) * inv_dim) * 2.0 - 1.0;
            let ax = nx.abs();
            let ay = ny.abs();
            if ax + ay > 1.88 {
                continue;
            }
            let mut rgb = [16_u8, 22_u8, 32_u8];
            if border {
                rgb = [76, 94, 114];
            } else if inner_border && px < dim / 4 && py < dim / 4 {
                rgb = [
                    team_rgb[0] / 2 + 40,
                    team_rgb[1] / 2 + 40,
                    team_rgb[2] / 2 + 40,
                ];
            } else {
                let diamond = (ax + ay - 0.56).abs();
                let on_diamond = diamond < 0.065;
                let on_cross = (ax < 0.045 && ay < 0.28) || (ay < 0.045 && ax < 0.28);
                let on_diag = (ax - ay).abs() < 0.035 && ax > 0.30 && ax < 0.52;
                if on_diamond {
                    rgb = [132, 150, 170];
                } else if on_cross {
                    rgb = [178, 194, 212];
                } else if on_diag {
                    rgb = [58, 72, 88];
                }
            }
            out[idx] = rgb[0];
            out[idx + 1] = rgb[1];
            out[idx + 2] = rgb[2];
            out[idx + 3] = 255;
        }
    }
    out
}

struct VanillaUnitSpec {
    primary_turret: Option<TurretArchetype>,
    secondary_turret: Option<TurretArchetype>,
    signature_color: Rgba8,
    emissive_intensity: f32,
    turret_tip_x: f32,
}

#[allow(clippy::too_many_lines)]
fn vanilla_unit_spec(slug: &str) -> VanillaUnitSpec {
    let cyan = Rgba8::from_rgb(0x00, 0xF0, 0xFF);
    let ice = Rgba8::from_rgb(0x38, 0xBD, 0xF8);
    let emerald = Rgba8::from_rgb(0x22, 0xC5, 0x5E);
    let acid = Rgba8::from_rgb(0x39, 0xFF, 0x14);
    let mint = Rgba8::from_rgb(0x00, 0xFF, 0xAA);
    let gold = Rgba8::from_rgb(0xFF, 0xB8, 0x00);
    let amber = Rgba8::from_rgb(0xF5, 0x9E, 0x0B);
    let flame = Rgba8::from_rgb(0xFF, 0x6B, 0x00);
    let crimson = Rgba8::from_rgb(0xFF, 0x2A, 0x6D);
    let nuke_red = Rgba8::from_rgb(0xFF, 0x1E, 0x56);
    let pink = Rgba8::from_rgb(0xEC, 0x48, 0x99);
    let violet = Rgba8::from_rgb(0xA8, 0x55, 0xF7);
    let ocean = Rgba8::from_rgb(0x0E, 0xA5, 0xE9);
    let teal = Rgba8::from_rgb(0x06, 0xB6, 0xD4);
    let mech_org = Rgba8::from_rgb(0xF9, 0x73, 0x16);

    let s =
        |primary_turret, secondary_turret, signature_color, emissive_intensity, turret_tip_x| {
            VanillaUnitSpec {
                primary_turret,
                secondary_turret,
                signature_color,
                emissive_intensity,
                turret_tip_x,
            }
        };

    match slug {
        // Economy
        "command_center" => s(Some(TurretArchetype::CommandPod), None, cyan, 1.25, 0.72),
        "extractor_t1" => s(None, None, acid, 1.05, 0.6),
        "extractor_t2" => s(None, None, acid, 1.20, 0.6),
        "extractor_t3" => s(None, None, mint, 1.38, 0.6),
        "extractor_reinforced" => s(None, None, ice, 1.32, 0.6),
        "extractor_overclocked" => s(None, None, crimson, 1.48, 0.6),
        "fabricator_t1" => s(None, None, gold, 1.08, 0.6),
        "fabricator_t2" => s(None, None, gold, 1.24, 0.6),
        "fabricator_t3" => s(None, None, Rgba8::from_rgb(0xFF, 0xD7, 0x00), 1.42, 0.6),
        "supply_depot" => s(None, None, gold, 1.22, 0.6),
        "supply_depot_t2" => s(None, None, Rgba8::from_rgb(0xFF, 0xD7, 0x00), 1.38, 0.6),

        // Factories
        "land_factory_t1" => s(None, None, cyan, 1.08, 0.6),
        "land_factory_t2" => s(None, None, cyan, 1.24, 0.6),
        "air_factory_t1" => s(None, None, violet, 1.08, 0.6),
        "air_factory_t2" => s(None, None, violet, 1.26, 0.6),
        "sea_factory_t1" => s(None, None, ocean, 1.08, 0.6),
        "sea_factory_t2" => s(None, None, ocean, 1.24, 0.6),
        "mech_factory_t1" => s(None, None, mech_org, 1.08, 0.6),
        "mech_factory_t2" => s(None, None, mech_org, 1.26, 0.6),
        "experimental_factory" => s(None, None, crimson, 1.45, 0.6),

        // Defenses & Support
        "turret_t1" => s(Some(TurretArchetype::SentryT1), None, cyan, 1.08, 0.78),
        "turret_t2" => s(Some(TurretArchetype::SentryT2), None, cyan, 1.22, 0.80),
        "turret_t3" => s(Some(TurretArchetype::SentryT3), None, crimson, 1.42, 0.84),
        "flame_turret" => s(Some(TurretArchetype::FlameBunker), None, flame, 1.32, 0.70),
        "artillery_turret_t1" => s(Some(TurretArchetype::ArtyTurretT1), None, amber, 1.20, 0.88),
        "artillery_turret_t2" => s(Some(TurretArchetype::ArtyTurretT2), None, amber, 1.38, 0.90),
        "lightning_turret_t1" => s(Some(TurretArchetype::LightningT1), None, ice, 1.28, 0.64),
        "lightning_turret_t2" => s(Some(TurretArchetype::LightningT2), None, ice, 1.44, 0.70),
        "aa_turret_t1" => s(Some(TurretArchetype::AaSamT1), None, pink, 1.12, 0.72),
        "aa_turret_t2" => s(None, None, pink, 1.26, 0.74),
        "aa_turret_t3" => s(None, None, crimson, 1.42, 0.78),
        "flak_turret" => s(None, None, Rgba8::from_rgb(0xF4, 0x3F, 0x5E), 1.28, 0.78),
        "laser_defense_t1" => s(Some(TurretArchetype::LaserPdT1), None, cyan, 1.25, 0.65),
        "laser_defense_t2" => s(Some(TurretArchetype::LaserPdT2), None, cyan, 1.42, 0.70),
        "repair_bay" => s(None, None, emerald, 1.30, 0.6),
        "watch_tower_t1" => s(Some(TurretArchetype::RadarDishT1), None, ice, 1.18, 0.62),
        "watch_tower_t2" => s(Some(TurretArchetype::RadarDishT2), None, ice, 1.32, 0.68),
        "nuke_launcher" => s(None, None, nuke_red, 1.48, 0.6),
        "anti_nuke_defense" => s(None, None, ice, 1.38, 0.6),
        "laboratory" => s(None, None, Rgba8::from_rgb(0xA3, 0xFF, 0x12), 1.42, 0.6),
        "wall_v" => s(None, None, ice, 1.12, 0.6),

        // Land T1
        "builder" | "helicopter" => s(None, None, emerald, 1.12, 0.6),
        "tank" => s(Some(TurretArchetype::LightTank), None, cyan, 1.10, 0.80),
        "artillery" => s(Some(TurretArchetype::MobileArty), None, amber, 1.16, 0.88),
        "basic_mech" => s(Some(TurretArchetype::MechBasic), None, mech_org, 1.12, 0.72),
        "anti_air_mech" => s(None, None, pink, 1.16, 0.74),
        "artillery_mech" => s(None, None, amber, 1.18, 0.80),
        "mobile_turret" => s(None, None, cyan, 1.26, 0.82),

        // Land T2 (multi-turret & pivot-bearing slots defined in `core_turret_slots`)
        "heavy_tank" => s(None, None, cyan, 1.22, 0.84),
        "mega_tank" => s(None, None, mech_org, 1.28, 0.86),
        "tank_destroyer" => s(
            Some(TurretArchetype::TankDestroyer),
            None,
            crimson,
            1.28,
            0.90,
        ),
        "plasma_tank" => s(Some(TurretArchetype::PlasmaTank), None, violet, 1.32, 0.78),
        "laser_tank" => s(None, None, crimson, 1.34, 0.88),
        "aa_missile_tank" => s(None, None, pink, 1.24, 0.74),
        "heavy_artillery" => s(None, None, amber, 1.34, 0.90),
        "mammoth_tank" => s(None, None, ice, 1.40, 0.86),
        "mech_engineer" => s(None, None, emerald, 1.22, 0.6),
        "minigun_mech" => s(None, None, mech_org, 1.28, 0.78),
        "tesla_mech" => s(None, None, ice, 1.38, 0.72),
        "plasma_mech" => s(None, None, violet, 1.34, 0.78),
        "heavy_anti_air_mech" => s(None, None, pink, 1.32, 0.78),
        "flame_mech" => s(None, None, flame, 1.40, 0.82),
        "flying_mech" => s(Some(TurretArchetype::FlyingMech), None, ice, 1.34, 0.84),

        // Hover & Amphibious
        "scout" => s(None, None, ice, 1.15, 0.6),
        "robot_crab" => s(Some(TurretArchetype::RobotCrab), None, mint, 1.24, 0.72),
        "hovertank" => s(Some(TurretArchetype::HoverLight), None, teal, 1.15, 0.80),
        "landing_craft" => s(None, None, ocean, 1.14, 0.6),
        "heavy_hovertank" => s(Some(TurretArchetype::HoverHeavy), None, teal, 1.26, 0.82),
        "combat_engineer" => s(None, None, emerald, 1.24, 0.72),

        // Air
        "light_gunship" => s(
            Some(TurretArchetype::LightGunship),
            None,
            violet,
            1.12,
            0.66,
        ),
        "interceptor" => s(None, None, cyan, 1.16, 0.6),
        "dropship" => s(None, None, ice, 1.14, 0.6),
        "gunship" => s(Some(TurretArchetype::GunshipNose), None, violet, 1.24, 0.70),
        "heavy_interceptor" => s(None, None, cyan, 1.28, 0.6),
        "spy_drone" | "amphibious_jet" => s(None, None, ice, 1.26, 0.6),
        "missile_airship" => s(None, None, pink, 1.28, 0.6),
        "bomber" => s(None, None, crimson, 1.32, 0.6),
        "aa_beam_gunship" => s(
            Some(TurretArchetype::BeamGunshipPrism),
            None,
            cyan,
            1.36,
            0.74,
        ),

        // Naval
        "gunboat" => s(Some(TurretArchetype::NavalGunboat), None, ocean, 1.12, 0.72),
        "underwater_probe" => s(None, None, teal, 1.16, 0.6),
        "builder_ship" => s(None, None, emerald, 1.14, 0.6),
        "attack_submarine" => s(None, None, teal, 1.18, 0.6),
        "missile_ship" => s(None, None, ocean, 1.20, 0.74),
        "battleship" => s(None, None, cyan, 1.24, 0.82),
        "heavy_aa_ship" => s(None, None, pink, 1.32, 0.76),
        "heavy_sub" => s(None, None, teal, 1.32, 0.6),
        "heavy_battleship" => s(None, None, cyan, 1.38, 0.86),
        "heavy_missile_ship" => s(None, None, crimson, 1.38, 0.78),

        // Experimentals
        "experimental_tank" => s(None, None, crimson, 1.48, 0.90),
        "shielded_hovertank" => s(
            Some(TurretArchetype::HoverShielded),
            None,
            violet,
            1.46,
            0.84,
        ),
        "experimental_spider" => s(None, None, crimson, 1.48, 0.84),
        "modular_spider" => s(
            Some(TurretArchetype::ModularSpiderCore),
            Some(TurretArchetype::SpiderSlot),
            cyan,
            1.46,
            0.82,
        ),
        "support_hovertank" => s(None, None, ice, 1.40, 0.78),
        "fire_bee" => s(None, None, flame, 1.44, 0.6),
        "flying_fortress" => s(None, None, violet, 1.46, 0.82),
        "nautilus" => s(None, None, teal, 1.44, 0.80),
        "carrier" => s(None, None, violet, 1.46, 0.76),

        "credits_crates" | "bug_generator" | "bug_generator_t2" | "bug_generator_n"
        | "bug_generator_n_t2" | "bug_extractor" | "bug_extractor_t2" => {
            s(None, None, gold, 1.25, 0.6)
        }
        "crystal_mid" => s(None, None, violet, 1.5, 0.6),
        "bug_fly" | "bug_spore" => s(None, None, mint, 1.3, 0.6),
        "ladybug" | "bug_melee_t31" => s(None, None, crimson, 1.4, 0.85),
        "bug_bee" | "bug_wasp" | "bug_pickup" => s(None, None, cyan, 1.3, 0.75),
        "bug_turret" => s(Some(TurretArchetype::LightTank), None, acid, 1.3, 0.8),
        _ if slug.starts_with("bug_") => s(None, None, acid, 1.3, 0.8),
        _ => s(Some(TurretArchetype::LightTank), None, cyan, 1.15, 0.78),
    }
}

fn paint_vanilla_chassis(c: &mut TileCanvas, slug: &str) {
    if !paint_building_chassis(c, slug)
        && !paint_land_hover_chassis(c, slug)
        && !paint_air_sea_exp_chassis(c, slug)
        && !crate::unit_sprites_bugs::paint_chassis(c, slug)
    {
        // Fallback safety net (should never trigger for any known vanilla slug).
        c.fill_rounded_rect(0.0, 0.0, 0.68, 0.44, 0.08, 0.42, 0.0, 0.0);
        c.stroke_line(-0.5, 0.32, 0.5, 0.32, 0.05, 0.0, 0.9, 0.0);
        c.stroke_line(-0.5, -0.32, 0.5, -0.32, 0.05, 0.0, 0.9, 0.0);
    }
}

#[allow(clippy::too_many_lines)]
fn infer_slug_from_render_unit(unit: &RenderUnit) -> &'static str {
    match unit.chassis_shape {
        ChassisShape::Tank => match unit.strategic_icon {
            StrategicIcon::AntiAir => "aa_missile_tank",
            StrategicIcon::Artillery => {
                if unit.tier >= 2 {
                    "heavy_artillery"
                } else {
                    "artillery"
                }
            }
            _ if unit.shield_frac > 0.05 => "plasma_tank",
            _ if unit.tier >= 3 => "laser_tank",
            _ if unit.tier == 2 => "heavy_tank",
            _ => "tank",
        },
        ChassisShape::HeavyTank => {
            if unit.tier >= 3 {
                "mammoth_tank"
            } else if unit.shield_frac > 0.05 {
                "plasma_tank"
            } else {
                "heavy_tank"
            }
        }
        ChassisShape::Spider => match unit.strategic_icon {
            StrategicIcon::Experimental => {
                if unit.shield_frac > 0.05 {
                    "modular_spider"
                } else {
                    "experimental_spider"
                }
            }
            StrategicIcon::AntiAir => {
                if unit.tier >= 2 {
                    "heavy_anti_air_mech"
                } else {
                    "anti_air_mech"
                }
            }
            StrategicIcon::Artillery => "artillery_mech",
            StrategicIcon::Builder => "mech_engineer",
            _ => match unit.tier {
                4 => "experimental_spider",
                3 => "flame_mech",
                2 => {
                    if unit.shield_frac > 0.05 {
                        "minigun_mech"
                    } else {
                        "plasma_mech"
                    }
                }
                _ => "basic_mech",
            },
        },
        ChassisShape::Artillery => {
            if unit.tier >= 2 {
                "heavy_artillery"
            } else {
                "artillery"
            }
        }
        ChassisShape::Builder => match unit.domain {
            MoveDomain::Hover | MoveDomain::Amphibious => "combat_engineer",
            MoveDomain::Naval => "builder_ship",
            _ if unit.tier >= 2 => "mech_engineer",
            _ => "builder",
        },
        ChassisShape::Hovercraft => match unit.strategic_icon {
            StrategicIcon::Infantry => "scout",
            StrategicIcon::Builder => "combat_engineer",
            StrategicIcon::Experimental => "shielded_hovertank",
            _ if unit.tier >= 3 => "shielded_hovertank",
            _ if unit.tier == 2 => "heavy_hovertank",
            _ => "hovertank",
        },
        ChassisShape::NavalShip => match unit.strategic_icon {
            StrategicIcon::AntiAir => "heavy_aa_ship",
            StrategicIcon::Builder => "builder_ship",
            StrategicIcon::Experimental => "carrier",
            _ if unit.tier >= 3 => "heavy_battleship",
            _ if unit.tier == 2 => "battleship",
            _ => "gunboat",
        },
        ChassisShape::Submarine => {
            if unit.tier >= 3 {
                "heavy_sub"
            } else if unit.tier == 2 {
                "attack_submarine"
            } else {
                "underwater_probe"
            }
        }
        ChassisShape::Fighter => match unit.strategic_icon {
            StrategicIcon::AirBomber => "bomber",
            _ if unit.shield_frac > 0.05 || unit.tier >= 2 => "heavy_interceptor",
            _ => "interceptor",
        },
        ChassisShape::Gunship => match unit.strategic_icon {
            StrategicIcon::AntiAir => "aa_beam_gunship",
            StrategicIcon::AirBomber => "missile_airship",
            _ if unit.tier >= 2 => "gunship",
            _ => "light_gunship",
        },
        ChassisShape::Bomber => "bomber",
        ChassisShape::Transport => {
            if unit.domain == MoveDomain::Air {
                if unit.tier >= 3 {
                    "flying_fortress"
                } else {
                    "dropship"
                }
            } else {
                "landing_craft"
            }
        }
        ChassisShape::Factory => match unit.strategic_icon {
            StrategicIcon::Resource => match unit.tier {
                3.. => "fabricator_t3",
                2 => "fabricator_t2",
                _ => "fabricator_t1",
            },
            StrategicIcon::Defense => "command_center",
            _ => match unit.domain {
                MoveDomain::Naval => {
                    if unit.tier >= 2 {
                        "sea_factory_t2"
                    } else {
                        "sea_factory_t1"
                    }
                }
                _ if unit.tier >= 4 => "experimental_factory",
                _ if unit.tier >= 2 => "land_factory_t2",
                _ => "land_factory_t1",
            },
        },
        ChassisShape::Extractor => match unit.tier {
            4 => "extractor_overclocked",
            3 => {
                if unit.shield_frac > 0.05 {
                    "extractor_reinforced"
                } else {
                    "extractor_t3"
                }
            }
            2 => "extractor_t2",
            _ => "extractor_t1",
        },
        ChassisShape::Turret => match unit.strategic_icon {
            StrategicIcon::AntiAir => match unit.tier {
                3.. => "aa_turret_t3",
                2 => "aa_turret_t2",
                _ => "aa_turret_t1",
            },
            StrategicIcon::Artillery => {
                if unit.tier >= 3 {
                    "artillery_turret_t2"
                } else {
                    "artillery_turret_t1"
                }
            }
            _ => match unit.tier {
                3.. => "turret_t3",
                2 => "turret_t2",
                _ => "turret_t1",
            },
        },
        ChassisShape::NukeSilo => {
            if unit.shield_frac > 0.05 || unit.tier <= 2 {
                "anti_nuke_defense"
            } else {
                "nuke_launcher"
            }
        }
        ChassisShape::Experimental => match unit.domain {
            MoveDomain::Air => "flying_fortress",
            MoveDomain::Naval => "carrier",
            MoveDomain::Amphibious => "nautilus",
            MoveDomain::Hover => "shielded_hovertank",
            MoveDomain::Land => "experimental_tank",
        },
    }
}

fn deterministic_fallback_slug(slug: &str, unit: &RenderUnit) -> &'static str {
    let h = fnv1a_64(slug.as_bytes());
    let pool: &[&str] = match unit.domain {
        MoveDomain::Air => &[
            "interceptor",
            "gunship",
            "heavy_interceptor",
            "amphibious_jet",
            "bomber",
            "aa_beam_gunship",
            "fire_bee",
        ],
        MoveDomain::Naval => &[
            "gunboat",
            "missile_ship",
            "battleship",
            "heavy_aa_ship",
            "heavy_battleship",
            "heavy_missile_ship",
        ],
        MoveDomain::Hover | MoveDomain::Amphibious => &[
            "hovertank",
            "heavy_hovertank",
            "shielded_hovertank",
            "support_hovertank",
            "nautilus",
        ],
        MoveDomain::Land => &[
            "tank",
            "heavy_tank",
            "plasma_tank",
            "laser_tank",
            "mammoth_tank",
            "basic_mech",
            "minigun_mech",
            "tesla_mech",
            "plasma_mech",
            "flame_mech",
        ],
    };
    let pool_len = u64::try_from(pool.len()).unwrap_or(1);
    let idx = usize::try_from(h % pool_len).unwrap_or(0);
    pool[idx]
}

/// Deterministic FNV-1a 64-bit hash used for procedural custom modded unit generation.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[allow(clippy::too_many_lines)]
fn paint_custom_procedural_chassis(c: &mut TileCanvas, hash: u64, visual: &UnitVisualProto) {
    let h1 = f32::from(u8::try_from((hash >> 8) & 0xFF).unwrap_or(0)) / 255.0;
    let h2 = f32::from(u8::try_from((hash >> 16) & 0xFF).unwrap_or(0)) / 255.0;
    let h3 = f32::from(u8::try_from((hash >> 24) & 0xFF).unwrap_or(0)) / 255.0;
    let variant = u8::try_from(hash & 3).unwrap_or(0);

    match visual.silhouette {
        ChassisSilhouette::TrackedHull
        | ChassisSilhouette::HeavyTrackedHull
        | ChassisSilhouette::WheeledChassis => {
            let len = 0.66 + h1 * 0.18;
            let wid = 0.40 + h2 * 0.16;
            c.draw_treads(-len, len, wid + 0.12, 0.13, 7 + usize::from(variant));
            c.draw_treads(-len, len, -(wid + 0.12), 0.13, 7 + usize::from(variant));
            c.draw_armor_plate(0.0, 0.0, len * 0.94, wid, 0.08, 0.44);
            c.draw_armor_plate(0.08, 0.0, len * 0.56, wid * 0.64, 0.06, 0.64);
            // Unique prow bevels & twin conduits keyed by hash
            c.fill_trapezoid(len * 0.72, len * 1.04, wid * 0.85, wid * 0.48, 0.55);
            c.stroke_line(
                -len * 0.72,
                wid * 0.78,
                len * 0.68,
                wid * 0.78,
                0.045,
                0.0,
                0.92,
                0.0,
            );
            c.stroke_line(
                -len * 0.72,
                -wid * 0.78,
                len * 0.68,
                -wid * 0.78,
                0.045,
                0.0,
                0.92,
                0.0,
            );
            c.draw_reactor_core(-len * 0.55, 0.0, 0.10 + h3 * 0.06, true);
        }
        ChassisSilhouette::HoverSkirt => {
            let rx = 0.70 + h1 * 0.16;
            let ry = 0.56 + h2 * 0.14;
            c.fill_oct(0.0, 0.0, rx, ry, 0.36, 0.0, 0.0);
            c.stroke_oct_ring(0.0, 0.0, rx * 0.92, ry * 0.92, 0.055, 0.88, 0.35);
            c.draw_armor_plate(0.04, 0.0, rx * 0.62, ry * 0.56, 0.08, 0.62);
            c.draw_reactor_core(-rx * 0.42, 0.0, 0.11 + h3 * 0.05, true);
        }
        ChassisSilhouette::WalkerMech => {
            let legs = if variant >= 2 { 4 } else { 2 };
            if legs == 4 {
                for &sx in &[-1.0_f32, 1.0] {
                    for &sy in &[-1.0_f32, 1.0] {
                        c.draw_mech_leg(
                            [sx * 0.24, sy * 0.24],
                            [sx * 0.54, sy * 0.54],
                            [sx * 0.78, sy * 0.74],
                            0.085,
                            true,
                        );
                    }
                }
            } else {
                for &sy in &[-1.0_f32, 1.0] {
                    c.draw_mech_leg(
                        [-0.08, sy * 0.28],
                        [0.18, sy * 0.58],
                        [0.44, sy * 0.46],
                        0.10,
                        true,
                    );
                }
            }
            c.fill_hex(0.0, 0.0, 0.46 + h1 * 0.10, 0.48, 0.0, 0.0);
            c.fill_hex(0.04, 0.0, 0.30 + h2 * 0.06, 0.70, 0.0, 0.0);
            c.draw_reactor_core(0.02, 0.0, 0.12 + h3 * 0.04, true);
        }
        ChassisSilhouette::GunshipRotor | ChassisSilhouette::StealthJet => {
            let span = 0.70 + h1 * 0.20;
            let sweep = -0.35 - h2 * 0.28;
            c.draw_wing_panel(
                [0.48, 0.12],
                [sweep, span],
                [sweep - 0.24, span * 0.78],
                [-0.46, 0.14],
                0.46,
            );
            c.draw_wing_panel(
                [0.48, -0.12],
                [sweep, -span],
                [sweep - 0.24, -span * 0.78],
                [-0.46, -0.14],
                0.46,
            );
            c.draw_armor_plate(0.08, 0.0, 0.76, 0.18 + h3 * 0.06, 0.09, 0.64);
            c.fill_rounded_rect(0.42, 0.0, 0.18, 0.08, 0.04, 0.25, 0.92, 0.45);
            if visual.silhouette == ChassisSilhouette::GunshipRotor {
                c.draw_thruster_duct(0.0, 0.54, 0.20, true);
                c.draw_thruster_duct(0.0, -0.54, 0.20, true);
            }
        }
        ChassisSilhouette::NavalDestroyer | ChassisSilhouette::Submersible => {
            let beam = 0.26 + h1 * 0.14;
            c.fill_trapezoid(-0.88, 0.90, beam, 0.06, 0.44);
            c.draw_armor_plate(-0.08, 0.0, 0.50, beam * 0.65, 0.05, 0.64);
            c.stroke_line(-0.76, beam * 0.72, 0.66, beam * 0.25, 0.04, 0.0, 0.88, 0.0);
            c.stroke_line(
                -0.76,
                -beam * 0.72,
                0.66,
                -beam * 0.25,
                0.04,
                0.0,
                0.88,
                0.0,
            );
            c.draw_reactor_core(-0.52, 0.0, 0.10 + h2 * 0.05, true);
        }
        ChassisSilhouette::HexBastion
        | ChassisSilhouette::SpireTower
        | ChassisSilhouette::OrbitalSilo
        | ChassisSilhouette::ExperimentalTitan => {
            let r = 0.78 + h1 * 0.12;
            if variant.is_multiple_of(2) {
                c.fill_oct(0.0, 0.0, r, r, 0.42, 0.0, 0.0);
                c.stroke_oct_ring(0.0, 0.0, r * 0.80, r * 0.80, 0.05, 0.85, 0.0);
            } else {
                c.fill_hex(0.0, 0.0, r, 0.42, 0.0, 0.0);
                c.stroke_circle(0.0, 0.0, r * 0.62, 0.055, 0.0, 0.85, 0.0);
            }
            c.draw_armor_plate(0.0, 0.0, r * 0.52, r * 0.52, 0.08, 0.64);
            c.draw_reactor_core(0.0, 0.0, 0.18 + h2 * 0.08, true);
        }
    }
}

fn paint_custom_procedural_turret(c: &mut TileCanvas, hash: u64, _visual: &UnitVisualProto) {
    let barrels = 1 + usize::try_from((hash >> 4) % 3).unwrap_or(0);
    let len_byte = u8::try_from((hash >> 12) & 0x3F).unwrap_or(0);
    let barrel_len = 0.58 + (f32::from(len_byte) / 63.0) * 0.26;
    c.fill_hex(-0.08, 0.0, 0.34, 0.62, 0.0, 0.0);
    c.fill_hex(-0.08, 0.0, 0.22, 0.78, 0.0, 0.0);
    c.stroke_circle(-0.08, 0.0, 0.28, 0.04, 0.0, 0.85, 0.0);

    match barrels {
        1 => {
            c.fill_rounded_rect(
                0.08 + barrel_len * 0.5,
                0.0,
                barrel_len * 0.5,
                0.09,
                0.03,
                0.72,
                0.0,
                0.0,
            );
            c.stroke_line(0.14, 0.0, 0.04 + barrel_len, 0.0, 0.04, 0.0, 0.90, 0.80);
        }
        2 => {
            for &sy in &[-0.14_f32, 0.14] {
                c.fill_rounded_rect(
                    0.08 + barrel_len * 0.5,
                    sy,
                    barrel_len * 0.5,
                    0.065,
                    0.025,
                    0.72,
                    0.0,
                    0.0,
                );
                c.stroke_line(0.14, sy, 0.04 + barrel_len, sy, 0.032, 0.0, 0.88, 0.75);
            }
        }
        _ => {
            for &sy in &[-0.18_f32, 0.0, 0.18] {
                c.fill_rounded_rect(
                    0.08 + barrel_len * 0.48,
                    sy,
                    barrel_len * 0.48,
                    0.055,
                    0.02,
                    0.72,
                    0.0,
                    0.0,
                );
                c.stroke_line(
                    0.14,
                    sy,
                    0.04 + barrel_len * 0.94,
                    sy,
                    0.028,
                    0.0,
                    0.88,
                    0.80,
                );
            }
        }
    }
}

/// Fast bounding-box-clipped `128×128` 4-channel procedural cyberpunk sprite canvas.
///
/// Local drawing coordinates span `[-1.0, 1.0]` on both axes with `+X` pointing forward
/// (right) and `+Y` pointing down, mapped inside a `2 px` transparent guard margin (`[2..126]`).
#[derive(Debug)]
pub struct TileCanvas {
    pub(crate) buf: Vec<[f32; 4]>,
}

impl Default for TileCanvas {
    fn default() -> Self {
        Self::new()
    }
}

impl TileCanvas {
    /// Allocates an empty `128×128` canvas.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: vec![[0.0_f32; 4]; (TILE_SIZE as usize) * (TILE_SIZE as usize)],
        }
    }

    /// Clears all pixels to transparent zero.
    pub fn clear(&mut self) {
        self.buf.fill([0.0_f32; 4]);
    }

    /// Resamples an arbitrary-resolution `RGBA8` sprite (`w × h`) cleanly into `[3..125]` of this
    /// `128×128` tile canvas, encoding metallic luminance (`R`), vibrant team-neon mask (`G`),
    /// subtle signature accent (`B`), and anti-aliased alpha coverage (`A`).
    #[allow(clippy::too_many_lines)]
    pub fn blit_custom_rgba(&mut self, rgba: &[u8], width: u32, height: u32) {
        self.clear();
        if !is_valid_rgba_buffer(rgba, width, height) {
            return;
        }
        let ts = TILE_SIZE as usize;
        let inner_min = 4_usize;
        let inner_max = ts - 4;
        let inner_span = inner_max - inner_min;

        // Pre-filter high-resolution mod PNGs (`> 2x` tile span) via premultiplied 2×2 box
        // halving so thin barrels and stripes never alias away during final bilinear sampling.
        let mut owned_buf: Vec<u8> = Vec::new();
        let mut src_w = width;
        let mut src_h = height;
        let box_limit = u32::try_from(inner_span * 2).unwrap_or(240);
        while src_w > box_limit || src_h > box_limit {
            let cur_slice: &[u8] = if owned_buf.is_empty() {
                rgba
            } else {
                &owned_buf
            };
            let next_w = src_w.div_ceil(2).max(1);
            let next_h = src_h.div_ceil(2).max(1);
            let mut next_buf = vec![0_u8; (next_w as usize) * (next_h as usize) * 4];
            for ny in 0..(next_h as usize) {
                for nx in 0..(next_w as usize) {
                    let mut sum_rgb = [0_u32; 3];
                    let mut sum_a = 0_u32;
                    let mut samples = 0_u32;
                    for dy in 0..2_usize {
                        let sy = ny * 2 + dy;
                        if sy >= src_h as usize {
                            continue;
                        }
                        for dx in 0..2_usize {
                            let sx = nx * 2 + dx;
                            if sx >= src_w as usize {
                                continue;
                            }
                            let off = (sy * (src_w as usize) + sx) * 4;
                            let a = u32::from(cur_slice[off + 3]);
                            sum_a += a;
                            sum_rgb[0] += u32::from(cur_slice[off]) * a;
                            sum_rgb[1] += u32::from(cur_slice[off + 1]) * a;
                            sum_rgb[2] += u32::from(cur_slice[off + 2]) * a;
                            samples += 1;
                        }
                    }
                    let dst_off = (ny * (next_w as usize) + nx) * 4;
                    if sum_a > 0 && samples > 0 {
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            next_buf[dst_off] = ((sum_rgb[0] + sum_a / 2) / sum_a).min(255) as u8;
                            next_buf[dst_off + 1] =
                                ((sum_rgb[1] + sum_a / 2) / sum_a).min(255) as u8;
                            next_buf[dst_off + 2] =
                                ((sum_rgb[2] + sum_a / 2) / sum_a).min(255) as u8;
                            next_buf[dst_off + 3] =
                                ((sum_a + samples / 2) / samples).min(255) as u8;
                        }
                    }
                }
            }
            owned_buf = next_buf;
            src_w = next_w;
            src_h = next_h;
        }
        let src_rgba: &[u8] = if owned_buf.is_empty() {
            rgba
        } else {
            &owned_buf
        };

        #[allow(clippy::cast_precision_loss)]
        let wf = src_w as f32;
        #[allow(clippy::cast_precision_loss)]
        let hf = src_h as f32;
        let max_dim = wf.max(hf).max(1.0);
        let scale_x = wf / max_dim;
        let scale_y = hf / max_dim;

        let read_src = |ix: i32, iy: i32| -> [f32; 4] {
            let max_x = i32::try_from(src_w.saturating_sub(1)).unwrap_or(0);
            let max_y = i32::try_from(src_h.saturating_sub(1)).unwrap_or(0);
            let cx = u32::try_from(ix.clamp(0, max_x)).unwrap_or(0) as usize;
            let cy = u32::try_from(iy.clamp(0, max_y)).unwrap_or(0) as usize;
            let off = (cy * (src_w as usize) + cx) * 4;
            [
                f32::from(src_rgba.get(off).copied().unwrap_or(0)) / 255.0,
                f32::from(src_rgba.get(off + 1).copied().unwrap_or(0)) / 255.0,
                f32::from(src_rgba.get(off + 2).copied().unwrap_or(0)) / 255.0,
                f32::from(src_rgba.get(off + 3).copied().unwrap_or(0)) / 255.0,
            ]
        };

        for py in inner_min..inner_max {
            #[allow(clippy::cast_precision_loss)]
            let nv = ((py - inner_min) as f32 + 0.5) / (inner_span as f32);
            let v_centered = (nv - 0.5) / scale_y + 0.5;
            if !(0.0..=1.0).contains(&v_centered) {
                continue;
            }
            let sy = v_centered * hf - 0.5;
            #[allow(clippy::cast_possible_truncation)]
            let y0 = sy.floor() as i32;
            #[allow(clippy::cast_precision_loss)]
            let ty = (sy - y0 as f32).clamp(0.0, 1.0);

            for px in inner_min..inner_max {
                #[allow(clippy::cast_precision_loss)]
                let nu = ((px - inner_min) as f32 + 0.5) / (inner_span as f32);
                let u_centered = (nu - 0.5) / scale_x + 0.5;
                if !(0.0..=1.0).contains(&u_centered) {
                    continue;
                }
                let sx = u_centered * wf - 0.5;
                #[allow(clippy::cast_possible_truncation)]
                let x0 = sx.floor() as i32;
                #[allow(clippy::cast_precision_loss)]
                let tx = (sx - x0 as f32).clamp(0.0, 1.0);

                let c00 = read_src(x0, y0);
                let c10 = read_src(x0 + 1, y0);
                let c01 = read_src(x0, y0 + 1);
                let c11 = read_src(x0 + 1, y0 + 1);

                // Premultiplied alpha bilinear interpolation avoids dark RGB fringes.
                let mut premul = [0.0_f32; 4];
                for ch in 0..3 {
                    let top = c00[ch] * c00[3] + (c10[ch] * c10[3] - c00[ch] * c00[3]) * tx;
                    let bot = c01[ch] * c01[3] + (c11[ch] * c11[3] - c01[ch] * c01[3]) * tx;
                    premul[ch] = top + (bot - top) * ty;
                }
                let top_a = c00[3] + (c10[3] - c00[3]) * tx;
                let bot_a = c01[3] + (c11[3] - c01[3]) * tx;
                let alpha = (top_a + (bot_a - top_a) * ty).clamp(0.0, 1.0);
                if alpha <= 0.01 {
                    continue;
                }

                let red = (premul[0] / alpha).clamp(0.0, 1.0);
                let grn = (premul[1] / alpha).clamp(0.0, 1.0);
                let blu = (premul[2] / alpha).clamp(0.0, 1.0);

                let max_c = red.max(grn).max(blu);
                let min_c = red.min(grn).min(blu);
                let sat = if max_c > 1e-4 {
                    (max_c - min_c) / max_c
                } else {
                    0.0
                };
                let luma = 0.2126 * red + 0.7152 * grn + 0.0722 * blu;
                let metal = (luma.powf(0.62) * 0.94 + 0.08).clamp(0.08, 0.96);

                let (team_mask, sig_mask) = if sat >= 0.45 && max_c >= 0.42 {
                    let neon = ((sat - 0.35) / 0.55).clamp(0.0, 1.0)
                        * ((max_c - 0.30) / 0.60).clamp(0.0, 1.0);
                    ((neon * 0.96).clamp(0.0, 1.0), (neon * 0.28).clamp(0.0, 1.0))
                } else {
                    (0.0, 0.0)
                };

                self.buf[py * ts + px] = [metal, team_mask, sig_mask, alpha];
            }
        }
    }

    #[inline]
    fn to_px(v: f32) -> f32 {
        // Map [-1.0, 1.0] -> [3.0, 125.0] keeping a strict 2px+ transparent border around every tile.
        64.0 + v * 60.0
    }

    #[inline]
    fn from_px(p: usize) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        {
            ((p as f32 + 0.5) - 64.0) / 60.0
        }
    }

    #[inline]
    fn bbox(min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> (usize, usize, usize, usize) {
        let pad = 2.0_f32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let x0 = (Self::to_px(min_x) - pad).floor().clamp(2.0, 125.0) as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let x1 = (Self::to_px(max_x) + pad).ceil().clamp(2.0, 126.0) as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let y0 = (Self::to_px(min_y) - pad).floor().clamp(2.0, 125.0) as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let y1 = (Self::to_px(max_y) + pad).ceil().clamp(2.0, 126.0) as usize;
        (x0, y0, x1, y1)
    }

    #[inline]
    fn blend_at(&mut self, px: usize, py: usize, metal: f32, team: f32, sig: f32, cov: f32) {
        if cov <= 0.002 {
            return;
        }
        let idx = py * (TILE_SIZE as usize) + px;
        let dst = &mut self.buf[idx];
        let a = cov.clamp(0.0, 1.0);
        if metal >= 0.0 {
            dst[0] = dst[0] * (1.0 - a) + metal * a;
        }
        if team > 0.0 {
            dst[1] = dst[1].max(team * a);
        } else if metal >= 0.0 {
            // Solid armor occludes underlying neon traces.
            dst[1] *= 1.0 - a * 0.85;
        }
        if sig > 0.0 {
            dst[2] = dst[2].max(sig * a);
        } else if metal >= 0.0 {
            dst[2] *= 1.0 - a * 0.85;
        }
        dst[3] = (dst[3] + a * (1.0 - dst[3])).clamp(0.0, 1.0);
    }

    /// Paints an emissive-only overlay (preserves underlying metal & only boosts neon/alpha).
    #[inline]
    fn glow_at(&mut self, px: usize, py: usize, team: f32, sig: f32, strength: f32) {
        if strength <= 0.002 {
            return;
        }
        let idx = py * (TILE_SIZE as usize) + px;
        let dst = &mut self.buf[idx];
        let s = strength.clamp(0.0, 1.0);
        dst[1] = (dst[1] + team * s).clamp(0.0, 1.0);
        dst[2] = (dst[2] + sig * s).clamp(0.0, 1.0);
        dst[3] = dst[3].max(s * 0.92);
    }

    /// Draws an anti-aliased filled rounded rectangle centered at `(cx, cy)`.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_rounded_rect(
        &mut self,
        cx: f32,
        cy: f32,
        hx: f32,
        hy: f32,
        radius: f32,
        metal: f32,
        team: f32,
        sig: f32,
    ) {
        let r = radius.min(hx.min(hy));
        let (x0, y0, x1, y1) = Self::bbox(cx - hx, cy - hy, cx + hx, cy + hy);
        let aa = 0.024_f32;
        for py in y0..y1 {
            let y = Self::from_px(py) - cy;
            for px in x0..x1 {
                let x = Self::from_px(px) - cx;
                let qx = x.abs() - (hx - r);
                let qy = y.abs() - (hy - r);
                let d = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r;
                let cov = smoothstep(aa, -aa, d);
                if cov > 0.002 {
                    self.blend_at(px, py, metal, team, sig, cov);
                }
            }
        }
    }

    /// Draws a beveled raised titanium armor plate with subtle dark recessed border.
    pub fn draw_armor_plate(&mut self, cx: f32, cy: f32, hx: f32, hy: f32, radius: f32, luma: f32) {
        // Dark seam lip
        self.fill_rounded_rect(
            cx,
            cy,
            hx + 0.022,
            hy + 0.022,
            radius + 0.015,
            (luma * 0.24).clamp(0.05, 0.25),
            0.0,
            0.0,
        );
        // Main plate
        self.fill_rounded_rect(cx, cy, hx, hy, radius, luma, 0.0, 0.0);
        // Inner specular highlight strip along top-left
        if hx > 0.14 && hy > 0.12 {
            self.fill_rounded_rect(
                cx - hx * 0.08,
                cy - hy * 0.08,
                hx * 0.78,
                hy * 0.74,
                radius * 0.65,
                (luma + 0.10).min(0.92),
                0.0,
                0.0,
            );
        }
    }

    /// Draws a filled anti-aliased circle centered at `(cx, cy)`.
    pub fn fill_circle(&mut self, cx: f32, cy: f32, r: f32, metal: f32, team: f32, sig: f32) {
        let (x0, y0, x1, y1) = Self::bbox(cx - r, cy - r, cx + r, cy + r);
        let aa = 0.024_f32;
        for py in y0..y1 {
            let y = Self::from_px(py) - cy;
            for px in x0..x1 {
                let x = Self::from_px(px) - cx;
                let d = x.hypot(y) - r;
                let cov = smoothstep(aa, -aa, d);
                if cov > 0.002 {
                    self.blend_at(px, py, metal, team, sig, cov);
                }
            }
        }
    }

    /// Draws an anti-aliased glowing or metallic circular ring.
    #[allow(clippy::too_many_arguments)]
    pub fn stroke_circle(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        half_w: f32,
        metal: f32,
        team: f32,
        sig: f32,
    ) {
        let outer = r + half_w;
        let (x0, y0, x1, y1) = Self::bbox(cx - outer, cy - outer, cx + outer, cy + outer);
        let aa = 0.024_f32;
        for py in y0..y1 {
            let y = Self::from_px(py) - cy;
            for px in x0..x1 {
                let x = Self::from_px(px) - cx;
                let d = (x.hypot(y) - r).abs() - half_w;
                let cov = smoothstep(aa, -aa, d);
                if cov > 0.002 {
                    if metal > 0.0 {
                        self.blend_at(px, py, metal, team, sig, cov);
                    } else {
                        self.glow_at(px, py, team, sig, cov);
                    }
                }
            }
        }
    }

    /// Draws an anti-aliased line capsule between `(x0, y0)` and `(x1, y1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn stroke_line(
        &mut self,
        ax: f32,
        ay: f32,
        bx: f32,
        by: f32,
        half_w: f32,
        metal: f32,
        team: f32,
        sig: f32,
    ) {
        let min_x = ax.min(bx) - half_w;
        let max_x = ax.max(bx) + half_w;
        let min_y = ay.min(by) - half_w;
        let max_y = ay.max(by) + half_w;
        let (x0, y0, x1, y1) = Self::bbox(min_x, min_y, max_x, max_y);
        let dx = bx - ax;
        let dy = by - ay;
        let len_sq = (dx * dx + dy * dy).max(1e-6);
        let aa = 0.024_f32;

        for py in y0..y1 {
            let y = Self::from_px(py);
            for px in x0..x1 {
                let x = Self::from_px(px);
                let t = (((x - ax) * dx + (y - ay) * dy) / len_sq).clamp(0.0, 1.0);
                let d = (x - (ax + dx * t)).hypot(y - (ay + dy * t)) - half_w;
                let cov = smoothstep(aa, -aa, d);
                if cov > 0.002 {
                    if metal > 0.0 {
                        self.blend_at(px, py, metal, team, sig, cov);
                    } else {
                        self.glow_at(px, py, team, sig, cov);
                    }
                }
            }
        }
    }

    /// Draws an anti-aliased regular hexagon centered at `(cx, cy)`.
    pub fn fill_hex(&mut self, cx: f32, cy: f32, r: f32, metal: f32, team: f32, sig: f32) {
        let (x0, y0, x1, y1) =
            Self::bbox(cx - r * 1.18, cy - r * 1.18, cx + r * 1.18, cy + r * 1.18);
        let aa = 0.024_f32;
        for py in y0..y1 {
            let y = Self::from_px(py) - cy;
            for px in x0..x1 {
                let x = Self::from_px(px) - cx;
                let d = sd_hex_local(x, y, r);
                let cov = smoothstep(aa, -aa, d);
                if cov > 0.002 {
                    self.blend_at(px, py, metal, team, sig, cov);
                }
            }
        }
    }

    /// Draws an anti-aliased chamfered octagon centered at `(cx, cy)` with half-extents `(rx, ry)`.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_oct(
        &mut self,
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
        metal: f32,
        team: f32,
        sig: f32,
    ) {
        let (x0, y0, x1, y1) = Self::bbox(cx - rx, cy - ry, cx + rx, cy + ry);
        let aa = 0.024_f32;
        for py in y0..y1 {
            let y = (Self::from_px(py) - cy) / ry.max(0.05);
            for px in x0..x1 {
                let x = (Self::from_px(px) - cx) / rx.max(0.05);
                let d = sd_oct_unit(x, y) * rx.min(ry);
                let cov = smoothstep(aa, -aa, d);
                if cov > 0.002 {
                    self.blend_at(px, py, metal, team, sig, cov);
                }
            }
        }
    }

    /// Draws an emissive neon octagonal perimeter ring.
    #[allow(clippy::too_many_arguments)]
    pub fn stroke_oct_ring(
        &mut self,
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
        half_w: f32,
        team: f32,
        sig: f32,
    ) {
        let (x0, y0, x1, y1) = Self::bbox(
            cx - rx - half_w,
            cy - ry - half_w,
            cx + rx + half_w,
            cy + ry + half_w,
        );
        let aa = 0.024_f32;
        for py in y0..y1 {
            let y = (Self::from_px(py) - cy) / ry.max(0.05);
            for px in x0..x1 {
                let x = (Self::from_px(px) - cx) / rx.max(0.05);
                let d = (sd_oct_unit(x, y) * rx.min(ry)).abs() - half_w;
                let cov = smoothstep(aa, -aa, d);
                if cov > 0.002 {
                    self.glow_at(px, py, team, sig, cov);
                }
            }
        }
    }

    /// Draws a symmetric horizontal trapezoid spanning `x0..=x1` with half-widths `hy0` at `x0` and `hy1` at `x1`.
    pub fn fill_trapezoid(&mut self, x0: f32, x1: f32, hy0: f32, hy1: f32, metal: f32) {
        let min_x = x0.min(x1);
        let max_x = x0.max(x1);
        let max_y = hy0.max(hy1);
        let (bx0, by0, bx1, by1) = Self::bbox(min_x, -max_y, max_x, max_y);
        let span = (x1 - x0).max(1e-4);
        let aa = 0.024_f32;
        for py in by0..by1 {
            let y = Self::from_px(py);
            for px in bx0..bx1 {
                let x = Self::from_px(px);
                let t = ((x - x0) / span).clamp(0.0, 1.0);
                let hy = hy0 + (hy1 - hy0) * t;
                let dx = (min_x - x).max(x - max_x);
                let dy = y.abs() - hy;
                let d = dx.max(dy);
                let cov = smoothstep(aa, -aa, d);
                if cov > 0.002 {
                    self.blend_at(px, py, metal, 0.0, 0.0, cov);
                }
            }
        }
    }

    /// Draws a filled convex quadrilateral (4 vertices in clockwise or counter-clockwise order).
    #[allow(clippy::too_many_arguments)]
    pub fn fill_quad(
        &mut self,
        p0: [f32; 2],
        p1: [f32; 2],
        p2: [f32; 2],
        p3: [f32; 2],
        metal: f32,
        team: f32,
        sig: f32,
    ) {
        let pts = [p0, p1, p2, p3];
        let min_x = pts[0][0].min(pts[1][0]).min(pts[2][0]).min(pts[3][0]);
        let max_x = pts[0][0].max(pts[1][0]).max(pts[2][0]).max(pts[3][0]);
        let min_y = pts[0][1].min(pts[1][1]).min(pts[2][1]).min(pts[3][1]);
        let max_y = pts[0][1].max(pts[1][1]).max(pts[2][1]).max(pts[3][1]);
        let (bx0, by0, bx1, by1) = Self::bbox(min_x, min_y, max_x, max_y);

        // Compute winding sign using signed area.
        let mut area2 = 0.0_f32;
        for i in 0..4 {
            let a = pts[i];
            let b = pts[(i + 1) % 4];
            area2 += a[0] * b[1] - b[0] * a[1];
        }
        let sign = if area2 >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        let aa = 0.024_f32;

        for py in by0..by1 {
            let ly = Self::from_px(py);
            for px in bx0..bx1 {
                let lx = Self::from_px(px);
                let mut max_d = -10.0_f32;
                for i in 0..4 {
                    let va = pts[i];
                    let vb = pts[(i + 1) % 4];
                    let ex = vb[0] - va[0];
                    let ey = vb[1] - va[1];
                    let len = ex.hypot(ey).max(1e-5);
                    // Outward signed distance to edge
                    let dist = ((lx - va[0]) * ey - (ly - va[1]) * ex) * sign / len;
                    max_d = max_d.max(dist);
                }
                let cov = smoothstep(aa, -aa, max_d);
                if cov > 0.002 {
                    self.blend_at(px, py, metal, team, sig, cov);
                }
            }
        }
    }

    /// Draws a swept aircraft wing panel with beveled metal surface & neon leading-edge trim.
    pub fn draw_wing_panel(
        &mut self,
        p0: [f32; 2],
        p1: [f32; 2],
        p2: [f32; 2],
        p3: [f32; 2],
        luma: f32,
    ) {
        self.fill_quad(p0, p1, p2, p3, luma, 0.0, 0.0);
        // Bright leading-edge neon trim along p0 -> p1
        self.stroke_line(p0[0], p0[1], p1[0], p1[1], 0.032, 0.0, 0.85, 0.0);
        // Panel seam along trailing edge p2 -> p3
        self.stroke_line(p2[0], p2[1], p3[0], p3[1], 0.018, luma * 0.35, 0.0, 0.0);
    }

    /// Draws realistic segmented armored tank treads with cleats & dark recess gaps.
    pub fn draw_treads(&mut self, x0: f32, x1: f32, cy: f32, hy: f32, cleats: usize) {
        let cx = f32::midpoint(x0, x1);
        let hx = (x1 - x0).abs() * 0.5;
        self.fill_rounded_rect(cx, cy, hx, hy, 0.05, 0.20, 0.0, 0.0);
        self.fill_rounded_rect(cx, cy, hx * 0.94, hy * 0.72, 0.03, 0.30, 0.0, 0.0);
        let count = cleats.max(3);
        #[allow(clippy::cast_precision_loss)]
        let step = (hx * 1.76) / (count as f32);
        for i in 0..count {
            #[allow(clippy::cast_precision_loss)]
            let x = (cx - hx * 0.88) + (i as f32 + 0.5) * step;
            self.fill_rounded_rect(x, cy, step * 0.24, hy * 0.82, 0.012, 0.14, 0.0, 0.0);
        }
    }

    /// Draws a glowing cyberpunk reactor core with metallic collar and soft radial bloom.
    pub fn draw_reactor_core(&mut self, cx: f32, cy: f32, radius: f32, use_sig: bool) {
        self.fill_circle(cx, cy, radius * 1.32, 0.22, 0.0, 0.0);
        self.stroke_circle(cx, cy, radius * 1.18, 0.03, 0.70, 0.0, 0.0);
        let (team, sig) = if use_sig { (0.28, 1.0) } else { (1.0, 0.22) };
        self.fill_circle(cx, cy, radius * 0.92, 0.82, team, sig);
        // Soft radial bloom
        let outer = radius * 1.75;
        let (x0, y0, x1, y1) = Self::bbox(cx - outer, cy - outer, cx + outer, cy + outer);
        for py in y0..y1 {
            let dy = Self::from_px(py) - cy;
            for px in x0..x1 {
                let dx = Self::from_px(px) - cx;
                let dist = dx.hypot(dy) / outer.max(0.05);
                if dist < 1.0 {
                    let glow = (1.0 - dist) * (1.0 - dist) * 0.65;
                    self.glow_at(px, py, team, sig, glow);
                }
            }
        }
    }

    /// Draws a VTOL / flying-fortress turbine duct with glowing rotor ring & dark intake blades.
    pub fn draw_thruster_duct(&mut self, cx: f32, cy: f32, r: f32, use_sig: bool) {
        self.fill_circle(cx, cy, r, 0.52, 0.0, 0.0);
        self.fill_circle(cx, cy, r * 0.72, 0.12, 0.0, 0.0);
        // Stator cross vanes
        self.stroke_line(cx - r * 0.68, cy, cx + r * 0.68, cy, 0.022, 0.45, 0.0, 0.0);
        self.stroke_line(cx, cy - r * 0.68, cx, cy + r * 0.68, 0.022, 0.45, 0.0, 0.0);
        let (team, sig) = if use_sig { (0.45, 0.95) } else { (0.95, 0.25) };
        self.stroke_circle(cx, cy, r * 0.78, 0.036, 0.0, team, sig);
        self.fill_circle(cx, cy, r * 0.24, 0.76, team * 0.6, sig * 0.6);
    }

    /// Draws an articulated 2-segment mechanical walker leg with glowing cyber-servo knee joint.
    pub fn draw_mech_leg(
        &mut self,
        hip: [f32; 2],
        knee: [f32; 2],
        foot: [f32; 2],
        thickness: f32,
        sig_joint: bool,
    ) {
        self.stroke_line(hip[0], hip[1], knee[0], knee[1], thickness, 0.44, 0.0, 0.0);
        self.stroke_line(
            knee[0],
            knee[1],
            foot[0],
            foot[1],
            thickness * 0.82,
            0.54,
            0.0,
            0.0,
        );
        // Armor foot pad
        self.fill_circle(foot[0], foot[1], thickness * 1.12, 0.36, 0.0, 0.0);
        // Glowing hydraulic knee servo
        let (t, s) = if sig_joint {
            (0.55, 0.92)
        } else {
            (0.95, 0.20)
        };
        self.fill_circle(knee[0], knee[1], thickness * 1.05, 0.68, t, s);
    }

    /// Applies a fast single-pass directional bevel shading and crisp dark silhouette edge
    /// so every gunmetal hull pops sharply off any battlefield biome!
    pub fn apply_cyberpunk_bevel_and_outline(&mut self) {
        let ts = TILE_SIZE as usize;
        let orig = self.buf.clone();
        for y in 2..(ts - 2) {
            let row = y * ts;
            for x in 2..(ts - 2) {
                let idx = row + x;
                let p = orig[idx];
                if p[3] < 0.04 {
                    // Check 8-neighbor alpha (cardinal + softer diagonal) for unbroken crisp
                    // dark silhouette outlines on rotated hulls, wings, and barrels!
                    let card_a = orig[idx - 1][3]
                        .max(orig[idx + 1][3])
                        .max(orig[idx - ts][3])
                        .max(orig[idx + ts][3]);
                    let diag_a = orig[idx - ts - 1][3]
                        .max(orig[idx - ts + 1][3])
                        .max(orig[idx + ts - 1][3])
                        .max(orig[idx + ts + 1][3]);
                    let n_a = card_a.max(diag_a * 0.72);
                    if n_a > 0.38 {
                        self.buf[idx] = [0.03, 0.0, 0.0, (n_a * 0.86).clamp(0.0, 0.88)];
                    }
                    continue;
                }

                // Estimate local height gradient from metallic channel for crisp top-left bevel!
                let gx = orig[idx + 1][0] - orig[idx - 1][0];
                let gy = orig[idx + ts][0] - orig[idx - ts][0];
                let bevel = (-gx * 0.45 - gy * 0.55).clamp(-0.22, 0.24);
                // Detect outer rim of solid silhouette for subtle edge rim highlight
                let min_a = orig[idx - 1][3]
                    .min(orig[idx + 1][3])
                    .min(orig[idx - ts][3])
                    .min(orig[idx + ts][3]);
                let edge = (p[3] - min_a).clamp(0.0, 1.0);
                let new_metal = (p[0] + bevel + edge * 0.14).clamp(0.04, 0.98);
                self.buf[idx][0] = new_metal;
            }
        }
    }
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let denom = if (b - a).abs() < 1e-6 { 1e-6 } else { b - a };
    let t = ((x - a) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sd_hex_local(px: f32, py: f32, r: f32) -> f32 {
    let kx = -0.866_025_4_f32;
    let ky = 0.5_f32;
    let kz = 0.577_350_26_f32;
    let mut x = px.abs();
    let mut y = py.abs();
    let dot = (kx * x + ky * y).min(0.0);
    x -= 2.0 * dot * kx;
    y -= 2.0 * dot * ky;
    x -= x.clamp(-kz * r, kz * r);
    y -= r;
    x.hypot(y) * if y < 0.0 { -1.0 } else { 1.0 }
}

#[inline]
fn sd_oct_unit(px: f32, py: f32) -> f32 {
    let ax = px.abs();
    let ay = py.abs();
    let diag = (ax + ay - 1.38) * 0.707_106_77;
    let box_d = ax.max(ay) - 0.96;
    diag.max(box_d)
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    }
}

/// Computes the exact data-driven building footprint rectangle from `UnitProto::traits`
/// (`footprint_tiles`, `footprint_anchor`, `origin_half_tiles`), preserving bespoke extractor
/// inset gutters and skipping non-structure mobile units (e.g. `mobile_turret`).
fn building_rect_from_proto(
    unit: &UnitProto,
    existing: Option<([f32; 2], [f32; 2])>,
) -> Option<([f32; 2], [f32; 2])> {
    let short = unit
        .code_name
        .strip_prefix("core:")
        .unwrap_or(&unit.code_name);
    if short == "mobile_turret" || unit.traits.is_structure == Some(false) {
        return None;
    }
    if short.starts_with("extractor_") {
        return existing.or(Some(([1.06; 2], [0.; 2])));
    }
    let Some([w, h]) = unit.traits.footprint_tiles else {
        return existing;
    };
    if w == 0 || h == 0 {
        return existing;
    }
    let anchor = unit.traits.footprint_anchor.unwrap_or([w / 2, h / 2]);
    let origin = unit.traits.origin_half_tiles.unwrap_or([w % 2, h % 2]);
    let dx = f32::from(w) * 0.5 - f32::from(anchor[0]) - f32::from(origin[0]) * 0.5;
    let dy = f32::from(h) * 0.5 - f32::from(anchor[1]) - f32::from(origin[1]) * 0.5;
    Some(([f32::from(w), f32::from(h)], [dx, dy]))
}

/// Visual occupied rectangle and center relative to the simulation origin, in tiles.
/// The extra extractor gutter compensates for its four inset feet.
pub(crate) fn building_rect(slug: &str) -> Option<([f32; 2], [f32; 2])> {
    let short = slug.strip_prefix("core:").unwrap_or(slug);
    Some(match short {
        "bug_generator"
        | "bug_generator_t2"
        | "turret_t1"
        | "turret_t2"
        | "turret_t3"
        | "flame_turret"
        | "artillery_turret_t1"
        | "artillery_turret_t2"
        | "lightning_turret_t1"
        | "lightning_turret_t2"
        | "aa_turret_t1"
        | "aa_turret_t2"
        | "aa_turret_t3"
        | "flak_turret"
        | "laser_defense_t1"
        | "laser_defense_t2" => ([2.; 2], [0.; 2]),
        "credits_crates" | "bug_turret" | "bug_extractor" | "bug_extractor_t2" => {
            ([1.; 2], [0.; 2])
        }
        "wall_v" => ([2., 1.], [0.5, 0.]),
        "sea_factory_t1" | "sea_factory_t2" => ([3., 4.], [0., 0.5]),
        "supply_depot" | "supply_depot_t2" => ([2.; 2], [-0.5; 2]),
        "laboratory" => ([5.; 2], [0., 0.5]),
        "extractor_t1"
        | "extractor_t2"
        | "extractor_t3"
        | "extractor_reinforced"
        | "extractor_overclocked" => ([1.06; 2], [0.; 2]),
        "bug_nest" | "crystal_mid" | "command_center" | "land_factory_t1" | "land_factory_t2"
        | "air_factory_t1" | "air_factory_t2" | "repair_bay" | "fabricator_t1"
        | "fabricator_t2" | "fabricator_t3" | "watch_tower_t1" | "watch_tower_t2"
        | "mech_factory_t1" | "mech_factory_t2" | "nuke_launcher" | "anti_nuke_defense" => {
            ([3.; 2], [0.; 2])
        }
        "experimental_factory" => ([5.; 2], [0.; 2]),
        _ => return None,
    })
}

fn is_building_slug(slug: &str) -> bool {
    let short = slug.rsplit_once(':').map_or(slug, |(_, tail)| tail);
    if short == "mobile_turret" {
        return false;
    }
    building_rect(short).is_some()
        || short == "command_center"
        || short == "repair_bay"
        || short == "nuke_launcher"
        || short == "anti_nuke_defense"
        || short == "laboratory"
        || short.starts_with("supply_depot")
        || short == "wall_v"
        || short.starts_with("extractor_")
        || short.starts_with("fabricator_")
        || short.contains("factory")
        || short.contains("turret")
        || short.starts_with("laser_defense")
        || short.starts_with("watch_tower")
}

fn shade_thumb_metallic(
    base: [f32; 3],
    team: [f32; 3],
    sig: [f32; 3],
    texel: [f32; 4],
    emissive_boost: f32,
) -> [f32; 3] {
    crate::software::shade_cyber_metallic_cpu(base, team, sig, texel, 1., emissive_boost)
}
