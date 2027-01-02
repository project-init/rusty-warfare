//! Deterministic player commands, lockstep envelopes, and match configuration.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::domain::{AiPosture, Formation, MoveDomain, RoutePolicy, Stance, TargetPriority};
use crate::ids::{AbilityId, OrderId, PlayerId, TeamId, Tick, UnitId, UnitTypeId, WreckId};
use crate::math::{Fixed, SIM_TICK_HZ, TilePos, Vec2Fx};
use crate::net::P2pMode;
use crate::theme::BiomeKind;

/// AI passive income multiplier for `Very Easy` (`-2` -> `40%`).
pub const AI_INCOME_PCT_VERY_EASY: u16 = 40;
/// AI passive income multiplier for `Easy` (`-1` -> `70%`).
pub const AI_INCOME_PCT_EASY: u16 = 70;
/// AI passive income multiplier for `Medium` (`0` -> `100%`).
pub const AI_INCOME_PCT_MEDIUM: u16 = 100;
/// AI passive income multiplier for `Hard` (`+1` -> `140%`).
pub const AI_INCOME_PCT_HARD: u16 = 140;
/// AI passive income multiplier for `Very Hard` (`+2` -> `180%`).
pub const AI_INCOME_PCT_VERY_HARD: u16 = 180;
/// AI passive income multiplier for `Impossible` (`+3` -> `370%`).
pub const AI_INCOME_PCT_IMPOSSIBLE: u16 = 370;

/// Starting army composition preset for skirmish and multiplayer lobbies.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum StartingUnitsPreset {
    /// Standard skirmish start: map-authored opening forces (typically Command Center + Builder).
    #[default]
    Default,
    /// Map-authored start plus 2 additional Builders and 3 Heavy Tanks per player.
    SmallArmy,
    /// Command Center plus 3 Combat Engineers per player (replacing the initial Builder).
    ThreeEngineers,
    /// 3 Combat Engineers with no Command Center (replacing the initial Command Center and Builder).
    ThreeEngineersNoCc,
    /// 1 Experimental Spider alone (replacing the initial Command Center and Builder).
    ExperimentalSpider,
    /// 1 Modular Spider alone (replacing the initial Command Center and Builder).
    ModularSpider,
    /// 1 Flying Fortress alone (replacing the initial Command Center and Builder).
    FlyingFortress,
    /// 1 Support Hovertank alone (replacing the initial Command Center and Builder).
    SupportHovertank,
    /// Remove the first command center and builder without spawning a replacement.
    CustomNone,
}

impl StartingUnitsPreset {
    /// Skirmish lobby order, independent of the serialized enum discriminants.
    pub const STOCK_MENU_ORDER: [Self; 8] = [
        Self::Default,
        Self::SmallArmy,
        Self::ThreeEngineers,
        Self::ThreeEngineersNoCc,
        Self::FlyingFortress,
        Self::SupportHovertank,
        Self::ExperimentalSpider,
        Self::ModularSpider,
    ];

    /// Decode a stock lobby ID. Unavailable custom starts have no replacement unit.
    #[must_use]
    pub const fn from_stock_id(id: i32) -> Self {
        match id {
            2 => Self::SmallArmy,
            3 => Self::ThreeEngineers,
            4 => Self::ThreeEngineersNoCc,
            5 | 102 => Self::ExperimentalSpider,
            100 => Self::FlyingFortress,
            101 => Self::SupportHovertank,
            103 => Self::ModularSpider,
            9 | 11..=99 | 104.. => Self::CustomNone,
            _ => Self::Default,
        }
    }

    /// Parses a TOML / UI / CLI / MCP starting-units preset identifier.
    #[must_use]
    pub fn from_preset_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "custom_none" => Some(Self::CustomNone),
            "default" | "normal" | "1" => Some(Self::Default),
            "small_army" | "smallarmy" | "2" => Some(Self::SmallArmy),
            "three_engineers" | "3_engineers" | "3engineers" | "3" => Some(Self::ThreeEngineers),
            "three_engineers_no_cc" | "3_engineers_no_cc" | "no_cc" | "4" => {
                Some(Self::ThreeEngineersNoCc)
            }
            "experimental_spider" | "exp_spider" | "spider" | "5" => Some(Self::ExperimentalSpider),
            "modular_spider" | "mod_spider" | "6" => Some(Self::ModularSpider),
            "flying_fortress" | "exp_dropship" | "fortress" | "7" => Some(Self::FlyingFortress),
            "support_hovertank" | "exp_gunship" | "support_gunship" | "8" => {
                Some(Self::SupportHovertank)
            }
            _ => None,
        }
    }

    /// Canonical lowercase identifier for TOML, JSON, and MCP serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::SmallArmy => "small_army",
            Self::ThreeEngineers => "three_engineers",
            Self::ThreeEngineersNoCc => "three_engineers_no_cc",
            Self::ExperimentalSpider => "experimental_spider",
            Self::ModularSpider => "modular_spider",
            Self::FlyingFortress => "flying_fortress",
            Self::SupportHovertank => "support_hovertank",
            Self::CustomNone => "custom_none",
        }
    }
}

/// Fog-of-war visibility rule set covering the 3 lobby modes.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum FogMode {
    /// Fog-of-war disabled: all terrain and non-stealth units are visible (stealth still requires detection).
    None,
    /// Classic fog of war: unexplored tiles remain shrouded, while explored tiles
    /// stay permanently visible (terrain and non-stealth units never re-shroud; stealth still requires detection).
    Regular,
    /// Full 3-state dynamic Line-of-Sight fog (Unexplored shroud -> Explored dimmed memory -> Live Visible).
    #[default]
    Los,
}

impl FogMode {
    /// Parses a TOML / UI / MCP fog mode identifier into a [`FogMode`].
    #[must_use]
    pub fn from_mode_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "disabled" | "false" => Some(Self::None),
            "regular" | "classic" | "explored" => Some(Self::Regular),
            "los" | "line_of_sight" | "dynamic" | "on" | "true" => Some(Self::Los),
            _ => None,
        }
    }

    /// Canonical lowercase identifier for TOML, JSON, and MCP serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Regular => "regular",
            Self::Los => "los",
        }
    }
}

/// Authoritative victory / defeat rule evaluated by the deterministic simulation.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum WinCondition {
    /// Team is eliminated once it has no remaining factories, command centers, or builders
    /// (standard skirmish defeat condition).
    #[default]
    AllFactoriesAndBuilders,
    /// Team is eliminated immediately when its Command Center is destroyed.
    CommandCenterOnly,
    /// Team is eliminated only when every unit and structure it owns is destroyed.
    Annihilation,
    /// Victory and draw outcomes are driven exclusively by a custom Luau game mode script via
    /// `ctx:set_winner(team)` / `ctx:set_draw()`.
    CustomScript,
}

impl WinCondition {
    /// Parses a TOML / CLI win-condition rule name into a [`WinCondition`].
    #[must_use]
    pub fn from_rule_str(rule: &str) -> Self {
        match rule.trim().to_ascii_lowercase().as_str() {
            "hq_kill" | "command_center_only" | "cc_only" | "regicide" => Self::CommandCenterOnly,
            "annihilation" | "all_units" | "destroy_all" => Self::Annihilation,
            "none" | "custom" | "custom_script" | "script" | "luau" => Self::CustomScript,
            _ => Self::AllFactoriesAndBuilders,
        }
    }
}

/// Movement/engagement mode applied to newly produced units leaving a factory rally point.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum RallyMode {
    /// Standard move order to the rally point.
    #[default]
    Move,
    /// Attack-move order to the rally point (engages enemies along the way).
    AttackMove,
    /// Patrol loop between the factory exit and the rally point.
    Patrol,
}

/// Tactical team ping signal category synchronized deterministically over lockstep and replays.
///
/// Covers all 11 tactical ping variants.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum PingKind {
    /// General tactical attention ping (`Alert Here`).
    #[default]
    Alert,
    /// Coordinate assault on target location (`Attack Here`).
    Attack,
    /// Reinforce or defend target location (`Defend Here`).
    Defend,
    /// Request structure or economy build at target location (`Build Here`).
    Build,
    /// Request structure/tech upgrade at target location (`Upgrade This`).
    Upgrade,
    /// Affirmative acknowledgement ping (`Ok`).
    Ok,
    /// Negative / decline acknowledgement ping (`No`).
    No,
    /// Positive morale / celebration ping (`Happy`).
    Happy,
    /// Distress / setback ping (`Sad`).
    Sad,
    /// Signal fallback / retreat (`Retreat This`).
    Retreat,
    /// Warn of or request strategic nuclear strike (`Nuke This`).
    Nuke,
}

/// Modular Spider slot module archetype (`Empty` + 11 base + 5 T2/branch upgrades).
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum ModularSlotKind {
    /// Unoccupied slot (`3000 HP` empty mounting socket).
    #[default]
    Empty,
    /// Small Gun Turret (`$700`, `1000 HP`, `70 dmg / 80f`, air+land, range `290`).
    SmallGun,
    /// T2 Twin Small Gun Turret (`+$3000`, `2000 HP`, `70 dmg / 30f`, air+land, range `290`).
    SmallGunT2,
    /// Heavy Gun Turret (`$2000`, `2000 HP`, `44 dmg / 20f`, land, range `290`).
    GunTurret,
    /// T2 Rapid Gun Turret (`+$16000`, `3000 HP`, `40 dmg / 13f`, land, range `290`).
    GunTurretT2,
    /// Artillery Plasma Cannon (`$5000`, `3000 HP`, `190` direct plasma `/ 110f`, land, range `350`).
    Artillery,
    /// Lightning Coil (`$6000`, `2000 HP`, `130 dmg / 2.0s` instant, `0.5x` bldg, `0.1` shield defection, range `290`).
    Lightning,
    /// Anti-Air Missile Turret (`$2000`, `2000 HP`, `180 dmg / 85f`, air, range `290`).
    AaTurret,
    /// T2 Heavy Anti-Air Missile Turret (`+$16000`, `3000 HP`, `2x 200 dmg / 70f`, air, range `400`).
    AaTurretT2,
    /// Anti-Air Flak Turret (`+$10000` branch from `AaTurret`, `3000 HP`, `2x 100` `AoE` `r=3.5t` `/ 160f`, range `200`).
    AaFlak,
    /// Fabricator Module (`$3000`, `3000 HP`, `+$5/cycle` passive income).
    Fabricator,
    /// T2 Fabricator Module (`+$5000`, `3000 HP`, `+$10/cycle` passive income).
    FabricatorT2,
    /// Shield Generator Module (`$6000`, `3000 HP`, parent shield regen `+30/s`).
    ShieldGen,
    /// Laser Defense Module (`$3000`, `3000 HP`, `8t` range, `20` shots).
    LaserDefense,
    /// Anti-Nuke Module (`$7000`, `3000 HP`, `$3000` interceptors, max `12`, `75t`/`50t` envelope).
    AntiNuke,
    /// Speed / Mobility Actuator (`$6000`, `3000 HP`, sets flat `0.7` chassis speed).
    Speed,
    /// Blink Teleporter (`$15000`, `3000 HP`, `35t` range, `30s` CD, `3.5s` cast).
    Blink,
}

impl ModularSlotKind {
    /// Base build or upgrade credit cost for installing this module archetype.
    #[must_use]
    pub const fn cost(self) -> i32 {
        match self {
            Self::Empty => 0,
            Self::SmallGun => 700,
            Self::SmallGunT2 | Self::Fabricator | Self::LaserDefense => 3_000,
            Self::GunTurret | Self::AaTurret => 2_000,
            Self::GunTurretT2 | Self::AaTurretT2 => 16_000,
            Self::Artillery | Self::FabricatorT2 => 5_000,
            Self::Lightning | Self::ShieldGen | Self::Speed => 6_000,
            Self::AaFlak => 10_000,
            Self::AntiNuke => 7_000,
            Self::Blink => 15_000,
        }
    }

    /// Self-build ticks required for a newly installed Modular Spider slot (`1,000` ticks = `16.67 s`).
    pub const SELF_BUILD_TICKS: u16 = 1_000;

    /// Timed duration in `60 Hz` ticks to reclaim a completed Modular Spider slot (`180` ticks = `3.0 s`).
    pub const RECLAIM_TICKS: u16 = 180;

    /// Declared stock valuation. Used for stock cancel (`100%`)
    /// and completed reclaim (`50%`) refunds.
    #[must_use]
    pub const fn declared_price(self) -> i32 {
        match self {
            Self::Empty => 0,
            Self::SmallGun => 700,
            Self::SmallGunT2 => 3_700,
            Self::GunTurret => 2_000,
            Self::GunTurretT2 | Self::AaTurretT2 => 18_000,
            Self::Artillery => 5_000,
            Self::Lightning | Self::ShieldGen | Self::Speed => 6_000,
            Self::AaTurret => 1_000,
            Self::AaFlak => 12_000,
            Self::Fabricator | Self::LaserDefense => 3_000,
            Self::FabricatorT2 | Self::AntiNuke => 7_000,
            Self::Blink => 15_000,
        }
    }

    /// Optional installed valuation cap that limits cancel/reclaim refunds independently
    /// of the paid install/upgrade invoice (e.g., AA Turret valuation `1,000` vs `2,000`
    /// install invoice; Fabricator T2 valuation `7,000` vs `8,000` combined invoice).
    #[must_use]
    pub const fn refund_valuation_cap(self) -> Option<i32> {
        match self {
            Self::AaTurret => Some(1_000),
            Self::FabricatorT2 => Some(7_000),
            _ => None,
        }
    }

    /// Credits refunded when reclaiming a completed slot (half of the lower of actual
    /// `paid_cost` and any explicit installed valuation cap).
    #[must_use]
    pub const fn reclaim_refund(self, paid_cost: i32) -> i32 {
        let clamped = if paid_cost > 0 { paid_cost } else { 0 };
        match self {
            Self::Empty => 0,
            _ => match self.refund_valuation_cap() {
                Some(cap) => {
                    let eff = if clamped < cap { clamped } else { cap };
                    eff / 2
                }
                None => clamped / 2,
            },
        }
    }

    /// Full credits refunded when cancelling an unfinished slot installation at stock pricing.
    #[must_use]
    pub const fn cancel_refund(self) -> i32 {
        match self {
            Self::Empty => 0,
            _ => match self.refund_valuation_cap() {
                Some(cap) => cap,
                None => self.cost(),
            },
        }
    }

    /// Credits refunded when cancelling an unfinished slot installation given actual `paid_cost`.
    /// Applies any explicit installed valuation cap independently of the paid invoice while
    /// clamping to `paid_cost` so custom edits can never print credits (`P12`).
    #[must_use]
    pub const fn cancel_refund_for_paid(self, paid_cost: i32) -> i32 {
        let clamped = if paid_cost > 0 { paid_cost } else { 0 };
        match self {
            Self::Empty => 0,
            _ => match self.refund_valuation_cap() {
                Some(cap) => {
                    if clamped < cap {
                        clamped
                    } else {
                        cap
                    }
                }
                None => clamped,
            },
        }
    }

    /// Upgrade duration in `60 Hz` ticks for upgrading a base slot into this T2/branch archetype
    /// (`480` ticks = `8.0 s` for `FabricatorT2`, `960` ticks = `16.0 s` for weapon upgrades).
    #[must_use]
    pub const fn upgrade_ticks(self) -> u16 {
        match self {
            Self::FabricatorT2 => 480,
            Self::SmallGunT2 | Self::GunTurretT2 | Self::AaTurretT2 | Self::AaFlak => 960,
            _ => 0,
        }
    }

    /// Maximum hull HP of the attached module sub-unit (`3000 HP` default).
    #[must_use]
    pub const fn max_hp(self) -> i32 {
        match self {
            Self::SmallGun => 1_000,
            Self::SmallGunT2 | Self::GunTurret | Self::Lightning | Self::AaTurret => 2_000,
            Self::Empty
            | Self::GunTurretT2
            | Self::Artillery
            | Self::AaTurretT2
            | Self::AaFlak
            | Self::Fabricator
            | Self::FabricatorT2
            | Self::ShieldGen
            | Self::LaserDefense
            | Self::AntiNuke
            | Self::Speed
            | Self::Blink => 3_000,
        }
    }

    /// Returns `true` if this module is a weapon turret (triggers RW `0.6 -> 0.4` speed reduction
    /// unless overridden by a `Speed` module).
    #[must_use]
    pub const fn is_weapon(self) -> bool {
        matches!(
            self,
            Self::SmallGun
                | Self::SmallGunT2
                | Self::GunTurret
                | Self::GunTurretT2
                | Self::Artillery
                | Self::Lightning
                | Self::AaTurret
                | Self::AaTurretT2
                | Self::AaFlak
        )
    }

    /// Returns `true` if this module is an anti-air turret.
    #[must_use]
    pub const fn is_aa_weapon(self) -> bool {
        matches!(self, Self::AaTurret | Self::AaTurretT2 | Self::AaFlak)
    }

    /// Required base module archetype when installing a T2/branch upgrade (`None` for base modules).
    #[must_use]
    pub const fn required_base_slot(self) -> Option<Self> {
        match self {
            Self::SmallGunT2 => Some(Self::SmallGun),
            Self::GunTurretT2 => Some(Self::GunTurret),
            Self::AaTurretT2 | Self::AaFlak => Some(Self::AaTurret),
            Self::FabricatorT2 => Some(Self::Fabricator),
            _ => None,
        }
    }

    /// Nominal per-cycle passive income contributed by this slot (`+$5` T1, `+$10` T2).
    #[must_use]
    pub const fn income_per_cycle(self) -> i32 {
        match self {
            Self::Fabricator => 5,
            Self::FabricatorT2 => 10,
            _ => 0,
        }
    }

    /// Discrete parent shield restored per pulse by a completed `ShieldGen` slot.
    pub const SHIELD_GEN_PULSE_AMOUNT: i32 = 30;

    /// Simulation tick interval (`60 Hz` = `1.0 s`) between `ShieldGen` shield pulses.
    pub const SHIELD_GEN_PULSE_INTERVAL_TICKS: u16 = 60;

    /// Discrete parent shield points restored per pulse by this slot (`+30` for `ShieldGen`).
    #[must_use]
    pub const fn shield_pulse_amount(self) -> i32 {
        match self {
            Self::ShieldGen => Self::SHIELD_GEN_PULSE_AMOUNT,
            _ => 0,
        }
    }

    /// Tick interval between discrete shield pulses (`60` ticks for `ShieldGen`, `0` otherwise).
    #[must_use]
    pub const fn shield_pulse_interval_ticks(self) -> u16 {
        match self {
            Self::ShieldGen => Self::SHIELD_GEN_PULSE_INTERVAL_TICKS,
            _ => 0,
        }
    }

    /// Effective average parent shield regeneration per second contributed by this slot
    /// (combining continuous regen and discrete `ShieldGen` `+30 / 60 ticks` pulses, for HUD/UI).
    #[must_use]
    pub const fn effective_shield_regen_per_sec(self) -> Fixed {
        match self {
            Self::ShieldGen => Fixed::from_int(30),
            _ => self.shield_regen_bonus_per_sec(),
        }
    }

    /// Additional continuous parent shield regeneration per second granted by this slot.
    ///
    /// Returns `Fixed::ZERO` for `ShieldGen`, which instead emits discrete `+30` shield pulses
    /// every `60` ticks per completed slot. Callers displaying total per-second shield recovery
    /// (such as the unit HUD) should use [`Self::effective_shield_regen_per_sec`].
    #[must_use]
    pub const fn shield_regen_bonus_per_sec(self) -> Fixed {
        let _ = self;
        Fixed::ZERO
    }

    /// Weapon-bearing module slots available to content authors.
    pub const WEAPON_SLOTS: [Self; 9] = [
        Self::SmallGun,
        Self::SmallGunT2,
        Self::GunTurret,
        Self::GunTurretT2,
        Self::Artillery,
        Self::Lightning,
        Self::AaTurret,
        Self::AaTurretT2,
        Self::AaFlak,
    ];

    /// Stable key in the parent unit’s module weapon table.
    #[must_use]
    pub const fn weapon_slot_key(self) -> Option<&'static str> {
        match self {
            Self::SmallGun => Some("small_gun"),
            Self::SmallGunT2 => Some("small_gun_t2"),
            Self::GunTurret => Some("gun_turret"),
            Self::GunTurretT2 => Some("gun_turret_t2"),
            Self::Artillery => Some("artillery"),
            Self::Lightning => Some("lightning"),
            Self::AaTurret => Some("aa_turret"),
            Self::AaTurretT2 => Some("aa_turret_t2"),
            Self::AaFlak => Some("aa_flak"),
            _ => None,
        }
    }
}

/// Target work kind when cancelling a specific queued action on a Modular Spider slot.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum ModularSlotCancelKind {
    /// Cancel the last queued upgrade to `ModularSlotKind`.
    Upgrade(ModularSlotKind),
    /// Cancel a queued slot reclaim action.
    Reclaim,
    /// Cancel the last queued anti-nuke interceptor build on this slot.
    BuildInterceptor,
}

/// Action identity when cancelling a queued work entry on a factory or producer.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum CancelWorkTarget {
    /// Cancel the last queued unit production for `UnitTypeId`.
    ProduceUnit(UnitTypeId),
    /// Cancel the last queued structure/unit upgrade to `UnitTypeId`.
    Upgrade(UnitTypeId),
    /// Cancel the last queued strategic nuclear warhead.
    BuildNuke,
    /// Cancel the last queued anti-nuke interceptor.
    BuildAntiNuke,
    /// Cancel a queued structure revert.
    Revert,
    /// Cancel a queued structure sell.
    Sell,
    /// Cancel a queued Blink upgrade installation.
    BlinkUpgrade,
    /// Cancel a queued self-destruct action.
    BeeExplode,
    /// Cancel a queued nuclear warhead launch preparation (restoring `stored_nukes`; `CB-016`).
    LaunchNuke,
    /// Cancel a queued scout-pod launch cast (`CB-016`).
    LaunchScoutPod,
    /// Cancel a queued timed Blink teleport cast (`CB-016`).
    CastBlink,
    /// Cancel a queued deploy/undeploy chassis conversion (`CB-016`).
    DeployConvert,
    /// Cancel a queued air/ground transform conversion (`CB-016`).
    TransformConvert,
    /// Cancel a queued Nautilus dive/surface conversion (`CB-016`).
    NautilusSubmerge,
}

/// Action applied to one of a Modular Spider's 6 destructible mounting slots (`0..6`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum ModularSlotAction {
    /// Install a base module archetype into an empty slot.
    Install(ModularSlotKind),
    /// Upgrade an occupied base slot into a T2 or specialized branch module.
    Upgrade(ModularSlotKind),
    /// Reclaim an occupied slot, reverting it to `Empty` and refunding `50%` of declared value.
    Reclaim,
    /// Cancel an unfinished slot install (with 2s child-local cooldown) or pop the last queued
    /// work item on a completed slot (refunding its upfront cost once; `S03`).
    Cancel,
    /// Queue one Anti-Nuke interceptor (`$3000`, max `12` stored + queued) on this slot (`S04`).
    BuildInterceptor,
    /// Zero-time high-priority toggle enabling or disabling Anti-Nuke interception on this slot (`S02`).
    ToggleAntiNuke,
    /// Cancel the last queued item matching a specific child action kind on a completed slot.
    CancelKind(ModularSlotCancelKind),
}

/// Stored strategic AI directive for a team (populated by native deterministic AI).
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct AiDirective {
    /// Current high-level macro posture.
    pub posture: AiPosture,
    /// Preferred focus-fire priority.
    pub target_priority: TargetPriority,
    /// Optional primary attack sector coordinate.
    pub attack_sector: Option<TilePos>,
    /// Optional primary defense sector coordinate.
    pub defend_sector: Option<TilePos>,
    /// Optional preferred tech/production movement domain.
    pub preferred_domain: Option<MoveDomain>,
    /// Simulation tick when this directive was applied.
    pub updated_tick: Tick,
}

/// Deterministic command issued by a human player, native AI, or headless MCP harness.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum PlayerCommand {
    /// Move selected units to `destination` under the specified [`RoutePolicy`].
    Move {
        /// Monotonic order identifier for optional async `RefineRoute` binding.
        order_id: OrderId,
        /// Target unit handles.
        units: Vec<UnitId>,
        /// World-space destination.
        destination: Vec2Fx,
        /// Routing preference (`Direct` by default for 0 ms optimistic dispatch).
        policy: RoutePolicy,
        /// Whether to append to existing unit waypoint queues.
        queued: bool,
    },
    /// Attack-move toward `destination`, engaging hostile targets along the way.
    AttackMove {
        /// Monotonic order identifier.
        order_id: OrderId,
        /// Target unit handles.
        units: Vec<UnitId>,
        /// World-space destination.
        destination: Vec2Fx,
        /// Routing preference.
        policy: RoutePolicy,
        /// Append to queue if `true`.
        queued: bool,
    },
    /// Patrol continuously between current positions and `destination`.
    Patrol {
        /// Target unit handles.
        units: Vec<UnitId>,
        /// World-space patrol waypoint.
        destination: Vec2Fx,
        /// Append to queue if `true`.
        queued: bool,
    },
    /// Immediately halt selected units and clear active orders.
    Stop {
        /// Target unit handles.
        units: Vec<UnitId>,
    },
    /// Focus-fire a specific enemy unit.
    AttackTarget {
        /// Attacking unit handles.
        units: Vec<UnitId>,
        /// Target enemy handle.
        target: UnitId,
        /// Append to queue if `true`.
        queued: bool,
    },
    /// Escort and defend a friendly unit or structure.
    Guard {
        /// Escorting unit handles.
        units: Vec<UnitId>,
        /// Friendly unit handle to guard.
        target: UnitId,
    },
    /// Order builder units to construct a structure at `tile`.
    BuildStructure {
        /// Builder unit handles.
        builders: Vec<UnitId>,
        /// Structure prototype to construct.
        structure_type: UnitTypeId,
        /// Grid tile placement origin.
        tile: TilePos,
        /// Append to queue if `true`.
        queued: bool,
    },
    /// Queue unit production on a factory or mobile fabricator.
    QueueProduction {
        /// Producing structure or unit handle.
        factory: UnitId,
        /// Prototype to produce.
        unit_type: UnitTypeId,
        /// Number of units to enqueue (`>= 1`).
        count: u16,
    },
    /// Cancel queued production on a factory.
    CancelProduction {
        /// Producing structure handle.
        factory: UnitId,
        /// Queue index to cancel.
        slot_index: u16,
    },
    /// Set factory rally destination.
    SetRally {
        /// Producing structure handle.
        factory: UnitId,
        /// World-space rally point.
        destination: Vec2Fx,
    },
    /// Assign a movement formation to selected units.
    SetFormation {
        /// Target unit handles.
        units: Vec<UnitId>,
        /// Desired formation.
        formation: Formation,
    },
    /// Assign a combat engagement stance to selected units.
    SetStance {
        /// Target unit handles.
        units: Vec<UnitId>,
        /// Desired stance.
        stance: Stance,
    },
    /// Activate a unit special ability.
    UseAbility {
        /// Caster unit handles.
        units: Vec<UnitId>,
        /// Ability prototype ID.
        ability: AbilityId,
        /// Optional world-space target coordinate.
        target_point: Option<Vec2Fx>,
        /// Optional unit target handle.
        target_unit: Option<UnitId>,
    },
    /// Repair a damaged friendly unit or structure.
    Repair {
        /// Repairer/builder unit handles.
        builders: Vec<UnitId>,
        /// Friendly target handle.
        target: UnitId,
    },
    /// Reclaim wreckage or structure into credits.
    Reclaim {
        /// Builder unit handles.
        builders: Vec<UnitId>,
        /// World-space reclaim coordinate.
        point: Vec2Fx,
    },
    /// Load units into a transport craft.
    LoadTransport {
        /// Transport unit handle.
        transport: UnitId,
        /// Passenger unit handles.
        passengers: Vec<UnitId>,
    },
    /// Unload passengers from a transport at `destination`.
    UnloadTransport {
        /// Transport unit handle.
        transport: UnitId,
        /// Drop-zone world coordinate.
        destination: Vec2Fx,
    },
    /// Launch a strategic nuclear warhead from a silo.
    LaunchNuke {
        /// Nuclear silo handle.
        silo: UnitId,
        /// Target world-space impact coordinate.
        target: Vec2Fx,
    },
    /// Route refinement emitted by tactical smart-pathing / ambush re-route.
    ///
    /// Preserves `0 ms` optimistic dispatch: the original [`Self::Move`] executes immediately,
    /// and if smart-pathing computes a safer flank/ambush-avoidance route,
    /// `RefineRoute` seamlessly updates waypoints for `order_id` on a deterministic tick.
    RefineRoute {
        /// Original [`OrderId`] being refined.
        order_id: OrderId,
        /// Target units still executing `order_id`.
        units: Vec<UnitId>,
        /// Refined intermediate + terminal world waypoints.
        waypoints: Vec<Vec2Fx>,
        /// Refined tactical routing policy.
        policy: RoutePolicy,
    },
    /// Move selected units to `destination` under the specified [`RoutePolicy`] and [`Formation`].
    MoveSquad {
        /// Monotonic order identifier for optional async `RefineRoute` binding.
        order_id: OrderId,
        /// Target unit handles.
        units: Vec<UnitId>,
        /// World-space destination.
        destination: Vec2Fx,
        /// Routing preference (`Direct` by default for 0 ms optimistic dispatch).
        policy: RoutePolicy,
        /// Desired squad formation.
        formation: Formation,
        /// Whether to append to existing unit waypoint queues.
        queued: bool,
    },
    /// Upgrade an existing structure to a higher tier or specialization branch.
    UpgradeStructure {
        /// Structure handle to upgrade.
        structure: UnitId,
        /// Target prototype ID.
        target_type: UnitTypeId,
    },
    /// Revert a specialized structure (e.g. T3 Extractor branch) to its base tier.
    RevertStructure {
        /// Structure handle to revert.
        structure: UnitId,
    },
    /// Sell a friendly structure for its configured credit refund.
    SellStructure {
        /// Structure handle to sell.
        structure: UnitId,
    },
    /// Cancel an in-progress structure upgrade with 100% upfront credit refund.
    CancelUpgrade {
        /// Structure handle whose upgrade should be cancelled.
        structure: UnitId,
    },
    /// Cancel an under-construction structure with 100% upfront credit refund.
    CancelConstruction {
        /// Construction site handle to cancel.
        structure: UnitId,
    },
    /// Queue strategic nuclear warheads inside a Nuke Silo.
    QueueNukeMissile {
        /// Nuclear silo handle.
        silo: UnitId,
        /// Number of warheads to queue (`>= 1`).
        count: u16,
    },
    /// Queue anti-nuke interceptors inside an Anti-Nuke launcher.
    QueueAntiNuke {
        /// Anti-nuke launcher handle.
        launcher: UnitId,
        /// Number of interceptors to queue (`>= 1`).
        count: u16,
    },
    /// Toggle submarine/amphibious submerge state over water.
    SetSubmerged {
        /// Target unit handles.
        units: Vec<UnitId>,
        /// `true` to submerge, `false` to surface.
        submerged: bool,
    },
    /// Player concedes the current match.
    Surrender,
    /// Order builder units to repair a damaged ally with explicit Shift-queue control.
    RepairQueued {
        /// Builder unit handles.
        builders: Vec<UnitId>,
        /// Damaged friendly unit or structure handle.
        target: UnitId,
        /// Whether to append behind existing orders (`true`) or replace them (`false`).
        queued: bool,
    },
    /// Order builder units to reclaim wreckage or a friendly structure with explicit Shift-queue control.
    ReclaimQueued {
        /// Builder unit handles.
        builders: Vec<UnitId>,
        /// Target world-space reclaim point.
        point: Vec2Fx,
        /// Whether to append behind existing orders (`true`) or replace them (`false`).
        queued: bool,
    },
    /// Set factory rally destination along with its explicit [`RallyMode`].
    SetRallyMode {
        /// Producing structure or unit handle.
        factory: UnitId,
        /// World-space rally point.
        destination: Vec2Fx,
        /// Movement/engagement mode for newly produced units.
        mode: RallyMode,
    },
    /// Set an entity-targeted factory rally (newly produced units Guard or Load into `target`).
    SetRallyTarget {
        /// Producing structure or unit handle.
        factory: UnitId,
        /// Friendly target entity (ally to guard or transport to load into).
        target: UnitId,
    },
    /// Broadcast a synchronized tactical ping to teammates at `point`.
    TeamPing {
        /// World-space ping location.
        point: Vec2Fx,
        /// Ping category.
        kind: PingKind,
    },
    /// Escort and defend a friendly unit or structure with explicit Shift-queue control.
    GuardQueued {
        /// Escorting unit handles.
        units: Vec<UnitId>,
        /// Friendly unit handle to guard.
        target: UnitId,
        /// Whether to append behind existing orders (`true`) or replace them (`false`).
        queued: bool,
    },
    /// Load units into a transport craft with explicit Shift-queue control.
    LoadTransportQueued {
        /// Transport unit handle.
        transport: UnitId,
        /// Passenger unit handles.
        passengers: Vec<UnitId>,
        /// Whether to append behind existing orders (`true`) or replace them (`false`).
        queued: bool,
    },
    /// Unload passengers from a transport at `destination` with explicit Shift-queue control.
    UnloadTransportQueued {
        /// Transport unit handle.
        transport: UnitId,
        /// Drop-zone world coordinate.
        destination: Vec2Fx,
        /// Whether to append behind existing orders (`true`) or replace them (`false`).
        queued: bool,
    },
    /// Install, upgrade, or reclaim a specific Modular Spider mounting slot (`0..6`).
    ModularSlotAction {
        /// Target Modular Spider unit handle.
        unit: UnitId,
        /// Target mounting slot index (`0..6`).
        slot_index: u8,
        /// Slot installation, upgrade, or reclaim operation.
        action: ModularSlotAction,
    },
    /// Synchronize an updated strategic AI directive (Loop 3) deterministically over lockstep/replays.
    AiDirectiveUpdate {
        /// Updated strategic AI directive applied to the issuing player's team.
        directive: AiDirective,
    },
    /// Toggle this player's opt-out from allied shared unit control (`-share off` / `-share on`).
    SetShareOptOut {
        /// `true` to opt out of allied shared control (`-share off`), `false` to re-enable (`-share on`).
        opt_out: bool,
    },
    /// Desktop Move or Attack-Move carrying near-tail replacement provenance (`±3 px`).
    DesktopMove {
        /// Monotonic order identifier for optional async `RefineRoute` binding.
        order_id: OrderId,
        /// Target unit handles.
        units: Vec<UnitId>,
        /// Unshifted world-space destination.
        destination: Vec2Fx,
        /// Routing preference (`Direct` by default for 0 ms optimistic dispatch).
        policy: RoutePolicy,
        /// Desired squad formation.
        formation: Formation,
        /// `true` for Attack-Move, `false` for Move.
        attack_move: bool,
        /// Append to queue if `true`, replace all orders if `false`.
        queued: bool,
        /// When `true` and `queued` is `true`, replace a Move/AttackMove tail within `±3 px` (`0.15 t`).
        replace_near_tail: bool,
    },
    /// Order selected transport carrier(s) to move to and pick up a friendly passenger (`T14`).
    PickupPassenger {
        /// Transport carrier unit handles.
        transports: Vec<UnitId>,
        /// Target friendly passenger unit handle.
        passenger: UnitId,
        /// Append to carrier's order queue if `true`, replace active orders if `false`.
        queued: bool,
    },
    /// Order builder units to reclaim a specific generational wreck or unit handle without
    /// falling back to unrelated units if the explicit target expires before dispatch.
    ReclaimTarget {
        /// Builder unit handles.
        builders: Vec<UnitId>,
        /// Explicit generational wreck target, if reclaiming wreckage.
        target_wreck: Option<WreckId>,
        /// Explicit generational unit/deposit/structure target, if reclaiming a unit.
        target_unit: Option<UnitId>,
        /// Append behind existing orders (`true`) or replace them (`false`).
        queued: bool,
    },
    /// Cancel the last queued work entry matching a concrete action identity on `factory`.
    CancelWorkAction {
        /// Producing structure or unit handle.
        factory: UnitId,
        /// Specific queued action identity to cancel.
        action: CancelWorkTarget,
    },
    /// Begin disembarking in place without replacing navigation orders.
    UnloadTransportNow { transports: Vec<UnitId> },
    /// Cancel the running unload action on each selected transport.
    CancelUnloadTransport { transports: Vec<UnitId> },
    /// Focus an occupied attachment, binding the installation seen at click time.
    AttackAttachment {
        /// Attacking unit handles.
        units: Vec<UnitId>,
        /// Hostile chassis.
        target: UnitId,
        /// Zero-based socket.
        slot: u8,
        /// Installation generation.
        generation: u32,
        /// Append behind existing orders.
        queued: bool,
    },
    /// Cast from exactly the selected Blink module.
    BlinkFromSlot {
        /// Chassis.
        spider: UnitId,
        /// Zero-based socket.
        slot: u8,
        /// Teleport destination.
        destination: Vec2Fx,
    },
}

/// Player command stamped with its deterministic lockstep execution tick and issuer.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StampedCommand {
    /// Target simulation tick at which all peers execute `command`.
    pub tick: Tick,
    /// Issuing player slot.
    pub player: PlayerId,
    /// Per-player monotonic command sequence number for deterministic ordering.
    pub sequence: u32,
    /// Command payload.
    pub command: PlayerCommand,
}

/// Controller kind occupying a match player slot.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum PlayerControl {
    /// Local or remote desktop human player.
    Human,
    /// Native deterministic Rusty Warfare AI opponent.
    Ai,
    /// Deterministic rule-based baseline AI (no LLM calls, ideal for soak/parity runs).
    DeterministicAi,
    /// Passive spectator / MCP observer.
    Observer,
}

/// Match participant metadata.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PlayerSlot {
    /// Player slot identifier.
    pub id: PlayerId,
    /// Alliance team identifier.
    pub team: TeamId,
    /// Display callsign.
    pub name: String,
    /// Controller mode.
    pub control: PlayerControl,
    /// Palette slot index (`0..10` into `CYBERPUNK_HUD.team_palette`).
    pub color_index: u8,
}

/// Maximum number of player slots permitted in a [`MatchConfig`].
pub const MAX_MATCH_PLAYERS: usize = 32;

/// Maximum number of team income override entries permitted in a [`MatchConfig`].
pub const MAX_MATCH_TEAMS: usize = 16;

fn deserialize_bounded_players<'de, D>(deserializer: D) -> Result<Vec<PlayerSlot>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct BoundedPlayersVisitor;

    impl<'de> serde::de::Visitor<'de> for BoundedPlayersVisitor {
        type Value = Vec<PlayerSlot>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "a sequence of at most {MAX_MATCH_PLAYERS} player slots")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            if let Some(len) = seq.size_hint()
                && len > MAX_MATCH_PLAYERS
            {
                return Err(serde::de::Error::custom(format!(
                    "player slot count {len} exceeds MAX_MATCH_PLAYERS ({MAX_MATCH_PLAYERS})"
                )));
            }
            let cap = seq.size_hint().map_or(0, |n| n.min(MAX_MATCH_PLAYERS));
            let mut out = Vec::with_capacity(cap);
            while let Some(slot) = seq.next_element()? {
                if out.len() >= MAX_MATCH_PLAYERS {
                    return Err(serde::de::Error::custom(format!(
                        "player slot count exceeds MAX_MATCH_PLAYERS ({MAX_MATCH_PLAYERS})"
                    )));
                }
                out.push(slot);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(BoundedPlayersVisitor)
}

fn deserialize_bounded_btreemap<'de, D, K, V, const MAX: usize>(
    deserializer: D,
) -> Result<BTreeMap<K, V>, D::Error>
where
    D: serde::Deserializer<'de>,
    K: Deserialize<'de> + Ord,
    V: Deserialize<'de>,
{
    struct BoundedMapVisitor<K, V, const MAX: usize>(std::marker::PhantomData<(K, V)>);

    impl<'de, K, V, const MAX: usize> serde::de::Visitor<'de> for BoundedMapVisitor<K, V, MAX>
    where
        K: Deserialize<'de> + Ord,
        V: Deserialize<'de>,
    {
        type Value = BTreeMap<K, V>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "a map with at most {MAX} entries")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            if let Some(len) = map.size_hint()
                && len > MAX
            {
                return Err(serde::de::Error::custom(format!(
                    "map entry count {len} exceeds maximum {MAX}"
                )));
            }
            let mut out = BTreeMap::new();
            let mut seen = 0usize;
            while let Some((k, v)) = map.next_entry()? {
                seen += 1;
                if seen > MAX {
                    return Err(serde::de::Error::custom(format!(
                        "map entry count exceeds maximum {MAX}"
                    )));
                }
                out.insert(k, v);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_map(BoundedMapVisitor::<K, V, MAX>(std::marker::PhantomData))
}

fn deserialize_bounded_btreeset<'de, D, T, const MAX: usize>(
    deserializer: D,
) -> Result<BTreeSet<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Ord,
{
    struct BoundedSetVisitor<T, const MAX: usize>(std::marker::PhantomData<T>);

    impl<'de, T, const MAX: usize> serde::de::Visitor<'de> for BoundedSetVisitor<T, MAX>
    where
        T: Deserialize<'de> + Ord,
    {
        type Value = BTreeSet<T>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "a set with at most {MAX} elements")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            if let Some(len) = seq.size_hint()
                && len > MAX
            {
                return Err(serde::de::Error::custom(format!(
                    "set length {len} exceeds maximum {MAX}"
                )));
            }
            let mut out = BTreeSet::new();
            let mut seen = 0usize;
            while let Some(elem) = seq.next_element()? {
                seen += 1;
                if seen > MAX {
                    return Err(serde::de::Error::custom(format!(
                        "set length exceeds maximum {MAX}"
                    )));
                }
                out.insert(elem);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(BoundedSetVisitor::<T, MAX>(std::marker::PhantomData))
}

fn deserialize_team_income_map<'de, D>(deserializer: D) -> Result<BTreeMap<u8, u16>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_btreemap::<D, u8, u16, MAX_MATCH_TEAMS>(deserializer)
}

fn deserialize_player_income_map<'de, D>(deserializer: D) -> Result<BTreeMap<u8, u16>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_btreemap::<D, u8, u16, MAX_MATCH_PLAYERS>(deserializer)
}

fn deserialize_player_starting_units_map<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<u8, StartingUnitsPreset>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_btreemap::<D, u8, StartingUnitsPreset, MAX_MATCH_PLAYERS>(deserializer)
}

fn deserialize_share_opt_out_set<'de, D>(deserializer: D) -> Result<BTreeSet<u8>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_btreeset::<D, u8, MAX_MATCH_PLAYERS>(deserializer)
}

/// Rules resolved from the selected preset and transmitted with the match.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent mode permissions and victory rules"
)]
pub struct ModeRules {
    /// Use survival until the first completed HQ in a headquarters-only match.
    pub allow_no_hq_start: bool,
    /// Enable sandbox commands.
    pub is_sandbox: bool,
    /// Permit nuclear weapons when enabled by the lobby.
    pub allow_nukes: bool,
    /// Permit production of units normally limited to starting armies.
    pub experimental_wars: bool,
    /// Highest permitted production technology.
    pub tech_level_cap: u8,
    /// Firing temporarily reveals the shooter.
    pub reveal_on_fire: bool,
    /// Autonomous attacks require terrain sight.
    pub passive_requires_sight: bool,
    /// Enable survival wave mode.
    pub is_survival: bool,
    /// Use classic survival wave progression instead of modern wave rosters.
    pub survival_classic_waves: bool,
    /// Survival wave difficulty offset (`-2` = Very Easy .. `3` = Impossible, `0` = Medium).
    pub survival_difficulty: i8,
}

const fn default_tech_cap() -> u8 {
    4
}

impl Default for ModeRules {
    fn default() -> Self {
        Self {
            allow_no_hq_start: false,
            is_sandbox: false,
            allow_nukes: true,
            experimental_wars: false,
            tech_level_cap: default_tech_cap(),
            reveal_on_fire: false,
            passive_requires_sight: false,
            is_survival: false,
            survival_classic_waves: false,
            survival_difficulty: 0,
        }
    }
}

/// Full deterministic configuration required to bootstrap a skirmish, P2P, or headless match.
#[expect(
    clippy::struct_excessive_bools,
    reason = "match configuration exposes independent boolean skirmish and lobby rules"
)]
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MatchConfig {
    /// Master `64`-bit deterministic RNG seed.
    pub seed: u64,
    /// Map identifier or relative path inside `RW_MAPS_DIR`.
    pub map_id: String,
    /// Cyberpunk visual biome override/metadata.
    pub biome: BiomeKind,
    /// Simulation tick rate (always [`SIM_TICK_HZ`] = `60`).
    pub tick_hz: u32,
    /// Participating player slots.
    #[serde(deserialize_with = "deserialize_bounded_players")]
    pub players: Vec<PlayerSlot>,
    /// Whether nuclear silos, nuclear missiles, and experimental death-nukes are enabled.
    pub nukes_enabled: bool,
    /// Starting credits per non-observer player.
    pub starting_credits: i32,
    /// Resource income percentage (`100` = `1.0x`, `150` = `1.5x`).
    pub income_multiplier_pct: u16,
    /// Optional per-team passive income multiplier percentage overrides keyed by `TeamId.0`
    /// (AI difficulty income tiers: `VeryEasy = 40%`, `Easy = 70%`,
    /// `Medium = 100%`, `Hard = 140%`, `VeryHard = 180%`, `Impossible = 370%`).
    /// Empty or absent team defaults to `100%`.
    #[serde(deserialize_with = "deserialize_team_income_map")]
    pub team_income_multiplier_pct: BTreeMap<u8, u16>,
    /// Networking mode (`None` for local single-player / headless soak).
    pub p2p_mode: Option<P2pMode>,
    /// Raw per-team unit limit (default `1_000`). Zero values normalize to one via
    /// [`Self::effective_unit_cap`].
    pub unit_cap_per_team: u32,
    /// Authoritative victory / defeat rule evaluated by the simulation.
    pub win_condition: WinCondition,
    /// Active game mode code name (e.g. `"standard_skirmish"`, `"sandbox"`, `"nuclear_war"`).
    pub game_mode: String,
    /// Explicit 3-way Fog-of-War mode (`None`, `Regular`, `Los`).
    ///
    /// When `None`, the match inherits the map scenario's fog rule if present, otherwise
    /// [`Self::effective_fog_mode`] resolves to [`FogMode::Los`].
    pub fog_mode: Option<FogMode>,
    /// Starting army composition preset spawned at match start.
    pub starting_units: StartingUnitsPreset,
    /// Pre-reveals terrain as `Explored` at match start while keeping live unit visibility
    /// governed by [`Self::effective_fog_mode`] (`revealedMap` lobby option).
    pub revealed_map: bool,
    /// Allows allied players on the same [`TeamId`] to select and command each other's units
    /// (`false` enforces strict per-player `u.owner == player` unit control and isolated surrender).
    pub shared_control: bool,
    /// Optional per-player passive income multiplier percentage overrides keyed by `PlayerId.0`
    /// (takes precedence over [`Self::team_income_multiplier_pct`] so allied players and mixed-difficulty
    /// AI teammates keep independent budgets and income multipliers).
    #[serde(deserialize_with = "deserialize_player_income_map")]
    pub player_income_multiplier_pct: BTreeMap<u8, u16>,
    /// Optional per-player starting unit preset overrides keyed by `PlayerId.0`
    /// (falls back to [`Self::starting_units`] when absent).
    #[serde(deserialize_with = "deserialize_player_starting_units_map")]
    pub player_starting_units: BTreeMap<u8, StartingUnitsPreset>,
    /// Individual player slots (`PlayerId.0`) that opted out of allied shared control (`-share off`)
    /// even when [`Self::shared_control`] is globally enabled.
    #[serde(deserialize_with = "deserialize_share_opt_out_set")]
    pub share_opt_out_players: BTreeSet<u8>,
    /// Opt in to elevation-based sight and weapon range rules.
    pub elevation_tactics: bool,
    /// Frozen at launch so later catalog changes cannot alter a replay.
    pub mode_rules: Option<ModeRules>,
}

const fn default_unit_cap_per_team() -> u32 {
    1_000
}

fn default_game_mode() -> String {
    String::from("standard_skirmish")
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self::default_skirmish(1, "default")
    }
}

impl MatchConfig {
    /// Creates a standard `1v1` local `60 Hz` cyberpunk skirmish configuration.
    #[must_use]
    pub fn default_skirmish(seed: u64, map_id: impl Into<String>) -> Self {
        Self {
            seed,
            map_id: map_id.into(),
            biome: BiomeKind::NeonRidge,
            tick_hz: SIM_TICK_HZ,
            players: vec![
                PlayerSlot {
                    id: PlayerId(0),
                    team: TeamId(0),
                    name: String::from("Commander"),
                    control: PlayerControl::Human,
                    color_index: 0,
                },
                PlayerSlot {
                    id: PlayerId(1),
                    team: TeamId(1),
                    name: String::from("AI-Commander"),
                    control: PlayerControl::Ai,
                    color_index: 1,
                },
            ],
            nukes_enabled: true,
            starting_credits: 4_000,
            income_multiplier_pct: 100,
            team_income_multiplier_pct: BTreeMap::new(),
            p2p_mode: None,
            unit_cap_per_team: default_unit_cap_per_team(),
            win_condition: WinCondition::AllFactoriesAndBuilders,
            game_mode: default_game_mode(),
            fog_mode: None,
            starting_units: StartingUnitsPreset::Default,
            revealed_map: false,
            shared_control: false,
            player_income_multiplier_pct: BTreeMap::new(),
            player_starting_units: BTreeMap::new(),
            share_opt_out_players: BTreeSet::new(),
            elevation_tactics: false,
            mode_rules: None,
        }
    }

    /// Stock per-team cap, with a minimum of one even for a configured zero.
    #[must_use]
    pub fn effective_unit_cap(&self) -> u32 {
        self.unit_cap_per_team.max(1)
    }

    /// Resolves the effective 3-way [`FogMode`] for this match (`None` defaults to [`FogMode::Los`]).
    #[must_use]
    pub const fn effective_fog_mode(&self) -> FogMode {
        match self.fog_mode {
            Some(mode) => mode,
            None => FogMode::Los,
        }
    }

    /// Sets [`Self::fog_mode`] to an explicit 3-way [`FogMode`].
    pub const fn set_fog_mode(&mut self, mode: FogMode) {
        self.fog_mode = Some(mode);
    }

    /// Resolves the configured palette `color_index` for `team` from [`Self::players`],
    /// falling back to `team.0` if no slot matches.
    #[must_use]
    pub fn team_color_index(&self, team: TeamId) -> u8 {
        self.players
            .iter()
            .find(|slot| slot.team == team)
            .map_or(team.0, |slot| slot.color_index)
    }

    /// Computes the effective passive income percentage for `team`, combining the global
    /// [`Self::income_multiplier_pct`] with any per-team override in
    /// [`Self::team_income_multiplier_pct`] (defaulting to `100%` when absent).
    ///
    /// Returns `0` when either multiplier is `0`; otherwise clamps to `>= 1` so positive
    /// non-zero combinations never silently truncate to `0`.
    #[must_use]
    pub fn effective_team_income_pct(&self, team: TeamId) -> u32 {
        let global = u32::from(self.income_multiplier_pct);
        let per_team = u32::from(
            self.team_income_multiplier_pct
                .get(&team.0)
                .copied()
                .unwrap_or(100),
        );
        if global == 0 || per_team == 0 {
            return 0;
        }
        (global.saturating_mul(per_team) / 100).max(1)
    }

    /// Computes the effective passive income percentage for `player` on `team`, combining the
    /// global [`Self::income_multiplier_pct`] with any per-player override in
    /// [`Self::player_income_multiplier_pct`] (or per-team fallback in
    /// [`Self::team_income_multiplier_pct`] when absent).
    ///
    /// Returns `0` when either multiplier is `0`; otherwise clamps to `>= 1`.
    #[must_use]
    pub fn effective_player_income_pct(&self, player: PlayerId, team: TeamId) -> u32 {
        let global = u32::from(self.income_multiplier_pct);
        let per_player = self
            .player_income_multiplier_pct
            .get(&player.0)
            .copied()
            .or_else(|| self.team_income_multiplier_pct.get(&team.0).copied())
            .unwrap_or(100);
        let mult = u32::from(per_player);
        if global == 0 || mult == 0 {
            return 0;
        }
        (global.saturating_mul(mult) / 100).max(1)
    }

    /// Resolves the effective [`StartingUnitsPreset`] for `player`, checking per-player overrides
    /// in [`Self::player_starting_units`] before falling back to [`Self::starting_units`].
    #[must_use]
    pub fn effective_starting_units(&self, player: PlayerId) -> StartingUnitsPreset {
        self.player_starting_units
            .get(&player.0)
            .copied()
            .unwrap_or(self.starting_units)
    }

    /// Returns `true` if `player` explicitly opted out of shared unit control.
    #[must_use]
    pub fn is_player_share_opt_out(&self, player: PlayerId) -> bool {
        self.share_opt_out_players.contains(&player.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_config_effective_team_income_pct_matches_rw_tiers_and_edges() {
        let mut cfg = MatchConfig::default();
        assert!(cfg.team_income_multiplier_pct.is_empty());
        assert_eq!(cfg.effective_team_income_pct(TeamId(0)), 100);
        assert_eq!(cfg.effective_team_income_pct(TeamId(1)), 100);

        cfg.team_income_multiplier_pct
            .insert(0, AI_INCOME_PCT_VERY_EASY);
        cfg.team_income_multiplier_pct.insert(1, AI_INCOME_PCT_EASY);
        cfg.team_income_multiplier_pct
            .insert(2, AI_INCOME_PCT_MEDIUM);
        cfg.team_income_multiplier_pct.insert(3, AI_INCOME_PCT_HARD);
        cfg.team_income_multiplier_pct
            .insert(4, AI_INCOME_PCT_VERY_HARD);
        cfg.team_income_multiplier_pct
            .insert(5, AI_INCOME_PCT_IMPOSSIBLE);

        assert_eq!(cfg.effective_team_income_pct(TeamId(0)), 40);
        assert_eq!(cfg.effective_team_income_pct(TeamId(1)), 70);
        assert_eq!(cfg.effective_team_income_pct(TeamId(2)), 100);
        assert_eq!(cfg.effective_team_income_pct(TeamId(3)), 140);
        assert_eq!(cfg.effective_team_income_pct(TeamId(4)), 180);
        assert_eq!(cfg.effective_team_income_pct(TeamId(5)), 370);
        assert_eq!(cfg.effective_team_income_pct(TeamId(6)), 100);

        // Combines with global income_multiplier_pct cleanly.
        cfg.income_multiplier_pct = 150;
        assert_eq!(cfg.effective_team_income_pct(TeamId(5)), 555);
        assert_eq!(cfg.effective_team_income_pct(TeamId(6)), 150);

        // Small positive multipliers clamp to >= 1.
        cfg.income_multiplier_pct = 5;
        cfg.team_income_multiplier_pct.insert(7, 5);
        assert_eq!(cfg.effective_team_income_pct(TeamId(7)), 1);

        // Explicit 0 yields 0 (either per-team or global).
        cfg.team_income_multiplier_pct.insert(8, 0);
        assert_eq!(cfg.effective_team_income_pct(TeamId(8)), 0);
        cfg.income_multiplier_pct = 0;
        assert_eq!(cfg.effective_team_income_pct(TeamId(5)), 0);

        // Deterministic postcard serialization round-trip preserves per-team multipliers.
        let bytes = postcard::to_allocvec(&cfg).expect("serialize MatchConfig");
        let decoded: MatchConfig = postcard::from_bytes(&bytes).expect("deserialize MatchConfig");
        assert_eq!(decoded, cfg);
    }

    #[test]
    fn fog_mode_parsing_sync_and_match_config_canonical_field() {
        assert_eq!(FogMode::default(), FogMode::Los);
        assert_eq!(FogMode::from_mode_str("none"), Some(FogMode::None));
        assert_eq!(FogMode::from_mode_str("OFF"), Some(FogMode::None));
        assert_eq!(FogMode::from_mode_str("regular"), Some(FogMode::Regular));
        assert_eq!(FogMode::from_mode_str("classic"), Some(FogMode::Regular));
        assert_eq!(FogMode::from_mode_str("los"), Some(FogMode::Los));
        assert_eq!(FogMode::from_mode_str("line_of_sight"), Some(FogMode::Los));
        assert_eq!(FogMode::from_mode_str("unknown"), None);
        assert_eq!(FogMode::None.as_str(), "none");
        assert_eq!(FogMode::Regular.as_str(), "regular");
        assert_eq!(FogMode::Los.as_str(), "los");

        // default_skirmish leaves fog_mode = None so scenarios may supply a map fog rule,
        // otherwise effective_fog_mode() defaults to Los.
        let mut cfg = MatchConfig::default_skirmish(7, "canonical_fog");
        assert_eq!(cfg.fog_mode, None);
        assert_eq!(cfg.effective_fog_mode(), FogMode::Los);

        // Explicit set_fog_mode updates the single fog_mode field across all 3 modes.
        cfg.set_fog_mode(FogMode::Regular);
        assert_eq!(cfg.fog_mode, Some(FogMode::Regular));
        assert_eq!(cfg.effective_fog_mode(), FogMode::Regular);

        cfg.set_fog_mode(FogMode::None);
        assert_eq!(cfg.fog_mode, Some(FogMode::None));
        assert_eq!(cfg.effective_fog_mode(), FogMode::None);

        cfg.set_fog_mode(FogMode::Los);
        assert_eq!(cfg.fog_mode, Some(FogMode::Los));
        assert_eq!(cfg.effective_fog_mode(), FogMode::Los);

        // Postcard round-trip preserves explicit FogMode::Regular.
        cfg.set_fog_mode(FogMode::Regular);
        let bytes = postcard::to_allocvec(&cfg).expect("serialize MatchConfig");
        let decoded: MatchConfig = postcard::from_bytes(&bytes).expect("deserialize MatchConfig");
        assert_eq!(decoded, cfg);
        assert_eq!(decoded.effective_fog_mode(), FogMode::Regular);
    }

    #[test]
    fn win_condition_from_rule_str_aligns_hq_kill_and_none_with_game_modes() {
        assert_eq!(
            WinCondition::from_rule_str("hq_kill"),
            WinCondition::CommandCenterOnly
        );
        assert_eq!(
            WinCondition::from_rule_str("HQ_KILL"),
            WinCondition::CommandCenterOnly
        );
        assert_eq!(
            WinCondition::from_rule_str("command_center_only"),
            WinCondition::CommandCenterOnly
        );
        assert_eq!(
            WinCondition::from_rule_str("cc_only"),
            WinCondition::CommandCenterOnly
        );
        assert_eq!(
            WinCondition::from_rule_str("regicide"),
            WinCondition::CommandCenterOnly
        );
        assert_eq!(
            WinCondition::from_rule_str("none"),
            WinCondition::CustomScript
        );
        assert_eq!(
            WinCondition::from_rule_str(" NONE "),
            WinCondition::CustomScript
        );
        assert_eq!(
            WinCondition::from_rule_str("custom_script"),
            WinCondition::CustomScript
        );
        assert_eq!(
            WinCondition::from_rule_str("annihilation"),
            WinCondition::Annihilation
        );
        assert_eq!(
            WinCondition::from_rule_str("standard"),
            WinCondition::AllFactoriesAndBuilders
        );
    }

    #[test]
    fn starting_units_preset_revealed_map_zero_credits_and_default_stance() {
        assert_eq!(Stance::default(), Stance::HoldPosition);
        assert_ne!(Stance::ReturnFire, Stance::HoldFire);

        assert_eq!(StartingUnitsPreset::default(), StartingUnitsPreset::Default);
        assert_eq!(
            StartingUnitsPreset::from_preset_str("small_army"),
            Some(StartingUnitsPreset::SmallArmy)
        );
        assert_eq!(
            StartingUnitsPreset::from_preset_str("3_engineers"),
            Some(StartingUnitsPreset::ThreeEngineers)
        );
        assert_eq!(
            StartingUnitsPreset::from_preset_str("three_engineers_no_cc"),
            Some(StartingUnitsPreset::ThreeEngineersNoCc)
        );
        assert_eq!(
            StartingUnitsPreset::from_preset_str("experimental_spider"),
            Some(StartingUnitsPreset::ExperimentalSpider)
        );
        assert_eq!(StartingUnitsPreset::from_preset_str("unknown"), None);
        assert_eq!(StartingUnitsPreset::SmallArmy.as_str(), "small_army");

        let mut cfg = MatchConfig::default_skirmish(11, "preset_test");
        cfg.starting_credits = 0;
        cfg.starting_units = StartingUnitsPreset::ThreeEngineersNoCc;
        cfg.revealed_map = true;

        let bytes = postcard::to_allocvec(&cfg).expect("serialize MatchConfig");
        let decoded: MatchConfig = postcard::from_bytes(&bytes).expect("deserialize MatchConfig");
        assert_eq!(decoded.starting_credits, 0);
        assert_eq!(
            decoded.starting_units,
            StartingUnitsPreset::ThreeEngineersNoCc
        );
        assert!(decoded.revealed_map);
    }

    #[test]
    fn ping_kind_and_modular_slot_action_round_trip() {
        assert_eq!(postcard::to_allocvec(&PingKind::Alert).unwrap(), vec![0]);
        assert_eq!(postcard::to_allocvec(&PingKind::Attack).unwrap(), vec![1]);
        assert_eq!(postcard::to_allocvec(&PingKind::Defend).unwrap(), vec![2]);
        assert_eq!(postcard::to_allocvec(&PingKind::Build).unwrap(), vec![3]);

        // All 11 tactical ping variants round-trip deterministically.
        let all_pings = [
            PingKind::Alert,
            PingKind::Attack,
            PingKind::Defend,
            PingKind::Build,
            PingKind::Upgrade,
            PingKind::Ok,
            PingKind::No,
            PingKind::Happy,
            PingKind::Sad,
            PingKind::Retreat,
            PingKind::Nuke,
        ];
        for (idx, &kind) in all_pings.iter().enumerate() {
            let bytes = postcard::to_allocvec(&kind).unwrap();
            assert_eq!(bytes, vec![u8::try_from(idx).unwrap()]);
            let decoded: PingKind = postcard::from_bytes(&bytes).unwrap();
            assert_eq!(decoded, kind);
        }

        // PlayerCommand::ModularSlotAction round-trips cleanly.
        let cmd = PlayerCommand::ModularSlotAction {
            unit: UnitId::new(42, 3),
            slot_index: 5,
            action: ModularSlotAction::Install(ModularSlotKind::AntiNuke),
        };
        let bytes = postcard::to_allocvec(&cmd).unwrap();
        let decoded: PlayerCommand = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, cmd);

        // Non-weapon Modular Spider slots have 3000 HP; ShieldGen emits discrete +30/60t pulses
        // (+30/s effective rate, 0 continuous bonus so continuous physics never double-counts).
        assert_eq!(ModularSlotKind::Fabricator.max_hp(), 3_000);
        assert_eq!(ModularSlotKind::LaserDefense.max_hp(), 3_000);
        assert_eq!(ModularSlotKind::AntiNuke.max_hp(), 3_000);
        assert_eq!(ModularSlotKind::Speed.max_hp(), 3_000);
        assert_eq!(ModularSlotKind::Blink.max_hp(), 3_000);
        assert_eq!(ModularSlotKind::ShieldGen.shield_pulse_amount(), 30);
        assert_eq!(ModularSlotKind::ShieldGen.shield_pulse_interval_ticks(), 60);
        assert_eq!(
            ModularSlotKind::ShieldGen.effective_shield_regen_per_sec(),
            Fixed::from_int(30)
        );
        assert_eq!(
            ModularSlotKind::ShieldGen.shield_regen_bonus_per_sec(),
            Fixed::ZERO
        );
        assert_eq!(
            ModularSlotKind::Speed.effective_shield_regen_per_sec(),
            Fixed::ZERO
        );
        // Base AaTurret refunds $500 (not $1000).
        assert_eq!(ModularSlotKind::Empty.reclaim_refund(0), 0);
        assert_eq!(ModularSlotKind::AaTurret.reclaim_refund(2_000), 500);
        assert_eq!(ModularSlotKind::AaFlak.reclaim_refund(12_000), 6_000);
        assert_eq!(ModularSlotKind::AaTurretT2.reclaim_refund(18_000), 9_000);
        assert_eq!(ModularSlotKind::FabricatorT2.reclaim_refund(8_000), 3_500);
        assert_eq!(ModularSlotKind::FabricatorT2.upgrade_ticks(), 480);
        assert_eq!(ModularSlotKind::SmallGunT2.upgrade_ticks(), 960);
    }
}
