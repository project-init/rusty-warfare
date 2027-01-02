//! JSON representation of the two externally tagged command enums. Keep required
//! fields on the payload, and require exactly one tag at the envelope boundary.
use serde_json::{Map, Value, json};

use super::{MAX_REFINE_ROUTE_WAYPOINTS, MAX_SANDBOX_SPAWN_COUNT};

fn unsigned(max: u64) -> Value {
    json!({"type":"integer","minimum":0,"maximum":max})
}

fn optional(value: &Value) -> Value {
    json!({"anyOf":[value,{"type":"null"}]})
}

fn object(fields: &[(&str, Value)], optional_fields: &[&str]) -> Value {
    let mut properties = Map::new();
    let mut required = Vec::new();
    for (name, value) in fields {
        properties.insert((*name).to_owned(), value.clone());
        if !optional_fields.contains(name) {
            required.push(name);
        }
    }
    json!({"type":"object","additionalProperties":false,"properties":properties,"required":required})
}

fn point() -> Value {
    let coord = json!({"type":"integer","minimum":i32::MIN,"maximum":i32::MAX});
    object(&[("x", coord.clone()), ("y", coord)], &[])
}

fn handle() -> Value {
    let index = unsigned(u32::MAX.into());
    object(&[("index", index.clone()), ("generation", index)], &[])
}

fn module_action() -> Value {
    let kind = json!({"enum":["Empty","SmallGun","SmallGunT2","GunTurret","GunTurretT2",
        "Artillery","Lightning","AaTurret","AaTurretT2","AaFlak","Fabricator","FabricatorT2",
        "ShieldGen","LaserDefense","AntiNuke","Speed","Blink"]});
    let cancel_kind = json!({"oneOf":[
        {"const":"Reclaim"},
        {"const":"BuildInterceptor"},
        object(&[("Upgrade",kind.clone())],&[])
    ]});
    json!({"oneOf":[
        {"const":"Reclaim"},
        {"const":"Cancel"},
        {"const":"BuildInterceptor"},
        {"const":"ToggleAntiNuke"},
        object(&[("Install",kind.clone())],&[]),
        object(&[("Upgrade",kind)],&[]),
        object(&[("CancelKind",cancel_kind)],&[])
    ]})
}

fn cancel_work_target() -> Value {
    let unit_type = unsigned(u16::MAX.into());
    json!({"oneOf":[
        {"const":"BuildNuke"},
        {"const":"BuildAntiNuke"},
        {"const":"Revert"},
        {"const":"Sell"},
        {"const":"BlinkUpgrade"},
        {"const":"BeeExplode"},
        {"const":"LaunchNuke"},
        {"const":"LaunchScoutPod"},
        {"const":"CastBlink"},
        {"const":"DeployConvert"},
        {"const":"TransformConvert"},
        {"const":"NautilusSubmerge"},
        object(&[("ProduceUnit",unit_type.clone())],&[]),
        object(&[("Upgrade",unit_type)],&[])
    ]})
}

const DIRECTIVE: &[&str] = &[
    "posture",
    "target_priority",
    "attack_sector",
    "defend_sector",
    "preferred_domain",
    "updated_tick",
];

fn field(tag: &str, name: &str, replay: bool) -> Value {
    match name {
        "units" | "builders" | "passengers" | "transports" => {
            json!({"type":"array","minItems":1,"items":handle()})
        }
        "target" if tag == "LaunchNuke" => point(),
        "target" | "silo" | "launcher" | "factory" | "unit" | "spider" | "structure"
        | "transport" | "passenger" => handle(),
        "point" | "destination" | "pos" | "tile" => point(),
        "waypoints" => {
            json!({"type":"array","minItems":1,"maxItems":MAX_REFINE_ROUTE_WAYPOINTS,"items":point()})
        }
        "target_point" | "attack_sector" | "defend_sector" => optional(&point()),
        "target_unit" | "target_wreck" => optional(&handle()),
        "squad_id" => optional(&unsigned(u32::MAX.into())),
        "order_id" | "updated_tick" | "tick" => unsigned(u64::MAX),
        "team" if matches!(tag, "SandboxSetFreezeAi" | "SandboxSetInvincible") => {
            optional(&unsigned(u8::MAX.into()))
        }
        "team" | "owner" | "new_team" | "player" => unsigned(u8::MAX.into()),
        "unit_type" | "target_type" | "structure_type" | "ability" => unsigned(u16::MAX.into()),
        "ticks" | "generation" => unsigned(u32::MAX.into()),
        "count" => json!({"type":"integer","minimum":1,"maximum":MAX_SANDBOX_SPAWN_COUNT}),
        "slot_index" if tag == "CancelProduction" => unsigned(u16::MAX.into()),
        "slot_index" | "slot" => unsigned(5),
        "tool" => json!({"enum":["Clone","Kill","Delete","FinishQueue"]}),
        "action" if tag == "CancelWorkAction" => cancel_work_target(),
        "action" => module_action(),
        "queued" | "enabled" | "submerged" | "opt_out" | "attack_move" | "replace_near_tail" => {
            json!({"type":"boolean"})
        }
        "delta" => json!({"type":"integer","minimum":i32::MIN,"maximum":i32::MAX}),
        "radius" => unsigned(i32::MAX.cast_unsigned().into()),
        "shield" => optional(&unsigned(i32::MAX.cast_unsigned().into())),
        "hp" => json!({"type":"integer","minimum":1,"maximum":i32::MAX}),
        "mode" if replay => unsigned(2),
        "mode" => json!({"enum":["Move","AttackMove","Patrol"]}),
        "policy" => {
            json!({"enum":["Direct","ForcedDirect","SafeFlank","StageEscort","HoldSafe","Retreat"]})
        }
        "formation" => json!({"enum":["Default","TanksFront","SpreadAntiSplash","TightColumn"]}),
        "stance" => {
            json!({"enum":["Aggressive","Defensive","HoldPosition","ReturnFire","HoldFire","Scout"]})
        }
        "kind" => {
            json!({"enum":["Alert","Attack","Defend","Build","Upgrade","Ok","No","Happy","Sad","Retreat","Nuke"]})
        }
        "directive" => payload(tag, DIRECTIVE, false),
        "posture" => {
            json!({"enum":["Boom","Harass","Turtle","TimingPush","AllIn","TechRush","CounterAir","CounterNaval"]})
        }
        "target_priority" => {
            json!({"enum":["Nearest","HighestThreat","LowestHealth","AntiAir","AntiArmor","Structure","Experimental"]})
        }
        "preferred_domain" => {
            optional(&json!({"enum":["Land","Naval","Hover","Amphibious","Air"]}))
        }
        _ => unreachable!("unregistered command field {name}"),
    }
}

fn payload(tag: &str, names: &[&str], replay: bool) -> Value {
    let mut fields: Vec<_> = names
        .iter()
        .map(|&name| (name, field(tag, name, replay)))
        .collect();
    if replay {
        fields.push(("tick", unsigned(u64::MAX)));
    }
    let mut opts = vec![
        "target_point",
        "target_unit",
        "target_wreck",
        "squad_id",
        "attack_sector",
        "defend_sector",
        "preferred_domain",
        "shield",
        "tick",
    ];
    if matches!(tag, "SandboxSetFreezeAi" | "SandboxSetInvincible") {
        opts.push("team");
    }
    object(&fields, &opts)
}

fn tagged(tag: &str, value: Value, replay: bool) -> Value {
    if replay {
        object(&[(tag, value), ("tick", unsigned(u64::MAX))], &["tick"])
    } else {
        object(&[(tag, value)], &[])
    }
}

fn stamp() -> Value {
    let mut commands = vec![json!({"const":"Surrender"})];
    for &(tag, names) in PLAYER_FIELDS.iter().chain(SHARED_FIELDS) {
        commands.push(tagged(tag, payload(tag, names, false), false));
    }
    object(
        &[
            ("tick", unsigned(u64::MAX)),
            ("sequence", unsigned(u32::MAX.into())),
            ("player", unsigned(u8::MAX.into())),
            ("command", json!({"oneOf":commands})),
        ],
        &[],
    )
}

pub(super) fn canonical() -> Value {
    let stamped = stamp();
    let mut variants = vec![
        stamped.clone(),
        tagged("Stamped", stamped.clone(), true),
        tagged("EnqueuePending", stamped, true),
    ];
    for &(tag, names) in REPLAY_FIELDS {
        variants.push(tagged(tag, payload(tag, names, true), true));
    }
    for &(tag, names) in SHARED_FIELDS {
        let mut fields = vec!["team"];
        fields.extend_from_slice(names);
        variants.push(tagged(tag, payload(tag, &fields, true), true));
    }
    json!({"oneOf":variants,"description":"StampedCommand or ReplayCommand. For an unstamped command, tick may be adjacent to the tag or inside its payload. All supplied ticks must agree."})
}

type Fields = &'static [(&'static str, &'static [&'static str])];

const SHARED_FIELDS: Fields = &[
    ("RefineRoute", &["order_id", "units", "waypoints", "policy"]),
    ("UpgradeStructure", &["structure", "target_type"]),
    ("RevertStructure", &["structure"]),
    ("SellStructure", &["structure"]),
    ("CancelUpgrade", &["structure"]),
    ("CancelConstruction", &["structure"]),
    ("RepairQueued", &["builders", "target", "queued"]),
    ("ReclaimQueued", &["builders", "point", "queued"]),
    ("SetRallyMode", &["factory", "destination", "mode"]),
    ("SetRallyTarget", &["factory", "target"]),
    ("GuardQueued", &["units", "target", "queued"]),
    (
        "LoadTransportQueued",
        &["transport", "passengers", "queued"],
    ),
    (
        "UnloadTransportQueued",
        &["transport", "destination", "queued"],
    ),
    ("QueueNukeMissile", &["silo", "count"]),
    ("QueueAntiNuke", &["launcher", "count"]),
    ("SetSubmerged", &["units", "submerged"]),
];

const PLAYER_FIELDS: Fields = &[
    (
        "Move",
        &["order_id", "units", "destination", "policy", "queued"],
    ),
    (
        "AttackMove",
        &["order_id", "units", "destination", "policy", "queued"],
    ),
    ("Patrol", &["units", "destination", "queued"]),
    ("Stop", &["units"]),
    (
        "AttackAttachment",
        &["units", "target", "slot", "generation", "queued"],
    ),
    ("BlinkFromSlot", &["spider", "slot", "destination"]),
    ("AttackTarget", &["units", "target", "queued"]),
    ("Guard", &["units", "target"]),
    (
        "BuildStructure",
        &["builders", "structure_type", "tile", "queued"],
    ),
    ("QueueProduction", &["factory", "unit_type", "count"]),
    ("CancelProduction", &["factory", "slot_index"]),
    ("SetRally", &["factory", "destination"]),
    ("SetFormation", &["units", "formation"]),
    ("SetStance", &["units", "stance"]),
    (
        "UseAbility",
        &["units", "ability", "target_point", "target_unit"],
    ),
    ("Repair", &["builders", "target"]),
    ("Reclaim", &["builders", "point"]),
    ("LoadTransport", &["transport", "passengers"]),
    ("UnloadTransport", &["transport", "destination"]),
    ("LaunchNuke", &["silo", "target"]),
    (
        "MoveSquad",
        &[
            "order_id",
            "units",
            "destination",
            "policy",
            "formation",
            "queued",
        ],
    ),
    ("TeamPing", &["point", "kind"]),
    ("ModularSlotAction", &["unit", "slot_index", "action"]),
    ("AiDirectiveUpdate", &["directive"]),
    ("SetShareOptOut", &["opt_out"]),
    (
        "DesktopMove",
        &[
            "order_id",
            "units",
            "destination",
            "policy",
            "formation",
            "attack_move",
            "queued",
            "replace_near_tail",
        ],
    ),
    ("PickupPassenger", &["transports", "passenger", "queued"]),
    (
        "ReclaimTarget",
        &["builders", "target_wreck", "target_unit", "queued"],
    ),
    ("CancelWorkAction", &["factory", "action"]),
    ("UnloadTransportNow", &["transports"]),
    ("CancelUnloadTransport", &["transports"]),
];

const REPLAY_FIELDS: Fields = &[
    (
        "MoveSquad",
        &[
            "team",
            "order_id",
            "squad_id",
            "units",
            "destination",
            "policy",
            "formation",
            "queued",
        ],
    ),
    (
        "AiDirectiveUpdate",
        &[
            "team",
            "posture",
            "target_priority",
            "attack_sector",
            "defend_sector",
            "preferred_domain",
            "updated_tick",
        ],
    ),
    (
        "ModularSlotAction",
        &["team", "spider", "slot_index", "action"],
    ),
    ("SandboxSpawnUnit", &["team", "unit_type", "pos", "count"]),
    (
        "SandboxSpawnUnitOwned",
        &["team", "owner", "unit_type", "pos", "count"],
    ),
    ("SandboxGrantCredits", &["team", "delta"]),
    ("SandboxCompleteConstruction", &["unit"]),
    ("SandboxDestroyUnit", &["unit"]),
    ("SandboxSetTeam", &["unit", "new_team"]),
    ("SandboxRevealFog", &["team", "enabled"]),
    ("SandboxSetHealth", &["unit", "hp", "shield"]),
    ("SandboxStockpileOrdnance", &["unit", "count"]),
    ("SandboxKillAt", &["pos", "radius"]),
    ("SandboxDeleteAt", &["pos", "radius"]),
    ("SandboxCloneAt", &["pos", "count"]),
    ("SandboxFinishQueueAt", &["pos", "radius"]),
    ("SandboxDropNuke", &["pos", "team"]),
    ("SandboxSetInvincible", &["team", "enabled"]),
    ("SandboxSetFreezeAi", &["team", "ticks"]),
    ("SandboxBrush", &["pos", "tool"]),
    ("SandboxCycleAlliance", &["player"]),
    ("SandboxSetUnitTeamAt", &["pos", "radius", "new_team"]),
];
