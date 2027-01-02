-- Keep inherited settings off the record until the first assignment. Even
-- assigning the previous value now produces a raw key. At readback a written
-- field supersedes an inherited sibling, while two writes keep both fields.
local data, sorted = ...
local inherited = setmetatable({}, {__mode="k"})
local sibling = setmetatable({}, {__mode="k"})
local turret_owner = setmetatable({}, {__mode="k"})
local reload = {"reload_ticks", "reload_seconds", "reload_delay_ticks_f32"}
local function written(t, group)
    for _, key in group do
        if rawget(t, key) ~= nil then return true end
    end
    return false
end
local reading = false

local function index(t, key)
    local defaults = inherited[t]
    if not defaults or defaults[key] == nil then return nil end
    if reading then
        if written(t, sibling[t][key]) then return nil end
        -- A mount can override both the regular and deployed weapon delays.
        -- Keep explicit mount edits, but drop stale overrides on a weapon edit.
        local owner = turret_owner[t]
        if owner and (key == "reload_delay_ticks_f32" or key == "deployed_delay_ticks_f32" or key == "reload_ticks" or key == "reload_seconds") then
            local name = rawget(t, "weapon")
            if type(name) == "string" and type(data.weapons) == "table" then
                local weapon = if string.find(name, ":", 1, true) then data.weapons[name]
                    else data.weapons[owner .. ":" .. name] or data.weapons["core:" .. name]
                if type(weapon) == "table" and written(weapon, reload) then return nil end
            end
        end
    end
    return defaults[key]
end

local function assign(t, key, value)
    rawset(t, key, value)
    local defaults = inherited[t]
    if defaults then defaults[key] = nil end
    return t
end

local mt = table.freeze({__index=index, __newindex=assign})
local function track(t, fields)
    if not t then return end
    local defaults = {}
    local groups = {}
    for _, group in fields do
        for _, key in group do
            groups[key] = group
            defaults[key], t[key] = t[key], nil
        end
    end
    sibling[t] = groups
    inherited[t] = defaults
    setmetatable(t, mt)
end

local builds = {{"build_ticks", "build_seconds"}}
local mount = {
    {"warmup_ticks", "warmup_seconds"},
    {"reload_ticks", "reload_seconds", "reload_delay_ticks_f32"},
    {"deployed_delay_ticks_f32"},
}
local unit = {
    {"build_time_ticks", "build_time_seconds"},
    {"turn_rate_per_tick", "turn_rate_deg_per_sec"},
    {"deploy_ticks", "deploy_seconds"},
    {"undeploy_ticks", "undeploy_seconds"},
    {"shield_regen_delay_ticks", "shield_regen_delay_seconds"},
}
for _, u in data.units do
    track(u, unit)
    track(u.nuke_spec, builds)
    track(u.anti_nuke_spec, builds)
    for _, turret in u.turrets do
        track(turret, mount)
        turret_owner[turret] = u.source_mod
    end
end
for _, w in data.weapons do
    track(w, {reload,{"ramped_reload_ticks","ramped_reload_seconds"}})
end
for _, a in data.abilities do track(a, {{"cooldown_ticks","cooldown_seconds"}}) end

-- Keep table utilities consistent with field reads. Clones inherit the same
-- values and write history but subsequent edits are independent.
local lib = table.clone(table)
function lib.clone(t)
    local copy = table.clone(t)
    if inherited[t] then
        inherited[copy] = table.clone(inherited[t])
        sibling[copy], turret_owner[copy] = sibling[t], turret_owner[t]
    end
    return copy
end
function lib.clear(t)
    table.clear(t)
    if inherited[t] then table.clear(inherited[t]) end
end
local function merge(t, defaults)
    for k,v in defaults do rawset(t, k, v) end
    return t
end
local function replace_meta(t, new)
    if not inherited[t] then return setmetatable(t, new) end
    if new == nil then return setmetatable(t, mt) end
    -- Preserve write tracking when a patch adds its own fallback methods.
    local custom = table.clone(new)
    local lookup, write = rawget(new, "__index"), rawget(new, "__newindex")
    custom.__index = function(record, k)
        if inherited[record] and inherited[record][k] ~= nil then return index(record, k) end
        if type(lookup) == "function" then return lookup(record, k) end
        if lookup ~= nil then return lookup[k] end
        return nil
    end
    custom.__newindex = function(record, k, v)
        if write == nil or (inherited[record] and inherited[record][k] ~= nil) then return assign(record, k, v) end
        if type(write) == "function" then return write(record, k, v) end
        write[k] = v
    end
    return setmetatable(t, custom)
end
local function read(t, k)
    local value = rawget(t, k)
    if value == nil and inherited[t] then return inherited[t][k] end
    return value
end
local function iterate(t)
    if not inherited[t] then return sorted(t) end
    local next_key = sorted(merge(table.clone(t), inherited[t]))
    return function()
        local k = next_key()
        if k ~= nil then return k, t[k] end
    end
end
return function() reading = true end, iterate, table.freeze(lib), read, assign, replace_meta
