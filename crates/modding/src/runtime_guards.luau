-- Native iterator cursors and suspended stacks are opaque to a table snapshot.
-- Keep cursors in recoverable bindings, and keep stacks local to one invocation.
local record, scope, sorted_keys = ...
local captures = setmetatable({}, {__mode="k"})
local function track(callback, getter)
    captures[callback] = getter
    return callback
end

local state, clear = {}, table.clear
function table.clear(t)
    if rawequal(t, state) then error("cannot clear shared rw.state", 2) end
    clear(t)
end

local gmatch = string.gmatch
function string.gmatch(input, pattern)
    local next_match = gmatch(input, pattern)
    local consumed = 0
    local function restore(count)
        consumed, next_match = count, nil
    end
    return track(function()
        if not next_match then
            local replay = gmatch(input, pattern)
            for i = 1, consumed do replay() end
            next_match = replay
        end
        record(consumed, restore)
        consumed += 1
        return next_match()
    end, function() return input, pattern, consumed end)
end

local create, resume, close = coroutine.create, coroutine.resume, coroutine.close
local owners = setmetatable({}, {__mode="k"})
function coroutine.create(f)
    local thread = create(f)
    owners[thread] = scope()
    return thread
end
local function check_owner(thread)
    if owners[thread] ~= scope() then
        error("cannot resume or close a coroutine across hook boundaries", 3)
    end
end
function coroutine.resume(thread, ...)
    check_owner(thread)
    return resume(thread, ...)
end
function coroutine.close(thread)
    check_owner(thread)
    return close(thread)
end
local function unwrap(ok, ...)
    if not ok then error(..., 3) end
    return ...
end
function coroutine.wrap(f)
    local thread = coroutine.create(f)
    return function(...) return unwrap(coroutine.resume(thread, ...)) end
end

local function sorted(t)
    local keys, cursor = sorted_keys(t), 0
    local function restore(old) cursor = old end
    return track(function()
        record(cursor, restore)
        cursor += 1
        local key = keys[cursor]
        if key == nil then return nil, nil end
        local value = rawget(t, key)
        record(key)
        record(value)
        return key, value
    end, function() return keys, cursor, t end)
end

return sorted, track, captures, state
