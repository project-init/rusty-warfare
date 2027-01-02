--!strict
-- Rusty Warfare Core — Deterministic Runtime Abilities & Strategic Event Hooks
-- Executed inside the hardened Stage 2 sandboxed Luau VM (`rw-modding`).

rw.state.ability_casts = 0
rw.state.nuke_launches = 0
rw.state.emp_pulses = 0
rw.state.shield_overcharges = 0
rw.state.nano_repairs = 0

-- Native effects have already been applied by the simulation.
rw.on_ability(function(ctx, event)
	rw.state.ability_casts += 1
	if event.effect == "shield_boost" then
		rw.state.shield_overcharges += 1
		ctx:emit_notification("Capacitor overcharge active — shield matrix reinforced", event.team, "OVERCHARGE", "info")
	elseif event.effect == "emp" then
		rw.state.emp_pulses += 1
		ctx:emit_notification("EMP shockwave discharged — enemy shields disrupted", event.team, "EMP PULSE", "alert")
	elseif event.effect == "area_heal" then
		rw.state.nano_repairs += 1
		ctx:emit_notification("Emergency nanite repair burst deployed", event.team, "NANO REPAIR", "info")
	end
end)

rw.on_death(function(_, event)
	local key = "team_" .. tostring(event.team) .. "_losses"
	rw.state[key] = (rw.state[key] or 0) + 1
end)

-- A launch is announced once, when a warhead actually leaves its launcher.
rw.on_fire(function(ctx, event)
	if event.kind == "nuke" then
		rw.state.nuke_launches += 1
		ctx:emit_notification("INCOMING STRATEGIC WARHEAD DETECTED ON RADAR", nil, "NUKE ALERT", "critical")
	end
end)
