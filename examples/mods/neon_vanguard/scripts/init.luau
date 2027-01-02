--!strict
-- Neon Vanguard — Example Stage-2 Deterministic Luau Runtime Script
-- Uses zero hardcoded numeric IDs: resolves prototypes dynamically via ctx:resolve_*.

rw.state.vanguard_matches = rw.state.vanguard_matches or 0
rw.state.vanguard_built = rw.state.vanguard_built or 0
rw.state.vanguard_overdrives = rw.state.vanguard_overdrives or 0

rw.on_match_start(function(ctx, ev)
	rw.state.vanguard_matches = (rw.state.vanguard_matches or 0) + 1
	local size = ctx:map_size()
	rw.state.vanguard_map_w = size.width
	rw.state.vanguard_map_h = size.height
	ctx:emit_notification(
		"Vanguard Armory online (" .. tostring(size.width) .. "x" .. tostring(size.height) .. ")",
		nil,
		"NEON VANGUARD",
		"info"
	)
end)

rw.on_build_complete(function(ctx, ev)
	local striker_type = ctx:resolve_unit_type("neon_vanguard:rail_striker")
	if striker_type ~= nil and ev.unit_type == striker_type then
		rw.state.vanguard_built = (rw.state.vanguard_built or 0) + 1
		ctx:give_credits(ev.team, 25)
	end
end)

rw.on_ability(function(ctx, ev)
	local overdrive_id = ctx:resolve_ability("neon_vanguard:vanguard_overdrive")
	if overdrive_id == nil or ev.ability ~= overdrive_id then
		return
	end
	if ctx:unit_code_name(ev.caster) ~= "neon_vanguard:rail_striker" then
		return
	end
	rw.state.vanguard_overdrives = (rw.state.vanguard_overdrives or 0) + 1
	ctx:add_shield(ev.caster, 180)
	ctx:heal_unit(ev.caster, 120)
	ctx:emit_notification(
		"Rail Striker capacitor surged (+180 shield, +120 HP)",
		ev.team,
		"VANGUARD OVERDRIVE",
		"info"
	)
end)
