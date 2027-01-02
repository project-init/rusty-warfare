-- Neon Vanguard load-time patch demonstrating declarative Stage-1 prototype patching.
local striker = data.units["neon_vanguard:rail_striker"]
if striker ~= nil then
	striker.max_hp = 1650
end

local land_factory_t2 = data.units["core:land_factory_t2"]
if land_factory_t2 ~= nil then
	local roster = land_factory_t2.can_produce or {}
	local present = false
	for _, code in ipairs(roster) do
		if code == "neon_vanguard:rail_striker" then
			present = true
			break
		end
	end
	if not present then
		table.insert(roster, "neon_vanguard:rail_striker")
	end
	land_factory_t2.can_produce = roster
end
