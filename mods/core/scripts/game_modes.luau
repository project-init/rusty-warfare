--!strict
-- The simulation owns victory. These hooks distribute scheduled economy grants.
rw.state.mode_active = rw.state.mode_active or "standard_skirmish"
rw.state.sudden_death_active = rw.state.sudden_death_active or false
rw.state.dividend_payouts = rw.state.dividend_payouts or 0

-- Eligibility is a property of the current world, including after a reload.
local function pay_commanders(ctx, credits: number)
	local players = ctx:active_players()
	if players ~= nil then
		for _, player in ipairs(players) do
			ctx:give_player_credits(player, credits)
		end
		return
	end
	-- Shared-treasury hosts expose one budget per active team.
	for _, team in ipairs(ctx:teams_with_units()) do
		if team ~= 255 then
			ctx:give_credits(team, credits)
		end
	end
end

-- The host dispatches only the grants due on this absolute simulation tick.
rw.on_mode_payout(function(ctx, event)
	local dividend = event.dividend_credits
	if dividend ~= nil and event.dividend_interval_ticks ~= nil then
		rw.state.dividend_payouts = event.tick / event.dividend_interval_ticks
		pay_commanders(ctx, dividend)
		ctx:emit_notification(
			"Income Wars syndicate dividend (+$" .. tostring(dividend) .. ") wired to all commanders",
			nil,
			"DIVIDEND PAYOUT",
			"info"
		)
	end
	local bonus = event.escalation_credit_bonus
	if bonus ~= nil then
		rw.state.sudden_death_active = true
		if event.tick == event.sudden_death_tick then
			ctx:emit_notification(
				"SUDDEN DEATH ACTIVE — Escalation protocols engaged!",
				nil,
				"SUDDEN DEATH",
				"critical"
			)
		end
		pay_commanders(ctx, bonus)
	end
end)
