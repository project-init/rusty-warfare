//! Consolidated integration test binary for `client`.

#[path = "../common/mod.rs"]
mod common;

mod client_scenario_fog_regressions;
mod client_tests;
mod continuation;
mod controls_parity_tests;
mod desktop_regressions;
mod fow_visibility_tests;
mod hud_layout_tests;
mod launch_checks;
mod match_integrity;
mod mp_e2e_comprehensive_tests;
mod multiplayer_match_tests;
mod nostr_nat_punch_tests;
mod p3_wave32c_client_regressions;
mod p4_wave42c_client_regressions;
mod parity_ux_net_tests;
mod product_workflows;
mod review_regressions_tests;
mod w13_hud_ux_tests;
mod w14_ui_regressions_tests;
mod w15_parity_ui_tests;
mod w16_ui_controls_menus_tests;
mod w17_client_coverage_tests;
mod w18_client_fixes_tests;
mod wave3_ui_audit_regressions;
mod wave3b_client_audit_regressions;
mod wave_d_client_regressions;
mod wave_r5_input_advisor_regressions;
mod wave_w3a_client_controls_regressions;
