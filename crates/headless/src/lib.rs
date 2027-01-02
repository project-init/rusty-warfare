//! Pure-Rust stdio MCP server, mod authoring CLI, and deterministic headless soak runner for **Rusty Warfare**.

#![forbid(unsafe_code)]
#![recursion_limit = "256"]

mod maps;
pub mod mcp;
pub mod mcp_commands;
pub mod mcp_resources;
pub mod mod_bridge;
pub mod mod_cli;
pub mod paths;
pub mod render_frame;
pub mod soak;

pub use mcp::{
    MAX_ACTIVE_MATCHES, MAX_MCP_LINE_BYTES, MAX_MCP_STEP_TICKS, MCP_PROTOCOL_VERSION,
    MCP_TOOL_NAMES, McpServer, McpServerError, tool_definitions,
};
pub use mcp_commands::{
    CommandRejection, HeadlessCommand, MAX_SANDBOX_SPAWN_COUNT, SHORTHAND_COMMAND_TYPES,
    diagnose_build_placement, issue_commands_item_schema,
};
pub use mcp_resources::{MCP_RESOURCE_URIS, resource_definitions};
pub use mod_bridge::{LuauModSink, SandboxCheckReport, run_sandbox_kill_switch_checks};
pub use mod_cli::{ModCheckEntry, ModCheckReport, ModInitReport, run_mod_check, run_mod_init};
pub use render_frame::{
    RenderFrameRequest, RenderedFrame, encode_base64, encode_rgba_png, render_world_frame_png,
};
pub use soak::{
    FULL_MATCH_TICKS_30_MIN, FULL_SOAK_MATCH_COUNT, SoakConfig, SoakMatchResult, SoakSuiteReport,
    read_process_rss_mb, run_soak_suite,
};
