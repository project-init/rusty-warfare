//! MCP `resources/list` and `resources/read` handlers exposing live Rusty Warfare
//! gameplay catalog, PC controls reference, modding SDK guide, and strict Luau `.d.luau` typedefs.

use std::fs::{self, File};
use std::io::Read as _;
use std::path::Path;

use rw_modding::generate_luau_typedefs;
use serde_json::{Value, json};

/// Maximum file size permitted when reading external `docs/*.md` files (`2 MiB`).
const MAX_DOC_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Embedded standalone fallback for `docs/CONTROLS.md`.
const EMBEDDED_CONTROLS_MD: &str = include_str!("../../../docs/CONTROLS.md");

/// Embedded standalone fallback for `docs/MODDING.md`.
const EMBEDDED_MODDING_MD: &str = include_str!("../../../docs/MODDING.md");

/// Canonical URIs advertised by MCP `resources/list`.
pub const MCP_RESOURCE_URIS: [&str; 4] = [
    "rw://catalog",
    "rw://controls",
    "rw://modding-api",
    "rw://typedefs.d.luau",
];

/// Returns the JSON array of resource descriptors for MCP `resources/list`.
#[must_use]
pub fn resource_definitions() -> Vec<Value> {
    vec![
        json!({
            "uri": "rw://catalog",
            "name": "Rusty Warfare Gameplay Catalog",
            "description": "Live JSON catalog of all discovered .tmx maps, unit combat/economy/tech-tree profiles, weapon combat stats, abilities, and game modes.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "rw://controls",
            "name": "Rusty Warfare PC Controls Reference",
            "description": "Complete Rusty Warfare PC keyboard shortcuts, camera controls, mouse interactions, and KeybindConfig rebinding guide.",
            "mimeType": "text/markdown"
        }),
        json!({
            "uri": "rw://modding-api",
            "name": "Rusty Warfare Modding SDK Guide",
            "description": "Declarative TOML unit/weapon/ability/game-mode schema, multi-turret & custom asset pipeline, Stage-1 patches.luau, and Stage-2 @rw/api Luau hook reference.",
            "mimeType": "text/markdown"
        }),
        json!({
            "uri": "rw://typedefs.d.luau",
            "name": "Rusty Warfare Luau LSP Type Definitions",
            "description": "Auto-generated strict Luau (.d.luau) definitions for @rw/api hooks, WorldView context methods, and Stage-1 patch tables.",
            "mimeType": "text/plain"
        }),
    ]
}

/// Resolves an MCP `resources/read` request for `uri`.
///
/// # Errors
/// Returns a JSON-RPC `(-32602, message)` error if `uri` is unknown or catalog generation fails.
pub fn read_resource<F>(uri: &str, build_catalog_json: F) -> Result<Value, (i32, String)>
where
    F: FnOnce() -> Result<Value, (i32, String)>,
{
    match uri {
        "rw://catalog" => {
            let catalog = build_catalog_json()?;
            let text =
                serde_json::to_string_pretty(&catalog).unwrap_or_else(|_| catalog.to_string());
            Ok(json!({
                "contents": [
                    {
                        "uri": "rw://catalog",
                        "mimeType": "application/json",
                        "text": text
                    }
                ]
            }))
        }
        "rw://controls" => {
            let text = read_doc_or_embedded("CONTROLS.md", EMBEDDED_CONTROLS_MD);
            Ok(json!({
                "contents": [
                    {
                        "uri": "rw://controls",
                        "mimeType": "text/markdown",
                        "text": text
                    }
                ]
            }))
        }
        "rw://modding-api" => {
            let text = read_doc_or_embedded("MODDING.md", EMBEDDED_MODDING_MD);
            Ok(json!({
                "contents": [
                    {
                        "uri": "rw://modding-api",
                        "mimeType": "text/markdown",
                        "text": text
                    }
                ]
            }))
        }
        "rw://typedefs.d.luau" => {
            let text = generate_luau_typedefs();
            Ok(json!({
                "contents": [
                    {
                        "uri": "rw://typedefs.d.luau",
                        "mimeType": "text/plain",
                        "text": text
                    }
                ]
            }))
        }
        other => Err((-32602, format!("unknown MCP resource URI: {other}"))),
    }
}

fn is_verified_workspace_root(dir: &Path) -> bool {
    let Ok(dir_meta) = fs::symlink_metadata(dir) else {
        return false;
    };
    if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
        return false;
    }
    let cargo_ok = fs::symlink_metadata(dir.join("Cargo.toml"))
        .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file());
    let repo_marker = fs::symlink_metadata(dir.join("mods").join("core").join("mod.toml"))
        .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file())
        || fs::symlink_metadata(dir.join("crates"))
            .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());
    cargo_ok && repo_marker
}

fn read_bounded_doc_file(path: &Path) -> Option<String> {
    let parent = path.parent()?;
    let parent_meta = fs::symlink_metadata(parent).ok()?;
    if parent_meta.file_type().is_symlink() || !parent_meta.is_dir() {
        return None;
    }
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > MAX_DOC_FILE_BYTES {
        return None;
    }
    let file = File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_DOC_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .ok()?;
    if (buf.len() as u64) > MAX_DOC_FILE_BYTES {
        return None;
    }
    let text = String::from_utf8(buf).ok()?;
    (!text.is_empty()).then_some(text)
}

fn read_doc_or_embedded(filename: &str, fallback: &str) -> String {
    let mut candidates = Vec::new();
    // Prefer executable-relative installed docs first.
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        candidates.push(exe_dir.join("docs").join(filename));
        if let Some(parent) = exe_dir.parent() {
            candidates.push(
                parent
                    .join("share")
                    .join("rusty-warfare")
                    .join("docs")
                    .join(filename),
            );
        }
    }
    // Only probe cwd / ancestor `docs/` when inside a verified Rusty Warfare workspace root.
    if let Ok(cwd) = std::env::current_dir() {
        let mut cursor = Some(cwd.as_path());
        for _ in 0..=2 {
            let Some(dir) = cursor else {
                break;
            };
            if is_verified_workspace_root(dir) {
                candidates.push(dir.join("docs").join(filename));
            }
            cursor = dir.parent();
        }
    }
    for path in candidates {
        if let Some(contents) = read_bounded_doc_file(&path) {
            return contents;
        }
    }
    fallback.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_doc_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("rw_mcp_res_{tag}_{}_{nanos}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("docs")).unwrap();
        dir
    }

    #[test]
    fn read_bounded_doc_file_rejects_oversized_and_symlinks() {
        let dir = temp_doc_dir("bounds");
        let ok_path = dir.join("docs").join("OK.md");
        fs::write(&ok_path, "# ok\n").unwrap();
        assert_eq!(read_bounded_doc_file(&ok_path).as_deref(), Some("# ok\n"));

        let big_path = dir.join("docs").join("BIG.md");
        let big = vec![b'a'; usize::try_from(MAX_DOC_FILE_BYTES).unwrap() + 1];
        fs::write(&big_path, &big).unwrap();
        assert_eq!(
            read_bounded_doc_file(&big_path),
            None,
            "files larger than 2 MiB must be rejected"
        );

        #[cfg(unix)]
        {
            let link_path = dir.join("docs").join("LINK.md");
            std::os::unix::fs::symlink(&ok_path, &link_path).unwrap();
            assert_eq!(
                read_bounded_doc_file(&link_path),
                None,
                "symlinked doc files must be rejected"
            );

            let link_docs = dir.join("docs_link");
            std::os::unix::fs::symlink(dir.join("docs"), &link_docs).unwrap();
            assert_eq!(
                read_bounded_doc_file(&link_docs.join("OK.md")),
                None,
                "doc files inside symlinked docs/ directory must be rejected"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
