//! Lane health: can this lane's server start on the host as it is now?
//!
//! A lane links shared libraries that live outside its directory - most
//! often a CUDA runtime from a toolkit that was present when the lane
//! was built. When the host drops or upgrades one, the lane dies with
//! exit 127 and used to say nothing: `engine list` showed it installed,
//! every daemon boot logged a reprobe failure, and the rescue path could
//! still route a model onto it.
//!
//! [`sweep_lane_health`] asks the loader (`ldd`) what it cannot resolve
//! and records the answer in the lane manifest (`broken`); routing skips
//! such lanes.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use blazar_core::dirs::BlazarDirs;
use blazar_core::store::BrokenLane;

use super::manifest::Manifest;

/// Directory levels below the server that hold its shared libraries
/// (upstream lanes keep them beside the binary, mistral.rs in `lib/`).
const LIBRARY_SEARCH_DEPTH: usize = 2;

/// Sonames `ldd` reports as unresolvable, sorted and deduplicated.
pub(crate) fn parse_ldd_missing(output: &str) -> Vec<String> {
    output
        .lines()
        .filter_map(|line| {
            let (soname, verdict) = line.trim().split_once(" => ")?;
            verdict
                .trim()
                .starts_with("not found")
                .then(|| soname.trim().to_string())
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Sonames `ldd` resolved, paired with the file the loader would open.
/// Only lines carrying a load address count: the unresolvable ones say
/// `not found` instead and belong to [`parse_ldd_missing`].
pub(crate) fn parse_ldd_resolved(output: &str) -> Vec<(String, PathBuf)> {
    output
        .lines()
        .filter_map(|line| {
            let (soname, verdict) = line.trim().split_once(" => ")?;
            let (path, _address) = verdict.trim().rsplit_once(" (0x")?;
            Some((soname.trim().to_string(), PathBuf::from(path.trim())))
        })
        .collect()
}

/// First `ldd` on `PATH`: the loader's own report of what a binary
/// needs. `None` = this host offers no way to ask.
pub(crate) fn loader_report_tool() -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join("ldd"))
            .find(|candidate| candidate.is_file())
    })
}

/// Whether a file starts with the ELF magic - the only files the loader
/// answers for. Shell shims (pip lanes) and missing files are not.
pub(crate) fn is_elf(path: &Path) -> bool {
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0_u8; 4];
    file.read_exact(&mut magic).is_ok() && magic == *b"\x7fELF"
}

/// Shared-library inputs the loader resolves for a lane: the server and
/// every `lib*.so*` ELF within [`LIBRARY_SEARCH_DEPTH`] levels of it.
/// A lane's runpath (`$ORIGIN`) covers exactly this directory tree.
pub(crate) fn loader_inputs(server: &Path) -> Vec<PathBuf> {
    let mut inputs = vec![server.to_path_buf()];
    let Some(root) = server.parent() else {
        return inputs;
    };
    let mut libs = Vec::new();
    collect_shared_objects(root, LIBRARY_SEARCH_DEPTH, &mut libs);
    libs.sort();
    inputs.extend(libs);
    inputs
}

fn collect_shared_objects(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if depth > 0 {
                collect_shared_objects(&path, depth - 1, out);
            }
            continue;
        }
        let named_lib = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("lib") && name.contains(".so"));
        if named_lib && is_elf(&path) {
            out.push(path);
        }
    }
}

/// Sonames the dynamic loader cannot resolve for a lane on this host.
/// Empty = everything resolves, or the host offers no way to ask (no
/// `ldd`, not Linux, server is not an ELF): unknown never counts as
/// broken.
#[must_use]
pub fn missing_shared_libs(server: &Path) -> Vec<String> {
    if !cfg!(target_os = "linux") {
        return Vec::new();
    }
    missing_shared_libs_in(server, None).unwrap_or_default()
}

/// [`missing_shared_libs`] with the question answered: `Err` when the
/// host offers no way to ask. A `search` directory goes in front of the
/// loader's path, so the answer reflects a lane that carries its own
/// libraries.
pub(crate) fn missing_shared_libs_in(server: &Path, search: Option<&OsStr>) -> Result<Vec<String>> {
    let ldd = loader_report_tool().context("this host offers no `ldd` to ask the loader with")?;
    let mut missing = BTreeSet::new();
    for file in loader_inputs(server) {
        missing.extend(parse_ldd_missing(&loader_listing(&ldd, &file, search)?));
    }
    Ok(missing.into_iter().collect())
}

/// Sonames the loader resolves for one file, paired with the file it
/// would open.
pub(crate) fn resolved_shared_libs(
    file: &Path,
    search: Option<&OsStr>,
) -> Result<Vec<(String, PathBuf)>> {
    let ldd = loader_report_tool().context("this host offers no `ldd` to ask the loader with")?;
    Ok(parse_ldd_resolved(&loader_listing(&ldd, file, search)?))
}

/// `ldd`'s listing for one file. `ldd` exits non-zero precisely when a
/// library is missing, so the exit status is no signal here - the
/// listing is. A `search` directory is prepended to `LD_LIBRARY_PATH`,
/// keeping whatever the host already has there (a toolkit the build
/// found only through that variable stays visible).
fn loader_listing(ldd: &Path, file: &Path, search: Option<&OsStr>) -> Result<String> {
    if !cfg!(target_os = "linux") {
        bail!("the loader report is only read on Linux");
    }
    let mut command = std::process::Command::new(ldd);
    command.arg(file);
    if let Some(search) = search {
        let mut dirs = vec![PathBuf::from(search)];
        dirs.extend(
            std::env::var_os("LD_LIBRARY_PATH")
                .map(|value| std::env::split_paths(&value).collect::<Vec<_>>())
                .unwrap_or_default(),
        );
        command.env("LD_LIBRARY_PATH", std::env::join_paths(dirs)?);
    }
    let output = command
        .output()
        .with_context(|| format!("`{} {}` did not run", ldd.display(), file.display()))?;
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn now_epoch() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_secs()).unwrap_or(i64::MAX)
        })
}

/// Record which lanes can start on this host. A lane whose server lacks
/// a library gets `broken` stamped with what is missing; a lane that
/// was recorded broken and now resolves everything is cleared. Returns
/// the tags whose state changed.
pub fn sweep_lane_health(dirs: &BlazarDirs) -> Vec<String> {
    let Ok(store) = blazar_core::store::Store::open(dirs) else {
        tracing::warn!("lane health sweep could not open the store");
        return Vec::new();
    };
    let Ok(rows) = store.list_engines() else {
        tracing::warn!("lane health sweep could not list engines");
        return Vec::new();
    };
    let now = now_epoch();
    let mut changed = Vec::new();
    for row in rows {
        let Ok(mut manifest) = serde_json::from_str::<Manifest>(&row.manifest) else {
            continue;
        };
        let mut anchored = manifest.clone();
        anchored.anchor_server_path(&dirs.data_dir);
        let server = PathBuf::from(&anchored.server_path);
        let missing = if is_elf(&server) {
            missing_shared_libs(&server)
        } else {
            Vec::new()
        };
        match (&manifest.broken, missing.is_empty()) {
            (None, false) => {
                tracing::warn!(
                    tag = %row.tag,
                    "lane cannot start: the loader cannot find {libs} - `blazar engine update` restores them",
                    libs = missing.join(", ")
                );
                manifest.broken = Some(BrokenLane {
                    missing_libs: missing,
                    since_epoch: now,
                });
            }
            (Some(_), true) => {
                tracing::info!(
                    tag = %row.tag,
                    "lane can start again - the loader resolves every library it needs"
                );
                manifest.broken = None;
            }
            (Some(broken), false) => {
                tracing::info!(
                    tag = %row.tag,
                    "lane still cannot start (needs {libs}) - `blazar engine update` repairs it",
                    libs = broken.missing_libs.join(", ")
                );
                continue;
            }
            (None, true) => continue,
        }
        let Ok(json) = serde_json::to_string(&manifest) else {
            continue;
        };
        match store.update_engine_manifest(&row.tag, &json) {
            Ok(()) => changed.push(row.tag.clone()),
            Err(e) => {
                tracing::warn!(tag = %row.tag, "lane health sweep could not record the state: {e}");
            }
        }
    }
    changed
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;

    /// `ldd` lists each unresolved soname once, whatever their order;
    /// resolved and informational lines are not missing.
    #[test]
    fn unit__parse_ldd_missing__collects_every_not_found_soname() {
        let report = "\tlinux-vdso.so.1 (0x00007ffd)\n\tlibcudart.so.12 => not found\n\
                      \tlibm.so.6 => /lib/x86_64-linux-gnu/libm.so.6 (0x00007f)\n\
                      \tlibcublas.so.12 => not found\n\tlibcudart.so.12 => not found\n";
        assert_eq!(
            parse_ldd_missing(report),
            ["libcublas.so.12", "libcudart.so.12"]
        );
        assert_eq!(
            parse_ldd_missing("\tstatically linked\n"),
            Vec::<String>::new()
        );
        assert_eq!(parse_ldd_missing(""), Vec::<String>::new());
    }

    /// Resolved lines pair the soname with the file the loader opens;
    /// load address and `not found` lines are dropped.
    #[test]
    fn unit__parse_ldd_resolved__pairs_soname_with_loaded_file() {
        let report = "\tlinux-vdso.so.1 (0x00007ffd)\n\tlibcudart.so.12 => not found\n\
                      \tlibcublas.so.12 => /usr/local/cuda/lib64/libcublas.so.12 (0x00007f1234)\n";
        assert_eq!(
            parse_ldd_resolved(report),
            [(
                "libcublas.so.12".to_string(),
                PathBuf::from("/usr/local/cuda/lib64/libcublas.so.12")
            )]
        );
    }

    /// End to end through the loader report: a lane whose server misses
    /// a library is recorded broken with what is missing, the record
    /// stands on a later sweep, and it clears when the library resolves.
    #[cfg(target_os = "linux")]
    #[test]
    fn unit__sweep_lane_health__records_then_clears_a_lane_that_cannot_start() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let lane = dirs.data_dir.join("engines/lane-a");
        std::fs::create_dir_all(&lane).unwrap();
        let server = lane.join("llama-server");
        std::fs::write(&server, b"\x7fELFfake-server-bytes").unwrap();
        std::fs::write(lane.join("libllama.so"), b"\x7fELFfake-library").unwrap();
        std::fs::write(lane.join("notes.txt"), b"not a binary").unwrap();
        let store = blazar_core::store::Store::open(&dirs).unwrap();
        store
            .upsert_engine(&blazar_core::store::EngineRow {
                tag: "lane-a".into(),
                asset: "built-fork".into(),
                sha256: String::new(),
                installed_at: 0,
                active: false,
                manifest: r#"{"tag":"lane-a","build_number":1,"version_raw":"stub","devices":[],"flags":["--ctx-size"],"spec_types":[],"server_path":"engines/lane-a/llama-server"}"#.into(),
                kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
            })
            .unwrap();

        // The loader report comes from a stub `ldd` first on `PATH`.
        let stub_dir = tmp.path().join("bin");
        std::fs::create_dir(&stub_dir).unwrap();
        let report_file = stub_dir.join("report.txt");
        let stub = stub_dir.join("ldd");
        std::fs::write(
            &stub,
            format!("#!/bin/sh\ncat \"{}\"\n", report_file.display()),
        )
        .unwrap();
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
        let report = |text: &str| std::fs::write(&report_file, text).unwrap();
        let original_path = std::env::var_os("PATH").unwrap_or_default();
        let stubbed = std::env::join_paths(
            std::iter::once(stub_dir.clone()).chain(std::env::split_paths(&original_path)),
        )
        .unwrap();
        crate::test_env::set_env("PATH", &stubbed);

        report(
            "\tlibcudart.so.12 => not found\n\tlibcublas.so.12 => not found\n\tlibcudart.so.12 => not found\n",
        );
        assert_eq!(
            sweep_lane_health(&dirs),
            ["lane-a"],
            "a newly broken lane is reported once"
        );
        let broken = store
            .list_engines()
            .unwrap()
            .remove(0)
            .broken()
            .expect("recorded broken");
        assert_eq!(broken.missing_libs, ["libcublas.so.12", "libcudart.so.12"]);
        assert!(broken.since_epoch > 0);
        let stored: serde_json::Value =
            serde_json::from_str(&store.list_engines().unwrap()[0].manifest).unwrap();
        assert_eq!(
            stored["server_path"], "engines/lane-a/llama-server",
            "the manifest keeps its other fields"
        );

        report("\tlibcudart.so.12 => not found\n\tlibcublas.so.12 => not found\n");
        assert!(
            sweep_lane_health(&dirs).is_empty(),
            "an unchanged record is not rewritten"
        );

        report(
            "\tlibcudart.so.12 => /lane/libcudart.so.12 (0x00007f0000)\n\tlibcublas.so.12 => /lane/libcublas.so.12 (0x00007f0001)\n",
        );
        assert_eq!(
            sweep_lane_health(&dirs),
            ["lane-a"],
            "a repaired lane clears its record"
        );
        assert_eq!(store.list_engines().unwrap()[0].broken(), None);

        report("\tlibcudart.so.12 => /lane/libcudart.so.12 (0x00007f0000)\n");
        assert!(
            sweep_lane_health(&dirs).is_empty(),
            "a healthy lane is left alone"
        );

        crate::test_env::remove_env("PATH");
        if !original_path.is_empty() {
            crate::test_env::set_env("PATH", &original_path);
        }
    }
}
