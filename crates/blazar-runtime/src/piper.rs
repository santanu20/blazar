//! Piper TTS lane: offline text-to-speech through the piper CLI
//! (rhasspy/piper releases), voices from `rhasspy/piper-voices` on HF.
//!
//! The CLI doubles as a line protocol: one process with stdin held open
//! reads a line and answers one complete WAV on stdout, so
//! [`PiperRuntime`] keeps workers resident - the voice is loaded once
//! per worker instead of per sentence (measured on the reference
//! install: ~0.28 s cold, ~0.06 s warm). Workers are evicted on
//! failure, idle, or past the worker cap, and killed on gateway
//! shutdown. Installs ride the engines lane (`blazar engine install
//! --kind piper` / `blazar tts --install`) with rows, manifests, prune,
//! and rollback like every other kind; a legacy `data/piper` tree
//! predating that lane stays a read-only serving source until adopted.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::time::Instant;

use blazar_core::BlazarDirs;

pub use crate::engine::gh::PIPER_REPO;
pub const VOICES_REPO: &str = "rhasspy/piper-voices";

/// Git revision of `rhasspy/piper-voices` every voice download is pinned
/// to. Upstream retrained its voice corpus for piper 1.5.0 on 2026-11-09
/// (commit `cf910fb59f1d`): the regenerated models carry a 166-entry
/// phoneme id map (plus `vowel_clusters`, `hop_length`) that the pinned
/// 2023.11.14 engine cannot load - synthesis aborts with
/// `Phonemes must be one codepoint (phoneme id map)` at the first
/// sentence. Pulling from the last commit before that retrain keeps
/// every voice byte-identical to what the engine was built against, and
/// makes voice fetches deterministic against future corpus regens.
/// Voices contributed after this commit list in search but 404 on pull.
/// Move the pin (and drop [`voice_format_incompatible`]) when the engine
/// lane reaches a piper that speaks the 1.5 phoneme map.
pub const VOICES_REVISION: &str = "e7229f7d33a1";

/// Release asset for the running platform. Upstream ships six; anything
/// else (freebsd, ...) has no binary lane.
#[must_use]
pub fn asset_name(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("linux", "x86_64") => Some("piper_linux_x86_64.tar.gz"),
        ("linux", "aarch64") => Some("piper_linux_aarch64.tar.gz"),
        ("linux", "arm") => Some("piper_linux_armv7l.tar.gz"),
        ("macos", "x86_64") => Some("piper_macos_x64.tar.gz"),
        ("macos", "aarch64") => Some("piper_macos_aarch64.tar.gz"),
        ("windows", "x86_64") => Some("piper_windows_amd64.zip"),
        _ => None,
    }
}

fn bin_root(dirs: &BlazarDirs) -> PathBuf {
    dirs.data_dir.join("piper")
}

#[must_use]
pub fn voices_dir(dirs: &BlazarDirs) -> PathBuf {
    dirs.data_dir.join("voices")
}

fn pin_path(dirs: &BlazarDirs) -> PathBuf {
    bin_root(dirs).join("pin")
}

/// Pin-file location from the bare data dir - engine-removal
/// reconciliation (`engine rm` of a pinned tag) runs from the removal
/// site, which owns the data dir but not a full `BlazarDirs`.
#[must_use]
pub fn pin_path_in(data_dir: &Path) -> PathBuf {
    data_dir.join("piper").join("pin")
}

fn valid_tag(tag: &str) -> bool {
    !tag.is_empty()
        && !tag.contains(std::path::MAIN_SEPARATOR)
        && !tag.contains('/')
        && !tag.contains('\\')
        && !tag.contains("..")
}

/// Sort key for a piper tag: the date shape `YYYY.MM.DD-N` (upstream
/// has never shipped another form). Non-conforming tags order after
/// date tags, alphabetically - newest installed still wins sanely.
/// `pub` mirrors `gh::btag_number`: the CLI currency lane ranks tags
/// with it.
pub type TagKey = (u64, u64, u64, u64);

#[must_use]
pub fn tag_key(tag: &str) -> Option<TagKey> {
    let mut parts = [0u64; 4];
    let mut saw = 0usize;
    for piece in tag.split(['.', '-']) {
        if saw == 4 {
            return None;
        }
        match piece.parse::<u64>() {
            Ok(n) => parts[saw] = n,
            Err(_) => return None,
        }
        saw += 1;
    }
    (saw > 0).then_some((parts[0], parts[1], parts[2], parts[3]))
}

type TagDirEntry = (Option<TagKey>, String, PathBuf);

/// Installed tag dirs, newest first - the LEGACY `data/piper` tree
/// only. `pub(crate)`: the engines lane's legacy-tree adoption walks
/// these same dirs, newest first (mirror of the whisper lane).
pub(crate) fn sorted_tag_dirs(dirs: &BlazarDirs) -> Vec<PathBuf> {
    let mut dirs: Vec<TagDirEntry> = std::fs::read_dir(bin_root(dirs))
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().is_dir())
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    if name == "pin" {
                        return None;
                    }
                    Some((tag_key(&name), name.clone(), e.path()))
                })
                .collect()
        })
        .unwrap_or_default();
    // Newest first: date-keyed tags by key, shapeless tags after them
    // (alphabetical) so a stray dir never shadows a real release.
    dirs.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    dirs.into_iter().map(|(_, _, p)| p).collect()
}

#[must_use]
pub fn pinned_tag(dirs: &BlazarDirs) -> Option<String> {
    let raw = std::fs::read_to_string(pin_path(dirs)).ok()?;
    let t = raw.trim().to_string();
    (!t.is_empty()).then_some(t)
}

#[must_use]
pub fn installed_tags(dirs: &BlazarDirs) -> Vec<String> {
    sorted_tag_dirs(dirs)
        .into_iter()
        .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .collect()
}

fn piper_bin_in(dir: &Path) -> Option<PathBuf> {
    let name = if cfg!(windows) { "piper.exe" } else { "piper" };
    crate::whisper::walk_for_file(dir, name)
}

/// Pin management, mirroring the whisper lane: pin an installed tag or
/// `None` to clear; prune re-runs so a formerly-protected old tag drops.
/// The tag may live in either lane - engines rows or the legacy tree -
/// because the user has ONE `--pin` flag and cannot be expected to know
/// which channel holds the tag.
pub fn set_pin(dirs: &BlazarDirs, tag: Option<&str>) -> Result<()> {
    match tag {
        Some(t) => {
            let t = t.trim();
            if !valid_tag(t) {
                anyhow::bail!("invalid tag {t:?}: must be a plain tag name (no path separators)");
            }
            let mut known = installed_tags(dirs);
            known.extend(piper_engine_tags(dirs)?);
            known.sort();
            known.dedup();
            if !known.iter().any(|installed| installed == t) {
                anyhow::bail!(
                    "tag {t} is not installed (installed: {}) - run: blazar tts --install --tag {t}",
                    known.join(", ")
                );
            }
            // The engines lane never creates the legacy pin dir - a
            // fresh install has no `data/piper` tree at all - so the
            // pin site mkdirs its own home before the write.
            std::fs::create_dir_all(bin_root(dirs))
                .with_context(|| format!("mkdir {}", bin_root(dirs).display()))?;
            std::fs::write(pin_path(dirs), format!("{t}\n"))
                .with_context(|| format!("write pin {}", pin_path(dirs).display()))?;
        }
        None => {
            let _ = std::fs::remove_file(pin_path(dirs));
        }
    }
    prune(dirs)?;
    Ok(())
}

/// Piper-kind engine row tags (the engines lane's install set), for
/// `--pin` validation. Unlike the lane lookups this propagates a store
/// failure: refusing a valid pin because the store could not be read
/// would be a silent no-op of the user's explicit intent.
fn piper_engine_tags(dirs: &BlazarDirs) -> Result<Vec<String>> {
    let store =
        blazar_core::Store::open(dirs).with_context(|| "open store to list piper engine tags")?;
    let tags = store
        .list_engines()?
        .into_iter()
        .filter(|r| r.kind == blazar_core::engine_kind::EngineKind::Piper)
        .map(|r| r.tag)
        .collect();
    Ok(tags)
}

fn prune(dirs: &BlazarDirs) -> Result<()> {
    let pin = pinned_tag(dirs);
    let keep = crate::engine::effective_keep_tags(dirs)?;
    for dir in sorted_tag_dirs(dirs).into_iter().skip(keep) {
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if Some(&name) == pin.as_ref() {
            continue;
        }
        match blazar_core::fs_safety::remove_dir_within(&dirs.data_dir, &dir) {
            Ok(
                blazar_core::fs_safety::GuardedRemoval::Removed
                | blazar_core::fs_safety::GuardedRemoval::Absent,
            ) => {}
            Ok(blazar_core::fs_safety::GuardedRemoval::Escaped) => {
                // Not this store's dir - skip, keep the pass moving.
                continue;
            }
            Err(e) => return Err(anyhow!("prune piper dir {}: {e}", dir.display())),
        }
        tracing::info!("pruned old piper {name}");
    }
    Ok(())
}

/// Active piper binary plus its directory. The directory is load-bearing
/// twice on Linux: `LD_LIBRARY_PATH` (the binary links sibling
/// libonnxruntime/libespeak-ng) and the bundled `espeak-ng-data` passed
/// as `--espeak_data` (piper resolves it relative to cwd otherwise).
///
/// Resolution mirrors the whisper lane: a pin is lane-agnostic (honored
/// against the engines table first, then the legacy tree), then the
/// engines lane's row, then the legacy `data/piper` tree newest-first -
/// both stay working installs (the engines lane adopts legacy trees at
/// serve preflight, doctor, and `engine prune`).
#[must_use]
pub fn server_bin(dirs: &BlazarDirs) -> Option<(PathBuf, PathBuf)> {
    if let Some(tag) = pinned_tag(dirs) {
        if let Some(row) = engines_lane_row(dirs)
            && row.tag == tag
            && let Some(bin) = engines_lane_server_bin(dirs, &row)
        {
            let lib = bin.parent()?.to_path_buf();
            return Some((bin, lib));
        }
        let dir = bin_root(dirs).join(&tag);
        if let Some((bin, lib)) = bin_and_lib_in(&dir) {
            return Some((bin, lib));
        }
        // Dangling pin (no row, no dir): fall through to the lanes' pick.
        tracing::warn!("piper pin {tag} has no binary; using newest installed tag");
    }
    if let Some(hit) = engines_lane_bin(dirs) {
        return Some(hit);
    }
    for tag_dir in sorted_tag_dirs(dirs) {
        if let Some((bin, lib)) = bin_and_lib_in(&tag_dir) {
            return Some((bin, lib));
        }
    }
    None
}

/// Binary plus its own directory (libs + espeak-ng-data live beside it).
fn bin_and_lib_in(dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let bin = piper_bin_in(dir)?;
    let lib = bin
        .parent()
        .map_or_else(|| dir.to_path_buf(), Path::to_path_buf);
    Some((bin, lib))
}

/// The engines-table lane's piper row: a row matching the pin (see
/// [`server_bin`] - pins are lane-agnostic) first, else the active row
/// when one is flagged, else the newest installed. `None` when no piper
/// row exists (the legacy tree decides) or the store cannot be read
/// (warn, never mask).
fn engines_lane_row(dirs: &BlazarDirs) -> Option<blazar_core::store::EngineRow> {
    let store = match blazar_core::Store::open(dirs) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!("piper engines-lane lookup could not open the store: {e:#}");
            return None;
        }
    };
    let rows = match store.list_engines() {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!("piper engines-lane listing failed: {e}");
            return None;
        }
    };
    if let Some(tag) = pinned_tag(dirs)
        && let Some(row) = rows
            .iter()
            .find(|r| r.kind == blazar_core::engine_kind::EngineKind::Piper && r.tag == tag)
    {
        return Some(row.clone());
    }
    // `list_engines` orders newest-installed first; the active row (if
    // any) still wins so a flagged lane is honored. `installed_at`
    // breaks ties explicitly - max_by_key on the active flag alone
    // returns the LAST row among equal keys, i.e. the OLDEST.
    rows.into_iter()
        .filter(|r| r.kind == blazar_core::engine_kind::EngineKind::Piper)
        .max_by_key(|r| (i64::from(r.active), r.installed_at))
}

/// The engines-table lane: resolve the piper row's binary the same way
/// register did. `None` when no piper row exists (legacy tree decides)
/// or the store cannot be read (warn, never mask).
fn engines_lane_bin(dirs: &BlazarDirs) -> Option<(PathBuf, PathBuf)> {
    let row = engines_lane_row(dirs)?;
    let bin = engines_lane_server_bin(dirs, &row)?;
    let lib = bin.parent()?.to_path_buf();
    Some((bin, lib))
}

/// Row's binary: the install-time probed path when it still exists,
/// otherwise re-derived from the tag dir (a relocated data dir must not
/// brick the lane - same recovery register performs).
fn engines_lane_server_bin(
    dirs: &BlazarDirs,
    row: &blazar_core::store::EngineRow,
) -> Option<PathBuf> {
    if let Ok(m) = crate::engine::manifest::Manifest::anchored_from_row(row, &dirs.data_dir) {
        let probed = PathBuf::from(&m.server_path);
        if probed.is_file() {
            return Some(probed);
        }
    }
    crate::engine::find_engine_binary(&dirs.engines_dir().join(&row.tag), &["piper", "piper.exe"])
        .ok()
}

/// The tag currency verdicts must compare against upstream: a mirror of
/// [`server_bin`]'s pick (pin first - either lane - then the engines
/// row, then the legacy tree). Update hints keyed on a bare lane listing
/// would warn about a version the serving lane can never pick.
#[must_use]
pub fn installed_tag(dirs: &BlazarDirs) -> Option<String> {
    if let Some(tag) = pinned_tag(dirs) {
        let row_hit = engines_lane_row(dirs)
            .filter(|r| r.tag == tag)
            .is_some_and(|r| engines_lane_server_bin(dirs, &r).is_some());
        let legacy_hit = bin_and_lib_in(&bin_root(dirs).join(&tag)).is_some();
        if row_hit || legacy_hit {
            return Some(tag);
        }
        // Dangling pin (no row with a binary, no dir): fall through.
    }
    if let Some(row) = engines_lane_row(dirs)
        && engines_lane_server_bin(dirs, &row).is_some()
    {
        return Some(row.tag);
    }
    sorted_tag_dirs(dirs)
        .into_iter()
        .next()
        .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()))
}

/// HF path stem for a piper voice id (`<locale>-<name>-<quality>`, e.g.
/// `en_US-amy-medium` -> `en/en_US/amy/medium/en_US-amy-medium`).
/// `None` on names that don't carry the three-part shape.
#[must_use]
pub fn voice_repo_path(voice: &str) -> Option<String> {
    let (locale, name, quality) = parse_voice_id(voice)?;
    let lang = locale.split('_').next()?;
    Some(format!("{lang}/{locale}/{name}/{quality}/{voice}"))
}

/// Voice id -> (locale, name, quality). Piper names use `_`, never `-`
/// (en_GB-northern_english_male-medium), so an rsplitn(3, '-') is
/// unambiguous. Public so the gateway voices listing can split the same
/// way the runtime does.
#[must_use]
pub fn parse_voice_id(voice: &str) -> Option<(String, String, String)> {
    let mut parts = voice.rsplitn(3, '-');
    let quality = parts.next()?.to_string();
    let name = parts.next()?.to_string();
    let locale = parts.next()?.to_string();
    if locale.is_empty() || name.is_empty() || quality.is_empty() || !locale.contains('_') {
        return None;
    }
    Some((locale, name, quality))
}

/// Installed voices: directories under `data/voices` carrying both the
/// `.onnx` and `.onnx.json` halves.
#[must_use]
pub fn list_voices(dirs: &BlazarDirs) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(voices_dir(dirs))
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().is_dir())
                .filter(|e| voice_file(dirs, &e.file_name().to_string_lossy()).is_some())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

/// Both halves of an installed voice, if present.
#[must_use]
pub fn voice_file(dirs: &BlazarDirs, voice: &str) -> Option<(PathBuf, PathBuf)> {
    let dir = voices_dir(dirs).join(voice);
    let onnx = dir.join(format!("{voice}.onnx"));
    let json = dir.join(format!("{voice}.onnx.json"));
    (onnx.is_file() && json.is_file()).then_some((onnx, json))
}

fn valid_voice(voice: &str) -> bool {
    !voice.is_empty()
        && voice
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// One voice in the upstream index (`rhasspy/piper-voices`), with its
/// on-disk byte size - the searchable remote catalog behind
/// `tts --search`.
#[derive(Debug, Clone)]
pub struct RemoteVoice {
    pub id: String,
    pub quality: String,
    pub bytes: u64,
}

/// Voice id + quality from a tree path like
/// `en/en_US/amy/medium/en_US-amy-medium.onnx`. `None` for the `.json`
/// config halves and any stem that lacks the pullable
/// `<locale>-<name>-<quality>` shape - every listed voice must resolve
/// through [`voice_repo_path`] later or the row is a dead end.
#[must_use]
pub fn voice_from_tree_path(path: &str) -> Option<(String, String)> {
    let base = path.rsplit('/').next()?;
    let id = base.strip_suffix(".onnx")?;
    let quality = id.rsplit('-').next()?.to_string();
    parse_voice_id(id)?;
    Some((id.to_string(), quality))
}

/// Language directories to walk for a query: a language-prefix query
/// (`en`) lists that language tree only; anything else (`amy`,
/// `en_GB-northern`) walks every language. Pure so the routing is
/// pinnable without a network.
#[must_use]
fn voice_lang_scope(root: &[crate::hf::HfTreeEntry], query: &str) -> Vec<String> {
    let langs: Vec<String> = root
        .iter()
        .filter(|e| e.is_dir())
        .map(|e| e.path.clone())
        .collect();
    let scoped: Vec<String> = langs
        .iter()
        .filter(|l| l.starts_with(query))
        .cloned()
        .collect();
    if scoped.is_empty() { langs } else { scoped }
}

/// Search `rhasspy/piper-voices` for voices whose id contains `query`
/// (case-insensitive). The Hub siblings expansion truncates this repo
/// (live: 3301 of thousands of files), so the tree API with cursor
/// pagination is the only complete index.
pub async fn search_voices(hf: &crate::hf::HfClient, query: &str) -> Result<Vec<RemoteVoice>> {
    let root = hf.list_tree(VOICES_REPO, "", false).await?;
    let needle = query.to_lowercase();
    // One language subtree per request, all in flight at once - each is
    // an independent paginated walk (futures is already a workspace dep).
    // The async block owns its `lang` because `list_tree` borrows the
    // path for the whole paginated future.
    let walks = futures::future::join_all(
        voice_lang_scope(&root, &needle)
            .into_iter()
            .map(|lang| async move { hf.list_tree(VOICES_REPO, &lang, true).await }),
    )
    .await;
    let mut out: Vec<RemoteVoice> = Vec::new();
    for page in walks {
        for entry in page?.into_iter().filter(crate::hf::HfTreeEntry::is_file) {
            if let Some((id, quality)) = voice_from_tree_path(&entry.path)
                && id.to_lowercase().contains(&needle)
            {
                out.push(RemoteVoice {
                    id,
                    quality,
                    bytes: entry.size.unwrap_or(0),
                });
            }
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

/// Download a voice (`.onnx` + `.onnx.json`) from
/// `rhasspy/piper-voices`. Fails fast on a non-onnx payload instead of
/// installing a corrupt voice.
pub async fn pull_voice(
    hf: &crate::hf::HfClient,
    dirs: &BlazarDirs,
    voice: &str,
    on_progress: impl FnMut(u64, u64) + Send,
) -> Result<PathBuf> {
    if !valid_voice(voice) {
        return Err(anyhow!(
            "invalid voice {voice:?}: expected a piper voice id like en_US-amy-medium"
        ));
    }
    let Some(stem) = voice_repo_path(voice) else {
        return Err(anyhow!(
            "invalid voice {voice:?}: piper voice ids are <locale>-<name>-<quality>, \
             e.g. en_US-amy-medium"
        ));
    };
    let dir = voices_dir(dirs).join(voice);
    std::fs::create_dir_all(&dir)?;
    let dest = dir.join(format!("{voice}.onnx"));
    let mut on_progress = on_progress;
    {
        let plan = crate::hf::FilePlan {
            filename: format!("{stem}.onnx"),
            bytes: 0,
            sha256: None,
        };
        hf.download_file_at(VOICES_REPO, &plan, &dest, &mut on_progress, VOICES_REVISION)
            .await
            .with_context(|| format!("download {VOICES_REPO}/{voice}.onnx"))?;
    }
    {
        let json_dest = dir.join(format!("{voice}.onnx.json"));
        let plan = crate::hf::FilePlan {
            filename: format!("{stem}.onnx.json"),
            bytes: 0,
            sha256: None,
        };
        let mut json_progress = |_, _| {};
        hf.download_file_at(
            VOICES_REPO,
            &plan,
            &json_dest,
            &mut json_progress,
            VOICES_REVISION,
        )
        .await
        .with_context(|| format!("download {VOICES_REPO}/{voice}.onnx.json"))?;
    }
    // Sanity floor: a real voice is tens of MB; a truncated error page
    // is not. The config half must parse as JSON.
    let onnx_len = std::fs::metadata(&dest).map_or(0, |m| m.len());
    if onnx_len < 1_000_000 {
        let _ = blazar_core::fs_safety::remove_dir_within(&dirs.data_dir, &dir);
        return Err(anyhow!(
            "{VOICES_REPO}/{voice}: payload is not a piper voice ({onnx_len} bytes, expected a \
             multi-MB onnx) - removed"
        ));
    }
    let json_raw = std::fs::read_to_string(dir.join(format!("{voice}.onnx.json")))
        .with_context(|| format!("read {voice} config"))?;
    let json: serde_json::Value = serde_json::from_str(&json_raw).map_err(|e| {
        let _ = blazar_core::fs_safety::remove_dir_within(&dirs.data_dir, &dir);
        anyhow!("{VOICES_REPO}/{voice}: config half is not JSON ({e}) - removed")
    })?;
    if let Some(new_format) = voice_format_incompatible(&json) {
        let _ = blazar_core::fs_safety::remove_dir_within(&dirs.data_dir, &dir);
        return Err(anyhow!(
            "{VOICES_REPO}/{voice}: trained for piper {new_format} - the installed 2023.11.14 \
             engine speaks the 1.0 phoneme map and aborts on this voice (\"Phonemes must be one \
             codepoint\") - removed. Voice pulls are pinned to revision {VOICES_REVISION} to \
             avoid exactly this; this voice bypassed the pin (manual fetch or a stale mirror)"
        ));
    }
    Ok(dest)
}

/// Voice-config compatibility check against the pinned engine: the
/// 2023.11.14 piper speaks the 1.0 phoneme id map. Voices trained by
/// newer pipers say so in their config's `piper_version`; configs with
/// no version field predate the split and are fine. Returns the
/// offending version string when the voice cannot run on this engine.
#[must_use]
pub fn voice_format_incompatible(config: &serde_json::Value) -> Option<String> {
    // A non-string piper_version (e.g. a bare JSON number) is not a
    // version we can prove compatible - fail closed like unparsable text.
    let Some(version) = config.get("piper_version")?.as_str() else {
        return Some("non-string piper_version".to_string());
    };
    let mut parts = version.split('.');
    let major = parts.next().and_then(|p| p.parse::<u32>().ok());
    let minor = parts.next().and_then(|p| p.parse::<u32>().ok());
    // Only 1.0.x and 0.x proven compatible (the engine's own training
    // population); anything missing or unparsable fails closed - an
    // unknown phoneme map cannot be proven safe.
    match (major, minor) {
        (Some(1), Some(0)) | (Some(0), Some(_)) => None,
        _ => Some(version.to_string()),
    }
}

/// Upper bound on synthesis input: piper is linear-time; a novel would
/// hold the request for minutes and balloon the WAV into RAM.
pub const MAX_INPUT_CHARS: usize = 10_000;

/// Native piper synthesis knobs beyond the `OpenAI` contract. Every field
/// is optional; absent fields ride the engine's own defaults
/// (`speaker` 0, `noise_scale` 0.667, `noise_w` 0.8, `sentence_silence` 0.2 s).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpeakOptions {
    /// `OpenAI` speed contract (1.0 = native, 2.0 = twice as fast),
    /// mapped to piper's inverse `--length_scale`.
    pub speed: Option<f64>,
    /// Multi-speaker voice index (`--speaker`); engine teaches via exit
    /// code when the index exceeds the voice's speaker count.
    pub speaker: Option<u64>,
    /// Phoneme-duration jitter (`--noise_scale`).
    pub noise_scale: Option<f64>,
    /// Generator noise, adds prosody variety (`--noise_w`).
    pub noise_w: Option<f64>,
    /// Seconds of silence inserted between sentences
    /// (`--sentence_silence`).
    pub sentence_silence: Option<f64>,
}

/// Range envelopes around piper's defaults (`noise_scale` 0.667,
/// `noise_w` 0.8): wide enough for expressive tuning, narrow enough that
/// a hostile value cannot degrade into pure noise.
const NOISE_RANGE: std::ops::RangeInclusive<f64> = 0.0..=2.0;
/// Inter-sentence silence cap: 10 s per sentence boundary is already
/// pathological pacing; anything beyond is a client bug.
const SILENCE_RANGE: std::ops::RangeInclusive<f64> = 0.0..=10.0;

/// Argv for the optional synthesis flags, in a fixed order (length
/// scale, `speaker`, `noise_scale`, `noise_w`, `sentence_silence`). Pure so the
/// exact bytes piper receives are pinnable by unit test.
#[must_use]
fn option_argv(opts: &SpeakOptions) -> Vec<String> {
    let mut argv = Vec::new();
    if let Some(speed) = opts.speed {
        argv.push("--length_scale".to_string());
        argv.push(format!("{:.4}", 1.0 / speed));
    }
    if let Some(speaker) = opts.speaker {
        argv.push("--speaker".to_string());
        argv.push(speaker.to_string());
    }
    if let Some(v) = opts.noise_scale {
        argv.push("--noise_scale".to_string());
        argv.push(format!("{v:.4}"));
    }
    if let Some(v) = opts.noise_w {
        argv.push("--noise_w".to_string());
        argv.push(format!("{v:.4}"));
    }
    if let Some(v) = opts.sentence_silence {
        argv.push("--sentence_silence".to_string());
        argv.push(format!("{v:.4}"));
    }
    argv
}

/// Why a piper synthesis yielded no audio. The gateway maps each class
/// to an API fault, so a class mix-up is a wrong fault on the wire; the
/// text is what a caller reads.
#[derive(Debug)]
pub enum PiperFault {
    /// The piper binary is not installed.
    NotInstalled(String),
    /// The requested voice is not pulled.
    VoiceNotPulled(String),
    /// Caller input or knob the lane refuses (empty text, out of range).
    BadRequest(String),
    /// The piper process could not be started.
    Spawn(String),
    /// The piper process exited non-zero or produced unusable output.
    Exited(String),
    /// The piper process did not finish within the synthesis budget.
    Timeout(String),
}

impl std::fmt::Display for PiperFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Self::NotInstalled(text)
            | Self::VoiceNotPulled(text)
            | Self::BadRequest(text)
            | Self::Spawn(text)
            | Self::Exited(text)
            | Self::Timeout(text) => text,
        };
        f.write_str(text)
    }
}

impl std::error::Error for PiperFault {}

/// Range-check the synthesis input and knobs so both the WAV and raw
/// lanes share one authoritative validation site.
fn validate_speech_input(text: &str, opts: &SpeakOptions) -> Result<(), PiperFault> {
    if text.trim().is_empty() {
        return Err(PiperFault::BadRequest("input text is empty".to_string()));
    }
    if text.chars().count() > MAX_INPUT_CHARS {
        return Err(PiperFault::BadRequest(format!(
            "input is {} chars (max {MAX_INPUT_CHARS}) - split long documents",
            text.chars().count()
        )));
    }
    if let Some(speed) = opts.speed
        && !(0.25..=4.0).contains(&speed)
    {
        return Err(PiperFault::BadRequest(format!(
            "speed {speed} out of range (0.25..=4.0, OpenAI contract)"
        )));
    }
    if let Some(v) = opts.noise_scale
        && !NOISE_RANGE.contains(&v)
    {
        return Err(PiperFault::BadRequest(format!(
            "noise_scale {v} out of range (0.0..=2.0)"
        )));
    }
    if let Some(v) = opts.noise_w
        && !NOISE_RANGE.contains(&v)
    {
        return Err(PiperFault::BadRequest(format!(
            "noise_w {v} out of range (0.0..=2.0)"
        )));
    }
    if let Some(v) = opts.sentence_silence
        && !SILENCE_RANGE.contains(&v)
    {
        return Err(PiperFault::BadRequest(format!(
            "sentence_silence {v} out of range (0.0..=10.0 seconds)"
        )));
    }
    Ok(())
}

/// One resident piper worker = the CLI holding stdin open. Piper reads
/// one line, writes one complete WAV (`--output_file -`), then waits for
/// the next line, so the voice is loaded once per worker instead of per
/// sentence (measured: ~0.28 s first sentence including the load, ~0.06 s
/// warm). Owned by the gateway's `AppState`, reaped by the shared idle
/// reaper and killed on shutdown.
pub struct PiperRuntime {
    workers: tokio::sync::Mutex<HashMap<WorkerKey, Arc<SharedWorker>>>,
}

/// Full identity of a worker: binary plus every argv token (voice path
/// and knob flags). A voice or knob change therefore starts a fresh
/// worker instead of speaking with stale settings - the previous one
/// idles out through the reaper.
#[derive(Clone, PartialEq, Eq, std::hash::Hash)]
struct WorkerKey {
    bin: PathBuf,
    argv: Vec<String>,
}

/// A worker shared between concurrent requests. The map lock is only
/// held to fetch this handle; `inner` serializes sentences (a warm
/// synthesis is ~60 ms, so queuing beats a process pool). `last_used`
/// is a sync lock so the reaper can read it without awaiting while the
/// map lock is held.
struct SharedWorker {
    last_used: std::sync::Mutex<Instant>,
    inner: tokio::sync::Mutex<PiperWorker>,
}

/// The live child plus its pipes. `stderr` is drained by a pump task
/// into `tail` so a chatty voice cannot fill the pipe and deadlock the
/// worker, while the last line stays available for fault messages.
struct PiperWorker {
    child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    stdout: tokio::process::ChildStdout,
    tail: Arc<std::sync::Mutex<Vec<u8>>>,
}

/// How a worker exchange failed at the pipe level; [`PiperRuntime`]
/// turns these into typed faults while killing and evicting the worker.
enum WorkerIoFail {
    /// The child closed its stdout (died) mid-exchange.
    Closed,
    /// The synthesis budget ran out.
    Deadline,
    /// The reply left WAV framing - the stream position is unknown.
    Framing(String),
}

/// Safety bound on resident voices, in the spirit of
/// `MAX_STREAM_CHUNKS`: each worker holds its voice ONNX in RAM for the
/// process lifetime, so the map is capped. Over the cap the stalest
/// worker is evicted; the next request for its key respawns it.
const MAX_PIPER_WORKERS: usize = 4;

/// Ceiling on the stderr tail kept for fault messages - the last line
/// is what a caller can act on; anything older is dropped.
const STDERR_TAIL_BYTES: usize = 4096;

impl Default for PiperRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl PiperRuntime {
    #[must_use]
    pub fn new() -> Self {
        Self {
            workers: tokio::sync::Mutex::new(HashMap::new()),
        }
    }

    /// Synthesize `text` to a full WAV (`RIFF` bytes) on a resident
    /// worker. [`SpeakOptions`] carries the `OpenAI` `speed` plus the
    /// native piper knobs; every value is range-checked here so callers
    /// get one authoritative error site. Same faults and byte-identical
    /// audio as the per-call spawn this replaced - only the process
    /// lifetime changed.
    pub async fn synthesize(
        &self,
        dirs: &BlazarDirs,
        voice: &str,
        text: &str,
        opts: SpeakOptions,
        timeout: std::time::Duration,
    ) -> Result<Vec<u8>, PiperFault> {
        validate_speech_input(text, &opts)?;
        let (wav, _data) = self.speak(dirs, voice, text, &opts, timeout).await?;
        Ok(wav)
    }

    /// Streaming twin of [`Self::synthesize`]: the same resident worker
    /// and WAV framing minus the container - the bare s16le samples
    /// (mono, voice sample rate) a `--output_raw` spawn would have
    /// emitted, byte for byte. The gateway's streaming transcode lane
    /// feeds these bytes straight into ffmpeg's s16le input.
    pub async fn synthesize_raw(
        &self,
        dirs: &BlazarDirs,
        voice: &str,
        text: &str,
        opts: SpeakOptions,
        timeout: std::time::Duration,
    ) -> Result<Vec<u8>, PiperFault> {
        validate_speech_input(text, &opts)?;
        let (wav, data) = self.speak(dirs, voice, text, &opts, timeout).await?;
        Ok(wav[data].to_vec())
    }

    /// One sentence exchange: write the line, read one complete WAV
    /// back (its `data` payload range included for the raw lane). Any
    /// pipe failure poisons the stream position, so the worker is
    /// killed and evicted - the next request respawns it, which is how
    /// the lane satisfies restart-on-crash.
    async fn speak(
        &self,
        dirs: &BlazarDirs,
        voice: &str,
        text: &str,
        opts: &SpeakOptions,
        timeout: std::time::Duration,
    ) -> Result<(Vec<u8>, std::ops::Range<usize>), PiperFault> {
        let Some((bin, lib_dir)) = server_bin(dirs) else {
            return Err(PiperFault::NotInstalled(
                "piper is not installed - run: blazar tts --install".to_string(),
            ));
        };
        let Some((onnx, _json)) = voice_file(dirs, voice) else {
            let installed = list_voices(dirs);
            return Err(PiperFault::VoiceNotPulled(format!(
                "voice {voice} is not pulled{} - run: blazar tts --pull {voice}",
                if installed.is_empty() {
                    String::new()
                } else {
                    format!(" (installed: {})", installed.join(", "))
                }
            )));
        };
        let espeak_data = lib_dir.join("espeak-ng-data");
        let key = WorkerKey {
            bin,
            argv: synthesis_argv(&onnx, &espeak_data, opts, false),
        };
        let deadline = Instant::now() + timeout;
        let worker = self.worker_for(&key, &lib_dir).await?;
        let mut guard = worker.inner.lock().await;
        // One line in, one WAV out: interior newlines fold to spaces so
        // every exchange has exactly one reply frame (piper segments on
        // punctuation either way).
        let line: String = text.replace(['\n', '\r'], " ");
        let reply = match write_line(&mut guard.stdin, &line).await {
            Ok(()) => read_worker_wav(&mut guard.stdout, deadline).await,
            Err(e) => Err(WorkerIoFail::Framing(format!("stdin broke: {e:#}"))),
        };
        match reply {
            Ok((wav, data)) => {
                if let Ok(mut at) = worker.last_used.lock() {
                    *at = Instant::now();
                }
                Ok((wav, data))
            }
            Err(fail) => {
                // A worker that closed its reply is on its way out: give the
                // exit status a moment to arrive before reading the child.
                let closed_reply = matches!(&fail, WorkerIoFail::Closed);
                let status = exit_status(&mut guard.child, closed_reply).await;
                let _ = guard.child.kill().await;
                let tail = guard
                    .tail
                    .lock()
                    .map(|t| stderr_tail(&t))
                    .unwrap_or_default();
                drop(guard);
                let tail = if tail.is_empty() {
                    String::new()
                } else {
                    format!("; stderr: {tail}")
                };
                self.workers.lock().await.remove(&key);
                let fault = match fail {
                    WorkerIoFail::Deadline => PiperFault::Timeout(format!(
                        "piper synthesis timed out after {} s (input {} chars)",
                        timeout.as_secs(),
                        text.chars().count()
                    )),
                    WorkerIoFail::Closed => PiperFault::Exited(format!("{status}{tail}")),
                    WorkerIoFail::Framing(why) => {
                        PiperFault::Exited(format!("{status} ({why}){tail}"))
                    }
                };
                tracing::warn!(piper_fault = %fault, "piper worker evicted after a failed exchange");
                Err(fault)
            }
        }
    }

    /// Fetch the worker for `key`, spawning it when absent and evicting
    /// the stalest one past the cap. The map lock is never held across
    /// an inner (async) lock, so lock order stays one-directional.
    async fn worker_for(
        &self,
        key: &WorkerKey,
        lib_dir: &Path,
    ) -> Result<Arc<SharedWorker>, PiperFault> {
        let mut map = self.workers.lock().await;
        if let Some(worker) = map.get(key) {
            return Ok(Arc::clone(worker));
        }
        // Evict BEFORE inserting so the cap holds even when the new key
        // equals the stale one. A request still speaking on an evicted
        // worker keeps it alive through its own Arc handle;
        // `kill_on_drop` reaps the child when that request ends.
        let victim = if map.len() >= MAX_PIPER_WORKERS {
            let (stale_key, victim) = map
                .iter()
                .min_by_key(|(_, w)| w.last_used.lock().map_or_else(|_| Instant::now(), |at| *at))
                .map(|(k, w)| (k.clone(), Arc::clone(w)))
                .expect("map non-empty past the cap");
            map.remove(&stale_key);
            Some(victim)
        } else {
            None
        };
        let worker = spawn_worker(key, lib_dir)?;
        map.insert(key.clone(), Arc::clone(&worker));
        drop(map);
        if let Some(victim) = victim
            && let Ok(mut guard) = victim.inner.try_lock()
        {
            let _ = guard.child.kill().await;
        }
        Ok(worker)
    }

    /// Drop workers idle past `max_idle` (the shared media reaper calls
    /// this on the whisper child's schedule). Idempotent.
    pub async fn reap_idle(&self, max_idle: std::time::Duration) {
        let now = Instant::now();
        let victims: Vec<Arc<SharedWorker>> = {
            let mut map = self.workers.lock().await;
            let stale: Vec<WorkerKey> = map
                .iter()
                .filter(|(_, w)| {
                    w.last_used
                        .lock()
                        .map_or(true, |at| now.duration_since(*at) > max_idle)
                })
                .map(|(k, _)| k.clone())
                .collect();
            stale.into_iter().filter_map(|k| map.remove(&k)).collect()
        };
        for victim in victims {
            if let Ok(mut guard) = victim.inner.try_lock() {
                let _ = guard.child.kill().await;
            }
        }
    }

    /// Kill every worker (gateway shutdown). Idempotent. In-flight
    /// sentences finish their current exchange on their own Arc
    /// handles; `kill_on_drop` reaps those children when the request
    /// ends.
    pub async fn shutdown(&self) {
        let victims: Vec<Arc<SharedWorker>> = {
            let mut map = self.workers.lock().await;
            map.drain().map(|(_, v)| v).collect()
        };
        for victim in victims {
            if let Ok(mut guard) = victim.inner.try_lock() {
                let _ = guard.child.kill().await;
            }
        }
    }
}

/// Start one worker child. `kill_on_drop` is the leak safety net: the
/// last handle to drop takes the child with it.
fn spawn_worker(key: &WorkerKey, lib_dir: &Path) -> Result<Arc<SharedWorker>, PiperFault> {
    let mut cmd = tokio::process::Command::new(&key.bin);
    cmd.args(&key.argv)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if cfg!(unix) {
        // The tarball binary links sibling .so files in place.
        cmd.env("LD_LIBRARY_PATH", lib_dir);
    }
    cmd.kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .map_err(|e| PiperFault::Spawn(format!("spawn {}: {e:#}", key.bin.display())))?;
    let stdin = child.stdin.take().expect("stdin was piped");
    let stdout = child.stdout.take().expect("stdout was piped");
    let stderr = child.stderr.take().expect("stderr was piped");
    let tail = Arc::new(std::sync::Mutex::new(Vec::new()));
    let pump_tail = Arc::clone(&tail);
    // stderr pump: keeps the pipe empty (a full pipe would deadlock the
    // child mid-synthesis) and retains the last bytes for faults.
    tokio::spawn(async move {
        let mut stderr = stderr;
        let mut chunk = [0u8; 1024];
        loop {
            match stderr.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if let Ok(mut tail) = pump_tail.lock() {
                        tail.extend_from_slice(&chunk[..n]);
                        let excess = tail.len().saturating_sub(STDERR_TAIL_BYTES);
                        if excess > 0 {
                            tail.drain(..excess);
                        }
                    }
                }
            }
        }
    });
    Ok(Arc::new(SharedWorker {
        last_used: std::sync::Mutex::new(Instant::now()),
        inner: tokio::sync::Mutex::new(PiperWorker {
            child,
            stdin,
            stdout,
            tail,
        }),
    }))
}

/// How long a worker that closed its reply gets to exit on its own before
/// its status is read as "died mid-reply".
const EXIT_COLLECT_GRACE: std::time::Duration = std::time::Duration::from_secs(2);

/// The worker's exit status for the fault report. A process can close its
/// stdout before its exit status can be collected (macOS does this on
/// nearly every crash), so a worker whose reply ended by EOF is asked for
/// its status through a bounded wait; one that merely timed out may be
/// alive and hung, so it is not waited for.
async fn exit_status(child: &mut tokio::process::Child, closed_reply: bool) -> String {
    match child.try_wait() {
        Ok(Some(code)) => format!("piper exited {code}"),
        Ok(None) if closed_reply => {
            match tokio::time::timeout(EXIT_COLLECT_GRACE, child.wait()).await {
                Ok(Ok(code)) => format!("piper exited {code}"),
                _ => "piper worker died mid-reply".to_string(),
            }
        }
        Ok(None) => "piper worker died mid-reply".to_string(),
        Err(_) => "piper worker state unknown".to_string(),
    }
}

/// Read one complete WAV off a worker's stdout: 12-byte RIFF header,
/// chunk walk to the `data` payload, exactly `8 + riff_size` bytes
/// total. A short read is [`WorkerIoFail::Closed`]; a container whose
/// chunks disagree with its own sizes is [`WorkerIoFail::Framing`] (the
/// stream position is then unknown).
async fn read_worker_wav(
    stdout: &mut tokio::process::ChildStdout,
    deadline: Instant,
) -> Result<(Vec<u8>, std::ops::Range<usize>), WorkerIoFail> {
    let mut wav = Vec::new();
    read_exact(stdout, &mut wav, 12, deadline).await?;
    if wav[0..4] != *b"RIFF" || wav[8..12] != *b"WAVE" {
        return Err(WorkerIoFail::Framing(
            "reply is not a RIFF/WAVE container".to_string(),
        ));
    }
    let total = 8 + u32_at(&wav, 4) as usize;
    let mut data: Option<std::ops::Range<usize>> = None;
    while wav.len() < total {
        read_exact(stdout, &mut wav, 8, deadline).await?;
        let body = wav.len();
        let id = [wav[body - 8], wav[body - 7], wav[body - 6], wav[body - 5]];
        let size = u32_at(&wav, body - 4) as usize;
        if id == *b"data" && data.is_none() {
            data = Some(body..body + size);
        }
        read_exact(stdout, &mut wav, size + (size & 1), deadline).await?;
        if wav.len() > total {
            return Err(WorkerIoFail::Framing(format!(
                "chunk {} overruns the container",
                String::from_utf8_lossy(&id)
            )));
        }
    }
    let data =
        data.ok_or_else(|| WorkerIoFail::Framing("reply carries no data chunk".to_string()))?;
    Ok((wav, data))
}

/// Write one line plus its newline and flush - a worker only answers
/// complete lines.
async fn write_line(stdin: &mut tokio::process::ChildStdin, line: &str) -> std::io::Result<()> {
    stdin.write_all(line.as_bytes()).await?;
    stdin.write_all(b"\n").await?;
    stdin.flush().await
}

/// Read exactly `want` more bytes into `buf` before `deadline`, never
/// over-reading (a worker's stream must stay frame-aligned).
async fn read_exact(
    stdout: &mut tokio::process::ChildStdout,
    buf: &mut Vec<u8>,
    mut want: usize,
    deadline: Instant,
) -> Result<(), WorkerIoFail> {
    while want > 0 {
        if Instant::now() >= deadline {
            return Err(WorkerIoFail::Deadline);
        }
        let mut chunk = [0u8; 8192];
        let take = want.min(chunk.len());
        let got = tokio::time::timeout_at(deadline, stdout.read(&mut chunk[..take]))
            .await
            .map_err(|_| WorkerIoFail::Deadline)?
            .map_err(|_| WorkerIoFail::Closed)?;
        if got == 0 {
            return Err(WorkerIoFail::Closed);
        }
        buf.extend_from_slice(&chunk[..got]);
        want -= got;
    }
    Ok(())
}

/// Little-endian `u32` at `at` (a four-byte slice borrow).
fn u32_at(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
}

/// `sample_rate` from a voice's `.onnx.json` (`audio.sample_rate`), the
/// one field the streaming transcode lane needs from the voice config.
/// `None` on any missing/unreadable/malformed piece - the caller teaches
/// rather than guessing a rate.
#[must_use]
pub fn voice_sample_rate(dirs: &BlazarDirs, voice: &str) -> Option<u32> {
    let (_, json) = voice_file(dirs, voice)?;
    let raw = std::fs::read_to_string(json).ok()?;
    let cfg: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let rate = cfg.pointer("/audio/sample_rate")?.as_u64()?;
    u32::try_from(rate).ok()
}

/// Full piper argv (minus the binary) for either output form: `wav`
/// writes a RIFF container via `--output_file -`, `raw` writes bare
/// s16le samples via `--output_raw`. Pure so the exact bytes are
/// pinnable by unit test.
#[must_use]
fn synthesis_argv(
    onnx: &std::path::Path,
    espeak_data: &std::path::Path,
    opts: &SpeakOptions,
    raw: bool,
) -> Vec<String> {
    let mut argv = vec!["-q".to_string()];
    if raw {
        argv.push("--output_raw".to_string());
    } else {
        argv.push("--output_file".to_string());
        argv.push("-".to_string());
    }
    argv.push("--model".to_string());
    argv.push(onnx.display().to_string());
    argv.push("--espeak_data".to_string());
    argv.push(espeak_data.display().to_string());
    argv.extend(option_argv(opts));
    argv
}

/// Emission truth for the piper lane: every flag token a synthesis
/// spawn can carry, across both output dialects (WAV and raw) with the
/// full [`SpeakOptions`] surface engaged. Feeds the knob registry
/// (`crate::knob_registry::lane_flags`); paths are fixtures - only the
/// flag tokens matter.
#[must_use]
pub fn knob_surface() -> Vec<String> {
    let opts = SpeakOptions {
        speed: Some(1.0),
        speaker: Some(0),
        noise_scale: Some(0.667),
        noise_w: Some(0.8),
        sentence_silence: Some(0.2),
    };
    let onnx = Path::new("/models/voice.onnx");
    let espeak = Path::new("/models/espeak-ng-data");
    let tokens: BTreeSet<String> = synthesis_argv(onnx, espeak, &opts, false)
        .into_iter()
        .chain(synthesis_argv(onnx, espeak, &opts, true))
        .filter(|t| blazar_core::knob_registry::is_flag_token(t))
        .collect();
    tokens.into_iter().collect()
}

/// Last non-empty line of a child's stderr - the one line worth showing
/// a caller next to a process failure.
fn stderr_tail(stderr: &[u8]) -> String {
    String::from_utf8_lossy(stderr)
        .lines()
        .last()
        .unwrap_or("")
        .trim()
        .to_string()
}

#[cfg(test)]
#[allow(non_snake_case)] // scenario-style test names match the repo convention
mod tests {
    use super::*;

    /// Tree-API entry for scope tests (kind: "file" | "directory").
    fn tree_entry(path: &str, kind: &str) -> crate::hf::HfTreeEntry {
        crate::hf::HfTreeEntry {
            path: path.to_string(),
            kind: kind.to_string(),
            size: None,
            lfs: None,
        }
    }

    #[test]
    fn unit__voice_format_incompatible__rejects_post_retrain_voice_formats() {
        // The 2026-11-09 corpus retrain stamps 1.5.0; the pinned engine
        // speaks 1.0 (and legacy configs carry no version at all).
        let cfg = |v: &str| serde_json::json!({ "piper_version": v, "phoneme_id_map": {"a": [0]} });
        assert_eq!(
            voice_format_incompatible(&cfg("1.5.0")).as_deref(),
            Some("1.5.0")
        );
        assert_eq!(
            voice_format_incompatible(&cfg("1.2.0")).as_deref(),
            Some("1.2.0")
        );
        assert_eq!(
            voice_format_incompatible(&cfg("2.0.0")).as_deref(),
            Some("2.0.0")
        );
        assert_eq!(voice_format_incompatible(&cfg("1.0.0")), None);
        assert_eq!(voice_format_incompatible(&cfg("0.0.1")), None);
        assert_eq!(
            voice_format_incompatible(&serde_json::json!({ "phoneme_id_map": {} })),
            None
        );
        // A non-string piper_version (bare JSON number) is just as
        // unprovable as a malformed one - fail closed, not open.
        assert_eq!(
            voice_format_incompatible(&serde_json::json!({
                "piper_version": 1.5, "phoneme_id_map": {}
            }))
            .as_deref(),
            Some("non-string piper_version")
        );
        // Malformed version strings fail closed: the engine cannot know
        // what phoneme map they carry.
        assert_eq!(
            voice_format_incompatible(&cfg("one-point-five")).as_deref(),
            Some("one-point-five")
        );
    }

    #[test]
    fn unit__voices_revision__is_a_pinned_git_sha() {
        // The pin exists because upstream retrains its corpus in place
        // (2026-11-09, piper 1.5.0) - a moving tag would re-break pulls.
        assert!(
            VOICES_REVISION.chars().all(|c| c.is_ascii_hexdigit()) && VOICES_REVISION.len() >= 12
        );
    }

    #[test]
    fn unit__option_argv__fixed_order_and_engine_formatting() {
        let opts = SpeakOptions {
            speed: Some(2.0),
            speaker: Some(3),
            noise_scale: Some(0.5),
            noise_w: Some(0.75),
            sentence_silence: Some(0.4),
        };
        assert_eq!(
            option_argv(&opts),
            vec![
                "--length_scale",
                "0.5000", // speed 2.0 -> inverse length scale
                "--speaker",
                "3",
                "--noise_scale",
                "0.5000",
                "--noise_w",
                "0.7500",
                "--sentence_silence",
                "0.4000",
            ]
        );
        // Absent fields ride engine defaults: no argv at all.
        assert_eq!(
            option_argv(&SpeakOptions::default()),
            [] as [std::string::String; 0]
        );
        // Every knob alone keeps its fixed slot.
        assert_eq!(
            option_argv(&SpeakOptions {
                speaker: Some(1),
                ..Default::default()
            }),
            vec!["--speaker", "1"]
        );
    }

    #[test]
    fn unit__synthesis_argv__wav_container_and_raw_forms() {
        let opts = SpeakOptions {
            speed: Some(2.0),
            ..Default::default()
        };
        let wav = synthesis_argv(
            std::path::Path::new("/v/a.onnx"),
            std::path::Path::new("/e/espeak-ng-data"),
            &opts,
            false,
        );
        assert_eq!(
            wav,
            vec![
                "-q",
                "--output_file",
                "-",
                "--model",
                "/v/a.onnx",
                "--espeak_data",
                "/e/espeak-ng-data",
                "--length_scale",
                "0.5000",
            ]
        );
        let raw = synthesis_argv(
            std::path::Path::new("/v/a.onnx"),
            std::path::Path::new("/e/espeak-ng-data"),
            &SpeakOptions::default(),
            true,
        );
        assert_eq!(raw.first().map(String::as_str), Some("-q"));
        assert!(raw.contains(&"--output_raw".to_string()));
        assert!(!raw.contains(&"--output_file".to_string()));
        // Raw keeps the same model/espeak pinning as the WAV form.
        assert!(raw.contains(&"/v/a.onnx".to_string()));
        assert!(raw.contains(&"/e/espeak-ng-data".to_string()));
    }

    #[test]
    fn unit__voice_sample_rate__reads_voice_json_or_none() {
        let tmp = std::env::temp_dir().join(format!("piper-sr-{}", std::process::id()));
        let voice = "en_US-amy-medium";
        let voice_dir = tmp.join("voices").join(voice);
        std::fs::create_dir_all(&voice_dir).unwrap();
        std::fs::write(voice_dir.join(format!("{voice}.onnx")), b"x").unwrap();
        std::fs::write(
            voice_dir.join(format!("{voice}.onnx.json")),
            br#"{"audio":{"sample_rate":22050}}"#,
        )
        .unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.join("cfg"),
            data_dir: tmp.clone(),
        };
        assert_eq!(voice_sample_rate(&dirs, voice), Some(22_050));
        // Junk config -> None: the caller teaches instead of guessing a rate.
        std::fs::write(voice_dir.join(format!("{voice}.onnx.json")), b"not json").unwrap();
        assert_eq!(voice_sample_rate(&dirs, voice), None);
        // Missing voice -> None.
        assert_eq!(voice_sample_rate(&dirs, "en_US-nobody-x"), None);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn unit__asset_name__six_platforms() {
        assert_eq!(
            asset_name("linux", "x86_64"),
            Some("piper_linux_x86_64.tar.gz")
        );
        assert_eq!(
            asset_name("linux", "aarch64"),
            Some("piper_linux_aarch64.tar.gz")
        );
        assert_eq!(
            asset_name("linux", "arm"),
            Some("piper_linux_armv7l.tar.gz")
        );
        assert_eq!(
            asset_name("macos", "x86_64"),
            Some("piper_macos_x64.tar.gz")
        );
        assert_eq!(
            asset_name("macos", "aarch64"),
            Some("piper_macos_aarch64.tar.gz")
        );
        assert_eq!(
            asset_name("windows", "x86_64"),
            Some("piper_windows_amd64.zip")
        );
        assert_eq!(asset_name("freebsd", "x86_64"), None);
    }

    #[test]
    fn unit__voice_repo_path__three_part_shape() {
        assert_eq!(
            voice_repo_path("en_US-amy-medium").as_deref(),
            Some("en/en_US/amy/medium/en_US-amy-medium")
        );
        // Underscored names survive; locale keeps its region.
        assert_eq!(
            voice_repo_path("en_GB-northern_english_male-medium").as_deref(),
            Some("en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium")
        );
        assert_eq!(
            voice_repo_path("pt_BR-faber-medium").as_deref(),
            Some("pt/pt_BR/faber/medium/pt_BR-faber-medium")
        );
        // Malformed: no quality / no locale region / too few parts.
        assert_eq!(voice_repo_path("en_US-amy"), None);
        assert_eq!(voice_repo_path("amy-medium"), None);
        assert_eq!(voice_repo_path(""), None);
    }

    #[test]
    fn unit__voice_from_tree_path__onnx_halves_with_pullable_shape() {
        let (id, quality) =
            voice_from_tree_path("en/en_US/amy/medium/en_US-amy-medium.onnx").unwrap();
        assert_eq!(id, "en_US-amy-medium");
        assert_eq!(quality, "medium");
        // Config halves never surface as voices.
        assert!(voice_from_tree_path("en/en_US/amy/medium/en_US-amy-medium.onnx.json").is_none());
        // A stem without the <locale>-<name>-<quality> shape cannot round-trip
        // through voice_repo_path later - a listed dead end.
        assert!(voice_from_tree_path("en/stray/voice.onnx").is_none());
    }

    #[test]
    fn unit__voice_lang_scope__language_prefix_scopes_else_walks_all() {
        let root = vec![
            tree_entry("de", "directory"),
            tree_entry("en", "directory"),
            tree_entry("eo", "directory"),
            tree_entry("es", "directory"),
            tree_entry("README.md", "file"),
        ];
        // A language prefix narrows the walk to matching roots.
        assert_eq!(voice_lang_scope(&root, "en"), vec!["en"]);
        assert_eq!(voice_lang_scope(&root, "e"), vec!["en", "eo", "es"]);
        // Name/quality queries match no language root: walk everything.
        let mut all = voice_lang_scope(&root, "amy");
        all.sort();
        assert_eq!(all, vec!["de", "en", "eo", "es"]);
    }

    #[test]
    fn unit__tag_key__date_shape_orders_newest_first() {
        assert_eq!(tag_key("2023.11.14-2"), Some((2023, 11, 14, 2)));
        assert_eq!(tag_key("2024.1.2"), Some((2024, 1, 2, 0)));
        assert!(tag_key("2023.11.14-2") > tag_key("2023.11.14-1"));
        assert!(tag_key("nightly").is_none());
    }

    #[test]
    fn unit__synthesize__validates_before_spawning() {
        let dirs = BlazarDirs {
            config_dir: std::env::temp_dir().join("blazar-piper-test-cfg"),
            data_dir: std::env::temp_dir().join("blazar-piper-test-data"),
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let piper = PiperRuntime::new();
        let e = rt
            .block_on(piper.synthesize(
                &dirs,
                "en_US-amy-medium",
                "  ",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            ))
            .unwrap_err();
        assert!(e.to_string().contains("empty"), "{e}");
        let e = rt
            .block_on(piper.synthesize(
                &dirs,
                "en_US-amy-medium",
                "hi",
                SpeakOptions {
                    speed: Some(9.0),
                    ..SpeakOptions::default()
                },
                std::time::Duration::from_secs(5),
            ))
            .unwrap_err();
        assert!(e.to_string().contains("0.25..=4.0"), "{e}");
        let long = "x".repeat(MAX_INPUT_CHARS + 1);
        let e = rt
            .block_on(piper.synthesize(
                &dirs,
                "en_US-amy-medium",
                &long,
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            ))
            .unwrap_err();
        assert!(e.to_string().contains("split long documents"), "{e}");
        // Valid shape but nothing installed: the teaching error names
        // the install step, not a bare spawn failure.
        let e = rt
            .block_on(piper.synthesize(
                &dirs,
                "en_US-amy-medium",
                "hi",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            ))
            .unwrap_err();
        assert!(e.to_string().contains("blazar tts --install"), "{e}");
    }

    /// Fake piper worker script: answers every stdin line with one WAV
    /// whose payload embeds the worker pid (the reuse/respawn proof),
    /// and honors two magic lines - `...CRASH_NOW` exits 3,
    /// `...HANG_NOW` sleeps past any synthesis budget.
    #[cfg(unix)]
    const FAKE_PIPER_SH: &str = r#"#!/bin/sh
oct() { printf '%03o' "$1"; }
emit_u16() { printf "\\$(oct $(( $1 & 255 )))\\$(oct $(( ($1 >> 8) & 255 )))"; }
emit_u32() { printf "\\$(oct $(( $1 & 255 )))\\$(oct $(( ($1 >> 8) & 255 )))\\$(oct $(( ($1 >> 16 ) & 255 )))\\$(oct $(( ($1 >> 24 ) & 255 )))"; }
while IFS= read -r line; do
  case "$line" in
    *CRASH_NOW*) exit 3 ;;
    *HANG_NOW*) sleep 5 ;;
    *CLOSE_THEN_EXIT*) exec 1>&-; sleep 1; exit 3 ;;
  esac
  payload="$(printf 'PID=%s %s' "$$" "$line")"
  dsize=${#payload}
  case $(( dsize & 1 )) in 1) payload="$payload "; dsize=$(( dsize + 1 ));; esac
  printf 'RIFF'; emit_u32 $(( 36 + dsize )); printf 'WAVE'
  printf 'fmt '; emit_u32 16; emit_u16 1; emit_u16 1; emit_u32 22050; emit_u32 44100; emit_u16 2; emit_u16 16
  printf 'data'; emit_u32 $dsize
  printf '%s' "$payload"
done
"#;

    #[cfg(unix)]
    const TEST_VOICE: &str = "en_US-amy-medium";

    /// Stage a fake piper install the lookup rules can resolve: a
    /// legacy-tree tag dir holding the script, plus a stub voice.
    #[cfg(unix)]
    fn fake_piper_install(dirs: &BlazarDirs) {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = bin_root(dirs).join("2023.11.14-2");
        std::fs::create_dir_all(dir.join("espeak-ng-data")).expect("mkdir espeak data");
        let script = dir.join("piper");
        std::fs::write(&script, FAKE_PIPER_SH).expect("write fake piper");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake piper");
        let voice = voices_dir(dirs).join(TEST_VOICE);
        std::fs::create_dir_all(&voice).expect("mkdir voice");
        std::fs::write(voice.join(format!("{TEST_VOICE}.onnx")), b"stub").expect("onnx");
        std::fs::write(voice.join(format!("{TEST_VOICE}.onnx.json")), b"{}").expect("json");
    }

    #[cfg(unix)]
    fn worker_pid(wav: &[u8]) -> String {
        let header = blazar_core::wav::parse(wav).expect("fake reply parses as WAV");
        let payload = String::from_utf8_lossy(&wav[header.data]).into_owned();
        payload
            .split_whitespace()
            .next()
            .expect("payload starts with the pid")
            .trim_start_matches("PID=")
            .to_string()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unit__piper_runtime__sentences_reuse_one_worker_process() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        fake_piper_install(&dirs);
        let piper = PiperRuntime::new();
        let first = piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "first sentence",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            )
            .await
            .expect("first sentence");
        let second = piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "second sentence",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            )
            .await
            .expect("second sentence");
        assert_eq!(
            worker_pid(&first),
            worker_pid(&second),
            "warm sentences must answer on the resident process"
        );
        assert_eq!(piper.workers.lock().await.len(), 1);
        piper.shutdown().await;
        assert_eq!(piper.workers.lock().await.len(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unit__piper_runtime__a_dead_worker_is_reported_and_respawned() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        fake_piper_install(&dirs);
        let piper = PiperRuntime::new();
        let first = piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "hello",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            )
            .await
            .expect("first sentence");
        let fault = piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "please CRASH_NOW",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            )
            .await
            .expect_err("worker exits on the magic line");
        // `ExitStatus` renders as "exit status: 3" - the same wording the
        // one-shot CLI lane used before the workers landed.
        assert!(
            fault.to_string().contains("piper exited exit status: 3"),
            "{fault}"
        );
        let third = piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "back after the crash",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            )
            .await
            .expect("respawn after the crash");
        assert_ne!(
            worker_pid(&first),
            worker_pid(&third),
            "the crashed worker must be replaced by a fresh process"
        );
        piper.shutdown().await;
    }

    /// A worker can close its reply stream before its exit status can be
    /// collected (macOS does this on nearly every crash): the report must
    /// still carry the exit status, not "died mid-reply".
    #[cfg(unix)]
    #[tokio::test]
    async fn unit__piper_runtime__a_worker_that_closes_its_reply_before_exiting_reports_its_exit_status()
     {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        fake_piper_install(&dirs);
        let piper = PiperRuntime::new();
        let fault = piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "please CLOSE_THEN_EXIT",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            )
            .await
            .expect_err("the worker closes its reply, then exits");
        assert!(
            fault.to_string().contains("piper exited exit status: 3"),
            "{fault}"
        );
        piper.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unit__piper_runtime__a_hung_worker_times_out_and_is_replaced() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        fake_piper_install(&dirs);
        let piper = PiperRuntime::new();
        let first = piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "hello",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            )
            .await
            .expect("first sentence");
        let fault = piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "please HANG_NOW",
                SpeakOptions::default(),
                std::time::Duration::from_millis(300),
            )
            .await
            .expect_err("hung worker hits the budget");
        assert!(fault.to_string().contains("timed out"), "{fault}");
        assert_eq!(
            piper.workers.lock().await.len(),
            0,
            "poisoned worker evicted"
        );
        let third = piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "back after the hang",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            )
            .await
            .expect("respawn after the timeout");
        assert_ne!(worker_pid(&first), worker_pid(&third));
        piper.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unit__piper_runtime__knob_changes_speak_on_a_fresh_worker() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        fake_piper_install(&dirs);
        let piper = PiperRuntime::new();
        let plain = piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "default knobs",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            )
            .await
            .expect("default");
        let fast = piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "sped up",
                SpeakOptions {
                    speed: Some(2.0),
                    ..SpeakOptions::default()
                },
                std::time::Duration::from_secs(5),
            )
            .await
            .expect("sped up");
        assert_ne!(
            worker_pid(&plain),
            worker_pid(&fast),
            "a knob change must not speak on stale worker settings"
        );
        assert_eq!(piper.workers.lock().await.len(), 2);
        piper.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unit__synthesize_raw__returns_the_samples_without_the_container() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        fake_piper_install(&dirs);
        let piper = PiperRuntime::new();
        let raw = piper
            .synthesize_raw(
                &dirs,
                TEST_VOICE,
                "raw lane",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            )
            .await
            .expect("raw sentence");
        let payload = String::from_utf8_lossy(&raw).into_owned();
        assert!(payload.contains("PID="), "bare samples, no container");
        assert!(!raw.starts_with(b"RIFF"));
        assert!(blazar_core::wav::parse(&raw).is_err());
        piper.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unit__piper_runtime__reap_idle_and_shutdown_are_idempotent() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        fake_piper_install(&dirs);
        let piper = PiperRuntime::new();
        for text in ["one", "two"] {
            piper
                .synthesize(
                    &dirs,
                    TEST_VOICE,
                    text,
                    if text == "one" {
                        SpeakOptions::default()
                    } else {
                        SpeakOptions {
                            speed: Some(1.5),
                            ..SpeakOptions::default()
                        }
                    },
                    std::time::Duration::from_secs(5),
                )
                .await
                .expect("seed two workers");
        }
        assert_eq!(piper.workers.lock().await.len(), 2);
        piper.reap_idle(std::time::Duration::ZERO).await;
        assert_eq!(piper.workers.lock().await.len(), 0, "idle workers reaped");
        piper.reap_idle(std::time::Duration::ZERO).await;
        piper.shutdown().await;
        piper.shutdown().await;
        // The lane still speaks after a full reap (respawn on demand).
        piper
            .synthesize(
                &dirs,
                TEST_VOICE,
                "after reap",
                SpeakOptions::default(),
                std::time::Duration::from_secs(5),
            )
            .await
            .expect("respawn after reap");
    }
}
